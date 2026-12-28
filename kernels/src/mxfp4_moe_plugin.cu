// mxfp4_moe_plugin.cu: one DS1214 MoE layer (DS_KERNEL_MXFP4_MOE): 384 routed MXFP4 experts, top-6, plus the shared
// FP8 expert, in the official precision.
//
//   quant    x -> E4M3 + UE8M0 per 32 (act_quant)
//   route    count, scan, assign: rows grouped by expert; the shared expert is one more group holding every token
//   GEMM1    [rows, hidden] x [w1 | w3]^T -> BF16
//   act      up clamped to +-10, gate to <= 10, silu(gate) * up * routing weight -> BF16 -> act_quant
//   GEMM2    [rows, inter] x w2^T -> BF16
//   combine  FP32 sum per token, experts in ascending id, shared expert last
//
// The weight is the M side (128 rows per tile) and tokens are the N side, so a decode step with one or two tokens per
// expert does not pad to 128. Weights are read as the checkpoint stores them (host-stacked, nothing re-laid out):
//   MOE_W13 [E, w1 rows then w3 rows, hidden / 2], MOE_W2 [E, hidden, inter / 2], one UE8M0 byte per 32 along a row.
//
// tcgen05 path: E2M1 nibbles are widened to E4M3 bytes in shared memory (lossless), then kind::mxf8f6f4 runs
// E4M3 x E4M3 with UE8M0 scales per 32.
#include "sm100_tc.cuh"

namespace ds {

constexpr int kMaxTopk = 8, kMaxGroups = 512;

struct MoeArgs {
  // weights
  const uint8_t *w13, *w13_sf, *w2, *w2_sf;      // routed, FP4
  const uint8_t *s13, *s13_sf, *s2, *s2_sf;      // shared, FP8 with 32 x 32 scale blocks
  // step inputs / output
  const uint16_t* x;
  const int32_t* ids;
  const float* w;
  float* y;
  // scratch
  uint8_t *x8, *x8_sf, *h8, *h8_sf;
  uint16_t *d1, *d2;
  int32_t *cnt, *cur, *off, *mb_off, *list, *row_of;
  int T, H, I, k, E, base, G, R;  // G = E + shared; R = rows in all groups at most
  int N;                           // tokens per GEMM tile
};

// ---- act_quant: one row, 8 values per thread, 4 threads per 32-group (threads = values / 8)
DS_D void quant8(const float* v, uint8_t* out8, uint8_t* sf) {
  float m = 0.0f;
  for (int j = 0; j < 8; ++j) m = fmaxf(m, fabsf(v[j]));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  const uint8_t code = act_scale_code(m);
  const float s = ue8m0_dec(code);
  uint2 q = make_uint2(0, 0);
  for (int j = 0; j < 4; ++j) {
    q.x |= uint32_t(e4m3_enc(clampf(v[j] / s, 448.0f))) << (8 * j);
    q.y |= uint32_t(e4m3_enc(clampf(v[4 + j] / s, 448.0f))) << (8 * j);
  }
  *reinterpret_cast<uint2*>(out8) = q;
  if ((threadIdx.x & 3) == 0) *sf = code;
}

__global__ void quant_kernel(const __grid_constant__ MoeArgs a) {
  const int64_t t = blockIdx.x;
  const int c = threadIdx.x * 8;
  float v[8];
  for (int j = 0; j < 8; ++j) v[j] = bf16_dec(a.x[t * a.H + c + j]);
  quant8(v, a.x8 + t * a.H + c, a.x8_sf + t * (a.H / 32) + c / 32);
}

// ---- routing. list[] holds t * 16 + k-slot; row_of[] is its inverse. The order inside an expert depends on atomics,
// but every row is computed alone and the combine order is fixed, so the output does not.
__global__ void count_kernel(const __grid_constant__ MoeArgs a) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.T * a.k) return;
  const int e = a.ids[i] - a.base;
  if (e >= 0 && e < a.E) atomicAdd(&a.cnt[e], 1);
}

__global__ void scan_kernel(const __grid_constant__ MoeArgs a) {  // one block, kMaxGroups threads
  __shared__ int tot[kMaxGroups / 32];
  const int g = threadIdx.x;
  const int c = g < a.E ? a.cnt[g] : (g < a.G ? a.T : 0);
  int rows, mbs;
  const int r0 = block_scan_excl(c, tot, &rows), m0 = block_scan_excl((c + a.N - 1) / a.N, tot, &mbs);
  if (g <= a.G) { a.off[g] = r0; a.mb_off[g] = m0; }
  if (g == 0) { a.off[a.G] = rows; a.mb_off[a.G] = mbs; }
}

__global__ void assign_kernel(const __grid_constant__ MoeArgs a) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, n = a.T * a.k;
  if (i < n) {
    const int e = a.ids[i] - a.base, t = i / a.k, j = i % a.k;
    int r = -1;
    if (e >= 0 && e < a.E) {
      r = a.off[e] + atomicAdd(&a.cur[e], 1);
      a.list[r] = t * 16 + j;
    }
    a.row_of[t * (a.k + 1) + j] = r;
  } else if (a.G > a.E && i < n + a.T) {
    const int t = i - n, r = a.off[a.E] + t;
    a.list[r] = t * 16 + a.k;
    a.row_of[t * (a.k + 1) + a.k] = r;
  }
}

// ---- grouped GEMM. phase 1: A = w13, B = x8 through list[]; phase 2: A = w2, B = h8 rows.
struct Tile {
  const uint8_t *w, *sf;       // first weight row of the tile's group, its scales
  int row, rows, m, sf_div;    // first token row, token rows here, first weight row, weight rows per scale row
  bool fp8;
};
DS_HD int phase_m(const MoeArgs& a, int phase) { return phase == 1 ? 2 * a.I : a.H; }
DS_HD int phase_k(const MoeArgs& a, int phase) { return phase == 1 ? a.H : a.I; }
DS_HD Tile tile_of(const MoeArgs& a, int phase, int64_t i) {
  const int M = phase_m(a, phase), K = phase_k(a, phase), nm = M / 128;
  const int mb = int(i / nm), g = upper_owner(a.mb_off, a.G + 1, mb), n0 = (mb - a.mb_off[g]) * a.N;
  Tile t;
  t.fp8 = g == a.E;
  t.m = int(i % nm) * 128;
  t.row = a.off[g] + n0;
  const int left = a.off[g + 1] - t.row;
  t.rows = left < a.N ? left : a.N;
  t.sf_div = t.fp8 ? 32 : 1;
  if (t.fp8) {
    t.w = phase == 1 ? a.s13 : a.s2;
    t.sf = phase == 1 ? a.s13_sf : a.s2_sf;
  } else {
    t.w = (phase == 1 ? a.w13 : a.w2) + int64_t(g) * M * (K / 2);
    t.sf = (phase == 1 ? a.w13_sf : a.w2_sf) + int64_t(g) * M * (K / 32);
  }
  return t;
}
DS_HD void token_row(const MoeArgs& a, int phase, int r, const uint8_t** v, const uint8_t** sf) {
  const int64_t at = phase == 1 ? a.list[r] / 16 : r;
  *v = phase == 1 ? a.x8 + at * a.H : a.h8 + at * a.I;
  *sf = phase == 1 ? a.x8_sf + at * (a.H / 32) : a.h8_sf + at * (a.I / 32);
}

constexpr int kRefN = 16;
// Portable: thread = weight row, 32 K-elements at a time, scales applied per 32-block, FP32 accumulation.
template <int PHASE>
__global__ void __launch_bounds__(128) gemm_ref_kernel(const __grid_constant__ MoeArgs a) {
  __shared__ float b[kRefN][32];
  __shared__ float bs[kRefN];
  const int M = phase_m(a, PHASE), K = phase_k(a, PHASE), r = threadIdx.x;
  const int64_t total = int64_t(a.mb_off[a.G]) * (M / 128);
  uint16_t* D = PHASE == 1 ? a.d1 : a.d2;
  for (int64_t i = blockIdx.x; i < total; i += gridDim.x) {
    const Tile t = tile_of(a, PHASE, i);
    const int m = t.m + r;
    const uint8_t *w = t.w + int64_t(m) * (t.fp8 ? K : K / 2), *ws = t.sf + int64_t(m / t.sf_div) * (K / 32);
    float acc[kRefN];
    for (int n = 0; n < kRefN; ++n) acc[n] = 0.0f;
    for (int kb = 0; kb < K / 32; ++kb) {
      __syncthreads();
      for (int e = r; e < t.rows * 32; e += 128) {
        const uint8_t *v, *sf;
        token_row(a, PHASE, t.row + e / 32, &v, &sf);
        b[e / 32][e % 32] = e4m3_dec(v[kb * 32 + e % 32]);
        if (e % 32 == 0) bs[e / 32] = ue8m0_dec(sf[kb]);
      }
      __syncthreads();
      float wv[32];
      const uint4 u0 = reinterpret_cast<const uint4*>(w)[t.fp8 ? kb * 2 : kb];
      const uint4 u1 = t.fp8 ? reinterpret_cast<const uint4*>(w)[kb * 2 + 1] : u0;
      const uint32_t u[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
      for (int j = 0; j < 32; ++j) wv[j] = t.fp8 ? e4m3_dec((u[j / 4] >> (8 * (j % 4))) & 255u) : e2m1_dec(u[j / 8] >> (4 * (j % 8)));
      const float s = ue8m0_dec(ws[kb]);
      for (int n = 0; n < t.rows; ++n) {
        float x = 0.0f;
        for (int j = 0; j < 32; ++j) x += wv[j] * b[n][j];
        acc[n] += x * (s * bs[n]);
      }
    }
    for (int n = 0; n < t.rows; ++n) D[int64_t(t.row + n) * M + m] = bf16_enc(acc[n]);
    __syncthreads();
  }
}

#ifdef DS_TC_DEVICE
// Tensor cores: 128 weight rows x BLOCK_N tokens x 128 K per stage, two stages: while the tensor cores work on one, the
// 128 threads fill the other. thread = weight row = tensor-memory lane.
template <int PHASE, int BLOCK_N>
__global__ void __launch_bounds__(128) gemm_tc_kernel(const __grid_constant__ MoeArgs a) {
  constexpr int kA = 128 * 128, kB = (BLOCK_N < 8 ? 8 : BLOCK_N) * 128, kStage = kA + kB + 1024;
  constexpr int kCols = BLOCK_N + 8 <= 32 ? 32 : (BLOCK_N + 8 <= 64 ? 64 : (BLOCK_N + 8 <= 128 ? 128 : 256));
  static_assert(BLOCK_N % 16 == 0 && BLOCK_N <= 128 && kStage % 1024 == 0, "tile shape");
  __shared__ __align__(1024) uint8_t sm[2 * kStage];
  __shared__ uint64_t bar[2];
  __shared__ uint32_t tmem;
  tc::set_smem_base(sm);
  const int M = phase_m(a, PHASE), K = phase_k(a, PHASE), r = threadIdx.x, warp = r / 32;
  const int64_t total = int64_t(a.mb_off[a.G]) * (M / 128);
  if (r == 0) { tc::mbar_init(&bar[0]); tc::mbar_init(&bar[1]); tc::mbar_init_done(); }
  if (warp == 0) tc::tmem_alloc(&tmem, kCols);
  __syncwarp();
  tc::fence_before();
  __syncthreads();
  tc::fence_after();
  const uint32_t d = tmem, sfa = tmem + BLOCK_N, sfb = sfa + 4, my = uint32_t(warp * 32) << 16;
  uint16_t* D = PHASE == 1 ? a.d1 : a.d2;
  uint32_t used[2] = {0, 0};  // commits waited for, per stage
  for (int64_t i = blockIdx.x; i < total; i += gridDim.x) {
    const Tile t = tile_of(a, PHASE, i);
    const int m = t.m + r, nk = K / 128;
    const uint4* w = reinterpret_cast<const uint4*>(t.w + int64_t(m) * (t.fp8 ? K : K / 2));
    const uint32_t* ws = reinterpret_cast<const uint32_t*>(t.sf + int64_t(m / t.sf_div) * (K / 32));
    for (int kk = 0; kk < nk; ++kk) {
      const int s = kk & 1;
      uint8_t *sa = sm + s * kStage, *sb = sa + kA, *fa = sb + kB, *fb = fa + 512;
      if (kk >= 2) tc::mbar_wait(&bar[s], used[s]++);
      if (t.fp8) {
        for (int j = 0; j < 8; ++j) *reinterpret_cast<uint4*>(sa + tc::swz128(uint32_t(r * 128 + j * 16))) = w[kk * 8 + j];
      } else {
        for (int j = 0; j < 4; ++j) {
          const uint4 u = w[kk * 4 + j];
          *reinterpret_cast<uint4*>(sa + tc::swz128(uint32_t(r * 128 + j * 32))) =
              make_uint4(e2m1x4_to_e4m3(u.x & 0xffffu), e2m1x4_to_e4m3(u.x >> 16), e2m1x4_to_e4m3(u.y & 0xffffu), e2m1x4_to_e4m3(u.y >> 16));
          *reinterpret_cast<uint4*>(sa + tc::swz128(uint32_t(r * 128 + j * 32 + 16))) =
              make_uint4(e2m1x4_to_e4m3(u.z & 0xffffu), e2m1x4_to_e4m3(u.z >> 16), e2m1x4_to_e4m3(u.w & 0xffffu), e2m1x4_to_e4m3(u.w >> 16));
        }
      }
      *reinterpret_cast<uint32_t*>(fa + tc::sf_atom_word(r)) = ws[kk];
      for (int e = r; e < BLOCK_N * 8; e += 128) {
        const int n = e / 8, j = e % 8;
        uint4 u = make_uint4(0, 0, 0, 0);
        const uint8_t *v = nullptr, *sf = nullptr;
        if (n < t.rows) {
          token_row(a, PHASE, t.row + n, &v, &sf);
          u = reinterpret_cast<const uint4*>(v)[kk * 8 + j];
        }
        *reinterpret_cast<uint4*>(sb + tc::swz128(uint32_t(n * 128 + j * 16))) = u;
        if (j == 0) *reinterpret_cast<uint32_t*>(fb + tc::sf_atom_word(n)) = sf ? reinterpret_cast<const uint32_t*>(sf)[kk] : 0x7f7f7f7fu;
      }
      __syncthreads();
      if (r == 0) {
        tc::fence_smem_to_async();
        // Scale copies and MMAs run in issue order, so the previous stage's MMAs have already read their scales.
        tc::sf_to_tmem(sfa, fa);
        tc::sf_to_tmem(sfb, fb);
        for (int q = 0; q < 4; ++q)
          tc::mma_mxf8(d, tc::smem_desc(tc::smem_u32(sa) + uint32_t(q * 32), 0, 1024, tc::kSw128),
                       tc::smem_desc(tc::smem_u32(sb) + uint32_t(q * 32), 0, 1024, tc::kSw128),
                       tc::idesc_scaled(tc::kMxE4M3, 128, BLOCK_N, q), sfa, sfb, (kk | q) != 0);
        tc::commit(&bar[s]);
      }
    }
    for (int s = 0; s < (nk < 2 ? nk : 2); ++s) tc::mbar_wait(&bar[s], used[s]++);
    __syncwarp();
    tc::fence_after();
    for (int c = 0; c < BLOCK_N; c += 16) {
      float v[16];
      tc::tmem_ld16(my + d + uint32_t(c), v);
      for (int n = 0; n < 16; ++n)
        if (c + n < t.rows) D[int64_t(t.row + c + n) * M + m] = bf16_enc(v[n]);
    }
    __syncwarp();
    tc::fence_before();
    __syncthreads();
    tc::fence_after();
  }
  __syncwarp();
  tc::fence_before();
  __syncthreads();
  if (warp == 0) { tc::fence_after(); tc::tmem_dealloc(d, kCols); }
}
#endif

// ---- SwiGLU, routing weight, act_quant: one block per row
__global__ void act_kernel(const __grid_constant__ MoeArgs a) {
  const int64_t r = blockIdx.x;
  if (r >= a.off[a.G]) return;
  const int c = threadIdx.x * 8, j = a.list[r] % 16, t = a.list[r] / 16;
  const float w = j < a.k ? a.w[t * a.k + j] : 1.0f;
  float v[8];
  for (int i = 0; i < 8; ++i) {
    const float g = fminf(bf16_dec(a.d1[r * 2 * a.I + c + i]), 10.0f);
    const float u = clampf(bf16_dec(a.d1[r * 2 * a.I + a.I + c + i]), 10.0f);
    v[i] = bf16_dec(bf16_enc(w * (g / (1.0f + expf(-g)) * u)));
  }
  quant8(v, a.h8 + r * a.I + c, a.h8_sf + r * (a.I / 32) + c / 32);
}

// ---- FP32 sum over the token's experts in ascending id, the shared expert last
__global__ void combine_kernel(const __grid_constant__ MoeArgs a) {
  const int t = blockIdx.x;
  int row[kMaxTopk + 1], id[kMaxTopk], n = 0;
  for (int j = 0; j < a.k; ++j) {
    const int r = a.row_of[t * (a.k + 1) + j], e = a.ids[t * a.k + j];
    if (r < 0) continue;
    int at = n++;
    while (at > 0 && id[at - 1] > e) { id[at] = id[at - 1]; row[at] = row[at - 1]; --at; }
    id[at] = e;
    row[at] = r;
  }
  if (a.G > a.E) row[n++] = a.row_of[t * (a.k + 1) + a.k];
  for (int c = threadIdx.x; c < a.H; c += blockDim.x) {
    float s = 0.0f;
    for (int j = 0; j < n; ++j) s += bf16_dec(a.d2[int64_t(row[j]) * a.H + c]);
    a.y[int64_t(t) * a.H + c] = s;
  }
}

template <int PHASE> inline void launch_gemm(const MoeArgs& a, Impl impl, int grid, cudaStream_t st) {
#ifdef DS_TC_DEVICE
  if (impl == Impl::Tcgen05) {
    if (a.N == 16) DS_LAUNCH(dim3(grid), dim3(128), st, (a), gemm_tc_kernel<PHASE, 16>);
    else if (a.N == 64) DS_LAUNCH(dim3(grid), dim3(128), st, (a), gemm_tc_kernel<PHASE, 64>);
    else DS_LAUNCH(dim3(grid), dim3(128), st, (a), gemm_tc_kernel<PHASE, 128>);
    return;
  }
#endif
  (void)impl;
  DS_LAUNCH(dim3(grid), dim3(128), st, (a), gemm_ref_kernel<PHASE>);
}

}  // namespace ds

namespace {
ds::Impl g_impl = ds::Impl::Ref;
int g_grid = 148 * 4, g_tile = 0;
cudaEvent_t g_ev[2];

int env_int(const char* name, int dflt) {
  const char* s = std::getenv(name);
  return s && *s ? std::atoi(s) : dflt;
}

int32_t init(uint64_t, int32_t device, uint32_t) {
  cudaSetDevice(device);
  g_impl = ds::impl_from_env();
  g_grid = env_int("DS_MOE_GRID", 148 * 4);  // persistent blocks: 4 per SM
  g_tile = env_int("DS_MOE_TILE", 0);        // 16, 64 or 128 tokens per tile; 0 = by step size
  cudaEventCreate(&g_ev[0]);
  cudaEventCreate(&g_ev[1]);
  return ds::cuda_status("mxfp4_moe init");
}

int32_t run(const DsBatchPlan* p, const DsLayerSpec* l, const DsWeightHandle* w, int32_t nw, void* scratch, size_t bytes,
            DsKernelMetrics* m) {
  if (!ds::plan_ok(p) || !l) return DS_ERR_BAD_PLAN;
  cudaStream_t st = ds::as_ptr<std::remove_pointer_t<cudaStream_t>>(p->stream_handle);
  ds::MoeArgs a{};
  const DsWeightHandle* h13 = ds::find_weight(w, nw, DS_TENSOR_MOE_W13);
  a.w13_sf = ds::find_ptr<uint8_t>(w, nw, DS_TENSOR_MOE_W13_SCALE);
  a.w2 = ds::find_ptr<uint8_t>(w, nw, DS_TENSOR_MOE_W2);
  a.w2_sf = ds::find_ptr<uint8_t>(w, nw, DS_TENSOR_MOE_W2_SCALE);
  a.x = ds::find_ptr<uint16_t>(w, nw, DS_IO_MOE_X);
  a.y = ds::find_ptr<float>(w, nw, DS_IO_MOE_Y);
  if (!h13 || !a.w13_sf || !a.w2 || !a.w2_sf || !a.x || !a.y) return DS_ERR_MISSING_WEIGHT;
  a.w13 = ds::as_ptr<uint8_t>(h13->device_ptr);
  a.s13 = ds::find_ptr<uint8_t>(w, nw, DS_IO_MOE_SHARED_W13);
  a.s13_sf = ds::find_ptr<uint8_t>(w, nw, DS_IO_MOE_SHARED_W13_SCALE);
  a.s2 = ds::find_ptr<uint8_t>(w, nw, DS_IO_MOE_SHARED_W2);
  a.s2_sf = ds::find_ptr<uint8_t>(w, nw, DS_IO_MOE_SHARED_W2_SCALE);
  if (a.s13 && (!a.s13_sf || !a.s2 || !a.s2_sf)) return DS_ERR_MISSING_WEIGHT;
  a.ids = ds::as_ptr<int32_t>(p->moe_expert_ids_ptr);
  a.w = ds::as_ptr<float>(p->moe_expert_weights_ptr);
  a.T = int(p->num_tokens); a.H = int(l->hidden_size); a.I = int(l->moe_inter); a.k = int(l->topk); a.base = int(l->expert_base);
  if (!a.ids || !a.w || a.T <= 0 || a.H % 256 || a.I % 256 || a.k < 1 || a.k > ds::kMaxTopk) return DS_ERR_BAD_PLAN;
  const uint64_t per13 = uint64_t(2 * a.I) * (a.H / 2);
  a.E = int(h13->byte_size / per13);
  a.G = a.E + (a.s13 ? 1 : 0);
  if (a.E < 1 || a.G >= ds::kMaxGroups) return DS_ERR_BAD_PLAN;
  a.R = a.T * (a.k + 1);
  const bool tc = g_impl == ds::Impl::Tcgen05;
  const double per_expert = double(a.T) * a.k / a.E;
  a.N = !tc ? ds::kRefN : (g_tile ? g_tile : (per_expert <= 16 ? 16 : (per_expert <= 64 ? 64 : 128)));
  if (tc && a.N != 16 && a.N != 64 && a.N != 128) return DS_ERR_BAD_PLAN;

  ds::Scratch sc{static_cast<uint8_t*>(scratch), bytes};
  const size_t T = a.T, H = a.H, I = a.I, R = a.R;
  a.x8 = sc.take<uint8_t>(T * H);
  a.x8_sf = sc.take<uint8_t>(T * H / 32);
  a.d1 = sc.take<uint16_t>(R * 2 * I);
  a.h8 = sc.take<uint8_t>(R * I);
  a.h8_sf = sc.take<uint8_t>(R * I / 32);
  a.d2 = sc.take<uint16_t>(R * H);
  a.cnt = sc.take<int32_t>(2 * ds::kMaxGroups);  // cnt, then cur
  a.cur = a.cnt + ds::kMaxGroups;
  a.off = sc.take<int32_t>(ds::kMaxGroups + 1);
  a.mb_off = sc.take<int32_t>(ds::kMaxGroups + 1);
  a.list = sc.take<int32_t>(R);
  a.row_of = sc.take<int32_t>(R);
  if (!sc.ok) {
    std::fprintf(stderr, "[mxfp4_moe] scratch: need %zu bytes, have %zu\n", sc.used, bytes);
    return DS_ERR_SCRATCH_TOO_SMALL;
  }

  if (m) cudaEventRecord(g_ev[0], st);
  cudaMemsetAsync(a.cnt, 0, 2 * ds::kMaxGroups * sizeof(int32_t), st);
  DS_LAUNCH(dim3(a.T), dim3(a.H / 8), st, (a), ds::quant_kernel);
  DS_LAUNCH(dim3((a.R + 255) / 256), dim3(256), st, (a), ds::count_kernel);
  DS_LAUNCH(dim3(1), dim3(ds::kMaxGroups), st, (a), ds::scan_kernel);
  DS_LAUNCH(dim3((a.R + 255) / 256), dim3(256), st, (a), ds::assign_kernel);
  ds::launch_gemm<1>(a, g_impl, g_grid, st);
  DS_LAUNCH(dim3(a.R), dim3(a.I / 8), st, (a), ds::act_kernel);
  ds::launch_gemm<2>(a, g_impl, g_grid, st);
  DS_LAUNCH(dim3(a.T), dim3(256), st, (a), ds::combine_kernel);
  if (m) {
    cudaEventRecord(g_ev[1], st);
    cudaEventSynchronize(g_ev[1]);
    float ms = 0;
    cudaEventElapsedTime(&ms, g_ev[0], g_ev[1]);
    int32_t cnt[ds::kMaxGroups];
    cudaMemcpy(cnt, a.cnt, sizeof(int32_t) * a.E, cudaMemcpyDeviceToHost);
    uint64_t hit = 0, rows = a.s13 ? T : 0;
    for (int e = 0; e < a.E; ++e) { hit += cnt[e] > 0; rows += uint64_t(cnt[e]); }
    const uint64_t one = 2 * I * (H / 2 + H / 32) + H * (I / 2 + I / 32);        // one expert's weights + scales
    const uint64_t shared = a.s13 ? 2 * I * H + H * I + 2 * (I / 32) * (H / 32) + (H / 32) * (I / 32) : 0;
    m->elapsed_us = ms * 1e3;
    m->flops = 2 * rows * (2 * I * H + H * I);
    // weights once per hit expert, x and y; the d1 / h8 / d2 round trips are an implementation cost, not counted
    m->hbm_bytes = hit * one + shared + T * H * (2 + 4);
    const double comp = m->flops / ds::kFp8Flops, mem = m->hbm_bytes / ds::kHbmBytesPerSec;
    m->roofline_pct = 100.0 * (comp > mem ? comp : mem) / (ms * 1e-3);
  }
  return ds::cuda_status("mxfp4_moe run");
}

void teardown() {
  cudaEventDestroy(g_ev[0]);
  cudaEventDestroy(g_ev[1]);
}

const DsKernelPluginVTable kVTable = {DS_KERNEL_PLUGIN_MAGIC, DS_KERNEL_ABI_VERSION, DS_KERNEL_MXFP4_MOE,
                                      sizeof(DsKernelPluginVTable), "mxfp4_moe", DS_TARGET, ds_build_id, init, run, teardown};
}  // namespace

extern "C" DS_PLUGIN_EXPORT const DsKernelPluginVTable* ds_kernel_plugin_get_vtable(void) { return &kVTable; }
