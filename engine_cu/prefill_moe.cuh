// Grouped tcgen05 prefill and verification. The scheduler and two-buffer
// epilogue follow kernels_opt/fused_mxfp4_moe_cutlass.cu. Eight-rank
// streaming uses native E2M1 TMA loads; the low-memory path expands
// mma.sync fragments into E4M3 tiles in four producer warps.
#include "engine.h"
#include <algorithm>
#define KX_PLAN_FROM_IDS
#include "route_plan.cuh"

namespace kx {
constexpr int kMoeThreads = 320, kMaxGroups = EXPERTS, kMaxStages = 11;

// ---- tile shapes
DS_HD constexpr int atoms_of(int N) { return (N + 127) / 128; }
DS_HD constexpr int stage_bytes(int N) { return (128 * 128 + N * 128 + (1 + atoms_of(N)) * 512 + 1023) / 1024 * 1024; }
DS_HD constexpr int stages_of(int N) { return N == 16 ? 11 : (N == 32 ? 10 : (N == 64 ? 8 : (N == 128 ? 6 : 5))); }
DS_HD constexpr int acc_cols(int N) { return 2 * N + 4 + 4 * atoms_of(N); }
DS_HD constexpr int tmem_cols(int N) {
  return acc_cols(N) <= 64 ? 64 : (acc_cols(N) <= 128 ? 128 : (acc_cols(N) <= 256 ? 256 : 512));
}

struct Tiles {  // shared memory: where each group's rows and token tiles start
  int off[kMaxGroups + 1], mb[kMaxGroups + 1];
  int tot[20];
};
template <int N> struct MoeSmem {
  uint16_t swap[2][2][64][8];
  Tiles tiles;
  uint64_t full[kMaxStages], empty[kMaxStages], tfull[2], tempty[2];
  uint32_t tmem;
  static constexpr size_t bytes(int stages = stages_of(N)) {
    return size_t(stage_bytes(N)) * stages + sizeof(MoeSmem);
  }
};
static_assert(MoeSmem<16>::bytes() <= kMaxDynSmem && MoeSmem<32>::bytes() <= kMaxDynSmem && MoeSmem<64>::bytes() <= kMaxDynSmem, "shared memory");
static_assert(MoeSmem<128>::bytes() <= kMaxDynSmem && MoeSmem<192>::bytes() <= kMaxDynSmem, "shared memory");

struct Phase {
  TensorMap b_map, w_map;
  const uint8_t* w_sf;
  const uint8_t* b_sf;
  QW w[2];
  int K, tiles_m;
};
struct MoeArgs {
  Phase p[2];
  RoutePlan plan;
  const int* ids;
  const float* w;
  const uint8_t *x8, *x8_sf;
  uint8_t *xr, *xr_sf, *h, *h_sf;
  float *row_w, *d2;
  int* tokslot;
  int T, N, first, end;
};
// ---- tiles
// Every thread of the block takes part. The shared expert uses a separate dense projection.
DS_D void build_tiles(const MoeArgs& a, Tiles* t) {
  const int id = tid(), n = nthreads(), each = div_up(EXPERTS + 1, n), lo = id * each;
  for (int g = lo; g < lo + each && g <= EXPERTS; ++g)
    t->off[g] = a.plan.expert_off[min(max(g, a.first), a.end)];
  sync_cta();
  int mine = 0, all;
  for (int g = lo; g < lo + each && g < EXPERTS; ++g) mine += div_up(t->off[g + 1] - t->off[g], a.N);
  int at = scan_excl(mine, t->tot, &all);
  for (int g = lo; g < lo + each && g <= EXPERTS; ++g) {
    t->mb[g] = at;
    if (g < EXPERTS) at += div_up(t->off[g + 1] - t->off[g], a.N);
  }
  sync_cta();
}
struct Tile {
  int g, m, nb, nbs, row, rows, mb;  // group, weight tile, token tile of nbs, first token row, rows, global token tile
};
DS_HD Tile tile_at(const Tiles* t, int G, int N, int per_mb, int64_t i) {
  Tile r;
  r.g = upper_owner(t->mb, G + 1, int(i / per_mb));
  r.nbs = t->mb[r.g + 1] - t->mb[r.g];
  const int rel = int(i - int64_t(t->mb[r.g]) * per_mb);
  r.m = rel / r.nbs; r.nb = rel % r.nbs;
  r.mb = t->mb[r.g] + r.nb;
  r.row = t->off[r.g] + r.nb * N;
  const int left = t->off[r.g + 1] - r.row;
  r.rows = left < N ? left : N;
  return r;
}
// Byte of the activation-scale buffer for 32-block kb of the n-th row of a token tile, in tensor-core order.
DS_HD int64_t scale_at(int mb, int n, int kb, int kblocks128, int atoms) {
  const int r = n % 128;
  return ((int64_t(mb) * kblocks128 + kb / 4) * atoms + n / 128) * 512 + tc::sf_atom_word(r) + kb % 4;
}

// Compact rows may land in any order within an expert. Inverse slots are
// sorted by expert, so the final sum is independent of the route order.
__global__ void scatter_kernel(const __grid_constant__ MoeArgs a) {
  Tiles* t = reinterpret_cast<Tiles*>(smem_base());
  build_tiles(a, t);
  const int id = tid(), c = id * 8, kb = c / 32, atoms = atoms_of(a.N), K128 = DIM / 128;
  for (int tok = cta_id(); tok < a.T; tok += num_ctas()) {
    if (a.first == 1) {
      int any = 0;
#pragma unroll
      for (int j = 0; j < TOPK; ++j) any |= a.ids[tok * TOPK + j];
      if (!any) {
        if (id < TOPK) a.tokslot[tok * TOPK + id] = -1;
        continue;
      }
    }
    const uint32_t* p = reinterpret_cast<const uint32_t*>(a.x8 + int64_t(tok) * DIM + kb * 32);
    const int off = (id % 4) / 2 + (id % 2) * 4;
    const uint2 q = {p[off], p[off + 2]};
    const uint8_t code = a.x8_sf[tok * (DIM / 32) + kb];
    int sorted[TOPK];
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
      const int g = a.ids[tok * TOPK + j];
      const int row = g >= a.first && g < a.end ? route_row(a.plan, tok, j, g) : -1;
      if (row >= 0) {
        *reinterpret_cast<uint2*>(a.xr + int64_t(row) * DIM + c) = q;
        const int n = row - t->off[g];
        if (id % 4 == 0) a.xr_sf[scale_at(t->mb[g] + n / a.N, n % a.N, kb, K128, atoms)] = code;
        if (id == 0) a.row_w[row] = a.w[tok * TOPK + j];
      }
      if (id == 0) {
        int at = j;
        while (at > 0 && sorted[at - 1] > row) { sorted[at] = sorted[at - 1]; --at; }
        sorted[at] = row;
      }
    }
    if (id == 0)
      for (int j = 0; j < TOPK; ++j) a.tokslot[tok * TOPK + j] = sorted[j];
  }
}
// ---- the grouped GEMM. PHASE 0: w1 | w3 with the SwiGLU epilogue. PHASE 1: w2.
template <int PHASE, int N, bool Native, int S>
__global__ void __launch_bounds__(kMoeThreads, 1) moe_gemm_kernel(const __grid_constant__ MoeArgs a) {
  constexpr int kEpi = 128, producer = Native ? 4 : 8, issuer = producer + 1;
  constexpr int kStage = stage_bytes(N), kAtoms = atoms_of(N), kB = 128 * 128, kSa = kB + N * 128, kSb = kSa + 512;
  uint8_t* sm = smem_base();
  auto* s = reinterpret_cast<MoeSmem<N>*>(sm + S * kStage);
  const Phase& p = a.p[PHASE];
  const int id = tid(), warp = id / 32, lane = id % 32, nk = p.K / 128;
  if (id == 0) {
    for (int i = 0; i < S; ++i) { bar_init(&s->full[i], Native ? 1 : 5); bar_init(&s->empty[i], 1); }
    for (int i = 0; i < 2; ++i) { bar_init(&s->tfull[i], 1); bar_init(&s->tempty[i], 4); }
    bar_init_done();
  }
  if (warp == issuer) tmem_alloc(&s->tmem, uint32_t(tmem_cols(N)));
  __syncwarp();
  tc::fence_before();

  build_tiles(a, &s->tiles);
  tc::fence_after();
  const uint32_t tb = s->tmem, sfa = tb + 2 * N, sfb = sfa + 4;
  const int64_t total = int64_t(s->tiles.mb[EXPERTS]) * p.tiles_m;
  const int64_t t0 = share(total, cta_id(), num_ctas()), t1 = share(total, cta_id() + 1, num_ctas());

  if (warp == producer) {

    // TMA loads the compacted activation and its tensor-memory scale atom.
    if (lane == 0) {
      int64_t n = 0;
      for (int64_t i = t0; i < t1; ++i) {
        const Tile t = tile_at(&s->tiles, EXPERTS, N, p.tiles_m, i);
        for (int kk = 0; kk < nk; ++kk, ++n) {
          const int st = int(n % S);
          uint8_t* q = sm + st * kStage;
          if (n >= S) bar_wait(&s->empty[st], uint32_t(n / S - 1));
          bar_expect(&s->full[st], N * 128 + kAtoms * 512 + (Native ? 8192 + 512 : 0));
          if constexpr (Native) {
            // One contiguous packed 128x128 weight tile and a scale atom.
            // The mbarrier counts packed bytes, not the padded SMEM footprint.
            const int tile = ((t.g - a.first) * p.tiles_m + t.m) * nk + kk;
            tma_2d(q, &p.w_map, &s->full[st], 0, tile * 128, t.nb + 1 == t.nbs);
            bulk_copy(q + kSa, p.w_sf + size_t(tile) * 512, 512, &s->full[st]);
          }
          tma_2d(q + kB, &p.b_map, &s->full[st], kk * 128, t.row);
          bulk_copy(q + kSb, p.b_sf + (int64_t(t.mb) * nk + kk) * kAtoms * 512, kAtoms * 512, &s->full[st]);
        }
      }
    }
  } else if (warp == issuer) {
    // Issue each MMA once; only lane zero owns the instruction stream.
    int64_t n = 0;
    for (int64_t i = t0; i < t1; ++i) {
      const Tile t = tile_at(&s->tiles, EXPERTS, N, p.tiles_m, i);
      const int k2 = int(i - t0), acc = k2 & 1, cols = div_up(t.rows, 16) * 16;

      if (k2 >= 2) { bar_wait(&s->tempty[acc], uint32_t(k2 / 2 - 1)); }
      tc::fence_after();
      for (int kk = 0; kk < nk; ++kk, ++n) {
        const int st = int(n % S);
        const uint8_t* q = sm + st * kStage;
        bar_wait(&s->full[st], uint32_t(n / S));
        if (lane == 0) {  // issued in order with the MMAs, so the previous stage has already read its scales
          sf_to_tmem(sfa, q + kSa);
          for (int x = 0; x < kAtoms; ++x) sf_to_tmem(sfb + uint32_t(4 * x), q + kSb + x * 512);
          for (int c = 0; c < 4; ++c)
            mma_mxf8(tb + uint32_t(acc * N), tc::smem_desc(smem_u32(q) + uint32_t(c * 32), 0, 1024, tc::kSw128),
                  tc::smem_desc(smem_u32(q + kB) + uint32_t(c * 32), 0, 1024, tc::kSw128), tc::idesc_scaled(tc::kMxE4M3, 128, cols, c) | (Native ? 5u << 7 : 0u), sfa, sfb, (kk | c) != 0);
          commit(&s->empty[st]);
        }
      }
      if (lane == 0) commit(&s->tfull[acc]);
    }

  } else if (!Native && warp >= 4) {
    // Each warp reads 32 output rows. Lane l owns four groups of four
    // nibbles, spanning two rows and both halves of a 32-column fragment.
    const int r = id - kEpi;
    int64_t n = 0;
    for (int64_t i = t0; i < t1; ++i) {
      const Tile t = tile_at(&s->tiles, EXPERTS, N, p.tiles_m, i);
      const QW w = p.w[PHASE == 0 ? r / 64 : 0];
      const int row = (t.g - a.first) * w.n16 * 16 + (PHASE == 0 ? t.m * 64 + r % 64 : t.m * 128 + r);
      const int rg = row / 16;
      const uint2* wp = reinterpret_cast<const uint2*>(w.w) + (rg & ~1) * w.kb * 32 + lane;
      const uint32_t* sp = reinterpret_cast<const uint32_t*>(w.s) + rg * pad8(w.kb) * 4 + row % 16 * 2;
      struct Fragment { uint2 data[8]; uint32_t scale; };
      auto load = [&](int kk) {
        Fragment f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int b = kk * 4 + j % 4;
          f.data[j] = (PHASE == 0 || b < w.kb) ? wp[((j / 4) * w.kb + b) * 32] : uint2{};
        }
        f.scale = sp[(kk / 2) * 32 + kk % 2];
        return f;
      };
      Fragment next = load(0);
      for (int kk = 0; kk < nk; ++kk, ++n) {
        Fragment frag = next;
        if (kk + 1 < nk) next = load(kk + 1);
        const int st = int(n % S);
        uint8_t* q = sm + st * kStage;
        if (n >= S) bar_wait(&s->empty[st], uint32_t(n / S - 1));
        *reinterpret_cast<uint32_t*>(q + kSa + tc::sf_atom_word(r)) = frag.scale;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int rr = (warp - 4) * 32 + (j / 4) * 16 + lane / 4;
          const int base = tc::swz128(rr * 128 + j % 4 * 32 + lane % 4 * 4);
          *reinterpret_cast<uint32_t*>(q + base) = fp4_to_fp8(frag.data[j].x);
          *reinterpret_cast<uint32_t*>(q + base + 1024) = fp4_to_fp8(frag.data[j].x >> 16);
          *reinterpret_cast<uint32_t*>(q + (base ^ 16)) = fp4_to_fp8(frag.data[j].y);
          *reinterpret_cast<uint32_t*>(q + (base ^ 16) + 1024) = fp4_to_fp8(frag.data[j].y >> 16);
        }
        fence_async();
        __syncwarp();
        if (lane == 0) bar_arrive(&s->full[st]);
      }
    }
  } else {
    // ---- epilogue
    const uint32_t my = uint32_t(warp * 32) << 16;
    int flip = 0;
    for (int64_t i = t0; i < t1; ++i) {
      const Tile t = tile_at(&s->tiles, EXPERTS, N, p.tiles_m, i);
      const int k2 = int(i - t0), acc = k2 & 1;
      bar_wait(&s->tfull[acc], uint32_t(k2 / 2));
      __syncwarp();
      tc::fence_after();
      for (int c = 0; c < t.rows; c += 16) {
        float v[16];
        tmem_ld16(my + tb + uint32_t(acc * N + c), v);
        if (PHASE == 1) {
          for (int n = 0; n < 16; ++n)
            if (c + n < t.rows) a.d2[int64_t(t.row + c + n) * DIM + t.m * 128 + id] = v[n];
          continue;
        }
        // Lanes 0-63 hold w1 . x (the gate), lanes 64-127 w3 . x (the value) for the same 64 columns of h. Each half
        // hands the other 8 tokens, so both compute 8 tokens and all four warps share the SwiGLU work.
        const int col = id % 64, up = id / 64;
        uint16_t* out = s->swap[flip][up][col];
        const uint16_t* in = s->swap[flip][up ^ 1][col];
        for (int n = 0; n < 8; ++n) out[n] = bf16_enc(v[up ? n : 8 + n]);
        bar_sync(2, kEpi);
        for (int n = 0; n < 8; ++n) {
          const int tok = c + n + (up ? 8 : 0);
          const float mine = bf16_dec(bf16_enc(v[up ? 8 + n : n])), other = bf16_dec(in[n]);
          const float g = fminf(up ? other : mine, 10.0f), u = clampf(up ? mine : other, 10.0f);
          const float rw = tok < t.rows ? a.row_w[t.row + tok] : 0.0f;
          const float h = bf16_dec(bf16_enc(rw * (g / (1.0f + expf(-g)) * u)));
          float mx = fabsf(h);
          for (int d = 1; d < 32; d *= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
          if (tok >= t.rows) continue;
          const uint8_t code = act_scale_code(mx);
          a.h[int64_t(t.row + tok) * a.p[1].K + t.m * 64 + col] = e4m3_enc(clampf(h * ue8m0_dec(254u - code), 448.0f));
          if (lane == 0) a.h_sf[scale_at(t.mb, tok, (t.m * 64 + col) / 32, a.p[1].K / 128, kAtoms)] = code;
        }
        flip ^= 1;  // the other half may still be reading this buffer
      }
      __syncwarp();
      tc::fence_before();
      if (lane == 0) bar_arrive(&s->tempty[acc]);
    }
  }
  sync_cta();
  if (warp == issuer) { tc::fence_after(); tmem_dealloc(tb, uint32_t(tmem_cols(N))); }
}

}  // namespace kx

namespace ds {
// Cache a second, streaming layout only when it fits after all KV allocations.
// The resident kernel still needs the original mma.sync fragments.
struct StreamWeights {
  kx::TensorMap map;
  uint8_t* sf = nullptr;
};
struct ExpertScratch {
  StreamWeights stream[LAYERS + MTP][2];
  int *rank, *block_off, *expert_off, *done, sms;
  uint8_t *xr, *xr_sf, *h, *h_sf;
  float* row_w;
};

// CTA = one K stage of one output tile. In the up projection stack
// corresponding 64-row halves of gate and value for a single TMA transfer.
__global__ void pack_stream(QW gate, QW value, uint8_t* w, uint8_t* sf, bool up) {
  int tile = blockIdx.x, kk = tile % (gate.kb / 4), out = tile / (gate.kb / 4);
  int lane = threadIdx.x % 32, rg = threadIdx.x / 32;
  const QW q = up && rg >= 4 ? value : gate;
  int group = up ? out * 4 + rg % 4 : out * 8 + rg;
  for (int j = 0; j < 4; ++j) {
    uint2 v = reinterpret_cast<const uint2*>(q.w)[(group * q.kb + kk * 4 + j) * 32 + lane];
    auto dst = reinterpret_cast<uint16_t*>(w + size_t(tile) * 8192)
               + (rg * 16 + lane / 4) * 32 + j * 8 + lane % 4;
    dst[0] = v.x; dst[8 * 32] = v.x >> 16;
    dst[4] = v.y; dst[8 * 32 + 4] = v.y >> 16;
  }
  if (lane < 16) {
    int i = ((group * (q.kb / 8) + kk / 2) * 16 + lane) * 2 + kk % 2;
    *reinterpret_cast<uint32_t*>(sf + size_t(tile) * 512 + tc::sf_atom_word(rg * 16 + lane)) =
        reinterpret_cast<const uint32_t*>(q.s)[i];
  }
}

void init_stream(Rank& R) {
  if (!R.experts || R.local_experts != EXPERTS / 8 || getenv("DS_NO_STREAM_MOE")) return;
  size_t free, total, bytes = 0;
  CK(cudaMemGetInfo(&free, &total));
  for (int l = 0; l < LAYERS + MTP; ++l) if (R.L[l].loaded) {
    int local = l < LAYERS ? EXPERTS / 8 : MTP_EXPERTS / 8;
    bytes += size_t(local) * 3 * DIM * INTER / 32 * 17;
  }
  if (!R.ep.ids && free < bytes + (size_t(4) << 30)) return;
  for (int l = 0; l < LAYERS + MTP; ++l) if (R.L[l].loaded) {
    int local = l < LAYERS ? EXPERTS / 8 : MTP_EXPERTS / 8;
    for (int phase = 0; phase < 2; ++phase) {
      auto& stream = R.experts->stream[l][phase];
      int tiles = local * (phase ? 1 : 2) * (DIM / 128) * (INTER / 128);
      auto w = R.alloc<uint8_t>(size_t(tiles) * 8192);
      stream.sf = R.alloc<uint8_t>(size_t(tiles) * 512);
      pack_stream<<<tiles, 256, 0, R.s>>>(R.L[l].ex[phase], R.L[l].ex[2], w, stream.sf, phase == 0);
      DS_LAUNCHED();
      stream.map = kx::make_map(w, 128, tiles * 128, 64, 128, 128, kx::kMapU4Unpacked);
    }
    // DP has no resident grid. Retire this layer's staging fragments as
    // soon as its TMA copy is packed, rather than keeping two expert sets.
    if (R.ep.ids) {
      for (auto& q : R.L[l].ex) {
        for (void* p : {q.w, q.s}) {
          CK(cudaFreeAsync(p, R.s));
          R.dev.erase(std::find(R.dev.begin(), R.dev.end(), p));
        }
        q = {};
      }
    }
  }
  CK(cudaStreamSynchronize(R.s));
}

void init_experts(Rank& R, int m, int il) {
  if (il % 64 || m > kx::kRouteBlock * kx::kRouteMaxBlocks || getenv("DS_NO_GROUPED")) return;
  auto& a = *(R.experts = new ExpertScratch{});
  CK(cudaDeviceGetAttribute(&a.sms, cudaDevAttrMultiProcessorCount, R.gpu));
  int kp = (il + 127) & ~127;
  size_t rows = (size_t)m * TOPK;
  // The 16-column path handles up to 512 rows; 32-column handles up to 2048 rows.
  size_t tiles = EXPERTS + std::max({std::min<size_t>(rows, 512 * TOPK) / 16,
                                     std::min<size_t>(rows, 2048 * TOPK) / 32, rows / 64}) + 1;
  a.rank = R.alloc<int>(rows);
  a.block_off = R.alloc<int>((m + 127) / 128 * EXPERTS);
  a.expert_off = R.alloc<int>(EXPERTS + 1);
  a.done = R.alloc<int>(1);
  a.xr = R.alloc<uint8_t>(rows * DIM);
  a.xr_sf = R.alloc<uint8_t>(tiles * DIM * 4);
  a.h = R.alloc<uint8_t>(rows * kp);
  a.h_sf = R.alloc<uint8_t>(tiles * kp * 4);
  a.row_w = R.alloc<float>(rows);
  CK(cudaMemsetAsync(a.done, 0, sizeof(int), R.s));
  // When tp=4, pad the last 64 elements of K to a complete 128-wide stage.
  CK(cudaMemsetAsync(a.h, 0, rows * kp, R.s));
  CK(cudaMemsetAsync(a.h_sf, 127, tiles * kp * 4, R.s));
}
void free_experts(ExpertScratch* a) { delete a; }

template <int N, bool Native, int Blocks = 1> void run_grouped(Rank& R, const LayerW& L, int m, int il) {
  using namespace kx;
  auto& b = *R.experts;
  MoeArgs a{};
  a.T = m; a.N = N;
  const int experts = &L >= R.L + LAYERS ? MTP_EXPERTS : EXPERTS;
  const int local = R.local_experts * experts / EXPERTS;
  a.first = R.r * local % experts;
  a.end = a.first + local;
  a.ids = R.ridx; a.w = R.rwt; a.x8 = R.a1; a.x8_sf = R.sa1;
  if (R.ep.ids) {
    a.first = 1;
    a.end = local + 1;
    a.ids = R.ep.ids; a.w = R.ep.weights; a.x8 = R.ep.x; a.x8_sf = R.ep.scales;
  }
  a.xr = b.xr; a.xr_sf = b.xr_sf; a.h = b.h; a.h_sf = b.h_sf;
  a.row_w = b.row_w; a.tokslot = R.tokslot; a.d2 = R.ex;
  a.plan = {b.rank, b.block_off, b.expert_off, b.done, m, TOPK, R.ep.ids ? a.end : EXPERTS};
  const int kp = (il + 127) & ~127;
  auto& up = a.p[0]; auto& down = a.p[1];
  up.w[0] = L.ex[0]; up.w[1] = L.ex[2]; up.K = DIM; up.tiles_m = il / 64;
  down.w[0] = L.ex[1]; down.K = kp; down.tiles_m = DIM / 128;
  up.b_map = make_map(b.xr, DIM, m * TOPK, DIM, 128, N, kMapU8);
  down.b_map = make_map(b.h, kp, m * TOPK, kp, 128, N, kMapU8);
  up.b_sf = b.xr_sf; down.b_sf = b.h_sf;
  if constexpr (Native) {
    const auto* stream = b.stream[&L - R.L];
    for (int i = 0; i < 2; ++i) {
      a.p[i].w_map = stream[i].map;
      a.p[i].w_sf = stream[i].sf;
    }
  }
  PlanArgs pa{a.plan, a.ids};
  route_plan_kernel<<<(m + 127) / 128, 128, sizeof(RouteSmem), R.s>>>(pa);
  scatter_kernel<<<std::min(m, b.sms * 3), DIM / 8, sizeof(Tiles), R.s>>>(a);
  // Clear metadata after its last read and before the return fence. A
  // sender cannot reuse this inbox until all receivers have reached it.
  if (R.ep.ids) CK(cudaMemsetAsync(R.ep.ids, 0, size_t(m) * TOPK * sizeof(int), R.s));
  // Small routed batches stream each expert only once. Shorter TMA
  // pipelines let independent CTAs overlap the weight-load latency.
  constexpr int stages = Blocks == 3 ? 3 : Blocks == 2 ? 4 : stages_of(N);
  constexpr int bytes = MoeSmem<N>::bytes(stages);
  static_assert(bytes * Blocks <= kMaxDynSmem);
  CK(cudaFuncSetAttribute(moe_gemm_kernel<0, N, Native, stages>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  CK(cudaFuncSetAttribute(moe_gemm_kernel<1, N, Native, stages>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  moe_gemm_kernel<0, N, Native, stages><<<b.sms * Blocks, Native ? 192 : kMoeThreads, bytes, R.s>>>(a);
  moe_gemm_kernel<1, N, Native, stages><<<b.sms * Blocks, Native ? 192 : kMoeThreads, bytes, R.s>>>(a);
  DS_LAUNCHED();
}
void grouped_experts(Rank& R, const LayerW& L, int m, int il) {
  if (R.experts->stream[&L - R.L][0].sf) {
    if (R.ep.ids && m <= 512) run_grouped<16, true, 3>(R, L, m, il);
    else if (R.ep.ids && m <= 16384) run_grouped<64, true, 2>(R, L, m, il);
    else if (m <= 512) run_grouped<16, true>(R, L, m, il);
    else if (m < 2048) run_grouped<64, true>(R, L, m, il);
    else run_grouped<128, true>(R, L, m, il);
  } else if (m <= 256) run_grouped<16, false>(R, L, m, il);
  else if (m < 2048) run_grouped<64, false>(R, L, m, il);
  else run_grouped<128, false>(R, L, m, il);
}
}  // namespace ds
