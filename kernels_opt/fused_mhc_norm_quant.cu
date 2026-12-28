// fused_mhc_norm_quant.cu: everything between two sublayers in one pass over the residual stream.
//
//   s'[j] = post[j] * f + sum_i comb[i][j] * s[i]        previous sublayer's output folded into the 4 streams
//   mixes = hc_fn . flat(s') * rsqrt(mean(s'^2) + eps)   -> next pre / post / comb (20 Sinkhorn rounds)
//   u     = sum_j pre[j] * s'[j]                         collapsed with the pre computed one step earlier
//   y     = norm_weight * u * rsqrt(mean(u^2) + eps)     RMSNorm, eps = 1e-20
//   x8    = E4M3 of y with one UE8M0 per 32              the sublayer's FP8 activation
//
// Run separately these are five kernels that read the 4 x 5120 BF16 stream three times and write u and y to memory.
// Here each stream element is read once and written once.
//
// Shape of the launch. The norm and the mixes need sums over all of a token's dims, so a token cannot be cut into
// independent pieces, and hc_fn (24 x 20480 FP32) is too big to stream per token. A cluster of 8 CTAs therefore owns
// 64 tokens, each CTA one eighth of the dims: hc_fn is read once per 64 tokens, u stays in shared memory, and the
// eight partial sums meet through distributed shared memory. Partial sums are always added in rank order over a fixed
// split, so a token's result does not depend on the batch around it.
//
// hc_fn . s' runs on tensor cores without losing the FP32 weights: every weight is split into three BF16 parts whose
// sum is exactly the weight, so the MMA is 64 tokens x (3 * 24) columns with FP32 accumulation.
#include "kx.cuh"
#include "kx_io.h"

namespace kx {

constexpr int kRanks = 8, kTok = 64, kMix = 24, kParts = 3, kCols = kMix * kParts, kThreads = 256;
constexpr float kNormEps = 1e-20f, kHcEps = 1e-6f;

struct MhcArgs {
  const uint16_t *s, *f;      // [T, 4, H], [T, H] or null
  const float* coef;          // [T, 24]
  const float *fn, *base, *scale;  // [24, 4H], [24], [3]
  const uint16_t* norm;       // [H]
  uint16_t *s_out, *y16;      // y16 may be null
  float* coef_out;
  uint8_t *x8, *x8_sf;
  int T, H;
};

DS_HD float rsq(float v) {
#ifdef DS_CPU_EMU
  return 1.0f / sqrtf(v);
#else
  return rsqrtf(v);
#endif
}

// v = a + b + c exactly, each a BF16 value (24 significand bits = 8 + 8 + 8, the lower parts signed).
DS_HD void split3(float v, uint16_t* out) {
  for (int i = 0; i < 3; ++i) {
    out[i] = bf16_enc(v);
    v -= bf16_dec(out[i]);
  }
}

// mixes[24] (already normalized) -> pre[4], post[4], comb[4][4]
DS_HD void sinkhorn(const float* m, const float* scale, const float* base, float* out) {
  for (int j = 0; j < 4; ++j) {
    out[j] = 1.0f / (1.0f + expf(-(m[j] * scale[0] + base[j]))) + kHcEps;
    out[4 + j] = 2.0f / (1.0f + expf(-(m[4 + j] * scale[1] + base[4 + j])));
  }
  float* c = out + 8;
  for (int i = 0; i < 4; ++i) {
    float mx = -1e30f, sum = 0.0f;
    for (int j = 0; j < 4; ++j) { c[i * 4 + j] = m[8 + i * 4 + j] * scale[2] + base[8 + i * 4 + j]; mx = fmaxf(mx, c[i * 4 + j]); }
    for (int j = 0; j < 4; ++j) { c[i * 4 + j] = expf(c[i * 4 + j] - mx); sum += c[i * 4 + j]; }
    for (int j = 0; j < 4; ++j) c[i * 4 + j] = c[i * 4 + j] / sum + kHcEps;
  }
  for (int it = 0; it < 20; ++it) {
    if (it > 0)
      for (int i = 0; i < 4; ++i) {
        const float r = 1.0f / (c[i * 4] + c[i * 4 + 1] + c[i * 4 + 2] + c[i * 4 + 3] + kHcEps);
        for (int j = 0; j < 4; ++j) c[i * 4 + j] *= r;
      }
    for (int j = 0; j < 4; ++j) {
      const float r = 1.0f / (c[j] + c[4 + j] + c[8 + j] + c[12 + j] + kHcEps);
      for (int i = 0; i < 4; ++i) c[i * 4 + j] *= r;
    }
  }
}

DS_HD void unpack8(const uint4& u, float* v) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
  for (int i = 0; i < 4; ++i) { v[2 * i] = u2f(w[i] << 16); v[2 * i + 1] = u2f(w[i] & 0xffff0000u); }
}
DS_D uint4 pack8(const float* v) {
  return make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]), pack_bf16x2(v[4], v[5]), pack_bf16x2(v[6], v[7]));
}

// What one thread needs for one 64-dim step: 16 dims of its token's streams and sublayer output, and 6 x 4 weights.
struct Raw { uint4 s[4][2], f[2], fn[6]; };

struct MhcSmem {  // byte offsets
  static constexpr int kA = 4 * kTok * 128, kB = 4 * kCols * 128;
  static constexpr int a = 0, b = a + 2 * kA, stat = b + 2 * kB, ru = stat + kTok * (kMix + 2) * 4;
  static constexpr int bar = ru + kTok * 4, tmem = bar + 16, u = tmem + 16;
  static constexpr size_t bytes(int H) { return size_t(u) + size_t(kTok) * size_t(H / kRanks) * 2; }
};
static_assert(MhcSmem::bytes(5120) <= kMaxDynSmem, "shared memory");

__global__ void __launch_bounds__(kThreads, 1) mhc_kernel(const __grid_constant__ MhcArgs a) {
  uint8_t* sm = smem_base();
  float* stat = reinterpret_cast<float*>(sm + MhcSmem::stat);
  float* ru = reinterpret_cast<float*>(sm + MhcSmem::ru);
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + MhcSmem::bar);
  uint32_t* tmem = reinterpret_cast<uint32_t*>(sm + MhcSmem::tmem);
  uint16_t* u = reinterpret_cast<uint16_t*>(sm + MhcSmem::u);
  const int id = tid(), warp = id / 32, tok = id / 4, q = id % 4, rank = cta_rank();
  const int DC = a.H / kRanks, d0 = rank * DC, steps = DC / 64;
  const int cluster = cta_id() / kRanks, clusters = num_ctas() / kRanks, tiles = div_up(a.T, kTok);

  if (id == 0) { bar_init(&bar[0], 1); bar_init(&bar[1], 1); bar_init_done(); }
  if (warp == 0) tmem_alloc(tmem, 128);
  __syncwarp();
  tc::fence_before();
  pdl_trigger();
  pdl_wait();
  sync_cta();
  tc::fence_after();
  const uint32_t tb = *tmem;
  uint32_t done[2] = {0, 0};

  for (int tile = cluster; tile < tiles; tile += clusters) {
    const int64_t t = int64_t(tile) * kTok + tok;
    const bool live = t < a.T, post = a.f != nullptr;
    float cf[kMix];
    for (int i = 0; i < kMix; ++i) cf[i] = live ? a.coef[t * kMix + i] : 0.0f;
    float ssx = 0.0f, ssu = 0.0f;

    auto fetch = [&](int st, Raw* r) {
      const int d = d0 + st * 64 + q * 16;
      for (int g = 0; g < 2; ++g) {
        for (int j = 0; j < 4; ++j)
          r->s[j][g] = live ? *reinterpret_cast<const uint4*>(a.s + (t * 4 + j) * a.H + d + g * 8) : make_uint4(0, 0, 0, 0);
        r->f[g] = live && post ? *reinterpret_cast<const uint4*>(a.f + t * a.H + d + g * 8) : make_uint4(0, 0, 0, 0);
      }
      for (int i = 0; i < 6; ++i) {  // weight group e = (stream, mix row, 4 dims)
        const int e = id + i * kThreads, j = e / (kMix * 16), m = e / 16 % kMix, c4 = e % 16;
        r->fn[i] = *reinterpret_cast<const uint4*>(a.fn + int64_t(m) * 4 * a.H + j * a.H + d0 + st * 64 + c4 * 4);
      }
    };

    Raw nxt;
    fetch(0, &nxt);  // each step's loads are issued one step ahead, so the memory latency hides behind the arithmetic
    for (int st = 0; st < steps; ++st) {
      const Raw cur = nxt;
      if (st + 1 < steps) fetch(st + 1, &nxt);
      const int buf = st & 1;
      uint8_t *ta = sm + MhcSmem::a + buf * MhcSmem::kA, *tw = sm + MhcSmem::b + buf * MhcSmem::kB;
      if (st >= 2) bar_wait(&bar[buf], done[buf]++);
      for (int g = 0; g < 2; ++g) {
        const int c = q * 16 + g * 8;
        float r[4][8], f[8], x[4][8], v[8];
        for (int j = 0; j < 4; ++j) unpack8(cur.s[j][g], r[j]);
        unpack8(cur.f[g], f);
        for (int j = 0; j < 4; ++j) {
          uint4 w = cur.s[j][g];
          if (post) {
            for (int i = 0; i < 8; ++i)
              x[j][i] = cf[4 + j] * f[i] + (((cf[8 + j] * r[0][i] + cf[12 + j] * r[1][i]) + cf[16 + j] * r[2][i]) + cf[20 + j] * r[3][i]);
            w = pack8(x[j]);
            if (live) *reinterpret_cast<uint4*>(a.s_out + (t * 4 + j) * a.H + d0 + st * 64 + c) = w;
          }
          unpack8(w, x[j]);  // what the next sublayer sees is the BF16 stream
          for (int i = 0; i < 8; ++i) ssx += x[j][i] * x[j][i];
          *reinterpret_cast<uint4*>(ta + j * (kTok * 128) + tc::swz128(uint32_t(tok * 128 + c * 2))) = w;
        }
        for (int i = 0; i < 8; ++i) v[i] = ((cf[0] * x[0][i] + cf[1] * x[1][i]) + cf[2] * x[2][i]) + cf[3] * x[3][i];
        const uint4 w = pack8(v);
        unpack8(w, v);
        for (int i = 0; i < 8; ++i) ssu += v[i] * v[i];
        *reinterpret_cast<uint4*>(u + tok * DC + st * 64 + c) = w;
      }
      for (int i = 0; i < 6; ++i) {
        const int e = id + i * kThreads, j = e / (kMix * 16), m = e / 16 % kMix, c4 = e % 16;
        const uint32_t w[4] = {cur.fn[i].x, cur.fn[i].y, cur.fn[i].z, cur.fn[i].w};
        uint16_t p[4][3];
        for (int k = 0; k < 4; ++k) split3(u2f(w[k]), p[k]);
        for (int part = 0; part < 3; ++part)
          *reinterpret_cast<uint2*>(tw + j * (kCols * 128) + tc::swz128(uint32_t((part * kMix + m) * 128 + c4 * 8))) =
              make_uint2(uint32_t(p[0][part]) | (uint32_t(p[1][part]) << 16), uint32_t(p[2][part]) | (uint32_t(p[3][part]) << 16));
      }
      fence_async();
      sync_cta();
      if (id == 0) {
        for (int j = 0; j < 4; ++j)
          for (int k = 0; k < 4; ++k)
            mma_bf16(tb, tc::smem_desc(smem_u32(ta) + uint32_t(j * kTok * 128 + k * 32), 0, 1024, tc::kSw128),
                     tc::smem_desc(smem_u32(tw) + uint32_t(j * kCols * 128 + k * 32), 0, 1024, tc::kSw128),
                     tc::idesc_bf16(64, kCols, false), (st | j | k) != 0);
        commit(&bar[buf]);
      }
    }
    for (int b = 0; b < (steps < 2 ? steps : 2); ++b) bar_wait(&bar[b], done[b]++);
    __syncwarp();
    tc::fence_after();
    for (int d = 1; d < 4; d *= 2) { ssx += __shfl_xor_sync(0xffffffffu, ssx, d); ssu += __shfl_xor_sync(0xffffffffu, ssu, d); }
    if (q == 0) { stat[tok * (kMix + 2) + kMix] = ssx; stat[tok * (kMix + 2) + kMix + 1] = ssu; }
    if (warp < 2) {  // tensor-memory lane = token
      float v[80];
      for (int c = 0; c < 80; c += 16) tmem_ld16((uint32_t(warp * 32) << 16) + tb + uint32_t(c), v + c);
      for (int m = 0; m < kMix; ++m) stat[id * (kMix + 2) + m] = v[m] + (v[kMix + m] + v[2 * kMix + m]);
      tc::fence_before();
    }
    sync_cluster();

    // Every CTA needs every token's norm of u; the mixes of 8 tokens each are finished by one CTA.
    if (id < kTok) {
      float s = 0.0f;
      for (int r = 0; r < kRanks; ++r) s += peer(stat, r)[id * (kMix + 2) + kMix + 1];
      ru[id] = rsq(s / float(a.H) + kNormEps);
    }
    sync_cta();
    if (warp == 2) {
      const int64_t tt = int64_t(tile) * kTok + rank * (kTok / kRanks) + (id - 64);
      if (id - 64 < kTok / kRanks && tt < a.T) {
        const int row = int(tt - int64_t(tile) * kTok) * (kMix + 2);
        float m[kMix + 1], out[kMix], sc[3], bs[kMix];
        for (int i = 0; i <= kMix; ++i) m[i] = 0.0f;
        for (int r = 0; r < kRanks; ++r) {
          const float* p = peer(stat, r) + row;
          for (int i = 0; i <= kMix; ++i) m[i] += p[i];
        }
        const float rs = rsq(m[kMix] / float(4 * a.H) + kNormEps);
        for (int i = 0; i < kMix; ++i) { m[i] *= rs; bs[i] = a.base[i]; }
        for (int i = 0; i < 3; ++i) sc[i] = a.scale[i];
        sinkhorn(m, sc, bs, out);
        for (int i = 0; i < kMix; ++i) a.coef_out[tt * kMix + i] = out[i];
      }
    } else {  // norm and FP8 quantization: 4 threads x 8 dims per scale block, 7 warps
      const int w7 = warp < 2 ? warp : warp - 1, blocks = DC / 32, units = kTok * blocks;
      for (int k = w7 * 8 + (id % 32) / 4; k < units; k += 7 * 8) {
        const int r = k / blocks, d = (k % blocks) * 32 + (id % 4) * 8;
        const int64_t tt = int64_t(tile) * kTok + r;
        float v[8], nw[8], mx = 0.0f;
        unpack8(*reinterpret_cast<const uint4*>(u + r * DC + d), v);
        unpack8(*reinterpret_cast<const uint4*>(a.norm + d0 + d), nw);
        for (int i = 0; i < 8; ++i) v[i] = nw[i] * (v[i] * ru[r]);
        const uint4 y = pack8(v);
        unpack8(y, v);
        for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(v[i]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const uint8_t code = act_scale_code(mx);
        const float inv = ue8m0_dec(254u - code);  // the scale is a power of two, so this is an exact division
        uint2 o = make_uint2(0, 0);
        for (int i = 0; i < 4; ++i) {
          o.x |= uint32_t(e4m3_enc(clampf(v[i] * inv, 448.0f))) << (8 * i);
          o.y |= uint32_t(e4m3_enc(clampf(v[4 + i] * inv, 448.0f))) << (8 * i);
        }
        if (tt >= a.T) continue;
        *reinterpret_cast<uint2*>(a.x8 + tt * a.H + d0 + d) = o;
        if (id % 4 == 0) a.x8_sf[tt * (a.H / 32) + (d0 + d) / 32] = code;
        if (a.y16) *reinterpret_cast<uint4*>(a.y16 + tt * a.H + d0 + d) = y;
      }
    }
    sync_cluster();  // the peers have finished reading stat
    tc::fence_after();
  }
  if (warp == 0) { tc::fence_after(); tmem_dealloc(tb, 128); }
}
}  // namespace kx

namespace {
kx::Timer g_t;
int g_clusters = 16;

int32_t init(uint64_t, int32_t device, uint32_t) {
  cudaSetDevice(device);
  g_t.init();
#ifdef DS_CPU_EMU
  g_clusters = 3;
#else
  // As many clusters as can be resident together: more would only queue behind the persistent ones.
  static const cudaError_t e = kx::ensure_smem(kx::mhc_kernel, kx::MhcSmem::bytes(5120));
  if (e != cudaSuccess) return DS_ERR_CUDA;
  cudaLaunchAttribute at;
  at.id = cudaLaunchAttributeClusterDimension;
  at.val.clusterDim.x = kx::kRanks; at.val.clusterDim.y = 1; at.val.clusterDim.z = 1;
  cudaLaunchConfig_t c{};
  c.gridDim = dim3(kx::kRanks); c.blockDim = dim3(kx::kThreads); c.dynamicSmemBytes = kx::MhcSmem::bytes(5120);
  c.attrs = &at; c.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, kx::mhc_kernel, &c) == cudaSuccess && n > 0) g_clusters = n;
#endif
  g_clusters = kx::env_int("DS_MHC_CLUSTERS", g_clusters);
  return ds::cuda_status("fused_mhc init");
}

int32_t run(const DsBatchPlan* p, const DsLayerSpec* l, const DsWeightHandle* w, int32_t nw, void*, size_t, DsKernelMetrics* m) {
  if (!ds::plan_ok(p) || !l) return DS_ERR_BAD_PLAN;
  const cudaStream_t st = kx::stream_of(p);
  const bool ffn = ds::find_weight(w, nw, KX_IO_HC_IS_FFN) != nullptr;
  kx::MhcArgs a{};
  a.T = int(p->num_tokens); a.H = int(l->hidden_size);
  a.s = ds::find_ptr<uint16_t>(w, nw, KX_IO_HC_STREAM);
  a.f = ds::find_ptr<uint16_t>(w, nw, KX_IO_HC_SUBLAYER);
  a.coef = ds::find_ptr<float>(w, nw, KX_IO_HC_COEF_IN);
  a.fn = ds::find_ptr<float>(w, nw, ffn ? DS_TENSOR_HC_FFN_FN : DS_TENSOR_HC_ATTN_FN);
  a.base = ds::find_ptr<float>(w, nw, ffn ? DS_TENSOR_HC_FFN_BASE : DS_TENSOR_HC_ATTN_BASE);
  a.scale = ds::find_ptr<float>(w, nw, ffn ? DS_TENSOR_HC_FFN_SCALE : DS_TENSOR_HC_ATTN_SCALE);
  a.norm = ds::find_ptr<uint16_t>(w, nw, ffn ? DS_TENSOR_FFN_NORM : DS_TENSOR_ATTN_NORM);
  a.s_out = ds::find_ptr<uint16_t>(w, nw, KX_IO_HC_STREAM_OUT);
  a.coef_out = ds::find_ptr<float>(w, nw, KX_IO_HC_COEF_OUT);
  a.x8 = ds::find_ptr<uint8_t>(w, nw, KX_IO_HC_X8);
  a.x8_sf = ds::find_ptr<uint8_t>(w, nw, KX_IO_HC_X8_SCALE);
  a.y16 = ds::find_ptr<uint16_t>(w, nw, KX_IO_HC_X16);
  if (!a.s || !a.coef || !a.fn || !a.base || !a.scale || !a.norm || !a.coef_out || !a.x8 || !a.x8_sf || (a.f && !a.s_out))
    return DS_ERR_MISSING_WEIGHT;
  // Clusters read a tile's coefficients while others write theirs: in and out must be different buffers.
  if (a.T <= 0 || a.H % (kx::kRanks * 64) || a.H > 5120 || a.coef == a.coef_out) return DS_ERR_BAD_PLAN;
  const int tiles = kx::div_up(a.T, kx::kTok), clusters = tiles < g_clusters ? tiles : g_clusters;
  if (m) g_t.start(st);
  int rc = 0;
  KX_LAUNCH(rc, st, clusters * kx::kRanks, kx::kThreads, kx::kRanks, kx::MhcSmem::bytes(a.H), true, (a), kx::mhc_kernel);
  if (rc != 0) { std::fprintf(stderr, "[fused_mhc] launch failed: %d\n", rc); return DS_ERR_CUDA; }
  if (m) {
    const uint64_t T = uint64_t(a.T), H = uint64_t(a.H);
    const uint64_t bytes = T * (H * 8 + (a.f ? H * 2 + H * 8 : 0) + H + H / 32 + (a.y16 ? H * 2 : 0) + 2 * 96) + 24 * 4 * H * 4;
    const uint64_t mma = 2 * T * uint64_t(kx::kCols) * 4 * H;
    kx::fill_metrics(m, g_t.stop_us(st), bytes, mma, double(mma) / kx::kBf16);
  }
  return ds::cuda_status("fused_mhc run");
}
void teardown() { g_t.destroy(); }

const DsKernelPluginVTable kVTable = {DS_KERNEL_PLUGIN_MAGIC, DS_KERNEL_ABI_VERSION, KX_KERNEL_MHC_NORM_QUANT,
                                      sizeof(DsKernelPluginVTable), "fused_mhc_norm_quant", DS_TARGET, ds_build_id, init, run, teardown};
}  // namespace

extern "C" DS_PLUGIN_EXPORT const DsKernelPluginVTable* ds_kernel_plugin_get_vtable(void) { return &kVTable; }
