// Attention over a sliding window plus selected compressed positions, and the caches behind it.
#include "select.h"
#include "step.h"

namespace ds {

// ---- sliding-window KV: norm, RoPE, FP8 round trip, ring write ----
__global__ void kv_post_kernel(const bf16* kv, const bf16* w, const SeqTok* st, const float2* rt, bf16* win, int ring, int stride) {
  __shared__ float buf[HD], red[8];
  const int t = blockIdx.x;
  const SeqTok q = st[t];
  if (q.offset < 0) return;
  float ss = 0;
  for (int i = threadIdx.x; i < HD; i += blockDim.x) {
    float v = b2f(kv[(size_t)t * stride + i]);
    buf[i] = v;
    ss += v * v;
  }
  __syncthreads();
  norm_buf(buf, red, HD, ss, w);
  if (threadIdx.x < RD / 2) {
    int i = HD - RD + threadIdx.x * 2;
    rope(buf[i], buf[i + 1], rt[(size_t)q.pos * (RD / 2) + threadIdx.x]);
  }
  __syncthreads();
  if (threadIdx.x < HD / 32) fake_fp8(buf + threadIdx.x * 32);
  __syncthreads();
  // A zero ring stores the normalized noise rows in place. They are
  // visible to the other draft positions but never enter the target cache.
  bf16* out = win + (ring ? (size_t)q.seq * ring + q.pos % ring : size_t(t)) * HD;
  for (int i = threadIdx.x; i < HD; i += blockDim.x) out[i] = f2b(buf[i]);
}
void kv_post(const bf16* kv, const bf16* w, const SeqTok* st, int m, RopeTab rt, bf16* win, int ring, cudaStream_t s, int stride) {
  kv_post_kernel<<<m, 256, 0, s>>>(kv, w, st, rt.t, win, ring, stride);
  DS_LAUNCHED();
}

// ---- attention ----
// One block per token, four warps per 16 heads. KV positions go through shared memory 64 at a time
// with a running softmax maximum.
template <int HG>
struct AttnSmem {
  bf16 qs[HG * 16][HD + 8];
  bf16 kv[2][64][HD + 8];
  float sc[HG * 16][64 + 8];
  bool ok[2][64];
  uint64_t ready[2];
};
template <int HG>
__global__ __launch_bounds__(128 * HG) void attn_kernel(AttnArgs a) {
  constexpr int HL = HG * 16, B = 64;
  // Short DP batches have fewer rows than SMs. Split on complete head
  // groups so each softmax sees exactly the same KV tiles in the same order.
  const int base = blockIdx.y * HL;
  a.q += base * HD;
  a.sink += base;
  a.a += size_t(base) * HD * a.m;
  a.sa += size_t(base) * HD * a.m / 32;
  a.hl = min(HL, a.hl);
  extern __shared__ __align__(16) char smem[];
  auto& sh = *(AttnSmem<HG>*)smem;
  auto& qs = sh.qs;
  auto& sc = sh.sc;
  const int t = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
  const int lane = tid & 31, warp = (tid >> 5) & 3, hg = tid >> 7, r = lane >> 2, q = lane & 3;
  const SeqTok st = a.st[t];
  const float2* rt = a.rope + (size_t)st.pos * (RD / 2);
  {
    const uint4* src = (const uint4*)(a.q + (size_t)t * a.q_stride);
    for (int i = tid; i < HL * HD / 8; i += nt) ((uint4*)qs[i / (HD / 8)])[i % (HD / 8)] = i < a.hl * HD / 8 ? src[i] : uint4{};
    __syncthreads();
    for (int i = tid; i < HL * RD / 2; i += nt) {
      int h = i / (RD / 2), p = i % (RD / 2);
      float x = b2f(qs[h][HD - RD + 2 * p]), y = b2f(qs[h][HD - RD + 2 * p + 1]);
      rope(x, y, rt[p]);
      qs[h][HD - RD + 2 * p] = f2b(x), qs[h][HD - RD + 2 * p + 1] = f2b(y);
    }
  }
  const int visible = a.comp ? (st.pos + 1) / a.ratio : 0;
  const int ncomp = a.noise ? DRAFT : min(visible, IDX_TOPK);
  // Visible positions are packed, window first, as the reference does. Block boundaries matter: the
  // probabilities are rounded to bf16 relative to each block's running maximum.
  const int end = a.noise ? st.pos - st.offset : st.pos + 1;
  const int nwin = min(end, WIN);
  const int blocks = (nwin + ncomp + B - 1) / B;
  const float scale = 1.f / sqrtf((float)HD);
  const bf16 *win = a.win + (size_t)st.seq * a.ring * HD, *comp = a.comp + (size_t)st.seq * a.clen * HD;
  float acc[16][4], mx[2] = {-1e30f, -1e30f}, sum[2] = {0, 0};
  for (auto& x : acc) x[0] = x[1] = x[2] = x[3] = 0;

  // One bulk transaction per gathered KV row. Each lane arrives on
  // its stage's barrier with the exact byte count of its own transaction.
  if (tid < 2) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 64;" ::
                 "r"(uint32_t(__cvta_generic_to_shared(&sh.ready[tid]))) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  auto prefetch = [&](int blk) {
    if (tid >= B) return;
    const int stage = blk & 1, n = blk * B + tid;
    const bf16* src = nullptr;
    if (n < nwin) {
      src = win + (size_t)((end - nwin + n) % a.ring) * HD;
    } else if (a.noise && n - nwin < ncomp) {
      src = a.noise + size_t(t - st.offset + n - nwin) * HD;
    } else if (n - nwin < ncomp) {
      int c = a.topk ? a.topk[(size_t)t * IDX_TOPK + n - nwin] : n - nwin;
      if (c >= 0) src = comp + (size_t)c * HD;
    }
    sh.ok[stage][tid] = src != nullptr;
    if (!src) src = a.noise ? a.noise : win + (size_t)(st.pos % a.ring) * HD;
    uint32_t bar = __cvta_generic_to_shared(&sh.ready[stage]);
    uint32_t dst = __cvta_generic_to_shared(sh.kv[stage][tid]);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 1024;\n"
                 "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%1], [%2], 1024, [%0];"
                 :: "r"(bar), "r"(dst), "l"(src) : "memory");
  };
  prefetch(0);
  for (int blk = 0; blk < blocks; ++blk) {
    if (blk + 1 < blocks) prefetch(blk + 1);
    auto& kv = sh.kv[blk & 1];
    auto& ok = sh.ok[blk & 1];
    uint32_t bar = __cvta_generic_to_shared(&sh.ready[blk & 1]), done;
    do {
      asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;"
                   "selp.u32 %0, 1, 0, p; }"
                   : "=r"(done) : "r"(bar), "r"((blk >> 1) & 1) : "memory");
    } while (!done);
    {
      float c[2][4] = {};
#pragma unroll
      for (int k = 0; k < HD; k += 16) {
        uint32_t fa[4], fb[4];
        auto* qa = &qs[hg * 16 + lane % 16][k + lane / 16 * 8];
        auto* kb = &kv[warp * 16 + lane % 8 + lane / 16 * 8][k + (lane / 8 % 2) * 8];
        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(fa[0]), "=r"(fa[1]), "=r"(fa[2]), "=r"(fa[3]) : "r"(uint32_t(__cvta_generic_to_shared(qa))));
        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(fb[0]), "=r"(fb[1]), "=r"(fb[2]), "=r"(fb[3]) : "r"(uint32_t(__cvta_generic_to_shared(kb))));
        mma_bf16(c[0], fa, fb);
        mma_bf16(c[1], fa, fb + 2);
      }
      for (int u = 0; u < 2; ++u)
        for (int i = 0; i < 4; ++i) {
          int col = (warp * 2 + u) * 8 + q * 2 + (i & 1);
          sc[hg * 16 + r + (i >> 1) * 8][col] = ok[col] ? c[u][i] * scale : -INFINITY;
        }
    }
    __syncthreads();
    float p[8][4], nm[2] = {mx[0], mx[1]};
    for (int n = 0; n < 8; ++n)
      for (int i = 0; i < 4; ++i) {
        p[n][i] = sc[hg * 16 + r + (i >> 1) * 8][n * 8 + q * 2 + (i & 1)];
        nm[i >> 1] = fmaxf(nm[i >> 1], p[n][i]);
      }
    for (int h = 0; h < 2; ++h) {
      nm[h] = fmaxf(nm[h], __shfl_xor_sync(~0u, nm[h], 1));
      nm[h] = fmaxf(nm[h], __shfl_xor_sync(~0u, nm[h], 2));
      float f = __expf(mx[h] - nm[h]), add = 0;
      for (int n = 0; n < 8; ++n)
        for (int i = h * 2; i < h * 2 + 2; ++i) add += p[n][i] = __expf(p[n][i] - nm[h]);
      add += __shfl_xor_sync(~0u, add, 1);
      add += __shfl_xor_sync(~0u, add, 2);
      sum[h] = sum[h] * f + add;
      for (auto& x : acc) x[h * 2] *= f, x[h * 2 + 1] *= f;
      mx[h] = nm[h];
    }
    for (int k = 0; k < 4; ++k) {
      uint32_t fa[4] = {pack_b(p[2 * k][0], p[2 * k][1]), pack_b(p[2 * k][2], p[2 * k][3]),
                        pack_b(p[2 * k + 1][0], p[2 * k + 1][1]), pack_b(p[2 * k + 1][2], p[2 * k + 1][3])};
      // Transpose two 16x8 value tiles directly into B fragments. The
      // eight-element skew makes each eight-row shared load conflict free.
#pragma unroll
      for (int d = 0; d < 16; d += 2) {
        const bf16* src = &kv[k * 16 + lane % 16][warp * 128 + d * 8 + lane / 16 * 8];
        uint32_t fb[4];
        asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(fb[0]), "=r"(fb[1]), "=r"(fb[2]), "=r"(fb[3])
            : "r"(uint32_t(__cvta_generic_to_shared(src))));
        mma_bf16(acc[d], fa, fb);
        mma_bf16(acc[d + 1], fa, fb + 2);
      }
    }
    __syncthreads();
  }
  for (int h = 0; h < 2; ++h) sum[h] += expf(a.sink[min(a.hl - 1, hg * 16 + r + h * 8)] - mx[h]);
  for (int d = 0; d < 16; ++d)
    for (int i = 0; i < 4; ++i)
      qs[hg * 16 + r + (i >> 1) * 8][warp * 128 + d * 8 + q * 2 + (i & 1)] = f2b(acc[d][i] / sum[i >> 1]);
  __syncthreads();
  for (int i = tid; i < HL * RD / 2; i += nt) {
    int h = i / (RD / 2), p = i % (RD / 2);
    float x = b2f(qs[h][HD - RD + 2 * p]), y = b2f(qs[h][HD - RD + 2 * p + 1]);
    rope_inv(x, y, rt[p]);
    qs[h][HD - RD + 2 * p] = f2b(x), qs[h][HD - RD + 2 * p + 1] = f2b(y);
  }
  __syncthreads();
  constexpr int KB = 8 * HD / 32;  // one output group = 8 heads
  for (int i = tid; i < a.hl * HD / 32; i += nt) {
    float v[32];
    const bf16* src = qs[i / (HD / 32)] + i % (HD / 32) * 32;
    for (int e = 0; e < 32; ++e) v[e] = b2f(src[e]);
    size_t row = (size_t)(i / KB) * a.m + t;
    a.sa[row * KB + i % KB] = quant32(v, a.a + (row * KB + i % KB) * 32);
  }
}
template <int HG>
static void attn_launch(const AttnArgs& a, cudaStream_t s) {
  CK(cudaFuncSetAttribute(attn_kernel<HG>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(AttnSmem<HG>)));
  const int groups = (a.hl + 16 * HG - 1) / (16 * HG);
  attn_kernel<HG><<<dim3(a.m, groups), 128 * HG, sizeof(AttnSmem<HG>), s>>>(a);
  DS_LAUNCHED();
}
void attention(const AttnArgs& a, cudaStream_t s, bool split_heads) {
  if (split_heads && a.hl == 64 && a.m <= 37) attn_launch<1>(a, s);
  else if (split_heads && a.hl == 64 && a.m <= 74) attn_launch<2>(a, s);
  else if (a.hl == 64) attn_launch<4>(a, s);
  else if (a.hl == 32) attn_launch<2>(a, s);
  else if (a.hl == 16 || a.hl == 8) attn_launch<1>(a, s);
  else throw std::runtime_error("attention: unsupported head count per GPU");
}

// ---- compressed KV and index keys ----
__global__ void compress_kernel(CompArgs c) {
  __shared__ float buf[HD], key[IDX_D], red[8];
  const int t = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
  const SeqTok st = c.st[t];
  if (st.offset < 0) return;
  if ((st.pos + 1) % c.ratio) return;
  const int group = st.pos / c.ratio;
  const float2* rt = c.rope + (size_t)group * c.ratio * (RD / 2);
  const float *kv1 = c.kv + (size_t)t * HD, *sc1 = nullptr, *kv0 = nullptr, *sc0 = nullptr;
  if (c.ratio == 2) {
    sc1 = c.score + (size_t)t * HD;
    if (t > 0 && c.st[t - 1].seq == st.seq && c.st[t - 1].pos == st.pos - 1) {
      kv0 = kv1 - HD, sc0 = sc1 - HD;
    } else {
      kv0 = c.state + (size_t)st.seq * 2 * HD, sc0 = kv0 + HD;
    }
  }
  float ss = 0;
  for (int i = tid; i < HD; i += nt) {
    float v = kv1[i];
    if (c.ratio == 2) {
      float m = fmaxf(sc0[i], sc1[i]), a = expf(sc0[i] - m), b = expf(sc1[i] - m);
      v = kv0[i] * (a / (a + b)) + v * (b / (a + b));
    }
    buf[i] = v = rb(v);
    ss += v * v;
  }
  __syncthreads();
  norm_buf(buf, red, HD, ss, c.norm);

  // index key, from the latent before RoPE; one warp per 16 outputs
  const int warp = tid >> 5, lane = tid & 31;
  for (int n = warp; n < IDX_D; n += nt >> 5) {
    float v = 0;
    for (int i = lane; i < HD; i += 32) v += b2f(c.wk[(size_t)n * HD + i]) * buf[i];
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(~0u, v, o);
    if (lane == 0) key[n] = rb(v);
  }
  __syncthreads();
  ss = 0;
  for (int i = tid; i < IDX_D; i += nt) ss += key[i] * key[i];
  norm_buf(key, red, IDX_D, ss, c.knorm);
  if (tid < RD / 2) {
    rope(key[IDX_D - RD + 2 * tid], key[IDX_D - RD + 2 * tid + 1], rt[tid]);
    rope(buf[HD - RD + 2 * tid], buf[HD - RD + 2 * tid + 1], rt[tid]);
  }
  __syncthreads();
  if (tid < IDX_D / 32) fake_fp4_e8(key + tid * 32);
  if (tid >= 32 && tid < 32 + HD / 16) fake_fp4_e4m3(buf + (tid - 32) * 16);
  __syncthreads();
  bf16* ko = c.keys + ((size_t)st.seq * c.clen + group) * IDX_D;
  bf16* vo = c.comp + ((size_t)st.seq * c.clen + group) * HD;
  for (int i = tid; i < IDX_D; i += nt) ko[i] = f2b(key[i]);
  for (int i = tid; i < HD; i += nt) vo[i] = f2b(buf[i]);
}
// Keep the last token of each sequence for a group completed by the next call.
__global__ void comp_state_kernel(CompArgs c) {
  const int t = blockIdx.x;
  const SeqTok st = c.st[t];
  if (st.offset < 0) return;
  if (!c.shadow && t + 1 < c.m && c.st[t + 1].seq == st.seq) return;
  float* out = c.state + (size_t)st.seq * 2 * HD;
  // The input at offset zero is committed. Later halves are promoted
  // by speculate() only if that exact input arrives on a future call.
  if (c.shadow && st.offset)
    out = c.shadow + (size_t(st.seq) * DRAFT + st.offset - 1) * 3 * 2 * HD;
  for (int i = threadIdx.x; i < HD; i += blockDim.x)
    out[i] = c.kv[(size_t)t * HD + i], out[HD + i] = c.score[(size_t)t * HD + i];
}
void compress(const CompArgs& c, cudaStream_t s) {
  compress_kernel<<<c.m, 256, 0, s>>>(c);
  if (c.ratio == 2) comp_state_kernel<<<c.m, 256, 0, s>>>(c);
  DS_LAUNCHED();
}

// ---- index: score every compressed position, keep the best IDX_TOPK ----
constexpr int SEG = 2048;
__global__ void index_score_kernel(IndexArgs a) {
  __shared__ bf16 qb[IDX_H][IDX_D + 8];
  const int t = blockIdx.y, tid = threadIdx.x, nt = blockDim.x;
  const SeqTok st = a.st[t];
  const int len = (st.pos + 1) / a.ratio, begin = blockIdx.x * SEG;
  if (begin >= len) return;
  const float2* rt = a.rope + (size_t)st.pos * (RD / 2);
  // Two lanes per FP4 scale. Keep the RoPE and round trip in registers.
  const int h = tid / 8, d = tid % 8 * 16;
  const bf16* src = a.q + (size_t)t * a.q_stride + h * IDX_D + d;
  float x[16], peak = 6.f * 0x1p-126f;
#pragma unroll
  for (int i = 0; i < 16; i += 2) {
    x[i] = b2f(src[i]);
    x[i + 1] = b2f(src[i + 1]);
    if (d >= IDX_D - RD) rope(x[i], x[i + 1], rt[(d + i - IDX_D + RD) / 2]);
    peak = fmaxf(peak, fmaxf(fabsf(x[i]), fabsf(x[i + 1])));
  }
  peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, 1));
  float scale = fmaxf(0x1p-126f, e8(ceil_exp(peak * (float)(1.0 / 6.0))));
#pragma unroll
  for (int i = 0; i < 16; ++i) qb[h][d + i] = f2b(to_e2m1(x[i] / scale) * scale);
  __syncthreads();
  const int lane = tid & 31, r = lane >> 2, c = lane & 3;
  const bf16* keys = a.keys + (size_t)st.seq * a.clen * IDX_D;
  const float* wp = a.wproj + (size_t)t * IDX_H;
  const float ws = 1.f / sqrtf((float)IDX_D) / sqrtf((float)IDX_H);
  // Each warp reuses a query for every eight-key strip of this segment.
  // Give both operands the same permutation inside each 16-wide MMA
  // so each lane can fetch four adjacent BF16 key values in one load.
  uint32_t fa[8][2][4];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int k0 = k * 16 + c * 4;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const auto* qg = qb + g * 16;
      fa[k][g][0] = *(const uint32_t*)&qg[r][k0];
      fa[k][g][1] = *(const uint32_t*)&qg[r + 8][k0];
      fa[k][g][2] = *(const uint32_t*)&qg[r][k0 + 2];
      fa[k][g][3] = *(const uint32_t*)&qg[r + 8][k0 + 2];
    }
  }
  for (int j = begin + (tid >> 5) * 8; j < min(len, begin + SEG); j += (nt >> 5) * 8) {
    float acc[2][4] = {};
    const bf16* kr = keys + (size_t)min(j + r, len - 1) * IDX_D;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int k0 = k * 16 + c * 4;
      uint2 key = *(const uint2*)&kr[k0];
      uint32_t fb[2] = {key.x, key.y};
      mma_bf16(acc[0], fa[k][0], fb);
      mma_bf16(acc[1], fa[k][1], fb);
    }
    float v[2] = {0, 0};
    for (int g = 0; g < 2; ++g)
      for (int i = 0; i < 4; ++i)
        v[i & 1] += fmaxf(acc[g][i], 0.f) * rb(wp[g * 16 + r + (i >> 1) * 8] * ws);
    for (int o = 4; o < 32; o <<= 1) v[0] += __shfl_xor_sync(~0u, v[0], o), v[1] += __shfl_xor_sync(~0u, v[1], o);
    if (lane < 4)
      for (int i = 0; i < 2; ++i)
        if (j + c * 2 + i < len) a.scores[(size_t)t * a.smax + j + c * 2 + i] = v[i];
  }
}

__global__ void index_select_kernel(IndexArgs a) {
  __shared__ uint32_t hist[256];
  __shared__ int cnt[256], eqs[256];
  index_select(a, blockIdx.x, hist, cnt, eqs);
}
void index_topk(const IndexArgs& a, cudaStream_t s) {
  index_score_kernel<<<dim3((a.smax + SEG - 1) / SEG, a.m), 256, 0, s>>>(a);
  index_select_kernel<<<a.m, 256, 0, s>>>(a);
  DS_LAUNCHED();
}

}  // namespace ds
