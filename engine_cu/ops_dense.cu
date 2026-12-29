// Quantised and bf16 matrix products, norms, hyper-connections and the cross-GPU reduction.
#include "common.h"
#include <algorithm>
#include <cstring>

namespace ds {

// ---- quantised product ----
// One warp computes 16 outputs for G groups of 8 slots, reading each weight fragment once.
template <bool FP4>
DEV void load_w(const uint8_t* p, uint32_t* a) {
  if constexpr (FP4) {
    uint2 v = *(const uint2*)p;
    a[0] = fp4_to_fp8(v.x), a[1] = fp4_to_fp8(v.x >> 16);
    a[2] = fp4_to_fp8(v.y), a[3] = fp4_to_fp8(v.y >> 16);
  } else {
    uint4 v = *(const uint4*)p;
    a[0] = v.x, a[1] = v.y, a[2] = v.z, a[3] = v.w;
  }
}

template <bool FP4, int G, bool F32>
__global__ __launch_bounds__(256) void mm_kernel(const MMJob* jobs, const int* offs, int njobs, MMJob j, int total) {
  const int lane = threadIdx.x & 31;
  int it = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (it >= total) return;
  if (jobs) {
    int lo = 0, hi = njobs - 1;  // last job with offs <= it
    while (lo < hi) {
      int mid = (lo + hi + 1) >> 1;
      if (offs[mid] <= it) lo = mid; else hi = mid - 1;
    }
    j = jobs[lo];
    it -= offs[lo];
  }
  const int ngg = (j.slots + 8 * G - 1) / (8 * G);
  const int rg = it / ngg, slot0 = (it % ngg) * 8 * G;
  constexpr int WB = FP4 ? 8 : 16;
  const int r = lane >> 2, q = lane & 3, c0 = q * 2;
  const uint8_t* wp = j.w + (size_t)rg * j.kb * 32 * WB + lane * WB;
  const uint8_t* sp = j.s + (size_t)rg * pad8(j.kb) * 16;
  const uint8_t *ap[G], *s0[G], *s1[G];
  uint32_t mask[G];
  float acc[G][4];
  for (int g = 0; g < G; ++g) {
    auto row = [&](int slot) { return slot < j.slots ? (j.col ? j.col[slot] : slot) : -1; };
    int rb_ = row(slot0 + g * 8 + r), r0 = row(slot0 + g * 8 + c0), r1 = row(slot0 + g * 8 + c0 + 1);
    mask[g] = rb_ >= 0 ? ~0u : 0u;
    ap[g] = j.a + (size_t)max(rb_, 0) * j.kb * 32 + q * 8;
    s0[g] = j.sa + (size_t)max(r0, 0) * pad8(j.kb);
    s1[g] = j.sa + (size_t)max(r1, 0) * pad8(j.kb);
    acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0;
  }
  for (int kb = 0; kb < j.kb; kb += 8) {
    const uint8_t* sq = sp + kb * 16;
    uint2 sw0 = *(const uint2*)(sq + r * 8), sw1 = *(const uint2*)(sq + (r + 8) * 8);
    uint2 sa0[G], sa1[G];
    for (int g = 0; g < G; ++g) sa0[g] = *(const uint2*)(s0[g] + kb), sa1[g] = *(const uint2*)(s1[g] + kb);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int left = j.kb - kb - h * 4;
      if (left <= 0) break;
      uint32_t a[4][4], b[4][G][2];
      if (left >= 4) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          load_w<FP4>(wp + (size_t)(kb + h * 4 + u) * 32 * WB, a[u]);
#pragma unroll
          for (int g = 0; g < G; ++g) {
            uint2 v = *(const uint2*)(ap[g] + (kb + h * 4 + u) * 32);
            b[u][g][0] = v.x & mask[g], b[u][g][1] = v.y & mask[g];
          }
        }
      } else {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          if (u < left) {
            load_w<FP4>(wp + (size_t)(kb + h * 4 + u) * 32 * WB, a[u]);
            for (int g = 0; g < G; ++g) {
              uint2 v = *(const uint2*)(ap[g] + (kb + h * 4 + u) * 32);
              b[u][g][0] = v.x & mask[g], b[u][g][1] = v.y & mask[g];
            }
          } else {
            a[u][0] = a[u][1] = a[u][2] = a[u][3] = 0;
            for (int g = 0; g < G; ++g) b[u][g][0] = b[u][g][1] = 0;
          }
        }
      }
      uint32_t w0 = h ? sw0.y : sw0.x, w1 = h ? sw1.y : sw1.x;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float e0 = e8(w0 >> (8 * u)), e1 = e8(w1 >> (8 * u));
#pragma unroll
        for (int g = 0; g < G; ++g) {
          float c[4] = {0, 0, 0, 0};
          mma_fp8(c, a[u], b[u][g]);
          float x0 = e8((h ? sa0[g].y : sa0[g].x) >> (8 * u)), x1 = e8((h ? sa1[g].y : sa1[g].x) >> (8 * u));
          acc[g][0] += c[0] * (e0 * x0);
          acc[g][1] += c[1] * (e0 * x1);
          acc[g][2] += c[2] * (e1 * x0);
          acc[g][3] += c[3] * (e1 * x1);
        }
      }
    }
  }
  for (int g = 0; g < G; ++g)
    for (int i = 0; i < 4; ++i) {
      int slot = slot0 + g * 8 + c0 + (i & 1), n = rg * 16 + r + (i >> 1) * 8;
      if (slot >= j.slots) continue;
      size_t at = (size_t)slot * j.stride + n;
      if constexpr (F32) ((float*)j.out)[at] = acc[g][i];
      else ((bf16*)j.out)[at] = f2b(acc[g][i]);
    }
}

template <bool FP4, bool F32>
static void mm_launch(int g, const MMJob* jobs, const int* offs, int n, const MMJob& j, int total, cudaStream_t s) {
  if (total == 0) return;
  if (g == 1) mm_kernel<FP4, 1, F32><<<(total + 7) / 8, 256, 0, s>>>(jobs, offs, n, j, total);
  else mm_kernel<FP4, 4, F32><<<(total + 7) / 8, 256, 0, s>>>(jobs, offs, n, j, total);
  DS_LAUNCHED();
}
static void mm_pick(bool fp4, bool f32, int g, const MMJob* jobs, const int* offs, int n, const MMJob& j, int total,
                    cudaStream_t s) {
  if (fp4 && f32) mm_launch<true, true>(g, jobs, offs, n, j, total, s);
  else if (fp4) mm_launch<true, false>(g, jobs, offs, n, j, total, s);
  else if (f32) mm_launch<false, true>(g, jobs, offs, n, j, total, s);
  else mm_launch<false, false>(g, jobs, offs, n, j, total, s);
}

void mm_run(bool fp4, bool f32, const MMJob* jobs, int n, MMJob* djobs, int* doffs, MMJob* pj, int* po,
            cudaStream_t s) {
  if (n == 0) return;
  long slots = 0;
  for (int i = 0; i < n; ++i) slots += jobs[i].slots;
  int g = slots > 8L * n ? 4 : 1, total = 0;
  for (int i = 0; i < n; ++i) {
    pj[i] = jobs[i];
    po[i] = total;
    total += jobs[i].n16 * ((jobs[i].slots + 8 * g - 1) / (8 * g));
  }
  CK(cudaMemcpyAsync(djobs, pj, n * sizeof(MMJob), cudaMemcpyHostToDevice, s));
  CK(cudaMemcpyAsync(doffs, po, n * sizeof(int), cudaMemcpyHostToDevice, s));
  mm_pick(fp4, f32, g, djobs, doffs, n, jobs[0], total, s);
}
void mm_dense(bool f32, const MMJob& j, cudaStream_t s) {
  int g = j.slots > 8 ? 4 : 1;
  mm_pick(false, f32, g, nullptr, nullptr, 0, j, j.n16 * ((j.slots + 8 * g - 1) / (8 * g)), s);
}

// ---- input quantisation ----
__global__ void quant_kernel(const bf16* x, int k, int kb, uint8_t* a, uint8_t* sa, size_t total) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  size_t row = i / kb;
  int b = i % kb;
  float v[32];
  for (int j = 0; j < 4; ++j) {
    uint4 u = ((const uint4*)(x + row * k + b * 32))[j];
    uint32_t w[4] = {u.x, u.y, u.z, u.w};
    for (int e = 0; e < 4; ++e) v[j * 8 + e * 2] = lo_f(w[e]), v[j * 8 + e * 2 + 1] = hi_f(w[e]);
  }
  sa[row * pad8(kb) + b] = quant32(v, a + (row * kb + b) * 32);
}
void quant_rows(const bf16* x, int m, int k, uint8_t* a, uint8_t* sa, cudaStream_t s) {
  size_t total = (size_t)m * (k / 32);
  quant_kernel<<<(total + 255) / 256, 256, 0, s>>>(x, k, k / 32, a, sa, total);
  DS_LAUNCHED();
}

// ---- bf16 weights, fp32 arithmetic ----
// Grid: x = groups of FMM_ROWS output rows, y = input rows. One warp per output row.
constexpr int FMM_ROWS = 48;
__global__ void fmm_kernel(const bf16* x, int k, const bf16* w, int n, float* out, bool round) {
  extern __shared__ float xs[];
  const int t = blockIdx.y;
  for (int i = threadIdx.x; i < k / 8; i += blockDim.x) {
    uint4 u = ((const uint4*)(x + (size_t)t * k))[i];
    uint32_t v[4] = {u.x, u.y, u.z, u.w};
    for (int e = 0; e < 4; ++e) xs[i * 8 + e * 2] = lo_f(v[e]), xs[i * 8 + e * 2 + 1] = hi_f(v[e]);
  }
  __syncthreads();
  const int first = blockIdx.x * FMM_ROWS, last = min(n, first + FMM_ROWS);
  for (int row = first + (threadIdx.x >> 5); row < last; row += blockDim.x >> 5) {
    const uint4* p = (const uint4*)(w + (size_t)row * k);
    float acc = 0;
#pragma unroll 4
    for (int i = threadIdx.x & 31; i < k / 8; i += 32) {
      uint4 u = p[i];
      const float* v = xs + i * 8;
      acc += lo_f(u.x) * v[0] + hi_f(u.x) * v[1] + lo_f(u.y) * v[2] + hi_f(u.y) * v[3];
      acc += lo_f(u.z) * v[4] + hi_f(u.z) * v[5] + lo_f(u.w) * v[6] + hi_f(u.w) * v[7];
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(~0u, acc, o);
    if ((threadIdx.x & 31) == 0) out[(size_t)t * n + row] = round ? rb(acc) : acc;
  }
}
void fmm_bf16(const bf16* x, int m, int k, const bf16* w, int n, float* out, bool round, cudaStream_t s) {
  fmm_kernel<<<dim3((n + FMM_ROWS - 1) / FMM_ROWS, m), 256, k * sizeof(float), s>>>(x, k, w, n, out, round);
  DS_LAUNCHED();
}

// ---- hyper-connections ----
// mix[t] = pre[4], post[4], comb[4][4]
// Divide the long dot across CTAs even for a single row. Use the same
// reduction tree for every batch size, including the last prefill chunk.
constexpr int HC_SPLITS = 16;
template<int Rows>
__global__ void hc_partial(const bf16* h, int rows, const float* fn, float* partial) {
  constexpr int K = HC * DIM, Span = K / (4 * HC_SPLITS);
  const int t = blockIdx.x * Rows, split = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  __shared__ uint2 hs[Rows][32];
  float acc[Rows][3] = {}, ss[Rows] = {};
#pragma unroll
  for (int j = 0; j < Span; j += 32) {
    const int i = split * Span + j + lane;
    // Load each row of h ONCE across the 8 warps into shared memory (8x less HBM/L2 traffic).
    for (int n = warp; n < Rows; n += 8) {
      const bf16* x = h + (size_t)min(t + n, rows - 1) * K;
      uint2 u = ((const uint2*)x)[i];
      hs[n][lane] = u;
      float v0 = lo_f(u.x), v1 = hi_f(u.x), v2 = lo_f(u.y), v3 = hi_f(u.y);
      ss[n] += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    }
    __syncthreads();
    float4 w[3];
#pragma unroll
    for (int r = 0; r < 3; ++r) w[r] = ((const float4*)(fn + (size_t)(warp * 3 + r) * K))[i];
#pragma unroll
    for (int n = 0; n < Rows; ++n) {
      uint2 u = hs[n][lane];
      float v0 = lo_f(u.x), v1 = hi_f(u.x), v2 = lo_f(u.y), v3 = hi_f(u.y);
#pragma unroll
      for (int r = 0; r < 3; ++r)
        acc[n][r] += v0 * w[r].x + v1 * w[r].y + v2 * w[r].z + v3 * w[r].w;
    }
    __syncthreads();
  }
#pragma unroll
  for (int n = 0; n < Rows; ++n) {
    for (int o = 16; o; o >>= 1) {
      for (int r = 0; r < 3; ++r) acc[n][r] += __shfl_down_sync(~0u, acc[n][r], o);
      if ((n & 7) == warp) ss[n] += __shfl_down_sync(~0u, ss[n], o);
    }
    if (lane == 0 && t + n < rows) {
      float* p = partial + ((size_t)(t + n) * HC_SPLITS + split) * 32;
      for (int r = 0; r < 3; ++r) p[warp * 3 + r] = acc[n][r];
      if ((n & 7) == warp) p[MIX] = ss[n];
    }
  }
}

DEV void hc_finish(int t, const MixFinish& args) {
  const int lane = threadIdx.x & 31;
  const auto& [partial, base, scale, mix] = args;
  float v = 0;
#pragma unroll
  for (int i = 0; i < HC_SPLITS; ++i)
    if (lane <= MIX) v += partial[((size_t)t * HC_SPLITS + i) * 32 + lane];
  float inv = rsqrtf(__shfl_sync(~0u, v, MIX) / (HC * DIM) + NORM_EPS);
  float* out = mix + (size_t)t * MIX;
  float comb = __shfl_sync(~0u, v, 8 + (lane & 15));
  if (lane < 4) out[lane] = 1.f / (1.f + expf(-(v * inv * scale[0] + base[lane]))) + HC_EPS;
  else if (lane < 8) out[lane] = 2.f / (1.f + expf(-(v * inv * scale[1] + base[lane])));
  // comb: lane = row * 4 + col, over 16 lanes (the upper 16 mirror them)
  int e = lane & 15;
  float c = comb * inv * scale[2] + base[8 + e];
  auto rsum = [](float v) { v += __shfl_xor_sync(~0u, v, 1); return v + __shfl_xor_sync(~0u, v, 2); };
  auto csum = [](float v) { v += __shfl_xor_sync(~0u, v, 4); return v + __shfl_xor_sync(~0u, v, 8); };
  float m = fmaxf(c, __shfl_xor_sync(~0u, c, 1));
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
  c = expf(c - m);
  c = c / rsum(c) + HC_EPS;
  c = c / (csum(c) + HC_EPS);
  for (int i = 1; i < SINKHORN_ITERS; ++i) {
    c = c / (rsum(c) + HC_EPS);
    c = c / (csum(c) + HC_EPS);
  }
  if (lane < 16) out[8 + e] = c;
}
template<int Rows>
__global__ void hc_partial_direct(const bf16* h, int rows, const float* fn, float* partial) {
  constexpr int K = HC * DIM, Span = K / (4 * HC_SPLITS);
  const int t = blockIdx.x * Rows, split = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float acc[Rows][3] = {}, ss[Rows] = {};
#pragma unroll
  for (int j = 0; j < Span; j += 32) {
    int i = split * Span + j + lane;
    float4 w[3];
    for (int r = 0; r < 3; ++r) w[r] = ((const float4*)(fn + (size_t)(warp * 3 + r) * K))[i];
#pragma unroll
    for (int n = 0; n < Rows; ++n) {
      const bf16* x = h + (size_t)min(t + n, rows - 1) * K;
      uint2 u = ((const uint2*)x)[i];
      float v[4] = {lo_f(u.x), hi_f(u.x), lo_f(u.y), hi_f(u.y)};
      for (int r = 0; r < 3; ++r)
        acc[n][r] += v[0] * w[r].x + v[1] * w[r].y + v[2] * w[r].z + v[3] * w[r].w;
      if (warp == 0) ss[n] += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    }
  }
#pragma unroll
  for (int n = 0; n < Rows; ++n) {
    for (int o = 16; o; o >>= 1) {
      for (int r = 0; r < 3; ++r) acc[n][r] += __shfl_down_sync(~0u, acc[n][r], o);
      ss[n] += __shfl_down_sync(~0u, ss[n], o);
    }
    if (lane == 0 && t + n < rows) {
      float* p = partial + ((size_t)(t + n) * HC_SPLITS + split) * 32;
      for (int r = 0; r < 3; ++r) p[warp * 3 + r] = acc[n][r];
      if (!warp) p[MIX] = ss[n];
    }
  }
}
void hc_project(const bf16* h, int m, const float* fn, float* partial, cudaStream_t s) {
  static_assert(HC_SPLITS * 32 <= DIM);
  if (m >= 256) hc_partial<8><<<dim3((m + 7) / 8, HC_SPLITS), 256, 0, s>>>(h, m, fn, partial);
  else if (m >= 32) hc_partial_direct<4><<<dim3((m + 3) / 4, HC_SPLITS), 256, 0, s>>>(h, m, fn, partial);
  else hc_partial_direct<1><<<dim3(m, HC_SPLITS), 256, 0, s>>>(h, m, fn, partial);
  DS_LAUNCHED();
}

// Normalise buf (k values in shared memory), then store bf16 and/or quantised rows.
DEV void norm_store(float* buf, float* red, int k, float ss, const bf16* w, bf16* x, uint8_t* a, uint8_t* sa) {
  norm_buf(buf, red, k, ss, w);
  if (x)
    for (int i = threadIdx.x; i < k; i += blockDim.x) x[i] = f2b(buf[i]);
  if (a)
    for (int i = threadIdx.x; i < k / 8; i += blockDim.x) {
      const int b = i / 4, lane = i % 4;
      float v[8];
      for (int j = 0; j < 8; ++j) v[j] = buf[b * 32 + lane * 4 + j % 4 + j / 4 * 16];
      quant_lane(v, lane, a + b * 32, sa + b);
    }
}

__global__ void hc_pre_norm_kernel(const bf16* h, const float* pre, int stride, const bf16* w, bf16* x, uint8_t* a,
                                   uint8_t* sa, int rows, int extra, MixFinish finish, const int* gather) {
  // The residual collapse reads the preceding mix, not the mix being
  // calculated here. Run its norm alongside the independent Sinkhorn work.
  if (blockIdx.x < extra) {
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row < rows) hc_finish(row, finish);
    return;
  }
  __shared__ float buf[DIM], red[8];
  const size_t t = blockIdx.x - extra;
  const size_t src = gather ? gather[t] : t;
  const float* p = pre + src * stride;
  const bf16* ht = h + src * HC * DIM;
  float ss = 0;
  for (int i = threadIdx.x; i < DIM; i += blockDim.x) {
    float v = 0;
    for (int c = 0; c < HC; ++c) v += p[c] * b2f(ht[c * DIM + i]);
    buf[i] = v = rb(v);
    ss += v * v;
  }
  __syncthreads();
  norm_store(buf, red, DIM, ss, w, x + t * DIM, a ? a + t * DIM : nullptr, sa ? sa + t * (DIM / 32) : nullptr);
}
void hc_pre_norm(const bf16* h, const float* pre, int stride, int m, const bf16* w, bf16* x, uint8_t* a, uint8_t* sa,
                 cudaStream_t s, MixFinish finish, const int* gather) {
  int extra = finish.mix ? (m + 7) / 8 : 0;
  hc_pre_norm_kernel<<<m + extra, 256, 0, s>>>(h, pre, stride, w, x, a, sa, m, extra, finish, gather);
  DS_LAUNCHED();
}

__global__ void norm_quant_kernel(const bf16* in, int stride, int k, const bf16* w, bf16* x, uint8_t* a, uint8_t* sa) {
  extern __shared__ float buf[];
  const size_t t = blockIdx.x;
  float ss = 0;
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    float v = b2f(in[t * stride + i]);
    buf[8 + i] = v;
    ss += v * v;
  }
  __syncthreads();
  norm_store(buf + 8, buf, k, ss, w, x ? x + t * k : nullptr, a ? a + t * k : nullptr,
             sa ? sa + t * pad8(k / 32) : nullptr);
}
void norm_quant(const bf16* in, int m, int k, const bf16* w, bf16* x, uint8_t* a, uint8_t* sa, cudaStream_t s, int stride) {
  norm_quant_kernel<<<m, 256, (k + 8) * sizeof(float), s>>>(in, stride ? stride : k, k, w, x, a, sa);
  DS_LAUNCHED();
}

// h[t][c] = post[c] * y[t] + sum_j comb[j][c] * h[t][j] (8 bf16 / uint4 per thread)
__global__ void hc_post_kernel(bf16* h, const float* mix, const bf16* y, size_t total_u4) {
  constexpr int W = DIM / 8;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total_u4) return;
  size_t t = i / W;
  int d = int(i % W);
  const float* p = mix + t * MIX;
  uint4 y4 = reinterpret_cast<const uint4*>(y)[i];
  auto* hp = reinterpret_cast<uint4*>(h + t * HC * DIM) + d;
  uint32_t hw[HC][4];
#pragma unroll
  for (int c = 0; c < HC; ++c) {
    uint4 u = hp[c * W];
    hw[c][0] = u.x; hw[c][1] = u.y; hw[c][2] = u.z; hw[c][3] = u.w;
  }
  uint32_t yw[4] = {y4.x, y4.y, y4.z, y4.w};
  uint32_t out[HC][4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float yl = lo_f(yw[k]), yh = hi_f(yw[k]);
    float rl[HC], rh[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) { rl[c] = lo_f(hw[c][k]); rh[c] = hi_f(hw[c][k]); }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
      float vl = 0, vh = 0;
#pragma unroll
      for (int j = 0; j < HC; ++j) {
        float w = p[8 + j * HC + c];
        vl += w * rl[j];
        vh += w * rh[j];
      }
      out[c][k] = pack_b(p[4 + c] * yl + vl, p[4 + c] * yh + vh);
    }
  }
#pragma unroll
  for (int c = 0; c < HC; ++c) hp[c * W] = {out[c][0], out[c][1], out[c][2], out[c][3]};
}
void hc_post(bf16* h, const float* mix, const bf16* y, int m, cudaStream_t s) {
  size_t total_u4 = (size_t)m * (DIM / 8);
  hc_post_kernel<<<(total_u4 + 255) / 256, 256, 0, s>>>(h, mix, y, total_u4);
  DS_LAUNCHED();
}

// ---- reduction, embedding, argmax ----
struct Parts {
  const float* p[8];
};
__global__ void all_reduce_kernel(Parts ps, int tp, bf16* y, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i * 4 >= n) return;
  float4 v = ((const float4*)ps.p[0])[i];
  for (int r = 1; r < tp; ++r) {
    float4 u = ((const float4*)ps.p[r])[i];
    v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
  }
  ((uint2*)y)[i] = {pack_b(v.x, v.y), pack_b(v.z, v.w)};
}
void all_reduce(const float* const* parts, int tp, bf16* y, size_t n, cudaStream_t s) {
  Parts ps{};
  for (int r = 0; r < tp; ++r) ps.p[r] = parts[r];
  all_reduce_kernel<<<(n / 4 + 255) / 256, 256, 0, s>>>(ps, tp, y, n);
  DS_LAUNCHED();
}

// The owner of each slice reads peers in rank order, rounds only once,
// and broadcasts the same BF16 result to every peer over NVLink.
struct Outputs {
  bf16* p[8];
};
template <int TP>
__global__ void reduce_slice_kernel(Parts ps, Outputs ys, size_t start, size_t count) {
  size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= count) return;
  size_t i = start + j;
  float4 u[TP];
#pragma unroll
  for (int r = 0; r < TP; ++r) u[r] = ((const float4*)ps.p[r])[i];
  float4 v = u[0];
#pragma unroll
  for (int r = 1; r < TP; ++r) {
    v.x += u[r].x; v.y += u[r].y; v.z += u[r].z; v.w += u[r].w;
  }
  uint2 result{pack_b(v.x, v.y), pack_b(v.z, v.w)};
#pragma unroll
  for (int r = 0; r < TP; ++r) ((uint2*)ys.p[r])[i] = result;
}
void reduce_slice(const float* const* parts, bf16* const* outputs, int rank, int tp, size_t n, cudaStream_t s) {
  Parts ps{};
  Outputs ys{};
  for (int i = 0; i < tp; ++i) ps.p[i] = parts[i], ys.p[i] = outputs[i];
  size_t count = n / (tp * 4);
  // Spread short peer reads across enough SMs to cover link latency.
  int threads = count < 32768 ? 64 : 256;
  int blocks = (count + threads - 1) / threads;
  if (tp == 8) reduce_slice_kernel<8><<<blocks, threads, 0, s>>>(ps, ys, count * rank, count);
  else if (tp == 4) reduce_slice_kernel<4><<<blocks, threads, 0, s>>>(ps, ys, count * rank, count);
  else if (tp == 2) reduce_slice_kernel<2><<<blocks, threads, 0, s>>>(ps, ys, count * rank, count);
  else throw std::runtime_error("unsupported reduction group");
  DS_LAUNCHED();
}

__global__ void embed_kernel(const bf16* table, const int* tok, bf16* h, float* mix) {
  size_t t = blockIdx.x;
  const uint4* e = (const uint4*)(table + (size_t)tok[t] * DIM);
  for (int i = threadIdx.x; i < DIM / 8; i += blockDim.x) {
    uint4 v = e[i];
    for (int c = 0; c < HC; ++c) ((uint4*)(h + (t * HC + c) * DIM))[i] = v;
  }
  if (threadIdx.x < MIX) mix[t * MIX + threadIdx.x] = threadIdx.x == 0 ? 1.f : 0.f;
}
void embed_tokens(const bf16* table, const int* tok, int m, bf16* h, float* mix, cudaStream_t s) {
  embed_kernel<<<m, 256, 0, s>>>(table, tok, h, mix);
  DS_LAUNCHED();
}

__global__ void argmax_kernel(const float* logits, int n, float* best, int* idx, int stride) {
  __shared__ float bv[8];
  __shared__ int bi[8];
  float v = -INFINITY;
  int at = -1;
  const float* row = logits + (size_t)blockIdx.x * n * stride;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    if (row[i] > v) v = row[i], at = i;
  auto take = [&](float u, int j) { if (u > v || (u == v && j >= 0 && (at < 0 || j < at))) v = u, at = j; };
  for (int o = 16; o; o >>= 1) take(__shfl_xor_sync(~0u, v, o), __shfl_xor_sync(~0u, at, o));
  if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = v, bi[threadIdx.x >> 5] = at;
  __syncthreads();
  if (threadIdx.x) return;
  for (int w = 1; w < 8; ++w) take(bv[w], bi[w]);
  best[blockIdx.x] = v;
  idx[blockIdx.x] = at;
}
void argmax_rows(const float* logits, int m, int n, float* best, int* idx, cudaStream_t s, int stride) {
  argmax_kernel<<<m, 256, 0, s>>>(logits, n, best, idx, stride);
  DS_LAUNCHED();
}

}  // namespace ds

#ifdef DS_PREFILL_LT
#include "engine.h"
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <unordered_map>

namespace ds {
namespace {
void check_lt(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("cuBLASLt: " + std::to_string(int(status)));
}

// Keep the input in quant32's lane order. Apply the same permutation within
// each 32-element weight block once at load time, instead of moving every input.
__global__ void lt_pack_weights(QW q, uint2* w, uint32_t* sf, int total) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  int lane = i % 32, b = i / 32 % q.kb, rg = i / 32 / q.kb;
  uint4 v = reinterpret_cast<const uint4*>(q.w)[i];
  int row = rg * 16 + lane / 4;
  int j = (row * q.kb + b) * 4 + lane % 4;
  w[j] = {v.x, v.z};
  w[j + 8 * q.kb * 4] = {v.y, v.w};
  if (lane < 16 && !(b & 3)) {
    row = rg * 16 + lane;
    int word = ((rg * (pad8(q.kb) / 8) + b / 8) * 16 + lane) * 2 + (b / 4 % 2);
    sf[((row / 128) * ((q.kb + 3) / 4) + b / 4) * 128 + row % 32 * 4 + row / 32 % 4] =
        reinterpret_cast<const uint32_t*>(q.s)[word];
  }
}
__global__ void lt_scales(const uint32_t* src, uint32_t* dst, int m, int words, int stride) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m * words) return;
  int row = i / words;
  dst[(row / 128 * words + i % words) * 128 + row % 32 * 4 + row / 32 % 4] =
      src[row * stride + i % words];
}
__global__ void lt_round(float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = rb(y[i]);
}

struct LtPlan {
  cublasLtMatrixLayout_t w{}, x{}, y{};
  cublasLtMatmulDesc_t op{};
  cublasLtMatmulAlgo_t algo{};
  bool valid = false;
  ~LtPlan() {
    if (op) cublasLtMatmulDescDestroy(op);
    if (w) cublasLtMatrixLayoutDestroy(w);
    if (x) cublasLtMatrixLayoutDestroy(x);
    if (y) cublasLtMatrixLayoutDestroy(y);
  }
};
}  // namespace

struct PrefillLt {
  cublasLtHandle_t handle{};
  cublasLtMatmulPreference_t pref{};
  uint32_t* sf;
  std::map<std::tuple<int,int,int,int,bool,bool>, LtPlan> plans;
  std::unordered_map<const void*, std::pair<const void*,const void*>> weights;

  bool gemm(int m, int n, int k, int stride, const void* w, const void* x, void* y,
            const void* sw, bool f32, cudaStream_t s, float beta = 0) {
    bool mx = sw != nullptr;
    auto [it, fresh] = plans.try_emplace(std::make_tuple(m,n,k,stride,mx,f32));
    auto& g = it->second;
    auto set = [&](cublasLtMatmulDescAttributes_t a, auto v) {
      check_lt(cublasLtMatmulDescSetAttribute(g.op, a, &v, sizeof(v)));
    };
    if (fresh) {
      auto dt = mx ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
      check_lt(cublasLtMatrixLayoutCreate(&g.w, dt, k, n, k));
      check_lt(cublasLtMatrixLayoutCreate(&g.x, dt, k, m, k));
      check_lt(cublasLtMatrixLayoutCreate(&g.y, f32 ? CUDA_R_32F : CUDA_R_16BF, n, m, stride));
      check_lt(cublasLtMatmulDescCreate(&g.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      set(CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
      if (mx) {
        set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
        set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
        set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, sf);
      }
    }
    if (mx) set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, sw);
    if (fresh) {
      cublasLtMatmulHeuristicResult_t choices[16];
      int count = 0;
      check_lt(cublasLtMatmulAlgoGetHeuristic(handle, g.op, g.w, g.x, g.y, g.y, pref, 16, choices, &count));
      // One accumulation order for every chunk length, including short tails.
      for (int i = 0; i < count; ++i) {
        int split = 0;
        check_lt(cublasLtMatmulAlgoConfigGetAttribute(&choices[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                      &split, sizeof(split), nullptr));
        if (split > 1) continue;
        g.algo = choices[i].algo;
        g.valid = true;
        break;
      }
    }
    if (!g.valid) return false;
    float one = 1;
    check_lt(cublasLtMatmul(handle, g.op, &one, w, g.w, x, g.x, &beta, y, g.y, y, g.y, &g.algo, nullptr, 0, s));
    return true;
  }
};

void init_lt(Rank& R, int max_m) {
  auto& lt = *(R.lt = new PrefillLt);
  check_lt(cublasLtCreate(&lt.handle));
  check_lt(cublasLtMatmulPreferenceCreate(&lt.pref));
  // The unsharded output projection is wider than the engram input
  // even when the MTP conditioning projection is disabled.
  const int widest = R.main_proj.w ? MTP * DIM : std::max(ENG_K, OGROUPS * OLORA);
  lt.sf = R.alloc<uint32_t>(std::max<size_t>(size_t((max_m + 127) / 128) * widest,
                                             size_t((std::min(max_m, 512) + 127) / 128) * OGROUPS * 8 * HD));
  for (auto& L : R.L) if (L.loaded) {
// Place paired projections next to each other. Keep the individual
    // pointers for the fallback and DSpark seed projection.
    auto pair = [&](QW a, QW b) {
      int offset = (a.n16 * 16 + 127) & ~127;
      int rows = offset + ((b.n16 * 16 + 127) & ~127);
      int k = a.kb * 32, words = (a.kb + 3) / 4;
      auto w = R.alloc<uint2>(size_t(rows) * k / 8);
      auto sf = R.alloc<uint32_t>(size_t(rows) * words);
      if (offset != a.n16 * 16) {
        CK(cudaMemsetAsync(w, 0, size_t(rows) * k, R.s));
        CK(cudaMemsetAsync(sf, 127, size_t(rows) * words * 4, R.s));
      }
      for (QW q : {a, b}) {
        int o = q.w == a.w ? 0 : offset;
        int total = q.n16 * q.kb * 32;
        lt_pack_weights<<<(total + 255) / 256, 256, 0, R.s>>>(q, w + o * k / 8, sf + o * words, total);
        DS_LAUNCHED();
        lt.weights[q.w] = {w + o * k / 8, sf + o * words};
      }
    };
    pair(L.wq_a, L.wkv);
    pair(L.sh[0], L.sh[2]);
    if (L.idx_wq_b.w) pair(L.wq_b, L.idx_wq_b);
    for (QW q : {L.idx_wq_b.w ? QW{} : L.wq_b, L.wo_a, L.wo_b, L.eng_wkv, L.sh[1],
                 &L == R.L ? R.main_proj : QW{}}) {
      if (!q.w) continue;
      int n = q.n16 * 16, k = q.kb * 32;
      auto w = R.alloc<uint2>(size_t(n) * k / 8);
      const int words = (q.kb + 3) / 4;
      auto sf = R.alloc<uint32_t>(size_t((n + 127) / 128) * 128 * words);
      int total = q.n16 * q.kb * 32;
      lt_pack_weights<<<(total + 255) / 256, 256, 0, R.s>>>(q, w, sf, total);
      DS_LAUNCHED();
      int rows = q.w == L.wo_a.w ? OLORA : n;
      for (int o = 0; o < n; o += rows)
        lt.weights[q.w + o * k] = {w + o * k / 8, sf + o * words};
    }
  }
  // Resolve the two library kernel families during model initialization.
  // Otherwise lazy module loading lands on the first request's critical path.
  for (const auto& L : R.L) if (L.loaded) {
    CK(cudaMemsetAsync(R.x, 0, size_t(max_m) * DIM * sizeof(bf16), R.s));
    lt_bf16(&lt, R.x, max_m, DIM, L.gate, EXPERTS, R.glog, false, R.s);
    CK(cudaMemsetAsync(R.a1, 0, size_t(max_m) * DIM, R.s));
    CK(cudaMemsetAsync(R.sa1, 127, size_t(max_m) * (DIM / 32), R.s));
    const QW& q = L.wq_a;
    lt_dense(&lt, {q.w, q.s, R.a1, R.sa1, nullptr, R.qa, q.n16, q.kb, max_m, QLORA}, false, R.s);
    CK(cudaStreamSynchronize(R.s));
    break;
  }
}
// Accumulate the Markov term directly into one strided column of each
// five-row draft. This reads each head tile once for a group of sequences.
bool lt_markov(Rank& R, int n, float* row) {
  return R.lt->gemm(n, VOCAB, MARKOV, DRAFT * VOCAB, R.markov_head, R.x, row, nullptr, true, R.s, 1.f);
}

bool lt_wo(Rank& R, const QW& w, int m) {
  static const bool enabled = !getenv("DS_NO_GROUP_WO");
  if (!enabled || !R.lt || m > 512) return false;
  const auto it = R.lt->weights.find(w.w);
  if (it == R.lt->weights.end()) return false;
  grouped_wo(R, it->second.first, it->second.second, R.lt->sf, m);
  return true;
}

void destroy_lt(PrefillLt* lt) {
  if (!lt) return;
  if (lt->pref) cublasLtMatmulPreferenceDestroy(lt->pref);
  if (lt->handle) cublasLtDestroy(lt->handle);
  delete lt;
}
bool lt_dense(PrefillLt* lt, const MMJob& j, bool f32, cudaStream_t s) {
  auto it = lt->weights.find(j.w);
  if (it == lt->weights.end()) return false;
  const int words = (j.kb + 3) / 4;
  lt_scales<<<(j.slots * words + 255) / 256, 256, 0, s>>>(
      reinterpret_cast<const uint32_t*>(j.sa), lt->sf, j.slots, words, pad8(j.kb) / 4);
  DS_LAUNCHED();
  return lt->gemm(j.slots, j.n16 * 16, j.kb * 32, j.stride, it->second.first, j.a, j.out,
                  it->second.second, f32, s);
}
void lt_bf16(PrefillLt* lt, const bf16* x, int m, int k, const bf16* w, int n, float* out, bool round, cudaStream_t s) {
  if (!lt->gemm(m, n, k, n, w, x, out, nullptr, true, s)) return fmm_bf16(x, m, k, w, n, out, round, s);
  if (round) lt_round<<<(m * n + 255) / 256, 256, 0, s>>>(out, m * n);
  DS_LAUNCHED();
}
}  // namespace ds
#endif
