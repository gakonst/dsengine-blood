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
__global__ void hc_mix_kernel(const bf16* h, const float* fn, const float* base, const float* scale, float* mix) {
  constexpr int K = HC * DIM;
  __shared__ float raw[MIX], red[8];
  const bf16* x = h + (size_t)blockIdx.x * K;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float acc[3] = {0, 0, 0}, ss = 0;
  for (int i = lane; i < K / 4; i += 32) {
    uint2 u = ((const uint2*)x)[i];
    float v[4] = {lo_f(u.x), hi_f(u.x), lo_f(u.y), hi_f(u.y)};
    for (int r = 0; r < 3; ++r) {
      float4 w = ((const float4*)(fn + (size_t)(warp * 3 + r) * K))[i];
      acc[r] += v[0] * w.x + v[1] * w.y + v[2] * w.z + v[3] * w.w;
    }
    if (warp == 0) ss += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
  }
  for (int o = 16; o; o >>= 1) {
    for (int r = 0; r < 3; ++r) acc[r] += __shfl_down_sync(~0u, acc[r], o);
    ss += __shfl_down_sync(~0u, ss, o);
  }
  if (lane == 0)
    for (int r = 0; r < 3; ++r) raw[warp * 3 + r] = acc[r];
  if (threadIdx.x == 0) red[0] = rsqrtf(ss / K + NORM_EPS);
  __syncthreads();
  if (threadIdx.x >= 32) return;
  float* out = mix + (size_t)blockIdx.x * MIX;
  if (lane < 4) out[lane] = 1.f / (1.f + expf(-(raw[lane] * red[0] * scale[0] + base[lane]))) + HC_EPS;
  else if (lane < 8) out[lane] = 2.f / (1.f + expf(-(raw[lane] * red[0] * scale[1] + base[lane])));
  // comb: lane = row * 4 + col, over 16 lanes (the upper 16 mirror them)
  int e = lane & 15;
  float c = raw[8 + e] * red[0] * scale[2] + base[8 + e];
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
void hc_mix(const bf16* h, int m, const float* fn, const float* base, const float* scale, float* mix, cudaStream_t s) {
  hc_mix_kernel<<<m, 256, 0, s>>>(h, fn, base, scale, mix);
  DS_LAUNCHED();
}

// Normalise buf (k values in shared memory), then store bf16 and/or quantised rows.
DEV void norm_store(float* buf, float* red, int k, float ss, const bf16* w, bf16* x, uint8_t* a, uint8_t* sa) {
  norm_buf(buf, red, k, ss, w);
  if (x)
    for (int i = threadIdx.x; i < k; i += blockDim.x) x[i] = f2b(buf[i]);
  if (a)
    for (int b = threadIdx.x; b < k / 32; b += blockDim.x) sa[b] = quant32(buf + b * 32, a + b * 32);
}

__global__ void hc_pre_norm_kernel(const bf16* h, const float* pre, int stride, const bf16* w, bf16* x, uint8_t* a,
                                   uint8_t* sa) {
  __shared__ float buf[DIM], red[8];
  const size_t t = blockIdx.x;
  const float* p = pre + t * stride;
  const bf16* ht = h + t * HC * DIM;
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
                 cudaStream_t s) {
  hc_pre_norm_kernel<<<m, 256, 0, s>>>(h, pre, stride, w, x, a, sa);
  DS_LAUNCHED();
}

__global__ void norm_quant_kernel(const bf16* in, int k, const bf16* w, bf16* x, uint8_t* a, uint8_t* sa) {
  extern __shared__ float buf[];
  const size_t t = blockIdx.x;
  float ss = 0;
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    float v = b2f(in[t * k + i]);
    buf[8 + i] = v;
    ss += v * v;
  }
  __syncthreads();
  norm_store(buf + 8, buf, k, ss, w, x ? x + t * k : nullptr, a ? a + t * k : nullptr,
             sa ? sa + t * pad8(k / 32) : nullptr);
}
void norm_quant(const bf16* in, int m, int k, const bf16* w, bf16* x, uint8_t* a, uint8_t* sa, cudaStream_t s) {
  norm_quant_kernel<<<m, 256, (k + 8) * sizeof(float), s>>>(in, k, w, x, a, sa);
  DS_LAUNCHED();
}

// h[t][c] = post[c] * y[t] + sum_j comb[j][c] * h[t][j]
__global__ void hc_post_kernel(bf16* h, const float* mix, const bf16* y, size_t total) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  size_t t = i / DIM;
  int d = i % DIM;
  const float* p = mix + t * MIX;
  bf16* ht = h + t * HC * DIM + d;
  float r[HC], yv = b2f(y[i]);
  for (int c = 0; c < HC; ++c) r[c] = b2f(ht[c * DIM]);
  for (int c = 0; c < HC; ++c) {
    float v = 0;
    for (int j = 0; j < HC; ++j) v += p[8 + j * HC + c] * r[j];
    ht[c * DIM] = f2b(p[4 + c] * yv + v);
  }
}
void hc_post(bf16* h, const float* mix, const bf16* y, int m, cudaStream_t s) {
  size_t total = (size_t)m * DIM;
  hc_post_kernel<<<(total + 255) / 256, 256, 0, s>>>(h, mix, y, total);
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

__global__ void argmax_kernel(const float* logits, int n, float* best, int* idx) {
  __shared__ float bv[8];
  __shared__ int bi[8];
  float v = -INFINITY;
  int at = -1;
  const float* row = logits + (size_t)blockIdx.x * n;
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
void argmax_rows(const float* logits, int m, int n, float* best, int* idx, cudaStream_t s) {
  argmax_kernel<<<m, 256, 0, s>>>(logits, n, best, idx);
  DS_LAUNCHED();
}

}  // namespace ds
