// Mixture-of-experts routing, activation and the final per-token sum.
#include "select.h"

namespace ds {

// Top-6 experts per token by sqrt(softplus(logit)) + bias; weights come from the unbiased scores.
// idx[t][6] is in descending score order.
__global__ void gate_kernel(const float* logits, const float* bias, const float* bias_other, const int* tok, int* idx,
                            float* wt) {
  __shared__ float sc[EXPERTS];
  const size_t t = blockIdx.x;
  if (tok[t] != BOS) bias = bias_other;
  for (int i = threadIdx.x; i < EXPERTS; i += blockDim.x) sc[i] = gate_score(logits[t * EXPERTS + i]);
  __syncthreads();
  float w[TOPK];
  int e[TOPK];
  warp_top6(sc, bias, e, w);
  if (threadIdx.x < TOPK) {
    idx[t * TOPK + threadIdx.x] = e[threadIdx.x];
    wt[t * TOPK + threadIdx.x] = w[threadIdx.x];
  }
}
void gate_topk(const float* logits, const float* bias, const float* bias_other, const int* tok, int m, int* idx,
               float* wt, cudaStream_t s) {
  gate_kernel<<<m, 32, 0, s>>>(logits, bias, bias_other, tok, idx, wt);
  DS_LAUNCHED();
}

// a[row] = quant(silu(min(gate, 10)) * clamp(up, -10, 10) * wt[wsel[row]]). wsel null = weight 1;
// negative = empty row.
__global__ void swiglu_kernel(const bf16* gate, const bf16* up, const float* wt, const int* wsel, int n, uint8_t* a,
                              uint8_t* sa, size_t total) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int kb = n / 32;
  size_t row = i / kb;
  int b = i % kb, sel = wsel ? wsel[row] : 0;
  if (sel < 0) return;
  float v[32], w = wsel ? wt[sel] : 1.f;
  for (int e = 0; e < 32; ++e) {
    float g = fminf(b2f(gate[row * n + b * 32 + e]), SWIGLU_LIMIT);
    float u = fmaxf(-SWIGLU_LIMIT, fminf(b2f(up[row * n + b * 32 + e]), SWIGLU_LIMIT));
    v[e] = rb(w * (g / (1.f + expf(-g)) * u));
  }
  sa[row * pad8(kb) + b] = quant32(v, a + (row * kb + b) * 32);
}
void swiglu_quant(const bf16* gate, const bf16* up, const float* wt, const int* wsel, int rows, int n, uint8_t* a,
                  uint8_t* sa, cudaStream_t s) {
  size_t total = (size_t)rows * (n / 32);
  swiglu_kernel<<<(total + 255) / 256, 256, 0, s>>>(gate, up, wt, wsel, n, a, sa, total);
  DS_LAUNCHED();
}

// y[t] = sum of the token's expert slots in expert order, plus the shared expert.
__global__ void moe_sum_kernel(const float* ex, const int* ts, const float* sh, float* y, size_t total) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  size_t t = i / DIM;
  int d = i % DIM;
  float v = 0;
  for (int k = 0; k < TOPK; ++k) {
    int slot = ts[t * TOPK + k];
    if (slot >= 0) v += ex[(size_t)slot * DIM + d];
  }
  y[i] = v + sh[i];
}
void moe_sum(const float* ex, const int* ts, const float* sh, int m, float* y, cudaStream_t s) {
  size_t total = (size_t)m * DIM;
  moe_sum_kernel<<<(total + 255) / 256, 256, 0, s>>>(ex, ts, sh, y, total);
  DS_LAUNCHED();
}

}  // namespace ds

#include "prefill_moe.cuh"
