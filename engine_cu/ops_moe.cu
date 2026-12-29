// Mixture-of-experts routing, activation and the final per-token sum.
#include "select.h"
#include "step.h"

namespace ds {

// Top-6 experts per token by sqrt(softplus(logit)) + bias; weights come from the unbiased scores.
// idx[t][6] is in descending score order.
template<int E, int K>
__global__ void gate_kernel(const float* logits, const float* bias, const float* bias_other, const int* tok, int* idx,
                            float* wt) {
  __shared__ float sc[E];
  const size_t t = blockIdx.x;
  if (tok[t] != BOS) bias = bias_other;
  for (int i = threadIdx.x; i < E; i += blockDim.x) sc[i] = gate_score(logits[t * E + i]);
  __syncthreads();
  float w[TOPK];
  int e[TOPK];
  warp_top6<E, K>(sc, bias, e, w);
  if (threadIdx.x < TOPK) {
    // The route planner uses six unique IDs per token. Pad the MTP
    // triplet with distinct non-local IDs outside the 128 real experts.
    const int j = threadIdx.x;
    idx[t * TOPK + j] = j < K ? e[j] : E + j - K;
    wt[t * TOPK + j] = j < K ? w[j] : 0.f;
  }
}
void gate_topk(const float* logits, const float* bias, const float* bias_other, const int* tok, int m, int* idx,
               float* wt, cudaStream_t s, bool draft) {
  if (draft) gate_kernel<MTP_EXPERTS, MTP_TOPK><<<m, 32, 0, s>>>(logits, bias, bias_other, tok, idx, wt);
  else gate_kernel<EXPERTS, TOPK><<<m, 32, 0, s>>>(logits, bias, bias_other, tok, idx, wt);
  DS_LAUNCHED();
}

// a[row] = quant(silu(min(gate, 10)) * clamp(up, -10, 10) * wt[wsel[row]]). wsel null = weight 1;
// negative = empty row.
__global__ void swiglu_kernel(const bf16* gate, const bf16* up, const float* wt, const int* wsel, int n, uint8_t* a,
                              uint8_t* sa, size_t total, int stride) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int kb = n / 32;
  const int lane = i % 4;
  i /= 4;
  size_t row = i / kb;
  int b = i % kb, sel = wsel ? wsel[row] : 0;
  if (sel < 0) return;
  float v[8], w = wsel ? wt[sel] : 1.f;
  for (int e = 0; e < 8; ++e) {
    size_t d = row * stride + b * 32 + lane * 4 + e % 4 + e / 4 * 16;
    float g = fminf(b2f(gate[d]), SWIGLU_LIMIT);
    float u = fmaxf(-SWIGLU_LIMIT, fminf(b2f(up[d]), SWIGLU_LIMIT));
    v[e] = rb(w * (g / (1.f + expf(-g)) * u));
  }
  quant_lane(v, lane, a + i * 32, sa + row * pad8(kb) + b);
}
void swiglu_quant(const bf16* gate, const bf16* up, const float* wt, const int* wsel, int rows, int n, uint8_t* a,
                  uint8_t* sa, cudaStream_t s, int stride) {
  size_t total = (size_t)rows * (n / 8);
  swiglu_kernel<<<(total + 255) / 256, 256, 0, s>>>(gate, up, wt, wsel, n, a, sa, total, stride ? stride : n);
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
#ifdef DS_PREFILL_LT
#include "wo_grouped.cuh"
#endif
