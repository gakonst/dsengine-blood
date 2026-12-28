// Engram: n-gram table lookup written into the residual stream through a gate.
#include "common.h"

namespace ds {

// Fetch 24 FP8 rows per token (from whichever GPU holds them) and requantise their concatenation.
__global__ void engram_lookup_kernel(EngramTable tb, const int64_t* rows, uint8_t* a, uint8_t* sa, size_t total) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  size_t t = i / (ENG_K / 32);
  int b = i % (ENG_K / 32), col = b / (ENG_D / 32), sub = b % (ENG_D / 32);
  int64_t row = rows[t * ENG_COLS + col], loc = row % tb.part;
  int rank = row / tb.part;
  const __nv_fp8_e4m3* src = (const __nv_fp8_e4m3*)(tb.w[rank] + loc * ENG_D + sub * 32);
  float s = e8(tb.s[rank][loc * (ENG_D / 32) + sub]), v[32];
  for (int e = 0; e < 32; ++e) v[e] = rb((float)src[e] * s);
  sa[t * (ENG_K / 32) + b] = quant32(v, a + (t * (ENG_K / 32) + b) * 32);
}
void engram_lookup(const EngramTable& t, const int64_t* rows, int m, uint8_t* a, uint8_t* sa, cudaStream_t s) {
  size_t total = (size_t)m * (ENG_K / 32);
  engram_lookup_kernel<<<(total + 255) / 256, 256, 0, s>>>(t, rows, a, sa, total);
  DS_LAUNCHED();
}

// h[c] += sigmoid(signed_sqrt(<h[c], q*k*key[c]> / (|h[c]| |key[c]| sqrt(dim)))) * value
// One warp group per hyper-connection copy.
__global__ void engram_gate_kernel(bf16* h, const bf16* kv, const bf16* qw, const bf16* kw) {
  __shared__ float part[3][8];
  const size_t t = blockIdx.x;
  const int tid = threadIdx.x, c = tid >> 6, id = tid & 63;  // 256 threads: 64 per copy
  bf16* x = h + (t * HC + c) * DIM;
  const bf16 *key = kv + t * ENG_N + (size_t)c * DIM, *val = kv + t * ENG_N + (size_t)HC * DIM;
  const bf16 *q = qw + (size_t)c * DIM, *k = kw + (size_t)c * DIM;
  float s[3] = {0, 0, 0};
  for (int i = id; i < DIM; i += 64) {
    float a = b2f(x[i]), b = b2f(key[i]);
    s[0] += a * a, s[1] += b * b, s[2] += a * (b2f(q[i]) * b2f(k[i])) * b;
  }
  for (int j = 0; j < 3; ++j) {
    for (int o = 16; o; o >>= 1) s[j] += __shfl_xor_sync(~0u, s[j], o);
    if ((tid & 31) == 0) part[j][tid >> 5] = s[j];
  }
  __syncthreads();
  for (int j = 0; j < 3; ++j) s[j] = part[j][c * 2] + part[j][c * 2 + 1];
  float rstd = rsqrtf(s[0] / DIM + NORM_EPS) * rsqrtf(s[1] / DIM + NORM_EPS);
  float dot = s[2] * rstd * (1.f / sqrtf((float)DIM));
  float g = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
  g = 1.f / (1.f + expf(-g));
  for (int i = id; i < DIM; i += 64) x[i] = f2b(b2f(x[i]) + g * b2f(val[i]));
}
void engram_gate(bf16* h, const bf16* kv, const bf16* qw, const bf16* kw, int m, cudaStream_t s) {
  engram_gate_kernel<<<m, 256, 0, s>>>(h, kv, qw, kw);
  DS_LAUNCHED();
}

}  // namespace ds
