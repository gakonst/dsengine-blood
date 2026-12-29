// Model constants, numeric helpers and the fragment-native tensor layouts shared by every kernel.
//
// Quantised matrices are stored in the order mma.sync.m16n8k32 consumes them, so a lane reads its
// operand with one aligned load:
//   weight  w[rg][kb][lane][16]   rg = 16 output rows, kb = 32 inputs; FP4 packs the same into 8 bytes
//   scale   s[rg][kb/8][row][8]   one E8M0 byte per output row and kb
//   input   a[row][kb][q][8]      q = lane % 4; elements 4q..4q+3 then 16+4q..16+4q+3
//   scale   sa[row][kb]           rows padded to a multiple of 8 kb
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace ds {

constexpr int LAYERS = 40, DIM = 5120, HC = 4, HEADS = 64, HD = 512, RD = 64, QLORA = 1280, OLORA = 1024;
constexpr int OGROUPS = 8, EXPERTS = 384, TOPK = 6, INTER = 2304, WIN = 128, VOCAB = 129280;
constexpr int IDX_H = 32, IDX_D = 128, IDX_TOPK = 512, CAND_BLOCKS = 2048, CAND_SIZE = 8;
constexpr int ENG_COLS = 24, ENG_D = 256, ENG_K = ENG_COLS * ENG_D, ENG_N = DIM * (HC + 1);
constexpr int MIX = (2 + HC) * HC, BOS = 0;
constexpr float NORM_EPS = 1e-20f, HC_EPS = 1e-6f, ROUTE_SCALE = 1.5f, SWIGLU_LIMIT = 10.f;
constexpr int SINKHORN_ITERS = 20;

using bf16 = uint16_t;

inline void ck(cudaError_t e, const char* f, int l) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("CUDA ") + cudaGetErrorString(e) + " at " + f + ":" + std::to_string(l));
}
#define CK(x) ::ds::ck((x), __FILE__, __LINE__)
#define DS_LAUNCHED() CK(cudaGetLastError())

__host__ __device__ constexpr int pad8(int x) { return (x + 7) & ~7; }

// A quantised weight matrix in fragment order: n16 * 16 outputs, kb * 32 inputs.
struct QW {
  uint8_t* w = nullptr;
  uint8_t* s = nullptr;
  int n16 = 0, kb = 0;
};
inline size_t qw_bytes(int n, int k, bool fp4) { return (size_t)n * k / (fp4 ? 2 : 1); }
inline size_t qs_bytes(int n, int k) { return (size_t)n * pad8(k / 32); }

// One product out[slot] = W * a[col[slot]] over all slots, in groups of 8 slots.
struct MMJob {
  const uint8_t *w, *s;
  const uint8_t *a, *sa;
  const int* col;  // slot -> input row, negative = empty; null = identity
  void* out;       // [slot][stride], bf16 or float
  int n16, kb, slots, stride;
};

#ifdef __CUDACC__
#define DEV __device__ __forceinline__
DEV float b2f(bf16 x) { return __uint_as_float((uint32_t)x << 16); }
// Round to nearest even with integer operations: conversions run at a fraction of their rate.
DEV bf16 f2b(float x) {
  uint32_t u = __float_as_uint(x);
  return (bf16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
DEV float rb(float x) {  // round to bf16
  uint32_t u = __float_as_uint(x);
  return __uint_as_float((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}
DEV float e8(uint32_t e) { return __uint_as_float((e & 0xff) << 23); }
DEV float lo_f(uint32_t x) { return __uint_as_float(x << 16); }
DEV float hi_f(uint32_t x) { return __uint_as_float(x & 0xffff0000u); }
DEV uint32_t pack_b(float a, float b) {
  return (__float_as_uint(rb(a)) >> 16) | __float_as_uint(rb(b));
}

// 2^ceil(log2(x)) as a biased exponent, for normal positive x.
DEV int ceil_exp(float x) {
  uint32_t b = __float_as_uint(x);
  return (int)((b >> 23) & 0xff) + ((b & 0x7fffff) ? 1 : 0);
}
DEV int fp8_scale_exp(float amax) { return ceil_exp(fmaxf(amax, 1e-4f) * (float)(1.0 / 448.0)); }
DEV float to_e4m3(float x) { return (float)__nv_fp8_e4m3(x); }
// Round to nearest even in {0, .5, 1, 1.5, 2, 3, 4, 6}.
DEV float to_e2m1(float x) {
  float a = fminf(fabsf(x), 6.f);
  float r = a < 2.f ? rintf(a * 2.f) * .5f : (a < 4.f ? rintf(a) : rintf(a * .5f) * 2.f);
  return copysignf(r, x);
}

DEV uint32_t e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
// Quantise 32 values to E4M3 with a shared power-of-two scale, in input-fragment order.
DEV uint8_t quant32(const float* x, uint8_t* dst) {
  float m = 0;
  for (int i = 0; i < 32; ++i) m = fmaxf(m, fabsf(x[i]));
  int e = fp8_scale_exp(m);
  float inv = __uint_as_float((uint32_t)(254 - e) << 23);
  uint32_t out[8];
  for (int j = 0; j < 8; ++j) {
    int k = (j >> 1) * 4 + (j & 1) * 16;
    out[j] = e4m3x2(x[k] * inv, x[k + 1] * inv) | (e4m3x2(x[k + 2] * inv, x[k + 3] * inv) << 16);
  }
  ((uint4*)dst)[0] = {out[0], out[1], out[2], out[3]};
  ((uint4*)dst)[1] = {out[4], out[5], out[6], out[7]};
  return (uint8_t)e;
}
// Four lanes cooperate on a scale block, each producing one
// contiguous 8-byte fragment in the same order as quant32.
DEV void quant_lane(const float (&v)[8], int lane, uint8_t* dst, uint8_t* scale) {
  float mx = 0.f;
  for (float x : v) mx = fmaxf(mx, fabsf(x));
  unsigned mask = 0xfu << (threadIdx.x & 28);
  mx = fmaxf(mx, __shfl_xor_sync(mask, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(mask, mx, 2));
  int e = fp8_scale_exp(mx);
  float inv = e8(254 - e);
  uint32_t out[2];
  for (int j = 0; j < 2; ++j) {
    const float* x = v + 4 * j;
    out[j] = e4m3x2(x[0] * inv, x[1] * inv) | (e4m3x2(x[2] * inv, x[3] * inv) << 16);
  }
  reinterpret_cast<uint2*>(dst)[lane] = {out[0], out[1]};
  if (!lane) *scale = e;
}
// Quantise and dequantise 32 values in place.
DEV void fake_fp8(float* x) {
  float m = 0;
  for (int i = 0; i < 32; ++i) m = fmaxf(m, fabsf(x[i]));
  int e = fp8_scale_exp(m);
  float s = e8(e), inv = __uint_as_float((uint32_t)(254 - e) << 23);
  for (int i = 0; i < 32; ++i) x[i] = rb(to_e4m3(x[i] * inv) * s);
}
// FP4 with a power-of-two scale per 32 values (index queries and keys).
DEV void fake_fp4_e8(float* x) {
  float m = 6.f * 0x1p-126f;
  for (int i = 0; i < 32; ++i) m = fmaxf(m, fabsf(x[i]));
  float s = e8(ceil_exp(m * (float)(1.0 / 6.0)));
  if (s == 0.f) s = 0x1p-126f;
  for (int i = 0; i < 32; ++i) x[i] = rb(to_e2m1(x[i] / s) * s);
}
// FP4 with an E4M3 scale per 16 values (compressed KV).
DEV void fake_fp4_e4m3(float* x) {
  float m = 6.f * 0x1p-9f;
  for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(x[i]));
  float s = to_e4m3(m / 6.f);
  for (int i = 0; i < 16; ++i) x[i] = rb(to_e2m1(x[i] / s) * s);
}
DEV void rope(float& a, float& b, float2 cs) {
  float x = a * cs.x - b * cs.y, y = a * cs.y + b * cs.x;
  a = rb(x), b = rb(y);
}
DEV void rope_inv(float& a, float& b, float2 cs) {
  float x = a * cs.x + b * cs.y, y = b * cs.x - a * cs.y;
  a = rb(x), b = rb(y);
}

DEV void mma_fp8(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DEV void mma_bf16(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// Four packed E2M1 values (low 16 bits) to four E4M3 bytes, by table lookup on the magnitude.
DEV uint32_t fp4_to_fp8(uint32_t v) {
  uint32_t mag, sgn;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag) : "r"(0x3C383000u), "r"(0x4C484440u), "r"(v & 0x7777u));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(sgn) : "r"(0x80808080u), "r"(0x80808080u), "r"(v));  // 0x80 or 0xff
  return mag | ((sgn << 7) & 0x80808080u);
}
// Sum over the block. red is shared memory with one float per warp.
DEV float block_sum(float v, float* red) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  if ((threadIdx.x & 31) == 0) red[w] = v;
  __syncthreads();
  v = 0;
  for (int i = 0; i < nw; ++i) v += red[i];
  __syncthreads();
  return v;
}
// RMS-normalise k values held in shared memory, rounding to bf16. ss is this thread's sum of squares.
DEV void norm_buf(float* buf, float* red, int k, float ss, const bf16* w) {
  float rs = rsqrtf(block_sum(ss, red) / k + NORM_EPS);
  for (int i = threadIdx.x; i < k; i += blockDim.x) buf[i] = rb(b2f(w[i]) * (buf[i] * rs));
  __syncthreads();
}
#endif

// ---- launchers ----
struct SeqTok {  // one input token
  int seq, pos, offset = 0;  // offset within a speculative group, -1 for read-only padding
};
struct RopeTab {
  const float2* t;  // [pos][32] (cos, sin)
};

void mm_run(bool fp4, bool f32_out, const MMJob* host_jobs, int njobs, MMJob* dev_jobs, int* dev_offs,
            MMJob* pin_jobs, int* pin_offs, cudaStream_t s);
void mm_dense(bool f32_out, const MMJob& j, cudaStream_t s);
void quant_rows(const bf16* x, int m, int k, uint8_t* a, uint8_t* sa, cudaStream_t s);
void fmm_bf16(const bf16* x, int m, int k, const bf16* w, int n, float* out, bool round, cudaStream_t s);
struct MixFinish {
  const float *partial, *base, *scale;
  float* mix;
};
void hc_project(const bf16* h, int m, const float* fn, float* partial, cudaStream_t s);
void hc_pre_norm(const bf16* h, const float* pre, int stride, int m, const bf16* w, bf16* x, uint8_t* a, uint8_t* sa,
                 cudaStream_t s, MixFinish finish = {}, const int* gather = nullptr);
void hc_post(bf16* h, const float* mix, const bf16* y, int m, cudaStream_t s);
void norm_quant(const bf16* in, int m, int k, const bf16* w, bf16* x, uint8_t* a, uint8_t* sa, cudaStream_t s, int stride = 0);
void all_reduce(const float* const* parts, int tp, bf16* y, size_t n, cudaStream_t s);
void embed_tokens(const bf16* table, const int* tok, int m, bf16* h, float* mix, cudaStream_t s);
void argmax_rows(const float* logits, int m, int n, float* best, int* idx, cudaStream_t s, int stride = 1);

void kv_post(const bf16* kv, const bf16* w, const SeqTok* st, int m, RopeTab rt, bf16* win, int ring, cudaStream_t s, int stride = HD);
struct AttnArgs {
  const bf16* q;       // [m][hl][HD]
  const bf16* win;     // [seq][ring][HD]
  const bf16* comp;    // [seq][clen][HD], null for window-only layers
  const int* topk;     // [m][IDX_TOPK], null = every visible compressed position
  const float* sink;   // [hl]
  const SeqTok* st;
  const float2* rope;
  uint8_t *a, *sa;     // [group * m + t][...]: quantised output per output group
  int m, hl, ring, clen, ratio;
  const bf16* noise = nullptr;  // temporary MTP positions outside the committed ring
  int q_stride;
};
void attention(const AttnArgs& a, cudaStream_t s, bool split_heads = false);
struct CompArgs {
  const float *kv, *score;  // [m][HD]; score is null for ratio 1
  const bf16 *norm, *wk, *knorm;
  const SeqTok* st;
  const float2* rope;
  float* state;  // [seq][2][HD]
  bf16 *comp, *keys;
  int m, clen, ratio;
  float* shadow = nullptr;  // provisional compression state for this layer
};
void compress(const CompArgs& c, cudaStream_t s);
struct IndexArgs {
  const bf16* q;        // [m][IDX_H * IDX_D], before RoPE
  const float* wproj;   // [m][IDX_H]
  const bf16* keys;     // [seq][clen][IDX_D]
  const SeqTok* st;
  const float2* rope;
  float* scores;        // scratch [m][smax]
  uint32_t* cand;       // [m][cand_words] block mask
  int* topk;
  int q_stride = IDX_H * IDX_D;
  int m, clen, ratio, smax, cand_words, mode;  // mode: 0 plain, 1 write candidates, 2 read candidates
};
void index_topk(const IndexArgs& a, cudaStream_t s);

// Tokens other than BOS use bias_other.
void gate_topk(const float* logits, const float* bias, const float* bias_other, const int* tok, int m, int* idx,
               float* wt, cudaStream_t s, bool draft = false);
void swiglu_quant(const bf16* gate, const bf16* up, const float* wt, const int* wsel, int rows, int n, uint8_t* a,
                  uint8_t* sa, cudaStream_t s, int stride = 0);
void moe_sum(const float* exp_out, const int* tokslot, const float* shared, int m, float* y, cudaStream_t s);

struct EngramTable {
  const uint8_t* w[8];
  const uint8_t* s[8];
  int64_t part;  // rows per rank
};
void engram_lookup(const EngramTable& t, const int64_t* rows, int m, uint8_t* a, uint8_t* sa, cudaStream_t s);
void engram_gate(bf16* h, const bf16* kv, const bf16* qw, const bf16* kw, int m, cudaStream_t s);

}  // namespace ds
