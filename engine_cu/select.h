// Selection primitives shared by the batched kernels and the fused decode kernel.
#pragma once
#include "common.h"

namespace ds {

DEV float gate_score(float logit) { return sqrtf(log1pf(expf(-fabsf(logit))) + fmaxf(logit, 0.f)); }

// One warp: the six experts with the largest score + bias, best first, and their final weights.
// Ties go to the lower expert id.
template<int E = EXPERTS, int K = TOPK>
DEV void warp_top6(const float* sc, const float* bias, int* e, float* w) {
  float sum = 0;
  uint32_t used[E / 32] = {};
  for (int k = 0; k < K; ++k) {
    float v = -INFINITY;
    int at = E;
    for (int i = threadIdx.x & 31; i < E; i += 32) {
      float u = sc[i] + bias[i];
      if (!((used[i >> 5] >> (i & 31)) & 1) && u > v) v = u, at = i;
    }
    for (int o = 16; o; o >>= 1) {
      float u = __shfl_xor_sync(~0u, v, o);
      int j = __shfl_xor_sync(~0u, at, o);
      if (u > v || (u == v && j < at)) v = u, at = j;
    }
    used[at >> 5] |= 1u << (at & 31);
    e[k] = at;
    w[k] = sc[at];
    sum += w[k];
  }
  for (int k = 0; k < K; ++k) w[k] = w[k] / (sum + 1e-20f) * ROUTE_SCALE;
}

DEV uint32_t order_key(float v) {
  uint32_t b = __float_as_uint(v);
  return b & 0x80000000u ? ~b : b | 0x80000000u;
}
// Threshold of the k largest keys among n: every key above thr is in, plus the first tie_quota equal
// to it. Keys of 0 are excluded. Returns false when at most k keys exist (all are in).
template <class F>
DEV bool select_largest(F key, int n, int k, uint32_t* hist, uint32_t& thr, int& tie_quota) {
  thr = 0;
  tie_quota = k;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      uint32_t v = key(i);
      if (v && (shift == 24 || (v >> (shift + 8)) == (thr >> (shift + 8)))) atomicAdd(&hist[(v >> shift) & 255], 1u);
    }
    __syncthreads();
    int b = 255;
    while (b >= 0 && (int)hist[b] < tie_quota) tie_quota -= hist[b--];
    __syncthreads();
    if (b < 0) return false;
    thr |= (uint32_t)b << shift;
  }
  return true;
}
// Selects a token's positions from its scores using the whole block. hist has 256 entries, cnt and eqs
// one per thread.
DEV void index_select(const IndexArgs& a, int t, uint32_t* hist, int* cnt, int* eqs) {
  const int tid = threadIdx.x, nt = blockDim.x;
  const int len = (a.st[t].pos + 1) / a.ratio;
  const float* sc = a.scores + (size_t)t * a.smax;
  uint32_t* cand = a.cand + (size_t)t * a.cand_words;
  int* out = a.topk + (size_t)t * IDX_TOPK;
  for (int i = tid; i < IDX_TOPK; i += nt) out[i] = -1;
  if (len == 0) return;
  __syncthreads();
  uint32_t thr;
  int quota;
  if (a.mode == 1) {
    // Level one: the best blocks by their best position; the newest block is always kept.
    const int nb = (len + CAND_SIZE - 1) / CAND_SIZE;
    auto bkey = [&](int b) {
      if (b == (len - 1) / CAND_SIZE) return 0xffffffffu;
      float m = -INFINITY;
      for (int i = b * CAND_SIZE; i < min(len, (b + 1) * CAND_SIZE); ++i) m = fmaxf(m, sc[i]);
      return order_key(m);
    };
    for (int i = tid; i < a.cand_words; i += nt) cand[i] = 0;
    __syncthreads();
    bool cut = select_largest(bkey, nb, CAND_BLOCKS, hist, thr, quota);
    // Ties at the threshold resolve to the lowest block, so ranks agree.
    const int chunk = (nb + nt - 1) / nt;
    int eq = 0;
    for (int b = tid * chunk; b < min(nb, (tid + 1) * chunk); ++b) eq += cut && bkey(b) == thr;
    eqs[tid] = eq;
    __syncthreads();
    int before = 0;
    for (int i = 0; i < tid; ++i) before += eqs[i];
    __syncthreads();
    for (int b = tid * chunk; b < min(nb, (tid + 1) * chunk); ++b) {
      uint32_t v = bkey(b);
      bool in = !cut || v > thr || (v == thr && before++ < quota);
      if (in) atomicOr(&cand[b >> 5], 1u << (b & 31));
    }
    __syncthreads();
  }
  auto key = [&](int i) {
    if (a.mode == 2 && !((cand[(i / CAND_SIZE) >> 5] >> ((i / CAND_SIZE) & 31)) & 1)) return 0u;
    return order_key(sc[i]);
  };
  bool cut = select_largest(key, len, IDX_TOPK, hist, thr, quota);
  const int chunk = (len + nt - 1) / nt;
  int gt = 0, eq = 0;
  for (int i = tid * chunk; i < min(len, (tid + 1) * chunk); ++i) {
    uint32_t v = key(i);
    gt += cut ? v > thr : v != 0;
    eq += cut && v == thr;
  }
  cnt[tid] = gt, eqs[tid] = eq;
  __syncthreads();
  int g0 = 0, e0 = 0;
  for (int i = 0; i < tid; ++i) g0 += cnt[i], e0 += eqs[i];
  for (int i = tid * chunk; i < min(len, (tid + 1) * chunk); ++i) {
    uint32_t v = key(i);
    if (cut ? v > thr : v != 0) out[g0++ + min(e0, cut ? quota : 0)] = i;
    else if (cut && v == thr) {
      if (e0 < quota) out[g0 + e0] = i;
      ++e0;
    }
  }
}
}  // namespace ds
