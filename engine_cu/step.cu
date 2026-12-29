// One resident grid, partitioned across the active tokens.
//
// One block per SM stays resident for the whole step. Every block keeps its own copy of the residual
// stream in shared memory and repeats the cheap vector work (norms, quantisation, hyper-connection
// mixing); only the matrix products are divided between blocks. Blocks meet at counters in device
// memory, and GPUs exchange partial sums by writing them straight into each other's DecShared.
#include "step.h"
#include "select.h"

namespace ds {
namespace {

constexpr int NT = 512, NW = NT / 32, MAXP = 168;
constexpr int LAND = 60 * (8 * 256 + 128);  // landing area for weights: 60 FP4 or 30 FP8 chunks

struct Smem {
  alignas(16) DecArgs args;
  alignas(16) DecLayer layer;  // the layer being run
  alignas(16)
  bf16 h[HC][DIM];
  float v[DIM];            // current vector, unquantised
  uint8_t a[HEADS * HD / 2];  // current quantised inputs
  float sa[HEADS * HD / 64];
  float part[MAXP][16], out[MAXP * 4];
  float red[NW], rs[4];
  uint64_t bar[64], dbar[16];  // one per landing slot, for gemv and for dots
  union alignas(16) {
    struct { float s[HEADS / 2][WIN + IDX_TOPK]; bf16 kv[WIN + IDX_TOPK][8]; } at;
    struct { bf16 q[HEADS / 2][HD]; bf16 kv[8][HD]; } sc;
    struct { float q[IDX_H][IDX_D]; } ix;
    struct { uint32_t hist[256]; int cnt[NT], eqs[NT]; } sel;
    struct { float buf[HD], key[IDX_D]; } cp;
    float raw[EXPERTS];
    uint8_t land[LAND];
  };
};

struct Ctx {
  const DecArgs& a;
  Smem& m;
  DecShared& g;
  int b, nb, tid;
  unsigned xseq;
  uint32_t parity = 0;       // phase of each of this warp's gemv barriers
  uint32_t dots_parity = 0;  // phase of each dots barrier
};

DEV void wait_for(Ctx& c, volatile unsigned* p, unsigned want) {
  if ((int)(*p - want) >= 0) return;
  if (*(volatile unsigned*)&c.g.error) return;  // already failed: drain quickly
  long long t0 = clock64();
  while ((int)(*p - want) < 0)
    if (clock64() - t0 > 4000000000LL) {  // about two seconds: a peer died, give up rather than hang
      *(volatile unsigned*)&c.g.error = 1;
      return;
    }
}
#ifdef DS_PROFILE
#define MARK(i) do { if (c.b == 0 && c.tid == 0) c.g.clock[layer][k][i] = clock64(); } while (0)
#else
#define MARK(i) do {} while (0)
#endif
// Cycles since the previous LAP, added to section i.
#ifdef DS_PROFILE
#define LAP(i) do { __syncthreads(); if (c.b == 0 && c.tid == 0) { long long t_ = clock64(); c.g.lap[i] += t_ - c.g.last; c.g.last = t_; } __syncthreads(); } while (0)
#define XLAP(i) do { if (c.b == 0) { long long t_ = clock64(); c.g.lap[i] += t_ - c.g.last; c.g.last = t_; } } while (0)
#else
#define XLAP(i) do {} while (0)
#define LAP(i) do {} while (0)
#endif
// All blocks of this GPU.
DEV void barrier(Ctx& c, int layer, int k) {
  __syncthreads();
  MARK(0);
  if (c.tid == 0) {
    __threadfence();
    // Consecutive positions share the compressor's input pair and attend
    // to one another's freshly written KV. Independent sequences never wait.
    const bool joint = c.a.group > 1 && (k == 0 || k == 1 || (k == 5 && c.a.draft));
    auto* count = &(&c.g - (joint ? c.a.offset : 0))->count[layer][k];
    atomicAdd(count, 1u);
    wait_for(c, count, c.nb * (joint ? c.a.group : 1));
    __threadfence();
  }
  __syncthreads();
  MARK(1);
}
// All blocks of all GPUs. Data for peers must already be written to them.
DEV void xbarrier(Ctx& c, int layer, int k) {
  if (c.a.tp == 1) return barrier(c, layer, k);
  ++c.xseq;
  __syncthreads();
  MARK(0);
  if (c.tid == 0) {
    __threadfence_system();
    XLAP(17);
    const unsigned n = atomicAdd(&c.g.count[layer][k], 1u), want = n - n % c.nb + c.nb;
    if (n + 1 == want) {
      __threadfence_system();
      for (int r = 0; r < c.a.tp; ++r)
        if (r != c.a.rank) *(volatile unsigned*)&c.a.peer[r]->flag[c.a.rank] = c.xseq;
    }
    wait_for(c, &c.g.count[layer][k], want);
    XLAP(18);
    for (int r = 0; r < c.a.tp; ++r)
      if (r != c.a.rank) wait_for(c, &c.g.flag[r], c.xseq);
    __threadfence_system();
    XLAP(19);
  }
  __syncthreads();
  MARK(1);
}

struct GJob {
  const uint8_t *w, *s;
  const uint8_t* a;  // shared memory: [kb][4][8]
  const float* sa;   // shared memory: [kb]
};
DEV GJob rg_job(const uint8_t* w, const uint8_t* s, int rg, int kb, bool fp4, const uint8_t* a, const float* sa) {
  return {w + (size_t)rg * kb * (fp4 ? 256 : 512), s + (size_t)rg * pad8(kb) * 16, a, sa};
}

DEV void bulk_copy(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src), "r"(bytes),
                  "r"((uint32_t)__cvta_generic_to_shared(bar)) : "memory");
}
DEV void bar_expect(uint64_t* bar, int bytes) {
  asm volatile("{ .reg .b64 t; mbarrier.arrive.expect_tx.shared::cta.b64 t, [%0], %1; }"
               :: "r"((uint32_t)__cvta_generic_to_shared(bar)), "r"(bytes) : "memory");
}
DEV void bar_wait(uint64_t* bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.b32 %0, 1, 0, p; }"
                 : "=r"(done) : "r"((uint32_t)__cvta_generic_to_shared(bar)), "r"(parity) : "memory");
  } while (!done);
}

// out[j][16] = W_j * a_j for nj row groups. The input dimension is cut into chunks of 8 kb, each one
// contiguous block of weights and one of scales. All chunks that fit are requested at once with bulk
// copies into shared memory, so the wait is one memory latency plus the transfer. Chunk sums are
// added in a fixed order so that every GPU gets the same bits.
template <bool FP4, class J>
DEV void gemv(Ctx& c, int nj, int kb, J job, float* out) {
  constexpr int WB = FP4 ? 8 : 16, SLOT = 8 * 32 * WB + 128, CAP = LAND / SLOT;
  const int warp = c.tid >> 5, lane = c.tid & 31, r = lane >> 2, q = lane & 3;
  const int cpj = (kb + 7) / 8, total = nj * cpj;
  for (int base = 0; base < total; base += CAP) {
    const int n = min(CAP, total - base);
    if (lane == 0)
      for (int i = warp; i < n; i += NW) {
        const int k0 = (base + i) % cpj * 8, bytes = min(8, kb - k0) * 32 * WB;
        const GJob g = job((base + i) / cpj);
        uint8_t* slot = c.m.land + i * SLOT;
        bar_expect(&c.m.bar[i], bytes + 128);
        bulk_copy(slot, g.s + k0 * 16, 128, &c.m.bar[i]);
        bulk_copy(slot + 128, g.w + (size_t)k0 * 32 * WB, bytes, &c.m.bar[i]);
      }
    for (int i = warp, t = 0; i < n; i += NW, ++t) {
      const int k0 = (base + i) % cpj * 8, nk = min(8, kb - k0);
      const GJob g = job((base + i) / cpj);
      const uint8_t *slot = c.m.land + i * SLOT, *in = g.a + k0 * 32 + q * 8;
      const float* sa = g.sa + k0;
      bar_wait(&c.m.bar[i], (c.parity >> t) & 1);
      c.parity ^= 1u << t;
      float a0 = 0, a1 = 0;
      const uint2 s0 = *(const uint2*)(slot + r * 8), s1 = *(const uint2*)(slot + (r + 8) * 8);
      auto step = [&](int u) {
        uint32_t f[4], b[2] = {0, 0};
        const uint8_t* p = slot + 128 + u * 32 * WB + lane * WB;
        if constexpr (FP4) {
          uint2 v = *(const uint2*)p;
          f[0] = fp4_to_fp8(v.x), f[1] = fp4_to_fp8(v.x >> 16), f[2] = fp4_to_fp8(v.y), f[3] = fp4_to_fp8(v.y >> 16);
        } else {
          uint4 v = *(const uint4*)p;
          f[0] = v.x, f[1] = v.y, f[2] = v.z, f[3] = v.w;
        }
        if (lane < 4) {
          uint2 v = *(const uint2*)(in + u * 32);
          b[0] = v.x, b[1] = v.y;
        }
        float x[4] = {0, 0, 0, 0};
        mma_fp8(x, f, b);
        const float w = sa[u];
        a0 += x[0] * (e8((u < 4 ? s0.x : s0.y) >> (8 * (u & 3))) * w);
        a1 += x[2] * (e8((u < 4 ? s1.x : s1.y) >> (8 * (u & 3))) * w);
      };
      if (nk == 8) {
#pragma unroll
        for (int u = 0; u < 8; ++u) step(u);
      } else {
        for (int u = 0; u < nk; ++u) step(u);
      }
      if (q == 0) c.m.part[base + i][r] = a0, c.m.part[base + i][r + 8] = a1;
    }
    __syncthreads();
  }
  for (int i = c.tid; i < nj * 16; i += NT) {
    float v = 0;
    for (int k = 0; k < cpj; ++k) v += c.m.part[(i >> 4) * cpj + k][i & 15];
    out[i] = v;
  }
  __syncthreads();
}
DEV void unpack8(uint4 u, float* v) {
  v[0] = lo_f(u.x), v[1] = hi_f(u.x), v[2] = lo_f(u.y), v[3] = hi_f(u.y);
  v[4] = lo_f(u.z), v[5] = hi_f(u.z), v[6] = lo_f(u.w), v[7] = hi_f(u.w);
}
// Quantise n values of shared memory into (a, sa).
DEV void quant_vec(Ctx& c, const float* v, int n, uint8_t* a, float* sa) {
  for (int i = c.tid; i < n / 32; i += NT) sa[i] = e8(quant32(v + i * 32, a + i * 32));
  __syncthreads();
}
DEV void norm_vec(Ctx& c, float* v, int n, const bf16* w) {
  uint4 wv[2];
  const uint4* wp = (const uint4*)w;
#pragma unroll
  for (int j = 0; j < 2; ++j)
    if (c.tid + j * NT < n / 8) wv[j] = wp[c.tid + j * NT];
  float ss = 0;
  for (int i = c.tid; i < n; i += NT) ss += v[i] * v[i];
  const float rs = rsqrtf(block_sum(ss, c.m.red) / n + NORM_EPS);
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    if (c.tid + j * NT >= n / 8) continue;
    float x[8], *p = v + (c.tid + j * NT) * 8;
    unpack8(wv[j], x);
    for (int e = 0; e < 8; ++e) p[e] = rb(x[e] * (p[e] * rs));
  }
  __syncthreads();
}
DEV void load_vec(Ctx& c, const bf16* p, int n, float* v) {
  for (int i = c.tid; i < n / 8; i += NT) unpack8(((const uint4*)p)[i], v + i * 8);
  __syncthreads();
}
// Dot products of v[0..DIM) with bf16 rows; emit(i, value) runs once per row. Rows arrive by bulk copy
// and are split between four warps.
template <class R, class F>
DEV void dots(Ctx& c, int n, R row, F emit) {
  constexpr int BYTES = DIM * 2, CAP = LAND / BYTES / 4 * 4, PER = 4;
  const int warp = c.tid >> 5, lane = c.tid & 31;
  for (int base = 0; base < n; base += CAP) {
    const int m = min(CAP, n - base);
    for (int i = 0; i < m; ++i)
      if (c.tid == (i % NW) * 32) {
        bar_expect(&c.m.dbar[i], BYTES);
        bulk_copy(c.m.land + i * BYTES, row(base + i), BYTES, &c.m.dbar[i]);
      }
    for (int i = warp / PER; i < m; i += NW / PER) {
      bar_wait(&c.m.dbar[i], (c.dots_parity >> i) & 1);
      const uint4* p = (const uint4*)(c.m.land + i * BYTES);
      float s = 0;
      for (int j = (warp % PER) * 32 + lane; j < DIM / 8; j += PER * 32) {
        uint4 u = p[j];
        const float* x = c.m.v + j * 8;
        s += lo_f(u.x) * x[0] + hi_f(u.x) * x[1] + lo_f(u.y) * x[2] + hi_f(u.y) * x[3];
        s += lo_f(u.z) * x[4] + hi_f(u.z) * x[5] + lo_f(u.w) * x[6] + hi_f(u.w) * x[7];
      }
      for (int o = 16; o; o >>= 1) s += __shfl_down_sync(~0u, s, o);
      if (lane == 0) c.m.part[i][warp % PER] = s;
    }
    c.dots_parity ^= (1u << m) - 1;
    __syncthreads();
    if (c.tid < m) emit(base + c.tid, (c.m.part[c.tid][0] + c.m.part[c.tid][1]) + (c.m.part[c.tid][2] + c.m.part[c.tid][3]));
    __syncthreads();
  }
}

// h = post * y + comb^T h, with y the sum of all ranks' partial results. Also computes the reciprocal
// norm of the new stream for the next mix_project.
DEV void absorb(Ctx& c, int which, int next) {
  float mix[MIX];
  for (int i = 0; i < MIX / 4; ++i) *(float4*)(mix + i * 4) = ((const float4*)c.g.mix[which])[i];
  const float4* y = (const float4*)c.g.reduced[which];
  float ss = 0;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int i = c.tid + j * NT;
    if (i >= DIM / 4) continue;
    const float4 s = y[i];
    const float v[4] = {rb(s.x), rb(s.y), rb(s.z), rb(s.w)};
    float r[HC][4];
    for (int k = 0; k < HC; ++k) {
      uint2 u = ((const uint2*)c.m.h[k])[i];
      r[k][0] = lo_f(u.x), r[k][1] = hi_f(u.x), r[k][2] = lo_f(u.y), r[k][3] = hi_f(u.y);
    }
    for (int k = 0; k < HC; ++k) {
      float n[4];
      for (int e = 0; e < 4; ++e) {
        float x = 0;
        for (int q = 0; q < HC; ++q) x += mix[8 + q * HC + k] * r[q][e];
        n[e] = rb(mix[4 + k] * v[e] + x);
        ss += n[e] * n[e];
      }
      ((uint2*)c.m.h[k])[i] = {pack_b(n[0], n[1]), pack_b(n[2], n[3])};
    }
  }
  ss = block_sum(ss, c.m.red);
  if (c.tid == 0) c.m.rs[next] = rsqrtf(ss / (HC * DIM) + NORM_EPS);
  __syncthreads();
}
DEV void stream_norm(Ctx& c, int which) {
  float ss = 0;
  for (int i = c.tid; i < HC * DIM; i += NT) {
    float v = b2f(c.m.h[0][i]);
    ss += v * v;
  }
  ss = block_sum(ss, c.m.red);
  if (c.tid == 0) c.m.rs[which] = rsqrtf(ss / (HC * DIM) + NORM_EPS);
  __syncthreads();
}
// v = norm(sum_c pre[c] h[c])
DEV void collapse(Ctx& c, const float* pre, const bf16* w) {
  float p[HC];
  for (int i = 0; i < HC; ++i) p[i] = pre[i];
  for (int d = c.tid; d < DIM; d += NT) {
    float v = 0;
    for (int k = 0; k < HC; ++k) v += p[k] * b2f(c.m.h[k][d]);
    c.m.v[d] = rb(v);
  }
  __syncthreads();
  norm_vec(c, c.m.v, DIM, w);
}
// This block's part of the hyper-connection projection: 160 inputs of all 24 rows.
DEV void mix_project(Ctx& c, const DecLayer& L, int which) {
  constexpr int SPAN = HC * DIM / 128;
  for (int b = c.b; b < 128; b += c.nb) {
    if (c.tid < MIX * 20) {
      int row = c.tid / 20, k = c.tid % 20;
      const float* f = L.hc_fn[which] + (size_t)row * HC * DIM + b * SPAN + k * 8;
      const bf16* x = c.m.h[0] + b * SPAN + k * 8;
      float4 f0 = ((const float4*)f)[0], f1 = ((const float4*)f)[1];
      c.m.out[c.tid] = f0.x * b2f(x[0]) + f0.y * b2f(x[1]) + f0.z * b2f(x[2]) + f0.w * b2f(x[3]) +
                       f1.x * b2f(x[4]) + f1.y * b2f(x[5]) + f1.z * b2f(x[6]) + f1.w * b2f(x[7]);
    }
    __syncthreads();
    if (c.tid < MIX) {
      float v = 0;
      for (int k = 0; k < 20; ++k) v += c.m.out[c.tid * 20 + k];
      c.g.mix_raw[which][b][c.tid] = v;
    }
    __syncthreads();
  }
}
// One block turns the projections into mixing coefficients.
DEV void mix_finish(Ctx& c, const DecLayer& L, int which) {
  constexpr int PER = 16;  // threads per row, 8 partial sums each
  if (c.tid < MIX * PER) {
    const int row = c.tid / PER, k = c.tid % PER;
    float p[8], v = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = c.g.mix_raw[which][k * 8 + i][row];
    for (int i = 0; i < 8; ++i) v += p[i];
    c.m.out[c.tid] = v;
  }
  __syncthreads();
  if (c.tid < MIX) {
    float v = 0;
    for (int k = 0; k < PER; ++k) v += c.m.out[c.tid * PER + k];
    c.m.raw[c.tid] = v * c.m.rs[which];
  }
  __syncthreads();
  if (c.tid >= 32) return;
  const float *scale = L.hc_scale[which], *base = L.hc_base[which], *raw = c.m.raw;
  float* out = c.g.mix[which];
  const int lane = c.tid, e = lane & 15;
  if (lane < 4) out[lane] = 1.f / (1.f + expf(-(raw[lane] * scale[0] + base[lane]))) + HC_EPS;
  else if (lane < 8) out[lane] = 2.f / (1.f + expf(-(raw[lane] * scale[1] + base[lane])));
  float x = raw[8 + e] * scale[2] + base[8 + e];
  auto rsum = [](float v) { v += __shfl_xor_sync(~0u, v, 1); return v + __shfl_xor_sync(~0u, v, 2); };
  auto csum = [](float v) { v += __shfl_xor_sync(~0u, v, 4); return v + __shfl_xor_sync(~0u, v, 8); };
  float m = fmaxf(x, __shfl_xor_sync(~0u, x, 1));
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
  x = expf(x - m);
  x = x / rsum(x) + HC_EPS;
  x = x / (csum(x) + HC_EPS);
  for (int i = 1; i < SINKHORN_ITERS; ++i) {
    x = x / (rsum(x) + HC_EPS);
    x = x / (csum(x) + HC_EPS);
  }
  if (lane < 16) out[8 + e] = x;
}

// Write this token's window KV; for a compressing layer also its latent and index key.
DEV void cache_update(Ctx& c, const DecLayer& L, int layer) {
  auto& s = c.m.cp;
  const DecArgs& a = c.a;
  const int tid = c.tid;
  load_vec(c, c.g.kv, HD, s.buf);
  norm_vec(c, s.buf, HD, L.kv_norm);
  const float2* rt = L.rope + (size_t)a.pos * (RD / 2);
  if (tid < RD / 2) rope(s.buf[HD - RD + 2 * tid], s.buf[HD - RD + 2 * tid + 1], rt[tid]);
  __syncthreads();
  if (tid < HD / 32) fake_fp8(s.buf + tid * 32);
  __syncthreads();
  if (a.draft) {
    c.g.kv[tid] = f2b(s.buf[tid]);
    return;
  }
  if (tid < HD) L.win[((size_t)a.seq * a.ring + a.pos % a.ring) * HD + tid] = f2b(s.buf[tid]);
  if (!L.comp_wkv) return;
  float* st = L.comp_state + (size_t)a.seq * 2 * HD;
  if (L.ratio == 2 && a.offset) st = (&c.g - 1)->cv[0];
  if ((a.pos + 1) % L.ratio == 0) {
    float v = c.g.cv[0][tid];
    if (L.ratio == 2) {
      float s0 = st[HD + tid], s1 = c.g.cv[1][tid], m = fmaxf(s0, s1), x = expf(s0 - m), y = expf(s1 - m);
      v = st[tid] * (x / (x + y)) + v * (y / (x + y));
    }
    s.buf[tid] = rb(v);
    __syncthreads();
    norm_vec(c, s.buf, HD, L.comp_norm);
    const int group = a.pos / L.ratio;
    rt = L.rope + (size_t)group * L.ratio * (RD / 2);
    for (int n = tid >> 5; n < IDX_D; n += NW) {
      float k = 0;
      for (int i = tid & 31; i < HD; i += 32) k += b2f(L.idx_wk[(size_t)n * HD + i]) * s.buf[i];
      for (int o = 16; o; o >>= 1) k += __shfl_down_sync(~0u, k, o);
      if ((tid & 31) == 0) s.key[n] = rb(k);
    }
    __syncthreads();
    norm_vec(c, s.key, IDX_D, L.idx_knorm);
    if (tid < RD / 2) {
      rope(s.key[IDX_D - RD + 2 * tid], s.key[IDX_D - RD + 2 * tid + 1], rt[tid]);
      rope(s.buf[HD - RD + 2 * tid], s.buf[HD - RD + 2 * tid + 1], rt[tid]);
    }
    __syncthreads();
    if (tid < IDX_D / 32) fake_fp4_e8(s.key + tid * 32);
    if (tid >= 32 && tid < 32 + HD / 16) fake_fp4_e4m3(s.buf + (tid - 32) * 16);
    __syncthreads();
    const size_t at = (size_t)a.seq * L.clen + group;
    if (tid < IDX_D) L.keys[at * IDX_D + tid] = f2b(s.key[tid]);
    L.comp[at * HD + tid] = f2b(s.buf[tid]);
    __syncthreads();
  }
  if (L.ratio == 2) {
    // Only the mandatory input can change live half-pair state. Retain
    // provisional halves separately until the caller consumes their tokens.
    if (a.shadow) st = a.shadow + ((layer - 2) / 6) * 2 * HD;
    st[tid] = c.g.cv[0][tid], st[HD + tid] = c.g.cv[1][tid];
  }
}

DEV void index_scores(Ctx& c, const DecLayer& L, int len) {
  const int per = (len + c.nb - 1) / c.nb, j0 = c.b * per, j1 = min(len, j0 + per);
  if (j0 >= j1) return;
  auto& q = c.m.ix.q;
  load_vec(c, c.g.iq, IDX_H * IDX_D, q[0]);
  const float2* rt = L.rope + (size_t)c.a.pos * (RD / 2);
  for (int i = c.tid; i < IDX_H * RD / 2; i += NT) {
    int h = i / (RD / 2), p = i % (RD / 2);
    rope(q[h][IDX_D - RD + 2 * p], q[h][IDX_D - RD + 2 * p + 1], rt[p]);
  }
  __syncthreads();
  for (int i = c.tid; i < IDX_H * IDX_D / 32; i += NT) fake_fp4_e8(q[0] + i * 32);
  __syncthreads();
  // One warp per position; each lane owns one head.
  const int h = c.tid & 31;
  const float w = rb(c.g.wproj[h] * (1.f / sqrtf((float)IDX_D) / sqrtf((float)IDX_H)));
  for (int j = j0 + (c.tid >> 5); j < j1; j += NW) {
    const uint4* k = (const uint4*)(L.keys + ((size_t)c.a.seq * L.clen + j) * IDX_D);
    float s = 0;
    for (int i = 0; i < IDX_D / 8; ++i) {
      uint4 u = k[i];
      const float* x = q[h] + i * 8;
      s += lo_f(u.x) * x[0] + hi_f(u.x) * x[1] + lo_f(u.y) * x[2] + hi_f(u.y) * x[3];
      s += lo_f(u.z) * x[4] + hi_f(u.z) * x[5] + lo_f(u.w) * x[6] + hi_f(u.w) * x[7];
    }
    s = fmaxf(s, 0.f) * w;
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    if (h == 0) c.a.idx_scores[j] = s;
  }
}

// Source row of the n-th packed KV position: window first, then compressed.
DEV const bf16* kv_row(const Ctx& c, const DecLayer& L, int n, int nwin, bool sel) {
  const DecArgs& a = c.a;
  if (a.draft) {
    if (n >= nwin) return (&c.g - a.offset + n - nwin)->kv;
    const int end = a.pos - a.offset;
    const int at = end - nwin + (n + WIN - (end - nwin) % WIN) % WIN;
    return L.win + ((size_t)a.seq * a.ring + at % a.ring) * HD;
  }
  if (n < nwin) return L.win + ((size_t)a.seq * a.ring + (a.pos - nwin + 1 + n) % a.ring) * HD;
  const int j = sel ? c.g.topk[n - nwin] : n - nwin;
  return L.comp + ((size_t)a.seq * L.clen + j) * HD;
}
// Scores of 8 KV positions against every local head.
DEV void attn_scores(Ctx& c, const DecLayer& L, int npos, int nwin, bool sel) {
  auto& s = c.m.sc;
  const int hl = c.a.hl;
  for (int i = c.tid; i < hl * HD / 8; i += NT) ((uint4*)s.q)[i] = ((const uint4*)c.g.q)[i];
  if (hl == 8) ((uint4*)s.q[8])[c.tid] = uint4{};
  for (int n0 = c.b * 8; n0 < npos; n0 += c.nb * 8) {
    for (int i = c.tid; i < 8 * HD / 8; i += NT) {
      int n = n0 + i / (HD / 8);
      if (n < npos) ((uint4*)s.kv)[i] = ((const uint4*)kv_row(c, L, n, nwin, sel))[i % (HD / 8)];
    }
    __syncthreads();
    const int lane = c.tid & 31, warp = c.tid >> 5, r = lane >> 2, q = lane & 3;
    for (int hg = 0; hg * 16 < hl; ++hg) {
      float x[4] = {0, 0, 0, 0};
      const bf16(*qh)[HD] = s.q + hg * 16;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int k0 = warp * 32 + k * 16 + q * 2, k1 = k0 + 8;
        uint32_t fa[4] = {*(const uint32_t*)&qh[r][k0], *(const uint32_t*)&qh[r + 8][k0],
                          *(const uint32_t*)&qh[r][k1], *(const uint32_t*)&qh[r + 8][k1]};
        uint32_t fb[2] = {*(const uint32_t*)&s.kv[r][k0], *(const uint32_t*)&s.kv[r][k1]};
        mma_bf16(x, fa, fb);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) c.m.v[(r + (i >> 1) * 8) * 128 + (q * 2 + (i & 1)) * 16 + warp] = x[i];
      __syncthreads();
      if (c.tid < 128) {
        const int h = c.tid >> 3, j = c.tid & 7;
        float v = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) v += c.m.v[c.tid * 16 + w];
        if (hg * 16 + h < hl && n0 + j < npos) c.g.score[hg * 16 + h][n0 + j] = v * (1.f / sqrtf((float)HD));
      }
      __syncthreads();
    }
  }
}
// Eight output dims of every local head, softmax included, with the query's rotation removed.
DEV void attn_values(Ctx& c, const DecLayer& L, int npos, int nwin, bool sel) {
  auto& s = c.m.at;
  const int hl = c.a.hl, tid = c.tid;
  if (c.b >= 64) return;
  for (int h = tid >> 5; h < hl; h += NW) {  // one warp per head
    float m = -1e30f, sum = 0;
    for (int i = tid & 31; i < npos; i += 32) m = fmaxf(m, s.s[h][i] = c.g.score[h][i]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    for (int i = tid & 31; i < npos; i += 32) {
      float p = expf(s.s[h][i] - m);
      sum += p;
      s.s[h][i] = rb(p);
    }
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    if ((tid & 31) == 0) c.m.out[h] = sum + expf(L.sink[h] - m);
  }
  for (int d0 = c.b * 8; d0 < HD; d0 += c.nb * 8) {
    for (int n = tid; n < npos; n += NT) *(uint4*)s.kv[n] = *(const uint4*)(kv_row(c, L, n, nwin, sel) + d0);
    __syncthreads();
    const float2* rt = L.rope + (size_t)c.a.pos * (RD / 2);
    // 8 lanes per (head, pair of dims).
    for (int i = tid >> 3; i < hl * 4; i += NT / 8) {
      const int h = i >> 2, p = i & 3;
      float x = 0, y = 0;
      for (int n = tid & 7; n < npos; n += 8) {
        uint32_t u = ((const uint32_t*)s.kv[n])[p];
        x += s.s[h][n] * lo_f(u), y += s.s[h][n] * hi_f(u);
      }
      for (int o = 1; o < 8; o <<= 1) x += __shfl_xor_sync(~0u, x, o), y += __shfl_xor_sync(~0u, y, o);
      if (tid & 7) continue;
      x = rb(x / c.m.out[h]), y = rb(y / c.m.out[h]);
      const int d = d0 + p * 2;
      if (d >= HD - RD) rope_inv(x, y, rt[(d - (HD - RD)) / 2]);
      ((uint32_t*)c.g.o)[(h * HD + d) / 2] = pack_b(x, y);
    }
    __syncthreads();
  }
}

DEV void engram(Ctx& c, const DecLayer& L, int l) {
  const DecArgs& a = c.a;
  constexpr int KB = ENG_K / 32;
  for (int b = c.tid; b < KB; b += NT) {
    const int col = b / (ENG_D / 32), sub = b % (ENG_D / 32);
    const int64_t row = a.erows[L.eng_id][col], loc = row % L.eng.part;
    const int r = row / L.eng.part;
    const __nv_fp8_e4m3* src = (const __nv_fp8_e4m3*)(L.eng.w[r] + loc * ENG_D + sub * 32);
    float s = e8(L.eng.s[r][loc * (ENG_D / 32) + sub]), v[32];
    for (int e = 0; e < 32; ++e) v[e] = rb((float)src[e] * s);
    c.m.sa[b] = e8(quant32(v, c.m.a + b * 32));
  }
  __syncthreads();
  const int all = ENG_N / 16 / a.tp, first = a.rank * all + c.b, n = (all - c.b + c.nb - 1) / c.nb;
  for (int j0 = 0; j0 < n; j0 += 6) {
    const int nj = min(6, n - j0);
    gemv<false>(c, nj, KB, [&](int j) {
      return rg_job(L.eng_wkv, L.eng_wkv_s, first + (j0 + j) * c.nb, KB, false, c.m.a, c.m.sa);
    }, c.m.out);
    for (int i = c.tid; i < nj * 8; i += NT) {
      const int at = (first + (j0 + i / 8) * c.nb) * 8 + i % 8;
      const uint32_t v = pack_b(c.m.out[2 * i], c.m.out[2 * i + 1]);
      for (int r = 0; r < a.tp; ++r) ((uint32_t*)a.peer[r]->ekv)[at] = v;
    }
  }
  xbarrier(c, l, 12);
  // 128 threads per hyper-connection copy
  const int k = c.tid >> 7, id = c.tid & 127;
  const bf16 *key = c.g.ekv + (size_t)k * DIM, *val = c.g.ekv + (size_t)HC * DIM;
  const bf16 *qw = L.eng_q + (size_t)k * DIM, *kw = L.eng_k + (size_t)k * DIM;
  float s[3] = {0, 0, 0};
  for (int i = id; i < DIM; i += 128) {
    float x = b2f(c.m.h[k][i]), y = b2f(key[i]);
    s[0] += x * x, s[1] += y * y, s[2] += x * (b2f(qw[i]) * b2f(kw[i])) * y;
  }
  for (int j = 0; j < 3; ++j) {
    for (int o = 16; o; o >>= 1) s[j] += __shfl_xor_sync(~0u, s[j], o);
    if ((c.tid & 31) == 0) c.m.part[j][c.tid >> 5] = s[j];
  }
  __syncthreads();
  for (int j = 0; j < 3; ++j) {
    s[j] = 0;
    for (int w = 0; w < 4; ++w) s[j] += c.m.part[j][k * 4 + w];
  }
  float dot = s[2] * (rsqrtf(s[0] / DIM + NORM_EPS) * rsqrtf(s[1] / DIM + NORM_EPS)) * (1.f / sqrtf((float)DIM));
  float g = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
  g = 1.f / (1.f + expf(-g));
  __syncthreads();
  for (int i = id; i < DIM; i += 128) c.m.h[k][i] = f2b(b2f(c.m.h[k][i]) + g * b2f(val[i]));
  __syncthreads();
}

// Same result as warp_top6, with one thread per expert. In: scores in raw, biases in out.
DEV void route(Ctx& c, int* e, float* w, int experts, int top) {
  const int warp = c.tid >> 5;
  float v = c.tid < experts ? c.m.raw[c.tid] + c.m.out[c.tid] : -INFINITY, sum = 0;
  for (int k = 0; k < top; ++k) {
    float x = v;
    int at = c.tid;
    auto take = [&](float u, int j) { if (u > x || (u == x && j < at)) x = u, at = j; };
    for (int o = 16; o; o >>= 1) take(__shfl_xor_sync(~0u, x, o), __shfl_xor_sync(~0u, at, o));
    if ((c.tid & 31) == 0) c.m.part[warp][0] = x, c.m.part[warp][1] = __int_as_float(at);
    __syncthreads();
    x = -INFINITY, at = EXPERTS;
#pragma unroll
    for (int i = 0; i < EXPERTS / 32; ++i) take(c.m.part[i][0], __float_as_int(c.m.part[i][1]));
    __syncthreads();
    e[k] = at;
    w[k] = c.m.raw[at];
    sum += w[k];
    if (c.tid == at) v = -INFINITY;
  }
  for (int k = 0; k < top; ++k) w[k] = w[k] / (sum + 1e-20f) * ROUTE_SCALE;
}

// A single naturally aligned system-scope transfer contains the complete
// float and its generation. Blocks split the local fold over output dimensions.
// The next exchange depends on the local barrier, preventing slot reuse
// while a peer is still consuming this one.
DEV void exchange(Ctx& c, int which, int layer, int first, int n) {
  const unsigned tag = (c.a.step << 8) | unsigned(layer + 1);
  for (int i = c.tid; i < n * 16; i += NT) {
    int at = (first + i / 16 * c.nb) * 16 + i % 16;
    uint64_t value = (uint64_t(tag) << 32) | __float_as_uint(c.m.out[i]);
    for (int r = 0; r < c.a.tp; ++r) {
      auto* dst = &c.a.peer[r]->recv[which][c.a.rank][at];
      asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(dst), "l"(value) : "memory");
    }
  }
}
DEV void collect(Ctx& c, int which, int layer) {
  const unsigned tag = (c.a.step << 8) | unsigned(layer + 1);
  const long long start = clock64();
  __syncthreads();
  for (int i = c.b * NT + c.tid; i < DIM; i += c.nb * NT) {
    float sum = 0;
    for (int r = 0; r < c.a.tp; ++r) {
      uint64_t value;
      auto* src = &c.g.recv[which][r][i];
      for (;;) {
        asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(src) : "memory");
        if (unsigned(value >> 32) == tag) break;
        if (clock64() - start > 4000000000LL || *(volatile unsigned*)&c.g.error) {
          *(volatile unsigned*)&c.g.error = 1;
          value = 0x7fc00000u;
          break;
        }
      }
      sum += __uint_as_float(unsigned(value));
    }
    c.g.reduced[which][i] = sum;
  }
  barrier(c, layer, which ? 10 : 7);
}

// Dense projections share the weight stream across up to eight tokens.
// Each warp computes a 16x8 tile over the same 256-wide K slices used by
// the single-column path. Reduce K slices in order for greedy parity.
DEV void grid_sync(Ctx& c, int layer, int phase) {
  __syncthreads();
  if (!c.tid) {
    __threadfence();
    auto* count = &(&c.g - blockIdx.y)->count[layer][phase];
    atomicAdd(count, 1u);
    wait_for(c, count, c.nb * gridDim.y);
    __threadfence();
  }
  __syncthreads();
}
template<int Phase, int KB>
DEV void packed_projection(Ctx& c, const DecLayer& L, int layer) {
  const int tid = c.tid, lane = tid & 31, r = lane / 4, q = lane % 4;
  const int row = blockIdx.y % 8, rows = min(8, int(gridDim.y - blockIdx.y) + row);
  DecShared* group = &c.g - row;
  const int width = Phase == 2 ? c.a.hl * HD : KB * 32;
  for (int i = c.b * NT + tid; i < width / 16; i += c.nb * NT)
    ((uint4*)c.g.packed)[i] = ((uint4*)c.m.a)[i];
  if (c.b == 0) {
    if (tid < width / 32) c.g.packed_scale[tid] = c.m.sa[tid];
    if (!tid) c.g.position = c.a.pos;
  }
  grid_sync(c, layer, 13 + Phase);

  const int primary = Phase == 0 ? QLORA / 16 : Phase == 1 ? c.a.hl * HD / 16 : c.a.gl * OLORA / 16;
  int secondary = Phase == 0 ? HD / 16 : 0;
  if constexpr (Phase == 1)
    if (L.idx_wq_b)
      for (int i = 0; i < rows; ++i)
        if ((group[i].position + 1) / L.ratio > IDX_TOPK) secondary = IDX_H * IDX_D / 16;
  const int block = row * c.nb + c.b, blocks = rows * c.nb;
  constexpr int CP = KB / 8, TILE = 80 / CP;
  auto* tmp = (float (*)[8][16])c.m.land;
  for (int start = block; start < primary + secondary; start += TILE * blocks) {
    const int n = min(TILE, (primary + secondary - start + blocks - 1) / blocks);
    for (int work = tid / 32; work < n * CP; work += NW) {
      const int rg = start + work / CP * blocks, k0 = work % CP * 8;
      const int off = Phase == 2 ? (rg / (OLORA / 16)) * KB : 0;
      const bool alt = rg >= primary;
      const uint8_t* w = Phase == 0 ? (alt ? L.wkv : L.wq_a) : Phase == 1 ? (alt ? L.idx_wq_b : L.wq_b) : L.wo_a;
      const uint8_t* sf = Phase == 0 ? (alt ? L.wkv_s : L.wq_a_s) : Phase == 1 ? (alt ? L.idx_wq_b_s : L.wq_b_s) : L.wo_a_s;
      int k = (rg - (alt ? primary : 0)) * KB + k0;
      const auto* wp = (const uint4*)w + k * 32 + lane;
      const auto* sp = (const uint2*)sf + k * 2;
      auto sw0 = sp[r], sw1 = sp[r + 8];
      const auto* x = (const uint2*)group[min(r, rows - 1)].packed + (off + k0) * 4 + q;
      const auto* sx = group[min(q * 2, rows - 1)].packed_scale + off + k0;
      const auto* sy = group[min(q * 2 + 1, rows - 1)].packed_scale + off + k0;
      float acc[4] = {};
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        uint4 f = wp[u * 32];
        uint2 v = x[u * 4];
        uint32_t a[4] = {f.x, f.y, f.z, f.w}, b[2] = {v.x, v.y};
        float val[4] = {};
        mma_fp8(val, a, b);
        float s0 = e8((u < 4 ? sw0.x : sw0.y) >> (8 * (u & 3)));
        float s1 = e8((u < 4 ? sw1.x : sw1.y) >> (8 * (u & 3)));
        acc[0] += val[0] * (s0 * sx[u]);
        acc[1] += val[1] * (s0 * sy[u]);
        acc[2] += val[2] * (s1 * sx[u]);
        acc[3] += val[3] * (s1 * sy[u]);
      }
      for (int i = 0; i < 4; ++i) tmp[work][q * 2 + i % 2][r + i / 2 * 8] = acc[i];
    }
    __syncthreads();
    for (int i = tid; i < n * 8 * 8; i += NT) {
      const int t = i / 8 % 8, d = i % 8 * 2, j = i / 64, rg = start + j * blocks;
      if (t >= rows) continue;
      float v = 0, w = 0;
#pragma unroll
      for (int k = 0; k < CP; ++k) {
        v += tmp[j * CP + k][t][d];
        w += tmp[j * CP + k][t][d + 1];
      }
      auto& g = group[t];
      bf16* out = nullptr;
      if constexpr (Phase == 0) out = rg < primary ? g.qa : g.kv;
      if constexpr (Phase == 1) {
        out = rg < primary ? g.q : g.iq;
        int col = (rg * 16 + d) % HD;
        if (rg < primary && col >= HD - RD) {
          v = rb(v), w = rb(w);
          rope(v, w, L.rope[size_t(g.position) * (RD / 2) + (col - HD + RD) / 2]);
        }
      }
      if constexpr (Phase == 2) out = g.o1;
      ((uint32_t*)out)[(rg - (rg >= primary ? primary : 0)) * 8 + d / 2] = pack_b(v, w);
    }
    __syncthreads();
  }
}

DEV void attention_half(Ctx& c, const DecLayer& L, int l, const float* pre, bool& sel) {
  const DecArgs& a = c.a;
  Smem& m = c.m;
  const int b = c.b, nb = c.nb, tid = c.tid;
  const bool packed = gridDim.y >= (a.tp == 8 ? 8 : 6);
  const bool comp_src = L.comp_wkv, indexing = L.idx_wq_b && (a.pos + 1) / L.ratio > IDX_TOPK;
  // Phase 0: q_a, kv, hyper-connection projection
  LAP(0);
  mix_project(c, L, 0);
  LAP(1);
  collapse(c, pre, L.attn_norm);
  LAP(2);
  quant_vec(c, m.v, DIM, m.a, m.sa);
  LAP(3);
  constexpr int QA = QLORA / 16, KV = HD / 16;
  if (packed) packed_projection<0, DIM / 32>(c, L, l);
  else for (int j = b; j < QA + KV; j += nb * 8) {
    const int n = min(8, (QA + KV - j + nb - 1) / nb);
    gemv<false>(c, n, DIM / 32, [&](int i) {
      const int k = j + i * nb;
      return k >= QA ? rg_job(L.wkv, L.wkv_s, k - QA, DIM / 32, false, m.a, m.sa)
                     : rg_job(L.wq_a, L.wq_a_s, k, DIM / 32, false, m.a, m.sa);
    }, m.out);
    if (tid < n * 16) {
      const int k = j + tid / 16 * nb;
      (k >= QA ? c.g.kv + (k - QA) * 16 : c.g.qa + k * 16)[tid % 16] = f2b(m.out[tid]);
    }
  }
  if (comp_src || indexing) {
    const int ncv = comp_src ? (L.ratio == 2 ? 2 * HD : HD) : 0, n = ncv + (indexing ? IDX_H : 0);
    dots(c, (n - b + nb - 1) / nb, [&](int i) {
      const int r = b + i * nb;
      return r >= ncv ? L.idx_wproj + (size_t)(r - ncv) * DIM
                      : r < HD ? L.comp_wkv + (size_t)r * DIM : L.comp_wgate + (size_t)(r - HD) * DIM;
    }, [&](int i, float v) {
      const int r = b + i * nb;
      if (r >= ncv) c.g.wproj[r - ncv] = rb(v);
      else c.g.cv[0][r] = v;
    });
  }
  LAP(4);
  if (packed) grid_sync(c, l, 0); else barrier(c, l, 0);
  LAP(0);

  // Phase 1: q_b, caches, mixing coefficients
  load_vec(c, c.g.qa, QLORA, m.v);
  norm_vec(c, m.v, QLORA, L.q_norm);
  quant_vec(c, m.v, QLORA, m.a, m.sa);
  LAP(5);
  if (packed) packed_projection<1, QLORA / 32>(c, L, l);
  else if (b < nb - 2) {  // the last two blocks do the serial work below
    const int nb = c.nb - 2;
    const int all = a.hl * HD / 16, idx = indexing ? IDX_H * IDX_D / 16 : 0;
    const int n = (all + idx - b + nb - 1) / nb;
    const float2* rt = L.rope + (size_t)a.pos * (RD / 2);
    for (int j0 = 0; j0 < n; j0 += 8) {
      const int nj = min(8, n - j0);
      gemv<false>(c, nj, QLORA / 32, [&](int j) {
        const int rg = b + (j0 + j) * nb;
        return rg < all ? rg_job(L.wq_b, L.wq_b_s, rg, QLORA / 32, false, m.a, m.sa)
                        : rg_job(L.idx_wq_b, L.idx_wq_b_s, rg - all, QLORA / 32, false, m.a, m.sa);
      }, m.out);
      for (int i = tid; i < nj * 8; i += NT) {
        const int rg = b + (j0 + i / 8) * nb, e = i % 8;
        float x = rb(m.out[2 * i]), y = rb(m.out[2 * i + 1]);
        if (rg >= all) {
          ((uint32_t*)c.g.iq)[(rg - all) * 8 + e] = pack_b(x, y);
          continue;
        }
        const int d = (rg * 16 + 2 * e) % HD;
        if (d >= HD - RD) rope(x, y, rt[(d - (HD - RD)) / 2]);
        ((uint32_t*)c.g.q)[rg * 8 + e] = pack_b(x, y);
      }
    }
  }
  LAP(6);
  if (b == nb - 1) cache_update(c, L, l);
  if (b == nb - 2) mix_finish(c, L, 0);
  if (packed) grid_sync(c, l, 1); else barrier(c, l, 1);

  if (indexing) {
    const int len = (a.pos + 1) / L.ratio;
    index_scores(c, L, len);
    barrier(c, l, 2);
    if (b == 0) {
      const bool cands = a.pos + 1 > CAND_BLOCKS * CAND_SIZE && L.ratio == 1;
      SeqTok st{a.seq, a.pos};
      __shared__ SeqTok sst;
      if (tid == 0) sst = st;
      IndexArgs ia{};
      ia.st = &sst, ia.scores = a.idx_scores, ia.cand = a.idx_cand, ia.topk = c.g.topk;
      ia.ratio = L.ratio, ia.cand_words = a.cand_words;
      ia.mode = cands ? (comp_src ? 1 : 2) : 0;
      __syncthreads();
      index_select(ia, 0, m.sel.hist, m.sel.cnt, m.sel.eqs);
    }
    barrier(c, l, 3);
  }
  if (L.idx_wq_b) sel = indexing;

  // Phases 2 and 3: attention
  const int nwin = min(a.draft ? a.pos - a.offset : a.pos + 1, WIN);
  const int npos = nwin + (a.draft ? DRAFT : L.ratio ? min((a.pos + 1) / L.ratio, IDX_TOPK) : 0);
  LAP(0);
  attn_scores(c, L, npos, nwin, sel);
  LAP(15);
  barrier(c, l, 4);
  LAP(0);
  attn_values(c, L, npos, nwin, sel);
  LAP(16);
  barrier(c, l, 5);

  // Phase 4: grouped output projection
  const int okb = 8 * HD / 32;
  {
    const int all = a.gl * OLORA / 16, n = (all - b + nb - 1) / nb;
    for (int i = tid; i < a.hl * HD / 32; i += NT) {
      float v[32];
      const uint4* p = (const uint4*)(c.g.o + i * 32);
#pragma unroll
      for (int j = 0; j < 4; ++j) unpack8(p[j], v + j * 8);
      m.sa[i] = e8(quant32(v, m.a + i * 32));
    }
    __syncthreads();
    if (packed) packed_projection<2, okb>(c, L, l);
    else for (int j0 = 0; j0 < n; j0 += 8) {
      const int nj = min(8, n - j0);
      gemv<false>(c, nj, okb, [&](int j) {
        const int rg = b + (j0 + j) * nb, g = rg / (OLORA / 16);
        return rg_job(L.wo_a, L.wo_a_s, rg, okb, false, m.a + g * okb * 32, m.sa + g * okb);
      }, m.out);
      for (int i = tid; i < nj * 16; i += NT) c.g.o1[(b + (j0 + i / 16) * nb) * 16 + i % 16] = f2b(m.out[i]);
    }
  }
  if (packed) grid_sync(c, l, 6); else barrier(c, l, 6);

  // Phase 5: back to the model dimension, one partial sum per GPU
  {
    const int k = a.gl * OLORA, n = (DIM / 16 - b + nb - 1) / nb;
    load_vec(c, c.g.o1, min(k, DIM), m.v);
    quant_vec(c, m.v, min(k, DIM), m.a, m.sa);
    if (k > DIM) {
      load_vec(c, c.g.o1 + DIM, k - DIM, m.v);
      quant_vec(c, m.v, k - DIM, m.a + DIM, m.sa + DIM / 32);
    }
    for (int j = 0; j < n; j += 8) {
      const int nj = min(n - j, 8), first = b + j * nb;
      gemv<false>(c, nj, k / 32, [&](int i) {
        return rg_job(L.wo_b, L.wo_b_s, first + i * nb, k / 32, false, m.a, m.sa);
      }, m.out);
      exchange(c, 0, l, first, nj);
      __syncthreads();
    }
  }
  LAP(0);
  collect(c, 0, l);
  LAP(7);
  absorb(c, 0, 1);
  LAP(8);
}

// EP ranks see different numbers of routed experts. Share each rank's
// work across the entire resident grid instead of making every sequence
// wait for the busiest sequence on the busiest rank.
template<bool Down>
DEV void routed_tiles(Ctx& c, const DecLayer& L, int layer, int local) {
  constexpr int K = Down ? INTER : DIM;
  constexpr int Rows = Down ? DIM / 16 : INTER / 8;
  constexpr int Chunk = Down ? 16 : 8;
  const int tid = c.tid, row = blockIdx.y, nrows = gridDim.y;
  auto& m = c.m;
  const int size = Down ? local * K : K;
  for (int i = c.b * NT + tid; i < size / 16; i += c.nb * NT)
    ((uint4*)c.g.packed)[i] = ((uint4*)m.a)[i];
  if (c.b == 0 && tid < size / 32) c.g.packed_scale[tid] = m.sa[tid];
  grid_sync(c, layer, Down ? 11 : 16);
  auto* first = &c.g - row;
  if (tid < nrows) m.out[tid] = first[tid].routed;
  __syncthreads();
  int count = 0;
  for (int i = 0; i < nrows; ++i) count += int(m.out[i]);
  const int block = row * c.nb + c.b, blocks = nrows * c.nb;
  int start = count * Rows * block / blocks, end = count * Rows * (block + 1) / blocks;
  // Keep the compact prefix table outside the bulk-copy landing region.
  __syncthreads();
  if (tid < nrows) m.v[tid] = m.out[tid];
  __syncthreads();
  int t = 0, base = 0;
  while (start < end) {
    while (start >= base + int(m.v[t]) * Rows) base += int(m.v[t++]) * Rows;
    int j = (start - base) / Rows, off = (start - base) % Rows;
    int n = min(end - start, Rows - off);
    auto& g = first[t];
    const int e = g.expert[j], slot = g.slot[j], input = Down ? j * K : 0;
    for (int i = tid; i < K / 16; i += NT) ((uint4*)m.a)[i] = ((uint4*)(g.packed + input))[i];
    if (tid < K / 32) m.sa[tid] = g.packed_scale[input / 32 + tid];
    __syncthreads();
    for (int i = 0; i < n; i += Chunk) {
      const int nj = min(n - i, Chunk);
      gemv<true>(c, nj, K / 32, [&](int x) {
        const int rg = off + i + x, w = Down ? 1 : rg < INTER / 16 ? 0 : 2;
        return rg_job(L.ex[w] + e * L.ex_w_bytes[w], L.ex_s[w] + e * L.ex_s_bytes[w],
                      Down ? rg : rg % (INTER / 16), K / 32, true, m.a, m.sa);
      }, m.out);
      if (tid < nj * 16) {
        int idx = (off + i) * 16 + tid;
        if constexpr (Down) ((float*)g.score)[j * DIM + idx] = m.out[tid];
        else (idx < INTER ? g.gate : g.up)[slot][idx % INTER] = f2b(m.out[tid]);
      }
      __syncthreads();
    }
    start += n;
  }
}

DEV void expert_half(Ctx& c, const DecLayer& L, int l) {
  const DecArgs& a = c.a;
  Smem& m = c.m;
  const int b = c.b, nb = c.nb, tid = c.tid, il = a.il, irg = il / 16, ikb = il / 32;
  // Phase 0: routing logits, shared expert inputs, hyper-connection projection
  mix_project(c, L, 1);
  LAP(1);
  collapse(c, c.g.mix[0], L.ffn_norm);
  LAP(2);
  quant_vec(c, m.v, DIM, m.a, m.sa);
  LAP(3);
  const int experts = a.draft ? MTP_EXPERTS : EXPERTS;
  const int top = a.draft ? MTP_TOPK : TOPK;
  dots(c, (experts - b + nb - 1) / nb, [&](int i) { return L.gate + (size_t)(b + i * nb) * DIM; },
       [&](int i, float v) { c.g.glog[b + i * nb] = v; });
  LAP(9);
  {
    for (int j0 = b; j0 < 2 * irg; j0 += nb * 8) {
      const int n = min(8, (2 * irg - j0 + nb - 1) / nb);
      gemv<false>(c, n, DIM / 32, [&](int j) {
        const int rg = j0 + j * nb, w = rg < irg ? 0 : 2;
        return rg_job(L.sh[w], L.sh_s[w], rg % irg, DIM / 32, false, m.a, m.sa);
      }, m.out);
      for (int i = tid; i < n * 16; i += NT) {
        const int rg = j0 + i / 16 * nb;
        (rg < irg ? c.g.gate : c.g.up)[TOPK][(rg % irg) * 16 + i % 16] = f2b(m.out[i]);
      }
    }
  }
  LAP(10);
  barrier(c, l, 8);
  LAP(0);

  // Phase 1: route, then both input products of the six experts
  const float* bias = a.tok == BOS ? L.gate_bias : L.gate_bias_other;
  if (tid < experts) {
    float x = c.g.glog[tid], y = bias[tid];
    m.raw[tid] = gate_score(x), m.out[tid] = y;
  }
  __syncthreads();
  LAP(21);
  int e[TOPK], ord[TOPK];
  float w[TOPK];
  route(c, e, w, experts, top);
  for (int i = 0; i < top; ++i) {  // ascending expert order, as the reference sums them
    int k = 0;
    for (int j = 0; j < top; ++j) k += e[j] < e[i];
    ord[k] = i;
  }
  // Eight ranks own disjoint ranges of complete experts. Compact only after
  // routing so score normalization still covers all six winners.
  int local = top;
  if (a.tp == 8) {
    local = 0;
    for (int i = 0; i < top; ++i) {
      const int k = ord[i];
      if (e[k] / (experts / 8) == a.rank) ord[local++] = k;
      e[k] %= experts / 8;
    }
  }
  const int width = a.tp == 8 ? INTER : il;
  const int rgx = width / 16, kbx = width / 32;
  __syncthreads();
  LAP(11);
  const bool share = a.tp == 8 && gridDim.y >= 4;
  if (share) {
    if (!b && !tid) {
      c.g.routed = local;
      for (int i = 0; i < local; ++i) c.g.expert[i] = e[ord[i]], c.g.slot[i] = ord[i];
    }
    routed_tiles<false>(c, L, l, local);
  } else if (b < nb - 1) {
    const int nb = c.nb - 1;
    const int all = 2 * local * rgx, n = (all - b + nb - 1) / nb;
    for (int j0 = 0; j0 < n; j0 += 8) {
      const int nj = min(8, n - j0);
      gemv<true>(c, nj, DIM / 32, [&](int j) {
        const int i = b + (j0 + j) * nb, k = ord[i / (2 * rgx)], r = i % (2 * rgx), v = r < rgx ? 0 : 2;
        return rg_job(L.ex[v] + e[k] * L.ex_w_bytes[v], L.ex_s[v] + e[k] * L.ex_s_bytes[v], r % rgx, DIM / 32, true, m.a, m.sa);
      }, m.out);
      for (int t = tid; t < nj * 16; t += NT) {
        const int i = b + (j0 + t / 16) * nb, k = ord[i / (2 * rgx)], r = i % (2 * rgx);
        (r < rgx ? c.g.gate : c.g.up)[k][(r % rgx) * 16 + t % 16] = f2b(m.out[t]);
      }
    }
  }
  LAP(12);
  if (b == nb - 1) mix_finish(c, L, 1);
  if (share) grid_sync(c, l, 9); else barrier(c, l, 9);
  LAP(0);

  // Phase 2: activation and output product; one partial sum per GPU
  for (int i = tid >> 2; i < local * kbx + ikb; i += NT / 4) {  // four threads per block of 32 values
    const int k = i < local * kbx ? ord[i / kbx] : TOPK, o = (i % kbx) * 32, q = tid & 3;
    const float wt = k < TOPK ? w[k] : 1.f;
    float v[8], up[8], m0 = 0;
    const uint4 gw = ((const uint4*)(c.g.gate[k] + o))[q], uw = ((const uint4*)(c.g.up[k] + o))[q];
    unpack8(gw, v), unpack8(uw, up);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float g = fminf(v[j], SWIGLU_LIMIT), u = fmaxf(-SWIGLU_LIMIT, fminf(up[j], SWIGLU_LIMIT));
      v[j] = rb(wt * (g / (1.f + expf(-g)) * u));
      m0 = fmaxf(m0, fabsf(v[j]));
    }
    const uint32_t quad = 0xfu << (tid & 28);  // the last quads of the block may have no work
    m0 = fmaxf(m0, __shfl_xor_sync(quad, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(quad, m0, 2));
    const int ex = fp8_scale_exp(m0);
    const float inv = __uint_as_float((uint32_t)(254 - ex) << 23);
    // values 8q .. 8q+7: two words of the fragment order in common.h
    uint32_t* dst = (uint32_t*)(m.a + i * 32);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int k0 = q * 8 + j * 4;
      dst[(k0 % 16) / 4 * 2 + k0 / 16] = e4m3x2(v[j * 4] * inv, v[j * 4 + 1] * inv) | (e4m3x2(v[j * 4 + 2] * inv, v[j * 4 + 3] * inv) << 16);
    }
    if (q == 0) m.sa[i] = e8(ex);
  }
  __syncthreads();
  LAP(13);
  if (share) {
    // Preserve the shared expert activation while other CTAs process the
    // routed streams. Its output is added after the ordered expert sum.
    for (int i = tid; i < il / 16; i += NT)
      ((uint4*)m.a)[(TOPK * INTER) / 16 + i] = ((uint4*)m.a)[local * INTER / 16 + i];
    if (tid < ikb) m.sa[TOPK * INTER / 32 + tid] = m.sa[local * kbx + tid];
    __syncthreads();
    routed_tiles<true>(c, L, l, local);
    grid_sync(c, l, 17);
    for (int first = b; first < DIM / 16; first += nb * 16) {
      const int n = min(16, (DIM / 16 - first + nb - 1) / nb);
      gemv<false>(c, n, ikb, [&](int j) {
        return rg_job(L.sh[1], L.sh_s[1], first + j * nb, ikb, false, m.a + TOPK * INTER, m.sa + TOPK * INTER / 32);
      }, m.out);
      if (tid < n * 16) {
        const int i = (first + tid / 16 * nb) * 16 + tid % 16;
        float sum = 0;
        for (int j = 0; j < local; ++j) sum += ((const float*)c.g.score)[j * DIM + i];
        m.out[tid] += sum;
      }
      exchange(c, 1, l, first, n);
      __syncthreads();
    }
  } else {
    const int tiles = max(1, min(16, MAXP / max(1, local * ((kbx + 7) / 8))));
    for (int first = b; first < DIM / 16; first += nb * tiles) {
      const int n = min(tiles, (DIM / 16 - first + nb - 1) / nb);
      float* ex = m.v;
      gemv<true>(c, n * local, kbx, [&](int j) {
        const int k = ord[j % local];
        return rg_job(L.ex[1] + e[k] * L.ex_w_bytes[1], L.ex_s[1] + e[k] * L.ex_s_bytes[1],
                      first + j / local * nb, kbx, true, m.a + j % local * kbx * 32, m.sa + j % local * kbx);
      }, ex);
      gemv<false>(c, n, ikb, [&](int j) {
        return rg_job(L.sh[1], L.sh_s[1], first + j * nb, ikb, false, m.a + local * kbx * 32, m.sa + local * kbx);
      }, m.out);
      for (int i = tid; i < n * 16; i += NT) {
        float s = 0;
        for (int k = 0; k < local; ++k) s += ex[(i / 16 * local + k) * 16 + i % 16];
        m.out[i] += s;
      }
      exchange(c, 1, l, first, n);
      __syncthreads();
    }
  }
  LAP(14);
  collect(c, 1, l);
  LAP(7);
  absorb(c, 1, 0);
  LAP(8);
}

// All rows share the same vocabulary shard. One warp projects sixteen
// vocabulary rows against eight tokens at once, using the same K order
// regardless of the batch size. Reuse the no-longer-live query buffer.
DEV void project_head(Ctx& c) {
  int t = blockIdx.y, rows = gridDim.y;
  auto* first = &c.g - t;
  auto sync = [&](int phase) {
    __syncthreads();
    if (!c.tid) {
      __threadfence();
      auto* p = &first->count[LAYERS][phase];
      atomicAdd(p, 1u);
      wait_for(c, p, c.nb * rows);
      __threadfence();
    }
    __syncthreads();
  };
  for (int i = c.b * NT + c.tid; i < DIM; i += c.nb * NT) c.g.q[i] = f2b(c.m.v[i]);
  sync(0);
  const int r = c.tid % 32 / 4, q = c.tid % 4;
  const int tile = (t * c.nb + c.b) * NW + c.tid / 32;
  const int groups = c.a.vl / 16;
  for (int job = tile; job < groups * ((rows + 7) / 8); job += c.nb * rows * NW) {
    const int v = job % groups * 16, row = job / groups * 8;
    const bf16* w = c.a.head + size_t(v + r) * DIM;
    const bf16* x = first[min(row + r, rows - 1)].q;
    float acc[4] = {};
#pragma unroll 8
    for (int k = q * 4; k < DIM; k += 16) {
      uint2 lo = *(const uint2*)(w + k), hi = *(const uint2*)(w + 8 * DIM + k);
      uint2 h = *(const uint2*)(x + k);
      uint32_t a[4] = {lo.x, hi.x, lo.y, hi.y}, b[2] = {h.x, h.y};
      mma_bf16(acc, a, b);
    }
    for (int j = 0; j < 4; ++j) {
      int u = row + q * 2 + j % 2;
      if (u < rows) c.a.logits[(u - t) * c.a.vl + v + r + j / 2 * 8] = acc[j];
    }
  }
  sync(1);
}

// 128 registers is all a 512-thread block can have; the default for that width is half of it and spills.
__global__ __maxnreg__(128) void decode_kernel(const __grid_constant__ StepArgs batch) {
  extern __shared__ __align__(16) char raw[];
  Smem& m = *(Smem*)raw;
  const int tid = threadIdx.x;
  const auto& row = batch.row[blockIdx.y];
  if (tid < sizeof(DecArgs) / 8) ((uint64_t*)&m.args)[tid] = ((const uint64_t*)&row)[tid];
  __syncthreads();
  const DecArgs& a = m.args;
  for (int i = tid; i < 80; i += NT)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"((uint32_t)__cvta_generic_to_shared(i < 64 ? &m.bar[i] : &m.dbar[i - 64])) : "memory");
  Ctx c{a, m, *a.peer[a.rank], (int)blockIdx.x, (int)gridDim.x, tid, 0};
  c.xseq = a.step << 8;  // at most 2 * 40 + 2 cross-GPU barriers per step
  const uint4* e = (const uint4*)(a.embed + (size_t)a.tok * DIM);
  for (int i = c.tid; i < DIM / 8; i += NT) {
    uint4 v = e[i];
    for (int k = 0; k < HC; ++k) ((uint4*)m.h[k])[i] = v;
  }
  __syncthreads();
  stream_norm(c, 0);
  const float first[HC] = {1.f, 0.f, 0.f, 0.f};
  bool sel = false;
  for (int l = a.lb; l < a.le; ++l) {
    const DecLayer& L = m.layer;
    if (tid < (int)(sizeof(DecLayer) + 15) / 16) ((uint4*)&m.layer)[tid] = ((const uint4*)(a.L + l))[tid];
    __syncthreads();
    if (L.eng_id >= 0) {
      engram(c, L, l);
      stream_norm(c, 0);
    }
    if (a.hidden && l >= LAYERS - MTP) {
      const int d = c.b * NT + tid;
      for (int i = d; i < DIM; i += c.nb * NT) {
        float sum = 0;
        for (int k = 0; k < HC; ++k) sum += b2f(m.h[k][i]);
        a.hidden[(l - (LAYERS - MTP)) * DIM + i] = f2b(sum / HC);
      }
    }
    attention_half(c, L, l, l == a.lb ? first : c.g.mix[1], sel);
    expert_half(c, L, l);
  }
  collapse(c, c.g.mix[1], a.norm);
  __shared__ float bv[NW];
  __shared__ int bi[NW];
  float best = -INFINITY;
  int at = -1;
  project_head(c);
  for (int i = c.b * NT + tid; i < a.vl; i += c.nb * NT) {
    float v = a.logits[i];
    if (v > best) best = v, at = i;
  }
  auto take = [&](float u, int j) { if (j >= 0 && (u > best || (u == best && j < at))) best = u, at = j; };
  for (int o = 16; o; o >>= 1) take(__shfl_xor_sync(~0u, best, o), __shfl_xor_sync(~0u, at, o));
  if ((c.tid & 31) == 0) bv[c.tid >> 5] = best, bi[c.tid >> 5] = at;
  __syncthreads();
  if (c.tid) return;
  for (int w = 1; w < NW; ++w) take(bv[w], bi[w]);
  a.best[c.b] = best;
  a.best_i[c.b] = at;
}

}  // namespace

void decode_step(const StepArgs& args, int rows, cudaStream_t s) {
  const auto& a = args.row[0];
  // A cohort's size can change on every call. Its arrival counters count
  // blocks, so start them at zero before admitting another generation.
  auto* g = a.peer[a.rank];
  CK(cudaMemset2DAsync(g->count, sizeof(DecShared), 0, sizeof(g->count), rows, s));
  CK(cudaFuncSetAttribute(decode_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Smem)));
  decode_kernel<<<dim3(a.blocks, rows), NT, sizeof(Smem), s>>>(args);
  DS_LAUNCHED();
}

}  // namespace ds
