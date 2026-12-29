// fused_mhc_norm_quant.cu: everything between two sublayers, reading and writing the residual stream once.
//
//   s'[j] = post[j] * f + sum_i comb[i][j] * s[i]        previous sublayer's output folded into the 4 streams
//   mixes = hc_fn . flat(s') * rsqrt(mean(s'^2) + eps)   -> next pre / post / comb (20 Sinkhorn rounds)
//   u     = sum_j pre[j] * s'[j]                         collapsed with the pre computed one step earlier
//   y     = norm_weight * u * rsqrt(mean(u^2) + eps)     RMSNorm, eps = 1e-20
//   x8    = E4M3 of y with one UE8M0 per 32              the sublayer's FP8 activation
//
// Run separately these are five kernels that read the 4 x 5120 BF16 stream three times. Two launches do it here:
//
//   mix_kernel   s, f -> s', u and, per 128 dims, each token's partial mixes and sums of squares
//   norm_kernel  partial sums -> coefficients; u -> y, x8
//
// The mixes and the norm need sums over all of a token's dims, so the dims must meet somewhere. Holding u in shared
// memory until they do takes a cluster of 8 full-size blocks, and only 15 such clusters fit on 148 SMs. So the sums meet
// in the second launch instead, which depends on the first through PDL, and u makes the trip through global memory: in a long
// batch that and the partial sums are a fifth of all traffic.
//
// mix_kernel cuts the work into units of 64 tokens x 128 dims and gives every SM a run of units with the same dims. hc_fn
// (24 x 20480) for those dims then stays in shared memory while the tokens stream past. In a long batch the SMs get
// unequal shares of the memory bandwidth (equal work took 145 to 189 us), so there they take units from queues. Partial
// sums are always taken per 128 dims and added in the same order, so a token's result does not depend on its batch.
//
// hc_fn . s' runs on tensor cores without losing the FP32 weights: every weight is split into three BF16 parts whose
// sum is exactly the weight, so the MMA is tokens x (3 * 24) columns with FP32 accumulation. The split table is
// made by the first eager run with a given hc_fn and kept (2.9 MB per half-layer). Like the ABI, it assumes weights stay
// in place. A graph capture that has no table yet returns DS_ERR_UNCAPTURED_GRAPH.
//
// scratch: scratch_bytes(T, H) below, H bytes per token, plus 2 H per token when KX_IO_HC_X16 is not bound.
#include <algorithm>
#include <map>
#include <mutex>
#include "kx.cuh"
#include "kx_io.h"

namespace kx {

#ifdef DS_CPU_EMU
struct alignas(16) float4 { float x, y, z, w; };
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
#endif

constexpr int kTok = 64, kMix = 24, kParts = 3, kCols = kMix * kParts, kSegDims = 128, kSegSteps = kSegDims / 64;
constexpr int kMixThreads = 512, kNormThreads = 640, kPart = 32;  // kPart: 24 mixes, sum s'^2, sum u^2, 6 unused
constexpr int kNormChunk = 64, kMaxSegs = 40;
constexpr float kNormEps = 1e-20f, kHcEps = 1e-6f;

struct MixArgs {
  TensorMap stream, out;      // [4 streams][T][H], in and out, in boxes [4, kTok, 64]
  TensorMap f_map;            // [T, H] in boxes [kTok, 64], for prefetching f into the L2
  TensorMap fn;               // the split table as [4 streams][kCols][H], in boxes [4, kCols, 64]
  const uint16_t* f;          // [T, H] or null
  const float* coef;          // [T, 24]
  uint16_t *s_out, *u;        // u [T, H]
  float* part;                // [T, H / 128, kPart]
  int* queue;                 // [H / 128 + 1], zero between launches: tiles handed out per 128 dims, blocks done. null: fixed shares
  int T, H;
};
struct NormArgs {
  const float *part, *base, *scale;  // base [24], scale [3]
  const uint16_t *norm, *u;   // [H], [T, H]
  uint16_t* y16;              // may be null or u
  float* coef_out;
  uint8_t *x8, *x8_sf;
  int T, H;
};
struct SplitArgs { const float* fn; uint16_t* out; int H; };

DS_HD float rsq(float v) {
#ifdef DS_CPU_EMU
  return 1.0f / sqrtf(v);
#else
  return rsqrtf(v);
#endif
}
DS_D float rcp(float v) {
#ifdef DS_CPU_EMU
  return 1.0f / v;
#else
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
  return r;
#endif
}

// 32 bytes. The stream is used once per launch, so its lines are the first to leave the L2 and u stays.
struct Vec8 { uint32_t w[8]; };
DS_D Vec8 load_once(const void* p) {
  Vec8 v;
#ifdef DS_CPU_EMU
  std::memcpy(&v, p, 32);
#else
  asm volatile("ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(v.w[0]), "=r"(v.w[1]), "=r"(v.w[2]), "=r"(v.w[3]), "=r"(v.w[4]), "=r"(v.w[5]), "=r"(v.w[6]), "=r"(v.w[7]) : "l"(p));
#endif
  return v;
}
DS_D Vec8 load8(const void* p) {
  Vec8 v;
#ifdef DS_CPU_EMU
  std::memcpy(&v, p, 32);
#else
  asm volatile("ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(v.w[0]), "=r"(v.w[1]), "=r"(v.w[2]), "=r"(v.w[3]), "=r"(v.w[4]), "=r"(v.w[5]), "=r"(v.w[6]), "=r"(v.w[7]) : "l"(p));
#endif
  return v;
}
DS_D void store_once(void* p, const Vec8& v) {
#ifdef DS_CPU_EMU
  std::memcpy(p, &v, 32);
#else
  asm volatile("st.global.L2::evict_first.v8.b32 [%8], {%0, %1, %2, %3, %4, %5, %6, %7};"
               ::"r"(v.w[0]), "r"(v.w[1]), "r"(v.w[2]), "r"(v.w[3]), "r"(v.w[4]), "r"(v.w[5]), "r"(v.w[6]), "r"(v.w[7]), "l"(p) : "memory");
#endif
}
DS_D void store8(void* p, const Vec8& v) {
#ifdef DS_CPU_EMU
  std::memcpy(p, &v, 32);
#else
  asm volatile("st.global.v8.b32 [%8], {%0, %1, %2, %3, %4, %5, %6, %7};"
               ::"r"(v.w[0]), "r"(v.w[1]), "r"(v.w[2]), "r"(v.w[3]), "r"(v.w[4]), "r"(v.w[5]), "r"(v.w[6]), "r"(v.w[7]), "l"(p) : "memory");
#endif
}
// Two values at a time: a running max of BF16 magnitudes, and E4M3 rounded to nearest even, saturating at 448.
DS_D uint32_t absmax_bf16x2(uint32_t m, uint32_t v) {
#ifdef DS_CPU_EMU
  const uint32_t lo = std::max(m & 0xffffu, v & 0x7fffu), hi = std::max(m >> 16, v >> 16 & 0x7fffu);
  return lo | hi << 16;
#else
  uint32_t r;
  asm("max.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(m), "r"(v & 0x7fff7fffu));
  return r;
#endif
}
DS_D uint32_t e4m3x2(float lo, float hi) {
#ifdef DS_CPU_EMU
  return uint32_t(e4m3_enc(clampf(lo, 448.0f))) | uint32_t(e4m3_enc(clampf(hi, 448.0f))) << 8;
#else
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
#endif
}
DS_D uint4 load_now(const int* p) {  // other blocks change these
#ifdef DS_CPU_EMU
  return *reinterpret_cast<const uint4*>(p);
#else
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
#endif
}
DS_D void fence_smem() {
#ifndef DS_CPU_EMU
  asm volatile("membar.cta;" ::: "memory");
#endif
}
DS_HD float lo16(uint32_t w) { return u2f(w << 16); }
DS_HD float hi16(uint32_t w) { return u2f(w & 0xffff0000u); }

// v = a + b + c exactly, each a BF16 value (24 significand bits = 8 + 8 + 8, the lower parts signed).
__global__ void split_kernel(const __grid_constant__ SplitArgs a) {
  const int64_t K = 4 * int64_t(a.H), n = K * kMix;
  for (int64_t i = int64_t(cta_id()) * nthreads() + tid(); i < n; i += int64_t(num_ctas()) * nthreads()) {
    float v = a.fn[i];
    for (int p = 0; p < kParts; ++p) {
      const uint16_t q = bf16_enc(v);
      a.out[(p * kMix + i / K) * K + i % K] = q;
      v -= bf16_dec(q);
    }
  }
}

// mixes[24], rs their normalization -> pre[4], post[4], comb[4][4].
// Every round scales whole rows or columns, so comb = r_i * k_ij * q_j throughout and only r and q change: half the
// instructions of rescaling 16 elements per round.
DS_D void sinkhorn(const float* m, float rs, const float* scale, const float* base, float* out) {
  float k[4][4], r[4], q[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  KX_UNROLL for (int i = 0; i < 4; ++i) {
    KX_UNROLL for (int j = 0; j < 4; ++j) k[i][j] = m[8 + i * 4 + j] * rs * scale[2] + base[8 + i * 4 + j];
    const float mx = fmaxf(fmaxf(k[i][0], k[i][1]), fmaxf(k[i][2], k[i][3]));
    KX_UNROLL for (int j = 0; j < 4; ++j) k[i][j] = expf(k[i][j] - mx);
    const float n = rcp((k[i][0] + k[i][1]) + (k[i][2] + k[i][3]));
    KX_UNROLL for (int j = 0; j < 4; ++j) k[i][j] = k[i][j] * n + kHcEps;
    r[i] = 1.0f;
  }
  for (int it = 0; it < 20; ++it) {
    if (it > 0)
      KX_UNROLL for (int i = 0; i < 4; ++i) r[i] *= rcp(r[i] * ((k[i][0] * q[0] + k[i][1] * q[1]) + (k[i][2] * q[2] + k[i][3] * q[3])) + kHcEps);
    KX_UNROLL for (int j = 0; j < 4; ++j) q[j] *= rcp(q[j] * ((k[0][j] * r[0] + k[1][j] * r[1]) + (k[2][j] * r[2] + k[3][j] * r[3])) + kHcEps);
  }
  float pre[4], post[4];
  KX_UNROLL for (int j = 0; j < 4; ++j) {
    pre[j] = rcp(1.0f + expf(-(m[j] * rs * scale[0] + base[j]))) + kHcEps;
    post[j] = 2.0f * rcp(1.0f + expf(-(m[4 + j] * rs * scale[1] + base[4 + j])));
  }
  float4* o = reinterpret_cast<float4*>(out);
  o[0] = make_float4(pre[0], pre[1], pre[2], pre[3]);
  o[1] = make_float4(post[0], post[1], post[2], post[3]);
  KX_UNROLL for (int i = 0; i < 4; ++i) o[2 + i] = make_float4(r[i] * k[i][0] * q[0], r[i] * k[i][1] * q[1], r[i] * k[i][2] * q[2], r[i] * k[i][3] * q[3]);
}

// Boxes over four matrices at once: 4 tiles of [rows, 64] BF16 in the 128-byte swizzle, one behind the other. One TMA
// instruction takes over 400 cycles however little it moves, so the four streams go together.
DS_D void tma_load4(uint8_t* dst, const TensorMap* m, uint64_t* bar, int x0, int row, int rows, bool once, int H) {
#ifdef DS_CPU_EMU
  for (int j = 0; j < 4; ++j) {
    TensorMap one = *m;
    one.p += j * H * 2;
    tma_2d(dst + j * rows * 128, &one, bar, x0, row, once);
  }
#else
  (void)rows; (void)H;
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;"
               ::"r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(x0), "r"(row), "r"(0), "l"(once ? 0x12F0000000000000ull : 0x1000000000000000ull) : "memory");
#endif
}
// The way back. Rows past the end are skipped.
DS_D void tma_store4(const TensorMap* m, const uint8_t* src, int x0, int row) {
#ifndef DS_CPU_EMU
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;"
               ::"l"(m), "r"(smem_u32(src)), "r"(x0), "r"(row), "r"(0), "l"(0x12F0000000000000ull) : "memory");  // evict first
#else
  (void)m; (void)src; (void)x0; (void)row;  // the emulator's arithmetic warps store s' themselves
#endif
}
DS_D void tma_store_commit() {
#ifndef DS_CPU_EMU
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
#endif
}
DS_D void tma_store_wait(int newer) {  // until all but the newest 0 or 1 stores have left shared memory
#ifndef DS_CPU_EMU
  if (newer) asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
  else asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
#else
  (void)newer;
#endif
}
DS_D void tma_store_flush() {  // until all of them have arrived in global memory
#ifndef DS_CPU_EMU
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#endif
}

constexpr int kBufs = 4, kCoefSlots = 3, kColSlots = 4, kList = 8;
struct MixSmem {  // byte offsets: steps of the stream, hc_fn for one unit's dims, coefficients of the units in flight, barriers
  static constexpr int kA = 4 * kTok * 128, kB = 4 * kCols * 128, kC = kTok * kMix * 4;
  static constexpr int a = 0, b = a + kBufs * kA, coef = b + kSegSteps * kB, bar = coef + kCoefSlots * kC, list = bar + (3 * kBufs + 1) * 8, sums = list + kList * 8, tmem = sums + kColSlots * 2 * kTok * 4;
  static constexpr size_t bytes = size_t(tmem) + 8;
};
static_assert(MixSmem::bytes <= kMaxDynSmem, "shared memory");

// Warps 0-15 are arithmetic, warp 16 issues the MMAs, warp 17 the TMA copies: issuing one takes 75 and over 400 cycles, and a
// single warp doing both would be the slowest stage. A step is 64 dims of 64 tokens:
//   TMA writes the 4 streams into a buffer -> the arithmetic warps turn s into s' in place, store u -> MMA, TMA stores s'
// Four buffers go round, so that up to three are loading while one is worked on. The streams move through TMA because
// this kernel takes 224 KB of the 256 KB that shared memory and L1 have together, and plain loads need L1 lines to land
// in. 16 warps keep the issue slots busy, which leaves 96 registers each: the per-token coefficients stay in shared memory.
// The MMAs have M = 128 because M = 64 scatters the rows over other tensor-memory lanes; lanes 64 and up are never read.
__global__ void __launch_bounds__(kMixThreads + 64, 1) mix_kernel(const __grid_constant__ MixArgs a) {
  uint8_t* sm = smem_base();
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + MixSmem::bar);  // per buffer: loaded, transformed, multiplied
  uint64_t *full = bar, *ready = bar + kBufs, *done = bar + 2 * kBufs, *weights = bar + 3 * kBufs;
  uint32_t* tmem = reinterpret_cast<uint32_t*>(sm + MixSmem::tmem);
  const int id = tid(), warp = id / 32, tok = id / 8, q = id % 8;
  const int tiles = div_up(a.T, kTok), segs = a.H / kSegDims, units = tiles * segs;
  const int first = int(share(units, cta_id(), num_ctas())), last = int(share(units, cta_id() + 1, num_ctas()));
  const bool post = a.f != nullptr;

  if (id < kList) reinterpret_cast<uint2*>(sm + MixSmem::list)[id] = make_uint2(0u, 0u);
  if (id == 0) {
    for (int i = 0; i <= 3 * kBufs; ++i) bar_init(&bar[i], i / kBufs == 1 ? kMixThreads / 32 : 1);
    bar_init_done();
  }
  if (warp == 0) tmem_alloc(tmem, 512);
  __syncwarp();
  tc::fence_before();
  pdl_trigger();
  sync_cta();
  tc::fence_after();
  const uint32_t tb = *tmem;
  // The copy warp decides which units this block does, the others read them here: entry k is (k + 1, unit), unit < 0 ends.
  volatile uint2* list = reinterpret_cast<volatile uint2*>(sm + MixSmem::list);
  auto unit_at = [&](int k) {
#ifdef DS_CPU_EMU
    while (list[k % kList].x != uint32_t(k + 1)) emu::yield();
#else
    while (list[k % kList].x != uint32_t(k + 1)) {}
#endif
    return int(list[k % kList].y);
  };
  auto cols_of = [&](int k) { return tb + uint32_t(k % kColSlots * 128); };

  if (warp == kMixThreads / 32) {  // tensor cores
    if (id % 32 == 0) {
      auto load_weights = [&](int seg) {
        bar_expect(weights, kSegSteps * MixSmem::kB);
        for (int st = 0; st < kSegSteps; ++st) tma_load4(sm + MixSmem::b + st * MixSmem::kB, &a.fn, weights, seg * kSegDims + st * 64, 0, kCols, false, a.H);
      };
      int loaded = 0, held = first / tiles;
      load_weights(held);  // they do not depend on earlier kernels
      const uint32_t idesc = tc::idesc_bf16(128, kCols, false);
      for (int k = 0;; ++k) {
        const int unit = unit_at(k);
        if (unit < 0) break;
        if (unit / tiles != held) {  // other dims, once no MMA reads the old weights
          bar_wait(&done[(k * kSegSteps - 1) % kBufs], uint32_t((k * kSegSteps - 1) / kBufs));
          held = unit / tiles;
          load_weights(held);
          ++loaded;
        }
        bar_wait(weights, uint32_t(loaded));
        for (int in = 0; in < kSegSteps; ++in) {
          const int st = k * kSegSteps + in, buf = st % kBufs;
          const uint32_t pa = smem_u32(sm + MixSmem::a + buf * MixSmem::kA), pb = smem_u32(sm + MixSmem::b + in * MixSmem::kB);
          bar_wait(&ready[buf], uint32_t(st / kBufs));
          fence_async();
          for (int j = 0; j < 4; ++j)
            for (int c = 0; c < 4; ++c)
              mma_bf16(cols_of(k), tc::smem_desc(pa + uint32_t(j * kTok * 128 + c * 32), 0, 1024, tc::kSw128),
                       tc::smem_desc(pb + uint32_t(j * kCols * 128 + c * 32), 0, 1024, tc::kSw128), idesc, (in | j | c) != 0);
          commit(&done[buf]);
        }
      }
    }
  } else if (warp == kMixThreads / 32 + 1) {  // copies
    if (id % 32 == 0) {
      // Queue g holds the tiles of dims segment g. Block c starts with segment c * segs / blocks; the first tile of each of
      // the segment's blocks is fixed, every further one is claimed a unit ahead, so the round trip is over when it is due.
      const int blocks = num_ctas();
      auto starters = [&](int g) { return div_up((g + 1) * blocks, segs) - div_up(g * blocks, segs); };
      int home = cta_id() * segs / blocks, claim = a.queue ? atomic_inc(&a.queue[home]) : 0;
      auto take = [&](int k) {
        if (!a.queue) return first + k < last ? first + k : -1;
        if (k == 0) return home * tiles + cta_id() - div_up(home * blocks, segs);
        for (;;) {
          const int tile = starters(home) + claim;
          if (tile < tiles) {
            const int unit = home * tiles + tile;
            claim = atomic_inc(&a.queue[home]);
            return unit;
          }
          uint4 used[kMaxSegs / 4];  // this queue is empty: go where the most is left
          KX_UNROLL for (int i = 0; i < kMaxSegs / 4; ++i) used[i] = i * 4 < segs ? load_now(a.queue + i * 4) : make_uint4(0, 0, 0, 0);
          int most = 0;
          KX_UNROLL for (int i = 0; i < kMaxSegs / 4; ++i) {
            const uint32_t u[4] = {used[i].x, used[i].y, used[i].z, used[i].w};
            KX_UNROLL for (int j = 0; j < 4; ++j) {
              const int g = i * 4 + j, left = g < segs ? tiles - starters(g) - int(u[j]) : 0;
              if (left > most) { most = left; home = g; }
            }
          }
          if (most == 0) return -1;
          claim = atomic_inc(&a.queue[home]);
        }
      };
      int units_here = 1 << 30, unit = 0;  // known once take() has returned -1
      auto prefetch_f = [&](int in) {  // f comes through L1 one step ahead, so it had better be in the L2 by then
        if (post) tma_prefetch(&a.f_map, unit / tiles * kSegDims + in * 64, unit % tiles * kTok);
      };
      auto load = [&](int step) {
        const int k = step / kSegSteps, in = step % kSegSteps, buf = step % kBufs;
        if (k >= units_here) return;
        if (in == 0) {
          unit = take(k);
          if (unit < 0) units_here = k;
          list[k % kList].y = uint32_t(unit);
          fence_smem();
          list[k % kList].x = uint32_t(k + 1);
          if (unit < 0) return;
        }
        const int tile = unit % tiles, live = a.T - tile * kTok < kTok ? a.T - tile * kTok : kTok, coef = in == 0 ? live * kMix * 4 : 0;
        bar_expect(&full[buf], MixSmem::kA + coef);
        tma_load4(sm + MixSmem::a + buf * MixSmem::kA, &a.stream, &full[buf], unit / tiles * kSegDims + in * 64, tile * kTok, kTok, true, a.H);
        if (in == 0) bulk_copy(sm + MixSmem::coef + k % kCoefSlots * MixSmem::kC, a.coef + int64_t(tile) * kTok * kMix, coef, &full[buf]);
        if (step > 0) prefetch_f(in);
      };
      pdl_wait();
      for (int i = 0; i < kBufs; ++i) load(i);
      auto recycle = [&](int st, int newer) {  // step st has left its buffer: load the step that comes kBufs later
        bar_wait(&done[st % kBufs], uint32_t(st / kBufs));
        if (post) tma_store_wait(newer);
        load(st + kBufs);
      };
      int st = 0;
      for (int k = 0; k < units_here; ++k) {
        const int at = int(list[k % kList].y);
        for (int in = 0; in < kSegSteps; ++in, ++st) {
          if (post) {
            bar_wait(&ready[st % kBufs], uint32_t(st / kBufs));
            fence_async();
            tma_store4(&a.out, sm + MixSmem::a + st % kBufs * MixSmem::kA, at / tiles * kSegDims + in * 64, at % tiles * kTok);
            tma_store_commit();
          }
          if (st > 0) recycle(st - 1, 1);
        }
      }
      if (st > 0) recycle(st - 1, 0);
      if (post) tma_store_flush();
      if (a.queue && atomic_inc(&a.queue[segs]) == blocks - 1)  // everybody has stopped claiming: leave zeros
        for (int g = 0; g <= segs; ++g) a.queue[g] = 0;
    }
  } else {
    auto fetch_f = [&](int unit, int in) {
      const int64_t t = int64_t(unit % tiles) * kTok + tok;
      return post && unit >= 0 && t < a.T ? *reinterpret_cast<const uint4*>(a.f + t * a.H + unit / tiles * kSegDims + in * 64 + q * 8) : make_uint4(0, 0, 0, 0);
    };
    float* sums = reinterpret_cast<float*>(sm + MixSmem::sums);  // [slot][sum s'^2, sum u^2][kTok]
    auto save_mixes = [&](int k, int unit) {  // tensor-memory lane = token
      if (warp >= kTok / 32) return;
      const int st = k * kSegSteps + kSegSteps - 1;
      bar_wait(&done[st % kBufs], uint32_t(st / kBufs));
      __syncwarp();
      tc::fence_after();
      float o[kMix], v[80];
      KX_UNROLL for (int c = 0; c < 80; c += 16) tmem_ld16((uint32_t(warp * 32) << 16) + cols_of(k) + uint32_t(c), v + c);
      KX_UNROLL for (int m = 0; m < kMix; ++m) o[m] = v[m] + (v[kMix + m] + v[2 * kMix + m]);
      tc::fence_before();
      const int64_t t = int64_t(unit % tiles) * kTok + id;
      if (t >= a.T) return;
      // Whole 32-byte sectors only. In 16-byte pieces these few bytes cost as much time as a tenth of all other traffic.
      Vec8 out[4];
      KX_UNROLL for (int m = 0; m < 32; ++m) out[m / 8].w[m % 8] = m < kMix ? f2u(o[m]) : (m < kMix + 2 ? f2u(sums[(k % kColSlots * 2 + m - kMix) * kTok + id]) : 0u);
      float* to = a.part + (t * segs + unit / tiles) * kPart;
      KX_UNROLL for (int g = 0; g < 4; ++g) store8(to + g * 8, out[g]);
    };

    pdl_wait();
    int unit = unit_at(0), next = -1, before = -1, before2 = -1, k = 0;
    uint4 fn = fetch_f(unit, 0);
    float ssx = 0.0f, ssu = 0.0f;
    for (int st = 0; unit >= 0; ++st) {
      const int in = st % kSegSteps, buf = st % kBufs;
      const uint4 f = fn;
      if (in == 0) {
        ssx = ssu = 0.0f;
        if (k > 1) save_mixes(k - 2, before2);  // two units back: its MMAs are done, and its columns are not reused before this step
        fn = fetch_f(unit, 1);
      } else {
        next = unit_at(k + 1);
        fn = fetch_f(next, 0);
      }
      bar_wait(&full[buf], uint32_t(st / kBufs));
      const int64_t t = int64_t(unit % tiles) * kTok + tok;
      auto advance = [&] { if (in == kSegSteps - 1) { before2 = before; before = unit; unit = next; ++k; } };
      if (t - tok % 4 >= a.T) {  // no live token in this warp: leave the issue slots to the others
        if (id % 32 == 0) bar_arrive(&ready[buf]);
        advance();
        continue;
      }
      const int d = unit / tiles * kSegDims + in * 64 + q * 8;
      uint8_t* ta = sm + MixSmem::a + buf * MixSmem::kA;
      const float4* cs = reinterpret_cast<const float4*>(sm + MixSmem::coef + k % kCoefSlots * MixSmem::kC) + tok * (kMix / 4);
      const float4 pre = cs[0], pf = cs[1], m0 = cs[2], m1 = cs[3], m2 = cs[4], m3 = cs[5];  // comb[i][j]: row i mixes stream i
      uint4* at[4];
      uint4 w[4];
      uint32_t uw[4];
      KX_UNROLL for (int j = 0; j < 4; ++j) {
        at[j] = reinterpret_cast<uint4*>(ta + j * (kTok * 128) + tc::swz128(uint32_t(tok * 128 + q * 16)));
        w[j] = *at[j];
      }
      KX_UNROLL for (int i = 0; i < 4; ++i) {
        uint32_t v[4];
        KX_UNROLL for (int j = 0; j < 4; ++j) v[j] = i == 0 ? w[j].x : (i == 1 ? w[j].y : (i == 2 ? w[j].z : w[j].w));
        if (post) {
          const uint32_t fw = i == 0 ? f.x : (i == 1 ? f.y : (i == 2 ? f.z : f.w));
          float lo[4], hi[4];
          const float f0 = lo16(fw), f1 = hi16(fw), a0 = lo16(v[0]), a1 = hi16(v[0]), b0 = lo16(v[1]), b1 = hi16(v[1]);
          const float c0 = lo16(v[2]), c1 = hi16(v[2]), e0 = lo16(v[3]), e1 = hi16(v[3]);
          lo[0] = pf.x * f0 + (((m0.x * a0 + m1.x * b0) + m2.x * c0) + m3.x * e0);
          hi[0] = pf.x * f1 + (((m0.x * a1 + m1.x * b1) + m2.x * c1) + m3.x * e1);
          lo[1] = pf.y * f0 + (((m0.y * a0 + m1.y * b0) + m2.y * c0) + m3.y * e0);
          hi[1] = pf.y * f1 + (((m0.y * a1 + m1.y * b1) + m2.y * c1) + m3.y * e1);
          lo[2] = pf.z * f0 + (((m0.z * a0 + m1.z * b0) + m2.z * c0) + m3.z * e0);
          hi[2] = pf.z * f1 + (((m0.z * a1 + m1.z * b1) + m2.z * c1) + m3.z * e1);
          lo[3] = pf.w * f0 + (((m0.w * a0 + m1.w * b0) + m2.w * c0) + m3.w * e0);
          hi[3] = pf.w * f1 + (((m0.w * a1 + m1.w * b1) + m2.w * c1) + m3.w * e1);
          KX_UNROLL for (int j = 0; j < 4; ++j) v[j] = pack_bf16x2(lo[j], hi[j]);
        }
        // What the next sublayer sees is the BF16 stream, so everything below uses the rounded values.
        float u0 = 0.0f, u1 = 0.0f;
        KX_UNROLL for (int j = 0; j < 4; ++j) {
          const float x0 = lo16(v[j]), x1 = hi16(v[j]), p = j == 0 ? pre.x : (j == 1 ? pre.y : (j == 2 ? pre.z : pre.w));
          ssx += x0 * x0; ssx += x1 * x1;
          u0 += p * x0; u1 += p * x1;
          if (i == 0) w[j].x = v[j]; else if (i == 1) w[j].y = v[j]; else if (i == 2) w[j].z = v[j]; else w[j].w = v[j];
        }
        uw[i] = pack_bf16x2(u0, u1);
        ssu += lo16(uw[i]) * lo16(uw[i]); ssu += hi16(uw[i]) * hi16(uw[i]);
      }
      if (post) {
        KX_UNROLL for (int j = 0; j < 4; ++j) *at[j] = w[j];
#ifdef DS_CPU_EMU
        if (t < a.T) for (int j = 0; j < 4; ++j) *reinterpret_cast<uint4*>(a.s_out + (t * 4 + j) * a.H + d) = w[j];
#endif
      }
      if (in == kSegSteps - 1) {  // before the arrival, so that whoever has seen the MMAs done sees the sums
        KX_UNROLL for (int e = 1; e < 8; e *= 2) { ssx += __shfl_xor_sync(0xffffffffu, ssx, e); ssu += __shfl_xor_sync(0xffffffffu, ssu, e); }
        if (q == 0) { sums[k % kColSlots * 2 * kTok + tok] = ssx; sums[(k % kColSlots * 2 + 1) * kTok + tok] = ssu; }
      }
      __syncwarp();
      if (id % 32 == 0) bar_arrive(&ready[buf]);
      if (t < a.T) *reinterpret_cast<uint4*>(a.u + t * a.H + d) = make_uint4(uw[0], uw[1], uw[2], uw[3]);
      advance();
    }
    if (k > 1) save_mixes(k - 2, before2);
    if (k > 0) save_mixes(k - 1, before);
  }
  sync_cta();
  if (warp == 0) { tc::fence_after(); tmem_dealloc(tb, 512); }
}

struct NormSmem {
  float half[2][kNormChunk][28];  // partial sums over the first 20 segments and over the rest
  float sum[28][kNormChunk];
  float ru[kNormChunk], base[kMix], scale[3];
};

// Thread = 8 fixed dims, so the norm weights stay in registers and the tokens stream past.
__global__ void __launch_bounds__(kNormThreads, 1) norm_kernel(const __grid_constant__ NormArgs a) {
  NormSmem* s = reinterpret_cast<NormSmem*>(smem_base());
  const int id = tid(), segs = a.H / kSegDims, d = id * 8;
  const int64_t begin = share(a.T, cta_id(), num_ctas()), end = share(a.T, cta_id() + 1, num_ctas());
  constexpr int kAhead = 8;
  const uint4 none = make_uint4(0, 0, 0, 0);
  pdl_trigger();
  const uint4 nw = d < a.H ? *reinterpret_cast<const uint4*>(a.norm + d) : none;
  if (id < kMix) s->base[id] = a.base[id];
  if (id < 3) s->scale[id] = a.scale[id];
  const float nf[8] = {lo16(nw.x), hi16(nw.x), lo16(nw.y), hi16(nw.y), lo16(nw.z), hi16(nw.z), lo16(nw.w), hi16(nw.w)};
  pdl_wait();
  for (int64_t t0 = begin; t0 < end; t0 += kNormChunk) {
    const int n = int(end - t0 < kNormChunk ? end - t0 : kNormChunk);
    auto load_u = [&](int k) { return d < a.H && k < n ? *reinterpret_cast<const uint4*>(a.u + (t0 + k) * a.H + d) : none; };
    uint4 u[kAhead];
    KX_UNROLL for (int i = 0; i < kAhead; ++i) u[i] = load_u(i);
    for (int e = id; e < n * 7 * 2; e += kNormThreads) {  // thread = (token, 4 sums, half of the segments)
      const int half = e % 2, tok = e / 2 / 7, quad = e / 2 % 7;
      const float* p = a.part + (t0 + tok) * segs * kPart + quad * 4;
      uint4 v[kMaxSegs / 2];
      KX_UNROLL for (int i = 0; i < kMaxSegs / 2; ++i) {
        const int g = half * (kMaxSegs / 2) + i;
        v[i] = g < segs ? *reinterpret_cast<const uint4*>(p + g * kPart) : none;
      }
      float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      KX_UNROLL for (int i = 0; i < kMaxSegs / 2; ++i) { sum[0] += u2f(v[i].x); sum[1] += u2f(v[i].y); sum[2] += u2f(v[i].z); sum[3] += u2f(v[i].w); }
      KX_UNROLL for (int i = 0; i < 4; ++i) s->half[half][tok][quad * 4 + i] = sum[i];
    }
    sync_cta();
    for (int e = id; e < n * 28; e += kNormThreads) s->sum[e / n][e % n] = s->half[0][e % n][e / n] + s->half[1][e % n][e / n];
    sync_cta();
    if (id < n) s->ru[id] = rsq(s->sum[kMix + 1][id] / float(a.H) + kNormEps);
    sync_cta();
    if (id < n) {
      float m[kMix];
      KX_UNROLL for (int i = 0; i < kMix; ++i) m[i] = s->sum[i][id];
      sinkhorn(m, rsq(s->sum[kMix][id] / float(4 * a.H) + kNormEps), s->scale, s->base, a.coef_out + (t0 + id) * kMix);
    }
    for (int k0 = 0; k0 < n; k0 += kAhead) {
      uint4 cur[kAhead];
      KX_UNROLL for (int i = 0; i < kAhead; ++i) cur[i] = u[i];
      KX_UNROLL for (int i = 0; i < kAhead; ++i) u[i] = load_u(k0 + kAhead + i);
      KX_UNROLL for (int i = 0; i < kAhead; ++i) {
        if (k0 + i >= n) break;
        const int64_t t = t0 + k0 + i;
        const float ru = s->ru[k0 + i];
        const uint32_t uw[4] = {cur[i].x, cur[i].y, cur[i].z, cur[i].w};
        uint32_t y[4], o[2], mx2 = 0u;
        KX_UNROLL for (int c = 0; c < 4; ++c) {
          y[c] = pack_bf16x2(nf[2 * c] * (lo16(uw[c]) * ru), nf[2 * c + 1] * (hi16(uw[c]) * ru));
          mx2 = absmax_bf16x2(mx2, y[c]);
        }
        float mx = fmaxf(lo16(mx2), hi16(mx2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        if (d >= a.H) continue;
        const uint8_t code = act_scale_code(mx);
        const float inv = ue8m0_dec(254u - code);  // the scale is a power of two, so this is an exact division
        KX_UNROLL for (int c = 0; c < 2; ++c)
          o[c] = e4m3x2(lo16(y[2 * c]) * inv, hi16(y[2 * c]) * inv) | e4m3x2(lo16(y[2 * c + 1]) * inv, hi16(y[2 * c + 1]) * inv) << 16;
        *reinterpret_cast<uint2*>(a.x8 + t * a.H + d) = make_uint2(o[0], o[1]);
        if (id % 4 == 0) a.x8_sf[t * (a.H / 32) + d / 32] = code;
        if (a.y16) *reinterpret_cast<uint4*>(a.y16 + t * a.H + d) = make_uint4(y[0], y[1], y[2], y[3]);
      }
    }
    sync_cta();
  }
}
}  // namespace kx

namespace {
kx::Timer g_t;
int g_blocks = 148;
int* g_queue = nullptr;
std::mutex g_mu;
std::map<std::pair<uint64_t, int>, uint16_t*> g_split;  // (hc_fn, H) -> its three-part table

// [rows, 4, H] BF16, row-major, read as four matrices [rows, H] in boxes [4, box_rows, 64]. The emulator has 2-D maps only and gets the
// first of the four, see tma_load4.
kx::TensorMap map4(const void* p, int H, int64_t rows, int streams, int box_rows) {
#ifdef DS_CPU_EMU
  return kx::make_map(p, H, rows, 2 * int64_t(H) * streams, 64, box_rows, kx::kMapBf16);
#else
  kx::TensorMap t{};
  const cuuint64_t dim[3] = {cuuint64_t(H), cuuint64_t(rows), cuuint64_t(streams)}, stride[2] = {cuuint64_t(H) * 2 * cuuint64_t(streams), cuuint64_t(H) * 2};
  const cuuint32_t box[3] = {64, cuuint32_t(box_rows), cuuint32_t(streams)}, one[3] = {1, 1, 1};
  const kx::EncodeFn f = kx::encode_fn();
  const CUresult r = f ? f(&t.m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(p), dim, stride, box, one, CU_TENSOR_MAP_INTERLEAVE_NONE,
                           CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) : CUDA_ERROR_NOT_FOUND;
  if (r != CUDA_SUCCESS) std::fprintf(stderr, "[fused_mhc] cuTensorMapEncodeTiled failed (%d)\n", int(r));
  return t;
#endif
}

size_t scratch_bytes(int64_t T, int64_t H, bool own_u) {
  return size_t(T * (H / kx::kSegDims) * kx::kPart * 4 + (own_u ? T * H * 2 : 0) + 512);
}

int32_t init(uint64_t, int32_t device, uint32_t) {
  cudaSetDevice(device);
  g_t.init();
#ifdef DS_CPU_EMU
  g_blocks = 7;
#else
  if (cudaDeviceGetAttribute(&g_blocks, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return DS_ERR_CUDA;
#endif
  g_blocks = kx::env_int("DS_MHC_BLOCKS", g_blocks);
  void* q = nullptr;
  if (cudaMalloc(&q, (kx::kMaxSegs + 1) * sizeof(int)) != cudaSuccess) return DS_ERR_CUDA;
  g_queue = static_cast<int*>(q);
  cudaMemsetAsync(g_queue, 0, (kx::kMaxSegs + 1) * sizeof(int), nullptr);
  cudaStreamSynchronize(nullptr);
  return g_blocks > 0 ? ds::cuda_status("fused_mhc init") : int32_t(DS_ERR_BAD_PLAN);
}

int32_t run(const DsBatchPlan* p, const DsLayerSpec* l, const DsWeightHandle* w, int32_t nw, void* scratch, size_t bytes, DsKernelMetrics* m) {
  if (!ds::plan_ok(p) || !l) return DS_ERR_BAD_PLAN;
  const cudaStream_t st = kx::stream_of(p);
  const bool ffn = ds::find_weight(w, nw, KX_IO_HC_IS_FFN) != nullptr;
  kx::MixArgs a{};
  kx::NormArgs b{};
  a.T = b.T = int(p->num_tokens); a.H = b.H = int(l->hidden_size);
  const uint16_t* s = ds::find_ptr<uint16_t>(w, nw, KX_IO_HC_STREAM);
  a.f = ds::find_ptr<uint16_t>(w, nw, KX_IO_HC_SUBLAYER);
  a.coef = ds::find_ptr<float>(w, nw, KX_IO_HC_COEF_IN);
  a.s_out = ds::find_ptr<uint16_t>(w, nw, KX_IO_HC_STREAM_OUT);
  const float* fn = ds::find_ptr<float>(w, nw, ffn ? DS_TENSOR_HC_FFN_FN : DS_TENSOR_HC_ATTN_FN);
  b.base = ds::find_ptr<float>(w, nw, ffn ? DS_TENSOR_HC_FFN_BASE : DS_TENSOR_HC_ATTN_BASE);
  b.scale = ds::find_ptr<float>(w, nw, ffn ? DS_TENSOR_HC_FFN_SCALE : DS_TENSOR_HC_ATTN_SCALE);
  b.norm = ds::find_ptr<uint16_t>(w, nw, ffn ? DS_TENSOR_FFN_NORM : DS_TENSOR_ATTN_NORM);
  b.coef_out = ds::find_ptr<float>(w, nw, KX_IO_HC_COEF_OUT);
  b.x8 = ds::find_ptr<uint8_t>(w, nw, KX_IO_HC_X8);
  b.x8_sf = ds::find_ptr<uint8_t>(w, nw, KX_IO_HC_X8_SCALE);
  b.y16 = ds::find_ptr<uint16_t>(w, nw, KX_IO_HC_X16);
  if (!s || !a.coef || !fn || !b.base || !b.scale || !b.norm || !b.coef_out || !b.x8 || !b.x8_sf || (a.f && !a.s_out)) return DS_ERR_MISSING_WEIGHT;
  if (a.T <= 0 || a.H % 512 || a.H > kx::kMaxSegs * kx::kSegDims || a.H <= 0) return DS_ERR_BAD_PLAN;
  ds::Scratch sc{static_cast<uint8_t*>(scratch), bytes};
  a.part = sc.take<float>(size_t(a.T) * size_t(a.H / kx::kSegDims) * kx::kPart);
  a.u = b.y16 ? b.y16 : sc.take<uint16_t>(size_t(a.T) * size_t(a.H));
  if (!sc.ok) {
    std::fprintf(stderr, "[fused_mhc] scratch: need %zu bytes, have %zu\n", scratch_bytes(a.T, a.H, !b.y16), bytes);
    return DS_ERR_SCRATCH_TOO_SMALL;
  }
  b.part = a.part; b.u = a.u;

  int rc = 0;
  uint16_t* table = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_mu);
    uint16_t*& t = g_split[{reinterpret_cast<uint64_t>(fn), a.H}];
    if (!t) {
#ifndef DS_CPU_EMU
      cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(st, &cs) != cudaSuccess) return ds::cuda_status("fused_mhc capture status");
      if (cs != cudaStreamCaptureStatusNone) {
        std::fprintf(stderr, "[fused_mhc] run once eagerly with this hc_fn before capturing it\n");
        return DS_ERR_UNCAPTURED_GRAPH;
      }
#endif
      void* d = nullptr;
      if (cudaMalloc(&d, size_t(kx::kCols) * 4 * size_t(a.H) * 2) != cudaSuccess) return ds::cuda_status("fused_mhc weight table");
      KX_LAUNCH(rc, st, 64, 256, 1, 0, false, (kx::SplitArgs{fn, static_cast<uint16_t*>(d), a.H}), kx::split_kernel);
      if (rc != 0) { cudaFree(d); return DS_ERR_CUDA; }
      t = static_cast<uint16_t*>(d);
    }
    table = t;
  }
  a.fn = map4(table, a.H, kx::kCols, 4, kx::kCols);
  if (m) g_t.start(st);
  a.stream = map4(s, a.H, a.T, 4, kx::kTok);
  if (a.f) {
    a.out = map4(a.s_out, a.H, a.T, 4, kx::kTok);
    a.f_map = kx::make_map(a.f, a.H, a.T, 2 * int64_t(a.H), 64, kx::kTok, kx::kMapBf16);
  }
  const int segs = a.H / kx::kSegDims, units = kx::div_up(a.T, kx::kTok) * segs, blocks = units < g_blocks ? units : g_blocks;
  // Queues pay in long batches: at the end of a short one the blocks spend too long changing dims. The first unit of each
  // block is fixed, so all of them must exist.
  a.queue = units >= 16 * blocks && kx::div_up(a.T, kx::kTok) >= kx::div_up(blocks, segs) ? g_queue : nullptr;
  KX_LAUNCH(rc, st, blocks, kx::kMixThreads + 64, 1, kx::MixSmem::bytes, true, (a), kx::mix_kernel);
  if (rc == 0) KX_LAUNCH(rc, st, a.T < g_blocks ? a.T : g_blocks, kx::kNormThreads, 1, sizeof(kx::NormSmem), true, (b), kx::norm_kernel);
  if (rc != 0) { std::fprintf(stderr, "[fused_mhc] launch failed: %d\n", rc); return DS_ERR_CUDA; }
  if (m) {
    const uint64_t T = uint64_t(a.T), H = uint64_t(a.H);
    const uint64_t bus = T * (H * 8 + (a.f ? H * 2 + H * 8 : 0) + H + H / 32 + (b.y16 ? H * 2 : 0) + 2 * 96) + 24 * 4 * H * 4;
    const uint64_t mma = 2 * T * uint64_t(kx::kCols) * 4 * H;
    kx::fill_metrics(m, g_t.stop_us(st), bus, mma, double(mma) / kx::kBf16);
  }
  return ds::cuda_status("fused_mhc run");
}
void teardown() {
  g_t.destroy();
  for (auto& kv : g_split) cudaFree(kv.second);
  g_split.clear();
  if (g_queue) cudaFree(g_queue);
  g_queue = nullptr;
}

const DsKernelPluginVTable kVTable = {DS_KERNEL_PLUGIN_MAGIC, DS_KERNEL_ABI_VERSION, KX_KERNEL_MHC_NORM_QUANT,
                                      sizeof(DsKernelPluginVTable), "fused_mhc_norm_quant", DS_TARGET, ds_build_id, init, run, teardown};
}  // namespace

extern "C" DS_PLUGIN_EXPORT const DsKernelPluginVTable* ds_kernel_plugin_get_vtable(void) { return &kVTable; }
