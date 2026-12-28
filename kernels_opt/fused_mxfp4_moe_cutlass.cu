// fused_mxfp4_moe_cutlass.cu: one DS1214 MoE layer on CUTLASS 4.8.1 tcgen05 primitives (kind::mxf8f6f4, MXFP4 weights x
// MXFP8 activations), 384 routed experts plus the shared FP8 expert.
//
//   scatter  act_quant once per token (or take rows already quantized by fused_mhc_norm_quant), copied to its experts
//   GEMM1    [w1 | w3] . x, and in the same epilogue w_route * silu(min(g, 10)) * clamp(u, 10) -> BF16 -> act_quant.
//            The [rows, 2 * 2304] intermediate never exists in memory
//   GEMM2    w2 . h -> BF16
//   combine  FP32 sum per token, experts in ascending id, shared expert last
//
// Both GEMMs are one persistent block per SM with one job per warp:
//   warp 8      TMA: weight tile (128 rows x 128 K straight from the checkpoint layout), token tile, token scales
//   warps 4-7   weight scales: raw rows re-ordered into the 128 x 4 atom the tensor cores read, 8 stages ahead
//   warp 9      MMAs, two tensor-memory accumulators in turn
//   warps 0-3   epilogue, thread = tensor-memory lane = weight row
//
// What bounds this kernel is how many weight bytes can be in flight, not arithmetic: FP4 weights sit in shared memory
// at one byte per value, so stages are scarce. Three things address that:
//   - weights are prefetched into L2 a fixed number of stages ahead (cp.async.bulk.prefetch), so a stage only has to
//     cover L2 latency, not loaded HBM latency;
//   - a block walks a contiguous range of tiles, ordered expert -> weight rows -> token tile, so consecutive tiles of
//     one expert reuse the weight rows from L2 and HBM sees every weight once;
//   - the token tile N is chosen per step: 16 at decode (11 stages), up to 192 at prefill (one pass per expert).
// Epilogues write straight from registers: a shared-memory staging tile would cost another stage.
#ifndef KX_MOE_TILE
#define KX_PLAN_FROM_IDS
#endif
#include "route_plan.cuh"
#include "kx_io.h"
#ifndef DS_CPU_EMU
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm100_desc.hpp>
#include <cute/arch/mma_sm100_umma.hpp>
#endif

namespace kx {

constexpr int kMoeThreads = 320, kMaxGroups = 512, kMaxStages = 11;

// ---- tile shapes
DS_HD constexpr int atoms_of(int N) { return (N + 127) / 128; }
DS_HD constexpr int stage_bytes(int N) { return (128 * 128 + N * 128 + (1 + atoms_of(N)) * 512 + 1023) / 1024 * 1024; }
DS_HD constexpr int stages_of(int N) { return N == 16 ? 11 : (N == 64 ? 8 : (N == 128 ? 6 : 5)); }
DS_HD constexpr int acc_cols(int N) { return 2 * N + 4 + 4 * atoms_of(N); }
DS_HD constexpr int tmem_cols(int N) { return acc_cols(N) <= 64 ? 64 : (acc_cols(N) <= 256 ? 256 : 512); }

struct Tiles {  // shared memory: where each group's rows and token tiles start
  int off[kMaxGroups + 1], mb[kMaxGroups + 1];
  int tot[20];
};
template <int N> struct MoeSmem {
  uint16_t swap[2][2][64][8];
  Tiles tiles;
  uint64_t full[kMaxStages], empty[kMaxStages], tfull[2], tempty[2];
  uint32_t tmem;
  static constexpr size_t bytes() { return size_t(stage_bytes(N)) * size_t(stages_of(N)) + sizeof(MoeSmem); }
};
static_assert(MoeSmem<16>::bytes() <= kMaxDynSmem && MoeSmem<64>::bytes() <= kMaxDynSmem, "shared memory");
static_assert(MoeSmem<128>::bytes() <= kMaxDynSmem && MoeSmem<192>::bytes() <= kMaxDynSmem, "shared memory");

struct Phase {
  TensorMap w_map[2];   // routed FP4 weights: [w1 and w3 share one map] or [w2]
  TensorMap s_map[2];   // shared FP8 weights: w1, w3 or w2
  TensorMap b_map;      // token rows, box [N, 128]
  const uint8_t *w_sf, *s_sf[2], *b_sf;
  int K, tiles_m;       // K elements; 128-row weight tiles per expert
};
struct MoeArgs {
  Phase p[2];
  RoutePlan plan;
  const uint16_t* x;
  const uint8_t *x8, *x8_sf;  // already quantized activations, or null
  const int32_t* ids;
  const float* w;
  uint8_t *xr, *xr_sf, *h, *h_sf;
  float* row_w;
  uint16_t* d2;
  void* y;
  int T, H, I, k, E, G, base, N, dist;
  bool y_bf16;
};

DS_HD uint32_t idesc_mx8(bool fp8, int n, int sf_id) {  // a: E4M3 or unpacked E2M1, b: E4M3, UE8M0 scales
  return (uint32_t(sf_id) << 4) | (uint32_t(fp8 ? 0 : 5) << 7) | (uint32_t(n / 8) << 17) | (1u << 23) | (8u << 24) | (uint32_t(sf_id) << 29);
}

// ---- the CUTLASS / CuTe layer under the hot loop
#ifndef DS_CPU_EMU
// init() compares the instruction descriptors built here with the ones CuTe builds for the same operands.
template <class A, int N> inline bool idesc_matches(bool fp8) {
  const auto d = cute::UMMA::make_instr_desc_block_scaled<A, cute::float_e4m3_t, float, cute::float_ue8m0_t, 128, N, cute::UMMA::Major::K,
                                                          cute::UMMA::Major::K>();
  return uint32_t(d) == idesc_mx8(fp8, N, 0);
}
template <int N> inline bool idescs_match() {
  return idesc_matches<cute::detail::float_e2m1_unpacksmem_t, N>(false) && idesc_matches<cute::float_e4m3_t, N>(true);
}
template <int N> using Umma = cute::SM100_MMA_MXF8F6F4_SS<cute::detail::float_e2m1_unpacksmem_t, cute::float_e4m3_t, float, cute::float_ue8m0_t,
                                                          128, N, cute::UMMA::Major::K, cute::UMMA::Major::K>;
// Whole warp, converged.
template <int N> DS_D void umma(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t sa, uint32_t sb, uint32_t acc) {
  Umma<N>::fma(a, b, d, acc, uint64_t(id) << 32, sa, sb);
}
DS_D void load_tile(uint8_t* dst, const TensorMap* m, uint64_t* bar, int x0, int x1, bool last) {
  cute::SM90_TMA_LOAD_2D::copy(m, bar, uint64_t(last ? cute::TMA::CacheHintSm100::EVICT_FIRST : cute::TMA::CacheHintSm100::EVICT_NORMAL),
                               dst, x0, x1);
}
DS_D void prefetch_tile(const TensorMap* m, int x0, int x1) { cute::SM90_TMA_LOAD_2D::PREFETCH::copy(m, x0, x1); }
#else
template <int N> inline void umma(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t sa, uint32_t sb, uint32_t acc) {
  if (emu::lane() == 0) mma_mxf8(d, a, b, id, sa, sb, acc);
}
inline void load_tile(uint8_t* dst, const TensorMap* m, uint64_t* bar, int x0, int x1, bool last) { tma_2d(dst, m, bar, x0, x1, last); }
inline void prefetch_tile(const TensorMap* m, int x0, int x1) { tma_prefetch(m, x0, x1); }
#endif

// ---- tiles
// Every thread of the block takes part. Groups: the local experts, then the shared expert holding every token.
DS_D void build_tiles(const MoeArgs& a, Tiles* t) {
  const int id = tid(), n = nthreads(), each = div_up(a.G + 1, n), lo = id * each, first = a.plan.expert_off[a.base];
  for (int g = lo; g < lo + each && g <= a.G; ++g)
    t->off[g] = g <= a.E ? a.plan.expert_off[a.base + g] - first : a.plan.expert_off[a.base + a.E] - first + a.T;
  sync_cta();
  int mine = 0, all;
  for (int g = lo; g < lo + each && g < a.G; ++g) mine += div_up(t->off[g + 1] - t->off[g], a.N);
  int at = scan_excl(mine, t->tot, &all);
  for (int g = lo; g < lo + each && g <= a.G; ++g) {
    t->mb[g] = at;
    if (g < a.G) at += div_up(t->off[g + 1] - t->off[g], a.N);
  }
  sync_cta();
}
struct Tile {
  int g, m, nb, nbs, row, rows, mb;  // group, weight tile, token tile of nbs, first token row, rows, global token tile
};
DS_HD Tile tile_at(const Tiles* t, int G, int N, int per_mb, int64_t i) {
  Tile r;
  r.g = upper_owner(t->mb, G + 1, int(i / per_mb));
  r.nbs = t->mb[r.g + 1] - t->mb[r.g];
  const int rel = int(i - int64_t(t->mb[r.g]) * per_mb);
  r.m = rel / r.nbs; r.nb = rel % r.nbs;
  r.mb = t->mb[r.g] + r.nb;
  r.row = t->off[r.g] + r.nb * N;
  const int left = t->off[r.g + 1] - r.row;
  r.rows = left < N ? left : N;
  return r;
}
// Byte of the activation-scale buffer for 32-block kb of the n-th row of a token tile, in tensor-core order.
DS_HD int64_t scale_at(int mb, int n, int kb, int kblocks128, int atoms) {
  const int r = n % 128;
  return ((int64_t(mb) * kblocks128 + kb / 4) * atoms + n / 128) * 512 + tc::sf_atom_word(r) + kb % 4;
}

#ifndef KX_MOE_TILE
// ---- scatter: one block per token at a time, thread = 8 dims
__global__ void scatter_kernel(const __grid_constant__ MoeArgs a) {
  Tiles* t = reinterpret_cast<Tiles*>(smem_base());
  const int id = tid(), c = id * 8, kb = c / 32, atoms = atoms_of(a.N), K128 = a.H / 128;
  pdl_trigger();
  pdl_wait();
  build_tiles(a, t);
  const int first = a.plan.expert_off[a.base];
  for (int64_t tok = cta_id(); tok < a.T; tok += num_ctas()) {
    uint2 q;
    uint8_t code;
    if (a.x8) {
      q = *reinterpret_cast<const uint2*>(a.x8 + tok * a.H + c);
      code = a.x8_sf[tok * (a.H / 32) + kb];
    } else {
      const uint4 u = *reinterpret_cast<const uint4*>(a.x + tok * a.H + c);
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
      float v[8], mx = 0.0f;
      for (int i = 0; i < 8; ++i) { v[i] = bf16_dec(uint16_t(w[i / 2] >> (16 * (i & 1)))); mx = fmaxf(mx, fabsf(v[i])); }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      code = act_scale_code(mx);
      const float inv = ue8m0_dec(254u - code);
      q = make_uint2(0, 0);
      for (int i = 0; i < 4; ++i) {
        q.x |= uint32_t(e4m3_enc(clampf(v[i] * inv, 448.0f))) << (8 * i);
        q.y |= uint32_t(e4m3_enc(clampf(v[4 + i] * inv, 448.0f))) << (8 * i);
      }
    }
    for (int j = 0; j <= a.k; ++j) {
      int g = a.E, row = 0;
      if (j < a.k) {
        const int e = a.ids[tok * a.k + j];
        g = e - a.base;
        if (g < 0 || g >= a.E) continue;
        row = route_row(a.plan, tok, j, e) - first;
      } else {
        if (a.G == a.E) break;
        row = t->off[a.E] + int(tok);
      }
      *reinterpret_cast<uint2*>(a.xr + int64_t(row) * a.H + c) = q;
      const int n = row - t->off[g];
      if (id % 4 == 0) a.xr_sf[scale_at(t->mb[g] + n / a.N, n % a.N, kb, K128, atoms)] = code;
      if (id == 0) a.row_w[row] = j < a.k ? a.w[tok * a.k + j] : 1.0f;
    }
  }
}

#endif

// ---- the grouped GEMM. PHASE 0: w1 | w3 with the SwiGLU epilogue. PHASE 1: w2.
template <int PHASE, int N>
__global__ void __launch_bounds__(kMoeThreads, 1) moe_gemm_kernel(const __grid_constant__ MoeArgs a) {
  constexpr int kEpi = 128, kAhead = 8;  // epilogue threads; stages a weight scale is loaded early
  constexpr int S = stages_of(N), kStage = stage_bytes(N), kAtoms = atoms_of(N), kB = 128 * 128, kSa = kB + N * 128, kSb = kSa + 512;
  uint8_t* sm = smem_base();
  auto* s = reinterpret_cast<MoeSmem<N>*>(sm + S * kStage);
  const Phase& p = a.p[PHASE];
  const int id = tid(), warp = id / 32, lane = id % 32, nk = p.K / 128;
  if (id == 0) {
    for (int i = 0; i < S; ++i) { bar_init(&s->full[i], 5); bar_init(&s->empty[i], 1); }
    for (int i = 0; i < 2; ++i) { bar_init(&s->tfull[i], 1); bar_init(&s->tempty[i], 4); }
    bar_init_done();
  }
  if (warp == 9) tmem_alloc(&s->tmem, uint32_t(tmem_cols(N)));
  __syncwarp();
  tc::fence_before();
  pdl_trigger();
  pdl_wait();
  build_tiles(a, &s->tiles);
  tc::fence_after();
  const uint32_t tb = s->tmem, sfa = tb + 2 * N, sfb = sfa + 4;
  const int64_t total = int64_t(s->tiles.mb[a.G]) * p.tiles_m;
  const int64_t t0 = share(total, cta_id(), num_ctas()), t1 = share(total, cta_id() + 1, num_ctas());

  if (warp == 8) {
    // ---- TMA producer
    if (lane == 0) {
      int64_t ahead = t0;  // the L2 prefetch cursor: weight tile, K block
      int ahead_k = 0, ahead_g = -1, ahead_m = -1;
      Tile at = t0 < t1 ? tile_at(&s->tiles, a.G, N, p.tiles_m, t0) : Tile{};
      auto weights = [&](const Tile& t, int kk, uint8_t* dst, uint64_t* bar, bool last) {
        // dst null = prefetch. Phase 0 tiles are 64 rows of w1 over the same 64 rows of w3.
        for (int half = 0; half < (PHASE == 0 ? 2 : 1); ++half) {
          const bool fp8 = t.g == a.E;
          const TensorMap* m = fp8 ? &p.s_map[half] : &p.w_map[0];
          const int row = PHASE == 0 ? t.m * 64 + (fp8 ? 0 : (t.g * 2 + half) * a.I) : t.m * 128 + (fp8 ? 0 : t.g * a.H);
          if (dst) load_tile(dst + half * 64 * 128, m, bar, kk * 128, row, last);
          else prefetch_tile(m, kk * 128, row);
        }
      };
      auto prefetch = [&] {
        while (ahead < t1 && at.g == ahead_g && at.m == ahead_m) {  // same weight rows as the tile before
          if (++ahead < t1) at = tile_at(&s->tiles, a.G, N, p.tiles_m, ahead);
        }
        if (ahead >= t1) return;
        weights(at, ahead_k, nullptr, nullptr, false);
        if (++ahead_k == nk) { ahead_k = 0; ahead_g = at.g; ahead_m = at.m; }
      };
      for (int i = 0; i < a.dist; ++i) prefetch();
      int64_t n = 0;
      for (int64_t i = t0; i < t1; ++i) {
        const Tile t = tile_at(&s->tiles, a.G, N, p.tiles_m, i);
        for (int kk = 0; kk < nk; ++kk, ++n) {
          const int st = int(n % S);
          uint8_t* q = sm + st * kStage;
          if (n >= S) bar_wait(&s->empty[st], uint32_t(n / S - 1));
          bar_expect(&s->full[st], (t.g == a.E ? 128 * 128 : 128 * 64) + N * 128 + kAtoms * 512);  // FP4 counts packed bytes
          weights(t, kk, q, &s->full[st], t.nb == t.nbs - 1);
          load_tile(q + kB, &p.b_map, &s->full[st], kk * 128, t.row, false);
          bulk_copy(q + kSb, p.b_sf + (int64_t(t.mb) * nk + kk) * kAtoms * 512, kAtoms * 512, &s->full[st]);
          prefetch();
        }
      }
    }
  } else if (warp == 9) {
    // ---- MMA issuer, whole warp converged
    int64_t n = 0;
    for (int64_t i = t0; i < t1; ++i) {
      const Tile t = tile_at(&s->tiles, a.G, N, p.tiles_m, i);
      const int k2 = int(i - t0), acc = k2 & 1, cols = div_up(t.rows, 16) * 16;
      const bool fp8 = t.g == a.E;
      if (k2 >= 2) { bar_wait(&s->tempty[acc], uint32_t(k2 / 2 - 1)); }
      tc::fence_after();
      for (int kk = 0; kk < nk; ++kk, ++n) {
        const int st = int(n % S);
        const uint8_t* q = sm + st * kStage;
        bar_wait(&s->full[st], uint32_t(n / S));
        if (lane == 0) {  // issued in order with the MMAs, so the previous stage has already read its scales
          sf_to_tmem(sfa, q + kSa);
          for (int x = 0; x < kAtoms; ++x) sf_to_tmem(sfb + uint32_t(4 * x), q + kSb + x * 512);
        }
        __syncwarp();
        for (int c = 0; c < 4; ++c)
          umma<N>(tb + uint32_t(acc * N), tc::smem_desc(smem_u32(q) + uint32_t(c * 32), 0, 1024, tc::kSw128),
                  tc::smem_desc(smem_u32(q + kB) + uint32_t(c * 32), 0, 1024, tc::kSw128), idesc_mx8(fp8, cols, c), sfa, sfb, (kk | c) != 0);
        __syncwarp();
        if (lane == 0) commit(&s->empty[st]);
      }
      if (lane == 0) commit(&s->tfull[acc]);
    }
  } else if (warp >= 4) {
    // ---- weight scales: thread = weight row, one 4-byte word per stage. The word is loaded kAhead stages before it is
    // needed and moves down a register queue, so this warp group never waits for memory once it is running.
    const int r = id - kEpi;
    int64_t ahead = t0;
    int ahead_k = 0;
    const uint8_t* src = nullptr;
    auto open = [&] {
      if (ahead >= t1) return;
      const Tile t = tile_at(&s->tiles, a.G, N, p.tiles_m, ahead);
      const bool fp8 = t.g == a.E;
      const int half = PHASE == 0 && r >= 64, row = PHASE == 0 ? t.m * 64 + r % 64 : t.m * 128 + r, kb = p.K / 32;
      if (fp8) src = p.s_sf[half] + int64_t(row / 32) * kb;
      else src = p.w_sf + (int64_t(t.g) * (PHASE == 0 ? 2 * a.I : a.H) + half * a.I + row) * kb;
    };
    auto next = [&]() -> uint32_t {
      if (ahead >= t1) return 0u;
      const uint32_t v = *reinterpret_cast<const uint32_t*>(src + ahead_k * 4);
      if (++ahead_k == nk) { ahead_k = 0; ++ahead; open(); }
      return v;
    };
    open();
    uint32_t queue[kAhead];
    for (int i = 0; i < kAhead; ++i) queue[i] = next();
    const int64_t stages = (t1 - t0) * nk;
    for (int64_t n = 0; n < stages; ++n) {
      const int st = int(n % S);
      const uint32_t v = queue[0];
      for (int i = 0; i + 1 < kAhead; ++i) queue[i] = queue[i + 1];
      queue[kAhead - 1] = next();
      if (n >= S) bar_wait(&s->empty[st], uint32_t(n / S - 1));
      *reinterpret_cast<uint32_t*>(sm + st * kStage + kSa + tc::sf_atom_word(r)) = v;
      fence_async();
      __syncwarp();
      if (lane == 0) bar_arrive(&s->full[st]);
    }
  } else {
    // ---- epilogue
    const uint32_t my = uint32_t(warp * 32) << 16;
    int flip = 0;
    for (int64_t i = t0; i < t1; ++i) {
      const Tile t = tile_at(&s->tiles, a.G, N, p.tiles_m, i);
      const int k2 = int(i - t0), acc = k2 & 1;
      bar_wait(&s->tfull[acc], uint32_t(k2 / 2));
      __syncwarp();
      tc::fence_after();
      for (int c = 0; c < t.rows; c += 16) {
        float v[16];
        tmem_ld16(my + tb + uint32_t(acc * N + c), v);
        if (PHASE == 1) {
          for (int n = 0; n < 16; ++n)
            if (c + n < t.rows) a.d2[int64_t(t.row + c + n) * a.H + t.m * 128 + id] = bf16_enc(v[n]);
          continue;
        }
        // Lanes 0-63 hold w1 . x (the gate), lanes 64-127 w3 . x (the value) for the same 64 columns of h. Each half
        // hands the other 8 tokens, so both compute 8 tokens and all four warps share the SwiGLU work.
        const int col = id % 64, up = id / 64;
        uint16_t* out = s->swap[flip][up][col];
        const uint16_t* in = s->swap[flip][up ^ 1][col];
        for (int n = 0; n < 8; ++n) out[n] = bf16_enc(v[up ? n : 8 + n]);
        bar_sync(2, kEpi);
        for (int n = 0; n < 8; ++n) {
          const int tok = c + n + (up ? 8 : 0);
          const float mine = bf16_dec(bf16_enc(v[up ? 8 + n : n])), other = bf16_dec(in[n]);
          const float g = fminf(up ? other : mine, 10.0f), u = clampf(up ? mine : other, 10.0f);
          const float rw = tok < t.rows ? a.row_w[t.row + tok] : 0.0f;
          const float h = bf16_dec(bf16_enc(rw * (g / (1.0f + expf(-g)) * u)));
          float mx = fabsf(h);
          for (int d = 1; d < 32; d *= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
          if (tok >= t.rows) continue;
          const uint8_t code = act_scale_code(mx);
          a.h[int64_t(t.row + tok) * a.I + t.m * 64 + col] = e4m3_enc(clampf(h * ue8m0_dec(254u - code), 448.0f));
          if (lane == 0) a.h_sf[scale_at(t.mb, tok, (t.m * 64 + col) / 32, a.I / 128, kAtoms)] = code;
        }
        flip ^= 1;  // the other half may still be reading this buffer
      }
      __syncwarp();
      tc::fence_before();
      if (lane == 0) bar_arrive(&s->tempty[acc]);
    }
  }
  sync_cta();
  if (warp == 9) { tc::fence_after(); tmem_dealloc(tb, uint32_t(tmem_cols(N))); }
}

template <int PHASE, int N> int launch_gemm(const MoeArgs& a, int ctas, cudaStream_t st) {
  int rc = 0;
  KX_LAUNCH(rc, st, ctas, kMoeThreads, 1, MoeSmem<N>::bytes(), true, (a), moe_gemm_kernel<PHASE, N>);
  return rc;
}
// The build compiles this file once per tile size with KX_MOE_TILE and once without: the compiles run side by side.
#ifdef KX_MOE_TILE
template int launch_gemm<0, KX_MOE_TILE>(const MoeArgs&, int, cudaStream_t);
template int launch_gemm<1, KX_MOE_TILE>(const MoeArgs&, int, cudaStream_t);
}  // namespace kx
#else
#ifdef KX_MOE_SPLIT
#define KX_EXTERN_TILE(n)                                                   \
  extern template int launch_gemm<0, n>(const MoeArgs&, int, cudaStream_t); \
  extern template int launch_gemm<1, n>(const MoeArgs&, int, cudaStream_t);
KX_EXTERN_TILE(16)
KX_EXTERN_TILE(64)
KX_EXTERN_TILE(128)
KX_EXTERN_TILE(192)
#endif

// ---- combine: thread = 8 dims of one token
__global__ void combine_kernel(const __grid_constant__ MoeArgs a) {
  pdl_trigger();
  pdl_wait();
  const int64_t t = cta_id();
  const int first = a.plan.expert_off[a.base];
  int row[kRouteMaxK + 1], ex[kRouteMaxK + 1], n = 0;
  for (int j = 0; j < a.k; ++j) {
    const int e = a.ids[t * a.k + j];
    if (e < a.base || e >= a.base + a.E) continue;
    const int r = route_row(a.plan, t, j, e) - first;
    int at = n++;
    while (at > 0 && ex[at - 1] > e) { ex[at] = ex[at - 1]; row[at] = row[at - 1]; --at; }
    ex[at] = e; row[at] = r;
  }
  if (a.G > a.E) row[n++] = a.plan.expert_off[a.base + a.E] - first + int(t);
  for (int c = tid() * 8; c < a.H; c += nthreads() * 8) {
    float s[8];
    for (int i = 0; i < 8; ++i) s[i] = 0.0f;
    for (int j = 0; j < n; ++j) {
      const uint4 u = *reinterpret_cast<const uint4*>(a.d2 + int64_t(row[j]) * a.H + c);
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
      for (int i = 0; i < 8; ++i) s[i] += bf16_dec(uint16_t(w[i / 2] >> (16 * (i & 1))));
    }
    if (a.y_bf16) {
      *reinterpret_cast<uint4*>(static_cast<uint16_t*>(a.y) + t * a.H + c) =
          make_uint4(pack_bf16x2(s[0], s[1]), pack_bf16x2(s[2], s[3]), pack_bf16x2(s[4], s[5]), pack_bf16x2(s[6], s[7]));
    } else {
      for (int i = 0; i < 8; ++i) static_cast<float*>(a.y)[t * a.H + c + i] = s[i];
    }
  }
}

// ---- tile choice. Expected time of both GEMMs for token tile N, when each of E experts gets Poisson(mean) rows: per
// weight tile the slowest of the HBM share (first token tile only), the MMAs, and the stages' L2 round trips.
inline double moe_seconds(int N, double mean, int E, int H, int I) {
  constexpr double kSms = 148, kL2 = 0.9e-6;
  double t = 0, pr = std::exp(-mean);
  const int top = int(mean + 8 * std::sqrt(mean) + 16);
  for (int rows = 1; rows <= top; ++rows) {
    // The Poisson weight underflows for large means: fall back to the mean itself.
    if (mean > 600) { if (rows != int(mean)) continue; pr = 1; } else { pr *= mean / rows; }
    for (int ph = 0; ph < 2; ++ph) {
      const int K = ph ? I : H, nm = ph ? H / 128 : I / 64;
      for (int left = rows, nb = 0; left > 0; left -= N, ++nb) {
        const double hbm = nb ? 0.0 : 128.0 * K * 0.53125 / (kHbm / kSms);
        const double mma = 2.0 * 128 * K * (div_up(left < N ? left : N, 16) * 16) / (kMxfp8 / kSms);
        const double lat = K / 128.0 / stages_of(N) * kL2;
        const double m = hbm > mma ? hbm : mma;
        t += pr * nm * (m > lat ? m : lat);
      }
    }
  }
  return t * E / kSms;
}
inline int choose_tile(double mean, int E, int H, int I) {
  int best = 16;
  double t = 1e300;
  for (int n : {16, 64, 128, 192}) {
    const double x = moe_seconds(n, mean, E, H, I);
    if (x < 0.98 * t) { t = x; best = n; }  // on a near tie the smaller tile wins: it keeps more weight stages in flight
  }
  return best;
}

template <int PHASE> inline int launch_phase(const MoeArgs& a, int ctas, cudaStream_t st) {
  switch (a.N) {
    case 16: return launch_gemm<PHASE, 16>(a, ctas, st);
    case 64: return launch_gemm<PHASE, 64>(a, ctas, st);
    case 128: return launch_gemm<PHASE, 128>(a, ctas, st);
    default: return launch_gemm<PHASE, 192>(a, ctas, st);
  }
}
}  // namespace kx

namespace {
kx::Timer g_t;
int32_t* g_done = nullptr;
int g_sms = 148, g_tile = 0, g_dist = 24;

int32_t init(uint64_t, int32_t device, uint32_t) {
  cudaSetDevice(device);
  g_t.init();
  void* p = nullptr;
  if (cudaMalloc(&p, 256) != cudaSuccess) return DS_ERR_CUDA;
  g_done = static_cast<int32_t*>(p);
  cudaMemsetAsync(g_done, 0, 256, nullptr);
  cudaStreamSynchronize(nullptr);
#ifdef DS_CPU_EMU
  g_sms = 7;
#else
  cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, device);
  if (!kx::idescs_match<16>() || !kx::idescs_match<64>() || !kx::idescs_match<128>() || !kx::idescs_match<192>()) {
    std::fprintf(stderr, "[fused_moe] this CUTLASS builds different MMA descriptors\n");
    return DS_ERR_UNSUPPORTED;
  }
#endif
  g_tile = kx::env_int("DS_MOE_TILE", 0);       // 16, 64, 128 or 192 tokens per tile; 0 = by step size
  g_dist = kx::env_int("DS_MOE_PREFETCH", 24);  // weight stages prefetched into L2 ahead of the pipeline; 0 = off
  return ds::cuda_status("fused_moe init");
}

int32_t run(const DsBatchPlan* p, const DsLayerSpec* l, const DsWeightHandle* w, int32_t nw, void* scratch, size_t bytes, DsKernelMetrics* m) {
  if (!ds::plan_ok(p) || !l) return DS_ERR_BAD_PLAN;
  const cudaStream_t st = kx::stream_of(p);
  kx::MoeArgs a{};
  a.T = int(p->num_tokens); a.H = int(l->hidden_size); a.I = int(l->moe_inter); a.k = int(l->topk); a.base = int(l->expert_base);
  const DsWeightHandle* h13 = ds::find_weight(w, nw, DS_TENSOR_MOE_W13);
  const DsWeightHandle* hy = ds::find_weight(w, nw, DS_IO_MOE_Y);
  const uint8_t* w2 = ds::find_ptr<uint8_t>(w, nw, DS_TENSOR_MOE_W2);
  a.p[0].w_sf = ds::find_ptr<uint8_t>(w, nw, DS_TENSOR_MOE_W13_SCALE);
  a.p[1].w_sf = ds::find_ptr<uint8_t>(w, nw, DS_TENSOR_MOE_W2_SCALE);
  a.x = ds::find_ptr<uint16_t>(w, nw, DS_IO_MOE_X);
  a.x8 = ds::find_ptr<uint8_t>(w, nw, KX_IO_HC_X8);
  a.x8_sf = ds::find_ptr<uint8_t>(w, nw, KX_IO_HC_X8_SCALE);
  if (!h13 || !hy || !w2 || !a.p[0].w_sf || !a.p[1].w_sf || (!a.x && !(a.x8 && a.x8_sf))) return DS_ERR_MISSING_WEIGHT;
  if (!a.x8_sf) a.x8 = nullptr;
  a.y = ds::as_ptr<void>(hy->device_ptr);
  a.y_bf16 = hy->dtype == DS_DTYPE_BF16;
  a.ids = ds::as_ptr<int32_t>(p->moe_expert_ids_ptr);
  a.w = ds::as_ptr<float>(p->moe_expert_weights_ptr);
  if (!a.ids || !a.w || a.T <= 0 || a.H % 256 || a.I % 128 || a.k < 1 || a.k > kx::kRouteMaxK) return DS_ERR_BAD_PLAN;
  const uint8_t* w13 = ds::as_ptr<uint8_t>(h13->device_ptr);
  a.E = int(h13->byte_size / (uint64_t(2 * a.I) * uint64_t(a.H / 2)));
  // The shared expert, stacked (DS_IO_MOE_SHARED_*) or as the checkpoint's three tensors.
  const uint8_t *s1 = ds::find_ptr<uint8_t>(w, nw, DS_IO_MOE_SHARED_W13), *s3 = nullptr, *s2 = ds::find_ptr<uint8_t>(w, nw, DS_IO_MOE_SHARED_W2);
  const int64_t H = a.H, I = a.I;
  if (s1) {
    s3 = s1 + I * H;
    a.p[0].s_sf[0] = ds::find_ptr<uint8_t>(w, nw, DS_IO_MOE_SHARED_W13_SCALE);
    a.p[0].s_sf[1] = a.p[0].s_sf[0] ? a.p[0].s_sf[0] + I / 32 * (H / 32) : nullptr;
    a.p[1].s_sf[0] = ds::find_ptr<uint8_t>(w, nw, DS_IO_MOE_SHARED_W2_SCALE);
  } else {
    s1 = ds::find_ptr<uint8_t>(w, nw, DS_TENSOR_SHARED_W1);
    s3 = ds::find_ptr<uint8_t>(w, nw, DS_TENSOR_SHARED_W3);
    s2 = ds::find_ptr<uint8_t>(w, nw, DS_TENSOR_SHARED_W2);
    a.p[0].s_sf[0] = ds::find_ptr<uint8_t>(w, nw, DS_TENSOR_SHARED_W1_SCALE);
    a.p[0].s_sf[1] = ds::find_ptr<uint8_t>(w, nw, DS_TENSOR_SHARED_W3_SCALE);
    a.p[1].s_sf[0] = ds::find_ptr<uint8_t>(w, nw, DS_TENSOR_SHARED_W2_SCALE);
  }
  const bool shared = s1 != nullptr;
  if (shared && (!s3 || !s2 || !a.p[0].s_sf[0] || !a.p[0].s_sf[1] || !a.p[1].s_sf[0])) return DS_ERR_MISSING_WEIGHT;
  a.G = a.E + (shared ? 1 : 0);
  const int all = int(l->experts);
  if (a.E < 1 || a.G >= kx::kMaxGroups || a.base + a.E > all || all > kx::kRouteMaxE) return DS_ERR_BAD_PLAN;
  a.N = g_tile ? g_tile : kx::choose_tile(double(a.T) * a.k / all, a.E, a.H, a.I);
  if (a.N != 16 && a.N != 64 && a.N != 128 && a.N != 192) return DS_ERR_BAD_PLAN;
  a.dist = g_dist;

  const int blocks = kx::div_up(a.T, kx::kRouteBlock), atoms = kx::atoms_of(a.N);
  const size_t T = size_t(a.T), R = T * size_t(a.k + (shared ? 1 : 0)), uH = size_t(H), uI = size_t(I);
  const size_t mbs = (T * size_t(a.k) < size_t(a.E) ? T * size_t(a.k) : size_t(a.E)) + R / size_t(a.N) + 1;
  ds::Scratch sc{static_cast<uint8_t*>(scratch), bytes};
  a.xr = sc.take<uint8_t>(R * uH);
  a.xr_sf = sc.take<uint8_t>(mbs * (uH / 128) * size_t(atoms) * 512);
  a.h = sc.take<uint8_t>(R * uI);
  a.h_sf = sc.take<uint8_t>(mbs * (uI / 128) * size_t(atoms) * 512);
  a.row_w = sc.take<float>(R);
  a.d2 = sc.take<uint16_t>(R * uH);
  a.plan = kx::RoutePlan{ds::find_ptr<int32_t>(w, nw, KX_IO_ROUTE_RANK), ds::find_ptr<int32_t>(w, nw, KX_IO_ROUTE_BLOCK_OFF),
                         ds::find_ptr<int32_t>(w, nw, KX_IO_ROUTE_EXPERT_OFF), g_done, a.T, a.k, all};
  const bool planned = a.plan.rank && a.plan.block_off && a.plan.expert_off;
  if (!planned) {
    a.plan.rank = sc.take<int32_t>(T * size_t(a.k));
    a.plan.block_off = sc.take<int32_t>(size_t(blocks) * size_t(all));
    a.plan.expert_off = sc.take<int32_t>(size_t(all) + 1);
  }
  if (!sc.ok) { std::fprintf(stderr, "[fused_moe] scratch: need %zu bytes, have %zu\n", sc.used, bytes); return DS_ERR_SCRATCH_TOO_SMALL; }

  kx::Phase &g1 = a.p[0], &g2 = a.p[1];
  g1.K = a.H; g1.tiles_m = a.I / 64;
  g2.K = a.I; g2.tiles_m = a.H / 128;
  g1.w_map[0] = kx::make_map(w13, H, int64_t(a.E) * 2 * I, H / 2, 128, 64, kx::kMapU4Unpacked);
  g2.w_map[0] = kx::make_map(w2, I, int64_t(a.E) * H, I / 2, 128, 128, kx::kMapU4Unpacked);
  if (shared) {
    g1.s_map[0] = kx::make_map(s1, H, I, H, 128, 64, kx::kMapU8);
    g1.s_map[1] = kx::make_map(s3, H, I, H, 128, 64, kx::kMapU8);
    g2.s_map[0] = kx::make_map(s2, I, H, I, 128, 128, kx::kMapU8);
  }
  g1.b_map = kx::make_map(a.xr, H, int64_t(R), H, 128, a.N, kx::kMapU8);
  g2.b_map = kx::make_map(a.h, I, int64_t(R), I, 128, a.N, kx::kMapU8);
  g1.b_sf = a.xr_sf; g2.b_sf = a.h_sf;

  if (m) g_t.start(st);
  int rc = 0;
  if (!planned) {
    kx::PlanArgs pa{a.plan, a.ids};
    KX_LAUNCH(rc, st, blocks, kx::kRouteBlock, 1, sizeof(kx::RouteSmem), true, (pa), kx::route_plan_kernel);
  }
  if (rc == 0) KX_LAUNCH(rc, st, a.T < g_sms * 3 ? a.T : g_sms * 3, a.H / 8, 1, sizeof(kx::Tiles), true, (a), kx::scatter_kernel);
  if (rc == 0) rc = kx::launch_phase<0>(a, g_sms, st);
  if (rc == 0) rc = kx::launch_phase<1>(a, g_sms, st);
  if (rc == 0) KX_LAUNCH(rc, st, a.T, 128, 1, 0, true, (a), kx::combine_kernel);
  if (rc != 0) { std::fprintf(stderr, "[fused_moe] launch failed: %d\n", rc); return DS_ERR_CUDA; }
  if (m) {
    const double us = g_t.stop_us(st);
    std::vector<int32_t> off(size_t(all) + 1);
    cudaMemcpy(off.data(), a.plan.expert_off, off.size() * 4, cudaMemcpyDeviceToHost);
    uint64_t hit = 0;
    for (int e = a.base; e < a.base + a.E; ++e) hit += off[size_t(e) + 1] > off[size_t(e)];
    const uint64_t rows = uint64_t(off[size_t(a.base + a.E)] - off[size_t(a.base)]) + (shared ? T : 0);
    const uint64_t one = 2 * uI * (uH / 2 + uH / 32) + uH * (uI / 2 + uI / 32), sh = shared ? 3 * uI * uH + 3 * (uI / 32) * (uH / 32) : 0;
    // The floor counts every hit weight once, x in and y out. Row copies and d2 are this kernel's own overhead.
    const uint64_t hbm = hit * one + sh + T * uH * (a.x8 ? 1 : 2) + T * uH * (a.y_bf16 ? 2 : 4), flops = 6 * rows * uI * uH;
    kx::fill_metrics(m, us, hbm, flops, double(flops) / kx::kMxfp8);
  }
  return ds::cuda_status("fused_moe run");
}
void teardown() {
  g_t.destroy();
  if (g_done) cudaFree(g_done);
  g_done = nullptr;
}

const DsKernelPluginVTable kVTable = {DS_KERNEL_PLUGIN_MAGIC, DS_KERNEL_ABI_VERSION, DS_KERNEL_MXFP4_MOE,
                                      sizeof(DsKernelPluginVTable), "fused_mxfp4_moe", DS_TARGET, ds_build_id, init, run, teardown};
}  // namespace

extern "C" DS_PLUGIN_EXPORT const DsKernelPluginVTable* ds_kernel_plugin_get_vtable(void) { return &kVTable; }
#endif  // KX_MOE_TILE
