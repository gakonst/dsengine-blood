// fused_router_permute.cu: gate GEMM -> sqrt(softplus) -> noaux_tc top-6 -> weights -> expert permutation, one launch.
//
//   score[t, e] = sqrt(softplus(x[t] . gate[e]))         FP32 accumulation of BF16 x BF16, as the model's fp32 linear
//   ids[t]      = top-6 of score + bias, best first, ties to the lower expert
//   w[t]        = 1.5 * score[ids] / (sum + 1e-20)       the bias picks experts, it does not weigh them
//   permutation = rank / block_off / expert_off tables   (route_plan.cuh): the grouped MoE GEMM starts from these
//
// The work is cut three ways: tokens into blocks of 128 (M), experts into G groups (N = 384 / G), dims into S segments. One
// CTA takes one (block, group, segment): one warp feeds the TMA, one the tensor cores, eight pick. The S segments of a
// group form a hardware cluster and add their partial logits through distributed shared memory. Each group then keeps the
// best six of its own experts, only these candidates, 48 bytes per token, go through global memory, and the last CTA of
// a block to finish picks the best six of all and builds the block's tables.
//
// What decides the cut, measured on a B300: a trip to memory takes 1 to 2 us; one TMA copy takes 418 cycles however small
// it is and needs 32 KB or more to reach 110 B/cycle, hence 3-D boxes of several 64-dim chunks; one MMA takes at least 75
// cycles however small N is. A long chain of small MMAs is therefore the worst shape for a small batch, and it gets
// S = 8. A large batch fills the SMs with tokens and needs no segments. plan_cut below weighs these costs.
//
// For a given S every logit is the same chain of MMAs, whatever G. S follows from the batch size, and another S adds the
// same products in another order, so the last bits of a logit can depend on the batch, as with any BLAS.
//
// scratch, unless S = G = 1: 48 bytes x G per token. Without it the kernel runs uncut.
#define KX_ROUTE_LIST
#include "route_plan.cuh"
#include "kx_io.h"

namespace kx {

#ifdef DS_CPU_EMU
struct alignas(16) float4 { float x, y, z, w; };
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
#endif

constexpr float kRouteScale = 1.5f;

struct Cand { float key; int32_t e; };  // score + bias, expert
struct RouterArgs {
  TensorMap x_map, gate_map;   // [H / 64 chunks][rows][64 dims] in boxes [chunks, rows, 64] and [chunks, piece, 64]
  RoutePlan plan;
  const float* bias;
  int32_t* ids;
  float* w;
  Cand* cand;                  // [blocks][G][K][rows], used unless S = G = 1
  int32_t* parts;              // [blocks], zero between launches
  int S, G, N, piece;          // N = E / G experts per CTA, in MMAs of piece columns
  int steps;                   // 64-dim chunks per CTA, H / 64 / S
  int rows, chunks, stages, stage_bytes;  // a stage holds chunks x (rows of x, N rows of the gate)
};

// sqrt(log(1 + e^x)). With u = 1 + y rounded, log(1 + y) = log(u) * y / (u - 1) cancels the rounding of u, so a small y
// keeps its relative precision without log1p. Above 20 softplus is x, torch's threshold. No library calls: each of them
// branches for special cases, and the compiler does not interleave experts across branches.
DS_D float sqrt_softplus(float x) {
#ifdef DS_CPU_EMU
  return std::sqrt(x > 20.0f ? x : std::log1p(std::exp(x)));
#else
  float y, l, r, s;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.44269504f));
  const float u = 1.0f + y, d = u - 1.0f;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(l) : "f"(u));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
  const float v = d == 0.0f ? y : l * 0.693147181f * (y * r);
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(s) : "f"(x > 20.0f ? x : v));
  return s;
#endif
}

// Compare-exchange: afterwards a holds the better candidate. Higher key first, ties to the lower expert.
DS_D void order(float& ka, int& ea, float& kb, int& eb) {
  const bool swap = (kb > ka) | ((kb == ka) & (eb < ea));
  const float k = ka;
  const int e = ea;
  ka = swap ? kb : ka; ea = swap ? eb : ea;
  kb = swap ? k : kb; eb = swap ? e : eb;
}
// Two sorted lists of n / 2, one behind the other -> one sorted list of n, n a power of two (bitonic merge).
template <int n> DS_D void merge_halves(float* k, int* e) {
  KX_UNROLL for (int i = 0; i < n / 4; ++i) {
    const int a = n / 2 + i, b = n - 1 - i;
    const float tk = k[a]; k[a] = k[b]; k[b] = tk;
    const int te = e[a]; e[a] = e[b]; e[b] = te;
  }
  KX_UNROLL for (int d = n / 2; d > 0; d /= 2)
    KX_UNROLL for (int i = 0; i < n; ++i) if (!(i & d)) order(k[i], e[i], k[i + d], e[i + d]);
}

// The K best so far, best first. K is 6 or 8.
template <int K> struct Best {
  float key[K];
  int e[K];
  DS_D void init() { KX_UNROLL for (int j = 0; j < K; ++j) { key[j] = -INFINITY; e[j] = 1 << 20; } }
  // The best of 16 new candidates: sorted pairs, fours, eights, then one merge.
  DS_D void take16(const float* v, int first) {
    float k[16];
    int x[16];
    KX_UNROLL for (int i = 0; i < 16; ++i) { k[i] = v[i]; x[i] = first + i; }
    KX_UNROLL for (int i = 0; i < 16; i += 2) merge_halves<2>(k + i, x + i);
    KX_UNROLL for (int i = 0; i < 16; i += 4) merge_halves<4>(k + i, x + i);
    KX_UNROLL for (int i = 0; i < 16; i += 8) merge_halves<8>(k + i, x + i);
    KX_UNROLL for (int j = 0; j < K; ++j) { key[j] = k[j]; e[j] = x[j]; }
    merge(k + 8, x + 8);
  }
  // Another sorted list of K. Pairing the best of one with the worst of the other leaves the K best of both here, in an
  // order that falls and then rises; a few comparators sort that. The seven for K = 6 were found by search and checked
  // against every such input (0-1 principle).
  DS_D void merge(const float* k2, const int* e2) {
    float k[K];
    int x[K];
    KX_UNROLL for (int j = 0; j < K; ++j) { k[j] = k2[K - 1 - j]; x[j] = e2[K - 1 - j]; }
    KX_UNROLL for (int j = 0; j < K; ++j) order(key[j], e[j], k[j], x[j]);
    if (K == 6) {
      constexpr int net[7][2] = {{0, 4}, {0, 5}, {1, 5}, {2, 4}, {3, 5}, {2, 3}, {4, 5}};
      KX_UNROLL for (int i = 0; i < 7; ++i) order(key[net[i][0]], e[net[i][0]], key[net[i][1]], e[net[i][1]]);
    } else {
      KX_UNROLL for (int d = K / 2; d > 0; d /= 2)
        KX_UNROLL for (int i = 0; i < K; ++i) if (!(i & d) && i + d < K) order(key[i], e[i], key[i + d], e[i + d]);
    }
  }
  // One candidate whose expert is above all in the list. Every slot decides from the old list: no branches, no chain.
  DS_D void add(float k, int x) {
    bool above = false;  // whether the slot before this one moves down into it
    float k0 = 0.0f;
    int e0 = 0;
    KX_UNROLL for (int j = 0; j < K; ++j) {
      const bool in = k > key[j];
      const float k1 = key[j];
      const int e1 = e[j];
      key[j] = in ? (above ? k0 : k) : k1;
      e[j] = in ? (above ? e0 : x) : e1;
      above = in; k0 = k1; e0 = e1;
    }
  }
};

constexpr int kPickWarps = 8, kPick = kPickWarps * 32, kRouterThreads = kPick + 64, kRouterMaxStages = 16, kMaxCols = 192, kMaxChunks = 4;
// S > 1: every warp takes up to kMaxRows tokens. Partial logits are [rows][N + 4]: 4 floats of padding keep the rows of 32
// lanes on different banks.
constexpr int kMaxRows = 4;
DS_D int lowest_bit(uint32_t v) {
#ifdef DS_CPU_EMU
  return __builtin_ctz(v);
#else
  return __ffs(int(v)) - 1;
#endif
}
DS_HD int logit_stride(int N) { return N + 4; }
DS_HD int logits_bytes(int S, int rows, int N) { return S > 1 ? rows * logit_stride(N) * 4 : 0; }
// v[i][c] without giving the array an address.
DS_D float pick4x4(const float (&v)[kMaxRows][kMaxChunks], int i, int c) {
  float r = 0.0f;
  KX_UNROLL for (int a = 0; a < kMaxRows; ++a) KX_UNROLL for (int b = 0; b < kMaxChunks; ++b) if (a == i && b == c) r = v[a][b];
  return r;
}
struct RouterSmem {  // behind the stages
  uint64_t full[kRouterMaxStages], empty[kRouterMaxStages], tfull;
  alignas(16) float bias[kRouteMaxE];
  uint32_t tmem;
  int last;
};
// On top of the stages, once the MMAs are done with them, and behind the partial logits if S > 1. The token is always the
// last index: 32 lanes that step through shared memory in strides of 64 bytes and up hit the same few banks.
struct TopSmem {
  float keys[16][kPick];
  Cand half[kRouteMaxK][kRouteBlock];              // the list of the other warp for this token
  Cand part[kMaxChunks][kRouteMaxK][kRouteBlock];  // S > 1: one list per 32 experts
  uint32_t mask[4][kRouteMaxE];
  int count[kRouteMaxE], tot[kPickWarps];
  uint4 copy[1];
};
constexpr int kCopyAt = int(offsetof(TopSmem, copy));
constexpr size_t kStageSpace = (kMaxDynSmem - sizeof(RouterSmem)) / 1024 * 1024;

// chunks tiles of [rows, 64] BF16, chunk after chunk, each in the 128-byte swizzle the MMA reads.
DS_D void tma_chunks(uint8_t* dst, const TensorMap* m, uint64_t* bar, int row, int chunk, int rows, int chunks) {
#ifdef DS_CPU_EMU
  for (int c = 0; c < chunks; ++c) tma_2d(dst + c * rows * 128, m, bar, (chunk + c) * 64, row);
#else
  (void)rows; (void)chunks;
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               ::"r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(0), "r"(row), "r"(chunk) : "memory");
#endif
}

// n x 16 bytes from global to shared memory by all picking warps, many loads in flight.
DS_D void copy_in(uint4* to, const void* from, int n) {
  const uint4* p = static_cast<const uint4*>(from);
  constexpr int kAhead = 24;
  for (int i = tid(); i < n; i += kPick * kAhead) {
    uint4 v[kAhead];
    KX_UNROLL for (int j = 0; j < kAhead; ++j) if (i + j * kPick < n) v[j] = p[i + j * kPick];
    KX_UNROLL for (int j = 0; j < kAhead; ++j) if (i + j * kPick < n) to[i + j * kPick] = v[j];
  }
  bar_sync(1, kPick);
}

// The tables of route_plan.cuh for block b, by all picking warps; threads 0-127 bring their token's experts. The loops over
// e are unrolled so that it stays in registers: shared memory leaves too little L1 for a stack.
template <int K> DS_D void route_tables(const RoutePlan& p, int b, const int (&e)[K], TopSmem* s, int copy_bytes, RouterSmem* r) {
  const int id = tid(), warp = id / 32, lane = id % 32, blocks = div_up(p.T, kRouteBlock);
  const int64_t t = int64_t(b) * kRouteBlock + id;
  const bool live = id < kRouteBlock && t < p.T;
  for (int i = id; i < 4 * p.E; i += kPick) s->mask[i / p.E][i % p.E] = 0u;
  bar_sync(1, kPick);
  if (live)
    KX_UNROLL for (int j = 0; j < K; ++j) if (j < p.k) atomic_or(&s->mask[warp][e[j]], 1u << lane);
  bar_sync(1, kPick);
  if (live)
    KX_UNROLL for (int j = 0; j < K; ++j) {
      if (j >= p.k) break;
      int n = __popc(s->mask[warp][e[j]] & ((1u << lane) - 1u));
      KX_UNROLL for (int w = 0; w < 3; ++w) if (w < warp) n += __popc(s->mask[w][e[j]]);
      p.rank[t * p.k + j] = n;
    }
  for (int i = id; i < p.E; i += kPick) {
    const int c = __popc(s->mask[0][i]) + __popc(s->mask[1][i]) + __popc(s->mask[2][i]) + __popc(s->mask[3][i]);
    s->count[i] = c;
    if (blocks > 1) p.block_off[int64_t(b) * p.E + i] = c;
  }
  if (blocks > 1) {
    fence_mem();
    bar_sync(1, kPick);
    if (id == 0) r->last = atomic_inc(p.done) == blocks - 1;
    bar_sync(1, kPick);
    if (!r->last) return;
    fence_mem();
  }
  // The last block turns counts into offsets, as many blocks at a time as fit.
  int32_t* c = reinterpret_cast<int32_t*>(s->copy);
  const int fit = copy_bytes / (p.E * 4), rounds = div_up(blocks, fit);
  int run[kRouteMaxE / kPick];
  if (blocks > 1) {
    KX_UNROLL for (int i = 0; i < kRouteMaxE / kPick; ++i) run[i] = 0;
    for (int q = 0; q < rounds; ++q) {
      const int n = blocks - q * fit < fit ? blocks - q * fit : fit;
      copy_in(s->copy, p.block_off + int64_t(q) * fit * p.E, n * p.E / 4);
      KX_UNROLL for (int i = 0; i < kRouteMaxE / kPick; ++i)
        for (int x = id + i * kPick, k = 0; x < p.E && k < n; k += 8) {
          int v[8];
          KX_UNROLL for (int h = 0; h < 8; ++h) v[h] = k + h < n ? c[(k + h) * p.E + x] : 0;
          KX_UNROLL for (int h = 0; h < 8; ++h) run[i] += v[h];
        }
      bar_sync(1, kPick);
    }
    KX_UNROLL for (int i = 0; i < kRouteMaxE / kPick; ++i) if (id + i * kPick < p.E) s->count[id + i * kPick] = run[i];
  }
  bar_sync(1, kPick);
  // Exclusive prefix sum over the experts, neighbours side by side in a thread.
  constexpr int kPer = kRouteMaxE / kPick;
  int own[kPer], mine = 0;
  KX_UNROLL for (int i = 0; i < kPer; ++i) { own[i] = id * kPer + i < p.E ? s->count[id * kPer + i] : 0; mine += own[i]; }
  int incl = mine;
  KX_UNROLL for (int d = 1; d < 32; d *= 2) {
    const int o = __shfl_up_sync(0xffffffffu, incl, d);
    if (lane >= d) incl += o;
  }
  if (lane == 31) s->tot[warp] = incl;
  bar_sync(1, kPick);
  int at = incl - mine, all = 0;
  KX_UNROLL for (int w = 0; w < kPickWarps; ++w) { if (w < warp) at += s->tot[w]; all += s->tot[w]; }
  KX_UNROLL for (int i = 0; i < kPer; ++i) {
    const int x = id * kPer + i;
    if (x < p.E) { p.expert_off[x] = at; s->count[x] = at; if (blocks == 1) p.block_off[x] = at; }
    at += own[i];
  }
  if (id == 0) p.expert_off[p.E] = all;
  if (blocks == 1) return;
  bar_sync(1, kPick);
  KX_UNROLL for (int i = 0; i < kRouteMaxE / kPick; ++i) run[i] = id + i * kPick < p.E ? s->count[id + i * kPick] : 0;
  for (int q = 0; q < rounds; ++q) {
    const int n = blocks - q * fit < fit ? blocks - q * fit : fit;
    if (rounds > 1) copy_in(s->copy, p.block_off + int64_t(q) * fit * p.E, n * p.E / 4);
    KX_UNROLL for (int i = 0; i < kRouteMaxE / kPick; ++i)
      for (int x = id + i * kPick, k = 0; x < p.E && k < n; k += 8) {
        int v[8];
        KX_UNROLL for (int h = 0; h < 8; ++h) v[h] = k + h < n ? c[(k + h) * p.E + x] : 0;
        KX_UNROLL for (int h = 0; h < 8; ++h) {
          if (k + h < n) p.block_off[int64_t(q * fit + k + h) * p.E + x] = run[i];
          run[i] += v[h];
        }
      }
    bar_sync(1, kPick);
  }
  if (id == 0) *p.done = 0;
}

// K: how many candidates are kept, at least plan.k.
template <int K> __global__ void __launch_bounds__(kRouterThreads, 1) router_kernel(const __grid_constant__ RouterArgs a) {
  uint8_t* sm = smem_base();
  RouterSmem* s = reinterpret_cast<RouterSmem*>(sm + kStageSpace);
  const int id = tid(), warp = id / 32, seg = a.S > 1 ? cta_rank() : 0, unit = cta_id() / a.S, b = unit / a.G, g = unit % a.G, E = a.plan.E, k = a.plan.k;
  const int laps = div_up(a.steps, a.chunks), pieces = a.N / a.piece, x_bytes = a.rows * 128, w_bytes = a.piece * 128;
  const int cols = a.N <= 32 ? 32 : (a.N <= 64 ? 64 : (a.N <= 128 ? 128 : (a.N <= 256 ? 256 : 512)));
  if (id == 0) {
    for (int i = 0; i < a.stages; ++i) { bar_init(&s->full[i], 1); bar_init(&s->empty[i], 1); }
    bar_init(&s->tfull, 1);
    bar_init_done();
  }
  if (warp == kPickWarps) tmem_alloc(&s->tmem, uint32_t(cols));
  __syncwarp();
  tc::fence_before();
  pdl_trigger();
  sync_cta();
  tc::fence_after();
  const uint32_t tb = s->tmem;

  if (warp == kPickWarps) {  // TMA producer
    if (id % 32 == 0) {
      auto gate = [&](int i) {  // the gate does not depend on earlier kernels, x does
        const int st = i % a.stages;
        bar_expect(&s->full[st], a.chunks * (x_bytes + a.N * 128));
        for (int q = 0; q < pieces; ++q)
          tma_chunks(sm + st * a.stage_bytes + a.chunks * (x_bytes + q * w_bytes), &a.gate_map, &s->full[st], g * a.N + q * a.piece,
                     seg * a.steps + i * a.chunks, a.piece, a.chunks);
      };
      for (int i = 0; i < a.stages && i < laps; ++i) gate(i);
      pdl_wait();
      for (int i = 0; i < laps; ++i) {
        const int st = i % a.stages;
        if (i >= a.stages) {
          bar_wait(&s->empty[st], uint32_t(i / a.stages - 1));
          gate(i);
        }
        tma_chunks(sm + st * a.stage_bytes, &a.x_map, &s->full[st], b * kRouteBlock, seg * a.steps + i * a.chunks, a.rows, a.chunks);
      }
    }
    if (a.S > 1) sync_cluster();
  } else if (warp == kPickWarps + 1) {  // MMA issuer
    if (id % 32 == 0) {
      const uint32_t idesc = tc::idesc_bf16(128, a.piece, false);
      for (int i = 0; i < laps; ++i) {
        const int st = i % a.stages, n = a.steps - i * a.chunks < a.chunks ? a.steps - i * a.chunks : a.chunks;
        const uint32_t p = smem_u32(sm + st * a.stage_bytes);
        bar_wait(&s->full[st], uint32_t(i / a.stages));
        for (int q = 0; q < pieces; ++q)
          for (int c = 0; c < 4 * n; ++c)  // lanes past the last row read what lies behind it; nobody reads those lanes
            mma_bf16(tb + uint32_t(q * a.piece), tc::smem_desc(p + uint32_t(c / 4 * x_bytes + c % 4 * 32), 0, 1024, tc::kSw128),
                     tc::smem_desc(p + uint32_t(a.chunks * (x_bytes + q * w_bytes) + c / 4 * w_bytes + c % 4 * 32), 0, 1024, tc::kSw128),
                     idesc, (i | c) != 0);
        commit(&s->empty[st]);
      }
      commit(&s->tfull);
      bar_wait(&s->tfull, 0);
    }
    bar_sync(2, kPick + 32);  // the picking warps sleep here instead of polling shared memory while the engines need it
    if (a.S > 1) sync_cluster();
  } else {  // tensor-memory lane = token; warps 0-3 and 4-7 take alternate groups of 16 experts (N is a multiple of 16)
    for (int i = id; i < E; i += kPick) s->bias[i] = a.bias[i];
    const int row = id % kRouteBlock, parts = a.S * a.G;
    const int64_t t = int64_t(b) * kRouteBlock + row;
    const bool warp_live = t - row % 32 < a.plan.T;
    const bool live = t < a.plan.T, mine = live && (a.S == 1 || (row >= a.rows * seg / a.S && row < a.rows * (seg + 1) / a.S));  // a cluster shares its tokens out
    float* logits = reinterpret_cast<float*>(sm);
    TopSmem* ps = reinterpret_cast<TopSmem*>(sm + logits_bytes(a.S, a.rows, a.N));
    bar_sync(2, kPick + 32);
    tc::fence_after();
    auto tmem16 = [&](int c, float* v) { tmem_ld16((uint32_t(warp % 4 * 32) << 16) + tb + uint32_t(c), v); };
    Best<K> best;
    best.init();
    auto add_list = [&](const Cand* c, int stride) {
      float ck[K];
      int ce[K];
      KX_UNROLL for (int j = 0; j < K; ++j) { ck[j] = c[j * stride].key; ce[j] = c[j * stride].e; }
      best.merge(ck, ce);
    };
    auto halves = [&] {  // warps 4-7 hand their list over
      if (id >= kRouteBlock) KX_UNROLL for (int j = 0; j < K; ++j) ps->half[j][row] = Cand{best.key[j], best.e[j]};
      bar_sync(1, kPick);
      if (id < kRouteBlock) add_list(&ps->half[0][row], kRouteBlock);
      bar_sync(1, kPick);
    };
    if (a.S > 1) {
      // A warp takes a token, a lane one of 32 experts, so that every trip to a peer carries a full line.
      const int stride = logit_stride(a.N), chunks = div_up(a.N, 32);
      const int r0 = a.rows * seg / a.S, r1 = a.rows * (seg + 1) / a.S;
      if (warp_live)
        for (int c = warp / 4 * 16; c < a.N; c += 32) {
          float v[16];
          tmem16(c, v);
          KX_UNROLL for (int i = 0; i < 4; ++i)
            if (live) *reinterpret_cast<float4*>(logits + row * stride + c + i * 4) = make_float4(v[i * 4], v[i * 4 + 1], v[i * 4 + 2], v[i * 4 + 3]);
        }
      tc::fence_before();
      sync_cluster();  // all segments' logits are in place
      const int lane = id % 32;
      float sum[kMaxRows][kMaxChunks];
      {
        float p[kMaxRows][kMaxChunks][8];
        KX_UNROLL for (int i = 0; i < kMaxRows; ++i)
          KX_UNROLL for (int c = 0; c < kMaxChunks; ++c)
            KX_UNROLL for (int r = 0; r < 8; ++r) {
              const int y = r0 + warp + i * kPickWarps, e = c * 32 + lane;
              p[i][c][r] = r < a.S && y < r1 && e < a.N && int64_t(b) * kRouteBlock + y < a.plan.T ? *peer(logits + y * stride + e, r) : 0.0f;
            }
        KX_UNROLL for (int i = 0; i < kMaxRows; ++i)
          KX_UNROLL for (int c = 0; c < kMaxChunks; ++c) {
            sum[i][c] = 0.0f;
            KX_UNROLL for (int r = 0; r < 8; ++r) sum[i][c] += p[i][c][r];  // always in segment order
          }
      }
      for (int i = 0; i < kMaxRows; ++i)
        for (int c = 0; c < chunks; ++c) {
          const int y = r0 + warp + i * kPickWarps, e = c * 32 + lane;
          if (y >= r1) break;
          const float key = e < a.N ? sqrt_softplus(pick4x4(sum, i, c)) + s->bias[g * a.N + e] : -INFINITY;
          int rank = 0;  // how many of the 32 are better
          KX_UNROLL for (int d = 1; d < 32; ++d) {
            const float other = __shfl_xor_sync(0xffffffffu, key, d);
            rank += (other > key) | ((other == key) & ((lane ^ d) < lane));
          }
          if (rank < K) ps->part[c][rank][y] = Cand{key, e < a.N ? g * a.N + e : 1 << 20};
        }
      bar_sync(1, kPick);
      if (id >= r0 && id < r1) for (int c = 0; c < chunks; ++c) add_list(&ps->part[c][0][id], kRouteBlock);
    } else {
      if (warp_live)
        for (int c = warp / 4 * 16; c < a.N; c += 32) {
          float v[16];
          uint32_t todo = 0;
          tmem16(c, v);
          KX_UNROLL for (int i = 0; i < 4; ++i) {
            const float4 y = *reinterpret_cast<const float4*>(s->bias + g * a.N + c + i * 4);
            v[i * 4] = sqrt_softplus(v[i * 4]) + y.x; v[i * 4 + 1] = sqrt_softplus(v[i * 4 + 1]) + y.y;
            v[i * 4 + 2] = sqrt_softplus(v[i * 4 + 2]) + y.z; v[i * 4 + 3] = sqrt_softplus(v[i * 4 + 3]) + y.w;
          }
          if (c < 32) {  // everything is new here: sort instead of inserting one by one
            best.take16(v, g * a.N + c);
            continue;
          }
          KX_UNROLL for (int i = 0; i < 16; ++i) todo |= v[i] > best.key[K - 1] ? 1u << i : 0u;
          if (!live) todo = 0;
          KX_UNROLL for (int i = 0; i < 16; ++i) ps->keys[i][id] = v[i];
          while (todo) {  // after the first few groups almost nothing is left, so lanes catch up with each other here
            const int i = lowest_bit(todo);
            best.add(ps->keys[i][id], g * a.N + c + i);
            todo &= todo - 1;
          }
        }
      tc::fence_before();
      halves();
    }
    bool finish = true;
    if (parts > 1) {
      Cand* lists = a.cand + int64_t(b) * a.G * K * a.rows;
      if (id < kRouteBlock && mine) KX_UNROLL for (int j = 0; j < K; ++j) lists[(g * K + j) * a.rows + row] = Cand{best.key[j], best.e[j]};
      fence_mem();
      bar_sync(1, kPick);
      if (id == 0) {
        s->last = atomic_inc(&a.parts[b]) == parts - 1;
        if (s->last) a.parts[b] = 0;
      }
      bar_sync(1, kPick);
      finish = s->last;
      if (finish) {
        fence_mem();
        copy_in(ps->copy, lists, a.rows * a.G * K / 2);
        best.init();
        const Cand* all = reinterpret_cast<const Cand*>(ps->copy) + row;
        if (live)
          for (int q = id / kRouteBlock; q < a.G; q += 2) add_list(all + q * K * a.rows, a.rows);
        halves();
      }
    }
    if (finish) {
      if (id < kRouteBlock && live) {
        float score[K], sum = 0.0f;
        KX_UNROLL for (int j = 0; j < K; ++j) if (j < k) { score[j] = best.key[j] - s->bias[best.e[j]]; sum += score[j]; }
        const float n = kRouteScale / (sum + 1e-20f);
        KX_UNROLL for (int j = 0; j < K; ++j) if (j < k) { a.ids[t * k + j] = best.e[j]; a.w[t * k + j] = score[j] * n; }
      }
      route_tables<K>(a.plan, b, best.e, ps, int(kStageSpace) - kCopyAt - logits_bytes(a.S, a.rows, a.N), s);
    }
  }
  if (a.S > 1) sync_cluster(); else sync_cta();  // peers may still be reading the logits
  if (warp == kPickWarps) { tc::fence_after(); tmem_dealloc(tb, uint32_t(cols)); }
}

// How to cut one launch, in SM cycles from the costs at the top of the file.
struct Cut { int S, G; };
// Partial logits, the picking tables and the counts of 32 blocks must fit where the stages were, a warp must not get more
// tokens and experts than it holds in registers.
inline bool cluster_fits(int S, int rows, int N) {
  return S == 1 || (N <= kMaxChunks * 32 && rows <= S * kPickWarps * kMaxRows && size_t(logits_bytes(S, rows, N) + kCopyAt + 32 * kRouteMaxE * 4) <= kStageSpace);
}
inline Cut plan_cut(int T, int H, int E, int blocks, int sms, bool scratch) {
  Cut best{1, 1};
  double least = 1e30;
  for (int S : {1, 4, 8})
    for (int G : {1, 2, 3, 4, 6, 8, 12}) {
      const int steps = H / 64 / S, N = E / G, rows = T < kRouteBlock ? T : kRouteBlock;
      if (H / 64 % S || (S > 1 && steps < 5) || !cluster_fits(S, (rows + 7) / 8 * 8, N) || E % (G * 16) || (S * G > 1 && !scratch)) continue;
      const int room = S == 1 ? sms : (S == 4 ? sms / 4 - 4 : sms / 8 - 3);  // clusters that fit side by side
      const double bytes = double(steps) * (rows + N) * 128, load = bytes / 110, trips = 1 + bytes / double(kStageSpace);
      const double mma = double(steps) * 4 * div_up(N, kMaxCols) * (N / div_up(N, kMaxCols) > 150 ? N / div_up(N, kMaxCols) * 0.5 : 75);
      const double pick = (S > 1 ? 4000 + rows / S / 8 * (N / 32 + 1) * 400.0 : N * 40.0) + (S * G > 1 ? 6000 : 0);
      const double cost = div_up(blocks * G, room) * ((load > mma ? load : mma) + trips * 3500 + pick);
      if (cost < least) { least = cost; best = Cut{S, G}; }
    }
  return best;
}

}  // namespace kx

namespace {
kx::Timer g_t;
int g_blocks = 148;

// rows x 64 BF16 x chunks boxes over a row-major [d1, H] matrix. The emulator copies chunk by chunk from the 2-D map.
kx::TensorMap chunk_map(const void* p, int H, int64_t d1, int rows, int chunks) {
#ifdef DS_CPU_EMU
  (void)chunks;
  return kx::make_map(p, H, d1, int64_t(H) * 2, 64, rows, kx::kMapBf16);
#else
  kx::TensorMap t{};
  const cuuint64_t dim[3] = {64, cuuint64_t(d1), cuuint64_t(H / 64)}, stride[2] = {cuuint64_t(H) * 2, 128};
  const cuuint32_t box[3] = {64, cuuint32_t(rows), cuuint32_t(chunks)}, one[3] = {1, 1, 1};
  const kx::EncodeFn f = kx::encode_fn();
  const CUresult r = f ? f(&t.m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(p), dim, stride, box, one, CU_TENSOR_MAP_INTERLEAVE_NONE,
                           CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) : CUDA_ERROR_NOT_FOUND;
  if (r != CUDA_SUCCESS) std::fprintf(stderr, "[fused_router] cuTensorMapEncodeTiled failed (%d)\n", int(r));
  return t;
#endif
}
int32_t* g_state = nullptr;  // counters that every launch leaves at zero: parts[blocks], then done

int32_t init(uint64_t, int32_t device, uint32_t) {
  cudaSetDevice(device);
  g_t.init();
#ifndef DS_CPU_EMU
  if (cudaDeviceGetAttribute(&g_blocks, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return DS_ERR_CUDA;
#endif
  const size_t n = (kx::kRouteMaxBlocks + 1) * sizeof(int32_t);
  void* p = nullptr;
  if (cudaMalloc(&p, n) != cudaSuccess) return DS_ERR_CUDA;
  g_state = static_cast<int32_t*>(p);
  cudaMemsetAsync(g_state, 0, n, nullptr);
  cudaStreamSynchronize(nullptr);
  return ds::cuda_status("fused_router init");
}

int32_t run(const DsBatchPlan* p, const DsLayerSpec* l, const DsWeightHandle* w, int32_t nw, void* scratch, size_t bytes, DsKernelMetrics* m) {
  if (!ds::plan_ok(p) || !l) return DS_ERR_BAD_PLAN;
  const cudaStream_t st = kx::stream_of(p);
  kx::RouterArgs a{};
  const int T = int(p->num_tokens), H = int(l->hidden_size), E = int(l->experts), k = int(l->topk);
  const uint16_t* x = ds::find_ptr<uint16_t>(w, nw, KX_IO_ROUTE_X);
  const uint16_t* gate = ds::find_ptr<uint16_t>(w, nw, DS_TENSOR_MOE_GATE);
  a.bias = ds::find_ptr<float>(w, nw, DS_TENSOR_MOE_GATE_BIAS);
  a.plan = kx::RoutePlan{ds::find_ptr<int32_t>(w, nw, KX_IO_ROUTE_RANK), ds::find_ptr<int32_t>(w, nw, KX_IO_ROUTE_BLOCK_OFF),
                         ds::find_ptr<int32_t>(w, nw, KX_IO_ROUTE_EXPERT_OFF), g_state + kx::kRouteMaxBlocks, T, k, E};
  a.ids = ds::as_ptr<int32_t>(p->moe_expert_ids_ptr);
  a.w = ds::as_ptr<float>(p->moe_expert_weights_ptr);
  if (!x || !gate || !a.bias || !a.plan.rank || !a.plan.block_off || !a.plan.expert_off) return DS_ERR_MISSING_WEIGHT;
  const int blocks = kx::div_up(T, kx::kRouteBlock), K = k <= 6 ? 6 : kx::kRouteMaxK;
  if (!a.ids || !a.w || T <= 0 || H % 64 || E % 16 || E > 384 || k < 1 || k > kx::kRouteMaxK || E < k || blocks > kx::kRouteMaxBlocks)
    return DS_ERR_BAD_PLAN;
  ds::Scratch sc{static_cast<uint8_t*>(scratch), bytes};
  auto fits = [&](int parts, int g) { return parts == 1 || (scratch && size_t(blocks) * kx::kRouteBlock * size_t(g * K) * sizeof(kx::Cand) + 256 <= bytes); };
  kx::Cut cut = kx::plan_cut(T, H, E, blocks, g_blocks, fits(2, 12));
  cut.G = kx::env_int("DS_ROUTER_SPLIT", cut.G);
  cut.S = kx::env_int("DS_ROUTER_SEGMENTS", cut.S);
  if (cut.G < 1 || E % (cut.G * 16) || cut.S < 1 || cut.S > 8 || (cut.S & (cut.S - 1)) || H / 64 % cut.S) return DS_ERR_BAD_PLAN;
  if (!fits(cut.S * cut.G, cut.G)) { std::fprintf(stderr, "[fused_router] scratch: %zu bytes are too few for %d groups\n", bytes, cut.G); return DS_ERR_SCRATCH_TOO_SMALL; }
  a.S = cut.S; a.G = cut.G; a.N = E / a.G;
  a.piece = a.N <= kx::kMaxCols ? a.N : a.N / 2;
  a.parts = g_state;
  a.steps = H / 64 / a.S;
  a.rows = T < kx::kRouteBlock ? (T + 7) / 8 * 8 : kx::kRouteBlock;
  if (!kx::cluster_fits(a.S, a.rows, a.N)) return DS_ERR_BAD_PLAN;
  const int chunk = (a.rows + a.N) * 128, space = int(kx::kStageSpace) - (kx::kRouteBlock - a.rows) * 128;  // the MMA reads 128 rows
  for (a.chunks = 8; a.chunks > 1 && (a.chunks > a.steps || space / (a.chunks * chunk) < 2); a.chunks /= 2) {}
  a.stage_bytes = a.chunks * chunk;
  a.stages = space / a.stage_bytes < kx::kRouterMaxStages ? space / a.stage_bytes : kx::kRouterMaxStages;
  a.x_map = chunk_map(x, H, T, a.rows, a.chunks);
  a.gate_map = chunk_map(gate, H, E, a.piece, a.chunks);
  if (a.S * a.G > 1) a.cand = sc.take<kx::Cand>(size_t(blocks) * kx::kRouteBlock * size_t(a.G * K));
  if (m) g_t.start(st);
  int rc = 0;
  constexpr size_t smem = kx::kStageSpace + sizeof(kx::RouterSmem);
  if (K == 6) KX_LAUNCH(rc, st, blocks * a.G * a.S, kx::kRouterThreads, a.S, smem, true, (a), kx::router_kernel<6>);
  else KX_LAUNCH(rc, st, blocks * a.G * a.S, kx::kRouterThreads, a.S, smem, true, (a), kx::router_kernel<kx::kRouteMaxK>);
  if (rc == 0) {
    if (int32_t* list = ds::find_ptr<int32_t>(w, nw, KX_IO_ROUTE_LIST)) {
      kx::ListArgs la{a.plan, a.ids, list};
      KX_LAUNCH(rc, st, kx::div_up(T * k, 256), 256, 1, 0, true, (la), kx::route_list_kernel);
    }
  }
  if (rc != 0) { std::fprintf(stderr, "[fused_router] launch failed: %d\n", rc); return DS_ERR_CUDA; }
  if (m) {
    const uint64_t uT = uint64_t(T), hbm = uT * uint64_t(H) * 2 + uint64_t(E) * uint64_t(H) * 2 + uT * uint64_t(k) * 12;
    const uint64_t flops = 2 * uT * uint64_t(E) * uint64_t(H);
    kx::fill_metrics(m, g_t.stop_us(st), hbm, flops, double(flops) / kx::kBf16);
  }
  return ds::cuda_status("fused_router run");
}
void teardown() {
  g_t.destroy();
  if (g_state) cudaFree(g_state);
  g_state = nullptr;
}

const DsKernelPluginVTable kVTable = {DS_KERNEL_PLUGIN_MAGIC, DS_KERNEL_ABI_VERSION, KX_KERNEL_ROUTER_PERMUTE,
                                      sizeof(DsKernelPluginVTable), "fused_router_permute", DS_TARGET, ds_build_id, init, run, teardown};
}  // namespace

extern "C" DS_PLUGIN_EXPORT const DsKernelPluginVTable* ds_kernel_plugin_get_vtable(void) { return &kVTable; }
