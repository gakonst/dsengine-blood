// route_plan.cuh: the token -> expert permutation, built on the device without sorting and without a host sync.
//
// Row of pair (t, j) in the array of routed rows ordered by (expert, token):
//   row(t, j) = block_off[t / 128][e] + rank[t][j],   e = ids[t][j]
// rank counts the earlier tokens of the same 128-token block that chose e: a population count over one 32-bit lane
// mask per warp, so it does not depend on the order in which atomics land. block_off comes from one scan over the
// block counts, done by whichever block finishes last.
#pragma once
#include "kx.cuh"

namespace kx {

constexpr int kRouteMaxE = 512, kRouteMaxK = 8, kRouteBlock = 128, kRouteMaxBlocks = 8192;

struct RoutePlan {
  int32_t* rank;       // [T, k]
  int32_t* block_off;  // [ceil(T / 128), E]
  int32_t* expert_off; // [E + 1]
  int32_t* done;       // [1], zero before the launch and again after it
  int T, k, E;
};

// Shared memory of one planning block: lane masks, scan table, a flag.
struct RouteSmem {
  uint32_t mask[4][kRouteMaxE];
  int tot[4];
  int last;
};

DS_HD int route_row(const RoutePlan& p, int64_t t, int j, int e) {
  return p.block_off[(t / kRouteBlock) * p.E + e] + p.rank[t * p.k + j];
}

// Runs in 128 threads, thread = token of block b. e[j] are the experts of this thread's token.
DS_D void route_rank_and_count(const RoutePlan& p, int b, const int* e, RouteSmem* s) {
  const int id = tid(), warp = id / 32, lane = id % 32, blocks = div_up(p.T, kRouteBlock);
  const int64_t t = int64_t(b) * kRouteBlock + id;
  const bool live = t < p.T;
  for (int i = id; i < 4 * p.E; i += kRouteBlock) s->mask[i / p.E][i % p.E] = 0u;
  bar_sync(1, kRouteBlock);
  if (live)
    for (int j = 0; j < p.k; ++j) atomic_or(&s->mask[warp][e[j]], 1u << lane);
  bar_sync(1, kRouteBlock);
  if (live)
    for (int j = 0; j < p.k; ++j) {
      int r = __popc(s->mask[warp][e[j]] & ((1u << lane) - 1u));
      for (int w = 0; w < warp; ++w) r += __popc(s->mask[w][e[j]]);
      p.rank[t * p.k + j] = r;
    }
  for (int i = id; i < p.E; i += kRouteBlock) {
    int c = 0;
    for (int w = 0; w < 4; ++w) c += __popc(s->mask[w][i]);
    p.block_off[int64_t(b) * p.E + i] = c;
  }
  fence_mem();
  bar_sync(1, kRouteBlock);
  if (id == 0) s->last = atomic_inc(p.done) == blocks - 1;
  bar_sync(1, kRouteBlock);
  if (!s->last) return;
  // The last block turns counts into offsets: 4 consecutive experts per thread.
  fence_mem();
  int sum[kRouteMaxE / kRouteBlock], mine = 0;
  for (int i = 0; i < kRouteMaxE / kRouteBlock; ++i) {
    const int x = id * (kRouteMaxE / kRouteBlock) + i;
    sum[i] = 0;
    if (x < p.E)
      for (int k = 0; k < blocks; ++k) sum[i] += p.block_off[int64_t(k) * p.E + x];
    mine += sum[i];
  }
  int incl = mine;
  for (int d = 1; d < 32; d *= 2) {
    const int o = __shfl_up_sync(0xffffffffu, incl, d);
    if (lane >= d) incl += o;
  }
  if (lane == 31) s->tot[warp] = incl;
  bar_sync(1, kRouteBlock);
  int at = incl - mine, all = 0;
  for (int w = 0; w < 4; ++w) { if (w < warp) at += s->tot[w]; all += s->tot[w]; }
  for (int i = 0; i < kRouteMaxE / kRouteBlock; ++i) {
    const int x = id * (kRouteMaxE / kRouteBlock) + i;
    if (x >= p.E) break;
    p.expert_off[x] = at;
    int run = at;
    for (int k = 0; k < blocks; ++k) {
      int32_t* c = &p.block_off[int64_t(k) * p.E + x];
      const int n = *c;
      *c = run;
      run += n;
    }
    at += sum[i];
  }
  if (id == 0) { p.expert_off[p.E] = all; *p.done = 0; }
}

#ifdef KX_PLAN_FROM_IDS
// The same plan from ids that somebody else computed.
struct PlanArgs { RoutePlan p; const int32_t* ids; };
__global__ void __launch_bounds__(kRouteBlock) route_plan_kernel(const __grid_constant__ PlanArgs a) {
  RouteSmem* s = reinterpret_cast<RouteSmem*>(smem_base());
  const int64_t t = int64_t(cta_id()) * kRouteBlock + tid();
  int e[kRouteMaxK];
  pdl_trigger();
  pdl_wait();
  for (int j = 0; j < a.p.k; ++j) e[j] = t < a.p.T ? a.ids[t * a.p.k + j] : 0;
  route_rank_and_count(a.p, cta_id(), e, s);
}

#elif defined(KX_ROUTE_LIST)
// Optional explicit list: row -> t * 8 + j.
struct ListArgs { RoutePlan p; const int32_t* ids; int32_t* list; };
__global__ void route_list_kernel(const __grid_constant__ ListArgs a) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(cta_id()) * nthreads() + tid();
  if (i >= int64_t(a.p.T) * a.p.k) return;
  const int64_t t = i / a.p.k;
  const int j = int(i % a.p.k);
  a.list[route_row(a.p, t, j, a.ids[i])] = int32_t(t * 8 + j);
}
#endif

}  // namespace kx
