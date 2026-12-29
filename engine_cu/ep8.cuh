// EP8 uses a packed row space sorted by source rank. Each sender owns its
// interval in every inbox. No remote counters, host route counts or padding.
// The interval boundaries live on the device so a captured graph can be
// reused when requests of the same shape move between owners.
#pragma once
#include "engine.h"

namespace ds {
struct EpPeers { EpBuffers rank[8]; };

// One CTA per (source token, distinct destination). Duplicated destinations
// among a token's top-k routes are coalesced before any peer stores.
template<int Local, int K>
static __global__ void ep_dispatch(EpPeers peers, int rank, const int* ids, const float* weights,
                                   const uint8_t* x, const uint8_t* scales) {
  const int row = blockIdx.x, k = blockIdx.y, lane = threadIdx.x;
  const int local_rows = peers.rank[rank].start[rank + 1] - peers.rank[rank].start[rank];
  if (row >= local_rows) return;
  ids += row * TOPK;
  const int dst = ids[k] & 7;
  for (int j = 0; j < k; ++j)
    if ((ids[j] & 7) == dst) return;

  const auto& out = peers.rank[dst];
  const size_t slot = peers.rank[rank].start[rank] + row;
  if (lane < TOPK) {
    // Group zero is a sink: it gets no GEMM tiles. The route planner
    // counts at most one occurrence of that group per token.
    const int id = ids[lane];
    const int g = (id & 7) == dst ? (id >> 3) : -1;
    out.ids[slot * TOPK + lane] = lane < K && unsigned(g) < Local ? g + 1 : 0;
    out.weights[slot * TOPK + lane] = weights[row * TOPK + lane];
  }
  constexpr int words = DIM / sizeof(uint4);
  for (int j = lane; j < words; j += blockDim.x)
    reinterpret_cast<uint4*>(out.x)[slot * words + j] = reinterpret_cast<const uint4*>(x)[row * words + j];
  if (lane < words / 32)
    reinterpret_cast<uint4*>(out.scales)[slot * (words / 32) + lane] =
        reinterpret_cast<const uint4*>(scales)[row * (words / 32) + lane];
}

// Return one BF16 partial per receiving rank in contiguous [rank][row][DIM] layout.
// Local experts on this rank are summed in FP32 in expert order before packing to BF16.
static __global__ void ep_return(EpPeers peers, int rank, const int* slots, const float* ex) {
  // Long prompt batches are packed by owner. Phase-shift the grids so
  // all eight senders do not saturate the same destination in lockstep.
  int t = blockIdx.x + (gridDim.x / 8) * rank;
  if (t >= int(gridDim.x)) t -= gridDim.x;
  slots += t * TOPK;
  if (slots[TOPK - 1] < 0) return;
  const int* start = peers.rank[rank].start;
  int owner = 0;
#pragma unroll
  for (int i = 1; i < 8; ++i) owner += t >= start[i];
  const int row = t - start[owner];
  constexpr int words8 = DIM / 8;
  const auto& dst_ep = peers.rank[owner];
  auto* dst = reinterpret_cast<uint4*>(dst_ep.partial) +
              (size_t(rank) * dst_ep.partial_stride + row) * words8;
  for (int d = threadIdx.x; d < words8; d += blockDim.x) {
    float4 v0{}, v1{};
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
      const int slot = slots[j];
      if (slot < 0) continue;
      const auto* base = reinterpret_cast<const float4*>(ex) + size_t(slot) * (words8 * 2) + d * 2;
      const float4 u0 = base[0], u1 = base[1];
      v0.x += u0.x; v0.y += u0.y; v0.z += u0.z; v0.w += u0.w;
      v1.x += u1.x; v1.y += u1.y; v1.z += u1.z; v1.w += u1.w;
    }
    dst[d] = {pack_b(v0.x, v0.y), pack_b(v0.z, v0.w), pack_b(v1.x, v1.y), pack_b(v1.z, v1.w)};
  }
}

// Read only the partials selected by this token's own gate. No need to
// clear the return buffer or send a zero for an unselected expert.
template<int Local, int K>
static __global__ void ep_finish(const int* ids, const bf16* partial, int partial_stride,
                                 const float* shared, bf16* y) {
  const int t = blockIdx.x;
  unsigned mask = 0;
#pragma unroll
  for (int k = 0; k < K; ++k) mask |= 1u << (ids[t * TOPK + k] & 7);
  constexpr int words8 = DIM / 8;
  for (int d = threadIdx.x; d < words8; d += blockDim.x) {
    const auto* sb = reinterpret_cast<const float4*>(shared) + size_t(t) * (words8 * 2) + d * 2;
    float4 v0 = sb[0], v1 = sb[1];
    for (unsigned left = mask; left; left &= left - 1) {
      const int r = __ffs(left) - 1;
      const uint4 u = reinterpret_cast<const uint4*>(partial)[(size_t(r) * partial_stride + t) * words8 + d];
      v0.x += lo_f(u.x); v0.y += hi_f(u.x); v0.z += lo_f(u.y); v0.w += hi_f(u.y);
      v1.x += lo_f(u.z); v1.y += hi_f(u.z); v1.z += lo_f(u.w); v1.w += hi_f(u.w);
    }
    reinterpret_cast<uint4*>(y)[size_t(t) * words8 + d] = {
        pack_b(v0.x, v0.y), pack_b(v0.z, v0.w), pack_b(v1.x, v1.y), pack_b(v1.z, v1.w)};
  }
}
}  // namespace ds
