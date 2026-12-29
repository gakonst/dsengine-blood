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
  ids += row * TOPK;
  const int dst = ids[k] / Local;
  for (int j = 0; j < k; ++j)
    if (ids[j] / Local == dst) return;

  const auto& out = peers.rank[dst];
  const size_t slot = peers.rank[rank].start[rank] + row;
  if (lane < TOPK) {
    // Group zero is a sink: it gets no GEMM tiles. The route planner
    // counts at most one occurrence of that group per token.
    const int g = ids[lane] - dst * Local;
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

// Return one FP32 partial per receiving rank. Slots are ordered by expert,
// independent of the CTA scheduling order of the grouped GEMMs.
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
  constexpr int words = DIM / 4;
  auto* dst = reinterpret_cast<float4*>(peers.rank[owner].partial) + (size_t(row) * 8 + rank) * words;
  for (int d = threadIdx.x; d < words; d += blockDim.x) {
    float4 v{};
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
      const int slot = slots[j];
      if (slot < 0) continue;
      const float4 u = reinterpret_cast<const float4*>(ex)[size_t(slot) * words + d];
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    dst[d] = v;
  }
}

// Read only the partials selected by this token's own gate. No need to
// clear the large return buffer or send a zero for an unselected expert.
template<int Local, int K>
static __global__ void ep_finish(const int* ids, const float* partial, const float* shared, bf16* y) {
  const int t = blockIdx.x;
  unsigned mask = 0;
#pragma unroll
  for (int k = 0; k < K; ++k) mask |= 1u << (ids[t * TOPK + k] / Local);
  constexpr int words = DIM / 4;
  for (int d = threadIdx.x; d < words; d += blockDim.x) {
    float4 v = reinterpret_cast<const float4*>(shared)[size_t(t) * words + d];
    for (unsigned left = mask; left; left &= left - 1) {
      const int r = __ffs(left) - 1;
      const float4 u = reinterpret_cast<const float4*>(partial)[(size_t(t) * 8 + r) * words + d];
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    reinterpret_cast<uint2*>(y)[size_t(t) * words + d] = {pack_b(v.x, v.y), pack_b(v.z, v.w)};
  }
}
}  // namespace ds
