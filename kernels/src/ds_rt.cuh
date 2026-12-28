// ds_rt.cuh: what every plugin shares: the CUDA / CPU-emulator switch, launches, the ABI helpers.
#pragma once
#ifdef DS_CPU_EMU
#include "../emu/cuda_emu.h"
// DS_LAUNCH(grid, block, stream, (args...), kernel<...>)
#define DS_LAUNCH(grid, block, stream, args, ...) ((void)(stream), emu::launch(grid, block, [&] { __VA_ARGS__ args; }))
#else
#include <cuda_runtime.h>
#define DS_LAUNCH(grid, block, stream, args, ...) __VA_ARGS__<<<grid, block, 0, stream>>> args
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <type_traits>

#include "ds_kernel_plugin.h"
#include "ds_kernel_io.h"

#define DS_HD __host__ __device__ __forceinline__
#define DS_D __device__ __forceinline__

#ifndef DS_TARGET
#define DS_TARGET "sm_103a"
#endif
// A hash of the object file, linked in by the build so ccache still hits.
extern "C" __attribute__((visibility("hidden"))) const uint64_t ds_build_id;

namespace ds {

// ---- block-wide primitives (warp shuffles plus one shared table; at most 32 warps)

// Exclusive prefix sum of one value per thread, in thread order. *total is the block's sum.
DS_D int block_scan_excl(int v, int* tot, int* total) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nw = int(blockDim.x) / 32;
  int incl = v;
  for (int d = 1; d < 32; d *= 2) {
    int o = __shfl_up_sync(0xffffffffu, incl, d);
    if (lane >= d) incl += o;
  }
  if (lane == 31) tot[warp] = incl;
  __syncthreads();
  int base = 0, sum = 0;
  for (int w = 0; w < nw; ++w) {
    if (w < warp) base += tot[w];
    sum += tot[w];
  }
  __syncthreads();
  *total = sum;
  return base + incl - v;
}

// Largest i in [0, n) with a[i] <= x, for ascending a with a[0] <= x: the sequence or group owning x.
DS_HD int upper_owner(const int* a, int n, int x) {
  int lo = 0, hi = n;
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    if (a[mid] <= x) lo = mid; else hi = mid;
  }
  return lo;
}

// ---- host side

template <class T> inline T* as_ptr(uint64_t p) { return reinterpret_cast<T*>(static_cast<uintptr_t>(p)); }

inline const DsWeightHandle* find_weight(const DsWeightHandle* w, int32_t n, uint32_t kind) {
  for (int32_t i = 0; i < n; ++i)
    if (w[i].kind == kind) return &w[i];
  return nullptr;
}
template <class T> inline T* find_ptr(const DsWeightHandle* w, int32_t n, uint32_t kind) {
  const DsWeightHandle* h = find_weight(w, n, kind);
  return h ? as_ptr<T>(h->device_ptr) : nullptr;
}

inline bool plan_ok(const DsBatchPlan* p) {
  return p && p->magic == DS_BATCH_PLAN_MAGIC && p->abi_version == DS_ABI_VERSION;
}

// Which implementation run() uses: DS_IMPL=ref (portable CUDA C++, the default) or DS_IMPL=tcgen05 (tensor cores).
// tcgen05 stays opt-in until bench_layer.py passes it against the oracle on a real B300.
enum class Impl { Ref, Tcgen05 };
inline Impl impl_from_env() {
  const char* s = std::getenv("DS_IMPL");
  return s && !std::strcmp(s, "tcgen05") ? Impl::Tcgen05 : Impl::Ref;
}

struct Scratch {
  uint8_t* base;
  size_t size, used = 0;
  bool ok = true;
  template <class T> T* take(size_t count) {
    const size_t at = (used + 255) / 256 * 256;
    used = at + count * sizeof(T);
    if (used > size || !base) ok = false;
    return reinterpret_cast<T*>(base + at);
  }
};

inline int32_t cuda_status(const char* what) {
  const cudaError_t e = cudaGetLastError();
  if (e == cudaSuccess) return DS_OK;
  std::fprintf(stderr, "[%s] CUDA error: %s\n", what, cudaGetErrorString(e));
  return DS_ERR_CUDA;
}

// Peaks used for the roofline (one B300).
constexpr double kHbmBytesPerSec = 8.0e12, kFp8Flops = 4.5e15, kFp4Flops = 13.5e15, kBf16Flops = 2.25e15;

}  // namespace ds
