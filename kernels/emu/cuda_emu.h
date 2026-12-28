// cuda_emu.h: runs the real .cu kernel source on a CPU.
//
// Every CUDA thread of a block is a fiber, so __syncthreads, shuffles, ballots and shared memory behave as they do on
// a GPU, and tcgen05 instructions run against an emulated tensor memory (sm100_tc.cuh). It checks indexing, layouts,
// number formats and barrier placement. It says nothing about speed, and it encodes OUR reading of the tcgen05
// layouts, so a pass here is not a pass on SM103.
#pragma once
#ifndef DS_CPU_EMU
#error "cuda_emu.h is for -DDS_CPU_EMU builds only"
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>
#include <vector>
#if !defined(__x86_64__)
#include <ucontext.h>
#endif

#define __global__ static
#define __device__
#define __host__
#define __forceinline__ inline __attribute__((always_inline))
#define __shared__ static thread_local
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)
#define __grid_constant__

struct uint3 { unsigned x, y, z; };
struct uint2 { unsigned x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
struct dim3 {
  unsigned x, y, z;
  constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }

namespace emu {

constexpr size_t kStack = 128 * 1024;

struct Group { int count = 0; unsigned gen = 0; };
struct Warp { uint64_t v[32]; Group g; };
struct Fiber {
#if defined(__x86_64__)
  void* sp = nullptr;
#else
  ucontext_t ctx;
#endif
  bool done = false;
};

struct State {
  uint3 tid{0, 0, 0}, bid{0, 0, 0};
  dim3 bdim, gdim;
  int cur = 0, n = 0;
  uint64_t progress = 0;
  Group block;
  int or_acc = 0, or_out = 0;
  std::vector<Warp> warps;
  std::vector<Fiber> fibers;
  std::unique_ptr<char[]> stacks;
  size_t stacks_n = 0;
  const std::function<void()>* body = nullptr;
#if defined(__x86_64__)
  void* sched_sp = nullptr;
#else
  ucontext_t sched;
#endif
};
inline State& st() { static thread_local State s; return s; }

#if defined(__x86_64__)
extern "C" void ds_emu_switch(void** save, void* load);
__asm__(
    ".text\n.weak ds_emu_switch\n.hidden ds_emu_switch\n.type ds_emu_switch,@function\nds_emu_switch:\n"
    "push %rbp\npush %rbx\npush %r12\npush %r13\npush %r14\npush %r15\n"
    "mov %rsp,(%rdi)\nmov %rsi,%rsp\n"
    "pop %r15\npop %r14\npop %r13\npop %r12\npop %rbx\npop %rbp\nret\n");
#endif

inline void to_sched() {
  State& s = st();
#if defined(__x86_64__)
  ds_emu_switch(&s.fibers[s.cur].sp, s.sched_sp);
#else
  swapcontext(&s.fibers[s.cur].ctx, &s.sched);
#endif
}
inline void set_tid(State& s, int t) {
  s.cur = t;
  s.tid = {unsigned(t) % s.bdim.x, unsigned(t) / s.bdim.x % s.bdim.y, unsigned(t) / s.bdim.x / s.bdim.y};
}
inline void yield() {
  State& s = st();
  int me = s.cur;
  to_sched();
  set_tid(st(), me);
}
inline void fiber_main() {
  State& s = st();
  (*s.body)();
  s.fibers[s.cur].done = true;
  ++s.progress;
  to_sched();
  std::abort();
}
inline void group_sync(Group& g, int n) {
  const unsigned my = g.gen;
  if (++g.count == n) {
    g.count = 0;
    ++g.gen;
    ++st().progress;
  } else {
    while (g.gen == my) yield();
  }
}
inline int warp_n() { State& s = st(); int w = s.cur / 32; return std::min(32, s.n - 32 * w); }
inline Warp& warp() { State& s = st(); return s.warps[s.cur / 32]; }
inline int lane() { return st().cur % 32; }

void tc_reset();  // sm100_tc.cuh: clears this block's emulated tensor memory and pending MMAs

inline void run_block(const std::function<void()>& body) {
  State& s = st();
  s.n = int(s.bdim.x * s.bdim.y * s.bdim.z);
  s.body = &body;
  s.block = Group{};
  s.warps.assign((s.n + 31) / 32, Warp{});
  s.fibers.assign(s.n, Fiber{});
  if (s.stacks_n < size_t(s.n)) { s.stacks.reset(new char[size_t(s.n) * kStack]); s.stacks_n = s.n; }
  for (int i = 0; i < s.n; ++i) {
    char* base = s.stacks.get() + size_t(i) * kStack;
#if defined(__x86_64__)
    uintptr_t top = (uintptr_t(base) + kStack) & ~uintptr_t(63);
    void** sp = reinterpret_cast<void**>(top) - 1;  // so that (rsp + 8) % 16 == 0 at entry, as after a call
    *--sp = reinterpret_cast<void*>(&fiber_main);
    for (int k = 0; k < 6; ++k) *--sp = nullptr;
    s.fibers[i].sp = sp;
#else
    getcontext(&s.fibers[i].ctx);
    s.fibers[i].ctx.uc_stack.ss_sp = base;
    s.fibers[i].ctx.uc_stack.ss_size = kStack;
    s.fibers[i].ctx.uc_link = &s.sched;
    makecontext(&s.fibers[i].ctx, reinterpret_cast<void (*)()>(&fiber_main), 0);
#endif
  }
  for (;;) {
    int live = 0;
    const uint64_t before = s.progress;
    for (int i = 0; i < s.n; ++i) {
      if (s.fibers[i].done) continue;
      ++live;
      set_tid(s, i);
#if defined(__x86_64__)
      ds_emu_switch(&s.sched_sp, s.fibers[i].sp);
#else
      swapcontext(&s.sched, &s.fibers[i].ctx);
#endif
    }
    if (!live) break;
    if (s.progress == before) {
      std::fprintf(stderr, "cuda_emu: deadlock in block (%u,%u,%u): %d threads wait on a barrier\n", s.bid.x, s.bid.y,
                   s.bid.z, live);
      std::abort();
    }
  }
}

inline void launch(dim3 grid, dim3 block, std::function<void()> body) {
  const uint64_t total = uint64_t(grid.x) * grid.y * grid.z;
  std::atomic<uint64_t> next{0};
  auto work = [&] {
    State& s = st();
    s.bdim = block;
    s.gdim = grid;
    for (uint64_t i; (i = next.fetch_add(1)) < total;) {
      s.bid = {unsigned(i % grid.x), unsigned(i / grid.x % grid.y), unsigned(i / grid.x / grid.y)};
      tc_reset();
      run_block(body);
    }
  };
  unsigned nt = std::max(1u, std::min<unsigned>(std::thread::hardware_concurrency(), unsigned(std::min<uint64_t>(total, 64))));
  std::vector<std::thread> ts;
  for (unsigned i = 0; i < nt; ++i) ts.emplace_back(work);
  for (auto& t : ts) t.join();
}

template <class T> inline T shfl_read(T v, int src) {
  static_assert(sizeof(T) <= 8, "shuffle type");
  Warp& w = warp();
  const int n = warp_n(), l = lane();
  uint64_t raw = 0;
  std::memcpy(&raw, &v, sizeof(T));
  w.v[l] = raw;
  group_sync(w.g, n);
  T out;
  raw = w.v[(src >= 0 && src < n) ? src : l];
  std::memcpy(&out, &raw, sizeof(T));
  group_sync(w.g, n);
  return out;
}
}  // namespace emu

#define threadIdx (emu::st().tid)
#define blockIdx (emu::st().bid)
#define blockDim (emu::st().bdim)
#define gridDim (emu::st().gdim)

inline void __syncthreads() { emu::group_sync(emu::st().block, emu::st().n); }
inline int __syncthreads_or(int p) {
  emu::State& s = emu::st();
  s.or_acc |= (p != 0);
  if (s.block.count == s.n - 1) { s.or_out = s.or_acc; s.or_acc = 0; }
  __syncthreads();
  const int r = s.or_out;
  __syncthreads();
  return r;
}
inline void __syncwarp(unsigned = 0xffffffffu) { emu::group_sync(emu::warp().g, emu::warp_n()); }
template <class T> inline T __shfl_xor_sync(unsigned, T v, int x) { return emu::shfl_read(v, emu::lane() ^ x); }
template <class T> inline T __shfl_up_sync(unsigned, T v, int d) { return emu::shfl_read(v, emu::lane() - d); }
template <class T> inline T __shfl_sync(unsigned, T v, int l) { return emu::shfl_read(v, l); }
inline unsigned __ballot_sync(unsigned, int p) {
  emu::Warp& w = emu::warp();
  const int n = emu::warp_n();
  w.v[emu::lane()] = p != 0;
  emu::group_sync(w.g, n);
  unsigned m = 0;
  for (int i = 0; i < n; ++i) m |= unsigned(w.v[i]) << i;
  emu::group_sync(w.g, n);
  return m;
}
inline int __popc(unsigned v) { return __builtin_popcount(v); }
template <class T> inline T atomicAdd(T* p, T v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
inline float rintf_even(float v) { return std::nearbyintf(v); }

// ---- the slice of the CUDA host API the plugins and micro_bench use
typedef int cudaError_t;
typedef void* cudaStream_t;
typedef std::chrono::steady_clock::time_point* cudaEvent_t;
constexpr int cudaSuccess = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2;
inline const char* cudaGetErrorString(cudaError_t) { return "emulated"; }
inline cudaError_t cudaSetDevice(int) { return 0; }
inline cudaError_t cudaGetLastError() { return 0; }
inline cudaError_t cudaMalloc(void** p, size_t n) { *p = std::aligned_alloc(4096, (n + 4095) / 4096 * 4096); return *p ? 0 : 1; }
inline cudaError_t cudaFree(void* p) { std::free(p); return 0; }
inline cudaError_t cudaMallocHost(void** p, size_t n) { return cudaMalloc(p, n); }
inline cudaError_t cudaFreeHost(void* p) { std::free(p); return 0; }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, int) { std::memcpy(d, s, n); return 0; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, int, cudaStream_t) { std::memcpy(d, s, n); return 0; }
inline cudaError_t cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t) { std::memset(d, v, n); return 0; }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = nullptr; return 0; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return 0; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return 0; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new std::chrono::steady_clock::time_point; return 0; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return 0; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t) { *e = std::chrono::steady_clock::now(); return 0; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return 0; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
  *ms = std::chrono::duration<float, std::milli>(*b - *a).count();
  return 0;
}
