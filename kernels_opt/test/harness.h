// harness.h: loads a plugin through its ABI and keeps its buffers. Shared by test_fused and bench_fused; compiles against
// the CUDA runtime or, with -DDS_CPU_EMU, against the CPU emulator.
#pragma once
#ifdef DS_CPU_EMU
#include "../../kernels/emu/cuda_emu.h"
namespace emu { void tc_reset() {} }
#else
#include <cuda_runtime.h>
#endif
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "ds_kernel_plugin.h"
#include "ds_kernel_io.h"
#include "kx_io.h"

[[noreturn]] inline void die(const std::string& m) { std::fprintf(stderr, "%s\n", m.c_str()); std::exit(2); }
inline void cu(int e, const char* what) { if (e != 0) die(std::string(what) + ": " + cudaGetErrorString(cudaError_t(e))); }

struct Dev {  // one device buffer
  void* p = nullptr;
  size_t n = 0;
  Dev() = default;
  explicit Dev(size_t bytes) : n(bytes) { cu(cudaMalloc(&p, bytes ? bytes : 1), "cudaMalloc"); }
  template <class T> explicit Dev(const std::vector<T>& v) : Dev(v.size() * sizeof(T)) { cu(cudaMemcpy(p, v.data(), n, cudaMemcpyHostToDevice), "upload"); }
  Dev(Dev&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; }
  Dev& operator=(Dev&& o) noexcept { std::swap(p, o.p); std::swap(n, o.n); return *this; }
  ~Dev() { if (p) cudaFree(p); }
  template <class T> std::vector<T> get() const {
    std::vector<T> v(n / sizeof(T));
    cu(cudaMemcpy(v.data(), p, n, cudaMemcpyDeviceToHost), "download");
    return v;
  }
};

struct Plugin {
  void* so = nullptr;
  const DsKernelPluginVTable* v = nullptr;
  explicit Plugin(const std::string& path) {
    so = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!so) die("dlopen " + path + ": " + dlerror());
    auto get = reinterpret_cast<DsKernelGetVTableFn>(dlsym(so, DS_KERNEL_PLUGIN_SYMBOL));
    if (!get) die(path + " exports no " DS_KERNEL_PLUGIN_SYMBOL);
    v = get();
    if (v->magic != DS_KERNEL_PLUGIN_MAGIC || v->abi_version != DS_KERNEL_ABI_VERSION || v->struct_size != sizeof *v) die(path + ": bad vtable");
    if (const int32_t rc = v->init(0, 0, 0)) die(path + ": init returned " + std::to_string(rc));
  }
  Plugin(const Plugin&) = delete;
  ~Plugin() { if (v) v->teardown(); if (so) dlclose(so); }
};

struct Call {  // one run() call under construction
  DsBatchPlan plan;
  DsLayerSpec layer;
  std::vector<DsWeightHandle> w;
  Dev scratch;
  Call(int T, int H, int I, int E, int k) {
    std::memset(&plan, 0, sizeof plan);
    std::memset(&layer, 0, sizeof layer);
    plan.magic = DS_BATCH_PLAN_MAGIC; plan.abi_version = DS_ABI_VERSION; plan.num_tokens = uint32_t(T); plan.num_seqs = 1;
    layer.layer_idx = 20; layer.kv_source_layer = -1; layer.index_source_layer = -1;
    layer.hidden_size = uint32_t(H); layer.moe_inter = uint32_t(I); layer.experts = uint32_t(E); layer.topk = uint32_t(k);
    layer.q_heads = 64; layer.head_dim = 512; layer.swa_window = 128;
  }
  void bind(uint32_t kind, const Dev& d, uint32_t dtype = 0) { bind(kind, d.p, d.n, dtype); }
  void bind(uint32_t kind, const void* p, size_t n, uint32_t dtype = 0) {
    DsWeightHandle h{};
    h.device_ptr = reinterpret_cast<uint64_t>(p); h.byte_size = n; h.dtype = dtype; h.layer_idx = 20; h.kind = kind;
    w.push_back(h);
  }
  int32_t run(const Plugin& p, DsKernelMetrics* m = nullptr) const {
    return p.v->run(&plan, &layer, w.data(), int32_t(w.size()), scratch.p, scratch.n, m);
  }
};
inline uint64_t ptr(const Dev& d) { return reinterpret_cast<uint64_t>(d.p); }

inline uint16_t to_bf16(float f) {  // nearest, ties to even
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float from_bf16(uint16_t b) { const uint32_t u = uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }
