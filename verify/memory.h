// Where a plugin's tensors live: host memory for CPU builds, HBM for sm_* builds. The CUDA driver is opened with dlopen, so
// this builds with g++ alone and the same binary runs with or without a GPU.
#pragma once
#include <dlfcn.h>
#include <sys/mman.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

class Memory {
 public:
  uint64_t context = 0, stream = 0;

  // gpu: take `bytes` of HBM. Otherwise reserve host address space, which costs nothing until it is touched.
  Memory(bool gpu, int device, size_t bytes, const std::string& libcuda) : gpu_(gpu), size_(bytes) {
    if (!gpu) {
      void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
      if (p == MAP_FAILED) throw std::runtime_error("cannot reserve host memory");
      base_ = uint64_t(uintptr_t(p));
      return;
    }
    void* so = dlopen(libcuda.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!so) throw std::runtime_error(dlerror());
    const auto load = [&](auto& f, const char* name) {
      f = reinterpret_cast<std::decay_t<decltype(f)>>(dlsym(so, name));
      if (!f) throw std::runtime_error(std::string("libcuda has no ") + name);
    };
    int (*init)(unsigned), (*get)(int*, int), (*retain)(void**, int), (*current)(void*), (*alloc)(uint64_t*, size_t), (*mkstream)(void**, unsigned);
    load(init, "cuInit"); load(get, "cuDeviceGet"); load(retain, "cuDevicePrimaryCtxRetain"); load(current, "cuCtxSetCurrent");
    load(alloc, "cuMemAlloc_v2"); load(mkstream, "cuStreamCreate");
    load(to_, "cuMemcpyHtoD_v2"); load(from_, "cuMemcpyDtoH_v2"); load(within_, "cuMemcpyDtoD_v2"); load(fill_, "cuMemsetD8_v2"); load(sync_, "cuCtxSynchronize");
    int dev;
    void *ctx, *st;
    check(init(0), "cuInit");
    check(get(&dev, device), "cuDeviceGet");
    check(retain(&ctx, dev), "cuDevicePrimaryCtxRetain");  // the context the plugins' CUDA runtime uses
    check(current(ctx), "cuCtxSetCurrent");
    check(alloc(&base_, bytes), "cuMemAlloc");
    check(mkstream(&st, 0), "cuStreamCreate");
    context = uint64_t(uintptr_t(ctx));
    stream = uint64_t(uintptr_t(st));
  }

  uint64_t take(size_t bytes) {  // 1 KB aligned
    const size_t at = (used_ + 1023) / 1024 * 1024;
    if (at + bytes > size_) throw std::runtime_error("out of test memory: raise --mem-gb");
    used_ = at + bytes;
    return base_ + at;
  }
  size_t mark() const { return used_; }
  void release(size_t mark) { used_ = mark; }
  size_t left() const { return size_ - used_ - 2048; }

  void upload(uint64_t dst, const void* src, size_t n) {
    if (gpu_) check(to_(dst, src, n), "upload"); else std::memcpy(at(dst), src, n);
  }
  void download(void* dst, uint64_t src, size_t n) {
    if (gpu_) check(from_(dst, src, n), "download"); else std::memcpy(dst, at(src), n);
  }
  void fill(uint64_t dst, uint8_t v, size_t n) {
    if (gpu_) check(fill_(dst, v, n), "fill"); else std::memset(at(dst), v, n);
  }
  // Repeats the first `unit` bytes at dst until `total` bytes are filled.
  void tile(uint64_t dst, size_t unit, size_t total) {
    for (size_t have = unit; have < total;) {
      const size_t n = std::min(have, total - have);
      if (gpu_) check(within_(dst + have, dst, n), "tile"); else std::memcpy(at(dst + have), at(dst), n);
      have += n;
    }
  }
  void sync() { if (gpu_) check(sync_(), "kernel"); }

 private:
  static void* at(uint64_t p) { return reinterpret_cast<void*>(uintptr_t(p)); }
  static void check(int e, const char* what) {
    if (e) throw std::runtime_error(std::string(what) + ": CUDA error " + std::to_string(e));
  }
  bool gpu_;
  size_t size_, used_ = 0;
  uint64_t base_ = 0;
  int (*to_)(uint64_t, const void*, size_t) = nullptr;
  int (*from_)(void*, uint64_t, size_t) = nullptr;
  int (*within_)(uint64_t, uint64_t, size_t) = nullptr;
  int (*fill_)(uint64_t, unsigned char, size_t) = nullptr;
  int (*sync_)() = nullptr;
};
