// Loads each plugin twice from fresh paths and swaps old for new the way the host does, then checks that both copies
// are independent, that only the entry point is exported, and that bad calls are refused with the right status.
#include <dlfcn.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

#include "ds_kernel_plugin.h"

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

struct Loaded { void* so; const DsKernelPluginVTable* vt; };
static Loaded load(const char* path, int gen) {
  const std::string to = "/tmp/ds_swap_" + std::to_string(getpid()) + "_" + std::to_string(gen) + ".so";
  std::ofstream(to, std::ios::binary) << std::ifstream(path, std::ios::binary).rdbuf();
  void* so = dlopen(to.c_str(), RTLD_NOW | RTLD_LOCAL);
  unlink(to.c_str());
  if (!so) { std::printf("FAIL dlopen %s: %s\n", path, dlerror()); ++fails; return {nullptr, nullptr}; }
  auto get = reinterpret_cast<DsKernelGetVTableFn>(dlsym(so, DS_KERNEL_PLUGIN_SYMBOL));
  CHECK(get != nullptr);
  return {so, get ? get() : nullptr};
}

int main(int argc, char** argv) {
  int gen = 0;
  for (int i = 1; i < argc; ++i) {
    Loaded a = load(argv[i], gen++);
    if (!a.vt) continue;
    CHECK(a.vt->magic == DS_KERNEL_PLUGIN_MAGIC && a.vt->abi_version == DS_KERNEL_ABI_VERSION);
    CHECK(a.vt->struct_size == sizeof(DsKernelPluginVTable) && a.vt->build_id != 0);
    CHECK(a.vt->kind >= DS_KERNEL_CSA_PREFILL && a.vt->kind <= DS_KERNEL_DSPARK_VERIFY);
    CHECK(a.vt->init(0, 0, 0) == DS_OK);
    Loaded b = load(argv[i], gen++);
    if (!b.vt) continue;
    CHECK(a.vt != b.vt && a.vt->run != b.vt->run);  // two images, no shared symbols
    CHECK(a.vt->build_id == b.vt->build_id);
    CHECK(b.vt->init(0, 0, 0) == DS_OK);
    a.vt->teardown();
    CHECK(dlclose(a.so) == 0);
    DsBatchPlan p;
    DsLayerSpec l;
    std::memset(&p, 0, sizeof p);
    std::memset(&l, 0, sizeof l);
    CHECK(b.vt->run(&p, &l, nullptr, 0, nullptr, 0, nullptr) == DS_ERR_BAD_PLAN);
    p.magic = DS_BATCH_PLAN_MAGIC;
    p.abi_version = DS_ABI_VERSION + 1;
    CHECK(b.vt->run(&p, &l, nullptr, 0, nullptr, 0, nullptr) == DS_ERR_BAD_PLAN);
    p.abi_version = DS_ABI_VERSION;
    CHECK(b.vt->run(&p, &l, nullptr, 0, nullptr, 0, nullptr) != DS_OK);  // no inputs
    CHECK(dlsym(b.so, "ds_build_id") == nullptr);
    std::printf("%s hot swap: %-14s target %s build %llu\n", fails ? "FAIL" : "PASS", b.vt->name, b.vt->target,
                static_cast<unsigned long long>(b.vt->build_id));
    b.vt->teardown();
    dlclose(b.so);
  }
  return fails != 0 || argc < 2;
}
