// verify_kernels: checks compiled kernel plugins against the FP64 oracle and against each other.
//
//   verify_kernels [options] plugin.so...
//     --impl ref|tcgen05|both   sets DS_IMPL for the plugin (default: both for GPU and emulator builds)
//     --baseline X.so           run X first and report how far every output is from it
//     --only TEXT               cases whose name contains TEXT
//     --quick | --deep          small sizes only | the slow sizes too, on host builds
//     --tolerance X  --seed N  --device N  --mem-gb N  --libcuda PATH  --quiet
//
// One JSON object per case, then a summary. Exit status: 0 all passed, 1 a case failed, 2 could not run.
#include "harness.h"

namespace {
[[noreturn]] void die(const std::string& m) { std::fprintf(stderr, "verify_kernels: %s\n", m.c_str()); std::exit(2); }

Plugin load(const std::string& path) {
  void* so = dlopen(path.find('/') == std::string::npos ? ("./" + path).c_str() : path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!so) die(dlerror());
  const auto get = reinterpret_cast<DsKernelGetVTableFn>(dlsym(so, DS_KERNEL_PLUGIN_SYMBOL));
  Plugin p;
  p.path = path;
  p.vt = get ? get() : nullptr;
  if (!p.vt || p.vt->magic != DS_KERNEL_PLUGIN_MAGIC || p.vt->abi_version != DS_KERNEL_ABI_VERSION || p.vt->struct_size != sizeof *p.vt ||
      !p.vt->init || !p.vt->run || !p.vt->teardown || !p.vt->name || !p.vt->target)
    die(path + " is not a kernel plugin of this ABI version");
  p.gpu = !std::strncmp(p.vt->target, "sm_", 3);
  return p;
}
}  // namespace

int main(int argc, char** argv) {
  Options opt;
  std::string impl, baseline, libcuda = "libcuda.so.1";
  std::vector<std::string> paths;
  int device = 0;
  double mem_gb = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto v = [&]() -> std::string { if (++i >= argc) die(a + " needs a value"); return argv[i]; };
    if (a == "--impl") impl = v();
    else if (a == "--baseline") baseline = v();
    else if (a == "--only") opt.only = v();
    else if (a == "--deep") opt.deep = true;
    else if (a == "--quick") opt.quick = true;
    else if (a == "--quiet") opt.quiet = true;
    else if (a == "--tolerance") opt.tolerance = std::stod(v());
    else if (a == "--seed") opt.seed = std::stoull(v());
    else if (a == "--device") device = std::stoi(v());
    else if (a == "--mem-gb") mem_gb = std::stod(v());
    else if (a == "--libcuda") libcuda = v();
    else if (a[0] == '-') die("unknown option " + a);
    else paths.push_back(a);
  }
  if (paths.empty()) die("no plugin given");
  if (!impl.empty() && impl != "ref" && impl != "tcgen05" && impl != "both") die("--impl is ref, tcgen05 or both");

  const double t0 = now_ms();
  try {
    std::vector<Plugin> todo;
    if (!baseline.empty()) { todo.push_back(load(baseline)); todo.back().impl = std::strcmp(todo.back().vt->target, "host") ? "ref" : "unfused"; }
    for (const std::string& path : paths) {
      Plugin p = load(path);
      const bool host = !std::strcmp(p.vt->target, "host");
      for (const std::string& one : {std::string("ref"), std::string("tcgen05")}) {
        if (host && one == "tcgen05") continue;
        if (!impl.empty() && impl != "both" && impl != one) continue;
        todo.push_back(p);
        todo.back().impl = host ? "unfused" : one;
      }
    }
    std::unique_ptr<Memory> mem[2];
    // Per kernel family: outputs of the first run, which every later run is compared with.
    std::map<uint32_t, Seen> base;
    size_t passed = 0, failed = 0, skipped = 0;
    std::ostringstream bad;
    for (Plugin& p : todo) {
      const double start = now_ms();
      auto& m = mem[p.gpu];
      if (!m) m.reset(new Memory(p.gpu, device, size_t((mem_gb > 0 ? mem_gb : p.gpu ? 6 : 64) * double(1u << 30)), libcuda));
      setenv("DS_IMPL", p.impl.c_str(), 1);
      if (const int32_t rc = p.vt->init(m->context, device, uint32_t(device / 4))) die(p.path + ": init returned " + std::to_string(rc));
      Context c{*m, p, opt, {}, base.count(p.vt->kind) ? &base[p.vt->kind] : nullptr, {}};
      const size_t mark = m->mark();
      if (p.vt->kind == DS_KERNEL_MXFP4_MOE) moe_cases(c);
      else if (p.vt->kind == DS_KERNEL_CSA_PREFILL || p.vt->kind == DS_KERNEL_DECODE_KV_SWA) attention_cases(c);
      else if (!layer_cases(c)) die(p.path + ": no cases for kernel kind " + std::to_string(p.vt->kind));
      m->sync();
      m->release(mark);
      p.vt->teardown();
      size_t rows = 0, fails = 0;
      Report all;
      for (const Report& r : c.reports) {
        r.skipped ? ++skipped : r.pass() ? ++passed : ++failed;
        fails += !r.skipped && !r.pass();
        rows += r.rows;
        all.rel_l2 = std::max(all.rel_l2, r.rel_l2);
        all.max_rel = std::max(all.max_rel, r.max_rel);
        all.cosine = std::min(all.cosine, r.cosine);
        all.batch_diff_rows += r.batch_diff_rows;
        all.batch_rows += r.batch_rows;
        for (size_t u = 0; u < r.ulp.size(); ++u) all.ulp[u] += r.ulp[u];
        all.values += r.values;
        all.kernel_ms += r.kernel_ms;
        if (!r.skipped && !r.pass()) bad << (bad.tellp() > 0 ? "," : "") << "\"" << r.name << "[" << p.impl << "]\"";
      }
      std::printf("{\"plugin\":\"%s\",\"path\":\"%s\",\"target\":\"%s\",\"impl\":\"%s\",\"build_id\":%llu,\"cases\":%zu,\"failed\":%zu,\"rows\":%zu,"
                  "\"rel_l2\":%.4g,\"max_rel_err\":%.4g,\"cosine_sim\":%.9f,\"ulp_p99\":%.0f,\"batch_rows\":%zu,\"batch_diff_rows\":%zu,\"kernel_ms\":%.0f,\"ms\":%.0f}\n",
                  p.vt->name, p.path.c_str(), p.vt->target, p.impl.c_str(), (unsigned long long)p.vt->build_id, c.reports.size(), fails, rows,
                  all.rel_l2, all.max_rel, all.cosine, all.ulp_p99(), all.batch_rows, all.batch_diff_rows, all.kernel_ms, now_ms() - start);
      std::fflush(stdout);
      if (!base.count(p.vt->kind)) base[p.vt->kind] = std::move(c.seen);
    }
    const bool ok = failed == 0 && passed > 0;
    std::printf("{\"summary\":\"%s\",\"passed\":%zu,\"failed\":%zu,\"skipped\":%zu,\"failures\":[%s],\"wall_ms\":%.0f}\n", ok ? "PASS" : "FAIL", passed, failed,
                skipped, bad.str().c_str(), now_ms() - t0);
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    die(e.what());
  }
}
