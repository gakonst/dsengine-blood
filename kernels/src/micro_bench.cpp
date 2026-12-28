// micro_bench: runs one kernel plugin on one saved case, checks it against the oracle, then times it.
//
//   libds_micro_bench --case DIR --plugin libds_X.so [--impl ref|tcgen05] [--warmup 3] [--iters 20] [--flush-mb 1024]
//                     [--device 0] [--watch] [--dump DIR]
//
// One JSON object per run on stdout. The oracle check comes first, and a failed check skips the timing.
// --watch keeps every buffer (weights included) on the GPU and reruns when the .so changes on disk or on SIGHUP. A new
// build that fails to load leaves the old one in place.
//
// DIR/case.txt, one item per line, tensors in raw files (bench_layer.py writes it):
//   layer  <18 u32 of DsLayerSpec>
//   plan   <field> <int>
//   buf    <id> <bytes> <keep|reset>          reset = reloaded before the oracle run
//   seg    <id> <file> <file offset> <bytes> <buffer offset>
//   ptr    <plan pointer field> <id>
//   weight <id> <kind> <dtype> <layer> <row bytes>
//   scratch <bytes>
//   expect <id> <name> <f32|bf16|i32|u8> <file> <rel|exact|match> <tolerance> <row elements> <rows file or ->
#ifdef DS_CPU_EMU
#include "../emu/cuda_emu.h"
namespace emu { void tc_reset() {} }
#else
#include <cuda_runtime.h>
#endif
#include <dlfcn.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "ds_kernel_plugin.h"

namespace {
[[noreturn]] void die(const std::string& m) { std::fprintf(stderr, "micro_bench: %s\n", m.c_str()); std::exit(2); }
void cu(int e, const char* what) {
  if (e != 0) die(std::string(what) + ": " + cudaGetErrorString(static_cast<cudaError_t>(e)));
}

struct Seg { std::string file; size_t off, bytes, dst; };
struct Buf { size_t bytes = 0; bool reset = false; std::vector<Seg> segs; void* dev = nullptr; std::vector<char> image; };
struct Expect { std::string buf, name, dtype, file, mode, rows; double tol; size_t row; };
struct Case {
  std::string dir;
  DsLayerSpec layer;
  DsBatchPlan plan;
  std::map<std::string, Buf> bufs;
  std::vector<DsWeightHandle> weights;
  std::vector<std::string> weight_bufs;
  std::vector<Expect> expects;
  size_t scratch = 0;
  void* scratch_dev = nullptr;
};

#define U32_FIELDS(X) X(phase) X(num_tokens) X(num_seqs) X(num_prefill_seqs) X(num_decode_seqs) X(max_seq_len) X(max_kv_len) \
  X(draft_k) X(swa_window) X(kv_block_size) X(num_kv_blocks) X(numa_node) X(role) X(flags)
#define PTR_FIELDS(X) X(token_ids_ptr) X(positions_ptr) X(cu_seqlens_q_ptr) X(cu_seqlens_k_ptr) X(block_table_ptr) \
  X(slot_mapping_ptr) X(swa_slot_mapping_ptr) X(swa_reinit_mask_ptr) X(indexer_topk_ptr) X(moe_expert_ids_ptr) \
  X(moe_expert_weights_ptr) X(kv_pool_base_ptr) X(swa_pool_base_ptr) X(indexer_pool_base_ptr)

void set_field(DsBatchPlan& p, const std::string& f, uint64_t v) {
#define X(n) if (f == #n) { p.n = static_cast<decltype(p.n)>(v); return; }
  U32_FIELDS(X) PTR_FIELDS(X)
#undef X
  die("unknown plan field " + f);
}

std::string at(const Case& c, const std::string& f) { return f[0] == '/' ? f : c.dir + "/" + f; }

void read_at(const std::string& path, size_t off, size_t bytes, char* to) {
  const int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) die("cannot open " + path);
  for (size_t done = 0; done < bytes;) {
    const ssize_t n = pread(fd, to + done, std::min<size_t>(bytes - done, size_t(64) << 20), off_t(off + done));
    if (n <= 0) die("short read from " + path);
    done += size_t(n);
  }
  close(fd);
}
std::vector<char> slurp(const std::string& path) {
  struct stat s;
  if (stat(path.c_str(), &s) != 0) die("cannot stat " + path);
  std::vector<char> v(size_t(s.st_size));
  read_at(path, 0, v.size(), v.data());
  return v;
}

Case load_case(const std::string& dir) {
  Case c;
  c.dir = dir;
  std::memset(&c.layer, 0, sizeof c.layer);
  std::memset(&c.plan, 0, sizeof c.plan);
  c.plan.magic = DS_BATCH_PLAN_MAGIC;
  c.plan.abi_version = DS_ABI_VERSION;
  std::ifstream f(dir + "/case.txt");
  if (!f) die("no case.txt in " + dir);
  std::vector<std::pair<std::string, std::string>> ptrs;
  for (std::string line; std::getline(f, line);) {
    std::istringstream s(line);
    std::string k;
    if (!(s >> k) || k[0] == '#') continue;
    if (k == "layer") {
      uint32_t v[18];
      for (uint32_t& x : v) { long long t; s >> t; x = static_cast<uint32_t>(t); }
      std::memcpy(&c.layer, v, sizeof v);
    } else if (k == "plan") {
      std::string n; uint64_t v; s >> n >> v; set_field(c.plan, n, v);
    } else if (k == "buf") {
      std::string id, mode; size_t b; s >> id >> b >> mode; c.bufs[id].bytes = b; c.bufs[id].reset = mode == "reset";
    } else if (k == "seg") {
      std::string id; Seg g; s >> id >> g.file >> g.off >> g.bytes >> g.dst; c.bufs.at(id).segs.push_back(g);
      if (g.dst + g.bytes > c.bufs.at(id).bytes) die("segment past the end of " + id);
    } else if (k == "ptr") {
      std::string n, id; s >> n >> id; ptrs.push_back({n, id});
    } else if (k == "weight") {
      std::string id; DsWeightHandle h; std::memset(&h, 0, sizeof h);
      s >> id >> h.kind >> h.dtype >> h.layer_idx >> h.row_bytes; c.weights.push_back(h); c.weight_bufs.push_back(id);
    } else if (k == "scratch") {
      s >> c.scratch;
    } else if (k == "expect") {
      Expect e; s >> e.buf >> e.name >> e.dtype >> e.file >> e.mode >> e.tol >> e.row >> e.rows; c.expects.push_back(e);
    } else {
      die("unknown item " + k);
    }
    if (s.fail()) die("bad line: " + line);
  }
  for (auto& kv : c.bufs) {
    cu(cudaMalloc(&kv.second.dev, std::max<size_t>(kv.second.bytes, 16)), "cudaMalloc");
    cu(cudaMemsetAsync(kv.second.dev, 0, kv.second.bytes, nullptr), "memset");
  }
  if (c.scratch) cu(cudaMalloc(&c.scratch_dev, c.scratch), "cudaMalloc scratch");
  for (auto& p : ptrs) set_field(c.plan, p.first, uint64_t(reinterpret_cast<uintptr_t>(c.bufs.at(p.second).dev)));
  for (size_t i = 0; i < c.weights.size(); ++i) {
    const Buf& b = c.bufs.at(c.weight_bufs[i]);
    c.weights[i].device_ptr = uint64_t(reinterpret_cast<uintptr_t>(b.dev));
    c.weights[i].byte_size = b.bytes;
  }
  return c;
}

// Files to the GPU: 8 threads read into pinned memory, 64 MB at a time.
void upload(Case& c) {
  struct Job { std::string path; size_t off, bytes; char* dst; };
  std::vector<Job> jobs;
  constexpr size_t kChunk = size_t(64) << 20;
  for (auto& kv : c.bufs) {
    if (kv.second.reset) {  // small mutable state: keep an image on the host
      kv.second.image.assign(kv.second.bytes, 0);
      for (const Seg& g : kv.second.segs) read_at(at(c, g.file), g.off, g.bytes, kv.second.image.data() + g.dst);
      continue;
    }
    for (const Seg& g : kv.second.segs)
      for (size_t o = 0; o < g.bytes; o += kChunk)
        jobs.push_back({at(c, g.file), g.off + o, std::min(kChunk, g.bytes - o), static_cast<char*>(kv.second.dev) + g.dst + o});
  }
  std::vector<std::thread> ts;
  const size_t nt = std::min<size_t>(8, std::max<size_t>(1, jobs.size()));
  for (size_t t = 0; t < nt; ++t)
    ts.emplace_back([&, t] {
      void* pin = nullptr;
      cu(cudaMallocHost(&pin, kChunk), "cudaMallocHost");
      for (size_t j = t; j < jobs.size(); j += nt) {
        read_at(jobs[j].path, jobs[j].off, jobs[j].bytes, static_cast<char*>(pin));
        cu(cudaMemcpy(jobs[j].dst, pin, jobs[j].bytes, cudaMemcpyHostToDevice), "upload");
      }
      cudaFreeHost(pin);
    });
  for (auto& t : ts) t.join();
}
void reset_state(Case& c) {
  for (auto& kv : c.bufs)
    if (kv.second.reset && kv.second.bytes)
      cu(cudaMemcpy(kv.second.dev, kv.second.image.data(), kv.second.bytes, cudaMemcpyHostToDevice), "reset");
}

struct Plugin { void* so = nullptr; const DsKernelPluginVTable* vt = nullptr; };
bool load_plugin(const std::string& path, int device, Plugin* out, std::string* err) {
  static int gen = 0;
  const char* tmp = std::getenv("TMPDIR");
  const std::string to = std::string(tmp ? tmp : "/tmp") + "/ds_plugin_" + std::to_string(getpid()) + "_" + std::to_string(gen++) + ".so";
  {
    std::ifstream in(path, std::ios::binary);
    std::ofstream o(to, std::ios::binary);
    o << in.rdbuf();
    if (!in || !o) { *err = "cannot copy " + path; return false; }
  }
  void* so = dlopen(to.c_str(), RTLD_NOW | RTLD_LOCAL);
  unlink(to.c_str());
  if (!so) { *err = dlerror(); return false; }
  auto get = reinterpret_cast<DsKernelGetVTableFn>(dlsym(so, DS_KERNEL_PLUGIN_SYMBOL));
  const DsKernelPluginVTable* vt = get ? get() : nullptr;
  if (!vt || vt->magic != DS_KERNEL_PLUGIN_MAGIC || vt->abi_version != DS_KERNEL_ABI_VERSION || vt->struct_size != sizeof *vt) {
    *err = "not a DsKernelPlugin of this ABI version";
    dlclose(so);
    return false;
  }
  const int32_t rc = vt->init(0, device, 0);
  if (rc != DS_OK) { *err = "init returned " + std::to_string(rc); dlclose(so); return false; }
  *out = {so, vt};
  return true;
}

struct Score { std::string name, mode; double max_abs = 0, rel_l2 = 0, cosine = 0, match = 0; bool pass = false; };
Score compare(Case& c, const Expect& e, const std::string& dump) {
  Score s;
  s.name = e.name;
  s.mode = e.mode;
  const Buf& b = c.bufs.at(e.buf);
  std::vector<char> got(b.bytes);
  cu(cudaMemcpy(got.data(), b.dev, b.bytes, cudaMemcpyDeviceToHost), "read back");
  if (!dump.empty()) std::ofstream(dump + "/" + e.name + ".bin", std::ios::binary).write(got.data(), std::streamsize(got.size()));
  const std::vector<char> want = slurp(at(c, e.file));
  const size_t esz = e.dtype == "u8" ? 1 : (e.dtype == "bf16" ? 2 : 4);
  const size_t wsz = e.dtype == "bf16" ? 4 : esz;  // bf16 outputs are compared with an f32 oracle
  std::vector<int32_t> rows;
  if (e.rows != "-") {
    const std::vector<char> r = slurp(at(c, e.rows));
    rows.resize(r.size() / 4);
    std::memcpy(rows.data(), r.data(), r.size());
  } else {
    for (size_t i = 0; i < want.size() / wsz / e.row; ++i) rows.push_back(int32_t(i));
  }
  if (rows.empty() || want.size() != rows.size() * e.row * wsz) die("oracle size mismatch for " + e.name);
  double dd = 0, ww = 0, gg = 0, gw = 0;
  size_t same = 0, total = 0;
  bool finite = true;
  for (size_t i = 0; i < rows.size(); ++i) {
    const size_t off = size_t(rows[i]) * e.row * esz;
    if (off + e.row * esz > got.size()) die("oracle row past the end of " + e.buf);
    for (size_t j = 0; j < e.row; ++j, ++total) {
      const char *g = got.data() + off + j * esz, *w = want.data() + (i * e.row + j) * wsz;
      if (e.mode != "rel") { same += std::memcmp(g, w, esz) == 0; continue; }
      float gf, wf;
      std::memcpy(&wf, w, 4);
      if (e.dtype == "bf16") { uint32_t u = 0; std::memcpy(reinterpret_cast<char*>(&u) + 2, g, 2); std::memcpy(&gf, &u, 4); }
      else std::memcpy(&gf, g, 4);
      finite &= std::isfinite(gf);
      const double x = gf, y = wf;
      s.max_abs = std::isfinite(gf) ? std::max(s.max_abs, std::fabs(x - y)) : HUGE_VAL;  // printed as null
      dd += (x - y) * (x - y); ww += y * y; gg += x * x; gw += x * y;
    }
  }
  if (e.mode == "rel") {
    s.rel_l2 = ww > 0 ? std::sqrt(dd / ww) : std::sqrt(dd);
    s.cosine = ww > 0 && gg > 0 ? gw / std::sqrt(ww * gg) : (ww == gg ? 1.0 : 0.0);
    s.pass = finite && s.rel_l2 <= e.tol;
  } else {
    s.match = double(same) / double(total);
    s.pass = e.mode == "exact" ? same == total : s.match >= e.tol;
  }
  return s;
}

volatile sig_atomic_t g_hup = 0;
std::string num(double v) { std::ostringstream s; s.precision(9); s << v; return std::isfinite(v) ? s.str() : "null"; }
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Opt { std::string dir, plugin, impl = "ref", dump; int warmup = 3, iters = 20, device = 0; size_t flush_mb = 1024; bool watch = false; };

void one_run(Case& c, const Plugin& pl, const Opt& o, void* flush, cudaStream_t st, double load_ms, int gen) {
  const double t0 = now_ms();
  const int32_t nw = int32_t(c.weights.size());
  auto run = [&](DsKernelMetrics* m) { return pl.vt->run(&c.plan, &c.layer, c.weights.data(), nw, c.scratch_dev, c.scratch, m); };
  std::ostringstream j;
  j.precision(9);
  j << "{\"plugin\":\"" << pl.vt->name << "\",\"target\":\"" << pl.vt->target << "\",\"build_id\":" << pl.vt->build_id
    << ",\"impl\":\"" << o.impl << "\",\"generation\":" << gen << ",\"load_ms\":" << load_ms;
  reset_state(c);
  int32_t rc = run(nullptr);
  if (rc == DS_OK) cu(cudaStreamSynchronize(st), "run");
  j << ",\"status\":" << rc;
  bool pass = rc == DS_OK;
  if (rc == DS_OK) {
    j << ",\"checks\":[";
    for (size_t i = 0; i < c.expects.size(); ++i) {
      const Score s = compare(c, c.expects[i], o.dump);
      pass &= s.pass;
      j << (i ? "," : "") << "{\"name\":\"" << s.name << "\",\"mode\":\"" << s.mode << "\",\"tolerance\":" << c.expects[i].tol;
      if (s.mode == "rel") j << ",\"max_abs_err\":" << num(s.max_abs) << ",\"rel_l2\":" << num(s.rel_l2) << ",\"cosine_sim\":" << num(s.cosine);
      else j << ",\"match\":" << s.match;
      j << ",\"pass\":" << (s.pass ? "true" : "false") << "}";
    }
    j << "]";
  }
  j << ",\"pass\":" << (pass ? "true" : "false");
  if (pass && o.iters > 0) {
    cudaEvent_t a, b;
    cu(cudaEventCreate(&a), "event");
    cu(cudaEventCreate(&b), "event");
    for (int i = 0; i < o.warmup; ++i) run(nullptr);
    DsKernelMetrics m;
    std::memset(&m, 0, sizeof m);
    run(&m);
    std::vector<double> us;
    for (int i = 0; i < o.iters; ++i) {
      // writing a buffer larger than L2 evicts the weights and KV the last iteration left there
      if (flush) cu(cudaMemsetAsync(flush, i & 255, o.flush_mb << 20, st), "flush");
      cu(cudaEventRecord(a, st), "event");
      run(nullptr);
      cu(cudaEventRecord(b, st), "event");
      cu(cudaEventSynchronize(b), "timed run");
      float ms = 0;
      cu(cudaEventElapsedTime(&ms, a, b), "elapsed");
      us.push_back(double(ms) * 1e3);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::sort(us.begin(), us.end());
    auto q = [&](double f) { return us[size_t(std::lround(f * double(us.size() - 1)))]; };
    // m.roofline_pct is ideal / elapsed of the metrics run, which gives back the ideal time at the 8.0 TB/s peak
    j << ",\"us\":{\"median\":" << q(0.5) << ",\"p10\":" << q(0.1) << ",\"p90\":" << q(0.9) << ",\"min\":" << us[0] << ",\"iters\":" << o.iters
      << ",\"flush_mb\":" << (flush ? o.flush_mb : 0) << "},\"hbm_bytes\":" << m.hbm_bytes << ",\"flops\":" << m.flops
      << ",\"ideal_us\":" << m.roofline_pct * m.elapsed_us / 100.0;
  }
  j << ",\"wall_ms\":" << now_ms() - t0 << "}";
  std::printf("%s\n", j.str().c_str());
  std::fflush(stdout);
}
}  // namespace

int main(int argc, char** argv) {
  Opt o;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto v = [&]() -> std::string { if (++i >= argc) die(k + " needs a value"); return argv[i]; };
    if (k == "--case") o.dir = v();
    else if (k == "--plugin") o.plugin = v();
    else if (k == "--impl") o.impl = v();
    else if (k == "--dump") o.dump = v();
    else if (k == "--warmup") o.warmup = std::stoi(v());
    else if (k == "--iters") o.iters = std::stoi(v());
    else if (k == "--device") o.device = std::stoi(v());
    else if (k == "--flush-mb") o.flush_mb = std::stoul(v());
    else if (k == "--watch") o.watch = true;
    else die("unknown option " + k);
  }
  if (o.dir.empty() || o.plugin.empty()) die("need --case and --plugin");
  if (o.impl != "ref" && o.impl != "tcgen05") die("--impl is ref or tcgen05");
  setenv("DS_IMPL", o.impl.c_str(), 1);
  struct sigaction sa;
  std::memset(&sa, 0, sizeof sa);
  sa.sa_handler = [](int) { g_hup = 1; };
  sigaction(SIGHUP, &sa, nullptr);

  cu(cudaSetDevice(o.device), "cudaSetDevice");
  Case c = load_case(o.dir);
  const double t0 = now_ms();
  upload(c);
  std::fprintf(stderr, "micro_bench: case on device in %.0f ms\n", now_ms() - t0);
  cudaStream_t st;
  cu(cudaStreamCreate(&st), "stream");
  c.plan.stream_handle = uint64_t(reinterpret_cast<uintptr_t>(st));
  void* flush = nullptr;
  if (o.flush_mb) cu(cudaMalloc(&flush, o.flush_mb << 20), "flush buffer");

  Plugin pl;
  std::string err;
  int gen = 0;
  auto stamp = [&] { struct stat s; return stat(o.plugin.c_str(), &s) == 0 ? int64_t(s.st_mtim.tv_sec) * 1000000000 + s.st_mtim.tv_nsec : int64_t(0); };
  int64_t seen = stamp();
  double t = now_ms();
  if (!load_plugin(o.plugin, o.device, &pl, &err)) die(o.plugin + ": " + err);
  one_run(c, pl, o, flush, st, now_ms() - t, gen);
  while (o.watch) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const int64_t s = stamp();
    if (!g_hup && (s == seen || s == 0)) continue;
    g_hup = 0;
    seen = s;
    t = now_ms();
    Plugin next;
    if (!load_plugin(o.plugin, o.device, &next, &err)) {
      std::fprintf(stderr, "micro_bench: reload failed, keeping the old build: %s\n", err.c_str());
      continue;
    }
    cudaStreamSynchronize(st);
    pl.vt->teardown();
    dlclose(pl.so);
    pl = next;
    one_run(c, pl, o, flush, st, now_ms() - t, ++gen);
  }
  pl.vt->teardown();
  return 0;
}
