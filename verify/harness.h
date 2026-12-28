// What every test case shares: data generation, plugin loading, guarded buffers, and the comparison metrics.
#pragma once
#include <dlfcn.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../abi/ds_kernel_plugin.h"
#include "../kernels/include/ds_kernel_io.h"
#include "memory.h"
#include "oracle.h"

using oracle::Vec;

inline double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Rng {  // splitmix64, plus normals from a fixed table: fast enough to fill gigabytes
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15u);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return z ^ (z >> 31);
  }
  int below(int n) { return int(next() % uint64_t(n)); }
  double unit() { return double(next() >> 11) * 0x1p-53; }
  float normal() {
    static const Vec table = [] {
      Vec t(1 << 16);
      std::mt19937 g(1214);
      std::normal_distribution<float> d;
      for (float& v : t) v = d(g);
      return t;
    }();
    return table[next() >> 48];
  }
  void bytes(uint8_t* p, size_t n) { for (size_t i = 0; i < n; i += 8) { const uint64_t v = next(); std::memcpy(p + i, &v, std::min<size_t>(8, n - i)); } }
};
inline uint64_t mix(uint64_t a, uint64_t b) { return Rng(a * 0x9e3779b97f4a7c15u ^ b).next(); }
template <class T> std::vector<T> shuffled(int n, Rng& r, T first = 0) {
  std::vector<T> v(n);
  std::iota(v.begin(), v.end(), first);
  for (int i = n - 1; i > 0; --i) std::swap(v[i], v[r.below(i + 1)]);
  return v;
}

struct Plugin {
  std::string path, impl;
  const DsKernelPluginVTable* vt = nullptr;
  bool gpu = false;
};

struct Options {
  bool deep = false, quick = false, quiet = false;
  double tolerance = 0;  // 0 = the per-case default
  std::string only;
  uint64_t seed = 1214;
};

// Row-wise metrics. Every row (one token's output) is judged alone, so a wrong row cannot hide among thousands of right ones.
struct Report {
  std::string name;
  int T = 0, S = 1;
  double tol = 0;
  size_t rows = 0, values = 0, batch_rows = 0, batch_diff_rows = 0, near_ties = 0;
  double max_abs = 0, max_rel = 0, rel_l2 = 0, cosine = 1, batch_rel_l2 = 0, base_rel_l2 = -1;
  std::vector<uint32_t> ulp = std::vector<uint32_t>(4097);
  std::string why, path;  // first failure; precision path the output matched
  bool skipped = false;
  double ms = 0, kernel_ms = 0;

  void fail(const std::string& w) { if (why.empty()) why = w; }
  void require(bool ok, const std::string& w) { if (!ok) fail(w); }
  bool pass() const { return why.empty() && !skipped; }

  // One output row against its reference. `where` names it in a failure.
  void row(const float* got, const float* want, int n, const std::string& where) {
    double dd = 0, ww = 0, gg = 0, gw = 0, worst = 0, top = 0;
    bool finite = true;
    for (int i = 0; i < n; ++i) {
      const double g = got[i], w = want[i], e = std::fabs(g - w);
      finite &= std::isfinite(got[i]);
      dd += e * e; ww += w * w; gg += g * g; gw += g * w;
      worst = std::max(worst, e);
      top = std::max(top, std::fabs(w));
      ++ulp[std::min(4096, std::abs(ordered(got[i]) - ordered(want[i])))];
    }
    ++rows;
    values += n;
    if (!finite) { fail("non-finite output at " + where); return; }
    // a zero reference asks for zero; 1e-30 allows the 2^-127 scales some units flush
    const double l2 = ww > 1e-60 ? std::sqrt(dd / ww) : dd > 1e-60 ? INFINITY : 0;
    const double c = ww > 1e-60 && gg > 1e-60 ? gw / std::sqrt(ww * gg) : l2 == 0 ? 1 : 0;
    max_abs = std::max(max_abs, worst);
    if (top > 1e-30) max_rel = std::max(max_rel, worst / top);
    rel_l2 = std::max(rel_l2, l2);
    cosine = std::min(cosine, c);
    if (l2 > tol) {
      std::ostringstream o;
      o << "rel_l2 " << l2 << " > " << tol << " at " << where;
      fail(o.str());
    }
  }
  // The same token computed in another batch must give the same row.
  void same(const Vec& got, const Vec& first, const std::string& where) {
    double dd = 0, ww = 0;
    bool diff = false;
    for (size_t i = 0; i < got.size(); ++i) { dd += double(got[i] - first[i]) * (got[i] - first[i]); ww += double(first[i]) * first[i]; diff |= got[i] != first[i]; }
    ++batch_rows;
    batch_diff_rows += diff;
    const double l2 = ww > 0 ? std::sqrt(dd / ww) : std::sqrt(dd);
    batch_rel_l2 = std::max(batch_rel_l2, l2);
    if (!(l2 <= kBatchTolerance)) fail("batch-variant row at " + where);
  }
  static constexpr double kBatchTolerance = 1e-4;

  double ulp_p99() const {
    size_t left = size_t(std::ceil(double(values) * 0.99));
    for (size_t u = 0; u < ulp.size(); ++u) { if (ulp[u] >= left) return double(u); left -= ulp[u]; }
    return 4096;
  }
  std::string json(const Plugin& p) const {
    std::ostringstream o;
    o.precision(6);
    o << "{\"case\":\"" << name << "\",\"plugin\":\"" << p.vt->name << "\",\"target\":\"" << p.vt->target << "\",\"impl\":\"" << p.impl
      << "\",\"T\":" << T << ",\"S\":" << S << ",\"rows\":" << rows << ",\"max_abs_err\":" << max_abs << ",\"max_rel_err\":" << max_rel
      << ",\"rel_l2\":" << rel_l2 << ",\"cosine_sim\":" << fixed(cosine) << ",\"ulp_p99\":" << ulp_p99() << ",\"tolerance\":" << tol;
    if (!path.empty()) o << ",\"precision_path\":\"" << path << "\"";
    if (batch_rows) o << ",\"batch_rows\":" << batch_rows << ",\"batch_diff_rows\":" << batch_diff_rows << ",\"batch_rel_l2\":" << batch_rel_l2;
    if (base_rel_l2 >= 0) o << ",\"vs_baseline_rel_l2\":" << base_rel_l2;
    if (near_ties) o << ",\"topk_near_ties\":" << near_ties;
    o << ",\"ms\":" << ms << ",\"kernel_ms\":" << kernel_ms << ",\"result\":\"" << (skipped ? "SKIP" : pass() ? "PASS" : "FAIL") << "\"";
    if (!why.empty()) o << ",\"why\":\"" << why << "\"";
    o << "}";
    return o.str();
  }

 private:
  static std::string fixed(double v) { char b[32]; std::snprintf(b, sizeof b, "%.9f", v); return b; }
  static int ordered(float f) { const int b = oracle::bf16_bits(f); return b & 0x8000 ? -(b & 0x7fff) : b; }  // BF16 ulps
};

// Outputs a plugin produced, by token identity: the first one is what later batches must reproduce.
typedef std::map<uint64_t, Vec> Seen;

struct Context {
  Memory& mem;
  Plugin& plugin;
  const Options& opt;
  Seen seen;                  // this plugin
  const Seen* base = nullptr; // the baseline plugin, for the fused-vs-unfused difference
  std::vector<Report> reports;

  bool wanted(const std::string& name) const { return opt.only.empty() || name.find(opt.only) != std::string::npos; }
  void remember(Report& r, uint64_t id, const Vec& got, const std::string& where) {
    const auto it = seen.emplace(id, got);
    if (!it.second) r.same(got, it.first->second, where);
    if (!base) return;
    const auto b = base->find(id);
    if (b == base->end()) return;
    double dd = 0, ww = 0;
    for (size_t i = 0; i < got.size(); ++i) { dd += double(got[i] - b->second[i]) * (got[i] - b->second[i]); ww += double(b->second[i]) * b->second[i]; }
    r.base_rel_l2 = std::max(r.base_rel_l2, ww > 0 ? std::sqrt(dd / ww) : std::sqrt(dd));
  }
};

// One plugin call. Every buffer is followed by a guard, the scratch starts as NaNs, and outputs start as garbage, so
// uninitialised reads, missing writes and overruns all show up.
class Call {
 public:
  DsBatchPlan plan;
  DsLayerSpec layer;
  std::vector<DsWeightHandle> io;

  explicit Call(Context& c) : c_(c), mark_(c.mem.mark()) {
    std::memset(&plan, 0, sizeof plan);
    std::memset(&layer, 0, sizeof layer);
    plan.magic = DS_BATCH_PLAN_MAGIC;
    plan.abi_version = DS_ABI_VERSION;
    plan.batch_id = plan.step_id = 1;
    plan.swa_window = DS_SWA_WINDOW;
    plan.kv_block_size = DS_PAGE_TOKENS;
    plan.stream_handle = c.mem.stream;
    layer = {20, 20, 20, 0, DS_HIDDEN_SIZE, DS_Q_HEADS, DS_HEAD_DIM, DS_QK_ROPE_DIM, DS_Q_LORA, DS_O_LORA, DS_O_GROUPS,
             DS_EXPERTS, DS_TOPK, DS_MOE_INTER, DS_SWA_WINDOW, DS_YOCO_PRODUCER, 0, 0};
  }
  ~Call() { c_.mem.release(mark_); }
  Call(const Call&) = delete;

  uint64_t raw(size_t bytes) {
    const uint64_t p = c_.mem.take(bytes + kGuard);
    guards_.push_back(p + bytes);
    c_.mem.fill(p + bytes, 0xa5, kGuard);
    return p;
  }
  uint64_t in(const void* d, size_t bytes) { const uint64_t p = raw(bytes); if (bytes) c_.mem.upload(p, d, bytes); return p; }
  template <class T> uint64_t in(const std::vector<T>& v) { return in(v.data(), v.size() * sizeof(T)); }
  uint64_t filled(size_t bytes, uint8_t v) { const uint64_t p = raw(bytes); c_.mem.fill(p, v, bytes); return p; }
  // `v` repeated up to `bytes`.
  template <class T> uint64_t tiled(const std::vector<T>& v, size_t bytes) {
    const size_t unit = std::min(bytes, v.size() * sizeof(T));
    const uint64_t p = raw(bytes);
    c_.mem.upload(p, v.data(), unit);
    c_.mem.tile(p, unit, bytes);
    return p;
  }
  void bind(uint32_t kind, uint64_t p, size_t bytes, uint32_t dtype, uint32_t row_bytes = 0) {
    io.push_back({p, bytes, dtype, int32_t(layer.layer_idx), kind, row_bytes});
  }
  int32_t run(Report& r, size_t scratch_limit = SIZE_MAX) {
    const size_t room = std::min(c_.mem.left(), scratch_limit);
    const uint64_t scratch = c_.mem.take(0);
    c_.mem.fill(scratch, 0xff, std::min(room, size_t(c_.plugin.gpu ? 2048 : 32) << 20));
    c_.mem.sync();
    const double t0 = now_ms();
    const int32_t rc = c_.plugin.vt->run(&plan, &layer, io.data(), int32_t(io.size()), reinterpret_cast<void*>(uintptr_t(scratch)), room, nullptr);
    c_.mem.sync();
    r.kernel_ms += now_ms() - t0;
    uint8_t g[kGuard];
    for (const uint64_t p : guards_) {
      c_.mem.download(g, p, kGuard);
      for (const uint8_t b : g) if (b != 0xa5) { r.fail("write past the end of a buffer"); break; }
    }
    return rc;
  }
  template <class T> std::vector<T> read(uint64_t p, size_t n) { std::vector<T> v(n); c_.mem.download(v.data(), p, n * sizeof(T)); return v; }
  Vec read_bf16(uint64_t p, size_t n) {
    const auto b = read<uint16_t>(p, n);
    Vec v(n);
    for (size_t i = 0; i < n; ++i) v[i] = oracle::bf16_value(b[i]);
    return v;
  }

 private:
  static constexpr size_t kGuard = 64;
  Context& c_;
  size_t mark_;
  std::vector<uint64_t> guards_;
};

// Runs `body`, turns DS_ERR_UNSUPPORTED into a skip and any other error into a failure.
template <class F> void test(Context& c, const std::string& name, double tol, F body) {
  if (!c.wanted(name)) return;
  Report r;
  r.name = name;
  r.tol = c.opt.tolerance > 0 ? c.opt.tolerance : tol;
  const double t0 = now_ms();
  const int32_t rc = body(r);
  r.ms = now_ms() - t0;
  if (rc == DS_ERR_UNSUPPORTED) r.skipped = true;
  else if (rc != DS_OK) r.fail("run returned status " + std::to_string(rc));
  if (!c.opt.quiet || !r.pass()) { std::printf("%s\n", r.json(c.plugin).c_str()); std::fflush(stdout); }
  c.reports.push_back(std::move(r));
}

void moe_cases(Context& c);
void attention_cases(Context& c);
bool layer_cases(Context& c);  // false if the kernel kind is not one of its own
