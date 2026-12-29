// test_fused.cpp: every fused plugin against a double-precision reference written from the model definition, through the
// plugin ABI. The same binary runs on the CPU emulator and on a GPU: run it on a new machine before any timing.
//
//   test_fused <dir with the plugins> [mhc | router | moe | attn | dense]
#include <functional>
#include <map>
#include <memory>
#include "harness.h"

namespace {
std::mt19937_64 rng(1214);
double uni(double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); }
double gauss() { return std::normal_distribution<double>()(rng); }
int fails = 0, checks = 0;
void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) { ++fails; std::printf("  FAIL %s\n", what.c_str()); }
}
std::string str(double v) { char b[32]; std::snprintf(b, sizeof b, "%.3g", v); return b; }
// max |got - want| over a row, relative to the row's largest |want|, at most tol for every row.
void near(const std::vector<double>& got, const std::vector<double>& want, size_t row, double tol, const std::string& what) {
  if (got.size() != want.size()) die(what + ": size mismatch");
  double worst = 0;
  bool finite = true;
  for (size_t r = 0; r < got.size(); r += row) {
    double e = 0, s = 1e-30;
    for (size_t i = r; i < r + row; ++i) {
      finite = finite && std::isfinite(got[i]);
      e = std::max(e, std::fabs(got[i] - want[i]));
      s = std::max(s, std::fabs(want[i]));
    }
    worst = std::max(worst, e / s);
  }
  std::printf("  %-44s worst row error %.2e (limit %.0e)\n", what.c_str(), worst, tol);
  check(finite && worst <= tol, what);
}

// ---- number formats, written independently of the kernels' bit tricks
double round_to(double v, int man, int min_exp) {
  if (v == 0) return 0;
  const int e = std::max(std::ilogb(v), min_exp);
  const double step = std::ldexp(1.0, e - man);
  return std::nearbyint(v / step) * step;
}
double dec_e4m3(uint8_t c) {
  const int e = (c >> 3) & 15, m = c & 7;
  const double v = e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
  return c & 0x80 ? -v : v;
}
double dec_e2m1(int c) { static const double t[8] = {0, .5, 1, 1.5, 2, 3, 4, 6}; return c & 8 ? -t[c & 7] : t[c & 7]; }
double dec_scale(uint8_t c) { return std::ldexp(1.0, int(c) - 127); }
std::vector<double> quant8(const std::vector<double>& x) {  // act_quant round trip, blocks of 32
  std::vector<double> y(x.size());
  for (size_t b = 0; b < x.size(); b += 32) {
    float mx = 1e-4f;
    for (int i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(float(x[b + i])));
    const double s = std::exp2(std::ceil(std::log2(double(mx * (1.0f / 448.0f)))));
    for (int i = 0; i < 32; ++i) y[b + i] = round_to(std::clamp(x[b + i] / s, -448.0, 448.0), 3, -6) * s;
  }
  return y;
}
std::vector<double> dec8(const std::vector<uint8_t>& q, const std::vector<uint8_t>& s) {
  std::vector<double> v(q.size());
  for (size_t i = 0; i < q.size(); ++i) v[i] = dec_e4m3(q[i]) * dec_scale(s[i / 32]);
  return v;
}
double bf(double v) { return from_bf16(to_bf16(float(v))); }
std::vector<uint16_t> rand16(size_t n, double scale = 1) { std::vector<uint16_t> v(n); for (auto& x : v) x = to_bf16(float(gauss() * scale)); return v; }
std::vector<float> rand32(size_t n, double scale = 1) { std::vector<float> v(n); for (auto& x : v) x = float(gauss() * scale); return v; }
std::vector<double> dbl(const std::vector<uint16_t>& v) { std::vector<double> d(v.size()); for (size_t i = 0; i < v.size(); ++i) d[i] = from_bf16(v[i]); return d; }
std::vector<double> dbl(const std::vector<float>& v) { return {v.begin(), v.end()}; }

struct Mat8 {  // a random FP8 or FP4 matrix with block scales, and its values
  std::vector<uint8_t> w, s;
  std::vector<double> v;
};
Mat8 fp8(size_t rows, size_t cols) {  // one scale per 32 x 32
  Mat8 m;
  m.w.resize(rows * cols); m.s.resize((rows + 31) / 32 * (cols / 32)); m.v.resize(rows * cols);
  for (auto& s : m.s) s = uint8_t(118 + rng() % 4);
  for (size_t i = 0; i < m.w.size(); ++i) {
    m.w[i] = uint8_t((rng() % 72) | (rng() & 0x80));
    m.v[i] = dec_e4m3(m.w[i]) * dec_scale(m.s[i / cols / 32 * (cols / 32) + i % cols / 32]);
  }
  return m;
}
Mat8 fp4(size_t rows, size_t cols) {  // two per byte, one scale per 1 x 32
  Mat8 m;
  m.w.resize(rows * cols / 2); m.s.resize(rows * cols / 32); m.v.resize(rows * cols);
  for (auto& s : m.s) s = uint8_t(119 + rng() % 4);
  for (auto& b : m.w) b = uint8_t(rng());
  for (size_t i = 0; i < m.v.size(); ++i) m.v[i] = dec_e2m1(m.w[i / 2] >> (4 * (i & 1)) & 15) * dec_scale(m.s[i / 32]);
  return m;
}
std::vector<double> matmul(const double* w, size_t M, size_t K, const std::vector<double>& x) {  // [T, K] . [M, K]^T
  const size_t T = x.size() / K;
  std::vector<double> y(T * M);
  for (size_t t = 0; t < T; ++t)
    for (size_t m = 0; m < M; ++m) {
      double s = 0;
      for (size_t k = 0; k < K; ++k) s += w[m * K + k] * x[t * K + k];
      y[t * M + m] = s;
    }
  return y;
}

// ---- mHC
void mhc(const Plugin& p, int T, int H, bool post, bool ffn, bool in_place) {
  std::printf("mhc T=%d H=%d post=%d ffn=%d\n", T, H, post, ffn);
  const size_t t = size_t(T), h = size_t(H);
  const auto s = rand16(t * 4 * h), f = rand16(t * h, 3), norm = rand16(h, 0.5);
  std::vector<float> coef(t * 24), base = rand32(24), scale = {1.3f, 0.7f, 2.1f}, fn = rand32(24 * 4 * h, 0.01);
  for (auto& c : coef) c = float(uni(0, 1));
  Dev ds(s), df(f), dn(norm), dc(coef), db(base), dsc(scale), dfn(fn), so(t * 4 * h * 2), co(t * 24 * 4), x8(t * h), xs(t * h / 32), y16(t * h * 2);
  Call c(T, H, 128, 16, 6);
  c.scratch = Dev(t * h * 3 + 1024);
  c.bind(KX_IO_HC_STREAM, ds); c.bind(KX_IO_HC_COEF_IN, dc); c.bind(KX_IO_HC_COEF_OUT, co); c.bind(KX_IO_HC_X8, x8); c.bind(KX_IO_HC_X8_SCALE, xs);
  c.bind(KX_IO_HC_X16, y16);
  if (post) { c.bind(KX_IO_HC_SUBLAYER, df); c.bind(KX_IO_HC_STREAM_OUT, in_place ? ds : so); }
  if (ffn) c.bind(KX_IO_HC_IS_FFN, ds);
  c.bind(ffn ? DS_TENSOR_HC_FFN_FN : DS_TENSOR_HC_ATTN_FN, dfn); c.bind(ffn ? DS_TENSOR_HC_FFN_BASE : DS_TENSOR_HC_ATTN_BASE, db);
  c.bind(ffn ? DS_TENSOR_HC_FFN_SCALE : DS_TENSOR_HC_ATTN_SCALE, dsc); c.bind(ffn ? DS_TENSOR_FFN_NORM : DS_TENSOR_ATTN_NORM, dn);
  check(c.run(p) == DS_OK, "mhc run");
  cudaStreamSynchronize(nullptr);

  std::vector<double> xs_ref(t * 4 * h), y(t * h), cf(t * 24);
  for (size_t i = 0; i < t; ++i) {
    const float* q = &coef[i * 24];
    double* x = &xs_ref[i * 4 * h];
    double ss = 0, su = 0;
    std::vector<double> u(h);
    for (size_t d = 0; d < h; ++d)
      for (int j = 0; j < 4; ++j) {
        double v = from_bf16(s[(i * 4 + size_t(j)) * h + d]);
        if (post) {
          v = q[4 + j] * double(from_bf16(f[i * h + d]));
          for (int r = 0; r < 4; ++r) v += q[8 + r * 4 + j] * double(from_bf16(s[(i * 4 + size_t(r)) * h + d]));
          v = bf(v);
        }
        x[size_t(j) * h + d] = v;
        ss += v * v;
        u[d] += q[j] * v;
      }
    for (double& v : u) { v = bf(v); su += v * v; }
    for (size_t d = 0; d < h; ++d) y[i * h + d] = bf(from_bf16(norm[d]) * u[d] / std::sqrt(su / double(h) + 1e-20));
    double m[24], *o = &cf[i * 24], *cb = o + 8;
    for (int a = 0; a < 24; ++a) {
      m[a] = 0;
      for (size_t d = 0; d < 4 * h; ++d) m[a] += double(fn[size_t(a) * 4 * h + d]) * x[d];
      m[a] = m[a] / std::sqrt(ss / double(4 * h) + 1e-20) * scale[a < 4 ? 0 : (a < 8 ? 1 : 2)] + base[size_t(a)];
    }
    for (int j = 0; j < 4; ++j) { o[j] = 1 / (1 + std::exp(-m[j])) + 1e-6; o[4 + j] = 2 / (1 + std::exp(-m[4 + j])); }
    for (int r = 0; r < 4; ++r) {
      double sum = 0;
      for (int j = 0; j < 4; ++j) sum += std::exp(m[8 + r * 4 + j]);
      for (int j = 0; j < 4; ++j) cb[r * 4 + j] = std::exp(m[8 + r * 4 + j]) / sum + 1e-6;
    }
    for (int it = 0; it < 20; ++it) {
      if (it)
        for (int r = 0; r < 4; ++r) { double sum = 1e-6; for (int j = 0; j < 4; ++j) sum += cb[r * 4 + j]; for (int j = 0; j < 4; ++j) cb[r * 4 + j] /= sum; }
      for (int j = 0; j < 4; ++j) { double sum = 1e-6; for (int r = 0; r < 4; ++r) sum += cb[r * 4 + j]; for (int r = 0; r < 4; ++r) cb[r * 4 + j] /= sum; }
    }
  }
  // One BF16 step is 2^-7 of the element: rounding a float sum and a double sum of it can differ by that.
  if (post) near(dbl((in_place ? ds : so).get<uint16_t>()), xs_ref, h, 8e-3, "stream");
  near(dbl(co.get<float>()), cf, 24, 2e-4, "pre / post / comb");
  near(dbl(y16.get<uint16_t>()), y, h, 8e-3, "normed input");
  // The FP8 rows must be the exact quantization of the BF16 rows the plugin itself wrote.
  near(dec8(x8.get<uint8_t>(), xs.get<uint8_t>()), quant8(dbl(y16.get<uint16_t>())), h, 0, "act_quant of it");
}

// ---- router
struct Routing { std::vector<int32_t> ids; std::vector<float> w; };
void check_plan(const std::vector<int32_t>& ids, int T, int k, int E, const std::vector<int32_t>& rank, const std::vector<int32_t>& off,
                const std::vector<int32_t>& eoff) {
  std::vector<int> cnt(size_t(E) + 1), at;
  for (int e : ids) ++cnt[size_t(e) + 1];
  for (int e = 0; e < E; ++e) cnt[size_t(e) + 1] += cnt[size_t(e)];
  bool ok = true;
  for (int e = 0; e <= E; ++e) ok = ok && eoff[size_t(e)] == cnt[size_t(e)];
  check(ok, "expert offsets");
  at = cnt;
  ok = true;
  for (int t = 0; t < T; ++t)
    for (int j = 0; j < k; ++j) {
      const int e = ids[size_t(t * k + j)];
      ok = ok && off[size_t(t / 128 * E + e)] + rank[size_t(t * k + j)] == at[size_t(e)]++;  // stable order in (t, j)
    }
  check(ok, "row of every (token, expert) pair");
}
Routing router(const Plugin& p, int T, int H, int E, const char* split) {
  std::printf("router T=%d H=%d E=%d split=%s\n", T, H, E, split);
  if (*split == '0') unsetenv("DS_ROUTER_SPLIT"); else setenv("DS_ROUTER_SPLIT", split, 1);
  const int k = 6;
  const size_t t = size_t(T), h = size_t(H), e = size_t(E), blocks = (t + 127) / 128;
  std::mt19937_64 keep = rng;
  rng.seed(77);  // the same tokens for every T and split: a token's routing must not depend on its batch
  const auto gate = rand16(e * h, 0.1);
  const auto bias = rand32(e, 0.05);
  const auto x = rand16(t * h);
  rng = keep;
  Dev dx(x), dg(gate), db(bias), ids(t * 24), w(t * 24), rank(t * 24), off(blocks * e * 4), eoff((e + 1) * 4), list(t * 24);
  Call c(T, H, 128, E, k);
  c.scratch = Dev(blocks * 128 * 24 * 6 * 8 + 512);
  c.plan.moe_expert_ids_ptr = ptr(ids); c.plan.moe_expert_weights_ptr = ptr(w);
  c.bind(KX_IO_ROUTE_X, dx); c.bind(DS_TENSOR_MOE_GATE, dg); c.bind(DS_TENSOR_MOE_GATE_BIAS, db);
  c.bind(KX_IO_ROUTE_RANK, rank); c.bind(KX_IO_ROUTE_BLOCK_OFF, off); c.bind(KX_IO_ROUTE_EXPERT_OFF, eoff); c.bind(KX_IO_ROUTE_LIST, list);
  for (int rep = 0; rep < 2; ++rep) check(c.run(p) == DS_OK, "router run");  // twice: the counters must come back to zero
  cudaStreamSynchronize(nullptr);
  Routing r{ids.get<int32_t>(), w.get<float>()};
  const auto lg = matmul(dbl(gate).data(), e, h, dbl(x));
  std::vector<double> want(t * 6), got(r.w.begin(), r.w.end());
  bool same = true;
  for (size_t i = 0; i < t; ++i) {
    std::vector<std::pair<double, int>> v;
    std::vector<double> s(e);
    for (size_t a = 0; a < e; ++a) { s[a] = std::sqrt(std::log1p(std::exp(lg[i * e + a]))); v.push_back({-(s[a] + bias[a]), int(a)}); }
    std::sort(v.begin(), v.end());
    double sum = 1e-20;
    for (int j = 0; j < k; ++j) { same = same && r.ids[i * 6 + size_t(j)] == v[size_t(j)].second; sum += s[size_t(v[size_t(j)].second)]; }
    for (int j = 0; j < k; ++j) want[i * 6 + size_t(j)] = 1.5 * s[size_t(v[size_t(j)].second)] / sum;
  }
  check(same, "top-6 ids, best first");
  near(got, want, 6, 1e-5, "routing weights");
  check_plan(r.ids, T, k, E, rank.get<int32_t>(), off.get<int32_t>(), eoff.get<int32_t>());
  const auto ls = list.get<int32_t>();
  bool ok = true;
  for (size_t i = 1; i < ls.size(); ++i) {
    const int a = r.ids[size_t(ls[i - 1] / 8 * k + ls[i - 1] % 8)], b = r.ids[size_t(ls[i] / 8 * k + ls[i] % 8)];
    ok = ok && (a < b || (a == b && ls[i - 1] < ls[i]));
  }
  check(ok, "row list sorted by (expert, token)");
  return r;
}

// ---- MoE
struct MoeWeights { Mat8 w13, w2, s1, s3, s2; int E, H, I; };
std::vector<uint8_t> moe(const std::string& so, const MoeWeights& m, int T, int all, int base, const char* tile, bool stacked, bool pre_quant, bool hot) {
  std::printf("moe T=%d experts=%d of %d from %d tile=%s hot=%d\n", T, m.E, all, base, tile, hot);
  setenv("DS_MOE_TILE", tile, 1);
  Plugin p(so);  // the tile is read in init
  const int k = 6;
  const size_t t = size_t(T), H = size_t(m.H), I = size_t(m.I);
  std::mt19937_64 keep = rng;
  rng.seed(99);  // the same tokens and routing for every T
  const auto x = rand16(t * H, 2);
  rng.seed(98);
  std::vector<int32_t> ids;
  std::vector<float> w;
  for (int i = 0; i < T; ++i) {
    std::vector<int> e(static_cast<size_t>(all));
    for (int a = 0; a < all; ++a) e[size_t(a)] = a;
    std::shuffle(e.begin(), e.end(), rng);
    if (hot) for (int j = 0; j < k; ++j) e[size_t(j)] = (j * 2 + 1) % all;  // a few experts take every token
    for (int j = 0; j < k; ++j) { ids.push_back(e[size_t(j)]); w.push_back(float(uni(0.05, 0.5))); }
  }
  rng = keep;
  Dev dx(x), di(ids), dw(w), w13(m.w13.w), w13s(m.w13.s), w2(m.w2.w), w2s(m.w2.s), s1(m.s1.w), s3(m.s3.w), s2(m.s2.w), s1s(m.s1.s), s3s(m.s3.s), s2s(m.s2.s), y(t * H * 4);
  std::vector<uint8_t> s13 = m.s1.w, s13s = m.s1.s;
  s13.insert(s13.end(), m.s3.w.begin(), m.s3.w.end());
  s13s.insert(s13s.end(), m.s3.s.begin(), m.s3.s.end());
  Dev ds13(s13), ds13s(s13s);
  Call c(T, m.H, m.I, all, k);
  c.layer.expert_base = uint32_t(base);
  c.plan.moe_expert_ids_ptr = ptr(di); c.plan.moe_expert_weights_ptr = ptr(dw);
  c.scratch = Dev((t * 7 * (H * 4 + I * 2) + (size_t(m.E) + t) * 1024 * (H + I) / 32) + (1 << 20));
  c.bind(DS_TENSOR_MOE_W13, w13); c.bind(DS_TENSOR_MOE_W13_SCALE, w13s); c.bind(DS_TENSOR_MOE_W2, w2); c.bind(DS_TENSOR_MOE_W2_SCALE, w2s);
  const auto xq = quant8(dbl(x));
  Dev x8(t * H), x8s(t * H / 32);
  if (pre_quant) {  // rows already quantized upstream
    std::vector<uint8_t> q(t * H), qs(t * H / 32);
    for (size_t b = 0; b < q.size(); b += 32) {
      float mx = 1e-4f;
      for (size_t i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(from_bf16(x[b + i])));
      const int e = int(std::ceil(std::log2(double(mx * (1.0f / 448.0f)))));
      qs[b / 32] = uint8_t(127 + e);
      for (size_t i = 0; i < 32; ++i)
        for (int v = 0; v < 255; ++v)
          if ((v & 0x7f) != 0x7f && dec_e4m3(uint8_t(v)) * std::ldexp(1.0, e) == xq[b + i]) { q[b + i] = uint8_t(v); break; }
    }
    x8 = Dev(q); x8s = Dev(qs);
    c.bind(KX_IO_HC_X8, x8); c.bind(KX_IO_HC_X8_SCALE, x8s);
  } else {
    c.bind(DS_IO_MOE_X, dx);
  }
  if (stacked) {
    c.bind(DS_IO_MOE_SHARED_W13, ds13); c.bind(DS_IO_MOE_SHARED_W13_SCALE, ds13s); c.bind(DS_IO_MOE_SHARED_W2, s2); c.bind(DS_IO_MOE_SHARED_W2_SCALE, s2s);
  } else {
    c.bind(DS_TENSOR_SHARED_W1, s1); c.bind(DS_TENSOR_SHARED_W2, s2); c.bind(DS_TENSOR_SHARED_W3, s3);
    c.bind(DS_TENSOR_SHARED_W1_SCALE, s1s); c.bind(DS_TENSOR_SHARED_W2_SCALE, s2s); c.bind(DS_TENSOR_SHARED_W3_SCALE, s3s);
  }
  c.bind(DS_IO_MOE_Y, y, DS_DTYPE_F32);
  for (int rep = 0; rep < 2; ++rep) check(c.run(p) == DS_OK, "moe run");
  cudaStreamSynchronize(nullptr);

  std::vector<double> want(t * H);
  auto add = [&](size_t tok, const double* w1, const double* w3, const double* w2v, double rw) {
    const std::vector<double> row(xq.begin() + long(tok * H), xq.begin() + long((tok + 1) * H));
    const auto g = matmul(w1, I, H, row), u = matmul(w3, I, H, row);
    std::vector<double> h(I);
    for (size_t i = 0; i < I; ++i) {
      const double gg = std::min(bf(g[i]), 10.0), uu = std::clamp(bf(u[i]), -10.0, 10.0);
      h[i] = bf(rw * (gg / (1 + std::exp(-gg)) * uu));
    }
    const auto o = matmul(w2v, H, I, quant8(h));
    for (size_t d = 0; d < H; ++d) want[tok * H + d] += bf(o[d]);
  };
  for (size_t i = 0; i < t; ++i) {
    for (int j = 0; j < k; ++j) {
      const int e = ids[i * size_t(k) + size_t(j)] - base;
      if (e < 0 || e >= m.E) continue;
      const double* a = m.w13.v.data() + size_t(e) * 2 * I * H;
      add(i, a, a + I * H, m.w2.v.data() + size_t(e) * H * I, w[i * size_t(k) + size_t(j)]);
    }
    add(i, m.s1.v.data(), m.s3.v.data(), m.s2.v.data(), 1);
  }
  near(dbl(y.get<float>()), want, H, 4e-2, "routed + shared output");  // FP8 rounding flips move single elements by one step
  double e2 = 0, s2v = 0;
  const auto got = y.get<float>();
  for (size_t i = 0; i < got.size(); ++i) { e2 += (got[i] - want[i]) * (got[i] - want[i]); s2v += want[i] * want[i]; }
  std::printf("  %-44s %.2e\n", "relative RMS error", std::sqrt(e2 / s2v));
  check(std::sqrt(e2 / s2v) < 4e-3, "RMS " + str(std::sqrt(e2 / s2v)));
  return y.get<uint8_t>();
}
}  // namespace

#include "test_attn.h"
#include "test_dense.h"

int main(int argc, char** argv) {
  if (argc < 2) die("usage: test_fused <plugin dir> [mhc | router | moe | attn | dense]");
  const std::string dir = argv[1], only = argc > 2 ? argv[2] : "";
  auto want = [&](const char* s) { return only.empty() || only == s; };
  if (want("mhc")) {
    Plugin p(dir + "/libkx_mhc_norm_quant.so");
    mhc(p, 1, 512, true, false, false);
    mhc(p, 70, 1024, true, true, true);
    mhc(p, 200, 512, false, false, false);
    mhc(p, 3, 5120, true, false, false);
    // Long enough for the blocks to take their work from the queues.
#ifdef DS_CPU_EMU
    mhc(p, 1900, 512, true, false, true);
#else
    mhc(p, 9500, 2048, true, false, true);
#endif
  }
  if (want("router")) {
    Plugin p(dir + "/libkx_router_permute.so");
    const Routing a = router(p, 300, 256, 48, "1"), b = router(p, 300, 256, 48, "3"), c = router(p, 5, 256, 48, "3");
    router(p, 129, 320, 384, "1");
    router(p, 40, 320, 384, "12");
    router(p, 130, 5120, 384, "0");
    router(p, 1, 5120, 384, "0");
    router(p, 2100, 320, 384, "0");
#ifndef DS_CPU_EMU
    router(p, 600, 5120, 384, "0");   // four dims segments per cluster
    router(p, 8192, 320, 384, "0");   // two expert groups, 64 blocks
#endif
    check(a.ids == b.ids && a.w == b.w, "bit-identical for every split");
    check(std::equal(c.w.begin(), c.w.end(), a.w.begin()), "bit-identical in a small batch");
  }
  if (want("moe")) {
    const std::string so = dir + "/libkx_mxfp4_moe.so";
    MoeWeights m;
    m.E = 12; m.H = 512; m.I = 256;
    const size_t E = 12, H = 512, I = 256;
    m.w13 = fp4(E * 2 * I, H); m.w2 = fp4(E * H, I); m.s1 = fp8(I, H); m.s3 = fp8(I, H); m.s2 = fp8(H, I);
    const auto a = moe(so, m, 70, 12, 0, "16", true, false, false);
    check(a == moe(so, m, 70, 12, 0, "64", false, false, false), "bit-identical for tile 64");
    check(a == moe(so, m, 70, 12, 0, "128", true, true, false), "bit-identical for tile 128, pre-quantized input");
    check(a == moe(so, m, 70, 12, 0, "192", false, false, false), "bit-identical for tile 192");
    const auto one = moe(so, m, 1, 12, 0, "0", true, false, false);
    check(std::equal(one.begin(), one.end(), a.begin()), "bit-identical alone");
    moe(so, m, 150, 24, 12, "64", true, false, false);   // this rank holds experts 12-23
    moe(so, m, 290, 12, 0, "192", true, false, true);    // several token tiles per expert, idle experts
    moe(so, m, 290, 12, 0, "128", true, false, true);
    MoeWeights full;  // the real expert shape
    full.E = 6; full.H = 5120; full.I = 2304;
    full.w13 = fp4(size_t(6) * 2 * 2304, 5120); full.w2 = fp4(size_t(6) * 5120, 2304);
    full.s1 = fp8(2304, 5120); full.s3 = fp8(2304, 5120); full.s2 = fp8(5120, 2304);
    check(moe(so, full, 5, 6, 0, "16", false, false, false) == moe(so, full, 5, 6, 0, "192", false, false, false), "bit-identical tiles at the real shape");
  }
  if (want("attn")) attn_tests(dir);
  if (want("dense")) dense_tests(dir);
  std::printf("%d checks, %d failed\n", checks, fails);
  return fails != 0;
}
