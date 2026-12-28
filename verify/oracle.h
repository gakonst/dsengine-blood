// FP64 reference math for one DeepSeek-V4.1-Flash layer. No GPU, no engine, no third-party code.
//
// Every op reads float32, accumulates in double and returns float32, so an error against it is the kernel's own rounding.
// Quantizers are bit-exact (formats.h). Shapes are row-major. Names follow the checkpoint: wq_a, wq_b, wkv, wo_a, wo_b,
// w1 = gate, w3 = up, w2 = down.
#pragma once
#include <atomic>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

#include "formats.h"

namespace oracle {

typedef std::vector<float> Vec;

inline void parallel_for(int64_t n, const std::function<void(int64_t)>& f) {
  static const int64_t cores = std::clamp<int64_t>(std::thread::hardware_concurrency(), 1, 32);
  const int64_t nt = std::min(n, cores);
  if (nt <= 1) {
    for (int64_t i = 0; i < n; ++i) f(i);
    return;
  }
  std::atomic<int64_t> next{0};
  std::vector<std::thread> ts;
  for (int64_t t = 0; t < nt; ++t)
    ts.emplace_back([&] { for (int64_t i; (i = next.fetch_add(1)) < n;) f(i); });
  for (auto& t : ts) t.join();
}

template <class A, class B> inline double dot(const A* a, const B* b, int n) {
  double s = 0;
#pragma omp simd reduction(+ : s)
  for (int i = 0; i < n; ++i) s += double(a[i]) * double(b[i]);
  return s;
}
inline double sigmoid(double x) { return x >= 0 ? 1 / (1 + std::exp(-x)) : std::exp(x) / (1 + std::exp(x)); }

// ------------------------------------------------------------------------------------------------------ weights

// A weight matrix [n, k] as stored. FP4: nibbles [n, k / 2], scales [n, k / 32]. FP8: bytes [n, k], scales [n / 32, k / 32].
struct Weight {
  enum Kind { F32, FP8, FP4 } kind = F32;
  int n = 0, k = 0;
  const float* f = nullptr;
  const uint8_t *q = nullptr, *scale = nullptr;

  void row(int r, double* out) const {
    if (kind == F32) {
      for (int i = 0; i < k; ++i) out[i] = f[int64_t(r) * k + i];
      return;
    }
    static const auto table = [] {
      std::vector<double> t(256 + 512);
      for (int c = 0; c < 256; ++c) { t[c] = e4m3(uint8_t(c)); t[256 + 2 * c] = e2m1(c & 15); t[257 + 2 * c] = e2m1(uint8_t(c >> 4)); }
      return t;
    }();
    const uint8_t* w = q + int64_t(r) * (kind == FP8 ? k : k / 2);
    const uint8_t* s = scale + int64_t(kind == FP8 ? r / 32 : r) * (k / 32);
    for (int b = 0; b < k / 32; ++b) {
      const double sc = e8m0(s[b]);
      if (kind == FP8) for (int i = 0; i < 32; ++i) out[b * 32 + i] = table[w[b * 32 + i]] * sc;
      else for (int i = 0; i < 16; ++i) {
        out[b * 32 + 2 * i] = table[256 + 2 * w[b * 16 + i]] * sc;
        out[b * 32 + 2 * i + 1] = table[257 + 2 * w[b * 16 + i]] * sc;
      }
    }
  }
};

// x W^T for t rows of x, in double.
template <class X> inline std::vector<double> matmul(const X* x, int t, const Weight& w) {
  std::vector<double> y(size_t(t) * w.n);
  parallel_for((w.n + 63) / 64, [&](int64_t b) {
    std::vector<double> r(w.k);
    for (int m = int(b) * 64; m < std::min(int(b) * 64 + 64, w.n); ++m) {
      w.row(m, r.data());
      for (int i = 0; i < t; ++i) y[size_t(i) * w.n + m] = dot(x + size_t(i) * w.k, r.data(), w.k);
    }
  });
  return y;
}
inline Vec to_f32(const std::vector<double>& v) { return Vec(v.begin(), v.end()); }

// The FP8 round trip every quantized weight's input goes through.
inline Vec act_round_trip(const float* x, int64_t rows, int n) {
  Vec y(size_t(rows) * n);
  std::vector<uint8_t> r(window_row_bytes(n));
  for (int64_t i = 0; i < rows; ++i) {
    act_quant(x + i * n, n, r.data(), r.data() + n);
    window_row(r.data(), n, y.data() + i * n);
  }
  return y;
}
inline Vec linear(const Vec& x, const Weight& w) {
  const int t = int(x.size() / w.k);
  return to_f32(w.kind == Weight::F32 ? matmul(x.data(), t, w) : matmul(act_round_trip(x.data(), t, w.k).data(), t, w));
}

// --------------------------------------------------------------------------------------------- norm, RoPE, mHC

inline Vec rms_norm(const Vec& x, const float* w, int d, double eps = 1e-20) {
  Vec y(x.size());
  for (size_t r = 0; r < x.size() / d; ++r) {
    const float* v = x.data() + r * d;
    const double s = 1 / std::sqrt(dot(v, v, d) / d + eps);
    for (int i = 0; i < d; ++i) y[r * d + i] = float(double(w[i]) * (v[i] * s));
  }
  return y;
}

// Rotary angles. Compressing layers use theta 160000 with YaRN (original length 65536, factor 16, beta 32 / 1); window-only
// layers use theta 10000 without it. Frequencies and angles are float32, as in the official precompute.
struct Rope {
  int dim = 64;
  Vec freq;
  explicit Rope(bool compressing, int d = 64) : dim(d), freq(d / 2) {
    const float base = compressing ? 160000.0f : 10000.0f;
    const auto dim_at = [&](double turns) { return dim * std::log(65536.0 / (turns * 2 * M_PI)) / (2 * std::log(double(base))); };
    const int lo = std::max(int(std::floor(dim_at(32))), 0), hi = std::min(int(std::ceil(dim_at(1))), dim - 1);
    for (int i = 0; i < dim / 2; ++i) {
      freq[i] = 1.0f / std::pow(base, float(2 * i) / float(dim));
      if (compressing) {
        const float ramp = std::clamp((float(i) - float(lo)) / float(std::max(hi - lo, 1)), 0.0f, 1.0f), keep = 1.0f - ramp;
        freq[i] = freq[i] / 16.0f * (1.0f - keep) + freq[i] * keep;
      }
    }
  }
  // Rotates the last `dim` values of a row of n.
  void apply(float* x, int n, int64_t pos, bool inverse = false) const {
    float* v = x + n - dim;
    for (int i = 0; i < dim / 2; ++i) {
      const double a = float(pos) * freq[i], c = std::cos(a), s = inverse ? -std::sin(a) : std::sin(a);
      const double re = v[2 * i], im = v[2 * i + 1];
      v[2 * i] = float(re * c - im * s);
      v[2 * i + 1] = float(re * s + im * c);
    }
  }
};

// Manifold hyper-connections: the residual stream is 4 copies. One projection of the RMS-normalized flat stream gives a
// collapse weight per copy (pre), an expand weight per copy (post) and a 4 x 4 mix made doubly stochastic by Sinkhorn.
constexpr int kHc = 4;
struct HcWeights { const float *fn, *base, *scale; };  // [24, 4 d], [24], [3]
struct HcMix { double pre[kHc], post[kHc], comb[kHc][kHc]; };

inline HcMix hc_mix(const float* h, int d, const HcWeights& w, double norm_eps = 1e-20, int iters = 20, double eps = 1e-6) {
  constexpr int N = kHc;
  const double rs = 1 / std::sqrt(dot(h, h, N * d) / (N * d) + norm_eps);
  double m[(2 + N) * N];
  for (int i = 0; i < (2 + N) * N; ++i) m[i] = float(dot(h, w.fn + size_t(i) * N * d, N * d) * rs);
  HcMix o;
  for (int i = 0; i < N; ++i) {
    o.pre[i] = float(sigmoid(m[i] * w.scale[0] + w.base[i]) + eps);
    o.post[i] = float(2 * sigmoid(m[N + i] * w.scale[1] + w.base[N + i]));
  }
  auto& c = o.comb;
  for (int i = 0; i < N; ++i) {
    double z[N], top = -INFINITY, sum = 0;
    for (int j = 0; j < N; ++j) { z[j] = m[2 * N + i * N + j] * w.scale[2] + w.base[2 * N + i * N + j]; top = std::max(top, z[j]); }
    for (int j = 0; j < N; ++j) sum += z[j] = std::exp(z[j] - top);
    for (int j = 0; j < N; ++j) c[i][j] = z[j] / sum + eps;
  }
  const auto columns = [&] { for (int j = 0; j < N; ++j) { double s = eps; for (int i = 0; i < N; ++i) s += c[i][j]; for (int i = 0; i < N; ++i) c[i][j] /= s; } };
  const auto rows = [&] { for (int i = 0; i < N; ++i) { double s = eps; for (int j = 0; j < N; ++j) s += c[i][j]; for (int j = 0; j < N; ++j) c[i][j] /= s; } };
  columns();
  for (int k = 1; k < iters; ++k) { rows(); columns(); }
  for (auto& r : c) for (double& v : r) v = float(v);
  return o;
}
inline void hc_collapse(const float* h, int d, const double* pre, float* x) {
  for (int i = 0; i < d; ++i) { double s = 0; for (int c = 0; c < kHc; ++c) s += pre[c] * h[c * d + i]; x[i] = float(s); }
}
// out[j] = post[j] f + sum_i comb[i][j] h[i]
inline void hc_expand(const float* f, const float* h, int d, const HcMix& m, float* out) {
  for (int j = 0; j < kHc; ++j)
    for (int i = 0; i < d; ++i) {
      double s = m.post[j] * f[i];
      for (int c = 0; c < kHc; ++c) s += m.comb[c][j] * h[c * d + i];
      out[j * d + i] = float(s);
    }
}

// --------------------------------------------------------------------------------------------------------- MoE

// score = sqrt(softplus(x . w)); the bias picks the top k (noaux_tc) but the weights are the unbiased scores,
// renormalized, times route_scale. Ties go to the lower expert.
struct Route { std::vector<int32_t> id; Vec w; };
inline Route route(const Vec& x, const Weight& gate, const float* bias, int k = 6, double route_scale = 1.5) {
  const int E = gate.n, t = int(x.size() / gate.k);
  const Vec logit = to_f32(matmul(x.data(), t, gate));
  Route r;
  std::vector<double> s(E);
  std::vector<int32_t> order(E);
  for (int i = 0; i < t; ++i) {
    for (int e = 0; e < E; ++e) {
      const double l = logit[size_t(i) * E + e];
      s[e] = std::sqrt(std::max(l, 0.0) + std::log1p(std::exp(-std::fabs(l))));
    }
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a] + bias[a] > s[b] + bias[b]; });
    double sum = 1e-20;
    for (int j = 0; j < k; ++j) sum += s[order[j]];
    for (int j = 0; j < k; ++j) { r.id.push_back(order[j]); r.w.push_back(float(s[order[j]] / sum * route_scale)); }
  }
  return r;
}

// Experts host-stacked as in the plugin ABI: [expert][w1 rows then w3 rows] and [expert][w2 rows]. `base` is the first
// expert resident here; ids outside [base, base + E) are another rank's work. The shared expert may be absent.
struct MoeWeights {
  int H = 0, I = 0, E = 0, base = 0;
  const uint8_t *w13 = nullptr, *w13_scale = nullptr, *w2 = nullptr, *w2_scale = nullptr;  // FP4
  const uint8_t *s13 = nullptr, *s13_scale = nullptr, *s2 = nullptr, *s2_scale = nullptr;  // FP8

  Weight in(int e) const {
    if (e == E) return {Weight::FP8, 2 * I, H, nullptr, s13, s13_scale};
    return {Weight::FP4, 2 * I, H, nullptr, w13 + int64_t(e) * 2 * I * (H / 2), w13_scale + int64_t(e) * 2 * I * (H / 32)};
  }
  Weight out(int e) const {
    if (e == E) return {Weight::FP8, H, I, nullptr, s2, s2_scale};
    return {Weight::FP4, H, I, nullptr, w2 + int64_t(e) * H * (I / 2), w2_scale + int64_t(e) * H * (I / 32)};
  }
};

// y for t tokens, on the two precision paths a kernel may take:
//   staged  the official GPU path: GEMM outputs and the SwiGLU product are rounded to BF16, experts summed in FP32
//   exact   no BF16 stages
struct MoeOut { Vec staged, exact; };
inline MoeOut moe(const MoeWeights& w, const float* x, int t, const int32_t* id, const float* rw, int k, double limit = 10) {
  const int H = w.H, I = w.I;
  MoeOut o{Vec(size_t(t) * H), Vec(size_t(t) * H)};
  std::vector<double> sum(size_t(t) * H);
  const Vec xq = act_round_trip(x, t, H);
  std::vector<std::vector<std::pair<int, float>>> users(w.E + 1);
  for (int i = 0; i < t; ++i) {
    for (int j = 0; j < k; ++j) {
      const int e = id[i * k + j] - w.base;
      if (e >= 0 && e < w.E) users[e].push_back({i, rw[i * k + j]});
    }
    if (w.s13) users[w.E].push_back({i, 1.0f});
  }
  for (int e = 0; e <= w.E; ++e) {  // ascending expert, the shared one last: the official FP32 summation order
    const int n = int(users[e].size());
    if (!n) continue;
    Vec in(size_t(n) * H);
    for (int i = 0; i < n; ++i) std::copy_n(&xq[size_t(users[e][i].first) * H], H, &in[size_t(i) * H]);
    const std::vector<double> d = matmul(in.data(), n, w.in(e));
    Vec h(size_t(2 * n) * I);  // staged rows, then exact rows
    for (int i = 0; i < n; ++i)
      for (int c = 0; c < I; ++c)
        for (int path = 0; path < 2; ++path) {
          double g = d[size_t(i) * 2 * I + c], u = d[size_t(i) * 2 * I + I + c];
          if (path == 0) { g = bf16_round(g); u = bf16_round(u); }
          g = std::min(g, limit);
          const double v = users[e][i].second * (g * sigmoid(g) * std::clamp(u, -limit, limit));
          h[size_t(path * n + i) * I + c] = path == 0 ? bf16_round(v) : float(v);
        }
    const std::vector<double> y = matmul(act_round_trip(h.data(), 2 * n, I).data(), 2 * n, w.out(e));
    for (int i = 0; i < n; ++i)
      for (int c = 0; c < H; ++c) {
        const size_t at = size_t(users[e][i].first) * H + c;
        o.staged[at] += bf16_round(y[size_t(i) * H + c]);
        sum[at] += y[size_t(n + i) * H + c];
      }
  }
  o.exact = to_f32(sum);
  return o;
}

// --------------------------------------------------------------------------------------------------- attention

// One query of h heads over the given KV rows (null = empty slot). Each row is both key and value. The learned per-head
// sink adds exp(sink) to the softmax denominator and nothing to the sum; a query with no row at all gives zero.
inline void sparse_attention(const float* q, int H, int D, const std::vector<const float*>& rows, const float* sink, float* out) {
  std::vector<double> s(rows.size()), acc(D);
  for (int h = 0; h < H; ++h) {
    double top = -1e30, den = 0;
    for (size_t i = 0; i < rows.size(); ++i)
      if (rows[i]) top = std::max(top, s[i] = dot(q + size_t(h) * D, rows[i], D) / std::sqrt(double(D)));
    std::fill(acc.begin(), acc.end(), 0.0);
    for (size_t i = 0; i < rows.size(); ++i) {
      if (!rows[i]) continue;
      const double p = std::exp(s[i] - top);
      den += p;
      const float* v = rows[i];
#pragma omp simd
      for (int d = 0; d < D; ++d) acc[d] += p * v[d];
    }
    den += std::exp(sink[h] - top);
    for (int d = 0; d < D; ++d) out[size_t(h) * D + d] = float(acc[d] / den);
  }
}

// score[n] = sum over heads of relu(q_h . k_n) * w_h, for the n visible keys.
inline std::vector<double> index_scores(const float* q, const float* w, int heads, int dim, const float* keys, int n) {
  std::vector<double> s(n);
  for (int i = 0; i < n; ++i)
    for (int h = 0; h < heads; ++h) s[i] += std::max(dot(q + h * dim, keys + size_t(i) * dim, dim), 0.0) * w[h];
  return s;
}
// The k best positions in ascending order, ties to the lower position.
inline std::vector<int32_t> top_positions(const std::vector<double>& s, int k) {
  std::vector<int32_t> o(s.size());
  std::iota(o.begin(), o.end(), 0);
  if (int(s.size()) > k) {
    std::nth_element(o.begin(), o.begin() + k, o.end(), [&](int a, int b) { return s[a] != s[b] ? s[a] > s[b] : a < b; });
    o.resize(k);
    std::sort(o.begin(), o.end());
  }
  return o;
}

// ------------------------------------------------------------------------------------- a whole attention layer

struct Shape {
  int dim = 5120, heads = 64, head_dim = 512, q_lora = 1280, o_lora = 1024, groups = 8, window = 128;
  int index_heads = 32, index_dim = 128, topk = 512;
  double eps = 1e-20;
};
struct AttnWeights {
  Weight wq_a, wq_b, wkv, wo_a, wo_b;
  const float *q_norm, *kv_norm, *sink;
  // compressor + indexer of a producer layer (ratio 1)
  Weight c_kv, i_q, i_k, i_w;
  const float *c_norm, *k_norm;
};
// What a producer layer keeps for itself and for its consumers: one row per position, stored as the caches store them.
struct SharedKv {
  std::vector<uint8_t> latent, index;
  std::vector<std::vector<int32_t>> topk;  // per query of the current step
};
struct LayerCache { std::vector<uint8_t> window; };

// Producer: layer 20, writes compressed KV and index keys and runs the indexer. Consumer: layer 21, a YoCo reader of the
// producer's rows and top-k. WindowOnly: layers 0 and 1, no compressed KV at all.
enum class Role { WindowOnly, Producer, Consumer };

// Rows [start, start + t) of one sequence; the caches hold every earlier position.
inline Vec attention(const Vec& x, const Shape& s, const AttnWeights& w, Role role, LayerCache& cache, SharedKv& shared, int64_t start) {
  const int t = int(x.size() / s.dim), D = s.head_dim, H = s.heads;
  const Rope rope(role != Role::WindowOnly);
  const Vec qr = rms_norm(linear(x, w.wq_a), w.q_norm, s.q_lora, s.eps);
  Vec q = linear(qr, w.wq_b);
  Vec kv = rms_norm(linear(x, w.wkv), w.kv_norm, D, s.eps);
  const int wb = window_row_bytes(D), lb = latent_row_bytes(D), ib = index_row_bytes(s.index_dim);
  cache.window.resize(size_t(start + t) * wb);
  for (int i = 0; i < t; ++i) {
    for (int h = 0; h < H; ++h) rope.apply(&q[(size_t(i) * H + h) * D], D, start + i);
    rope.apply(&kv[size_t(i) * D], D, start + i);
    uint8_t* r = &cache.window[size_t(start + i) * wb];
    act_quant(&kv[size_t(i) * D], D, r, r + D);
  }
  if (role == Role::Producer) {
    Vec latent = rms_norm(linear(x, w.c_kv), w.c_norm, D, s.eps);  // before RoPE: the index keys come from this form
    Vec k = rms_norm(linear(latent, w.i_k), w.k_norm, s.index_dim, s.eps), iq = linear(qr, w.i_q);
    const Vec iw = to_f32(matmul(x.data(), t, w.i_w));
    shared.latent.resize(size_t(start + t) * lb);
    shared.index.resize(size_t(start + t) * ib);
    for (int i = 0; i < t; ++i) {
      rope.apply(&k[size_t(i) * s.index_dim], s.index_dim, start + i);
      rope.apply(&latent[size_t(i) * D], D, start + i);
      uint8_t *r = &shared.index[size_t(start + i) * ib], *l = &shared.latent[size_t(start + i) * lb];
      index_quant(&k[size_t(i) * s.index_dim], s.index_dim, r, r + s.index_dim / 2);
      latent_quant(&latent[size_t(i) * D], D, l, l + D / 2);
    }
    Vec keys(size_t(start + t) * s.index_dim);
    for (int64_t n = 0; n < start + t; ++n) index_row(&shared.index[size_t(n) * ib], s.index_dim, &keys[size_t(n) * s.index_dim]);
    shared.topk.assign(t, {});
    parallel_for(t, [&](int64_t i) {
      Vec qi(size_t(s.index_heads) * s.index_dim), wi(s.index_heads);
      std::vector<uint8_t> r(ib);
      for (int h = 0; h < s.index_heads; ++h) {
        float* v = &iq[(size_t(i) * s.index_heads + h) * s.index_dim];
        rope.apply(v, s.index_dim, start + i);
        index_quant(v, s.index_dim, r.data(), r.data() + s.index_dim / 2);
        index_row(r.data(), s.index_dim, &qi[size_t(h) * s.index_dim]);
        wi[h] = float(iw[size_t(i) * s.index_heads + h] / std::sqrt(double(s.index_dim) * s.index_heads));
      }
      shared.topk[i] = top_positions(index_scores(qi.data(), wi.data(), s.index_heads, s.index_dim, keys.data(), int(start + i + 1)), s.topk);
    });
  }
  Vec o(size_t(t) * H * D);
  parallel_for(t, [&](int64_t i) {
    const int64_t p = start + i;
    std::vector<int64_t> at;
    for (int64_t n = std::max<int64_t>(0, p - s.window + 1); n <= p; ++n) at.push_back(n);
    const size_t nw = at.size();
    if (role != Role::WindowOnly) at.insert(at.end(), shared.topk[i].begin(), shared.topk[i].end());
    Vec v(at.size() * D);
    std::vector<const float*> rows;
    for (size_t n = 0; n < at.size(); ++n) {
      if (n < nw) window_row(&cache.window[size_t(at[n]) * wb], D, &v[n * D]);
      else latent_row(&shared.latent[size_t(at[n]) * lb], D, &v[n * D]);
      rows.push_back(&v[n * D]);
    }
    float* oi = &o[size_t(i) * H * D];
    sparse_attention(&q[size_t(i) * H * D], H, D, rows, w.sink, oi);
    for (int h = 0; h < H; ++h) rope.apply(oi + size_t(h) * D, D, p, true);
  });
  // Grouped output projection: group g maps its heads (h d / g values) to o_lora values with its own block of wo_a.
  const int G = s.groups, gd = H * D / G;
  const Vec oq = act_round_trip(o.data(), int64_t(t) * G, gd);
  Vec mid(size_t(t) * G * s.o_lora);
  std::vector<double> r(gd);
  for (int g = 0; g < G; ++g)
    for (int m = 0; m < s.o_lora; ++m) {
      w.wo_a.row(g * s.o_lora + m, r.data());
      for (int i = 0; i < t; ++i) mid[(size_t(i) * G + g) * s.o_lora + m] = float(dot(&oq[(size_t(i) * G + g) * gd], r.data(), gd));
    }
  return linear(mid, w.wo_b);
}

struct LayerWeights {
  AttnWeights attn;
  MoeWeights moe;
  Weight gate;
  const float *gate_bias, *attn_norm, *ffn_norm;
  HcWeights hc_attn, hc_ffn;
};

// One decoder layer on the 4-copy stream h [t, 4, dim]. `pre` [t, 4] is the collapse weight handed over by the previous
// block and is replaced by the one for the next block.
inline Vec layer(const Vec& h, Vec& pre, const Shape& s, const LayerWeights& w, Role role, LayerCache& cache, SharedKv& shared, int64_t start) {
  const int d = s.dim, t = int(h.size() / (kHc * d));
  const auto half = [&](const Vec& in, const HcWeights& hw, const float* norm, const std::function<Vec(const Vec&)>& f) {
    std::vector<HcMix> mix(t);
    Vec x(size_t(t) * d), out(in.size());
    for (int i = 0; i < t; ++i) {
      mix[i] = hc_mix(&in[size_t(i) * kHc * d], d, hw, s.eps);
      const double p[kHc] = {pre[i * 4], pre[i * 4 + 1], pre[i * 4 + 2], pre[i * 4 + 3]};
      hc_collapse(&in[size_t(i) * kHc * d], d, p, &x[size_t(i) * d]);
    }
    const Vec y = f(rms_norm(x, norm, d, s.eps));
    for (int i = 0; i < t; ++i) {
      hc_expand(&y[size_t(i) * d], &in[size_t(i) * kHc * d], d, mix[i], &out[size_t(i) * kHc * d]);
      for (int c = 0; c < kHc; ++c) pre[i * 4 + c] = float(mix[i].pre[c]);
    }
    return out;
  };
  const Vec mid = half(h, w.hc_attn, w.attn_norm, [&](const Vec& x) { return attention(x, s, w.attn, role, cache, shared, start); });
  return half(mid, w.hc_ffn, w.ffn_norm, [&](const Vec& x) {
    const Route r = route(x, w.gate, w.gate_bias);
    return moe(w.moe, x.data(), t, r.id.data(), r.w.data(), 6).exact;
  });
}

}  // namespace oracle
