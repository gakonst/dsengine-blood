// Checks the oracle itself, from properties that do not depend on any implementation. Also writes the vectors that the
// Blood package next door is tested with:  selftest --blood-vectors > blood/vectors.blood
#include <chrono>
#include <cstdio>
#include <random>
#include <string>

#include "oracle.h"

using namespace oracle;

namespace {
int g_checks = 0, g_bad = 0;
void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) { ++g_bad; std::printf("{\"selftest\":\"FAIL\",\"what\":\"%s\"}\n", what.c_str()); }
}
std::mt19937 g_rng(1214);
float normal() { static std::normal_distribution<float> d; return d(g_rng); }
Vec normals(size_t n, double size = 1) { Vec v(n); for (float& x : v) x = float(normal() * size); return v; }

void formats() {
  for (int c = 0; c < 256; ++c) {
    if ((c & 127) == 127) { check(std::isnan(e4m3(uint8_t(c))), "E4M3 NaN codes"); continue; }
    check(e4m3_enc(e4m3(uint8_t(c))) == c, "E4M3 round trip of code " + std::to_string(c));
    if (c < 16) check(e2m1_enc(e2m1(uint8_t(c))) == c, "E2M1 round trip of code " + std::to_string(c));
  }
  check(e4m3(0x7e) == 448 && e4m3(1) == 1.0 / 512 && e4m3(8) == 1.0 / 64 && e4m3(0x38) == 1, "E4M3 landmarks");
  check(e8m0(0) == std::ldexp(1.0, -127) && e8m0(127) == 1 && e8m0(254) == std::ldexp(1.0, 127) && std::isnan(e8m0(255)), "E8M0 landmarks");
  const auto neighbours = [](int n, double (*dec)(uint8_t), uint8_t (*enc)(double), const char* name) {
    for (int c = 0; c + 1 < n; ++c) {
      const double a = dec(uint8_t(c)), b = dec(uint8_t(c + 1)), mid = (a + b) / 2;
      check(b > a, std::string(name) + " codes ascend");
      check(enc(mid) == c + (c & 1), std::string(name) + " ties go to the even code");
      check(enc(std::nextafter(mid, 0)) == c && enc(std::nextafter(mid, 1e9)) == c + 1, std::string(name) + " rounds to nearest");
      check(dec(enc(-mid)) == -dec(enc(mid)), std::string(name) + " is symmetric");
    }
  };
  neighbours(127, e4m3, e4m3_enc, "E4M3");
  neighbours(8, e2m1, e2m1_enc, "E2M1");
  check(e4m3_enc(1e9) == 0x7e && e2m1_enc(-1e9) == 15, "saturation");
  bool ok = true;
  for (int b = 0; b < 65536; ++b) if (((b >> 7) & 255) != 255) ok &= bf16_bits(bf16_value(uint16_t(b))) == b;
  check(ok, "BF16 round trip");
  check(bf16_round(1 + 1.0 / 256) == 1 && bf16_round(1 + 3.0 / 256) == 1 + 4.0 / 256, "BF16 ties go to even");
  for (int e = -120; e < 127; ++e) {
    const float p = std::ldexp(1.0f, e);
    check(pow2_ceil_code(p) == e + 127 && pow2_ceil_code(std::nextafter(p, INFINITY)) == e + 128, "power-of-two scale");
  }
  // Quantizers: error within half a step of the block's peak, and a second pass changes nothing.
  for (int trial = 0; trial < 200; ++trial) {
    const Vec x = normals(64, std::pow(10.0, trial % 9 - 4));
    uint8_t r[66], again[66];
    float y[64], z[64];
    act_quant(x.data(), 64, r, r + 64);
    window_row(r, 64, y);
    act_quant(y, 64, again, again + 64);
    window_row(again, 64, z);
    bool close = true, stable = true;
    for (int i = 0; i < 64; ++i) { close &= std::fabs(x[i] - y[i]) <= std::max(amax(&x[i / 32 * 32], 32), 1e-4f) / 16; stable &= y[i] == z[i]; }
    check(close && stable, "act_quant error and fixed point");
    index_quant(x.data(), 64, r, r + 32);
    index_row(r, 64, y);
    close = true;
    for (int i = 0; i < 64; ++i) close &= std::fabs(x[i] - y[i]) <= amax(&x[i / 32 * 32], 32) / 3;
    check(close, "index_quant error");
  }
  const Vec zero(32);
  uint8_t r[33];
  act_quant(zero.data(), 32, r, r + 32);
  check(e8m0(r[32]) == std::ldexp(1.0, -22) && r[0] == 0, "act_quant floor");
}

void small_ops() {
  // GEMM through packed weights equals the plain triple loop.
  std::vector<uint8_t> w4(32 * 32), s4(32 * 2), w8(64 * 64), s8(4);
  for (uint8_t& v : w4) v = uint8_t(g_rng());
  for (uint8_t& v : s4) v = uint8_t(120 + g_rng() % 10);
  for (uint8_t& v : w8) { v = uint8_t(g_rng()); if ((v & 127) == 127) v = 0; }
  for (uint8_t& v : s8) v = uint8_t(110 + g_rng() % 10);
  const Vec x = normals(3 * 64);
  const auto y4 = matmul(x.data(), 3, {Weight::FP4, 32, 64, nullptr, w4.data(), s4.data()}), y8 = matmul(x.data(), 3, {Weight::FP8, 64, 64, nullptr, w8.data(), s8.data()});
  bool ok = true;
  for (int t = 0; t < 3; ++t) {
    for (int m = 0; m < 32; ++m) { double s = 0; for (int k = 0; k < 64; ++k) s += x[t * 64 + k] * nibble(&w4[m * 32], k) * e8m0(s4[m * 2 + k / 32]); ok &= std::fabs(s - y4[t * 32 + m]) < 1e-9 * (1 + std::fabs(s)); }
    for (int m = 0; m < 64; ++m) { double s = 0; for (int k = 0; k < 64; ++k) s += x[t * 64 + k] * e4m3(w8[m * 64 + k]) * e8m0(s8[m / 32 * 2 + k / 32]); ok &= std::fabs(s - y8[t * 64 + m]) < 1e-9 * (1 + std::fabs(s)); }
  }
  check(ok, "FP4 and FP8 GEMM against the plain loop");

  const Vec ones(64, 1.0f), n = rms_norm(normals(64, 1e-8), ones.data(), 64);
  check(std::fabs(dot(n.data(), n.data(), 64) / 64 - 1) < 1e-3, "RMSNorm still normalizes inputs of 1e-8: eps is 1e-20, not 1e-6");
  for (const bool compressing : {false, true}) {
    const Rope rope(compressing);
    Vec v = normals(96), u = v;
    rope.apply(u.data(), 96, 70001);
    check(std::equal(v.begin(), v.begin() + 32, u.begin()) && u[40] != v[40], "RoPE turns only the last 64 dims");
    check(std::fabs(dot(u.data(), u.data(), 96) - dot(v.data(), v.data(), 96)) < 1e-3, "RoPE keeps the norm");
    rope.apply(u.data(), 96, 70001, true);
    double e = 0;
    for (int i = 0; i < 96; ++i) e = std::max(e, double(std::fabs(u[i] - v[i])));
    check(e < 1e-5, "inverse RoPE");
  }

  const int d = 16;
  const Vec fn = normals(24 * 4 * d, 0.1), base = normals(24, 0.1), scale = {0.5f, 0.5f, 1.0f}, h = normals(4 * d);
  const HcMix m = hc_mix(h.data(), d, {fn.data(), base.data(), scale.data()});
  for (int i = 0; i < 4; ++i) {
    double row = 0, col = 0;
    for (int j = 0; j < 4; ++j) { row += m.comb[i][j]; col += m.comb[j][i]; }
    check(std::fabs(row - 1) < 1e-4 && std::fabs(col - 1) < 1e-4, "Sinkhorn mix is doubly stochastic");
    check(m.pre[i] > 0 && m.pre[i] < 1.001 && m.post[i] > 0 && m.post[i] < 2, "hyper-connection weights in range");
  }

  // Routing: the bias chooses, the unbiased scores weigh, ties go to the lower expert.
  Vec gate(384 * 32, 0.0f), bias(384, 0.0f);
  bias[200] = 5;
  const Route r = route(Vec(32, 1.0f), {Weight::F32, 384, 32, gate.data()}, bias.data());
  check(r.id == std::vector<int32_t>({200, 0, 1, 2, 3, 4}), "noaux_tc bias selects, ties to the lower expert");
  double sum = 0;
  for (const float v : r.w) sum += v;
  check(std::fabs(sum - 1.5) < 1e-6 && std::fabs(r.w[0] - 0.25) < 1e-6, "routing weights ignore the bias and sum to 1.5");

  const Vec q = normals(2 * 32), kv = normals(3 * 32), low = {-1e9f, -1e9f}, high = {60.0f, 60.0f};
  Vec o(64);
  sparse_attention(q.data(), 2, 32, {nullptr, &kv[32], nullptr}, low.data(), o.data());
  check(std::equal(o.begin(), o.begin() + 32, &kv[32]) && std::equal(o.begin() + 32, o.end(), &kv[32]), "one row and no sink returns the row");
  sparse_attention(q.data(), 2, 32, {&kv[0], &kv[32]}, high.data(), o.data());
  check(amax(o.data(), 64) < 1e-12, "a dominant sink returns zero");
  sparse_attention(q.data(), 2, 32, {nullptr, nullptr}, low.data(), o.data());
  check(amax(o.data(), 64) == 0, "no row returns zero");
  check(top_positions({1, 3, 3, 0, 3}, 2) == std::vector<int32_t>({1, 2}), "top-k ties go to the lower position");
}

// Whole layers 20 and 21 at small width: feeding a sequence at once, in chunks, or token by token gives the same bits.
struct Model {
  Shape s;
  std::vector<std::vector<uint8_t>> bytes;
  std::vector<Vec> floats;
  LayerWeights w;

  Weight packed(Weight::Kind kind, int n, int k) {
    std::vector<uint8_t> q(size_t(n) * (kind == Weight::FP8 ? k : k / 2)), sc(size_t(kind == Weight::FP8 ? n / 32 : n) * (k / 32));
    for (uint8_t& v : q) { v = uint8_t(g_rng()); if (kind == Weight::FP8 && (v & 127) == 127) v = 1; }
    const double rms = kind == Weight::FP8 ? 110 : 2.9;
    for (uint8_t& v : sc) v = uint8_t(127 + std::lround(std::log2(1.5 / (rms * std::sqrt(k)))) - int(g_rng() % 2));
    bytes.push_back(std::move(q));
    bytes.push_back(std::move(sc));
    return {kind, n, k, nullptr, bytes[bytes.size() - 2].data(), bytes.back().data()};
  }
  const float* plain(size_t n, double size, double add = 0) { floats.push_back(normals(n, size)); for (float& v : floats.back()) v += float(add); return floats.back().data(); }
  Weight dense(int n, int k) { return {Weight::F32, n, k, plain(size_t(n) * k, 1 / std::sqrt(k))}; }

  Model() {
    s.dim = 64; s.heads = 4; s.head_dim = 128; s.q_lora = 64; s.o_lora = 32; s.groups = 2; s.index_heads = 4; s.index_dim = 64; s.topk = 40;
    AttnWeights& a = w.attn;
    a.wq_a = packed(Weight::FP8, 64, 64); a.wq_b = packed(Weight::FP8, 512, 64); a.wkv = packed(Weight::FP8, 128, 64);
    a.wo_a = dense(64, 256); a.wo_b = packed(Weight::FP8, 64, 64);
    a.q_norm = plain(64, 0.1, 1); a.kv_norm = plain(128, 0.1, 1); a.sink = plain(4, 0.5);
    a.c_kv = dense(128, 64); a.i_k = dense(64, 128); a.i_q = packed(Weight::FP8, 256, 64); a.i_w = dense(4, 64);
    a.c_norm = plain(128, 0.1, 1); a.k_norm = plain(64, 0.1, 1);
    const int E = 16, I = 32, H = 64;
    MoeWeights& m = w.moe;
    const Weight in = packed(Weight::FP4, E * 2 * I, H), out = packed(Weight::FP4, E * H, I), si = packed(Weight::FP8, 2 * I, H), so = packed(Weight::FP8, H, I);
    m = {H, I, E, 0, in.q, in.scale, out.q, out.scale, si.q, si.scale, so.q, so.scale};
    w.gate = dense(E, H);
    w.gate_bias = plain(E, 0.1); w.attn_norm = plain(H, 0.1, 1); w.ffn_norm = plain(H, 0.1, 1);
    w.hc_attn = {plain(24 * 4 * H, 0.06), plain(24, 0.1), plain(3, 0.1, 0.5)};
    w.hc_ffn = {plain(24 * 4 * H, 0.06), plain(24, 0.1), plain(3, 0.1, 0.5)};
  }
  Vec run(const Vec& h, const std::vector<int>& chunks) const {
    LayerCache c20, c21;
    SharedKv shared;
    Vec out;
    int at = 0;
    const size_t row = size_t(kHc) * s.dim;
    for (const int n : chunks) {
      Vec pre;
      for (int i = 0; i < n; ++i) for (const float v : {0.4f, 0.3f, 0.2f, 0.1f}) pre.push_back(v);
      Vec x(&h[at * row], &h[at * row] + n * row);
      x = layer(x, pre, s, w, Role::Producer, c20, shared, at);
      x = layer(x, pre, s, w, Role::Consumer, c21, shared, at);
      out.insert(out.end(), x.begin(), x.end());
      at += n;
    }
    return out;
  }
};
void layers() {
  const Model m;
  const int T = 150;
  const Vec h = normals(size_t(T) * kHc * m.s.dim);
  std::vector<int> decode = {100, 27};
  while (std::accumulate(decode.begin(), decode.end(), 0) < T) decode.push_back(1);
  const Vec all = m.run(h, {T});
  check(all == m.run(h, decode), "layers 20 and 21: prefill equals decode across the window edge");
  check(all == m.run(h, {1, 126, 2, 21}), "layers 20 and 21: chunking does not matter");
  Vec far = h;
  far[5] += 1;  // token 0 leaves the window at 128 but stays reachable through the compressed rows
  const Vec moved = m.run(far, {T});
  check(!std::equal(all.begin(), all.begin() + kHc * m.s.dim, moved.begin()), "a changed token changes its own output");
  bool finite = true;
  for (const float v : all) finite &= std::isfinite(v);
  check(finite, "layer output is finite");
}

// ---------------------------------------------------------------------------------------------------- Blood vectors

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
template <class T> void array(const char* name, const char* type, const std::vector<T>& v) {
  std::printf("\npub const %s: [%s; %zu] = [", name, type, v.size());
  for (size_t i = 0; i < v.size(); ++i) std::printf("%s%lld,", i % 12 ? " " : "\n    ", (long long)v[i]);
  std::printf("\n]\n");
}
std::vector<uint32_t> bit_list(const Vec& v) { std::vector<uint32_t> o; for (const float f : v) o.push_back(bits(f)); return o; }
void blood_vectors() {
  std::printf("/// Written by `selftest --blood-vectors` (make vectors). Do not edit.\n/// f32 values are stored as their bits.\nnamespace dsverify.vectors\n");
  Vec v8, v4, x = normals(64);
  for (int c = 0; c < 256; ++c) v8.push_back((c & 127) == 127 ? 0.0f : float(e4m3(uint8_t(c))));
  for (int c = 0; c < 16; ++c) v4.push_back(float(e2m1(uint8_t(c))));
  array("E4M3_BITS", "u32", bit_list(v8));
  array("E2M1_BITS", "u32", bit_list(v4));
  for (int i = 0; i < 32; ++i) x[i] = i % 2 ? 1.0625f * 0.25f : -std::ldexp(1.0f, i - 25);  // ties, and many binades
  x[0] = 100;
  uint8_t code[64], scale[2];
  act_quant(x.data(), 64, code, scale);
  array("ACT_X_BITS", "u32", bit_list(x));
  array("ACT_CODES", "u8", std::vector<int>(code, code + 64));
  array("ACT_SCALES", "u8", std::vector<int>(scale, scale + 2));
  const Vec eye = [] { Vec e(16 * 16); for (int i = 0; i < 16; ++i) e[i * 17] = 1; return e; }(), logit = normals(16, 2), bias = normals(16, 0.3);
  const Route r = route(logit, {Weight::F32, 16, 16, eye.data()}, bias.data());
  array("GATE_LOGIT_BITS", "u32", bit_list(logit));
  array("GATE_BIAS_BITS", "u32", bit_list(bias));
  array("GATE_IDS", "u32", r.id);
  array("GATE_WEIGHT_BITS", "u32", bit_list(r.w));
  const Vec q = normals(16), kv = normals(5 * 16), sink = {0.75f};
  Vec o(16);
  sparse_attention(q.data(), 1, 16, {&kv[0], &kv[16], nullptr, &kv[48], &kv[64]}, sink.data(), o.data());
  array("ATTN_Q_BITS", "u32", bit_list(q));
  array("ATTN_KV_BITS", "u32", bit_list(kv));
  array("ATTN_SINK_BITS", "u32", bit_list(sink));
  array("ATTN_OUT_BITS", "u32", bit_list(o));
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "--blood-vectors") { blood_vectors(); return 0; }
  const auto t0 = std::chrono::steady_clock::now();
  formats();
  small_ops();
  layers();
  std::printf("{\"selftest\":\"%s\",\"checks\":%d,\"failed\":%d,\"wall_ms\":%.0f}\n", g_bad ? "FAIL" : "PASS", g_checks, g_bad,
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  return g_bad != 0;
}
