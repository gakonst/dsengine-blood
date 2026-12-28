// The rest of a layer: the mHC + RMSNorm + act_quant step between sublayers, the router with its expert permutation, and
// the dense FP8 GEMMs (wq_a, wq_b, wkv, wo_b).
//
// Batches repeat kTokens distinct tokens. That number is odd, so copies of a token land on every tile position.
#include "../kernels_opt/include/kx_io.h"
#include "harness.h"

namespace {

constexpr int kTokens = 61;

std::vector<int> sizes(const Context& c) {
  const bool quick = c.opt.quick || (!std::strcmp(c.plugin.vt->target, "cpu_emu") && !c.opt.deep);
  if (quick) return {1, 2, 7, 63, 64, 129};
  return {1, 2, 7, 16, 63, 64, 127, 128, 129, 256, 512, 1024, 4096, 8192};
}
std::vector<int> rows_to_check(int T, int limit) {
  std::vector<int> v;
  if (T <= limit) { v.resize(T); std::iota(v.begin(), v.end(), 0); return v; }
  Rng r{uint64_t(T)};
  for (int i = 0; i < limit; ++i) v.push_back(i < 8 ? i : i < 16 ? T - 1 - (i - 8) : r.below(T));
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
  return v;
}
// Whether an E4M3 row is act_quant of some row within tolerance of y. The stream is rounded to BF16 before the norm, so a
// value may cross a rounding boundary of the quantizer; comparing codes with a single quantized reference would punish
// that by a whole E4M3 step, and a loose norm over the row would hide real errors.
bool quantizes(const uint8_t* code, const uint8_t* scale, const Vec& y) {
  const int n = int(y.size());
  const double slack = 0x1p-7 * std::sqrt(oracle::dot(y.data(), y.data(), n) / n);
  for (int b = 0; b < n / 32; ++b) {
    const double top = oracle::amax(&y[size_t(b) * 32], 32), e = slack + 0x1p-7 * top;
    const auto code_for = [](double v) { return oracle::pow2_ceil_code(float(std::max(v, 1e-4) * (1.0 / 448.0))); };
    if (scale[b] < code_for(top - e) || scale[b] > code_for(top + e)) return false;
    const double s = oracle::e8m0(scale[b]);
    const auto q = [&](double v) { return oracle::e4m3(oracle::e4m3_enc(std::clamp(v / s, -448.0, 448.0))); };
    for (int i = b * 32; i < b * 32 + 32; ++i) {
      const double w = 0x1p-7 * std::fabs(y[i]) + slack, got = oracle::e4m3(code[i]);
      if (!(got >= q(y[i] - w) && got <= q(y[i] + w))) return false;
    }
  }
  return true;
}
std::vector<uint16_t> to_bf16(const Vec& v) { std::vector<uint16_t> o; for (const float f : v) o.push_back(oracle::bf16_bits(f)); return o; }
Vec rounded(Vec v) { for (float& f : v) f = oracle::bf16_round(f); return v; }

// ------------------------------------------------------------------------------------------------------------- mHC

void mhc_cases(Context& c) {
  const int H = !std::strcmp(c.plugin.vt->target, "cpu_emu") || c.opt.quick ? 512 : 5120;
  Rng rng(mix(c.opt.seed, 0x10));
  const auto normals = [&](size_t n, double size, double add = 0) { Vec v; for (size_t i = 0; i < n; ++i) v.push_back(float(add + size * rng.normal())); return v; };
  struct Token { Vec s, f, coef; Vec out[2], y[2], next[2]; };
  const Vec fn = normals(size_t(24) * 4 * H, 1 / std::sqrt(4.0 * H)), base = normals(24, 0.3), scale = normals(3, 0.1, 0.7), norm = rounded(normals(H, 0.1, 1));
  std::vector<Token> tok(kTokens);
  for (int i = 0; i < kTokens; ++i) {
    // sizes: ordinary, all zero, so small that eps = 1e-20 matters, large
    const double size = i == 5 ? 0 : i == 6 ? 1e-10 : i == 7 ? 1e4 : i == 8 ? 1e-4 : 1;
    tok[i].s = rounded(normals(size_t(4) * H, size));
    for (int j = 0; j < 4 * H; ++j) if (j / H == 2) tok[i].s[j] = oracle::bf16_round(tok[i].s[j] * 3);  // streams differ in size
    tok[i].f = rounded(normals(H, size));
    for (int j = 0; j < 24; ++j) tok[i].coef.push_back(float(j < 4 ? rng.unit() : j < 8 ? 2 * rng.unit() : 0.05 + 0.4 * rng.unit()));
  }
  oracle::parallel_for(kTokens, [&](int64_t i) {
    Token& t = tok[i];
    oracle::HcMix in;
    for (int j = 0; j < 4; ++j) { in.pre[j] = t.coef[j]; in.post[j] = t.coef[4 + j]; for (int k = 0; k < 4; ++k) in.comb[j][k] = t.coef[8 + j * 4 + k]; }
    for (int fold = 0; fold < 2; ++fold) {
      Vec s = t.s, u(H);
      if (fold) oracle::hc_expand(t.f.data(), t.s.data(), H, in, s.data());
      const oracle::HcMix m = oracle::hc_mix(s.data(), H, {fn.data(), base.data(), scale.data()});
      for (const double v : m.pre) t.next[fold].push_back(float(v));
      for (const double v : m.post) t.next[fold].push_back(float(v));
      for (const auto& r : m.comb) for (const double v : r) t.next[fold].push_back(float(v));
      oracle::hc_collapse(s.data(), H, in.pre, u.data());
      const Vec y = oracle::rms_norm(u, norm.data(), H);
      t.y[fold] = rounded(y);
      t.out[fold] = rounded(s);
    }
  });
  Vec s, f, coef;
  for (const Token& t : tok) { s.insert(s.end(), t.s.begin(), t.s.end()); f.insert(f.end(), t.f.begin(), t.f.end()); coef.insert(coef.end(), t.coef.begin(), t.coef.end()); }

  const auto run = [&](const std::string& name, int T, bool fold, bool in_place, bool ffn, int poison) {
    test(c, "mhc/" + name, 0x1p-7, [&](Report& r) {
      r.T = T;
      const size_t n = size_t(T), h = size_t(H);
      Call k(c);
      k.layer.hidden_size = uint32_t(H);
      k.plan.num_tokens = uint32_t(T);
      const uint64_t stream = k.tiled(to_bf16(s), n * 4 * h * 2), out = in_place ? stream : k.filled(n * 4 * h * 2, 0xff);
      const uint64_t next = k.filled(n * 96, 0xff), x8 = k.filled(n * h, 0xff), sf = k.filled(n * h / 32, 0xff), x16 = k.filled(n * h * 2, 0xff);
      if (poison >= 0) c.mem.fill(stream + size_t(poison) * 4 * h * 2, 0xff, 64);
      k.bind(KX_IO_HC_STREAM, stream, n * 4 * h * 2, DS_DTYPE_BF16);
      if (fold) {
        k.bind(KX_IO_HC_SUBLAYER, k.tiled(to_bf16(f), n * h * 2), n * h * 2, DS_DTYPE_BF16);
        k.bind(KX_IO_HC_STREAM_OUT, out, n * 4 * h * 2, DS_DTYPE_BF16);
      }
      k.bind(KX_IO_HC_COEF_IN, k.tiled(coef, n * 96), n * 96, DS_DTYPE_F32);
      k.bind(KX_IO_HC_COEF_OUT, next, n * 96, DS_DTYPE_F32);
      k.bind(KX_IO_HC_X8, x8, n * h, DS_DTYPE_FP8_E4M3);
      k.bind(KX_IO_HC_X8_SCALE, sf, n * h / 32, DS_DTYPE_UE8M0);
      k.bind(KX_IO_HC_X16, x16, n * h * 2, DS_DTYPE_BF16);
      if (ffn) k.bind(KX_IO_HC_IS_FFN, k.filled(4, 0), 4, DS_DTYPE_I32);
      k.bind(ffn ? DS_TENSOR_HC_FFN_FN : DS_TENSOR_HC_ATTN_FN, k.in(fn), fn.size() * 4, DS_DTYPE_F32);
      k.bind(ffn ? DS_TENSOR_HC_FFN_BASE : DS_TENSOR_HC_ATTN_BASE, k.in(base), 96, DS_DTYPE_F32);
      k.bind(ffn ? DS_TENSOR_HC_FFN_SCALE : DS_TENSOR_HC_ATTN_SCALE, k.in(scale), 12, DS_DTYPE_F32);
      k.bind(ffn ? DS_TENSOR_FFN_NORM : DS_TENSOR_ATTN_NORM, k.in(to_bf16(norm)), h * 2, DS_DTYPE_BF16);
      if (const int32_t rc = k.run(r)) return rc;
      for (const int t : rows_to_check(T, 96)) {
        if (t == poison) continue;
        const Token& u = tok[size_t(t % kTokens)];
        const std::string where = " row " + std::to_string(t) + " token " + std::to_string(t % kTokens);
        const auto compare = [&](const Vec& got, const Vec& want, double tol, const char* what, uint64_t id) {
          const double keep = r.tol;
          r.tol = c.opt.tolerance > 0 ? c.opt.tolerance : tol;
          r.row(got.data(), want.data(), int(want.size()), what + where);
          r.tol = keep;
          c.remember(r, mix(uint64_t(H) << 8 | id << 1 | uint64_t(fold), uint64_t(t % kTokens)), got, what + where);
        };
        if (fold) compare(k.read_bf16(out + size_t(t) * 4 * h * 2, 4 * h), u.out[1], 2e-3, "stream", 1);
        compare(k.read<float>(next + size_t(t) * 96, 24), u.next[fold], 2e-3, "coefficients", 2);
        compare(k.read_bf16(x16 + size_t(t) * h * 2, h), u.y[fold], 0x1p-7, "normed input", 3);
        const auto q = k.read<uint8_t>(x8 + size_t(t) * h, h), qs = k.read<uint8_t>(sf + size_t(t) * h / 32, h / 32);
        r.require(quantizes(q.data(), qs.data(), u.y[fold]), "wrong quantized input at" + where);
      }
      return int32_t(DS_OK);
    });
  };
  for (const int T : sizes(c)) run("fold_T" + std::to_string(T), T, true, false, false, -1);
  run("first_layer_no_sublayer", 65, false, false, false, -1);
  run("in_place_ffn", 100, true, true, true, -1);
  run("nan_token_stays_in_its_row", 70, true, false, false, 11);
}

// ---------------------------------------------------------------------------------------------------------- router

void router_cases(Context& c) {
  const int H = c.plugin.gpu && !c.opt.quick ? 5120 : 512, E = 384, K = 6;
  Rng rng(mix(c.opt.seed, 0x11));
  Vec gate, bias, x;
  for (int i = 0; i < E * H; ++i) gate.push_back(oracle::bf16_round(rng.normal() / std::sqrt(float(H))));
  for (int e = 0; e < E; ++e) bias.push_back(0.2f * rng.normal());
  for (int e = 3; e < E; e += 4) { std::copy_n(&gate[size_t(e - 3) * H], H, &gate[size_t(e) * H]); bias[e] = bias[e - 3]; }  // exact ties
  for (int i = 0; i < kTokens * H; ++i) x.push_back(oracle::bf16_round(rng.normal() * (i / H == 9 ? 30.0f : i / H == 10 ? 0.0f : 1.0f)));
  const oracle::Weight gw{oracle::Weight::F32, E, H, gate.data(), nullptr, nullptr};
  const oracle::Route want = oracle::route(x, gw, bias.data(), K);
  // Biased scores, to tell a wrong choice from two experts FP32 cannot separate.
  const std::vector<double> logit = oracle::matmul(x.data(), kTokens, gw);
  const auto key = [&](int u, int e) { return std::sqrt(std::log1p(std::exp(logit[size_t(u) * E + e]))) + bias[e]; };

  for (const int T : sizes(c))
    test(c, "router/T" + std::to_string(T), 1e-5, [&](Report& r) {
      r.T = T;
      const size_t n = size_t(T), blocks = (n + 127) / 128;
      Call k(c);
      k.layer.hidden_size = uint32_t(H);
      k.plan.num_tokens = uint32_t(T);
      const uint64_t ids = k.plan.moe_expert_ids_ptr = k.filled(n * K * 4, 0x55), w = k.plan.moe_expert_weights_ptr = k.filled(n * K * 4, 0xff);
      const uint64_t rank = k.filled(n * K * 4, 0x55), at = k.filled(blocks * E * 4, 0x55), first = k.filled((E + 1) * 4, 0x55), list = k.filled(n * K * 4, 0x55);
      k.bind(KX_IO_ROUTE_X, k.tiled(to_bf16(x), n * H * 2), n * H * 2, DS_DTYPE_BF16);
      k.bind(DS_TENSOR_MOE_GATE, k.in(to_bf16(gate)), gate.size() * 2, DS_DTYPE_BF16);
      k.bind(DS_TENSOR_MOE_GATE_BIAS, k.in(bias), size_t(E) * 4, DS_DTYPE_F32);
      k.bind(KX_IO_ROUTE_RANK, rank, n * K * 4, DS_DTYPE_I32);
      k.bind(KX_IO_ROUTE_BLOCK_OFF, at, blocks * E * 4, DS_DTYPE_I32);
      k.bind(KX_IO_ROUTE_EXPERT_OFF, first, (E + 1) * 4, DS_DTYPE_I32);
      k.bind(KX_IO_ROUTE_LIST, list, n * K * 4, DS_DTYPE_I32);
      if (const int32_t rc = k.run(r)) return rc;
      const auto gi = k.read<int32_t>(ids, n * K), gr = k.read<int32_t>(rank, n * K), ga = k.read<int32_t>(at, blocks * E), gf = k.read<int32_t>(first, E + 1), gl = k.read<int32_t>(list, n * K);
      const Vec gw2 = k.read<float>(w, n * K);
      std::vector<std::vector<int32_t>> rows(E);
      for (int t = 0; t < T; ++t) {
        const int u = t % kTokens;
        const std::string where = "row " + std::to_string(t) + " token " + std::to_string(u);
        bool sane = true;
        for (int j = 0; j < K; ++j) sane &= gi[size_t(t) * K + j] >= 0 && gi[size_t(t) * K + j] < E;
        if (!sane) { r.fail("expert id out of range at " + where); return int32_t(DS_OK); }
        for (int j = 0; j < K; ++j) {
          const int g = gi[size_t(t) * K + j], o = want.id[size_t(u) * K + j];
          rows[g].push_back(t * 8 + j);
          if (g == o) continue;
          const double gap = std::fabs(key(u, g) - key(u, o));
          if (gap == 0 || gap > 1e-6) r.fail("wrong expert at " + where);
          ++r.near_ties;
        }
        if (t < 2 * kTokens || t >= T - kTokens) r.row(&gw2[size_t(t) * K], &want.w[size_t(u) * K], K, "weights " + where);
        c.remember(r, mix(uint64_t(H), uint64_t(u)), Vec(&gw2[size_t(t) * K], &gw2[size_t(t) * K] + K), where);
      }
      // The permutation: rows sorted by (expert, token), described three ways.
      int32_t row = 0;
      for (int e = 0; e < E; ++e) {
        r.require(gf[e] == row, "wrong first row of expert " + std::to_string(e));
        for (const int32_t tj : rows[e]) {
          const size_t t = size_t(tj / 8), i = t * K + size_t(tj % 8);
          r.require(ga[t / 128 * E + e] + gr[i] == row, "wrong rank of token " + std::to_string(t));
          r.require(gl[size_t(row)] == tj, "wrong routed-row list");
          ++row;
        }
      }
      r.require(gf[E] == row, "wrong number of routed rows");
      return int32_t(DS_OK);
    });
}

// ------------------------------------------------------------------------------------------------------- dense FP8

void dense_cases(Context& c) {
  struct Shape { const char* name; int M, K; };
  const bool full = c.plugin.gpu || (std::strcmp(c.plugin.vt->target, "cpu_emu") && !c.opt.quick);
  const std::vector<Shape> shapes = full ? std::vector<Shape>{{"wq_a", 1280, 5120}, {"wq_b", 32768, 1280}, {"wkv", 512, 5120}, {"wo_b", 5120, 8192}}
                                         : std::vector<Shape>{{"small", 256, 512}, {"wide", 1024, 256}};
  for (const Shape& s : shapes) {
    const size_t mark = c.mem.mark();
    Rng rng(mix(c.opt.seed, uint64_t(s.M) << 32 | uint64_t(s.K)));
    std::vector<uint8_t> w(size_t(s.M) * s.K), ws(size_t(s.M / 32) * (s.K / 32)), x8(size_t(kTokens) * s.K), xs(size_t(kTokens) * s.K / 32);
    rng.bytes(w.data(), w.size());
    for (uint8_t& v : w) if ((v & 127) == 127) v ^= 1;
    for (uint8_t& v : ws) v = uint8_t(127 - 8 - rng.below(3));
    Vec x(size_t(kTokens) * s.K);
    for (size_t i = 0; i < x.size(); ++i) x[i] = rng.normal() * (i / s.K == 4 ? 1e4f : i / s.K == 5 ? 0.0f : 1.0f);
    for (int t = 0; t < kTokens; ++t) oracle::act_quant(&x[size_t(t) * s.K], s.K, &x8[size_t(t) * s.K], &xs[size_t(t) * s.K / 32]);
    const Vec y = rounded(oracle::linear(x, {oracle::Weight::FP8, s.M, s.K, nullptr, w.data(), ws.data()}));
    const uint64_t dw = c.mem.take(w.size()), dws = c.mem.take(ws.size());
    c.mem.upload(dw, w.data(), w.size());
    c.mem.upload(dws, ws.data(), ws.size());
    std::vector<int> list = sizes(c);
    if (!c.plugin.gpu) list = {1, 2, 64, 129};
    for (const int T : list)
      test(c, std::string("dense/") + s.name + "_T" + std::to_string(T), 1.5e-3, [&](Report& r) {
        r.T = T;
        const size_t n = size_t(T);
        Call k(c);
        k.plan.num_tokens = uint32_t(T);
        const uint64_t out = k.filled(n * s.M * 2, 0xff);
        k.bind(KX_IO_DENSE_X8, k.tiled(x8, n * s.K), n * s.K, DS_DTYPE_FP8_E4M3, uint32_t(s.K));
        k.bind(KX_IO_DENSE_X8_SCALE, k.tiled(xs, n * s.K / 32), n * s.K / 32, DS_DTYPE_UE8M0, uint32_t(s.K / 32));
        k.bind(KX_IO_DENSE_W, dw, w.size(), DS_DTYPE_FP8_E4M3, uint32_t(s.K));
        k.bind(KX_IO_DENSE_W_SCALE, dws, ws.size(), DS_DTYPE_UE8M0, uint32_t(s.K / 32));
        k.bind(KX_IO_DENSE_Y, out, n * s.M * 2, DS_DTYPE_BF16, uint32_t(s.M * 2));
        if (const int32_t rc = k.run(r)) return rc;
        for (const int t : rows_to_check(T, 96)) {
          const int u = t % kTokens;
          const std::string where = "row " + std::to_string(t) + " token " + std::to_string(u);
          const Vec got = k.read_bf16(out + size_t(t) * s.M * 2, size_t(s.M));
          r.row(got.data(), &y[size_t(u) * s.M], s.M, where);
          c.remember(r, mix(uint64_t(s.M) << 32 | uint64_t(s.K), uint64_t(u)), got, where);
        }
        return int32_t(DS_OK);
      });
    c.mem.release(mark);
  }
}

}  // namespace

bool layer_cases(Context& c) {
  switch (c.plugin.vt->kind) {
    case KX_KERNEL_MHC_NORM_QUANT: mhc_cases(c); return true;
    case KX_KERNEL_ROUTER_PERMUTE: router_cases(c); return true;
    case KX_KERNEL_DENSE_FP8: dense_cases(c); return true;
  }
  return false;
}
