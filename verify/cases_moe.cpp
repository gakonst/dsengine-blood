// Grouped MXFP4 MoE: 384 routed experts (top-6) plus the FP8 shared expert.
//
// A few dozen distinct tokens are checked against the FP64 oracle. A batch of any size is a shuffle of copies of them, so
// every row of T = 8192 has an exact expectation, whatever tile, group or neighbour it landed on. Experts no token uses
// have NaN scales: a kernel that touches one shows it.
#include "harness.h"

namespace {

struct Token { Vec x, w, staged, exact; std::vector<int32_t> id; bool ready = false, poison = false; };

struct Bench {
  std::string tag;
  oracle::MoeWeights w;
  std::vector<uint8_t> data[8];
  uint64_t dev[8];
  std::vector<Token> tokens;
  int general = 0, hot = 0;  // tokens [0, general) are varied, [general, general + hot) all pick the same experts
};
constexpr uint32_t kKinds[8] = {DS_TENSOR_MOE_W13, DS_TENSOR_MOE_W13_SCALE, DS_TENSOR_MOE_W2, DS_TENSOR_MOE_W2_SCALE,
                                DS_IO_MOE_SHARED_W13, DS_IO_MOE_SHARED_W13_SCALE, DS_IO_MOE_SHARED_W2, DS_IO_MOE_SHARED_W2_SCALE};
constexpr uint32_t kTypes[8] = {DS_DTYPE_FP4_E2M1_X2, DS_DTYPE_UE8M0, DS_DTYPE_FP4_E2M1_X2, DS_DTYPE_UE8M0,
                                DS_DTYPE_FP8_E4M3, DS_DTYPE_UE8M0, DS_DTYPE_FP8_E4M3, DS_DTYPE_UE8M0};

// E experts resident of 384, from `base`. A few have extreme scales.
Bench make_bench(Context& c, const std::string& tag, int H, int I, int E, int base, bool shared) {
  Bench b;
  b.tag = tag;
  b.w.H = H; b.w.I = I; b.w.E = E; b.w.base = base;
  const uint64_t seed = mix(c.opt.seed, uint64_t(H) << 32 | uint64_t(E) << 16 | uint64_t(base));
  Rng rng(seed);
  const size_t in = size_t(2 * I) * H, out = size_t(H) * I;
  const size_t bytes[8] = {E * in / 2, E * in / 32, E * out / 2, E * out / 32, in, in / 1024, out, out / 1024};
  for (int k = 0; k < 8; ++k) if (k < 4 || shared) b.data[k].resize(bytes[k]);
  // Uniform random codes have an rms near 2.9 (E2M1) and 110 (E4M3); scales bring W x to a spread that hits the clamps.
  const auto scale = [](double rms, int n) { return 127 + int(std::lround(std::log2(2.0 / (rms * std::sqrt(double(n)))))); };
  oracle::parallel_for(E, [&](int64_t e) {
    Rng r(mix(seed, uint64_t(e)));
    r.bytes(&b.data[0][e * in / 2], in / 2);
    r.bytes(&b.data[2][e * out / 2], out / 2);
    for (size_t i = 0; i < in / 32; ++i) b.data[1][e * in / 32 + i] = uint8_t(scale(2.9, H) - r.below(2));
    for (size_t i = 0; i < out / 32; ++i) b.data[3][e * out / 32 + i] = uint8_t(scale(2.9, I) - r.below(2));
  });
  if (shared) {
    for (int k : {4, 6}) {
      rng.bytes(b.data[k].data(), bytes[k]);
      for (uint8_t& v : b.data[k]) if ((v & 0x7f) == 0x7f) v ^= 1;
    }
    for (uint8_t& v : b.data[5]) v = uint8_t(scale(110, H) - rng.below(2));
    for (uint8_t& v : b.data[7]) v = uint8_t(scale(110, I) - rng.below(2));
  }

  // Tokens. Only the first `warm` experts of a shuffle are ever used.
  const std::vector<int> order = shuffled<int>(E, rng);
  const int warm = std::max(std::min(E, 8), E / 4);
  const int zero = order[0], huge = order[1], loud = order[2];
  const auto spread = [&](size_t which, int e, size_t n, int code) { std::fill_n(&b.data[which][size_t(e) * n], n, uint8_t(code)); };
  spread(1, zero, in / 32, 0);     // 2^-127 everywhere: contributes nothing measurable, must not turn into NaN
  spread(1, huge, in / 32, 252);   // 2^125, the largest whose weights (6 x 2^125) are finite in FP32; for a tiny token only
  spread(3, loud, out / 32, 180);  // 2^53 on the way out
  for (int i = warm; i < E; ++i) { spread(1, order[i], in / 32, 255); spread(3, order[i], out / 32, 255); }

  const auto pick = [&](std::vector<int> first) {  // six distinct experts, global ids
    for (const int e : shuffled<int>(warm, rng)) {
      const int x = order[e];
      if (int(first.size()) == 6) break;
      if (x != huge && x != loud && std::find(first.begin(), first.end(), x) == first.end()) first.push_back(x);
    }
    std::vector<int32_t> id;
    for (const int e : first) id.push_back(e + base);
    for (int i = 5; i > 0; --i) std::swap(id[i], id[rng.below(i + 1)]);
    return id;
  };
  const auto token = [&](std::vector<int32_t> id, float size) {
    Token t;
    t.id = std::move(id);
    double sum = 0;
    for (int j = 0; j < 6; ++j) { t.w.push_back(float(0.2 + rng.unit())); sum += t.w.back(); }
    for (float& v : t.w) v = float(v / sum * 1.5);
    for (int i = 0; i < H; ++i) t.x.push_back(oracle::bf16_round(rng.normal() * size));
    return t;
  };
  for (int i = 0; i < 20; ++i) b.tokens.push_back(token(pick({}), i % 5 == 4 ? 8.0f : 1.0f));
  b.tokens.push_back(token(pick({}), 0.0f));         // all zero
  b.tokens.push_back(token(pick({}), 1e-39f));       // BF16 subnormals
  b.tokens.push_back(token(pick({}), 1e30f));        // near the top of the range
  b.tokens.push_back(token(pick({zero}), 1.0f));
  b.tokens.push_back(token(pick({huge}), 1e-9f));
  b.tokens.push_back(token(pick({loud}), 1.0f));
  if (E < 384) {  // experts of other ranks: only some, or none, of the six are resident
    for (const int keep : {3, 1, 0}) {
      Token t = token(pick({}), 1.0f);
      for (int j = keep; j < 6; ++j) t.id[j] = (base + E + j) % 384;
      b.tokens.push_back(t);
    }
  }
  b.general = int(b.tokens.size());
  const std::vector<int32_t> same = pick({});
  for (int i = 0; i < 8; ++i) b.tokens.push_back(token(same, 1.0f));
  b.hot = 8;
  for (const float bad : {NAN, INFINITY}) {
    Token t = token(same, 1.0f);
    t.x[17] = bad;
    t.poison = true;
    b.tokens.push_back(t);
  }

  const uint8_t** field[8] = {&b.w.w13, &b.w.w13_scale, &b.w.w2, &b.w.w2_scale, &b.w.s13, &b.w.s13_scale, &b.w.s2, &b.w.s2_scale};
  for (int k = 0; k < 8; ++k) {
    if (b.data[k].empty()) continue;
    *field[k] = b.data[k].data();
    b.dev[k] = c.mem.take(b.data[k].size());
    c.mem.upload(b.dev[k], b.data[k].data(), b.data[k].size());
  }
  return b;
}

// Fills in the expectation of every token of `which` that has none yet.
void expect(Bench& b, const std::vector<int>& which) {
  std::vector<int> todo;
  for (const int u : which) if (!b.tokens[u].ready && !b.tokens[u].poison) { b.tokens[u].ready = true; todo.push_back(u); }
  if (todo.empty()) return;
  Vec x, w;
  std::vector<int32_t> id;
  for (const int u : todo) {
    const Token& t = b.tokens[u];
    x.insert(x.end(), t.x.begin(), t.x.end());
    w.insert(w.end(), t.w.begin(), t.w.end());
    id.insert(id.end(), t.id.begin(), t.id.end());
  }
  const oracle::MoeOut o = oracle::moe(b.w, x.data(), int(todo.size()), id.data(), w.data(), 6);
  const size_t H = size_t(b.w.H);
  for (size_t i = 0; i < todo.size(); ++i) {
    b.tokens[todo[i]].staged.assign(&o.staged[i * H], &o.staged[i * H] + H);
    b.tokens[todo[i]].exact.assign(&o.exact[i * H], &o.exact[i * H] + H);
  }
}

void bind_common(Call& k, const Bench& b, int T) {
  k.layer.hidden_size = uint32_t(b.w.H);
  k.layer.moe_inter = uint32_t(b.w.I);
  k.layer.expert_base = uint32_t(b.w.base);
  k.plan.phase = T > 512 ? DS_PHASE_PREFILL : DS_PHASE_DECODE;
  k.plan.num_tokens = uint32_t(T);
  k.plan.num_seqs = 1;
  k.plan.cuda_graph_key = uint64_t(k.plan.phase) << 56 | uint64_t(T);
  for (int i = 0; i < 8; ++i) if (!b.data[i].empty()) k.bind(kKinds[i], b.dev[i], b.data[i].size(), kTypes[i]);
}

// Row t of the batch is a copy of token which[t].
void batch(Context& c, Bench& b, const std::string& name, const std::vector<int>& which, double tol) {
  test(c, "moe/" + b.tag + "/" + name, tol, [&](Report& r) {
    const int T = int(which.size()), H = b.w.H;
    r.T = T;
    expect(b, which);
    std::vector<uint16_t> x(size_t(T) * H);
    std::vector<int32_t> id(size_t(T) * 6);
    Vec w(size_t(T) * 6);
    oracle::parallel_for(T, [&](int64_t t) {
      const Token& u = b.tokens[which[t]];
      for (int i = 0; i < H; ++i) x[size_t(t) * H + i] = oracle::bf16_bits(u.x[i]);
      std::copy_n(u.id.begin(), 6, &id[size_t(t) * 6]);
      std::copy_n(u.w.begin(), 6, &w[size_t(t) * 6]);
    });
    Call k(c);
    bind_common(k, b, T);
    k.plan.moe_expert_ids_ptr = k.in(id);
    k.plan.moe_expert_weights_ptr = k.in(w);
    k.bind(DS_IO_MOE_X, k.in(x), x.size() * 2, DS_DTYPE_BF16, uint32_t(H * 2));
    const uint64_t y = k.filled(size_t(T) * H * 4, 0xff);
    k.bind(DS_IO_MOE_Y, y, size_t(T) * H * 4, DS_DTYPE_F32, uint32_t(H * 4));
    if (const int32_t rc = k.run(r)) return rc;
    const Vec got = k.read<float>(y, size_t(T) * H);

    // Compare each distinct token once; its other copies must be bit-identical, or are compared one by one.
    std::map<int, int> first;
    std::vector<char> same(T);
    for (int t = 0; t < T; ++t) first.emplace(which[t], t);
    oracle::parallel_for(T, [&](int64_t t) { same[t] = !std::memcmp(&got[size_t(t) * H], &got[size_t(first.at(which[t])) * H], size_t(H) * 4); });
    Report staged = r, exact = r;
    size_t copies = 0;
    for (int t = 0; t < T; ++t) {
      const Token& u = b.tokens[which[t]];
      if (u.poison) continue;
      const bool lead = first.at(which[t]) == t;
      if (!lead && same[t]) { ++copies; continue; }
      const float* g = &got[size_t(t) * H];
      const std::string where = "token " + std::to_string(which[t]) + " row " + std::to_string(t);
      staged.row(g, u.staged.data(), H, where);
      exact.row(g, u.exact.data(), H, where);
      if (staged.why.empty() || exact.why.empty()) c.remember(r, mix(std::hash<std::string>()(b.tag), uint64_t(which[t])), Vec(g, g + H), where);
    }
    Report& best = !staged.why.empty() == !exact.why.empty() ? (staged.rel_l2 <= exact.rel_l2 ? staged : exact) : staged.why.empty() ? staged : exact;
    best.path = &best == &staged ? "bf16_staged" : "fp32";
    best.rows += copies;
    best.batch_rows = r.batch_rows + copies;
    best.batch_diff_rows = r.batch_diff_rows;
    best.batch_rel_l2 = r.batch_rel_l2;
    best.base_rel_l2 = r.base_rel_l2;
    if (!r.why.empty()) best.fail(r.why);
    r = best;
    return int32_t(DS_OK);
  });
}

std::vector<int> mixed(const Bench& b, int T, uint64_t seed) {  // every general token at least once if T allows
  Rng r(seed);
  std::vector<int> v = shuffled<int>(b.general, r);
  while (int(v.size()) < T) v.push_back(r.below(b.general));
  v.resize(T);
  for (int i = T - 1; i > 0; --i) std::swap(v[i], v[r.below(i + 1)]);
  return v;
}

void suite(Context& c, Bench& b, const std::vector<int>& sizes, double tol) {
  for (const int T : sizes) {
    if (T == 1) {  // solo decode: every kind of token on its own
      for (const int u : {0, 4, 20, b.general - 1}) batch(c, b, "solo_token" + std::to_string(u), {u}, tol);
      continue;
    }
    batch(c, b, "T" + std::to_string(T), mixed(b, T, mix(c.opt.seed, uint64_t(T))), tol);
  }
}

}  // namespace

void moe_cases(Context& c) {
  const double tol = 4e-3;  // one BF16 rounding flip before act_quant can move a value by a whole E4M3 step
  const bool gpu = c.plugin.gpu, emulated = !std::strcmp(c.plugin.vt->target, "cpu_emu");
  const size_t mark = c.mem.mark();
  std::vector<int> all = {1, 2, 7, 16, 63, 64, 127, 128, 129, 256, 512, 1024, 4096, 8192};
  const bool quick = c.opt.quick || (emulated && !c.opt.deep);
  if (quick) all = {1, 2, 7, 16, 63, 64, 129};
  {
    Bench b = make_bench(c, "e384", 256, 256, 384, 0, true);
    suite(c, b, all, tol);
    std::vector<int> hot;
    for (int t = 0; t < (quick ? 100 : 1000); ++t) hot.push_back(b.general + t % b.hot);
    batch(c, b, "all_tokens_to_the_same_experts", hot, tol);
    std::vector<int> bad = mixed(b, 64, 5);
    bad[10] = b.general + b.hot;
    bad[40] = b.general + b.hot + 1;
    batch(c, b, "nan_and_inf_tokens_stay_in_their_rows", bad, tol);
    test(c, "moe/abi/rejects_bad_calls", 0, [&](Report& r) {
      Call k(c);
      bind_common(k, b, 1);
      r.require(k.run(r) == DS_ERR_MISSING_WEIGHT, "missing tensors were not refused");
      k.plan.magic ^= 1;
      r.require(k.run(r) == DS_ERR_BAD_PLAN, "a bad plan magic was not refused");
      return int32_t(DS_OK);
    });
  }
  c.mem.release(mark);
  {
    Bench b = make_bench(c, "rank_slice", 256, 256, 96, 192, true);
    suite(c, b, {1, 2, 129}, tol);
  }
  c.mem.release(mark);
  {
    Bench b = make_bench(c, "no_shared", 256, 512, 64, 0, false);
    suite(c, b, {1, 64}, tol);
  }
  c.mem.release(mark);
  if (gpu || !c.opt.quick) {  // the release tensor shapes, w1/w3 [2304, 2560] and w2 [5120, 1152] packed bytes, on the last experts
    const int E = gpu ? 16 : 8;
    Bench b = make_bench(c, "release", 5120, 2304, E, 384 - E, true);
    if (gpu) {
      if (c.plugin.impl == "ref" && !c.opt.deep) all = {1, 2, 7, 64, 129, 1024};  // the portable GEMM needs seconds beyond this
      if (c.opt.quick) all = {1, 2, 64, 129};
      suite(c, b, all, tol);
    }
    else { batch(c, b, "solo_token0", {0}, tol); batch(c, b, "T2", {4, b.general - 2}, tol); }
  }
  c.mem.release(mark);
}
