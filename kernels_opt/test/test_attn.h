// test_attn.h: the attention plugin (indexer, exact top-512, sparse attention) against a double-precision reference.
#pragma once
namespace {
struct AttnCase {
  std::vector<int> q_len, first;  // per sequence: queries in this chunk, position of the first one
  bool chunk = true, index = true, holes = false;
  double q_scale = 1;
};
void attn(const Plugin& p, const AttnCase& c0, const char* name) {
  const int S = int(c0.q_len.size()), H = 64, D = 512, B = 128, topk = 512;
  std::vector<int32_t> cu_q{0}, cu_k{0}, pos, chunk_pos;
  int max_len = 0;
  for (int s = 0; s < S; ++s) {
    cu_q.push_back(cu_q.back() + c0.q_len[size_t(s)]);
    const int len = c0.first[size_t(s)] + c0.q_len[size_t(s)];
    cu_k.push_back(cu_k.back() + len);
    max_len = std::max(max_len, len);
    chunk_pos.push_back(c0.first[size_t(s)]);
    for (int i = 0; i < c0.q_len[size_t(s)]; ++i) pos.push_back(c0.first[size_t(s)] + i);
  }
  const int T = cu_q.back(), mb = (max_len + B - 1) / B;
  std::printf("attn %s: T=%d S=%d longest=%d\n", name, T, S, max_len);
  const size_t t = size_t(T), rows = size_t((S * mb + 1) * B);
  std::vector<int32_t> table(size_t(S * mb));
  for (size_t i = 0; i < table.size(); ++i) table[i] = int32_t(table.size() - i);  // blocks in reverse, 0 = none
  if (c0.holes) table[size_t(mb - 1)] = 0;

  const auto q = rand16(t * 64 * 512, c0.q_scale);
  const auto sink = rand32(64, 2);
  std::vector<uint8_t> chunk(t * 528), kv(rows * 288), ik(rows * 68), iq(t * 32 * 68);
  for (auto& b : kv) b = uint8_t(rng());
  for (auto& b : ik) b = uint8_t(rng());
  for (auto& b : iq) b = uint8_t(rng());
  for (size_t r = 0; r < t; ++r)
    for (size_t i = 0; i < 528; ++i) chunk[r * 528 + i] = i < 512 ? uint8_t((rng() % 72) | (rng() & 0x80)) : uint8_t(117 + rng() % 5);
  for (size_t r = 0; r < rows; ++r) {
    for (size_t i = 256; i < 288; ++i) kv[r * 288 + i] = uint8_t(24 + rng() % 24);
    for (size_t i = 64; i < 68; ++i) ik[r * 68 + i] = uint8_t(126 + rng() % 2);
    if (r % 3 == 1) std::memcpy(&ik[r * 68], &ik[(r - 1) * 68], 68);  // duplicate keys: exact score ties
  }
  for (size_t r = 0; r < t * 32; ++r)
    for (size_t i = 64; i < 68; ++i) iq[r * 68 + i] = uint8_t(126 + rng() % 2);
  std::vector<float> iw(t * 32);
  for (auto& x : iw) x = float(int(rng() % 9) - 4) * 0.25f;  // exact in FP32, so the reference order is the true one

  Dev dq(q), ds(sink), dc(chunk), dkv(kv), dik(ik), diq(iq), diw(iw), dpos(pos), dcq(cu_q), dck(cu_k), dtab(table), dcp(chunk_pos), out(t * 64 * 512 * 2), dtk(t * 512 * 4);
  Call c(T, 5120, 2304, 384, 6);
  c.scratch = Dev(t * size_t(max_len + 128) * 4 + 4096);
  c.layer.kv_source_layer = 20; c.layer.index_source_layer = 20;
  c.layer.layer_idx = c0.index ? 20 : 21;
  c.plan.num_seqs = uint32_t(S); c.plan.max_kv_len = uint32_t(max_len); c.plan.swa_window = 128; c.plan.kv_block_size = uint32_t(B);
  c.plan.flags = DS_FLAG_USE_FP4_KV;
  c.plan.positions_ptr = ptr(dpos); c.plan.cu_seqlens_q_ptr = ptr(dcq); c.plan.cu_seqlens_k_ptr = ptr(dck); c.plan.block_table_ptr = ptr(dtab);
  c.plan.indexer_topk_ptr = ptr(dtk); c.plan.kv_pool_base_ptr = ptr(dkv); c.plan.indexer_pool_base_ptr = ptr(dik);
  c.bind(DS_IO_ATTN_Q, dq); c.bind(DS_IO_ATTN_SINK, ds); c.bind(DS_IO_ATTN_OUT, out);
  if (c0.chunk) { c.bind(DS_IO_KV_CHUNK, dc); c.bind(DS_IO_KV_CHUNK_POS, dcp); }
  c.bind(DS_IO_INDEX_Q, diq); c.bind(DS_IO_INDEX_W, diw);

  // reference selection
  std::vector<int32_t> want(t * 512, -1);
  for (int s = 0, i = 0; s < S; ++s)
    for (int e = cu_q[size_t(s) + 1]; i < e; ++i) {
      const int vis = std::min(pos[size_t(i)] + 1, cu_k[size_t(s) + 1] - cu_k[size_t(s)]);
      std::vector<std::pair<double, int>> v;
      for (int n = 0; n < vis; ++n) {
        const int b = table[size_t(s * mb + n / B)];
        double sum = 0;
        const uint8_t* k = &ik[size_t(b * B + n % B) * 68];
        for (int h = 0; h < 32; ++h) {
          const uint8_t* qr = &iq[size_t(i * 32 + h) * 68];
          double x = 0;
          for (int d = 0; d < 128; ++d)
            x += dec_e2m1(qr[d / 2] >> (4 * (d & 1)) & 15) * dec_scale(qr[64 + d / 32]) * dec_e2m1(k[d / 2] >> (4 * (d & 1)) & 15) * dec_scale(k[64 + d / 32]);
          sum += std::max(x, 0.0) * iw[size_t(i * 32 + h)];
        }
        v.push_back({b ? -sum : INFINITY, n});
      }
      std::sort(v.begin(), v.end());
      const size_t keep = std::min<size_t>(v.size(), 512);
      std::vector<int> sel;
      for (size_t j = 0; j < keep; ++j) sel.push_back(v[j].second);
      std::sort(sel.begin(), sel.end());
      std::copy(sel.begin(), sel.end(), want.begin() + long(i) * 512);
    }
  if (!c0.index) dtk = Dev(want), c.plan.indexer_topk_ptr = ptr(dtk);
  check(c.run(p) == DS_OK, "attn run");
  cudaStreamSynchronize(nullptr);
  if (c0.index) {
    const auto got = dtk.get<int32_t>();
    size_t bad = 0;
    for (size_t i = 0; i < got.size(); ++i) bad += got[i] != want[i];
    std::printf("  %-44s %zu of %zu slots differ\n", "top-512 against the exact order", bad, got.size());
    check(bad == 0, "exact top-512");
  }
  std::vector<double> o(t * 64 * 512);
  for (int s = 0, i = 0; s < S; ++s)
    for (int e = cu_q[size_t(s) + 1]; i < e; ++i) {
      std::vector<std::vector<double>> r;
      for (int k = 0; k < 128; ++k) {
        const int o1 = pos[size_t(i)] - 127 + k - chunk_pos[size_t(s)];
        if (!c0.chunk || o1 < 0 || o1 >= c0.q_len[size_t(s)]) continue;
        const uint8_t* x = &chunk[size_t(cu_q[size_t(s)] + o1) * 528];
        std::vector<double> v(512);
        for (int d = 0; d < D; ++d) v[size_t(d)] = dec_e4m3(x[d]) * dec_scale(x[512 + d / 32]);
        r.push_back(v);
      }
      for (int k = 0; k < topk; ++k) {
        const int n = want[size_t(i * 512 + k)];
        if (n < 0 || table[size_t(s * mb + n / B)] == 0) continue;
        const uint8_t* x = &kv[size_t(table[size_t(s * mb + n / B)] * B + n % B) * 288];
        std::vector<double> v(512);
        for (int d = 0; d < D; ++d) v[size_t(d)] = dec_e2m1(x[d / 2] >> (4 * (d & 1)) & 15) * dec_e4m3(x[256 + d / 16]);
        r.push_back(v);
      }
      for (int h = 0; h < H; ++h) {
        std::vector<double> sc;
        double mx = -1e300;
        for (auto& v : r) {
          double x = 0;
          for (int d = 0; d < D; ++d) x += v[size_t(d)] * from_bf16(q[size_t((i * 64 + h) * 512 + d)]);
          sc.push_back(x / std::sqrt(512.0));
          mx = std::max(mx, sc.back());
        }
        if (r.empty()) continue;
        double den = std::exp(sink[size_t(h)] - mx);
        double* y = &o[size_t((i * 64 + h) * 512)];
        for (size_t k = 0; k < r.size(); ++k) {
          const double w = std::exp(sc[k] - mx);
          den += w;
          for (int d = 0; d < D; ++d) y[d] += w * r[k][size_t(d)];
        }
        for (int d = 0; d < D; ++d) y[d] /= den;
      }
    }
  near(dbl(out.get<uint16_t>()), o, 512, 1.2e-2, "attention output");
}
void attn_tests(const std::string& dir) {
  Plugin p(dir + "/libkx_csa_indexer_attn.so");
  attn(p, {{9, 5, 1}, {700, 0, 2000}, true, true, false, 1}, "three sequences, long, new and very long");
  attn(p, {{14}, {600}, true, true, true, 6}, "peaked heads, a missing KV block");
  attn(p, {{6}, {700}, true, true, false, 80}, "logits hundreds of nats apart");
  attn(p, {{6, 1, 5}, {0, 900, 130}, true, false, false, 1}, "consumer layer, given top-512");
  attn(p, {{7, 2}, {0, 0}, false, false, true, 1}, "queries with nothing to attend to");
}
}  // namespace
