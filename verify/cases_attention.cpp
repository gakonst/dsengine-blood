// Layer 20 / 21 attention: KV pack, lightning indexer, top-512 compressed rows + 128-token window + sink, the SWA ring and
// its rebuild after a prefix-cache hit, and greedy draft verification.
//
// A World is one long sequence: its window rows, compressed rows and index keys at every position. What a query at
// position p returns depends on the world and p only, so one expectation holds for solo decode, any batch, any chunking
// and any ring size. Queries are planted so that single heads put nearly all their weight on the rows that go wrong
// first: the oldest and newest window row, the row just outside the window, the first and last top-k row. Every slot a
// kernel must not read holds bytes that decode to huge or non-finite values.
#include "harness.h"

namespace {

constexpr int D = 512, IH = 32, ID = 128, K = DS_IO_INDEX_TOPK, B = DS_PAGE_TOKENS, W = DS_SWA_WINDOW;
constexpr int kWin = 528, kLat = 288, kIdx = 68;

struct Query {
  std::vector<uint8_t> index_q;  // [32, 68]
  Vec index_w;                   // [32]
  std::vector<int32_t> topk;
  std::vector<double> score;
  std::vector<uint16_t> q;       // [H, D]
  Vec want;                      // [H, D]
};

struct World {
  uint64_t seed;
  int len;
  std::vector<uint8_t> win, lat, idx;
  Vec win_f, lat_f, idx_f, lat_in, idx_in;
  std::map<int, Query> queries;

  // `triples`: every three neighbouring keys are equal. 512 = 3 * 170 + 2, so the top-k cut always splits an exact tie.
  World(uint64_t seed_, int n, bool triples) : seed(seed_), len(n), win(size_t(n) * kWin), lat(size_t(n) * kLat), idx(size_t(n) * kIdx),
      win_f(size_t(n) * D), lat_f(size_t(n) * D), idx_f(size_t(n) * ID), lat_in(size_t(n) * D), idx_in(size_t(n) * ID) {
    oracle::parallel_for(n, [&](int64_t i) {
      Rng r(mix(seed, uint64_t(i)));
      const float size = float(0.5 + 1.5 * r.unit());
      float x[D];
      for (float& v : x) v = r.normal() * size;
      oracle::act_quant(x, D, &win[i * kWin], &win[i * kWin + D]);
      oracle::window_row(&win[i * kWin], D, &win_f[i * D]);
      for (int d = 0; d < D; ++d) lat_in[i * D + d] = r.normal() * size * (d / 16 % 7 == 3 ? 1e-4f : 1.0f);  // some blocks at the scale floor
      oracle::latent_quant(&lat_in[i * D], D, &lat[i * kLat], &lat[i * kLat + D / 2]);
      oracle::latent_row(&lat[i * kLat], D, &lat_f[i * D]);
      Rng k(mix(seed ^ 77, uint64_t(triples ? i / 3 : i)));
      for (int d = 0; d < ID; ++d) idx_in[i * ID + d] = k.normal();
      oracle::index_quant(&idx_in[i * ID], ID, &idx[i * kIdx], &idx[i * kIdx + ID / 2]);
      oracle::index_row(&idx[i * kIdx], ID, &idx_f[i * ID]);
    });
  }
};

struct Lab {
  Context& c;
  int H;
  Vec sink;
  Lab(Context& c_, int h) : c(c_), H(h) {
    Rng r(c.opt.seed);
    for (int i = 0; i < H; ++i) sink.push_back(i % 16 == 7 ? -8.0f : i % 8 == 7 ? 6.0f : r.normal());
  }

  // `oldest`: the first window row that exists.
  void attend(const World& w, int p, const std::vector<uint16_t>& q, const std::vector<int32_t>& topk, Vec& out, int oldest = 0) const {
    std::vector<const float*> rows;
    for (int n = std::max(oldest, p - W + 1); n <= p; ++n) rows.push_back(&w.win_f[size_t(n) * D]);
    for (const int n : topk) rows.push_back(&w.lat_f[size_t(n) * D]);
    Vec qf(q.size());
    for (size_t i = 0; i < q.size(); ++i) qf[i] = oracle::bf16_value(q[i]);
    out.resize(q.size());
    oracle::sparse_attention(qf.data(), H, D, rows, sink.data(), out.data());
    for (float& v : out) v = oracle::bf16_round(v);  // the output format: a perfect kernel is bit-exact
  }

  Query make(const World& w, int p) const {
    Query y;
    Rng r(mix(w.seed ^ 0xabc, uint64_t(p)));
    y.index_q.resize(IH * kIdx);
    Vec x(ID), qf(IH * ID);
    for (int h = 0; h < IH; ++h) {
      for (float& v : x) v = r.normal();
      oracle::index_quant(x.data(), ID, &y.index_q[size_t(h) * kIdx], &y.index_q[size_t(h) * kIdx + ID / 2]);
      oracle::index_row(&y.index_q[size_t(h) * kIdx], ID, &qf[size_t(h) * ID]);
      y.index_w.push_back(r.normal() / 64.0f);  // 128^-0.5 * 32^-0.5
    }
    y.score = oracle::index_scores(qf.data(), y.index_w.data(), IH, ID, w.idx_f.data(), p + 1);
    y.topk = oracle::top_positions(y.score, K);
    int outside = p;  // a compressed row the indexer rejected, if any
    for (int n = p; n >= 0; --n) if (!std::binary_search(y.topk.begin(), y.topk.end(), n)) { outside = n; break; }
    for (int h = 0; h < H; ++h) {
      const float* at = nullptr;
      switch (h % 8) {
        case 0: at = &w.win_f[size_t(std::max(0, p - W + 1)) * D]; break;
        case 1: at = &w.win_f[size_t(p) * D]; break;
        case 2: at = p >= W ? &w.win_f[size_t(p - W) * D] : nullptr; break;
        case 3: at = &w.lat_f[size_t(y.topk.front()) * D]; break;
        case 4: at = &w.lat_f[size_t(y.topk.back()) * D]; break;
        case 5: at = &w.lat_f[size_t(p) * D]; break;
        case 6: at = &w.lat_f[size_t(outside) * D]; break;
      }
      const double gain = at ? 10 * std::sqrt(double(D)) / oracle::dot(at, at, D) : 0;
      for (int d = 0; d < D; ++d) y.q.push_back(oracle::bf16_bits(float((at ? gain * at[d] : 0) + 0.5 * r.normal())));
    }
    attend(w, p, y.q, y.topk, y.want);
    return y;
  }
  // Prepares the queries at these positions, in parallel.
  void prepare(const std::vector<std::pair<World*, int>>& need) const {
    std::vector<std::pair<World*, int>> todo;
    for (const auto& n : need) if (n.first->queries.emplace(n.second, Query()).second) todo.push_back(n);
    oracle::parallel_for(int64_t(todo.size()), [&](int64_t i) { todo[i].first->queries.at(todo[i].second) = make(*todo[i].first, todo[i].second); });
  }
};

struct Seq {
  World* w;
  int start, n;        // this step computes positions [start, start + n)
  bool reinit = false; // the ring holds another request's rows at plausible positions
};
struct Step {
  std::vector<Seq> seqs;
  bool producer = true;     // layer 20; otherwise layer 21 reading layer 20's rows and top-k
  int ring = 0;             // rows per sequence, 0 = no ring
  int draft = 0;
  int keep = 0;             // > 0: only the last `keep` rows of each sequence are queries (YoCo compaction)
  int period = 0;           // > 0: sequence s repeats sequence s % period, so ring rows can be tiled on the device
  int check = 64;           // tokens compared with the oracle, at most
  bool share_pool = false;  // sequences of one world share cached blocks, filled in advance
  bool slot_map = false;
  bool lost_page = false;   // prefix hits have no checkpointed window page: the ring must read as empty
};
// Ring contents before a step: which position each row holds.
int held(int r, int R, int end) { const int p = end - 1 - ((end - 1 - r) % R + R) % R; return end > 0 && p >= 0 ? p : -1; }

void step(Lab& lab, const std::string& name, const Step& st, double tol) {
  Context& c = lab.c;
  test(c, "attn/" + name, tol, [&](Report& r) {
    const int S = int(st.seqs.size()), H = lab.H, R = st.ring;
    Rng rng(mix(c.opt.seed, std::hash<std::string>()(name)));
    std::vector<int32_t> pos, cu_q = {0}, cu_c = {0}, cu_k = {0}, first, qidx, seq_of;
    int longest = 0;
    for (int s = 0; s < S; ++s) {
      const Seq& q = st.seqs[s];
      const int skip = st.keep ? std::max(0, q.n - st.keep) : 0;
      for (int i = skip; i < q.n; ++i) { pos.push_back(q.start + i); qidx.push_back(cu_c[s] + i); seq_of.push_back(s); }
      cu_q.push_back(int(pos.size()));
      cu_c.push_back(cu_c[s] + q.n);
      cu_k.push_back(cu_k[s] + q.start + q.n);
      first.push_back(q.start);
      longest = std::max(longest, q.start + q.n);
    }
    const int T = int(pos.size()), rows = cu_c[S], blocks = (longest + B - 1) / B;
    r.T = T;
    r.S = S;

    // Which tokens to compare: all if they fit, else both ends, every page and window edge, and a random sample.
    std::vector<int> look;
    {
      std::vector<char> take(T, T <= st.check);
      int left = st.check;
      const auto add = [&](int t) { if (t >= 0 && t < T && !take[t] && left > 0) { take[t] = 1; --left; } };
      if (T > st.check) {
        for (const int t : {0, 1, T - 1, T - 2, T / 2}) add(t);
        for (int t = 0; t < T && left > st.check / 3; ++t) if (pos[t] % B < 2 || pos[t] % B == B - 1) add(t < T / 2 ? t : T - 1 - (t - T / 2));
        while (left > 0) { const int before = left; add(rng.below(T)); if (before == left && rng.below(64) == 0) --left; }
      }
      for (int t = 0; t < T; ++t) if (take[t]) look.push_back(t);
    }
    std::vector<std::pair<World*, int>> need;
    for (const int t : look) need.push_back({st.seqs[seq_of[t]].w, pos[t]});
    lab.prepare(need);
    const auto query = [&](int t) -> const Query& { return st.seqs[seq_of[t]].w->queries.at(pos[t]); };

    Call k(c);
    k.layer.q_heads = uint32_t(H);
    k.layer.layer_idx = st.producer ? 20 : 21;
    k.layer.yoco_role = st.producer ? DS_YOCO_PRODUCER : DS_YOCO_CONSUMER;
    k.plan.phase = rows == S ? DS_PHASE_DECODE : st.draft ? DS_PHASE_DSPARK_VERIFY : st.seqs[0].start ? DS_PHASE_MIXED : DS_PHASE_PREFILL;
    k.plan.num_tokens = uint32_t(T);
    k.plan.num_seqs = uint32_t(S);
    (rows == S ? k.plan.num_decode_seqs : k.plan.num_prefill_seqs) = uint32_t(S);
    k.plan.max_seq_len = uint32_t(longest);
    k.plan.max_kv_len = uint32_t(blocks * B);
    k.plan.draft_k = uint32_t(st.draft);
    k.plan.flags = DS_FLAG_USE_FP4_KV;
    k.plan.cuda_graph_key = uint64_t(k.plan.phase) << 56 | uint64_t(T);
    k.plan.positions_ptr = k.in(pos);
    k.plan.cu_seqlens_q_ptr = k.in(cu_q);
    k.plan.cu_seqlens_k_ptr = k.in(cu_k);

    // Block pool: shuffled physical blocks, 0 is the null block. Rows this step produces are garbage until it packs them.
    std::map<const World*, int> shared;
    std::vector<std::pair<const World*, int>> owner;  // of each logical run of blocks: the world and its filled length
    std::vector<int> run_of(S);
    for (int s = 0; s < S; ++s) {
      const Seq& q = st.seqs[s];
      const int full = st.producer ? q.start : q.start + q.n;
      if (!st.share_pool) { run_of[s] = int(owner.size()); owner.push_back({q.w, full}); continue; }
      const auto it = shared.emplace(q.w, int(owner.size()));
      if (it.second) owner.push_back({q.w, 0});
      run_of[s] = it.first->second;
      owner[run_of[s]].second = std::max(owner[run_of[s]].second, q.start + q.n);
    }
    std::vector<int> run_first;
    int total = 0;
    for (size_t o = 0; o < owner.size(); ++o) {
      int len = 0;
      for (int s = 0; s < S; ++s) if (run_of[s] == int(o)) len = std::max(len, st.seqs[s].start + st.seqs[s].n);
      run_first.push_back(total);
      total += (len + B - 1) / B;
    }
    const std::vector<int32_t> block = shuffled<int32_t>(total, rng, 1);
    k.plan.num_kv_blocks = uint32_t(total + 1);
    std::vector<uint8_t> pool(size_t(total + 1) * B * kLat, 0xff), ipool(size_t(total + 1) * B * kIdx, 0xff);
    for (size_t o = 0; o < owner.size(); ++o)
      for (int n = 0; n < owner[o].second; ++n) {
        const size_t at = size_t(block[run_first[o] + n / B]) * B + n % B;
        std::memcpy(&pool[at * kLat], &owner[o].first->lat[size_t(n) * kLat], kLat);
        std::memcpy(&ipool[at * kIdx], &owner[o].first->idx[size_t(n) * kIdx], kIdx);
      }
    std::vector<int32_t> table(size_t(S) * blocks, 0), slot;
    for (int s = 0; s < S; ++s) {
      for (int b = 0; b * B < st.seqs[s].start + st.seqs[s].n; ++b) table[size_t(s) * blocks + b] = block[run_first[run_of[s]] + b];
      for (int i = 0; i < st.seqs[s].n; ++i) { const int p = st.seqs[s].start + i; slot.push_back(table[size_t(s) * blocks + p / B] * B + p % B); }
    }
    k.plan.block_table_ptr = k.in(table);
    const uint64_t pool_ptr = k.plan.kv_pool_base_ptr = k.in(pool), ipool_ptr = k.plan.indexer_pool_base_ptr = k.in(ipool);
    if (st.producer) k.plan.slot_mapping_ptr = k.in(slot);

    // Per-row inputs. Large steps repeat the rows of the first sequences' tokens for everything that is not compared.
    const auto gather = [&](const auto& from, int width, auto& to) {
      to.resize(size_t(rows) * width);
      for (int s = 0; s < S; ++s) std::copy_n(&(st.seqs[s].w->*from)[size_t(first[s]) * width], size_t(st.seqs[s].n) * width, &to[size_t(cu_c[s]) * width]);
    };
    std::vector<uint8_t> chunk;
    gather(&World::win, kWin, chunk);
    const uint64_t chunk_ptr = k.in(chunk);
    k.bind(DS_IO_KV_CHUNK, chunk_ptr, chunk.size(), DS_DTYPE_FP8_E4M3, kWin);
    k.bind(DS_IO_KV_CHUNK_POS, k.in(first), size_t(S) * 4, DS_DTYPE_I32);
    if (st.keep) {
      k.bind(DS_IO_CU_KV_CHUNK, k.in(cu_c), cu_c.size() * 4, DS_DTYPE_I32);
      k.bind(DS_IO_QUERY_INDEX, k.in(qidx), qidx.size() * 4, DS_DTYPE_I32);
    }
    k.bind(DS_IO_ATTN_SINK, k.in(lab.sink), size_t(H) * 4, DS_DTYPE_F32);
    const size_t q_row = size_t(H) * D;
    std::vector<uint16_t> filler(std::min<size_t>(T, 16) * q_row);
    for (uint16_t& v : filler) v = oracle::bf16_bits(rng.normal());
    const uint64_t q_ptr = k.tiled(filler, size_t(T) * q_row * 2), out_ptr = k.filled(size_t(T) * q_row * 2, 0xff);
    for (const int t : look) c.mem.upload(q_ptr + size_t(t) * q_row * 2, query(t).q.data(), q_row * 2);
    k.bind(DS_IO_ATTN_Q, q_ptr, size_t(T) * q_row * 2, DS_DTYPE_BF16);
    k.bind(DS_IO_ATTN_OUT, out_ptr, size_t(T) * q_row * 2, DS_DTYPE_BF16);

    uint64_t top_ptr;
    if (st.producer) {
      Vec lat_in, idx_in;
      gather(&World::lat_in, D, lat_in);
      gather(&World::idx_in, ID, idx_in);
      k.bind(DS_IO_KV_LATENT, k.in(lat_in), lat_in.size() * 4, DS_DTYPE_F32);
      k.bind(DS_IO_INDEX_K, k.in(idx_in), idx_in.size() * 4, DS_DTYPE_F32);
      const Query& any = query(look[0]);
      std::vector<uint8_t> iq(size_t(T) * IH * kIdx);
      Vec iw(size_t(T) * IH);
      for (int t = 0; t < T; ++t) { std::copy(any.index_q.begin(), any.index_q.end(), &iq[size_t(t) * IH * kIdx]); std::copy(any.index_w.begin(), any.index_w.end(), &iw[size_t(t) * IH]); }
      for (const int t : look) { const Query& y = query(t); std::copy(y.index_q.begin(), y.index_q.end(), &iq[size_t(t) * IH * kIdx]); std::copy(y.index_w.begin(), y.index_w.end(), &iw[size_t(t) * IH]); }
      k.bind(DS_IO_INDEX_Q, k.in(iq), iq.size(), DS_DTYPE_FP4_E2M1_X2, kIdx);
      k.bind(DS_IO_INDEX_W, k.in(iw), iw.size() * 4, DS_DTYPE_F32);
      top_ptr = k.filled(size_t(T) * K * 4, 0x55);
    } else {
      std::vector<int32_t> top(size_t(rows) * K, -1);
      for (const int t : look) std::copy(query(t).topk.begin(), query(t).topk.end(), &top[size_t(st.keep ? qidx[t] : t) * K]);
      top_ptr = k.in(top);
    }
    k.plan.indexer_topk_ptr = top_ptr;

    // The ring: row r of a sequence holds the newest position congruent to r. Free rows are poisoned.
    const int distinct = st.period ? std::min(S, st.period) : S;
    std::vector<uint8_t> ring(size_t(distinct) * R * kWin, 0xff), mask(S), pages;
    std::vector<int32_t> ring_pos(size_t(S) * R, -1), page(S), prefix(S);
    uint64_t ring_ptr = 0, ring_pos_ptr = 0;
    if (R) {
      int n_pages = 0;
      for (int s = 0; s < S; ++s) {
        const Seq& q = st.seqs[s];
        const World* w = q.w;
        int end = q.start;
        if (q.reinit) {  // another request ran here, further than this prefix, and left its rows
          w = st.seqs[(s + 1) % S].w != q.w ? st.seqs[(s + 1) % S].w : st.seqs[(s + S - 1) % S].w;
          end = std::min(q.start + 64, w->len);
          mask[s] = 1;
          page[s] = st.lost_page ? 0 : ++n_pages;
          prefix[s] = q.start;
        }
        for (int i = 0; i < R; ++i) {
          const int p = held(i, R, end);
          if (p < 0) { if (s % 2) ring_pos[size_t(s) * R + i] = 1 << 24 | i; continue; }  // -1, or a position nobody asks for
          ring_pos[size_t(s) * R + i] = p;
          if (s < distinct) std::memcpy(&ring[(size_t(s) * R + i) * kWin], &w->win[size_t(p) * kWin], kWin);
        }
      }
      ring_ptr = k.plan.swa_pool_base_ptr = k.tiled(ring, size_t(S) * R * kWin);
      ring_pos_ptr = k.in(ring_pos);
      k.bind(DS_IO_SWA_POS, ring_pos_ptr, ring_pos.size() * 4, DS_DTYPE_I32);
      if (n_pages || st.lost_page) {
        pages.assign(size_t(n_pages + 1) * B * kWin, 0xff);
        for (int s = 0; s < S; ++s)
          for (int p = std::max(0, prefix[s] - W); page[s] && p < prefix[s]; ++p)
            std::memcpy(&pages[(size_t(page[s]) * B + p % B) * kWin], &st.seqs[s].w->win[size_t(p) * kWin], kWin);
        k.plan.flags |= DS_FLAG_HAS_SWA_REINIT;
        k.plan.swa_reinit_mask_ptr = k.in(mask);
        k.bind(DS_IO_SWA_CKPT, k.in(pages), pages.size(), DS_DTYPE_FP8_E4M3, kWin);
        k.bind(DS_IO_SWA_CKPT_PAGE, k.in(page), size_t(S) * 4, DS_DTYPE_I32);
        k.bind(DS_IO_PREFIX_LEN, k.in(prefix), size_t(S) * 4, DS_DTYPE_I32);
      }
      if (st.slot_map) {
        std::vector<int32_t> m;
        for (int s = 0; s < S; ++s) for (int i = 0; i < st.seqs[s].n; ++i) m.push_back(s * R + (first[s] + i) % R);
        k.plan.swa_slot_mapping_ptr = k.in(m);
      }
    }

    // Greedy verification of drafts: sequence s gets its first s % (draft + 1) drafts right.
    uint64_t verdict_ptr = 0;
    std::vector<int32_t> tokens(T), target(T), verdict;
    if (st.draft) {
      for (int t = 0; t < T; ++t) { tokens[t] = 1000 + t; target[t] = 5000 + t; }
      for (int s = 0; s < S; ++s) {
        const int ok = std::min(s % (st.draft + 1), st.seqs[s].n - 1);
        for (int i = 0; i < ok; ++i) target[cu_q[s] + i] = tokens[cu_q[s] + i + 1];
        for (int i = ok + 1; i + 1 < st.seqs[s].n; ++i) target[cu_q[s] + i] = tokens[cu_q[s] + i + 1];  // right again after a miss: must not count
        verdict.push_back(ok);
        verdict.push_back(target[cu_q[s] + ok]);
      }
      k.plan.token_ids_ptr = k.in(tokens);
      verdict_ptr = k.filled(size_t(S) * 8, 0x55);
      k.bind(DS_IO_VERIFY_TARGET, k.in(target), size_t(T) * 4, DS_DTYPE_I32);
      k.bind(DS_IO_VERIFY_OUT, verdict_ptr, size_t(S) * 8, DS_DTYPE_I32);
    }

    if (const int32_t rc = k.run(r)) return rc;

    // Packed rows: same scales and same values as the reference encoder (minus zero equals zero).
    if (st.producer)
      for (const int t : look) {
        const World& w = *st.seqs[seq_of[t]].w;
        float a[D];
        const auto lat = k.read<uint8_t>(pool_ptr + size_t(slot[t]) * kLat, kLat), idx = k.read<uint8_t>(ipool_ptr + size_t(slot[t]) * kIdx, kIdx);
        oracle::latent_row(lat.data(), D, a);
        r.require(std::equal(a, a + D, &w.lat_f[size_t(pos[t]) * D]) && std::equal(&lat[256], &lat[256] + 32, &w.lat[size_t(pos[t]) * kLat + 256]), "wrong packed KV row at row " + std::to_string(t));
        oracle::index_row(idx.data(), ID, a);
        r.require(std::equal(a, a + ID, &w.idx_f[size_t(pos[t]) * ID]) && std::equal(&idx[64], &idx[64] + 4, &w.idx[size_t(pos[t]) * kIdx + 64]), "wrong packed index row at row " + std::to_string(t));
      }

    for (const int t : look) {
      const Query& y = query(t);
      const World& w = *st.seqs[seq_of[t]].w;
      const std::string where = "row " + std::to_string(t) + " position " + std::to_string(pos[t]);
      const Vec got = k.read_bf16(out_ptr + size_t(t) * q_row * 2, q_row);
      Vec redo;
      if (st.producer) {
        std::vector<int32_t> top = k.read<int32_t>(top_ptr + size_t(t) * K * 4, K);
        const size_t n = size_t(std::min(K, pos[t] + 1));
        for (size_t i = n; i < size_t(K); ++i) if (top[i] != -1) { r.fail("top-k tail is not -1 at " + where); break; }
        top.resize(n);
        bool ok = top[0] >= 0 && top[n - 1] <= pos[t];
        for (size_t i = 1; i < n; ++i) ok &= top[i] > top[i - 1];
        if (!ok) { r.fail("top-k is not ascending visible positions at " + where); continue; }
        if (top != y.topk) {  // tolerated only between scores FP32 cannot tell apart; identical keys tie exactly
          double cut = INFINITY, big = 0;
          for (const int n2 : y.topk) cut = std::min(cut, y.score[n2]);
          for (const double s : y.score) big = std::max(big, std::fabs(s));
          std::vector<int32_t> odd;
          std::set_symmetric_difference(top.begin(), top.end(), y.topk.begin(), y.topk.end(), std::back_inserter(odd));
          for (const int n2 : odd) if (y.score[n2] == cut || std::fabs(y.score[n2] - cut) > 2e-6 * big) { r.fail("wrong top-k at " + where); break; }
          ++r.near_ties;
          lab.attend(w, pos[t], y.q, top, redo);  // judge the attention on the kernel's own choice
        }
      }
      const Seq& own = st.seqs[seq_of[t]];
      const bool clipped = st.lost_page && own.reinit;
      if (clipped) lab.attend(w, pos[t], y.q, y.topk, redo, own.start);
      for (int h = 0; h < H; ++h) r.row(&got[size_t(h) * D], &(redo.empty() ? y.want : redo)[size_t(h) * D], D, where + " head " + std::to_string(h));
      if (!clipped) c.remember(r, mix(w.seed ^ uint64_t(H), uint64_t(pos[t])), got, where);
    }

    if (st.draft) r.require(k.read<int32_t>(verdict_ptr, size_t(S) * 2) == verdict, "wrong draft verdict");
    if (R) {  // the ring afterwards: this step's rows are in, rejected drafts are out, nothing else changed
      const std::vector<int32_t> now = k.read<int32_t>(ring_pos_ptr, ring_pos.size());
      for (int s = 0, seen = 0; s < S && seen < 32; s += std::max(1, S / 32), ++seen) {
        const Seq& q = st.seqs[s];
        const std::vector<uint8_t> rowsb = k.read<uint8_t>(ring_ptr + size_t(s) * R * kWin, size_t(R) * kWin);
        const int last = st.draft ? q.start + verdict[size_t(s) * 2] : q.start + q.n - 1;
        for (int i = 0; i < R; ++i) {
          int want = ring_pos[size_t(s) * R + i];
          if (st.draft && want > last) want = -1;  // a rollback drops everything past the last accepted token
          if (q.reinit) { want = held(i, R, q.start); if (want < q.start - W || st.lost_page) want = -1; }
          for (int p = std::max(q.start, q.start + q.n - R); p < q.start + q.n; ++p) if (p % R == i) want = p <= last ? p : -1;
          if (now[size_t(s) * R + i] != want) { r.fail("ring row " + std::to_string(i) + " of sequence " + std::to_string(s) + " holds position " + std::to_string(now[size_t(s) * R + i]) + ", expected " + std::to_string(want)); break; }
          if (want >= 0 && want < q.w->len && std::memcmp(&rowsb[size_t(i) * kWin], &q.w->win[size_t(want) * kWin], kWin)) { r.fail("ring row for position " + std::to_string(want) + " has the wrong content"); break; }
        }
      }
    }
    return int32_t(DS_OK);
  });
}

}  // namespace

void attention_cases(Context& c) {
  const bool gpu = c.plugin.gpu, emulated = !std::strcmp(c.plugin.vt->target, "cpu_emu"), fused = c.plugin.impl == "tcgen05", slow = emulated && fused;
  const bool decode = c.plugin.vt->kind == DS_KERNEL_DECODE_KV_SWA, all = c.opt.deep || gpu, tiny = (emulated || c.opt.quick) && !c.opt.deep;
  // The tensor-core path exists for 64 heads only. Host builds use 8 heads, which keeps every planted head.
  Lab lab(c, gpu || fused ? 64 : 8);
  // An FP32 kernel differs from the reference by rare one-ulp flips. The tensor-core path also rounds the softmax weights
  // to BF16: a head that one row dominates is then off by up to 2^-8 as a whole, on top of the output's own 2^-8.
  const double tol = fused ? 0x1p-7 : 1.5e-3;
  const int check = gpu ? 48 : tiny ? 12 : 24;

  const int longest = tiny ? 768 : 8192;
  std::vector<std::unique_ptr<World>> w;
  w.emplace_back(new World(mix(c.opt.seed, 1), longest, true));
  for (uint64_t i = 2; i < 10; ++i) w.emplace_back(new World(mix(c.opt.seed, i), 1100, false));
  const auto at = [&](int i, int start, int n, bool reinit = false) { return Seq{w[size_t(i)].get(), start, n, reinit}; };
  const auto run = [&](const std::string& name, std::vector<Seq> seqs, const std::function<void(Step&)>& set) {
    Step s;
    s.seqs = std::move(seqs);
    s.check = check;
    set(s);
    step(lab, name, s, tol);
  };

  // Whole-prompt prefill, no history. T = 1 is the one-token prompt.
  std::vector<int> sizes = {1, 2, 7, 16, 63, 64, 127, 128, 129, 256, 512, 1024, 4096, 8192};
  if (tiny) sizes = slow ? std::vector<int>{1, 2} : std::vector<int>{1, 2, 7, 63, 129, 520};
  for (const int T : sizes) if (all || T <= 1024) run("layer20/prefill_T" + std::to_string(T), {at(0, 0, T)}, [](Step&) {});
  for (const int T : sizes)
    if (T == 1 || T == 129 || T >= 1024) run("layer21/yoco_prefill_T" + std::to_string(T), {at(0, 0, T)}, [&](Step& s) { s.producer = false; });
  if (!tiny) run("layer21/yoco_keep140_of_1000", {at(1, 0, 1000), at(2, 0, 90), at(3, 300, 200)}, [](Step& s) { s.producer = false; s.keep = 140; s.ring = 160; });
  else if (!slow) run("layer21/yoco_keep9_of_40", {at(1, 0, 40), at(2, 0, 4), at(3, 300, 20)}, [](Step& s) { s.producer = false; s.keep = 9; s.ring = 160; });

  // One token per sequence, at every edge of the 128-row window, solo and in growing batches of the same states.
  const std::vector<int> edges = {0, 1, 2, 63, 126, 127, 128, 129, 130, 255, 256, 257, 300, 383, 384, 511, 512, 513, 640, 1000};
  const auto states = [&](int S) {
    std::vector<Seq> v;
    for (int s = 0; s < S; ++s) v.push_back(at(1 + s % 8, edges[size_t(s) % edges.size()], 1));
    return v;
  };
  run("layer20/decode_solo_T1_first_token", {at(1, 0, 1)}, [](Step& s) { s.ring = 128; });
  run("layer20/decode_solo_T1_wraparound", {at(1, 128, 1)}, [](Step& s) { s.ring = 128; });
  sizes = {2, 7, 16, 63, 64, 127, 128, 129, 256, 512, 1024, 4096, 8192};
  if (tiny) sizes = slow ? std::vector<int>{} : std::vector<int>{16, 64};
  if (!tiny && !all) sizes.resize(10);
  for (const int S : sizes) {
    run("layer20/decode_batch" + std::to_string(S), states(S), [&](Step& s) { s.ring = S % 2 ? 160 : 128; s.share_pool = true; s.period = 40; s.slot_map = S % 3 == 1; });
    if (S == 16 || S == 512) run("layer21/decode_batch" + std::to_string(S), states(S), [&](Step& s) { s.producer = false; s.ring = 133; });
  }

  // The same positions again, reached by different chunkings in one mixed batch.
  if (!slow || !tiny)
    run("layer20/chunked_mixed_batch", {at(1, 0, 1), at(2, 0, 3), at(3, 127, 2), at(4, 128, 1), at(5, 129, tiny ? 5 : 130), at(6, 250, tiny ? 9 : 260), at(7, 1000, 7)},
        [&](Step& s) { s.ring = 300; s.slot_map = true; s.check = 2 * check; });

  // A prefix-cache hit lands in a ring another request used. Its rows sit at positions this window asks for, so only the
  // rebuild keeps them out. Prefix lengths go around the window and page edges; the last two sequences are bystanders.
  std::vector<Seq> hits;
  int i = 0;
  for (const int prefix : {1, 100, 127, 128, 129, 130, 255, 256, 257, 300, 640}) if (!slow || !tiny || prefix % 128 < 2) hits.push_back(at(1 + i++ % 8, prefix, 1, true));
  hits.push_back(at(1 + i++ % 8, 200, 1));
  hits.push_back(at(1 + i++ % 8, 513, 1));
  for (const int R : {128, 160}) if (R == 160 || !tiny) run("swa_reinit/evict_readmit_ring" + std::to_string(R), hits, [&](Step& s) { s.ring = R; });
  if (!slow || !tiny) {
    run("swa_reinit/no_checkpoint_page", hits, [&](Step& s) { s.ring = 160; s.lost_page = true; });
    for (Seq& h : hits) h.n = 6;
    run("swa_reinit/then_chunk_of_6", hits, [&](Step& s) { s.ring = 140; s.check = 2 * check; });
    if (decode) run("dspark/draft5_accept_and_rollback", {at(1, 1, 6), at(2, 126, 6), at(3, 300, 6), at(4, 255, 6), at(5, 640, 6), at(6, 64, 6), at(7, 700, 6)}, [&](Step& s) { s.ring = 136; s.draft = 5; });
  }

  test(c, "attn/abi/rejects_bad_calls", 0, [&](Report& r) {
    Call k(c);
    k.plan.num_tokens = k.plan.num_seqs = 1;
    const int32_t zero[2] = {0, 1};
    k.plan.positions_ptr = k.plan.cu_seqlens_q_ptr = k.plan.cu_seqlens_k_ptr = k.in(zero, 8);
    r.require(k.run(r) == DS_ERR_MISSING_WEIGHT, "missing tensors were not refused");
    k.plan.abi_version += 1;
    r.require(k.run(r) == DS_ERR_BAD_PLAN, "a plan of another ABI version was not refused");
    return int32_t(DS_OK);
  });
}
