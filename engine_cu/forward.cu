// The forward pass, engine construction and the C ABI.
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "engine.h"
#include "draft.h"
#include "ep8.cuh"
#include "tables/engram_consts.h"

using namespace ds;

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- debug statistics (DS_TRACE=1) ----
__global__ void stat_kernel(const void* p, bool f32, size_t n, double* out) {
  double ss = 0, mx = 0, bad = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float v = f32 ? ((const float*)p)[i] : b2f(((const bf16*)p)[i]);
    if (!isfinite(v)) bad += 1;
    else ss += (double)v * v, mx = fmax(mx, fabs((double)v));
  }
  atomicAdd(out, ss);
  atomicAdd(out + 1, bad);
  atomicMax((unsigned long long*)(out + 2), (unsigned long long)__double_as_longlong(mx));
}
static bool tracing() {
  static const bool on = getenv("DS_TRACE") != nullptr;
  return on;
}
static void trace(Rank& R, const char* what, int layer, const void* p, bool f32, size_t n) {
  if (!tracing() || R.r) return;
  double* d = nullptr;
  CK(cudaMalloc(&d, 24));
  CK(cudaMemsetAsync(d, 0, 24, R.s));
  stat_kernel<<<256, 128, 0, R.s>>>(p, f32, n, d);
  double h[3];
  CK(cudaMemcpyAsync(h, d, 24, cudaMemcpyDeviceToHost, R.s));
  CK(cudaStreamSynchronize(R.s));
  cudaFree(d);
  fprintf(stderr, "[trace] L%02d %-10s rms=%-12.6g max=%-12.6g nonfinite=%.0f\n", layer, what, std::sqrt(h[0] / n), h[2], h[1]);
}
// DS_DUMP=dir writes each layer's output stream for comparison with the reference.
static void dump(Rank& R, const std::string& name, const void* p, size_t bytes) {
  static const char* dir = getenv("DS_DUMP");
  if (!dir || R.r) return;
  std::vector<char> h(bytes);
  CK(cudaStreamSynchronize(R.s));
  CK(cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost));
  std::ofstream(std::string(dir) + "/" + name + ".bin", std::ios::binary).write(h.data(), bytes);
}

// DS_TIMING=1 prints where batched forwards spend their time (it synchronises after every group of ops).
struct Laps {
  bool on;
  cudaStream_t s;
  double t = 0;
  std::vector<std::pair<const char*, double>> v;
  Laps(bool on, cudaStream_t s) : on(on), s(s) { if (on) cudaStreamSynchronize(s), t = now(); }
  void operator()(const char* n) {
    if (!on) return;
    cudaStreamSynchronize(s);
    const double u = now();
    auto it = std::find_if(v.begin(), v.end(), [&](auto& p) { return !strcmp(p.first, n); });
    if (it == v.end()) v.push_back({n, u - t}); else it->second += u - t;
    t = u;
  }
  void print(int m) const {
    if (!on) return;
    double all = 0;
    for (auto& p : v) all += p.second;
    fprintf(stderr, "[timing] %d tokens, %.1f ms:", m, all * 1e3);
    for (auto& p : v) fprintf(stderr, " %s %.1f", p.first, p.second * 1e3);
    fprintf(stderr, "\n");
  }
};

// ---- forward ----
struct Peers { PeerFence* f[8]; };

// Kernel boundaries publish all preceding writes before the release and
// order subsequent reads after the acquire. A faster rank may overwrite a
// tag with a later one, so wait for >=, not equality. The stream owns epoch:
// no host-side counter needs updating when replaying a graph.
static __global__ void rendezvous(Peers peers, int rank, int tp, unsigned* error) {
  const int i = threadIdx.x;
  PeerFence* f = peers.f[rank];
  if (f->failed) return;
  if (i == 0) ++f->epoch;
  __syncwarp();
  if (i >= tp || i == rank) return;
  const auto tag = f->epoch;
  asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&peers.f[i]->arrived[rank]), "l"(tag) : "memory");
  const auto start = clock64();
  for (;;) {
    unsigned long long seen;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(seen) : "l"(&f->arrived[i]) : "memory");
    if (seen >= tag) break;
    // A failed worker must not strand its peers in an infinite GPU spin.
    if (clock64() - start > 10000000000ULL) {
      if (!atomicExch(&f->failed, 1u)) *error = 1;
      break;
    }
  }
}

void ds_engine::forward(Rank& R, const Batch& b) {
  const int rows = b.tok.size();
  int m = rows;
  // The miss count changes on almost every speculative call. Bucket
  // those graphs only; ordinary decode stays exact. Extra target queries
  // read the last real row but never write its caches or half-pair state.
  if (sh.dp && rows > 0 && (b.draft || b.decode)) {
    const int group = b.draft ? DRAFT : 1;
    static constexpr int kDpDraftBuckets[] = {5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 160, 200, 240, 320, 400, 480, 640};
    static constexpr int kDpDecodeBuckets[] = {1, 2, 4, 6, 12, 18, 24, 30, 36, 48, 60, 72, 96, 120, 144, 192, 240, 288, 384, 480, 576, 768};
    int bucket = 0;
    if (b.draft) {
      for (int c : kDpDraftBuckets) if (c >= rows) { bucket = c; break; }
      if (!bucket) bucket = ((rows + 19) / 20) * 20;
    } else {
      for (int c : kDpDecodeBuckets) if (c >= rows) { bucket = c; break; }
      if (!bucket) bucket = ((rows + 23) / 24) * 24;
    }
    m = std::min(bucket, max_out / group * group);
  } else if (!sh.dp && !b.exact_rows && (b.draft || b.batched)) {
    const int group = b.draft ? DRAFT : 1;
    static constexpr int kDraftBuckets[] = {15, 20, 30, 40, 60, 80, 120, 160, 240, 320, 480, 640, 960, 1280};
    static constexpr int kVerifyBuckets[] = {16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 320, 384, 512, 640, 768, 1024, 1536, 2048};
    int bucket = rows;
    if (b.draft) {
      bucket = 0;
      for (int c : kDraftBuckets) if (c >= rows) { bucket = c; break; }
      if (!bucket) bucket = ((rows + DRAFT - 1) / DRAFT) * DRAFT;
    } else {
      bucket = 0;
      for (int c : kVerifyBuckets) if (c >= rows) { bucket = c; break; }
      if (!bucket) bucket = (rows + 63) & ~63;
    }
    m = std::min(bucket, max_out / group * group);
  }
  cudaStream_t s = R.s;
  if (sh.dp) {
    std::copy(b.start.begin(), b.start.end(), R.p_start);
    CK(cudaMemcpyAsync(R.ep.start, R.p_start, 9 * sizeof(int), cudaMemcpyHostToDevice, s));
  }
  std::copy(b.tok.begin(), b.tok.end(), R.p_tok);
  std::copy(b.st.begin(), b.st.end(), R.p_st);
  for (int i = rows; i < m; ++i) {
    const int src = b.draft ? i % DRAFT : rows - 1;
    R.p_tok[i] = b.tok[src];
    R.p_st[i] = b.st[src];
    if (!b.draft) R.p_st[i].offset = -1;
  }
  CK(cudaMemcpyAsync(R.tok, R.p_tok, m * sizeof(int), cudaMemcpyHostToDevice, s));
  CK(cudaMemcpyAsync(R.st, R.p_st, m * sizeof(SeqTok), cudaMemcpyHostToDevice, s));

  for (int i = 0; i < 2 && !cfg.no_engram && !b.draft; ++i)
    if (R.L[ENG_LAYERS[i]].loaded) {
      const size_t c = (size_t)m * ENG_COLS;
      std::copy(b.erows[i].begin(), b.erows[i].end(), R.p_erows + i * c);
      for (int t = rows; t < m; ++t)
        std::copy_n(b.erows[i].end() - ENG_COLS, ENG_COLS, R.p_erows + i * c + size_t(t) * ENG_COLS);
      CK(cudaMemcpyAsync(R.erows + i * c, R.p_erows + i * c, c * 8, cudaMemcpyHostToDevice, s));
    }

  // Decode always emits every row. Only the score grid needs a length
  // bound: the kernels take exact, per-row visibility from the device.
  static const bool graphs = !getenv("DS_NO_GRAPH") && !getenv("DS_TIMING") && !getenv("DS_DUMP") && !tracing();
  const int len = b.visible;
  // Split at both top-k boundaries. The ratio-two index first sees
  // IDX_TOPK + 1 keys at length 2 * (IDX_TOPK + 1).
  const int bound = len <= IDX_TOPK ? IDX_TOPK : len <= 2 * IDX_TOPK + 1 ? 2 * IDX_TOPK + 1 : (len + 2047) & ~2047;
  const int visible = b.draft ? 0 : std::min(cfg.max_seq_len, bound);
  if ((b.decode || b.draft) && graphs && R.experts) {
    auto& cache = R.graphs;
    auto it = std::find_if(cache.begin(), cache.end(), [&](const Graph& g) {
      return g.rows == m && g.visible == visible && g.routed == b.start[8] && g.proposals == b.proposals;
    });
    if (it == cache.end()) {
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
      try {
        forward_body(R, b, m, visible);
      } catch (...) {
        cudaStreamEndCapture(s, &graph);
        if (graph) cudaGraphDestroy(graph);
        throw;
      }
      CK(cudaStreamEndCapture(s, &graph));
      auto result = cudaGraphInstantiate(&exec, graph, 0);
      cudaGraphDestroy(graph);
      CK(result);
      if (cache.size() == 256) {
        CK(cudaGraphExecDestroy(cache.front().exec));
        cache.erase(cache.begin());
      }
      cache.push_back({m, visible, b.start[8], b.proposals, exec});
    } else {
      std::rotate(it, it + 1, cache.end());
    }
    CK(cudaGraphLaunch(cache.back().exec, s));
  } else {
    forward_body(R, b, m, len);
  }
  const size_t no = b.out_rows.size();
  if (sh.dp && b.draft && m) {
    R.last_draft_stride = m / DRAFT;
    const int predictions = R.last_draft_stride * b.proposals;
    CK(cudaMemcpyAsync(R.p_best_i, R.best_i, predictions * sizeof(int), cudaMemcpyDeviceToHost, s));
    CK(cudaMemcpyAsync(R.p_best_v, R.best_v, predictions * sizeof(float), cudaMemcpyDeviceToHost, s));
  }
  if (no) {
    CK(cudaMemcpyAsync(R.p_best_v, R.best_v, no * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaMemcpyAsync(R.p_best_i, R.best_i, no * 4, cudaMemcpyDeviceToHost, s));
    if (b.want_logits)
      CK(cudaMemcpyAsync(R.p_logits, R.logits, no * sh.vl * 4, cudaMemcpyDeviceToHost, s));
  }
  CK(cudaStreamSynchronize(s));
  if (*R.fence_error) throw std::runtime_error("peer reduction timed out");
}

void ds_engine::forward_body(Rank& R, const Batch& b, int m, int visible) {
  const int tp = sh.tp, r = R.r;
  cudaStream_t s = R.s;
  EpPeers ep{};
  if (sh.dp)
    for (int i = 0; i < 8; ++i) ep.rank[i] = ranks[i]->ep;
  Peers peers{};
  for (int i = 0; i < tp; ++i) peers.f[i] = ranks[i]->fence;
  auto sync = [&] {
    rendezvous<<<1, 32, 0, s>>>(peers, r, tp, R.fence_error);
    DS_LAUNCHED();
  };
  // The two partial buffers alternate: a subsequent rendezvous protects
  // each from reuse while peers may still be reading it.
  auto reduce = [&](int k) {
    const float* parts[8];
    for (int i = 0; i < tp; ++i) parts[i] = ranks[i]->part[k];
    if (tp > 1) sync();
    if (m >= 32 && tp > 1) {
      bf16* outputs[8];
      for (int i = 0; i < tp; ++i) outputs[i] = ranks[i]->y;
      reduce_slice(parts, outputs, r, tp, (size_t)m * DIM, s);
      sync();
    } else {
      all_reduce(parts, tp, R.y, (size_t)m * DIM, s);
    }
  };
  auto project = [&](bool f32, const MMJob& job, cudaStream_t stream) {
#ifdef DS_PREFILL_LT
    if (R.lt && lt_dense(R.lt, job, f32, stream)) return;
#endif
    mm_dense(f32, job, stream);
  };
  auto bf_project = [&](const bf16* x, int rows, int k, const bf16* w, int n, float* y, bool round, cudaStream_t stream) {
#ifdef DS_PREFILL_LT
    if (R.lt) return lt_bf16(R.lt, x, rows, k, w, n, y, round, stream);
#endif
    fmm_bf16(x, rows, k, w, n, y, round, stream);
  };
  auto dense = [&](bool f32, const QW& w, const uint8_t* a, const uint8_t* sa, void* out, int stride) {
    project(f32, MMJob{w.w, w.s, a, sa, nullptr, out, w.n16, w.kb, m, stride}, s);
  };

  static const bool allow_pairs = !getenv("DS_DUMP");
  auto pair = [&](const QW& w, int n, bf16* out, bool query = false) {
#ifdef DS_PREFILL_LT
    return allow_pairs && R.lt && lt_dense(R.lt, {w.w, w.s, query ? R.aq : R.a1, query ? R.saq : R.sa1,
                                            nullptr, out, n / 16, w.kb, m, n}, false, s);
#else
    return false;
#endif
  };
  static const bool timing = getenv("DS_TIMING") != nullptr;
  Laps lap(timing && r == 0, s);
  float *pre = R.mix[1], *mixA = R.mix[0], *mixF = R.mix[1];
  if (m) embed_tokens(R.embed, R.tok, m, R.h, pre, s);

  EngramTable tb[2];
  for (int i = 0; i < 2 && !cfg.no_engram && !b.draft; ++i)
    if (R.L[ENG_LAYERS[i]].loaded) {
      for (int k = 0; k < tp; ++k) tb[i].w[k] = ranks[k]->eng_w[i], tb[i].s[k] = ranks[k]->eng_s[i];
      int64_t rows = 0;
      for (int c2 = 0; c2 < ENG_COLS; ++c2) rows += kEngramPrimes[i][c2];
      tb[i].part = (rows + tp - 1) / tp;
    }

  // Every rank, including a rank with no local queries, participates in
  // exactly these two rendezvous per layer. The next dispatch fence also
  // protects return slots while a slower owner finishes reading them.
  auto launch_shared = [&](const LayerW& L, cudaStream_t st) {
    const int up = (sh.il + 127) & ~127;
    bool paired_sh = false;
#ifdef DS_PREFILL_LT
    paired_sh = allow_pairs && R.lt &&
                lt_dense(R.lt, {L.sh[0].w, L.sh[0].s, R.a1, R.sa1, nullptr, R.g, (up + sh.il) / 16,
                                L.sh[0].kb, m, up + sh.il}, false, st);
#endif
    if (!paired_sh) {
      project(false, MMJob{L.sh[0].w, L.sh[0].s, R.a1, R.sa1, nullptr, R.g, L.sh[0].n16, L.sh[0].kb, m, sh.il}, st);
      project(false, MMJob{L.sh[2].w, L.sh[2].s, R.a1, R.sa1, nullptr, R.u, L.sh[2].n16, L.sh[2].kb, m, sh.il}, st);
    }
    swiglu_quant(R.g, paired_sh ? R.g + up : R.u, nullptr, nullptr, m, sh.il, R.ae, R.sae, st,
                 paired_sh ? up + sh.il : sh.il);
    project(true, MMJob{L.sh[1].w, L.sh[1].s, R.ae, R.sae, nullptr, R.shout, L.sh[1].n16, L.sh[1].kb, m, DIM}, st);
  };
  auto exchange = [&](const LayerW& L) {
    if (m) {
      if (b.draft)
        ep_dispatch<MTP_EXPERTS / 8, MTP_TOPK><<<dim3(m, MTP_TOPK), 128, 0, s>>>(ep, r, R.ridx, R.rwt, R.a1, R.sa1);
      else
        ep_dispatch<EXPERTS / 8, TOPK><<<dim3(m, TOPK), 128, 0, s>>>(ep, r, R.ridx, R.rwt, R.a1, R.sa1);
      DS_LAUNCHED();
      // Fork shared expert AFTER ep_dispatch so NVLink pushes start with zero SM contention,
      // and shared expert overlaps with sync + grouped_experts + ep_return + sync.
      CK(cudaEventRecord(R.ev_fork, s));
      CK(cudaStreamWaitEvent(R.s_sh, R.ev_fork, 0));
      launch_shared(L, R.s_sh);
      CK(cudaEventRecord(R.ev_join, R.s_sh));
    }
    sync();
    lap("dispatch");
    grouped_experts(R, L, b.start[8], INTER);
    lap("experts");
    ep_return<<<b.start[8], 256, 0, s>>>(ep, r, R.tokslot, R.ex);
    DS_LAUNCHED();
    lap("ep_ret_k");
    sync();
    lap("ep_ret_sync");
    if (m) CK(cudaStreamWaitEvent(s, R.ev_join, 0));
  };
  bool have_topk = false;
  const int begin = b.draft ? LAYERS : lb, end = b.draft ? LAYERS + MTP : le;
  for (int l = begin; l < end; ++l) {
    LayerW& L = R.L[l];
    if (!m) {
      exchange(L);
      continue;
    }
    for (int i = 0; i < 2; ++i)
      if (l == ENG_LAYERS[i] && !cfg.no_engram) {
        engram_lookup(tb[i], R.erows + (size_t)i * m * ENG_COLS, m, R.ea, R.esa, s);
        dense(false, L.eng_wkv, R.ea, R.esa, R.ekv, ENG_N);
        engram_gate(R.h, R.ekv, L.eng_q, L.eng_k, m, s);
        trace(R, "engram", l, R.h, false, (size_t)m * HC * DIM);
        dump(R, "engram" + std::to_string(l), R.h, (size_t)m * HC * DIM * 2);
      }

    lap("engram");
    // DSpark conditions on the incoming, not outgoing, residuals.
    if (!b.draft && drafts && l >= LAYERS - MTP) draft_capture(R, m, l - (LAYERS - MTP));
    // Attention
    const int ratio = b.draft ? 0 : ratio_of(l), src = kv_src(l);
    const float2* rope = R.rope[ratio ? 1 : 0];
    hc_project(R.h, m, L.hc_fn[0], R.shout, s);
    lap("hc_mix");
    hc_pre_norm(R.h, pre, MIX, m, L.attn_norm, R.x, R.a1, R.sa1, s,
                {R.shout, L.hc_base[0], L.hc_scale[0], mixA});
    lap("hc_pre");
    const bool qkv = pair(L.wq_a, QLORA + HD, R.qa);
    if (!qkv) {
      dense(false, L.wq_a, R.a1, R.sa1, R.qa, QLORA);
      dense(false, L.wkv, R.a1, R.sa1, R.kvr, HD);
    }
    norm_quant(R.qa, m, QLORA, L.q_norm, nullptr, R.aq, R.saq, s, qkv ? QLORA + HD : QLORA);
    kv_post(qkv ? R.qa + QLORA : R.kvr, L.kv_norm, R.st, m, RopeTab{rope},
            b.draft ? R.kvr : R.win[l], b.draft ? 0 : ring, s, qkv ? QLORA + HD : HD);
    const int qcols = sh.hl * HD, both = qcols + IDX_H * IDX_D;
    const bool indexed = L.idx_wq_b.w && visible / ratio > IDX_TOPK && pair(L.wq_b, both, R.q, true);
    if (!indexed) dense(false, L.wq_b, R.aq, R.saq, R.q, qcols);
    lap("q,kv");
    if (L.comp_wkv) {
      bf_project(R.x, m, DIM, L.comp_wkv, HD, R.ckv, ratio == 1, s);
      if (ratio == 2) bf_project(R.x, m, DIM, L.comp_wgate, HD, R.cscore, false, s);
      compress(CompArgs{R.ckv, ratio == 2 ? R.cscore : nullptr, L.comp_norm, L.idx_wk, L.idx_knorm, R.st, rope,
                        R.comp_state[src], R.comp[src], R.keys[src], m, clen[src], ratio,
                        b.decode && drafts && ratio == 2 ? R.shadow + src * 2 * HD : nullptr}, s);
    }
    lap("compress");
    if (L.idx_wq_b.w) {
      // With at most IDX_TOPK visible positions every one is selected, so scoring is pointless.
      have_topk = visible / ratio > IDX_TOPK;
      if (have_topk) {
        const int vis = visible / ratio;
        const bool cands = visible > CAND_BLOCKS * CAND_SIZE;
        if (!indexed) dense(false, L.idx_wq_b, R.aq, R.saq, R.iq, IDX_H * IDX_D);
        bf_project(R.x, m, DIM, L.idx_wproj, IDX_H, R.wproj, true, s);
        index_topk(IndexArgs{indexed ? R.q + qcols : R.iq, R.wproj, R.keys[src], R.st, rope, R.scores, R.cand, R.topk,
                             indexed ? both : IDX_H * IDX_D, m, clen[src], ratio,
                             pad8(vis), (clen[3] / CAND_SIZE + 31) / 32,
                             l == CAND_SRC && cands ? 1 : l > CAND_SRC && cands ? 2 : 0}, s);
      }
    }
    dump(R, "x" + std::to_string(l), R.x, (size_t)m * DIM * 2);
    dump(R, "wq_a" + std::to_string(l), R.qa, (size_t)m * QLORA * 2);
    dump(R, "wkv" + std::to_string(l), R.kvr, (size_t)m * HD * 2);
    dump(R, "wq_b" + std::to_string(l), R.q, (size_t)m * sh.hl * HD * 2);
    lap("index");
    attention(AttnArgs{R.q, R.win[l], ratio ? R.comp[src] : nullptr, have_topk ? R.topk : nullptr, L.sink, R.st, rope,
                       R.ao, R.sao, m, sh.hl, ring, ratio ? clen[src] : 0, ratio, b.draft ? R.kvr : nullptr,
                       indexed ? both : qcols}, s, sh.dp);
    lap("attention");
    dump(R, "win" + std::to_string(l), R.win[l], (size_t)std::min(m, ring) * HD * 2);
    if (ratio) dump(R, "comp" + std::to_string(l), R.comp[src], (size_t)m / ratio * HD * 2);
    dump(R, "ao" + std::to_string(l), R.ao, (size_t)m * sh.hl * HD);
    dump(R, "sao" + std::to_string(l), R.sao, (size_t)m * sh.hl * HD / 32);
#ifdef DS_PREFILL_LT
    if (sh.dp && lt_wo(R, L.wo_a, m)) {
      // All eight output groups were projected in one grid.
    } else
#endif
    if (sh.gl == 1) {
      dense(false, L.wo_a, R.ao, R.sao, R.o1, OLORA);
    } else {
      const int kb = L.wo_a.kb, n16 = OLORA / 16;
      MMJob j[8];
      for (int g = 0; g < sh.gl; ++g)
        j[g] = {L.wo_a.w + (size_t)g * OLORA * kb * 32, L.wo_a.s + (size_t)g * OLORA * kb, R.ao + (size_t)g * m * kb * 32,
                R.sao + (size_t)g * m * kb, nullptr, R.o1 + g * OLORA, n16, kb, m, sh.gl * OLORA};
      for (int g = 0; g < sh.gl; ++g) project(false, j[g], s);
    }
    dump(R, "o1" + std::to_string(l), R.o1, (size_t)m * sh.gl * OLORA * 2);
    quant_rows(R.o1, m, sh.gl * OLORA, R.a2, R.sa2, s);
    if (sh.dp) dense(false, L.wo_b, R.a2, R.sa2, R.y, DIM);
    else dense(true, L.wo_b, R.a2, R.sa2, R.part[0], DIM);
    lap("wo");
    if (!sh.dp) reduce(0);
    trace(R, "attn", l, R.y, false, (size_t)m * DIM);
    dump(R, "attn" + std::to_string(l), R.y, (size_t)m * DIM * 2);
    hc_post(R.h, mixA, R.y, m, s);
    lap("reduce,post");

    // Experts
    hc_project(R.h, m, L.hc_fn[1], R.shout, s);
    lap("hc_mix");
    hc_pre_norm(R.h, mixA, MIX, m, L.ffn_norm, R.x, R.a1, R.sa1, s,
                {R.shout, L.hc_base[1], L.hc_scale[1], mixF});
    lap("hc_pre");
    pre = mixF;
    bf_project(R.x, m, DIM, L.gate, b.draft ? MTP_EXPERTS : EXPERTS, R.glog, false, s);
    gate_topk(R.glog, L.gate_bias, L.gate_bias_other, R.tok, m, R.ridx, R.rwt, s, b.draft);
    lap("gate");
    const int il = sh.expert_width();
    if (sh.dp) {
      exchange(L);
      if (b.draft)
        ep_finish<MTP_EXPERTS / 8, MTP_TOPK><<<m, 256, 0, s>>>(R.ridx, R.ep.partial, R.ep.partial_stride, R.shout, R.y);
      else
        ep_finish<EXPERTS / 8, TOPK><<<m, 256, 0, s>>>(R.ridx, R.ep.partial, R.ep.partial_stride, R.shout, R.y);
      DS_LAUNCHED();
      lap("shared,sum");
    } else if (R.experts) {
      grouped_experts(R, L, m, il);
      lap("experts");
    } else {
      CK(cudaMemcpyAsync(R.p_ridx, R.ridx, (size_t)m * TOPK * sizeof(int), cudaMemcpyDeviceToHost, s));
      CK(cudaStreamSynchronize(s));

      // Group tokens by expert; each expert's slots start on a multiple of 8.
      const int ikb = il / 32;
      int cnt[EXPERTS] = {}, start[EXPERTS + 1];
      for (int i = 0; i < m * TOPK; ++i) {
        int e = R.p_ridx[i] -= R.first_expert;
        if (unsigned(e) < unsigned(R.local_experts)) ++cnt[e];
      }
      start[0] = 0;
      for (int e = 0; e < EXPERTS; ++e) start[e + 1] = start[e] + pad8(cnt[e]);
      const int slots = start[EXPERTS];
      std::fill(R.p_col, R.p_col + slots, -1);
      std::fill(R.p_wsel, R.p_wsel + slots, -1);
      int at[EXPERTS];
      std::copy(start, start + EXPERTS, at);
      for (int t = 0; t < m; ++t) {
        int* ts = R.p_tokslot + t * TOPK;
        for (int k = 0; k < TOPK; ++k) {
          int e = R.p_ridx[t * TOPK + k];
          if (unsigned(e) >= unsigned(R.local_experts)) { ts[k] = -1; continue; }
          int sl = at[e]++;
          R.p_col[sl] = t;
          R.p_wsel[sl] = t * TOPK + k;
          ts[k] = sl;
        }
        std::sort(ts, ts + TOPK);
      }
      CK(cudaMemcpyAsync(R.col, R.p_col, slots * sizeof(int), cudaMemcpyHostToDevice, s));
      CK(cudaMemcpyAsync(R.wsel, R.p_wsel, slots * sizeof(int), cudaMemcpyHostToDevice, s));
      CK(cudaMemcpyAsync(R.tokslot, R.p_tokslot, (size_t)m * TOPK * sizeof(int), cudaMemcpyHostToDevice, s));
      MMJob up[2 * EXPERTS], down[EXPERTS];
      int ne = 0;
      for (int e = 0; e < EXPERTS; ++e) {
        if (!cnt[e]) continue;
        const int s0 = start[e], n = pad8(cnt[e]);
        for (int i = 0; i < 2; ++i) {
          const int w = i * 2;
          up[ne * 2 + i] = {L.ex[w].w + e * L.ex_w[w], L.ex[w].s + e * L.ex_s[w], R.a1, R.sa1, R.col + s0,
                            (i ? R.u : R.g) + (size_t)s0 * il, L.ex[w].n16, L.ex[w].kb, n, il};
        }
        down[ne++] = {L.ex[1].w + e * L.ex_w[1], L.ex[1].s + e * L.ex_s[1], R.ae + (size_t)s0 * il,
                      R.sae + (size_t)s0 * pad8(ikb), nullptr, R.ex + (size_t)s0 * DIM, L.ex[1].n16, L.ex[1].kb, n, DIM};
      }
      lap("group");
      mm_run(true, false, up, ne * 2, R.jobs, R.offs, R.p_jobs, R.p_offs, s);
      if (slots) swiglu_quant(R.g, R.u, R.rwt, R.wsel, slots, il, R.ae, R.sae, s);
      lap("experts in");
      mm_run(true, true, down, ne, R.jobs + 2 * EXPERTS, R.offs + 2 * EXPERTS, R.p_jobs + 2 * EXPERTS,
             R.p_offs + 2 * EXPERTS, s);
      lap("experts out");
    }
    if (!sh.dp) {
      const int up = (sh.il + 127) & ~127;
      const bool paired = pair(L.sh[0], up + sh.il, R.g);
      if (!paired) {
        dense(false, L.sh[0], R.a1, R.sa1, R.g, sh.il);
        dense(false, L.sh[2], R.a1, R.sa1, R.u, sh.il);
      }
      swiglu_quant(R.g, paired ? R.g + up : R.u, nullptr, nullptr, m, sh.il, R.ae, R.sae, s,
                    paired ? up + sh.il : sh.il);
      dense(true, L.sh[1], R.ae, R.sae, R.shout, DIM);
      moe_sum(R.ex, R.tokslot, R.shout, m, R.part[1], s);
      reduce(1);
      lap("shared,sum");
    }
    trace(R, "moe", l, R.y, false, (size_t)m * DIM);
    dump(R, "moe" + std::to_string(l), R.y, (size_t)m * DIM * 2);
    hc_post(R.h, mixF, R.y, m, s);
    lap("reduce,post");
    trace(R, "stream", l, R.h, false, (size_t)m * HC * DIM);
    dump(R, "h" + std::to_string(l), R.h, (size_t)m * HC * DIM * 2);
    dump(R, "p" + std::to_string(l), pre, (size_t)m * MIX * 4);
    dump(R, "e" + std::to_string(l), R.ridx, (size_t)m * TOPK * 4);
  }

  if (m && drafts && !b.draft) seed_draft(R, m);
  const int no = b.draft || b.decode ? m : int(b.out_rows.size());
  if (no) {
    const bool gather = !b.decode && !b.draft;
    if (gather) {
      std::copy(b.out_rows.begin(), b.out_rows.end(), R.p_col);
      CK(cudaMemcpyAsync(R.col, R.p_col, no * sizeof(int), cudaMemcpyHostToDevice, s));
    }
    hc_pre_norm(R.h, pre, MIX, no, b.draft ? R.draft_norm : R.norm, R.x, nullptr, nullptr, s,
                {}, gather ? R.col : nullptr);
    if (b.decode || b.draft) bf_project(R.x, no, DIM, R.head, sh.vl, R.logits, false, s);
    else fmm_bf16(R.x, no, DIM, R.head, sh.vl, R.logits, false, s);
    if (!b.draft) argmax_rows(R.logits, no, sh.vl, R.best_v, R.best_i, s);
    else if (sh.dp) draft_greedy(R, m, b.proposals);
  }
  lap("head");
  lap.print(m);
}

void ds_engine::setup_fused(Rank& R) {
  int sms = 0;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, R.gpu));
  R.dec_blocks = std::min(sms, DEC_NB_MAX);
  const int rows = std::min(max_out, STEP_MAX);
  R.dec = R.alloc<DecShared>(rows);
  CK(cudaMemset(R.dec, 0, rows * sizeof(DecShared)));
  R.p_dec_best = R.pin<float>(DEC_NB_MAX), R.p_dec_best_i = R.pin<int>(DEC_NB_MAX);
  const int layers = LAYERS + (drafts ? MTP : 0);
  std::vector<DecLayer> v(layers);
  for (int l = lb; l < le + (drafts ? MTP : 0); ++l) {
    const LayerW& L = R.L[l];
    DecLayer& d = v[l];
    d = {};
    d.attn_norm = L.attn_norm, d.ffn_norm = L.ffn_norm, d.q_norm = L.q_norm, d.kv_norm = L.kv_norm, d.gate = L.gate;
    d.gate_bias = L.gate_bias, d.gate_bias_other = L.gate_bias_other, d.sink = L.sink;
    for (int i = 0; i < 2; ++i) d.hc_fn[i] = L.hc_fn[i], d.hc_base[i] = L.hc_base[i], d.hc_scale[i] = L.hc_scale[i];
    d.wq_a = L.wq_a.w, d.wq_a_s = L.wq_a.s, d.wkv = L.wkv.w, d.wkv_s = L.wkv.s, d.wq_b = L.wq_b.w, d.wq_b_s = L.wq_b.s;
    d.wo_a = L.wo_a.w, d.wo_a_s = L.wo_a.s, d.wo_b = L.wo_b.w, d.wo_b_s = L.wo_b.s;
    for (int i = 0; i < 3; ++i) {
      d.sh[i] = L.sh[i].w, d.sh_s[i] = L.sh[i].s, d.ex[i] = L.ex[i].w, d.ex_s[i] = L.ex[i].s;
      d.ex_w_bytes[i] = L.ex_w[i], d.ex_s_bytes[i] = L.ex_s[i];
    }
    d.comp_wkv = L.comp_wkv, d.comp_wgate = L.comp_wgate, d.comp_norm = L.comp_norm;
    d.idx_wk = L.idx_wk, d.idx_knorm = L.idx_knorm, d.idx_wproj = L.idx_wproj;
    d.idx_wq_b = L.idx_wq_b.w, d.idx_wq_b_s = L.idx_wq_b.s;
    d.eng_wkv = L.eng_wkv.w, d.eng_wkv_s = L.eng_wkv.s, d.eng_q = L.eng_q, d.eng_k = L.eng_k;
    d.eng_id = -1;
    for (int i = 0; i < 2 && !cfg.no_engram; ++i)
      if (l == ENG_LAYERS[i]) {
        d.eng_id = i;
        int64_t rows = 0;
        for (int64_t p : kEngramPrimes[i]) rows += p;
        d.eng.part = (rows + sh.tp - 1) / sh.tp;
        for (int k = 0; k < sh.tp; ++k) d.eng.w[k] = ranks[k]->eng_w[i], d.eng.s[k] = ranks[k]->eng_s[i];
      }
    d.ratio = l < LAYERS ? ratio_of(l) : 0;
    d.rope = R.rope[d.ratio ? 1 : 0];
    d.win = R.win[l];
    if (d.ratio) {
      const int k = kv_src(l);
      d.comp = R.comp[k], d.keys = R.keys[k], d.comp_state = R.comp_state[k], d.clen = clen[k];
    }
  }
  R.dec_layers = R.alloc<DecLayer>(layers);
  CK(cudaMemcpy(R.dec_layers, v.data(), layers * sizeof(DecLayer), cudaMemcpyHostToDevice));
}

void ds_engine::forward_step(Rank& R, const Batch& b) {
  StepArgs args{};
  const int rows = b.tok.size(), blocks = R.dec_blocks / rows;
  for (int t = 0; t < rows; ++t) {
    auto& a = args.row[t];
    a.L = R.dec_layers + (b.draft ? LAYERS : 0);
    a.draft = b.draft;
    int first = t, end = t + 1;
    while (first && b.st[first - 1].seq == b.st[t].seq) --first;
    while (end < rows && b.st[end].seq == b.st[t].seq) ++end;
    a.offset = t - first;
    a.group = end - first;
    if (drafts && !b.draft) {
      a.hidden = R.hidden + size_t(t) * MTP * DIM;
      if (a.offset) a.shadow = R.shadow + ((size_t)b.st[t].seq * DRAFT + a.offset - 1) * 3 * 2 * HD;
    }
    for (int k = 0; k < sh.tp; ++k) a.peer[k] = ranks[k]->dec + t;
    a.embed = R.embed, a.norm = R.norm, a.head = R.head;
    if (!cfg.no_engram && !b.draft)
      for (int i = 0; i < 2; ++i) std::copy_n(b.erows[i].data() + t * ENG_COLS, ENG_COLS, a.erows[i]);
    a.best = R.p_dec_best + t * blocks, a.best_i = R.p_dec_best_i + t * blocks;
    a.cand_words = (clen[3] / CAND_SIZE + 31) / 32;
    a.idx_scores = R.scores + size_t(t) * pad8(cfg.max_seq_len);
    a.idx_cand = R.cand + size_t(t) * (a.cand_words + 1);
    a.logits = R.logits + size_t(t) * sh.vl;
    a.rank = R.r, a.tp = sh.tp, a.hl = sh.hl, a.gl = sh.gl, a.il = sh.il, a.vl = sh.vl;
    a.ring = ring, a.lb = lb, a.le = le;
    if (b.draft) a.norm = R.draft_norm, a.lb = 0, a.le = MTP;
    a.tok = b.tok[t], a.seq = b.st[t].seq, a.pos = b.st[t].pos, a.blocks = blocks, a.step = dec_step;
  }
#ifdef DS_PROFILE
  CK(cudaMemset(R.dec->lap, 0, sizeof R.dec->lap));
#endif
  decode_step(args, rows, R.s);
  if (drafts && !b.draft) {
    std::copy(b.st.begin(), b.st.end(), R.p_st);
    CK(cudaMemcpyAsync(R.st, R.p_st, rows * sizeof(SeqTok), cudaMemcpyHostToDevice, R.s));
    seed_draft(R, rows);
  }
  if (b.want_logits) CK(cudaMemcpyAsync(R.p_logits, R.logits, (size_t)rows * sh.vl * 4, cudaMemcpyDeviceToHost, R.s));
  CK(cudaStreamSynchronize(R.s));
#ifdef DS_PROFILE
  if (R.r == 0 && b.st[0].pos % 64 == 40) {
    auto s = std::make_unique<DecShared>();
    CK(cudaMemcpy(s.get(), R.dec, sizeof(DecShared), cudaMemcpyDeviceToHost));
    static const int order[] = {12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    double work[DEC_BAR] = {}, idle[DEC_BAR] = {};
    long long prev = 0, first = 0;
    for (int l = lb; l < le; ++l)
      for (int k : order) {
        const long long *t = s->clock[l][k];
        if (t[0] <= prev) continue;  // barrier not used in this step
        if (prev) work[k] += t[0] - prev, idle[k] += t[1] - t[0];
        else first = t[0];
        prev = t[1];
      }
    int mhz = 0;
    CK(cudaDeviceGetAttribute(&mhz, cudaDevAttrClockRate, R.gpu));
    const double us = 1000.0 / mhz;
    fprintf(stderr, "[profile] pos %d, total %.0f us (block 0; work before / wait at each barrier, summed over layers)\n",
            b.st[0].pos, (prev - first) * us);
    static const char* names[] = {"(other)", "mix_project", "collapse", "quant x", "gemv wq_a", "q norm+quant", "gemv wq_b", "xbarrier",
                                  "absorb", "gate dots", "gemv shared", "route", "gemv expert in", "swiglu", "gemv expert out", "attn scores", "attn values", "x: fence", "x: own blocks", "x: peers", "absorb: loads", "route: loads"};
    for (int i = 0; i < 22; ++i) fprintf(stderr, "  %-16s %7.1f us\n", names[i], s->lap[i] * us);
    CK(cudaMemset(R.dec->lap, 0, sizeof R.dec->lap));
    for (int k : order) if (work[k] > 0) fprintf(stderr, "  barrier %2d: work %7.1f us  wait %7.1f us\n", k, work[k] * us, idle[k] * us);
  }
#endif
  for (int t = 0; t < rows; ++t) {
    R.p_best_v[t] = -INFINITY;
    const auto& a = args.row[t];
    for (int i = 0; i < blocks; ++i)
      if (a.best[i] > R.p_best_v[t] || (a.best[i] == R.p_best_v[t] && a.best_i[i] < R.p_best_i[t]))
        R.p_best_v[t] = a.best[i], R.p_best_i[t] = a.best_i[i];
    if (!std::isfinite(R.p_best_v[t])) {
      unsigned error = 0;
      CK(cudaMemcpy(&error, &R.dec[t].error, 4, cudaMemcpyDeviceToHost));
      throw std::runtime_error(error ? "resident decode timed out at a barrier" : "resident decode produced no finite logit");
    }
  }
}

void ds_engine::each_rank(const std::function<void(Rank&)>& f) {
  std::mutex mu;
  std::string err;
  auto body = [&](int r) {
    try {
      CK(cudaSetDevice(ranks[r]->gpu));
      f(*ranks[r]);
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> g(mu);
      if (err.empty() || err.find("another GPU") == 0) err = e.what();
    }
  };
  workers->run(body);
  if (!err.empty()) throw std::runtime_error(err);
}

bool ds_engine::resident(int n) const {
  static const int limit = getenv("DS_RESIDENT_MAX") ? std::clamp(atoi(getenv("DS_RESIDENT_MAX")), 1, STEP_MAX) : 2;
  return fused && n <= limit && ranks[0]->dec_blocks >= 4 * n;
}

// Build n-grams against global history first. Keep each sequence's rows
// contiguous and ordered; only device cache indices are local.
std::array<Batch, 8> ds_engine::partition(const Batch& b) const {
  std::array<Batch, 8> local;
  size_t out = 0;
  for (size_t i = 0; i < b.st.size(); ++i) {
    auto st = b.st[i];
    Batch& q = local[st.seq % 8];
    st.seq /= 8;
    if (out < b.out_rows.size() && b.out_rows[out] == int(i)) {
      q.out_rows.push_back(q.tok.size());
      q.output_index.push_back(b.output_index.empty() ? int(out) : b.output_index[out]);
      ++out;
    }
    q.tok.push_back(b.tok[i]);
    q.st.push_back(st);
    q.visible = std::max(q.visible, st.pos + 1);
    for (int k = 0; k < 2; ++k) if (!b.erows[k].empty()) {
      const auto first = b.erows[k].begin() + i * ENG_COLS;
      q.erows[k].insert(q.erows[k].end(), first, first + ENG_COLS);
    }
  }
  std::array<int, 9> start{};
  for (int r = 0; r < 8; ++r) start[r + 1] = start[r] + local[r].tok.size();
  // Bucket only the total EP extent. Real local query grids stay exact:
  // no padded row can ever read or update a cache. Unused inbox metadata
  // stays in group zero, so no tile or return is issued for that suffix.
  if ((b.decode || b.draft) && start[8] > 0) {
    static constexpr int kEpBuckets[] = {
        32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096};
    const int cap = max_m * std::min(8, cfg.max_seqs);
    int bkt = 0;
    for (int c : kEpBuckets) if (c >= start[8]) { bkt = c; break; }
    if (!bkt) bkt = (start[8] + 511) & ~511;
    start[8] = std::min(cap, bkt);
  }
  for (auto& q : local) {
    q.start = start;
    q.want_logits = b.want_logits;
    q.draft = b.draft;
    q.proposals = b.proposals;
    q.decode = b.decode;
  }
  return local;
}

void ds_engine::run_batch(Batch& b, int* best, float* logits) {
  const int m = b.tok.size();
  for (int i = 0; i < m; ++i) {
    auto& h = hist[b.st[i].seq];
    h.resize(b.st[i].pos);
    h.push_back(token_map[b.tok[i]]);
    b.visible = std::max(b.visible, b.st[i].pos + 1);
  }
  for (int k = 0; k < 2 && !cfg.no_engram; ++k) {
    b.erows[k].resize((size_t)m * ENG_COLS);
    for (int i = 0; i < m; ++i) {
      const auto& h = hist[b.st[i].seq];
      const int p = b.st[i].pos;
      auto tok = [&](int back) { return (int64_t)(p >= back ? h[p - back] : kEngramPadId); };
      int64_t roll = tok(0) * kEngramMult[k][0], off = 0;
      for (int n = 1; n < 4; ++n) {
        roll ^= tok(n) * kEngramMult[k][n];
        for (int c = 0; c < 8; ++c) {
          const int64_t prime = kEngramPrimes[k][(n - 1) * 8 + c];
          b.erows[k][(size_t)i * ENG_COLS + (n - 1) * 8 + c] = roll % prime + off;
          off += prime;
        }
      }
    }
  }
  if (sh.dp) {
    auto local = partition(b);
    each_rank([&](Rank& R) {
      const Batch& q = local[R.r];
      forward(R, q);
      for (size_t j = 0; j < q.output_index.size(); ++j) {
        const size_t dst = q.output_index[j];
        if (!std::isfinite(R.p_best_v[j])) throw std::runtime_error("non-finite logits");
        best[dst] = R.p_best_i[j];
        if (logits) std::copy_n(R.p_logits + j * VOCAB, VOCAB, logits + dst * VOCAB);
      }
    });
    return;
  }
  const bool one = fused && !b.batched && (m == 1 || (b.decode && (b.verify || resident(m))));
  if (one) ++dec_step;
  each_rank([&](Rank& R) { one ? forward_step(R, b) : forward(R, b); });
  for (size_t i = 0; i < b.out_rows.size(); ++i) {
    const size_t dst = b.output_index.empty() ? i : b.output_index[i];
    float v = -INFINITY;
    for (auto& R : ranks) {
      if (R->p_best_v[i] > v) v = R->p_best_v[i], best[dst] = R->p_best_i[i] + R->r * sh.vl;
      if (logits) memcpy(logits + dst * VOCAB + (size_t)R->r * sh.vl, R->p_logits + i * sh.vl, sh.vl * 4);
    }
    if (!std::isfinite(v)) throw std::runtime_error("non-finite logits");
  }
}

// ---- construction ----
static std::vector<float2> rope_table(int n, bool yarn) {
  const double base = yarn ? 160000 : 10000;
  float f[RD / 2];
  for (int i = 0; i < RD / 2; ++i) f[i] = 1.0f / powf((float)base, (float)(2 * i) / RD);
  if (yarn) {
    auto dim = [&](double rot) { return RD * std::log(65536.0 / (rot * 2 * M_PI)) / (2 * std::log(base)); };
    const double low = std::max(std::floor(dim(32)), 0.0), high = std::min(std::ceil(dim(1)), RD - 1.0);
    for (int i = 0; i < RD / 2; ++i) {
      float ramp = std::min(std::max(((float)i - (float)low) / (float)std::max(high - low, 1e-3), 0.f), 1.f);
      float smooth = 1.f - ramp;
      f[i] = f[i] / 16.f * (1.f - smooth) + f[i] * smooth;
    }
  }
  std::vector<float2> t((size_t)n * RD / 2);
  for (int p = 0; p < n; ++p)
    for (int i = 0; i < RD / 2; ++i) {
      float a = (float)p * f[i];
      t[(size_t)p * RD / 2 + i] = {cosf(a), sinf(a)};
    }
  return t;
}

void ds_engine::alloc_buffers(Rank& R) {
  const size_t m = max_m, sl = max_slots, q = local_seqs(), il = sh.expert_width();
  const size_t routed = sh.dp ? m * std::min(8, cfg.max_seqs) : m;
  if (sh.dp) {
    R.ep.start = R.alloc<int>(9);
    R.p_start = R.pin<int>(9);
    R.ep.ids = R.alloc<int>(routed * TOPK);
    CK(cudaMemsetAsync(R.ep.ids, 0, routed * TOPK * sizeof(int), R.s));
    R.ep.weights = R.alloc<float>(routed * TOPK);
    R.ep.x = R.alloc<uint8_t>(routed * DIM);
    R.ep.scales = R.alloc<uint8_t>(routed * DIM / 32);
    R.ep.partial = R.alloc<bf16>(8 * m * DIM);
    R.ep.partial_stride = int(m);
  }
  if (drafts) {
    R.hidden = R.alloc<bf16>(m * MTP * DIM);
    R.main_q = R.alloc<uint8_t>(m * MTP * DIM);
    R.main_s = R.alloc<uint8_t>(m * MTP * DIM / 32);
    R.shadow = R.alloc<float>(q * DRAFT * 3 * 2 * HD);
  }
  for (int l = lb; l < le + (drafts ? MTP : 0); ++l) R.win[l] = R.alloc<bf16>(q * ring * HD);
  for (int i = 0; i < 4; ++i) {
    if (KV_SRC[i] < lb || KV_SRC[i] >= le) continue;
    R.comp[i] = R.alloc<bf16>(q * clen[i] * HD);
    R.keys[i] = R.alloc<bf16>(q * clen[i] * IDX_D);
    R.comp_state[i] = R.alloc<float>(q * 2 * HD);
  }
  for (int i = 0; i < 2; ++i) {
    auto t = rope_table(cfg.max_seq_len + DRAFT, i);
    R.rope[i] = R.alloc<float2>(t.size());
    CK(cudaMemcpy(R.rope[i], t.data(), t.size() * sizeof(float2), cudaMemcpyHostToDevice));
  }
  R.tok = R.alloc<int>(m), R.st = R.alloc<SeqTok>(m);
  R.h = R.alloc<bf16>(m * HC * DIM), R.x = R.alloc<bf16>(m * DIM), R.y = R.alloc<bf16>(m * DIM);
  R.a1 = R.alloc<uint8_t>(m * DIM), R.sa1 = R.alloc<uint8_t>(m * DIM / 32);
  R.qa = R.alloc<bf16>(m * (QLORA + HD)), R.kvr = R.alloc<bf16>(m * HD);
  R.aq = R.alloc<uint8_t>(m * QLORA), R.saq = R.alloc<uint8_t>(m * QLORA / 32);
  R.q = R.alloc<bf16>(m * (sh.hl * HD + IDX_H * IDX_D));
  R.ao = R.alloc<uint8_t>(m * sh.hl * HD), R.sao = R.alloc<uint8_t>(m * sh.hl * HD / 32);
  R.o1 = R.alloc<bf16>(m * sh.gl * OLORA);
  R.a2 = R.alloc<uint8_t>(m * sh.gl * OLORA), R.sa2 = R.alloc<uint8_t>(m * sh.gl * OLORA / 32);
  for (int i = 0; i < 2; ++i) R.mix[i] = R.alloc<float>(m * MIX), R.part[i] = R.alloc<float>(m * DIM);
  R.ckv = R.alloc<float>(m * HD), R.cscore = R.alloc<float>(m * HD);
  R.iq = R.alloc<bf16>(m * IDX_H * IDX_D), R.wproj = R.alloc<float>(m * IDX_H);
  R.topk = R.alloc<int>(m * IDX_TOPK), R.scores = R.alloc<float>(m * pad8(cfg.max_seq_len));
  R.cand = R.alloc<uint32_t>(m * ((clen[3] / CAND_SIZE + 31) / 32 + 1));
  R.glog = R.alloc<float>(m * EXPERTS), R.ridx = R.alloc<int>(m * TOPK), R.rwt = R.alloc<float>(m * TOPK);
  R.col = R.alloc<int>(sl), R.wsel = R.alloc<int>(sl), R.tokslot = R.alloc<int>(routed * TOPK);
  R.g = R.alloc<bf16>(sl * il), R.u = R.alloc<bf16>(sl * il);
  R.ae = R.alloc<uint8_t>(sl * il), R.sae = R.alloc<uint8_t>(sl * pad8(il / 32));
  R.ex = R.alloc<float>((sh.dp ? routed * TOPK : sl) * DIM), R.shout = R.alloc<float>(m * DIM);
  R.logits = R.alloc<float>((size_t)max_out * sh.vl), R.best_v = R.alloc<float>(max_out), R.best_i = R.alloc<int>(max_out);
  R.jobs = R.alloc<MMJob>(3 * EXPERTS), R.offs = R.alloc<int>(3 * EXPERTS);
  if (!cfg.no_engram) {
    R.ekv = R.alloc<bf16>(m * ENG_N);
    R.ea = R.alloc<uint8_t>(m * ENG_K), R.esa = R.alloc<uint8_t>(m * ENG_K / 32);
    R.erows = R.alloc<int64_t>(2 * m * ENG_COLS), R.p_erows = R.pin<int64_t>(2 * m * ENG_COLS);
  }
  R.p_tok = R.pin<int>(m), R.p_st = R.pin<SeqTok>(m), R.p_ridx = R.pin<int>(m * TOPK);
  R.p_col = R.pin<int>(sl), R.p_wsel = R.pin<int>(sl), R.p_tokslot = R.pin<int>(m * TOPK);
  R.p_jobs = R.pin<MMJob>(3 * EXPERTS), R.p_offs = R.pin<int>(3 * EXPERTS);
  R.p_best_v = R.pin<float>(max_out), R.p_best_i = R.pin<int>(max_out);
  R.p_logits = R.pin<float>((size_t)max_out * sh.vl);
#ifdef DS_PREFILL_LT
  if (!getenv("DS_NO_LT")) init_lt(R, max_m);
#endif
  init_experts(R, routed, sh.expert_width());
  if (sh.dp && !R.experts) throw std::runtime_error("DP8 requires grouped expert support");
  R.fence = R.alloc<PeerFence>(1);
  CK(cudaMemsetAsync(R.fence, 0, sizeof(PeerFence), R.s));
  R.fence_error = R.pin<unsigned>(1);
  *R.fence_error = 0;
  CK(cudaStreamSynchronize(R.s));
}

void ds_engine::create(const ds_engine_config& c) {
  const double t0 = now();
  cfg = c;
  if (!c.model_dir) throw std::invalid_argument("model_dir is required");
  model_dir = c.model_dir;
  if (!cfg.num_gpus) {
    cfg.num_gpus = 4;
    for (int i = 0; i < 4; ++i) cfg.gpus[i] = i;
  }
  if (!cfg.max_seqs) cfg.max_seqs = 4;
  if (!cfg.max_seq_len) cfg.max_seq_len = 65536;
  if (!cfg.max_batch_tokens) cfg.max_batch_tokens = 4096;
  if (!cfg.layer_end) cfg.layer_end = LAYERS;
  if (cfg.num_gpus != 1 && cfg.num_gpus != 2 && cfg.num_gpus != 4 && cfg.num_gpus != 8) throw std::invalid_argument("num_gpus must be 1, 2, 4 or 8");
  if (cfg.max_seqs < 1 || cfg.max_seq_len < 256 || cfg.max_seq_len > 1048576 || cfg.max_batch_tokens < cfg.max_seqs)
    throw std::invalid_argument("bad capacity in config");
  if (cfg.layer_begin < 0 || cfg.layer_end > LAYERS || cfg.layer_begin >= cfg.layer_end)
    throw std::invalid_argument("bad layer range");
  sequence_limit = cfg.max_seq_len;
  cfg.max_seq_len = (cfg.max_seq_len + 63) & ~63;
  const char* dp = getenv("DS_DP_ATTN");
  sh = Shape(cfg.num_gpus, cfg.num_gpus == 8 && (!dp || atoi(dp) != 0));
  lb = cfg.layer_begin, le = cfg.layer_end;
  if (lb > 2 && kv_src(lb) >= 0 && KV_SRC[kv_src(lb)] != lb) throw std::invalid_argument("layer_begin must own its compressed KV");
  if (sh.tp > 1 && !lb && le == LAYERS && !getenv("DS_NO_FUSED") && !(cfg.flags & DS_ENGINE_NO_DRAFT)) {
    const char* env = getenv("DS_DRAFTS");
    drafts = env ? std::clamp(atoi(env), 0, DRAFT) : -1;
  }
  queue.resize(cfg.max_seqs);
  max_m = std::max(cfg.max_batch_tokens, drafts ? STEP_MAX : 1);
  max_slots = max_m * TOPK + 7 * EXPERTS;
  max_out = local_seqs();
  if (drafts) max_out = std::min<size_t>(max_m, std::max<size_t>(STEP_MAX, size_t(max_out) * (DRAFT + 1)));
  for (ring = 256; ring < max_m + WIN; ring *= 2) {}
  // With many slots a power-of-two ring can waste almost a second
  // prefill chunk per sequence, per layer. Indexing already uses modulo.
  // Keep one full chunk plus the preceding window for checkpoint copies.
  if (cfg.max_seqs >= 64) ring = std::max(256, max_m + WIN);
  if (drafts) ring += DRAFT;  // speculative writes must not evict a committed window
  for (int i = 0; i < 4; ++i) clen[i] = cfg.max_seq_len / ratio_of(KV_SRC[i]);

  if (c.token_map) token_map_path = c.token_map;
  else {
    Dl_info di;
    if (!dladdr((void*)&ds_engine_create, &di)) throw std::runtime_error("cannot locate the library");
    std::string p = di.dli_fname;
    token_map_path = p.substr(0, p.rfind('/') == std::string::npos ? 0 : p.rfind('/') + 1) + "tables/token_map.bin";
  }
  token_map.resize(VOCAB);
  std::ifstream f(token_map_path, std::ios::binary);
  if (!f.read((char*)token_map.data(), VOCAB * 4)) throw std::runtime_error("cannot read " + token_map_path);
  hist.resize(cfg.max_seqs);

  workers = std::make_unique<Workers>(sh.tp);
  for (int r = 0; r < sh.tp; ++r) {
    ranks.push_back(std::make_unique<Rank>());
    ranks[r]->r = r;
    ranks[r]->local_experts = sh.expert_count();
    ranks[r]->first_expert = r * sh.expert_count() % EXPERTS;
    ranks[r]->gpu = cfg.gpus[r];
  }
  each_rank([&](Rank& R) {
    for (auto& P : ranks)
      if (P->r != R.r) {
        int ok = 0;
        CK(cudaDeviceCanAccessPeer(&ok, R.gpu, P->gpu));
        if (!ok) throw std::runtime_error("GPUs cannot access each other's memory");
        cudaError_t e = cudaDeviceEnablePeerAccess(P->gpu, 0);
        if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else CK(e);
      }
    CK(cudaStreamCreateWithFlags(&R.s, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&R.s_sh, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&R.ev_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&R.ev_join, cudaEventDisableTiming));
  });
  load_weights();
  each_rank([&](Rank& R) { alloc_buffers(R), alloc_ckpt(R), init_stream(R); });
  if (!sh.dp && sh.tp > 1 && !getenv("DS_NO_FUSED")) {
    each_rank([&](Rank& R) { setup_fused(R); });
    fused = true;
  }
  stats.load_seconds = now() - t0;
}

ds_engine::~ds_engine() {
  for (auto& R : ranks) {
    if (cudaSetDevice(R->gpu) != cudaSuccess) continue;
    if (R->s) cudaStreamSynchronize(R->s);
    if (R->s_sh) cudaStreamSynchronize(R->s_sh);
#ifdef DS_PREFILL_LT
    destroy_lt(R->lt);
#endif
    free_experts(R->experts);
    for (auto& g : R->graphs) cudaGraphExecDestroy(g.exec);
    for (void* p : R->dev) cudaFree(p);
    for (void* p : R->host) cudaFreeHost(p);
    if (R->ev_fork) cudaEventDestroy(R->ev_fork);
    if (R->ev_join) cudaEventDestroy(R->ev_join);
    if (R->s_sh) cudaStreamDestroy(R->s_sh);
    if (R->s) cudaStreamDestroy(R->s);
  }
}

// ---- C ABI ----
template <class F>
static int32_t guarded(ds_engine* e, F f) {
  if (!e) return DS_ENGINE_ERR_ARG;
  if (e->dead) return DS_ENGINE_ERR_RUNTIME;
  try {
    return f();
  } catch (const std::exception& x) {
    e->error = x.what();
    e->dead = true;
    return DS_ENGINE_ERR_RUNTIME;
  }
}
static int32_t bad(ds_engine* e, int32_t code, const char* why) {
  e->error = why;
  return code;
}

extern "C" {

uint32_t ds_engine_abi_version(void) { return DS_ENGINE_ABI_VERSION; }

ds_engine* ds_engine_create(const ds_engine_config* c, char* err, size_t n) {
  auto e = std::make_unique<ds_engine>();
  try {
    if (!c || c->struct_size != sizeof(ds_engine_config)) throw std::invalid_argument("config struct_size mismatch");
    e->create(*c);
    return e.release();
  } catch (const std::exception& x) {
    if (err && n) snprintf(err, n, "%s", x.what());
    return nullptr;
  }
}
void ds_engine_destroy(ds_engine* e) { delete e; }
int32_t ds_engine_vocab_size(const ds_engine*) { return VOCAB; }

int32_t ds_engine_prefill(ds_engine* e, int32_t seq, const int32_t* tokens, int32_t n, int32_t* next, float* logits) {
  return guarded(e, [&]() -> int32_t {
    if (seq < 0 || seq >= e->cfg.max_seqs || n < 1 || !tokens || !next) return bad(e, DS_ENGINE_ERR_ARG, "bad argument");
    for (int i = 0; i < n; ++i)
      if (tokens[i] < 0 || tokens[i] >= VOCAB) return bad(e, DS_ENGINE_ERR_ARG, "token id out of range");
    const int p0 = e->hist[seq].size();
    if (n > e->cfg.max_seq_len - p0) return bad(e, DS_ENGINE_ERR_CAPACITY, "sequence too long");
    e->queue[seq].clear();
    const double t0 = now();
    for (int i = 0; i < n; i += e->max_m) {
      Batch b;
      const int c = std::min(n - i, e->max_m);
      b.tok.assign(tokens + i, tokens + i + c);
      for (int k = 0; k < c; ++k) b.st.push_back({seq, p0 + i + k});
      const bool last = i + c == n;
      if (last) b.out_rows = {c - 1};
      b.want_logits = last && logits;
      e->run(b, next, b.want_logits ? logits : nullptr);
    }
    e->stats.prefill_seconds += now() - t0;
    e->stats.prefill_tokens += n;
    return DS_ENGINE_OK;
  });
}

int32_t ds_engine_prefill_batch(ds_engine* e, int32_t n, const int32_t* seqs, const int32_t* const* tokens,
                                const int32_t* lens, int32_t* next, float* logits) {
  return guarded(e, [&]() -> int32_t {
    if (n < 1 || n > e->cfg.max_seqs || !seqs || !tokens || !lens)
      return bad(e, DS_ENGINE_ERR_ARG, "bad prefill batch");
    std::vector<bool> seen(e->cfg.max_seqs);
    int64_t total = 0;
    for (int i = 0; i < n; ++i) {
      const int seq = seqs[i];
      if (seq < 0 || seq >= e->cfg.max_seqs || seen[seq] || !tokens[i] || lens[i] < 1)
        return bad(e, DS_ENGINE_ERR_ARG, "bad sequence or prompt");
      seen[seq] = true;
      if (lens[i] > e->sequence_limit - int(e->hist[seq].size()))
        return bad(e, DS_ENGINE_ERR_CAPACITY, "sequence too long");
      for (int j = 0; j < lens[i]; ++j)
        if (unsigned(tokens[i][j]) >= VOCAB) return bad(e, DS_ENGINE_ERR_ARG, "token id out of range");
      total += lens[i];
    }
    const double t0 = now();
    std::vector<int> scratch(n);
    if (!next) next = scratch.data();
    for (int i = 0; i < n; ++i) e->queue[seqs[i]].clear();
    // Keep each request contiguous, with exactly the same chunk boundaries
    // as prefill so the compressor carry and truncation marks agree.
    std::vector<int> offset(n);
    for (int pending = n; pending;) {
      Batch b;
      int used[8] = {};
      for (int i = 0; i < n; ++i) {
        if (offset[i] == lens[i]) continue;
        const int seq = seqs[i], pos = e->hist[seq].size();
        const int r = e->sh.dp ? seq % 8 : 0;
        const int take = std::min(e->max_m, lens[i] - offset[i]);
        if (used[r] + take > e->max_m) continue;
        used[r] += take;
        b.tok.insert(b.tok.end(), tokens[i] + offset[i], tokens[i] + offset[i] + take);
        for (int j = 0; j < take; ++j) b.st.push_back({seq, pos + j});
        offset[i] += take;
        if (offset[i] == lens[i]) {
          b.output_index.push_back(i);
          b.out_rows.push_back(int(b.tok.size()) - 1);
          --pending;
        }
      }
      b.want_logits = logits && !b.out_rows.empty();
      e->run(b, next, b.want_logits ? logits : nullptr);
    }
    e->stats.prefill_tokens += total;
    e->stats.prefill_seconds += now() - t0;
    return DS_ENGINE_OK;
  });
}

int32_t ds_engine_decode_step(ds_engine* e, int32_t n, const int32_t* seqs, const int32_t* tokens, int32_t* next,
                              float* logits) {
  return guarded(e, [&]() -> int32_t {
    if (n < 1 || n > e->cfg.max_seqs || !seqs || !tokens || !next) return bad(e, DS_ENGINE_ERR_ARG, "bad argument");
    Batch b;
    b.decode = true;
    std::vector<bool> seen(e->cfg.max_seqs);
    for (int i = 0; i < n; ++i) {
      if (seqs[i] < 0 || seqs[i] >= e->cfg.max_seqs || seen[seqs[i]] || tokens[i] < 0 || tokens[i] >= VOCAB)
        return bad(e, DS_ENGINE_ERR_ARG, "bad sequence or token");
      seen[seqs[i]] = true;
      const int p = e->hist[seqs[i]].size();
      if (p >= e->cfg.max_seq_len) return bad(e, DS_ENGINE_ERR_CAPACITY, "sequence too long");
      b.tok.push_back(tokens[i]);
      b.st.push_back({seqs[i], p});
      b.out_rows.push_back(i);
    }
    b.want_logits = logits != nullptr;
    const double t0 = now();
    // This ABI consumes one token per request. With independent streams,
    // even one miss forces a target pass; at scale that happens every
    // tick. Only keep speculating on aligned continuations. A false
    // positive costs a verification, never an unverified output.
    int count = e->drafts;
    if (count < 0 && !logits) {
      count = n == 1 ? DRAFT : 3;
      if (n > 2) {
        const auto& h = e->hist[seqs[0]];
        const size_t suffix = std::min<size_t>(h.size(), 8);
        for (int i = 1; i < n; ++i) {
          const auto& other = e->hist[seqs[i]];
          if (tokens[i] != tokens[0] || h.size() != other.size() ||
              !std::equal(h.end() - suffix, h.end(), other.end() - suffix)) {
            count = 0;
            break;
          }
        }
      }
    }
    if (count && !logits) e->speculate(b, next, count);
    else {
      for (auto st : b.st) e->queue[st.seq].clear();
      e->run(b, next, logits);
    }
    e->stats.decode_seconds += now() - t0;
    e->stats.decode_tokens += n;
    return DS_ENGINE_OK;
  });
}

int32_t ds_engine_decode_step_multi(ds_engine* e, int32_t n, const int32_t* seqs, const int32_t* tokens,
                                    int32_t stride, int32_t* out, int32_t* counts) {
  return guarded(e, [&]() -> int32_t {
    if (n < 1 || n > e->cfg.max_seqs || !seqs || !tokens || stride < 1 || !out || !counts)
      return bad(e, DS_ENGINE_ERR_ARG, "bad multi argument");
    Batch b;
    b.decode = true;
    std::vector<bool> seen(e->cfg.max_seqs);
    for (int i = 0; i < n; ++i) {
      const int seq = seqs[i];
      if (seq < 0 || seq >= e->cfg.max_seqs || seen[seq] || tokens[i] < 0 || tokens[i] >= VOCAB)
        return bad(e, DS_ENGINE_ERR_ARG, "bad sequence or token");
      seen[seq] = true;
      const int pos = e->hist[seq].size();
      if (pos >= e->sequence_limit) return bad(e, DS_ENGINE_ERR_CAPACITY, "sequence too long");
      b.st.push_back({seq, pos});
      b.tok.push_back(tokens[i]);
      b.out_rows.push_back(i);
    }
    const double t0 = now();
    // Don't consume legacy lookahead: every input participates in the
    // same verification, regardless of any other request's hit rate.
    for (auto st : b.st) e->queue[st.seq].clear();
    int count = e->drafts;
    if (count < 0) {
      // With local attention the five-proposal path won each measured
      // mixed-traffic bucket through 512. TP retains its resident cutoffs.
      if (e->sh.dp) count = DRAFT;
      else if (e->resident(n)) count = n == 1 ? DRAFT : n <= 4 ? 3 : 2;
      else count = n <= 32 || (n > 96 && n <= 128) ? DRAFT : 3;
    }
    count = std::min(count, stride - 1);
    if (count && (e->resident(n) || e->ranks[0]->experts)) {
      e->speculate(b, out, count, stride, counts);
    } else {
      std::vector<int> next(n);
      e->run(b, next.data(), nullptr);
      for (int i = 0; i < n; ++i) {
        counts[i] = 1;
        out[size_t(i) * stride] = next[i];
      }
    }
    e->stats.decode_seconds += now() - t0;
    for (int i = 0; i < n; ++i) e->stats.decode_tokens += counts[i];
    return DS_ENGINE_OK;
  });
}

int32_t ds_engine_seq_len(const ds_engine* e, int32_t seq) {
  return e && seq >= 0 && seq < e->cfg.max_seqs ? (int32_t)e->hist[seq].size() : DS_ENGINE_ERR_ARG;
}
int32_t ds_engine_seq_reset(ds_engine* e, int32_t seq) {
  if (!e || seq < 0 || seq >= e->cfg.max_seqs) return DS_ENGINE_ERR_ARG;
  e->hist[seq].clear();
  e->queue[seq].clear();
  return DS_ENGINE_OK;
}
void ds_engine_get_stats(const ds_engine* e, ds_engine_stats* out) { if (e && out) *out = e->stats; }
const char* ds_engine_last_error(const ds_engine* e) { return e ? e->error.c_str() : "no engine"; }

}  // extern "C"
