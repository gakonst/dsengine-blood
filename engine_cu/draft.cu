// DSpark: project the target's last three attention inputs into a shared
// conditioning stream. The three MTP layers each maintain their own window
// over that stream. Noise rows are transient and never enter those windows.
#include "draft.h"
#include <algorithm>
#include <array>
#include <cmath>

using namespace ds;

namespace ds {
__global__ void capture_kernel(const bf16* h, bf16* out, int stage) {
  const int row = blockIdx.x;
  for (int i = threadIdx.x; i < DIM; i += blockDim.x) {
    float sum = 0;
    for (int k = 0; k < HC; ++k) sum += b2f(h[(size_t(row) * HC + k) * DIM + i]);
    out[(size_t(row) * MTP + stage) * DIM + i] = f2b(sum / HC);
  }
}
void draft_capture(Rank& R, int rows, int stage) {
  capture_kernel<<<rows, 256, 0, R.s>>>(R.h, R.hidden, stage);
  DS_LAUNCHED();
}

__global__ void markov_kernel(float* logits, const bf16* embed, const bf16* head, int n, const int* ids) {
  const int j = blockIdx.y;
  logits += size_t(j) * DRAFT * n;
  embed += size_t(ids[j]) * MARKOV;
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= n) return;
  float v = 0;
  const int lane = threadIdx.x & 31;
  const auto* w = head + size_t(row) * MARKOV;
  for (int i = lane; i < MARKOV; i += 32) v += b2f(w[i]) * b2f(embed[i]);
  for (int i = 16; i; i >>= 1) v += __shfl_down_sync(~0u, v, i);
  if (lane == 0) logits[row] += v;
}
}  // namespace ds

void ds_engine::seed_draft(Rank& R, int m) {
  auto project = [&](QW w, const uint8_t* a, const uint8_t* sa, bf16* y, int n) {
    const MMJob job{w.w, w.s, a, sa, nullptr, y, w.n16, w.kb, m, n};
#ifdef DS_PREFILL_LT
    if (R.lt && lt_dense(R.lt, job, false, R.s)) return;
#endif
    mm_dense(false, job, R.s);
  };
  quant_rows(R.hidden, m, MTP * DIM, R.main_q, R.main_s, R.s);
  project(R.main_proj, R.main_q, R.main_s, R.y, DIM);
  norm_quant(R.y, m, DIM, R.main_norm, nullptr, R.a1, R.sa1, R.s);
  for (int l = LAYERS; l < LAYERS + MTP; ++l) {
    project(R.L[l].wkv, R.a1, R.sa1, R.kvr, HD);
    kv_post(R.kvr, R.L[l].kv_norm, R.st, m, RopeTab{R.rope[0]}, R.win[l], ring, R.s);
  }
}

// A decode call still commits exactly one input per sequence. A correct
// prediction only saves work on a later call that presents that input.
// Position-indexed KV beyond the logical end is invisible. The ring has
// DRAFT extra slots; no provisional write can evict a still-live window.
void ds_engine::speculate(Batch& b, int* next, int count) {
  // A request can move across the resident cutoff while it has queued
  // predictions. The two paths have different accumulation orders; never
  // serve a prediction that the other path verified.
  const bool batch = !resident(b.st.size()) && ranks[0]->experts;
  std::vector<int> misses;
  std::vector<std::pair<int, int>> promote;
  for (int i = 0; i < int(b.st.size()); ++i) {
    const auto st = b.st[i];
    auto& q = queue[st.seq];
    if (q.empty() || q.front().batched != batch || q.front().input != b.tok[i]) {
      q.clear();
      misses.push_back(i);
      continue;
    }
    const auto pred = q.front();
    q.erase(q.begin());
    if (!(st.pos & 1)) promote.emplace_back(st.seq, pred.slot);
    hist[st.seq].push_back(token_map[b.tok[i]]);
    next[i] = pred.output;
  }

  // Only an even position writes the live first half of a pair.
  // Wake the worker group once, not once per accepting sequence.
  if (!promote.empty()) each_rank([&](Rank& R) {
    for (auto [seq, slot] : promote) {
      for (int j = 0; j < 3; ++j) {
        const float* src = R.shadow + ((size_t(seq) * DRAFT + slot) * 3 + j) * 2 * HD;
        CK(cudaMemcpyAsync(R.comp_state[j] + size_t(seq) * 2 * HD, src,
                           2 * HD * sizeof(float), cudaMemcpyDeviceToDevice, R.s));
      }
    }
  });
  static const bool trace = getenv("DS_DRAFT_TRACE") != nullptr;
  if (trace) fprintf(stderr, "[draft] rows=%zu hits=%zu width=%d\n", b.st.size(), b.st.size() - misses.size(), count);

  // Match the target path to the input batch, not the varying number
  // of misses. The resident grid is limited to STEP_MAX rows. Larger
  // groups use bucketed graphs and the full prefill workspace.
  const int capacity = batch ? max_out : std::min(STEP_MAX, ranks[0]->dec_blocks / 4);
  const int width = capacity / std::max(DRAFT, count + 1);
  for (int base = 0; base < int(misses.size()); base += width) {
    const int n = std::min(width, int(misses.size()) - base);
    Batch draft, verify;
    draft.draft = true;
    verify.decode = verify.verify = true;
    verify.batched = batch;
    std::vector<std::array<int, DRAFT + 1>> ids(n);
    for (int j = 0; j < n; ++j) {
      const int i = misses[base + j];
      ids[j][0] = b.tok[i];
      for (int p = 0; p < DRAFT; ++p) {
        draft.tok.push_back(p ? NOISE : b.tok[i]);
        draft.st.push_back({b.st[i].seq, b.st[i].pos + p, p});
      }
    }
    if (!batch) ++dec_step;
    each_rank([&](Rank& R) { batch ? forward(R, draft) : forward_step(R, draft); });

    // Markov correction at position p depends on the winner at p-1.
    // Only the per-rank maxima cross PCIe, not the vocabulary logits.
    for (int p = 0; p < count; ++p) {
      each_rank([&](Rank& R) {
        for (int j = 0; j < n; ++j) R.p_tok[j] = ids[j][p];
        CK(cudaMemcpyAsync(R.tok, R.p_tok, n * sizeof(int), cudaMemcpyHostToDevice, R.s));
        float* row = R.logits + size_t(p) * sh.vl;
        markov_kernel<<<dim3((sh.vl + 7) / 8, n), 256, 0, R.s>>>(
            row, R.markov_embed, R.markov_head, sh.vl, R.tok);
        DS_LAUNCHED();
        argmax_rows(row, n, sh.vl, R.best_v, R.best_i, R.s, DRAFT);
        CK(cudaMemcpyAsync(R.p_best_v, R.best_v, n * sizeof(float), cudaMemcpyDeviceToHost, R.s));
        CK(cudaMemcpyAsync(R.p_best_i, R.best_i, n * sizeof(int), cudaMemcpyDeviceToHost, R.s));
        CK(cudaStreamSynchronize(R.s));
      });
      for (int j = 0; j < n; ++j) {
        float best = -INFINITY;
        for (auto& r : ranks)
          if (r->p_best_v[j] > best) best = r->p_best_v[j], ids[j][p + 1] = r->r * sh.vl + r->p_best_i[j];
        if (!std::isfinite(best)) throw std::runtime_error("non-finite draft logits");
      }
    }
    std::vector<int> start(n + 1), greedy(n * (count + 1));
    for (int j = 0; j < n; ++j) {
      const auto st = b.st[misses[base + j]];
      const int length = std::min(count + 1, cfg.max_seq_len - st.pos);
      for (int p = 0; p < length; ++p) {
        verify.out_rows.push_back(verify.tok.size());
        verify.tok.push_back(ids[j][p]);
        verify.st.push_back({st.seq, st.pos + p, p});
      }
      start[j + 1] = verify.tok.size();
    }
    run_batch(verify, greedy.data(), nullptr);
    for (int j = 0; j < n; ++j) {
      const int i = misses[base + j];
      const auto st = b.st[i];
      hist[st.seq].resize(st.pos + 1);
      next[i] = greedy[start[j]];
      for (int k = start[j] + 1; k < start[j + 1] && verify.tok[k] == greedy[k - 1]; ++k)
        queue[st.seq].push_back({verify.tok[k], greedy[k], k - start[j] - 1, batch});
    }
  }
  checkpoint(b);
}
