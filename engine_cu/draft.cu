// DSpark: project the target's last three attention inputs into a shared
// conditioning stream. The three MTP layers each maintain their own window
// over that stream. Noise rows are transient and never enter those windows.
#include "draft.h"
#include <algorithm>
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

__global__ void markov_kernel(float* logits, const bf16* embed, const bf16* head, int n) {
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

void ds_engine::seed_draft(Rank& R, const Batch& b) {
  const int m = b.tok.size();
  if (b.decode || m == 1) {
    std::copy(b.st.begin(), b.st.end(), R.p_st);
    CK(cudaMemcpyAsync(R.st, R.p_st, m * sizeof(SeqTok), cudaMemcpyHostToDevice, R.s));
  }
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
  std::vector<int> misses;
  for (int i = 0; i < int(b.st.size()); ++i) {
    const auto st = b.st[i];
    auto& q = queue[st.seq];
    if (q.empty() || q.front().input != b.tok[i]) {
      q.clear();
      misses.push_back(i);
      continue;
    }
    const auto pred = q.front();
    q.erase(q.begin());
    if (!(st.pos & 1)) {
      // The first half of a compressor pair is the only non-positioned state.
      each_rank([&](Rank& R) {
        for (int j = 0; j < 3; ++j) {
          const float* src = R.shadow + ((size_t(st.seq) * DRAFT + pred.slot) * 3 + j) * 2 * HD;
          CK(cudaMemcpyAsync(R.comp_state[j] + size_t(st.seq) * 2 * HD, src,
                             2 * HD * sizeof(float), cudaMemcpyDeviceToDevice, R.s));
        }
      });
    }
    hist[st.seq].push_back(token_map[b.tok[i]]);
    next[i] = pred.output;
  }

  // Bound each launch even for an explicit override at high concurrency.
  const int width = std::min(STEP_MAX, ranks[0]->dec_blocks / 4) / (DRAFT + 1);
  for (int base = 0; base < int(misses.size()); base += width) {
    const int n = std::min(width, int(misses.size()) - base);
    Batch draft, verify;
    draft.draft = true;
    verify.decode = verify.verify = true;
    int ids[STEP_MAX][DRAFT + 1] = {};
    for (int j = 0; j < n; ++j) {
      const int i = misses[base + j];
      ids[j][0] = b.tok[i];
      for (int p = 0; p < DRAFT; ++p) {
        draft.tok.push_back(p ? NOISE : b.tok[i]);
        draft.st.push_back({b.st[i].seq, b.st[i].pos + p});
      }
    }
    ++dec_step;
    each_rank([&](Rank& R) { forward_step(R, draft); });

    // Markov correction at position p depends on the winner at p-1.
    // Only the per-rank maxima cross PCIe, not the vocabulary logits.
    for (int p = 0; p < count; ++p) {
      each_rank([&](Rank& R) {
        for (int j = 0; j < n; ++j) {
          float* row = R.logits + size_t(j * DRAFT + p) * sh.vl;
          markov_kernel<<<(sh.vl + 7) / 8, 256, 0, R.s>>>(
              row, R.markov_embed + size_t(ids[j][p]) * MARKOV, R.markov_head, sh.vl);
          DS_LAUNCHED();
          argmax_rows(row, 1, sh.vl, R.best_v + j, R.best_i + j, R.s);
        }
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
    int start[STEP_MAX + 1] = {}, greedy[STEP_MAX];
    for (int j = 0; j < n; ++j) {
      const auto st = b.st[misses[base + j]];
      const int length = std::min(count + 1, cfg.max_seq_len - st.pos);
      for (int p = 0; p < length; ++p) {
        verify.out_rows.push_back(verify.tok.size());
        verify.tok.push_back(ids[j][p]);
        verify.st.push_back({st.seq, st.pos + p});
      }
      start[j + 1] = verify.tok.size();
    }
    run_batch(verify, greedy, nullptr);
    for (int j = 0; j < n; ++j) {
      const int i = misses[base + j];
      const auto st = b.st[i];
      hist[st.seq].resize(st.pos + 1);
      next[i] = greedy[start[j]];
      for (int k = start[j] + 1; k < start[j + 1] && verify.tok[k] == greedy[k - 1]; ++k)
        queue[st.seq].push_back({verify.tok[k], greedy[k], k - start[j] - 1});
    }
  }
  checkpoint(b);
}
