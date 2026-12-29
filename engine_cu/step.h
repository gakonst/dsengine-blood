// Resident decode: one grid per GPU, one block cohort per token.
#pragma once
#include "common.h"

namespace ds {

struct alignas(16) DecLayer {
  const bf16 *attn_norm, *ffn_norm, *q_norm, *kv_norm, *gate;
  const float *gate_bias, *gate_bias_other, *sink, *hc_fn[2], *hc_base[2], *hc_scale[2];
  const uint8_t *wq_a, *wq_a_s, *wkv, *wkv_s, *wq_b, *wq_b_s, *wo_a, *wo_a_s, *wo_b, *wo_b_s;
  const uint8_t *sh[3], *sh_s[3], *ex[3], *ex_s[3];
  size_t ex_w_bytes[3], ex_s_bytes[3];
  const bf16 *comp_wkv, *comp_wgate, *comp_norm, *idx_wk, *idx_knorm, *idx_wproj;
  const uint8_t *idx_wq_b, *idx_wq_b_s;
  const uint8_t *eng_wkv, *eng_wkv_s;
  const bf16 *eng_q, *eng_k;
  EngramTable eng;
  const float2* rope;
  bf16 *win, *comp, *keys;
  float* comp_state;
  int ratio, clen, eng_id;
};

constexpr int STEP_MAX = 32, DRAFT = 5, MTP = 3, MARKOV = 256, NOISE = 128799;
constexpr int MTP_EXPERTS = 128, MTP_TOPK = 3;
constexpr int DEC_NB_MAX = 160, DEC_BAR = 18;
// Buffers written by one phase and read by the next. One instance per token per GPU; peers write recv/ekv/flag.
struct DecShared {
  uint64_t recv[2][8][DIM];  // partial sums pushed by each rank: after attention, after the experts
  float reduced[2][DIM];
  alignas(64) uint8_t packed[HEADS * HD / 2];
  float packed_scale[HEADS * HD / 64];
  int position;
  int routed, expert[TOPK], slot[TOPK];
  bf16 ekv[ENG_N];
  unsigned flag[8];       // last cross-GPU barrier each peer has passed into
  unsigned count[LAYERS + 1][DEC_BAR];
  unsigned error;
  alignas(64) bf16 qa[QLORA];
  alignas(64) bf16 kv[HD];
  alignas(64) bf16 q[HEADS * HD];
  alignas(64) bf16 o[HEADS * HD];
  alignas(64) bf16 o1[OGROUPS * OLORA];
  alignas(64) bf16 iq[IDX_H * IDX_D];
  alignas(64) bf16 gate[TOPK + 1][INTER];
  alignas(64) bf16 up[TOPK + 1][INTER];
  alignas(64) float mix_raw[2][128][MIX];
  alignas(64) float mix[2][MIX];
  alignas(64) float cv[2][HD];
  float wproj[IDX_H], glog[EXPERTS];
  float score[HEADS][WIN + IDX_TOPK];
  int topk[IDX_TOPK];
#ifdef DS_PROFILE
  long long clock[LAYERS + 1][DEC_BAR][2];  // block 0: arrival at and release from each barrier
  long long lap[24], last;                  // block 0: cycles per code section
#endif
};

struct DecArgs {
  const DecLayer* L;
  DecShared* peer[8];  // peer[rank] is this GPU's own
  const bf16 *embed, *norm, *head;
  int64_t erows[2][ENG_COLS];
  float* best;   // pinned host memory, one entry per block: its best logit and row
  int* best_i;
  float* idx_scores;
  uint32_t* idx_cand;
  float* logits;  // rank-local vocabulary shard; copied to the host only on request
  int rank, tp, hl, gl, il, vl, ring, lb, le, cand_words, engram;
  int tok, seq, pos, blocks;
  int offset, group;     // contiguous rows of one sequence
  bool draft;             // non-causal draft attention over noise rows
  bf16* hidden;           // mean of the target residual streams
  float* shadow;          // half-pair compressor state for uncommitted positions
  unsigned step;  // counts from 1, the same on every GPU
};
struct StepArgs { DecArgs row[STEP_MAX]; };
void decode_step(const StepArgs& a, int rows, cudaStream_t s);

}  // namespace ds
