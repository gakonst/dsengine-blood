// Engine state: one Rank per GPU, tensor-parallel over all layers.
//
// Each rank holds its slice of every layer: attention heads, output groups and expert weights
// are split evenly (whole routed experts on eight ranks); norms, routing, index and caches are replicated. A layer therefore needs
// two reductions, one after attention and one after the experts, read directly from peer memory.
#pragma once
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "common.h"
#include "step.h"
#include "ds_engine.h"

namespace ds {

constexpr int KV_SRC[] = {2, 8, 14, 20};
constexpr int IDX_SRC[] = {2, 8, 14, 20, 24, 28, 32, 36};
constexpr int CAND_SRC = 20;
constexpr int ENG_LAYERS[] = {1, 14};
// (layer, expert) pairs hidden from non-BOS tokens by ds_engine_config.bos_expert_guard.
constexpr int BOS_EXPERTS[][2] = {
    {15, 355}, {16, 3},   {18, 147}, {20, 180}, {21, 320}, {22, 121}, {23, 268}, {24, 339},
    {25, 244}, {26, 170}, {27, 223}, {28, 7},   {29, 18},  {29, 243}, {30, 50},  {31, 370},
    {33, 332}, {34, 344}, {35, 282}, {35, 316}, {35, 364}, {37, 290}};
inline int source_of(const int* v, int n, int layer) {  // index of the last source <= layer, or -1
  int at = -1;
  for (int i = 0; i < n; ++i)
    if (v[i] <= layer) at = i;
  return at;
}
inline int kv_src(int l) { return source_of(KV_SRC, 4, l); }
inline int ratio_of(int l) { return l < 2 ? 0 : l < 20 ? 2 : 1; }

struct LayerW {
  bool loaded = false;
  bf16 *attn_norm, *ffn_norm, *q_norm, *kv_norm, *gate;
  float *gate_bias, *gate_bias_other, *sink, *hc_fn[2], *hc_base[2], *hc_scale[2];
  QW wq_a, wkv, wq_b, wo_a, wo_b, sh[3];  // sh: shared expert w1, w2, w3
  QW ex[3];                               // expert 0; expert e is at e * stride
  size_t ex_w[3], ex_s[3];
  bf16 *comp_wkv = nullptr, *comp_wgate = nullptr, *comp_norm = nullptr, *idx_wk = nullptr, *idx_knorm = nullptr;
  QW idx_wq_b;
  bf16* idx_wproj = nullptr;
  QW eng_wkv;
  bf16 *eng_q = nullptr, *eng_k = nullptr;
};

struct Shape {
  int tp, hl, gl, il, vl;  // heads, output groups, expert hidden units and vocab rows per rank
  int expert_width() const { return tp == 8 ? INTER : il; }
  int expert_count() const { return tp == 8 ? EXPERTS / 8 : EXPERTS; }
  explicit Shape(int tp) : tp(tp), hl(HEADS / tp), gl(OGROUPS / tp), il(INTER / tp), vl(VOCAB / tp) {}
};

void reduce_slice(const float* const* parts, bf16* const* outputs, int rank, int tp, size_t n, cudaStream_t s);
struct ExpertScratch;
struct PrefillLt;
struct Rank {
  ExpertScratch* experts = nullptr;
  PrefillLt* lt = nullptr;
  int r = 0, gpu = 0, first_expert = 0, local_experts = EXPERTS;
  cudaStream_t s = nullptr;
  std::vector<void*> dev, host;
  size_t bytes = 0;
  LayerW L[LAYERS + MTP];
  QW main_proj;
  bf16 *main_norm = nullptr, *draft_norm = nullptr, *markov_embed = nullptr, *markov_head = nullptr;
  bf16* hidden = nullptr;
  uint8_t *main_q = nullptr, *main_s = nullptr;
  float* shadow = nullptr;
  bf16 *embed = nullptr, *norm = nullptr, *head = nullptr;
  uint8_t *eng_w[2] = {}, *eng_s[2] = {};
  float2* rope[2] = {};  // 0: window-only layers, 1: layers with compressed KV

  // caches
  bf16* win[LAYERS + MTP] = {};            // [seq][ring][HD]
  bf16 *comp[4] = {}, *keys[4] = {};  // [seq][clen][HD], [seq][clen][IDX_D]
  float* comp_state[4] = {};
  bf16* ckpt = nullptr;  // window copies: [seq][slot][layer][WIN][HD], see truncate.cu

  // per-batch buffers
  int *tok, *topk, *ridx, *col, *wsel, *tokslot, *offs, *best_i;
  SeqTok* st;
  bf16 *h, *x, *y, *qa, *kvr, *q, *o1, *iq, *g, *u, *ekv;
  uint8_t *a1, *sa1, *aq, *saq, *ao, *sao, *a2, *sa2, *ae, *sae, *ea, *esa;
  float *mix[2], *part[2], *ckv, *cscore, *wproj, *scores, *glog, *rwt, *ex, *shout, *logits, *best_v;
  uint32_t* cand;
  int64_t* erows;
  MMJob* jobs;
  // pinned mirrors
  int *p_tok, *p_ridx, *p_col, *p_wsel, *p_tokslot, *p_offs, *p_best_i;
  SeqTok* p_st;
  int64_t* p_erows;
  MMJob* p_jobs;
  float *p_logits, *p_best_v;
  std::vector<cudaEvent_t> ev;

  DecShared* dec = nullptr;
  DecLayer* dec_layers = nullptr;
  float* p_dec_best = nullptr;
  int *p_dec_best_i = nullptr, dec_blocks = 0;

  template <class T>
  T* alloc(size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T) + 64));
    dev.push_back(p);
    bytes += n * sizeof(T);
    return (T*)p;
  }
  template <class T>
  T* pin(size_t n) {
    void* p = nullptr;
    CK(cudaMallocHost(&p, n * sizeof(T)));
    host.push_back(p);
    return (T*)p;
  }
};

void init_experts(Rank&, int m, int il);
void free_experts(ExpertScratch*);
void grouped_experts(Rank&, const LayerW&, int m, int il);

#ifdef DS_PREFILL_LT
void init_lt(Rank&, int max_m);
void destroy_lt(PrefillLt*);
bool lt_dense(PrefillLt*, const MMJob&, bool f32, cudaStream_t);
void lt_bf16(PrefillLt*, const bf16*, int m, int k, const bf16*, int n, float*, bool round, cudaStream_t);
#endif

// Barrier that gives up when another participant has failed, so one error cannot hang the rest.
class Gate {
 public:
  explicit Gate(int n) : n_(n) {}
  void wait() {
    uint64_t g = gen_.load(std::memory_order_acquire);
    if (count_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_) {
      count_.store(0, std::memory_order_relaxed);
      gen_.fetch_add(1, std::memory_order_release);
      return;
    }
    while (gen_.load(std::memory_order_acquire) == g) {
      if (failed.load(std::memory_order_relaxed)) throw std::runtime_error("another GPU worker failed");
      __builtin_ia32_pause();
    }
  }
  std::atomic<bool> failed{false};

 private:
  int n_;
  std::atomic<int> count_{0};
  std::atomic<uint64_t> gen_{0};
};

// One long-lived thread per GPU. A step wakes them all and waits for them all; they spin briefly
// between steps so that a decode loop does not pay for a wake-up each time.
class Workers {
 public:
  explicit Workers(int n) : done_(0), n_(n) {
    for (int i = 0; i < n; ++i) th_.emplace_back([this, i] { loop(i); });
  }
  ~Workers() {
    fn_ = nullptr;
    gen_.fetch_add(1, std::memory_order_release);
    gen_.notify_all();
    for (auto& t : th_) t.join();
  }
  void run(const std::function<void(int)>& f) {
    fn_ = &f;
    done_.store(0, std::memory_order_relaxed);
    gen_.fetch_add(1, std::memory_order_release);
    gen_.notify_all();
    while (done_.load(std::memory_order_acquire) != n_) __builtin_ia32_pause();
  }

 private:
  void loop(int i) {
    unsigned seen = 0;
    for (;;) {
      for (int k = 0; k < 20000 && gen_.load(std::memory_order_acquire) == seen; ++k) __builtin_ia32_pause();
      gen_.wait(seen, std::memory_order_acquire);
      ++seen;
      if (!fn_) return;
      (*fn_)(i);
      done_.fetch_add(1, std::memory_order_acq_rel);
    }
  }
  std::atomic<unsigned> gen_{0};
  std::atomic<int> done_;
  const std::function<void(int)>* fn_ = nullptr;
  int n_;
  std::vector<std::thread> th_;
};

struct Batch {
  std::vector<int> tok;
  std::vector<SeqTok> st;
  std::vector<int> out_rows;  // rows whose logits are wanted
  std::vector<int64_t> erows[2];
  int max_visible[3] = {0, 0, 0};  // most compressed positions any token sees, by ratio
  bool want_logits = false, decode = false, draft = false;
};

}  // namespace ds

struct ds_engine {
  ds_engine_config cfg{};
  std::string model_dir, token_map_path, error;
  ds::Shape sh{1};
  int ring = 0, clen[4] = {}, max_m = 0, max_slots = 0, max_out = 0, lb = 0, le = 0;
  std::vector<std::unique_ptr<ds::Rank>> ranks;
  std::vector<int> token_map;
  std::vector<std::vector<int>> hist;  // compressed token ids per sequence
  ds_engine_stats stats{};
  std::unique_ptr<ds::Gate> gate;
  std::unique_ptr<ds::Workers> workers;
  unsigned dec_step = 0;
  bool fused = false, dead = false;
  int drafts = 0;  // negative: adaptive
  struct Prediction { int input, output, slot; };
  std::vector<std::vector<Prediction>> queue;
  void seed_draft(ds::Rank& R, const ds::Batch& b);
  void speculate(ds::Batch& b, int* next, int count);
  void checkpoint(const ds::Batch& b);

  void create(const ds_engine_config& c);
  ~ds_engine();
  void load_weights();
  void alloc_buffers(ds::Rank& R);
  void each_rank(const std::function<void(ds::Rank&)>& f);
  // Append tokens (already validated) and run them. best/logits are per out_row.
  void run(ds::Batch& b, int* best, float* logits);
  void run_batch(ds::Batch& b, int* best, float* logits);

  // truncate.cu
  struct Kept {
    int lo = 0;    // window positions from lo on are still in the ring
    int mark = 0;  // where the copy in slot 0 ends, 0 if there is none
  };
  std::vector<Kept> kept;
  int truncate(int seq, int n);
  int ckpt_slots() const;
  void alloc_ckpt(ds::Rank& R);
  void forward(ds::Rank& R, const ds::Batch& b);
  void forward_step(ds::Rank& R, const ds::Batch& b);  // one resident grid for the batch
  void setup_fused(ds::Rank& R);
};
