// Cutting a sequence back to a prefix of itself: ds_engine_seq_truncate.
//
// The reasoning is in ../kv_cache/truncate_and_swa_spec.md; in short, of everything a sequence keeps
//   hist, comp, keys   are indexed by position and only ever appended to: a shorter length is enough
//   comp_state         holds half a group of two positions: not needed at an even length
//   win                is a ring: position p is gone once p + ring was written
// so only the last WIN positions of the window can be missing after a cut. A copy of them is
// kept at every multiple of CKPT_EVERY and where the last prefill ended, and a cut that goes
// back further than the ring ends at the nearest copy below.
#include "engine.h"

using namespace ds;

namespace {
constexpr int CKPT_EVERY = 4096;
constexpr int MARK_MIN = 64;  // tokens of a sequence in one batch that make it a prefill worth a copy
constexpr int RINGS = sizeof(Rank::win) / sizeof(bf16*);
static_assert(CKPT_EVERY % 2 == 0 && CKPT_EVERY >= WIN);

struct CkptArgs {
  bf16* win[RINGS];  // the window rings that exist, packed
  bf16* copy;        // [layer][WIN][HD]
  int layers, ring, seq, first, rows;  // positions first .. first + rows - 1
  bool restore;
};
}  // namespace

static __global__ void ckpt_kernel(CkptArgs a) {
  constexpr int Q = HD / 8;  // 16-byte words per row
  bf16 *ring = a.win[blockIdx.y] + (size_t)a.seq * a.ring * HD, *copy = a.copy + (size_t)blockIdx.y * WIN * HD;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < a.rows * Q; i += gridDim.x * blockDim.x) {
    uint4* r = (uint4*)(ring + (size_t)((a.first + i / Q) % a.ring) * HD) + i % Q;
    uint4* c = (uint4*)copy + i;
    if (a.restore) *r = *c;
    else *c = *r;
  }
}

// Copies the window that ends before position at to or from slot of seq, in stream order.
static void ckpt_copy(const ds_engine& e, Rank& R, int seq, int slot, int at, bool restore) {
  if (e.sh.dp) {
    if (seq % 8 != R.r) return;
    seq /= 8;
  }
  CkptArgs a{};
  for (bf16* w : R.win)
    if (w) a.win[a.layers++] = w;
  a.copy = R.ckpt + ((size_t)seq * e.ckpt_slots() + slot) * a.layers * WIN * HD;
  a.ring = e.ring, a.seq = seq, a.first = std::max(0, at - WIN), a.rows = at - a.first, a.restore = restore;
  ckpt_kernel<<<dim3(4, a.layers), 256, 0, R.s>>>(a);
  DS_LAUNCHED();
}

// Slot 0 is where the last prefill ended; slot k is position k * CKPT_EVERY.
int ds_engine::ckpt_slots() const { return 1 + cfg.max_seq_len / CKPT_EVERY; }

void ds_engine::alloc_ckpt(Rank& R) {
  size_t layers = 0;
  for (bf16* w : R.win) layers += w != nullptr;
  R.ckpt = R.alloc<bf16>((size_t)local_seqs() * ckpt_slots() * layers * WIN * HD);
}

// Every batch goes through here. A batch is at most ring - WIN positions of a sequence, so the
// window before any position it passed is still in the ring when it has run.
void ds_engine::run(Batch& b, int* best, float* logits) {
  run_batch(b, best, logits);
  checkpoint(b);
}

void ds_engine::checkpoint(const Batch& b) {
  struct Save { int seq, slot, at; };
  std::vector<Save> saves;
  kept.resize(cfg.max_seqs);
  for (size_t i = 0, j; i < b.st.size(); i = j) {
    const int seq = b.st[i].seq, from = b.st[i].pos;
    for (j = i + 1; j < b.st.size() && b.st[j].seq == seq; ++j) {}
    const int to = b.st[j - 1].pos + 1;
    Kept& k = kept[seq];
    if (from == 0) k = {};               // a new sequence: nothing of the old one counts
    if (from < k.mark) k.mark = 0;       // rewritten below the copy
    k.lo = std::max(k.lo, to - ring + (drafts ? DRAFT : 0));    // these positions were just overwritten
    for (int c = from / CKPT_EVERY + 1; c * CKPT_EVERY <= to; ++c) saves.push_back({seq, c, c * CKPT_EVERY});
    if (to - from >= MARK_MIN) {
      k.mark = (to - 2) & ~1;            // the same prompt again needs its last tokens computed
      saves.push_back({seq, 0, k.mark});
    }
  }
  if (saves.empty()) return;
  each_rank([&](Rank& R) {
    for (const Save& s : saves) ckpt_copy(*this, R, s.seq, s.slot, s.at, false);
  });
}

int ds_engine::truncate(int seq, int n) {
  auto& h = hist[seq];
  if (n >= (int)h.size()) return h.size();
  queue[seq].clear();
  kept.resize(cfg.max_seqs);
  Kept& k = kept[seq];
  int at = n & ~1;
  if (std::max(0, at - WIN) < k.lo) {
    // A copy at or below the length is current: whatever passes its position writes it again.
    int slot = at / CKPT_EVERY;
    const bool mark = k.mark > slot * CKPT_EVERY && k.mark <= at;
    at = mark ? k.mark : slot * CKPT_EVERY;
    if (mark) slot = 0;
    if (at) each_rank([&](Rank& R) { ckpt_copy(*this, R, seq, slot, at, true); });
    k.lo = std::max(0, at - WIN);
  }
  if (k.mark > at) k.mark = 0;
  h.resize(at);
  return at;
}

extern "C" int32_t ds_engine_seq_truncate(ds_engine* e, int32_t seq, int32_t new_len) {
  if (!e || seq < 0 || seq >= e->cfg.max_seqs || new_len < 0) return DS_ENGINE_ERR_ARG;
  if (e->dead) return DS_ENGINE_ERR_RUNTIME;
  try {
    return e->truncate(seq, new_len);
  } catch (const std::exception& x) {
    e->error = x.what();
    e->dead = true;
    return DS_ENGINE_ERR_RUNTIME;
  }
}
