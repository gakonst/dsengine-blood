// Runs one planned step through the cache code of the real kernels, on a CPU, and checks every row it touches.
//
// Built for the emulator of ../kernels, so row addresses, the ring kernels and the packing kernel are the ones that run
// on a GPU. Only the attention arithmetic is left out. Each cached row carries the identity of the token that wrote it.
//
//   g++ -std=c++17 -O2 -shared -fPIC -DDS_CPU_EMU -I../kernels/include -I../kernels/src -I../abi fixtures/kernel_rows.cpp -o kernel_rows.so
#include "csa_attn.cuh"
#include "csa_indexer.cuh"

namespace {

constexpr int kD = 512, kWin = 528, kLat = 288;

// Packing keeps values of 0 and 6 exactly when each group of 16 has one 6. Bit i of an identity is element 8 * i + 1.
float bit(uint64_t id, int i) { return i % 8 == 0 ? 6.0f : i % 8 == 1 && i / 8 < 64 ? 6.0f * float(id >> (i / 8) & 1) : 0.0f; }

uint64_t unpack(const uint8_t* row, int elements) {
  uint64_t id = 0;
  for (int i = 1; i < elements; i += 8)
    if (row[i / 2] >> 4) id |= 1ull << (i / 8);
  return id;
}

#define CHECK(ok, ...)                                                   \
  if (!(ok)) {                                                           \
    std::fprintf(stderr, "layer %u step %llu: ", l->layer_idx, (unsigned long long)p->step_id); \
    std::fprintf(stderr, __VA_ARGS__);                                   \
    std::fprintf(stderr, "\n");                                          \
    return 1;                                                            \
  }

}  // namespace

// want[s * stride + p]: identity of the token at position p of batch row s. Window rows before a row's first position may
// be missing if the step rebuilds its ring. *rows counts the rows that were read and right.
extern "C" __attribute__((visibility("default"))) int32_t kernel_rows_step(const DsBatchPlan* p, const DsLayerSpec* l,
                                                                           const DsWeightHandle* cache, int32_t n, const uint64_t* want,
                                                                           int32_t stride, uint64_t* rows) {
  const int T = int(p->num_tokens), S = int(p->num_seqs);
  const auto* pos = ds::as_ptr<int32_t>(p->positions_ptr);
  const auto* cu = ds::as_ptr<int32_t>(p->cu_seqlens_q_ptr);
  const auto* ring_slot = ds::as_ptr<int32_t>(p->swa_slot_mapping_ptr);
  const auto* mask = ds::as_ptr<uint8_t>(p->swa_reinit_mask_ptr);
  std::vector<uint8_t> chunk(size_t(T) * kWin);
  std::vector<float> latent(size_t(T) * kD), key(size_t(T) * 128);
  std::vector<int32_t> topk(size_t(T) * DS_IO_INDEX_TOPK, -1);
  for (int t = 0; t < T; ++t) {
    const int s = ds::upper_owner(cu, S, t);
    CHECK(cu[s] <= t && t < cu[s + 1], "token %d belongs to no row", t);
    if (ring_slot[t] < 0) continue;  // padding, or a row whose request ended
    const uint64_t id = want[size_t(s) * stride + pos[t]];
    std::memcpy(&chunk[size_t(t) * kWin], &id, 8);
    for (int i = 0; i < kD; ++i) latent[size_t(t) * kD + i] = bit(id, i);
    for (int i = 0; i < 128; ++i) key[size_t(t) * 128 + i] = bit(id, i);
  }
  float dummy = 0;
  std::vector<DsWeightHandle> w(cache, cache + n);
  auto bind = [&](uint32_t kind, void* at, size_t bytes) { w.push_back({uint64_t(uintptr_t(at)), bytes, DS_DTYPE_F32, int32_t(l->layer_idx), kind, 0}); };
  bind(DS_IO_ATTN_Q, &dummy, 4);
  bind(DS_IO_ATTN_SINK, &dummy, 4);
  bind(DS_IO_ATTN_OUT, &dummy, 4);
  bind(DS_IO_KV_CHUNK, chunk.data(), chunk.size());
  DsBatchPlan plan = *p;
  plan.indexer_topk_ptr = uint64_t(uintptr_t(topk.data()));

  ds::AttnArgs a;
  ds::RingArgs g;
  const int32_t rc = ds::attn_args(&plan, l, w.data(), int32_t(w.size()), &a, &g);
  CHECK(rc == DS_OK, "the attention kernel refuses the plan with status %d", rc);
  CHECK(a.ring && a.R >= a.window, "no ring");

  ds::IndexArgs x{};
  const bool compressed = l->kv_source_layer >= 0;
  if (compressed) {
    x.pool = ds::as_ptr<uint8_t>(p->indexer_pool_base_ptr);
    x.table = a.table; x.pos = a.pos; x.cu_q = a.cu_q; x.cu_k = ds::as_ptr<int32_t>(p->cu_seqlens_k_ptr);
    x.T = T; x.S = S; x.block = a.block; x.max_blocks = a.max_blocks; x.ratio = l->layer_idx < 20 ? 2 : 1;
    if (uint32_t(l->kv_source_layer) == l->layer_idx) {
      ds::PackArgs k{latent.data(), key.data(), ds::as_ptr<int32_t>(p->slot_mapping_ptr), const_cast<uint8_t*>(a.kv_pool), const_cast<uint8_t*>(x.pool), kD};
      DS_LAUNCH(dim3(T), dim3(kD / 16), nullptr, (k), ds::kv_pack_kernel);
    }
  }
  if (plan.flags & DS_FLAG_HAS_SWA_REINIT) DS_LAUNCH(dim3(S, 16), dim3(33), nullptr, (g), ds::swa_reinit_kernel);

  for (int t = 0; t < T; ++t) {
    if (ring_slot[t] < 0) continue;
    const int s = ds::upper_owner(cu, S, t);
    const uint64_t* ids = want + size_t(s) * stride;
    bool fp4;
    for (int k = 0; k < a.window; ++k) {
      const int q = pos[t] - a.window + 1 + k;
      const uint8_t* row = ds::attn_row(a, t, s, k, &fp4);
      if (q < 0) { CHECK(!row, "query %d sees position %d", t, q); continue; }
      if (!row) { CHECK((plan.flags & DS_FLAG_HAS_SWA_REINIT) && mask[s] && q < pos[cu[s]], "row %d position %d: window row %d is missing", s, pos[t], q); continue; }
      uint64_t id;
      std::memcpy(&id, row, 8);
      CHECK(id == ids[q], "row %d position %d: window row %d belongs to another token", s, pos[t], q);
      ++*rows;
    }
    if (!compressed) continue;
    const int seen = ds::visible(x, t, s);
    CHECK(seen == (pos[t] + 1) / x.ratio, "row %d position %d sees %d compressed rows", s, pos[t], seen);
    for (int c = 0; c < seen; ++c) {
      topk[size_t(t) * DS_IO_INDEX_TOPK] = c;
      const uint8_t *row = ds::attn_row(a, t, s, a.window, &fp4), *key_row = ds::index_row(x, s, c);
      const uint64_t id = ids[c * x.ratio + x.ratio - 1];
      CHECK(row && fp4 && unpack(row, kD) == id, "row %d position %d: compressed row %d belongs to another token", s, pos[t], c);
      CHECK(key_row && unpack(key_row, 128) == (id & 0xffff), "row %d position %d: index key %d belongs to another token", s, pos[t], c);
      *rows += 2;
    }
  }
  DS_LAUNCH(dim3(g.Tk), dim3(33), nullptr, (g), ds::swa_store_kernel);
  return 0;
}
