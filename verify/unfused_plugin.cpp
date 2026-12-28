// The unfused baseline: every kernel family behind the plugin ABI as plain FP32 loops on the host, one stage at a time.
// It shares no code with oracle.h or with kernels/. Build with -DKIND=1 (CSA prefill), 2 (MXFP4 MoE), 3 (decode + SWA),
// 16 (mHC + norm + quant), 17 (router + permutation) or 18 (dense FP8 GEMM).
//
// DS_FAULT=<name> makes it wrong in one specific way. check_faults.sh runs the harness against every fault and fails if
// one goes unnoticed, which is what shows that a PASS from the harness means something.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#include "../abi/ds_kernel_plugin.h"
#include "../kernels/include/ds_kernel_io.h"
#include "../kernels_opt/include/kx_io.h"

namespace {

const char* g_fault = "";
bool fault(const char* name) { return !std::strcmp(g_fault, name); }

float g_fp8[256], g_fp4[16], g_scale[256];

void make_tables() {
  for (int c = 0; c < 128; ++c) {
    float v = (c & 7) * 0.001953125f;
    if (c >= 8) { v = 1.0f + (c & 7) * 0.125f; for (int e = c >> 3; e < 7; ++e) v *= 0.5f; for (int e = c >> 3; e > 7; --e) v *= 2.0f; }
    g_fp8[c] = c == 127 ? NAN : v;
    g_fp8[c + 128] = -g_fp8[c];
  }
  const float m[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  for (int c = 0; c < 16; ++c) g_fp4[c] = c < 8 ? m[c] : -m[c - 8];
  for (int c = 0; c < 255; ++c) g_scale[c] = std::exp2(float(c - 127));
  g_scale[255] = NAN;
}

// Nearest entry of an ascending table, ties to the even index.
int nearest(const float* t, int n, float a) {
  const int hi = std::clamp(int(std::lower_bound(t, t + n, a) - t), 1, n - 1), lo = hi - 1;
  const float dl = a - t[lo], dh = t[hi] - a;
  return dl < dh || (dl == dh && lo % 2 == 0) ? lo : hi;
}
uint8_t to_fp8(float v) { return uint8_t(nearest(g_fp8, 127, std::min(std::fabs(v), 448.0f)) + (std::signbit(v) ? 128 : 0)); }
uint8_t to_fp4(float v) { return uint8_t(nearest(g_fp4, 8, std::min(std::fabs(v), 6.0f)) + (std::signbit(v) ? 8 : 0)); }
int scale_above(float v) { int c = std::max(1, std::ilogb(v) + 126); while (g_scale[c] < v) ++c; return c; }
float peak(const float* x, int n) { float m = 0; for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(x[i])); return m; }

float bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t bf16_bits(float f) { f = bf16(f); uint32_t u; std::memcpy(&u, &f, 4); return uint16_t(u >> 16); }
float bf16_val(uint16_t b) { const uint32_t u = uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }

void fp8_round_trip(float* x, int n) {
  for (int b = 0; b < n; b += 32) {
    const float s = g_scale[scale_above(std::max(peak(x + b, 32), 1e-4f) * (1.0f / 448.0f))];
    for (int i = b; i < b + 32; ++i) x[i] = g_fp8[to_fp8(x[i] / s)] * s;
  }
}

void parallel(int n, const std::function<void(int)>& f) {
  std::atomic<int> next{0};
  std::vector<std::thread> ts;
  const int nt = std::min<int>(n, std::clamp<int>(int(std::thread::hardware_concurrency()), 1, 32));
  for (int t = 1; t < nt; ++t) ts.emplace_back([&] { for (int i; (i = next++) < n;) f(i); });
  for (int i; (i = next++) < n;) f(i);
  for (auto& t : ts) t.join();
}

template <class T> T* ptr(uint64_t p) { return reinterpret_cast<T*>(uintptr_t(p)); }
struct Io {
  const DsWeightHandle* w;
  int n;
  const DsWeightHandle* find(uint32_t k) const { for (int i = 0; i < n; ++i) if (w[i].kind == k) return w + i; return nullptr; }
  template <class T> T* get(uint32_t k) const { const DsWeightHandle* h = find(k); return h ? ptr<T>(h->device_ptr) : nullptr; }
};

// ---------------------------------------------------------------------------------------------------------------- MoE

int32_t run_moe(const DsBatchPlan* p, const DsLayerSpec* l, const Io& io) {
  const DsWeightHandle* h13 = io.find(DS_TENSOR_MOE_W13);
  const uint8_t *s13 = io.get<uint8_t>(DS_TENSOR_MOE_W13_SCALE), *w2 = io.get<uint8_t>(DS_TENSOR_MOE_W2), *s2 = io.get<uint8_t>(DS_TENSOR_MOE_W2_SCALE);
  const uint8_t *x13 = io.get<uint8_t>(DS_IO_MOE_SHARED_W13), *xs13 = io.get<uint8_t>(DS_IO_MOE_SHARED_W13_SCALE);
  const uint8_t *x2 = io.get<uint8_t>(DS_IO_MOE_SHARED_W2), *xs2 = io.get<uint8_t>(DS_IO_MOE_SHARED_W2_SCALE);
  const uint16_t* x = io.get<uint16_t>(DS_IO_MOE_X);
  float* y = io.get<float>(DS_IO_MOE_Y);
  if (!h13 || !s13 || !w2 || !s2 || !x || !y) return DS_ERR_MISSING_WEIGHT;
  const uint8_t* w13 = ptr<uint8_t>(h13->device_ptr);
  const int T = int(p->num_tokens), H = int(l->hidden_size), I = int(l->moe_inter), k = int(l->topk);
  const int E = int(h13->byte_size / (uint64_t(2 * I) * (H / 2))), base = fault("expert_base") ? 0 : int(l->expert_base);
  const int32_t* ids = ptr<int32_t>(p->moe_expert_ids_ptr);
  const float* rw = ptr<float>(p->moe_expert_weights_ptr);
  if (T <= 0 || !ids || !rw) return DS_ERR_BAD_PLAN;

  std::vector<float> xq(size_t(T) * H);
  parallel(T, [&](int t) {
    float* v = &xq[size_t(t) * H];
    for (int i = 0; i < H; ++i) v[i] = bf16_val(x[size_t(t) * H + i]);
    fp8_round_trip(v, H);
  });
  std::vector<std::vector<std::pair<int, float>>> rows(E + 1);
  for (int t = 0; t < T; ++t)
    for (int j = 0; j < (T == 1 && fault("single_token_topk") ? k - 1 : k); ++j) {
      const int e = ids[t * k + j] - base;
      if (e >= 0 && e < E) rows[e].push_back({t, fault("route_weight") ? 0.25f : rw[t * k + j]});
    }
  if (x13 && !fault("no_shared")) for (int t = 0; t < T; ++t) rows[E].push_back({t, 1.0f});
  if (fault("tail_tile")) for (auto& r : rows) if (r.size() > 16) r.resize(r.size() / 16 * 16);  // drops the last partial tile

  const auto weight_row = [&](const uint8_t* w, const uint8_t* s, bool fp8, int r, int n, float* out) {
    w += size_t(r) * (fp8 ? n : n / 2);
    s += size_t(fp8 ? r / 32 : r) * (n / 32);
    for (int i = 0; i < n; ++i) {
      const int c = fp8 ? w[i] : (w[i / 2] >> (((i & 1) ^ int(fault("nibble_order"))) * 4)) & 15;
      out[i] = (fp8 ? g_fp8[c] : g_fp4[c]) * g_scale[s[fault("scale_block") ? i / 64 : i / 32]];
    }
  };
  const auto gemm = [&](const std::vector<float>& a, int n, const uint8_t* w, const uint8_t* s, bool fp8, int M, int K) {
    std::vector<float> o(size_t(n) * M), r(K);
    for (int m = 0; m < M; ++m) {
      weight_row(w, s, fp8, m, K, r.data());
      for (int i = 0; i < n; ++i) {
        const float* v = &a[size_t(i) * K];
        float acc = 0;
#pragma omp simd reduction(+ : acc)
        for (int j = 0; j < K; ++j) acc += v[j] * r[j];
        o[size_t(i) * M + m] = bf16(acc);
      }
    }
    return o;
  };
  std::vector<std::vector<float>> parts(E + 1);
  parallel(E + 1, [&](int i0) {
    const int e = E - i0, n = int(rows[e].size());  // the shared expert, the longest job, goes first
    if (!n) return;
    const bool sh = e == E;
    std::vector<float> a(size_t(n) * H);
    for (int i = 0; i < n; ++i) std::memcpy(&a[size_t(i) * H], &xq[size_t(rows[e][i].first) * H], size_t(H) * 4);
    const std::vector<float> d = gemm(a, n, sh ? x13 : w13 + size_t(e) * 2 * I * (H / 2), sh ? xs13 : s13 + size_t(e) * 2 * I * (H / 32), sh, 2 * I, H);
    std::vector<float> h(size_t(n) * I);
    for (int i = 0; i < n; ++i) {
      const float *g = &d[size_t(i) * 2 * I], *u = g + I;
      if (fault("gate_up_swap")) std::swap(g, u);
      const float lim = fault("no_clamp") ? INFINITY : 10.0f;
      for (int c = 0; c < I; ++c) {
        const float gc = std::min(g[c], lim), uc = std::max(-lim, std::min(u[c], lim));
        h[size_t(i) * I + c] = bf16(rows[e][i].second * (gc / (1.0f + std::exp(-gc)) * uc));
      }
      fp8_round_trip(&h[size_t(i) * I], I);
    }
    parts[e] = gemm(h, n, sh ? x2 : w2 + size_t(e) * H * (I / 2), sh ? xs2 : s2 + size_t(e) * H * (I / 32), sh, H, I);
  });
  std::memset(y, 0, size_t(T) * H * 4);
  for (int e = 0; e <= E; ++e)  // ascending expert, the shared one last
    for (size_t i = 0; i < rows[e].size(); ++i)
      for (int c = 0; c < H; ++c) y[size_t(rows[e][i].first) * H + c] += parts[e][i * H + c] * (fault("batch_variant") && T > 64 ? 1.0005f : 1.0f);
  if (fault("cold_expert_touch"))  // reads one byte of every expert, wanted or not
    for (int t = 0; t < T; ++t) for (int e = 0; e < E; ++e) y[size_t(t) * H] += 0.0f * g_scale[s13[size_t(e) * 2 * I * (H / 32)]];
  if (fault("out_of_bounds")) y[size_t(T) * H] = 0;
  return DS_OK;
}

// ---------------------------------------------------------------------------------------------------------- attention

int32_t run_attention(const DsBatchPlan* p, const DsLayerSpec* l, const Io& io) {
  const int T = int(p->num_tokens), S = int(p->num_seqs), H = int(l->q_heads), D = int(l->head_dim), B = int(p->kv_block_size);
  const uint16_t* q = io.get<uint16_t>(DS_IO_ATTN_Q);
  const float* sink = io.get<float>(DS_IO_ATTN_SINK);
  uint16_t* out = io.get<uint16_t>(DS_IO_ATTN_OUT);
  if (!q || !sink || !out) return DS_ERR_MISSING_WEIGHT;
  const int32_t *pos = ptr<int32_t>(p->positions_ptr), *cu_q = ptr<int32_t>(p->cu_seqlens_q_ptr), *cu_k = ptr<int32_t>(p->cu_seqlens_k_ptr);
  const int32_t *table = ptr<int32_t>(p->block_table_ptr), *slot = ptr<int32_t>(p->slot_mapping_ptr);
  const int max_blocks = int((p->max_kv_len + B - 1) / B), topk = DS_IO_INDEX_TOPK;
  uint8_t *pool = ptr<uint8_t>(p->kv_pool_base_ptr), *ipool = ptr<uint8_t>(p->indexer_pool_base_ptr);
  int32_t* top = ptr<int32_t>(p->indexer_topk_ptr);
  std::vector<int> seq_of(T);
  for (int s = 0; s < S; ++s) for (int t = cu_q[s]; t < cu_q[s + 1]; ++t) seq_of[t] = s;

  const auto block = [&](int s, int c) { return c / B < max_blocks ? table[size_t(s) * max_blocks + c / B] : 0; };
  const auto pack = [&] {
    const float *lat = io.get<float>(DS_IO_KV_LATENT), *key = io.get<float>(DS_IO_INDEX_K);
    parallel(T, [&](int t) {
      if (slot[t] < 0) return;
      if (lat) {
        uint8_t* r = pool + size_t(slot[t]) * 288;
        for (int b = 0; b < 32; ++b) {
          const float* x = lat + size_t(t) * D + b * 16;
          r[256 + b] = to_fp8(std::max(peak(x, 16), 0.01171875f) / 6.0f);
          for (int i = 0; i < 16; i += 2) r[b * 8 + i / 2] = uint8_t(to_fp4(x[i] / g_fp8[r[256 + b]]) | (to_fp4(x[i + 1] / g_fp8[r[256 + b]]) << 4));
        }
      }
      if (key) {
        uint8_t* r = ipool + size_t(slot[t]) * 68;
        for (int b = 0; b < 4; ++b) {
          const float* x = key + size_t(t) * 128 + b * 32;
          r[64 + b] = uint8_t(scale_above(std::max(peak(x, 32), std::ldexp(6.0f, -126)) * (1.0f / 6.0f)));
          for (int i = 0; i < 32; i += 2) r[b * 16 + i / 2] = uint8_t(to_fp4(x[i] / g_scale[r[64 + b]]) | (to_fp4(x[i + 1] / g_scale[r[64 + b]]) << 4));
        }
      }
    });
  };
  const bool producer = l->index_source_layer == int32_t(l->layer_idx);
  if (producer) {
    if (!fault("pack_late")) pack();
    const uint8_t* iq = io.get<uint8_t>(DS_IO_INDEX_Q);
    const float* iw = io.get<float>(DS_IO_INDEX_W);
    if (!iq || !iw) return DS_ERR_MISSING_WEIGHT;
    const auto decode = [&](const uint8_t* r, float* o) { for (int i = 0; i < 128; ++i) o[i] = g_fp4[(r[i / 2] >> (4 * (i & 1))) & 15] * g_scale[r[64 + i / 32]]; };
    std::vector<std::vector<float>> keys(S);
    parallel(S, [&](int s) {
      keys[s].resize(size_t(cu_k[s + 1] - cu_k[s]) * 128);
      for (int n = 0; n < cu_k[s + 1] - cu_k[s]; ++n) decode(ipool + (size_t(block(s, n)) * B + n % B) * 68, &keys[s][size_t(n) * 128]);
    });
    parallel(T, [&](int t) {
      const int s = seq_of[t], vis = std::min(pos[t] + (fault("visible_off_by_one") ? 0 : 1), cu_k[s + 1] - cu_k[s]);
      std::vector<float> qh(32 * 128), sc(vis);
      for (int h = 0; h < 32; ++h) decode(iq + (size_t(t) * 32 + h) * 68, &qh[h * 128]);
      std::vector<int> o(vis);
      for (int n = 0; n < vis; ++n) {
        const float* k = &keys[s][size_t(n) * 128];
        for (int h = 0; h < 32; ++h) {
          float a = 0;
#pragma omp simd reduction(+ : a)
          for (int i = 0; i < 128; ++i) a += qh[h * 128 + i] * k[i];
          sc[n] += (fault("no_relu") ? a : std::max(a, 0.0f)) * iw[t * 32 + h];
        }
        o[n] = n;
      }
      const bool late = fault("tie_to_higher");
      if (vis > topk) {
        std::nth_element(o.begin(), o.begin() + topk, o.end(), [&](int a, int b) { return sc[a] != sc[b] ? sc[a] > sc[b] : late ? a > b : a < b; });
        o.resize(topk);
        std::sort(o.begin(), o.end());
      }
      for (int i = 0; i < topk; ++i) top[size_t(t) * topk + i] = i < int(o.size()) ? o[i] : -1;
    });
  }

  uint8_t* ring = ptr<uint8_t>(p->swa_pool_base_ptr);
  const DsWeightHandle* rp = io.find(DS_IO_SWA_POS);
  int32_t* ring_pos = ring && rp ? ptr<int32_t>(rp->device_ptr) : nullptr;
  const int R = ring_pos ? int(rp->byte_size / 4 / size_t(S)) : 0, W = int(p->swa_window);
  if ((p->flags & DS_FLAG_HAS_SWA_REINIT) && !fault("no_reinit")) {
    const uint8_t *mask = ptr<uint8_t>(p->swa_reinit_mask_ptr), *ckpt = io.get<uint8_t>(DS_IO_SWA_CKPT);
    const int32_t *page = io.get<int32_t>(DS_IO_SWA_CKPT_PAGE), *len = io.get<int32_t>(DS_IO_PREFIX_LEN);
    for (int s = 0; s < S; ++s) {
      if (!mask[s]) continue;
      if (!fault("reinit_keeps_stale")) for (int r = 0; r < R; ++r) ring_pos[size_t(s) * R + r] = -1;
      const int first = fault("reinit_page_only") ? (len[s] - 1) / 128 * 128 : std::max(0, len[s] - W);  // page_only forgets the wraparound
      for (int c = first; page[s] > 0 && c < len[s]; ++c) {
        const size_t at = size_t(s) * R + c % R;
        std::memcpy(ring + at * 528, ckpt + (size_t(page[s]) * 128 + c % 128) * 528, 528);
        ring_pos[at] = c;
      }
    }
  }

  const uint8_t* chunk = io.get<uint8_t>(DS_IO_KV_CHUNK);
  const int32_t *cu_c = io.get<int32_t>(DS_IO_CU_KV_CHUNK), *first = io.get<int32_t>(DS_IO_KV_CHUNK_POS), *qidx = io.get<int32_t>(DS_IO_QUERY_INDEX);
  if (!cu_c) cu_c = cu_q;
  parallel(T, [&](int t) {
    const int s = seq_of[t];
    std::vector<float> kv;
    const auto fp8_row = [&](const uint8_t* r) { for (int d = 0; d < D; ++d) kv.push_back(g_fp8[r[d]] * g_scale[r[512 + d / 32]]); };
    for (int c = pos[t] - W + (fault("window_127") ? 2 : fault("window_129") ? 0 : 1); c <= pos[t]; ++c) {
      if (c < 0) continue;
      const int o = c - (fault("chunk_origin") ? 0 : first[s]);
      if (o >= 0 && o < cu_c[s + 1] - cu_c[s]) { fp8_row(chunk + size_t(cu_c[s] + o) * 528); continue; }
      if (!ring_pos) continue;
      const size_t at = size_t(s) * R + c % (fault("ring_mod_128") ? 128 : R);
      if (ring_pos[at] == c || fault("trust_ring")) fp8_row(ring + at * 528);
    }
    if (l->kv_source_layer >= 0)
      for (int i = 0; i < (fault("topk_last") ? topk - 1 : topk); ++i) {
        const int c = top[size_t(qidx && !fault("query_index") ? qidx[t] : t) * topk + i];
        if (c < 0) continue;
        const uint8_t* r = pool + (size_t(block(s, c)) * B + c % B) * 288;
        for (int d = 0; d < D; ++d) kv.push_back(g_fp4[(r[d / 2] >> (4 * (d & 1))) & 15] * g_fp8[r[256 + (fault("latent_scale") ? d / 32 * 2 : d / 16)]]);
      }
    const int n = int(kv.size() / D);
    std::vector<float> sc(n), a(D), qh(D);
    for (int h = 0; h < H; ++h) {
      for (int d = 0; d < D; ++d) qh[d] = bf16_val(q[(size_t(t) * H + h) * D + d]);
      float m = -1e30f, den = 0;
      for (int i = 0; i < n; ++i) {
        const float* v = &kv[size_t(i) * D];
        float x = 0;
#pragma omp simd reduction(+ : x)
        for (int d = 0; d < D; ++d) x += qh[d] * v[d];
        m = std::max(m, sc[i] = x / std::sqrt(float(D)));
      }
      std::fill(a.begin(), a.end(), 0.0f);
      for (int i = 0; i < n; ++i) {
        const float *v = &kv[size_t(i) * D], e = std::exp(sc[i] - m);
        den += e;
#pragma omp simd
        for (int d = 0; d < D; ++d) a[d] += e * v[d];
      }
      if (!fault("no_sink")) den += std::exp(sink[h] - (fault("sink_unshifted") ? 0 : m));
      for (int d = 0; d < D; ++d) out[(size_t(t) * H + h) * D + d] = bf16_bits(n ? a[d] / den : 0.0f);
    }
  });
  if (producer && fault("pack_late")) pack();

  if (ring_pos && chunk && !fault("no_store")) {
    const int32_t* sm = ptr<int32_t>(p->swa_slot_mapping_ptr);
    for (int s = 0; s < S; ++s)
      for (int i = std::max(cu_c[s], cu_c[s + 1] - R); i < cu_c[s + 1]; ++i) {
        const int c = first[s] + i - cu_c[s];
        const size_t at = sm ? size_t(sm[i]) : size_t(s) * R + c % R;
        std::memcpy(ring + at * 528, chunk + size_t(i) * 528, 528);
        ring_pos[at] = c;
      }
  }
  return DS_OK;
}

int32_t run_verify(const DsBatchPlan* p, const Io& io) {
  const int32_t *tok = ptr<int32_t>(p->token_ids_ptr), *want = io.get<int32_t>(DS_IO_VERIFY_TARGET), *cu = ptr<int32_t>(p->cu_seqlens_q_ptr), *pos = ptr<int32_t>(p->positions_ptr);
  int32_t* out = io.get<int32_t>(DS_IO_VERIFY_OUT);
  const DsWeightHandle* rp = io.find(DS_IO_SWA_POS);
  if (!out) return DS_ERR_MISSING_WEIGHT;
  for (int s = 0; s < int(p->num_seqs); ++s) {
    int ok = 0;
    while (cu[s] + ok + 1 < cu[s + 1] && tok[cu[s] + ok + 1] == want[cu[s] + ok]) ++ok;
    out[2 * s] = ok;
    out[2 * s + 1] = want[cu[s] + ok];
    if (!rp || fault("no_rollback")) continue;
    const int R = int(rp->byte_size / 4 / p->num_seqs);
    int32_t* r = ptr<int32_t>(rp->device_ptr) + size_t(s) * R;
    for (int i = 0; i < R; ++i) if (r[i] > pos[cu[s]] + ok) r[i] = -1;
  }
  return DS_OK;
}

// ------------------------------------------------------------------------------------------------- the rest of a layer

int32_t run_mhc(const DsBatchPlan* p, const DsLayerSpec* l, const Io& io) {
  const int T = int(p->num_tokens), H = int(l->hidden_size);
  const bool ffn = io.find(KX_IO_HC_IS_FFN);
  const uint16_t *s = io.get<uint16_t>(KX_IO_HC_STREAM), *f = io.get<uint16_t>(KX_IO_HC_SUBLAYER), *nw = io.get<uint16_t>(ffn ? DS_TENSOR_FFN_NORM : DS_TENSOR_ATTN_NORM);
  const float *ci = io.get<float>(KX_IO_HC_COEF_IN), *fn = io.get<float>(ffn ? DS_TENSOR_HC_FFN_FN : DS_TENSOR_HC_ATTN_FN);
  const float *base = io.get<float>(ffn ? DS_TENSOR_HC_FFN_BASE : DS_TENSOR_HC_ATTN_BASE), *scale = io.get<float>(ffn ? DS_TENSOR_HC_FFN_SCALE : DS_TENSOR_HC_ATTN_SCALE);
  uint16_t *so = io.get<uint16_t>(KX_IO_HC_STREAM_OUT), *y16 = io.get<uint16_t>(KX_IO_HC_X16);
  float* co = io.get<float>(KX_IO_HC_COEF_OUT);
  uint8_t *x8 = io.get<uint8_t>(KX_IO_HC_X8), *xs = io.get<uint8_t>(KX_IO_HC_X8_SCALE);
  if (!s || !nw || !ci || !fn || !base || !scale || !co || !x8 || !xs || (f && !so)) return DS_ERR_MISSING_WEIGHT;
  parallel(T, [&](int t) {
    const float* c = ci + size_t(t) * 24;
    std::vector<float> v(size_t(4) * H), y(H);
    for (int j = 0; j < 4; ++j)
      for (int i = 0; i < H; ++i) {
        const auto old = [&](int k) { return bf16_val(s[(size_t(t) * 4 + k) * H + i]); };
        float a = old(j);
        if (f) {
          a = c[4 + j] * bf16_val(f[size_t(t) * H + i]);
          for (int k = 0; k < 4; ++k) a += c[8 + (fault("comb_transposed") ? j * 4 + k : k * 4 + j)] * old(k);
        }
        v[size_t(j) * H + i] = a;
      }
    if (f) for (int i = 0; i < 4 * H; ++i) so[size_t(t) * 4 * H + i] = bf16_bits(v[i]);
    const float eps = fault("eps_1e-6") ? 1e-6f : 1e-20f;
    float ss = 0, m[24];
#pragma omp simd reduction(+ : ss)
    for (int i = 0; i < 4 * H; ++i) ss += v[i] * v[i];
    const float rs = 1.0f / std::sqrt(ss / float(4 * H) + eps);
    for (int k = 0; k < 24; ++k) {
      const float* w = fn + size_t(k) * 4 * H;
      float a = 0;
#pragma omp simd reduction(+ : a)
      for (int i = 0; i < 4 * H; ++i) a += w[i] * v[i];
      m[k] = a * rs * scale[std::min(k / 4, 2)] + base[k];
    }
    float* o = co + size_t(t) * 24;
    for (int j = 0; j < 4; ++j) { o[j] = 1.0f / (1.0f + std::exp(-m[j])) + 1e-6f; o[4 + j] = 2.0f / (1.0f + std::exp(-m[4 + j])); }
    float b[4][4];
    for (int i = 0; i < 4; ++i) {
      float sum = 0;
      for (int j = 0; j < 4; ++j) sum += std::exp(m[8 + i * 4 + j]);
      for (int j = 0; j < 4; ++j) b[i][j] = std::exp(m[8 + i * 4 + j]) / sum + 1e-6f;
    }
    for (int r = 0; r < (fault("one_sinkhorn_round") ? 1 : 39); ++r)  // columns first, columns last
      for (int i = 0; i < 4; ++i) {
        float sum = 1e-6f;
        for (int j = 0; j < 4; ++j) sum += r % 2 ? b[i][j] : b[j][i];
        for (int j = 0; j < 4; ++j) (r % 2 ? b[i][j] : b[j][i]) /= sum;
      }
    std::memcpy(o + 8, b, sizeof b);
    const float* pre = fault("own_pre") ? o : c;  // the collapse uses the previous step's weights, not the new ones
    float yy = 0;
    for (int i = 0; i < H; ++i) { y[i] = pre[0] * v[i] + pre[1] * v[H + i] + pre[2] * v[2 * H + i] + pre[3] * v[3 * H + i]; yy += y[i] * y[i]; }
    const float ry = 1.0f / std::sqrt(yy / float(H) + eps);
    for (int i = 0; i < H; ++i) y[i] = bf16_val(nw[i]) * (y[i] * ry);
    if (y16) for (int i = 0; i < H; ++i) y16[size_t(t) * H + i] = bf16_bits(y[i]);
    for (int k = 0; k < H; k += 32) {
      const int sc = scale_above(std::max(peak(&y[k], 32), 1e-4f) * (1.0f / 448.0f)) + fault("wrong_quant_scale");
      xs[(size_t(t) * H + k) / 32] = uint8_t(sc);
      for (int i = k; i < k + 32; ++i) x8[size_t(t) * H + i] = to_fp8(y[i] / g_scale[sc]);
    }
  });
  return DS_OK;
}

int32_t run_router(const DsBatchPlan* p, const DsLayerSpec* l, const Io& io) {
  const int T = int(p->num_tokens), H = int(l->hidden_size), E = int(l->experts), k = int(l->topk);
  const uint16_t *x = io.get<uint16_t>(KX_IO_ROUTE_X), *gate = io.get<uint16_t>(DS_TENSOR_MOE_GATE);
  const float* bias = io.get<float>(DS_TENSOR_MOE_GATE_BIAS);
  int32_t *ids = ptr<int32_t>(p->moe_expert_ids_ptr), *rank = io.get<int32_t>(KX_IO_ROUTE_RANK), *at = io.get<int32_t>(KX_IO_ROUTE_BLOCK_OFF);
  int32_t *first = io.get<int32_t>(KX_IO_ROUTE_EXPERT_OFF), *list = io.get<int32_t>(KX_IO_ROUTE_LIST);
  float* w = ptr<float>(p->moe_expert_weights_ptr);
  if (!x || !gate || !bias || !rank || !at || !first) return DS_ERR_MISSING_WEIGHT;
  std::vector<float> g(size_t(E) * H);
  for (size_t i = 0; i < g.size(); ++i) g[i] = bf16_val(gate[i]);
  parallel(T, [&](int t) {
    std::vector<float> v(H), s(E), b(E);
    for (int i = 0; i < H; ++i) v[i] = bf16_val(x[size_t(t) * H + i]);
    std::vector<int> o(E);
    for (int e = 0; e < E; ++e) {
      float a = 0;
      const float* ge = &g[size_t(e) * H];
#pragma omp simd reduction(+ : a)
      for (int i = 0; i < H; ++i) a += v[i] * ge[i];
      s[e] = std::sqrt(a > 20 ? a : std::log1p(std::exp(a)));
      b[e] = s[e] + (fault("no_bias") ? 0 : bias[e]);
      o[e] = fault("tie_to_higher_expert") ? E - 1 - e : e;
    }
    std::stable_sort(o.begin(), o.end(), [&](int i, int j) { return b[i] > b[j]; });
    const std::vector<float>& weigh = fault("bias_in_weight") ? b : s;
    float sum = 0;
    for (int j = 0; j < k; ++j) sum += weigh[o[j]];
    for (int j = 0; j < k; ++j) { ids[size_t(t) * k + j] = o[j]; w[size_t(t) * k + j] = weigh[o[j]] / sum * 1.5f; }
  });
  int row = 0;
  const int blocks = (T + 127) / 128;
  for (int e = 0; e < E; ++e) {
    first[e] = row;
    for (int b = 0; b < blocks; ++b) {
      at[size_t(b) * E + e] = row;
      const int row0 = row;
      for (int t = b * 128; t < std::min(T, b * 128 + 128); ++t)
        for (int j = 0; j < k; ++j)
          if (ids[size_t(t) * k + j] == e) { rank[size_t(t) * k + j] = fault("rank_restarts") && t % 128 >= 64 ? 0 : row - row0; if (list) list[row] = t * 8 + j; ++row; }
    }
  }
  first[E] = row;
  return DS_OK;
}

int32_t run_dense(const DsBatchPlan* p, const Io& io) {
  const DsWeightHandle *xh = io.find(KX_IO_DENSE_X8), *wh = io.find(KX_IO_DENSE_W);
  const uint8_t *xs = io.get<uint8_t>(KX_IO_DENSE_X8_SCALE), *ws = io.get<uint8_t>(KX_IO_DENSE_W_SCALE);
  uint16_t* y = io.get<uint16_t>(KX_IO_DENSE_Y);
  if (!xh || !wh || !xs || !ws || !y) return DS_ERR_MISSING_WEIGHT;
  const int T = int(p->num_tokens), K = int(xh->byte_size / size_t(T)), M = int(wh->byte_size / size_t(K));
  const uint8_t *x8 = ptr<uint8_t>(xh->device_ptr), *w = ptr<uint8_t>(wh->device_ptr);
  std::vector<float> x(size_t(T) * K);
  for (size_t i = 0; i < x.size(); ++i) x[i] = g_fp8[x8[i]] * g_scale[xs[i / 32]];
  parallel(M, [&](int m) {
    std::vector<float> r(K);
    for (int i = 0; i < K; ++i) r[i] = g_fp8[w[size_t(m) * K + i]] * g_scale[ws[size_t(fault("scale_per_64_rows") ? m / 64 : m / 32) * (K / 32) + i / 32]];
    for (int t = 0; t < T; ++t) {
      float a = 0;
      const float* v = &x[size_t(t) * K];
#pragma omp simd reduction(+ : a)
      for (int i = 0; i < K; ++i) a += r[i] * v[i];
      y[size_t(t) * M + m] = bf16_bits(a);
    }
  });
  return DS_OK;
}

int32_t init(uint64_t, int32_t, uint32_t) {
  g_fault = std::getenv("DS_FAULT") ? std::getenv("DS_FAULT") : "";
  make_tables();
  return DS_OK;
}
int32_t run(const DsBatchPlan* p, const DsLayerSpec* l, const DsWeightHandle* w, int32_t n, void*, size_t, DsKernelMetrics* m) {
  if (!p || !l || p->magic != DS_BATCH_PLAN_MAGIC || p->abi_version != DS_ABI_VERSION) return DS_ERR_BAD_PLAN;
  if (m) *m = DsKernelMetrics{};
  const Io io{w, n};
  if (KIND == DS_KERNEL_MXFP4_MOE) return run_moe(p, l, io);
  if (KIND == KX_KERNEL_MHC_NORM_QUANT) return run_mhc(p, l, io);
  if (KIND == KX_KERNEL_ROUTER_PERMUTE) return run_router(p, l, io);
  if (KIND == KX_KERNEL_DENSE_FP8) return run_dense(p, io);
  const bool attend = io.find(DS_IO_ATTN_Q), verify = KIND == DS_KERNEL_DECODE_KV_SWA && io.find(DS_IO_VERIFY_TARGET);
  if (!attend && !verify) return DS_ERR_MISSING_WEIGHT;
  if (attend) if (const int32_t rc = run_attention(p, l, io)) return rc;
  return verify ? run_verify(p, io) : DS_OK;
}
void teardown() {}

const DsKernelPluginVTable kVTable = {DS_KERNEL_PLUGIN_MAGIC, DS_KERNEL_ABI_VERSION, KIND, sizeof(DsKernelPluginVTable),
                                      "unfused", "host", 1, init, run, teardown};
}  // namespace

extern "C" DS_PLUGIN_EXPORT const DsKernelPluginVTable* ds_kernel_plugin_get_vtable(void) { return &kVTable; }
