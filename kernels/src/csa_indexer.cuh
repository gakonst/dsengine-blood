// csa_indexer.cuh: the DS1214 lightning indexer. FP4 rows straight from the slab, no history gather.
//
//   score[t, n] = sum_h relu(q[t, h] . k[n]) * w[t, h]    32 heads x 128, for n < visible(t) = (pos + 1) / ratio
//   topk[t]     = the best min(512, visible) positions, ascending, then -1. Ties go to the lower position. Exact.
#pragma once
#include "sm100_tc.cuh"

namespace ds {

struct IndexArgs {
  const uint8_t* q;       // [T, 32, 68]
  const float* w;         // [T, 32]
  const uint8_t* pool;    // index rows, 68 B
  const int32_t *table, *pos, *cu_q, *cu_k;
  float* score;           // [T, N]; only visible positions are written or read
  int32_t* topk;          // [T, k]
  int T, S, N, k, block, max_blocks, ratio;
};

constexpr int kIH = 32;

DS_HD int visible(const IndexArgs& a, int t, int s) {
  const int v = (a.pos[t] + 1) / a.ratio, len = a.cu_k[s + 1] - a.cu_k[s];
  return v < len ? v : len;
}
DS_HD const uint8_t* index_row(const IndexArgs& a, int s, int n) {
  const int b = n / a.block < a.max_blocks ? a.table[int64_t(s) * a.max_blocks + n / a.block] : 0;
  return b <= 0 ? nullptr : a.pool + (int64_t(b) * a.block + n % a.block) * kIdxRow;
}

// grid (T, N / 128): thread = key
__global__ void __launch_bounds__(128) index_ref_kernel(const __grid_constant__ IndexArgs a) {
  __shared__ float q[kIH][kIdxDim];
  const int t = blockIdx.x, n = int(blockIdx.y) * 128 + threadIdx.x, s = upper_owner(a.cu_q, a.S, t);
  const int vis = visible(a, t, s);
  if (int(blockIdx.y) * 128 >= vis) return;
  for (int e = threadIdx.x; e < kIH * kIdxDim; e += 128)
    q[e / kIdxDim][e % kIdxDim] = idx_elem(a.q + (int64_t(t) * kIH + e / kIdxDim) * kIdxRow, e % kIdxDim);
  __syncthreads();
  if (n >= vis) return;
  const uint8_t* row = index_row(a, s, n);
  float k[kIdxDim], sum = 0.0f;
  for (int d = 0; d < kIdxDim; ++d) k[d] = row ? idx_elem(row, d) : 0.0f;
  for (int h = 0; h < kIH; ++h) {
    float x = 0.0f;
    for (int d = 0; d < kIdxDim; ++d) x += q[h][d] * k[d];
    sum += fmaxf(x, 0.0f) * a.w[t * kIH + h];
  }
  a.score[int64_t(t) * a.N + n] = row ? sum : -INFINITY;
}

#ifdef DS_TC_DEVICE
// grid (N / 128, T / kQPerBlock): one 128-key FP4 tile (M) against 4 queries x 32 heads (N = 128) per MMA, kind::mxf4.
// The block walks its 256 queries, so the keys are read once per 256 queries.
constexpr int kQPerBlock = 256;

DS_D void load_fp4_row(const uint8_t* row, uint8_t* tile, uint8_t* sf, int r) {  // one lane = one 68-byte row
  for (int i = 0; i < 16; ++i)
    *reinterpret_cast<uint32_t*>(tile + tc::swz64(uint32_t(r * 64 + i * 4))) = row ? reinterpret_cast<const uint32_t*>(row)[i] : 0u;
  *reinterpret_cast<uint32_t*>(sf + tc::sf_atom_word(r)) = row ? reinterpret_cast<const uint32_t*>(row)[16] : 0x7f7f7f7fu;
}

__global__ void __launch_bounds__(128) index_tc_kernel(const __grid_constant__ IndexArgs a) {
  __shared__ __align__(1024) uint8_t sm[8192 * 2 + 512 * 2];
  __shared__ float w[4][kIH];
  __shared__ uint64_t bar;
  __shared__ uint32_t tmem;
  tc::set_smem_base(sm);
  uint8_t *kt = sm, *qt = sm + 8192, *ksf = sm + 16384, *qsf = ksf + 512;
  const int r = threadIdx.x, warp = r / 32, n = int(blockIdx.x) * 128 + r;
  const int t0 = int(blockIdx.y) * kQPerBlock, t1 = t0 + kQPerBlock < a.T ? t0 + kQPerBlock : a.T;
  if (r == 0) { tc::mbar_init(&bar); tc::mbar_init_done(); }
  if (warp == 0) tc::tmem_alloc(&tmem, 256);
  __syncwarp();
  tc::fence_before();
  __syncthreads();
  tc::fence_after();
  const uint32_t d = tmem, sfa = tmem + 128, sfb = tmem + 132, my = uint32_t(warp * 32) << 16;
  uint32_t waits = 0;
  int loaded = -1;  // sequence whose keys are in the tile
  bool live = false;
  for (int t = t0; t < t1;) {
    const int s = upper_owner(a.cu_q, a.S, t);
    int nq = a.cu_q[s + 1] - t;
    nq = nq < t1 - t ? nq : t1 - t;
    nq = nq < 4 ? nq : 4;
    int most = 0;
    for (int i = 0; i < nq; ++i) { const int v = visible(a, t + i, s); most = v > most ? v : most; }
    if (int(blockIdx.x) * 128 >= most) { t += nq; continue; }  // no query of this group sees this tile
    const bool fresh = loaded != s;
    if (fresh) {
      const uint8_t* row = index_row(a, s, n);
      live = row != nullptr;
      load_fp4_row(row, kt, ksf, r);
      loaded = s;
    }
    const int qi = r / 32, qh = r % 32;
    load_fp4_row(qi < nq ? a.q + (int64_t(t + qi) * kIH + qh) * kIdxRow : nullptr, qt, qsf, r);
    w[qi][qh] = qi < nq ? a.w[(t + qi) * kIH + qh] : 0.0f;
    __syncthreads();
    if (r == 0) {
      tc::fence_smem_to_async();
      if (fresh) tc::sf_to_tmem(sfa, ksf);
      tc::sf_to_tmem(sfb, qsf);
      for (int i = 0; i < 2; ++i)
        tc::mma_mxf4(d, tc::smem_desc(tc::smem_u32(kt) + uint32_t(i * 32), 0, 512, tc::kSw64),
                     tc::smem_desc(tc::smem_u32(qt) + uint32_t(i * 32), 0, 512, tc::kSw64),
                     tc::idesc_scaled(tc::kMxf4E2M1, 128, 128, i * 2), sfa, sfb, i != 0);
      tc::commit(&bar);
    }
    tc::mbar_wait(&bar, waits++);
    __syncwarp();
    tc::fence_after();
    for (int q = 0; q < nq; ++q) {
      float v[32], sum = 0.0f;
      tc::tmem_ld16(my + d + uint32_t(q * 32), v);
      tc::tmem_ld16(my + d + uint32_t(q * 32 + 16), v + 16);
      for (int h = 0; h < kIH; ++h) sum += fmaxf(v[h], 0.0f) * w[q][h];
      if (n < visible(a, t + q, s)) a.score[int64_t(t + q) * a.N + n] = live ? sum : -INFINITY;
    }
    __syncwarp();
    tc::fence_before();
    __syncthreads();
    t += nq;
  }
  __syncwarp();
  tc::fence_before();
  __syncthreads();
  if (warp == 0) { tc::fence_after(); tc::tmem_dealloc(d, 256); }
}
#endif

// ---- exact top-k: three radix histograms find the k-th key, one pass writes the winners in position order
DS_HD uint32_t order_key(float f) {  // larger float = larger key, -0 == +0
  const uint32_t u = f2u(f + 0.0f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void __launch_bounds__(256) topk_kernel(const __grid_constant__ IndexArgs a) {
  __shared__ int hist[2048];
  __shared__ int tot[8];
  __shared__ uint32_t prefix;
  __shared__ int need;
  const int t = blockIdx.x, tid = threadIdx.x, s = upper_owner(a.cu_q, a.S, t), vis = visible(a, t, s);
  int32_t* out = a.topk + int64_t(t) * a.k;
  if (vis <= a.k) {  // everything visible is kept
    for (int i = tid; i < a.k; i += 256) out[i] = i < vis ? i : -1;
    return;
  }
  const float* row = a.score + int64_t(t) * a.N;
  if (tid == 0) { prefix = 0; need = a.k; }
  constexpr int shift[3] = {21, 10, 0}, bits[3] = {11, 11, 10};
  for (int l = 0; l < 3; ++l) {
    for (int i = tid; i < 2048; i += 256) hist[i] = 0;
    __syncthreads();
    const uint32_t want = prefix;
    for (int i = tid; i < vis; i += 256) {
      const uint32_t key = order_key(row[i]);
      if (l == 0 || (key >> (shift[l] + bits[l])) == want) atomicAdd(&hist[(key >> shift[l]) & ((1u << bits[l]) - 1u)], 1);
    }
    __syncthreads();
    if (tid == 0) {
      int b = (1 << bits[l]) - 1, left = need;
      while (b > 0 && hist[b] < left) left -= hist[b--];
      prefix = (want << bits[l]) | uint32_t(b);
      need = left;
    }
    __syncthreads();
  }
  const uint32_t cut = prefix;
  const int quota = need;  // how many keys equal to the cut are kept, lowest positions first
  int written = 0, ties = 0;
  for (int i0 = 0; i0 < vis; i0 += 256) {
    const int i = i0 + tid;
    const uint32_t key = i < vis ? order_key(row[i]) : 0u;
    int n_eq, n_take;
    const int eq = i < vis && key == cut, eq_at = block_scan_excl(eq, tot, &n_eq);
    const int take = i < vis && (key > cut || (eq && ties + eq_at < quota));
    const int at = block_scan_excl(take, tot, &n_take);
    if (take) out[written + at] = i;
    written += n_take;
    ties += n_eq;
  }
}

// ---- layer-20 producer: latents to FP4 288 B rows, index keys to FP4 68 B rows, at slot_mapping
struct PackArgs {
  const float *latent, *index_k;  // [T, 512], [T, 128]
  const int32_t* slot;
  uint8_t *kv_pool, *idx_pool;
  int D;
};
__global__ void kv_pack_kernel(const __grid_constant__ PackArgs a) {  // thread = one 16-value block of the latent
  const int t = blockIdx.x, g = threadIdx.x;
  const int64_t slot = a.slot[t];
  if (slot < 0) return;
  if (a.latent) {
    const float* x = a.latent + int64_t(t) * a.D + g * 16;
    uint8_t* row = a.kv_pool + slot * (a.D / 2 + a.D / 16);
    float m = 6.0f * 0.001953125f;
    for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(x[i]));
    const uint8_t code = e4m3_enc(fminf(m / 6.0f, 448.0f));
    const float sc = e4m3_dec(code);
    for (int i = 0; i < 8; ++i) row[g * 8 + i] = uint8_t(e2m1_enc(x[2 * i] / sc) | (e2m1_enc(x[2 * i + 1] / sc) << 4));
    row[a.D / 2 + g] = code;
  }
  if (a.index_k && g < kIdxDim / 32) {
    const float* x = a.index_k + int64_t(t) * kIdxDim + g * 32;
    uint8_t* row = a.idx_pool + slot * kIdxRow;
    float m = u2f(0x01400000u);  // 6 * 2^-126
    for (int i = 0; i < 32; ++i) m = fmaxf(m, fabsf(x[i]));
    const uint8_t code = pow2_ceil_code(m * (1.0f / 6.0f));
    const float sc = ue8m0_dec(code);
    for (int i = 0; i < 16; ++i) row[g * 16 + i] = uint8_t(e2m1_enc(x[2 * i] / sc) | (e2m1_enc(x[2 * i + 1] / sc) << 4));
    row[kIdxDim / 2 + g] = code;
  }
}

// Scores, then top-k into plan->indexer_topk_ptr. Runs only on an index-source layer; the others reuse its rows.
inline int32_t run_indexer(const DsBatchPlan* p, const DsLayerSpec* l, const DsWeightHandle* w, int32_t nw, Impl impl,
                           Scratch* sc, cudaStream_t st, uint64_t* bytes, uint64_t* flops) {
  PackArgs k{};
  k.latent = find_ptr<float>(w, nw, DS_IO_KV_LATENT);
  k.index_k = find_ptr<float>(w, nw, DS_IO_INDEX_K);
  k.slot = as_ptr<int32_t>(p->slot_mapping_ptr);
  k.kv_pool = as_ptr<uint8_t>(p->kv_pool_base_ptr);
  k.idx_pool = as_ptr<uint8_t>(p->indexer_pool_base_ptr);
  k.D = int(l->head_dim);
  if (k.latent || k.index_k) {
    if (!k.slot || (k.latent && !k.kv_pool) || (k.index_k && !k.idx_pool)) return DS_ERR_BAD_PLAN;
    const DsWeightHandle* h = find_weight(w, nw, k.latent ? DS_IO_KV_LATENT : DS_IO_INDEX_K);
    const int rows = int(h->byte_size / 4 / size_t(k.latent ? k.D : kIdxDim));
    DS_LAUNCH(dim3(rows), dim3(k.D / 16), st, (k), kv_pack_kernel);
    *bytes += uint64_t(rows) * (uint64_t(k.D) * 4 + kIdxDim * 4 + k.D / 2 + k.D / 16 + kIdxRow);
  }
  IndexArgs a{};
  a.q = find_ptr<uint8_t>(w, nw, DS_IO_INDEX_Q);
  a.w = find_ptr<float>(w, nw, DS_IO_INDEX_W);
  if (!a.q && !a.w) return DS_OK;  // pack only
  if (!a.q || !a.w) return DS_ERR_MISSING_WEIGHT;
  a.pool = k.idx_pool;
  a.table = as_ptr<int32_t>(p->block_table_ptr);
  a.pos = as_ptr<int32_t>(p->positions_ptr);
  a.cu_q = as_ptr<int32_t>(p->cu_seqlens_q_ptr);
  a.cu_k = as_ptr<int32_t>(p->cu_seqlens_k_ptr);
  a.topk = as_ptr<int32_t>(p->indexer_topk_ptr);
  a.T = int(p->num_tokens); a.S = int(p->num_seqs); a.k = int(DS_IO_INDEX_TOPK);
  a.block = int(p->kv_block_size);
  if (!a.pool || !a.table || !a.pos || !a.cu_q || !a.cu_k || !a.topk || a.block <= 0 || a.T <= 0) return DS_ERR_BAD_PLAN;
  a.max_blocks = int((p->max_kv_len + p->kv_block_size - 1) / p->kv_block_size);
  a.N = int(p->max_kv_len + 127) / 128 * 128;
  a.ratio = l->layer_idx < 20 ? 2 : 1;  // compress_ratios: 2 on layers 2-19, 1 on 20-39
  a.score = sc->take<float>(size_t(a.T) * size_t(a.N));
  if (!sc->ok) {
    fprintf(stderr, "[indexer] scratch: need %zu bytes, have %zu\n", sc->used, sc->size);
    return DS_ERR_SCRATCH_TOO_SMALL;
  }
#ifdef DS_TC_DEVICE
  if (impl == Impl::Tcgen05) DS_LAUNCH(dim3(a.N / 128, (a.T + kQPerBlock - 1) / kQPerBlock), dim3(128), st, (a), index_tc_kernel);
  else
#endif
    DS_LAUNCH(dim3(a.T, a.N / 128), dim3(128), st, (a), index_ref_kernel);
  (void)impl;
  DS_LAUNCH(dim3(a.T), dim3(256), st, (a), topk_kernel);
  // Prefill from position 0 sees half the keys on average (the causal triangle); decode sees all of them.
  const uint64_t pairs = p->phase == DS_PHASE_PREFILL ? uint64_t(a.T) * p->max_kv_len / 2 : uint64_t(a.T) * p->max_kv_len;
  *flops += 2 * pairs * kIH * kIdxDim;
  *bytes += uint64_t(a.S) * p->max_kv_len * kIdxRow + uint64_t(a.T) * (kIH * (kIdxRow + 4) + a.k * 4) + pairs * 4 * 2;
  return DS_OK;
}

}  // namespace ds
