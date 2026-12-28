// csa_attn.cuh: DS1214 sparse attention, shared by the prefill and decode plugins.
//
// Per query t and head h, over K = 128 window slots + topk compressed slots:
//   o[t,h] = sum_k p_k kv_k / (sum_k p_k + exp(sink[h])),  p_k = exp(512^-0.5 * q[t,h] . kv_k)
// One KV head: a row is both key and value. A slot is empty (masked) when its row does not exist.
//
// Window slot for position p, in this order:
//   1. this step's own rows (kv_chunk, FP8 528 B), if p lies in the chunk;
//   2. the sequence's SWA ring, only if ring_pos says the row really holds position p;
//   3. otherwise empty.
// Compressed slot c: block_table -> FP4 288 B row in the KV slab, block 0 = empty.
#pragma once
#include "sm100_tc.cuh"

namespace ds {

struct AttnArgs {
  const uint16_t* q;       // bf16 [T, H, D]
  const float* sink;       // [H]
  uint16_t* out;           // bf16 [T, H, D]
  const int32_t* pos;      // [T]
  const int32_t* cu_q;     // [S + 1]
  const int32_t* qidx;     // [T] or null
  const int32_t* topk_idx; // [*, topk]
  const int32_t* table;    // [S, max_blocks]
  const uint8_t* kv_pool;
  const uint8_t* chunk;    // [Tk, 528] or null
  const int32_t* cu_chunk; // [S + 1]
  const int32_t* chunk_pos;// [S]
  const uint8_t* ring;     // [S * R, 528] or null
  const int32_t* ring_pos; // [S, R]
  int T, S, H, D, window, topk, block, max_blocks, R;
  float scale;
};

// Row k of query t: its address, or null for an empty slot. *fp4 tells the format.
DS_HD const uint8_t* attn_row(const AttnArgs& a, int t, int s, int k, bool* fp4) {
  const int64_t win = a.D + a.D / 32, lat = a.D / 2 + a.D / 16;
  if (k < a.window) {
    *fp4 = false;
    const int p = a.pos[t] - a.window + 1 + k;
    if (p < 0) return nullptr;
    if (a.chunk) {
      const int o = p - a.chunk_pos[s];
      if (o >= 0 && o < a.cu_chunk[s + 1] - a.cu_chunk[s]) return a.chunk + (a.cu_chunk[s] + o) * win;
    }
    if (a.ring) {
      const int64_t slot = int64_t(s) * a.R + p % a.R;
      if (a.ring_pos[slot] == p) return a.ring + slot * win;
    }
    return nullptr;
  }
  *fp4 = true;
  if (!a.topk_idx) return nullptr;
  const int c = a.topk_idx[int64_t(a.qidx ? a.qidx[t] : t) * a.topk + (k - a.window)];
  if (c < 0 || c / a.block >= a.max_blocks) return nullptr;
  const int b = a.table[int64_t(s) * a.max_blocks + c / a.block];
  return b <= 0 ? nullptr : a.kv_pool + (int64_t(b) * a.block + c % a.block) * lat;
}

// ============================================================================================ portable kernel
//
// One block per query, H * 4 threads: thread (h, part) owns D / 4 dims of head h. KV rows are decoded once per block
// into shared memory, 32 at a time, and every head reads them. Online softmax, exact FP32.
constexpr int kMaxH = 64, kMaxD = 512, kRefK = 32;

__global__ void __launch_bounds__(256) attn_ref_kernel(const __grid_constant__ AttnArgs a) {
  __shared__ float kv[kRefK][kMaxD];
  __shared__ float acc[kMaxH][kMaxD];
  __shared__ const uint8_t* rows[kRefK];
  __shared__ bool fp4[kRefK];
  const int t = blockIdx.x, tid = threadIdx.x, h = tid / 4, part = tid % 4, n = a.D / 4, d0 = part * n;
  const int s = upper_owner(a.cu_q, a.S, t), K = a.window + a.topk;
  const uint16_t* q = a.q + (int64_t(t) * a.H + h) * a.D + d0;
  for (int d = 0; d < n; ++d) acc[h][d0 + d] = 0.0f;
  float peak = -1e30f, den = 0.0f;
  for (int k0 = 0; k0 < K; k0 += kRefK) {
    for (int i = tid; i < kRefK; i += int(blockDim.x)) {
      bool f = false;
      rows[i] = k0 + i < K ? attn_row(a, t, s, k0 + i, &f) : nullptr;
      fp4[i] = f;
    }
    __syncthreads();
    bool any = false;
    for (int i = 0; i < kRefK; ++i) any |= rows[i] != nullptr;
    if (any) {
      for (int e = tid; e < kRefK * a.D; e += int(blockDim.x)) {
        const int i = e / a.D, d = e % a.D;
        kv[i][d] = !rows[i] ? 0.0f : (fp4[i] ? lat_elem(rows[i], d, a.D) : win_elem(rows[i], d, a.D));
      }
      __syncthreads();
      float sc[kRefK], m = peak;
      for (int i = 0; i < kRefK; ++i) sc[i] = 0.0f;
      for (int d = 0; d < n; ++d) {
        const float qd = bf16_dec(q[d]);
        for (int i = 0; i < kRefK; ++i) sc[i] += qd * kv[i][d0 + d];
      }
      for (int i = 0; i < kRefK; ++i) {
        sc[i] += __shfl_xor_sync(0xffffffffu, sc[i], 1);
        sc[i] += __shfl_xor_sync(0xffffffffu, sc[i], 2);
        sc[i] *= a.scale;
        if (rows[i]) m = fmaxf(m, sc[i]);
      }
      const float keep = expf(peak - m);
      den *= keep;
      for (int i = 0; i < kRefK; ++i) {
        sc[i] = rows[i] ? expf(sc[i] - m) : 0.0f;
        den += sc[i];
      }
      for (int d = 0; d < n; ++d) {
        float v = acc[h][d0 + d] * keep;
        for (int i = 0; i < kRefK; ++i) v += sc[i] * kv[i][d0 + d];
        acc[h][d0 + d] = v;
      }
      peak = m;
    }
    __syncthreads();
  }
  uint16_t* o = a.out + (int64_t(t) * a.H + h) * a.D + d0;
  const float inv = den > 0.0f ? 1.0f / (den + expf(a.sink[h] - peak)) : 0.0f;
  for (int d = 0; d < n; ++d) o[d] = bf16_enc(acc[h][d0 + d] * inv);
}

// ============================================================================================ tensor-core kernel
//
// H = 64, D = 512 only. One block per query, 128 threads, thread = tensor-memory lane = KV row (QK) or output dim (PV).
// Both products put the KV on the M side (128 rows or 128 dims), so they run full-width MMAs with N = 64 heads:
//   S[row, head]  = kv [128, 512] x q^T          8 dim-chunks of 64, K-major A
//   O[dim, head] += kv^T [512, 128] x p^T        the same shared-memory tile read MN-major
// P = exp(S - ref): ref[h] is fixed at the first non-empty tile's maximum, so tensor memory only has to be rescaled if a
// later tile beats it by more than 40 nats. Until then P stays far inside FP32 / BF16 range.
#ifdef DS_TC_DEVICE
constexpr int kTcRows = 128, kTcKvBytes = 128 * 1024, kTcQBytes = 64 * 1024, kTcPBytes = 16 * 1024;
constexpr float kRescaleNats = 40.0f;

DS_D void put8_bf16(uint8_t* tile, uint32_t off, const float* v) {
  uint4 w;
  w.x = uint32_t(bf16_enc(v[0])) | (uint32_t(bf16_enc(v[1])) << 16);
  w.y = uint32_t(bf16_enc(v[2])) | (uint32_t(bf16_enc(v[3])) << 16);
  w.z = uint32_t(bf16_enc(v[4])) | (uint32_t(bf16_enc(v[5])) << 16);
  w.w = uint32_t(bf16_enc(v[6])) | (uint32_t(bf16_enc(v[7])) << 16);
  *reinterpret_cast<uint4*>(tile + tc::swz128(off)) = w;
}

__global__ void __launch_bounds__(128, 1) attn_tc_kernel(const __grid_constant__ AttnArgs a) {
  __shared__ __align__(1024) uint8_t sm[kTcKvBytes + kTcQBytes + kTcPBytes];
  __shared__ float part[4][64];
  __shared__ uint64_t bar;
  __shared__ uint32_t tmem;
  tc::set_smem_base(sm);
  uint8_t *kv = sm, *qt = sm + kTcKvBytes, *pt = qt + kTcQBytes;
  const int t = blockIdx.x, lane = threadIdx.x, wl = lane % 32, warp = lane / 32;
  const int s = upper_owner(a.cu_q, a.S, t), K = a.window + a.topk;

  if (lane == 0) { tc::mbar_init(&bar); tc::mbar_init_done(); }
  if (warp == 0) tc::tmem_alloc(&tmem, 512);
  __syncwarp();
  tc::fence_before();
  __syncthreads();
  tc::fence_after();
  const uint32_t tb = tmem, my = uint32_t(warp * 32) << 16, sc_col = tb, o_col = tb + 64;

  // Q tile: 8 dim-chunks, each 64 heads x 128 bytes
  for (int e = lane; e < 64 * 64; e += 128) {
    const int h = e / 64, c8 = e % 64;
    const uint4 v = *reinterpret_cast<const uint4*>(a.q + (int64_t(t) * 64 + h) * 512 + c8 * 8);
    *reinterpret_cast<uint4*>(qt + tc::swz128(uint32_t((c8 / 8) * 8192 + h * 128 + (c8 % 8) * 16))) = v;
  }
  float ref[64], den[64];
  for (int h = 0; h < 64; ++h) { ref[h] = -1e30f; den[h] = 0.0f; }
  bool started = false;
  uint32_t waits = 0;

  for (int k0 = 0; k0 < K; k0 += kTcRows) {
    bool fp4 = false;
    const uint8_t* row = k0 + lane < K ? attn_row(a, t, s, k0 + lane, &fp4) : nullptr;
    if (!__syncthreads_or(row != nullptr)) continue;
    float v8[8];
    if (!row) {
      for (int d = 0; d < 8; ++d) v8[d] = 0.0f;
      for (int c8 = 0; c8 < 64; ++c8) put8_bf16(kv, uint32_t((c8 / 8) * 16384 + lane * 128 + (c8 % 8) * 16), v8);
    } else if (fp4) {
      uint4 sc[2] = {reinterpret_cast<const uint4*>(row + 256)[0], reinterpret_cast<const uint4*>(row + 256)[1]};
      const uint8_t* sb = reinterpret_cast<const uint8_t*>(sc);
      for (int i = 0; i < 16; ++i) {  // 16 bytes = 32 dims
        const uint4 u = reinterpret_cast<const uint4*>(row)[i];
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        for (int j = 0; j < 4; ++j) {
          const int c8 = i * 4 + j;
          const float f = e4m3_dec(sb[c8 / 2]);
          for (int d = 0; d < 8; ++d) v8[d] = e2m1_dec(w[j] >> (4 * d)) * f;
          put8_bf16(kv, uint32_t((c8 / 8) * 16384 + lane * 128 + (c8 % 8) * 16), v8);
        }
      }
    } else {
      uint4 sc = *reinterpret_cast<const uint4*>(row + 512);
      const uint8_t* sb = reinterpret_cast<const uint8_t*>(&sc);
      for (int i = 0; i < 32; ++i) {  // 16 bytes = 16 dims
        const uint4 u = reinterpret_cast<const uint4*>(row)[i];
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        const float f = ue8m0_dec(sb[i / 2]);
        for (int j = 0; j < 2; ++j) {
          const int c8 = i * 2 + j;
          for (int d = 0; d < 8; ++d) v8[d] = e4m3_dec((w[j * 2 + d / 4] >> (8 * (d % 4))) & 255u) * f;
          put8_bf16(kv, uint32_t((c8 / 8) * 16384 + lane * 128 + (c8 % 8) * 16), v8);
        }
      }
    }
    __syncthreads();
    if (lane == 0) {  // QK
      tc::fence_smem_to_async();
      const uint32_t id = tc::idesc_bf16(128, 64, false);
      for (int c = 0; c < 8; ++c)
        for (int i = 0; i < 4; ++i)
          tc::mma_bf16(sc_col, tc::smem_desc(tc::smem_u32(kv) + uint32_t(c * 16384 + i * 32), 0, 1024, tc::kSw128),
                       tc::smem_desc(tc::smem_u32(qt) + uint32_t(c * 8192 + i * 32), 0, 1024, tc::kSw128), id, (c | i) != 0);
      tc::commit(&bar);
    }
    tc::mbar_wait(&bar, waits++);
    __syncwarp();
    tc::fence_after();
    float sc[64];
    for (int c = 0; c < 64; c += 16) tc::tmem_ld16(my + sc_col + uint32_t(c), sc + c);
    bool over = false;
    for (int h = 0; h < 64; ++h) {
      sc[h] *= a.scale;
      over |= row && sc[h] > ref[h] + kRescaleNats;
    }
    if (__syncthreads_or(over)) {  // always on the first tile, then almost never
      for (int h = 0; h < 64; ++h) {
        float m = row ? sc[h] : -1e30f;
        for (int d = 1; d < 32; d *= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
        if (wl == 0) part[warp][h] = m;
      }
      __syncthreads();
      float f[64];
      for (int h = 0; h < 64; ++h) {
        const float m = fmaxf(ref[h], fmaxf(fmaxf(part[0][h], part[1][h]), fmaxf(part[2][h], part[3][h])));
        f[h] = started ? expf(ref[h] - m) : 0.0f;
        den[h] *= f[h];
        ref[h] = m;
      }
      __syncthreads();
      if (started) {
        for (int c = 0; c < 256; c += 16) {
          float o[16];
          tc::tmem_ld16(my + o_col + uint32_t(c), o);
          for (int i = 0; i < 16; ++i) o[i] *= f[(c + i) % 64];
          tc::tmem_st16(my + o_col + uint32_t(c), o);
        }
      }
    }
    // P tile: K-major [64 heads, 128 rows], two 64-row chunks
    for (int h = 0; h < 64; ++h) {
      const float p = row ? expf(sc[h] - ref[h]) : 0.0f;
      den[h] += p;
      *reinterpret_cast<uint16_t*>(pt + tc::swz128(uint32_t((lane / 64) * 8192 + h * 128 + (lane % 64) * 2))) = bf16_enc(p);
    }
    __syncwarp();
    tc::fence_before();
    __syncthreads();
    if (lane == 0) {  // PV
      tc::fence_after();
      tc::fence_smem_to_async();
      const uint32_t id = tc::idesc_bf16(128, 64, true);
      for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 8; ++i)
          tc::mma_bf16(o_col + uint32_t(64 * j),
                       tc::smem_desc(tc::smem_u32(kv) + uint32_t(2 * j * 16384 + i * 2048), 16384, 1024, tc::kSw128),
                       tc::smem_desc(tc::smem_u32(pt) + uint32_t((i / 4) * 8192 + (i % 4) * 32), 0, 1024, tc::kSw128), id,
                       started || i != 0);
      tc::commit(&bar);
    }
    tc::mbar_wait(&bar, waits++);  // the KV and P tiles are rewritten next
    __syncwarp();
    tc::fence_after();
    started = true;
  }
  // denominators: sum over the 128 rows, then the sink
  for (int h = 0; h < 64; ++h) {
    float x = den[h];
    for (int d = 1; d < 32; d *= 2) x += __shfl_xor_sync(0xffffffffu, x, d);
    if (wl == 0) part[warp][h] = x;
  }
  __syncthreads();
  for (int h = 0; h < 64; ++h)
    den[h] = started ? 1.0f / (part[0][h] + part[1][h] + part[2][h] + part[3][h] + expf(a.sink[h] - ref[h])) : 0.0f;
  for (int c = 0; c < 256; c += 16) {
    float o[16];
    if (started) tc::tmem_ld16(my + o_col + uint32_t(c), o);
    for (int i = 0; i < 16; ++i) {
      const int h = (c + i) % 64, d = (c / 64) * 128 + lane;
      a.out[(int64_t(t) * 64 + h) * 512 + d] = bf16_enc(started ? o[i] * den[h] : 0.0f);
    }
  }
  __syncwarp();
  tc::fence_before();
  __syncthreads();
  if (warp == 0) { tc::fence_after(); tc::tmem_dealloc(tb, 512); }
}
#endif

inline void launch_attn(const AttnArgs& a, Impl impl, cudaStream_t stream) {
#ifdef DS_TC_DEVICE
  if (impl == Impl::Tcgen05) {
    DS_LAUNCH(dim3(a.T), dim3(128), stream, (a), attn_tc_kernel);
    return;
  }
#endif
  (void)impl;
  DS_LAUNCH(dim3(a.T), dim3(a.H * 4), stream, (a), attn_ref_kernel);
}
inline bool attn_tc_supports(const AttnArgs& a) { return a.H == 64 && a.D == 512; }

// ============================================================================================ SWA ring upkeep

struct RingArgs {
  const uint8_t* chunk;
  const int32_t *cu_chunk, *chunk_pos;
  const int32_t* slot_map;  // swa_slot_mapping (absolute ring row per chunk row, -1 = skip) or null
  uint8_t* ring;
  int32_t* ring_pos;
  const uint8_t* mask;      // swa_reinit_mask
  const uint8_t* ckpt;
  const int32_t *ckpt_page, *prefix_len;
  int S, R, Tk, window, row_bytes;
};

// Prefix-cache rehydration, before attention. A prefix hit starts a sequence in a ring that still holds another
// request's rows. For each masked sequence this rebuilds every ring row: the last 128 prefix positions come from the
// checkpointed window page, all other rows become empty. The compressed FP4 KV cannot provide these rows (it is a
// different projection), so the cache has to keep them.
__global__ void swa_reinit_kernel(const __grid_constant__ RingArgs a) {
  const int s = blockIdx.x, n16 = a.row_bytes / 16;
  if (!a.mask[s]) return;
  const int len = a.prefix_len[s], page = a.ckpt_page[s];
  for (int r = blockIdx.y; r < a.R; r += int(gridDim.y)) {
    const int p = len > 0 ? len - 1 - ((len - 1 - r) % a.R + a.R) % a.R : -1;
    const bool live = p >= 0 && p >= len - a.window && page > 0;
    const int64_t slot = int64_t(s) * a.R + r;
    if (live)
      for (int i = threadIdx.x; i < n16; i += int(blockDim.x))
        reinterpret_cast<uint4*>(a.ring + slot * a.row_bytes)[i] =
            reinterpret_cast<const uint4*>(a.ckpt + (int64_t(page) * DS_PAGE_TOKENS + p % int(DS_PAGE_TOKENS)) * a.row_bytes)[i];
    if (threadIdx.x == 0) a.ring_pos[slot] = live ? p : -1;
  }
}

// After attention: this step's rows enter the ring (only the last R of a longer chunk).
__global__ void swa_store_kernel(const __grid_constant__ RingArgs a) {
  const int i = blockIdx.x, n16 = a.row_bytes / 16, s = upper_owner(a.cu_chunk, a.S, i);
  const int o = i - a.cu_chunk[s], n = a.cu_chunk[s + 1] - a.cu_chunk[s], p = a.chunk_pos[s] + o;
  if (o >= n || o < n - a.R) return;
  const int64_t slot = a.slot_map ? a.slot_map[i] : int64_t(s) * a.R + p % a.R;
  if (slot < 0) return;
  for (int j = threadIdx.x; j < n16; j += int(blockDim.x))
    reinterpret_cast<uint4*>(a.ring + slot * a.row_bytes)[j] = reinterpret_cast<const uint4*>(a.chunk + int64_t(i) * a.row_bytes)[j];
  if (threadIdx.x == 0) a.ring_pos[slot] = p;
}

// Builds both argument blocks from the ABI structs. Returns a DsKernelStatus.
inline int32_t attn_args(const DsBatchPlan* p, const DsLayerSpec* l, const DsWeightHandle* w, int32_t nw, AttnArgs* a,
                         RingArgs* g) {
  *a = AttnArgs{};
  *g = RingArgs{};
  a->T = int(p->num_tokens); a->S = int(p->num_seqs); a->H = int(l->q_heads); a->D = int(l->head_dim);
  a->window = int(p->swa_window); a->block = int(p->kv_block_size);
  if (a->T <= 0 || a->S <= 0 || a->H > kMaxH || a->D > kMaxD || a->D % 128 || a->H % 8 || a->window <= 0) return DS_ERR_BAD_PLAN;
  a->scale = 1.0f / sqrtf(float(a->D));
  a->q = find_ptr<uint16_t>(w, nw, DS_IO_ATTN_Q);
  a->sink = find_ptr<float>(w, nw, DS_IO_ATTN_SINK);
  a->out = find_ptr<uint16_t>(w, nw, DS_IO_ATTN_OUT);
  a->pos = as_ptr<int32_t>(p->positions_ptr);
  a->cu_q = as_ptr<int32_t>(p->cu_seqlens_q_ptr);
  a->qidx = find_ptr<int32_t>(w, nw, DS_IO_QUERY_INDEX);
  a->chunk = find_ptr<uint8_t>(w, nw, DS_IO_KV_CHUNK);
  a->cu_chunk = find_ptr<int32_t>(w, nw, DS_IO_CU_KV_CHUNK);
  if (!a->cu_chunk) a->cu_chunk = a->cu_q;
  a->chunk_pos = find_ptr<int32_t>(w, nw, DS_IO_KV_CHUNK_POS);
  if (!a->q || !a->sink || !a->out) return DS_ERR_MISSING_WEIGHT;
  if (!a->pos || !a->cu_q || (a->chunk && !a->chunk_pos)) return DS_ERR_BAD_PLAN;
  if (l->kv_source_layer >= 0) {
    a->topk = int(DS_IO_INDEX_TOPK);
    a->topk_idx = as_ptr<int32_t>(p->indexer_topk_ptr);
    a->table = as_ptr<int32_t>(p->block_table_ptr);
    a->kv_pool = as_ptr<uint8_t>(p->kv_pool_base_ptr);
    if (!a->topk_idx || !a->table || !a->kv_pool || a->block <= 0) return DS_ERR_BAD_PLAN;
    if (!(p->flags & DS_FLAG_USE_FP4_KV)) return DS_ERR_UNSUPPORTED;  // compressed rows are FP4 only
    a->max_blocks = int((p->max_kv_len + p->kv_block_size - 1) / p->kv_block_size);
  }
  const DsWeightHandle* rp = find_weight(w, nw, DS_IO_SWA_POS);
  if (p->swa_pool_base_ptr && rp) {
    a->R = int(rp->byte_size / 4 / size_t(a->S));
    // a verify step writes draft_k rows that may be rolled back, so the ring must hold them on top of the window
    if (a->R < a->window + int(p->draft_k)) return DS_ERR_BAD_PLAN;
    a->ring = as_ptr<uint8_t>(p->swa_pool_base_ptr);
    a->ring_pos = as_ptr<int32_t>(rp->device_ptr);
    g->ring = as_ptr<uint8_t>(p->swa_pool_base_ptr);
    g->ring_pos = as_ptr<int32_t>(rp->device_ptr);
  }
  g->chunk = a->chunk; g->cu_chunk = a->cu_chunk; g->chunk_pos = a->chunk_pos;
  g->slot_map = as_ptr<int32_t>(p->swa_slot_mapping_ptr);
  g->S = a->S; g->R = a->R; g->window = a->window; g->row_bytes = a->D + a->D / 32;
  if (const DsWeightHandle* c = find_weight(w, nw, DS_IO_KV_CHUNK)) g->Tk = int(c->byte_size / size_t(g->row_bytes));
  if (p->flags & DS_FLAG_HAS_SWA_REINIT) {
    g->mask = as_ptr<uint8_t>(p->swa_reinit_mask_ptr);
    g->ckpt = find_ptr<uint8_t>(w, nw, DS_IO_SWA_CKPT);
    g->ckpt_page = find_ptr<int32_t>(w, nw, DS_IO_SWA_CKPT_PAGE);
    g->prefix_len = find_ptr<int32_t>(w, nw, DS_IO_PREFIX_LEN);
    if (!g->mask || !g->ring) return DS_ERR_BAD_PLAN;
    if (!g->ckpt || !g->ckpt_page || !g->prefix_len) return DS_ERR_MISSING_WEIGHT;
  }
  return DS_OK;
}

// reinit -> attention -> store
inline int32_t run_attention(const DsBatchPlan* p, const AttnArgs& a, const RingArgs& g, Impl impl, cudaStream_t st) {
  if (impl == Impl::Tcgen05 && !attn_tc_supports(a)) return DS_ERR_UNSUPPORTED;
  if (p->flags & DS_FLAG_HAS_SWA_REINIT) DS_LAUNCH(dim3(g.S, 16), dim3(33), st, (g), swa_reinit_kernel);
  launch_attn(a, impl, st);
  if (g.ring && g.chunk && g.Tk > 0) DS_LAUNCH(dim3(g.Tk), dim3(33), st, (g), swa_store_kernel);
  return DS_OK;
}

inline void attn_cost(const AttnArgs& a, const RingArgs& g, uint64_t* bytes, uint64_t* flops) {
  const uint64_t T = a.T, H = a.H, D = a.D, K = a.window + a.topk;
  *flops += 4 * T * H * K * D;                    // QK + PV, every slot counted full
  *bytes += 2 * T * H * D * 2 + T * a.topk * 4;   // q in, o out, indices
  const uint64_t lat = D / 2 + D / 16, win = D + D / 32;
  if (g.chunk && g.Tk > 0 && T >= uint64_t(a.window))  // prefill: every KV row once
    *bytes += uint64_t(g.Tk) * win * (g.ring ? 2 : 1) + (a.topk ? T * lat : 0);
  else  // decode: each query's own rows
    *bytes += T * (a.window * win + a.topk * lat);
}

}  // namespace ds
