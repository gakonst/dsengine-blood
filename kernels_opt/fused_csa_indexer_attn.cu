// fused_csa_indexer_attn.cu: prefill attention of a DS1214 layer: lightning indexer + exact top-512, then sparse attention
// over the 128-token window and the 512 selected FP4 rows. Drop-in for the csa_prefill plugin (same tensors, same math;
// arguments, slot rules and ring upkeep come from ../kernels/src/csa_attn.cuh and csa_indexer.cuh).
//
// index_select_kernel. One block scores Q queries of a sequence against every key they can see (kind::mxf4, E2M1 x E2M1,
// 128 keys x 32 Q columns) and selects their top 512 without the scores ever leaving shared memory. The first radix
// histogram is filled while scoring. Selection is exact: ties go to the lower position, output ascends.
//
// flash_mla_kernel. One persistent block per SM walks a contiguous range of queries, two groups of 128 threads:
//   warps 4-7  loader, thread = KV row: decodes a tile while the next tile's FP4 rows are on their way into registers,
//              and issues S = q kv^T for each half as soon as it is decoded
//   warps 0-3  softmax, thread = tensor-memory lane: P = exp(S), issues O += P kv
// Eight warps and not nine: the ninth would cut the registers per thread from 252 to 168.
// A tile is 128 rows x 512 dims in two halves of 256 dims. The value product frees them one by one, so the next tile is
// decoded under the tail of this one. Decoding is two BF16x2 multiplies per pair of values: an E2M1 or E4M3 code moved
// into the exponent field of a BF16 is the value times 2^-126 or 2^-120, subnormals included, so one scaled multiply
// gives the exact BF16 without a lookup or a branch.
#include "csa_attn.cuh"
#include "csa_indexer.cuh"
#include "kx.cuh"
#include "kx_io.h"

namespace kx {

// ================================================================================================= attention
constexpr int kMlaThreads = 256, kMaxTiles = 16;
constexpr int kHalf = 4 * 128 * 128, kQt = 8 * 64 * 128, kPt = 2 * 64 * 128;
struct MlaSmem {  // after 2 * kHalf + kQt + kPt bytes of tiles
  float part[4][64], ref[64], decay[64];
  uint32_t valid[2][kMaxTiles][4];  // by parity of the query: which rows exist, one bit per lane and warp
  uint64_t q_free, meta, kv_empty[2], s_full, o_full;
  uint32_t tmem;
};
constexpr size_t kMlaSmemBytes = size_t(2 * kHalf + kQt + kPt) + sizeof(MlaSmem);
static_assert(kMlaSmemBytes <= kMaxDynSmem, "shared memory");

// Two packed values -> BF16x2. scale is the block scale times 2^62 (FP4) or 2^60 (FP8), in both halves.
DS_D uint32_t fp4x2_bf16(uint32_t b, uint32_t scale) {
  const uint32_t w = ((b & 0x07u) << 6) | ((b & 0x08u) << 12) | ((b & 0x70u) << 18) | ((b & 0x80u) << 24);
  return mul_bf16x2(mul_bf16x2(w, 0x5f805f80u), scale);  // 2^64, then the rest
}
DS_D uint32_t fp8x2_bf16(uint32_t b, uint32_t scale) {
  const uint32_t w = ((b & 0x7fu) << 4) | ((b & 0x80u) << 8) | ((b & 0x7f00u) << 12) | ((b & 0x8000u) << 16);
  return mul_bf16x2(mul_bf16x2(w, 0x5d805d80u), scale);  // 2^60
}
DS_HD uint32_t twice_bf16(float f) { const uint32_t b = bf16_enc(f); return b | (b << 16); }

struct Fp4Row { uint4 v[18]; };  // one 288-byte row

__global__ void __launch_bounds__(kMlaThreads, 1) flash_mla_kernel(const __grid_constant__ AttnArgs a) {
  uint8_t *sm = smem_base(), *kv = sm, *qt = sm + 2 * kHalf, *pt = qt + kQt;
  MlaSmem* s = reinterpret_cast<MlaSmem*>(pt + kPt);
  const int id = tid(), warp = id / 32, lane = id % 32, K = a.window + a.topk, tiles = div_up(K, 128);
  if (id == 0) {
    bar_init(&s->q_free, 1); bar_init(&s->meta, 4);
    for (int h = 0; h < 2; ++h) bar_init(&s->kv_empty[h], 1);
    bar_init(&s->s_full, 1); bar_init(&s->o_full, 1);
    bar_init_done();
  }
  if (warp == 0) tmem_alloc(&s->tmem, 512);
  __syncwarp();
  tc::fence_before();
  pdl_trigger();
  pdl_wait();
  sync_cta();
  tc::fence_after();
  const uint32_t sc = s->tmem, oc = sc + 64, ka = smem_u32(kv), qa = smem_u32(qt), pa = smem_u32(pt);
  const int t0 = int(share(a.T, cta_id(), num_ctas())), t1 = int(share(a.T, cta_id() + 1, num_ctas()));

  if (warp >= 4) {
    // ---- loader
    const int r = id - 128;
    uint32_t c = 0;  // tiles decoded so far
    for (int t = t0; t < t1; ++t) {
      const uint32_t n = uint32_t(t - t0);
      uint4 q[32];  // q for this query: loaded early, stored once the last score product of the query before is done
      KX_UNROLL for (int i = 0; i < 32; ++i) {
        const int e = r + i * 128, h = e / 64, c8 = e % 64;
        q[i] = *reinterpret_cast<const uint4*>(a.q + (int64_t(t) * 64 + h) * 512 + c8 * 8);
      }
      const int seq = upper_owner(a.cu_q, a.S, t);
      const uint8_t* row[kMaxTiles];
      uint32_t live = 0;
      for (int k = 0; k < tiles; ++k) {
        bool f = false;
        row[k] = k * 128 + r < K ? attn_row(a, t, seq, k * 128 + r, &f) : nullptr;
        const uint32_t m = __ballot_sync(0xffffffffu, row[k] != nullptr);
        if (lane == 0) s->valid[n & 1][k][warp - 4] = m;
      }
      bar_sync(3, 128);
      for (int k = 0; k < tiles; ++k)
        if ((s->valid[n & 1][k][0] | s->valid[n & 1][k][1] | s->valid[n & 1][k][2] | s->valid[n & 1][k][3]) != 0) live |= 1u << k;
      __syncwarp();
      if (lane == 0) bar_arrive(&s->meta);
      if (n > 0) bar_wait(&s->q_free, n - 1);
      KX_UNROLL for (int i = 0; i < 32; ++i) {
        const int e = r + i * 128, h = e / 64, c8 = e % 64;
        *reinterpret_cast<uint4*>(qt + tc::swz128(uint32_t((c8 / 8) * 8192 + h * 128 + (c8 % 8) * 16))) = q[i];
      }
      if (live == 0 && r == 0) bar_arrive(&s->q_free);  // no score product will read this q

      auto put = [&](int c8, uint4 w) {  // 8 dims of this thread's row
        *reinterpret_cast<uint4*>(kv + tc::swz128(uint32_t((c8 / 8) * 16384 + r * 128 + (c8 % 8) * 16))) = w;
      };
      // Half h is decoded: S = kv . q for its four chunks of 64 dims.
      auto score = [&](int h, bool last) {
        fence_async();
        bar_sync(3, 128);
        if (r != 0) return;
        for (int j = h * 4; j < h * 4 + 4; ++j)
          for (int i = 0; i < 4; ++i)
            mma_bf16(sc, tc::smem_desc(ka + uint32_t(j * 16384 + i * 32), 0, 1024, tc::kSw128),
                     tc::smem_desc(qa + uint32_t(j * 8192 + i * 32), 0, 1024, tc::kSw128), tc::idesc_bf16(128, 64, false), (j | i) != 0);
        if (h == 0) return;
        commit(&s->s_full);
        if (last) commit(&s->q_free);
      };
      auto fetch4 = [&](int k, Fp4Row* x) {
        KX_UNROLL for (int i = 0; i < 18; ++i) x->v[i] = row[k] ? reinterpret_cast<const uint4*>(row[k])[i] : make_uint4(0, 0, 0, 0);
      };
      auto next_live = [&](int k) { ++k; while (k < tiles && !((live >> k) & 1u)) ++k; return k; };
      const int wt = a.window / 128;  // tiles below wt hold window rows (FP8), the others FP4 rows
      int k = next_live(-1);
      Fp4Row nxt;
      bool have = false;
      while (k < tiles) {
        const int k1 = next_live(k);
        if (k < wt) {
          if (k1 < tiles && k1 >= wt) { fetch4(k1, &nxt); have = true; }
          const uint4 z = make_uint4(0, 0, 0, 0), f = row[k] ? *reinterpret_cast<const uint4*>(row[k] + 512) : z;
          const uint32_t fw[4] = {f.x, f.y, f.z, f.w};
          KX_UNROLL for (int h = 0; h < 2; ++h) {
            uint4 u[16];
            KX_UNROLL for (int i = 0; i < 16; ++i) u[i] = row[k] ? reinterpret_cast<const uint4*>(row[k])[h * 16 + i] : z;
            if (c > 0) bar_wait(&s->kv_empty[h], c - 1);
            KX_UNROLL for (int i = 0; i < 16; ++i) {  // 16 dims
              const int b = (h * 16 + i) / 2;
              const uint32_t sc2 = twice_bf16(ue8m0_dec((fw[b / 4] >> (8 * (b % 4))) & 255u) * 1152921504606846976.0f);
              put(h * 32 + i * 2, make_uint4(fp8x2_bf16(u[i].x & 0xffffu, sc2), fp8x2_bf16(u[i].x >> 16, sc2), fp8x2_bf16(u[i].y & 0xffffu, sc2), fp8x2_bf16(u[i].y >> 16, sc2)));
              put(h * 32 + i * 2 + 1, make_uint4(fp8x2_bf16(u[i].z & 0xffffu, sc2), fp8x2_bf16(u[i].z >> 16, sc2), fp8x2_bf16(u[i].w & 0xffffu, sc2), fp8x2_bf16(u[i].w >> 16, sc2)));
            }
            score(h, k1 >= tiles);
          }
        } else {
          if (!have) fetch4(k, &nxt);
          const Fp4Row x = nxt;
          if (k1 < tiles) fetch4(k1, &nxt);
          KX_UNROLL for (int h = 0; h < 2; ++h) {
            if (c > 0) bar_wait(&s->kv_empty[h], c - 1);
            KX_UNROLL for (int i = 0; i < 8; ++i) {  // 32 dims, two scales
              const uint4 u = x.v[h * 8 + i], f = x.v[16 + h];
              const uint32_t w[4] = {u.x, u.y, u.z, u.w}, fw[4] = {f.x, f.y, f.z, f.w}, f2 = fw[i / 2] >> (16 * (i % 2));
              KX_UNROLL for (int j = 0; j < 4; ++j) {
                const uint32_t sc2 = twice_bf16(e4m3_dec((f2 >> (8 * (j / 2))) & 255u) * 4611686018427387904.0f);
                put(h * 32 + i * 4 + j, make_uint4(fp4x2_bf16(w[j] & 255u, sc2), fp4x2_bf16((w[j] >> 8) & 255u, sc2),
                                                   fp4x2_bf16((w[j] >> 16) & 255u, sc2), fp4x2_bf16(w[j] >> 24, sc2)));
              }
            }
            score(h, k1 >= tiles);
          }
        }
        ++c;
        k = k1;
      }
    }
  } else {
    // ---- softmax. P = exp(S - ref) with ref fixed at the first tile's maximum; tensor memory is rescaled only when a
    // later tile beats it by more than 40 nats, so P and O stay far inside FP32 and BF16 range. ref is the same for all
    // lanes and lives in shared memory, which leaves registers for one denominator and one score per head.
    const uint32_t my = uint32_t(warp * 32) << 16;
    uint32_t c = 0, seen = 0;  // tiles so far; value products waited for
    for (int t = t0; t < t1; ++t) {
      const uint32_t n = uint32_t(t - t0);
      bar_wait(&s->meta, n);
      uint32_t live = 0, mine = 0;
      for (int k = 0; k < tiles; ++k) {
        const uint32_t* v = s->valid[n & 1][k];
        live |= uint32_t((v[0] | v[1] | v[2] | v[3]) != 0) << k;
        mine |= ((v[warp] >> lane) & 1u) << k;
      }
      float den[64];
      KX_UNROLL for (int h = 0; h < 64; ++h) den[h] = 0.0f;
      if (id < 64) s->ref[id] = -1e30f;
      bar_sync(1, 128);
      bool started = false;
      for (int k = 0; k < tiles; ++k) {
        if (!((live >> k) & 1u)) continue;
        const bool here = (mine >> k) & 1u;
        bar_wait(&s->s_full, c);
        __syncwarp();
        tc::fence_after();
        float x[64];
        KX_UNROLL for (int i = 0; i < 64; i += 16) tmem_ld16(my + sc + uint32_t(i), x + i);
        bool over = false;
        KX_UNROLL for (int h = 0; h < 64; ++h) { x[h] *= a.scale; over |= here && x[h] > s->ref[h] + kRescaleNats; }
        while (seen < c) bar_wait(&s->o_full, seen++);
        const uint32_t any = __ballot_sync(0xffffffffu, over);
        if (lane == 0) s->part[warp][0] = u2f(any);
        bar_sync(1, 128);
        const bool rescale = (f2u(s->part[0][0]) | f2u(s->part[1][0]) | f2u(s->part[2][0]) | f2u(s->part[3][0])) != 0;
        bar_sync(1, 128);
        if (rescale) {
          KX_UNROLL for (int h = 0; h < 64; ++h) {
            float m = here ? x[h] : -1e30f;
            KX_UNROLL for (int d = 1; d < 32; d *= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
            if (lane == 0) s->part[warp][h] = m;
          }
          bar_sync(1, 128);
          if (id < 64) {
            const float old = s->ref[id];
            const float m = fmaxf(old, fmaxf(fmaxf(s->part[0][id], s->part[1][id]), fmaxf(s->part[2][id], s->part[3][id])));
            s->decay[id] = started ? expf(old - m) : 0.0f;
            s->ref[id] = m;
          }
          bar_sync(1, 128);
          KX_UNROLL for (int h = 0; h < 64; ++h) den[h] *= s->decay[h];
          if (started) {
            tc::fence_after();
            for (int i = 0; i < 256; i += 16) {
              float o[16];
              tmem_ld16(my + oc + uint32_t(i), o);
              KX_UNROLL for (int j = 0; j < 16; ++j) o[j] *= s->decay[i % 64 + j];
              tmem_st16(my + oc + uint32_t(i), o);
            }
          }
          bar_sync(1, 128);
        }
        uint8_t* pr = pt + (id / 64) * 8192 + (id % 64) * 2;
        KX_UNROLL for (int h = 0; h < 64; ++h) {
          const float p = here ? exp2_fast((x[h] - s->ref[h]) * 1.4426950408889634f) : 0.0f;
          den[h] += p;
          // Row h of a 128-byte-swizzled tile whose groups of 8 rows are 1024 bytes: the same XOR for every group.
          *reinterpret_cast<uint16_t*>(pt + ((uint32_t(pr - pt) + uint32_t(h * 128)) ^ uint32_t((h & 7) << 4))) = bf16_enc(p);
        }
        __syncwarp();
        tc::fence_before();
        fence_async();
        bar_sync(1, 128);
        if (id == 0) {  // O += kv^T . P, 128 dims at a time; each half of the tile is free after its two products
          tc::fence_after();
          for (int j = 0; j < 4; ++j) {
            for (int i = 0; i < 8; ++i)
              mma_bf16(oc + uint32_t(64 * j), tc::smem_desc(ka + uint32_t(2 * j * 16384 + i * 2048), 16384, 1024, tc::kSw128),
                       tc::smem_desc(pa + uint32_t((i / 4) * 8192 + (i % 4) * 32), 0, 1024, tc::kSw128), tc::idesc_bf16(128, 64, true),
                       started || i != 0);
            if (j & 1) commit(&s->kv_empty[j / 2]);
          }
          commit(&s->o_full);
        }
        started = true;
        ++c;
      }
      KX_UNROLL for (int h = 0; h < 64; ++h) {
        float x = den[h];
        KX_UNROLL for (int d = 1; d < 32; d *= 2) x += __shfl_xor_sync(0xffffffffu, x, d);
        if (lane == 0) s->part[warp][h] = x;
      }
      bar_sync(1, 128);
      if (id < 64)
        s->decay[id] = started ? 1.0f / (((s->part[0][id] + s->part[1][id]) + s->part[2][id]) + s->part[3][id] + expf(a.sink[id] - s->ref[id])) : 0.0f;
      bar_sync(1, 128);
      while (seen < c) bar_wait(&s->o_full, seen++);
      __syncwarp();
      tc::fence_after();
      for (int i = 0; i < 256; i += 16) {
        float o[16];
        if (started) tmem_ld16(my + oc + uint32_t(i), o);
        KX_UNROLL for (int j = 0; j < 16; ++j)
          a.out[(int64_t(t) * 64 + i % 64 + j) * 512 + (i / 64) * 128 + id] = bf16_enc(started ? o[j] * s->decay[i % 64 + j] : 0.0f);
      }
      __syncwarp();
      tc::fence_before();
      bar_sync(1, 128);
    }
  }
  sync_cta();
  if (warp == 0) { tc::fence_after(); tmem_dealloc(sc, 512); }
}
inline bool flash_mla_supports(const AttnArgs& a) {
  return a.H == 64 && a.D == 512 && a.window % 128 == 0 && a.window + a.topk <= 128 * kMaxTiles;
}

// ================================================================================================= indexer + top-k
constexpr int kScores = 32768, kBins = 2048, kKeyTile = 8192;
struct SelSmem {
  uint8_t keys[2][kKeyTile], q[kKeyTile], ksf[2][512], qsf[512];
  float w[4][kIH];
  float score[kScores];     // [Q, N]
  int hist[4][kBins], h2[kBins];
  uint32_t gt[kScores / 32], eq[kScores / 32];
  int at[kScores / 32];
  int tot[4];
  uint32_t cut;
  int need;
  uint64_t bar[2];
  uint32_t tmem;
};
static_assert(sizeof(SelSmem) <= kMaxDynSmem, "shared memory");

// Finds the bin holding the need-th largest key; writes the bin and what is still needed inside it.
DS_D void kth_bin(SelSmem* s, const int* hist, int bins, uint32_t prefix, int bits) {
  const int id = tid(), per = bins / 128;
  int mine = 0, all;
  for (int j = 0; j < per; ++j) mine += hist[bins - 1 - (id * per + j)];
  int before = scan_excl(mine, s->tot, &all);
  const int need = s->need;
  sync_cta();
  if (before < need && need <= before + mine)
    for (int j = 0; j < per; ++j) {
      const int b = bins - 1 - (id * per + j);
      if (need <= before + hist[b]) { s->cut = (prefix << bits) | uint32_t(b); s->need = need - before; break; }
      before += hist[b];
    }
  sync_cta();
}

// Q consecutive queries per block, Q * N <= kScores.
template <int Q>
__global__ void __launch_bounds__(128, 1) index_select_kernel(const __grid_constant__ IndexArgs a) {
  SelSmem* s = reinterpret_cast<SelSmem*>(smem_base());
  constexpr int kN = Q * kIH;
  const int r = tid(), warp = r / 32, lane = r % 32;
  if (r == 0) { bar_init(&s->bar[0], 1); bar_init(&s->bar[1], 1); bar_init_done(); }
  if (warp == 0) tmem_alloc(&s->tmem, 512);
  __syncwarp();
  tc::fence_before();
  pdl_trigger();
  pdl_wait();
  sync_cta();
  tc::fence_after();
  const uint32_t tb = s->tmem, sfb = tb + 2 * kN, my = uint32_t(warp * 32) << 16;
  uint32_t waits[2] = {0, 0};

  auto fp4_row = [&](const uint8_t* row, uint8_t* tile, uint8_t* sf) {
    for (int i = 0; i < 4; ++i)
      *reinterpret_cast<uint4*>(tile + tc::swz64(uint32_t(r * 64 + i * 16))) = [&] {
        if (!row) return make_uint4(0, 0, 0, 0);
        const uint32_t* w = reinterpret_cast<const uint32_t*>(row) + i * 4;  // rows are 68 bytes, only 4-byte aligned
        return make_uint4(w[0], w[1], w[2], w[3]);
      }();
    *reinterpret_cast<uint32_t*>(sf + tc::sf_atom_word(r)) = row ? reinterpret_cast<const uint32_t*>(row)[16] : 0x7f7f7f7fu;
  };

  const int64_t range1 = share(div_up(a.T, Q), cta_id() + 1, num_ctas());
  for (int64_t grp = share(div_up(a.T, Q), cta_id(), num_ctas()); grp < range1; ++grp)
    for (int t = int(grp) * Q; t < a.T && t < int(grp + 1) * Q;) {
      const int seq = upper_owner(a.cu_q, a.S, t);
      int nq = a.cu_q[seq + 1] - t, most = 0, vis[Q];
      nq = nq < int(grp + 1) * Q - t ? nq : int(grp + 1) * Q - t;
      for (int i = 0; i < Q; ++i) { vis[i] = i < nq ? visible(a, t + i, seq) : 0; most = vis[i] > most ? vis[i] : most; }
      if (r < kN) {
        const int qi = r / kIH, h = r % kIH;
        s->w[qi][h] = qi < nq ? a.w[int64_t(t + qi) * kIH + h] : 0.0f;
      }
      fp4_row(r < nq * kIH ? a.q + (int64_t(t) * kIH + r) * kIdxRow : nullptr, s->q, s->qsf);
      for (int i = r; i < Q * kBins; i += 128) s->hist[i / kBins][i % kBins] = 0;
      fence_async();
      sync_cta();
      if (r == 0) sf_to_tmem(sfb, s->qsf);
      // Two key tiles in turn: while the tensor cores score one, the threads load the next and reduce the one before.
      const int tiles = most <= a.k ? 0 : div_up(most, 128);  // nothing to rank when everything visible is kept
      bool exists[2] = {false, false};
      for (int n = 0; n <= tiles; ++n) {
        const int st = n & 1;
        if (n < tiles) {
          const uint8_t* row = n * 128 + r < most ? index_row(a, seq, n * 128 + r) : nullptr;
          exists[st] = row != nullptr;
          fp4_row(row, s->keys[st], s->ksf[st]);
          fence_async();
          sync_cta();
          if (r == 0) {
            tc::fence_after();
            const uint32_t sfa = sfb + 4 + uint32_t(4 * st);
            sf_to_tmem(sfa, s->ksf[st]);
            for (int i = 0; i < 2; ++i)
              mma_mxf4(tb + uint32_t(st * kN), tc::smem_desc(smem_u32(s->keys[st]) + uint32_t(i * 32), 0, 512, tc::kSw64),
                       tc::smem_desc(smem_u32(s->q) + uint32_t(i * 32), 0, 512, tc::kSw64),
                       tc::idesc_scaled(tc::kMxf4E2M1, 128, kN, i * 2), sfa, sfb, i != 0);
            commit(&s->bar[st]);
          }
        }
        if (n > 0) {
          const int p = (n - 1) & 1, key = (n - 1) * 128 + r;
          bar_wait(&s->bar[p], waits[p]++);
          __syncwarp();
          tc::fence_after();
          for (int q = 0; q < nq; ++q) {
            float v[32], sum = 0.0f;
            tmem_ld16(my + tb + uint32_t(p * kN + q * 32), v);
            tmem_ld16(my + tb + uint32_t(p * kN + q * 32 + 16), v + 16);
            for (int h = 0; h < kIH; ++h) sum += fmaxf(v[h], 0.0f) * s->w[q][h];
            if (key >= vis[q]) continue;
            const float x = exists[p] ? sum : -INFINITY;
            s->score[q * a.N + key] = x;
            atomicAdd(&s->hist[q][order_key(x) >> 21], 1);
          }
          __syncwarp();
          tc::fence_before();
          sync_cta();
        }
      }
      for (int q = 0; q < nq; ++q) {
        int32_t* out = a.topk + int64_t(t + q) * a.k;
        if (vis[q] <= a.k) {
          for (int i = r; i < a.k; i += 128) out[i] = i < vis[q] ? i : -1;
          continue;
        }
        const float* x = s->score + q * a.N;
        if (r == 0) s->need = a.k;
        sync_cta();
        kth_bin(s, s->hist[q], kBins, 0, 0);
        constexpr int kShift[2] = {10, 0}, kBits[2] = {11, 10};
        for (int l = 0; l < 2; ++l) {
          const uint32_t want = s->cut;
          for (int i = r; i < kBins; i += 128) s->h2[i] = 0;
          sync_cta();
          for (int i = r; i < vis[q]; i += 128) {
            const uint32_t key = order_key(x[i]);
            if ((key >> (kShift[l] + kBits[l])) == want) atomicAdd(&s->h2[(key >> kShift[l]) & ((1u << kBits[l]) - 1u)], 1);
          }
          sync_cta();
          kth_bin(s, s->h2, 1 << kBits[l], want, kBits[l]);
        }
        // Keep every key above the cut and the first need keys equal to it. One bit per position, 32 positions a warp.
        const uint32_t cut = s->cut;
        const int quota = s->need, words = div_up(vis[q], 32);
        for (int c = warp; c < words; c += 4) {
          const int i = c * 32 + lane;
          const uint32_t key = i < vis[q] ? order_key(x[i]) : 0u;
          const uint32_t g = __ballot_sync(0xffffffffu, i < vis[q] && key > cut), e = __ballot_sync(0xffffffffu, i < vis[q] && key == cut);
          if (lane == 0) { s->gt[c] = g; s->eq[c] = e; }
        }
        sync_cta();
        const int per = div_up(words, 128), lo = r * per, hi = lo + per < words ? lo + per : words;
        int mine = 0, all;
        for (int c = lo; c < hi; ++c) mine += __popc(s->eq[c]);
        int eq_before = scan_excl(mine, s->tot, &all);
        mine = 0;
        for (int c = lo; c < hi; ++c) {
          uint32_t e = s->eq[c];
          const int have = __popc(e);
          int take = quota - eq_before;
          take = take < 0 ? 0 : (take > have ? have : take);
          eq_before += have;
          for (int drop = have - take; drop > 0; --drop) {  // clear the highest set bits
            uint32_t m = e | (e >> 1);
            m |= m >> 2; m |= m >> 4; m |= m >> 8; m |= m >> 16;
            e &= m >> 1;
          }
          s->gt[c] |= e;
          mine += __popc(s->gt[c]);
        }
        int at = scan_excl(mine, s->tot, &all);
        for (int c = lo; c < hi; ++c) { s->at[c] = at; at += __popc(s->gt[c]); }
        sync_cta();
        for (int c = warp; c < words; c += 4) {
          const uint32_t m = s->gt[c];
          if ((m >> lane) & 1u) out[s->at[c] + __popc(m & ((1u << lane) - 1u))] = c * 32 + lane;
        }
        sync_cta();
      }
      sync_cta();
      t += nq;
    }
  sync_cta();
  if (warp == 0) { tc::fence_after(); tmem_dealloc(tb, 512); }
}

inline int launch_select(const IndexArgs& a, int sms, cudaStream_t st) {
  int rc = 0;
  const int Q = kScores / a.N >= 4 ? 4 : kScores / a.N, groups = div_up(a.T, Q >= 2 ? (Q >= 4 ? 4 : 2) : 1), ctas = groups < sms ? groups : sms;
  if (Q >= 4) KX_LAUNCH(rc, st, ctas, 128, 1, sizeof(SelSmem), true, (a), index_select_kernel<4>);
  else if (Q >= 2) KX_LAUNCH(rc, st, ctas, 128, 1, sizeof(SelSmem), true, (a), index_select_kernel<2>);
  else KX_LAUNCH(rc, st, ctas, 128, 1, sizeof(SelSmem), true, (a), index_select_kernel<1>);
  return rc;
}
}  // namespace kx

namespace {
kx::Timer g_t;
int g_sms = 148;

int32_t init(uint64_t, int32_t device, uint32_t) {
  cudaSetDevice(device);
  g_t.init();
#ifdef DS_CPU_EMU
  g_sms = 5;
#else
  cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, device);
#endif
  return ds::cuda_status("fused_csa init");
}

int32_t run(const DsBatchPlan* p, const DsLayerSpec* l, const DsWeightHandle* w, int32_t nw, void* scratch, size_t bytes, DsKernelMetrics* m) {
  if (!ds::plan_ok(p) || !l) return DS_ERR_BAD_PLAN;
  const cudaStream_t st = kx::stream_of(p);
  ds::AttnArgs a;
  ds::RingArgs g;
  int32_t rc = ds::attn_args(p, l, w, nw, &a, &g);
  if (rc != DS_OK) return rc;
  ds::Scratch sc{static_cast<uint8_t*>(scratch), bytes};
  uint64_t idx_bytes = 0, idx_flops = 0, att_bytes = 0, att_flops = 0;
  int krc = 0;
  if (m) g_t.start(st);
  if (l->index_source_layer == int32_t(l->layer_idx)) {
    const int N = int(p->max_kv_len + 127) / 128 * 128;
    // The in-SM selection wants many queries and at most 32K keys. Long contexts and small batches cut the keys over
    // blocks instead, with the scores in scratch: the two-kernel path of csa_indexer.cuh.
    if (N <= kx::kScores && int(p->num_tokens) >= g_sms) {
      std::vector<DsWeightHandle> pack;
      for (int i = 0; i < nw; ++i)
        if (w[i].kind != DS_IO_INDEX_Q && w[i].kind != DS_IO_INDEX_W) pack.push_back(w[i]);
      rc = ds::run_indexer(p, l, pack.data(), int32_t(pack.size()), ds::Impl::Tcgen05, &sc, st, &idx_bytes, &idx_flops);  // new rows only
      if (rc != DS_OK) return rc;
      ds::IndexArgs x{};
      x.q = ds::find_ptr<uint8_t>(w, nw, DS_IO_INDEX_Q);
      x.w = ds::find_ptr<float>(w, nw, DS_IO_INDEX_W);
      if (!x.q || !x.w) return DS_ERR_MISSING_WEIGHT;
      x.pool = ds::as_ptr<uint8_t>(p->indexer_pool_base_ptr);
      x.table = ds::as_ptr<int32_t>(p->block_table_ptr);
      x.pos = ds::as_ptr<int32_t>(p->positions_ptr);
      x.cu_q = ds::as_ptr<int32_t>(p->cu_seqlens_q_ptr);
      x.cu_k = ds::as_ptr<int32_t>(p->cu_seqlens_k_ptr);
      x.topk = ds::as_ptr<int32_t>(p->indexer_topk_ptr);
      x.T = a.T; x.S = a.S; x.k = int(DS_IO_INDEX_TOPK); x.N = N; x.block = int(p->kv_block_size);
      if (!x.pool || !x.table || !x.cu_k || !x.topk || x.block <= 0) return DS_ERR_BAD_PLAN;
      x.max_blocks = int((p->max_kv_len + p->kv_block_size - 1) / p->kv_block_size);
      x.ratio = l->layer_idx < 20 ? 2 : 1;
      krc = kx::launch_select(x, g_sms, st);
      const uint64_t T = uint64_t(x.T), n = uint64_t(N);
      idx_flops += T * n * 32 * 128;  // 2 per multiply-add, half the keys visible on average
      idx_bytes += T * 32 * 68 + T * 32 * 4 + n * uint64_t(x.S) * 68 + T * 512 * 4;
    } else {
      rc = ds::run_indexer(p, l, w, nw, ds::Impl::Tcgen05, &sc, st, &idx_bytes, &idx_flops);
      if (rc != DS_OK) return rc;
    }
  }
  if (krc == 0) {
    if (kx::flash_mla_supports(a)) {
      if (p->flags & DS_FLAG_HAS_SWA_REINIT) DS_LAUNCH(dim3(g.S, 16), dim3(33), st, (g), ds::swa_reinit_kernel);
      KX_LAUNCH(krc, st, a.T < g_sms ? a.T : g_sms, kx::kMlaThreads, 1, kx::kMlaSmemBytes, true, (a), kx::flash_mla_kernel);
      if (g.ring && g.chunk && g.Tk > 0) DS_LAUNCH(dim3(g.Tk), dim3(33), st, (g), ds::swa_store_kernel);
    } else {
      rc = ds::run_attention(p, a, g, ds::Impl::Ref, st);
      if (rc != DS_OK) return rc;
    }
  }
  if (krc != 0) { std::fprintf(stderr, "[fused_csa] launch failed: %d\n", krc); return DS_ERR_CUDA; }
  if (m) {
    const double us = g_t.stop_us(st);
    ds::attn_cost(a, g, &att_bytes, &att_flops);
    kx::fill_metrics(m, us, idx_bytes + att_bytes, idx_flops + att_flops, att_flops / kx::kBf16 + idx_flops / kx::kNvfp4);
  }
  return ds::cuda_status("fused_csa run");
}
void teardown() { g_t.destroy(); }

const DsKernelPluginVTable kVTable = {DS_KERNEL_PLUGIN_MAGIC, DS_KERNEL_ABI_VERSION, DS_KERNEL_CSA_PREFILL,
                                      sizeof(DsKernelPluginVTable), "fused_csa_indexer_attn", DS_TARGET, ds_build_id, init, run, teardown};
}  // namespace

extern "C" DS_PLUGIN_EXPORT const DsKernelPluginVTable* ds_kernel_plugin_get_vtable(void) { return &kVTable; }
