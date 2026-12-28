// csa_select.cuh: the lightning indexer of a prefill step and its exact top-k, in one persistent kernel per SM.
//
//   score[t, n] = sum_h relu(q[t, h] . k[n]) * w[t, h]    32 heads x 128 dims, FP4 x FP4 on the tensor cores
//   topk[t]     = the best k visible positions, ascending. Ties go to the lower position
//
// index_tiles_kernel lays the keys out once as tensor-core tiles, so the main kernel fetches 128 keys with one bulk copy.
// index_topk_kernel scores Q queries against every key they see and ranks them without the scores leaving shared memory.
//   warps 0 - 11  score, a third of the key tiles per group of four warps; then rank, three warps per query
//   warp  12      fetches key tiles
//   warp  13      issues the products
//   warps 14, 15  load the queries of the next group while this one is ranked
// Ranking cuts the range of the scores into equal bins, finds the bin that holds the k-th score, and orders the few
// scores in it by comparing all pairs. A crowded bin is cut again.
#pragma once
#include "csa_indexer.cuh"
#include "csa_stream.cuh"
#include "kx.cuh"

namespace kx {

constexpr int kSelScores = 32768, kSelBins = 1024, kSelTile = 9216, kSelBytes = 8192 + 512 + 64, kSelThreads = 512, kTeam = 96, kSelKeys = 6;

struct SelArgs {
  IndexArgs a;     // N: keys per sequence, a multiple of 128
  uint8_t* tiles;  // [S, N / 128] tiles of kSelTile bytes: 128 swizzled rows, their scales, one bit per existing row
};

__global__ void __launch_bounds__(128) index_tiles_kernel(const __grid_constant__ SelArgs g) {
  const int r = threadIdx.x, tile = blockIdx.x, per = g.a.N / 128, s = tile / per, n = tile % per * 128 + r;
  const uint8_t* row = n < g.a.cu_k[s + 1] - g.a.cu_k[s] ? index_row(g.a, s, n) : nullptr;
  uint8_t* out = g.tiles + int64_t(tile) * kSelTile;
  const uint32_t* w = reinterpret_cast<const uint32_t*>(row);  // rows are 68 bytes, so only 4-byte aligned
  for (int i = 0; i < 4; ++i)
    *reinterpret_cast<uint4*>(out + tc::swz64(uint32_t(r * 64 + i * 16))) =
        row ? make_uint4(w[i * 4], w[i * 4 + 1], w[i * 4 + 2], w[i * 4 + 3]) : make_uint4(0, 0, 0, 0);
  *reinterpret_cast<uint32_t*>(out + 8192 + tc::sf_atom_word(r)) = row ? w[16] : 0x7f7f7f7fu;
  const uint32_t m = __ballot_sync(0xffffffffu, row != nullptr);
  if (r % 32 == 0) reinterpret_cast<uint32_t*>(out + 8704)[r / 32] = m;
}

struct SelSmem2 {
  uint8_t keys[kSelKeys][kSelTile], q[8192], qsf[1024];
  float score[kSelScores];  // [Q, N]
  int hist[4][kSelBins];
  uint32_t keep[kSelScores / 32];  // [Q, N / 32]
  uint32_t edge[kSelScores / 32];  // scores in the bin of the k-th
  uint4 w[2][4][kIH / 4];  // floats
  alignas(16) uint32_t here[3][4];  // which rows of the tile exist
  float lo[4][12], hi[4][12];
  float list[4][kTeam];
  int list_at[4][kTeam], count[4], tot[4][3], bin[4], need[4];
  uint64_t key_full[kSelKeys], key_free[kSelKeys], s_full[3], s_free[3], q_full, q_free;
  uint32_t tmem;
};
static_assert(sizeof(SelSmem2) <= kMaxDynSmem, "shared memory");

// Exclusive prefix sum over the 96 threads of a team.
DS_D int team_scan(int v, int* tot, int bar) {
  const int w = tid() / 32 % 3, lane = tid() % 32;
  int incl = v;
  KX_UNROLL for (int d = 1; d < 32; d *= 2) {
    const int o = __shfl_up_sync(0xffffffffu, incl, d);
    if (lane >= d) incl += o;
  }
  if (lane == 31) tot[w] = incl;
  bar_sync(bar, kTeam);
  const int before = (w > 0 ? tot[0] : 0) + (w > 1 ? tot[1] : 0);
  bar_sync(bar, kTeam);
  return before + incl - v;
}

// Splits the bins at the need-th score from the top: returns its bin, and in need what is still wanted inside it.
DS_D int team_cut(SelSmem2* s, int q) {
  const int r = tid() % kTeam, per = (kSelBins + kTeam - 1) / kTeam, bar = 1 + q, need = s->need[q];
  const int* hist = s->hist[q];
  int mine = 0;
  KX_UNROLL for (int i = 0; i < per; ++i) { const int b = kSelBins - 1 - (r * per + i); mine += b >= 0 ? hist[b] : 0; }
  int before = team_scan(mine, s->tot[q], bar);
  if (before < need && need <= before + mine)
    for (int i = 0; i < per; ++i) {
      const int b = kSelBins - 1 - (r * per + i);
      if (need <= before + hist[b]) { s->bin[q] = b; s->need[q] = need - before; break; }
      before += hist[b];
    }
  bar_sync(bar, kTeam);
  return s->bin[q];
}
// Keeps the best left of the count <= 96 listed scores.
DS_D void team_pairs(SelSmem2* s, int q, uint32_t* keep, int count, int left) {
  const int r = tid() % kTeam;
  if (r < count) {
    const float v = s->list[q][r];
    const int at = s->list_at[q][r];
    int rank = 0;
    for (int i = 0; i < count; ++i) {
      const float o = s->list[q][i];
      rank += o > v || (o == v && s->list_at[q][i] < at);
    }
    if (rank < left) atomic_or(&keep[at / 32], 1u << (at % 32));
  }
  bar_sync(1 + q, kTeam);
}

// One round over scores that spread well, which is nearly every query. False, with nothing decided, if they do not.
DS_D bool rank_fast(SelSmem2* s, int q, const float* x, uint32_t* keep, uint32_t* edge, int vis, int k, float lo, float hi) {
  const int bar = 1 + q, r = tid() % kTeam, w = r / 32, lane = r % 32, words = div_up(vis, 32);
  // v * inv + off lands in [2^23, 2^23 + kSelBins), where floats are the integers: the low bits are the bin. One bin of
  // slack on either side absorbs the rounding of off.
  const float inv = float(kSelBins - 3) / (hi - lo), shift = 1.0f - lo * inv, off = 8388608.0f + shift;
  if (!(lo > -INFINITY && hi > lo && inv < 1e30f && fabsf(shift) < 1048576.0f)) return false;
  int* hist = s->hist[q];
  KX_UNROLL for (int i = 0; i < 3; ++i) if (r + i * kTeam < kSelBins / 4) reinterpret_cast<uint4*>(hist)[r + i * kTeam] = make_uint4(0, 0, 0, 0);
  if (r == 0) { s->count[q] = 0; s->need[q] = k; }
  bar_sync(bar, kTeam);
  auto add = [&](float v) { atomicAdd(reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(hist) + ((f2u(v * inv + off) << 2) & (kSelBins * 4 - 1))), 1); };
  int j = r;
  for (; (j + 3 * kTeam) * 4 + 3 < vis; j += 4 * kTeam) {
    uint4 u[4];
    KX_UNROLL for (int i = 0; i < 4; ++i) u[i] = reinterpret_cast<const uint4*>(x)[j + i * kTeam];
    KX_UNROLL for (int i = 0; i < 4; ++i) { add(u2f(u[i].x)); add(u2f(u[i].y)); add(u2f(u[i].z)); add(u2f(u[i].w)); }
  }
  for (; j * 4 < vis; j += kTeam)
    for (int i = j * 4; i < j * 4 + 4 && i < vis; ++i) add(x[i]);
  bar_sync(bar, kTeam);
  const int cut = team_cut(s, q);
  const bool crowded = hist[cut] > kTeam;
  bar_sync(bar, kTeam);
  if (crowded) return false;
  const int edge_bits = int(f2u(8388608.0f)) + cut;
  for (int c = w; c < words; c += 12) {
    float v[4];
    KX_UNROLL for (int i = 0; i < 4; ++i) v[i] = x[(c + i * 3 < words ? c + i * 3 : words - 1) * 32 + lane];
    KX_UNROLL for (int i = 0; i < 4; ++i) {
      const bool in = (c + i * 3) * 32 + lane < vis;
      const int b = int(f2u(v[i] * inv + off));
      const uint32_t g = __ballot_sync(0xffffffffu, in && b > edge_bits), e = __ballot_sync(0xffffffffu, in && b == edge_bits);
      if (lane == 0 && c + i * 3 < words) { keep[c + i * 3] = g; edge[c + i * 3] = e; }
    }
  }
  bar_sync(bar, kTeam);
  for (int c = r; c < words; c += kTeam)
    for (uint32_t e = edge[c]; e != 0; e &= e - 1) {
      const int at = atomicAdd(&s->count[q], 1), i = c * 32 + lowest(e);
      s->list[q][at] = x[i];
      s->list_at[q][at] = i;
    }
  bar_sync(bar, kTeam);
  team_pairs(s, q, keep, s->count[q], s->need[q]);
  return true;
}

// Any scores: missing keys (-inf), long runs of equal scores, a few outliers that squeeze the rest into one bin.
DS_D void rank_any(SelSmem2* s, int q, const float* x, uint32_t* keep, uint32_t* edge, int vis, int k, float lo, float hi) {
  const int bar = 1 + q, r = tid() % kTeam, w = r / 32, lane = r % 32, words = div_up(vis, 32);
  int* hist = s->hist[q];
  if (r == 0) s->need[q] = k;
  for (int c = w; c < words; c += 3) if (lane == 0) keep[c] = 0;
  while (true) {
    // Missing keys score -inf: they form bin 0 of a first round of their own.
    const bool holes = !(lo > -INFINITY), flat = !(hi > lo);
    const float inv = holes ? 0.0f : float(kSelBins - 1) / (hi - lo);
    auto bin_of = [&](float v) {
      if (flat) return 0;
      if (holes) return v > -INFINITY ? 1 : 0;
      const int b = int((v - lo) * inv);
      return b < kSelBins - 1 ? b : kSelBins - 1;
    };
    const float lo0 = lo, hi0 = hi;
    for (int i = r; i < kSelBins; i += kTeam) hist[i] = 0;
    if (r == 0) s->count[q] = 0;
    bar_sync(bar, kTeam);
    for (int i = r; i < vis; i += kTeam) {
      const float v = x[i];
      if (v >= lo0 && v <= hi0) atomicAdd(&hist[bin_of(v)], 1);
    }
    bar_sync(bar, kTeam);
    const int cut = team_cut(s, q), left = s->need[q];
    float lo1 = INFINITY, hi1 = -INFINITY;
    for (int c = w; c < words; c += 3) {
      const int i = c * 32 + lane;
      const float v = i < vis ? x[i] : 0.0f;
      const bool in = i < vis && v >= lo0 && v <= hi0;
      const int b = in ? bin_of(v) : -1;
      const uint32_t g = __ballot_sync(0xffffffffu, b > cut), e = __ballot_sync(0xffffffffu, b == cut);
      if (b == cut) {
        lo1 = fminf(lo1, v); hi1 = fmaxf(hi1, v);
        const int at = atomicAdd(&s->count[q], 1);
        if (at < kTeam) { s->list[q][at] = v; s->list_at[q][at] = i; }
      }
      if (lane == 0) { keep[c] |= g; edge[c] = e; }
    }
    KX_UNROLL for (int d = 1; d < 32; d *= 2) { lo1 = fminf(lo1, __shfl_xor_sync(0xffffffffu, lo1, d)); hi1 = fmaxf(hi1, __shfl_xor_sync(0xffffffffu, hi1, d)); }
    if (lane == 0) { s->lo[q][w] = lo1; s->hi[q][w] = hi1; }
    bar_sync(bar, kTeam);
    const int count = s->count[q];
    if (count <= kTeam) { team_pairs(s, q, keep, count, left); return; }
    lo = fminf(s->lo[q][0], fminf(s->lo[q][1], s->lo[q][2]));
    hi = fmaxf(s->hi[q][0], fmaxf(s->hi[q][1], s->hi[q][2]));
    bar_sync(bar, kTeam);
    if (!(hi > lo)) {  // a long run of equal scores: the lowest positions win
      const int per = div_up(words, kTeam), c0 = r * per, c1 = c0 + per < words ? c0 + per : words;
      int n = 0;
      for (int c = c0; c < c1; ++c) n += __popc(edge[c]);
      int at = team_scan(n, s->tot[q], bar);
      for (int c = c0; c < c1; ++c) {
        uint32_t take = 0;
        for (uint32_t e = edge[c]; e != 0 && at < left; e &= e - 1, ++at) take |= e & (0u - e);
        keep[c] |= take;
      }
      bar_sync(bar, kTeam);
      return;
    }
  }
}

// Ranks query q of the group: positions 0 .. vis - 1, more than k of them. Called by the 96 threads of its team.
DS_D void rank_query(SelSmem2* s, int q, int N, int vis, int k, int32_t* out) {
  const int r = tid() % kTeam, words = div_up(vis, 32);
  const float* x = s->score + q * N;
  uint32_t *keep = s->keep + q * N / 32, *edge = s->edge + q * N / 32;
  float lo = s->lo[q][0], hi = s->hi[q][0];
  KX_UNROLL for (int i = 1; i < 12; ++i) { lo = fminf(lo, s->lo[q][i]); hi = fmaxf(hi, s->hi[q][i]); }
  bar_sync(1 + q, kTeam);  // rank_any reuses lo and hi
  if (!rank_fast(s, q, x, keep, edge, vis, k, lo, hi)) rank_any(s, q, x, keep, edge, vis, k, lo, hi);
  const int per = div_up(words, kTeam), c0 = r * per, c1 = c0 + per < words ? c0 + per : words;
  int n = 0;
  for (int c = c0; c < c1; ++c) n += __popc(keep[c]);
  int at = team_scan(n, s->tot[q], 1 + q);
  for (int c = c0; c < c1; ++c)
    for (uint32_t e = keep[c]; e != 0; e &= e - 1) out[at++] = c * 32 + lowest(e);
}

// Q queries per group, Q * N <= kSelScores.
template <int Q>
__global__ void __launch_bounds__(kSelThreads, 1) index_topk_kernel(const __grid_constant__ SelArgs g) {
  const IndexArgs& a = g.a;
  SelSmem2* s = reinterpret_cast<SelSmem2*>(smem_base());
  constexpr int kN = Q * kIH;
  const int id = tid(), warp = id / 32, lane = id % 32, groups = div_up(a.T, Q);
  if (id == 0) {
    for (int i = 0; i < kSelKeys; ++i) { bar_init(&s->key_full[i], 1); bar_init(&s->key_free[i], 1); }
    for (int i = 0; i < 3; ++i) { bar_init(&s->s_full[i], 1); bar_init(&s->s_free[i], 128); }
    bar_init(&s->q_full, 64); bar_init(&s->q_free, 1);
    bar_init_done();
  }
  if (warp == 0) tmem_alloc(&s->tmem, 512);
  __syncwarp();
  tc::fence_before();
  pdl_trigger();
  pdl_wait();
  sync_cta();
  tc::fence_after();
  const uint32_t tb = s->tmem, sfq = tb + 3 * kN;
  uint32_t c = 0, m = 0;  // key tiles and groups so far

  // Every role walks the same groups: up to Q queries of one sequence. Blocks take turns, so long histories spread evenly.
  for (int grp = cta_id(); grp < groups; grp += num_ctas())
    for (int t = grp * Q, end = t + Q < a.T ? t + Q : a.T; t < end;) {
      const int seq = upper_owner(a.cu_q, a.S, t), nq = (a.cu_q[seq + 1] < end ? a.cu_q[seq + 1] : end) - t;
      int vis[Q], most = 0;
      KX_UNROLL for (int i = 0; i < Q; ++i) { vis[i] = i < nq ? visible(a, t + i, seq) : 0; most = vis[i] > most ? vis[i] : most; }
      const int tiles = most <= a.k ? 0 : div_up(most, 128);  // nothing to rank when everything visible is kept
      if (warp < 12) {
        const int set = warp / 4, key0 = warp % 4 * 32 + lane;
        const uint32_t my = uint32_t(warp % 4 * 32) << 16;
        if (tiles > 0) {
          float lo[Q], hi[Q];
          KX_UNROLL for (int i = 0; i < Q; ++i) { lo[i] = INFINITY; hi[i] = -INFINITY; }
          bar_wait_tight(&s->q_full, m);
          for (int n = 0; n < tiles; ++n) {
            const uint32_t u = c + uint32_t(n);
            if (int(u % 3) != set) continue;
            const int key = n * 128 + key0;
            bar_wait_tight(&s->s_full[set], u / 3);
            __syncwarp();
            tc::fence_after();
            const bool here = (s->here[set][warp % 4] >> lane) & 1u;
            KX_UNROLL for (int q = 0; q < Q; ++q) {
              float v[32], x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
              tmem_ld16(my + tb + uint32_t(set * kN + q * 32), v);
              tmem_ld16(my + tb + uint32_t(set * kN + q * 32 + 16), v + 16);
              if (q == Q - 1) {  // all in registers: the next product may start
                __syncwarp();
                tc::fence_before();
                bar_arrive(&s->s_free[set]);
              }
              KX_UNROLL for (int h = 0; h < 32; h += 4) {
                const uint4 w = s->w[m & 1][q][h / 4];
                // v + |v| is 2 relu(v), exactly, and an addition runs at twice the rate of a maximum
                x[0] += (v[h] + fabsf(v[h])) * u2f(w.x); x[1] += (v[h + 1] + fabsf(v[h + 1])) * u2f(w.y);
                x[2] += (v[h + 2] + fabsf(v[h + 2])) * u2f(w.z); x[3] += (v[h + 3] + fabsf(v[h + 3])) * u2f(w.w);
              }
              const float y = here ? ((x[0] + x[1]) + (x[2] + x[3])) * 0.5f : -INFINITY;
              if (key < vis[q]) {
                s->score[q * a.N + key] = y;
                lo[q] = fminf(lo[q], y); hi[q] = fmaxf(hi[q], y);
              }
            }
          }
          KX_UNROLL for (int q = 0; q < Q; ++q) {
            KX_UNROLL for (int d = 1; d < 32; d *= 2) { lo[q] = fminf(lo[q], __shfl_xor_sync(0xffffffffu, lo[q], d)); hi[q] = fmaxf(hi[q], __shfl_xor_sync(0xffffffffu, hi[q], d)); }
            if (lane == 0) { s->lo[q][warp] = lo[q]; s->hi[q][warp] = hi[q]; }
          }
          bar_sync(5, 384);
        }
        const int q = warp / 3;
        if (q < nq) {
          const int seen = visible(a, t + q, seq);
          int32_t* out = a.topk + int64_t(t + q) * a.k;
          if (seen <= a.k) {
            for (int i = id % kTeam; i < a.k; i += kTeam) out[i] = i < seen ? i : -1;
          } else {
            rank_query(s, q, a.N, seen, a.k, out);
          }
        }
        bar_sync(5, 384);
      } else if (tiles == 0) {
      } else if (warp == 12) {
        if (elect())
          for (int n = 0; n < tiles; ++n) {
            const uint32_t u = c + uint32_t(n), b = u % kSelKeys;
            if (u >= kSelKeys) bar_wait_tight(&s->key_free[b], u / kSelKeys - 1);
            bar_expect(&s->key_full[b], kSelBytes);
            bulk_copy(s->keys[b], g.tiles + (int64_t(seq) * (a.N / 128) + n) * kSelTile, kSelBytes, &s->key_full[b]);
          }
      } else if (warp == 13) {
        if (elect()) {
          const uint32_t ka = smem_u32(s->keys), qa = smem_u32(s->q);
          bar_wait_tight(&s->q_full, m);
          tc::fence_after();
          fence_async();
          sf_to_tmem(sfq, s->qsf);
          for (int n = 0; n < tiles; ++n) {
            const uint32_t u = c + uint32_t(n), b = u % 3, key = u % kSelKeys, sfk = sfq + 4 + 4 * b;
            bar_wait_tight(&s->key_full[key], u / kSelKeys);
            if (u >= 3) bar_wait_tight(&s->s_free[b], u / 3 - 1);
            tc::fence_after();
            *reinterpret_cast<uint4*>(s->here[b]) = *reinterpret_cast<const uint4*>(s->keys[key] + 8704);
            sf_to_tmem(sfk, s->keys[key] + 8192);
            KX_UNROLL for (int i = 0; i < 2; ++i)
              mma_mxf4(tb + b * kN, tc::smem_desc(ka + key * kSelTile + uint32_t(i * 32), 0, 512, tc::kSw64),
                       tc::smem_desc(qa + uint32_t(i * 32), 0, 512, tc::kSw64), tc::idesc_scaled(tc::kMxf4E2M1, 128, kN, i * 2), sfk, sfq, i != 0);
            if (n == tiles - 1) commit(&s->q_free);
            commit(&s->key_free[key]);
            commit(&s->s_full[b]);
          }
        }
      } else {
        const int r0 = id - 448;
        if (m > 0) bar_wait_tight(&s->q_free, m - 1);
        for (int r = r0; r < 128; r += 64) {
          const uint32_t* w = r < nq * kIH ? reinterpret_cast<const uint32_t*>(a.q + (int64_t(t) * kIH + r) * kIdxRow) : nullptr;
          for (int i = 0; i < 4; ++i)
            *reinterpret_cast<uint4*>(s->q + tc::swz64(uint32_t(r * 64 + i * 16))) =
                w ? make_uint4(w[i * 4], w[i * 4 + 1], w[i * 4 + 2], w[i * 4 + 3]) : make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint32_t*>(s->qsf + tc::sf_atom_word(r)) = w ? w[16] : 0x7f7f7f7fu;
          reinterpret_cast<uint32_t*>(s->w[m & 1])[r] = w ? f2u(a.w[int64_t(t) * kIH + r]) : 0u;
        }
        fence_async();
        bar_arrive(&s->q_full);
      }
      if (tiles > 0) { c += uint32_t(tiles); ++m; }
      t += nq;
    }
  sync_cta();
  if (warp == 0) { tc::fence_after(); tmem_dealloc(tb, 512); }
}

// Whether the fused kernel fits this step: many queries, few enough keys, and room for the key tiles.
inline bool select_supports(const IndexArgs& a, int sms, size_t scratch) {
  const int64_t tiles = int64_t(a.S) * (a.N / 128);
  return a.N <= kSelScores && a.T >= sms && tiles <= a.T && size_t(tiles) * kSelTile + 1024 <= scratch;
}
inline int launch_select(const IndexArgs& a, void* scratch, int sms, cudaStream_t st) {
  SelArgs g{a, reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(scratch) + 1023) & ~uintptr_t(1023))};
  DS_LAUNCH(dim3(unsigned(a.S * (a.N / 128))), dim3(128), st, (g), index_tiles_kernel);
  int rc = 0;
  const int Q = a.N <= kSelScores / 4 ? 4 : (a.N <= kSelScores / 2 ? 2 : 1), groups = div_up(a.T, Q), ctas = groups < sms ? groups : sms;
  if (Q == 4) KX_LAUNCH(rc, st, ctas, kSelThreads, 1, sizeof(SelSmem2), true, (g), index_topk_kernel<4>);
  else if (Q == 2) KX_LAUNCH(rc, st, ctas, kSelThreads, 1, sizeof(SelSmem2), true, (g), index_topk_kernel<2>);
  else KX_LAUNCH(rc, st, ctas, kSelThreads, 1, sizeof(SelSmem2), true, (g), index_topk_kernel<1>);
  return rc;
}
}  // namespace kx
