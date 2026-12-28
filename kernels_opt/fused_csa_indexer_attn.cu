// fused_csa_indexer_attn.cu: prefill attention of a DS1214 layer: lightning indexer + exact top-512, then sparse attention
// over the 128-token window and the 512 selected FP4 rows. Drop-in for the csa_prefill plugin (same tensors, same math;
// arguments, slot rules and ring upkeep come from ../kernels/src/csa_attn.cuh and csa_indexer.cuh).
//
// csa/csa_select.cuh  indexer and exact top-512 in one kernel. Used when the batch fills the GPU and the keys fit; long
//                     contexts and small batches take the two-kernel path of csa_indexer.cuh.
// csa/csa_stream.cuh  attention on rows decoded once per step. Used when the decoded rows fit in the scratch.
// flash_mla_kernel    (below) attention that decodes per query and rescales. It runs steps too small to be worth the
//                     decode pass, and the queries stream_attn_kernel marks because a score is far above its reference.
//
// flash_mla_kernel. One persistent block per SM walks a contiguous range of queries, two groups of 128 threads:
//   warps 4-7  loader, thread = KV row: decodes a tile while the next tile's FP4 rows are on their way into registers,
//              and issues S = q kv^T for each half as soon as it is decoded
//   warps 0-3  softmax, thread = tensor-memory lane: P = 2^S, issues O += P kv
// Eight warps and not nine: the ninth would cut the registers per thread from 252 to 168.
// A tile is 128 rows x 512 dims in two halves of 256 dims. The value product frees them one by one, so the next tile is
// decoded under the tail of this one. Decoding is two BF16x2 multiplies per pair of values: an E2M1 or E4M3 code moved
// into the exponent field of a BF16 is the value times 2^-126 or 2^-120, subnormals included, so one scaled multiply
// gives the exact BF16 without a lookup or a branch.
#include "csa_attn.cuh"
#include "csa_indexer.cuh"
#include "csa/csa_select.cuh"
#include "csa/csa_stream.cuh"
#include "kx.cuh"
#include "kx_io.h"

namespace kx {

// ================================================================================================= attention
constexpr int kMlaThreads = 256, kMaxTiles = 8;
constexpr int kHalf = 4 * 128 * 128, kQt = 8 * 64 * 128, kPt = 2 * 64 * 128;
struct MlaSmem {  // after 2 * kHalf + kQt + kPt bytes of tiles
  float part[4][64], ref[64], decay[64];
  const uint8_t* row[kMaxTiles][128];  // the loader's rows of this query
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

// Threads N / 2 lanes apart take the maxima of the 2 N values they both hold: the upper one keeps the upper half.
template <int N> DS_D void max_half(float* v, int lane) {
  const bool up = (lane & (N / 2)) != 0;
  KX_UNROLL for (int i = 0; i < N; ++i) v[i] = fmaxf(up ? v[i + N] : v[i], __shfl_xor_sync(0xffffffffu, up ? v[i] : v[i + N], N / 2));
}

struct Fp4Row { uint4 v[18]; };  // one 288-byte row

__global__ void __launch_bounds__(kMlaThreads, 1) flash_mla_kernel(const __grid_constant__ AttnArgs a, const int32_t* only) {  // only: queries to run, null = all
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
    uint32_t n = ~0u;
    for (int t = t0; t < t1; ++t) {
      if (only && !only[t]) continue;
      ++n;
      const int seq = upper_owner(a.cu_q, a.S, t);
      uint32_t live = 0;
      for (int k = 0; k < tiles; ++k) {
        bool f = false;
        const uint8_t* p = k * 128 + r < K ? attn_row(a, t, seq, k * 128 + r, &f) : nullptr;
        s->row[k][r] = p;
        const uint32_t m = __ballot_sync(0xffffffffu, p != nullptr);
        if (lane == 0) s->valid[n & 1][k][warp - 4] = m;
      }
      bar_sync(3, 128);
      for (int k = 0; k < tiles; ++k)
        if ((s->valid[n & 1][k][0] | s->valid[n & 1][k][1] | s->valid[n & 1][k][2] | s->valid[n & 1][k][3]) != 0) live |= 1u << k;
      __syncwarp();
      if (lane == 0) bar_arrive(&s->meta);
      if (n > 0) bar_wait_tight(&s->q_free, n - 1);
      for (int g = 0; g < 32; g += 4) {
        uint4 q[4];
        KX_UNROLL for (int i = 0; i < 4; ++i) q[i] = reinterpret_cast<const uint4*>(a.q + int64_t(t) * 64 * 512)[r + (g + i) * 128];
        KX_UNROLL for (int i = 0; i < 4; ++i) {
          const int e = r + (g + i) * 128, h = e / 64, c8 = e % 64;
          *reinterpret_cast<uint4*>(qt + tc::swz128(uint32_t((c8 / 8) * 8192 + h * 128 + (c8 % 8) * 16))) = q[i];
        }
      }
      if (live == 0 && r == 0) bar_arrive(&s->q_free);  // no score product will read this q

      auto put = [&](int c8, uint4 w) {  // 8 dims of this thread's row
        *reinterpret_cast<uint4*>(kv + tc::swz128(uint32_t((c8 / 8) * 16384 + r * 128 + (c8 % 8) * 16))) = w;
      };
      // Half h is decoded: S = kv . q for its four chunks of 64 dims.
      auto score = [&](int h, bool last) {
        fence_async();
        bar_sync(3, 128);
        if (warp != 4 || !elect()) return;
        for (int j = h * 4; j < h * 4 + 4; ++j)
          for (int i = 0; i < 4; ++i)
            mma_bf16(sc, tc::smem_desc(ka + uint32_t(j * 16384 + i * 32), 0, 1024, tc::kSw128),
                     tc::smem_desc(qa + uint32_t(j * 8192 + i * 32), 0, 1024, tc::kSw128), tc::idesc_bf16(128, 64, false), (j | i) != 0);
        if (h == 0) return;
        commit(&s->s_full);
        if (last) commit(&s->q_free);
      };
      auto fetch4 = [&](int k, Fp4Row* x) {
        const uint8_t* p = s->row[k][r];
        KX_UNROLL for (int i = 0; i < 18; ++i) x->v[i] = p ? reinterpret_cast<const uint4*>(p)[i] : make_uint4(0, 0, 0, 0);
      };
      auto next_live = [&](int k) { ++k; while (k < tiles && !((live >> k) & 1u)) ++k; return k; };
      const int wt = a.window / 128;  // tiles below wt hold window rows (FP8), the others FP4 rows
      int k = next_live(-1);
      Fp4Row nxt;
      bool have = false;
      while (k < tiles) {
        const int k1 = next_live(k);
        if (k < wt) {
          const uint8_t* p = s->row[k][r];
          const uint4 z = make_uint4(0, 0, 0, 0), f = p ? *reinterpret_cast<const uint4*>(p + 512) : z;
          const uint32_t fw[4] = {f.x, f.y, f.z, f.w};
          KX_UNROLL for (int h = 0; h < 2; ++h) {
            uint4 u[16];
            KX_UNROLL for (int i = 0; i < 16; ++i) u[i] = p ? reinterpret_cast<const uint4*>(p)[h * 16 + i] : z;
            if (c > 0) bar_wait_tight(&s->kv_empty[h], c - 1);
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
          KX_UNROLL for (int h = 0; h < 2; ++h) {
            if (h == 1 && k1 < tiles) { fetch4(k1, &nxt); have = true; }  // half of x is done with by now
            if (c > 0) bar_wait_tight(&s->kv_empty[h], c - 1);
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
    // ---- softmax. P = 2^(S - ref), with the same ref, margin and rounding as stream_attn_kernel: a token gets the same
    // result from either kernel. Here tensor memory is rescaled when a score beats ref by more than kOverBits. ref is the
    // same for all lanes and lives in shared memory, which leaves registers for one denominator and one score per head.
    const float scale = a.scale * kLog2E;
    const uint32_t my = uint32_t(warp * 32) << 16;
    uint32_t c = 0, seen = 0;  // tiles so far; value products waited for
    uint32_t n = ~0u;
    for (int t = t0; t < t1; ++t) {
      if (only && !only[t]) continue;
      ++n;
      bar_wait_tight(&s->meta, n);
      uint32_t live = 0, mine = 0;
      for (int k = 0; k < tiles; ++k) {
        const uint32_t* v = s->valid[n & 1][k];
        live |= uint32_t((v[0] | v[1] | v[2] | v[3]) != 0) << k;
        mine |= ((v[warp] >> lane) & 1u) << k;
      }
      float den[64];
      KX_UNROLL for (int h = 0; h < 64; ++h) den[h] = 0.0f;
      bool started = false;
      for (int k = 0; k < tiles; ++k) {
        if (!((live >> k) & 1u)) continue;
        const bool here = (mine >> k) & 1u;
        bar_wait_tight(&s->s_full, c);
        __syncwarp();
        tc::fence_after();
        float x[64];
        KX_UNROLL for (int i = 0; i < 64; i += 16) tmem_ld16(my + sc + uint32_t(i), x + i);
        bool over = false;
        if (!started) {
          const uint32_t* v = s->valid[n & 1][k];
          int first = 0;
          while (v[first] == 0) ++first;
          if (warp == first && lane == lowest(v[first])) KX_UNROLL for (int h = 0; h < 64; ++h) s->ref[h] = x[h] * scale + kRefBits;
          bar_sync(1, 128);
        }
        KX_UNROLL for (int h = 0; h < 64; ++h) over |= here && x[h] * scale - s->ref[h] > kOverBits;
        while (seen < c) bar_wait_tight(&s->o_full, seen++);
        const uint32_t any = __ballot_sync(0xffffffffu, over);
        if (lane == 0) s->part[warp][0] = u2f(any);
        bar_sync(1, 128);
        const bool rescale = (f2u(s->part[0][0]) | f2u(s->part[1][0]) | f2u(s->part[2][0]) | f2u(s->part[3][0])) != 0;
        bar_sync(1, 128);
        if (rescale) {
          // Maxima over the lanes by halves, in place, so this needs no registers of its own. x is read again below.
          KX_UNROLL for (int h = 0; h < 64; ++h) x[h] = here ? x[h] * scale : -1e30f;
          max_half<32>(x, lane); max_half<16>(x, lane); max_half<8>(x, lane); max_half<4>(x, lane); max_half<2>(x, lane);
          s->part[warp][lane * 2] = x[0];
          s->part[warp][lane * 2 + 1] = x[1];
          bar_sync(1, 128);
          if (id < 64) {
            const float old = s->ref[id];
            const float m = fmaxf(old, fmaxf(fmaxf(s->part[0][id], s->part[1][id]), fmaxf(s->part[2][id], s->part[3][id])));
            s->decay[id] = started ? exp2_ftz(old - m) : 0.0f;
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
          KX_UNROLL for (int i = 0; i < 64; i += 16) tmem_ld16(my + sc + uint32_t(i), x + i);
          bar_sync(1, 128);
        }
        uint8_t* pr = pt + (id / 64) * 8192 + (id % 64) * 2;
        KX_UNROLL for (int h = 0; h < 64; ++h) {
          const float p = here ? exp2_ftz(x[h] * scale - s->ref[h]) : 0.0f;
          den[h] += p;
          // Row h of a 128-byte-swizzled tile whose groups of 8 rows are 1024 bytes: the same XOR for every group.
          *reinterpret_cast<uint16_t*>(pt + ((uint32_t(pr - pt) + uint32_t(h * 128)) ^ uint32_t((h & 7) << 4))) = bf16_enc(p);
        }
        __syncwarp();
        tc::fence_before();
        fence_async();
        bar_sync(1, 128);
        if (warp == 0 && elect()) {  // O += kv^T . P, 128 dims at a time; each half of the tile is free after its two products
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
        s->decay[id] = started ? 1.0f / (((s->part[0][id] + s->part[1][id]) + s->part[2][id]) + s->part[3][id] + exp2_ftz(a.sink[id] * kLog2E - s->ref[id])) : 0.0f;
      bar_sync(1, 128);
      while (seen < c) bar_wait_tight(&s->o_full, seen++);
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
// Decoded rows when they fit in the scratch and are read often enough to pay off, else the kernel that decodes per query.
inline int launch_attention(const AttnArgs& a, const RingArgs& r, void* scratch, size_t bytes, int sms, cudaStream_t st) {
  int rc = 0;
  const int ctas = a.T < sms ? a.T : sms;
  const int32_t* only = nullptr;
  const int64_t chunk = a.chunk ? r.Tk : 0, ring = a.ring ? int64_t(a.S) * a.R : 0, lat = a.topk ? int64_t(a.S) * a.max_blocks * a.block : 0;
  const int64_t rows = 1 + chunk + ring + lat;
  if (stream_supports(a) && rows <= int64_t(a.T) * (a.window + a.topk) && size_t(rows) * 1024 + size_t(a.T) * 4 + 1024 <= bytes) {
    StreamArgs g{};
    g.a = a;
    g.dec = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(scratch) + 1023) & ~uintptr_t(1023));
    g.redo = reinterpret_cast<int32_t*>(g.dec + rows * 1024);
    g.ring0 = int(1 + chunk); g.lat0 = int(1 + chunk + ring); g.rows = int(rows);
    DS_LAUNCH(dim3(unsigned(div_up(int(rows), 64))), dim3(512), st, (g), stream_decode_kernel);
    KX_LAUNCH(rc, st, ctas, kStThreads, 1, kStSmemBytes, true, (g), stream_attn_kernel);
    if (rc != 0) return rc;
    only = g.redo;
  }
  KX_LAUNCH(rc, st, ctas, kMlaThreads, 1, kMlaSmemBytes, true, (a, only), flash_mla_kernel);
  return rc;
}
inline bool flash_mla_supports(const AttnArgs& a) {
  return a.H == 64 && a.D == 512 && a.window % 128 == 0 && a.window + a.topk <= 128 * kMaxTiles;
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
    // One pass over keys and queries when the scores of a group fit in shared memory. Long contexts and small batches cut
    // the keys over blocks instead, with the scores in scratch: the two-kernel path of csa_indexer.cuh.
    ds::IndexArgs x{};
    x.T = a.T; x.S = a.S; x.k = int(DS_IO_INDEX_TOPK); x.N = int(p->max_kv_len + 127) / 128 * 128; x.block = int(p->kv_block_size);
    if (kx::select_supports(x, g_sms, bytes)) {
      std::vector<DsWeightHandle> pack;
      for (int i = 0; i < nw; ++i)
        if (w[i].kind != DS_IO_INDEX_Q && w[i].kind != DS_IO_INDEX_W) pack.push_back(w[i]);
      rc = ds::run_indexer(p, l, pack.data(), int32_t(pack.size()), ds::Impl::Tcgen05, &sc, st, &idx_bytes, &idx_flops);  // new rows only
      if (rc != DS_OK) return rc;
      x.q = ds::find_ptr<uint8_t>(w, nw, DS_IO_INDEX_Q);
      x.w = ds::find_ptr<float>(w, nw, DS_IO_INDEX_W);
      if (!x.q || !x.w) return DS_ERR_MISSING_WEIGHT;
      x.pool = ds::as_ptr<uint8_t>(p->indexer_pool_base_ptr);
      x.table = ds::as_ptr<int32_t>(p->block_table_ptr);
      x.pos = ds::as_ptr<int32_t>(p->positions_ptr);
      x.cu_q = ds::as_ptr<int32_t>(p->cu_seqlens_q_ptr);
      x.cu_k = ds::as_ptr<int32_t>(p->cu_seqlens_k_ptr);
      x.topk = ds::as_ptr<int32_t>(p->indexer_topk_ptr);
      if (!x.pool || !x.table || !x.cu_k || !x.topk || x.block <= 0) return DS_ERR_BAD_PLAN;
      x.max_blocks = int((p->max_kv_len + p->kv_block_size - 1) / p->kv_block_size);
      x.ratio = l->layer_idx < 20 ? 2 : 1;
      krc = kx::launch_select(x, scratch, g_sms, st);
      const uint64_t T = uint64_t(x.T), n = uint64_t(x.N);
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
      krc = kx::launch_attention(a, g, scratch, bytes, g_sms, st);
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
