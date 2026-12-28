// csa_stream.cuh: the sparse attention of one step as a pipeline of specialised warps, one persistent block per SM.
//
// Two facts of the hardware shape it. Shared memory gives the tensor cores 128 bytes per clock, so a 64-head product is
// bound by reading its operands, not by arithmetic. And decoding a KV row costs more than multiplying with it, while a
// prefill step reads every row about 512 times. So stream_decode_kernel expands each row to BF16 once, and the pipeline
// only moves bytes: cp.async from L2 into swizzled tiles, no registers in between.
//
// A tile is 64 rows x 512 dims in four groups of 128 dims; two tiles are in flight. Warps:
//   8 - 11         loader: KV rows and q, one group at a time, as soon as the products free it
//   16             issues S = kv q^T
//   0 - 3 | 4 - 7  softmax of the even | odd tiles: P = exp(S - ref)
//   17             issues O += kv^T P
//   12 - 15        normalise and store the finished query, then look up the rows of the query after next
// Tensor memory: 64 columns of S per tile, and six 64-column slots of O, so a query starts while the last one drains.
//
// ref is one score of the query plus a margin. If a score beats it by more than kOverBits the query is marked in redo
// and the caller runs it again with a kernel that rescales.
#pragma once
#include "csa_attn.cuh"
#include "kx.cuh"

namespace kx {

struct StreamArgs {
  AttnArgs a;
  uint8_t* dec;    // decoded rows, 2 * D bytes each. Row 0 is zero and stands for every empty slot
  int32_t* redo;   // [T]
  int ring0, lat0, rows;  // first ring row, first compressed row, all rows
};

#ifdef DS_CPU_EMU
inline void cp16(uint32_t dst, const void* src) { std::memcpy(smem_base() + dst, src, 16); }
inline void cp_arrive(uint64_t* b) { bar_arrive(b); }
inline int lowest(uint32_t v) { return __builtin_ctz(v); }
inline bool elect() { return emu::lane() == 0; }
inline void bar_wait_tight(uint64_t* b, uint32_t n) { bar_wait(b, n); }
inline float exp2_ftz(float x) { return x < -126.0f ? 0.0f : std::exp2(x); }
// An MMA of 64 rows spreads them over all four sub-partitions: rows 16 w .. 16 w + 15 sit in lanes 32 w .. 32 w + 15.
inline void mma_bf16_m64(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t acc) {
  Cta* t = &me();
  const uint8_t* sm = t->base();
  queue(t->umma, [=] {
    const int N = int((id >> 17) & 63) * 8;
    for (int m = 0; m < 64; ++m)
      for (int n = 0; n < N; ++n) {
        float x = 0;
        for (int k = 0; k < 16; ++k) x += operand(sm, a, false, m, k, kF16, 1) * operand(sm, b, false, n, k, kF16, 1);
        uint32_t& c = cell(*t, uint32_t(m / 16 * 32 + m % 16), d + uint32_t(n));
        c = f2u(acc ? u2f(c) + x : x);
      }
  });
}
inline void tmem_ld_2x8(uint32_t addr, float* v) {
  const uint32_t l = uint32_t(emu::lane());
  for (uint32_t i = 0; i < 16; ++i) v[i] = u2f(cell(me(), (addr >> 16) + l / 4 + (i & 2) * 4, (addr & 0xffff) + i / 4 * 8 + l % 4 * 2 + (i & 1)));
}
#else
// 16 bytes from global to shared memory without passing through a register.
DS_D void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
// True in one thread of the warp. ptxas knows that, and that is the point: under "if (lane == 0)" it wraps every tensor-core
// instruction in a loop over the threads that might disagree on its operands.
DS_D bool elect() {
  uint32_t one = 0, lane = 0;
  asm volatile("{\n\t.reg .b32 r;\n\t.reg .pred p;\n\telect.sync r|p, %2;\n\t@p mov.s32 %1, 1;\n\tmov.s32 %0, r;\n\t}"
               : "+r"(lane), "+r"(one) : "r"(0xffffffffu));
  return one != 0;
}
// An MMA of 64 rows spreads them over all four sub-partitions: rows 16 w .. 16 w + 15 sit in lanes 32 w .. 32 w + 15.
DS_D void mma_bf16_m64(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t acc) { mma_bf16(d, a, b, id, acc); }
// 16 lanes x 32 columns over a warp. Thread l gets rows l / 4 and l / 4 + 8, columns 8 k + 2 (l % 4) + {0, 1}: v[4 k + 2 row + j].
DS_D void tmem_ld_2x8(uint32_t addr, float* v) {
  uint32_t u[16];
  asm volatile(
      "tcgen05.ld.sync.aligned.16x256b.x4.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n\t"
      "tcgen05.wait::ld.sync.aligned;"
      : "=r"(u[0]), "=r"(u[1]), "=r"(u[2]), "=r"(u[3]), "=r"(u[4]), "=r"(u[5]), "=r"(u[6]), "=r"(u[7]), "=r"(u[8]),
        "=r"(u[9]), "=r"(u[10]), "=r"(u[11]), "=r"(u[12]), "=r"(u[13]), "=r"(u[14]), "=r"(u[15])
      : "r"(addr) : "memory");
  KX_UNROLL for (int i = 0; i < 16; ++i) v[i] = u2f(u[i]);
}
DS_D int lowest(uint32_t v) { return __ffs(int(v)) - 1; }  // lowest set bit, v != 0
// bar_wait as one short loop the compiler cannot unroll. Unrolled polls of a dozen waiting warps fill the instruction cache
// and stall the warps that work. Traps after 2^30 polls instead of hanging.
DS_D void bar_wait_tight(uint64_t* b, uint32_t n) {
  asm volatile("{\n\t.reg .pred p, q;\n\t.reg .b32 i;\n\tmov.b32 i, 0;\n"
               "WAIT:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@p bra DONE;\n\tadd.u32 i, i, 1;\n\t"
               "setp.gt.u32 q, i, 1073741824;\n\t@q trap;\n\tbra WAIT;\nDONE:\n\t}"
               ::"r"(smem_u32(b)), "r"(n & 1u) : "memory");
}
DS_D float exp2_ftz(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
// Arrives once all cp16 this thread issued so far have landed.
DS_D void cp_arrive(uint64_t* b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(b)) : "memory");
}
#endif

// ---- every KV row the step can see, once, to BF16
__global__ void __launch_bounds__(512) stream_decode_kernel(const __grid_constant__ StreamArgs g) {
  const AttnArgs& a = g.a;
  const int id = threadIdx.x, block = blockIdx.x, c8 = id % 64, D = a.D;
  for (int r = block * 64 + id / 64; r < g.rows && r < (block + 1) * 64; r += 8) {
    const uint8_t* row = nullptr;
    const bool fp4 = r >= g.lat0;
    if (fp4) {
      const int i = r - g.lat0, b = a.table[i / a.block];
      if (b > 0) row = a.kv_pool + (int64_t(b) * a.block + i % a.block) * (D / 2 + D / 16);
      else continue;
    } else if (r >= g.ring0) {
      row = a.ring + int64_t(r - g.ring0) * (D + D / 32);
    } else if (r > 0) {
      row = a.chunk + int64_t(r - 1) * (D + D / 32);
    }
    uint16_t v[8];
    if (!row) {
      for (int i = 0; i < 8; ++i) v[i] = 0;
    } else if (fp4) {
      const uint32_t w = reinterpret_cast<const uint32_t*>(row)[c8];
      const float s = e4m3_dec(row[D / 2 + c8 / 2]);
      KX_UNROLL for (int i = 0; i < 8; ++i) v[i] = bf16_enc(e2m1_dec((w >> (4 * i)) & 15u) * s);
    } else {
      const uint32_t* w = reinterpret_cast<const uint32_t*>(row) + c8 * 2;
      const float s = ue8m0_dec(row[D + c8 / 4]);
      KX_UNROLL for (int i = 0; i < 8; ++i) v[i] = bf16_enc(e4m3_dec((w[i / 4] >> (8 * (i % 4))) & 255u) * s);
    }
    *reinterpret_cast<uint4*>(g.dec + int64_t(r) * 1024 + c8 * 16) =
        make_uint4(v[0] | (uint32_t(v[1]) << 16), v[2] | (uint32_t(v[3]) << 16), v[4] | (uint32_t(v[5]) << 16), v[6] | (uint32_t(v[7]) << 16));
  }
  for (int t = block * 512 + id; t < a.T; t += int(gridDim.x) * 512) g.redo[t] = 0;
}

// Slot k of query t as a decoded row, 0 when empty. The same rules as attn_row.
DS_D int stream_row(const StreamArgs& g, int t, int s, int k) {
  const AttnArgs& a = g.a;
  if (k < a.window) {
    const int p = a.pos[t] - a.window + 1 + k;
    if (p < 0) return 0;
    if (a.chunk) {
      const int o = p - a.chunk_pos[s];
      if (o >= 0 && o < a.cu_chunk[s + 1] - a.cu_chunk[s]) return 1 + a.cu_chunk[s] + o;
    }
    if (a.ring) {
      const int slot = s * a.R + p % a.R;
      if (a.ring_pos[slot] == p) return g.ring0 + slot;
    }
    return 0;
  }
  if (!a.topk_idx) return 0;
  const int c = a.topk_idx[int64_t(a.qidx ? a.qidx[t] : t) * a.topk + (k - a.window)];
  if (c < 0 || c / a.block >= a.max_blocks) return 0;
  const int b = s * a.max_blocks + c / a.block;
  return a.table[b] <= 0 ? 0 : g.lat0 + b * a.block + c % a.block;
}

constexpr int kStThreads = 18 * 32, kStRows = 1024, kStTiles = kStRows / 64, kStSlots = 6;
constexpr int kStKv = 65536, kStQ = 2 * kStKv, kStP = kStQ + 65536, kStEnd = kStP + 2 * 8192;
constexpr float kLog2E = 1.4426950408889634f, kRefBits = 10 * kLog2E, kOverBits = 70 * kLog2E;
struct StreamSmem {  // after kStEnd bytes of tiles; the leading [2] is the parity of the query
  int row[2][kStRows];
  uint32_t valid[2][kStRows / 32];
  uint32_t live[2];  // tiles with at least one row
  int first[2];      // first existing row of the first such tile
  float ref[2][64];  // in bits, like every exponent here
  float den[2][8][64], inv[64];
  uint64_t tab_full[2], tab_free[2], kv_full[2][4], kv_free[2][4], q_full[4], q_free[4], s_full[2], p_full[2], ref_full[2], den_full[2];
  uint64_t o_full[kStSlots], o_free[kStSlots];
  uint32_t tmem;
};
constexpr size_t kStSmemBytes = size_t(kStEnd) + sizeof(StreamSmem);
static_assert(kStSmemBytes <= kMaxDynSmem, "shared memory");

// Threads 2 N lanes apart add up N of the 2 N sums they both hold: the upper one keeps the upper half.
template <int N> DS_D void trade_half(float* v, int lane) {
  const bool up = (lane & (2 * N)) != 0;
  KX_UNROLL for (int i = 0; i < N; ++i) v[i] = (up ? v[i + N] : v[i]) + __shfl_xor_sync(0xffffffffu, up ? v[i] : v[i + N], 2 * N);
}

__global__ void __launch_bounds__(kStThreads, 1) stream_attn_kernel(const __grid_constant__ StreamArgs g) {
  const AttnArgs& a = g.a;
  uint8_t* sm = smem_base();
  StreamSmem* s = reinterpret_cast<StreamSmem*>(sm + kStEnd);
  const int id = tid(), warp = id / 32, lane = id % 32, tiles = div_up(a.window + a.topk, 64);
  if (id == 0) {
    for (int i = 0; i < 2; ++i) {
      bar_init(&s->tab_full[i], 128); bar_init(&s->tab_free[i], 386);
      bar_init(&s->s_full[i], 1); bar_init(&s->p_full[i], 128); bar_init(&s->ref_full[i], 4); bar_init(&s->den_full[i], 256);
      for (int j = 0; j < 4; ++j) { bar_init(&s->kv_full[i][j], 128); bar_init(&s->kv_free[i][j], 1); }
    }
    for (int j = 0; j < 4; ++j) { bar_init(&s->q_full[j], 128); bar_init(&s->q_free[j], 1); }
    for (int j = 0; j < kStSlots; ++j) { bar_init(&s->o_full[j], 1); bar_init(&s->o_free[j], 128); }
    bar_init_done();
  }
  if (warp == 0) tmem_alloc(&s->tmem, 512);
  __syncwarp();
  tc::fence_before();
  pdl_trigger();
  pdl_wait();
  sync_cta();
  tc::fence_after();
  const uint32_t base = smem_u32(sm), sc = s->tmem, oc = sc + 128;
  const int t0 = cta_id(), step = num_ctas();  // every block sees short and long histories alike
  // n: queries, m: queries with rows, c: tiles. Every role counts them the same way.
  uint32_t n = 0, m = 0, c = 0;

  if (warp >= 12 && warp < 16) {
    // ---- look up rows, drain results
    const int r = id - 384;
    const uint32_t my = uint32_t((warp - 12) * 32) << 16;
    auto lookup = [&](int t, uint32_t i) {
      if (t >= a.T) return;
      const uint32_t b = i & 1;
      if (i >= 2) bar_wait_tight(&s->tab_free[b], i / 2 - 1);
      const int seq = upper_owner(a.cu_q, a.S, t);
      for (int k = r; k < tiles * 64; k += 128) {
        const int x = k < a.window + a.topk ? stream_row(g, t, seq, k) : 0;
        s->row[b][k] = x;
        const uint32_t v = __ballot_sync(0xffffffffu, x != 0);
        if (lane == 0) s->valid[b][k / 32] = v;
      }
      bar_sync(1, 128);
      if (r == 0) {
        uint32_t live = 0;
        int first = -1;
        for (int k = 0; k < tiles; ++k) {
          const uint32_t lo = s->valid[b][2 * k], hi = s->valid[b][2 * k + 1];
          if ((lo | hi) == 0) continue;
          live |= 1u << k;
          if (first < 0) first = lo ? lowest(lo) : 32 + lowest(hi);
        }
        s->live[b] = live;
        s->first[b] = first;
      }
      __syncwarp();
      bar_arrive(&s->tab_full[b]);
    };
    lookup(t0, 0);
    lookup(t0 + step, 1);
    for (int t = t0; t < a.T; t += step, ++n) {
      bar_wait_tight(&s->tab_full[n & 1], n / 2);
      const bool any = s->live[n & 1] != 0;
      uint16_t* out = a.out + int64_t(t) * 64 * 512 + r;
      if (any) {
        const uint32_t p = m & 1;
        bar_wait_tight(&s->den_full[p], m / 2);
        if (r < 64) {
          float d = exp2_ftz(a.sink[r] * kLog2E - s->ref[p][r]);
          KX_UNROLL for (int i = 0; i < 8; ++i) d += s->den[p][i][r];
          s->inv[r] = 1.0f / d;
        }
        bar_sync(1, 128);
        for (uint32_t u = 4 * m; u < 4 * m + 4; ++u, out += 128) {
          const uint32_t slot = u % kStSlots;
          bar_wait_tight(&s->o_full[slot], u / kStSlots);
          __syncwarp();
          tc::fence_after();
          for (int i = 0; i < 64; i += 16) {
            float o[16];
            tmem_ld16(my + oc + slot * 64 + uint32_t(i), o);
            KX_UNROLL for (int j = 0; j < 16; ++j) out[(i + j) * 512] = bf16_enc(o[j] * s->inv[i + j]);
          }
          __syncwarp();
          tc::fence_before();
          bar_arrive(&s->o_free[slot]);
        }
        ++m;
      } else {
        for (int e = 0; e < 256; ++e) out[(e % 64) * 512 + (e / 64) * 128] = 0;
      }
      bar_sync(1, 128);
      lookup(t + 2 * step, n + 2);
    }
  } else if (warp >= 8 && warp < 12) {
    // ---- loader. One warp instruction copies 256 bytes of two rows. A thread's rows are 8 apart, so they share a swizzle.
    const int w = warp - 8, r0 = 2 * w + lane / 16;
    const uint32_t d0 = base + uint32_t((lane % 16 / 8) * 8192 + r0 * 128 + (((lane % 8) ^ r0) << 4)), s0 = uint32_t(lane % 16) * 16;
    for (int t = t0; t < a.T; t += step, ++n) {
      const uint32_t b = n & 1;
      bar_wait_tight(&s->tab_full[b], n / 2);
      uint32_t left = s->live[b];
      const uint8_t* q = reinterpret_cast<const uint8_t*>(a.q) + (int64_t(t) * 64 + r0) * 1024 + s0;
      bool first = true;
      for (; left != 0; left &= left - 1, ++c, first = false) {
        const int* row = s->row[b] + lowest(left) * 64 + r0;
        const uint8_t* src[8];
        KX_UNROLL for (int e = 0; e < 8; ++e) src[e] = g.dec + int64_t(row[e * 8]) * 1024 + s0;
        for (uint32_t j = 0; j < 4; ++j) {
          if (first) {
            if (m > 0) bar_wait_tight(&s->q_free[j], m - 1);
            KX_UNROLL for (int e = 0; e < 8; ++e) cp16(d0 + kStQ + j * 16384 + uint32_t(e) * 1024, q + e * 8192 + j * 256);
            cp_arrive(&s->q_full[j]);
          }
          if (c >= 2) bar_wait_tight(&s->kv_free[c & 1][j], c / 2 - 1);
          KX_UNROLL for (int e = 0; e < 8; ++e) cp16(d0 + (c & 1) * kStKv + j * 16384 + uint32_t(e) * 1024, src[e] + j * 256);
          cp_arrive(&s->kv_full[c & 1][j]);
        }
      }
      if (!first) ++m;
      bar_arrive(&s->tab_free[b]);
    }
  } else if (warp < 8) {
    // ---- softmax, thread = 2 rows x 16 heads
    const int set = warp / 4, w = warp % 4, l4 = lane % 4, r = w * 16 + lane / 4, y = r % 8;
    const uint32_t my = (uint32_t(w * 32) << 16) + sc + uint32_t(set) * 64;
    uint8_t* pt = sm + kStP + set * 8192 + (r / 8) * 1024 + y * 128 + l4 * 4;
    const float scale = a.scale * kLog2E;
    float den[16], ref[16];
    KX_UNROLL for (int h = 0; h < 16; ++h) den[h] = ref[h] = 0.0f;
    for (int t = t0; t < a.T; t += step, ++n) {
      const uint32_t b = n & 1, p = m & 1;
      bar_wait_tight(&s->tab_full[b], n / 2);
      uint32_t left = s->live[b];
      if (left == 0) { bar_arrive(&s->tab_free[b]); continue; }
      bool first = true, know = false;  // know: ref is in registers
      float top = -INFINITY;
      for (; left != 0; left &= left - 1, ++c, first = false) {
        if (int(c & 1) != set) continue;
        const uint32_t valid = s->valid[b][2 * lowest(left) + w / 2] >> (r % 32);
        const bool here[2] = {(valid & 1u) != 0, (valid & 256u) != 0};
        bar_wait_tight(&s->s_full[set], c / 2);
        __syncwarp();
        tc::fence_after();
        const int f = first ? s->first[b] : -1;
        if (first && f / 16 == w)
          KX_UNROLL for (int i = 0; i < 2; ++i) {
            float x[16];
            tmem_ld_2x8(my + uint32_t(i) * 32, x);
            if (f % 8 == lane / 4) {
              KX_UNROLL for (int k = 0; k < 4; ++k)
                KX_UNROLL for (int j = 0; j < 2; ++j) s->ref[p][i * 32 + k * 8 + l4 * 2 + j] = ((f & 8) != 0 ? x[k * 4 + 2 + j] : x[k * 4 + j]) * scale + kRefBits;
            }
          }
        if (first && f / 16 == w && f % 8 == lane / 4) bar_arrive(&s->ref_full[p]);
        if (!know) {
          bar_wait_tight(&s->ref_full[p], m / 2);
          KX_UNROLL for (int i = 0; i < 8; ++i)
            KX_UNROLL for (int j = 0; j < 2; ++j) ref[i * 2 + j] = s->ref[p][i * 8 + l4 * 2 + j];
          know = true;
        }
        KX_UNROLL for (int i = 0; i < 2; ++i) {
          float x[16];
          tmem_ld_2x8(my + uint32_t(i) * 32, x);
          KX_UNROLL for (int k = 0; k < 16; ++k) {
            const float e = x[k] * scale - ref[i * 8 + k / 4 * 2 + k % 2];
            x[k] = here[k / 2 % 2] ? e : -INFINITY;
            top = fmaxf(top, x[k]);
          }
          KX_UNROLL for (int k = 0; k < 16; ++k) x[k] = exp2_ftz(x[k]);
          KX_UNROLL for (int k = 0; k < 16; ++k) den[i * 8 + k / 4 * 2 + k % 2] += x[k];
          KX_UNROLL for (int k = 0; k < 4; ++k) {
            uint32_t* to = reinterpret_cast<uint32_t*>(pt + (((i * 4 + k) ^ y) << 4));
            to[0] = pack_bf16x2(x[k * 4], x[k * 4 + 1]);
            to[256] = pack_bf16x2(x[k * 4 + 2], x[k * 4 + 3]);
          }
        }
        __syncwarp();
        tc::fence_before();
        fence_async();
        bar_arrive(&s->p_full[set]);
      }
      if (top > kOverBits) g.redo[t] = 1;
      // Sum over the rows by halves: each step trades half of the heads left, so every thread ends with two.
      const int h = lane / 4 * 2;
      trade_half<8>(den, lane);
      trade_half<4>(den, lane);
      trade_half<2>(den, lane);
      KX_UNROLL for (int j = 0; j < 2; ++j) s->den[p][warp][h * 4 + l4 * 2 + j] = den[j];
      KX_UNROLL for (int i = 0; i < 16; ++i) den[i] = 0.0f;
      bar_arrive(&s->den_full[p]);
      bar_arrive(&s->tab_free[b]);
      ++m;
    }
  } else if (warp == 16) {
    if (elect()) {
    // ---- S = kv q^T
    const uint32_t id_s = tc::idesc_bf16(64, 64, false);
    for (int t = t0; t < a.T; t += step, ++n) {
      const uint32_t b = n & 1;
      bar_wait_tight(&s->tab_full[b], n / 2);
      uint32_t left = s->live[b];
      bool first = true;
      for (; left != 0; left &= left - 1, ++c, first = false) {
        const uint64_t da = tc::smem_desc(base + (c & 1) * kStKv, 0, 1024, tc::kSw128), dq = tc::smem_desc(base + kStQ, 0, 1024, tc::kSw128);
        KX_UNROLL for (int j = 0; j < 4; ++j) {
          if (first) bar_wait_tight(&s->q_full[j], m);
          bar_wait_tight(&s->kv_full[c & 1][j], c / 2);
          tc::fence_after();
          fence_async();
          KX_UNROLL for (int i = 0; i < 8; ++i) {  // descriptors count in units of 16 bytes
            const uint64_t o = uint64_t(j * 1024 + (i / 4) * 512 + (i % 4) * 2);
            mma_bf16_m64(sc + (c & 1) * 64, da + o, dq + o, id_s, (i | j) != 0);
          }
          if ((left & (left - 1)) == 0) commit(&s->q_free[j]);
        }
        commit(&s->s_full[c & 1]);
      }
      if (!first) ++m;
      bar_arrive(&s->tab_free[b]);
    }
    }
  } else if (warp == 17) {
    if (elect()) {
    // ---- O += kv^T P
    const uint32_t id_o = tc::idesc_bf16(128, 64, true) | (1u << 16);
    for (int t = t0; t < a.T; t += step, ++n) {
      const uint32_t b = n & 1;
      bar_wait_tight(&s->tab_full[b], n / 2);
      uint32_t left = s->live[b];
      bool first = true;
      for (; left != 0; left &= left - 1, ++c, first = false) {
        const uint32_t set = c & 1;
        bar_wait_tight(&s->p_full[set], c / 2);
        const uint64_t da = tc::smem_desc(base + set * kStKv, 8192, 1024, tc::kSw128), dp = tc::smem_desc(base + kStP + set * 8192, 0, 1024, tc::kSw128);
        KX_UNROLL for (uint32_t j = 0; j < 4; ++j) {
          const uint32_t u = 4 * m + j, slot = u % kStSlots;
          if (first && u >= kStSlots) bar_wait_tight(&s->o_free[slot], u / kStSlots - 1);
          tc::fence_after();
          fence_async();
          KX_UNROLL for (int i = 0; i < 4; ++i)
            mma_bf16(oc + slot * 64, da + uint64_t(j * 1024 + uint32_t(i) * 128), dp + uint64_t(i * 128), id_o, !first || i != 0);
          commit(&s->kv_free[set][j]);
          if ((left & (left - 1)) == 0) commit(&s->o_full[slot]);
        }
      }
      if (!first) ++m;
      bar_arrive(&s->tab_free[b]);
    }
    }
  }
  sync_cta();
  if (warp == 0) { tc::fence_after(); tmem_dealloc(sc, 512); }
}

inline bool stream_supports(const AttnArgs& a) {
  return a.H == 64 && a.D == 512 && a.window % 64 == 0 && a.window + a.topk <= kStRows;
}
}  // namespace kx
