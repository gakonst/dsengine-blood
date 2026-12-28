// tcgen05_mxf4_cluster.cu: MXFP4 expert GEMMs on the tensor cores, 256 weight rows per tile.
//
//   mxf4_glu_cluster    D = x [w1 | w3]^T, then silu(min(gate, 10)) * clamp(up, +-10) * route weight -> E4M3 + UE8M0
//   mxf4_down_cluster   D = h w2^T -> bf16
//   mxf4_glu_decode, mxf4_down_decode   the same for few tokens
//
//   cluster   groups of up to 256 tokens, one tile on a pair of SMs. For prefill and batches: limited by the tensor cores.
//   decode    groups of up to 128 tokens, one tile on one SM. Limited by HBM: a step streams every expert it hits once.
//
// Tokens (E4M3, scale per 32) are the A side and weights (E2M1, scale per 32) the B side of kind::mxf8f6f4. The tensor
// cores take in A row by row, 128 per SM whatever the number of tokens, so B is always the full 256 rows. A pair splits
// them; a single SM holds them all and takes in twice the weights per MMA, which is what decode needs. Commits and waits do
// not overlap with MMAs, so a stage is as large as fits: 256 elements of K for the pair, 128 for the single SM.
//
// No thread ever touches a weight: the TMA type b4x16_p64 reads packed nibbles from HBM and pads them to the 8 packed + 8
// empty bytes the tensor core expects. For the GLU, the 256 rows are 128 of the gate and the same 128 of up: both land in
// the same lanes of tensor memory, a token's outputs are consecutive columns, and the activation runs on registers with no
// transpose and no intermediate D in HBM.
//
// Four warpgroups per CTA:
//   0     scales    raw scale rows -> the tensor core's layout
//   1     control   warp 0 of the first CTA drives the tensor cores; warp 1 issues this CTA's TMA copies
//   2, 3  epilogue  tensor memory -> registers, which frees the accumulator, then act or cast -> 256-bit stores
// setmaxnreg moves the registers groups 0 and 1 do not need to groups 2 and 3.
//
// Built from PTX strings and launched through ptx_loader.c; nothing here needs the CUDA runtime.
#include <cuda.h>
#include <cstdint>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
#define DEV static __device__ __forceinline__

// One MMA group: tokens [row, row + rows) of x all go to this expert, rows <= 256, or 128 for decode. x rows are grouped by
// expert; an expert with more tokens gets several groups.
struct Group { int expert, row, rows; };

// 384 bytes; cluster_args() in check.py builds the same layout.
struct ClusterArgs {
  CUtensorMap w_map;     // 16U4_ALIGN16B [weight rows, K], box {128, 128}, swizzle 128B
  CUtensorMap x_map;     // UINT8 [x rows, K], box {128, 64}, or {128, 16} for decode, swizzle 128B
  const u8* w_sf;        // UE8M0 [weight rows, K / 32]
  const u8* x_sf;        // UE8M0 [x rows, K / 32]
  const Group* groups;
  const int* n_groups;   // on the device: routing decides it
  const float* route_w;  // f32 [x rows]; glu only
  u8* out;               // glu: E4M3 [x rows, M]; down: bf16 [x rows, M]
  u8* out_sf;            // glu: UE8M0 [x rows, M / 32]
  int M, K;              // weight rows per matrix, a multiple of 256; elements per row, a multiple of 512 (glu) or 256 (down)
};

static_assert(sizeof(CUtensorMap) == 128 && sizeof(ClusterArgs) == 384, "descriptors first");

constexpr int kRows = 256, kTokens = 128;  // weight rows per tile, tokens per CTA
constexpr u32 kWBytes = 128 * 128 / 2;  // of one TMA box: a completion counts the packed bytes, not the padded ones
constexpr u32 kAccCols = 256, kTmemCols = 512;

template <bool kDecode> struct Shape {
  static constexpr int kSms = kDecode ? 1 : 2;
  static constexpr int kSub = kDecode ? 1 : 2;                                // 128-element steps of K per stage
  static constexpr int kBox = kDecode ? 16 : 64;                              // token rows per TMA box
  static constexpr int kStages = kDecode ? 4 : 3;                             // as many as shared memory holds
};
template <class S> struct alignas(1024) Stage {
  u8 b[S::kSub][kRows / S::kSms * 128];        // this CTA's weight rows
  u8 sfb[S::kSub][2][512], sfa[S::kSub][512];  // scales of all weight rows, and of this CTA's tokens: 512 bytes per 128 rows
  alignas(1024) u8 a[S::kSub][kTokens * 128];  // this CTA's tokens
};
template <class S> struct Smem {
  Stage<S> stage[S::kStages];
  u64 full[S::kStages];   // first CTA: every CTA's TMA thread and scale group arrive, and TMA adds bytes
  u64 empty[S::kStages];  // each CTA: the tensor cores are done with the stage
  u64 acc_full;           // each CTA: the accumulator is complete
  u64 acc_empty;          // first CTA: all epilogue groups have read it
  u32 tmem;
};

// ---- PTX
DEV u32 smem(const void* p) { return u32(__cvta_generic_to_shared(p)); }
DEV u32 in_cta(u32 addr, u32 rank) {
  u32 r;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEV u32 cluster_rank() { u32 r; asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV void bar_init(u64* b, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem(b)), "r"(n) : "memory"); }
DEV void bar_wait(u64* b, u32 completion) {
  asm volatile(
      "{\n\t.reg .pred p;\n"
      "wait_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra wait_%=;\n\t}"
      ::"r"(smem(b)), "r"(completion & 1u) : "memory");
}
// Arrives on the first CTA's barrier, from either CTA.
DEV void arrive_first(u64* b, u32 rank) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(in_cta(smem(b), rank & ~1u)) : "memory");
}
DEV void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
template <int kId> DEV void group_sync() { asm volatile("barrier.cta.sync.aligned %0, 128;" ::"n"(kId) : "memory"); }
DEV void tc_fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
DEV void tc_fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
DEV u64 evict_first() {
  u64 p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
// Coordinates are {element, row}. bar may be in the peer CTA: that is what cta_group::2 allows.
template <int kSms> DEV void tma_load(const CUtensorMap* map, void* dst, u32 bar, int k, int row, u64 policy) {
#define TMA(group)                                                                                                  \
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes" group             \
               ".L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"                                                    \
               ::"r"(smem(dst)), "l"(map), "r"(k), "r"(row), "r"(bar), "l"(policy) : "memory")
  if (kSms == 2) TMA(".cta_group::2"); else TMA("");
}
// A pair's commits signal the same barrier in both CTAs.
template <int kSms> DEV void tc_commit(u64* b) {
  if (kSms == 2)
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
                 ::"r"(smem(b)), "h"(u16(3)) : "memory");
  else
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(smem(b)) : "memory");
}
// K-major descriptor: start, 1024 bytes per 8 rows, 128-byte swizzle.
DEV u64 desc(u32 addr) { return u64((addr >> 4) & 0x3fffu) | (u64(1024 >> 4) << 32) | (u64(1) << 46) | (u64(2) << 61); }
template <int kSms> DEV void sf_to_tmem(u32 col, const void* atom) {
  const u64 d = u64((smem(atom) >> 4) & 0x3fffu) | (u64(128 >> 4) << 32) | (u64(1) << 46);
  if (kSms == 2) asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" ::"r"(col), "l"(d) : "memory");
  else asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(col), "l"(d) : "memory");
}
// A: E4M3 (0), 128 rows per SM; B: E2M1 (5), 256 rows; UE8M0 scales; 32 elements of K. q picks the
// scale byte: the 32-block within the 128.
template <int kSms> DEV void mma(u32 d, u32 a, u32 b, u32 sfa, u32 sfb, u32 q, bool accumulate) {
  const u32 id = (q << 4) | (0u << 7) | (5u << 10) | ((u32(kRows) / 8) << 17) | (1u << 23) | (u32(kSms) << 27) | (q << 29);
#define MMA(group)                                                                                                  \
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"                                                    \
               "tcgen05.mma" group ".kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%4], [%5], p;\n\t}"\
               ::"r"(d), "l"(desc(a + q * 32)), "l"(desc(b + q * 32)), "r"(id), "r"(sfa), "r"(sfb), "r"(u32(accumulate)) : "memory")
  if (kSms == 2) MMA(".cta_group::2"); else MMA(".cta_group::1");
}
// This warp's 32 lanes x 32 columns. The caller waits.
DEV void tmem_ld32(u32 addr, u32* v) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]),
        "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15]), "=r"(v[16]), "=r"(v[17]),
        "=r"(v[18]), "=r"(v[19]), "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]), "=r"(v[24]), "=r"(v[25]), "=r"(v[26]),
        "=r"(v[27]), "=r"(v[28]), "=r"(v[29]), "=r"(v[30]), "=r"(v[31])
      : "r"(addr) : "memory");
}
// 32 aligned bytes, first to leave L2: the consumer reads them once.
DEV void st256(void* p, const u32* v) {
  asm volatile("st.global.L1::no_allocate.L2::evict_first.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
               ::"l"(p), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]) : "memory");
}
DEV u32 e4m3x4(const float* v) {
  u32 r;
  asm("{\n\t.reg .b16 lo, hi;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n\tcvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n\tmov.b32 %0, {lo, hi};\n\t}"
      : "=r"(r) : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]));
  return r;
}
// 1 / x to 1 ulp, without the slow path of a division.
DEV float rcp(float x) { float r; asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV u32 bf16x2(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

template <int kWords> DEV void ld_scales(const u8* p, u64* v) {
  if (kWords == 2) asm volatile("ld.global.nc.v2.u64 {%0, %1}, [%2];" : "=l"(v[0]), "=l"(v[1]) : "l"(p));
  else asm volatile("ld.global.nc.u64 %0, [%1];" : "=l"(v[0]) : "l"(p));
}
DEV int sf_word(int r) { return (r % 32) * 4 + r / 32; }  // row r's word in a scale atom

template <bool kGlu, bool kDecode> DEV void cluster_kernel(const ClusterArgs& a) {
  using S = Shape<kDecode>;
  constexpr int kSms = S::kSms, kStages = S::kStages, kSub = S::kSub, kTiles = kGlu ? 2 : 1;
  __shared__ Smem<S> s;
  const u32 rank = kSms == 2 ? cluster_rank() : 0;
  const int t = threadIdx.x, r = t & 127, wg = t >> 7;

  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (t == 0) {
    for (int i = 0; i < kStages; ++i) { bar_init(&s.full[i], 2 * kSms); bar_init(&s.empty[i], 1); }
    bar_init(&s.acc_full, 1);
    bar_init(&s.acc_empty, 2 * kSms);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (t < 32) {
    if (kSms == 2) {
      asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem(&s.tmem)), "r"(kTmemCols) : "memory");
      asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
    } else {
      asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem(&s.tmem)), "r"(kTmemCols) : "memory");
      asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
  }
  // The tensor cores multiply all 128 token rows. For few tokens, zeros in the others draw less power than leftovers, and a
  // power-capped GPU then keeps a higher clock.
  if (kDecode)
    for (int i = 0; i < kStages; ++i)
      for (int at = t * 16; at < int(sizeof s.stage[i].a); at += 512 * 16) *reinterpret_cast<uint4*>(s.stage[i].a[0] + at) = uint4{};
  tc_fence_before();
  cluster_sync();
  tc_fence_after();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  const u32 acc = s.tmem;
  // A tile is 256 weight rows: kOut outputs per token.
  constexpr int kOut = kGlu ? 128 : 256;
  const int stages = a.K / (128 * kSub), per_group = a.M / kOut, tiles = *a.n_groups * per_group;
  const int first = blockIdx.x / kSms, workers = gridDim.x / kSms;
  // Row n of a tile's B side: 128 rows (glu: of the gate), then 128 more (glu: of up).
  const auto weight_row = [&](const Group& g, int m, int n) {
    return g.expert * a.M * kTiles + m * kOut + n / 128 * (kGlu ? a.M : 128) + n % 128;
  };

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
    // Thread r owns the scales of rows r and 128 + r of B and row r of A. They are requested kAhead steps of K before use,
    // four steps per load, or two where rows are only 8-byte aligned.
    constexpr int kAhead = 8, kWords = kGlu ? 2 : 1;
    u32 n = 0;
    for (int i = first; i < tiles; i += workers) {
      const Group g = a.groups[i / per_group];
      const int token = int(rank) * kTokens + r;
      const bool used = r < kTokens && token < g.rows;
      const int64_t sf_row = a.K / 32;
      const u8* w0 = a.w_sf + weight_row(g, i % per_group, r) * sf_row;
      const u8* w1 = a.w_sf + weight_row(g, i % per_group, 128 + r) * sf_row;
      const u8* x = a.x_sf + (g.row + token) * sf_row;
      u64 v[3][kAhead / 2] = {};
      const auto fetch = [&](int slot, int k) {
        if (k >= stages * kSub) return;
        ld_scales<kWords>(w0 + k * 4, v[0] + slot);
        ld_scales<kWords>(w1 + k * 4, v[1] + slot);
        if (used) ld_scales<kWords>(x + k * 4, v[2] + slot);
      };
#pragma unroll
      for (int h = 0; h < kAhead / 2; h += kWords) fetch(h, 2 * h);
      for (int k0 = 0; k0 < stages * kSub; k0 += kAhead) {
#pragma unroll
        for (int h = 0; h < kAhead; h += kSub) {
          if (k0 + h >= stages * kSub) break;
          const int at = n % kStages;
          Stage<S>& st = s.stage[at];
          if (n >= kStages) bar_wait(&s.empty[at], n / kStages - 1);
          ++n;
#pragma unroll
          for (int q = 0; q < kSub; ++q) {
            const int slot = (h + q) / 2, shift = (h + q) % 2 * 32;
            reinterpret_cast<u32*>(st.sfb[q][0])[sf_word(r)] = u32(v[0][slot] >> shift);
            reinterpret_cast<u32*>(st.sfb[q][1])[sf_word(r)] = u32(v[1][slot] >> shift);
            reinterpret_cast<u32*>(st.sfa[q])[sf_word(r)] = u32(v[2][slot] >> shift);
          }
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          group_sync<1>();
          if (r == 0) arrive_first(&s.full[at], rank);
          const int done = (h + kSub) / 2;  // loads whose steps are all written: ask for the ones kAhead further on
          if ((h + kSub) % (2 * kWords) == 0) fetch(done - kWords, k0 + kAhead + 2 * (done - kWords));
        }
      }
    }
  } else if (wg == 1) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (r == 32) {
      const u64 policy = evict_first();
      u32 n = 0;
      for (int i = first; i < tiles; i += workers) {
        const Group g = a.groups[i / per_group];
        const int x0 = g.row + int(rank) * kTokens;
        // Only the token rows that exist: the others' lanes are never read.
        const int mine = min(max(g.rows - int(rank) * kTokens, 0), kTokens), boxes = (mine + S::kBox - 1) / S::kBox;
        for (int k = 0; k < stages * kSub; k += kSub, ++n) {
          const int at = n % kStages;
          Stage<S>& st = s.stage[at];
          if (n >= kStages) bar_wait(&s.empty[at], n / kStages - 1);
          const u32 full = in_cta(smem(&s.full[at]), rank & ~1u);
          asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;"
                       ::"r"(full), "r"(kSub * (2 / kSms * kWBytes + boxes * S::kBox * 128)) : "memory");
#pragma unroll
          for (int q = 0; q < kSub; ++q) {
#pragma unroll
            for (int h = 0; h < 2 / kSms; ++h)
              tma_load<kSms>(&a.w_map, st.b[q] + h * 128 * 128, full, (k + q) * 128, weight_row(g, i % per_group, (int(rank) + h) * 128), policy);
            for (int b = 0; b < boxes; ++b)
              tma_load<kSms>(&a.x_map, st.a[q] + b * S::kBox * 128, full, (k + q) * 128, x0 + b * S::kBox, 0);
          }
        }
      }
    } else if (rank == 0 && r == 0) {
      u32 n = 0, tile = 0;
      for (int i = first; i < tiles; i += workers, ++tile) {
        if (tile) bar_wait(&s.acc_empty, tile - 1);
        for (int k = 0; k < stages; ++k, ++n) {
          const int at = n % kStages;
          Stage<S>& st = s.stage[at];
          bar_wait(&s.full[at], n / kStages);
          tc_fence_after();
          // Copies and MMAs of one thread run in issue order. Stages take turns between sets of scale columns.
          const u32 col = acc + kAccCols + n % 4 * 12 * kSub;
#pragma unroll
          for (int q = 0; q < kSub; ++q) {
            sf_to_tmem<kSms>(col + q * 12, st.sfb[q][0]);
            sf_to_tmem<kSms>(col + q * 12 + 4, st.sfb[q][1]);
            sf_to_tmem<kSms>(col + q * 12 + 8, st.sfa[q]);
          }
#pragma unroll
          for (int q = 0; q < 4 * kSub; ++q)
            mma<kSms>(acc, smem(st.a[q / 4]), smem(st.b[q / 4]), col + q / 4 * 12 + 8, col + q / 4 * 12, q % 4, (k | q) != 0);
          tc_commit<kSms>(&s.empty[at]);
        }
        tc_commit<kSms>(&s.acc_full);
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 208;");
#ifdef DUMP
    if (wg == 2 && first < tiles) {
      bar_wait(&s.acc_full, 0); tc_fence_after();
      for (int n = 0; n < 8; ++n) {
        u32 v[32]; tmem_ld32(acc + (u32(r / 32 * 32) << 16) + n * 32, v);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        for (int c = 0; c < 32; ++c) ((u32*)a.out)[(rank * 128 + r) * 256 + n * 32 + c] = v[c];
      }
    }
#else
    // Each group takes half of the outputs, in pieces of 32: kPieces consecutive ones (glu: of the gate, and the same of up
    // 128 columns further on). Lane l holds token l of this CTA.
    constexpr int kPieces = kGlu ? 2 : 4;
    const int warp = r / 32, lane = r & 31, skip = (wg - 2) * kPieces * 32;
    const int block = int(rank) * kTokens + warp * 32;
    u32 tile = 0;
    for (int i = first; i < tiles; i += workers, ++tile) {
      const Group g = a.groups[i / per_group];
      const bool busy = block < g.rows;  // decode: never warps 2 and 3
      u32 raw_d[4][32];
      bar_wait(&s.acc_full, tile);
      tc_fence_after();
      if (busy) {
        const u32 d = acc + (u32(warp * 32) << 16) + skip;
#pragma unroll
        for (int b = 0; b < 4; ++b) tmem_ld32(d + b % kPieces * 32 + b / kPieces * 128, raw_d[b]);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      }
      tc_fence_before();
      if (wg == 2) group_sync<2>(); else group_sync<3>();
      if (r == 0) arrive_first(&s.acc_empty, rank);  // the next tile may accumulate while we work on registers
      if (block + lane < g.rows) {
        const int64_t row = g.row + block + lane;
        const int col = i % per_group * kOut + skip;
        u32 o[16];
        if (kGlu) {
          const float w = a.route_w[row];
#pragma unroll
          for (int b = 0; b < kPieces; ++b) {
            float v[32], m = 1e-4f;
#pragma unroll
            for (int c = 0; c < 32; ++c) {
              const float gate = fminf(__uint_as_float(raw_d[b][c]), 10.0f);
              const float up = fmaxf(fminf(__uint_as_float(raw_d[2 + b % 2][c]), 10.0f), -10.0f);
              v[c] = gate * rcp(1.0f + expf(-gate)) * up * w;
              m = fmaxf(m, fabsf(v[c]));
            }
            const u32 code = (__float_as_uint(m * (1.0f / 448.0f)) + 0x7fffffu) >> 23;  // 2^ceil(log2)
            const float inv = __uint_as_float((254u - code) << 23);
#pragma unroll
            for (int c = 0; c < 32; ++c) v[c] *= inv;
#pragma unroll
            for (int c = 0; c < 8; ++c) o[c] = e4m3x4(v + 4 * c);
            st256(a.out + row * a.M + col + b * 32, o);
            a.out_sf[row * (a.M / 32) + col / 32 + b] = u8(code);
          }
        } else {
#pragma unroll
          for (int b = 0; b < kPieces; ++b) {
#pragma unroll
            for (int c = 0; c < 16; ++c) o[c] = bf16x2(__uint_as_float(raw_d[b][2 * c]), __uint_as_float(raw_d[b][2 * c + 1]));
            st256(a.out + (row * a.M + col + b * 32) * 2, o);
            st256(a.out + (row * a.M + col + b * 32) * 2 + 32, o + 8);
          }
        }
      }
      __syncwarp();  // the next tensor memory load needs the whole warp
    }
#endif
  }

  // Every CTA must be done with tensor memory before it is freed, and neither may exit while the other's MMAs run.
  tc_fence_before();
  cluster_sync();
  tc_fence_after();
  if (t < 32) {
    if (kSms == 2) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(acc), "r"(kTmemCols) : "memory");
    else asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(acc), "r"(kTmemCols) : "memory");
  }
}

// Launch with 512 threads, the cluster entries with an even grid.
#define ENTRY(name, sms, glu) \
  extern "C" __global__ void __cluster_dims__(sms) __maxnreg__(128) name(const __grid_constant__ ClusterArgs a) { cluster_kernel<glu, sms == 1>(a); }
ENTRY(mxf4_glu_cluster, 2, true)
ENTRY(mxf4_down_cluster, 2, false)
ENTRY(mxf4_glu_decode, 1, true)
ENTRY(mxf4_down_decode, 1, false)
