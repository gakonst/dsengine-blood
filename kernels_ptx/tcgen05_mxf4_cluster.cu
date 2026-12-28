// tcgen05_mxf4_cluster.cu: MXFP4 expert GEMMs on pairs of SMs, 256 weight rows x 32 tokens per tile.
//
//   mxf4_glu_cluster    D = x [w1 | w3]^T, then silu(min(gate, 10)) * clamp(up, +-10) * route weight -> E4M3 + UE8M0
//   mxf4_down_cluster   D = h w2^T -> bf16
//
// Weights (E2M1, scale per 32) are the A side and tokens (E4M3, scale per 32) the B side of kind::mxf8f6f4. No thread
// ever touches a weight: the TMA type b4x16_p64 reads packed nibbles from HBM and pads them to the 8 packed + 8 empty
// bytes the tensor core expects. The gate and up tiles of the same 256 rows share one B tile and land in the same
// lanes of tensor memory, so the activation runs on registers and no intermediate D is written to HBM.
//
// Each CTA of the pair holds 128 weight rows, half of the tokens, and every token's scales. Three warpgroups per CTA:
//   0  producer   scales by thread, tiles by TMA; arrives on the even CTA's "full" barrier
//   1  MMA        one thread of the even CTA drives both SMs' tensor cores
//   2  epilogue   tensor memory -> registers -> 32 x 32 transpose -> act or cast -> 256-bit stores
// setmaxnreg moves the registers groups 0 and 1 do not need to group 2.
//
// Built from PTX strings and launched through ptx_loader.c; nothing here needs the CUDA runtime.
#include <cuda.h>
#include <cstdint>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
#define DEV static __device__ __forceinline__

// One MMA group: tokens [row, row + rows) of x all go to this expert, rows <= 32. x rows are grouped by expert.
struct Group { int expert, row, rows; };

// 384 bytes; cluster_args() in check.py builds the same layout.
struct ClusterArgs {
  CUtensorMap w_map;     // 16U4_ALIGN16B [weight rows, K], box {128, 128}, swizzle 128B
  CUtensorMap x_map;     // UINT8 [x rows, K], box {128, 16}, swizzle 128B
  const u8* w_sf;        // UE8M0 [weight rows, K / 32]
  const u8* x_sf;        // UE8M0 [x rows, K / 32]
  const Group* groups;
  const int* n_groups;   // on the device: routing decides it
  const float* route_w;  // f32 [x rows]; glu only
  u8* out;               // glu: E4M3 [x rows, M]; down: bf16 [x rows, M]
  u8* out_sf;            // glu: UE8M0 [x rows, M / 32]
  int M, K;              // weight rows per matrix, a multiple of 256; elements per row, a multiple of 128
};

static_assert(sizeof(CUtensorMap) == 128 && sizeof(ClusterArgs) == 384, "descriptors first");

constexpr int kStages = 4, kN = 32, kRows = 128;
constexpr u32 kWBytes = 128 * 128 / 2;  // a TMA completion counts the packed bytes, not the padded ones
constexpr u32 kXBytes = 128 * kN / 2;
constexpr u32 kSfCols = 4, kTmemCols = 256;

template <int kTiles> struct alignas(1024) Stage {
  u8 a[kTiles][128 * 128];       // gate (and up) rows of this CTA
  u8 b[(kN / 2) * 128];          // this CTA's half of the tokens
  u8 sfa[kTiles][512], sfb[512]; // 32 x 16-byte scale atoms
};
template <int kTiles> struct Smem {
  Stage<kTiles> stage[kStages];
  u64 full[kStages];   // even CTA: both producers arrive, and TMA adds bytes
  u64 empty[kStages];  // each CTA: the tensor cores are done with the stage
  u64 acc_full[2];     // each CTA: an accumulator is complete
  u64 acc_empty[2];    // even CTA: both epilogues have read it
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
DEV void tma_load(const CUtensorMap* map, void* dst, u32 bar, int k, int row, u64 policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;"
      ::"r"(smem(dst)), "l"(map), "r"(k), "r"(row), "r"(bar), "l"(policy) : "memory");
}
// Commits signal the same barrier in both CTAs.
DEV void tc_commit(u64* b) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               ::"r"(smem(b)), "h"(u16(3)) : "memory");
}
// K-major descriptor: start, 1024 bytes per 8 rows, 128-byte swizzle.
DEV u64 desc(u32 addr) { return u64((addr >> 4) & 0x3fffu) | (u64(1024 >> 4) << 32) | (u64(1) << 46) | (u64(2) << 61); }
DEV void sf_to_tmem(u32 col, const void* atom) {
  const u64 d = u64((smem(atom) >> 4) & 0x3fffu) | (u64(128 >> 4) << 32) | (u64(1) << 46);
  asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" ::"r"(col), "l"(d) : "memory");
}
// A: E2M1 (5), B: E4M3 (0), UE8M0 scales, 256 x 32 x 32. q picks the scale byte: the 32-block within the 128.
DEV void mma(u32 d, u32 a, u32 b, u32 sfa, u32 sfb, u32 q, bool accumulate) {
  const u32 id = (q << 4) | (5u << 7) | (0u << 10) | (u32(kN / 8) << 17) | (1u << 23) | (2u << 27) | (q << 29);
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
      "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%4], [%5], p;\n\t}"
      ::"r"(d), "l"(desc(a + q * 32)), "l"(desc(b + q * 32)), "r"(id), "r"(sfa), "r"(sfb), "r"(u32(accumulate)) : "memory");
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

// v[c] of lane l becomes v[l] of lane c: 5 rounds of 16 exchanges.
DEV void transpose32(float* v) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int bit = 16; bit; bit >>= 1) {
    const bool up = lane & bit;
#pragma unroll
    for (int c = 0; c < 32; ++c) {
      if (c & bit) continue;
      const float got = __shfl_xor_sync(0xffffffffu, up ? v[c] : v[c | bit], bit);
      if (up) v[c] = got; else v[c | bit] = got;
    }
  }
}

DEV int sf_word(int r) { return (r % 32) * 4 + r / 32; }  // row r's word in a scale atom

template <bool kGlu> DEV void cluster_kernel(const ClusterArgs& a) {
  constexpr int kTiles = kGlu ? 2 : 1, kAccCols = kTiles * kN;
  __shared__ Smem<kTiles> s;
  const u32 rank = cluster_rank();
  const int t = threadIdx.x, r = t & 127, wg = t >> 7;

  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (t == 0) {
    for (int i = 0; i < kStages; ++i) { bar_init(&s.full[i], 2); bar_init(&s.empty[i], 1); }
    for (int i = 0; i < 2; ++i) { bar_init(&s.acc_full[i], 1); bar_init(&s.acc_empty[i], 2); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (t < 32) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem(&s.tmem)), "r"(kTmemCols) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
  }
  tc_fence_before();
  cluster_sync();
  tc_fence_after();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  const u32 acc = s.tmem, sf_col = acc + 2 * kAccCols;  // two accumulators, then the scale columns
  const int steps = a.K / 128, per_group = a.M / 256, tiles = *a.n_groups * per_group;
  // Weight rows of one expert: gate then up, or down.
  const auto weight_row = [&](const Group& g, int m) { return g.expert * a.M * kTiles + m * 256 + int(rank) * kRows; };

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
    const u64 policy = evict_first();
    u32 step = 0;
    for (int i = blockIdx.x / 2; i < tiles; i += gridDim.x / 2) {
      const Group g = a.groups[i / per_group];
      const int w0 = weight_row(g, i % per_group);
      for (int k = 0; k < steps; ++k, ++step) {
        const int at = step % kStages;
        Stage<kTiles>& st = s.stage[at];
        if (step >= kStages) bar_wait(&s.empty[at], step / kStages - 1);
#pragma unroll
        for (int j = 0; j < kTiles; ++j)
          reinterpret_cast<u32*>(st.sfa[j])[sf_word(r)] =
              reinterpret_cast<const u32*>(a.w_sf + int64_t(w0 + j * a.M + r) * (a.K / 32))[k];
        if (r < kN)
          reinterpret_cast<u32*>(st.sfb)[sf_word(r)] =
              r < g.rows ? reinterpret_cast<const u32*>(a.x_sf + int64_t(g.row + r) * (a.K / 32))[k] : 0;
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        group_sync<1>();
        if (r == 0) {
          const u32 full = in_cta(smem(&s.full[at]), rank & ~1u);
          asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;" ::"r"(full), "r"(kTiles * kWBytes + kXBytes) : "memory");
#pragma unroll
          for (int j = 0; j < kTiles; ++j) tma_load(&a.w_map, st.a[j], full, k * 128, w0 + j * a.M, policy);
          tma_load(&a.x_map, st.b, full, k * 128, g.row + int(rank) * (kN / 2), policy);
        }
      }
    }
  } else if (wg == 1) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (rank == 0 && r == 0) {
      u32 step = 0, tile = 0;
      for (int i = blockIdx.x / 2; i < tiles; i += gridDim.x / 2, ++tile) {
        const u32 d = acc + (tile & 1) * kAccCols;
        if (tile >= 2) bar_wait(&s.acc_empty[tile & 1], tile / 2 - 1);
        for (int k = 0; k < steps; ++k, ++step) {
          const int at = step % kStages;
          Stage<kTiles>& st = s.stage[at];
          bar_wait(&s.full[at], step / kStages);
          tc_fence_after();
          // Copies and MMAs of one thread run in issue order, so the scale columns can be reused every step.
#pragma unroll
          for (int j = 0; j < kTiles; ++j) sf_to_tmem(sf_col + j * kSfCols, st.sfa[j]);
          sf_to_tmem(sf_col + kTiles * kSfCols, st.sfb);
#pragma unroll
          for (int j = 0; j < kTiles; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q)
              mma(d + j * kN, smem(st.a[j]), smem(st.b), sf_col + j * kSfCols, sf_col + kTiles * kSfCols, q, (k | q) != 0);
          tc_commit(&s.empty[at]);
        }
        tc_commit(&s.acc_full[tile & 1]);
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 208;");
    const int warp = r / 32, lane = r & 31;
    u32 tile = 0;
    for (int i = blockIdx.x / 2; i < tiles; i += gridDim.x / 2, ++tile) {
      const Group g = a.groups[i / per_group];
      const u32 d = acc + (tile & 1) * kAccCols + (u32(warp * 32) << 16);
      u32 raw_d[kTiles][32];
      float v[32];
      bar_wait(&s.acc_full[tile & 1], tile / 2);
      tc_fence_after();
#pragma unroll
      for (int j = 0; j < kTiles; ++j) tmem_ld32(d + j * kN, raw_d[j]);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      tc_fence_before();
      group_sync<2>();
      if (r == 0)  // the next tile may use this accumulator while we work on registers
        asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(in_cta(smem(&s.acc_empty[tile & 1]), rank & ~1u)) : "memory");
#pragma unroll
      for (int c = 0; c < 32; ++c) {
        v[c] = __uint_as_float(raw_d[0][c]);
        if (kGlu) {
          const float gate = fminf(v[c], 10.0f), up = fmaxf(fminf(__uint_as_float(raw_d[kTiles - 1][c]), 10.0f), -10.0f);
          v[c] = gate * rcp(1.0f + expf(-gate)) * up;
        }
      }
      // Now lane = token and v = 32 consecutive outputs of it: exactly one scale block.
      transpose32(v);
      if (lane < g.rows) {
        const int64_t col = (i % per_group) * 256 + int(rank) * kRows + warp * 32, row = g.row + lane;
        u32 o[16];
        if (kGlu) {
          const float w = a.route_w[row];
          float m = 1e-4f;
#pragma unroll
          for (int c = 0; c < 32; ++c) { v[c] *= w; m = fmaxf(m, fabsf(v[c])); }
          const u32 code = (__float_as_uint(m * (1.0f / 448.0f)) + 0x7fffffu) >> 23;  // 2^ceil(log2)
          const float inv = __uint_as_float((254u - code) << 23);
#pragma unroll
          for (int c = 0; c < 32; ++c) v[c] *= inv;
#pragma unroll
          for (int c = 0; c < 8; ++c) o[c] = e4m3x4(v + 4 * c);
          st256(a.out + row * a.M + col, o);
          a.out_sf[row * (a.M / 32) + col / 32] = u8(code);
        } else {
#pragma unroll
          for (int c = 0; c < 16; ++c) o[c] = bf16x2(v[2 * c], v[2 * c + 1]);
          st256(a.out + (row * a.M + col) * 2, o);
          st256(a.out + (row * a.M + col) * 2 + 32, o + 8);
        }
      }
      __syncwarp();  // the next tensor memory load needs the whole warp
    }
  }

  // Both CTAs must be done with tensor memory before the pair frees it, and neither may exit while the other's MMAs run.
  tc_fence_before();
  cluster_sync();
  tc_fence_after();
  if (t < 32) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(acc), "r"(kTmemCols) : "memory");
}

// Launch with 384 threads and an even grid.
extern "C" __global__ void __cluster_dims__(2) __maxnreg__(104) mxf4_glu_cluster(const __grid_constant__ ClusterArgs a) {
  cluster_kernel<true>(a);
}
extern "C" __global__ void __cluster_dims__(2) __maxnreg__(104) mxf4_down_cluster(const __grid_constant__ ClusterArgs a) {
  cluster_kernel<false>(a);
}
