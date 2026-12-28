// sm100_tc.cuh: the tcgen05 (tensor core) layer for SM100 / SM103, one CTA per MMA, no CUTLASS dependency.
//
// Instruction strings follow CUTLASS 4.8 (cute/arch/mma_sm100_umma.hpp, copy_sm100.hpp, cutlass/arch/barrier.h) and
// need nvcc 12.9 or newer. Three kinds:
//   mma_bf16  kind::f16                      BF16 x BF16, 16 K-elements per instruction
//   mma_mxf8  kind::mxf8f6f4.block_scale     E4M3 x E4M3 with UE8M0 per 32, 32 K-elements per instruction
//   mma_mxf4  kind::mxf4.block_scale.block32 E2M1 x E2M1 with UE8M0 per 32, 64 K-elements per instruction
// Each instruction eats 32 bytes along K. D accumulates in FP32 in tensor memory: lane = M row, column = N row.
//
// Under DS_CPU_EMU the same calls run on an emulated tensor memory. MMAs are queued and run only when somebody waits
// on their commit barrier, so a missing wait reads stale data instead of passing by luck.
#pragma once
#include "ds_quant.cuh"

#if !defined(DS_ARCH)
#define DS_ARCH 0  // gen_ninja.py passes 100 or 103
#endif
#if defined(DS_CPU_EMU) || DS_ARCH >= 100
#define DS_TC_DEVICE 1
#endif

namespace ds {
namespace tc {

// ---- shared-memory swizzles (SWIZZLE_128B / SWIZZLE_64B): XOR the 16-byte chunk index with the row index
DS_HD uint32_t swz128(uint32_t a) { return a ^ ((a >> 3) & 0x70u); }
DS_HD uint32_t swz64(uint32_t a) { return a ^ ((a >> 3) & 0x30u); }

enum Layout : uint32_t { kNone = 0, kSw128 = 2, kSw64 = 4 };
enum Fmt : uint32_t { kF16Bf16 = 1, kMxE4M3 = 0, kMxf4E2M1 = 1 };

// The 64-bit shared-memory descriptor: start [0,14), leading offset [16,30), stride offset [32,46), version [46,48),
// layout [61,64), all offsets in units of 16 bytes.
DS_HD uint64_t smem_desc(uint32_t addr, uint32_t lbo, uint32_t sbo, Layout l) {
  return uint64_t((addr >> 4) & 0x3fffu) | (uint64_t((lbo >> 4) & 0x3fffu) << 16) |
         (uint64_t((sbo >> 4) & 0x3fffu) << 32) | (uint64_t(1) << 46) | (uint64_t(l) << 61);
}
// Dense: c_format F32 at bit 4, a_format 7, b_format 10, a_major 15, b_major 16, N/8 at 17, M/16 at 24.
DS_HD uint32_t idesc_bf16(int m, int n, bool a_mn_major) {
  return (1u << 4) | (uint32_t(kF16Bf16) << 7) | (uint32_t(kF16Bf16) << 10) | (uint32_t(a_mn_major) << 15) |
         (uint32_t(n / 8) << 17) | (uint32_t(m / 16) << 24);
}
// Block-scaled: b_sf_id at bit 4, UE8M0 scales at 23, a_sf_id at 29. sf_id = byte of the scale word.
DS_HD uint32_t idesc_scaled(Fmt f, int m, int n, int sf_id) {
  return (uint32_t(sf_id) << 4) | (uint32_t(f) << 7) | (uint32_t(f) << 10) | (uint32_t(n / 8) << 17) | (1u << 23) |
         (uint32_t(m / 16) << 24) | (uint32_t(sf_id) << 29);
}
// Where row r's four scale bytes (one 128-element K-block) go in a 512-byte scale atom.
DS_HD int sf_atom_word(int r) { return (r % 32) * 16 + (r / 32) * 4; }

#if defined(DS_CPU_EMU)
// ============================================================================================ emulated tensor memory
struct Tmem {
  std::vector<uint32_t> cell = std::vector<uint32_t>(128 * 512, 0x7fc00000u);  // starts as NaN
  std::vector<std::function<void()>> q;
  size_t head = 0;
  const uint8_t* smem = nullptr;
  uint32_t& at(uint32_t lane, uint32_t col) {
    if (lane >= 128 || col >= 512) { std::fprintf(stderr, "tcgen05 emu: tmem [%u, %u]\n", lane, col); std::abort(); }
    return cell[lane * 512 + col];
  }
};
inline Tmem& tm() { static thread_local Tmem t; return t; }
inline void set_smem_base(const void* p) { tm().smem = static_cast<const uint8_t*>(p); }
inline uint32_t smem_u32(const void* p) { return uint32_t(static_cast<const uint8_t*>(p) - tm().smem); }
inline void tmem_alloc(uint32_t* dst, uint32_t) { if (emu::lane() == 0) *dst = 0; }
inline void tmem_dealloc(uint32_t, uint32_t) {}
inline void fence_before() {}
inline void fence_after() {}
inline void fence_smem_to_async() {}
inline void mbar_init(uint64_t* b) { *b = 0; }
inline void mbar_init_done() {}
inline void commit(uint64_t* b) { tm().q.push_back([b] { ++*b; }); }
// Waits for completion number n (0, 1, ...) of the barrier.
inline void mbar_wait(uint64_t* b, uint32_t n) {
  Tmem& t = tm();
  while (*b <= n) {
    if (t.head < t.q.size()) {
      t.q[t.head++]();
      ++emu::st().progress;
      if (t.head == t.q.size()) { t.q.clear(); t.head = 0; }
    } else {
      emu::yield();
    }
  }
}
inline float smem_elem(uint64_t desc, bool mn_major, int mn, int k, int bits, int kind) {
  const uint32_t start = uint32_t(desc & 0x3fff) << 4, lbo = uint32_t((desc >> 16) & 0x3fff) << 4;
  const uint32_t sbo = uint32_t((desc >> 32) & 0x3fff) << 4, lay = uint32_t(desc >> 61);
  const uint32_t w = lay == kSw128 ? 128 : 64;
  uint32_t a;
  if (mn_major) {
    const uint32_t b = uint32_t(mn) * bits / 8;
    a = start + (b / w) * lbo + b % w + uint32_t(k / 8) * sbo + uint32_t(k % 8) * w;
  } else {
    a = start + uint32_t(mn / 8) * sbo + uint32_t(mn % 8) * w + uint32_t(k) * bits / 8;
  }
  a = lay == kSw128 ? swz128(a) : swz64(a);
  const uint8_t* p = tm().smem + a;
  if (kind == 0) { uint16_t v; std::memcpy(&v, p, 2); return bf16_dec(v); }
  if (kind == 1) return e4m3_dec(*p);
  return e2m1_dec(uint32_t(*p) >> (4 * (k & 1)));
}
inline void mma_emu(int kind, uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t sfa, uint32_t sfb, bool acc) {
  tm().q.push_back([=] {
    const int M = int((id >> 24) & 31) * 16, N = int((id >> 17) & 63) * 8, K = kind == 0 ? 16 : (kind == 1 ? 32 : 64);
    const int bits = kind == 0 ? 16 : (kind == 1 ? 8 : 4);
    const bool amn = kind == 0 && ((id >> 15) & 1), bmn = kind == 0 && ((id >> 16) & 1);
    std::vector<float> A(size_t(M) * K), B(size_t(N) * K);
    Tmem& t = tm();
    auto sf = [&](uint32_t base, int r, int byte) {
      return ue8m0_dec((t.at(uint32_t(r % 32), base + uint32_t(r / 128 * 4 + r % 128 / 32)) >> (8 * byte)) & 255);
    };
    for (int m = 0; m < M; ++m)
      for (int k = 0; k < K; ++k)
        A[m * K + k] = smem_elem(a, amn, m, k, bits, kind) * (kind ? sf(sfa, m, int((id >> 29) & 3) + k / 32) : 1.0f);
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < K; ++k)
        B[n * K + k] = smem_elem(b, bmn, n, k, bits, kind) * (kind ? sf(sfb, n, int((id >> 4) & 3) + k / 32) : 1.0f);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        float s = 0;
        for (int k = 0; k < K; ++k) s += A[m * K + k] * B[n * K + k];
        uint32_t& c = t.at(uint32_t(m), d + uint32_t(n));
        c = f2u(acc ? u2f(c) + s : s);
      }
  });
}
inline void mma_bf16(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t acc) { mma_emu(0, d, a, b, id, 0, 0, acc); }
inline void mma_mxf8(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t sa, uint32_t sb, uint32_t acc) { mma_emu(1, d, a, b, id, sa, sb, acc); }
inline void mma_mxf4(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t sa, uint32_t sb, uint32_t acc) { mma_emu(2, d, a, b, id, sa, sb, acc); }
inline void sf_to_tmem(uint32_t col, const void* atom) {
  const uint32_t off = smem_u32(atom);
  tm().q.push_back([=] {
    for (uint32_t l = 0; l < 128; ++l)
      for (uint32_t c = 0; c < 4; ++c) std::memcpy(&tm().at(l, col + c), tm().smem + off + (l % 32) * 16 + c * 4, 4);
  });
}
inline void tmem_ld16(uint32_t addr, float* v) {
  for (int i = 0; i < 16; ++i) v[i] = u2f(tm().at((addr >> 16) + uint32_t(emu::lane()), (addr & 0xffff) + uint32_t(i)));
}
inline void tmem_st16(uint32_t addr, const float* v) {
  for (int i = 0; i < 16; ++i) tm().at((addr >> 16) + uint32_t(emu::lane()), (addr & 0xffff) + uint32_t(i)) = f2u(v[i]);
}
}  // namespace tc
}  // namespace ds
namespace emu {
inline void tc_reset() {
  ds::tc::Tmem& t = ds::tc::tm();
  std::fill(t.cell.begin(), t.cell.end(), 0x7fc00000u);
  t.q.clear();
  t.head = 0;
}
}  // namespace emu
namespace ds {
namespace tc {

#elif defined(DS_TC_DEVICE)
// ===================================================================================================== SM100 / SM103
DS_D void set_smem_base(const void*) {}
DS_D uint32_t smem_u32(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
// Whole-warp, converged. cols: a power of two >= 32.
DS_D void tmem_alloc(uint32_t* dst, uint32_t cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(dst)), "r"(cols) : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
DS_D void tmem_dealloc(uint32_t addr, uint32_t cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(addr), "r"(cols) : "memory");
}
DS_D void fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
DS_D void fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
// Makes this block's shared-memory writes visible to the tensor cores.
DS_D void fence_smem_to_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DS_D void mbar_init(uint64_t* b) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(b)) : "memory");
}
DS_D void mbar_init_done() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
// One arrival once every tcgen05 operation this thread issued so far has finished.
DS_D void commit(uint64_t* b) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(smem_u32(b)) : "memory");
}
DS_D void mbar_wait(uint64_t* b, uint32_t n) {
  for (uint32_t i = 0; i < (1u << 31); ++i) {
    uint32_t ok;
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(n & 1u) : "memory");
    if (ok) return;
  }
  printf("ds kernels: tcgen05 wait timed out, block %d\n", int(blockIdx.x));
  __trap();
}
DS_D void mma_bf16(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t acc) {
  const uint32_t z = 0;
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5, %5, %5, %5}, p;\n\t}"
      ::"r"(d), "l"(a), "l"(b), "r"(id), "r"(acc), "r"(z) : "memory");
}
DS_D void mma_mxf8(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t sa, uint32_t sb, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%5], [%6], p;\n\t}"
      ::"r"(d), "l"(a), "l"(b), "r"(id), "r"(acc), "r"(sa), "r"(sb) : "memory");
}
DS_D void mma_mxf4(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t sa, uint32_t sb, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.block32 [%0], %1, %2, %3, [%5], [%6], p;\n\t}"
      ::"r"(d), "l"(a), "l"(b), "r"(id), "r"(acc), "r"(sa), "r"(sb) : "memory");
}
// One 512-byte scale atom to tensor-memory columns [col, col + 4), issued in order with this thread's MMAs.
DS_D void sf_to_tmem(uint32_t col, const void* atom) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(col), "l"(smem_desc(smem_u32(atom), 0, 128, kNone)) : "memory");
}
// 32 lanes x 16 columns, whole warp converged. addr = (first lane << 16) | column.
DS_D void tmem_ld16(uint32_t addr, float* v) {
  uint32_t u[16];
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n\t"
      "tcgen05.wait::ld.sync.aligned;"
      : "=r"(u[0]), "=r"(u[1]), "=r"(u[2]), "=r"(u[3]), "=r"(u[4]), "=r"(u[5]), "=r"(u[6]), "=r"(u[7]), "=r"(u[8]),
        "=r"(u[9]), "=r"(u[10]), "=r"(u[11]), "=r"(u[12]), "=r"(u[13]), "=r"(u[14]), "=r"(u[15])
      : "r"(addr) : "memory");
  for (int i = 0; i < 16; ++i) v[i] = u2f(u[i]);
}
DS_D void tmem_st16(uint32_t addr, const float* v) {
  uint32_t u[16];
  for (int i = 0; i < 16; ++i) u[i] = f2u(v[i]);
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};\n\t"
      "tcgen05.wait::st.sync.aligned;"
      ::"r"(addr), "r"(u[0]), "r"(u[1]), "r"(u[2]), "r"(u[3]), "r"(u[4]), "r"(u[5]), "r"(u[6]), "r"(u[7]), "r"(u[8]),
        "r"(u[9]), "r"(u[10]), "r"(u[11]), "r"(u[12]), "r"(u[13]), "r"(u[14]), "r"(u[15]) : "memory");
}
#endif

}  // namespace tc
}  // namespace ds
