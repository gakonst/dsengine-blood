// kx.cuh: the machinery the fused kernels share on top of ../kernels/src/sm100_tc.cuh: dynamic shared memory, TMA,
// transaction barriers, CTA clusters, programmatic dependent launch (PDL) and tensor memory, each with a CPU twin.
//
// The CPU twin (-DDS_CPU_EMU) runs the same kernel source on fibers. It is strict about the things that go wrong in
// warp-specialised kernels: TMA copies and MMAs are queued and only execute while somebody waits on a barrier, a
// transaction barrier completes only when the announced byte count has really arrived, shared memory starts poisoned
// and tensor memory starts as NaN. It proves indexing, layouts and barrier placement. It says nothing about speed.
#pragma once
#include "sm100_tc.cuh"
#include <vector>
#ifdef DS_CPU_EMU
#include <map>
#include <deque>
#else
#include <cuda.h>
#endif

namespace kx {
using namespace ds;

constexpr size_t kMaxDynSmem = 232448;  // SM100 / SM103 limit for one CTA

// ---- measured peaks of one B300 (148 SMs), used for every roofline number in this directory
constexpr double kHbm = 6.574e12, kFp8 = 4.490e15, kMxfp8 = 4.055e15, kNvfp4 = 7.809e15, kBf16 = 2.173e15;

#ifdef DS_CPU_EMU
#define KX_UNROLL
#else
#define KX_UNROLL _Pragma("unroll")
#endif

enum MapKind : int { kMapBf16 = 0, kMapU8 = 1, kMapU4Unpacked = 2 };

#ifdef DS_CPU_EMU
// ================================================================================================= CPU emulation
struct TensorMap {
  const uint8_t* p;
  int64_t d0, d1, stride;  // elements, rows, bytes
  int b0, b1, kind;
};
struct Bar { int count = 0, pending = 0; int64_t tx = 0; uint32_t done = 0; };
struct Cta {
  std::vector<uint8_t> smem = std::vector<uint8_t>(kMaxDynSmem + 1024);
  std::vector<uint32_t> tmem = std::vector<uint32_t>(128 * 512);
  std::deque<std::function<void()>> tma, umma;
  emu::Group sync, named[16];
  uint8_t slow[64];  // extra passes a warp sits out after every synchronization
  uint8_t* base() { return reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem.data()) + 1023) & ~uintptr_t(1023)); }
};
struct Ctx {
  std::vector<std::unique_ptr<Cta>> ctas;
  std::map<const void*, Bar> bars;
  emu::Group cluster_sync;
  int cluster = 1, threads = 0, entered = 0;
  uint32_t latency = 1;
  size_t smem = 0;
};
inline Ctx& cx() { static thread_local Ctx c; return c; }
inline int cta_rank() { return emu::st().cur / cx().threads; }
inline int cta_count() { return cx().cluster; }
inline int tid() { return emu::st().cur % cx().threads; }
inline int nthreads() { return cx().threads; }
inline int cta_id() { return int(blockIdx.x) * cx().cluster + cta_rank(); }
inline int num_ctas() { return int(gridDim.x) * cx().cluster; }
inline Cta& me() { return *cx().ctas[size_t(cta_rank())]; }
// The fiber scheduler is round-robin, so blocks and warps advance in lockstep and most races stay hidden. Each block draws
// a delay for every warp (KX_EMU_SEED varies them), which spreads warps and CTAs apart by many steps.
inline uint32_t emu_rand() {
  static std::atomic<uint32_t> n{uint32_t(std::getenv("KX_EMU_SEED") ? std::atoi(std::getenv("KX_EMU_SEED")) : 1) * 7919u};
  uint32_t x = n.fetch_add(0x9e3779b9u);
  x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; x *= 0xc2b2ae35u;
  return x ^ (x >> 16);
}
inline void jitter() {
  for (int i = me().slow[tid() / 32]; i > 0; --i) { ++emu::st().progress; emu::yield(); }
}
inline void enter(int cluster, int threads, size_t smem) {
  Ctx& c = cx();
  if (c.entered == 0) {
    c.cluster = cluster; c.threads = threads; c.smem = smem;
    while (int(c.ctas.size()) < cluster) c.ctas.emplace_back(new Cta);
    c.latency = 1u << (3 * (emu_rand() % 4));
    c.bars.clear();
    c.cluster_sync = emu::Group{};
    for (int i = 0; i < cluster; ++i) {
      Cta& t = *c.ctas[size_t(i)];
      std::fill(t.smem.begin(), t.smem.end(), uint8_t(0xCD));
      std::fill(t.tmem.begin(), t.tmem.end(), 0x7fc00000u);
      t.tma.clear(); t.umma.clear(); t.sync = emu::Group{};
      const uint32_t cta = emu_rand() % 3;  // 0: this CTA runs at full speed
      for (auto& w : t.slow) w = uint8_t(cta == 0 ? 0 : (emu_rand() % 4) * cta * 3);
      for (auto& g : t.named) g = emu::Group{};
    }
  }
  if (++c.entered == cluster * threads) c.entered = 0;
}
inline uint8_t* smem_base() { return me().base(); }
inline uint32_t smem_u32(const void* p) {
  const int64_t o = static_cast<const uint8_t*>(p) - me().base();
  if (o < 0 || size_t(o) >= cx().smem) { std::fprintf(stderr, "kx emu: %ld is outside this CTA's %zu bytes\n", long(o), cx().smem); std::abort(); }
  return uint32_t(o);
}
template <class T> inline T* peer(T* p, int rank) {
  return reinterpret_cast<T*>(cx().ctas[size_t(rank)]->base() + smem_u32(p));
}
inline void sync_cta() { emu::group_sync(me().sync, nthreads()); jitter(); }
inline void sync_cluster() { emu::group_sync(cx().cluster_sync, nthreads() * cta_count()); jitter(); }
inline void bar_sync(int id, int n) { emu::group_sync(me().named[id], n); jitter(); }
inline void fence_mem() {}
inline void fence_async() {}
inline void pdl_wait() {}
inline void pdl_trigger() {}
inline uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  return uint32_t(bf16_enc(bf16_dec(uint16_t(a)) * bf16_dec(uint16_t(b)))) |
         (uint32_t(bf16_enc(bf16_dec(uint16_t(a >> 16)) * bf16_dec(uint16_t(b >> 16)))) << 16);
}
inline uint32_t pack_bf16x2(float lo, float hi) { return uint32_t(bf16_enc(lo)) | (uint32_t(bf16_enc(hi)) << 16); }
inline float exp2_fast(float x) { return std::exp2(x); }
inline int atomic_or(uint32_t* p, uint32_t v) { return int(__atomic_fetch_or(p, v, __ATOMIC_RELAXED)); }
inline int atomic_inc(int* p) { return __atomic_fetch_add(p, 1, __ATOMIC_ACQ_REL); }

inline void bar_check(Bar& b) {
  if (b.tx < 0) { std::fprintf(stderr, "kx emu: more bytes arrived than were announced\n"); std::abort(); }
  if (b.pending == b.count && b.tx == 0) { b.pending = 0; ++b.done; ++emu::st().progress; }
}
inline void bar_init(uint64_t* b, int count) { cx().bars[b] = Bar{count, 0, 0, 0}; }
inline void bar_init_done() {}
inline void bar_arrive(uint64_t* b) { Bar& x = cx().bars.at(b); ++x.pending; bar_check(x); }
inline void bar_expect(uint64_t* b, int bytes) { Bar& x = cx().bars.at(b); x.tx += bytes; ++x.pending; bar_check(x); }
inline void pump() {
  Cta& t = me();
  // MMAs first: work issued before its operands' barrier was waited on then reads poison, not lucky data.
  auto& q = !t.umma.empty() ? t.umma : t.tma;
  if (q.empty()) { emu::yield(); return; }
  // The engines take time, from almost none to very long, so whoever forgot to wait runs on into unfinished work.
  if (emu_rand() % cx().latency != 0) { ++emu::st().progress; emu::yield(); return; }
  auto f = std::move(q.front());
  q.pop_front();
  f();
  ++emu::st().progress;
}
inline void bar_wait(uint64_t* b, uint32_t n) { while (cx().bars.at(b).done <= n) pump(); jitter(); }

// Queued work counts as progress, or a warp that queues and then sleeps looks like a deadlock to the scheduler.
inline void queue(std::deque<std::function<void()>>& q, std::function<void()> f) { q.push_back(std::move(f)); ++emu::st().progress; }
inline TensorMap make_map(const void* p, int64_t d0, int64_t d1, int64_t stride, int b0, int b1, int kind) {
  return TensorMap{static_cast<const uint8_t*>(p), d0, d1, stride, b0, b1, kind};
}
// Copies a box into a 128-byte-swizzled tile (row = 128 bytes); rows past the end read as zero.
inline void tma_2d(uint8_t* dst, const TensorMap* m, uint64_t* bar, int x0, int x1, bool = false) {
  const TensorMap t = *m;
  uint8_t* base = me().base();
  const uint32_t at = smem_u32(dst);
  Bar* b = &cx().bars.at(bar);
  queue(me().tma, [=] {
    const int row = t.kind == kMapBf16 ? t.b0 * 2 : (t.kind == kMapU8 ? t.b0 : t.b0 / 2);
    for (int r = 0; r < t.b1; ++r) {
      const bool in = x1 + r < t.d1 && x0 + t.b0 <= t.d0;
      const uint8_t* s = t.p + int64_t(x1 + r) * t.stride + (t.kind == kMapBf16 ? x0 * 2 : (t.kind == kMapU8 ? x0 : x0 / 2));
      for (int c = 0; c < row; ++c) {
        const int o = t.kind == kMapU4Unpacked ? (c / 8) * 16 + c % 8 : c;  // 8 packed bytes, then an 8-byte gap
        base[tc::swz128(at + uint32_t(r * 128 + o))] = in ? s[c] : 0;
      }
    }
    b->tx -= int64_t(row) * t.b1;
    bar_check(*b);
  });
}
inline void bulk_copy(void* dst, const void* src, int bytes, uint64_t* bar) {
  uint8_t* d = me().base() + smem_u32(dst);
  Bar* b = &cx().bars.at(bar);
  queue(me().tma, [=] { std::memcpy(d, src, size_t(bytes)); b->tx -= bytes; bar_check(*b); });
}
inline void tma_prefetch(const TensorMap*, int, int) {}

inline uint32_t& cell(Cta& t, uint32_t lane, uint32_t col) {
  if (lane >= 128 || col >= 512) { std::fprintf(stderr, "kx emu: tmem [%u, %u]\n", lane, col); std::abort(); }
  return t.tmem[lane * 512 + col];
}
inline void tmem_alloc(uint32_t* dst, uint32_t) { if (emu::lane() == 0) *dst = 0; }
inline void tmem_dealloc(uint32_t, uint32_t) {}
inline void tmem_ld16(uint32_t addr, float* v) {
  for (int i = 0; i < 16; ++i) v[i] = u2f(cell(me(), (addr >> 16) + uint32_t(emu::lane()), (addr & 0xffff) + uint32_t(i)));
}
inline void tmem_st16(uint32_t addr, const float* v) {
  for (int i = 0; i < 16; ++i) cell(me(), (addr >> 16) + uint32_t(emu::lane()), (addr & 0xffff) + uint32_t(i)) = f2u(v[i]);
}
inline void sf_to_tmem(uint32_t col, const void* atom) {
  Cta* t = &me();
  const uint8_t* s = t->base() + smem_u32(atom);
  queue(t->umma, [=] {
    for (uint32_t l = 0; l < 128; ++l)
      for (uint32_t c = 0; c < 4; ++c) std::memcpy(&cell(*t, l, col + c), s + (l % 32) * 16 + c * 4, 4);
  });
}
inline void commit(uint64_t* b) { Bar* x = &cx().bars.at(b); queue(me().umma, [=] { ++x->pending; bar_check(*x); }); }

enum { kF16 = 0, kMx8 = 1, kMx4 = 2 };
inline float operand(const uint8_t* smem, uint64_t desc, bool mn_major, int mn, int k, int kind, int fmt) {
  const uint32_t start = uint32_t(desc & 0x3fff) << 4, lbo = uint32_t((desc >> 16) & 0x3fff) << 4;
  const uint32_t sbo = uint32_t((desc >> 32) & 0x3fff) << 4, lay = uint32_t(desc >> 61);
  const uint32_t w = lay == tc::kSw128 ? 128 : 64;
  uint32_t byte = kind == kF16 ? uint32_t(k) * 2 : (kind == kMx8 ? uint32_t(k) : uint32_t(k) / 2), a;
  const bool unpacked = kind == kMx8 && fmt == 5;
  if (unpacked) byte = uint32_t(k / 16) * 16 + uint32_t(k % 16) / 2;
  if (mn_major) {
    const uint32_t b = uint32_t(mn) * 2;
    a = start + (b / w) * lbo + b % w + uint32_t(k / 8) * sbo + uint32_t(k % 8) * w;
  } else {
    a = start + uint32_t(mn / 8) * sbo + uint32_t(mn % 8) * w + byte;
  }
  a = lay == tc::kSw128 ? tc::swz128(a) : tc::swz64(a);
  const uint8_t* p = smem + a;
  if (kind == kF16) { uint16_t v; std::memcpy(&v, p, 2); return bf16_dec(v); }
  if (kind == kMx8 && !unpacked) return e4m3_dec(*p);
  return e2m1_dec(uint32_t(*p) >> (4 * (k & 1)));
}
inline void mma_any(int kind, uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t sfa, uint32_t sfb, bool acc) {
  Cta* t = &me();
  const uint8_t* sm = t->base();
  queue(t->umma, [=] {
    const int M = int((id >> 24) & 31) * 16, N = int((id >> 17) & 63) * 8, K = kind == kF16 ? 16 : (kind == kMx8 ? 32 : 64);
    const bool amn = kind == kF16 && ((id >> 15) & 1), bmn = kind == kF16 && ((id >> 16) & 1);
    const int fa = int((id >> 7) & 7), fb = int((id >> 10) & 7);
    if (kind == kMx8 && (M != 128 || N < 8 || N > 256)) { std::fprintf(stderr, "kx emu: MMA %d x %d\n", M, N); std::abort(); }
    std::vector<float> A(size_t(M) * size_t(K)), B(size_t(N) * size_t(K));
    auto sf = [&](uint32_t base, int r, int byte) {
      return ue8m0_dec((cell(*t, uint32_t(r % 32), base + uint32_t(r / 128 * 4 + r % 128 / 32)) >> (8 * byte)) & 255);
    };
    for (int m = 0; m < M; ++m)
      for (int k = 0; k < K; ++k)
        A[size_t(m * K + k)] = operand(sm, a, amn, m, k, kind, fa) * (kind ? sf(sfa, m, int((id >> 29) & 3) + k / 32) : 1.0f);
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < K; ++k)
        B[size_t(n * K + k)] = operand(sm, b, bmn, n, k, kind, fb) * (kind ? sf(sfb, n, int((id >> 4) & 3) + k / 32) : 1.0f);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        float s = 0;
        for (int k = 0; k < K; ++k) s += A[size_t(m * K + k)] * B[size_t(n * K + k)];
        uint32_t& c = cell(*t, uint32_t(m), d + uint32_t(n));
        c = f2u(acc ? u2f(c) + s : s);
      }
  });
}
inline void mma_bf16(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t acc) { mma_any(kF16, d, a, b, id, 0, 0, acc); }
inline void mma_mxf8(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t sa, uint32_t sb, uint32_t acc) { mma_any(kMx8, d, a, b, id, sa, sb, acc); }
inline void mma_mxf4(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t sa, uint32_t sb, uint32_t acc) { mma_any(kMx4, d, a, b, id, sa, sb, acc); }

#define KX_LAUNCH(rc, st, ctas, threads, cluster, smem, pdl, args, ...)                                          \
  do {                                                                                                           \
    (void)(st); (void)(pdl); (rc) = 0;                                                                           \
    emu::launch(dim3(unsigned((ctas) / (cluster))), dim3(unsigned((threads) * (cluster))),                       \
                [&] { kx::enter((cluster), (threads), (smem)); __VA_ARGS__ args; });                             \
  } while (0)

#else
// ================================================================================================= SM100 / SM103
extern __shared__ __align__(1024) uint8_t kx_dyn_smem[];

struct TensorMap { CUtensorMap m; };

DS_D int cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return int(r); }
DS_D int tid() { return int(threadIdx.x); }
DS_D int nthreads() { return int(blockDim.x); }
DS_D int cta_id() { return int(blockIdx.x); }
DS_D int num_ctas() { return int(gridDim.x); }
DS_D uint8_t* smem_base() { return kx_dyn_smem; }
DS_D uint32_t smem_u32(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
// The same shared-memory address in another CTA of the cluster, as a generic pointer.
template <class T> DS_D T* peer(T* p, int rank) {
  uint64_t out;
  asm volatile("mapa.u64 %0, %1, %2;" : "=l"(out) : "l"(reinterpret_cast<uint64_t>(p)), "r"(rank));
  return reinterpret_cast<T*>(out);
}
DS_D void sync_cta() { __syncthreads(); }
DS_D void sync_cluster() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
// Named barrier among n threads (whole warps). 0 is __syncthreads.
DS_D void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DS_D void fence_mem() { __threadfence(); }
DS_D void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DS_D void pdl_wait() { cudaGridDependencySynchronize(); }
DS_D void pdl_trigger() { cudaTriggerProgrammaticLaunchCompletion(); }
DS_D uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u));
  return r;
}
DS_D uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DS_D float exp2_fast(float x) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DS_D int atomic_or(uint32_t* p, uint32_t v) { return int(atomicOr(p, v)); }
DS_D int atomic_inc(int* p) { return atomicAdd(p, 1); }

DS_D void bar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(count) : "memory");
}
DS_D void bar_init_done() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DS_D void bar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
DS_D void bar_expect(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
// Waits for completion number n (0, 1, ...). Traps instead of hanging the GPU for ever.
DS_D void bar_wait(uint64_t* b, uint32_t n) {
  for (uint32_t i = 0; i < (1u << 31); ++i) {
    uint32_t ok;
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(n & 1u) : "memory");
    if (ok) return;
  }
  __trap();
}
DS_D void tma_2d(uint8_t* dst, const TensorMap* m, uint64_t* bar, int x0, int x1, bool evict_first = false) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
               ::"r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(x0), "r"(x1),
               "l"(evict_first ? 0x12F0000000000000ull : 0x1000000000000000ull) : "memory");
}
DS_D void bulk_copy(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
DS_D void tma_prefetch(const TensorMap* m, int x0, int x1) {
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global [%0, {%1, %2}];" ::"l"(m), "r"(x0), "r"(x1) : "memory");
}
DS_D void tmem_alloc(uint32_t* dst, uint32_t cols) { tc::tmem_alloc(dst, cols); }
DS_D void tmem_dealloc(uint32_t at, uint32_t cols) { tc::tmem_dealloc(at, cols); }
DS_D void tmem_ld16(uint32_t addr, float* v) { tc::tmem_ld16(addr, v); }
DS_D void tmem_st16(uint32_t addr, const float* v) { tc::tmem_st16(addr, v); }
DS_D void sf_to_tmem(uint32_t col, const void* atom) { tc::sf_to_tmem(col, atom); }
DS_D void commit(uint64_t* b) { tc::commit(b); }
DS_D void mma_bf16(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t acc) { tc::mma_bf16(d, a, b, id, acc); }
DS_D void mma_mxf8(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t sa, uint32_t sb, uint32_t acc) { tc::mma_mxf8(d, a, b, id, sa, sb, acc); }
DS_D void mma_mxf4(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t sa, uint32_t sb, uint32_t acc) { tc::mma_mxf4(d, a, b, id, sa, sb, acc); }

// ---- host side
// The driver entry point is looked up at run time, so a plugin needs no -lcuda.
typedef CUresult(CUDAAPI* EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                    const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                    CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline EncodeFn encode_fn() {
  static EncodeFn fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult r;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &r);
    return r == cudaDriverEntryPointSuccess ? reinterpret_cast<EncodeFn>(p) : nullptr;
  }();
  return fn;
}
// A row-major [d1, d0] matrix read in [b1, b0] boxes, 128-byte swizzle. A failure leaves an all-zero map and a message.
inline TensorMap make_map(const void* p, int64_t d0, int64_t d1, int64_t stride, int b0, int b1, int kind) {
  TensorMap t{};
  const cuuint64_t dim[2] = {cuuint64_t(d0), cuuint64_t(d1)}, str[1] = {cuuint64_t(stride)};
  const cuuint32_t box[2] = {cuuint32_t(b0), cuuint32_t(b1)}, one[2] = {1, 1};
  const CUtensorMapDataType ty = kind == kMapBf16 ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
                               : (kind == kMapU8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B);
  const EncodeFn f = encode_fn();
  const CUresult r = f ? f(&t.m, ty, 2, const_cast<void*>(p), dim, str, box, one, CU_TENSOR_MAP_INTERLEAVE_NONE,
                           CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
                       : CUDA_ERROR_NOT_FOUND;
  if (r != CUDA_SUCCESS)
    std::fprintf(stderr, "[kx] cuTensorMapEncodeTiled failed (%d) for [%lld, %lld] box [%d, %d]\n", int(r), (long long)d1, (long long)d0, b1, b0);
  return t;
}

template <class F> inline cudaError_t ensure_smem(F* k, size_t bytes) {
  return cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes));
}
template <class... P, class... A>
inline cudaError_t launch_args(cudaStream_t st, int ctas, int threads, int cluster, size_t smem, bool pdl, void (*k)(P...), A&&... a) {
  cudaLaunchAttribute at[2];
  unsigned n = 0;
  if (cluster > 1) {
    at[n].id = cudaLaunchAttributeClusterDimension;
    at[n].val.clusterDim.x = unsigned(cluster); at[n].val.clusterDim.y = 1; at[n].val.clusterDim.z = 1;
    ++n;
  }
  if (pdl) { at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[n].val.programmaticStreamSerializationAllowed = 1; ++n; }
  cudaLaunchConfig_t c{};
  c.gridDim = dim3(unsigned(ctas)); c.blockDim = dim3(unsigned(threads));
  c.dynamicSmemBytes = smem; c.stream = st; c.attrs = at; c.numAttrs = n;
  return cudaLaunchKernelEx(&c, k, static_cast<P>(a)...);
}
// ctas must be a multiple of cluster.
#define KX_LAUNCH(rc, st, ctas, threads, cluster, smem, pdl, args, ...)                                          \
  do {                                                                                                           \
    static const cudaError_t kx_attr = kx::ensure_smem(__VA_ARGS__, (smem));                                     \
    (rc) = kx_attr != cudaSuccess ? kx_attr                                                                      \
                                  : kx::launch_args((st), (ctas), (threads), (cluster), (smem), (pdl), __VA_ARGS__, KX_UNWRAP args); \
  } while (0)
#define KX_UNWRAP(...) __VA_ARGS__
#endif

// ---- helpers common to both
DS_HD int div_up(int a, int b) { return (a + b - 1) / b; }

// Exclusive prefix sum over the threads of the whole CTA, one value each; tot needs nthreads / 32 ints.
DS_D int scan_excl(int v, int* tot, int* total) {
  const int warp = tid() / 32, lane = tid() % 32, nw = nthreads() / 32;
  int incl = v;
  for (int d = 1; d < 32; d *= 2) {
    const int o = __shfl_up_sync(0xffffffffu, incl, d);
    if (lane >= d) incl += o;
  }
  if (lane == 31) tot[warp] = incl;
  sync_cta();
  int base = 0, sum = 0;
  for (int w = 0; w < nw; ++w) {
    if (w < warp) base += tot[w];
    sum += tot[w];
  }
  sync_cta();
  *total = sum;
  return base + incl - v;
}

// First item of part i when n items are cut into p contiguous parts.
DS_HD int64_t share(int64_t n, int64_t i, int64_t p) { return n * i / p; }

// Times a run and turns it into "percent of the measured ceiling" for the plugin metrics.
struct Timer {
  cudaEvent_t ev[2];
  void init() { cudaEventCreate(&ev[0]); cudaEventCreate(&ev[1]); }
  void destroy() { cudaEventDestroy(ev[0]); cudaEventDestroy(ev[1]); }
  void start(cudaStream_t s) { cudaEventRecord(ev[0], s); }
  double stop_us(cudaStream_t s) {
    float ms = 0;
    cudaEventRecord(ev[1], s);
    cudaEventSynchronize(ev[1]);
    cudaEventElapsedTime(&ms, ev[0], ev[1]);
    return double(ms) * 1e3;
  }
};
// seconds is the physical floor of the step: the slower of its memory stream and its tensor-core work.
inline void fill_metrics(DsKernelMetrics* m, double us, uint64_t bytes, uint64_t flops, double tc_seconds) {
  const double floor_s = bytes / kHbm > tc_seconds ? bytes / kHbm : tc_seconds;
  m->elapsed_us = us; m->hbm_bytes = bytes; m->flops = flops;
  m->roofline_pct = us > 0 ? 100.0 * floor_s / (us * 1e-6) : 0.0;
}

inline cudaStream_t stream_of(const DsBatchPlan* p) { return as_ptr<std::remove_pointer_t<cudaStream_t>>(p->stream_handle); }
inline int env_int(const char* name, int dflt) {
  const char* s = std::getenv(name);
  return s && *s ? std::atoi(s) : dflt;
}
}  // namespace kx
