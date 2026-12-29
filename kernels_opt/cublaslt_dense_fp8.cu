// cublaslt_dense_fp8.cu: the dense FP8 projections (wq_a, wq_b, wkv, wo_a, wo_b, shared experts) on cuBLASLt's MXFP8 GEMM.
//
//   y[t, m] = sum_k x8[t, k] * w8[m, k]        x8: E4M3, UE8M0 per 1 x 32; w8: E4M3, UE8M0 per 32 x 32; y: BF16
//
// cuBLASLt already runs at the dense FP8 limit of the chip, so this plugin only has to keep out of its way:
//   - one GEMM per run(), selected by the KX_IO_DENSE_* handles; the matrices keep their row-major layout, which is
//     cuBLASLt's column-major [K, M] and [K, T], so nothing is transposed;
//   - the first eager run of a shape times every algorithm cuBLASLt offers, for D as [M, T] and as its transpose, and
//     keeps the fastest. The search needs the scale pointers set: without them it answers INVALID_VALUE;
//   - cuBLASLt reads block scales in tensor-memory order, not row-major: 512-byte atoms of 128 rows x 4 scales, rows
//     padded to 128 (scale_atom_kernel). The weight table is built once per weight tensor and kept, one row per weight
//     row (the checkpoint has one per 32); the activation table is rebuilt in front of every GEMM, in scratch;
//   - the rest of scratch is cuBLASLt's workspace, so a run can be captured into a CUDA graph. Everything that may not
//     happen during capture is done by the first eager run with the same weight and shape. A capture without it returns
//     DS_ERR_UNCAPTURED_GRAPH instead of recording a graph that reads an empty scale table.
//
// wo_a is block-diagonal over 8 head groups. With KX_IO_DENSE_GROUPS bound (byte_size = groups) x8 and y are group-major,
// [groups, T, K] and [groups, T, M], the weight is [groups * M, K], and the call is one batched GEMM.
#include <cublasLt.h>
#include <algorithm>
#include <map>
#include <mutex>
#include <tuple>
#include "kx.cuh"
#include "kx_io.h"

namespace kx {

// Scales [groups][rows / repeat, 4 * words] row-major -> [groups][ceil(rows / 128)][words] atoms of 128 rows x 4 bytes. In an
// atom, row r's word sits at lane r % 32, word r / 32 of 4.
struct AtomArgs { const uint32_t* src; uint32_t* dst; int rows, words, groups, repeat; };
DS_HD int64_t atom_rows(int64_t rows) {
#ifdef DS_CPU_EMU
  return rows;  // the emulator's stand-in library reads plain rows
#else
  return (rows + 127) / 128 * 128;
#endif
}
// Half a block (128 threads) fills kBatch atoms that follow each other, so the index arithmetic is done once per thread and
// everything a thread needs is loaded in one round trip to memory.
constexpr int kBatch = 12;
__global__ void scale_atom_kernel(const __grid_constant__ AtomArgs a) {
  const uint32_t tiles = uint32_t(div_up(a.rows, 128)), words = uint32_t(a.words), atoms = tiles * words * uint32_t(a.groups);
  const uint32_t at = uint32_t(tid()) % 128, half = uint32_t(cta_id() * 2 + tid() / 128);
  pdl_trigger();
  pdl_wait();
  for (uint32_t first = half * kBatch; first < atoms; first += uint32_t(num_ctas()) * 2 * kBatch) {
    uint32_t tile = first / words, w = first % words, g = tile / tiles, v[kBatch];
    tile %= tiles;
    KX_UNROLL for (int b = 0; b < kBatch; ++b) {
      const uint32_t row = tile * 128 + at % 4 * 32 + at / 4;
      const bool inside = first + uint32_t(b) < atoms && row < uint32_t(a.rows);
      v[b] = inside ? a.src[int64_t((g * uint32_t(a.rows) + row) / uint32_t(a.repeat)) * words + w] : 0x7f7f7f7fu;
      if (++w == words) { w = 0; if (++tile == tiles) { tile = 0; ++g; } }
    }
    KX_UNROLL for (int b = 0; b < kBatch; ++b) {
      if (first + uint32_t(b) >= atoms) break;
#ifdef DS_CPU_EMU  // the emulator's stand-in library reads plain rows
      const uint32_t atom = first + uint32_t(b), t = atom / words, row = t % tiles * 128 + at % 4 * 32 + at / 4;
      if (row < uint32_t(a.rows)) a.dst[int64_t(t / tiles * uint32_t(a.rows) + row) * words + atom % words] = v[b];
#else
      a.dst[int64_t(first + uint32_t(b)) * 128 + at] = v[b];
#endif
    }
  }
}

struct Gemm {
  cublasLtMatrixLayout_t w, x, y;
  cublasLtMatmulDesc_t op;
  cublasLtMatmulAlgo_t algo;
  size_t workspace;
  bool x_first;  // op(A) is x and D is row-major, else op(A) is w and D is column-major: the same bytes either way
};
struct Engine {
  std::mutex mu;
  cublasLtHandle_t lt = nullptr;
  std::map<std::tuple<int64_t, int64_t, int64_t, int64_t>, Gemm> gemms;
  // (checkpoint scale pointer, rows, K) -> scale atoms with one row per weight row. Keyed by address because the ABI keeps weights in
  // place for the whole process; a host that overwrites a weight must reload the plugin.
  std::map<std::tuple<uint64_t, int64_t, int64_t>, void*> scales;
};

inline bool lt_ok(cublasStatus_t s, const char* what) {
  if (s == CUBLAS_STATUS_SUCCESS) return true;
  std::fprintf(stderr, "[dense_fp8] %s: cuBLAS status %d\n", what, int(s));
  return false;
}
template <class T> inline bool set(cublasLtMatmulDesc_t d, cublasLtMatmulDescAttributes_t a, T v, const char* what) {
  return lt_ok(cublasLtMatmulDescSetAttribute(d, a, &v, sizeof v), what);
}

inline void drop_gemm(Gemm* g) {
  if (g->w) cublasLtMatrixLayoutDestroy(g->w);
  if (g->x) cublasLtMatrixLayoutDestroy(g->x);
  if (g->y) cublasLtMatrixLayoutDestroy(g->y);
  if (g->op) cublasLtMatmulDescDestroy(g->op);
  *g = Gemm{};
}
struct Operands { const void *w, *ws, *x, *xs; void *y, *work; cudaStream_t st; };
inline bool issue(Engine& e, const Gemm& g, const Operands& o) {
  const float one = 1.0f, zero = 0.0f;
  return set(g.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, g.x_first ? o.xs : o.ws, "a scale") &&
         set(g.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, g.x_first ? o.ws : o.xs, "b scale") &&
         lt_ok(cublasLtMatmul(e.lt, g.op, &one, g.x_first ? o.x : o.w, g.x_first ? g.x : g.w, g.x_first ? o.w : o.x, g.x_first ? g.w : g.x, &zero,
                              o.y, g.y, o.y, g.y, &g.algo, o.work, g.workspace, o.st), "cublasLtMatmul");
}

// Describes the GEMM and asks for up to n algorithms. Returns how many there are.
inline int plan_gemm(Engine& e, int64_t M, int64_t K, int64_t T, int64_t G, bool x_first, size_t max_workspace, const Operands& o,
                     cublasLtMatmulHeuristicResult_t* algos, int n, Gemm* g) {
  g->x_first = x_first;
  bool ok = lt_ok(cublasLtMatrixLayoutCreate(&g->w, CUDA_R_8F_E4M3, uint64_t(K), uint64_t(M), K), "layout w") &&
            lt_ok(cublasLtMatrixLayoutCreate(&g->x, CUDA_R_8F_E4M3, uint64_t(K), uint64_t(T), K), "layout x") &&
            lt_ok(cublasLtMatrixLayoutCreate(&g->y, CUDA_R_16BF, uint64_t(x_first ? T : M), uint64_t(x_first ? M : T), M), "layout y") &&
            lt_ok(cublasLtMatmulDescCreate(&g->op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "matmul descriptor");
#ifndef DS_CPU_EMU
  if (ok && x_first) {
    const int32_t row = CUBLASLT_ORDER_ROW;
    ok = lt_ok(cublasLtMatrixLayoutSetAttribute(g->y, CUBLASLT_MATRIX_LAYOUT_ORDER, &row, sizeof row), "row-major y");
  }
#endif
  if (ok && G > 1) {
    const int32_t count = int32_t(G);
    const std::pair<cublasLtMatrixLayout_t, int64_t> all[3] = {{g->w, K * M}, {g->x, K * T}, {g->y, M * T}};
    for (const auto& l : all)
      ok = ok && lt_ok(cublasLtMatrixLayoutSetAttribute(l.first, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof count), "batch count") &&
           lt_ok(cublasLtMatrixLayoutSetAttribute(l.first, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &l.second, sizeof l.second), "batch stride");
  }
  const int32_t vec32 = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
  ok = ok && set(g->op, CUBLASLT_MATMUL_DESC_TRANSA, int32_t(CUBLAS_OP_T), "transa") && set(g->op, CUBLASLT_MATMUL_DESC_TRANSB, int32_t(CUBLAS_OP_N), "transb") &&
       set(g->op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, vec32, "a scale mode") && set(g->op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, vec32, "b scale mode") &&
       set(g->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, x_first ? o.xs : o.ws, "a scale") &&
       set(g->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, x_first ? o.ws : o.xs, "b scale");
  cublasLtMatmulPreference_t pref = nullptr;
  int found = 0;
  const uint64_t limit = max_workspace;
  ok = ok && lt_ok(cublasLtMatmulPreferenceCreate(&pref), "preference") &&
       lt_ok(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof limit), "workspace limit") &&
       lt_ok(cublasLtMatmulAlgoGetHeuristic(e.lt, g->op, x_first ? g->x : g->w, x_first ? g->w : g->x, g->y, g->y, pref, n, algos, &found), "algorithm search");
  if (pref) cublasLtMatmulPreferenceDestroy(pref);
  return ok ? found : 0;
}

// The fastest plan for this shape. Needs the operands in place: it runs every candidate, and each writes the right y.
inline bool best_gemm(Engine& e, Timer& timer, int64_t M, int64_t K, int64_t T, int64_t G, size_t max_workspace, const Operands& o, Gemm* best) {
  constexpr int kAlgos = 8, kReps = 7;
  double best_us = 0;
  bool have = false;
#ifdef DS_CPU_EMU
  const int orders = 1;
#else
  const int orders = 2;
#endif
  for (int order = 0; order < orders; ++order) {
    Gemm g{};
    cublasLtMatmulHeuristicResult_t algos[kAlgos];
    const int n = plan_gemm(e, M, K, T, G, order == 1, max_workspace, o, algos, kAlgos, &g);
    double order_us = 0;
    int pick = -1;
    for (int i = 0; i < n; ++i) {
      Gemm c = g;
      c.algo = algos[i].algo;
      c.workspace = algos[i].workspaceSize;
      double us[kReps];
      bool ok = true;
      for (int r = 0; r < kReps && ok; ++r) {
        timer.start(o.st);
        ok = issue(e, c, o);
        us[r] = timer.stop_us(o.st);
      }
      if (!ok) continue;
      std::sort(us, us + kReps);
      if (pick < 0 || us[kReps / 2] < order_us) { pick = i; order_us = us[kReps / 2]; }
    }
    if (pick >= 0 && (!have || order_us < best_us)) {
      if (have) drop_gemm(best);
      g.algo = algos[pick].algo;
      g.workspace = algos[pick].workspaceSize;
      *best = g;
      best_us = order_us;
      have = true;
    } else {
      drop_gemm(&g);
    }
  }
  if (!have) std::fprintf(stderr, "[dense_fp8] no algorithm for M=%lld K=%lld T=%lld x%lld\n", (long long)M, (long long)K, (long long)T, (long long)G);
  return have;
}
}  // namespace kx

namespace {
kx::Timer g_t;
kx::Engine g_e;

int32_t init(uint64_t, int32_t device, uint32_t) {
  cudaSetDevice(device);
  g_t.init();
  if (!kx::lt_ok(cublasLtCreate(&g_e.lt), "cublasLtCreate")) return DS_ERR_CUDA;
  return ds::cuda_status("dense_fp8 init");
}

int32_t run(const DsBatchPlan* p, const DsLayerSpec*, const DsWeightHandle* w, int32_t nw, void* scratch, size_t bytes, DsKernelMetrics* m) {
  if (!ds::plan_ok(p)) return DS_ERR_BAD_PLAN;
  const cudaStream_t st = kx::stream_of(p);
  const DsWeightHandle *hw = ds::find_weight(w, nw, KX_IO_DENSE_W), *hx = ds::find_weight(w, nw, KX_IO_DENSE_X8), *hg = ds::find_weight(w, nw, KX_IO_DENSE_GROUPS);
  const uint8_t *ws = ds::find_ptr<uint8_t>(w, nw, KX_IO_DENSE_W_SCALE), *xs = ds::find_ptr<uint8_t>(w, nw, KX_IO_DENSE_X8_SCALE);
  void* y = ds::find_ptr<void>(w, nw, KX_IO_DENSE_Y);
  if (!hw || !hx || !ws || !xs || !y) return DS_ERR_MISSING_WEIGHT;
  const int64_t T = p->num_tokens, G = hg ? int64_t(hg->byte_size) : 1;
  if (T <= 0 || G < 1 || hx->byte_size % uint64_t(T * G) != 0) return DS_ERR_BAD_PLAN;
  const int64_t K = int64_t(hx->byte_size) / (T * G), M = int64_t(hw->byte_size) / (K * G);
  if (K % 128 || M < 1 || M * K * G != int64_t(hw->byte_size) || (G > 1 && M % 32)) return DS_ERR_BAD_PLAN;

  bool capturing = false;
#ifndef DS_CPU_EMU
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(st, &cs) != cudaSuccess) return ds::cuda_status("dense_fp8 capture status");
  capturing = cs != cudaStreamCaptureStatusNone;
#endif
  std::lock_guard<std::mutex> lock(g_e.mu);
  const auto shape = std::make_tuple(M, K, T, G);
  const auto sk = std::make_tuple(reinterpret_cast<uint64_t>(ws), M * G, K);
  auto gi = g_e.gemms.find(shape);
  auto si = g_e.scales.find(sk);
  if (capturing && (gi == g_e.gemms.end() || si == g_e.scales.end())) {
    std::fprintf(stderr, "[dense_fp8] run M=%lld K=%lld T=%lld once eagerly before capturing it\n", (long long)M, (long long)K, (long long)T);
    return DS_ERR_UNCAPTURED_GRAPH;
  }
  const int words = int(K / 128);
  if (si == g_e.scales.end()) {
    void* d = nullptr;
    if (cudaMalloc(&d, size_t(kx::atom_rows(M) * G * K / 32)) != cudaSuccess) return ds::cuda_status("dense_fp8 scale table");
    kx::AtomArgs a{reinterpret_cast<const uint32_t*>(ws), static_cast<uint32_t*>(d), int(M), words, int(G), 32};
    int rc = 0;
    KX_LAUNCH(rc, st, 64, 256, 1, 0, true, (a), kx::scale_atom_kernel);
    if (rc != 0) { cudaFree(d); return DS_ERR_CUDA; }
    si = g_e.scales.emplace(sk, d).first;
  }
  ds::Scratch sc{static_cast<uint8_t*>(scratch), bytes};
  uint32_t* xa = sc.take<uint32_t>(size_t(kx::atom_rows(T) * G * words));
  uint8_t* work = sc.take<uint8_t>(0);
  if (!sc.ok) { std::fprintf(stderr, "[dense_fp8] scratch: need %zu bytes, have %zu\n", sc.used, bytes); return DS_ERR_SCRATCH_TOO_SMALL; }
  const size_t room = bytes - sc.used;
  auto scale_x = [&] {
    kx::AtomArgs a{reinterpret_cast<const uint32_t*>(xs), xa, int(T), words, int(G), 1};
    const int blocks = kx::div_up(kx::div_up(int(T), 128) * words * int(G), 2 * kx::kBatch);
    int rc = 0;
    KX_LAUNCH(rc, st, blocks < 148 ? blocks : 148, 256, 1, 0, true, (a), kx::scale_atom_kernel);
    return rc == 0;
  };
  const kx::Operands o{ds::as_ptr<void>(hw->device_ptr), si->second, ds::as_ptr<void>(hx->device_ptr), xa, y, work, st};
  if (gi == g_e.gemms.end()) {
    kx::Gemm g{};
    if (!scale_x()) return DS_ERR_CUDA;
    if (!kx::best_gemm(g_e, g_t, M, K, T, G, room, o, &g)) return DS_ERR_UNSUPPORTED;
    gi = g_e.gemms.emplace(shape, g).first;
  }
  if (gi->second.workspace > room) return DS_ERR_SCRATCH_TOO_SMALL;
  if (m) g_t.start(st);
  if (!scale_x() || !kx::issue(g_e, gi->second, o)) return DS_ERR_CUDA;
  if (m) {
    const uint64_t flops = 2 * uint64_t(M * K * T * G), hbm = uint64_t(G * (M * K + T * K + 2 * T * M) + G * (T * K + M * K) / 32);
    kx::fill_metrics(m, g_t.stop_us(st), hbm, flops, double(flops) / kx::kMxfp8);
  }
  return ds::cuda_status("dense_fp8 run");
}

void teardown() {
  for (auto& kv : g_e.gemms) kx::drop_gemm(&kv.second);
  for (auto& kv : g_e.scales) cudaFree(kv.second);
  g_e.gemms.clear();
  g_e.scales.clear();
  if (g_e.lt) cublasLtDestroy(g_e.lt);
  g_e.lt = nullptr;
  g_t.destroy();
}

const DsKernelPluginVTable kVTable = {DS_KERNEL_PLUGIN_MAGIC, DS_KERNEL_ABI_VERSION, KX_KERNEL_DENSE_FP8,
                                      sizeof(DsKernelPluginVTable), "cublaslt_dense_fp8", DS_TARGET, ds_build_id, init, run, teardown};
}  // namespace

extern "C" DS_PLUGIN_EXPORT const DsKernelPluginVTable* ds_kernel_plugin_get_vtable(void) { return &kVTable; }
