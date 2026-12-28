// cublaslt_dense_fp8.cu: the dense FP8 projections (wq_a, wq_b, wkv, wo_a, wo_b, shared experts) on cuBLASLt's MXFP8 GEMM.
//
//   y[t, m] = sum_k x8[t, k] * w8[m, k]        x8: E4M3, UE8M0 per 1 x 32; w8: E4M3, UE8M0 per 32 x 32; y: BF16
//
// cuBLASLt already reaches the dense FP8 peak of the chip, so this plugin only has to keep out of its way:
//   - one GEMM per run(), selected by the KX_IO_DENSE_* handles; the matrices keep their row-major layout, which is
//     cuBLASLt's column-major [K, M] and [K, T], so nothing is transposed;
//   - the algorithm search is done once per (M, K, T, groups) and cached;
//   - the checkpoint has one weight scale per 32 x 32 block, cuBLASLt wants one per 1 x 32: the rows are repeated once
//     per weight tensor and kept (5 MB per layer);
//   - workspace comes from the scratch argument, so cublasLtMatmul can be captured into a CUDA graph. Everything that may
//     not happen during capture is done by the first eager run with the same weight and shape. A capture without it
//     returns DS_ERR_UNCAPTURED_GRAPH instead of recording a graph that reads an empty scale table.
//
// wo_a is block-diagonal over 8 head groups. With KX_IO_DENSE_GROUPS bound (byte_size = groups) x8 and y are group-major,
// [groups, T, K] and [groups, T, M], the weight is [groups * M, K], and the call is one batched GEMM.
#include <cublasLt.h>
#include <map>
#include <mutex>
#include <tuple>
#include "kx.cuh"
#include "kx_io.h"

namespace kx {

struct ExpandArgs { const uint32_t* src; uint32_t* dst; int rows, words; };  // words = scale bytes per row / 4
__global__ void expand_scale_kernel(const __grid_constant__ ExpandArgs a) {
  const int64_t n = int64_t(a.rows) * a.words;
  for (int64_t i = int64_t(cta_id()) * nthreads() + tid(); i < n; i += int64_t(num_ctas()) * nthreads())
    a.dst[i] = a.src[(i / a.words) / 32 * a.words + i % a.words];
}

struct Gemm {
  cublasLtMatrixLayout_t w, x, y;
  cublasLtMatmulDesc_t op;
  cublasLtMatmulAlgo_t algo;
  size_t workspace;
};
struct Engine {
  std::mutex mu;
  cublasLtHandle_t lt = nullptr;
  std::map<std::tuple<int64_t, int64_t, int64_t, int64_t>, Gemm> gemms;
  // (checkpoint scale pointer, rows, K) -> one scale row per weight row. Keyed by address because the ABI keeps weights in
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

inline bool plan_gemm(Engine& e, int64_t M, int64_t K, int64_t T, int64_t G, size_t max_workspace, Gemm* g) {
  bool ok = lt_ok(cublasLtMatrixLayoutCreate(&g->w, CUDA_R_8F_E4M3, uint64_t(K), uint64_t(M), K), "layout w") &&
            lt_ok(cublasLtMatrixLayoutCreate(&g->x, CUDA_R_8F_E4M3, uint64_t(K), uint64_t(T), K), "layout x") &&
            lt_ok(cublasLtMatrixLayoutCreate(&g->y, CUDA_R_16BF, uint64_t(M), uint64_t(T), M), "layout y") &&
            lt_ok(cublasLtMatmulDescCreate(&g->op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "matmul descriptor");
  if (!ok) return false;
  if (G > 1) {
    const int32_t n = int32_t(G);
    const std::pair<cublasLtMatrixLayout_t, int64_t> all[3] = {{g->w, K * M}, {g->x, K * T}, {g->y, M * T}};
    for (const auto& l : all)
      ok = ok && lt_ok(cublasLtMatrixLayoutSetAttribute(l.first, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &n, sizeof n), "batch count") &&
           lt_ok(cublasLtMatrixLayoutSetAttribute(l.first, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &l.second, sizeof l.second), "batch stride");
  }
  const int32_t vec32 = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
  ok = ok && set(g->op, CUBLASLT_MATMUL_DESC_TRANSA, int32_t(CUBLAS_OP_T), "transa") && set(g->op, CUBLASLT_MATMUL_DESC_TRANSB, int32_t(CUBLAS_OP_N), "transb") &&
       set(g->op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, vec32, "a scale mode") && set(g->op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, vec32, "b scale mode");
  cublasLtMatmulPreference_t pref = nullptr;
  cublasLtMatmulHeuristicResult_t best{};
  int found = 0;
  const uint64_t ws = max_workspace;
  ok = ok && lt_ok(cublasLtMatmulPreferenceCreate(&pref), "preference") &&
       lt_ok(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws), "workspace limit") &&
       lt_ok(cublasLtMatmulAlgoGetHeuristic(e.lt, g->op, g->w, g->x, g->y, g->y, pref, 1, &best, &found), "algorithm search");
  if (pref) cublasLtMatmulPreferenceDestroy(pref);
  if (!ok || found < 1) { std::fprintf(stderr, "[dense_fp8] no algorithm for M=%lld K=%lld T=%lld x%lld\n", (long long)M, (long long)K, (long long)T, (long long)G); return false; }
  g->algo = best.algo;
  g->workspace = best.workspaceSize;
  return true;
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
  if (gi == g_e.gemms.end()) {
    kx::Gemm g{};
    if (!kx::plan_gemm(g_e, M, K, T, G, bytes > 256 ? bytes - 256 : 0, &g)) return DS_ERR_UNSUPPORTED;
    gi = g_e.gemms.emplace(shape, g).first;
  }
  if (si == g_e.scales.end()) {
    void* d = nullptr;
    if (cudaMalloc(&d, size_t(M * G * K / 32)) != cudaSuccess) return ds::cuda_status("dense_fp8 scale table");
    kx::ExpandArgs a{reinterpret_cast<const uint32_t*>(ws), static_cast<uint32_t*>(d), int(M * G), int(K / 128)};
    int rc = 0;
    KX_LAUNCH(rc, st, 64, 256, 1, 0, false, (a), kx::expand_scale_kernel);
    if (rc != 0) { cudaFree(d); return DS_ERR_CUDA; }
    si = g_e.scales.emplace(sk, d).first;
  }
  const kx::Gemm& g = gi->second;
  void* work = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(scratch) + 255) & ~uintptr_t(255));
  if (g.workspace + 256 > bytes && g.workspace > 0) return DS_ERR_SCRATCH_TOO_SMALL;
  const void *ps = si->second, *px = xs;
  if (!kx::set(g.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, ps, "a scale") || !kx::set(g.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, px, "b scale")) return DS_ERR_CUDA;
  if (m) g_t.start(st);
  const float one = 1.0f, zero = 0.0f;
  if (!kx::lt_ok(cublasLtMatmul(g_e.lt, g.op, &one, ds::as_ptr<void>(hw->device_ptr), g.w, ds::as_ptr<void>(hx->device_ptr), g.x, &zero, y, g.y,
                                y, g.y, &g.algo, work, g.workspace, st), "cublasLtMatmul"))
    return DS_ERR_CUDA;
  if (m) {
    const uint64_t flops = 2 * uint64_t(M * K * T * G), hbm = uint64_t(G * (M * K + T * K + 2 * T * M) + G * (T * K + M * K) / 32);
    kx::fill_metrics(m, g_t.stop_us(st), hbm, flops, double(flops) / kx::kMxfp8);
  }
  return ds::cuda_status("dense_fp8 run");
}

void teardown() {
  for (auto& kv : g_e.gemms) {
    cublasLtMatrixLayoutDestroy(kv.second.w);
    cublasLtMatrixLayoutDestroy(kv.second.x);
    cublasLtMatrixLayoutDestroy(kv.second.y);
    cublasLtMatmulDescDestroy(kv.second.op);
  }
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
