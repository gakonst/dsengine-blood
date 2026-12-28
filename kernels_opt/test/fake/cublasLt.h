// A CPU stand-in for the part of cuBLASLt that cublaslt_dense_fp8.cu uses: a slow MXFP8 matmul with the documented
// column-major and VEC32_UE8M0 conventions. For the emulator build only; it checks how the plugin describes its matrices.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
typedef int cublasStatus_t;
enum { CUBLAS_STATUS_SUCCESS = 0, CUBLAS_STATUS_INVALID_VALUE = 7 };
enum { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUBLAS_COMPUTE_32F = 68, CUDA_R_32F = 0, CUDA_R_16BF = 14, CUDA_R_8F_E4M3 = 28 };
enum { CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 = 2, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1 };
enum { CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 5, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET = 6 };
enum cublasLtMatmulDescAttributes_t {
  CUBLASLT_MATMUL_DESC_TRANSA = 3, CUBLASLT_MATMUL_DESC_TRANSB = 4, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER = 17,
  CUBLASLT_MATMUL_DESC_B_SCALE_POINTER = 18, CUBLASLT_MATMUL_DESC_A_SCALE_MODE = 31, CUBLASLT_MATMUL_DESC_B_SCALE_MODE = 32
};
struct FakeLayout { int type; uint64_t rows, cols; int64_t ld, stride; int32_t batch; };
struct FakeOp { int32_t ta, tb, ma, mb; const uint8_t *sa, *sb; };
typedef FakeLayout* cublasLtMatrixLayout_t;
typedef FakeOp* cublasLtMatmulDesc_t;
typedef int* cublasLtHandle_t;
typedef int* cublasLtMatmulPreference_t;
struct cublasLtMatmulAlgo_t { int id; };
struct cublasLtMatmulHeuristicResult_t { cublasLtMatmulAlgo_t algo; size_t workspaceSize; };
inline int cublasLtCreate(cublasLtHandle_t* h) { *h = new int(0); return 0; }
inline int cublasLtDestroy(cublasLtHandle_t h) { delete h; return 0; }
inline int cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t* l, int t, uint64_t r, uint64_t c, int64_t ld) { *l = new FakeLayout{t, r, c, ld, 0, 1}; return 0; }
inline int cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t l) { delete l; return 0; }
inline int cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t l, int a, const void* v, size_t) {
  if (a == CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT) std::memcpy(&l->batch, v, 4); else std::memcpy(&l->stride, v, 8);
  return 0;
}
inline int cublasLtMatmulDescCreate(cublasLtMatmulDesc_t* d, int, int) { *d = new FakeOp{0, 0, 0, 0, nullptr, nullptr}; return 0; }
inline int cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t d) { delete d; return 0; }
inline int cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t d, cublasLtMatmulDescAttributes_t a, const void* v, size_t n) {
  void* to = a == CUBLASLT_MATMUL_DESC_TRANSA ? static_cast<void*>(&d->ta) : a == CUBLASLT_MATMUL_DESC_TRANSB ? static_cast<void*>(&d->tb)
           : a == CUBLASLT_MATMUL_DESC_A_SCALE_MODE ? static_cast<void*>(&d->ma) : a == CUBLASLT_MATMUL_DESC_B_SCALE_MODE ? static_cast<void*>(&d->mb)
           : a == CUBLASLT_MATMUL_DESC_A_SCALE_POINTER ? static_cast<void*>(&d->sa) : static_cast<void*>(&d->sb);
  std::memcpy(to, v, n);
  return 0;
}
inline int cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t* p) { *p = new int(0); return 0; }
inline int cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t p) { delete p; return 0; }
inline int cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t, int, const void*, size_t) { return 0; }
inline int cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                                          cublasLtMatrixLayout_t, cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t* r, int* n) {
  r->algo.id = ++*h; r->workspaceSize = 0; *n = 1;
  return 0;
}
inline float fake_e4m3(uint8_t c) {
  const int e = (c >> 3) & 15, m = c & 7;
  const float v = e ? std::ldexp(1.0f + float(m) / 8, e - 7) : std::ldexp(float(m) / 8, -6);
  return c & 0x80 ? -v : v;
}
// D = op(A) op(B), op(A) = A^T, op(B) = B, all column-major; one scale byte per 32 elements down each column.
inline int cublasLtMatmul(cublasLtHandle_t, cublasLtMatmulDesc_t d, const float* alpha, const void* A, cublasLtMatrixLayout_t la, const void* B,
                          cublasLtMatrixLayout_t lb, const float*, const void*, cublasLtMatrixLayout_t, void* D, cublasLtMatrixLayout_t ld,
                          const cublasLtMatmulAlgo_t*, void*, size_t, void*) {
  if (d->ta != CUBLAS_OP_T || d->tb != CUBLAS_OP_N || d->ma != 2 || d->mb != 2 || !d->sa || !d->sb || la->rows != lb->rows ||
      la->ld != int64_t(la->rows) || ld->rows != la->cols || ld->cols != lb->cols || ld->type != CUDA_R_16BF) return CUBLAS_STATUS_INVALID_VALUE;
  const uint8_t *a = static_cast<const uint8_t*>(A), *b = static_cast<const uint8_t*>(B);
  for (int g = 0; g < la->batch; ++g)
    for (uint64_t j = 0; j < lb->cols; ++j)
      for (uint64_t i = 0; i < la->cols; ++i) {
        float s = 0;
        for (uint64_t k = 0; k < la->rows; ++k) {
          const uint64_t pa = uint64_t(g * la->stride) + i * uint64_t(la->ld) + k, pb = uint64_t(g * lb->stride) + j * uint64_t(lb->ld) + k;
          s += fake_e4m3(a[pa]) * std::ldexp(1.0f, int(d->sa[pa / 32]) - 127) * (fake_e4m3(b[pb]) * std::ldexp(1.0f, int(d->sb[pb / 32]) - 127));
        }
        s *= *alpha;
        uint32_t u;
        std::memcpy(&u, &s, 4);
        static_cast<uint16_t*>(D)[uint64_t(g * ld->stride) + j * uint64_t(ld->ld) + i] = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
      }
  return 0;
}
