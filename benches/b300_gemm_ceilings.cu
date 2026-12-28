#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <string>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
#define LT(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLASLt %s:%d status=%d\n", __FILE__, __LINE__, (int)s); return {-1.0, -1.0}; } } while (0)

struct Res { double us; double tflops; };

static size_t round_up(size_t x, size_t a) { return ((x + a - 1) / a) * a; }

static Res bench_gemm(cublasLtHandle_t lt, void* ws, size_t ws_sz,
                      const char* kind, int M, int N, int K) {
  cudaDataType_t typeA, typeB, typeD;
  bool use_vec32_ue8m0 = false;
  bool use_scalar_scale = false;
  double elem_bytes = 2.0;

  if (std::string(kind) == "BF16") {
    typeA = typeB = typeD = CUDA_R_16BF; elem_bytes = 2.0;
  } else if (std::string(kind) == "FP8_E4M3") {
    typeA = typeB = CUDA_R_8F_E4M3; typeD = CUDA_R_16BF; elem_bytes = 1.0; use_scalar_scale = true;
  } else if (std::string(kind) == "MXFP8") {
    typeA = typeB = CUDA_R_8F_E4M3; typeD = CUDA_R_16BF; elem_bytes = 1.0; use_vec32_ue8m0 = true;
  } else { // MXFP4
    typeA = typeB = CUDA_R_4F_E2M1; typeD = CUDA_R_16BF; elem_bytes = 0.5; use_vec32_ue8m0 = true;
  }

  // Column-major TN: op(A)[M,K] = A^T where A is [K,M]; op(B)[K,N] = B where B is [K,N]; D is [M,N]
  size_t szA = (size_t)((double)K * M * elem_bytes);
  size_t szB = (size_t)((double)K * N * elem_bytes);
  size_t szD = (size_t)M * N * 2;
  void *dA = nullptr, *dB = nullptr, *dD = nullptr;
  CK(cudaMalloc(&dA, szA)); CK(cudaMalloc(&dB, szB)); CK(cudaMalloc(&dD, szD));
  CK(cudaMemset(dA, 0x22, szA)); CK(cudaMemset(dB, 0x22, szB)); CK(cudaMemset(dD, 0, szD));

  void *dScaleA = nullptr, *dScaleB = nullptr;
  if (use_vec32_ue8m0) {
    size_t sA = round_up(M, 128) * round_up((K + 31) / 32, 4) + 4096;
    size_t sB = round_up(N, 128) * round_up((K + 31) / 32, 4) + 4096;
    CK(cudaMalloc(&dScaleA, sA)); CK(cudaMalloc(&dScaleB, sB));
    CK(cudaMemset(dScaleA, 0x7f, sA)); CK(cudaMemset(dScaleB, 0x7f, sB));
  } else if (use_scalar_scale) {
    float one = 1.0f;
    CK(cudaMalloc(&dScaleA, sizeof(float))); CK(cudaMalloc(&dScaleB, sizeof(float)));
    CK(cudaMemcpy(dScaleA, &one, sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dScaleB, &one, sizeof(float), cudaMemcpyHostToDevice));
  }

  cublasLtMatmulDesc_t desc = nullptr;
  LT(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
  LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
  LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

  if (use_vec32_ue8m0) {
    cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)));
    LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)));
    LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dScaleA, sizeof(dScaleA)));
    LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dScaleB, sizeof(dScaleB)));
  } else if (use_scalar_scale) {
    LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dScaleA, sizeof(dScaleA)));
    LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dScaleB, sizeof(dScaleB)));
  }

  cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layD = nullptr;
  LT(cublasLtMatrixLayoutCreate(&layA, typeA, K, M, K));
  LT(cublasLtMatrixLayoutCreate(&layB, typeB, K, N, K));
  LT(cublasLtMatrixLayoutCreate(&layD, typeD, M, N, M));

  cublasLtMatmulPreference_t pref = nullptr;
  LT(cublasLtMatmulPreferenceCreate(&pref));
  LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz)));

  const int req = 16;
  cublasLtMatmulHeuristicResult_t heur[req];
  int found = 0;
  cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layD, layD, pref, req, heur, &found);
  if (hs != CUBLAS_STATUS_SUCCESS || found == 0) {
    fprintf(stderr, "No algo for %s M=%d N=%d K=%d (hs=%d found=%d)\n", kind, M, N, K, (int)hs, found);
    cudaFree(dA); cudaFree(dB); cudaFree(dD); if (dScaleA) cudaFree(dScaleA); if (dScaleB) cudaFree(dScaleB);
    cublasLtMatmulPreferenceDestroy(pref); cublasLtMatrixLayoutDestroy(layA); cublasLtMatrixLayoutDestroy(layB); cublasLtMatrixLayoutDestroy(layD); cublasLtMatmulDescDestroy(desc);
    return {-1.0, -1.0};
  }

  float alpha = 1.0f, beta = 0.0f;
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

  double best_us = 1e30;
  int best_idx = -1;
  for (int a = 0; a < found; ++a) {
    if (heur[a].state != CUBLAS_STATUS_SUCCESS) continue;
    // Quick 3 warmup + 10 timing to pick best algo
    cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
    for (int i = 0; i < 3; ++i) {
      st = cublasLtMatmul(lt, desc, &alpha, dA, layA, dB, layB, &beta, dD, layD, dD, layD, &heur[a].algo, ws, ws_sz, 0);
      if (st != CUBLAS_STATUS_SUCCESS) break;
    }
    if (st != CUBLAS_STATUS_SUCCESS) continue;
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(e0));
    for (int i = 0; i < 10; ++i)
      cublasLtMatmul(lt, desc, &alpha, dA, layA, dB, layB, &beta, dD, layD, dD, layD, &heur[a].algo, ws, ws_sz, 0);
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
    double us = (ms * 1000.0) / 10.0;
    if (us < best_us) { best_us = us; best_idx = a; }
  }

  double final_us = -1.0, tflops = -1.0;
  if (best_idx >= 0) {
    const int iters = (M >= 4096) ? 40 : 100;
    for (int i = 0; i < 10; ++i)
      cublasLtMatmul(lt, desc, &alpha, dA, layA, dB, layB, &beta, dD, layD, dD, layD, &heur[best_idx].algo, ws, ws_sz, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i)
      cublasLtMatmul(lt, desc, &alpha, dA, layA, dB, layB, &beta, dD, layD, dD, layD, &heur[best_idx].algo, ws, ws_sz, 0);
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
    final_us = (ms * 1000.0) / iters;
    tflops = (2.0 * (double)M * (double)N * (double)K) / (final_us * 1e-6) / 1e12;
  }

  CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(layA); cublasLtMatrixLayoutDestroy(layB); cublasLtMatrixLayoutDestroy(layD);
  cublasLtMatmulDescDestroy(desc);
  CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dD));
  if (dScaleA) CK(cudaFree(dScaleA));
  if (dScaleB) CK(cudaFree(dScaleB));
  return {final_us, tflops};
}

int main() {
  CK(cudaSetDevice(0));
  cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
  printf("GPU0: %s (cc %d.%d, SMs=%d)\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount);

  cublasLtHandle_t lt = nullptr;
  cublasLtCreate(&lt);
  size_t ws_sz = 64ULL << 20;
  void* ws = nullptr; CK(cudaMalloc(&ws, ws_sz));

  struct Case { const char* label; const char* kind; int M, N, K; };
  std::vector<Case> cases = {
    {"dense_prefill_8k", "BF16",     8192, 5120, 5120},
    {"dense_prefill_8k", "FP8_E4M3", 8192, 5120, 5120},
    {"dense_prefill_8k", "MXFP8",    8192, 5120, 5120},
    {"dense_prefill_8k", "MXFP4",    8192, 5120, 5120},
    {"peak_16k_sq",      "FP8_E4M3", 16384, 8192, 8192},
    {"peak_16k_sq",      "MXFP4",    16384, 8192, 8192},
    {"attn_wqb_8k",      "FP8_E4M3", 8192, 32768, 1280},
    {"attn_wqb_8k",      "MXFP8",    8192, 32768, 1280},
    {"moe_w1_m128",      "MXFP4",     128, 2304, 5120},
    {"moe_w1_m256",      "MXFP4",     256, 2304, 5120},
    {"moe_w1_m512",      "MXFP4",     512, 2304, 5120},
    {"moe_w1_m1024",     "MXFP4",    1024, 2304, 5120},
    {"moe_w1_m8192",     "MXFP4",    8192, 2304, 5120},
    {"moe_w2_m256",      "MXFP4",     256, 5120, 2304},
    {"moe_w2_m1024",     "MXFP4",    1024, 5120, 2304},
    {"moe_w1_m256",      "FP8_E4M3",  256, 2304, 5120},
    {"moe_w1_m1024",     "FP8_E4M3", 1024, 2304, 5120},
    {"decode_dense_m64", "FP8_E4M3",   64, 5120, 5120},
    {"decode_moe_m64",   "MXFP4",      64, 2304, 5120}
  };

  FILE* jf = fopen("/data/bench/b300_gemm_ceilings.json", "w");
  fprintf(jf, "[\n");
  for (size_t i = 0; i < cases.size(); ++i) {
    auto& c = cases[i];
    Res r = bench_gemm(lt, ws, ws_sz, c.kind, c.M, c.N, c.K);
    printf("%-18s %-8s M=%-5d N=%-5d K=%-5d -> %8.2f us | %8.1f TFLOPS\n",
           c.label, c.kind, c.M, c.N, c.K, r.us, r.tflops);
    fprintf(jf, "  {\"label\":\"%s\",\"dtype\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,\"us\":%.3f,\"tflops\":%.2f}%s\n",
            c.label, c.kind, c.M, c.N, c.K, r.us, r.tflops, (i + 1 < cases.size() ? "," : ""));
  }
  fprintf(jf, "]\n");
  fclose(jf);

  CK(cudaFree(ws));
  cublasLtDestroy(lt);
  return 0;
}

