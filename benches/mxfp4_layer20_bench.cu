#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <algorithm>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

using namespace cute;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA err %d at line %d: %s\n", (int)e, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
#define CUTLASS_CK(x) do { cutlass::Status _cs = (x); if (_cs != cutlass::Status::kSuccess) { fprintf(stderr, "CUTLASS err %d (%s) at line %d\n", (int)_cs, cutlassGetStatusString(_cs), __LINE__); exit(1); } } while (0)

using ElementA   = cutlass::float_e2m1_t;
using ElementSFA = cutlass::float_ue8m0_t;
using ElementB   = cutlass::float_e2m1_t;
using ElementSFB = cutlass::float_ue8m0_t;
using ElementD   = cutlass::bfloat16_t;
using ElementAcc = float;

using LayoutATag = cutlass::layout::RowMajor;
using LayoutBTag = cutlass::layout::ColumnMajor;
using LayoutDTag = cutlass::layout::RowMajor;

constexpr int AlignA = 32;
constexpr int AlignB = 32;
constexpr int AlignD = 128 / cutlass::sizeof_bits<ElementD>::value;

// 1SM 128x128x768 Cluster 1x1x1 — best for small/medium M
using Epi1Sm128 = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm103, cutlass::arch::OpClassBlockScaledTensorOp,
    Shape<_128, _128, Int<768>>, Shape<_1, _1, _1>,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAcc, ElementAcc,
    void, LayoutDTag, AlignD,
    ElementD, LayoutDTag, AlignD,
    cutlass::epilogue::NoSmemWarpSpecialized1Sm
>::CollectiveOp;

using Main1Sm128 = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm103, cutlass::arch::OpClassBlockScaledTensorOp,
    cute::tuple<ElementA, ElementSFA>, LayoutATag, AlignA,
    cute::tuple<ElementB, ElementSFB>, LayoutBTag, AlignB,
    ElementAcc,
    Shape<_128, _128, Int<768>>, Shape<_1, _1, _1>,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi1Sm128::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecialized1SmBlockScaledMxNvf4UltraVs32Sm103
>::CollectiveOp;

using Gemm1Sm128 = cutlass::gemm::device::GemmUniversalAdapter<
    cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>, Main1Sm128, Epi1Sm128>>;

// 2SM 256x256x768 Cluster 2x1x1 — best for large M
using Epi2Sm256 = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm103, cutlass::arch::OpClassBlockScaledTensorOp,
    Shape<_256, _256, Int<768>>, Shape<_2, _1, _1>,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAcc, ElementAcc,
    void, LayoutDTag, AlignD,
    ElementD, LayoutDTag, AlignD,
    cutlass::epilogue::NoSmemWarpSpecialized2Sm
>::CollectiveOp;

using Main2Sm256 = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm103, cutlass::arch::OpClassBlockScaledTensorOp,
    cute::tuple<ElementA, ElementSFA>, LayoutATag, AlignA,
    cute::tuple<ElementB, ElementSFB>, LayoutBTag, AlignB,
    ElementAcc,
    Shape<_256, _256, Int<768>>, Shape<_2, _1, _1>,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi2Sm256::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs32Sm103
>::CollectiveOp;

using Gemm2Sm256 = cutlass::gemm::device::GemmUniversalAdapter<
    cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>, Main2Sm256, Epi2Sm256>>;

static inline float decode_e2m1(uint8_t nib) {
  static constexpr float lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
  };
  return lut[nib & 0xF];
}

static inline float decode_ue8m0(uint8_t u) {
  if (u == 0xFF) return NAN;
  int exp = (int)u - 127;
  return ldexpf(1.0f, exp);
}

static inline float bf16_to_f32(uint16_t bits) {
  uint32_t u = ((uint32_t)bits) << 16;
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
}

static bool load_safetensor_slice(const std::string& path, const std::string& key, std::vector<uint8_t>& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); return false; }
  uint64_t hdr_len = 0;
  f.read(reinterpret_cast<char*>(&hdr_len), 8);
  std::string hdr(hdr_len, '\0');
  f.read(&hdr[0], hdr_len);
  std::string needle = "\"" + key + "\"";
  size_t pos = hdr.find(needle);
  if (pos == std::string::npos) { fprintf(stderr, "Key %s not found\n", key.c_str()); return false; }
  size_t doff = hdr.find("\"data_offsets\"", pos);
  size_t lb = hdr.find('[', doff);
  size_t cm = hdr.find(',', lb);
  size_t rb = hdr.find(']', cm);
  uint64_t off0 = std::stoull(hdr.substr(lb + 1, cm - lb - 1));
  uint64_t off1 = std::stoull(hdr.substr(cm + 1, rb - cm - 1));
  out.resize(off1 - off0);
  f.seekg(8 + hdr_len + off0, std::ios::beg);
  f.read(reinterpret_cast<char*>(out.data()), off1 - off0);
  return true;
}

// Closed-form index checks for Sm100 vs Sm103 scale-factor layout (SFVecSize=32, Blk_MN=128, Blk_SF=4)
static inline size_t sf_idx_sm100(int mn, int k_blk, int num_k_tiles) {
  // Shape<Shape<_32,_4>, Shape<32,_4>>, Stride<Stride<_16,_4>, Stride<_0,_1>>, tiled Step<_2,_1>
  int mn_tile = mn / 128;
  int mn_rem  = mn % 128;
  int k_tile  = k_blk / 4;
  int k_rem   = k_blk % 4;
  int tile_idx = mn_tile * num_k_tiles + k_tile;
  int r32 = mn_rem % 32;
  int r4  = mn_rem / 32;
  return (size_t)tile_idx * 512 + r32 * 16 + r4 * 4 + k_rem;
}

static inline size_t sf_idx_sm103(int mn, int k_blk, int num_k_tiles) {
  // Shape<Shape<_8,_4,_4>, Shape<32,_4>>, Stride<Stride<_16,_128,_4>, Stride<_0,_1>>, tiled Step<_2,_1>
  int mn_tile = mn / 128;
  int mn_rem  = mn % 128;
  int k_tile  = k_blk / 4;
  int k_rem   = k_blk % 4;
  int tile_idx = mn_tile * num_k_tiles + k_tile;
  int m0 = mn_rem % 8;
  int m1 = (mn_rem / 8) % 4;
  int m2 = mn_rem / 32;
  return (size_t)tile_idx * 512 + m0 * 16 + m1 * 128 + m2 * 4 + k_rem;
}

template <typename Gemm>
void bench_kernel(
    const char* name,
    int M, int N, int K,
    const std::vector<uint8_t>& h_A,
    const std::vector<uint8_t>& h_SFA_raw,
    const std::vector<uint8_t>& h_B,
    const std::vector<uint8_t>& h_SFB_raw,
    bool do_verify,
    bool print_layout_info)
{
  using Sm1xxBlkScaledConfig = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideD = typename Gemm::GemmKernel::StrideD;

  auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, {M, K, 1});
  auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, {N, K, 1});
  auto stride_D = cutlass::make_cute_packed_stride(StrideD{}, {M, N, 1});
  auto layout_SFA = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(make_shape(M, N, K, 1));
  auto layout_SFB = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(make_shape(M, N, K, 1));

  size_t sfa_bytes = size(filter_zeros(layout_SFA));
  size_t sfb_bytes = size(filter_zeros(layout_SFB));

  if (print_layout_info) {
    printf("=== Scale Factor Layout Verification (%s, N=%d, K=%d) ===\n", name, N, K);
    printf("SFVecSize = %d, layout_SFB cosize = %zu, filter_zeros size = %zu\n",
           Sm1xxBlkScaledConfig::SFVecSize, (size_t)cosize(layout_SFB), sfb_bytes);
    printf("layout_SFB = "); cute::print(layout_SFB); printf("\n");

    int num_k_tiles = (K / 32 + 3) / 4;
    int match_sm100 = 1, match_sm103 = 1;
    for (int n = 0; n < N; ++n) {
      for (int kb = 0; kb < K / 32; ++kb) {
        size_t cute_off = (size_t)layout_SFB(make_coord(n, kb * 32, 0));
        if (cute_off != sf_idx_sm100(n, kb, num_k_tiles)) match_sm100 = 0;
        if (cute_off != sf_idx_sm103(n, kb, num_k_tiles)) match_sm103 = 0;
      }
    }
    printf("Matches Sm1xxBlockScaledConfig (32x4, strides 16,4):      %s\n", match_sm100 ? "EXACT MATCH" : "NO");
    printf("Matches Sm103BlockScaledConfig (8x4x4, strides 16,128,4): %s\n", match_sm103 ? "EXACT MATCH" : "NO");
    printf("Sample offsets (n, k_blk) -> cute_off: (0,0)->%zu, (1,0)->%zu, (8,0)->%zu, (32,0)->%zu, (0,1)->%zu, (0,4)->%zu\n",
           (size_t)layout_SFB(make_coord(0,0,0)), (size_t)layout_SFB(make_coord(1,0,0)),
           (size_t)layout_SFB(make_coord(8,0,0)), (size_t)layout_SFB(make_coord(32,0,0)),
           (size_t)layout_SFB(make_coord(0,32,0)), (size_t)layout_SFB(make_coord(0,128,0)));
  }

  std::vector<uint8_t> h_SFA_packed(sfa_bytes, 0x7F);
  std::vector<uint8_t> h_SFB_packed(sfb_bytes, 0x7F);
  int K_blk = K / 32;
  for (int m = 0; m < M; ++m)
    for (int kb = 0; kb < K_blk; ++kb)
      h_SFA_packed[(size_t)layout_SFA(make_coord(m, kb * 32, 0))] = h_SFA_raw[(size_t)m * K_blk + kb];
  for (int n = 0; n < N; ++n)
    for (int kb = 0; kb < K_blk; ++kb)
      h_SFB_packed[(size_t)layout_SFB(make_coord(n, kb * 32, 0))] = h_SFB_raw[(size_t)n * K_blk + kb];

  size_t a_bytes = (size_t)M * (K / 2);
  size_t b_bytes = (size_t)N * (K / 2);
  size_t d_bytes = (size_t)M * N * sizeof(uint16_t);

  size_t one_slot_bytes = a_bytes + sfa_bytes + b_bytes + sfb_bytes + d_bytes;
  int n_slots = std::max(4, std::min(64, (int)((320ULL << 20) / std::max<size_t>(one_slot_bytes, 1)) + 1));

  uint8_t *dA = nullptr, *dB = nullptr, *dSFA = nullptr, *dSFB = nullptr;
  uint16_t *dD = nullptr;
  CK(cudaMalloc(&dA, a_bytes * n_slots));
  CK(cudaMalloc(&dSFA, sfa_bytes * n_slots));
  CK(cudaMalloc(&dB, b_bytes * n_slots));
  CK(cudaMalloc(&dSFB, sfb_bytes * n_slots));
  CK(cudaMalloc(&dD, d_bytes * n_slots));

  for (int s = 0; s < n_slots; ++s) {
    CK(cudaMemcpy(dA + s * a_bytes, h_A.data(), a_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dSFA + s * sfa_bytes, h_SFA_packed.data(), sfa_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB + s * b_bytes, h_B.data(), b_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dSFB + s * sfb_bytes, h_SFB_packed.data(), sfb_bytes, cudaMemcpyHostToDevice));
  }
  CK(cudaMemset(dD, 0, d_bytes * n_slots));

  auto make_args = [&](int slot) {
    typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {M, N, K, 1},
      {
        reinterpret_cast<ElementA*>(dA + slot * a_bytes), stride_A,
        reinterpret_cast<ElementB*>(dB + slot * b_bytes), stride_B,
        reinterpret_cast<ElementSFA*>(dSFA + slot * sfa_bytes), layout_SFA,
        reinterpret_cast<ElementSFB*>(dSFB + slot * sfb_bytes), layout_SFB
      },
      {
        {1.0f, 0.0f},
        nullptr, stride_D,
        reinterpret_cast<ElementD*>(dD + slot * (d_bytes / 2)), stride_D
      }
    };
    return args;
  };

  auto args0 = make_args(0);
  Gemm gemm;
  CUTLASS_CK(gemm.can_implement(args0));
  size_t ws_sz = Gemm::get_workspace_size(args0);
  void* ws = nullptr;
  if (ws_sz > 0) CK(cudaMalloc(&ws, ws_sz));

  if (do_verify) {
    CUTLASS_CK(gemm.initialize(args0, ws));
    CUTLASS_CK(gemm.run());
    CK(cudaDeviceSynchronize());

    std::vector<uint16_t> h_D((size_t)M * N);
    CK(cudaMemcpy(h_D.data(), dD, d_bytes, cudaMemcpyDeviceToHost));

    int check_m = std::min(M, 8);
    int check_n = std::min(N, 256);
    double max_abs = 0.0, max_rel = 0.0, dot = 0.0, nrm_g = 0.0, nrm_r = 0.0;
    float ref00 = 0.0f;
    int nan_cnt = 0;
    for (int m = 0; m < check_m; ++m) {
      for (int n = 0; n < check_n; ++n) {
        double acc = 0.0;
        for (int kb = 0; kb < K_blk; ++kb) {
          float sa = decode_ue8m0(h_SFA_raw[(size_t)m * K_blk + kb]);
          float sb = decode_ue8m0(h_SFB_raw[(size_t)n * K_blk + kb]);
          double blk_sum = 0.0;
          const uint8_t* pa = h_A.data() + (size_t)m * (K / 2) + kb * 16;
          const uint8_t* pb = h_B.data() + (size_t)n * (K / 2) + kb * 16;
          for (int i = 0; i < 16; ++i) {
            uint8_t ba = pa[i], bb = pb[i];
            blk_sum += (double)decode_e2m1(ba & 0xF) * (double)decode_e2m1(bb & 0xF);
            blk_sum += (double)decode_e2m1(ba >> 4)  * (double)decode_e2m1(bb >> 4);
          }
          acc += blk_sum * (double)sa * (double)sb;
        }
        float gpu_v = bf16_to_f32(h_D[(size_t)m * N + n]);
        float ref_v = (float)acc;
        if (m == 0 && n == 0) ref00 = ref_v;
        if (std::isnan(gpu_v) || std::isinf(gpu_v)) { nan_cnt++; continue; }
        double diff = std::abs((double)gpu_v - (double)ref_v);
        max_abs = std::max(max_abs, diff);
        if (std::abs(ref_v) > 1e-3f) max_rel = std::max(max_rel, diff / std::abs(ref_v));
        dot += (double)gpu_v * (double)ref_v;
        nrm_g += (double)gpu_v * (double)gpu_v;
        nrm_r += (double)ref_v * (double)ref_v;
      }
    }
    double cos_sim = dot / (std::sqrt(nrm_g) * std::sqrt(nrm_r) + 1e-30);
    printf("VERIFY [%s M=%d]: checked %dx%d | max_abs=%.6f | max_rel=%.6f | cos_sim=%.8f | nans=%d | gpu[0,0]=%.5f ref[0,0]=%.5f\n",
           name, M, check_m, check_n, max_abs, max_rel, cos_sim, nan_cnt,
           bf16_to_f32(h_D[0]), ref00);
  }

  std::vector<Gemm> gemms(n_slots);
  for (int s = 0; s < n_slots; ++s) {
    auto a = make_args(s);
    CUTLASS_CK(gemms[s].initialize(a, ws));
  }

  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));

  // Warm-L2 benchmark (single slot)
  for (int i = 0; i < 20; ++i) CUTLASS_CK(gemms[0].run());
  CK(cudaDeviceSynchronize());
  int iters = (M >= 4096) ? 100 : 300;
  CK(cudaEventRecord(e0));
  for (int i = 0; i < iters; ++i) CUTLASS_CK(gemms[0].run());
  CK(cudaEventRecord(e1));
  CK(cudaEventSynchronize(e1));
  float ms_warm = 0;
  CK(cudaEventElapsedTime(&ms_warm, e0, e1));
  double us_warm = (ms_warm * 1000.0) / iters;

  // Cold-HBM benchmark (rotating across >320MB slots to defeat 126MB L2)
  for (int i = 0; i < n_slots; ++i) CUTLASS_CK(gemms[i % n_slots].run());
  CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(e0));
  for (int i = 0; i < iters; ++i) CUTLASS_CK(gemms[i % n_slots].run());
  CK(cudaEventRecord(e1));
  CK(cudaEventSynchronize(e1));
  float ms_cold = 0;
  CK(cudaEventElapsedTime(&ms_cold, e0, e1));
  double us_cold = (ms_cold * 1000.0) / iters;

  double logical_bytes = (double)a_bytes + (double)M * K_blk + (double)b_bytes + (double)N * K_blk + (double)d_bytes;
  double flops = 2.0 * (double)M * (double)N * (double)K;
  double tflops_warm = flops / (us_warm * 1e-6) / 1e12;
  double tflops_cold = flops / (us_cold * 1e-6) / 1e12;
  double tbs_warm = logical_bytes / (us_warm * 1e-6) / 1e12;
  double tbs_cold = logical_bytes / (us_cold * 1e-6) / 1e12;
  constexpr double HBM_PEAK = 6.574;

  printf("%-10s M=%-4d | COLD(HBM): %7.2f us | %7.1f TFLOPS | %5.3f TB/s (%5.1f%%) | WARM(L2): %7.2f us | %7.1f TFLOPS | %5.3f TB/s (bytes=%.2fMB slots=%d)\n",
         name, M, us_cold, tflops_cold, tbs_cold, 100.0 * tbs_cold / HBM_PEAK,
         us_warm, tflops_warm, tbs_warm, logical_bytes / 1e6, n_slots);

  CK(cudaEventDestroy(e0));
  CK(cudaEventDestroy(e1));
  if (ws) cudaFree(ws);
  cudaFree(dA); cudaFree(dSFA); cudaFree(dB); cudaFree(dSFB); cudaFree(dD);
}

int main() {
  CK(cudaSetDevice(0));
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU 0: %s (sm_%d%d, %d SMs, L2=%.1f MB)\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0));

  const std::string shard = "/data/models/DeepSeek-V4.1-Flash-1214/model-00023-of-00048.safetensors";
  std::vector<uint8_t> h_B, h_SFB_raw;
  if (!load_safetensor_slice(shard, "layers.20.ffn.experts.0.w1.weight", h_B)) return 1;
  if (!load_safetensor_slice(shard, "layers.20.ffn.experts.0.w1.scale", h_SFB_raw)) return 1;

  const int N = 2304, K = 5120, K_blk = K / 32;
  printf("Loaded REAL layers.20.ffn.experts.0.w1: weight=%zu bytes (expect %d), scale=%zu bytes (expect %d)\n",
         h_B.size(), N * (K / 2), h_SFB_raw.size(), N * K_blk);
  uint8_t smin = 255, smax = 0; int zero_s = 0, nan_s = 0;
  for (uint8_t v : h_SFB_raw) { smin = std::min(smin, v); smax = std::max(smax, v); if (v == 0) zero_s++; if (v == 0xFF) nan_s++; }
  printf("Real w1.scale UE8M0 stats: min=%u (2^%d), max=%u (2^%d), zeros=%d, nans=%d\n",
         smin, (int)smin - 127, smax, (int)smax - 127, zero_s, nan_s);

  std::vector<int> Ms = {1, 8, 32, 64, 256, 1024, 4096};
  std::vector<uint8_t> h_A_all((size_t)4096 * (K / 2));
  std::vector<uint8_t> h_SFA_all((size_t)4096 * K_blk);
  uint64_t rng = 0x123456789ABCDEF0ULL;
  auto next_u8 = [&]() -> uint8_t {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return (uint8_t)((rng * 2685821657736338717ULL) >> 56);
  };
  for (auto& b : h_A_all) b = next_u8();
  for (auto& s : h_SFA_all) s = (uint8_t)(124 + (next_u8() % 7));

  printf("\n--- 1SM 128x128x768 Cluster 1x1x1 (KernelTmaWarpSpecialized1SmBlockScaledMxNvf4UltraVs32Sm103) ---\n");
  for (int M : Ms) {
    std::vector<uint8_t> h_A(h_A_all.begin(), h_A_all.begin() + (size_t)M * (K / 2));
    std::vector<uint8_t> h_SFA(h_SFA_all.begin(), h_SFA_all.begin() + (size_t)M * K_blk);
    bench_kernel<Gemm1Sm128>("1SM_128", M, N, K, h_A, h_SFA, h_B, h_SFB_raw, (M == 8), (M == 1));
  }

  printf("\n--- 2SM 256x256x768 Cluster 2x1x1 (KernelTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs32Sm103) ---\n");
  for (int M : Ms) {
    std::vector<uint8_t> h_A(h_A_all.begin(), h_A_all.begin() + (size_t)M * (K / 2));
    std::vector<uint8_t> h_SFA(h_SFA_all.begin(), h_SFA_all.begin() + (size_t)M * K_blk);
    bench_kernel<Gemm2Sm256>("2SM_256", M, N, K, h_A, h_SFA, h_B, h_SFB_raw, (M == 8), false);
  }
  return 0;
}
