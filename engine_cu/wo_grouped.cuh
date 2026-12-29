// Decode has only a handful of rows per rank. Give all eight independent
// output groups to the same grid instead of launching eight narrow GEMMs.
// Reuse the MXFP8 weights packed for cuBLASLt, including their lane order.
#pragma once

namespace kx {
constexpr int WoK = 8 * ds::HD;
struct WoArgs {
  TensorMap w, x;
  const uint8_t *ws, *xs;
  ds::bf16* out;
  int m;
};

__global__ void wo_scales(const uint32_t* in, uint32_t* out, int m) {
  constexpr int words = WoK / 128;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= m * ds::OGROUPS * words) return;
  const int row = t / words;
  const int block = (row / m) * ((m + 127) / 128) + (row % m) / 128;
  out[(block * words + t % words) * 128 + tc::sf_atom_word(row % m % 128) / 4] = in[t];
}

template<int N>
__global__ void wo_kernel(const __grid_constant__ WoArgs a) {
  constexpr int stage = (128 + N) * 128 + 1024, stages = 224 * 1024 / stage;
  constexpr int cols = N <= 32 ? 64 : N <= 64 ? 128 : 256;
  constexpr int nk = WoK / 128, sa = (128 + N) * 128;
  const int id = tid(), warp = id >> 5, tile = cta_id(), group = tile / (ds::OLORA / 128);
  const int start = blockIdx.y * 128;
  const int block = group * gridDim.y + blockIdx.y;
  auto* sm = smem_base();
  auto* full = reinterpret_cast<uint64_t*>(sm + stages * stage);
  auto* empty = full + stages;
  auto* done = empty + stages;
  auto* tm = reinterpret_cast<uint32_t*>(done + 1);
  if (id == 0) {
    for (int i = 0; i < stages; ++i) {
      bar_init(&full[i], 1);
      bar_init(&empty[i], 1);
    }
    bar_init(done, 1);
    bar_init_done();
  }
  if (warp == 5) tmem_alloc(tm, cols);
  tc::fence_before();
  sync_cta();
  tc::fence_after();
  const uint32_t base = *tm;
  if (id == 128) {
    for (int k = 0; k < nk; ++k) {
      const int b = k % stages;
      if (k >= stages) bar_wait(&empty[b], k / stages - 1);
      auto* q = sm + b * stage;
      bar_expect(&full[b], stage);
      tma_2d(q, &a.w, &full[b], k * 128, tile * 128, true);
      tma_2d(q + 128 * 128, &a.x, &full[b], k * 128, group * a.m + start);
      bulk_copy(q + sa, a.ws + (tile * nk + k) * 512, 512, &full[b]);
      bulk_copy(q + sa + 512, a.xs + (block * nk + k) * 512, 512, &full[b]);
    }
  } else if (id == 160) {
    for (int k = 0; k < nk; ++k) {
      const int b = k % stages;
      auto* q = sm + b * stage;
      bar_wait(&full[b], k / stages);
      sf_to_tmem(base + N, q + sa);
      sf_to_tmem(base + N + 4, q + sa + 512);
#pragma unroll
      for (int c = 0; c < 4; ++c)
        mma_mxf8(base, tc::smem_desc(smem_u32(q) + c * 32, 0, 1024, tc::kSw128),
                 tc::smem_desc(smem_u32(q + 128 * 128) + c * 32, 0, 1024, tc::kSw128),
                 tc::idesc_scaled(tc::kMxE4M3, 128, N, c), base + N, base + N + 4, (k | c) != 0);
      commit(&empty[b]);
    }
    commit(done);
  } else if (id < 128) {
    bar_wait(done, 0);
    tc::fence_after();
    for (int j = 0; j < N && start + j < a.m; j += 16) {
      float v[16];
      tmem_ld16((uint32_t(warp * 32) << 16) + base + j, v);
#pragma unroll
      for (int i = 0; i < 16; ++i) if (start + j + i < a.m)
        a.out[(start + j + i) * ds::OGROUPS * ds::OLORA + tile * 128 + id] = bf16_enc(v[i]);
    }
  }
  tc::fence_before();
  sync_cta();
  tc::fence_after();
  if (warp == 5) tmem_dealloc(base, cols);
}

template<int N>
static void launch_wo(ds::Rank& R, const void* w, const void* ws, uint32_t* xs, int m) {
  constexpr int bytes = 225 * 1024;
  constexpr int rows = ds::OGROUPS * ds::OLORA;
  WoArgs a{make_map(w, WoK, rows, WoK, 128, 128, kMapU8),
           make_map(R.ao, WoK, m * ds::OGROUPS, WoK, 128, N, kMapU8),
           static_cast<const uint8_t*>(ws), reinterpret_cast<uint8_t*>(xs), R.o1, m};
  CK(cudaFuncSetAttribute(wo_kernel<N>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  wo_kernel<N><<<dim3(rows / 128, (m + 127) / 128), 192, bytes, R.s>>>(a);
  DS_LAUNCHED();
}
}  // namespace kx

void ds::grouped_wo(Rank& R, const void* w, const void* ws, uint32_t* xs, int m) {
  constexpr int words = kx::WoK / 128;
  kx::wo_scales<<<(m * OGROUPS * words + 255) / 256, 256, 0, R.s>>>(
      reinterpret_cast<const uint32_t*>(R.sao), xs, m);
  DS_LAUNCHED();
  if (m <= 16) kx::launch_wo<16>(R, w, ws, xs, m);
  else if (m <= 32) kx::launch_wo<32>(R, w, ws, xs, m);
  else if (m <= 64) kx::launch_wo<64>(R, w, ws, xs, m);
  else kx::launch_wo<128>(R, w, ws, xs, m);
}
