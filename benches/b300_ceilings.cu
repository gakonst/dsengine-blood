#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

__global__ void copy_u4(const uint4* __restrict__ s, uint4* __restrict__ d, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) d[i] = s[i];
}

static double load_mmap_h2d(const char** paths, int nf, void* d_dst, size_t chunk) {
  void* h[2]; cudaStream_t st[2];
  for (int i = 0; i < 2; ++i) { CK(cudaHostAlloc(&h[i], chunk, 0)); CK(cudaStreamCreate(&st[i])); }
  auto t0 = std::chrono::steady_clock::now();
  size_t doff = 0; int b = 0;
  for (int f = 0; f < nf; ++f) {
    int fd = open(paths[f], O_RDONLY); struct stat sb; fstat(fd, &sb);
    size_t sz = (size_t)sb.st_size;
    void* p = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    madvise(p, sz, MADV_SEQUENTIAL);
    for (size_t off = 0; off < sz; off += chunk) {
      size_t len = (sz - off < chunk) ? (sz - off) : chunk;
      CK(cudaStreamSynchronize(st[b]));
      memcpy(h[b], (const char*)p + off, len);
      CK(cudaMemcpyAsync((char*)d_dst + doff, h[b], len, cudaMemcpyHostToDevice, st[b]));
      doff += len; b ^= 1;
    }
    munmap(p, sz); close(fd);
  }
  CK(cudaStreamSynchronize(st[0])); CK(cudaStreamSynchronize(st[1]));
  auto t1 = std::chrono::steady_clock::now();
  for (int i = 0; i < 2; ++i) { CK(cudaFreeHost(h[i])); CK(cudaStreamDestroy(st[i])); }
  return std::chrono::duration<double>(t1 - t0).count();
}

static void bench_p2p(int sdev, int ddev, size_t bytes, double* ce_gbps, double* sm_gbps) {
  CK(cudaSetDevice(sdev)); cudaDeviceEnablePeerAccess(ddev, 0);
  void *ds = nullptr, *dd = nullptr; CK(cudaMalloc(&ds, bytes)); CK(cudaMemset(ds, 1, bytes));
  CK(cudaSetDevice(ddev)); cudaDeviceEnablePeerAccess(sdev, 0); CK(cudaMalloc(&dd, bytes));
  CK(cudaSetDevice(sdev));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  const int iters = 20;
  for (int i = 0; i < 5; ++i) CK(cudaMemcpyPeerAsync(dd, ddev, ds, sdev, bytes, 0));
  CK(cudaDeviceSynchronize()); CK(cudaEventRecord(e0));
  for (int i = 0; i < iters; ++i) CK(cudaMemcpyPeerAsync(dd, ddev, ds, sdev, bytes, 0));
  CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
  float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
  *ce_gbps = ((double)bytes * iters) / (ms * 1e-3) / 1e9;
  size_t n = bytes / sizeof(uint4);
  for (int i = 0; i < 5; ++i) copy_u4<<<2048, 256>>>((const uint4*)ds, (uint4*)dd, n);
  CK(cudaDeviceSynchronize()); CK(cudaEventRecord(e0));
  for (int i = 0; i < iters; ++i) copy_u4<<<2048, 256>>>((const uint4*)ds, (uint4*)dd, n);
  CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
  CK(cudaEventElapsedTime(&ms, e0, e1));
  *sm_gbps = ((double)bytes * iters) / (ms * 1e-3) / 1e9;
  CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
  CK(cudaSetDevice(sdev)); CK(cudaFree(ds)); CK(cudaSetDevice(ddev)); CK(cudaFree(dd));
}

int main() {
  CK(cudaSetDevice(0));
  cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
  printf("GPU0: %s (cc %d.%d, SMs=%d, HBM=%.1f GiB)\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount, pr.totalGlobalMem / (double)(1ULL<<30));

  size_t hbm = 2ULL << 30; void *a = nullptr, *b = nullptr;
  CK(cudaMalloc(&a, hbm)); CK(cudaMalloc(&b, hbm)); CK(cudaMemset(a, 0x5a, hbm));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  const int iters = 20; size_t nu4 = hbm / sizeof(uint4);
  for (int i = 0; i < 5; ++i) copy_u4<<<4096, 256>>>((const uint4*)a, (uint4*)b, nu4);
  CK(cudaDeviceSynchronize()); CK(cudaEventRecord(e0));
  for (int i = 0; i < iters; ++i) copy_u4<<<4096, 256>>>((const uint4*)a, (uint4*)b, nu4);
  CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
  float msk = 0, msc = 0; CK(cudaEventElapsedTime(&msk, e0, e1));
  for (int i = 0; i < 5; ++i) CK(cudaMemcpyAsync(b, a, hbm, cudaMemcpyDeviceToDevice));
  CK(cudaDeviceSynchronize()); CK(cudaEventRecord(e0));
  for (int i = 0; i < iters; ++i) CK(cudaMemcpyAsync(b, a, hbm, cudaMemcpyDeviceToDevice));
  CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
  CK(cudaEventElapsedTime(&msc, e0, e1));
  printf("HBM3e copy (2 GiB): uint4_kernel=%.3f TB/s (%.2f ms/iter), cudaMemcpyD2D=%.3f TB/s (%.2f ms/iter)\n",
         (2.0*hbm*iters)/(msk*1e-3)/1e12, msk/iters, (2.0*hbm*iters)/(msc*1e-3)/1e12, msc/iters);
  CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));

  double ce01, sm01, ce04, sm04;
  bench_p2p(0, 1, 1ULL << 30, &ce01, &sm01);
  bench_p2p(0, 4, 1ULL << 30, &ce04, &sm04);
  printf("NVLink-5 P2P (1 GiB uni): GPU0->GPU1 CE=%.1f GB/s SM=%.1f GB/s | GPU0->GPU4 CE=%.1f GB/s SM=%.1f GB/s\n", ce01, sm01, ce04, sm04);

  CK(cudaSetDevice(0));
  const char* files[2] = {
    "/data/models/DeepSeek-V4.1-Flash-1214/model-00023-of-00048.safetensors",
    "/data/models/DeepSeek-V4.1-Flash-1214/model-00024-of-00048.safetensors"
  };
  size_t tot = 0; for (int i = 0; i < 2; ++i) { struct stat sb; stat(files[i], &sb); tot += (size_t)sb.st_size; }
  void* dw = nullptr; CK(cudaMalloc(&dw, tot));
  double dt = load_mmap_h2d(files, 2, dw, 128ULL << 20);
  printf("Layer20+21 mmap->pinned->HBM (%.2f GB): %.3f s (%.2f GB/s)\n", tot / 1e9, dt, (tot / 1e9) / dt);
  CK(cudaFree(dw));
  return 0;
}

