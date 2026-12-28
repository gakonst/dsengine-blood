/* ptx_loader.h: hot-swappable CUDA kernels from .cubin files, through the driver API only.
 *
 * Weights stay where they are: the loader never allocates or frees device memory. A reload loads the new module next to
 * the old one, waits for the stream, swaps the function and unloads the old module. If the new file does not load, the
 * old kernel keeps running.
 *
 * cuModuleLoadData waits for the kernels already running in the context. If one of them waits for a kernel that is not
 * loaded yet, neither ever finishes: load everything that runs together before launching any of it.
 *
 * libcuda is opened at run time, so this builds and links on a machine without CUDA. The context must be current on the
 * calling thread. Every function returns 0 or a CUresult; -1 means the file or libcuda could not be read. Handles are
 * plain 64-bit values, so Blood can bind these with an extern service. Not thread safe: use one PtxKernel per thread.
 */
#ifndef PTX_LOADER_H
#define PTX_LOADER_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct PtxKernel {
  uint64_t module, function;  /* CUmodule, CUfunction; 0 before the first load */
  uint64_t stamp[3];          /* inode, size and mtime of the loaded file */
  double load_us;             /* read + cuModuleLoadData + swap, stream wait excluded */
  uint32_t generation;        /* number of successful loads */
  uint32_t reserved;
  char path[256], entry[128];
} PtxKernel;

/* Opens libcuda ("" or NULL: libcuda.so.1). Call once. */
int32_t ptx_open(const char *libcuda);
int32_t ptx_load(PtxKernel *k, const char *cubin, const char *entry);
/* Reloads when the file changed. *swapped (optional) becomes 1 after a swap. Call between steps: one stat() if unchanged.
 * Graphs captured with the old function must be captured again. */
int32_t ptx_reload(PtxKernel *k, uint64_t stream, int32_t *swapped);
/* params: one pointer per kernel parameter, copied by the driver before this returns. overlap = 1 lets this kernel start
 * before the previous one in the stream ends; it must then call griddepcontrol.wait, as every kernel here does. */
int32_t ptx_launch(const PtxKernel *k, uint64_t stream, const uint32_t grid[3], const uint32_t block[3], void **params, int32_t overlap);
/* A 128-byte, 128-byte aligned TMA descriptor of [rows, cols], box [box_rows, 128 bytes of shared memory], 128B swizzle.
 * packed_fp4 = 1: two elements per byte in memory, padded to 8 + 8 bytes per 16 elements in shared memory. */
int32_t ptx_tensor_map(void *out, uint64_t base, uint64_t rows, uint64_t cols, uint32_t box_rows, int32_t packed_fp4);
int32_t ptx_unload(PtxKernel *k);

#ifdef __cplusplus
}
#endif
#endif
