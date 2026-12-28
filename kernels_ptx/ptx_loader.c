/* ptx_loader.c: see ptx_loader.h.  cc -std=c11 -O2 -shared -fPIC ptx_loader.c -o build/libptx_loader.so -ldl */
#define _POSIX_C_SOURCE 200809L
#include "ptx_loader.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

/* The parts of cuda.h used here, so that no CUDA headers are needed. */
typedef void *Handle;
typedef struct { int id; char pad[4]; union { char pad[64]; int flag; void *align; } value; } LaunchAttribute;
typedef struct { unsigned grid[3], block[3], shared_bytes; Handle stream; LaunchAttribute *attrs; unsigned num_attrs; } LaunchConfig;
enum { PROGRAMMATIC_STREAM_SERIALIZATION = 6, TYPE_UINT8 = 0, TYPE_16U4_ALIGN16B = 14, SWIZZLE_128B = 3 };
_Static_assert(sizeof(LaunchAttribute) == 72 && sizeof(LaunchConfig) == 56, "must match cuda.h");

static struct {
  int (*load)(Handle *, const void *);
  int (*unload)(Handle);
  int (*function)(Handle *, Handle, const char *);
  int (*launch)(const LaunchConfig *, Handle, void **, void **);
  int (*sync)(Handle);
  int (*tensor_map)(void *, int, unsigned, void *, const uint64_t *, const uint64_t *, const unsigned *, const unsigned *, int, int, int, int);
} cu;

int32_t ptx_open(const char *libcuda) {
  static const char *const names[] = {"cuModuleLoadData", "cuModuleUnload", "cuModuleGetFunction", "cuLaunchKernelEx",
                                      "cuStreamSynchronize", "cuTensorMapEncodeTiled"};
  void *lib = dlopen(libcuda && *libcuda ? libcuda : "libcuda.so.1", RTLD_NOW | RTLD_LOCAL), *at[6];
  if (!lib) { fprintf(stderr, "ptx_loader: %s\n", dlerror()); return -1; }
  for (int i = 0; i < 6; i++)
    if (!(at[i] = dlsym(lib, names[i]))) { fprintf(stderr, "ptx_loader: no %s\n", names[i]); return -1; }
  _Static_assert(sizeof cu == sizeof at, "one pointer per name");
  memcpy(&cu, at, sizeof cu);
  return 0;
}

static double now_us(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e6 + t.tv_nsec * 1e-3;
}

static int stamp_of(const char *path, uint64_t s[3]) {
  struct stat st;
  if (stat(path, &st)) return -1;
  s[0] = st.st_ino, s[1] = (uint64_t)st.st_size, s[2] = (uint64_t)st.st_mtim.tv_sec * 1000000000u + (uint64_t)st.st_mtim.tv_nsec;
  return 0;
}

/* Loads the file into *n without touching what the caller runs now. */
static int32_t load_new(PtxKernel *n) {
  const double t0 = now_us();
  FILE *f = stamp_of(n->path, n->stamp) ? NULL : fopen(n->path, "rb");
  if (!f) return -1;
  char *image = calloc(1, n->stamp[1] + 1); /* the extra zero ends PTX text, which the driver also accepts */
  const int whole = image && fread(image, 1, n->stamp[1], f) == n->stamp[1];
  fclose(f);
  Handle module = NULL, function = NULL;
  int32_t r = whole ? cu.load(&module, image) : -1;
  free(image);
  if (r) return r;
  if ((r = cu.function(&function, module, n->entry))) { cu.unload(module); return r; }
  n->module = (uint64_t)(uintptr_t)module, n->function = (uint64_t)(uintptr_t)function;
  n->load_us = now_us() - t0;
  n->generation++;
  return 0;
}

int32_t ptx_load(PtxKernel *k, const char *cubin, const char *entry) {
  memset(k, 0, sizeof *k);
  if (!cu.load || strlen(cubin) >= sizeof k->path || strlen(entry) >= sizeof k->entry) return -1;
  strcpy(k->path, cubin);
  strcpy(k->entry, entry);
  return load_new(k);
}

int32_t ptx_reload(PtxKernel *k, uint64_t stream, int32_t *swapped) {
  uint64_t s[3];
  if (swapped) *swapped = 0;
  if (stamp_of(k->path, s)) return -1;
  if (!memcmp(s, k->stamp, sizeof s)) return 0;
  PtxKernel n = *k;
  int32_t r = load_new(&n);
  if (!r && (r = cu.sync((Handle)(uintptr_t)stream))) cu.unload((Handle)(uintptr_t)n.module);
  if (r) { memcpy(k->stamp, s, sizeof s); return r; } /* do not retry the same bad file every step */
  const Handle old = (Handle)(uintptr_t)k->module;
  *k = n;
  if (swapped) *swapped = 1;
  return cu.unload(old);
}

int32_t ptx_launch(const PtxKernel *k, uint64_t stream, const uint32_t grid[3], const uint32_t block[3], void **params, int32_t overlap) {
  LaunchAttribute a = {.id = PROGRAMMATIC_STREAM_SERIALIZATION, .value.flag = 1};
  LaunchConfig c = {.grid = {grid[0], grid[1], grid[2]}, .block = {block[0], block[1], block[2]}, .stream = (Handle)(uintptr_t)stream,
                    .attrs = overlap ? &a : NULL, .num_attrs = overlap ? 1 : 0};
  return cu.launch(&c, (Handle)(uintptr_t)k->function, params, NULL);
}

int32_t ptx_tensor_map(void *out, uint64_t base, uint64_t rows, uint64_t cols, uint32_t box_rows, int32_t packed_fp4) {
  const uint64_t dim[2] = {cols, rows}, stride[1] = {packed_fp4 ? cols / 2 : cols};
  const unsigned box[2] = {128, box_rows}, step[2] = {1, 1};
  return cu.tensor_map(out, packed_fp4 ? TYPE_16U4_ALIGN16B : TYPE_UINT8, 2, (void *)(uintptr_t)base, dim, stride, box, step, 0, SWIZZLE_128B, 0, 0);
}

int32_t ptx_unload(PtxKernel *k) {
  const Handle m = (Handle)(uintptr_t)k->module;
  k->module = k->function = 0;
  return m ? cu.unload(m) : 0;
}
