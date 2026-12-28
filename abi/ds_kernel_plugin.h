/* Plugin ABI for hot-swappable SM100 kernels.
 *
 * A plugin is one .so holding one kernel family. It exports exactly one symbol,
 * ds_kernel_plugin_get_vtable. The host swaps plugins between steps:
 *
 *   dlopen(new) -> get_vtable -> validate -> new->init -> publish pointer
 *   -> cuStreamSynchronize -> old->teardown -> dlclose(old)
 *
 * so old and new are briefly loaded together. Build with -fvisibility=hidden and
 * load with RTLD_LOCAL, or the two copies will share symbols. dlopen returns the
 * old image for a path it already has open, so the host copies each new build to
 * a fresh, generation-numbered path before loading it.
 */
#ifndef DS_KERNEL_PLUGIN_H
#define DS_KERNEL_PLUGIN_H

#include "ds_batch_plan.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DS_KERNEL_PLUGIN_MAGIC 0x44534B50u /* "DSKP" */
#define DS_KERNEL_ABI_VERSION 1u
#define DS_KERNEL_PLUGIN_SYMBOL "ds_kernel_plugin_get_vtable"

#if defined(__GNUC__) || defined(__clang__)
#define DS_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#define DS_PLUGIN_EXPORT
#endif

typedef enum DsKernelKind {
  DS_KERNEL_CSA_PREFILL = 1,
  DS_KERNEL_MXFP4_MOE = 2,
  DS_KERNEL_DECODE_KV_SWA = 3,
  DS_KERNEL_LIGHTNING_INDEXER = 4,
  DS_KERNEL_DSPARK_VERIFY = 5
} DsKernelKind;

/* Return codes for init and run. Anything but DS_OK fails the step. */
typedef enum DsKernelStatus {
  DS_OK = 0,
  DS_ERR_BAD_PLAN = 1,         /* magic, version or shape mismatch */
  DS_ERR_MISSING_WEIGHT = 2,   /* a required DsTensorKind is absent */
  DS_ERR_SCRATCH_TOO_SMALL = 3,
  DS_ERR_CUDA = 4,
  DS_ERR_UNCAPTURED_GRAPH = 5, /* cuda_graph_key has no captured graph */
  DS_ERR_UNSUPPORTED = 6
} DsKernelStatus;

/* Filled by run when out_metrics is non-NULL. 32 bytes. */
typedef struct DsKernelMetrics {
  double elapsed_us;
  uint64_t hbm_bytes;
  uint64_t flops;
  double roofline_pct;
} DsKernelMetrics;

DS_STATIC_ASSERT(sizeof(DsKernelMetrics) == 32, "DsKernelMetrics must be 32 bytes");

/* Called once after load, with the CUDA context already current and the thread
 * already bound to numa_node. Compile modules and capture graphs here, not in
 * run. cu_context is a CUcontext, or 0 on a CPU-only host. */
typedef int32_t (*DsKernelInitFn)(uint64_t cu_context, int32_t device_ordinal,
                                  uint32_t numa_node);

/* Enqueues one layer's work on plan->stream_handle. All pointers are borrowed for
 * the call only. scratch_ptr is device memory. out_metrics may be NULL; asking
 * for metrics may force a stream sync. */
typedef int32_t (*DsKernelRunFn)(const DsBatchPlan *plan, const DsLayerSpec *layer,
                                 const DsWeightHandle *weights, int32_t num_weights,
                                 void *scratch_ptr, size_t scratch_bytes,
                                 DsKernelMetrics *out_metrics);

/* Frees only what this plugin allocated. Never touches a DsWeightHandle. */
typedef void (*DsKernelTeardownFn)(void);

/* 64 bytes. Must have static storage in the plugin. */
typedef struct DsKernelPluginVTable {
  uint32_t magic;       /* DS_KERNEL_PLUGIN_MAGIC */
  uint32_t abi_version; /* DS_KERNEL_ABI_VERSION */
  uint32_t kind;        /* DsKernelKind */
  uint32_t struct_size; /* sizeof(DsKernelPluginVTable) */
  const char *name;     /* e.g. "mxfp4_moe" */
  const char *target;   /* e.g. "sm_103a" */
  uint64_t build_id;    /* any value that changes per build; shown in /health */
  DsKernelInitFn init;
  DsKernelRunFn run;
  DsKernelTeardownFn teardown;
} DsKernelPluginVTable;

DS_STATIC_ASSERT(sizeof(void *) == 8, "64-bit targets only");
DS_STATIC_ASSERT(sizeof(DsKernelPluginVTable) == 64, "vtable must be 64 bytes");
DS_STATIC_ASSERT(offsetof(DsKernelPluginVTable, init) == 40, "init offset");
DS_STATIC_ASSERT(offsetof(DsKernelPluginVTable, run) == 48, "run offset");
DS_STATIC_ASSERT(offsetof(DsKernelPluginVTable, teardown) == 56, "teardown offset");

typedef const DsKernelPluginVTable *(*DsKernelGetVTableFn)(void);

/* The one symbol every plugin exports. */
DS_PLUGIN_EXPORT const DsKernelPluginVTable *ds_kernel_plugin_get_vtable(void);

#ifdef __cplusplus
}
#endif

#endif /* DS_KERNEL_PLUGIN_H */
