/* A kernel plugin that checks what the host passes it. Built once per kind and
 * version for the end-to-end test:
 *
 *   cc -shared -fPIC -fvisibility=hidden -DKIND=2 -DNAME='"mxfp4_moe"' -DBUILD=7 ...
 *
 * Its "GPU work" is one launch that mixes BUILD into the scratch buffer, so graphs
 * have something to record. OFF_STREAM_WORK makes it also write directly, which a
 * graph cannot replay; the host must reject that build. */
#include "../../abi/ds_kernel_plugin.h"

#include <dlfcn.h>
#include <string.h>

#ifndef BUILD
#define BUILD 1
#endif

typedef int (*launch_fn)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *,
                         void **, void **);
static launch_fn launch;

static void mix(void **params) {
  uint64_t *scratch = *(uint64_t **)params[0];
  *scratch = *scratch * 31 + *(uint64_t *)params[1];
}

static int32_t init(uint64_t context, int32_t ordinal, uint32_t numa_node) {
#ifdef FAIL_INIT
  return DS_ERR_UNSUPPORTED;
#endif
  if (!context || ordinal < 0 || numa_node != (uint32_t)ordinal / 4) return DS_ERR_BAD_PLAN;
  /* The test preloads fake_cuda.so, so its symbols are global. */
  launch = (launch_fn)(uintptr_t)dlsym(RTLD_DEFAULT, "cuLaunchKernel");
  return launch ? DS_OK : DS_ERR_CUDA;
}

static int32_t run(const DsBatchPlan *p, const DsLayerSpec *l, const DsWeightHandle *w, int32_t n, void *scratch,
                   size_t scratch_bytes, DsKernelMetrics *m) {
  if (p->magic != DS_BATCH_PLAN_MAGIC || p->abi_version != DS_ABI_VERSION || p->reserved) return DS_ERR_BAD_PLAN;
  if (p->num_prefill_seqs + p->num_decode_seqs != p->num_seqs || p->swa_window != DS_SWA_WINDOW) return DS_ERR_BAD_PLAN;
  if (p->max_kv_len % p->kv_block_size || p->cuda_graph_key >> 56 != p->phase) return DS_ERR_BAD_PLAN;
  if (l->hidden_size != DS_HIDDEN_SIZE || l->swa_window != DS_SWA_WINDOW) return DS_ERR_BAD_PLAN;
  if (scratch_bytes < 8) return DS_ERR_SCRATCH_TOO_SMALL;

  /* The arrays must be readable where the plan says, and describe the plan. */
  const int32_t *cu_q = (const int32_t *)(uintptr_t)p->cu_seqlens_q_ptr;
  const int32_t *pos = (const int32_t *)(uintptr_t)p->positions_ptr;
  const int32_t *slot = (const int32_t *)(uintptr_t)p->slot_mapping_ptr;
  const int32_t *table = (const int32_t *)(uintptr_t)p->block_table_ptr;
  uint32_t blocks = p->max_kv_len / p->kv_block_size;
  if (cu_q[0] != 0 || (uint32_t)cu_q[p->num_seqs] != p->num_tokens) return DS_ERR_BAD_PLAN;
  for (uint32_t r = 0; r < p->num_seqs; r++)
    for (int32_t i = cu_q[r]; i < cu_q[r + 1]; i++) {
      int32_t block = table[r * blocks + (uint32_t)pos[i] / p->kv_block_size];
      if (block <= 0 || (uint32_t)block >= p->num_kv_blocks) return DS_ERR_BAD_PLAN;
      if (slot[i] != block * (int32_t)p->kv_block_size + pos[i] % (int32_t)p->kv_block_size) return DS_ERR_BAD_PLAN;
    }

  uint64_t weight_bytes = 0;
  int found = 0;
  for (int32_t i = 0; i < n; i++) {
    if (w[i].layer_idx != (int32_t)l->layer_idx || !w[i].device_ptr) return DS_ERR_MISSING_WEIGHT;
    if (w[i].kind == DS_TENSOR_MOE_W13 && w[i].dtype == DS_DTYPE_FP4_E2M1_X2) found = 1;
    weight_bytes += w[i].byte_size;
  }
  if (!found) return DS_ERR_MISSING_WEIGHT;

  uint64_t build = BUILD;
  void *params[2] = {&scratch, &build};
  if (launch((void *)(uintptr_t)mix, 1, 1, 1, 1, 1, 1, 0, (void *)(uintptr_t)p->stream_handle, params, NULL)) return DS_ERR_CUDA;
#ifdef OFF_STREAM_WORK
  ((uint64_t *)scratch)[1] += 1;
#endif
  if (m) *m = (DsKernelMetrics){.elapsed_us = 1.0, .hbm_bytes = weight_bytes};
  return DS_OK;
}

static void teardown(void) { launch = NULL; }

static const DsKernelPluginVTable vtable = {
    .magic = DS_KERNEL_PLUGIN_MAGIC, .abi_version = DS_KERNEL_ABI_VERSION, .kind = KIND,
    .struct_size = sizeof(DsKernelPluginVTable), .name = NAME, .target = "fake", .build_id = BUILD,
    .init = init, .run = run, .teardown = teardown,
};

const DsKernelPluginVTable *ds_kernel_plugin_get_vtable(void) { return &vtable; }
