// csa_prefill_plugin.cu: prefill attention of a compressing layer (DS_KERNEL_CSA_PREFILL).
//
//   index-source layer (20): pack latents + index keys into the slabs -> FP4 indexer -> top-k -> sparse attention
//   consumer layer (21):     sparse attention only, on layer 20's KV rows and top-k (through DS_IO_QUERY_INDEX when the
//                            query rows were compacted)
#include "csa_attn.cuh"
#include "csa_indexer.cuh"

namespace {
ds::Impl g_impl = ds::Impl::Ref;
cudaEvent_t g_ev[2];

int32_t init(uint64_t, int32_t device, uint32_t) {
  cudaSetDevice(device);
  g_impl = ds::impl_from_env();
  cudaEventCreate(&g_ev[0]);
  cudaEventCreate(&g_ev[1]);
  return ds::cuda_status("csa_prefill init");
}

int32_t run(const DsBatchPlan* p, const DsLayerSpec* l, const DsWeightHandle* w, int32_t nw, void* scratch, size_t bytes,
            DsKernelMetrics* m) {
  if (!ds::plan_ok(p) || !l) return DS_ERR_BAD_PLAN;
  cudaStream_t st = ds::as_ptr<std::remove_pointer_t<cudaStream_t>>(p->stream_handle);
  ds::AttnArgs a;
  ds::RingArgs g;
  int32_t rc = ds::attn_args(p, l, w, nw, &a, &g);
  if (rc != DS_OK) return rc;
  ds::Scratch sc{static_cast<uint8_t*>(scratch), bytes};
  uint64_t idx_bytes = 0, idx_flops = 0, att_bytes = 0, att_flops = 0;
  if (m) cudaEventRecord(g_ev[0], st);
  if (l->index_source_layer == int32_t(l->layer_idx)) {
    rc = ds::run_indexer(p, l, w, nw, g_impl, &sc, st, &idx_bytes, &idx_flops);
    if (rc != DS_OK) return rc;
  }
  rc = ds::run_attention(p, a, g, g_impl, st);
  if (rc != DS_OK) return rc;
  if (m) {
    cudaEventRecord(g_ev[1], st);
    cudaEventSynchronize(g_ev[1]);
    float ms = 0;
    cudaEventElapsedTime(&ms, g_ev[0], g_ev[1]);
    ds::attn_cost(a, g, &att_bytes, &att_flops);
    m->elapsed_us = ms * 1e3;
    m->hbm_bytes = idx_bytes + att_bytes;
    m->flops = idx_flops + att_flops;
    const double comp = att_flops / ds::kBf16Flops + idx_flops / ds::kFp4Flops, mem = m->hbm_bytes / ds::kHbmBytesPerSec;
    m->roofline_pct = 100.0 * (comp > mem ? comp : mem) / (ms * 1e-3);
  }
  return ds::cuda_status("csa_prefill run");
}

void teardown() {
  cudaEventDestroy(g_ev[0]);
  cudaEventDestroy(g_ev[1]);
}

const DsKernelPluginVTable kVTable = {DS_KERNEL_PLUGIN_MAGIC, DS_KERNEL_ABI_VERSION, DS_KERNEL_CSA_PREFILL,
                                      sizeof(DsKernelPluginVTable), "csa_prefill", DS_TARGET, ds_build_id, init, run, teardown};
}  // namespace

extern "C" DS_PLUGIN_EXPORT const DsKernelPluginVTable* ds_kernel_plugin_get_vtable(void) { return &kVTable; }
