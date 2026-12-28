// decode_kv_swa_plugin.cu: decode attention, the SWA ring, prefix-cache rehydration and DSpark verify
// (DS_KERNEL_DECODE_KV_SWA).
//
// run() does what its inputs ask for:
//   DS_IO_ATTN_Q present         reinit masked rings -> (index-source layers) indexer -> attention over ring + own rows +
//                                FP4 slab -> store this step's rows in the ring. A verify step is the same call with
//                                draft_k + 1 queries per sequence, each with its own top-k list.
//   DS_IO_VERIFY_TARGET present  compare the drafts with the target's tokens, then drop rejected rows from the ring
#include "csa_attn.cuh"
#include "csa_indexer.cuh"

namespace {
struct VerifyArgs {
  const int32_t *token, *target, *pos, *cu_q;
  int32_t *out, *ring_pos;
  int S, R;
};

// Greedy verify. A sequence's n rows are [last accepted token, draft 1 .. draft n-1]; draft i+1 stands if it equals the
// target's token after row i. out = {accepted drafts, the target's token after the last accepted row}.
__global__ void verify_kernel(const __grid_constant__ VerifyArgs a) {
  const int s = blockIdx.x, q0 = a.cu_q[s], n = a.cu_q[s + 1] - q0;
  if (n <= 0) return;
  int ok = 0;
  while (ok < n - 1 && a.token[q0 + ok + 1] == a.target[q0 + ok]) ++ok;
  if (threadIdx.x == 0) {
    a.out[2 * s] = ok;
    a.out[2 * s + 1] = a.target[q0 + ok];
  }
  if (a.ring_pos)
    for (int r = threadIdx.x; r < a.R; r += int(blockDim.x))
      if (a.ring_pos[int64_t(s) * a.R + r] > a.pos[q0] + ok) a.ring_pos[int64_t(s) * a.R + r] = -1;
}

ds::Impl g_impl = ds::Impl::Ref;
cudaEvent_t g_ev[2];

int32_t init(uint64_t, int32_t device, uint32_t) {
  cudaSetDevice(device);
  g_impl = ds::impl_from_env();
  cudaEventCreate(&g_ev[0]);
  cudaEventCreate(&g_ev[1]);
  return ds::cuda_status("decode_kv_swa init");
}

int32_t run(const DsBatchPlan* p, const DsLayerSpec* l, const DsWeightHandle* w, int32_t nw, void* scratch, size_t bytes,
            DsKernelMetrics* m) {
  if (!ds::plan_ok(p) || !l) return DS_ERR_BAD_PLAN;
  cudaStream_t st = ds::as_ptr<std::remove_pointer_t<cudaStream_t>>(p->stream_handle);
  uint64_t idx_bytes = 0, idx_flops = 0, att_bytes = 0, att_flops = 0;
  const bool attend = ds::find_weight(w, nw, DS_IO_ATTN_Q), verify = ds::find_weight(w, nw, DS_IO_VERIFY_TARGET);
  if (!attend && !verify) return DS_ERR_MISSING_WEIGHT;
  if (m) cudaEventRecord(g_ev[0], st);
  if (attend) {
    ds::AttnArgs a;
    ds::RingArgs g;
    int32_t rc = ds::attn_args(p, l, w, nw, &a, &g);
    if (rc != DS_OK) return rc;
    if (l->index_source_layer == int32_t(l->layer_idx)) {
      ds::Scratch sc{static_cast<uint8_t*>(scratch), bytes};
      rc = ds::run_indexer(p, l, w, nw, g_impl, &sc, st, &idx_bytes, &idx_flops);
      if (rc != DS_OK) return rc;
    }
    rc = ds::run_attention(p, a, g, g_impl, st);
    if (rc != DS_OK) return rc;
    ds::attn_cost(a, g, &att_bytes, &att_flops);
  }
  if (verify) {
    VerifyArgs v{};
    v.token = ds::as_ptr<int32_t>(p->token_ids_ptr);
    v.target = ds::find_ptr<int32_t>(w, nw, DS_IO_VERIFY_TARGET);
    v.pos = ds::as_ptr<int32_t>(p->positions_ptr);
    v.cu_q = ds::as_ptr<int32_t>(p->cu_seqlens_q_ptr);
    v.out = ds::find_ptr<int32_t>(w, nw, DS_IO_VERIFY_OUT);
    v.S = int(p->num_seqs);
    if (const DsWeightHandle* r = ds::find_weight(w, nw, DS_IO_SWA_POS)) {
      v.ring_pos = ds::as_ptr<int32_t>(r->device_ptr);
      v.R = int(r->byte_size / 4 / size_t(v.S));
    }
    if (!v.token || !v.pos || !v.cu_q) return DS_ERR_BAD_PLAN;
    if (!v.out) return DS_ERR_MISSING_WEIGHT;
    DS_LAUNCH(dim3(v.S), dim3(32), st, (v), verify_kernel);
    att_bytes += uint64_t(p->num_tokens) * 12 + uint64_t(v.S) * (8 + uint64_t(v.R) * 4);
  }
  if (m) {
    cudaEventRecord(g_ev[1], st);
    cudaEventSynchronize(g_ev[1]);
    float ms = 0;
    cudaEventElapsedTime(&ms, g_ev[0], g_ev[1]);
    m->elapsed_us = ms * 1e3;
    m->hbm_bytes = idx_bytes + att_bytes;
    m->flops = idx_flops + att_flops;
    const double comp = att_flops / ds::kBf16Flops + idx_flops / ds::kFp4Flops, mem = m->hbm_bytes / ds::kHbmBytesPerSec;
    m->roofline_pct = 100.0 * (comp > mem ? comp : mem) / (ms * 1e-3);
  }
  return ds::cuda_status("decode_kv_swa run");
}

void teardown() {
  cudaEventDestroy(g_ev[0]);
  cudaEventDestroy(g_ev[1]);
}

const DsKernelPluginVTable kVTable = {DS_KERNEL_PLUGIN_MAGIC, DS_KERNEL_ABI_VERSION, DS_KERNEL_DECODE_KV_SWA,
                                      sizeof(DsKernelPluginVTable), "decode_kv_swa", DS_TARGET, ds_build_id, init, run, teardown};
}  // namespace

extern "C" DS_PLUGIN_EXPORT const DsKernelPluginVTable* ds_kernel_plugin_get_vtable(void) { return &kVTable; }
