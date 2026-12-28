/* The ABI as C11 sees it: sizes, offsets, and one plan written through the struct and read back as raw bytes. */
#include <stdio.h>
#include <string.h>

#include "ds_kernel_plugin.h"
#include "ds_kernel_io.h"

#define FIELD(name, off) \
  if (offsetof(DsBatchPlan, name) != (off)) { printf("FAIL %s at %zu, want %d\n", #name, offsetof(DsBatchPlan, name), off); bad = 1; }

int main(void) {
  int bad = 0;
  static const char *u32s[] = {"phase"};
  (void)u32s;
  FIELD(magic, 0) FIELD(abi_version, 4) FIELD(batch_id, 8) FIELD(step_id, 16) FIELD(phase, 24) FIELD(num_tokens, 28)
  FIELD(num_seqs, 32) FIELD(num_prefill_seqs, 36) FIELD(num_decode_seqs, 40) FIELD(max_seq_len, 44) FIELD(max_kv_len, 48)
  FIELD(draft_k, 52) FIELD(swa_window, 56) FIELD(kv_block_size, 60) FIELD(num_kv_blocks, 64) FIELD(numa_node, 68)
  FIELD(role, 72) FIELD(flags, 76) FIELD(cuda_graph_key, 80) FIELD(token_ids_ptr, 88) FIELD(positions_ptr, 96)
  FIELD(cu_seqlens_q_ptr, 104) FIELD(cu_seqlens_k_ptr, 112) FIELD(block_table_ptr, 120) FIELD(slot_mapping_ptr, 128)
  FIELD(swa_slot_mapping_ptr, 136) FIELD(swa_reinit_mask_ptr, 144) FIELD(indexer_topk_ptr, 152) FIELD(moe_expert_ids_ptr, 160)
  FIELD(moe_expert_weights_ptr, 168) FIELD(kv_pool_base_ptr, 176) FIELD(swa_pool_base_ptr, 184) FIELD(indexer_pool_base_ptr, 192)
  FIELD(stream_handle, 200) FIELD(reserved, 208)
  if (sizeof(DsBatchPlan) != 216 || sizeof(DsLayerSpec) != 72 || sizeof(DsWeightHandle) != 32 || sizeof(DsKernelMetrics) != 32 ||
      sizeof(DsKernelPluginVTable) != 64)
    bad = 1;
  DsBatchPlan p;
  unsigned char raw[216];
  uint32_t magic;
  memset(&p, 0, sizeof p);
  p.magic = DS_BATCH_PLAN_MAGIC;
  p.reserved = 0x0102030405060708ull;
  memcpy(raw, &p, sizeof raw);
  memcpy(&magic, raw, 4);
  if (magic != 0x44533132u || raw[208] != 8 || raw[215] != 1) bad = 1;
  printf("%s C11 ABI: DsBatchPlan %zu, DsLayerSpec %zu, DsWeightHandle %zu, vtable %zu bytes, 37 field offsets\n",
         bad ? "FAIL" : "PASS", sizeof(DsBatchPlan), sizeof(DsLayerSpec), sizeof(DsWeightHandle), sizeof(DsKernelPluginVTable));
  return bad;
}
