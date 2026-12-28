/* GENERATED from the core package by dscore.gen_header.main. Do not edit.
 *
 * Shared C11 ABI of one engine step. Pointers travel as uint64_t device addresses.
 *
 * token_ids, positions, slot_mapping, swa_slot_mapping: int32_t[num_tokens]
 *   token -1 - r: the token row r of the previous plan sampled.
 *   token INT32_MIN + j: draft position j, filled in by the device drafter.
 *   slot -1: do not write that cache.
 * cu_seqlens_q, cu_seqlens_k: int32_t[num_seqs + 1]; K counts end after this step.
 * block_table: int32_t[num_seqs * (max_kv_len / kv_block_size)]; 0 = null block.
 *   max_kv_len is the table capacity in tokens, always a multiple of kv_block_size.
 * swa_reinit_mask: uint8_t[num_seqs]. 1 = this row resumes from the prefix cache.
 *   Its ring holds stale data. Its first tokens, with slot -1 and a valid swa slot,
 *   replay the tail of the cached prefix. Hide ring entries older than the row's
 *   first position, and let the replayed tokens refill the ring.
 * indexer_topk: int32_t[num_tokens * 512]; moe_expert_ids, _weights: [num_tokens * 6]
 * Decode plans pad every array to the padded token count in cuda_graph_key.
 * cuda_graph_key: bits 0-23 padded tokens, 24-31 draft_k, 32-55 table width in
 *   blocks, 56-63 phase.
 */
#ifndef DS_BATCH_PLAN_H
#define DS_BATCH_PLAN_H

#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus) && !defined(_Static_assert)
#define _Static_assert static_assert
#define DS_UNDEF_STATIC_ASSERT
#endif
#if defined(__cplusplus) && !defined(_Alignof)
#define _Alignof alignof
#define DS_UNDEF_ALIGNOF
#endif

#define DS_BATCH_PLAN_MAGIC 1146302770u
#define DS_ABI_VERSION 1u
#define DS_NUM_LAYERS 40u
#define DS_SWA_WINDOW 128u
#define DS_PAGE_TOKENS 128u
#define DS_FP8_SWA_BYTES_PER_TOK 528u
#define DS_FP4_KV_BYTES_PER_TOK 288u
#define DS_FP4_INDEXER_BYTES_PER_TOK 68u
#define DS_MAX_FEEDBACK_ROWS 1048576u

typedef enum DsPhase {
    DS_PHASE_PREFILL = 0,
    DS_PHASE_DECODE = 1,
    DS_PHASE_MIXED = 2,
    DS_PHASE_DSPARK_VERIFY = 3
} DsPhase;

typedef enum DsRole {
    DS_ROLE_UNIFIED = 0,
    DS_ROLE_PREFILL_ONLY = 1,
    DS_ROLE_DECODE_ONLY = 2
} DsRole;

typedef enum DsPlanFlags {
    DS_FLAG_CAPTURE_GRAPH = 1,
    DS_FLAG_USE_FP4_KV = 2,
    DS_FLAG_ENGRAM_ACTIVE = 4,
    DS_FLAG_DISAGG_SEND_KV = 8,
    DS_FLAG_DISAGG_RECV_KV = 16,
    DS_FLAG_HAS_SWA_REINIT = 32
} DsPlanFlags;

typedef enum DsYocoRole {
    DS_YOCO_NONE = 0,
    DS_YOCO_PRODUCER = 1,
    DS_YOCO_CONSUMER = 2
} DsYocoRole;

typedef struct DsBatchPlan {
    uint32_t magic;
    uint32_t abi_version;
    uint64_t batch_id;
    uint64_t step_id;
    uint32_t phase;
    uint32_t num_tokens;
    uint32_t num_seqs;
    uint32_t num_prefill_seqs;
    uint32_t num_decode_seqs;
    uint32_t max_seq_len;
    uint32_t max_kv_len;
    uint32_t draft_k;
    uint32_t swa_window;
    uint32_t kv_block_size;
    uint32_t num_kv_blocks;
    uint32_t numa_node;
    uint32_t role;
    uint32_t flags;
    uint64_t cuda_graph_key;
    uint64_t token_ids_ptr;
    uint64_t positions_ptr;
    uint64_t cu_seqlens_q_ptr;
    uint64_t cu_seqlens_k_ptr;
    uint64_t block_table_ptr;
    uint64_t slot_mapping_ptr;
    uint64_t swa_slot_mapping_ptr;
    uint64_t swa_reinit_mask_ptr;
    uint64_t indexer_topk_ptr;
    uint64_t moe_expert_ids_ptr;
    uint64_t moe_expert_weights_ptr;
    uint64_t kv_pool_base_ptr;
    uint64_t swa_pool_base_ptr;
    uint64_t indexer_pool_base_ptr;
    uint64_t stream_handle;
    uint64_t reserved;
} DsBatchPlan;
_Static_assert(sizeof(DsBatchPlan) == 216, "DsBatchPlan: size");
_Static_assert(_Alignof(DsBatchPlan) == 8, "DsBatchPlan: align");
_Static_assert(offsetof(DsBatchPlan, magic) == 0, "DsBatchPlan.magic: offset");
_Static_assert(offsetof(DsBatchPlan, abi_version) == 4, "DsBatchPlan.abi_version: offset");
_Static_assert(offsetof(DsBatchPlan, batch_id) == 8, "DsBatchPlan.batch_id: offset");
_Static_assert(offsetof(DsBatchPlan, step_id) == 16, "DsBatchPlan.step_id: offset");
_Static_assert(offsetof(DsBatchPlan, phase) == 24, "DsBatchPlan.phase: offset");
_Static_assert(offsetof(DsBatchPlan, num_tokens) == 28, "DsBatchPlan.num_tokens: offset");
_Static_assert(offsetof(DsBatchPlan, num_seqs) == 32, "DsBatchPlan.num_seqs: offset");
_Static_assert(offsetof(DsBatchPlan, num_prefill_seqs) == 36, "DsBatchPlan.num_prefill_seqs: offset");
_Static_assert(offsetof(DsBatchPlan, num_decode_seqs) == 40, "DsBatchPlan.num_decode_seqs: offset");
_Static_assert(offsetof(DsBatchPlan, max_seq_len) == 44, "DsBatchPlan.max_seq_len: offset");
_Static_assert(offsetof(DsBatchPlan, max_kv_len) == 48, "DsBatchPlan.max_kv_len: offset");
_Static_assert(offsetof(DsBatchPlan, draft_k) == 52, "DsBatchPlan.draft_k: offset");
_Static_assert(offsetof(DsBatchPlan, swa_window) == 56, "DsBatchPlan.swa_window: offset");
_Static_assert(offsetof(DsBatchPlan, kv_block_size) == 60, "DsBatchPlan.kv_block_size: offset");
_Static_assert(offsetof(DsBatchPlan, num_kv_blocks) == 64, "DsBatchPlan.num_kv_blocks: offset");
_Static_assert(offsetof(DsBatchPlan, numa_node) == 68, "DsBatchPlan.numa_node: offset");
_Static_assert(offsetof(DsBatchPlan, role) == 72, "DsBatchPlan.role: offset");
_Static_assert(offsetof(DsBatchPlan, flags) == 76, "DsBatchPlan.flags: offset");
_Static_assert(offsetof(DsBatchPlan, cuda_graph_key) == 80, "DsBatchPlan.cuda_graph_key: offset");
_Static_assert(offsetof(DsBatchPlan, token_ids_ptr) == 88, "DsBatchPlan.token_ids_ptr: offset");
_Static_assert(offsetof(DsBatchPlan, positions_ptr) == 96, "DsBatchPlan.positions_ptr: offset");
_Static_assert(offsetof(DsBatchPlan, cu_seqlens_q_ptr) == 104, "DsBatchPlan.cu_seqlens_q_ptr: offset");
_Static_assert(offsetof(DsBatchPlan, cu_seqlens_k_ptr) == 112, "DsBatchPlan.cu_seqlens_k_ptr: offset");
_Static_assert(offsetof(DsBatchPlan, block_table_ptr) == 120, "DsBatchPlan.block_table_ptr: offset");
_Static_assert(offsetof(DsBatchPlan, slot_mapping_ptr) == 128, "DsBatchPlan.slot_mapping_ptr: offset");
_Static_assert(offsetof(DsBatchPlan, swa_slot_mapping_ptr) == 136, "DsBatchPlan.swa_slot_mapping_ptr: offset");
_Static_assert(offsetof(DsBatchPlan, swa_reinit_mask_ptr) == 144, "DsBatchPlan.swa_reinit_mask_ptr: offset");
_Static_assert(offsetof(DsBatchPlan, indexer_topk_ptr) == 152, "DsBatchPlan.indexer_topk_ptr: offset");
_Static_assert(offsetof(DsBatchPlan, moe_expert_ids_ptr) == 160, "DsBatchPlan.moe_expert_ids_ptr: offset");
_Static_assert(offsetof(DsBatchPlan, moe_expert_weights_ptr) == 168, "DsBatchPlan.moe_expert_weights_ptr: offset");
_Static_assert(offsetof(DsBatchPlan, kv_pool_base_ptr) == 176, "DsBatchPlan.kv_pool_base_ptr: offset");
_Static_assert(offsetof(DsBatchPlan, swa_pool_base_ptr) == 184, "DsBatchPlan.swa_pool_base_ptr: offset");
_Static_assert(offsetof(DsBatchPlan, indexer_pool_base_ptr) == 192, "DsBatchPlan.indexer_pool_base_ptr: offset");
_Static_assert(offsetof(DsBatchPlan, stream_handle) == 200, "DsBatchPlan.stream_handle: offset");
_Static_assert(offsetof(DsBatchPlan, reserved) == 208, "DsBatchPlan.reserved: offset");

typedef struct DsLayerSpec {
    uint32_t layer_idx;
    int32_t kv_source_layer;
    int32_t index_source_layer;
    uint32_t is_engram;
    uint32_t hidden_size;
    uint32_t q_heads;
    uint32_t head_dim;
    uint32_t qk_rope_dim;
    uint32_t q_lora;
    uint32_t o_lora;
    uint32_t o_groups;
    uint32_t experts;
    uint32_t topk;
    uint32_t moe_inter;
    uint32_t swa_window;
    uint32_t yoco_role;
    uint32_t yoco_compact_rows;
    uint32_t expert_base;
} DsLayerSpec;
_Static_assert(sizeof(DsLayerSpec) == 72, "DsLayerSpec: size");
_Static_assert(_Alignof(DsLayerSpec) == 4, "DsLayerSpec: align");
_Static_assert(offsetof(DsLayerSpec, layer_idx) == 0, "DsLayerSpec.layer_idx: offset");
_Static_assert(offsetof(DsLayerSpec, kv_source_layer) == 4, "DsLayerSpec.kv_source_layer: offset");
_Static_assert(offsetof(DsLayerSpec, index_source_layer) == 8, "DsLayerSpec.index_source_layer: offset");
_Static_assert(offsetof(DsLayerSpec, is_engram) == 12, "DsLayerSpec.is_engram: offset");
_Static_assert(offsetof(DsLayerSpec, hidden_size) == 16, "DsLayerSpec.hidden_size: offset");
_Static_assert(offsetof(DsLayerSpec, q_heads) == 20, "DsLayerSpec.q_heads: offset");
_Static_assert(offsetof(DsLayerSpec, head_dim) == 24, "DsLayerSpec.head_dim: offset");
_Static_assert(offsetof(DsLayerSpec, qk_rope_dim) == 28, "DsLayerSpec.qk_rope_dim: offset");
_Static_assert(offsetof(DsLayerSpec, q_lora) == 32, "DsLayerSpec.q_lora: offset");
_Static_assert(offsetof(DsLayerSpec, o_lora) == 36, "DsLayerSpec.o_lora: offset");
_Static_assert(offsetof(DsLayerSpec, o_groups) == 40, "DsLayerSpec.o_groups: offset");
_Static_assert(offsetof(DsLayerSpec, experts) == 44, "DsLayerSpec.experts: offset");
_Static_assert(offsetof(DsLayerSpec, topk) == 48, "DsLayerSpec.topk: offset");
_Static_assert(offsetof(DsLayerSpec, moe_inter) == 52, "DsLayerSpec.moe_inter: offset");
_Static_assert(offsetof(DsLayerSpec, swa_window) == 56, "DsLayerSpec.swa_window: offset");
_Static_assert(offsetof(DsLayerSpec, yoco_role) == 60, "DsLayerSpec.yoco_role: offset");
_Static_assert(offsetof(DsLayerSpec, yoco_compact_rows) == 64, "DsLayerSpec.yoco_compact_rows: offset");
_Static_assert(offsetof(DsLayerSpec, expert_base) == 68, "DsLayerSpec.expert_base: offset");

#ifdef DS_UNDEF_STATIC_ASSERT
#undef _Static_assert
#undef DS_UNDEF_STATIC_ASSERT
#endif
#ifdef DS_UNDEF_ALIGNOF
#undef _Alignof
#undef DS_UNDEF_ALIGNOF
#endif

#endif /* DS_BATCH_PLAN_H */
