/* Shared C11 ABI between core/ (Blood), host/ (Blood) and kernels/ (CUDA C++).
 *
 * Every field is an explicit fixed-width integer placed at its natural
 * alignment, so C11, C++, CUDA and Blood @repr(C) agree with no hidden padding.
 * Pointers travel as uint64_t: they are CUdeviceptr or host addresses, and which
 * one is stated per field. Bump DS_ABI_VERSION on any layout or meaning change.
 */
#ifndef DS_BATCH_PLAN_H
#define DS_BATCH_PLAN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define DS_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
extern "C" {
#else
#define DS_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

#define DS_BATCH_PLAN_MAGIC 0x44533132u /* "DS12" */
#define DS_ABI_VERSION 1u

/* DS1214 model shape. */
#define DS_NUM_LAYERS 40u
#define DS_HIDDEN_SIZE 5120u
#define DS_Q_HEADS 64u
#define DS_HEAD_DIM 512u
#define DS_QK_ROPE_DIM 64u
#define DS_Q_LORA 1280u
#define DS_O_LORA 1024u
#define DS_O_GROUPS 8u
#define DS_EXPERTS 384u
#define DS_TOPK 6u
#define DS_MOE_INTER 2304u
#define DS_SWA_WINDOW 128u

/* Slab geometry. A page holds DS_PAGE_TOKENS
 * tokens; the byte counts are per token, per cached layer. */
#define DS_PAGE_TOKENS 128u
#define DS_FP8_SWA_BYTES_PER_TOK 528u
#define DS_FP4_KV_BYTES_PER_TOK 288u
#define DS_FP4_INDEXER_BYTES_PER_TOK 68u

/* DeepGEMM TMA needs every BF16 weight row to start and stride on 16 bytes. */
#define DS_TMA_ROW_ALIGN 16u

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
  DS_FLAG_CAPTURE_GRAPH = 1 << 0,
  DS_FLAG_USE_FP4_KV = 1 << 1,
  DS_FLAG_ENGRAM_ACTIVE = 1 << 2,
  DS_FLAG_DISAGG_SEND_KV = 1 << 3,
  DS_FLAG_DISAGG_RECV_KV = 1 << 4,
  DS_FLAG_HAS_SWA_REINIT = 1 << 5
} DsPlanFlags;

/* Host-side policy, never carried in DsBatchPlan. Zero is the safe default. */
typedef enum DsCudaGraphPolicy {
  DS_GRAPH_DISABLED = 0,         /* always eager */
  DS_GRAPH_DECODE_FULL = 1,      /* whole decode step is one graph */
  DS_GRAPH_PREFILL_BREAKABLE = 2 /* per-segment graphs, eager gaps allowed */
} DsCudaGraphPolicy;

/* One engine step. 216 bytes, 8-byte aligned. */
typedef struct DsBatchPlan {
  uint32_t magic;       /* DS_BATCH_PLAN_MAGIC */
  uint32_t abi_version; /* DS_ABI_VERSION */
  uint64_t batch_id;
  uint64_t step_id;
  uint32_t phase; /* DsPhase */
  uint32_t num_tokens;
  uint32_t num_seqs;
  uint32_t num_prefill_seqs;
  uint32_t num_decode_seqs;
  uint32_t max_seq_len;
  uint32_t max_kv_len;
  uint32_t draft_k;       /* DSpark draft length, 0 when disabled */
  uint32_t swa_window;    /* 128 for DS1214 */
  uint32_t kv_block_size; /* slab block size in tokens */
  uint32_t num_kv_blocks;
  uint32_t numa_node;      /* 0 = GPUs 0-3, 1 = GPUs 4-7 */
  uint32_t role;           /* DsRole */
  uint32_t flags;          /* DsPlanFlags */
  uint64_t cuda_graph_key; /* packed (phase, padded_tokens, draft_k, kv_bucket) */
  uint64_t token_ids_ptr;    /* const int32_t* [num_tokens] */
  uint64_t positions_ptr;    /* const int32_t* [num_tokens] */
  uint64_t cu_seqlens_q_ptr; /* const int32_t* [num_seqs + 1] */
  uint64_t cu_seqlens_k_ptr; /* const int32_t* [num_seqs + 1] */
  uint64_t block_table_ptr;  /* const int32_t* [num_seqs * max_blocks_per_seq] */
  uint64_t slot_mapping_ptr; /* const int32_t* [num_tokens] */
  uint64_t swa_slot_mapping_ptr; /* const int32_t* [num_tokens] */
  /* const uint8_t* [num_seqs]. 1 = rebuild this sequence's SWA ring from the KV
   * prefix cache before attention; skipping it reads a stale ring. */
  uint64_t swa_reinit_mask_ptr;
  uint64_t indexer_topk_ptr;       /* int32_t* [num_tokens * topk] */
  uint64_t moe_expert_ids_ptr;     /* int32_t* [num_tokens * 6] */
  uint64_t moe_expert_weights_ptr; /* float* [num_tokens * 6] */
  uint64_t kv_pool_base_ptr;       /* FP8/FP4 unified KV slab base */
  uint64_t swa_pool_base_ptr;      /* SWA ring slab base */
  uint64_t indexer_pool_base_ptr;  /* FP4 lightning-indexer slab base */
  uint64_t stream_handle;          /* cudaStream_t */
  uint64_t reserved;               /* 0 */
} DsBatchPlan;

DS_STATIC_ASSERT(sizeof(DsBatchPlan) == 216, "DsBatchPlan must be 216 bytes");
DS_STATIC_ASSERT(offsetof(DsBatchPlan, batch_id) == 8, "batch_id offset");
DS_STATIC_ASSERT(offsetof(DsBatchPlan, phase) == 24, "phase offset");
DS_STATIC_ASSERT(offsetof(DsBatchPlan, flags) == 76, "flags offset");
DS_STATIC_ASSERT(offsetof(DsBatchPlan, cuda_graph_key) == 80, "graph key offset");
DS_STATIC_ASSERT(offsetof(DsBatchPlan, token_ids_ptr) == 88, "token_ids offset");
DS_STATIC_ASSERT(offsetof(DsBatchPlan, kv_pool_base_ptr) == 176, "kv pool offset");
DS_STATIC_ASSERT(offsetof(DsBatchPlan, stream_handle) == 200, "stream offset");
DS_STATIC_ASSERT(offsetof(DsBatchPlan, reserved) == 208, "reserved offset");

/* YOCO: a producer layer writes the KV that later consumer layers read. */
typedef enum DsYocoRole {
  DS_YOCO_NONE = 0,
  DS_YOCO_PRODUCER = 1,
  DS_YOCO_CONSUMER = 2
} DsYocoRole;

/* Static description of one layer. 72 bytes, 4-byte aligned. */
typedef struct DsLayerSpec {
  uint32_t layer_idx;
  int32_t kv_source_layer;    /* layer whose compressed KV this one reads; -1 = SWA only */
  int32_t index_source_layer; /* layer whose indexer top-k is reused; -1 = none */
  uint32_t is_engram;
  uint32_t hidden_size; /* 5120 */
  uint32_t q_heads;     /* 64 */
  uint32_t head_dim;    /* 512 */
  uint32_t qk_rope_dim; /* 64 */
  uint32_t q_lora;      /* 1280 */
  uint32_t o_lora;      /* 1024 */
  uint32_t o_groups;    /* 8 */
  uint32_t experts;     /* 384 */
  uint32_t topk;        /* 6 */
  uint32_t moe_inter;   /* 2304 */
  uint32_t swa_window;  /* 128 */
  uint32_t yoco_role;   /* DsYocoRole */
  /* 1 = from this layer on, PREFILL may skip query rows that nothing later
   * reads. It is set on the last producer, which still writes KV for every row.
   * An exact prefill keeps the last 1 + (swa_window - 1) * (DS_NUM_LAYERS - L)
   * query rows of each sequence at consumer layer L, which is 2414 at layer 21:
   * each SWA layer looks back swa_window - 1 rows into the layer before it.
   * Keeping fewer is faster but changes the output. */
  uint32_t yoco_compact_rows;
  /* First expert resident on this rank. The resident count is the MoE handle's
   * byte_size divided by one expert's bytes; 0 when all experts are resident. */
  uint32_t expert_base;
} DsLayerSpec;

DS_STATIC_ASSERT(sizeof(DsLayerSpec) == 72, "DsLayerSpec must be 72 bytes");
DS_STATIC_ASSERT(offsetof(DsLayerSpec, hidden_size) == 16, "hidden_size offset");
DS_STATIC_ASSERT(offsetof(DsLayerSpec, swa_window) == 56, "swa_window offset");

typedef enum DsDtype {
  DS_DTYPE_BF16 = 1,
  DS_DTYPE_F32 = 2,
  DS_DTYPE_FP8_E4M3 = 3,
  DS_DTYPE_FP4_E2M1_X2 = 4, /* two float4_e2m1fn per byte (float4_e2m1fn_x2) */
  DS_DTYPE_UE8M0 = 5,       /* unsigned power-of-two block scale, one byte */
  DS_DTYPE_I32 = 6,
  DS_DTYPE_U8 = 7
} DsDtype;

/* What a weight is, so a kernel can find it in the handle array by kind.
 *
 * The checkpoint stores routed experts one by one (layers.N.ffn.experts.E.w1/w2/w3,
 * dtype I8 holding two FP4 values per byte). The host stacks them: a W13 handle is
 * [expert][w1 rows then w3 rows][2560 bytes], a W2 handle is [expert][5120][1152].
 * Their UE8M0 scales are one byte per 32 weights along a row and stack the same
 * way. FP8 tensors (attention, shared expert) have one scale per 32x32 block. */
typedef enum DsTensorKind {
  DS_TENSOR_OTHER = 0,
  DS_TENSOR_MOE_W13 = 1,       /* FP4x2 [experts, 4608, 2560] */
  DS_TENSOR_MOE_W13_SCALE = 2, /* UE8M0 [experts, 4608, 160] */
  DS_TENSOR_MOE_W2 = 3,        /* FP4x2 [experts, 5120, 1152] */
  DS_TENSOR_MOE_W2_SCALE = 4,  /* UE8M0 [experts, 5120, 72] */
  DS_TENSOR_MOE_GATE = 5,      /* BF16 [384, 5120] */
  DS_TENSOR_ATTN_Q_A = 6,      /* FP8 [1280, 5120] */
  DS_TENSOR_ATTN_Q_B = 7,      /* FP8 [32768, 1280] */
  DS_TENSOR_ATTN_KV = 8,       /* FP8 [512, 5120], SWA branch */
  DS_TENSOR_ATTN_O_A = 9,      /* FP8 [8192, 4096] */
  DS_TENSOR_ATTN_O_B = 10,     /* FP8 [5120, 8192] */
  DS_TENSOR_INDEXER_Q = 11,    /* FP8 [4096, 1280] */
  DS_TENSOR_INDEXER_K = 12,    /* BF16 [128, 512] */
  DS_TENSOR_ENGRAM = 13,       /* FP8 [vocab, 256]; host memory, not HBM */
  DS_TENSOR_ATTN_NORM = 14,
  DS_TENSOR_FFN_NORM = 15,
  DS_TENSOR_Q_NORM = 16,
  DS_TENSOR_KV_NORM = 17,
  DS_TENSOR_ATTN_Q_A_SCALE = 18,
  DS_TENSOR_ATTN_Q_B_SCALE = 19,
  DS_TENSOR_ATTN_KV_SCALE = 20,
  DS_TENSOR_ATTN_O_A_SCALE = 21,
  DS_TENSOR_ATTN_O_B_SCALE = 22,
  DS_TENSOR_ATTN_SINK = 23, /* F32 [64] */
  DS_TENSOR_INDEXER_Q_SCALE = 24,
  DS_TENSOR_INDEXER_K_NORM = 25,
  DS_TENSOR_INDEXER_WEIGHTS = 26, /* BF16 [32, 5120] */
  DS_TENSOR_COMPRESSOR_KV = 27,   /* BF16 [512, 5120] */
  DS_TENSOR_COMPRESSOR_NORM = 28,
  DS_TENSOR_MOE_GATE_BIAS = 29,    /* F32 [384] */
  DS_TENSOR_MOE_GATE_BIAS_VL = 30, /* F32 [384] */
  DS_TENSOR_SHARED_W1 = 31,        /* FP8 [2304, 5120] */
  DS_TENSOR_SHARED_W2 = 32,        /* FP8 [5120, 2304] */
  DS_TENSOR_SHARED_W3 = 33,        /* FP8 [2304, 5120] */
  DS_TENSOR_SHARED_W1_SCALE = 34,
  DS_TENSOR_SHARED_W2_SCALE = 35,
  DS_TENSOR_SHARED_W3_SCALE = 36,
  DS_TENSOR_HC_ATTN_BASE = 37, /* F32 [24] */
  DS_TENSOR_HC_ATTN_FN = 38,   /* F32 [24, 20480] */
  DS_TENSOR_HC_ATTN_SCALE = 39,
  DS_TENSOR_HC_FFN_BASE = 40,
  DS_TENSOR_HC_FFN_FN = 41,
  DS_TENSOR_HC_FFN_SCALE = 42,
  DS_TENSOR_EMBED = 43,      /* BF16 [129280, 5120] */
  DS_TENSOR_FINAL_NORM = 44, /* BF16 [5120] */
  DS_TENSOR_HEAD = 45,       /* BF16 [129280, 5120] */
  DS_TENSOR_COMPRESSOR_GATE = 46, /* BF16 [512, 5120], layers 2, 8 and 14 */
  /* Only in the DSpark draft layers (mtp.N, layer_idx 40 + N). */
  DS_TENSOR_DRAFT_PROJ = 47,       /* FP8 [5120, 15360] */
  DS_TENSOR_DRAFT_PROJ_SCALE = 48, /* UE8M0 [160, 480] */
  DS_TENSOR_DRAFT_PROJ_NORM = 49,  /* BF16 [5120] */
  DS_TENSOR_DRAFT_NORM = 50,       /* BF16 [5120] */
  DS_TENSOR_CONFIDENCE = 51,       /* BF16 [1, 5376] */
  DS_TENSOR_MARKOV_EMBED = 52,     /* BF16 [129280, 256] */
  DS_TENSOR_MARKOV_HEAD = 53       /* BF16 [129280, 256] */
} DsTensorKind;

/* A weight resident in HBM. The host owns device_ptr for the whole process
 * lifetime: plugins borrow it and must never free or reallocate it. 32 bytes. */
typedef struct DsWeightHandle {
  uint64_t device_ptr; /* CUdeviceptr */
  uint64_t byte_size;
  uint32_t dtype;     /* DsDtype */
  int32_t layer_idx;  /* -1 = not tied to a layer (embeddings, lm_head) */
  uint32_t kind;      /* DsTensorKind */
  uint32_t row_bytes; /* stride of the innermost row; 0 when not a matrix */
} DsWeightHandle;

DS_STATIC_ASSERT(sizeof(DsWeightHandle) == 32, "DsWeightHandle must be 32 bytes");

#ifdef __cplusplus
}
#endif

#endif /* DS_BATCH_PLAN_H */
