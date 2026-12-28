/* ds_kernel_io.h: runtime tensors the plugins read or write beyond DsBatchPlan.
 *
 * DsBatchPlan has no activation pointers, so they travel in the DsWeightHandle array of run() under kinds >= 0x100.
 * DsTensorKind (abi/) keeps every value below that. T = plan->num_tokens queries, S = plan->num_seqs, H = 64 heads,
 * D = 512. All pointers are device pointers.
 *
 * Row formats: FP8 window row 528 B = 512 E4M3 + 16 UE8M0 (block 32); FP4 latent row 288 B = 256 B of E2M1 nibbles
 * (even element low) + 32 E4M3 scales (block 16); FP4 index row 68 B = 64 B of nibbles + 4 UE8M0 (block 32).
 * Slabs: row = block * kv_block_size + offset, block ids are 1-based, block 0 is the null block.
 */
#ifndef DS_KERNEL_IO_H
#define DS_KERNEL_IO_H

#define DS_IO_INDEX_TOPK 512 /* index_topk */

typedef enum DsIoKind {
  DS_IO_ATTN_Q = 0x100,        /* bf16 [T, H, D], after RoPE */
  DS_IO_ATTN_SINK = 0x101,     /* f32 [H], layers.N.attn.attn_sink */
  DS_IO_ATTN_OUT = 0x102,      /* out: bf16 [T, H, D], before the inverse RoPE */
  DS_IO_KV_CHUNK = 0x103,      /* FP8 window rows of this step's own tokens [Tk, 528] */
  DS_IO_CU_KV_CHUNK = 0x104,   /* i32 [S + 1], row ranges of KV_CHUNK; absent = cu_seqlens_q */
  DS_IO_KV_CHUNK_POS = 0x105,  /* i32 [S], position of each sequence's first KV_CHUNK row */
  DS_IO_QUERY_INDEX = 0x106,   /* i32 [T], row of indexer_topk for each query (YOCO compaction); absent = t */
  DS_IO_KV_LATENT = 0x107,     /* f32 [T, D], layer-20 latents after norm + RoPE: packed into kv_pool at slot_mapping */
  DS_IO_INDEX_K = 0x108,       /* f32 [T, 128], index keys after norm + RoPE: packed into indexer_pool */
  DS_IO_INDEX_Q = 0x109,       /* FP4 index queries [T, 32, 68] */
  DS_IO_INDEX_W = 0x10A,       /* f32 [T, 32], weights_proj(x) * 128^-0.5 * 32^-0.5 */
  DS_IO_SWA_POS = 0x10B,       /* in/out: i32 [S, R], position held by each SWA ring row, -1 = empty */
  DS_IO_SWA_CKPT = 0x10C,      /* prefix-cache window pages [pages, 128, 528]; row of position p = p % 128 */
  DS_IO_SWA_CKPT_PAGE = 0x10D, /* i32 [S], 1-based page holding each sequence's last 128 window rows */
  DS_IO_PREFIX_LEN = 0x10E,    /* i32 [S], tokens served from the prefix cache */
  DS_IO_VERIFY_TARGET = 0x10F, /* i32 [T], the target model's next token after each position */
  DS_IO_VERIFY_OUT = 0x110,    /* out: i32 [S, 2], {accepted drafts, next token} */

  DS_IO_MOE_X = 0x120,          /* bf16 [T, hidden] */
  DS_IO_MOE_Y = 0x121,          /* out: f32 [T, hidden], routed + shared experts */
  DS_IO_MOE_SHARED_W13 = 0x122, /* FP8 [2 * inter, hidden]: w1 rows, then w3 rows; absent = no shared expert */
  DS_IO_MOE_SHARED_W13_SCALE = 0x123, /* UE8M0 [2 * inter / 32, hidden / 32] */
  DS_IO_MOE_SHARED_W2 = 0x124,        /* FP8 [hidden, inter] */
  DS_IO_MOE_SHARED_W2_SCALE = 0x125   /* UE8M0 [hidden / 32, inter / 32] */
} DsIoKind;

#endif /* DS_KERNEL_IO_H */
