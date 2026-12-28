/* GENERATED from the core package by dscore.gen_header.main. Do not edit.
 *
 * Byte layout of the slab arena that kv_pool_base_ptr and swa_pool_base_ptr address.
 * indexer_pool_base_ptr is that base plus index_offset.
 *
 * slot_mapping[i] = block * block_tokens + position % block_tokens
 * swa_slot_mapping[i] = ring * ring_tokens + position % ring_tokens
 * KV row: block * block_stride + kv_source_offset[s] + (position % block_tokens) / ratio * kv_row_bytes
 * Ring row: ring * slab_bytes + layer * ring_layer_stride + position % ring_tokens * 528
 * A ring also gives the read slots: position p of the row sits at p % ring_tokens.
 */
#ifndef DS_SLAB_LAYOUT_H
#define DS_SLAB_LAYOUT_H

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

typedef struct DsSlabLayout {
    uint64_t slab_bytes;
    uint64_t block_stride;
    uint64_t ring_layer_stride;
    uint64_t state_offset;
    uint64_t index_offset;
    uint32_t num_slabs;
    uint32_t blocks_per_slab;
    uint32_t block_tokens;
    uint32_t ring_tokens;
    uint32_t state_tokens;
    uint32_t swa_layers;
    uint32_t kv_row_bytes;
    uint32_t index_row_bytes;
    uint32_t kv_source_offset[4];
    uint32_t index_source_offset[4];
} DsSlabLayout;
_Static_assert(sizeof(DsSlabLayout) == 104, "DsSlabLayout: size");
_Static_assert(_Alignof(DsSlabLayout) == 8, "DsSlabLayout: align");
_Static_assert(offsetof(DsSlabLayout, slab_bytes) == 0, "DsSlabLayout.slab_bytes: offset");
_Static_assert(offsetof(DsSlabLayout, block_stride) == 8, "DsSlabLayout.block_stride: offset");
_Static_assert(offsetof(DsSlabLayout, ring_layer_stride) == 16, "DsSlabLayout.ring_layer_stride: offset");
_Static_assert(offsetof(DsSlabLayout, state_offset) == 24, "DsSlabLayout.state_offset: offset");
_Static_assert(offsetof(DsSlabLayout, index_offset) == 32, "DsSlabLayout.index_offset: offset");
_Static_assert(offsetof(DsSlabLayout, num_slabs) == 40, "DsSlabLayout.num_slabs: offset");
_Static_assert(offsetof(DsSlabLayout, blocks_per_slab) == 44, "DsSlabLayout.blocks_per_slab: offset");
_Static_assert(offsetof(DsSlabLayout, block_tokens) == 48, "DsSlabLayout.block_tokens: offset");
_Static_assert(offsetof(DsSlabLayout, ring_tokens) == 52, "DsSlabLayout.ring_tokens: offset");
_Static_assert(offsetof(DsSlabLayout, state_tokens) == 56, "DsSlabLayout.state_tokens: offset");
_Static_assert(offsetof(DsSlabLayout, swa_layers) == 60, "DsSlabLayout.swa_layers: offset");
_Static_assert(offsetof(DsSlabLayout, kv_row_bytes) == 64, "DsSlabLayout.kv_row_bytes: offset");
_Static_assert(offsetof(DsSlabLayout, index_row_bytes) == 68, "DsSlabLayout.index_row_bytes: offset");
_Static_assert(offsetof(DsSlabLayout, kv_source_offset) == 72, "DsSlabLayout.kv_source_offset: offset");
_Static_assert(offsetof(DsSlabLayout, index_source_offset) == 88, "DsSlabLayout.index_source_offset: offset");

#ifdef DS_UNDEF_STATIC_ASSERT
#undef _Static_assert
#undef DS_UNDEF_STATIC_ASSERT
#endif
#ifdef DS_UNDEF_ALIGNOF
#undef _Alignof
#undef DS_UNDEF_ALIGNOF
#endif

#endif /* DS_SLAB_LAYOUT_H */
