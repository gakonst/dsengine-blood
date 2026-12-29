/* C ABI of libds_engine.so: DeepSeek-V4.1-Flash-1214 on tensor-parallel GPUs.
 *
 * Load with dlopen(RTLD_NOW | RTLD_LOCAL). An engine owns its GPUs, weights and caches. Calls on one
 * engine must not overlap; the engine runs its own thread per GPU.
 *
 * A sequence is an integer in [0, max_seqs). ds_engine_prefill appends tokens to it, so a long
 * prompt or a new chat turn is just another call. ds_engine_decode_step appends one token to each
 * of several sequences. Both return the greedy next token and, if asked, the full logits.
 *
 * Every function returning int32_t returns DS_ENGINE_OK or a negative code; ds_engine_last_error
 * then describes it.
 */
#ifndef DS_ENGINE_H
#define DS_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DS_ENGINE_ABI_VERSION 1u
#define DS_ENGINE_API __attribute__((visibility("default")))

enum {
  DS_ENGINE_OK = 0,
  DS_ENGINE_ERR_ARG = -1,      /* bad argument; the engine is unchanged */
  DS_ENGINE_ERR_CAPACITY = -2, /* sequence would exceed max_seq_len; unchanged */
  DS_ENGINE_ERR_RUNTIME = -3   /* CUDA or I/O failure; destroy the engine */
};

typedef struct ds_engine ds_engine;

#define DS_ENGINE_NO_DRAFT 1u

/* Zero-initialise, set struct_size and model_dir; every other zero means the default. */
typedef struct ds_engine_config {
  uint32_t struct_size;      /* sizeof(ds_engine_config) */
  uint32_t flags;            /* optional DS_ENGINE_NO_DRAFT */
  const char *model_dir;     /* directory holding config.json and *.safetensors */
  const char *token_map;     /* tables/token_map.bin; default: next to the library */
  int32_t gpus[8];           /* device ordinals, used when num_gpus > 0 */
  int32_t num_gpus;          /* 1, 2, 4 or 8; default 4 (devices 0-3) */
  int32_t max_seqs;          /* default 4 */
  int32_t max_seq_len;       /* default 65536 */
  int32_t max_batch_tokens;  /* tokens per internal prefill chunk; default 4096 */
  int32_t layer_begin;       /* load only layers [begin, end); default all 40 */
  int32_t layer_end;
  int32_t no_engram;         /* 1 = skip the n-gram tables (test only: changes the output) */
  /* 1 = keep non-BOS tokens away from the 22 experts that act as attention-sink amplifiers for BOS.
   * The released 1214 weights route some early tokens of short prompts to them, which collapses the
   * next-token distribution ("How can\n can I"); the reference implementation does the same. Off by
   * default because it departs from the reference; recommended for serving. */
  int32_t bos_expert_guard;
} ds_engine_config;

typedef struct ds_engine_stats {
  double load_seconds;
  double prefill_seconds; /* totals since create */
  double decode_seconds;
  uint64_t prefill_tokens;
  uint64_t decode_tokens;
  uint64_t weight_bytes;
} ds_engine_stats;

DS_ENGINE_API uint32_t ds_engine_abi_version(void);

/* NULL on failure, with the reason in err when err is not NULL. */
DS_ENGINE_API ds_engine *ds_engine_create(const ds_engine_config *config, char *err, size_t err_len);
DS_ENGINE_API void ds_engine_destroy(ds_engine *engine);

DS_ENGINE_API int32_t ds_engine_vocab_size(const ds_engine *engine);

/* Appends n tokens to seq. logits is NULL or room for vocab_size floats (last position). */
DS_ENGINE_API int32_t ds_engine_prefill(ds_engine *engine, int32_t seq, const int32_t *tokens, int32_t n,
                                        int32_t *next_token, float *logits);

/* Optional ABI v1 symbol. Append lens[i] tokens to each distinct seqs[i].
 * Validate the entire batch before appending. Either output may be NULL;
 * otherwise next_tokens has n entries and logits has n * vocab_size floats. */
DS_ENGINE_API int32_t ds_engine_prefill_batch(
    ds_engine *engine, int32_t n, const int32_t *seqs,
    const int32_t *const *tokens, const int32_t *lens,
    int32_t *next_tokens, float *logits);

/* Appends tokens[i] to seqs[i] for i < n; seqs must be distinct. next_tokens has n entries.
 * logits is NULL or room for n * vocab_size floats. */
DS_ENGINE_API int32_t ds_engine_decode_step(ds_engine *engine, int32_t n, const int32_t *seqs,
                                            const int32_t *tokens, int32_t *next_tokens, float *logits);

/* Optional symbol. Appends each input and greedily verifies up to
 * max_out_per_seq - 1 more tokens. seqs must be distinct. On success
 * 1 <= out_counts[i] <= max_out_per_seq, and the sequence length grows
 * by exactly out_counts[i]. Row i starts at out_tokens + i * max_out_per_seq.
 * Its final prediction has NOT been appended: feed it on the next call.
 * Each row is independently capped by the remaining sequence capacity. */
DS_ENGINE_API int32_t ds_engine_decode_step_multi(
    ds_engine *engine, int32_t n, const int32_t *seqs, const int32_t *tokens,
    int32_t max_out_per_seq, int32_t *out_tokens, int32_t *out_counts);

/* Tokens currently held by seq, or a negative code. */
DS_ENGINE_API int32_t ds_engine_seq_len(const ds_engine *engine, int32_t seq);
/* Empties seq so it can be reused. */
DS_ENGINE_API int32_t ds_engine_seq_reset(ds_engine *engine, int32_t seq);
/* Cuts seq back to at most new_len tokens, so that a prompt with the same start can go on from there.
 * Returns the length kept, or a negative code. It can be less than new_len, even 0: an engine may only be
 * able to go back to some positions. The caller appends whatever is missing. A new_len beyond the end
 * changes nothing. Libraries from before this call lack the symbol, so look it up as optional. */
DS_ENGINE_API int32_t ds_engine_seq_truncate(ds_engine *engine, int32_t seq, int32_t new_len);

DS_ENGINE_API void ds_engine_get_stats(const ds_engine *engine, ds_engine_stats *out);
DS_ENGINE_API const char *ds_engine_last_error(const ds_engine *engine);

#ifdef __cplusplus
}
#endif
#endif /* DS_ENGINE_H */
