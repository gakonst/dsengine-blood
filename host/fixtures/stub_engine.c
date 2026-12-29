/* A libds_engine.so without a model or a GPU, for host/e2e_engine.py.
 *
 *   cc -std=gnu11 -O1 -shared -fPIC -I../engine_cu fixtures/stub_engine.c -o libds_engine_stub.so
 *
 * It answers a chat prompt with the last user message, first as reasoning if the prompt
 * opens a think block and then as the answer. It answers any other prompt with a copy of
 * it. Every reply ends with the end-of-sentence token.
 *
 * It checks what the header asks of a caller and refuses the call otherwise: calls never
 * overlap, sequences are distinct and in range, and the token fed back is the one the
 * reply called for. DS_STUB_LOG names a file that gets one line per call. A prefill line has
 * the length of the sequence after the call and a hash of all its tokens, so a test can tell
 * whether a reused sequence holds just what a fresh one would.
 *
 * Built with -DSTUB_MULTI it exports the optional ds_engine_decode_step_multi, returning
 * STUB_MULTI_K tokens per sequence (a single integer or comma-separated list like "1,3,2,4").
 *
 * Built with -DSTUB_TRUNCATE it also has the optional ds_engine_seq_truncate, with the limits
 * of a real engine: even lengths only, and further back than DS_STUB_RING tokens only to the
 * end of the last prefill or a multiple of 4096.
 *
 *   DS_STUB_LOAD_MS   how long create takes
 *   DS_STUB_STEP_US   how long a decode step takes
 *   DS_STUB_CHUNK_US  how long a prefill call takes
 *   DS_STUB_FAIL_AT   decode step that ends in DS_ENGINE_ERR_RUNTIME, counted from 1
 *   DS_STUB_REFUSE    prompt length that ds_engine_prefill refuses with DS_ENGINE_ERR_ARG
 *   DS_STUB_RING      how far back a cut can go freely, 8192 by default
 */
#include "ds_engine.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

_Static_assert(sizeof(ds_engine_config) == 88, "DsEngineConfig in host/engine_lib.blood has 88 bytes");
_Static_assert(offsetof(ds_engine_config, gpus) == 24, "gpus offset");
_Static_assert(offsetof(ds_engine_config, bos_expert_guard) == 84, "bos_expert_guard offset");
_Static_assert(sizeof(ds_engine_stats) == 48, "DsEngineStats in host/engine_lib.blood has 48 bytes");

enum { VOCAB = 129280, EOS = 1, USER = 128803, ASSISTANT = 128804, THINK = 128821, END_THINK = 128822 };

struct ds_engine {
  int max_seqs, max_seq_len, decodes, fail_at, refuse, ring, max_prefill_batch;
  int multi_ks[64], multi_ks_len;
  useconds_t step_us, chunk_us;
  int32_t **tokens; /* what each sequence holds */
  int *len, *prompt; /* and how much of it is prompt */
  int *mark;         /* where the last prefill ended, as far as a cut may go back to it */
  atomic_int busy;
  FILE *log;
  ds_engine_stats stats;
  char error[256];
};

static int env_int(const char *name) {
  const char *v = getenv(name);
  return v ? atoi(v) : 0;
}

#define FAIL(e, code, ...) return snprintf((e)->error, sizeof(e)->error, __VA_ARGS__), atomic_store(&(e)->busy, 0), (code)
#define ENTER(e)                                             \
  if (atomic_exchange(&(e)->busy, 1)) {                      \
    fprintf(stderr, "stub engine: calls overlap\n");         \
    abort();                                                 \
  }

/* Token k of the reply to sequence s. */
static int32_t reply(const ds_engine *e, int s, int k) {
  const int32_t *t = e->tokens[s];
  int n = e->prompt[s], from = 0, to = n, thinks = 0;
  if (n >= 2 && t[n - 2] == ASSISTANT) {
    to = n - 2;
    for (from = to; from > 0 && t[from - 1] != USER; --from) {}
    thinks = t[n - 1] == THINK;
  } else if (t[0] == 0) {
    from = 1;
  }
  int text = to - from;
  if (thinks) {
    if (k == text) return END_THINK;
    if (k > text) k -= text + 1;
  }
  return k < text ? t[from + k] : EOS;
}

static int32_t answer(const ds_engine *e, int s, float *logits) {
  int32_t next = reply(e, s, e->len[s] - e->prompt[s]);
  if (logits) {
    memset(logits, 0, VOCAB * sizeof *logits);
    logits[next] = 60.0f;
  }
  return next;
}

uint32_t ds_engine_abi_version(void) { return DS_ENGINE_ABI_VERSION; }

ds_engine *ds_engine_create(const ds_engine_config *c, char *err, size_t err_len) {
  if (c->struct_size != sizeof *c) {
    snprintf(err, err_len, "ds_engine_config has %u bytes, expected %zu", c->struct_size, sizeof *c);
    return NULL;
  }
  if (!c->model_dir || access(c->model_dir, R_OK)) {
    snprintf(err, err_len, "cannot read %s", c->model_dir ? c->model_dir : "(null)");
    return NULL;
  }
  usleep(1000 * (useconds_t)env_int("DS_STUB_LOAD_MS"));
  ds_engine *e = calloc(1, sizeof *e);
  e->max_seqs = c->max_seqs ? c->max_seqs : 4;
  e->max_seq_len = c->max_seq_len ? c->max_seq_len : 65536;
  e->step_us = (useconds_t)env_int("DS_STUB_STEP_US");
  e->chunk_us = (useconds_t)env_int("DS_STUB_CHUNK_US");
  e->fail_at = env_int("DS_STUB_FAIL_AT");
  e->refuse = env_int("DS_STUB_REFUSE");
  e->ring = getenv("DS_STUB_RING") ? env_int("DS_STUB_RING") : 8192;
  const char *mk = getenv("STUB_MULTI_K");
  if (mk && *mk) {
    const char *p = mk;
    while (*p && e->multi_ks_len < 64) {
      char *end = NULL;
      long v = strtol(p, &end, 10);
      if (end == p) break;
      if (v < 1) v = 1;
      e->multi_ks[e->multi_ks_len++] = (int)v;
      p = *end == ',' ? end + 1 : end;
    }
  }
  e->tokens = calloc((size_t)e->max_seqs, sizeof *e->tokens);
  e->len = calloc((size_t)e->max_seqs, sizeof *e->len);
  e->prompt = calloc((size_t)e->max_seqs, sizeof *e->prompt);
  e->mark = calloc((size_t)e->max_seqs, sizeof *e->mark);
  for (int s = 0; s < e->max_seqs; ++s) e->tokens[s] = malloc((size_t)e->max_seq_len * sizeof(int32_t));
  e->stats.load_seconds = 0.5;
  e->stats.weight_bytes = 12345;
  const char *log = getenv("DS_STUB_LOG");
  e->log = fopen(log ? log : "/dev/null", "w");
  setvbuf(e->log, NULL, _IOLBF, 0);
  fprintf(e->log, "create gpus=");
  for (int i = 0; i < c->num_gpus; ++i) fprintf(e->log, i ? ",%d" : "%d", c->gpus[i]);
  fprintf(e->log, " max_seqs=%d max_seq_len=%d max_batch_tokens=%d layers=%d:%d no_engram=%d bos_expert_guard=%d\n", c->max_seqs,
          c->max_seq_len, c->max_batch_tokens, c->layer_begin, c->layer_end, c->no_engram, c->bos_expert_guard);
  return e;
}

void ds_engine_destroy(ds_engine *e) {
  ENTER(e);
  fprintf(e->log, "destroy\n");
  fclose(e->log);
  for (int s = 0; s < e->max_seqs; ++s) free(e->tokens[s]);
  free(e->tokens);
  free(e->len);
  free(e->prompt);
  free(e->mark);
  free(e);
}

int32_t ds_engine_vocab_size(const ds_engine *e) { return (void)e, VOCAB; }

static unsigned long long hash(const int32_t *t, int n) {
  unsigned long long h = 14695981039346656037ull;
  for (int i = 0; i < n; ++i) h = (h ^ (uint32_t)t[i]) * 1099511628211ull;
  return h;
}

int32_t ds_engine_prefill(ds_engine *e, int32_t s, const int32_t *tokens, int32_t n, int32_t *next, float *logits) {
  ENTER(e);
  if (s < 0 || s >= e->max_seqs || n < 1) FAIL(e, DS_ENGINE_ERR_ARG, "sequence %d or length %d is out of range", s, n);
  if (e->len[s] + n > e->max_seq_len) FAIL(e, DS_ENGINE_ERR_CAPACITY, "sequence %d is full", s);
  if (e->chunk_us) usleep(e->chunk_us);
  if (n == e->refuse) FAIL(e, DS_ENGINE_ERR_ARG, "injected refusal");
  for (int i = 0; i < n; ++i)
    if (tokens[i] < 0 || tokens[i] >= VOCAB) FAIL(e, DS_ENGINE_ERR_ARG, "token %d is not in the vocabulary", tokens[i]);
  memcpy(e->tokens[s] + e->len[s], tokens, (size_t)n * sizeof *tokens);
  e->prompt[s] = e->len[s] += n;
  e->mark[s] = e->len[s] > 2 ? (e->len[s] - 2) & ~1 : 0;
  fprintf(e->log, "prefill seq=%d n=%d logits=%d len=%d hash=%016llx\n", s, n, logits != NULL, e->len[s], hash(e->tokens[s], e->len[s]));
  *next = answer(e, s, logits);
  e->stats.prefill_tokens += (uint64_t)n;
  e->stats.prefill_seconds += n * 1e-6;
  atomic_store(&e->busy, 0);
  return DS_ENGINE_OK;
}

#ifdef STUB_PREFILL_BATCH
DS_ENGINE_API int32_t ds_engine_prefill_batch(
    ds_engine *e, int32_t n, const int32_t *seqs,
    const int32_t *const *tokens, const int32_t *lens,
    int32_t *next_tokens, float *logits);
int32_t ds_engine_prefill_batch(
    ds_engine *e, int32_t n, const int32_t *seqs,
    const int32_t *const *tokens, const int32_t *lens,
    int32_t *next_tokens, float *logits) {
  ENTER(e);
  if (n < 1 || n > e->max_seqs || !seqs || !tokens || !lens)
    FAIL(e, DS_ENGINE_ERR_ARG, "invalid batch n=%d", n);
  for (int i = 0; i < n; ++i) {
    int s = seqs[i];
    if (s < 0 || s >= e->max_seqs) FAIL(e, DS_ENGINE_ERR_ARG, "sequence %d is out of range", s);
    for (int j = 0; j < i; ++j)
      if (seqs[j] == s) FAIL(e, DS_ENGINE_ERR_ARG, "sequence %d is listed twice", s);
    if (lens[i] < 1 || !tokens[i]) FAIL(e, DS_ENGINE_ERR_ARG, "length %d is out of range", lens[i]);
    if (e->len[s] + lens[i] > e->max_seq_len) FAIL(e, DS_ENGINE_ERR_CAPACITY, "sequence %d is full", s);
    if (lens[i] == e->refuse) FAIL(e, DS_ENGINE_ERR_ARG, "injected refusal");
    for (int k = 0; k < lens[i]; ++k)
      if (tokens[i][k] < 0 || tokens[i][k] >= VOCAB)
        FAIL(e, DS_ENGINE_ERR_ARG, "token %d is not in the vocabulary", tokens[i][k]);
  }
  if (e->chunk_us) usleep(e->chunk_us);
  if (n > e->max_prefill_batch) e->max_prefill_batch = n;
  uint64_t total = 0;
  for (int i = 0; i < n; ++i) {
    int s = seqs[i];
    int len = lens[i];
    memcpy(e->tokens[s] + e->len[s], tokens[i], (size_t)len * sizeof(int32_t));
    e->prompt[s] = e->len[s] += len;
    e->mark[s] = e->len[s] > 2 ? (e->len[s] - 2) & ~1 : 0;
    int32_t pred = answer(e, s, logits ? logits + (size_t)i * VOCAB : NULL);
    if (next_tokens) next_tokens[i] = pred;
    total += (uint64_t)len;
  }
  fprintf(e->log, "prefill_batch n=%d total=%llu max=%d logits=%d seqs=",
          n, (unsigned long long)total, e->max_prefill_batch, logits != NULL);
  for (int i = 0; i < n; ++i) fprintf(e->log, i ? ",%d" : "%d", seqs[i]);
  fprintf(e->log, " lens=");
  for (int i = 0; i < n; ++i) fprintf(e->log, i ? ",%d" : "%d", lens[i]);
  fprintf(e->log, "\n");
  e->stats.prefill_tokens += total;
  e->stats.prefill_seconds += (double)total * 1e-6;
  atomic_store(&e->busy, 0);
  return DS_ENGINE_OK;
}
#endif

int32_t ds_engine_decode_step(ds_engine *e, int32_t n, const int32_t *seqs, const int32_t *tokens, int32_t *next, float *logits) {
  ENTER(e);
  fprintf(e->log, "decode n=%d logits=%d seqs=", n, logits != NULL);
  for (int i = 0; i < n; ++i) fprintf(e->log, i ? ",%d" : "%d", seqs[i]);
  fprintf(e->log, "\n");
  if (e->step_us) usleep(e->step_us);
  if (++e->decodes == e->fail_at) FAIL(e, DS_ENGINE_ERR_RUNTIME, "injected failure");
  for (int i = 0; i < n; ++i) {
    int s = seqs[i];
    if (s < 0 || s >= e->max_seqs || !e->len[s]) FAIL(e, DS_ENGINE_ERR_ARG, "sequence %d has no prompt", s);
    for (int j = 0; j < i; ++j)
      if (seqs[j] == s) FAIL(e, DS_ENGINE_ERR_ARG, "sequence %d is listed twice", s);
    if (e->len[s] >= e->max_seq_len) FAIL(e, DS_ENGINE_ERR_CAPACITY, "sequence %d is full", s);
    int32_t want = reply(e, s, e->len[s] - e->prompt[s]);
    if (tokens[i] != want) FAIL(e, DS_ENGINE_ERR_ARG, "sequence %d was fed token %d instead of %d", s, tokens[i], want);
  }
  for (int i = 0; i < n; ++i) {
    e->tokens[seqs[i]][e->len[seqs[i]]++] = tokens[i];
    next[i] = answer(e, seqs[i], logits ? logits + (size_t)i * VOCAB : NULL);
  }
  e->stats.decode_tokens += (uint64_t)n;
  e->stats.decode_seconds += e->step_us * 1e-6;
  atomic_store(&e->busy, 0);
  return DS_ENGINE_OK;
}

#ifdef STUB_MULTI
DS_ENGINE_API int32_t ds_engine_decode_step_multi(ds_engine *e, int32_t n, const int32_t *seqs, const int32_t *tokens,
                                                  int32_t max_out_per_seq, int32_t *out_tokens, int32_t *out_counts);
int32_t ds_engine_decode_step_multi(ds_engine *e, int32_t n, const int32_t *seqs, const int32_t *tokens,
                                    int32_t max_out_per_seq, int32_t *out_tokens, int32_t *out_counts) {
  ENTER(e);
  fprintf(e->log, "decode_multi n=%d max_out=%d seqs=", n, max_out_per_seq);
  for (int i = 0; i < n; ++i) fprintf(e->log, i ? ",%d" : "%d", seqs[i]);
  fprintf(e->log, "\n");
  if (e->step_us) usleep(e->step_us);
  if (++e->decodes == e->fail_at) FAIL(e, DS_ENGINE_ERR_RUNTIME, "injected failure");
  if (n < 0 || max_out_per_seq < 1) FAIL(e, DS_ENGINE_ERR_ARG, "invalid n=%d or max_out=%d", n, max_out_per_seq);
  for (int i = 0; i < n; ++i) {
    int s = seqs[i];
    if (s < 0 || s >= e->max_seqs || !e->len[s]) FAIL(e, DS_ENGINE_ERR_ARG, "sequence %d has no prompt", s);
    for (int j = 0; j < i; ++j)
      if (seqs[j] == s) FAIL(e, DS_ENGINE_ERR_ARG, "sequence %d is listed twice", s);
    if (e->len[s] >= e->max_seq_len) FAIL(e, DS_ENGINE_ERR_CAPACITY, "sequence %d is full", s);
    int32_t want = reply(e, s, e->len[s] - e->prompt[s]);
    if (tokens[i] != want) FAIL(e, DS_ENGINE_ERR_ARG, "sequence %d was fed token %d instead of %d", s, tokens[i], want);
  }
  uint64_t total_tokens = 0;
  for (int i = 0; i < n; ++i) {
    int s = seqs[i];
    int k = e->multi_ks_len > 0 ? e->multi_ks[(i + e->decodes - 1) % e->multi_ks_len] : 1;
    if (k < 1) k = 1;
    if (k > max_out_per_seq) k = max_out_per_seq;
    int room = e->max_seq_len - e->len[s];
    if (k > room) k = room;
    int32_t cur = tokens[i];
    int32_t *dst = out_tokens + (size_t)i * (size_t)max_out_per_seq;
    for (int j = 0; j < k; ++j) {
      e->tokens[s][e->len[s]++] = cur;
      int32_t pred = answer(e, s, NULL);
      dst[j] = pred;
      cur = pred;
    }
    out_counts[i] = k;
    total_tokens += (uint64_t)k;
  }
  e->stats.decode_tokens += total_tokens;
  e->stats.decode_seconds += e->step_us * 1e-6;
  atomic_store(&e->busy, 0);
  return DS_ENGINE_OK;
}
#endif

int32_t ds_engine_seq_len(const ds_engine *e, int32_t s) { return s < 0 || s >= e->max_seqs ? DS_ENGINE_ERR_ARG : e->len[s]; }

int32_t ds_engine_seq_reset(ds_engine *e, int32_t s) {
  ENTER(e);
  fprintf(e->log, "reset seq=%d\n", s);
  if (s < 0 || s >= e->max_seqs) FAIL(e, DS_ENGINE_ERR_ARG, "sequence %d is out of range", s);
  e->len[s] = e->prompt[s] = e->mark[s] = 0;
  atomic_store(&e->busy, 0);
  return DS_ENGINE_OK;
}

#ifdef STUB_TRUNCATE
DS_ENGINE_API int32_t ds_engine_seq_truncate(ds_engine *e, int32_t s, int32_t n);
int32_t ds_engine_seq_truncate(ds_engine *e, int32_t s, int32_t n) {
  ENTER(e);
  if (s < 0 || s >= e->max_seqs || n < 0) FAIL(e, DS_ENGINE_ERR_ARG, "sequence %d or length %d is out of range", s, n);
  int left = e->len[s];
  if (n < left) {
    left = n & ~1;
    if (e->len[s] - n > e->ring) left = e->mark[s] <= n && e->mark[s] > n / 4096 * 4096 ? e->mark[s] : n / 4096 * 4096;
  }
  fprintf(e->log, "truncate seq=%d to=%d left=%d\n", s, n, left);
  if (left < e->len[s]) e->len[s] = left;
  if (e->prompt[s] > left) e->prompt[s] = left;
  if (e->mark[s] > left) e->mark[s] = 0;
  atomic_store(&e->busy, 0);
  return left;
}
#endif

void ds_engine_get_stats(const ds_engine *e, ds_engine_stats *out) { *out = e->stats; }
const char *ds_engine_last_error(const ds_engine *e) { return e->error; }
