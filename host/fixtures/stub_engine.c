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
 * reply called for. DS_STUB_LOG names a file that gets one line per call.
 *
 *   DS_STUB_LOAD_MS   how long create takes
 *   DS_STUB_STEP_US   how long a decode step takes
 *   DS_STUB_FAIL_AT   decode step that ends in DS_ENGINE_ERR_RUNTIME, counted from 1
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
  int max_seqs, max_seq_len, decodes, fail_at;
  useconds_t step_us;
  int32_t **tokens; /* what each sequence holds */
  int *len, *prompt; /* and how much of it is prompt */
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
  e->fail_at = env_int("DS_STUB_FAIL_AT");
  e->tokens = calloc((size_t)e->max_seqs, sizeof *e->tokens);
  e->len = calloc((size_t)e->max_seqs, sizeof *e->len);
  e->prompt = calloc((size_t)e->max_seqs, sizeof *e->prompt);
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
  free(e);
}

int32_t ds_engine_vocab_size(const ds_engine *e) { return (void)e, VOCAB; }

int32_t ds_engine_prefill(ds_engine *e, int32_t s, const int32_t *tokens, int32_t n, int32_t *next, float *logits) {
  ENTER(e);
  fprintf(e->log, "prefill seq=%d n=%d logits=%d\n", s, n, logits != NULL);
  if (s < 0 || s >= e->max_seqs || n < 1) FAIL(e, DS_ENGINE_ERR_ARG, "sequence %d or length %d is out of range", s, n);
  if (e->len[s] + n > e->max_seq_len) FAIL(e, DS_ENGINE_ERR_CAPACITY, "sequence %d is full", s);
  if (e->len[s] != e->prompt[s]) FAIL(e, DS_ENGINE_ERR_ARG, "sequence %d still holds an old reply", s);
  for (int i = 0; i < n; ++i)
    if (tokens[i] < 0 || tokens[i] >= VOCAB) FAIL(e, DS_ENGINE_ERR_ARG, "token %d is not in the vocabulary", tokens[i]);
  memcpy(e->tokens[s] + e->len[s], tokens, (size_t)n * sizeof *tokens);
  e->prompt[s] = e->len[s] += n;
  *next = answer(e, s, logits);
  e->stats.prefill_tokens += (uint64_t)n;
  e->stats.prefill_seconds += n * 1e-6;
  atomic_store(&e->busy, 0);
  return DS_ENGINE_OK;
}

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

int32_t ds_engine_seq_len(const ds_engine *e, int32_t s) { return s < 0 || s >= e->max_seqs ? DS_ENGINE_ERR_ARG : e->len[s]; }

int32_t ds_engine_seq_reset(ds_engine *e, int32_t s) {
  ENTER(e);
  fprintf(e->log, "reset seq=%d\n", s);
  if (s < 0 || s >= e->max_seqs) FAIL(e, DS_ENGINE_ERR_ARG, "sequence %d is out of range", s);
  e->len[s] = e->prompt[s] = 0;
  atomic_store(&e->busy, 0);
  return DS_ENGINE_OK;
}

void ds_engine_get_stats(const ds_engine *e, ds_engine_stats *out) { *out = e->stats; }
const char *ds_engine_last_error(const ds_engine *e) { return e->error; }
