// ds_probe: drive libds_engine.so through its C ABI, loading it with dlopen as the host does.
//
// Reads one prompt per line from stdin as space-separated token ids; prints one line of generated
// ids per prompt on stdout and timings on stderr. tools/probe.py adds the tokenizer.
#include <dlfcn.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "ds_engine.h"

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
  ds_engine_config c{};
  c.struct_size = sizeof c;
  c.model_dir = "/data/models/DeepSeek-V4.1-Flash-1214";
  const char *lib = "./libds_engine.so", *dump = nullptr;
  int max_new = 32, eos = 1, synth = 0, check = 0;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto val = [&] {
      if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); }
      return argv[++i];
    };
    if (a == "--model-dir") c.model_dir = val();
    else if (a == "--lib") lib = val();
    else if (a == "--gpus") {
      std::stringstream ss(val());
      for (std::string g; std::getline(ss, g, ',') && c.num_gpus < 8;) c.gpus[c.num_gpus++] = atoi(g.c_str());
    } else if (a == "--layers") {
      if (sscanf(val(), "%d:%d", &c.layer_begin, &c.layer_end) != 2) return 2;
    } else if (a == "--no-engram") c.no_engram = 1;
    else if (a == "--bos-guard") c.bos_expert_guard = 1;
    else if (a == "--max-new") max_new = atoi(val());
    else if (a == "--max-seq-len") c.max_seq_len = atoi(val());
    else if (a == "--max-batch-tokens") c.max_batch_tokens = atoi(val());
    else if (a == "--ignore-eos") eos = -1;
    else if (a == "--logits") dump = val();  // append each prompt's final logits to FILE as float32
    else if (a == "--check-decode") check = atoi(val());  // compare K decode steps with one prefill
    else if (a == "--synthetic") synth = atoi(val());  // prefill benchmark: repeat the prompt to N tokens
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  void* so = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
  if (!so) { fprintf(stderr, "%s\n", dlerror()); return 1; }
#define SYM(f) auto f = (decltype(&::f))dlsym(so, #f); if (!f) { fprintf(stderr, "missing " #f "\n"); return 1; }
  SYM(ds_engine_create) SYM(ds_engine_destroy) SYM(ds_engine_prefill) SYM(ds_engine_decode_step)
  SYM(ds_engine_seq_reset) SYM(ds_engine_get_stats) SYM(ds_engine_last_error) SYM(ds_engine_vocab_size)
  char err[512] = "";
  ds_engine* e = ds_engine_create(&c, err, sizeof err);
  if (!e) { fprintf(stderr, "create failed: %s\n", err); return 1; }
  ds_engine_stats st;
  ds_engine_get_stats(e, &st);
  fprintf(stderr, "loaded %.1f GB in %.1f s\n", st.weight_bytes / 1e9, st.load_seconds);
  std::vector<float> logits(ds_engine_vocab_size(e));
  int rc = 0;
  for (std::string line; std::getline(std::cin, line);) {
    std::vector<int32_t> ids;
    std::stringstream ss(line);
    for (int t; ss >> t;) ids.push_back(t);
    if (ids.empty()) continue;
    for (size_t i = 0; synth && ids.size() < (size_t)synth; ++i) ids.push_back(ids[i]);
    ds_engine_seq_reset(e, 0);
    int32_t next = -1, seq = 0;
    if (check) {
      // The last K tokens are decoded with their true values, alone and in a batch of two sequences.
      const int n = ids.size(), p = n - check, v = logits.size();
      if (p < 1) { fprintf(stderr, "prompt shorter than --check-decode\n"); rc = 2; break; }
      std::vector<float> one(v), two(2 * v);
      int32_t t[3] = {}, s2[2] = {0, 1};
      ds_engine_seq_reset(e, 1);
      if ((rc = ds_engine_prefill(e, 0, ids.data(), n, &t[0], logits.data()))) break;
      ds_engine_seq_reset(e, 0);
      if ((rc = ds_engine_prefill(e, 0, ids.data(), p, &t[1], nullptr))) break;
      for (int i = p; i < n && !rc; ++i) rc = ds_engine_decode_step(e, 1, &seq, &ids[i], &t[1], one.data());
      if (rc) break;
      if (dump)
        if (FILE* f = fopen(dump, "ab")) fwrite(one.data(), 4, v, f), fclose(f);
      ds_engine_seq_reset(e, 0);
      if ((rc = ds_engine_prefill(e, 0, ids.data(), p, &t[2], nullptr))) break;
      if ((rc = ds_engine_prefill(e, 1, ids.data(), p, &t[2], nullptr))) break;
      for (int i = p; i < n && !rc; ++i) {
        int32_t in[2] = {ids[i], ids[i]}, o[2];
        rc = ds_engine_decode_step(e, 2, s2, in, o, two.data());
        t[2] = o[1];
      }
      if (rc) break;
      auto cmp = [&](const char* what, const float* a, int32_t top) {
        double d = 0, r = 0;
        for (int i = 0; i < v; ++i) d += (a[i] - logits[i]) * (double)(a[i] - logits[i]), r += (double)logits[i] * logits[i];
        printf("check n=%d k=%d %s: top %d vs %d, relative logit difference %.4f\n", n, check, what, top, t[0], std::sqrt(d / r));
      };
      cmp("fused decode", one.data(), t[1]);
      cmp("batched decode", two.data() + v, t[2]);
      fflush(stdout);
      continue;
    }
    double t0 = now();
    if ((rc = ds_engine_prefill(e, 0, ids.data(), ids.size(), &next, logits.data()))) break;
    if (dump)
      if (FILE* f = fopen(dump, "ab")) fwrite(logits.data(), 4, logits.size(), f), fclose(f);
    double t1 = now(), ss2 = 0;
    int bad = 0;
    for (float v : logits) { if (!std::isfinite(v)) ++bad; else ss2 += (double)v * v; }
    fprintf(stderr, "prefill %zu tok in %.2f ms (%.1f tok/s); logits rms=%.4f top=%d (%.3f) nonfinite=%d\n", ids.size(),
            (t1 - t0) * 1e3, ids.size() / (t1 - t0), std::sqrt(ss2 / logits.size()), next, logits[next], bad);
    std::vector<int32_t> out{next};
    t0 = now();
    while ((int)out.size() < max_new && out.back() != eos) {
      int32_t tok = out.back();
      if ((rc = ds_engine_decode_step(e, 1, &seq, &tok, &next, nullptr))) break;
      out.push_back(next);
    }
    t1 = now();
    if (rc) break;
    if (out.size() > 1)
      fprintf(stderr, "decode %zu tok in %.1f ms (%.1f tok/s)\n", out.size() - 1, (t1 - t0) * 1e3, (out.size() - 1) / (t1 - t0));
    for (size_t i = 0; i < out.size(); ++i) printf("%s%d", i ? " " : "", out[i]);
    printf("\n");
    fflush(stdout);
  }
  if (rc) fprintf(stderr, "engine error %d: %s\n", rc, ds_engine_last_error(e));
  ds_engine_destroy(e);
  return rc ? 1 : 0;
}
