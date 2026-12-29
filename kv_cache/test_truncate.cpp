// Checks ds_engine_seq_truncate on real weights.
//
//   g++ -O2 -std=c++17 -I../engine_cu test_truncate.cpp -o build/test_truncate -ldl
//   build/test_truncate LIB [--gpus 4,5,6,7] [--layers A:B] [--seed N] <token ids
//
// Each case builds sequence 0 by writing past a point and cutting back to it, and sequence 1 by
// never having gone past it. The same tokens are then appended to both, and the logits have to
// agree bit for bit. Sequence 2 is left alone and has to stay as it was. The token ids on stdin
// are any long text of at least 12000 tokens.
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "ds_engine.h"

using Tokens = std::vector<int32_t>;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Engine {
#define F(f) decltype(&::f) f
  F(ds_engine_create); F(ds_engine_destroy); F(ds_engine_prefill); F(ds_engine_decode_step); F(ds_engine_seq_reset);
  F(ds_engine_seq_len); F(ds_engine_last_error); F(ds_engine_vocab_size);
#undef F
  int32_t (*truncate)(ds_engine*, int32_t, int32_t);
  ds_engine* e;
  int vocab;
  void ok(int rc, const char* what) const {
    if (rc < 0) { fprintf(stderr, "%s: %s\n", what, ds_engine_last_error(e)); exit(2); }
  }
  void reset(int seq) { ok(ds_engine_seq_reset(e, seq), "reset"); }
  std::vector<float> append(int seq, const Tokens& t, size_t from, size_t to, int* next = nullptr) {
    std::vector<float> l(vocab);
    int32_t n = 0;
    ok(ds_engine_prefill(e, seq, t.data() + from, to - from, &n, l.data()), "prefill");
    if (next) *next = n;
    return l;
  }
  std::vector<float> decode(int seq, int tok) {
    std::vector<float> l(vocab);
    int32_t n = 0;
    ok(ds_engine_decode_step(e, 1, &seq, &tok, &n, l.data()), "decode");
    return l;
  }
  int cut(int seq, int n) {
    const int k = truncate(e, seq, n);
    ok(k, "truncate");
    if (k != ds_engine_seq_len(e, seq)) { fprintf(stderr, "truncate returned %d, but the length is %d\n", k, ds_engine_seq_len(e, seq)); exit(2); }
    return k;
  }
};

struct Diff { bool same; double rel; };
static Diff diff(const std::vector<float>& a, const std::vector<float>& b) {
  double d = 0, n = 0;
  for (size_t i = 0; i < a.size(); ++i) d += double(a[i] - b[i]) * (a[i] - b[i]), n += double(b[i]) * b[i];
  return {!memcmp(a.data(), b.data(), a.size() * 4), std::sqrt(d / n)};
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  ds_engine_config c{};
  c.struct_size = sizeof c;
  c.model_dir = getenv("DS_MODEL_DIR") ? getenv("DS_MODEL_DIR") : "/data/models/DeepSeek-V4.1-Flash-1214";
  c.max_seqs = 3, c.max_seq_len = 32768, c.bos_expert_guard = 1;
  unsigned seed = 1;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--gpus") {
      std::stringstream ss(argv[i + 1]);
      for (std::string g; std::getline(ss, g, ',') && c.num_gpus < 8;) c.gpus[c.num_gpus++] = atoi(g.c_str());
    } else if (a == "--layers") sscanf(argv[i + 1], "%d:%d", &c.layer_begin, &c.layer_end), c.no_engram = c.layer_end < 15;
    else if (a == "--seed") seed = atoi(argv[i + 1]);
  }
  void* so = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!so) { fprintf(stderr, "%s\n", dlerror()); return 2; }
  Engine E;
#define S(f) E.f = (decltype(E.f))dlsym(so, #f)
  S(ds_engine_create); S(ds_engine_destroy); S(ds_engine_prefill); S(ds_engine_decode_step); S(ds_engine_seq_reset);
  S(ds_engine_seq_len); S(ds_engine_last_error); S(ds_engine_vocab_size);
  E.truncate = (decltype(E.truncate))dlsym(so, "ds_engine_seq_truncate");
  if (!E.truncate) { fprintf(stderr, "no ds_engine_seq_truncate\n"); return 2; }
  char err[512] = "";
  if (!(E.e = E.ds_engine_create(&c, err, sizeof err))) { fprintf(stderr, "create: %s\n", err); return 2; }
  E.vocab = E.ds_engine_vocab_size(E.e);

  Tokens text;
  for (int t; std::cin >> t;) text.push_back(t);
  if (text.size() < 12000) { fprintf(stderr, "need 12000 tokens on stdin\n"); return 2; }
  std::mt19937 rng(seed);
  // What is written past the point and cut off again: other text, so that a leftover shows.
  Tokens junk(20000);
  for (int& t : junk) t = 100 + rng() % 100000;
  int bad = 0, cases = 0;
  auto report = [&](const std::string& name, Diff d) {
    ++cases, bad += !d.same;
    printf("%s %-62s %s (relative difference %.2g)\n", d.same ? "ok  " : "FAIL", name.c_str(), d.same ? "bit-identical" : "DIFFERENT", d.rel);
    fflush(stdout);
  };

  E.reset(2);
  E.append(2, text, 3000, 3900);
  const auto untouched = [&] { E.cut(2, 900); return E.append(2, text, 3900, 3940); };
  const auto neighbour = untouched();

  // Is the engine repeatable, and does it matter where a prefill is split? The cases below rely on it.
  for (auto [n, tail] : {std::pair{1500, 500}, {9000, 2}, {20000, 0}, {20000, 2}, {20000, 500}}) {
    E.reset(0), E.reset(1);
    const auto a = E.append(0, text, 0, n);
    if (tail) E.append(1, text, 0, n - tail);
    report("no cut: " + std::to_string(n) + " tokens at once and as " + std::to_string(n - tail) + " + " + std::to_string(tail),
           diff(E.append(1, text, tail ? n - tail : 0, n), a));
  }
  auto near = [&](int upto, int past, int want, int expect, const char* why) {
    E.reset(0), E.reset(1);
    E.append(0, text, 0, upto);
    if (past) E.append(0, junk, 0, past);
    const int kept = E.cut(0, want);
    if (kept != expect) printf("FAIL kept %d, expected %d\n", kept, expect), ++bad;
    if (kept) E.append(1, text, 0, kept);
    const auto a = E.append(0, text, kept, kept + 300), b = E.append(1, text, kept, kept + 300);
    report(why + (": " + std::to_string(upto) + " + " + std::to_string(past) + ", cut to " + std::to_string(want) + ", kept " + std::to_string(kept)), diff(a, b));
  };
  near(128, 40, 128, 128, "one window");
  near(131, 700, 131, 130, "odd length");
  near(50, 700, 50, 50, "less than a window");
  near(1000, 3000, 1000, 1000, "inside the ring");
  near(5000, 7000, 5000, 5000, "inside the ring, across its end");
  near(5000, 8150, 5000, 4096, "past the ring");
  near(5000, 12000, 4096, 4096, "past the ring, on a copy");
  near(9001, 15000, 9000, 8192, "past the ring");
  near(3000, 15000, 3000, 0, "past the ring, below every copy");
  near(6000, 0, 6001, 6000, "beyond the end");
  near(20000, 3000, 20000, 20000, "long, inside the ring");
  near(20000, 12000, 20000, 16384, "long, past the ring");

  {  // A reply of any length, then the same prompt again: only its last tokens are computed.
    for (int reply : {50, 8300}) {
      E.reset(0), E.reset(1);
      const int n = 6001;
      const auto first = E.append(0, text, 0, n);
      const double t0 = now();
      for (int k = 0; k < reply; ++k) E.decode(0, junk[k]);
      fprintf(stderr, "%d decode steps in %.1f s\n", reply, now() - t0);
      const int kept = E.cut(0, n - 2), want = (n - 2) & ~1;
      if (kept != want) printf("FAIL kept %d, expected %d\n", kept, want), ++bad;
      const double t1 = now();
      const auto again = E.append(0, text, kept, n);
      const double ms = (now() - t1) * 1e3;
      E.append(1, text, 0, kept);
      report("same prompt after a reply of " + std::to_string(reply) + " tokens, " + std::to_string(ms).substr(0, 4) + " ms", diff(again, E.append(1, text, kept, n)));
      (void)first;
      const auto a = E.decode(0, text[n]), b = E.decode(1, text[n]);
      report("  and the decode step after it", diff(a, b));
    }
  }
  {  // Any mix of cuts and appends, against one sequence written straight through.
    for (int round = 0; round < 6; ++round) {
      E.reset(0);
      Tokens held;
      size_t longest = 0;
      int cuts = 0, far = 0;
      for (int op = 0; op < 14; ++op) {
        if (held.size() > 200 && rng() % 2) {
          const int want = rng() % held.size(), kept = E.cut(0, want);
          far += kept < want - 1, ++cuts;
          held.resize(kept);
        } else {
          const int n = std::min<int>(rng() % (op % 3 ? 900 : 9000) + 1, 20000 - held.size());
          if (n < 1) continue;
          const size_t at = rng() % (text.size() - 1);
          Tokens add(n);
          for (int k = 0; k < n; ++k) add[k] = text[(at + k) % text.size()];
          E.append(0, add, 0, n);
          held.insert(held.end(), add.begin(), add.end());
        }
        longest = std::max(longest, held.size());
      }
      if (held.empty()) continue;
      E.reset(1);
      E.append(1, held, 0, held.size());
      const auto a = E.append(0, text, 0, 200), b = E.append(1, text, 0, 200);
      report("mix " + std::to_string(round) + ": " + std::to_string(cuts) + " cuts, " + std::to_string(far) + " to a copy, longest " + std::to_string(longest) + ", now " + std::to_string(held.size()), diff(a, b));
    }
  }
  report("a sequence nobody touched", diff(untouched(), neighbour));
  E.ds_engine_destroy(E.e);
  printf("%d of %d cases passed\n", cases - bad, cases);
  return bad != 0;
}
