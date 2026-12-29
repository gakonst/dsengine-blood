// Checkpoint loading: memory-map the shards, slice per GPU, upload in batches and reorder on the GPU.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cstring>
#include <map>
#include <unordered_map>
#include "engine.h"

namespace ds {

enum Kind : int { RAW, W8, W4, S8, S4 };

struct Tensor {
  const uint8_t* p;
  std::string dtype;
  std::vector<int64_t> shape;
  size_t bytes;
};

// The subset of JSON a safetensors header uses.
struct Checkpoint {
  std::unordered_map<std::string, Tensor> t;
  std::vector<std::pair<void*, size_t>> maps;

  void open_file(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat sb;
    fstat(fd, &sb);
    void* m = mmap(nullptr, sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (m == MAP_FAILED) throw std::runtime_error("cannot map " + path);
    maps.push_back({m, (size_t)sb.st_size});
    const uint8_t* base = (const uint8_t*)m;
    uint64_t n;
    memcpy(&n, base, 8);
    if (n > (uint64_t)sb.st_size - 8) throw std::runtime_error("bad safetensors header in " + path);
    const char *c = (const char*)base + 8, *end = c + n;
    auto fail = [&] { throw std::runtime_error("bad safetensors header in " + path); };
    auto skip = [&] { while (c < end && (*c == ' ' || *c == '\n' || *c == ',' || *c == ':' || *c == '\t' || *c == '\r')) ++c; };
    auto str = [&] {
      skip();
      if (c >= end || *c != '"') fail();
      const char* b = ++c;
      while (c < end && *c != '"') ++c;
      return std::string(b, c++);
    };
    auto ints = [&] {
      std::vector<int64_t> v;
      skip();
      if (*c++ != '[') fail();
      for (skip(); c < end && *c != ']'; skip()) {
        char* e;
        v.push_back(strtoll(c, &e, 10));
        if (e == c) fail();
        c = e;
      }
      ++c;
      return v;
    };
    skip();
    if (*c++ != '{') fail();
    for (skip(); c < end && *c != '}'; skip()) {
      std::string name = str();
      skip();
      if (*c++ != '{') fail();
      Tensor x{};
      for (skip(); c < end && *c != '}'; skip()) {
        std::string k = str();
        if (k == "dtype") x.dtype = str();
        else if (k == "shape") x.shape = ints();
        else if (k == "data_offsets") {
          auto o = ints();
          if (o.size() != 2 || o[1] < o[0] || 8 + n + o[1] > (uint64_t)sb.st_size) fail();
          x.p = base + 8 + n + o[0];
          x.bytes = o[1] - o[0];
        } else str();  // __metadata__ values
      }
      ++c;
      if (name != "__metadata__") t[name] = x;
    }
  }
  const Tensor& get(const std::string& name, const char* dtype, std::vector<int64_t> shape) const {
    auto it = t.find(name);
    if (it == t.end()) throw std::runtime_error("missing tensor " + name);
    if (it->second.dtype != dtype || it->second.shape != shape) throw std::runtime_error("unexpected type or shape: " + name);
    return it->second;
  }
  ~Checkpoint() {
    for (auto& m : maps) munmap(m.first, m.second);
  }
};

struct Task {
  int kind;
  const uint8_t* src;
  size_t rows, row_bytes, stride;
  uint8_t* dst;
  int n, kb;
  size_t bytes() const { return rows * row_bytes; }
};
struct Reorder {
  const uint8_t* src;
  uint8_t* dst;
  int kind, n, kb, items;
};

// Rewrites raw row-major weights and scales into fragment order (see common.h).
__global__ void reorder_kernel(const Reorder* jobs, const int* offs, int njobs, int total) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  int lo = 0, hi = njobs - 1;
  while (lo < hi) {
    int mid = (lo + hi + 1) >> 1;
    if (offs[mid] <= i) lo = mid; else hi = mid - 1;
  }
  const Reorder j = jobs[lo];
  i -= offs[lo];
  if (j.kind == W8 || j.kind == W4) {
    const int rg = i / j.kb, kb = i % j.kb;
    const size_t K = (size_t)j.kb * 32;
    for (int lane = 0; lane < 32; ++lane)
      for (int e = 0; e < 4; ++e) {
        size_t row = rg * 16 + (lane >> 2) + (e & 1) * 8, k = kb * 32 + (lane & 3) * 4 + (e >> 1) * 16;
        if (j.kind == W8)
          ((uint32_t*)j.dst)[(size_t)i * 128 + lane * 4 + e] = *(const uint32_t*)(j.src + row * K + k);
        else
          ((uint16_t*)j.dst)[(size_t)i * 128 + lane * 4 + e] = *(const uint16_t*)(j.src + (row * K + k) / 2);
      }
  } else {
    const int cols = (j.kb + 7) / 8, rg = i / cols, c = i % cols;
    for (int r = 0; r < 16; ++r)
      for (int b = 0; b < 8; ++b) {
        size_t row = rg * 16 + r;
        int kb = c * 8 + b;
        j.dst[(size_t)i * 128 + r * 8 + b] = kb < j.kb ? j.src[(j.kind == S8 ? row / 32 : row) * j.kb + kb] : 0;
      }
  }
}

static void worker(int gpu, std::vector<Task>& tasks, std::atomic<size_t>& next, std::mutex& mu, std::string& err) {
  constexpr size_t CAP = 64u << 20;
  constexpr int MAXJ = 512;
  void *pin = nullptr, *dev = nullptr;
  cudaStream_t s = nullptr;
  try {
    CK(cudaSetDevice(gpu));
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CK(cudaMallocHost(&pin, CAP + MAXJ * 64));
    CK(cudaMalloc(&dev, CAP + MAXJ * 64));
    uint8_t *hp = (uint8_t*)pin, *dp = (uint8_t*)dev;
    auto* hj = (Reorder*)(hp + CAP);
    int* ho = (int*)(hj + MAXJ);
    for (;;) {
      size_t a = next.fetch_add(16);
      if (a >= tasks.size()) break;
      size_t e = std::min(a + 16, tasks.size());
      while (a < e) {
        size_t used = 0;
        int nj = 0, total = 0;
        for (; a < e && nj < MAXJ; ++a) {
          const Task& t = tasks[a];
          if (used + t.bytes() > CAP) break;
          if (t.stride == t.row_bytes) memcpy(hp + used, t.src, t.bytes());
          else
            for (size_t r = 0; r < t.rows; ++r) memcpy(hp + used + r * t.row_bytes, t.src + r * t.stride, t.row_bytes);
          if (t.kind == RAW) CK(cudaMemcpyAsync(t.dst, hp + used, t.bytes(), cudaMemcpyHostToDevice, s));
          else {
            int items = t.n / 16 * (t.kind == W8 || t.kind == W4 ? t.kb : (t.kb + 7) / 8);
            hj[nj] = {dp + used, t.dst, t.kind, t.n, t.kb, items};
            ho[nj++] = total;
            total += items;
          }
          used += (t.bytes() + 63) & ~(size_t)63;
        }
        if (used == 0) throw std::runtime_error("tensor larger than the staging buffer");
        if (nj) {
          CK(cudaMemcpyAsync(dp, hp, used, cudaMemcpyHostToDevice, s));
          CK(cudaMemcpyAsync(dp + CAP, hp + CAP, MAXJ * 64, cudaMemcpyHostToDevice, s));
          auto* dj = (const Reorder*)(dp + CAP);
          reorder_kernel<<<(total + 255) / 256, 256, 0, s>>>(dj, (const int*)(dj + MAXJ), nj, total);
          DS_LAUNCHED();
        }
        CK(cudaStreamSynchronize(s));
      }
    }
  } catch (const std::exception& e) {
    std::lock_guard<std::mutex> g(mu);
    if (err.empty()) err = e.what();
    next = tasks.size();
  }
  if (s) cudaStreamDestroy(s);
  if (pin) cudaFreeHost(pin);
  if (dev) cudaFree(dev);
}

}  // namespace ds

using namespace ds;

void ds_engine::load_weights() {
  static_assert(sizeof(Reorder) + sizeof(int) <= 64);
  Checkpoint ck;
  for (int i = 1; i <= 48; ++i) {
    char name[64];
    snprintf(name, sizeof name, "/model-%05d-of-00048.safetensors", i);
    ck.open_file(model_dir + name);
  }
  const int tp = sh.tp;
  std::vector<std::vector<Task>> tasks(tp);
  each_rank([&](Rank& R) {
    auto& T = tasks[R.r];
    const int r = sh.dp ? 0 : R.r;
    auto raw = [&](const std::string& n, const char* ty, std::vector<int64_t> shape, size_t off, size_t len) {
      const Tensor& t = ck.get(n, ty, shape);
      if (off + len > t.bytes) throw std::runtime_error("slice out of range: " + n);
      uint8_t* d = R.alloc<uint8_t>(len);
      for (size_t o = 0; o < len; o += 32u << 20) {
        size_t c = std::min<size_t>(len - o, 32u << 20);
        T.push_back({RAW, t.p + off + o, 1, c, c, d + o, 0, 0});
      }
      return d;
    };
    auto b16 = [&](const std::string& n, std::vector<int64_t> shape) {
      size_t len = 2;
      for (auto d : shape) len *= d;
      return (bf16*)raw(n, "BF16", shape, 0, len);
    };
    auto f32 = [&](const std::string& n, std::vector<int64_t> shape) {
      size_t len = 4;
      for (auto d : shape) len *= d;
      return (float*)raw(n, "F32", shape, 0, len);
    };
    // Rows [n0, n0+n) and inputs [k0, k0+k) of a quantised [N, K] matrix, into q.
    auto put = [&](const std::string& base, bool fp4, int N, int K, int n0, int n, int k0, int k, const QW& q) {
      const Tensor& w = fp4 ? ck.get(base + ".weight", "I8", {N, K / 2}) : ck.get(base + ".weight", "F8_E4M3", {N, K});
      const Tensor& s = ck.get(base + ".scale", "F8_E8M0", {fp4 ? N : N / 32, K / 32});
      const size_t rb = fp4 ? K / 2 : K, k_off = fp4 ? k0 / 2 : k0, kl = fp4 ? k / 2 : k;
      // Large matrices go up in row blocks so that they fit in staging.
      for (int o = 0; o < n; o += 4096) {
        int c = std::min(n - o, 4096);
        T.push_back({fp4 ? W4 : W8, w.p + (n0 + o) * rb + k_off, (size_t)c, kl, rb,
                     q.w + (size_t)o * (fp4 ? k / 2 : k), c, k / 32});
      }
      const int sn0 = fp4 ? n0 : n0 / 32, sn = fp4 ? n : n / 32;
      T.push_back({fp4 ? S4 : S8, s.p + (size_t)sn0 * (K / 32) + k0 / 32, (size_t)sn, (size_t)k / 32, (size_t)K / 32,
                   q.s, n, k / 32});
    };
    auto fp8 = [&](const std::string& base, int N, int K, int n0, int n, int k0, int k) {
      QW q{R.alloc<uint8_t>(qw_bytes(n, k, false)), R.alloc<uint8_t>(qs_bytes(n, k)), n / 16, k / 32};
      put(base, false, N, K, n0, n, k0, k, q);
      return q;
    };
    R.embed = b16("embed.weight", {VOCAB, DIM});
    R.norm = b16("norm.weight", {DIM});
    R.head = (bf16*)raw("head.weight", "BF16", {VOCAB, DIM}, (size_t)r * sh.vl * DIM * 2, (size_t)sh.vl * DIM * 2);
    if (drafts) {
      R.main_proj = fp8("mtp.0.main_proj", DIM, MTP * DIM, 0, DIM, 0, MTP * DIM);
      R.main_norm = b16("mtp.0.main_norm.weight", {DIM});
      R.draft_norm = b16("mtp.2.norm.weight", {DIM});
      R.markov_embed = b16("mtp.2.markov_head.embed.weight", {VOCAB, MARKOV});
      R.markov_head = (bf16*)raw("mtp.2.markov_head.head.weight", "BF16", {VOCAB, MARKOV},
                                  (size_t)r * sh.vl * MARKOV * 2, (size_t)sh.vl * MARKOV * 2);
    }
    for (int l = lb; l < le + (drafts ? MTP : 0); ++l) {
      const bool mtp = l >= LAYERS;
      const int experts = mtp ? MTP_EXPERTS : EXPERTS;
      const int local = sh.tp == 8 ? experts / 8 : experts;
      const int first = sh.tp == 8 ? R.r * local : 0;
      LayerW& L = R.L[l];
      const std::string p = (mtp ? "mtp." : "layers.") + std::to_string(mtp ? l - LAYERS : l) + ".";
      const std::string at = p + "attn.", ff = p + "ffn.";
      L.attn_norm = b16(p + "attn_norm.weight", {DIM});
      L.ffn_norm = b16(p + "ffn_norm.weight", {DIM});
      for (int i = 0; i < 2; ++i) {
        std::string b = p + (i ? "hc_ffn_" : "hc_attn_");
        L.hc_fn[i] = f32(b + "fn", {MIX, HC * DIM});
        L.hc_base[i] = f32(b + "base", {MIX});
        L.hc_scale[i] = f32(b + "scale", {3});
      }
      L.sink = (float*)raw(at + "attn_sink", "F32", {HEADS}, r * sh.hl * 4, sh.hl * 4);
      L.q_norm = b16(at + "q_norm.weight", {QLORA});
      L.kv_norm = b16(at + "kv_norm.weight", {HD});
      L.wq_a = fp8(at + "wq_a", QLORA, DIM, 0, QLORA, 0, DIM);
      L.wkv = fp8(at + "wkv", HD, DIM, 0, HD, 0, DIM);
      L.wq_b = fp8(at + "wq_b", HEADS * HD, QLORA, r * sh.hl * HD, sh.hl * HD, 0, QLORA);
      L.wo_a = fp8(at + "wo_a", OGROUPS * OLORA, HD * 8, r * sh.gl * OLORA, sh.gl * OLORA, 0, HD * 8);
      L.wo_b = fp8(at + "wo_b", DIM, OGROUPS * OLORA, 0, DIM, r * sh.gl * OLORA, sh.gl * OLORA);
      if (std::count(std::begin(KV_SRC), std::end(KV_SRC), l)) {
        L.comp_wkv = b16(at + "compressor.wkv.weight", {HD, DIM});
        if (ratio_of(l) == 2) L.comp_wgate = b16(at + "compressor.wgate.weight", {HD, DIM});
        L.comp_norm = b16(at + "compressor.norm.weight", {HD});
        L.idx_wk = b16(at + "indexer.wk.weight", {IDX_D, HD});
        L.idx_knorm = b16(at + "indexer.k_norm.weight", {IDX_D});
      }
      if (std::count(std::begin(IDX_SRC), std::end(IDX_SRC), l)) {
        L.idx_wq_b = fp8(at + "indexer.wq_b", IDX_H * IDX_D, QLORA, 0, IDX_H * IDX_D, 0, QLORA);
        L.idx_wproj = b16(at + "indexer.weights_proj.weight", {IDX_H, DIM});
      }
      L.gate = b16(ff + "gate.weight", {experts, DIM});
      L.gate_bias = L.gate_bias_other = f32(ff + "gate.bias", {experts});
      if (!mtp && cfg.bos_expert_guard) {
        std::vector<float> b((const float*)ck.t.at(ff + "gate.bias").p, (const float*)ck.t.at(ff + "gate.bias").p + EXPERTS);
        for (auto& g : BOS_EXPERTS)
          if (g[0] == l) b[g[1]] = -1e4f;
        L.gate_bias_other = R.alloc<float>(EXPERTS);
        CK(cudaMemcpy(L.gate_bias_other, b.data(), EXPERTS * 4, cudaMemcpyHostToDevice));
      }
      const int il = sh.il;
      L.sh[0] = fp8(ff + "shared_experts.w1", INTER, DIM, r * il, il, 0, DIM);
      L.sh[1] = fp8(ff + "shared_experts.w2", DIM, INTER, 0, DIM, r * il, il);
      L.sh[2] = fp8(ff + "shared_experts.w3", INTER, DIM, r * il, il, 0, DIM);
      const int width = sh.expert_width();
      for (int i = 0; i < 3; ++i) {
        const int n = i == 1 ? DIM : width, k = i == 1 ? width : DIM;
        L.ex_w[i] = qw_bytes(n, k, true);
        L.ex_s[i] = qs_bytes(n, k);
        L.ex[i] = {R.alloc<uint8_t>(L.ex_w[i] * local), R.alloc<uint8_t>(L.ex_s[i] * local), n / 16, k / 32};
        for (int e = 0; e < local; ++e) {
          QW q = L.ex[i];
          q.w += e * L.ex_w[i];
          q.s += e * L.ex_s[i];
          const int ge = sh.dp ? e * 8 + R.r : e + first;
          std::string b = ff + "experts." + std::to_string(ge) + ".w" + std::to_string(i + 1);
          if (i == 1) put(b, true, DIM, INTER, 0, DIM, (r * width) % INTER, width, q);
          else put(b, true, INTER, DIM, (r * width) % INTER, width, 0, DIM, q);
        }
      }
      for (int i = 0; i < 2; ++i) {
        if (l != ENG_LAYERS[i] || cfg.no_engram) continue;
        const std::string g = p + "engram.";
        const int64_t rows = ck.t.at(g + "embed.weight").shape.at(0), part = (rows + tp - 1) / tp;
        const int64_t b = std::min(rows, R.r * part), n = std::min(rows, (R.r + 1) * part) - b;
        R.eng_w[i] = raw(g + "embed.weight", "F8_E4M3", {rows, ENG_D}, b * ENG_D, n * ENG_D);
        R.eng_s[i] = raw(g + "embed.scale", "F8_E8M0", {rows, ENG_D / 32}, b * (ENG_D / 32), n * (ENG_D / 32));
        L.eng_wkv = fp8(g + "wkv", ENG_N, ENG_K, 0, ENG_N, 0, ENG_K);
        L.eng_q = b16(g + "q_weight", {HC, DIM});
        L.eng_k = b16(g + "k_weight", {HC, DIM});
      }
      L.loaded = true;
    }
  });
  std::vector<std::atomic<size_t>> next(tp);
  std::vector<std::thread> th;
  std::mutex mu;
  std::string err;
  const int per = std::max(4u, std::min(24u, std::thread::hardware_concurrency() / tp));
  for (int r = 0; r < tp; ++r) {
    next[r] = 0;
    for (int i = 0; i < per; ++i)
      th.emplace_back(worker, ranks[r]->gpu, std::ref(tasks[r]), std::ref(next[r]), std::ref(mu), std::ref(err));
  }
  for (auto& t : th) t.join();
  if (!err.empty()) throw std::runtime_error("weight upload: " + err);
  for (auto& R : ranks) stats.weight_bytes += R->bytes;
}
