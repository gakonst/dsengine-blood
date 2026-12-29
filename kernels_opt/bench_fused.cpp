// bench_fused.cpp: times the fused plugins at the real layer-20 shapes on random weights and prints the percentage of the
// measured B300 ceilings each run reaches.
//
//   bench_fused <plugin dir> [--only mhc,router,moe,attn,dense] [--tokens 64,8192] [--experts 384] [--iters 30]
//               [--burst 1] [--constant] [--graph] [--json]
//
// "% roofline" is floor time / measured time. The floor is the slower of two streams at their measured peaks: the bytes a
// perfect kernel must move over HBM (6.574 TB/s) and its tensor-core work (BF16 2.173, MXFP8 4.055, NVFP4 7.809 PFLOPS).
// Bytes a kernel moves on top of that (its own intermediates) lower the percentage, they are not counted as useful.
// --graph replays a captured CUDA graph, which is how the engine runs decode steps. Correctness is test_fused's job.
//
// A single run is timed from an idle GPU, which adds about 4.6 us of launch time even to an empty kernel. --burst n times n
// runs back to back and reports one, as in a running engine.
//
// The FP8 and FP4 ceilings were measured on matrices filled with one byte value. Random data switches far more
// transistors: the GPU reaches its 1100 W limit and lowers the clock from 2032 to about 1150 MHz, and the same cuBLASLt GEMM
// sustains 2.3 to 2.5 PFLOPS instead of 4.2. --constant fills FP8 operands like the ceiling bench did, to compare with it.
#include <map>
#include <memory>
#include <sstream>
#include "test/harness.h"

namespace {
struct Opt {
  std::string dir;
  std::vector<std::string> only;
  std::vector<int> tokens;
  int experts = 384, iters = 30, burst = 1;
  bool graph = false, json = false, constant = false;
} opt;
std::mt19937_64 rng(103);

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> v;
  std::stringstream in(s);
  for (std::string x; std::getline(in, x, ',');) v.push_back(x);
  return v;
}
bool want(const char* k) { return opt.only.empty() || std::find(opt.only.begin(), opt.only.end(), k) != opt.only.end(); }

// Fills a device buffer by repeating a random host block, so gigabytes of weights take no host memory.
template <class F> Dev filled(size_t bytes, F gen) {
  const size_t block = std::min(bytes, size_t(16) << 20);
  std::vector<uint8_t> h(block);
  gen(h);
  Dev d(bytes);
  for (size_t at = 0; at < bytes; at += block)
    cu(cudaMemcpy(static_cast<char*>(d.p) + at, h.data(), std::min(block, bytes - at), cudaMemcpyHostToDevice), "fill");
  return d;
}
Dev bytes_any(size_t n) { return filled(n, [](std::vector<uint8_t>& h) { for (auto& b : h) b = uint8_t(rng()); }); }
Dev fp8(size_t n) { return filled(n, [](std::vector<uint8_t>& h) { for (auto& b : h) b = opt.constant ? uint8_t(0x22) : uint8_t((rng() % 72) | (rng() & 0x80)); }); }
Dev scales(size_t n, int lo = 118) { return filled(n, [lo](std::vector<uint8_t>& h) { for (auto& b : h) b = uint8_t(lo + int(rng() % 4)); }); }
Dev bf16(size_t n, float s = 1) {
  return filled(n * 2, [s](std::vector<uint8_t>& h) {
    for (size_t i = 0; i + 1 < h.size(); i += 2) { const uint16_t v = to_bf16(float(std::normal_distribution<double>()(rng)) * s); std::memcpy(&h[i], &v, 2); }
  });
}
Dev f32(size_t n, float s = 1) {
  return filled(n * 4, [s](std::vector<uint8_t>& h) {
    for (size_t i = 0; i + 3 < h.size(); i += 4) { const float v = float(std::normal_distribution<double>()(rng)) * s; std::memcpy(&h[i], &v, 4); }
  });
}

void report(const std::string& what, int T, std::vector<DsKernelMetrics> m) {
  std::sort(m.begin(), m.end(), [](const DsKernelMetrics& a, const DsKernelMetrics& b) { return a.elapsed_us < b.elapsed_us; });
  const DsKernelMetrics &best = m.front(), &med = m[m.size() / 2];
  const double tb = double(med.hbm_bytes) / med.elapsed_us * 1e-6, tf = double(med.flops) / med.elapsed_us * 1e-6;
  if (opt.json)
    std::printf("{\"kernel\":\"%s\",\"tokens\":%d,\"mode\":\"%s\",\"us_median\":%.2f,\"us_min\":%.2f,\"tb_per_s\":%.3f,\"tflops\":%.1f,\"roofline_pct\":%.1f}\n",
                what.c_str(), T, opt.graph ? "graph" : "eager", med.elapsed_us, best.elapsed_us, tb, tf, med.roofline_pct);
  else
    std::printf("%-30s %7d %10.1f %10.1f %8.3f %9.1f %8.1f%%\n", what.c_str(), T, med.elapsed_us, best.elapsed_us, tb, tf, med.roofline_pct);
  std::fflush(stdout);
}

void time_it(const Plugin& p, Call& c, const std::string& what) {
  std::vector<DsKernelMetrics> v;
  DsKernelMetrics m{};
  for (int i = 0; i < 3; ++i)
    if (const int32_t rc = c.run(p, &m)) { std::fprintf(stderr, "%s: run returned %d\n", what.c_str(), rc); return; }
#ifndef DS_CPU_EMU
  if (opt.graph) {
    cudaStream_t s;
    cudaGraph_t g;
    cudaGraphExec_t x;
    cudaEvent_t a, b;
    cu(cudaStreamCreate(&s), "stream");
    cudaEventCreate(&a); cudaEventCreate(&b);
    c.plan.stream_handle = reinterpret_cast<uint64_t>(s);
    cu(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin capture");
    const int32_t rc = c.run(p, nullptr);
    cu(cudaStreamEndCapture(s, &g), "end capture");
    if (rc != 0) { std::fprintf(stderr, "%s: capture returned %d\n", what.c_str(), rc); return; }
    cu(cudaGraphInstantiate(&x, g, 0), "instantiate");
    for (int i = 0; i < opt.iters + 3; ++i) {
      float ms = 0;
      cudaEventRecord(a, s);
      for (int n = 0; n < opt.burst; ++n) cu(cudaGraphLaunch(x, s), "graph launch");
      cudaEventRecord(b, s);
      cu(cudaEventSynchronize(b), "graph run");
      cudaEventElapsedTime(&ms, a, b);
      DsKernelMetrics r = m;
      r.elapsed_us = double(ms) * 1e3 / opt.burst;
      r.roofline_pct = m.roofline_pct * m.elapsed_us / r.elapsed_us;
      if (i >= 3) v.push_back(r);
    }
    cudaGraphExecDestroy(x); cudaGraphDestroy(g); cudaEventDestroy(a); cudaEventDestroy(b); cudaStreamDestroy(s);
    c.plan.stream_handle = 0;
    report(what, int(c.plan.num_tokens), v);
    return;
  }
#endif
#ifndef DS_CPU_EMU
  if (opt.burst > 1) {
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < opt.iters; ++i) {
      float ms = 0;
      cudaEventRecord(a);
      for (int n = 0; n < opt.burst; ++n)
        if (c.run(p, nullptr) != 0) return;
      cudaEventRecord(b);
      cu(cudaEventSynchronize(b), "burst");
      cudaEventElapsedTime(&ms, a, b);
      DsKernelMetrics r = m;
      r.elapsed_us = double(ms) * 1e3 / opt.burst;
      r.roofline_pct = m.roofline_pct * m.elapsed_us / r.elapsed_us;
      v.push_back(r);
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
    report(what, int(c.plan.num_tokens), v);
    return;
  }
#endif
  for (int i = 0; i < opt.iters; ++i) {
    if (c.run(p, &m) != 0) return;
    v.push_back(m);
  }
  report(what, int(c.plan.num_tokens), v);
}
std::vector<int> sizes(std::vector<int> dflt) { return opt.tokens.empty() ? dflt : opt.tokens; }
constexpr size_t H = 5120, I = 2304;

void bench_mhc() {
  Plugin p(opt.dir + "/libkx_mhc_norm_quant.so");
  const Dev norm = bf16(H), fn = f32(24 * 4 * H, 0.01f), base = f32(24), scale = f32(3);
  for (int T : sizes({1, 64, 512, 2048, 8192})) {
    const size_t t = size_t(T);
    const Dev s = bf16(t * 4 * H), f = bf16(t * H), ci = f32(t * 24, 0.2f), so(t * 8 * H), co(t * 96), x8(t * H), xs(t * H / 32), y(t * H * 2);
    Call c(T, int(H), int(I), 384, 6);
    c.scratch = Dev(t * H + 1024);
    c.bind(KX_IO_HC_STREAM, s); c.bind(KX_IO_HC_SUBLAYER, f); c.bind(KX_IO_HC_COEF_IN, ci); c.bind(KX_IO_HC_STREAM_OUT, so); c.bind(KX_IO_HC_COEF_OUT, co);
    c.bind(KX_IO_HC_X8, x8); c.bind(KX_IO_HC_X8_SCALE, xs); c.bind(KX_IO_HC_X16, y);
    c.bind(DS_TENSOR_ATTN_NORM, norm); c.bind(DS_TENSOR_HC_ATTN_FN, fn); c.bind(DS_TENSOR_HC_ATTN_BASE, base); c.bind(DS_TENSOR_HC_ATTN_SCALE, scale);
    time_it(p, c, "mhc_norm_quant");
  }
}
void bench_router() {
  Plugin p(opt.dir + "/libkx_router_permute.so");
  const Dev gate = bf16(384 * H, 0.02f), bias = f32(384, 0.05f);
  for (int T : sizes({1, 64, 512, 2048, 8192})) {
    const size_t t = size_t(T);
    const Dev x = bf16(t * H), ids(t * 24), w(t * 24), rank(t * 24), off((t + 127) / 128 * 384 * 4), eoff(385 * 4);
    Call c(T, int(H), int(I), 384, 6);
    c.scratch = Dev((t + 127) / 128 * 128 * 24 * 6 * 8 + 512);
    c.plan.moe_expert_ids_ptr = ptr(ids); c.plan.moe_expert_weights_ptr = ptr(w);
    c.bind(KX_IO_ROUTE_X, x); c.bind(DS_TENSOR_MOE_GATE, gate); c.bind(DS_TENSOR_MOE_GATE_BIAS, bias);
    c.bind(KX_IO_ROUTE_RANK, rank); c.bind(KX_IO_ROUTE_BLOCK_OFF, off); c.bind(KX_IO_ROUTE_EXPERT_OFF, eoff);
    time_it(p, c, "router_permute");
  }
}
void bench_moe() {
  Plugin p(opt.dir + "/libkx_mxfp4_moe.so");
  const size_t E = size_t(opt.experts);
  const Dev w13 = bytes_any(E * 2 * I * H / 2), w13s = scales(E * 2 * I * H / 32), w2 = bytes_any(E * H * I / 2), w2s = scales(E * H * I / 32);
  const Dev s1 = fp8(I * H), s2 = fp8(H * I), s3 = fp8(I * H), s1s = scales(I / 32 * H / 32), s2s = scales(H / 32 * I / 32), s3s = scales(I / 32 * H / 32);
  for (int T : sizes({64, 512, 2048, 8192})) {
    const size_t t = size_t(T);
    std::vector<int32_t> ids;  // uniform routing, 6 distinct experts per token
    std::vector<float> rw(t * 6, 0.25f);
    for (int i = 0; i < T; ++i)
      for (size_t n = ids.size(); ids.size() < n + 6;) {
        const int32_t e = int32_t(rng() % E);
        if (std::find(ids.begin() + long(n), ids.end(), e) == ids.end()) ids.push_back(e);
      }
    const Dev di(ids), dw(rw), x = bf16(t * H), y(t * H * 2);
    Call c(T, int(H), int(I), opt.experts, 6);
    c.scratch = Dev(t * 7 * (3 * H + I) + (size_t(opt.experts) + t) * 1024 * (H + I) / 128 + (size_t(256) << 20));
    c.plan.moe_expert_ids_ptr = ptr(di); c.plan.moe_expert_weights_ptr = ptr(dw);
    c.bind(DS_TENSOR_MOE_W13, w13); c.bind(DS_TENSOR_MOE_W13_SCALE, w13s); c.bind(DS_TENSOR_MOE_W2, w2); c.bind(DS_TENSOR_MOE_W2_SCALE, w2s);
    c.bind(DS_TENSOR_SHARED_W1, s1); c.bind(DS_TENSOR_SHARED_W2, s2); c.bind(DS_TENSOR_SHARED_W3, s3);
    c.bind(DS_TENSOR_SHARED_W1_SCALE, s1s); c.bind(DS_TENSOR_SHARED_W2_SCALE, s2s); c.bind(DS_TENSOR_SHARED_W3_SCALE, s3s);
    c.bind(DS_IO_MOE_X, x); c.bind(DS_IO_MOE_Y, y, DS_DTYPE_BF16);
    time_it(p, c, "mxfp4_moe E=" + std::to_string(opt.experts));
  }
}
void bench_attn() {
  Plugin p(opt.dir + "/libkx_csa_indexer_attn.so");
  for (int T : sizes({512, 2048, 8192})) {  // one prompt of T tokens
    const size_t t = size_t(T), blocks = (t + 127) / 128, rows = (blocks + 1) * 128;
    std::vector<int32_t> pos(t), table(blocks), cu{0, T}, zero{0};
    for (size_t i = 0; i < t; ++i) pos[i] = int32_t(i);
    for (size_t i = 0; i < blocks; ++i) table[i] = int32_t(i + 1);
    std::vector<uint8_t> ch(t * 528), kv(rows * 288), ik(rows * 68), iq(t * 32 * 68);
    for (size_t i = 0; i < ch.size(); ++i) ch[i] = i % 528 < 512 ? uint8_t((rng() % 72) | (rng() & 0x80)) : uint8_t(118 + rng() % 4);
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = i % 288 < 256 ? uint8_t(rng()) : uint8_t(24 + rng() % 24);
    for (size_t i = 0; i < ik.size(); ++i) ik[i] = i % 68 < 64 ? uint8_t(rng()) : uint8_t(124 + rng() % 4);
    for (size_t i = 0; i < iq.size(); ++i) iq[i] = i % 68 < 64 ? uint8_t(rng()) : uint8_t(124 + rng() % 4);
    const Dev dpos(pos), dtab(table), dcu(cu), dz(zero), dch(ch), dkv(kv), dik(ik), diq(iq), q = bf16(t * 64 * 512), sink = f32(64), iw = f32(t * 32, 0.02f);
    const Dev out(t * 64 * 512 * 2), topk(t * 512 * 4);
    for (int layer : {20, 21}) {
      Call c(T, int(H), int(I), 384, 6);
      c.scratch = Dev(t * (t + 128) * 4 + 4096);
      c.layer.layer_idx = uint32_t(layer); c.layer.kv_source_layer = 20; c.layer.index_source_layer = 20;
      c.plan.max_kv_len = uint32_t(T); c.plan.swa_window = 128; c.plan.kv_block_size = 128; c.plan.flags = DS_FLAG_USE_FP4_KV;
      c.plan.positions_ptr = ptr(dpos); c.plan.cu_seqlens_q_ptr = ptr(dcu); c.plan.cu_seqlens_k_ptr = ptr(dcu); c.plan.block_table_ptr = ptr(dtab);
      c.plan.indexer_topk_ptr = ptr(topk); c.plan.kv_pool_base_ptr = ptr(dkv); c.plan.indexer_pool_base_ptr = ptr(dik);
      c.bind(DS_IO_ATTN_Q, q); c.bind(DS_IO_ATTN_SINK, sink); c.bind(DS_IO_ATTN_OUT, out); c.bind(DS_IO_KV_CHUNK, dch); c.bind(DS_IO_KV_CHUNK_POS, dz);
      c.bind(DS_IO_INDEX_Q, diq); c.bind(DS_IO_INDEX_W, iw);
      time_it(p, c, layer == 20 ? "indexer + top-512 + attention" : "attention, reused top-512");
    }
  }
}
void bench_dense() {
  Plugin p(opt.dir + "/libkx_dense_fp8.so");
  struct Proj { const char* name; size_t M, K, G; };
  for (const Proj& r : {Proj{"wq_a", 1280, 5120, 1}, Proj{"wq_b", 32768, 1280, 1}, Proj{"wkv", 512, 5120, 1}, Proj{"wo_a (8 groups)", 1024, 4096, 8},
                        Proj{"wo_b", 5120, 8192, 1}, Proj{"shared w1 / w3", 2304, 5120, 1}, Proj{"shared w2", 5120, 2304, 1}}) {
    const Dev w = fp8(r.G * r.M * r.K), ws = scales(r.G * r.M / 32 * r.K / 32);
    for (int T : sizes({64, 8192})) {
      const size_t t = size_t(T);
      const Dev x = fp8(r.G * t * r.K), xs = scales(r.G * t * r.K / 32), y(r.G * t * r.M * 2);
      Call c(T, int(H), int(I), 384, 6);
      c.scratch = Dev(size_t(64) << 20);
      c.bind(KX_IO_DENSE_W, w); c.bind(KX_IO_DENSE_W_SCALE, ws); c.bind(KX_IO_DENSE_X8, x); c.bind(KX_IO_DENSE_X8_SCALE, xs); c.bind(KX_IO_DENSE_Y, y);
      if (r.G > 1) c.bind(KX_IO_DENSE_GROUPS, nullptr, r.G);
      time_it(p, c, r.name);
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) die("usage: bench_fused <plugin dir> [--only a,b] [--tokens n,m] [--experts n] [--iters n] [--burst n] [--constant] [--graph] [--json]");
  opt.dir = argv[1];
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&] { if (++i >= argc) die(a + " needs a value"); return std::string(argv[i]); };
    if (a == "--only") opt.only = split(val());
    else if (a == "--tokens") for (const auto& s : split(val())) opt.tokens.push_back(std::atoi(s.c_str()));
    else if (a == "--experts") opt.experts = std::atoi(val().c_str());
    else if (a == "--iters") opt.iters = std::max(1, std::atoi(val().c_str()));
    else if (a == "--burst") opt.burst = std::max(1, std::atoi(val().c_str()));
    else if (a == "--constant") opt.constant = true;
    else if (a == "--graph") opt.graph = true;
    else if (a == "--json") opt.json = true;
    else die("unknown option " + a);
  }
  if (opt.experts < 6 || opt.experts > 384) die("--experts must be 6 to 384");
#ifdef DS_CPU_EMU
  std::fprintf(stderr, "bench_fused: CPU emulator build. The times below are meaningless.\n");
#endif
  if (!opt.json) std::printf("%-30s %7s %10s %10s %8s %9s %9s\n", opt.graph ? "kernel (CUDA graph)" : "kernel (eager)", "tokens", "median us", "min us", "TB/s", "TFLOPS", "roofline");
  if (want("mhc")) bench_mhc();
  if (want("router")) bench_router();
  if (want("moe")) bench_moe();
  if (want("attn")) bench_attn();
  if (want("dense")) bench_dense();
}
