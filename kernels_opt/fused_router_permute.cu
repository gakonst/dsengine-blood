// fused_router_permute.cu: gate GEMM -> sqrt(softplus) -> noaux_tc top-6 -> weights -> expert permutation, one launch.
//
//   score[t, e] = sqrt(softplus(x[t] . gate[e]))         FP32 accumulation of BF16 x BF16, as the model's fp32 linear
//   ids[t]      = top-6 of score + bias, best first, ties to the lower expert
//   w[t]        = 1.5 * score[ids] / (sum + 1e-20)       the bias picks experts, it does not weigh them
//   permutation = rank / block_off / expert_off tables   (route_plan.cuh): the grouped MoE GEMM starts from these
//
// A block owns 128 tokens (M) and 384 / G experts (N), warps split into a TMA producer, an MMA issuer and an epilogue
// whose threads are tensor-memory lanes (tokens). With G = 1 the scores never leave the SM. The gate is 3.9 MB, so a
// small batch would wait for one SM to stream all of it; there the experts are cut over G = 3 or 12 blocks and the
// last one to finish selects. Every logit is the same MMA chain for every G, so results do not depend on batch size.
#define KX_ROUTE_LIST
#include "route_plan.cuh"
#include "kx_io.h"

namespace kx {

constexpr float kRouteScale = 1.5f;

struct RouterArgs {
  TensorMap x_map, gate_map;   // boxes [128, 64] and [min(N, 128), 64]
  RoutePlan plan;
  const float* bias;
  int32_t* ids;
  float *w, *score;            // score [T, E] is used when G > 1
  int32_t* parts;              // [blocks], zero between launches
  int H, G, N, piece;          // N = E / G experts per block, in MMAs of piece columns
  int stages, stage_bytes;
};

DS_HD float sqrt_softplus(float x) {
  return sqrtf(x > 20.0f ? x : log1pf(expf(x)));  // torch's softplus threshold
}

struct Best {
  float key[kRouteMaxK], s[kRouteMaxK];
  int e[kRouteMaxK];
};
DS_HD void best_init(Best* b, int k) { for (int j = 0; j < k; ++j) { b->key[j] = -INFINITY; b->s[j] = 0.0f; b->e[j] = 0; } }
DS_HD void best_add(Best* b, int k, float key, float s, int e) {  // e arrives ascending, so > keeps the lower expert on ties
  if (!(key > b->key[k - 1])) return;
  int at = k - 1;
  while (at > 0 && key > b->key[at - 1]) { b->key[at] = b->key[at - 1]; b->s[at] = b->s[at - 1]; b->e[at] = b->e[at - 1]; --at; }
  b->key[at] = key; b->s[at] = s; b->e[at] = e;
}

constexpr int kRouterThreads = 192, kRouterMaxStages = 8;
struct RouterSmem {  // after the stages
  RouteSmem route;
  uint64_t full[kRouterMaxStages], empty[kRouterMaxStages], tfull;
  uint32_t tmem;
  int last;
};

__global__ void __launch_bounds__(kRouterThreads, 1) router_kernel(const __grid_constant__ RouterArgs a) {
  uint8_t* sm = smem_base();
  RouterSmem* s = reinterpret_cast<RouterSmem*>(sm + a.stages * a.stage_bytes);
  const int id = tid(), warp = id / 32, b = cta_id() / a.G, g = cta_id() % a.G, E = a.plan.E, k = a.plan.k;
  const int kblocks = a.H / 64, pieces = div_up(a.N, a.piece), cols = a.N <= 32 ? 32 : (a.N <= 64 ? 64 : (a.N <= 128 ? 128 : (a.N <= 256 ? 256 : 512)));
  if (id == 0) {
    for (int i = 0; i < a.stages; ++i) { bar_init(&s->full[i], 1); bar_init(&s->empty[i], 1); }
    bar_init(&s->tfull, 1);
    bar_init_done();
  }
  if (warp == 4) tmem_alloc(&s->tmem, uint32_t(cols));
  __syncwarp();
  tc::fence_before();
  pdl_trigger();
  sync_cta();
  tc::fence_after();
  const uint32_t tb = s->tmem;

  if (warp == 4) {  // TMA producer
    if (id % 32 == 0) {
      pdl_wait();
      for (int i = 0; i < kblocks; ++i) {
        const int st = i % a.stages;
        uint8_t* p = sm + st * a.stage_bytes;
        if (i >= a.stages) bar_wait(&s->empty[st], uint32_t(i / a.stages - 1));
        bar_expect(&s->full[st], 128 * 128 + pieces * a.piece * 128);
        tma_2d(p, &a.x_map, &s->full[st], i * 64, b * kRouteBlock);
        for (int q = 0; q < pieces; ++q)
          tma_2d(p + 128 * 128 + q * a.piece * 128, &a.gate_map, &s->full[st], i * 64, g * a.N + q * a.piece);
      }
    }
  } else if (warp == 5) {  // MMA issuer
    if (id % 32 == 0) {
      const uint32_t idesc = tc::idesc_bf16(128, a.piece, false);
      for (int i = 0; i < kblocks; ++i) {
        const int st = i % a.stages;
        const uint32_t p = smem_u32(sm + st * a.stage_bytes);
        bar_wait(&s->full[st], uint32_t(i / a.stages));
        for (int q = 0; q < pieces; ++q)
          for (int c = 0; c < 4; ++c)
            mma_bf16(tb + uint32_t(q * a.piece), tc::smem_desc(p + uint32_t(c * 32), 0, 1024, tc::kSw128),
                     tc::smem_desc(p + uint32_t(128 * 128 + q * a.piece * 128 + c * 32), 0, 1024, tc::kSw128), idesc, (i | c) != 0);
        commit(&s->empty[st]);
      }
      commit(&s->tfull);
    }
  } else {  // epilogue: lane = token
    const int64_t t = int64_t(b) * kRouteBlock + id;
    const bool live = t < a.plan.T;
    bar_wait(&s->tfull, 0);
    __syncwarp();
    tc::fence_after();
    Best best;
    best_init(&best, k);
    for (int c = 0; c < a.N; c += 16) {
      float v[16];
      tmem_ld16((uint32_t(warp * 32) << 16) + tb + uint32_t(c), v);
      for (int i = 0; i < 16; ++i) v[i] = sqrt_softplus(v[i]);
      if (a.G == 1) {
        for (int i = 0; i < 16; ++i)
          if (c + i < a.N) best_add(&best, k, v[i] + a.bias[c + i], v[i], c + i);
      } else if (live) {
        for (int i = 0; i < 16; ++i)
          if (c + i < a.N) a.score[t * E + g * a.N + c + i] = v[i];
      }
    }
    tc::fence_before();
    bool finish = true;
    if (a.G > 1) {
      fence_mem();
      bar_sync(1, kRouteBlock);
      if (id == 0) {
        s->last = atomic_inc(&a.parts[b]) == a.G - 1;
        if (s->last) a.parts[b] = 0;
      }
      bar_sync(1, kRouteBlock);
      finish = s->last;
      if (finish && live) {
        fence_mem();
        for (int e = 0; e < E; ++e) {
          const float v = a.score[t * E + e];
          best_add(&best, k, v + a.bias[e], v, e);
        }
      }
    }
    if (finish) {
      if (live) {
        float sum = 0.0f;
        for (int j = 0; j < k; ++j) sum += best.s[j];
        for (int j = 0; j < k; ++j) {
          a.ids[t * k + j] = best.e[j];
          a.w[t * k + j] = best.s[j] / (sum + 1e-20f) * kRouteScale;
        }
      }
      route_rank_and_count(a.plan, b, best.e, &s->route);
    }
  }
  sync_cta();
  if (warp == 4) { tc::fence_after(); tmem_dealloc(tb, uint32_t(cols)); }
}

}  // namespace kx

namespace {
kx::Timer g_t;
int32_t* g_state = nullptr;  // counters that every launch leaves at zero: parts[blocks], then done

int32_t init(uint64_t, int32_t device, uint32_t) {
  cudaSetDevice(device);
  g_t.init();
  const size_t n = (kx::kRouteMaxBlocks + 1) * sizeof(int32_t);
  void* p = nullptr;
  if (cudaMalloc(&p, n) != cudaSuccess) return DS_ERR_CUDA;
  g_state = static_cast<int32_t*>(p);
  cudaMemsetAsync(g_state, 0, n, nullptr);
  cudaStreamSynchronize(nullptr);
  return ds::cuda_status("fused_router init");
}

int32_t run(const DsBatchPlan* p, const DsLayerSpec* l, const DsWeightHandle* w, int32_t nw, void* scratch, size_t bytes, DsKernelMetrics* m) {
  if (!ds::plan_ok(p) || !l) return DS_ERR_BAD_PLAN;
  const cudaStream_t st = kx::stream_of(p);
  kx::RouterArgs a{};
  const int T = int(p->num_tokens), H = int(l->hidden_size), E = int(l->experts), k = int(l->topk);
  const uint16_t* x = ds::find_ptr<uint16_t>(w, nw, KX_IO_ROUTE_X);
  const uint16_t* gate = ds::find_ptr<uint16_t>(w, nw, DS_TENSOR_MOE_GATE);
  a.bias = ds::find_ptr<float>(w, nw, DS_TENSOR_MOE_GATE_BIAS);
  a.plan = kx::RoutePlan{ds::find_ptr<int32_t>(w, nw, KX_IO_ROUTE_RANK), ds::find_ptr<int32_t>(w, nw, KX_IO_ROUTE_BLOCK_OFF),
                         ds::find_ptr<int32_t>(w, nw, KX_IO_ROUTE_EXPERT_OFF), g_state + kx::kRouteMaxBlocks, T, k, E};
  a.ids = ds::as_ptr<int32_t>(p->moe_expert_ids_ptr);
  a.w = ds::as_ptr<float>(p->moe_expert_weights_ptr);
  if (!x || !gate || !a.bias || !a.plan.rank || !a.plan.block_off || !a.plan.expert_off) return DS_ERR_MISSING_WEIGHT;
  const int blocks = kx::div_up(T, kx::kRouteBlock);
  if (!a.ids || !a.w || T <= 0 || H % 64 || E % 16 || E > 384 || k < 1 || k > kx::kRouteMaxK || E < k || blocks > kx::kRouteMaxBlocks)
    return DS_ERR_BAD_PLAN;
  // Cut the experts over as many blocks as keep about two rounds of blocks on 148 SMs.
  a.G = 1;
  for (int g : {3, 12})
    if (blocks * g <= 296 && E % (g * 16) == 0) a.G = g;
  a.G = kx::env_int("DS_ROUTER_SPLIT", a.G);
  if (a.G < 1 || E % (a.G * 8)) return DS_ERR_BAD_PLAN;
  a.H = H; a.N = E / a.G; a.piece = a.N < 128 ? a.N : 128;
  if (a.N % a.piece) return DS_ERR_BAD_PLAN;
  a.parts = g_state;
  a.x_map = kx::make_map(x, H, T, int64_t(H) * 2, 64, 128, kx::kMapBf16);
  a.gate_map = kx::make_map(gate, H, E, int64_t(H) * 2, 64, a.piece, kx::kMapBf16);
  a.stage_bytes = 128 * 128 + (a.N * 128 + 1023) / 1024 * 1024;
  const int fit = int((kx::kMaxDynSmem - sizeof(kx::RouterSmem)) / size_t(a.stage_bytes));
  a.stages = fit < kx::kRouterMaxStages ? fit : kx::kRouterMaxStages;
  if (a.G > 1) {
    ds::Scratch sc{static_cast<uint8_t*>(scratch), bytes};
    a.score = sc.take<float>(size_t(T) * size_t(E));
    if (!sc.ok) { std::fprintf(stderr, "[fused_router] scratch: need %zu bytes, have %zu\n", sc.used, bytes); return DS_ERR_SCRATCH_TOO_SMALL; }
  }
  if (m) g_t.start(st);
  int rc = 0;
  KX_LAUNCH(rc, st, blocks * a.G, kx::kRouterThreads, 1, size_t(a.stages) * size_t(a.stage_bytes) + sizeof(kx::RouterSmem), true, (a),
            kx::router_kernel);
  if (rc == 0) {
    if (int32_t* list = ds::find_ptr<int32_t>(w, nw, KX_IO_ROUTE_LIST)) {
      kx::ListArgs la{a.plan, a.ids, list};
      KX_LAUNCH(rc, st, kx::div_up(T * k, 256), 256, 1, 0, true, (la), kx::route_list_kernel);
    }
  }
  if (rc != 0) { std::fprintf(stderr, "[fused_router] launch failed: %d\n", rc); return DS_ERR_CUDA; }
  if (m) {
    const uint64_t uT = uint64_t(T), hbm = uT * uint64_t(H) * 2 + uint64_t(E) * uint64_t(H) * 2 + uT * uint64_t(k) * 12;
    const uint64_t flops = 2 * uT * uint64_t(E) * uint64_t(H);
    kx::fill_metrics(m, g_t.stop_us(st), hbm, flops, double(flops) / kx::kBf16);
  }
  return ds::cuda_status("fused_router run");
}
void teardown() {
  g_t.destroy();
  if (g_state) cudaFree(g_state);
  g_state = nullptr;
}

const DsKernelPluginVTable kVTable = {DS_KERNEL_PLUGIN_MAGIC, DS_KERNEL_ABI_VERSION, KX_KERNEL_ROUTER_PERMUTE,
                                      sizeof(DsKernelPluginVTable), "fused_router_permute", DS_TARGET, ds_build_id, init, run, teardown};
}  // namespace

extern "C" DS_PLUGIN_EXPORT const DsKernelPluginVTable* ds_kernel_plugin_get_vtable(void) { return &kVTable; }
