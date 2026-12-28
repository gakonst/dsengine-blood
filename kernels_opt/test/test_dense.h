// test_dense.h: the cuBLASLt plugin against a double-precision product, plain and grouped.
#pragma once
namespace {
void dense(const Plugin& p, int T, int M, int K, int G) {
  std::printf("dense T=%d M=%d K=%d groups=%d\n", T, M, K, G);
  const size_t t = size_t(T), m = size_t(M), k = size_t(K), g = size_t(G);
  const Mat8 w = fp8(m * g, k);
  std::vector<uint8_t> x(g * t * k), xs(x.size() / 32);
  for (auto& b : x) b = uint8_t((rng() % 100) | (rng() & 0x80));
  for (auto& s : xs) s = uint8_t(118 + rng() % 5);
  Dev dw(w.w), dws(w.s), dx(x), dxs(xs), y(g * t * m * 2);
  Call c(T, 5120, 2304, 384, 6);
  c.scratch = Dev(size_t(64) << 20);
  c.bind(KX_IO_DENSE_W, dw); c.bind(KX_IO_DENSE_W_SCALE, dws); c.bind(KX_IO_DENSE_X8, dx); c.bind(KX_IO_DENSE_X8_SCALE, dxs); c.bind(KX_IO_DENSE_Y, y);
  if (G > 1) c.bind(KX_IO_DENSE_GROUPS, nullptr, g);
  for (int rep = 0; rep < 2; ++rep) check(c.run(p) == DS_OK, "dense run");
  cudaStreamSynchronize(nullptr);
  const auto xv = dec8(x, xs);
  std::vector<double> want;
  for (size_t i = 0; i < g; ++i) {
    const std::vector<double> part(xv.begin() + long(i * t * k), xv.begin() + long((i + 1) * t * k));
    const auto o = matmul(w.v.data() + i * m * k, m, k, part);
    want.insert(want.end(), o.begin(), o.end());
  }
  near(dbl(y.get<uint16_t>()), want, m, 5e-3, "product");
}
void dense_tests(const std::string& dir) {
  Plugin p(dir + "/libkx_dense_fp8.so");
  dense(p, 5, 72, 256, 1);
  dense(p, 33, 512, 640, 1);
  dense(p, 7, 64, 512, 8);
}
}  // namespace
