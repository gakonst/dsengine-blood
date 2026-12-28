// ds_quant.cuh: the number formats of DeepSeek-V4.1-Flash, one copy for every kernel. Bit-exact with the official
// quantizers: round to nearest even, UE8M0 scales = 2^ceil(log2(amax / max)), E4M3 scales on the compressed KV.
#pragma once
#include "ds_rt.cuh"

namespace ds {

DS_HD uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
DS_HD float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

DS_HD uint16_t bf16_enc(float f) {  // nearest, ties to even
  const uint32_t u = f2u(f);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
DS_HD float bf16_dec(uint16_t b) { return u2f(uint32_t(b) << 16); }

// |x| <= 448
DS_HD uint8_t e4m3_enc(float x) {
  const uint32_t u = f2u(x), s = (u >> 24) & 0x80u, a = u & 0x7fffffffu;
  if (a < 0x3c800000u) return uint8_t(s | uint32_t(rintf(u2f(a) * 512.0f)));  // below 2^-6: steps of 2^-9
  return uint8_t(s | (((a + 0x7ffffu + ((a >> 20) & 1u)) >> 20) - (120u << 3)));
}
DS_HD float e4m3_dec(uint32_t c) {
  const uint32_t e = (c >> 3) & 15u, m = c & 7u, s = (c & 0x80u) << 24;
  return e == 0 ? u2f(f2u(float(m) * 0.001953125f) | s) : u2f(s | ((e + 120u) << 23) | (m << 20));
}

// E2M1 nibble: |v| = 0 .5 1 1.5 2 3 4 6, bit 3 = sign
DS_HD float e2m1_dec(uint32_t n) {
  const uint32_t m = n & 7u, s = (n & 8u) << 28;
  return m < 2 ? u2f(f2u(float(m) * 0.5f) | s) : u2f(s | (((m >> 1) + 126u) << 23) | ((m & 1u) << 22));
}
DS_HD uint32_t e2m1_enc(float y) {  // y already divided by its scale
  const float c = y < -6.0f ? -6.0f : (y > 6.0f ? 6.0f : y), a = fabsf(c);
  const float step = a < 2.0f ? 0.5f : (a < 4.0f ? 1.0f : 2.0f), r = rintf(a / step) * step;
  const uint32_t i = r < 2.0f ? uint32_t(r * 2.0f) : (r < 4.0f ? uint32_t(r) + 2u : uint32_t(r * 0.5f) + 4u);
  return i | ((f2u(c) >> 28) & 8u);
}
// Four E2M1 nibbles (the low 16 bits) to four E4M3 bytes: E2M1 is a subset of E4M3, so this is lossless.
DS_HD uint32_t e2m1x4_to_e4m3(uint32_t v) {
  uint32_t x = (v | (v << 8)) & 0x00ff00ffu;
  x = (x | (x << 4)) & 0x0f0f0f0fu;
  const uint32_t m = x & 0x07070707u, s = (x & 0x08080808u) << 4;
  const uint32_t ge2 = ((m >> 1) | (m >> 2)) & 0x01010101u, nz = (ge2 | m) & 0x01010101u;
  return s | (nz * 0x30u + ((m & (ge2 * 7u)) << 2));
}

DS_HD float ue8m0_dec(uint32_t c) { return u2f(c << 23); }  // codes 1..254
DS_HD uint8_t pow2_ceil_code(float v) {                      // 2^ceil(log2 v), v a positive normal float
  const uint32_t u = f2u(v);
  return uint8_t(((u >> 23) & 0xffu) + ((u & 0x7fffffu) != 0 ? 1u : 0u));
}
DS_HD uint8_t act_scale_code(float amax) { return pow2_ceil_code(fmaxf(amax, 1e-4f) * (1.0f / 448.0f)); }
DS_HD float clampf(float v, float m) { return fminf(fmaxf(v, -m), m); }

// ---- rows

constexpr int kWinRow = 528, kLatRow = 288, kIdxRow = 68, kIdxDim = 128;

DS_HD float win_elem(const uint8_t* row, int d, int D) { return e4m3_dec(row[d]) * ue8m0_dec(row[D + d / 32]); }
DS_HD float lat_elem(const uint8_t* row, int d, int D) {
  return e2m1_dec(uint32_t(row[d / 2]) >> (4 * (d & 1))) * e4m3_dec(row[D / 2 + d / 16]);
}
DS_HD float idx_elem(const uint8_t* row, int d) {
  return e2m1_dec(uint32_t(row[d / 2]) >> (4 * (d & 1))) * ue8m0_dec(row[kIdxDim / 2 + d / 32]);
}

}  // namespace ds
