// Number formats of DeepSeek-V4.1-Flash, written from their definitions rather than with the bit tricks kernels use, so
// that a shared mistake is unlikely. Decoders return exact doubles. Quantizers work in float32 because the official ones
// do: which side of a power of two a scale lands on is decided by float32 rounding.
//
//   E4M3  sign, 4 exponent bits (bias 7), 3 mantissa bits, no infinity, 0x7f / 0xff are NaN, largest value 448
//   E2M1  sign, 2 exponent bits (bias 1), 1 mantissa bit: 0 .5 1 1.5 2 3 4 6; two per byte, even element in the low nibble
//   E8M0  2^(c - 127), code 0 is 2^-127 (not zero), 255 is NaN
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace oracle {

inline double e4m3(uint8_t c) {
  const int e = (c >> 3) & 15, m = c & 7;
  if (e == 15 && m == 7) return std::numeric_limits<double>::quiet_NaN();
  const double v = e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
  return c & 0x80 ? -v : v;
}
inline double e2m1(uint8_t n) {
  static const double v[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
  return n & 8 ? -v[n & 7] : v[n & 7];
}
inline double e8m0(uint8_t c) { return c == 255 ? std::numeric_limits<double>::quiet_NaN() : std::ldexp(1.0, int(c) - 127); }

// Nearest value of a small float with `man` mantissa bits and smallest normal exponent `emin`, ties to even, saturating.
inline uint8_t encode_small(double x, int man, int emin, int max_code) {
  const double a = std::fabs(x);
  int code = 0;
  if (a > 0) {
    const int e = std::max(std::ilogb(a), emin);
    const int n = int(std::nearbyint(std::ldexp(a, man - e)));  // in [0, 2^(man + 1)]
    code = std::min(((e - emin) << man) + n, max_code);         // n >= 2^man carries into the exponent field
  }
  return uint8_t(code);
}
inline uint8_t e4m3_enc(double x) { return uint8_t(encode_small(x, 3, -6, 0x7e) | (std::signbit(x) ? 0x80 : 0)); }
inline uint8_t e2m1_enc(double x) { return uint8_t(encode_small(x, 1, 0, 7) | (std::signbit(x) ? 8 : 0)); }

inline float bf16_value(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline uint16_t bf16_bits(float f) {  // nearest, ties to even
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const uint32_t low = u & 0xffffu;
  u >>= 16;
  if (low > 0x8000u || (low == 0x8000u && (u & 1))) ++u;
  return uint16_t(u);
}
inline float bf16_round(double x) { return bf16_value(bf16_bits(float(x))); }

// E8M0 code of 2^ceil(log2 v), v a positive normal float.
inline uint8_t pow2_ceil_code(float v) {
  int e;
  const float m = std::frexp(v, &e);
  return uint8_t((m == 0.5f ? e - 1 : e) + 127);
}

inline float amax(const float* x, int n) {
  float m = 0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(x[i]));
  return m;
}

// Activations and window KV: E4M3 with one E8M0 scale per 32 values, amax floored at 1e-4.
inline void act_quant(const float* x, int n, uint8_t* code, uint8_t* scale) {
  for (int b = 0; b < n / 32; ++b) {
    const uint8_t c = pow2_ceil_code(std::max(amax(x + b * 32, 32), 1e-4f) * float(1.0 / 448.0));
    const double s = e8m0(c);
    for (int i = b * 32; i < b * 32 + 32; ++i) code[i] = e4m3_enc(std::clamp(x[i] / s, -448.0, 448.0));
    scale[b] = c;
  }
}
// Compressed KV: E2M1 with one E4M3 scale per 16 values.
inline void latent_quant(const float* x, int n, uint8_t* nibbles, uint8_t* scale) {
  for (int b = 0; b < n / 16; ++b) {
    const float m = std::max(amax(x + b * 16, 16), 6.0f / 512.0f);
    scale[b] = e4m3_enc(std::min(m / 6.0f, 448.0f));
    const float s = float(e4m3(scale[b]));
    for (int i = b * 16; i < b * 16 + 16; i += 2)
      nibbles[i / 2] = uint8_t(e2m1_enc(std::clamp(x[i] / s, -6.0f, 6.0f)) | (e2m1_enc(std::clamp(x[i + 1] / s, -6.0f, 6.0f)) << 4));
  }
}
// Index queries and keys: E2M1 with one E8M0 scale per 32 values.
inline void index_quant(const float* x, int n, uint8_t* nibbles, uint8_t* scale) {
  for (int b = 0; b < n / 32; ++b) {
    scale[b] = pow2_ceil_code(std::max(amax(x + b * 32, 32), std::ldexp(6.0f, -126)) * float(1.0 / 6.0));
    const double s = e8m0(scale[b]);
    for (int i = b * 32; i < b * 32 + 32; i += 2)
      nibbles[i / 2] = uint8_t(e2m1_enc(std::clamp(x[i] / s, -6.0, 6.0)) | (e2m1_enc(std::clamp(x[i + 1] / s, -6.0, 6.0)) << 4));
  }
}

inline double nibble(const uint8_t* p, int i) { return e2m1((p[i / 2] >> (4 * (i & 1))) & 15); }

// Row formats: values first, then scales.
inline int window_row_bytes(int d) { return d + d / 32; }
inline int latent_row_bytes(int d) { return d / 2 + d / 16; }
inline int index_row_bytes(int d) { return d / 2 + d / 32; }
inline void window_row(const uint8_t* r, int d, float* out) {
  for (int i = 0; i < d; ++i) out[i] = float(e4m3(r[i]) * e8m0(r[d + i / 32]));
}
inline void latent_row(const uint8_t* r, int d, float* out) {
  for (int i = 0; i < d; ++i) out[i] = float(nibble(r, i) * e4m3(r[d / 2 + i / 16]));
}
inline void index_row(const uint8_t* r, int d, float* out) {
  for (int i = 0; i < d; ++i) out[i] = float(nibble(r, i) * e8m0(r[d / 2 + i / 32]));
}

}  // namespace oracle
