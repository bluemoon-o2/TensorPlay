// CPU scaled-dot-product attention kernels.
// lives under transformers/, not an "llm" grab-bag.
//
// The fused flash path tiles the query and key axes, runs BLAS gemm for
// Q K^T and P V per tile with a row softmax in between (runtime-dispatched
// vector exp: AVX-512 -> AVX2 -> scalar), and shares the tiles over the
// intra-op pool.  f16/bf16 inputs accumulate in f32; f64 accumulates in f64.

#include <algorithm>
#include <type_traits>
#include <vector>

#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "GradMode.h"
#include "DTypeNames.h"
#include "Parallel.h"

#include "../composite/AttentionComposite.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
#include <type_traits>
#include <vector>

#if defined(USE_MKL)
#include <mkl.h>
#elif defined(USE_BLAS)
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif
#include "cpu/vec/SleefShims.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define TP_SDPA_SLEEF 1
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tensorplay {
namespace cpu {

namespace ops = tensorplay::tpx::ops;

namespace {

// Vectorized exp over a row.  Each lane width lives in its own function so
// the wider instruction set is confined to code reached only after the
// running CPU reported it; the TU itself compiles with base x86-64 flags.
// Every helper returns how many leading elements it handled and the caller
// finishes the tail through libm.
#if defined(TP_SDPA_SLEEF)
__attribute__((target("avx512f")))
int64_t vexp_f32_avx512(const float* x, float* y, int64_t n) {
  int64_t i = 0;
  for (; i + 16 <= n; i += 16)
    _mm512_storeu_ps(y + i, tensorplay::tpsleef::exp(_mm512_loadu_ps(x + i)));
  return i;
}

__attribute__((target("avx2")))
int64_t vexp_f32_avx2(const float* x, float* y, int64_t n) {
  int64_t i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(y + i, tensorplay::tpsleef::exp(_mm256_loadu_ps(x + i)));
  return i;
}

__attribute__((target("avx512f")))
int64_t vexp_f64_avx512(const double* x, double* y, int64_t n) {
  int64_t i = 0;
  for (; i + 8 <= n; i += 8)
    _mm512_storeu_pd(y + i, tensorplay::tpsleef::exp(_mm512_loadu_pd(x + i)));
  return i;
}

__attribute__((target("avx2")))
int64_t vexp_f64_avx2(const double* x, double* y, int64_t n) {
  int64_t i = 0;
  for (; i + 4 <= n; i += 4)
    _mm256_storeu_pd(y + i, tensorplay::tpsleef::exp(_mm256_loadu_pd(x + i)));
  return i;
}

// 2: AVX-512F, 1: AVX2, 0: neither.
int vexp_isa_level() {
  static const int level = __builtin_cpu_supports("avx512f")
                               ? 2
                               : (__builtin_cpu_supports("avx2") ? 1 : 0);
  return level;
}
#endif

#if defined(TP_SDPA_SLEEF)
inline bool flash_has_avx512f() {
  static const bool supported = __builtin_cpu_supports("avx512f") &&
                                __builtin_cpu_supports("avx2") &&
                                __builtin_cpu_supports("fma");
  return supported;
}

inline bool flash_has_avx2_fma() {
  static const bool supported =
      __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return supported;
}

__attribute__((target("avx512f"), always_inline))
static inline __m512 flash_fast_exp_nonpos_f32_avx512(__m512 x) {
  const __m512 c1 = _mm512_set1_ps(0.999999701f);
  const __m512 c2 = _mm512_set1_ps(0.499991506f);
  const __m512 c3 = _mm512_set1_ps(0.166676521f);
  const __m512 c4 = _mm512_set1_ps(0.0418978221f);
  const __m512 c5 = _mm512_set1_ps(0.00828929059f);
  const __m512 log2e = _mm512_castsi512_ps(_mm512_set1_epi32(0x3fb8aa3b));
  const __m512 ln2 = _mm512_castsi512_ps(_mm512_set1_epi32(0x3f317218));
  const __m512 ln_min = _mm512_castsi512_ps(_mm512_set1_epi32(0xc2aeac50));
  const __m512 half = _mm512_set1_ps(0.5f);
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 two = _mm512_set1_ps(2.0f);
  const __m512 zero = _mm512_setzero_ps();
  const __m512i bias = _mm512_set1_epi32(127);

  const __mmask16 underflow = _mm512_cmp_ps_mask(x, ln_min, _CMP_LT_OQ);
  const __m512 xc = _mm512_max_ps(ln_min, x);
  const __m512 fx = _mm512_roundscale_ps(
      _mm512_fmadd_ps(xc, log2e, half),
      _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
  const __m512 r = _mm512_fnmadd_ps(fx, ln2, xc);
  __m512 poly = _mm512_fmadd_ps(r, c5, c4);
  poly = _mm512_fmadd_ps(r, poly, c3);
  poly = _mm512_fmadd_ps(r, poly, c2);
  poly = _mm512_fmadd_ps(r, poly, c1);
  poly = _mm512_fmadd_ps(r, poly, one);
  const __m512i exp_i = _mm512_slli_epi32(
      _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_sub_ps(fx, one)), bias), 23);
  const __m512 scale = _mm512_mask_blend_ps(underflow, _mm512_castsi512_ps(exp_i), zero);
  return _mm512_mul_ps(_mm512_mul_ps(poly, scale), two);
}

__attribute__((target("avx512f"), always_inline))
static inline __m128 flash_hsum4_avx512(__m512 a0, __m512 a1, __m512 a2, __m512 a3) {
  const __m256 s0 = _mm256_add_ps(_mm512_castps512_ps256(a0),
                                  _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a0), 1)));
  const __m256 s1 = _mm256_add_ps(_mm512_castps512_ps256(a1),
                                  _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a1), 1)));
  const __m256 s2 = _mm256_add_ps(_mm512_castps512_ps256(a2),
                                  _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a2), 1)));
  const __m256 s3 = _mm256_add_ps(_mm512_castps512_ps256(a3),
                                  _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a3), 1)));
  const __m128 v0 = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
  const __m128 v1 = _mm_add_ps(_mm256_castps256_ps128(s1), _mm256_extractf128_ps(s1, 1));
  const __m128 v2 = _mm_add_ps(_mm256_castps256_ps128(s2), _mm256_extractf128_ps(s2, 1));
  const __m128 v3 = _mm_add_ps(_mm256_castps256_ps128(s3), _mm256_extractf128_ps(s3, 1));
  return _mm_hadd_ps(_mm_hadd_ps(v0, v1), _mm_hadd_ps(v2, v3));
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m128 flash_hsum4_avx2(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
  const __m128 v0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
  const __m128 v1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
  const __m128 v2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
  const __m128 v3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
  return _mm_hadd_ps(_mm_hadd_ps(v0, v1), _mm_hadd_ps(v2, v3));
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256 flash_fast_exp_nonpos_f32_avx2(__m256 x) {
  const __m256 c1 = _mm256_set1_ps(0.999999701f);
  const __m256 c2 = _mm256_set1_ps(0.499991506f);
  const __m256 c3 = _mm256_set1_ps(0.166676521f);
  const __m256 c4 = _mm256_set1_ps(0.0418978221f);
  const __m256 c5 = _mm256_set1_ps(0.00828929059f);
  const __m256 log2e = _mm256_castsi256_ps(_mm256_set1_epi32(0x3fb8aa3b));
  const __m256 ln2 = _mm256_castsi256_ps(_mm256_set1_epi32(0x3f317218));
  const __m256 ln_min = _mm256_castsi256_ps(_mm256_set1_epi32(0xc2aeac50));
  const __m256 half = _mm256_set1_ps(0.5f);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 two = _mm256_set1_ps(2.0f);
  const __m256 zero = _mm256_setzero_ps();
  const __m256i bias = _mm256_set1_epi32(127);

  const __m256 underflow = _mm256_cmp_ps(x, ln_min, _CMP_LT_OQ);
  const __m256 xc = _mm256_max_ps(ln_min, x);
  const __m256 fx = _mm256_floor_ps(_mm256_fmadd_ps(xc, log2e, half));
  const __m256 r = _mm256_fnmadd_ps(fx, ln2, xc);
  __m256 poly = _mm256_fmadd_ps(r, c5, c4);
  poly = _mm256_fmadd_ps(r, poly, c3);
  poly = _mm256_fmadd_ps(r, poly, c2);
  poly = _mm256_fmadd_ps(r, poly, c1);
  poly = _mm256_fmadd_ps(r, poly, one);
  const __m256i exp_i = _mm256_slli_epi32(
      _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_sub_ps(fx, one)), bias), 23);
  const __m256 scale = _mm256_blendv_ps(_mm256_castsi256_ps(exp_i), zero, underflow);
  return _mm256_mul_ps(_mm256_mul_ps(poly, scale), two);
}

__attribute__((target("avx2,fma"), noinline))
void flash_softmax_tile_f32_avx2(float* __restrict__ qk, int64_t qb, int64_t kvb,
                                 int64_t m, int64_t Skv,
                                 const float* __restrict__ mp, bool is_causal,
                                 float* __restrict__ lp) {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  for (int64_t row = 0; row < qb; ++row) {
    float* r = qk + row * kvb;
    const int64_t valid =
        is_causal ? std::min<int64_t>(std::max<int64_t>(m + row + 1, 0), kvb)
                  : kvb;
    if (valid <= 0) {
      std::memset(r, 0, static_cast<size_t>(kvb) * sizeof(float));
      if (lp != nullptr) lp[row] = 0.0f;
      continue;
    }
    __m256 vmax0 = _mm256_set1_ps(neg_inf);
    __m256 vmax1 = vmax0;
    int64_t c = 0;
    if (mp != nullptr) {
      const float* mr = mp + (m + row) * Skv;
      for (; c + 16 <= valid; c += 16) {
        const __m256 v0 = _mm256_add_ps(_mm256_loadu_ps(r + c), _mm256_loadu_ps(mr + c));
        const __m256 v1 = _mm256_add_ps(_mm256_loadu_ps(r + c + 8), _mm256_loadu_ps(mr + c + 8));
        _mm256_storeu_ps(r + c, v0);
        _mm256_storeu_ps(r + c + 8, v1);
        vmax0 = _mm256_max_ps(vmax0, v0);
        vmax1 = _mm256_max_ps(vmax1, v1);
      }
      for (; c + 8 <= valid; c += 8) {
        const __m256 v = _mm256_add_ps(_mm256_loadu_ps(r + c), _mm256_loadu_ps(mr + c));
        _mm256_storeu_ps(r + c, v);
        vmax0 = _mm256_max_ps(vmax0, v);
      }
    } else {
      for (; c + 16 <= valid; c += 16) {
        vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(r + c));
        vmax1 = _mm256_max_ps(vmax1, _mm256_loadu_ps(r + c + 8));
      }
      for (; c + 8 <= valid; c += 8) {
        vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(r + c));
      }
    }
    const __m256 vmax = _mm256_max_ps(vmax0, vmax1);
    __m128 hi = _mm256_extractf128_ps(vmax, 1);
    __m128 lo = _mm256_castps256_ps128(vmax);
    __m128 m4 = _mm_max_ps(lo, hi);
    __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    float mx = _mm_cvtss_f32(m1);
    if (mp != nullptr) {
      const float* mr = mp + (m + row) * Skv;
      for (; c < valid; ++c) {
        const float v = r[c] + mr[c];
        r[c] = v;
        if (v > mx) mx = v;
      }
    } else {
      for (; c < valid; ++c) {
        if (r[c] > mx) mx = r[c];
      }
    }
    if (mx == neg_inf) {
      std::memset(r, 0, static_cast<size_t>(kvb) * sizeof(float));
      if (lp != nullptr) lp[row] = 0.0f;
      continue;
    }
    const __m256 vmx = _mm256_set1_ps(mx);
    __m256 vsum0 = _mm256_setzero_ps();
    __m256 vsum1 = _mm256_setzero_ps();
    c = 0;
    for (; c + 16 <= valid; c += 16) {
      const __m256 e0 = flash_fast_exp_nonpos_f32_avx2(_mm256_sub_ps(_mm256_loadu_ps(r + c), vmx));
      const __m256 e1 = flash_fast_exp_nonpos_f32_avx2(_mm256_sub_ps(_mm256_loadu_ps(r + c + 8), vmx));
      _mm256_storeu_ps(r + c, e0);
      _mm256_storeu_ps(r + c + 8, e1);
      vsum0 = _mm256_add_ps(vsum0, e0);
      vsum1 = _mm256_add_ps(vsum1, e1);
    }
    __m256 vsum = _mm256_add_ps(vsum0, vsum1);
    for (; c + 8 <= valid; c += 8) {
      const __m256 e = flash_fast_exp_nonpos_f32_avx2(_mm256_sub_ps(_mm256_loadu_ps(r + c), vmx));
      _mm256_storeu_ps(r + c, e);
      vsum = _mm256_add_ps(vsum, e);
    }
    __m128 sh = _mm256_extractf128_ps(vsum, 1);
    __m128 sl = _mm256_castps256_ps128(vsum);
    __m128 s4 = _mm_add_ps(sl, sh);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    float sum = _mm_cvtss_f32(s1);
    for (; c < valid; ++c) {
      const float e = std::exp(r[c] - mx);
      r[c] = e;
      sum += e;
    }
    const float inv = (sum == 0.0f) ? 0.0f : (1.0f / sum);
    const __m256 vinv = _mm256_set1_ps(inv);
    c = 0;
    for (; c + 16 <= valid; c += 16) {
      _mm256_storeu_ps(r + c, _mm256_mul_ps(_mm256_loadu_ps(r + c), vinv));
      _mm256_storeu_ps(r + c + 8, _mm256_mul_ps(_mm256_loadu_ps(r + c + 8), vinv));
    }
    for (; c + 8 <= valid; c += 8) {
      _mm256_storeu_ps(r + c, _mm256_mul_ps(_mm256_loadu_ps(r + c), vinv));
    }
    for (; c < valid; ++c) r[c] *= inv;
    if (valid < kvb) {
      std::memset(r + valid, 0, static_cast<size_t>(kvb - valid) * sizeof(float));
    }
    if (lp != nullptr) {
      lp[row] = mx + std::log(sum == 0.0f ? 1.0f : sum);
    }
  }
}

// NaN-propagating SSE 4-lane max: x86 vmaxps(a, b) returns b when a is NaN,
// so OR-ing with cmpunord(a, a) guarantees any NaN lane in either a or b
// produces qNaN (matching IEEE max / std::isnan semantics).
#define TP_SDPA_MAX_NAN_PS(a, b) _mm_or_ps(_mm_max_ps((a), (b)), _mm_cmpunord_ps((a), (a)))

// Fused single-query (Tq == 1) decode kernels on x86_64 AVX-512 and AVX2:
// Eliminates per-head cblas_sgemm(M=1) dispatch overhead and the 3rd softmax
// normalization pass by keeping Q and O register-resident (4 ZMM or 8 YMM regs
// for D == 64), interleaving 4 keys per Q@K^T step, running inline fast exp,
// and scaling O by 1/sum once on store.
__attribute__((target("avx512f"), noinline))
static void flash_decode_single_q_f32_avx512(
    const float* __restrict__ qp, const float* __restrict__ kp, int64_t kst,
    const float* __restrict__ vp, int64_t vst, const float* __restrict__ mp,
    float* __restrict__ qk, float* __restrict__ op, float* __restrict__ lp,
    int64_t kvb, int64_t D, float scale) {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const __m128 vscale = _mm_set1_ps(scale);
  __m128 vmax = _mm_set1_ps(neg_inf);
  int64_t c = 0;

  if (D == 64) {
    const __m512 q0 = _mm512_loadu_ps(qp + 0);
    const __m512 q1 = _mm512_loadu_ps(qp + 16);
    const __m512 q2 = _mm512_loadu_ps(qp + 32);
    const __m512 q3 = _mm512_loadu_ps(qp + 48);

    for (; c + 4 <= kvb; c += 4) {
      const float* k0 = kp + (c + 0) * kst;
      const float* k1 = kp + (c + 1) * kst;
      const float* k2 = kp + (c + 2) * kst;
      const float* k3 = kp + (c + 3) * kst;
      __m512 a0 = _mm512_mul_ps(q0, _mm512_loadu_ps(k0 + 0));
      __m512 a1 = _mm512_mul_ps(q0, _mm512_loadu_ps(k1 + 0));
      __m512 a2 = _mm512_mul_ps(q0, _mm512_loadu_ps(k2 + 0));
      __m512 a3 = _mm512_mul_ps(q0, _mm512_loadu_ps(k3 + 0));
      a0 = _mm512_fmadd_ps(q1, _mm512_loadu_ps(k0 + 16), a0);
      a1 = _mm512_fmadd_ps(q1, _mm512_loadu_ps(k1 + 16), a1);
      a2 = _mm512_fmadd_ps(q1, _mm512_loadu_ps(k2 + 16), a2);
      a3 = _mm512_fmadd_ps(q1, _mm512_loadu_ps(k3 + 16), a3);
      a0 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(k0 + 32), a0);
      a1 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(k1 + 32), a1);
      a2 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(k2 + 32), a2);
      a3 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(k3 + 32), a3);
      a0 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(k0 + 48), a0);
      a1 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(k1 + 48), a1);
      a2 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(k2 + 48), a2);
      a3 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(k3 + 48), a3);
      __m128 s = _mm_mul_ps(flash_hsum4_avx512(a0, a1, a2, a3), vscale);
      if (mp != nullptr) s = _mm_add_ps(s, _mm_loadu_ps(mp + c));
      vmax = TP_SDPA_MAX_NAN_PS(vmax, s);
      _mm_storeu_ps(qk + c, s);
    }
    const __m128 m2 = TP_SDPA_MAX_NAN_PS(vmax, _mm_movehl_ps(vmax, vmax));
    const __m128 m1 = TP_SDPA_MAX_NAN_PS(m2, _mm_shuffle_ps(m2, m2, 1));
    float mx = _mm_cvtss_f32(m1);
    for (; c < kvb; ++c) {
      const float* kc = kp + c * kst;
      __m512 a = _mm512_mul_ps(q0, _mm512_loadu_ps(kc + 0));
      a = _mm512_fmadd_ps(q1, _mm512_loadu_ps(kc + 16), a);
      a = _mm512_fmadd_ps(q2, _mm512_loadu_ps(kc + 32), a);
      a = _mm512_fmadd_ps(q3, _mm512_loadu_ps(kc + 48), a);
      float sv = _mm512_reduce_add_ps(a) * scale;
      if (mp != nullptr) sv += mp[c];
      qk[c] = sv;
      if (sv > mx || std::isnan(sv)) mx = sv;
    }
    if (mx == neg_inf) {
      for (int64_t d = 0; d < 64; ++d) op[d] = 0.0f;
      if (lp != nullptr) lp[0] = 0.0f;
      return;
    }
    const __m512 vmx = _mm512_set1_ps(mx);
    __m512 vsum0 = _mm512_setzero_ps(), vsum1 = _mm512_setzero_ps();
    c = 0;
    for (; c + 32 <= kvb; c += 32) {
      const __m512 e0 = flash_fast_exp_nonpos_f32_avx512(_mm512_sub_ps(_mm512_loadu_ps(qk + c), vmx));
      const __m512 e1 = flash_fast_exp_nonpos_f32_avx512(_mm512_sub_ps(_mm512_loadu_ps(qk + c + 16), vmx));
      _mm512_storeu_ps(qk + c, e0);
      _mm512_storeu_ps(qk + c + 16, e1);
      vsum0 = _mm512_add_ps(vsum0, e0);
      vsum1 = _mm512_add_ps(vsum1, e1);
    }
    __m512 vsum = _mm512_add_ps(vsum0, vsum1);
    for (; c + 16 <= kvb; c += 16) {
      const __m512 e = flash_fast_exp_nonpos_f32_avx512(_mm512_sub_ps(_mm512_loadu_ps(qk + c), vmx));
      _mm512_storeu_ps(qk + c, e);
      vsum = _mm512_add_ps(vsum, e);
    }
    float sum = _mm512_reduce_add_ps(vsum);
    for (; c < kvb; ++c) {
      const float e = std::exp(qk[c] - mx);
      qk[c] = e;
      sum += e;
    }
    const float inv_sum = (sum == 0.0f) ? 0.0f : (1.0f / sum);
    if (lp != nullptr) lp[0] = mx + std::log(sum == 0.0f ? 1.0f : sum);

    __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps();
    __m512 o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
    c = 0;
    for (; c + 4 <= kvb; c += 4) {
      const __m512 w0 = _mm512_set1_ps(qk[c + 0]);
      const __m512 w1 = _mm512_set1_ps(qk[c + 1]);
      const __m512 w2 = _mm512_set1_ps(qk[c + 2]);
      const __m512 w3 = _mm512_set1_ps(qk[c + 3]);
      const float* v0 = vp + (c + 0) * vst;
      const float* v1 = vp + (c + 1) * vst;
      const float* v2 = vp + (c + 2) * vst;
      const float* v3 = vp + (c + 3) * vst;
      o0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(v0 + 0),  o0);
      o1 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(v0 + 16), o1);
      o2 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(v0 + 32), o2);
      o3 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(v0 + 48), o3);
      o0 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(v1 + 0),  o0);
      o1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(v1 + 16), o1);
      o2 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(v1 + 32), o2);
      o3 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(v1 + 48), o3);
      o0 = _mm512_fmadd_ps(w2, _mm512_loadu_ps(v2 + 0),  o0);
      o1 = _mm512_fmadd_ps(w2, _mm512_loadu_ps(v2 + 16), o1);
      o2 = _mm512_fmadd_ps(w2, _mm512_loadu_ps(v2 + 32), o2);
      o3 = _mm512_fmadd_ps(w2, _mm512_loadu_ps(v2 + 48), o3);
      o0 = _mm512_fmadd_ps(w3, _mm512_loadu_ps(v3 + 0),  o0);
      o1 = _mm512_fmadd_ps(w3, _mm512_loadu_ps(v3 + 16), o1);
      o2 = _mm512_fmadd_ps(w3, _mm512_loadu_ps(v3 + 32), o2);
      o3 = _mm512_fmadd_ps(w3, _mm512_loadu_ps(v3 + 48), o3);
    }
    for (; c < kvb; ++c) {
      const __m512 w = _mm512_set1_ps(qk[c]);
      const float* vc = vp + c * vst;
      o0 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vc + 0),  o0);
      o1 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vc + 16), o1);
      o2 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vc + 32), o2);
      o3 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vc + 48), o3);
    }
    const __m512 vinv = _mm512_set1_ps(inv_sum);
    _mm512_storeu_ps(op + 0,  _mm512_mul_ps(o0, vinv));
    _mm512_storeu_ps(op + 16, _mm512_mul_ps(o1, vinv));
    _mm512_storeu_ps(op + 32, _mm512_mul_ps(o2, vinv));
    _mm512_storeu_ps(op + 48, _mm512_mul_ps(o3, vinv));
    return;
  }

  for (; c + 4 <= kvb; c += 4) {
    const float* k0 = kp + (c + 0) * kst;
    const float* k1 = kp + (c + 1) * kst;
    const float* k2 = kp + (c + 2) * kst;
    const float* k3 = kp + (c + 3) * kst;
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    int64_t d = 0;
    for (; d + 16 <= D; d += 16) {
      const __m512 qv = _mm512_loadu_ps(qp + d);
      a0 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(k0 + d), a0);
      a1 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(k1 + d), a1);
      a2 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(k2 + d), a2);
      a3 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(k3 + d), a3);
    }
    __m128 s = flash_hsum4_avx512(a0, a1, a2, a3);
    if (d < D) {
      float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
      for (; d < D; ++d) {
        const float qv = qp[d];
        t0 += qv * k0[d]; t1 += qv * k1[d]; t2 += qv * k2[d]; t3 += qv * k3[d];
      }
      s = _mm_add_ps(s, _mm_set_ps(t3, t2, t1, t0));
    }
    s = _mm_mul_ps(s, vscale);
    if (mp != nullptr) s = _mm_add_ps(s, _mm_loadu_ps(mp + c));
    vmax = TP_SDPA_MAX_NAN_PS(vmax, s);
    _mm_storeu_ps(qk + c, s);
  }
  const __m128 m2 = TP_SDPA_MAX_NAN_PS(vmax, _mm_movehl_ps(vmax, vmax));
  const __m128 m1 = TP_SDPA_MAX_NAN_PS(m2, _mm_shuffle_ps(m2, m2, 1));
  float mx = _mm_cvtss_f32(m1);
  for (; c < kvb; ++c) {
    const float* kc = kp + c * kst;
    __m512 a = _mm512_setzero_ps();
    int64_t d = 0;
    for (; d + 16 <= D; d += 16) a = _mm512_fmadd_ps(_mm512_loadu_ps(qp + d), _mm512_loadu_ps(kc + d), a);
    float sv = _mm512_reduce_add_ps(a);
    for (; d < D; ++d) sv += qp[d] * kc[d];
    sv *= scale;
    if (mp != nullptr) sv += mp[c];
    qk[c] = sv;
    if (sv > mx || std::isnan(sv)) mx = sv;
  }
  if (mx == neg_inf) {
    for (int64_t d = 0; d < D; ++d) op[d] = 0.0f;
    if (lp != nullptr) lp[0] = 0.0f;
    return;
  }
  const __m512 vmx = _mm512_set1_ps(mx);
  __m512 vsum = _mm512_setzero_ps();
  c = 0;
  for (; c + 16 <= kvb; c += 16) {
    const __m512 e = flash_fast_exp_nonpos_f32_avx512(_mm512_sub_ps(_mm512_loadu_ps(qk + c), vmx));
    _mm512_storeu_ps(qk + c, e);
    vsum = _mm512_add_ps(vsum, e);
  }
  float sum = _mm512_reduce_add_ps(vsum);
  for (; c < kvb; ++c) {
    const float e = std::exp(qk[c] - mx);
    qk[c] = e;
    sum += e;
  }
  const float inv_sum = (sum == 0.0f) ? 0.0f : (1.0f / sum);
  if (lp != nullptr) lp[0] = mx + std::log(sum == 0.0f ? 1.0f : sum);
  const __m512 vinv = _mm512_set1_ps(inv_sum);

  int64_t d = 0;
  for (; d + 64 <= D; d += 64) {
    __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps();
    __m512 o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
    for (int64_t cc = 0; cc < kvb; ++cc) {
      const __m512 w = _mm512_set1_ps(qk[cc]);
      const float* vc = vp + cc * vst + d;
      o0 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vc + 0),  o0);
      o1 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vc + 16), o1);
      o2 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vc + 32), o2);
      o3 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vc + 48), o3);
    }
    _mm512_storeu_ps(op + d + 0,  _mm512_mul_ps(o0, vinv));
    _mm512_storeu_ps(op + d + 16, _mm512_mul_ps(o1, vinv));
    _mm512_storeu_ps(op + d + 32, _mm512_mul_ps(o2, vinv));
    _mm512_storeu_ps(op + d + 48, _mm512_mul_ps(o3, vinv));
  }
  for (; d + 16 <= D; d += 16) {
    __m512 o0 = _mm512_setzero_ps();
    for (int64_t cc = 0; cc < kvb; ++cc) {
      o0 = _mm512_fmadd_ps(_mm512_set1_ps(qk[cc]), _mm512_loadu_ps(vp + cc * vst + d), o0);
    }
    _mm512_storeu_ps(op + d, _mm512_mul_ps(o0, vinv));
  }
  for (; d < D; ++d) {
    float acc = 0.0f;
    for (int64_t cc = 0; cc < kvb; ++cc) acc += qk[cc] * vp[cc * vst + d];
    op[d] = acc * inv_sum;
  }
}

__attribute__((target("avx2,fma"), noinline))
static void flash_decode_single_q_f32_avx2(
    const float* __restrict__ qp, const float* __restrict__ kp, int64_t kst,
    const float* __restrict__ vp, int64_t vst, const float* __restrict__ mp,
    float* __restrict__ qk, float* __restrict__ op, float* __restrict__ lp,
    int64_t kvb, int64_t D, float scale) {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const __m128 vscale = _mm_set1_ps(scale);
  __m128 vmax = _mm_set1_ps(neg_inf);
  int64_t c = 0;

  if (D == 64) {
    const __m256 q0 = _mm256_loadu_ps(qp + 0),  q1 = _mm256_loadu_ps(qp + 8);
    const __m256 q2 = _mm256_loadu_ps(qp + 16), q3 = _mm256_loadu_ps(qp + 24);
    const __m256 q4 = _mm256_loadu_ps(qp + 32), q5 = _mm256_loadu_ps(qp + 40);
    const __m256 q6 = _mm256_loadu_ps(qp + 48), q7 = _mm256_loadu_ps(qp + 56);

#define TP_SDPA_AVX2_Q64_STEP(qv, off)                      \
    a0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k0 + (off)), a0); \
    a1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k1 + (off)), a1); \
    a2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k2 + (off)), a2); \
    a3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k3 + (off)), a3);

    for (; c + 4 <= kvb; c += 4) {
      const float* k0 = kp + (c + 0) * kst;
      const float* k1 = kp + (c + 1) * kst;
      const float* k2 = kp + (c + 2) * kst;
      const float* k3 = kp + (c + 3) * kst;
      __m256 a0 = _mm256_mul_ps(q0, _mm256_loadu_ps(k0 + 0));
      __m256 a1 = _mm256_mul_ps(q0, _mm256_loadu_ps(k1 + 0));
      __m256 a2 = _mm256_mul_ps(q0, _mm256_loadu_ps(k2 + 0));
      __m256 a3 = _mm256_mul_ps(q0, _mm256_loadu_ps(k3 + 0));
      TP_SDPA_AVX2_Q64_STEP(q1, 8);  TP_SDPA_AVX2_Q64_STEP(q2, 16);
      TP_SDPA_AVX2_Q64_STEP(q3, 24); TP_SDPA_AVX2_Q64_STEP(q4, 32);
      TP_SDPA_AVX2_Q64_STEP(q5, 40); TP_SDPA_AVX2_Q64_STEP(q6, 48);
      TP_SDPA_AVX2_Q64_STEP(q7, 56);
      __m128 s = _mm_mul_ps(flash_hsum4_avx2(a0, a1, a2, a3), vscale);
      if (mp != nullptr) s = _mm_add_ps(s, _mm_loadu_ps(mp + c));
      vmax = TP_SDPA_MAX_NAN_PS(vmax, s);
      _mm_storeu_ps(qk + c, s);
    }
#undef TP_SDPA_AVX2_Q64_STEP

    const __m128 m2 = TP_SDPA_MAX_NAN_PS(vmax, _mm_movehl_ps(vmax, vmax));
    const __m128 m1 = TP_SDPA_MAX_NAN_PS(m2, _mm_shuffle_ps(m2, m2, 1));
    float mx = _mm_cvtss_f32(m1);
    for (; c < kvb; ++c) {
      const float* kc = kp + c * kst;
      __m256 a0 = _mm256_mul_ps(q0, _mm256_loadu_ps(kc + 0));
      __m256 a1 = _mm256_mul_ps(q1, _mm256_loadu_ps(kc + 8));
      a0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(kc + 16), a0);
      a1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(kc + 24), a1);
      a0 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(kc + 32), a0);
      a1 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(kc + 40), a1);
      a0 = _mm256_fmadd_ps(q6, _mm256_loadu_ps(kc + 48), a0);
      a1 = _mm256_fmadd_ps(q7, _mm256_loadu_ps(kc + 56), a1);
      const __m256 as = _mm256_add_ps(a0, a1);
      const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(as), _mm256_extractf128_ps(as, 1));
      const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
      float sv = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1))) * scale;
      if (mp != nullptr) sv += mp[c];
      qk[c] = sv;
      if (sv > mx || std::isnan(sv)) mx = sv;
    }
    if (mx == neg_inf) {
      for (int64_t d = 0; d < 64; ++d) op[d] = 0.0f;
      if (lp != nullptr) lp[0] = 0.0f;
      return;
    }
    const __m256 vmx = _mm256_set1_ps(mx);
    __m256 vsum0 = _mm256_setzero_ps(), vsum1 = _mm256_setzero_ps();
    c = 0;
    for (; c + 16 <= kvb; c += 16) {
      const __m256 e0 = flash_fast_exp_nonpos_f32_avx2(_mm256_sub_ps(_mm256_loadu_ps(qk + c), vmx));
      const __m256 e1 = flash_fast_exp_nonpos_f32_avx2(_mm256_sub_ps(_mm256_loadu_ps(qk + c + 8), vmx));
      _mm256_storeu_ps(qk + c, e0);
      _mm256_storeu_ps(qk + c + 8, e1);
      vsum0 = _mm256_add_ps(vsum0, e0);
      vsum1 = _mm256_add_ps(vsum1, e1);
    }
    __m256 vsum = _mm256_add_ps(vsum0, vsum1);
    for (; c + 8 <= kvb; c += 8) {
      const __m256 e = flash_fast_exp_nonpos_f32_avx2(_mm256_sub_ps(_mm256_loadu_ps(qk + c), vmx));
      _mm256_storeu_ps(qk + c, e);
      vsum = _mm256_add_ps(vsum, e);
    }
    const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
    const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    float sum = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
    for (; c < kvb; ++c) {
      const float e = std::exp(qk[c] - mx);
      qk[c] = e;
      sum += e;
    }
    const float inv_sum = (sum == 0.0f) ? 0.0f : (1.0f / sum);
    if (lp != nullptr) lp[0] = mx + std::log(sum == 0.0f ? 1.0f : sum);

    __m256 o0 = _mm256_setzero_ps(), o1 = o0, o2 = o0, o3 = o0;
    __m256 o4 = o0, o5 = o0, o6 = o0, o7 = o0;
    for (int64_t cc = 0; cc < kvb; ++cc) {
      const __m256 w = _mm256_set1_ps(qk[cc]);
      const float* vc = vp + cc * vst;
      o0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vc + 0),  o0);
      o1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vc + 8),  o1);
      o2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vc + 16), o2);
      o3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vc + 24), o3);
      o4 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vc + 32), o4);
      o5 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vc + 40), o5);
      o6 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vc + 48), o6);
      o7 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vc + 56), o7);
    }
    const __m256 vinv = _mm256_set1_ps(inv_sum);
    _mm256_storeu_ps(op + 0,  _mm256_mul_ps(o0, vinv));
    _mm256_storeu_ps(op + 8,  _mm256_mul_ps(o1, vinv));
    _mm256_storeu_ps(op + 16, _mm256_mul_ps(o2, vinv));
    _mm256_storeu_ps(op + 24, _mm256_mul_ps(o3, vinv));
    _mm256_storeu_ps(op + 32, _mm256_mul_ps(o4, vinv));
    _mm256_storeu_ps(op + 40, _mm256_mul_ps(o5, vinv));
    _mm256_storeu_ps(op + 48, _mm256_mul_ps(o6, vinv));
    _mm256_storeu_ps(op + 56, _mm256_mul_ps(o7, vinv));
    return;
  }

  for (; c + 4 <= kvb; c += 4) {
    const float* k0 = kp + (c + 0) * kst;
    const float* k1 = kp + (c + 1) * kst;
    const float* k2 = kp + (c + 2) * kst;
    const float* k3 = kp + (c + 3) * kst;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    int64_t d = 0;
    for (; d + 8 <= D; d += 8) {
      const __m256 qv = _mm256_loadu_ps(qp + d);
      a0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k0 + d), a0);
      a1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k1 + d), a1);
      a2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k2 + d), a2);
      a3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k3 + d), a3);
    }
    __m128 s = flash_hsum4_avx2(a0, a1, a2, a3);
    if (d < D) {
      float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
      for (; d < D; ++d) {
        const float qv = qp[d];
        t0 += qv * k0[d]; t1 += qv * k1[d]; t2 += qv * k2[d]; t3 += qv * k3[d];
      }
      s = _mm_add_ps(s, _mm_set_ps(t3, t2, t1, t0));
    }
    s = _mm_mul_ps(s, vscale);
    if (mp != nullptr) s = _mm_add_ps(s, _mm_loadu_ps(mp + c));
    vmax = TP_SDPA_MAX_NAN_PS(vmax, s);
    _mm_storeu_ps(qk + c, s);
  }
  const __m128 m2 = TP_SDPA_MAX_NAN_PS(vmax, _mm_movehl_ps(vmax, vmax));
  const __m128 m1 = TP_SDPA_MAX_NAN_PS(m2, _mm_shuffle_ps(m2, m2, 1));
  float mx = _mm_cvtss_f32(m1);
  for (; c < kvb; ++c) {
    const float* kc = kp + c * kst;
    __m256 a0 = _mm256_setzero_ps();
    int64_t d = 0;
    for (; d + 8 <= D; d += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp + d), _mm256_loadu_ps(kc + d), a0);
    const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    float sv = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
    for (; d < D; ++d) sv += qp[d] * kc[d];
    sv *= scale;
    if (mp != nullptr) sv += mp[c];
    qk[c] = sv;
    if (sv > mx || std::isnan(sv)) mx = sv;
  }
  if (mx == neg_inf) {
    for (int64_t d = 0; d < D; ++d) op[d] = 0.0f;
    if (lp != nullptr) lp[0] = 0.0f;
    return;
  }
  const __m256 vmx = _mm256_set1_ps(mx);
  __m256 vsum = _mm256_setzero_ps();
  c = 0;
  for (; c + 8 <= kvb; c += 8) {
    const __m256 e = flash_fast_exp_nonpos_f32_avx2(_mm256_sub_ps(_mm256_loadu_ps(qk + c), vmx));
    _mm256_storeu_ps(qk + c, e);
    vsum = _mm256_add_ps(vsum, e);
  }
  const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
  const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
  float sum = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
  for (; c < kvb; ++c) {
    const float e = std::exp(qk[c] - mx);
    qk[c] = e;
    sum += e;
  }
  const float inv_sum = (sum == 0.0f) ? 0.0f : (1.0f / sum);
  if (lp != nullptr) lp[0] = mx + std::log(sum == 0.0f ? 1.0f : sum);
  const __m256 vinv = _mm256_set1_ps(inv_sum);

  int64_t d = 0;
  for (; d + 32 <= D; d += 32) {
    __m256 o0 = _mm256_setzero_ps(), o1 = o0, o2 = o0, o3 = o0;
    for (int64_t cc = 0; cc < kvb; ++cc) {
      const __m256 w = _mm256_set1_ps(qk[cc]);
      const float* vc = vp + cc * vst + d;
      o0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vc + 0),  o0);
      o1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vc + 8),  o1);
      o2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vc + 16), o2);
      o3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vc + 24), o3);
    }
    _mm256_storeu_ps(op + d + 0,  _mm256_mul_ps(o0, vinv));
    _mm256_storeu_ps(op + d + 8,  _mm256_mul_ps(o1, vinv));
    _mm256_storeu_ps(op + d + 16, _mm256_mul_ps(o2, vinv));
    _mm256_storeu_ps(op + d + 24, _mm256_mul_ps(o3, vinv));
  }
  for (; d + 8 <= D; d += 8) {
    __m256 o0 = _mm256_setzero_ps();
    for (int64_t cc = 0; cc < kvb; ++cc) {
      o0 = _mm256_fmadd_ps(_mm256_set1_ps(qk[cc]), _mm256_loadu_ps(vp + cc * vst + d), o0);
    }
    _mm256_storeu_ps(op + d, _mm256_mul_ps(o0, vinv));
  }
  for (; d < D; ++d) {
    float acc = 0.0f;
    for (int64_t cc = 0; cc < kvb; ++cc) acc += qk[cc] * vp[cc * vst + d];
    op[d] = acc * inv_sum;
  }
}
#undef TP_SDPA_MAX_NAN_PS
#elif defined(__aarch64__)
static inline float32x4_t flash_fast_exp_nonpos_f32_neon(float32x4_t x) {
  const float32x4_t c1 = vdupq_n_f32(0.999999701f);
  const float32x4_t c2 = vdupq_n_f32(0.499991506f);
  const float32x4_t c3 = vdupq_n_f32(0.166676521f);
  const float32x4_t c4 = vdupq_n_f32(0.0418978221f);
  const float32x4_t c5 = vdupq_n_f32(0.00828929059f);
  const float32x4_t log2e = vreinterpretq_f32_u32(vdupq_n_u32(0x3fb8aa3bu));
  const float32x4_t ln2 = vreinterpretq_f32_u32(vdupq_n_u32(0x3f317218u));
  const float32x4_t ln_min = vreinterpretq_f32_u32(vdupq_n_u32(0xc2aeac50u));
  const float32x4_t half = vdupq_n_f32(0.5f);
  const float32x4_t one = vdupq_n_f32(1.0f);
  const float32x4_t two = vdupq_n_f32(2.0f);
  const float32x4_t zero = vdupq_n_f32(0.0f);
  const int32x4_t bias = vdupq_n_s32(127);

  const uint32x4_t underflow = vcltq_f32(x, ln_min);
  const float32x4_t xc = vmaxq_f32(x, ln_min);
  const float32x4_t fx = vrndmq_f32(vfmaq_f32(half, xc, log2e));
  const float32x4_t r = vfmsq_f32(xc, fx, ln2);
  float32x4_t poly = vfmaq_f32(c4, r, c5);
  poly = vfmaq_f32(c3, r, poly);
  poly = vfmaq_f32(c2, r, poly);
  poly = vfmaq_f32(c1, r, poly);
  poly = vfmaq_f32(one, r, poly);
  const int32x4_t exp_i = vshlq_n_s32(
      vaddq_s32(vcvtq_s32_f32(vsubq_f32(fx, one)), bias), 23);
  const float32x4_t scale = vbslq_f32(underflow, zero, vreinterpretq_f32_s32(exp_i));
  return vmulq_f32(vmulq_f32(poly, scale), two);
}

static void flash_softmax_tile_f32_neon(float* __restrict__ qk, int64_t qb, int64_t kvb,
                                        int64_t m, int64_t Skv,
                                        const float* __restrict__ mp, bool is_causal,
                                        float* __restrict__ lp) {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  for (int64_t row = 0; row < qb; ++row) {
    float* r = qk + row * kvb;
    const int64_t valid =
        is_causal ? std::min<int64_t>(std::max<int64_t>(m + row + 1, 0), kvb)
                  : kvb;
    if (valid <= 0) {
      std::memset(r, 0, static_cast<size_t>(kvb) * sizeof(float));
      if (lp != nullptr) lp[row] = 0.0f;
      continue;
    }
    float32x4_t vmax0 = vdupq_n_f32(neg_inf);
    float32x4_t vmax1 = vmax0, vmax2 = vmax0, vmax3 = vmax0;
    int64_t c = 0;
    if (mp != nullptr) {
      const float* mr = mp + (m + row) * Skv;
      for (; c + 16 <= valid; c += 16) {
        const float32x4_t v0 = vaddq_f32(vld1q_f32(r + c), vld1q_f32(mr + c));
        const float32x4_t v1 = vaddq_f32(vld1q_f32(r + c + 4), vld1q_f32(mr + c + 4));
        const float32x4_t v2 = vaddq_f32(vld1q_f32(r + c + 8), vld1q_f32(mr + c + 8));
        const float32x4_t v3 = vaddq_f32(vld1q_f32(r + c + 12), vld1q_f32(mr + c + 12));
        vst1q_f32(r + c, v0);
        vst1q_f32(r + c + 4, v1);
        vst1q_f32(r + c + 8, v2);
        vst1q_f32(r + c + 12, v3);
        vmax0 = vmaxq_f32(vmax0, v0);
        vmax1 = vmaxq_f32(vmax1, v1);
        vmax2 = vmaxq_f32(vmax2, v2);
        vmax3 = vmaxq_f32(vmax3, v3);
      }
      for (; c + 4 <= valid; c += 4) {
        const float32x4_t v = vaddq_f32(vld1q_f32(r + c), vld1q_f32(mr + c));
        vst1q_f32(r + c, v);
        vmax0 = vmaxq_f32(vmax0, v);
      }
    } else {
      for (; c + 16 <= valid; c += 16) {
        vmax0 = vmaxq_f32(vmax0, vld1q_f32(r + c));
        vmax1 = vmaxq_f32(vmax1, vld1q_f32(r + c + 4));
        vmax2 = vmaxq_f32(vmax2, vld1q_f32(r + c + 8));
        vmax3 = vmaxq_f32(vmax3, vld1q_f32(r + c + 12));
      }
      for (; c + 4 <= valid; c += 4) {
        vmax0 = vmaxq_f32(vmax0, vld1q_f32(r + c));
      }
    }
    float mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3)));
    if (mp != nullptr) {
      const float* mr = mp + (m + row) * Skv;
      for (; c < valid; ++c) {
        const float v = r[c] + mr[c];
        r[c] = v;
        if (v > mx) mx = v;
      }
    } else {
      for (; c < valid; ++c) {
        if (r[c] > mx) mx = r[c];
      }
    }
    if (mx == neg_inf) {
      std::memset(r, 0, static_cast<size_t>(kvb) * sizeof(float));
      if (lp != nullptr) lp[row] = 0.0f;
      continue;
    }
    const float32x4_t vmx = vdupq_n_f32(mx);
    float32x4_t vsum0 = vdupq_n_f32(0.0f), vsum1 = vsum0, vsum2 = vsum0, vsum3 = vsum0;
    c = 0;
    for (; c + 16 <= valid; c += 16) {
      const float32x4_t e0 = flash_fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(r + c), vmx));
      const float32x4_t e1 = flash_fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(r + c + 4), vmx));
      const float32x4_t e2 = flash_fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(r + c + 8), vmx));
      const float32x4_t e3 = flash_fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(r + c + 12), vmx));
      vst1q_f32(r + c, e0);
      vst1q_f32(r + c + 4, e1);
      vst1q_f32(r + c + 8, e2);
      vst1q_f32(r + c + 12, e3);
      vsum0 = vaddq_f32(vsum0, e0);
      vsum1 = vaddq_f32(vsum1, e1);
      vsum2 = vaddq_f32(vsum2, e2);
      vsum3 = vaddq_f32(vsum3, e3);
    }
    float32x4_t vsum = vaddq_f32(vaddq_f32(vsum0, vsum1), vaddq_f32(vsum2, vsum3));
    for (; c + 4 <= valid; c += 4) {
      const float32x4_t e = flash_fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(r + c), vmx));
      vst1q_f32(r + c, e);
      vsum = vaddq_f32(vsum, e);
    }
    float sum = vaddvq_f32(vsum);
    for (; c < valid; ++c) {
      const float e = std::exp(r[c] - mx);
      r[c] = e;
      sum += e;
    }
    const float inv = (sum == 0.0f) ? 0.0f : (1.0f / sum);
    const float32x4_t vinv = vdupq_n_f32(inv);
    c = 0;
    for (; c + 16 <= valid; c += 16) {
      vst1q_f32(r + c, vmulq_f32(vld1q_f32(r + c), vinv));
      vst1q_f32(r + c + 4, vmulq_f32(vld1q_f32(r + c + 4), vinv));
      vst1q_f32(r + c + 8, vmulq_f32(vld1q_f32(r + c + 8), vinv));
      vst1q_f32(r + c + 12, vmulq_f32(vld1q_f32(r + c + 12), vinv));
    }
    for (; c + 4 <= valid; c += 4) {
      vst1q_f32(r + c, vmulq_f32(vld1q_f32(r + c), vinv));
    }
    for (; c < valid; ++c) r[c] *= inv;
    if (valid < kvb) {
      std::memset(r + valid, 0, static_cast<size_t>(kvb - valid) * sizeof(float));
    }
    if (lp != nullptr) {
      lp[row] = mx + std::log(sum == 0.0f ? 1.0f : sum);
    }
  }
}

// Fused single-query (Tq == 1) decode kernel on ARM64 NEON:
// - Keeps Q register-resident for D == 64 (16 NEON regs) and interleaves 4 key
//   accumulators so FMA latency is completely hidden, while tracking row max on
//   the fly via parallel vpaddq_f32 reduction (eliminates the extra max pass).
// - Computes inline fast exp + sum without a third normalization pass over qk;
//   instead scales the final D output floats by 1/sum once at the end.
// - Accumulates P @ V in NEON registers (16 regs for D == 64, 32-float tiles
//   for general D) using indexed-lane vfmaq_laneq_f32, eliminating repeated
//   loads/stores of the output vector.
static void flash_decode_single_q_f32_neon(
    const float* __restrict__ qp, const float* __restrict__ kp, int64_t kst,
    const float* __restrict__ vp, int64_t vst, const float* __restrict__ mp,
    float* __restrict__ qk, float* __restrict__ op, float* __restrict__ lp,
    int64_t kvb, int64_t D, float scale) {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const float32x4_t vscale = vdupq_n_f32(scale);
  float32x4_t vmax = vdupq_n_f32(neg_inf);
  int64_t c = 0;

  if (D == 64) {
    const float32x4_t q0  = vld1q_f32(qp + 0);
    const float32x4_t q1  = vld1q_f32(qp + 4);
    const float32x4_t q2  = vld1q_f32(qp + 8);
    const float32x4_t q3  = vld1q_f32(qp + 12);
    const float32x4_t q4  = vld1q_f32(qp + 16);
    const float32x4_t q5  = vld1q_f32(qp + 20);
    const float32x4_t q6  = vld1q_f32(qp + 24);
    const float32x4_t q7  = vld1q_f32(qp + 28);
    const float32x4_t q8  = vld1q_f32(qp + 32);
    const float32x4_t q9  = vld1q_f32(qp + 36);
    const float32x4_t q10 = vld1q_f32(qp + 40);
    const float32x4_t q11 = vld1q_f32(qp + 44);
    const float32x4_t q12 = vld1q_f32(qp + 48);
    const float32x4_t q13 = vld1q_f32(qp + 52);
    const float32x4_t q14 = vld1q_f32(qp + 56);
    const float32x4_t q15 = vld1q_f32(qp + 60);

#define TP_SDPA_Q64_PAIR(qa, qb, off)                                      \
    do {                                                                   \
      const float32x4_t k0a = vld1q_f32(k0 + (off));                       \
      const float32x4_t k0b = vld1q_f32(k0 + (off) + 4);                   \
      a0 = vfmaq_f32(a0, qa, k0a);                                         \
      b0 = vfmaq_f32(b0, qb, k0b);                                         \
      const float32x4_t k1a = vld1q_f32(k1 + (off));                       \
      const float32x4_t k1b = vld1q_f32(k1 + (off) + 4);                   \
      a1 = vfmaq_f32(a1, qa, k1a);                                         \
      b1 = vfmaq_f32(b1, qb, k1b);                                         \
      const float32x4_t k2a = vld1q_f32(k2 + (off));                       \
      const float32x4_t k2b = vld1q_f32(k2 + (off) + 4);                   \
      a2 = vfmaq_f32(a2, qa, k2a);                                         \
      b2 = vfmaq_f32(b2, qb, k2b);                                         \
      const float32x4_t k3a = vld1q_f32(k3 + (off));                       \
      const float32x4_t k3b = vld1q_f32(k3 + (off) + 4);                   \
      a3 = vfmaq_f32(a3, qa, k3a);                                         \
      b3 = vfmaq_f32(b3, qb, k3b);                                         \
    } while (0)

    for (; c + 4 <= kvb; c += 4) {
      const float* k0 = kp + (c + 0) * kst;
      const float* k1 = kp + (c + 1) * kst;
      const float* k2 = kp + (c + 2) * kst;
      const float* k3 = kp + (c + 3) * kst;
      float32x4_t a0 = vmulq_f32(q0, vld1q_f32(k0 + 0));
      float32x4_t b0 = vmulq_f32(q1, vld1q_f32(k0 + 4));
      float32x4_t a1 = vmulq_f32(q0, vld1q_f32(k1 + 0));
      float32x4_t b1 = vmulq_f32(q1, vld1q_f32(k1 + 4));
      float32x4_t a2 = vmulq_f32(q0, vld1q_f32(k2 + 0));
      float32x4_t b2 = vmulq_f32(q1, vld1q_f32(k2 + 4));
      float32x4_t a3 = vmulq_f32(q0, vld1q_f32(k3 + 0));
      float32x4_t b3 = vmulq_f32(q1, vld1q_f32(k3 + 4));
      TP_SDPA_Q64_PAIR(q2,  q3,  8);
      TP_SDPA_Q64_PAIR(q4,  q5,  16);
      TP_SDPA_Q64_PAIR(q6,  q7,  24);
      TP_SDPA_Q64_PAIR(q8,  q9,  32);
      TP_SDPA_Q64_PAIR(q10, q11, 40);
      TP_SDPA_Q64_PAIR(q12, q13, 48);
      TP_SDPA_Q64_PAIR(q14, q15, 56);
      a0 = vaddq_f32(a0, b0);
      a1 = vaddq_f32(a1, b1);
      a2 = vaddq_f32(a2, b2);
      a3 = vaddq_f32(a3, b3);
      float32x4_t s = vmulq_f32(
          vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)), vscale);
      if (mp != nullptr) s = vaddq_f32(s, vld1q_f32(mp + c));
      vmax = vmaxq_f32(vmax, s);
      vst1q_f32(qk + c, s);
    }
#undef TP_SDPA_Q64_PAIR

    float mx = vmaxvq_f32(vmax);
    for (; c < kvb; ++c) {
      const float* kc = kp + c * kst;
      float32x4_t a0 = vmulq_f32(q0, vld1q_f32(kc + 0));
      float32x4_t a1 = vmulq_f32(q1, vld1q_f32(kc + 4));
      float32x4_t a2 = vmulq_f32(q2, vld1q_f32(kc + 8));
      float32x4_t a3 = vmulq_f32(q3, vld1q_f32(kc + 12));
      a0 = vfmaq_f32(a0, q4,  vld1q_f32(kc + 16));
      a1 = vfmaq_f32(a1, q5,  vld1q_f32(kc + 20));
      a2 = vfmaq_f32(a2, q6,  vld1q_f32(kc + 24));
      a3 = vfmaq_f32(a3, q7,  vld1q_f32(kc + 28));
      a0 = vfmaq_f32(a0, q8,  vld1q_f32(kc + 32));
      a1 = vfmaq_f32(a1, q9,  vld1q_f32(kc + 36));
      a2 = vfmaq_f32(a2, q10, vld1q_f32(kc + 40));
      a3 = vfmaq_f32(a3, q11, vld1q_f32(kc + 44));
      a0 = vfmaq_f32(a0, q12, vld1q_f32(kc + 48));
      a1 = vfmaq_f32(a1, q13, vld1q_f32(kc + 52));
      a2 = vfmaq_f32(a2, q14, vld1q_f32(kc + 56));
      a3 = vfmaq_f32(a3, q15, vld1q_f32(kc + 60));
      float sv = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) * scale;
      if (mp != nullptr) sv += mp[c];
      qk[c] = sv;
      if (sv > mx || std::isnan(sv)) mx = sv;
    }

    if (mx == neg_inf) {
      std::memset(op, 0, 64 * sizeof(float));
      if (lp != nullptr) lp[0] = 0.0f;
      return;
    }

    const float32x4_t vmx = vdupq_n_f32(mx);
    float32x4_t vsum0 = vdupq_n_f32(0.0f), vsum1 = vsum0, vsum2 = vsum0, vsum3 = vsum0;
    c = 0;
    for (; c + 16 <= kvb; c += 16) {
      const float32x4_t e0 = flash_fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(qk + c), vmx));
      const float32x4_t e1 = flash_fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(qk + c + 4), vmx));
      const float32x4_t e2 = flash_fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(qk + c + 8), vmx));
      const float32x4_t e3 = flash_fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(qk + c + 12), vmx));
      vst1q_f32(qk + c, e0);
      vst1q_f32(qk + c + 4, e1);
      vst1q_f32(qk + c + 8, e2);
      vst1q_f32(qk + c + 12, e3);
      vsum0 = vaddq_f32(vsum0, e0);
      vsum1 = vaddq_f32(vsum1, e1);
      vsum2 = vaddq_f32(vsum2, e2);
      vsum3 = vaddq_f32(vsum3, e3);
    }
    float32x4_t vsum = vaddq_f32(vaddq_f32(vsum0, vsum1), vaddq_f32(vsum2, vsum3));
    for (; c + 4 <= kvb; c += 4) {
      const float32x4_t e = flash_fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(qk + c), vmx));
      vst1q_f32(qk + c, e);
      vsum = vaddq_f32(vsum, e);
    }
    float sum = vaddvq_f32(vsum);
    for (; c < kvb; ++c) {
      const float e = std::exp(qk[c] - mx);
      qk[c] = e;
      sum += e;
    }
    const float inv_sum = (sum == 0.0f) ? 0.0f : (1.0f / sum);
    if (lp != nullptr) {
      lp[0] = mx + std::log(sum == 0.0f ? 1.0f : sum);
    }

    float32x4_t o0  = vdupq_n_f32(0.0f), o1  = o0, o2  = o0, o3  = o0;
    float32x4_t o4  = o0, o5  = o0, o6  = o0, o7  = o0;
    float32x4_t o8  = o0, o9  = o0, o10 = o0, o11 = o0;
    float32x4_t o12 = o0, o13 = o0, o14 = o0, o15 = o0;

#define TP_SDPA_V64_ROW_LANE(vptr, wvec, lane)                      \
    do {                                                            \
      const float* _vp = (vptr);                                    \
      o0  = vfmaq_laneq_f32(o0,  vld1q_f32(_vp + 0),  (wvec), lane);\
      o1  = vfmaq_laneq_f32(o1,  vld1q_f32(_vp + 4),  (wvec), lane);\
      o2  = vfmaq_laneq_f32(o2,  vld1q_f32(_vp + 8),  (wvec), lane);\
      o3  = vfmaq_laneq_f32(o3,  vld1q_f32(_vp + 12), (wvec), lane);\
      o4  = vfmaq_laneq_f32(o4,  vld1q_f32(_vp + 16), (wvec), lane);\
      o5  = vfmaq_laneq_f32(o5,  vld1q_f32(_vp + 20), (wvec), lane);\
      o6  = vfmaq_laneq_f32(o6,  vld1q_f32(_vp + 24), (wvec), lane);\
      o7  = vfmaq_laneq_f32(o7,  vld1q_f32(_vp + 28), (wvec), lane);\
      o8  = vfmaq_laneq_f32(o8,  vld1q_f32(_vp + 32), (wvec), lane);\
      o9  = vfmaq_laneq_f32(o9,  vld1q_f32(_vp + 36), (wvec), lane);\
      o10 = vfmaq_laneq_f32(o10, vld1q_f32(_vp + 40), (wvec), lane);\
      o11 = vfmaq_laneq_f32(o11, vld1q_f32(_vp + 44), (wvec), lane);\
      o12 = vfmaq_laneq_f32(o12, vld1q_f32(_vp + 48), (wvec), lane);\
      o13 = vfmaq_laneq_f32(o13, vld1q_f32(_vp + 52), (wvec), lane);\
      o14 = vfmaq_laneq_f32(o14, vld1q_f32(_vp + 56), (wvec), lane);\
      o15 = vfmaq_laneq_f32(o15, vld1q_f32(_vp + 60), (wvec), lane);\
    } while (0)

    c = 0;
    if (kvb >= 4) {
      const float32x4_t w = vld1q_f32(qk);
      o0  = vmulq_laneq_f32(vld1q_f32(vp + 0),  w, 0);
      o1  = vmulq_laneq_f32(vld1q_f32(vp + 4),  w, 0);
      o2  = vmulq_laneq_f32(vld1q_f32(vp + 8),  w, 0);
      o3  = vmulq_laneq_f32(vld1q_f32(vp + 12), w, 0);
      o4  = vmulq_laneq_f32(vld1q_f32(vp + 16), w, 0);
      o5  = vmulq_laneq_f32(vld1q_f32(vp + 20), w, 0);
      o6  = vmulq_laneq_f32(vld1q_f32(vp + 24), w, 0);
      o7  = vmulq_laneq_f32(vld1q_f32(vp + 28), w, 0);
      o8  = vmulq_laneq_f32(vld1q_f32(vp + 32), w, 0);
      o9  = vmulq_laneq_f32(vld1q_f32(vp + 36), w, 0);
      o10 = vmulq_laneq_f32(vld1q_f32(vp + 40), w, 0);
      o11 = vmulq_laneq_f32(vld1q_f32(vp + 44), w, 0);
      o12 = vmulq_laneq_f32(vld1q_f32(vp + 48), w, 0);
      o13 = vmulq_laneq_f32(vld1q_f32(vp + 52), w, 0);
      o14 = vmulq_laneq_f32(vld1q_f32(vp + 56), w, 0);
      o15 = vmulq_laneq_f32(vld1q_f32(vp + 60), w, 0);
      TP_SDPA_V64_ROW_LANE(vp + 1 * vst, w, 1);
      TP_SDPA_V64_ROW_LANE(vp + 2 * vst, w, 2);
      TP_SDPA_V64_ROW_LANE(vp + 3 * vst, w, 3);
      c = 4;
    }
    for (; c + 4 <= kvb; c += 4) {
      const float32x4_t w = vld1q_f32(qk + c);
      TP_SDPA_V64_ROW_LANE(vp + (c + 0) * vst, w, 0);
      TP_SDPA_V64_ROW_LANE(vp + (c + 1) * vst, w, 1);
      TP_SDPA_V64_ROW_LANE(vp + (c + 2) * vst, w, 2);
      TP_SDPA_V64_ROW_LANE(vp + (c + 3) * vst, w, 3);
    }
#undef TP_SDPA_V64_ROW_LANE

    for (; c < kvb; ++c) {
      const float32x4_t w = vdupq_n_f32(qk[c]);
      const float* vc = vp + c * vst;
      o0  = vfmaq_f32(o0,  vld1q_f32(vc + 0),  w);
      o1  = vfmaq_f32(o1,  vld1q_f32(vc + 4),  w);
      o2  = vfmaq_f32(o2,  vld1q_f32(vc + 8),  w);
      o3  = vfmaq_f32(o3,  vld1q_f32(vc + 12), w);
      o4  = vfmaq_f32(o4,  vld1q_f32(vc + 16), w);
      o5  = vfmaq_f32(o5,  vld1q_f32(vc + 20), w);
      o6  = vfmaq_f32(o6,  vld1q_f32(vc + 24), w);
      o7  = vfmaq_f32(o7,  vld1q_f32(vc + 28), w);
      o8  = vfmaq_f32(o8,  vld1q_f32(vc + 32), w);
      o9  = vfmaq_f32(o9,  vld1q_f32(vc + 36), w);
      o10 = vfmaq_f32(o10, vld1q_f32(vc + 40), w);
      o11 = vfmaq_f32(o11, vld1q_f32(vc + 44), w);
      o12 = vfmaq_f32(o12, vld1q_f32(vc + 48), w);
      o13 = vfmaq_f32(o13, vld1q_f32(vc + 52), w);
      o14 = vfmaq_f32(o14, vld1q_f32(vc + 56), w);
      o15 = vfmaq_f32(o15, vld1q_f32(vc + 60), w);
    }

    const float32x4_t vinv = vdupq_n_f32(inv_sum);
    vst1q_f32(op + 0,  vmulq_f32(o0,  vinv));
    vst1q_f32(op + 4,  vmulq_f32(o1,  vinv));
    vst1q_f32(op + 8,  vmulq_f32(o2,  vinv));
    vst1q_f32(op + 12, vmulq_f32(o3,  vinv));
    vst1q_f32(op + 16, vmulq_f32(o4,  vinv));
    vst1q_f32(op + 20, vmulq_f32(o5,  vinv));
    vst1q_f32(op + 24, vmulq_f32(o6,  vinv));
    vst1q_f32(op + 28, vmulq_f32(o7,  vinv));
    vst1q_f32(op + 32, vmulq_f32(o8,  vinv));
    vst1q_f32(op + 36, vmulq_f32(o9,  vinv));
    vst1q_f32(op + 40, vmulq_f32(o10, vinv));
    vst1q_f32(op + 44, vmulq_f32(o11, vinv));
    vst1q_f32(op + 48, vmulq_f32(o12, vinv));
    vst1q_f32(op + 52, vmulq_f32(o13, vinv));
    vst1q_f32(op + 56, vmulq_f32(o14, vinv));
    vst1q_f32(op + 60, vmulq_f32(o15, vinv));
    return;
  }

  // General D path: 4-key interleaved Q@K^T + running max.
  for (; c + 4 <= kvb; c += 4) {
    const float* k0 = kp + (c + 0) * kst;
    const float* k1 = kp + (c + 1) * kst;
    const float* k2 = kp + (c + 2) * kst;
    const float* k3 = kp + (c + 3) * kst;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    int64_t d = 0;
    for (; d + 4 <= D; d += 4) {
      const float32x4_t qv = vld1q_f32(qp + d);
      a0 = vfmaq_f32(a0, qv, vld1q_f32(k0 + d));
      a1 = vfmaq_f32(a1, qv, vld1q_f32(k1 + d));
      a2 = vfmaq_f32(a2, qv, vld1q_f32(k2 + d));
      a3 = vfmaq_f32(a3, qv, vld1q_f32(k3 + d));
    }
    float32x4_t s = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
    if (d < D) {
      float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
      for (; d < D; ++d) {
        const float qv = qp[d];
        t0 += qv * k0[d]; t1 += qv * k1[d]; t2 += qv * k2[d]; t3 += qv * k3[d];
      }
      const float tail[4] = {t0, t1, t2, t3};
      s = vaddq_f32(s, vld1q_f32(tail));
    }
    s = vmulq_f32(s, vscale);
    if (mp != nullptr) s = vaddq_f32(s, vld1q_f32(mp + c));
    vmax = vmaxq_f32(vmax, s);
    vst1q_f32(qk + c, s);
  }
  float mx = vmaxvq_f32(vmax);
  for (; c < kvb; ++c) {
    const float* kc = kp + c * kst;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0;
    int64_t d = 0;
    for (; d + 8 <= D; d += 8) {
      a0 = vfmaq_f32(a0, vld1q_f32(qp + d),     vld1q_f32(kc + d));
      a1 = vfmaq_f32(a1, vld1q_f32(qp + d + 4), vld1q_f32(kc + d + 4));
    }
    for (; d + 4 <= D; d += 4) {
      a0 = vfmaq_f32(a0, vld1q_f32(qp + d), vld1q_f32(kc + d));
    }
    float sv = vaddvq_f32(vaddq_f32(a0, a1));
    for (; d < D; ++d) sv += qp[d] * kc[d];
    sv *= scale;
    if (mp != nullptr) sv += mp[c];
    qk[c] = sv;
    if (sv > mx || std::isnan(sv)) mx = sv;
  }

  if (mx == neg_inf) {
    std::memset(op, 0, static_cast<size_t>(D) * sizeof(float));
    if (lp != nullptr) lp[0] = 0.0f;
    return;
  }

  const float32x4_t vmx = vdupq_n_f32(mx);
  float32x4_t vsum0 = vdupq_n_f32(0.0f), vsum1 = vsum0, vsum2 = vsum0, vsum3 = vsum0;
  c = 0;
  for (; c + 16 <= kvb; c += 16) {
    const float32x4_t e0 = flash_fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(qk + c), vmx));
    const float32x4_t e1 = flash_fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(qk + c + 4), vmx));
    const float32x4_t e2 = flash_fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(qk + c + 8), vmx));
    const float32x4_t e3 = flash_fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(qk + c + 12), vmx));
    vst1q_f32(qk + c, e0);
    vst1q_f32(qk + c + 4, e1);
    vst1q_f32(qk + c + 8, e2);
    vst1q_f32(qk + c + 12, e3);
    vsum0 = vaddq_f32(vsum0, e0);
    vsum1 = vaddq_f32(vsum1, e1);
    vsum2 = vaddq_f32(vsum2, e2);
    vsum3 = vaddq_f32(vsum3, e3);
  }
  float32x4_t vsum = vaddq_f32(vaddq_f32(vsum0, vsum1), vaddq_f32(vsum2, vsum3));
  for (; c + 4 <= kvb; c += 4) {
    const float32x4_t e = flash_fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(qk + c), vmx));
    vst1q_f32(qk + c, e);
    vsum = vaddq_f32(vsum, e);
  }
  float sum = vaddvq_f32(vsum);
  for (; c < kvb; ++c) {
    const float e = std::exp(qk[c] - mx);
    qk[c] = e;
    sum += e;
  }
  const float inv_sum = (sum == 0.0f) ? 0.0f : (1.0f / sum);
  if (lp != nullptr) {
    lp[0] = mx + std::log(sum == 0.0f ? 1.0f : sum);
  }
  const float32x4_t vinv = vdupq_n_f32(inv_sum);

  // Register-tiled P @ V accumulation across D.
  int64_t d = 0;
  for (; d + 32 <= D; d += 32) {
    float32x4_t o0 = vdupq_n_f32(0.0f), o1 = o0, o2 = o0, o3 = o0;
    float32x4_t o4 = o0, o5 = o0, o6 = o0, o7 = o0;
    int64_t cc = 0;
    for (; cc + 4 <= kvb; cc += 4) {
      const float32x4_t w = vld1q_f32(qk + cc);
#define TP_SDPA_V32_LANE(vptr, lane)                                 \
      o0 = vfmaq_laneq_f32(o0, vld1q_f32((vptr) + 0),  w, lane);     \
      o1 = vfmaq_laneq_f32(o1, vld1q_f32((vptr) + 4),  w, lane);     \
      o2 = vfmaq_laneq_f32(o2, vld1q_f32((vptr) + 8),  w, lane);     \
      o3 = vfmaq_laneq_f32(o3, vld1q_f32((vptr) + 12), w, lane);     \
      o4 = vfmaq_laneq_f32(o4, vld1q_f32((vptr) + 16), w, lane);     \
      o5 = vfmaq_laneq_f32(o5, vld1q_f32((vptr) + 20), w, lane);     \
      o6 = vfmaq_laneq_f32(o6, vld1q_f32((vptr) + 24), w, lane);     \
      o7 = vfmaq_laneq_f32(o7, vld1q_f32((vptr) + 28), w, lane);
      TP_SDPA_V32_LANE(vp + (cc + 0) * vst + d, 0);
      TP_SDPA_V32_LANE(vp + (cc + 1) * vst + d, 1);
      TP_SDPA_V32_LANE(vp + (cc + 2) * vst + d, 2);
      TP_SDPA_V32_LANE(vp + (cc + 3) * vst + d, 3);
#undef TP_SDPA_V32_LANE
    }
    for (; cc < kvb; ++cc) {
      const float32x4_t w = vdupq_n_f32(qk[cc]);
      const float* vc = vp + cc * vst + d;
      o0 = vfmaq_f32(o0, vld1q_f32(vc + 0),  w);
      o1 = vfmaq_f32(o1, vld1q_f32(vc + 4),  w);
      o2 = vfmaq_f32(o2, vld1q_f32(vc + 8),  w);
      o3 = vfmaq_f32(o3, vld1q_f32(vc + 12), w);
      o4 = vfmaq_f32(o4, vld1q_f32(vc + 16), w);
      o5 = vfmaq_f32(o5, vld1q_f32(vc + 20), w);
      o6 = vfmaq_f32(o6, vld1q_f32(vc + 24), w);
      o7 = vfmaq_f32(o7, vld1q_f32(vc + 28), w);
    }
    vst1q_f32(op + d + 0,  vmulq_f32(o0, vinv));
    vst1q_f32(op + d + 4,  vmulq_f32(o1, vinv));
    vst1q_f32(op + d + 8,  vmulq_f32(o2, vinv));
    vst1q_f32(op + d + 12, vmulq_f32(o3, vinv));
    vst1q_f32(op + d + 16, vmulq_f32(o4, vinv));
    vst1q_f32(op + d + 20, vmulq_f32(o5, vinv));
    vst1q_f32(op + d + 24, vmulq_f32(o6, vinv));
    vst1q_f32(op + d + 28, vmulq_f32(o7, vinv));
  }
  for (; d + 4 <= D; d += 4) {
    float32x4_t o0 = vdupq_n_f32(0.0f);
    int64_t cc = 0;
    for (; cc + 4 <= kvb; cc += 4) {
      const float32x4_t w = vld1q_f32(qk + cc);
      o0 = vfmaq_laneq_f32(o0, vld1q_f32(vp + (cc + 0) * vst + d), w, 0);
      o0 = vfmaq_laneq_f32(o0, vld1q_f32(vp + (cc + 1) * vst + d), w, 1);
      o0 = vfmaq_laneq_f32(o0, vld1q_f32(vp + (cc + 2) * vst + d), w, 2);
      o0 = vfmaq_laneq_f32(o0, vld1q_f32(vp + (cc + 3) * vst + d), w, 3);
    }
    for (; cc < kvb; ++cc) {
      o0 = vfmaq_f32(o0, vld1q_f32(vp + cc * vst + d), vdupq_n_f32(qk[cc]));
    }
    vst1q_f32(op + d, vmulq_f32(o0, vinv));
  }
  for (; d < D; ++d) {
    float acc = 0.0f;
    for (int64_t cc = 0; cc < kvb; ++cc) acc += qk[cc] * vp[cc * vst + d];
    op[d] = acc * inv_sum;
  }
}
#endif

void vexp_f32(const float* x, float* y, int64_t n) {
  int64_t i = 0;
#if defined(TP_SDPA_SLEEF)
  const int level = vexp_isa_level();
  if (level == 2) {
    i = vexp_f32_avx512(x, y, n);
  } else if (level == 1) {
    i = vexp_f32_avx2(x, y, n);
  }
#elif defined(__aarch64__) && !defined(__ANDROID__) && \
    !(defined(CPU_CAPABILITY_SVE256) || defined(CPU_CAPABILITY_SVE128))
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(y + i, tensorplay::tpsleef::exp(vld1q_f32(x + i)));
  }
#endif
  for (; i < n; ++i) y[i] = std::exp(x[i]);
}

void vexp_f64(const double* x, double* y, int64_t n) {
  int64_t i = 0;
#if defined(TP_SDPA_SLEEF)
  const int level = vexp_isa_level();
  if (level == 2) {
    i = vexp_f64_avx512(x, y, n);
  } else if (level == 1) {
    i = vexp_f64_avx2(x, y, n);
  }
#elif defined(__aarch64__) && !defined(__ANDROID__) && \
    !(defined(CPU_CAPABILITY_SVE256) || defined(CPU_CAPABILITY_SVE128))
  for (; i + 2 <= n; i += 2) {
    vst1q_f64(y + i, tensorplay::tpsleef::exp(vld1q_f64(x + i)));
  }
#endif
  for (; i < n; ++i) y[i] = std::exp(x[i]);
}

} // namespace

// The public entry point names what the caller wants -- a mask to add, a
// proportion to drop, a scale to fold in, grouped query heads -- and the
// attention those describe is computed once, for any device, by the composite
// that expresses it.  Going through it rather than keeping a second copy of
// the same arithmetic here is what keeps the two from disagreeing about what
// the mask and the scale mean.
std::tuple<Tensor, Tensor> sdpa_flash_cpu_impl(
    const Tensor& query, const Tensor& key, const Tensor& value,
    double dropout_p, bool is_causal, const std::optional<Tensor>& attn_mask,
    std::optional<double> scale, std::optional<double> softcap,
    bool need_lse);

std::tuple<Tensor, Tensor> sdpa_flash_cpu_kernel(
    const Tensor& query, const Tensor& key, const Tensor& value,
    double dropout_p, bool is_causal, const std::optional<Tensor>& attn_mask,
    std::optional<double> scale, std::optional<double> softcap);

std::tuple<Tensor, Tensor, Tensor> sdpa_flash_backward_recompute_cpu(
    const Tensor& grad_out, const Tensor& query, const Tensor& key,
    const Tensor& value, bool is_causal, std::optional<double> scale,
    std::optional<double> softcap);

namespace {
inline bool can_use_cpu_flash_sdpa(const Tensor& query, const Tensor& key,
                                   const Tensor& value,
                                   const std::optional<Tensor>& attn_mask,
                                   double dropout_p, std::optional<double> scale,
                                   bool enable_gqa) {
  if (dropout_p != 0.0) return false;
  if (attn_mask.has_value() && attn_mask->defined() && attn_mask->numel() > 0) {
    return false;
  }
  if (scale.has_value() && *scale < 0.0) return false;
  if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4) return false;
  const DType dt = query.dtype();
  if (dt != DType::Float32 && dt != DType::Float64 &&
      dt != DType::Float16 && dt != DType::BFloat16) {
    return false;
  }
  if (key.dtype() != dt || value.dtype() != dt) return false;
  if (query.size(0) != key.size(0) || key.size(0) != value.size(0)) return false;
  if (key.size(1) != value.size(1) || key.size(2) != value.size(2)) return false;
  if (query.size(3) != key.size(3) || key.size(3) != value.size(3) ||
      query.size(3) <= 0) {
    return false;
  }
  const int64_t Hq = query.size(1), Hkv = key.size(1);
  if (Hq != Hkv && !(enable_gqa && Hkv > 0 && Hq % Hkv == 0)) return false;
  if (query.size(2) * key.size(2) > static_cast<int64_t>(INT32_MAX) ||
      key.size(2) * query.size(3) > static_cast<int64_t>(INT32_MAX) ||
      query.size(2) * query.size(3) > static_cast<int64_t>(INT32_MAX)) {
    return false;
  }
  return true;
}
} // namespace

Tensor sdpa_kernel_cpu(const Tensor& query, const Tensor& key,
                       const Tensor& value,
                       const std::optional<Tensor>& attn_mask, double dropout_p,
                       bool is_causal, std::optional<double> scale,
                       bool enable_gqa, std::optional<double> softcap) {
  if (can_use_cpu_flash_sdpa(query, key, value, attn_mask, dropout_p, scale,
                             enable_gqa)) {
#if defined(TP_SDPA_SLEEF) || defined(__aarch64__)
    // Zero-overhead fast-entry for contiguous Float32 single-query decode
    // (Tq == 1, no mask, no softcap, Skv <= 512): allocates output directly
    // without Tensor::empty dispatch or redundant shape/mask/view setup.
    if (query.dtype() == DType::Float32 && query.size(2) == 1 &&
        !softcap.has_value() &&
        query.is_contiguous() && key.is_contiguous() && value.is_contiguous() &&
        !query.unsafeGetTensorImpl()->storage().is_negated() &&
        !key.unsafeGetTensorImpl()->storage().is_negated() &&
        !value.unsafeGetTensorImpl()->storage().is_negated()) {
      const int64_t B = query.size(0), H = query.size(1);
      const int64_t Hkv = key.size(1), Skv = key.size(2), D = query.size(3);
      if (B > 0 && H > 0 && Skv > 0 && Skv <= 512) {
        const bool simd_ready =
#if defined(TP_SDPA_SLEEF)
            (flash_has_avx512f() || flash_has_avx2_fma());
#else
            true;
#endif
        if (simd_ready) {
          const int64_t repeat = H / Hkv;
          const int64_t kvb = is_causal ? 1 : Skv;
          const float scale_f = scale.has_value()
              ? static_cast<float>(*scale)
              : static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
          const size_t out_bytes =
              static_cast<size_t>(B * H * D) * sizeof(float);
          Storage storage(out_bytes, getAllocator(DeviceType::CPU),
                          Device(DeviceType::CPU));
          Tensor out(make_intrusive<TensorImpl>(
              std::move(storage), std::vector<int64_t>{B, H, 1, D},
              DType::Float32));
          const float* q_base = query.data_ptr<float>();
          const float* k_base = key.data_ptr<float>();
          const float* v_base = value.data_ptr<float>();
          float* o_base = out.data_ptr<float>();
          const int64_t kv_head_stride = Skv * D;
          const int64_t total_heads = B * H;
          const int64_t grain =
              std::max<int64_t>(1, 32768 / std::max<int64_t>(kvb * D, 1));
#if defined(TP_SDPA_SLEEF)
          const bool use_avx512 = flash_has_avx512f();
#endif
          parallel::parallel_for(0, total_heads, grain, [&](int64_t beg, int64_t end) {
            alignas(64) float qk[512];
            for (int64_t bh = beg; bh < end; ++bh) {
              const int64_t b = bh / H;
              const int64_t h = bh % H;
              const int64_t kv_idx = b * Hkv + (h / repeat);
              const float* qp = q_base + bh * D;
              const float* kp = k_base + kv_idx * kv_head_stride;
              const float* vp = v_base + kv_idx * kv_head_stride;
              float* op = o_base + bh * D;
#if defined(TP_SDPA_SLEEF)
              if (use_avx512) {
                flash_decode_single_q_f32_avx512(
                    qp, kp, D, vp, D, nullptr, qk, op, nullptr, kvb, D, scale_f);
              } else {
                flash_decode_single_q_f32_avx2(
                    qp, kp, D, vp, D, nullptr, qk, op, nullptr, kvb, D, scale_f);
              }
#else
              flash_decode_single_q_f32_neon(
                  qp, kp, D, vp, D, nullptr, qk, op, nullptr, kvb, D, scale_f);
#endif
            }
          });
          return out;
        }
      }
    }
#endif
    auto [output, lse] = sdpa_flash_cpu_impl(
        query, key, value, dropout_p, is_causal, attn_mask, scale, softcap,
        /*need_lse=*/false);
    (void)lse;
    return output;
  }
  auto [output, logsumexp] = composite::sdpa_math_composite(
      query, key, value, attn_mask, dropout_p, is_causal,
      /*dropout_mask=*/std::nullopt, scale, enable_gqa, softcap);
  (void)logsumexp;
  return output;
}

std::tuple<Tensor, Tensor, Tensor> sdpa_backward_kernel_cpu(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, const std::optional<Tensor>& attn_mask, double dropout_p,
    bool is_causal, std::optional<double> scale, bool enable_gqa,
    std::optional<double> softcap) {
  if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4 ||
      grad_output.dim() != 4) {
    TP_THROW(RuntimeError, "sdpa backward: q/k/v/grad_output must be 4D");
  }
  if (can_use_cpu_flash_sdpa(query, key, value, attn_mask, dropout_p, scale,
                             enable_gqa) &&
      !(GradMode::is_enabled() &&
        (grad_output.requires_grad() || query.requires_grad() ||
         key.requires_grad() || value.requires_grad())) &&
      grad_output.dtype() == query.dtype() &&
      grad_output.size(0) == query.size(0) &&
      grad_output.size(1) == query.size(1) &&
      grad_output.size(2) == query.size(2) &&
      grad_output.size(3) == query.size(3) &&
      key.size(2) <= 512) {
    return sdpa_flash_backward_recompute_cpu(
        grad_output, query, key, value, is_causal, scale, softcap);
  }
  return composite::sdpa_math_backward_composite(
      grad_output, query, key, value, attn_mask, dropout_p, is_causal, scale,
      enable_gqa, softcap);
}

// ---------------------------------------------------------------------------
// semantics): self [M_total, K] @ mat2 [G, K, N] -> [M_total, N]; offs [G]
// holds cumulative END offsets, group g spans [prev_end, offs[g]).
// No-grad path is one dispatcher op wrapping per-group cblas_sgemm calls --
// the composite narrow/mm/cat loop it replaces pays ~4us dispatch overhead
// per expert per token-batch.  GradMode falls back to the differentiable
// composite so CIA records inner nodes automatically.
// ---------------------------------------------------------------------------
Tensor grouped_mm_cpu(const Tensor& self, const Tensor& mat2,
                      const Tensor& offs) {
  if (self.dim() != 2 || mat2.dim() != 3) {
    TP_THROW(RuntimeError,
             "grouped_mm(): expected 2D self and 3D mat2, got ", self.dim(),
             "D and ", mat2.dim(), "D");
  }
  const int64_t M = self.size(0), K = self.size(1);
  const int64_t G = mat2.size(0);
  if (mat2.size(1) != K) {
    TP_THROW(RuntimeError, "grouped_mm(): self.size(1) must match mat2.size(1): ",
             K, " vs ", mat2.size(1));
  }
  if (offs.dim() != 1 || offs.numel() != G) {
    TP_THROW(RuntimeError, "grouped_mm(): offs must be 1D of length mat2.size(0)=",
             G, ", got ", offs.dim(), "D/", offs.numel(), " elements");
  }
  if (self.dtype() != mat2.dtype()) {
    TP_THROW(RuntimeError, "grouped_mm(): expected self and mat2 to have the same dtype, but got: ",
             elementTypeName(self.dtype()), " != ",
             elementTypeName(mat2.dtype()));
  }
  if (self.dtype() != DType::Float32 && self.dtype() != DType::Float64) {
    TP_THROW(NotImplementedError,
             "grouped_mm cpu: expected float32/float64");
  }

  // Validate offsets: non-decreasing int32/int64 within [0, M].
  auto read_off = [&](int64_t i) -> int64_t {
    if (offs.dtype() == DType::Int32) return offs.data_ptr<int32_t>()[i];
    if (offs.dtype() == DType::Int64) return offs.data_ptr<int64_t>()[i];
    TP_THROW(TypeError, "grouped_mm(): offs must be int32 or int64");
  };
  int64_t prev = 0;
  for (int64_t g = 0; g < G; ++g) {
    const int64_t end = read_off(g);
    if (end < prev || end > M) {
      TP_THROW(RuntimeError, "grouped_mm(): offs must be non-decreasing in [0, M_total=",
               M, "], got offs[", g, "]=", end);
    }
    prev = end;
  }

  const bool needs_grad =
      GradMode::is_enabled() && (self.requires_grad() || mat2.requires_grad());
  if (needs_grad) {
    // Differentiable composite: mm over row slices, cat back together.
    std::vector<Tensor> parts;
    parts.reserve(G);
    int64_t start = 0;
    for (int64_t g = 0; g < G; ++g) {
      const int64_t end = read_off(g);
      const int64_t len = end - start;
      if (len > 0) {
        Tensor wg = tpx::ops::narrow(mat2, 0, g, 1);
        wg = tpx::ops::reshape(wg, {K, mat2.size(2)});
        parts.push_back(tpx::ops::mm(tpx::ops::narrow(self, 0, start, len), wg));
      }
      start = end;
    }
    if (parts.empty()) {
      return Tensor::zeros({M, mat2.size(2)}, self.dtype(), self.device());
    }
    return tpx::ops::cat(parts, 0);
  }

#if !defined(USE_MKL) && !defined(USE_BLAS)
  TP_THROW(NotImplementedError, "grouped_mm cpu requires BLAS");
#else
  Tensor out = Tensor::empty({M, mat2.size(2)}, self.dtype(), self.device());
  if (M == 0 || mat2.size(2) == 0) return out;
  const int N = static_cast<int>(mat2.size(2));
  if (static_cast<int64_t>(N) * K > INT32_MAX ||
      static_cast<int64_t>(N) * M > INT32_MAX) {
    TP_THROW(RuntimeError, "grouped_mm cpu: shape too large for BLAS ints");
  }

  if (self.dtype() == DType::Float32) {
    float* od = out.data_ptr<float>();
    std::memset(od, 0, static_cast<size_t>(M) * N * sizeof(float));
    const float* ad = self.data_ptr<float>();
    const float* bd = mat2.data_ptr<float>();
    int64_t start = 0;
    for (int64_t g = 0; g < G; ++g) {
      const int64_t end = read_off(g);
      const int len = static_cast<int>(end - start);
      if (len > 0) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, len, N,
                    static_cast<int>(K), 1.0f, ad + start * K,
                    static_cast<int>(K), bd + g * K * N, N, 1.0f,
                    od + start * N, N);
      }
      start = end;
    }
  } else {
    double* od = out.data_ptr<double>();
    std::memset(od, 0, static_cast<size_t>(M) * N * sizeof(double));
    const double* ad = self.data_ptr<double>();
    const double* bd = mat2.data_ptr<double>();
    int64_t start = 0;
    for (int64_t g = 0; g < G; ++g) {
      const int64_t end = read_off(g);
      const int len = static_cast<int>(end - start);
      if (len > 0) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, len, N,
                    static_cast<int>(K), 1.0, ad + start * K,
                    static_cast<int>(K), bd + g * K * N, N, 1.0,
                    od + start * N, N);
      }
      start = end;
    }
  }
  return out;
#endif
}

// RoPE primitives follow the transformer attention path.  The layout matches
// [x0, x1, x2, x3, ...], while cos/sin are [positions, head_dim / 2].
namespace {

inline bool rope_float_dtype(DType dtype) {
  return dtype == DType::Float32 || dtype == DType::Float64 ||
         dtype == DType::Float16 || dtype == DType::BFloat16;
}

inline int64_t rope_tokens(const Tensor& input, const char* op) {
  if (input.dim() < 2) {
    TP_THROW(RuntimeError, op, ": input must have at least 2 dimensions");
  }
  if ((input.size(-1) & 1) != 0) {
    TP_THROW(RuntimeError, op, ": the last dimension must be even");
  }
  if (!rope_float_dtype(input.dtype())) {
    TP_THROW(NotImplementedError, op,
             ": only float32/float64/float16/bfloat16 are supported");
  }
  return input.size(-2);
}

struct RopeTable {
  int64_t rows;
  int64_t half_dim;
};

RopeTable check_rope_table(const Tensor& cos, const Tensor& sin,
                           int64_t half_dim, int64_t tokens,
                           int64_t position_offset, const Device& device,
                           const char* op) {
  if (position_offset < 0) {
    TP_THROW(RuntimeError, op, ": position_offset must be non-negative");
  }
  if (cos.device() != device || sin.device() != device ||
      cos.device() != sin.device()) {
    TP_THROW(DeviceMismatchError, op,
             ": input and cos/sin must be on the same device");
  }
  if (cos.dtype() != sin.dtype() || !rope_float_dtype(cos.dtype())) {
    TP_THROW(RuntimeError, op,
             ": cos and sin must have the same floating dtype");
  }

  int64_t rows = 0;
  if (cos.dim() == 1 && sin.dim() == 1) {
    if (cos.size(0) != half_dim || sin.size(0) != half_dim) {
      TP_THROW(RuntimeError, op,
               ": 1D cos/sin tables must have head_dim/2 entries");
    }
    rows = 1;
  } else if (cos.dim() == 2 && sin.dim() == 2) {
    if (cos.size(1) != half_dim || sin.size(1) != half_dim ||
        cos.size(0) != sin.size(0)) {
      TP_THROW(RuntimeError, op,
               ": cos/sin tables must be [positions, head_dim/2]");
    }
    rows = cos.size(0);
  } else {
    TP_THROW(RuntimeError, op,
             ": cos and sin must both be 1D or both be 2D");
  }

  if (rows != 1 &&
      (position_offset > rows || tokens > rows - position_offset)) {
    TP_THROW(RuntimeError, op,
             ": cos/sin table is shorter than the requested positions");
  }
  if (rows == 1 && position_offset != 0) {
    TP_THROW(RuntimeError, op,
             ": position_offset must be zero for a one-row table");
  }
  return {rows, half_dim};
}

template <typename T, typename C>
void rope_loop(const T* input, T* output, const C* cos, const C* sin,
               int64_t pairs, int64_t tokens, int64_t half_dim,
               int64_t table_rows, int64_t position_offset,
               bool negate_sin) {
  if (pairs == 0 || half_dim == 0) return;
  const int64_t total_rows = pairs / half_dim;
  const int64_t head_dim = 2 * half_dim;
  const int64_t row_grain = std::max<int64_t>(1, parallel::GRAIN_SIZE / head_dim);
  using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
  parallel::parallel_for(0, total_rows, row_grain,
                         [&](int64_t begin, int64_t end) {
    for (int64_t row = begin; row < end; ++row) {
      const int64_t token = row % tokens;
      const int64_t table_row = table_rows == 1 ? 0 : position_offset + token;
      const T* in_row = input + row * head_dim;
      T* out_row = output + row * head_dim;
      const C* cos_row = cos + table_row * half_dim;
      const C* sin_row = sin + table_row * half_dim;
      for (int64_t j = 0; j < half_dim; ++j) {
        const Acc x0 = static_cast<Acc>(in_row[2 * j]);
        const Acc x1 = static_cast<Acc>(in_row[2 * j + 1]);
        const Acc c = static_cast<Acc>(cos_row[j]);
        const Acc raw_sin = static_cast<Acc>(sin_row[j]);
        // The rotation is orthogonal, so its transpose is the same rotation
        // with the sine reversed.
        const Acc s = negate_sin ? -raw_sin : raw_sin;
        out_row[2 * j] = static_cast<T>(x0 * c - x1 * s);
        out_row[2 * j + 1] = static_cast<T>(x0 * s + x1 * c);
      }
    }
  });
}

template <typename T, typename C>
Tensor rope_single_typed(const Tensor& input, const Tensor& cos,
                         const Tensor& sin, const RopeTable& table,
                         int64_t tokens, int64_t position_offset,
                         bool negate_sin) {
  Tensor input_c = input.is_contiguous() ? input : input.contiguous();
  Tensor cos_c = cos.is_contiguous() ? cos : cos.contiguous();
  Tensor sin_c = sin.is_contiguous() ? sin : sin.contiguous();
  Tensor output = Tensor::empty(
      static_cast<std::vector<int64_t>>(input_c.shape()), input_c.dtype(),
      input_c.device());
  rope_loop<T, C>(input_c.data_ptr<T>(), output.data_ptr<T>(),
                  cos_c.data_ptr<C>(), sin_c.data_ptr<C>(),
                  input_c.numel() / 2, tokens, table.half_dim, table.rows,
                  position_offset, negate_sin);
  return output;
}

template <typename T, typename C>
std::tuple<Tensor, Tensor> rope_pair_typed(
    const Tensor& query, const Tensor& key, const Tensor& cos,
    const Tensor& sin, const RopeTable& table, int64_t query_tokens,
    int64_t key_tokens, int64_t position_offset) {
  Tensor query_c = query.is_contiguous() ? query : query.contiguous();
  Tensor key_c = key.is_contiguous() ? key : key.contiguous();
  Tensor cos_c = cos.is_contiguous() ? cos : cos.contiguous();
  Tensor sin_c = sin.is_contiguous() ? sin : sin.contiguous();
  Tensor query_out = Tensor::empty(
      static_cast<std::vector<int64_t>>(query_c.shape()), query_c.dtype(),
      query_c.device());
  Tensor key_out = Tensor::empty(
      static_cast<std::vector<int64_t>>(key_c.shape()), key_c.dtype(),
      key_c.device());

  const int64_t half_dim = table.half_dim;
  const int64_t head_dim = 2 * half_dim;
  const T* q_in = query_c.data_ptr<T>();
  T* q_out = query_out.data_ptr<T>();
  const T* k_in = key_c.data_ptr<T>();
  T* k_out = key_out.data_ptr<T>();
  const C* cos_ptr = cos_c.data_ptr<C>();
  const C* sin_ptr = sin_c.data_ptr<C>();

  const int64_t q_rows = head_dim > 0 ? (query_c.numel() / head_dim) : 0;
  const int64_t k_rows = head_dim > 0 ? (key_c.numel() / head_dim) : 0;
  const int64_t total_rows = q_rows + k_rows;
  const int64_t row_grain = std::max<int64_t>(1, parallel::GRAIN_SIZE / std::max<int64_t>(1, head_dim));
  using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
  parallel::parallel_for(
      0, total_rows, row_grain,
      [&](int64_t begin, int64_t end) {
        for (int64_t idx = begin; idx < end; ++idx) {
          const bool is_key = idx >= q_rows;
          const int64_t row = is_key ? (idx - q_rows) : idx;
          const int64_t tokens = is_key ? key_tokens : query_tokens;
          const T* in_row = (is_key ? k_in : q_in) + row * head_dim;
          T* out_row = (is_key ? k_out : q_out) + row * head_dim;
          const int64_t token = row % tokens;
          const int64_t table_row = table.rows == 1 ? 0 : position_offset + token;
          const C* cos_row = cos_ptr + table_row * half_dim;
          const C* sin_row = sin_ptr + table_row * half_dim;
          for (int64_t j = 0; j < half_dim; ++j) {
            const Acc x0 = static_cast<Acc>(in_row[2 * j]);
            const Acc x1 = static_cast<Acc>(in_row[2 * j + 1]);
            const Acc c = static_cast<Acc>(cos_row[j]);
            const Acc s = static_cast<Acc>(sin_row[j]);
            out_row[2 * j] = static_cast<T>(x0 * c - x1 * s);
            out_row[2 * j + 1] = static_cast<T>(x0 * s + x1 * c);
          }
        }
      });
  return std::make_tuple(query_out, key_out);
}

template <typename T, typename C>
void rope_neox_cpu_typed(const Tensor& input, Tensor& output, const Tensor& cos,
                         const Tensor& sin, bool negate_sin) {
  const int64_t B = input.size(0);
  const int64_t H = input.size(1);
  const int64_t tokens = input.size(2);
  const int64_t D = input.size(3);
  const int64_t half_dim = D / 2;
  const int64_t in_b_stride = input.stride(0);
  const int64_t in_h_stride = input.stride(1);
  const int64_t in_t_stride = input.stride(2);
  const int64_t out_b_stride = output.stride(0);
  const int64_t out_h_stride = output.stride(1);
  const int64_t out_t_stride = output.stride(2);
  const int64_t c_b_stride = cos.stride(0);
  const int64_t c_t_stride = cos.stride(1);
  const int64_t s_b_stride = sin.stride(0);
  const int64_t s_t_stride = sin.stride(1);

  const T* in_ptr = input.data_ptr<T>();
  T* out_ptr = output.data_ptr<T>();
  const C* cos_ptr = cos.data_ptr<C>();
  const C* sin_ptr = sin.data_ptr<C>();

  const int64_t total_rows = B * H * tokens;
  const int64_t row_grain = std::max<int64_t>(1, parallel::GRAIN_SIZE / std::max<int64_t>(1, D));
  using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;

  parallel::parallel_for(0, total_rows, row_grain, [&](int64_t begin, int64_t end) {
    for (int64_t row = begin; row < end; ++row) {
      const int64_t t = row % tokens;
      const int64_t bh = row / tokens;
      const int64_t h = bh % H;
      const int64_t b = bh / H;
      const T* x_hi_in = in_ptr + b * in_b_stride + h * in_h_stride + t * in_t_stride;
      const T* x_lo_in = x_hi_in + half_dim;
      T* y_hi_out = out_ptr + b * out_b_stride + h * out_h_stride + t * out_t_stride;
      T* y_lo_out = y_hi_out + half_dim;
      const C* c_row = cos_ptr + b * c_b_stride + t * c_t_stride;
      const C* s_row = sin_ptr + b * s_b_stride + t * s_t_stride;
      if (!negate_sin) {
        for (int64_t j = 0; j < half_dim; ++j) {
          const Acc x0 = static_cast<Acc>(x_hi_in[j]);
          const Acc x1 = static_cast<Acc>(x_lo_in[j]);
          const Acc c = static_cast<Acc>(c_row[j]);
          const Acc s = static_cast<Acc>(s_row[j]);
          y_hi_out[j] = static_cast<T>(x0 * c - x1 * s);
          y_lo_out[j] = static_cast<T>(x1 * c + x0 * s);
        }
      } else {
        for (int64_t j = 0; j < half_dim; ++j) {
          const Acc x0 = static_cast<Acc>(x_hi_in[j]);
          const Acc x1 = static_cast<Acc>(x_lo_in[j]);
          const Acc c = static_cast<Acc>(c_row[j]);
          const Acc s = -static_cast<Acc>(s_row[j]);
          y_hi_out[j] = static_cast<T>(x0 * c - x1 * s);
          y_lo_out[j] = static_cast<T>(x1 * c + x0 * s);
        }
      }
    }
  });
}

Tensor rope_neox_cpu_impl(const Tensor& input, const Tensor& cos,
                          const Tensor& sin, bool negate_sin) {
  if (input.dim() != 4) {
    TP_THROW(RuntimeError,
             "fused_rope_neox: input must be 4D [batch, heads, tokens, width]");
  }
  if (!rope_float_dtype(input.dtype())) {
    TP_THROW(NotImplementedError,
             "fused_rope_neox: only float32/float64/float16/bfloat16 are "
             "supported");
  }
  const int64_t B = input.size(0), H = input.size(1);
  const int64_t tokens = input.size(2), D = input.size(3);
  if ((D & 1) != 0) {
    TP_THROW(RuntimeError, "fused_rope_neox: the head width must be even");
  }
  const int64_t half_dim = D / 2;
  if (cos.dim() != 3 || sin.dim() != 3 || cos.size(0) != B ||
      sin.size(0) != B || cos.size(1) != tokens || sin.size(1) != tokens ||
      cos.size(2) != half_dim || sin.size(2) != half_dim) {
    TP_THROW(RuntimeError,
             "fused_rope_neox: cos and sin must be [batch, tokens, width/2]");
  }
  if (cos.dtype() != sin.dtype() || !rope_float_dtype(cos.dtype())) {
    TP_THROW(RuntimeError,
             "fused_rope_neox: cos and sin must have the same floating dtype");
  }
  if (input.device() != cos.device() || input.device() != sin.device()) {
    TP_THROW(DeviceMismatchError,
             "fused_rope_neox: input and cos/sin must be on the same device");
  }
  Tensor input_c = input.stride(3) == 1 ? input : input.contiguous();
  Tensor cos_c = cos.stride(2) == 1 ? cos : cos.contiguous();
  Tensor sin_c = sin.stride(2) == 1 ? sin : sin.contiguous();
  Tensor output = Tensor::empty({B, H, tokens, D}, input.dtype(),
                                input.device());
  if (output.numel() == 0) {
    return output;
  }
  switch (input.dtype()) {
    case DType::Float32:
      if (cos.dtype() == DType::Float32) {
        rope_neox_cpu_typed<float, float>(input_c, output, cos_c, sin_c, negate_sin);
      } else if (cos.dtype() == DType::Float64) {
        rope_neox_cpu_typed<float, double>(input_c, output, cos_c, sin_c, negate_sin);
      } else {
        TP_THROW(RuntimeError, "fused_rope_neox: unsupported table dtype");
      }
      break;
    case DType::Float64:
      if (cos.dtype() == DType::Float64) {
        rope_neox_cpu_typed<double, double>(input_c, output, cos_c, sin_c, negate_sin);
      } else {
        TP_THROW(RuntimeError, "fused_rope_neox: unsupported table dtype");
      }
      break;
    case DType::Float16:
      if (cos.dtype() == DType::Float16) {
        rope_neox_cpu_typed<Half, Half>(input_c, output, cos_c, sin_c, negate_sin);
      } else if (cos.dtype() == DType::Float32) {
        rope_neox_cpu_typed<Half, float>(input_c, output, cos_c, sin_c, negate_sin);
      } else {
        TP_THROW(RuntimeError, "fused_rope_neox: unsupported table dtype");
      }
      break;
    case DType::BFloat16:
      if (cos.dtype() == DType::BFloat16) {
        rope_neox_cpu_typed<BFloat16, BFloat16>(input_c, output, cos_c, sin_c, negate_sin);
      } else if (cos.dtype() == DType::Float32) {
        rope_neox_cpu_typed<BFloat16, float>(input_c, output, cos_c, sin_c, negate_sin);
      } else {
        TP_THROW(RuntimeError, "fused_rope_neox: unsupported table dtype");
      }
      break;
    default:
      TP_THROW(NotImplementedError, "fused_rope_neox: unsupported dtype");
  }
  return output;
}

template <typename T>
Tensor rope_single_dispatch(const Tensor& input, const Tensor& cos,
                            const Tensor& sin, const RopeTable& table,
                            int64_t tokens, int64_t position_offset,
                            bool negate_sin) {
  switch (cos.dtype()) {
    case DType::Float32:
      return rope_single_typed<T, float>(input, cos, sin, table, tokens,
                                         position_offset, negate_sin);
    case DType::Float64:
      return rope_single_typed<T, double>(input, cos, sin, table, tokens,
                                          position_offset, negate_sin);
    case DType::Float16:
      return rope_single_typed<T, Half>(input, cos, sin, table, tokens,
                                        position_offset, negate_sin);
    case DType::BFloat16:
      return rope_single_typed<T, BFloat16>(input, cos, sin, table, tokens,
                                            position_offset, negate_sin);
    default:
      TP_THROW(NotImplementedError, "rotary_embedding: unsupported table dtype");
  }
}

template <typename T>
std::tuple<Tensor, Tensor> rope_pair_dispatch(
    const Tensor& query, const Tensor& key, const Tensor& cos,
    const Tensor& sin, const RopeTable& table, int64_t query_tokens,
    int64_t key_tokens, int64_t position_offset) {
  switch (cos.dtype()) {
    case DType::Float32:
      return rope_pair_typed<T, float>(query, key, cos, sin, table,
                                       query_tokens, key_tokens,
                                       position_offset);
    case DType::Float64:
      return rope_pair_typed<T, double>(query, key, cos, sin, table,
                                        query_tokens, key_tokens,
                                        position_offset);
    case DType::Float16:
      return rope_pair_typed<T, Half>(query, key, cos, sin, table,
                                      query_tokens, key_tokens,
                                      position_offset);
    case DType::BFloat16:
      return rope_pair_typed<T, BFloat16>(query, key, cos, sin, table,
                                          query_tokens, key_tokens,
                                          position_offset);
    default:
      TP_THROW(NotImplementedError, "fused_rope: unsupported table dtype");
  }
}

} // namespace

namespace {

Tensor rope_single_impl(const Tensor& input, const Tensor& cos,
                        const Tensor& sin, int64_t position_offset,
                        const char* op, bool negate_sin) {
  const int64_t tokens = rope_tokens(input, op);
  const RopeTable table = check_rope_table(
      cos, sin, input.size(-1) / 2, tokens, position_offset, input.device(),
      op);
  switch (input.dtype()) {
    case DType::Float32:
      return rope_single_dispatch<float>(input, cos, sin, table, tokens,
                                         position_offset, negate_sin);
    case DType::Float64:
      return rope_single_dispatch<double>(input, cos, sin, table, tokens,
                                          position_offset, negate_sin);
    case DType::Float16:
      return rope_single_dispatch<Half>(input, cos, sin, table, tokens,
                                        position_offset, negate_sin);
    case DType::BFloat16:
      return rope_single_dispatch<BFloat16>(input, cos, sin, table, tokens,
                                            position_offset, negate_sin);
    default:
      TP_THROW(NotImplementedError, op, ": unsupported input dtype");
  }
}

} // namespace

Tensor rotary_embedding_cpu(const Tensor& input, const Tensor& cos,
                            const Tensor& sin, int64_t position_offset) {
  return rope_single_impl(input, cos, sin, position_offset,
                          "rotary_embedding", false);
}

Tensor rotary_embedding_backward_cpu(const Tensor& grad_out, const Tensor& cos,
                                     const Tensor& sin,
                                     int64_t position_offset) {
  return rope_single_impl(grad_out, cos, sin, position_offset,
                          "rotary_embedding_backward", true);
}

std::tuple<Tensor, Tensor> fused_rope_cpu(
    const Tensor& query, const Tensor& key, const Tensor& cos,
    const Tensor& sin, int64_t position_offset) {
  const int64_t query_tokens = rope_tokens(query, "fused_rope");
  const int64_t key_tokens = rope_tokens(key, "fused_rope");
  if (query.device() != key.device()) {
    TP_THROW(DeviceMismatchError,
             "fused_rope: query and key must be on the same device");
  }
  if (query.dtype() != key.dtype()) {
    TP_THROW(RuntimeError, "fused_rope: query and key must have the same dtype");
  }
  if (query.dim() != key.dim() || query.size(-1) != key.size(-1) ||
      query_tokens != key_tokens) {
    TP_THROW(RuntimeError,
             "fused_rope: query/key must have the same rank, token length, and head dimension");
  }
  const RopeTable table = check_rope_table(
      cos, sin, query.size(-1) / 2, query_tokens, position_offset,
      query.device(), "fused_rope");
  switch (query.dtype()) {
    case DType::Float32:
      return rope_pair_dispatch<float>(query, key, cos, sin, table,
                                       query_tokens, key_tokens,
                                       position_offset);
    case DType::Float64:
      return rope_pair_dispatch<double>(query, key, cos, sin, table,
                                        query_tokens, key_tokens,
                                        position_offset);
    case DType::Float16:
      return rope_pair_dispatch<Half>(query, key, cos, sin, table,
                                      query_tokens, key_tokens,
                                      position_offset);
    case DType::BFloat16:
      return rope_pair_dispatch<BFloat16>(query, key, cos, sin, table,
                                          query_tokens, key_tokens,
                                          position_offset);
    default:
      TP_THROW(NotImplementedError, "fused_rope: unsupported input dtype");
  }
}

Tensor fused_rope_neox_cpu(const Tensor& input, const Tensor& cos,
                           const Tensor& sin) {
  return rope_neox_cpu_impl(input, cos, sin, /*negate_sin=*/false);
}

Tensor fused_rope_neox_backward_cpu(const Tensor& grad_out, const Tensor& input,
                                    const Tensor& cos, const Tensor& sin) {
  (void)input;
  return rope_neox_cpu_impl(grad_out, cos, sin, /*negate_sin=*/true);
}
// ---------------------------------------------------------------------------
// Private SDPA backends (dispatcher contracts declared in the operator
// schema).  The math backend, the multi-head fast-path composite, and the
// composite, and the backend selector share one body with the CUDA side
// (composite/AttentionComposite.h); the flash-for-CPU fused kernels are
// CPU-only and stay here.
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> sdpa_math_kernel_cpu(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
    const std::optional<Tensor>& dropout_mask,
    std::optional<double> scale, bool enable_gqa,
    std::optional<double> softcap) {
  return composite::sdpa_math_composite(query, key, value, attn_mask,
                                        dropout_p, is_causal, dropout_mask,
                                        scale, enable_gqa, softcap);
}

std::tuple<Tensor, Tensor> native_multi_head_attention_cpu(
    const Tensor& query, const Tensor& key, const Tensor& value,
    int64_t embed_dim, int64_t num_head, const Tensor& qkv_weight,
    const Tensor& qkv_bias, const Tensor& proj_weight, const Tensor& proj_bias,
    const std::optional<Tensor>& mask, bool need_weights,
    bool average_attn_weights, std::optional<int64_t> mask_type) {
  return composite::native_mha_composite(
      query, key, value, embed_dim, num_head, qkv_weight, qkv_bias,
      proj_weight, proj_bias, mask, need_weights, average_attn_weights,
      mask_type);
}

int64_t fused_sdp_choice_cpu(const Tensor& query, const Tensor& key,
                             const Tensor& value,
                             const std::optional<Tensor>& attn_mask,
                             double dropout_p, bool is_causal,
                             std::optional<double> scale, bool enable_gqa,
                             std::optional<double> softcap) {
  return composite::fused_sdp_choice_common(query, key, value, attn_mask,
                                            dropout_p, is_causal, scale,
                                            enable_gqa, softcap);
}

// ---------------------------------------------------------------------------
// Blocked flash attention on the CPU.
//
// The query axis is cut into blocks of `flash_q_split` rows and the key axis
// into blocks of `kFlashKvSplit` columns.  A (query block, key block) pair
// costs two matrix products -- scores = Q K^T and the weighted values P V --
// with a row softmax in between, and the key blocks of one query block are
// merged with the running-max/running-sum recurrence, so the full
// [Tq, Skv] score matrix never exists: the scratch per thread is one
// q_split x kv_split tile.  Work is shared over batch x head x query block.
//
// The backward replays the same tiling.  The probabilities are rebuilt from
// the saved per-row logsumexp as p = exp(s - lse) and
//   dV += P^T dO,  dS = P * (dO V^T - rowsum(dO * O)),
//   dQ += scale * dS K,  dK += scale * dS^T Q,
// shared over batch x key head so every worker owns its gradient slices.
// ---------------------------------------------------------------------------
namespace {

constexpr int64_t kFlashKvSplit = 512;

inline int64_t flash_q_split(int64_t q_len) {
  return q_len >= 768 ? 256 : (q_len >= 192 ? 64 : 32);
}

#ifdef USE_MKL
struct FlashMklSingleThreadGuard {
  int prev;
  explicit FlashMklSingleThreadGuard() : prev(mkl_set_num_threads_local(1)) {}
  ~FlashMklSingleThreadGuard() { mkl_set_num_threads_local(prev); }
};
#endif

// Row-major C[m, n] = alpha * op(A)[m, k] @ op(B)[k, n] + beta * C.
template <typename A>
inline void flash_gemm(bool trans_a, bool trans_b, int64_t m, int64_t n,
                       int64_t k, A alpha, const A* a, int64_t lda,
                       const A* b, int64_t ldb, A beta, A* c, int64_t ldc) {
#if defined(USE_MKL) || defined(USE_BLAS)
  const CBLAS_TRANSPOSE ta = trans_a ? CblasTrans : CblasNoTrans;
  const CBLAS_TRANSPOSE tb = trans_b ? CblasTrans : CblasNoTrans;
  if constexpr (std::is_same_v<A, float>) {
    cblas_sgemm(CblasRowMajor, ta, tb, static_cast<int>(m),
                static_cast<int>(n), static_cast<int>(k), alpha, a,
                static_cast<int>(lda), b, static_cast<int>(ldb), beta, c,
                static_cast<int>(ldc));
  } else {
    cblas_dgemm(CblasRowMajor, ta, tb, static_cast<int>(m),
                static_cast<int>(n), static_cast<int>(k), alpha, a,
                static_cast<int>(lda), b, static_cast<int>(ldb), beta, c,
                static_cast<int>(ldc));
  }
#else
  for (int64_t i = 0; i < m; ++i) {
    A* crow = c + i * ldc;
    if (beta == A(0)) {
      std::fill(crow, crow + n, A(0));
    } else if (beta != A(1)) {
      for (int64_t j = 0; j < n; ++j) crow[j] *= beta;
    }
    for (int64_t p = 0; p < k; ++p) {
      const A av = alpha * (trans_a ? a[p * lda + i] : a[i * lda + p]);
      if (trans_b) {
        for (int64_t j = 0; j < n; ++j) crow[j] += av * b[j * ldb + p];
      } else {
        const A* brow = b + p * ldb;
        for (int64_t j = 0; j < n; ++j) crow[j] += av * brow[j];
      }
    }
  }
#endif
}

inline void flash_vexp(float* x, int64_t n) { vexp_f32(x, x, n); }
inline void flash_vexp(double* x, int64_t n) { vexp_f64(x, x, n); }

// An additive mask broadcast to [mask_b, mask_h, Tq, Skv] in the accumulate
// type, where mask_b is 1 or B and mask_h is 1 or H.
struct FlashMask {
  Tensor data;
  int64_t mask_b = 1;
  int64_t mask_h = 1;

  template <typename A>
  const A* rows(int64_t b, int64_t h, int64_t tq, int64_t skv) const {
    if (!data.defined()) return nullptr;
    const int64_t bi = mask_b > 1 ? b : 0;
    const int64_t hi = mask_h > 1 ? h : 0;
    return data.data_ptr<A>() + (bi * mask_h + hi) * tq * skv;
  }
};

FlashMask flash_prepare_mask(const std::optional<Tensor>& attn_mask,
                             DType origin_dtype, DType acc_dtype, int64_t B,
                             int64_t H, int64_t Tq, int64_t Skv,
                             const char* who) {
  FlashMask out;
  if (!attn_mask.has_value() || !attn_mask->defined() ||
      attn_mask->numel() == 0) {
    return out;
  }
  const Tensor& m = *attn_mask;
  if (m.dtype() != DType::Float32 && m.dtype() != origin_dtype) {
    TP_THROW(ValueError, who,
             ": attn_mask must be float32 or the query dtype");
  }
  if (m.dim() != 2 && m.dim() != 4) {
    TP_THROW(ValueError, who, ": attn_mask dim must be 2 or 4");
  }
  const int64_t rows = m.size(-2), cols = m.size(-1);
  if ((rows != Tq && rows != 1) || (cols != Skv && cols != 1)) {
    TP_THROW(ValueError, who,
             ": attn_mask trailing sizes must be {Tq or 1, Skv or 1}");
  }
  if (m.dim() == 4) {
    if ((m.size(0) != B && m.size(0) != 1) ||
        (m.size(1) != H && m.size(1) != 1)) {
      TP_THROW(ValueError, who,
               ": 4D attn_mask leading sizes must be {B or 1, H or 1}");
    }
    out.mask_b = m.size(0);
    out.mask_h = m.size(1);
  }
  out.data = m.to(acc_dtype)
                 .reshape({out.mask_b, out.mask_h, rows, cols})
                 .expand({out.mask_b, out.mask_h, Tq, Skv})
                 .contiguous();
  return out;
}

struct FlashDims {
  int64_t B, H, Hkv, Tq, Skv, D;
};

template <typename A>
struct FlashStridedTensor {
  Tensor owner;
  const A* data = nullptr;
  int64_t sb = 0;
  int64_t sh = 0;
  int64_t st = 0;
};

template <typename A>
FlashStridedTensor<A> flash_prepare_input(const Tensor& src, DType acc_dtype,
                                          int64_t seq_len, int64_t head_dim) {
  FlashStridedTensor<A> view;
  const bool direct_ok =
      src.dtype() == acc_dtype &&
      !src.unsafeGetTensorImpl()->storage().is_negated() &&
      src.stride(3) == 1 && src.stride(0) >= 0 && src.stride(1) >= 0 &&
      (seq_len <= 1 || src.stride(2) >= head_dim);
  if (direct_ok) {
    view.data = src.data_ptr<A>();
    view.sb = src.stride(0);
    view.sh = src.stride(1);
    view.st = (seq_len <= 1) ? head_dim : src.stride(2);
    return view;
  }
  view.owner = src.dtype() == acc_dtype ? src.contiguous()
                                        : src.to(acc_dtype).contiguous();
  view.data = view.owner.template data_ptr<A>();
  view.sb = view.owner.stride(0);
  view.sh = view.owner.stride(1);
  view.st = head_dim;
  return view;
}

template <typename A>
void flash_forward(const FlashStridedTensor<A>& qv,
                   const FlashStridedTensor<A>& kv,
                   const FlashStridedTensor<A>& vv, const FlashMask& mask,
                   A* out, A* lse, const FlashDims& dims, A scale,
                   bool is_causal, std::optional<double> softcap) {
  const bool has_softcap = softcap.has_value() && *softcap > 0.0;
  const A cap = has_softcap ? static_cast<A>(*softcap) : A(0);
  const int64_t B = dims.B, H = dims.H, Hkv = dims.Hkv;
  const int64_t Tq = dims.Tq, Skv = dims.Skv, D = dims.D;
  const int threads = std::max(1, parallel::get_num_threads());
  int64_t q_split = std::min(flash_q_split(Tq), Tq);
  if (B * H >= 2 * threads && Tq <= 128) {
    q_split = Tq;
  }
  const int64_t kv_split = std::min(kFlashKvSplit, Skv);
  const int64_t q_slices = (Tq + q_split - 1) / q_split;
  const int64_t repeat = H / Hkv;
  const A neg_inf = -std::numeric_limits<A>::infinity();
  const A qk_alpha = has_softcap ? A(1) : scale;
  const bool single_kv_block = (Skv <= kv_split);

  const size_t qk_elems = static_cast<size_t>(q_split) * kv_split;
  const size_t per_thread =
      single_kv_block
          ? qk_elems
          : (qk_elems + 2 * static_cast<size_t>(q_split) +
             static_cast<size_t>(q_split) * D);

  const int64_t slice_work =
      (q_split > 0 && Skv > 0 && D > 0 && q_split <= INT64_MAX / Skv &&
       q_split * Skv <= INT64_MAX / D)
          ? (q_split * Skv * D)
          : INT64_MAX;
  const int64_t total_slices = B * H * q_slices;
  const int64_t slice_grain =
      std::max<int64_t>(1, 32768 / std::max<int64_t>(slice_work, 1));
  const bool use_stack_qk =
      single_kv_block && q_split == 1 && kv_split <= 1024 && std::is_same_v<A, float>;
  parallel::parallel_for(0, total_slices, slice_grain, [&](int64_t begin, int64_t end) {
#ifdef USE_MKL
    FlashMklSingleThreadGuard mkl_guard;
#endif
    alignas(64) A qk_stack[1024];
    constexpr size_t kMaxFlashTlsBytes = 4ull << 20; // 4 MiB worker cap
    constexpr size_t kMaxFlashTlsElems = kMaxFlashTlsBytes / sizeof(A);
    thread_local std::vector<A> tl_scratch;
    std::vector<A> local_scratch;
    A* qk = nullptr;
    if (use_stack_qk) {
      qk = qk_stack;
    } else if (per_thread <= kMaxFlashTlsElems) {
      if (tl_scratch.size() < per_thread) {
        tl_scratch.clear();
        tl_scratch.reserve(per_thread);
        tl_scratch.resize(per_thread);
      }
      qk = tl_scratch.data();
    } else {
      local_scratch.resize(per_thread);
      qk = local_scratch.data();
    }
    A* qk_max = single_kv_block ? nullptr : (qk + qk_elems);
    A* qk_sum = single_kv_block ? nullptr : (qk_max + q_split);
    A* dst = single_kv_block ? nullptr : (qk_sum + q_split);

    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t slice = idx % q_slices;
      const int64_t bh = idx / q_slices;
      const int64_t b = bh / H, h = bh % H;
      const int64_t hkv = h / repeat;
      const int64_t m = slice * q_split;
      const int64_t qb = std::min(q_split, Tq - m);
      const A* qp = qv.data + b * qv.sb + h * qv.sh + m * qv.st;
      const A* kp = kv.data + b * kv.sb + hkv * kv.sh;
      const A* vp = vv.data + b * vv.sb + hkv * vv.sh;
      const A* mp = mask.template rows<A>(b, h, Tq, Skv);
      A* op = out + (bh * Tq + m) * D;
      A* lp = lse ? (lse + bh * Tq + m) : nullptr;
      const int64_t num_keys = is_causal ? std::min(m + qb, Skv) : Skv;

      if (single_kv_block) {
        if (num_keys <= 0) {
          std::fill(op, op + qb * D, A(0));
          if (lp != nullptr) std::fill(lp, lp + qb, A(0));
          continue;
        }
        const int64_t kvb = num_keys;
#if defined(TP_SDPA_SLEEF)
        if constexpr (std::is_same_v<A, float>) {
          if (qb == 1 && !has_softcap) {
            if (flash_has_avx512f()) {
              flash_decode_single_q_f32_avx512(
                  qp, kp, kv.st, vp, vv.st, mp ? (mp + m * Skv) : nullptr,
                  qk, op, lp, kvb, D, qk_alpha);
              continue;
            }
            if (flash_has_avx2_fma()) {
              flash_decode_single_q_f32_avx2(
                  qp, kp, kv.st, vp, vv.st, mp ? (mp + m * Skv) : nullptr,
                  qk, op, lp, kvb, D, qk_alpha);
              continue;
            }
          }
        }
#elif defined(__aarch64__)
        if constexpr (std::is_same_v<A, float>) {
          if (qb == 1 && !has_softcap) {
            flash_decode_single_q_f32_neon(
                qp, kp, kv.st, vp, vv.st, mp ? (mp + m * Skv) : nullptr,
                qk, op, lp, kvb, D, qk_alpha);
            continue;
          }
        }
#endif
        flash_gemm<A>(false, true, qb, kvb, D, qk_alpha, qp, qv.st, kp, kv.st,
                      A(0), qk, kvb);
#if defined(TP_SDPA_SLEEF)
        if constexpr (std::is_same_v<A, float>) {
          if (!has_softcap && flash_has_avx2_fma()) {
            flash_softmax_tile_f32_avx2(qk, qb, kvb, m, Skv, mp, is_causal, lp);
            flash_gemm<A>(false, false, qb, D, kvb, A(1), qk, kvb, vp, vv.st,
                          A(0), op, D);
            continue;
          }
        }
#elif defined(__aarch64__)
        if constexpr (std::is_same_v<A, float>) {
          if (!has_softcap) {
            flash_softmax_tile_f32_neon(qk, qb, kvb, m, Skv, mp, is_causal, lp);
            flash_gemm<A>(false, false, qb, D, kvb, A(1), qk, kvb, vp, vv.st,
                          A(0), op, D);
            continue;
          }
        }
#endif
        for (int64_t row = 0; row < qb; ++row) {
          A* r = qk + row * kvb;
          if (has_softcap) {
            for (int64_t c = 0; c < kvb; ++c) {
              r[c] = cap * std::tanh(r[c] * (scale / cap));
            }
          }
          if (is_causal) {
            const int64_t first_closed = std::max<int64_t>(m + row + 1, 0);
            for (int64_t c = first_closed; c < kvb; ++c) r[c] = neg_inf;
          }
          A mx = neg_inf;
          if (mp != nullptr) {
            const A* mr = mp + (m + row) * Skv;
            for (int64_t c = 0; c < kvb; ++c) {
              const A v = r[c] + mr[c];
              r[c] = v;
              if (v > mx) mx = v;
            }
          } else {
            for (int64_t c = 0; c < kvb; ++c) {
              if (r[c] > mx) mx = r[c];
            }
          }
          if (mx == neg_inf) {
            std::fill(r, r + kvb, A(0));
            if (lp != nullptr) lp[row] = A(0);
            continue;
          }
          for (int64_t c = 0; c < kvb; ++c) r[c] -= mx;
          flash_vexp(r, kvb);
          A sum = A(0);
          for (int64_t c = 0; c < kvb; ++c) sum += r[c];
          const A inv = sum == A(0) ? A(0) : (A(1) / sum);
          for (int64_t c = 0; c < kvb; ++c) r[c] *= inv;
          if (lp != nullptr) {
            lp[row] = mx + std::log(sum == A(0) ? A(1) : sum);
          }
        }
        flash_gemm<A>(false, false, qb, D, kvb, A(1), qk, kvb, vp, vv.st,
                      A(0), op, D);
        continue;
      }

      std::fill(qk_max, qk_max + qb, neg_inf);
      std::fill(qk_sum, qk_sum + qb, A(0));
      for (int64_t n = 0; n < num_keys; n += kv_split) {
        const int64_t kvb = std::min(kv_split, Skv - n);
        // scores <- Q K^T
        flash_gemm<A>(false, true, qb, kvb, D, qk_alpha, qp, qv.st,
                      kp + n * kv.st, kv.st, A(0), qk, kvb);
        const bool causal_tail = is_causal && num_keys - n <= kv_split;
        for (int64_t row = 0; row < qb; ++row) {
          A* r = qk + row * kvb;
          if (has_softcap) {
            for (int64_t c = 0; c < kvb; ++c) {
              r[c] = cap * std::tanh(r[c] * (scale / cap));
            }
          }
          if (causal_tail) {
            // Row m + row sees keys [0, m + row]; later columns are closed.
            const int64_t first_closed = std::max<int64_t>(m + row - n + 1, 0);
            for (int64_t c = first_closed; c < kvb; ++c) r[c] = neg_inf;
          }
          A mx = neg_inf;
          if (mp != nullptr) {
            const A* mr = mp + (m + row) * Skv + n;
            for (int64_t c = 0; c < kvb; ++c) {
              const A v = r[c] + mr[c];
              r[c] = v;
              if (v > mx) mx = v;
            }
          } else {
            for (int64_t c = 0; c < kvb; ++c) {
              if (r[c] > mx) mx = r[c];
            }
          }
          if (qk_max[row] > mx) mx = qk_max[row];
          if (mx == neg_inf) {
            // Nothing visible so far: exp(-inf - -inf) would be nan.
            std::fill(r, r + kvb, A(0));
            continue;
          }
          for (int64_t c = 0; c < kvb; ++c) r[c] -= mx;
          flash_vexp(r, kvb);
          A sum = A(0);
          for (int64_t c = 0; c < kvb; ++c) sum += r[c];
          // Rebase what earlier key blocks accumulated onto the new max.
          const A carry = std::exp(qk_max[row] - mx);
          qk_sum[row] = sum + carry * qk_sum[row];
          qk_max[row] = mx;
          if (n > 0) {
            A* drow = dst + row * D;
            for (int64_t d = 0; d < D; ++d) drow[d] *= carry;
          }
        }
        // values <- values + P V
        flash_gemm<A>(false, false, qb, D, kvb, A(1), qk, kvb, vp + n * vv.st,
                      vv.st, n == 0 ? A(0) : A(1), dst, D);
      }
      for (int64_t row = 0; row < qb; ++row) {
        // A fully closed row has sum 0; it yields zeros rather than nan.
        const A mx = qk_max[row] == neg_inf ? A(0) : qk_max[row];
        const A sum = qk_sum[row] == A(0) ? A(1) : qk_sum[row];
        const A inv = A(1) / sum;
        const A* drow = dst + row * D;
        A* orow = op + row * D;
        for (int64_t d = 0; d < D; ++d) orow[d] = drow[d] * inv;
        if (lp != nullptr) lp[row] = mx + std::log(sum);
      }
    }
  });
}

template <typename A>
void flash_backward(const A* q, const A* k, const A* v, const A* go,
                    const A* out, const A* lse, const FlashMask& mask, A* dq,
                    A* dk, A* dv, const FlashDims& dims, A scale,
                    bool is_causal, std::optional<double> softcap) {
  const bool has_softcap = softcap.has_value() && *softcap > 0.0;
  const A cap = has_softcap ? static_cast<A>(*softcap) : A(0);
  const int64_t B = dims.B, H = dims.H, Hkv = dims.Hkv;
  const int64_t Tq = dims.Tq, Skv = dims.Skv, D = dims.D;
  const int64_t q_split = std::min(flash_q_split(Tq), Tq);
  const int64_t kv_split = std::min(kFlashKvSplit, Skv);
  const int64_t repeat = H / Hkv;

  // Per-thread scratch: probability tile, score-gradient tile, row sums and,
  // when a score cap runs, its derivative factor tile.
  const size_t tile = static_cast<size_t>(q_split) * kv_split;
  const size_t per_thread = (has_softcap ? 3 : 2) * tile +
                            static_cast<size_t>(q_split);
  const int threads = std::max(1, parallel::get_num_threads());
  std::vector<A> scratch(static_cast<size_t>(threads) * per_thread);

  parallel::parallel_for(0, B * Hkv, 1, [&](int64_t begin, int64_t end) {
#ifdef USE_MKL
    FlashMklSingleThreadGuard mkl_guard;
#endif
    A* attn = scratch.data() +
              static_cast<size_t>(parallel::get_thread_num()) * per_thread;
    A* gattn = attn + tile;
    A* dcap = has_softcap ? gattn + tile : nullptr;
    A* dsum = has_softcap ? dcap + tile : gattn + tile;
    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t b = idx / Hkv, hkv = idx % Hkv;
      const A* kp = k + idx * Skv * D;
      const A* vp = v + idx * Skv * D;
      A* dkp = dk + idx * Skv * D;
      A* dvp = dv + idx * Skv * D;
      for (int64_t rep = 0; rep < repeat; ++rep) {
        const int64_t h = hkv * repeat + rep;
        const int64_t bh = b * H + h;
        const A* mp = mask.template rows<A>(b, h, Tq, Skv);
        for (int64_t m = 0; m < Tq; m += q_split) {
          const int64_t qb = std::min(q_split, Tq - m);
          const A* qp = q + (bh * Tq + m) * D;
          const A* gp = go + (bh * Tq + m) * D;
          const A* op = out + (bh * Tq + m) * D;
          const A* lp = lse + bh * Tq + m;
          A* dqp = dq + (bh * Tq + m) * D;
          // dsum <- rowsum(dO * O)
          for (int64_t row = 0; row < qb; ++row) {
            const A* grow = gp + row * D;
            const A* orow = op + row * D;
            A acc = A(0);
            for (int64_t d = 0; d < D; ++d) acc += grow[d] * orow[d];
            dsum[row] = acc;
          }
          const int64_t num_keys = is_causal ? std::min(m + qb, Skv) : Skv;
          for (int64_t n = 0; n < num_keys; n += kv_split) {
            const int64_t kvb = std::min(kv_split, Skv - n);
            // attn <- Q K^T (scaled here, or after the cap applied below)
            flash_gemm<A>(false, true, qb, kvb, D,
                          has_softcap ? A(1) : scale, qp, D, kp + n * D,
                          D, A(0), attn, kvb);
            const bool causal_tail = is_causal && num_keys - n <= kv_split;
            for (int64_t row = 0; row < qb; ++row) {
              A* r = attn + row * kvb;
              A* dr = has_softcap ? dcap + row * kvb : nullptr;
              const A shift = lp[row];
              if (has_softcap) {
                for (int64_t c = 0; c < kvb; ++c) {
                  const A t = std::tanh(r[c] * (scale / cap));
                  dr[c] = A(1) - t * t;
                  r[c] = cap * t;
                }
              }
              if (mp != nullptr) {
                const A* mr = mp + (m + row) * Skv + n;
                for (int64_t c = 0; c < kvb; ++c) {
                  r[c] = has_softcap ? r[c] + mr[c] - shift
                                     : r[c] + mr[c] - shift;
                }
              } else {
                for (int64_t c = 0; c < kvb; ++c) r[c] -= shift;
              }
              // attn <- exp(attn - lse): the forward probabilities.
              flash_vexp(r, kvb);
              if (causal_tail) {
                const int64_t first_closed =
                    std::max<int64_t>(m + row - n + 1, 0);
                for (int64_t c = first_closed; c < kvb; ++c) r[c] = A(0);
              }
            }
            // dV <- dV + P^T dO
            flash_gemm<A>(true, false, kvb, D, qb, A(1), attn, kvb, gp, D,
                          A(1), dvp + n * D, D);
            // gattn <- dO V^T
            flash_gemm<A>(false, true, qb, kvb, D, A(1), gp, D, vp + n * D, D,
                          A(0), gattn, kvb);
            // gattn <- P * (gattn - dsum) * d(cap)/d(score)
            for (int64_t row = 0; row < qb; ++row) {
              const A* ar = attn + row * kvb;
              A* gr = gattn + row * kvb;
              const A ds = dsum[row];
              if (has_softcap) {
                const A* dr = dcap + row * kvb;
                for (int64_t c = 0; c < kvb; ++c) {
                  gr[c] = ar[c] * (gr[c] - ds) * dr[c];
                }
              } else {
                for (int64_t c = 0; c < kvb; ++c) gr[c] = ar[c] * (gr[c] - ds);
              }
            }
            // dQ <- dQ + scale * gattn K
            flash_gemm<A>(false, false, qb, D, kvb, scale, gattn, kvb,
                          kp + n * D, D, A(1), dqp, D);
            // dK <- dK + scale * gattn^T Q
            flash_gemm<A>(true, false, kvb, D, qb, scale, gattn, kvb, qp, D,
                          A(1), dkp + n * D, D);
          }
        }
      }
    }
  });
}

FlashDims flash_check_shapes(const Tensor& query, const Tensor& key,
                             const Tensor& value, double dropout_p,
                             const char* who) {
  const DType dtype = query.dtype();
  if (dtype != DType::Float32 && dtype != DType::Float64 &&
      dtype != DType::Float16 && dtype != DType::BFloat16) {
    TP_THROW(NotImplementedError, who,
             ": expected float32/float64/float16/bfloat16");
  }
  if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4) {
    TP_THROW(ValueError, who, ": accept only 4D inputs of shape {B, H, T, K}");
  }
  if (dropout_p != 0.0) {
    TP_THROW(ValueError, who, ": dropout > 0 is not supported");
  }
  if (key.dtype() != dtype || value.dtype() != dtype) {
    TP_THROW(ValueError, who, ": Q/K/V must share one dtype");
  }
  if (value.size(3) != query.size(3) || key.size(3) != value.size(3)) {
    TP_THROW(ValueError, who, ": Q/K/V must share the head size");
  }
  FlashDims dims{query.size(0), query.size(1), key.size(1),
                 query.size(2), key.size(2),   query.size(3)};
  if (key.size(0) != dims.B || value.size(0) != dims.B ||
      value.size(1) != dims.Hkv || value.size(2) != dims.Skv) {
    TP_THROW(ValueError, who, ": key/value shapes must match {B, Hkv, S, D}");
  }
  if (dims.Hkv != dims.H && (dims.Hkv == 0 || dims.H % dims.Hkv != 0)) {
    TP_THROW(ValueError, who,
             ": the query head count must be a multiple of the key head count");
  }
  if (dims.Tq * dims.Skv > static_cast<int64_t>(INT32_MAX) ||
      dims.Skv * dims.D > static_cast<int64_t>(INT32_MAX) ||
      dims.Tq * dims.D > static_cast<int64_t>(INT32_MAX)) {
    TP_THROW(RuntimeError, who, ": shape too large for BLAS ints");
  }
  return dims;
}

inline bool flash_is_empty(const FlashDims& d) {
  return d.B == 0 || d.H == 0 || d.Hkv == 0 || d.Tq == 0 || d.Skv == 0 ||
         d.D == 0;
}

template <typename A>
void flash_backward_single_kv(const A* q, const A* k, const A* v, const A* go,
                              A* dq, A* dk, A* dv, const FlashDims& dims,
                              A scale, bool is_causal,
                              std::optional<double> softcap) {
  const bool has_softcap = softcap.has_value() && *softcap > 0.0;
  const A cap = has_softcap ? static_cast<A>(*softcap) : A(0);
  const int64_t B = dims.B, H = dims.H, Hkv = dims.Hkv;
  const int64_t Tq = dims.Tq, Skv = dims.Skv, D = dims.D;
  const int64_t q_split = std::min(flash_q_split(Tq), Tq);
  const int64_t repeat = H / Hkv;
  const A neg_inf = -std::numeric_limits<A>::infinity();

  const size_t tile = static_cast<size_t>(q_split) * static_cast<size_t>(Skv);
  const size_t per_thread = (has_softcap ? 3 : 2) * tile;
  const int threads = std::max(1, parallel::get_num_threads());
  std::vector<A> scratch(static_cast<size_t>(threads) * per_thread);

  parallel::parallel_for(0, B * Hkv, 1, [&](int64_t begin, int64_t end) {
#ifdef USE_MKL
    FlashMklSingleThreadGuard mkl_guard;
#endif
    A* attn = scratch.data() +
              static_cast<size_t>(parallel::get_thread_num()) * per_thread;
    A* gattn = attn + tile;
    A* dcap = has_softcap ? gattn + tile : nullptr;
    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t b = idx / Hkv, hkv = idx % Hkv;
      const A* kp = k + idx * Skv * D;
      const A* vp = v + idx * Skv * D;
      A* dkp = dk + idx * Skv * D;
      A* dvp = dv + idx * Skv * D;
      for (int64_t rep = 0; rep < repeat; ++rep) {
        const int64_t h = hkv * repeat + rep;
        const int64_t bh = b * H + h;
        for (int64_t m = 0; m < Tq; m += q_split) {
          const int64_t qb = std::min(q_split, Tq - m);
          const A* qp = q + (bh * Tq + m) * D;
          const A* gp = go + (bh * Tq + m) * D;
          A* dqp = dq + (bh * Tq + m) * D;
          const int64_t kvb = is_causal ? std::min(m + qb, Skv) : Skv;
          if (kvb <= 0) continue;
          // attn <- Q K^T
          flash_gemm<A>(false, true, qb, kvb, D,
                        has_softcap ? A(1) : scale, qp, D, kp, D, A(0),
                        attn, kvb);
          for (int64_t row = 0; row < qb; ++row) {
            A* r = attn + row * kvb;
            A* dr = has_softcap ? dcap + row * kvb : nullptr;
            if (has_softcap) {
              for (int64_t c = 0; c < kvb; ++c) {
                const A t = std::tanh(r[c] * (scale / cap));
                dr[c] = A(1) - t * t;
                r[c] = cap * t;
              }
            }
            const int64_t valid = is_causal
                ? std::min<int64_t>(std::max<int64_t>(m + row + 1, 0), kvb)
                : kvb;
            if (valid <= 0) {
              std::fill(r, r + kvb, A(0));
              continue;
            }
            A mx = neg_inf;
            for (int64_t c = 0; c < valid; ++c) mx = r[c] > mx ? r[c] : mx;
            if (mx == neg_inf) {
              std::fill(r, r + kvb, A(0));
              continue;
            }
            for (int64_t c = 0; c < valid; ++c) r[c] -= mx;
            flash_vexp(r, valid);
            A sum = A(0);
            for (int64_t c = 0; c < valid; ++c) sum += r[c];
            const A inv = sum == A(0) ? A(0) : (A(1) / sum);
            for (int64_t c = 0; c < valid; ++c) r[c] *= inv;
            for (int64_t c = valid; c < kvb; ++c) r[c] = A(0);
          }
          // dV <- dV + P^T dO
          flash_gemm<A>(true, false, kvb, D, qb, A(1), attn, kvb, gp, D,
                        A(1), dvp, D);
          // gattn <- dO V^T
          flash_gemm<A>(false, true, qb, kvb, D, A(1), gp, D, vp, D,
                        A(0), gattn, kvb);
          // rowsum(P * dP) == rowsum(O * dO) identically without needing saved O/LSE
          for (int64_t row = 0; row < qb; ++row) {
            const A* ar = attn + row * kvb;
            A* gr = gattn + row * kvb;
            A ds = A(0);
            for (int64_t c = 0; c < kvb; ++c) ds += ar[c] * gr[c];
            if (has_softcap) {
              const A* dr = dcap + row * kvb;
              for (int64_t c = 0; c < kvb; ++c) {
                gr[c] = ar[c] * (gr[c] - ds) * dr[c];
              }
            } else {
              for (int64_t c = 0; c < kvb; ++c) gr[c] = ar[c] * (gr[c] - ds);
            }
          }
          // dQ <- dQ + scale * gattn K
          flash_gemm<A>(false, false, qb, D, kvb, scale, gattn, kvb, kp, D,
                        A(1), dqp, D);
          // dK <- dK + scale * gattn^T Q
          flash_gemm<A>(true, false, kvb, D, qb, scale, gattn, kvb, qp, D,
                        A(1), dkp, D);
        }
      }
    }
  });
}

} // namespace

std::tuple<Tensor, Tensor, Tensor> sdpa_flash_backward_recompute_cpu(
    const Tensor& grad_out, const Tensor& query, const Tensor& key,
    const Tensor& value, bool is_causal, std::optional<double> scale,
    std::optional<double> softcap) {
  static const char* who = "sdpa cpu flash backward";
  composite::check_softcap_dropout(softcap, 0.0);
  const FlashDims dims = flash_check_shapes(query, key, value, 0.0, who);
  const DType origin_dtype = query.dtype();
  const DType acc_dtype = origin_dtype == DType::Float64 ? DType::Float64
                                                         : DType::Float32;
  Tensor d_q = Tensor::zeros({dims.B, dims.H, dims.Tq, dims.D}, acc_dtype,
                             query.device());
  Tensor d_k = Tensor::zeros({dims.B, dims.Hkv, dims.Skv, dims.D}, acc_dtype,
                             query.device());
  Tensor d_v = Tensor::zeros({dims.B, dims.Hkv, dims.Skv, dims.D}, acc_dtype,
                             query.device());
  if (!flash_is_empty(dims)) {
    Tensor q = query.dtype() == acc_dtype ? query.contiguous() : query.to(acc_dtype).contiguous();
    Tensor k = key.dtype() == acc_dtype ? key.contiguous() : key.to(acc_dtype).contiguous();
    Tensor v = value.dtype() == acc_dtype ? value.contiguous() : value.to(acc_dtype).contiguous();
    Tensor go = grad_out.dtype() == acc_dtype ? grad_out.contiguous() : grad_out.to(acc_dtype).contiguous();
    const double scale_val =
        scale.has_value() ? *scale
                          : 1.0 / std::sqrt(static_cast<double>(dims.D));
    if (acc_dtype == DType::Float64) {
      flash_backward_single_kv<double>(
          q.data_ptr<double>(), k.data_ptr<double>(), v.data_ptr<double>(),
          go.data_ptr<double>(), d_q.data_ptr<double>(), d_k.data_ptr<double>(),
          d_v.data_ptr<double>(), dims, scale_val, is_causal, softcap);
    } else {
      flash_backward_single_kv<float>(
          q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
          go.data_ptr<float>(), d_q.data_ptr<float>(), d_k.data_ptr<float>(),
          d_v.data_ptr<float>(), dims, static_cast<float>(scale_val),
          is_causal, softcap);
    }
  }
  if (acc_dtype != origin_dtype) {
    d_q = d_q.to(origin_dtype);
    d_k = d_k.to(origin_dtype);
    d_v = d_v.to(origin_dtype);
  }
  return {std::move(d_q), std::move(d_k), std::move(d_v)};
}

// Fused kernel for the `_scaled_dot_product_flash_attention_for_cpu`
// dispatcher contract: 4D [B, H, Tq, D] query against [B, Hkv, Skv, D]
// key/value (H a multiple of Hkv), optional additive 2D/4D mask, causal flag,
// explicit scale.  Returns the attention output plus the per-row logsumexp
// [B, H, Tq] in the accumulate dtype that the backward kernel replays.  A row
// with no visible key yields zeros.  Dropout is rejected.
std::tuple<Tensor, Tensor> sdpa_flash_cpu_impl(
    const Tensor& query, const Tensor& key, const Tensor& value,
    double dropout_p, bool is_causal, const std::optional<Tensor>& attn_mask,
    std::optional<double> scale, std::optional<double> softcap,
    bool need_lse) {
  static const char* who = "sdpa cpu flash";
  composite::check_softcap_dropout(softcap, dropout_p);
  const FlashDims dims = flash_check_shapes(query, key, value, dropout_p, who);
  const DType origin_dtype = query.dtype();
  const DType acc_dtype = origin_dtype == DType::Float64 ? DType::Float64
                                                         : DType::Float32;
  const FlashMask mask = flash_prepare_mask(attn_mask, origin_dtype, acc_dtype,
                                            dims.B, dims.H, dims.Tq, dims.Skv,
                                            who);
  if (flash_is_empty(dims)) {
    return {Tensor::zeros({dims.B, dims.H, dims.Tq, dims.D}, origin_dtype,
                          query.device()),
            need_lse ? Tensor::zeros({dims.B, dims.H, dims.Tq}, acc_dtype,
                                     query.device())
                     : Tensor()};
  }
  const double scale_val =
      scale.has_value() ? *scale
                        : 1.0 / std::sqrt(static_cast<double>(dims.D));

  Tensor out = Tensor::empty({dims.B, dims.H, dims.Tq, dims.D}, acc_dtype,
                             query.device());
  Tensor lse = need_lse ? Tensor::empty({dims.B, dims.H, dims.Tq}, acc_dtype,
                                        query.device())
                        : Tensor();
  if (acc_dtype == DType::Float64) {
    auto qv = flash_prepare_input<double>(query, acc_dtype, dims.Tq, dims.D);
    auto kv = flash_prepare_input<double>(key, acc_dtype, dims.Skv, dims.D);
    auto vv = flash_prepare_input<double>(value, acc_dtype, dims.Skv, dims.D);
    flash_forward<double>(qv, kv, vv, mask, out.data_ptr<double>(),
                          need_lse ? lse.data_ptr<double>() : nullptr, dims,
                          scale_val, is_causal, softcap);
  } else {
    auto qv = flash_prepare_input<float>(query, acc_dtype, dims.Tq, dims.D);
    auto kv = flash_prepare_input<float>(key, acc_dtype, dims.Skv, dims.D);
    auto vv = flash_prepare_input<float>(value, acc_dtype, dims.Skv, dims.D);
    flash_forward<float>(qv, kv, vv, mask, out.data_ptr<float>(),
                         need_lse ? lse.data_ptr<float>() : nullptr, dims,
                         static_cast<float>(scale_val), is_causal, softcap);
  }
  if (acc_dtype != origin_dtype) out = out.to(origin_dtype);
  return {std::move(out), std::move(lse)};
}

std::tuple<Tensor, Tensor> sdpa_flash_cpu_kernel(
    const Tensor& query, const Tensor& key, const Tensor& value,
    double dropout_p, bool is_causal, const std::optional<Tensor>& attn_mask,
    std::optional<double> scale, std::optional<double> softcap) {
  return sdpa_flash_cpu_impl(query, key, value, dropout_p, is_causal,
                             attn_mask, scale, softcap, /*need_lse=*/true);
}

// Replay partner of sdpa_flash_cpu_kernel: rebuilds the probabilities from
// the saved logsumexp and emits dQ/dK/dV in the shapes of Q/K/V.
std::tuple<Tensor, Tensor, Tensor> sdpa_flash_backward_cpu_kernel(
    const Tensor& grad_out, const Tensor& query, const Tensor& key,
    const Tensor& value, const Tensor& out, const Tensor& logsumexp,
    double dropout_p, bool is_causal, const std::optional<Tensor>& attn_mask,
    std::optional<double> scale, std::optional<double> softcap) {
  if (!grad_out.defined()) {
    return {Tensor(), Tensor(), Tensor()};
  }
  static const char* who = "sdpa cpu flash backward";
  composite::check_softcap_dropout(softcap, dropout_p);
  const FlashDims dims = flash_check_shapes(query, key, value, dropout_p, who);
  if (grad_out.dim() != 4 || grad_out.size(0) != dims.B ||
      grad_out.size(1) != dims.H || grad_out.size(2) != dims.Tq ||
      grad_out.size(3) != dims.D || out.dim() != 4 ||
      out.numel() != grad_out.numel() || logsumexp.dim() != 3 ||
      logsumexp.numel() != dims.B * dims.H * dims.Tq) {
    TP_THROW(ValueError, who,
             ": grad_out/out must be {B, H, Tq, D} and logsumexp {B, H, Tq}");
  }
  const DType origin_dtype = query.dtype();
  const DType acc_dtype = origin_dtype == DType::Float64 ? DType::Float64
                                                         : DType::Float32;
  const FlashMask mask = flash_prepare_mask(attn_mask, origin_dtype, acc_dtype,
                                            dims.B, dims.H, dims.Tq, dims.Skv,
                                            who);
  Tensor d_q = Tensor::zeros({dims.B, dims.H, dims.Tq, dims.D}, acc_dtype,
                             query.device());
  Tensor d_k = Tensor::zeros({dims.B, dims.Hkv, dims.Skv, dims.D}, acc_dtype,
                             query.device());
  Tensor d_v = Tensor::zeros({dims.B, dims.Hkv, dims.Skv, dims.D}, acc_dtype,
                             query.device());
  if (!flash_is_empty(dims)) {
    Tensor q = query.to(acc_dtype).contiguous();
    Tensor k = key.to(acc_dtype).contiguous();
    Tensor v = value.to(acc_dtype).contiguous();
    // A broadcast gradient (zero strides) is materialized before the matrix
    // products read it.
    Tensor go = grad_out.to(acc_dtype).contiguous();
    Tensor o = out.to(acc_dtype).contiguous();
    Tensor lse = logsumexp.to(acc_dtype).contiguous();
    const double scale_val =
        scale.has_value() ? *scale
                          : 1.0 / std::sqrt(static_cast<double>(dims.D));
    if (acc_dtype == DType::Float64) {
      flash_backward<double>(
          q.data_ptr<double>(), k.data_ptr<double>(), v.data_ptr<double>(),
          go.data_ptr<double>(), o.data_ptr<double>(), lse.data_ptr<double>(),
          mask, d_q.data_ptr<double>(), d_k.data_ptr<double>(),
          d_v.data_ptr<double>(), dims, scale_val, is_causal, softcap);
    } else {
      flash_backward<float>(
          q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
          go.data_ptr<float>(), o.data_ptr<float>(), lse.data_ptr<float>(),
          mask, d_q.data_ptr<float>(), d_k.data_ptr<float>(),
          d_v.data_ptr<float>(), dims, static_cast<float>(scale_val),
          is_causal, softcap);
    }
  }
  if (acc_dtype != origin_dtype) {
    d_q = d_q.to(origin_dtype);
    d_k = d_k.to(origin_dtype);
    d_v = d_v.to(origin_dtype);
  }
  return {std::move(d_q), std::move(d_k), std::move(d_v)};
}


// ---------------------------------------------------------------------------
// Layer 0 native CPU primitives for paged KV serving (SwiGLU, NeoX RoPE +
// KV cache scatter, paged decode attention, varlen paged prefill attention).
// Reuses flash_gemm<float>, flash_fast_exp_nonpos_f32_avx2, and
// parallel::parallel_for_balanced — zero standalone engine state.
// ---------------------------------------------------------------------------
namespace {

#if defined(TP_SDPA_SLEEF)
inline bool cpu_mega_has_f16c() {
  static const bool supported =
      __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
      __builtin_cpu_supports("f16c");
  return supported;
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256 mega_bf16_load8_f32(const uint16_t* p) {
  return _mm256_castsi256_ps(_mm256_slli_epi32(
      _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))),
      16));
}

__attribute__((target("avx2,fma"), always_inline))
static inline void mega_f32_store8_bf16(uint16_t* dst, __m256 v) {
  const __m256i u = _mm256_castps_si256(v);
  const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
  const __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
  const __m256i abs_u = _mm256_and_si256(u, _mm256_set1_epi32(0x7FFFFFFF));
  const __m256i is_nan = _mm256_cmpgt_epi32(abs_u, _mm256_set1_epi32(0x7F800000));
  const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(u, bias), 16);
  const __m256i nan_val = _mm256_or_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(0x0040));
  const __m256i out = _mm256_blendv_epi8(rounded, nan_val, is_nan);
  const __m128i lo = _mm256_castsi256_si128(out);
  const __m128i hi = _mm256_extracti128_si256(out, 1);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_packus_epi32(lo, hi));
}

__attribute__((target("avx2,fma"), noinline))
static void mega_bf16_to_f32_avx2(const uint16_t* __restrict__ src,
                                  float* __restrict__ dst, int64_t n) {
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(dst + i, mega_bf16_load8_f32(src + i));
  }
  for (; i < n; ++i) {
    dst[i] = float(reinterpret_cast<const BFloat16*>(src)[i]);
  }
}

__attribute__((target("avx2,fma"), noinline))
static void mega_f32_to_bf16_avx2(const float* __restrict__ src,
                                  uint16_t* __restrict__ dst, int64_t n) {
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    mega_f32_store8_bf16(dst + i, _mm256_loadu_ps(src + i));
  }
  for (; i < n; ++i) {
    reinterpret_cast<BFloat16*>(dst)[i] = BFloat16(src[i]);
  }
}

__attribute__((target("avx2,fma,f16c"), noinline))
static void mega_f16_to_f32_avx2(const uint16_t* __restrict__ src,
                                 float* __restrict__ dst, int64_t n) {
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(
        dst + i,
        _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
  }
  for (; i < n; ++i) {
    dst[i] = float(reinterpret_cast<const Half*>(src)[i]);
  }
}

__attribute__((target("avx2,fma,f16c"), noinline))
static void mega_f32_to_f16_avx2(const float* __restrict__ src,
                                 uint16_t* __restrict__ dst, int64_t n) {
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm_storeu_si128(
        reinterpret_cast<__m128i*>(dst + i),
        _mm256_cvtps_ph(_mm256_loadu_ps(src + i),
                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  }
  for (; i < n; ++i) {
    reinterpret_cast<Half*>(dst)[i] = Half(src[i]);
  }
}

__attribute__((target("avx2,fma"), noinline))
static float mega_dot_f32_avx2(const float* __restrict__ a,
                               const float* __restrict__ b, int64_t n) {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  int64_t i = 0;
  for (; i + 16 <= n; i += 16) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
  }
  __m256 acc = _mm256_add_ps(acc0, acc1);
  for (; i + 8 <= n; i += 8) {
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
  }
  __m128 lo = _mm256_castps256_ps128(acc);
  __m128 hi = _mm256_extractf128_ps(acc, 1);
  lo = _mm_add_ps(lo, hi);
  lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
  lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
  float s = _mm_cvtss_f32(lo);
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}

__attribute__((target("avx2,fma"), noinline))
static void mega_scale_f32_avx2(float* __restrict__ dst, float alpha, int64_t n) {
  const __m256 va = _mm256_set1_ps(alpha);
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), va));
  }
  for (; i < n; ++i) dst[i] *= alpha;
}

__attribute__((target("avx2,fma"), noinline))
static void mega_axpy_f32_avx2(float* __restrict__ dst, float alpha,
                               const float* __restrict__ src, int64_t n) {
  const __m256 va = _mm256_set1_ps(alpha);
  int64_t i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
    _mm256_storeu_ps(dst + i + 8, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i + 8), _mm256_loadu_ps(dst + i + 8)));
  }
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
  }
  for (; i < n; ++i) dst[i] += alpha * src[i];
}

__attribute__((target("avx2,fma"), noinline))
static void mega_exp_nonpos_inplace_avx2(float* __restrict__ x, int64_t n) {
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(x + i, flash_fast_exp_nonpos_f32_avx2(_mm256_loadu_ps(x + i)));
  }
  for (; i < n; ++i) x[i] = std::exp(x[i]);
}

__attribute__((target("avx2,fma"), noinline))
static void mega_swiglu_f32_row_avx2(const float* __restrict__ gate,
                                     const float* __restrict__ up,
                                     float* __restrict__ out, int64_t n) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 zero = _mm256_setzero_ps();
  const __m256 sign_mask = _mm256_set1_ps(-0.0f);
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 g = _mm256_loadu_ps(gate + i);
    const __m256 u = _mm256_loadu_ps(up + i);
    const __m256 neg_abs_g = _mm256_or_ps(g, sign_mask); // -|g| <= 0
    const __m256 e = flash_fast_exp_nonpos_f32_avx2(neg_abs_g);
    const __m256 is_neg = _mm256_cmp_ps(g, zero, _CMP_LT_OQ);
    const __m256 num = _mm256_blendv_ps(one, e, is_neg);
    const __m256 sig = _mm256_div_ps(num, _mm256_add_ps(one, e));
    _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(g, sig), u));
  }
  for (; i < n; ++i) {
    const float g = gate[i];
    out[i] = (g / (1.0f + std::exp(-g))) * up[i];
  }
}

__attribute__((target("avx2,fma"), noinline))
static void mega_swiglu_bf16_row_avx2(const uint16_t* __restrict__ gate,
                                      const uint16_t* __restrict__ up,
                                      uint16_t* __restrict__ out, int64_t n) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 zero = _mm256_setzero_ps();
  const __m256 sign_mask = _mm256_set1_ps(-0.0f);
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 g = mega_bf16_load8_f32(gate + i);
    const __m256 u = mega_bf16_load8_f32(up + i);
    const __m256 neg_abs_g = _mm256_or_ps(g, sign_mask);
    const __m256 e = flash_fast_exp_nonpos_f32_avx2(neg_abs_g);
    const __m256 is_neg = _mm256_cmp_ps(g, zero, _CMP_LT_OQ);
    const __m256 num = _mm256_blendv_ps(one, e, is_neg);
    const __m256 sig = _mm256_div_ps(num, _mm256_add_ps(one, e));
    mega_f32_store8_bf16(out + i, _mm256_mul_ps(_mm256_mul_ps(g, sig), u));
  }
  for (; i < n; ++i) {
    const float g = float(reinterpret_cast<const BFloat16*>(gate)[i]);
    const float u = float(reinterpret_cast<const BFloat16*>(up)[i]);
    reinterpret_cast<BFloat16*>(out)[i] = BFloat16((g / (1.0f + std::exp(-g))) * u);
  }
}

__attribute__((target("avx2,fma"), noinline))
static void mega_rope_neox_f32_avx2(const float* __restrict__ src,
                                    const float* __restrict__ c,
                                    const float* __restrict__ s,
                                    float* __restrict__ dst, int64_t half) {
  int64_t j = 0;
  for (; j + 8 <= half; j += 8) {
    const __m256 x1 = _mm256_loadu_ps(src + j);
    const __m256 x2 = _mm256_loadu_ps(src + half + j);
    const __m256 vc = _mm256_loadu_ps(c + j);
    const __m256 vs = _mm256_loadu_ps(s + j);
    _mm256_storeu_ps(dst + j, _mm256_fnmadd_ps(x2, vs, _mm256_mul_ps(x1, vc)));
    _mm256_storeu_ps(dst + half + j, _mm256_fmadd_ps(x1, vs, _mm256_mul_ps(x2, vc)));
  }
  for (; j < half; ++j) {
    const float x1 = src[j], x2 = src[half + j];
    dst[j] = x1 * c[j] - x2 * s[j];
    dst[half + j] = x2 * c[j] + x1 * s[j];
  }
}

__attribute__((target("avx2,fma"), noinline))
static void mega_rope_neox_bf16_avx2(const uint16_t* __restrict__ src,
                                     const float* __restrict__ c,
                                     const float* __restrict__ s,
                                     uint16_t* __restrict__ dst, int64_t half) {
  int64_t j = 0;
  for (; j + 8 <= half; j += 8) {
    const __m256 x1 = mega_bf16_load8_f32(src + j);
    const __m256 x2 = mega_bf16_load8_f32(src + half + j);
    const __m256 vc = _mm256_loadu_ps(c + j);
    const __m256 vs = _mm256_loadu_ps(s + j);
    mega_f32_store8_bf16(dst + j, _mm256_fnmadd_ps(x2, vs, _mm256_mul_ps(x1, vc)));
    mega_f32_store8_bf16(dst + half + j, _mm256_fmadd_ps(x1, vs, _mm256_mul_ps(x2, vc)));
  }
  for (; j < half; ++j) {
    const float x1 = float(reinterpret_cast<const BFloat16*>(src)[j]);
    const float x2 = float(reinterpret_cast<const BFloat16*>(src)[half + j]);
    reinterpret_cast<BFloat16*>(dst)[j] = BFloat16(x1 * c[j] - x2 * s[j]);
    reinterpret_cast<BFloat16*>(dst)[half + j] = BFloat16(x2 * c[j] + x1 * s[j]);
  }
}

__attribute__((target("avx2,fma"), always_inline))
static inline float mega_hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
  lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
  return _mm_cvtss_f32(lo);
}

// Fused zero-overhead AVX2+FMA paged decode loop for BF16/FP32 KV caches.
// Processes all pages for 1..4 query heads sharing one KV head in a single call.
template <bool IsBF16>
__attribute__((target("avx2,fma"), noinline))
static void mega_paged_decode_pages_avx2(
    const float* __restrict__ q_f32,
    const void* __restrict__ k_base,
    const void* __restrict__ v_base,
    const int64_t* __restrict__ page_blks,
    int64_t n_pages, int64_t seq_len, int64_t page_size,
    int64_t Hkv, int64_t hkv, int64_t D, int64_t Dv,
    int64_t g_chunk, float fscale, float* __restrict__ acc) {
  constexpr int64_t kTile = 32;
  alignas(32) float scores[4][kTile];
  float m_val[4] = {
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity()};
  float l_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  std::memset(acc, 0, static_cast<size_t>(g_chunk * Dv) * sizeof(float));

  const int64_t k_slot_stride = Hkv * D;
  const int64_t v_slot_stride = Hkv * Dv;
  const int64_t k_head_off = hkv * D;
  const int64_t v_head_off = hkv * Dv;

  for (int64_t p = 0; p < n_pages; ++p) {
    const int64_t blk = page_blks[p];
    const int64_t page_tokens = std::min<int64_t>(page_size, seq_len - p * page_size);
    for (int64_t off = 0; off < page_tokens; off += kTile) {
      const int64_t tlen = std::min<int64_t>(kTile, page_tokens - off);
      // 1. Q @ K^T: convert each K vector in-register once, dot against all g_chunk Q heads.
      for (int64_t t = 0; t < tlen; ++t) {
        const int64_t slot = blk * page_size + off + t;
        const int64_t koff = slot * k_slot_stride + k_head_off;
        if (t + 2 < tlen) {
          const int64_t pslot = (blk * page_size + off + t + 2) * k_slot_stride + k_head_off;
          if constexpr (IsBF16) {
            _mm_prefetch(reinterpret_cast<const char*>(static_cast<const uint16_t*>(k_base) + pslot), _MM_HINT_T0);
          } else {
            _mm_prefetch(reinterpret_cast<const char*>(static_cast<const float*>(k_base) + pslot), _MM_HINT_T0);
          }
        }
        __m256 dotv[4];
        for (int64_t g = 0; g < g_chunk; ++g) dotv[g] = _mm256_setzero_ps();
        int64_t d = 0;
        if constexpr (IsBF16) {
          const uint16_t* kp = static_cast<const uint16_t*>(k_base) + koff;
          for (; d + 8 <= D; d += 8) {
            const __m256 kv = mega_bf16_load8_f32(kp + d);
            for (int64_t g = 0; g < g_chunk; ++g) {
              dotv[g] = _mm256_fmadd_ps(_mm256_loadu_ps(q_f32 + g * D + d), kv, dotv[g]);
            }
          }
          for (int64_t g = 0; g < g_chunk; ++g) {
            float s = mega_hsum256(dotv[g]);
            for (int64_t dd = d; dd < D; ++dd) {
              s += q_f32[g * D + dd] * float(reinterpret_cast<const BFloat16*>(kp)[dd]);
            }
            scores[g][t] = s * fscale;
          }
        } else {
          const float* kp = static_cast<const float*>(k_base) + koff;
          for (; d + 8 <= D; d += 8) {
            const __m256 kv = _mm256_loadu_ps(kp + d);
            for (int64_t g = 0; g < g_chunk; ++g) {
              dotv[g] = _mm256_fmadd_ps(_mm256_loadu_ps(q_f32 + g * D + d), kv, dotv[g]);
            }
          }
          for (int64_t g = 0; g < g_chunk; ++g) {
            float s = mega_hsum256(dotv[g]);
            for (int64_t dd = d; dd < D; ++dd) s += q_f32[g * D + dd] * kp[dd];
            scores[g][t] = s * fscale;
          }
        }
      }

      // 2. Online softmax update once per tile.
      for (int64_t g = 0; g < g_chunk; ++g) {
        float* sc = scores[g];
        float tmax = sc[0];
        for (int64_t t = 1; t < tlen; ++t) {
          if (sc[t] > tmax) tmax = sc[t];
        }
        const float new_m = (tmax > m_val[g]) ? tmax : m_val[g];
        if (m_val[g] > -std::numeric_limits<float>::infinity() && new_m > m_val[g]) {
          const float alpha = std::exp(m_val[g] - new_m);
          l_val[g] *= alpha;
          const __m256 va = _mm256_set1_ps(alpha);
          float* ag = acc + g * Dv;
          int64_t d = 0;
          for (; d + 8 <= Dv; d += 8) {
            _mm256_storeu_ps(ag + d, _mm256_mul_ps(_mm256_loadu_ps(ag + d), va));
          }
          for (; d < Dv; ++d) ag[d] *= alpha;
        }
        m_val[g] = new_m;
        const __m256 vnm = _mm256_set1_ps(new_m);
        int64_t t = 0;
        for (; t + 8 <= tlen; t += 8) {
          const __m256 e = flash_fast_exp_nonpos_f32_avx2(_mm256_sub_ps(_mm256_loadu_ps(sc + t), vnm));
          _mm256_storeu_ps(sc + t, e);
        }
        for (; t < tlen; ++t) sc[t] = std::exp(sc[t] - new_m);
        float sum = 0.0f;
        for (t = 0; t < tlen; ++t) sum += sc[t];
        l_val[g] += sum;
      }

      // 3. P @ V: convert each V vector in-register once, FMA into all g_chunk accumulators.
      for (int64_t t = 0; t < tlen; ++t) {
        const int64_t slot = blk * page_size + off + t;
        const int64_t voff = slot * v_slot_stride + v_head_off;
        if (t + 2 < tlen) {
          const int64_t pslot = (blk * page_size + off + t + 2) * v_slot_stride + v_head_off;
          if constexpr (IsBF16) {
            _mm_prefetch(reinterpret_cast<const char*>(static_cast<const uint16_t*>(v_base) + pslot), _MM_HINT_T0);
          } else {
            _mm_prefetch(reinterpret_cast<const char*>(static_cast<const float*>(v_base) + pslot), _MM_HINT_T0);
          }
        }
        __m256 vw[4];
        for (int64_t g = 0; g < g_chunk; ++g) vw[g] = _mm256_set1_ps(scores[g][t]);
        int64_t d = 0;
        if constexpr (IsBF16) {
          const uint16_t* vp = static_cast<const uint16_t*>(v_base) + voff;
          for (; d + 8 <= Dv; d += 8) {
            const __m256 vv = mega_bf16_load8_f32(vp + d);
            for (int64_t g = 0; g < g_chunk; ++g) {
              float* ag = acc + g * Dv + d;
              _mm256_storeu_ps(ag, _mm256_fmadd_ps(vw[g], vv, _mm256_loadu_ps(ag)));
            }
          }
          for (; d < Dv; ++d) {
            const float vv = float(reinterpret_cast<const BFloat16*>(vp)[d]);
            for (int64_t g = 0; g < g_chunk; ++g) acc[g * Dv + d] += scores[g][t] * vv;
          }
        } else {
          const float* vp = static_cast<const float*>(v_base) + voff;
          for (; d + 8 <= Dv; d += 8) {
            const __m256 vv = _mm256_loadu_ps(vp + d);
            for (int64_t g = 0; g < g_chunk; ++g) {
              float* ag = acc + g * Dv + d;
              _mm256_storeu_ps(ag, _mm256_fmadd_ps(vw[g], vv, _mm256_loadu_ps(ag)));
            }
          }
          for (; d < Dv; ++d) {
            const float vv = vp[d];
            for (int64_t g = 0; g < g_chunk; ++g) acc[g * Dv + d] += scores[g][t] * vv;
          }
        }
      }
    }
  }

  // Final normalize by 1 / l_val[g]
  for (int64_t g = 0; g < g_chunk; ++g) {
    const float inv = (l_val[g] > 0.0f) ? (1.0f / l_val[g]) : 0.0f;
    const __m256 vinv = _mm256_set1_ps(inv);
    float* ag = acc + g * Dv;
    int64_t d = 0;
    for (; d + 8 <= Dv; d += 8) {
      _mm256_storeu_ps(ag + d, _mm256_mul_ps(_mm256_loadu_ps(ag + d), vinv));
    }
    for (; d < Dv; ++d) ag[d] *= inv;
  }
}
#elif defined(__aarch64__)
static inline float32x4_t mega_neon_bf16_load4_f32(const uint16_t* p) {
  return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(p)), 16));
}

static inline void mega_neon_f32_store4_bf16(uint16_t* dst, float32x4_t v) {
  const uint32x4_t u = vreinterpretq_u32_f32(v);
  const uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1));
  const uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7FFF), lsb);
  const uint32x4_t abs_u = vandq_u32(u, vdupq_n_u32(0x7FFFFFFF));
  const uint32x4_t is_nan = vcgtq_u32(abs_u, vdupq_n_u32(0x7F800000));
  const uint32x4_t rounded = vshrq_n_u32(vaddq_u32(u, bias), 16);
  const uint32x4_t nan_val = vorrq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(0x0040));
  vst1_u16(dst, vmovn_u32(vbslq_u32(is_nan, nan_val, rounded)));
}

static inline float32x4_t mega_fast_exp_nonpos_f32_neon(float32x4_t x) {
  const float32x4_t c1 = vdupq_n_f32(0.999999701f);
  const float32x4_t c2 = vdupq_n_f32(0.499991506f);
  const float32x4_t c3 = vdupq_n_f32(0.166676521f);
  const float32x4_t c4 = vdupq_n_f32(0.0418978221f);
  const float32x4_t c5 = vdupq_n_f32(0.00828929059f);
  const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
  const float32x4_t ln2 = vdupq_n_f32(0.6931471805599453f);
  const float32x4_t ln_min = vdupq_n_f32(-87.33654475f);
  const float32x4_t half = vdupq_n_f32(0.5f);
  const float32x4_t one = vdupq_n_f32(1.0f);
  const float32x4_t two = vdupq_n_f32(2.0f);
  const float32x4_t zero = vdupq_n_f32(0.0f);
  const int32x4_t bias = vdupq_n_s32(127);

  const uint32x4_t underflow = vcltq_f32(x, ln_min);
  const float32x4_t xc = vmaxq_f32(x, ln_min);
  const float32x4_t fx = vrndmq_f32(vfmaq_f32(half, xc, log2e));
  const float32x4_t r = vfmsq_f32(xc, fx, ln2);
  float32x4_t poly = vfmaq_f32(c4, r, c5);
  poly = vfmaq_f32(c3, r, poly);
  poly = vfmaq_f32(c2, r, poly);
  poly = vfmaq_f32(c1, r, poly);
  poly = vfmaq_f32(one, r, poly);
  const int32x4_t exp_i = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(vsubq_f32(fx, one)), bias), 23);
  const float32x4_t scale = vbslq_f32(underflow, zero, vreinterpretq_f32_s32(exp_i));
  return vmulq_f32(vmulq_f32(poly, scale), two);
}

static void mega_bf16_to_f32_neon(const uint16_t* __restrict__ src,
                                  float* __restrict__ dst, int64_t n) {
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, mega_neon_bf16_load4_f32(src + i));
  for (; i < n; ++i) dst[i] = float(reinterpret_cast<const BFloat16*>(src)[i]);
}

static void mega_f32_to_bf16_neon(const float* __restrict__ src,
                                  uint16_t* __restrict__ dst, int64_t n) {
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) mega_neon_f32_store4_bf16(dst + i, vld1q_f32(src + i));
  for (; i < n; ++i) reinterpret_cast<BFloat16*>(dst)[i] = BFloat16(src[i]);
}

static void mega_f16_to_f32_neon(const uint16_t* __restrict__ src,
                                 float* __restrict__ dst, int64_t n) {
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + i))));
  }
  for (; i < n; ++i) dst[i] = float(reinterpret_cast<const Half*>(src)[i]);
}

static void mega_f32_to_f16_neon(const float* __restrict__ src,
                                 uint16_t* __restrict__ dst, int64_t n) {
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    vst1_u16(dst + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i))));
  }
  for (; i < n; ++i) reinterpret_cast<Half*>(dst)[i] = Half(src[i]);
}

static void mega_scale_f32_neon(float* __restrict__ dst, float alpha, int64_t n) {
  const float32x4_t va = vdupq_n_f32(alpha);
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), va));
  for (; i < n; ++i) dst[i] *= alpha;
}

static void mega_exp_nonpos_inplace_neon(float* __restrict__ x, int64_t n) {
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) vst1q_f32(x + i, mega_fast_exp_nonpos_f32_neon(vld1q_f32(x + i)));
  for (; i < n; ++i) x[i] = std::exp(x[i]);
}

static inline float32x4_t mega_rcp_f32_neon(float32x4_t d) {
  float32x4_t r = vrecpeq_f32(d);
  r = vmulq_f32(r, vrecpsq_f32(d, r));
  r = vmulq_f32(r, vrecpsq_f32(d, r));
  return r;
}

static void mega_swiglu_f32_row_neon(const float* __restrict__ gate,
                                     const float* __restrict__ up,
                                     float* __restrict__ out, int64_t n) {
  const float32x4_t one = vdupq_n_f32(1.0f);
  const float32x4_t zero = vdupq_n_f32(0.0f);
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const float32x4_t g0 = vld1q_f32(gate + i);
    const float32x4_t g1 = vld1q_f32(gate + i + 4);
    const float32x4_t u0 = vld1q_f32(up + i);
    const float32x4_t u1 = vld1q_f32(up + i + 4);
    const float32x4_t e0 = mega_fast_exp_nonpos_f32_neon(vnegq_f32(vabsq_f32(g0)));
    const float32x4_t e1 = mega_fast_exp_nonpos_f32_neon(vnegq_f32(vabsq_f32(g1)));
    const float32x4_t num0 = vbslq_f32(vcltq_f32(g0, zero), e0, one);
    const float32x4_t num1 = vbslq_f32(vcltq_f32(g1, zero), e1, one);
    const float32x4_t sig0 = vmulq_f32(num0, mega_rcp_f32_neon(vaddq_f32(one, e0)));
    const float32x4_t sig1 = vmulq_f32(num1, mega_rcp_f32_neon(vaddq_f32(one, e1)));
    vst1q_f32(out + i,     vmulq_f32(vmulq_f32(g0, sig0), u0));
    vst1q_f32(out + i + 4, vmulq_f32(vmulq_f32(g1, sig1), u1));
  }
  for (; i + 4 <= n; i += 4) {
    const float32x4_t g = vld1q_f32(gate + i);
    const float32x4_t u = vld1q_f32(up + i);
    const float32x4_t e = mega_fast_exp_nonpos_f32_neon(vnegq_f32(vabsq_f32(g)));
    const float32x4_t num = vbslq_f32(vcltq_f32(g, zero), e, one);
    const float32x4_t sig = vmulq_f32(num, mega_rcp_f32_neon(vaddq_f32(one, e)));
    vst1q_f32(out + i, vmulq_f32(vmulq_f32(g, sig), u));
  }
  for (; i < n; ++i) {
    const float g = gate[i];
    out[i] = (g / (1.0f + std::exp(-g))) * up[i];
  }
}

static inline float32x4_t mega_rcp_f32_neon_fast(float32x4_t d) {
  float32x4_t r = vrecpeq_f32(d);
  r = vmulq_f32(r, vrecpsq_f32(d, r));
  return r;
}

static void mega_swiglu_bf16_row_neon(const uint16_t* __restrict__ gate,
                                      const uint16_t* __restrict__ up,
                                      uint16_t* __restrict__ out, int64_t n) {
  const float32x4_t one = vdupq_n_f32(1.0f);
  const float32x4_t zero = vdupq_n_f32(0.0f);
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const uint16x8_t gr = vld1q_u16(gate + i);
    const uint16x8_t ur = vld1q_u16(up + i);
    const float32x4_t g0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(gr)), 16));
    const float32x4_t g1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(gr)), 16));
    const float32x4_t u0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(ur)), 16));
    const float32x4_t u1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(ur)), 16));
    const float32x4_t e0 = mega_fast_exp_nonpos_f32_neon(vnegq_f32(vabsq_f32(g0)));
    const float32x4_t e1 = mega_fast_exp_nonpos_f32_neon(vnegq_f32(vabsq_f32(g1)));
    const float32x4_t num0 = vbslq_f32(vcltq_f32(g0, zero), e0, one);
    const float32x4_t num1 = vbslq_f32(vcltq_f32(g1, zero), e1, one);
    const float32x4_t sig0 = vmulq_f32(num0, mega_rcp_f32_neon_fast(vaddq_f32(one, e0)));
    const float32x4_t sig1 = vmulq_f32(num1, mega_rcp_f32_neon_fast(vaddq_f32(one, e1)));
    const uint32x4_t r0 = vreinterpretq_u32_f32(vmulq_f32(vmulq_f32(g0, sig0), u0));
    const uint32x4_t r1 = vreinterpretq_u32_f32(vmulq_f32(vmulq_f32(g1, sig1), u1));
    vst1q_u16(out + i, vcombine_u16(vshrn_n_u32(r0, 16), vshrn_n_u32(r1, 16)));
  }
  for (; i + 4 <= n; i += 4) {
    const float32x4_t g = mega_neon_bf16_load4_f32(gate + i);
    const float32x4_t u = mega_neon_bf16_load4_f32(up + i);
    const float32x4_t e = mega_fast_exp_nonpos_f32_neon(vnegq_f32(vabsq_f32(g)));
    const float32x4_t num = vbslq_f32(vcltq_f32(g, zero), e, one);
    const float32x4_t sig = vmulq_f32(num, mega_rcp_f32_neon_fast(vaddq_f32(one, e)));
    mega_neon_f32_store4_bf16(out + i, vmulq_f32(vmulq_f32(g, sig), u));
  }
  for (; i < n; ++i) {
    const float g = float(reinterpret_cast<const BFloat16*>(gate)[i]);
    const float u = float(reinterpret_cast<const BFloat16*>(up)[i]);
    reinterpret_cast<BFloat16*>(out)[i] = BFloat16((g / (1.0f + std::exp(-g))) * u);
  }
}

static void mega_rope_neox_f32_neon(const float* __restrict__ src,
                                    const float* __restrict__ c,
                                    const float* __restrict__ s,
                                    float* __restrict__ dst, int64_t half) {
  int64_t j = 0;
  for (; j + 4 <= half; j += 4) {
    const float32x4_t x1 = vld1q_f32(src + j);
    const float32x4_t x2 = vld1q_f32(src + half + j);
    const float32x4_t vc = vld1q_f32(c + j);
    const float32x4_t vs = vld1q_f32(s + j);
    vst1q_f32(dst + j, vfmsq_f32(vmulq_f32(x1, vc), x2, vs));
    vst1q_f32(dst + half + j, vfmaq_f32(vmulq_f32(x2, vc), x1, vs));
  }
  for (; j < half; ++j) {
    const float x1 = src[j], x2 = src[half + j];
    dst[j] = x1 * c[j] - x2 * s[j];
    dst[half + j] = x2 * c[j] + x1 * s[j];
  }
}

static void mega_rope_neox_bf16_neon(const uint16_t* __restrict__ src,
                                     const float* __restrict__ c,
                                     const float* __restrict__ s,
                                     uint16_t* __restrict__ dst, int64_t half) {
  int64_t j = 0;
  for (; j + 4 <= half; j += 4) {
    const float32x4_t x1 = mega_neon_bf16_load4_f32(src + j);
    const float32x4_t x2 = mega_neon_bf16_load4_f32(src + half + j);
    const float32x4_t vc = vld1q_f32(c + j);
    const float32x4_t vs = vld1q_f32(s + j);
    mega_neon_f32_store4_bf16(dst + j, vfmsq_f32(vmulq_f32(x1, vc), x2, vs));
    mega_neon_f32_store4_bf16(dst + half + j, vfmaq_f32(vmulq_f32(x2, vc), x1, vs));
  }
  for (; j < half; ++j) {
    const float x1 = float(reinterpret_cast<const BFloat16*>(src)[j]);
    const float x2 = float(reinterpret_cast<const BFloat16*>(src)[half + j]);
    reinterpret_cast<BFloat16*>(dst)[j] = BFloat16(x1 * c[j] - x2 * s[j]);
    reinterpret_cast<BFloat16*>(dst)[half + j] = BFloat16(x2 * c[j] + x1 * s[j]);
  }
}

template <bool IsBF16, int G>
static void mega_paged_decode_pages_neon_fixed(
    const float* __restrict__ q_f32,
    const void* __restrict__ k_base,
    const void* __restrict__ v_base,
    const int64_t* __restrict__ page_blks,
    int64_t n_pages, int64_t seq_len, int64_t page_size,
    int64_t Hkv, int64_t hkv, int64_t D, int64_t Dv,
    float fscale, float* __restrict__ acc) {
  constexpr int64_t kTile = 32;
  alignas(16) float scores[G][kTile];
  float m_val[G];
  float l_val[G];
  for (int g = 0; g < G; ++g) {
    m_val[g] = -std::numeric_limits<float>::infinity();
    l_val[g] = 0.0f;
  }
  std::memset(acc, 0, static_cast<size_t>(G * Dv) * sizeof(float));

  const int64_t k_slot_stride = Hkv * D;
  const int64_t v_slot_stride = Hkv * Dv;
  const int64_t k_head_off = hkv * D;
  const int64_t v_head_off = hkv * Dv;

  for (int64_t p = 0; p < n_pages; ++p) {
    const int64_t blk = page_blks[p];
    const int64_t page_tokens = std::min<int64_t>(page_size, seq_len - p * page_size);
    for (int64_t off = 0; off < page_tokens; off += kTile) {
      const int64_t tlen = std::min<int64_t>(kTile, page_tokens - off);
      for (int64_t t = 0; t < tlen; ++t) {
        const int64_t slot = blk * page_size + off + t;
        const int64_t koff = slot * k_slot_stride + k_head_off;
        if (t + 2 < tlen) {
          const int64_t pkoff = (blk * page_size + off + t + 2) * k_slot_stride + k_head_off;
          if constexpr (IsBF16) __builtin_prefetch(static_cast<const uint16_t*>(k_base) + pkoff, 0, 1);
          else __builtin_prefetch(static_cast<const float*>(k_base) + pkoff, 0, 1);
        }
        float32x4_t dot0[G], dot1[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
          dot0[g] = vdupq_n_f32(0.0f);
          dot1[g] = vdupq_n_f32(0.0f);
        }
        int64_t d = 0;
        if constexpr (IsBF16) {
          const uint16_t* kp = static_cast<const uint16_t*>(k_base) + koff;
          for (; d + 8 <= D; d += 8) {
            const uint16x8_t raw = vld1q_u16(kp + d);
            const float32x4_t k0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(raw)), 16));
            const float32x4_t k1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(raw)), 16));
            #pragma unroll
            for (int g = 0; g < G; ++g) {
              dot0[g] = vfmaq_f32(dot0[g], vld1q_f32(q_f32 + g * D + d), k0);
              dot1[g] = vfmaq_f32(dot1[g], vld1q_f32(q_f32 + g * D + d + 4), k1);
            }
          }
          #pragma unroll
          for (int g = 0; g < G; ++g) {
            float s = vaddvq_f32(vaddq_f32(dot0[g], dot1[g]));
            for (int64_t dd = d; dd < D; ++dd) {
              s += q_f32[g * D + dd] * float(reinterpret_cast<const BFloat16*>(kp)[dd]);
            }
            scores[g][t] = s * fscale;
          }
        } else {
          const float* kp = static_cast<const float*>(k_base) + koff;
          for (; d + 8 <= D; d += 8) {
            const float32x4_t k0 = vld1q_f32(kp + d);
            const float32x4_t k1 = vld1q_f32(kp + d + 4);
            #pragma unroll
            for (int g = 0; g < G; ++g) {
              dot0[g] = vfmaq_f32(dot0[g], vld1q_f32(q_f32 + g * D + d), k0);
              dot1[g] = vfmaq_f32(dot1[g], vld1q_f32(q_f32 + g * D + d + 4), k1);
            }
          }
          #pragma unroll
          for (int g = 0; g < G; ++g) {
            float s = vaddvq_f32(vaddq_f32(dot0[g], dot1[g]));
            for (int64_t dd = d; dd < D; ++dd) s += q_f32[g * D + dd] * kp[dd];
            scores[g][t] = s * fscale;
          }
        }
      }

      #pragma unroll
      for (int g = 0; g < G; ++g) {
        float* sc = scores[g];
        float tmax = sc[0];
        for (int64_t t = 1; t < tlen; ++t) {
          if (sc[t] > tmax) tmax = sc[t];
        }
        const float new_m = (tmax > m_val[g]) ? tmax : m_val[g];
        if (m_val[g] > -std::numeric_limits<float>::infinity() && new_m > m_val[g]) {
          const float alpha = std::exp(m_val[g] - new_m);
          l_val[g] *= alpha;
          mega_scale_f32_neon(acc + g * Dv, alpha, Dv);
        }
        m_val[g] = new_m;
        const float32x4_t vnm = vdupq_n_f32(new_m);
        int64_t t = 0;
        for (; t + 4 <= tlen; t += 4) {
          vst1q_f32(sc + t, mega_fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(sc + t), vnm)));
        }
        for (; t < tlen; ++t) sc[t] = std::exp(sc[t] - new_m);
        float sum = 0.0f;
        for (t = 0; t < tlen; ++t) sum += sc[t];
        l_val[g] += sum;
      }

      for (int64_t t = 0; t < tlen; ++t) {
        const int64_t slot = blk * page_size + off + t;
        const int64_t voff = slot * v_slot_stride + v_head_off;
        if (t + 2 < tlen) {
          const int64_t pvoff = (blk * page_size + off + t + 2) * v_slot_stride + v_head_off;
          if constexpr (IsBF16) __builtin_prefetch(static_cast<const uint16_t*>(v_base) + pvoff, 0, 1);
          else __builtin_prefetch(static_cast<const float*>(v_base) + pvoff, 0, 1);
        }
        int64_t d = 0;
        if constexpr (IsBF16) {
          const uint16_t* vp = static_cast<const uint16_t*>(v_base) + voff;
          for (; d + 8 <= Dv; d += 8) {
            const uint16x8_t raw = vld1q_u16(vp + d);
            const float32x4_t v0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(raw)), 16));
            const float32x4_t v1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(raw)), 16));
            #pragma unroll
            for (int g = 0; g < G; ++g) {
              const float wg = scores[g][t];
              float* ag = acc + g * Dv + d;
              vst1q_f32(ag,     vfmaq_n_f32(vld1q_f32(ag),     v0, wg));
              vst1q_f32(ag + 4, vfmaq_n_f32(vld1q_f32(ag + 4), v1, wg));
            }
          }
          for (; d < Dv; ++d) {
            const float vv = float(reinterpret_cast<const BFloat16*>(vp)[d]);
            #pragma unroll
            for (int g = 0; g < G; ++g) acc[g * Dv + d] += scores[g][t] * vv;
          }
        } else {
          const float* vp = static_cast<const float*>(v_base) + voff;
          for (; d + 8 <= Dv; d += 8) {
            const float32x4_t v0 = vld1q_f32(vp + d);
            const float32x4_t v1 = vld1q_f32(vp + d + 4);
            #pragma unroll
            for (int g = 0; g < G; ++g) {
              const float wg = scores[g][t];
              float* ag = acc + g * Dv + d;
              vst1q_f32(ag,     vfmaq_n_f32(vld1q_f32(ag),     v0, wg));
              vst1q_f32(ag + 4, vfmaq_n_f32(vld1q_f32(ag + 4), v1, wg));
            }
          }
          for (; d < Dv; ++d) {
            const float vv = vp[d];
            #pragma unroll
            for (int g = 0; g < G; ++g) acc[g * Dv + d] += scores[g][t] * vv;
          }
        }
      }
    }
  }

  #pragma unroll
  for (int g = 0; g < G; ++g) {
    const float inv = (l_val[g] > 0.0f) ? (1.0f / l_val[g]) : 0.0f;
    mega_scale_f32_neon(acc + g * Dv, inv, Dv);
  }
}

template <bool IsBF16>
static void mega_paged_decode_pages_neon(
    const float* __restrict__ q_f32,
    const void* __restrict__ k_base,
    const void* __restrict__ v_base,
    const int64_t* __restrict__ page_blks,
    int64_t n_pages, int64_t seq_len, int64_t page_size,
    int64_t Hkv, int64_t hkv, int64_t D, int64_t Dv,
    int64_t g_chunk, float fscale, float* __restrict__ acc) {
  if (g_chunk == 4) {
    mega_paged_decode_pages_neon_fixed<IsBF16, 4>(q_f32, k_base, v_base, page_blks, n_pages, seq_len, page_size, Hkv, hkv, D, Dv, fscale, acc);
  } else if (g_chunk == 2) {
    mega_paged_decode_pages_neon_fixed<IsBF16, 2>(q_f32, k_base, v_base, page_blks, n_pages, seq_len, page_size, Hkv, hkv, D, Dv, fscale, acc);
  } else if (g_chunk == 3) {
    mega_paged_decode_pages_neon_fixed<IsBF16, 3>(q_f32, k_base, v_base, page_blks, n_pages, seq_len, page_size, Hkv, hkv, D, Dv, fscale, acc);
  } else {
    mega_paged_decode_pages_neon_fixed<IsBF16, 1>(q_f32, k_base, v_base, page_blks, n_pages, seq_len, page_size, Hkv, hkv, D, Dv, fscale, acc);
  }
}
#endif

static inline void mega_load_to_f32(const void* src, DType dt, float* dst, int64_t n) {
  if (dt == DType::Float32) {
    std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
    return;
  }
  if (dt == DType::BFloat16) {
#if defined(TP_SDPA_SLEEF)
    if (flash_has_avx2_fma()) {
      mega_bf16_to_f32_avx2(static_cast<const uint16_t*>(src), dst, n);
      return;
    }
#elif defined(__aarch64__)
    mega_bf16_to_f32_neon(static_cast<const uint16_t*>(src), dst, n);
    return;
#endif
    const auto* p = static_cast<const BFloat16*>(src);
    for (int64_t i = 0; i < n; ++i) dst[i] = float(p[i]);
    return;
  }
  if (dt == DType::Float16) {
#if defined(TP_SDPA_SLEEF)
    if (cpu_mega_has_f16c()) {
      mega_f16_to_f32_avx2(static_cast<const uint16_t*>(src), dst, n);
      return;
    }
#elif defined(__aarch64__)
    mega_f16_to_f32_neon(static_cast<const uint16_t*>(src), dst, n);
    return;
#endif
    const auto* p = static_cast<const Half*>(src);
    for (int64_t i = 0; i < n; ++i) dst[i] = float(p[i]);
    return;
  }
  TP_THROW(NotImplementedError, "cpu mega op: unsupported dtype");
}

static inline void mega_store_from_f32(const float* src, void* dst, DType dt, int64_t n) {
  if (dt == DType::Float32) {
    std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
    return;
  }
  if (dt == DType::BFloat16) {
#if defined(TP_SDPA_SLEEF)
    if (flash_has_avx2_fma()) {
      mega_f32_to_bf16_avx2(src, static_cast<uint16_t*>(dst), n);
      return;
    }
#elif defined(__aarch64__)
    mega_f32_to_bf16_neon(src, static_cast<uint16_t*>(dst), n);
    return;
#endif
    auto* p = static_cast<BFloat16*>(dst);
    for (int64_t i = 0; i < n; ++i) p[i] = BFloat16(src[i]);
    return;
  }
  if (dt == DType::Float16) {
#if defined(TP_SDPA_SLEEF)
    if (cpu_mega_has_f16c()) {
      mega_f32_to_f16_avx2(src, static_cast<uint16_t*>(dst), n);
      return;
    }
#elif defined(__aarch64__)
    mega_f32_to_f16_neon(src, static_cast<uint16_t*>(dst), n);
    return;
#endif
    auto* p = static_cast<Half*>(dst);
    for (int64_t i = 0; i < n; ++i) p[i] = Half(src[i]);
    return;
  }
  TP_THROW(NotImplementedError, "cpu mega op: unsupported dtype");
}

static inline int64_t read_index_elem(const Tensor& t, int64_t idx) {
  if (t.dtype() == DType::Int64) return t.data_ptr<int64_t>()[idx];
  if (t.dtype() == DType::Int32) return static_cast<int64_t>(t.data_ptr<int32_t>()[idx]);
  TP_THROW(ValueError, "cpu mega op: expected int32 or int64 index tensor");
}

static inline size_t dtype_elem_bytes(DType dt) {
  if (dt == DType::Float32) return 4;
  if (dt == DType::BFloat16 || dt == DType::Float16) return 2;
  TP_THROW(NotImplementedError, "cpu mega op: unsupported dtype");
}

}  // namespace

Tensor cpu_swiglu_kernel(const Tensor& gate_up) {
  TP_CHECK(gate_up.dim() >= 1 && (gate_up.size(gate_up.dim() - 1) % 2 == 0),
           "cpu_swiglu: last dimension must be even");
  const Tensor x = gate_up.contiguous();
  const DType dt = x.dtype();
  const int64_t two_i = x.size(x.dim() - 1);
  const int64_t inter = two_i / 2;
  const int64_t outer = x.numel() / two_i;
  std::vector<int64_t> out_shape;
  out_shape.reserve(static_cast<size_t>(x.dim()));
  for (int64_t d = 0; d < x.dim(); ++d) out_shape.push_back(x.size(d));
  out_shape.back() = inter;
  Tensor out = Tensor::empty(out_shape, dt, x.device());
  if (outer == 0 || inter == 0) return out;

  const auto* in_bytes = static_cast<const uint8_t*>(x.data_ptr());
  auto* out_bytes = static_cast<uint8_t*>(out.data_ptr());
  const size_t es = dtype_elem_bytes(dt);
#if defined(TP_SDPA_SLEEF)
  const bool use_avx2 = flash_has_avx2_fma();
#endif

  auto body = [&](int64_t b, int64_t e) {
    thread_local std::vector<float> tl_g, tl_u, tl_o;
    for (int64_t r = b; r < e; ++r) {
      const uint8_t* row_in = in_bytes + static_cast<size_t>(r * two_i) * es;
      const uint8_t* gate_ptr = row_in;
      const uint8_t* up_ptr = row_in + static_cast<size_t>(inter) * es;
      uint8_t* row_out = out_bytes + static_cast<size_t>(r * inter) * es;
#if defined(TP_SDPA_SLEEF)
      if (use_avx2 && dt == DType::Float32) {
        mega_swiglu_f32_row_avx2(reinterpret_cast<const float*>(gate_ptr),
                                 reinterpret_cast<const float*>(up_ptr),
                                 reinterpret_cast<float*>(row_out), inter);
        continue;
      }
      if (use_avx2 && dt == DType::BFloat16) {
        mega_swiglu_bf16_row_avx2(reinterpret_cast<const uint16_t*>(gate_ptr),
                                  reinterpret_cast<const uint16_t*>(up_ptr),
                                  reinterpret_cast<uint16_t*>(row_out), inter);
        continue;
      }
#elif defined(__aarch64__)
      if (dt == DType::Float32) {
        mega_swiglu_f32_row_neon(reinterpret_cast<const float*>(gate_ptr),
                                 reinterpret_cast<const float*>(up_ptr),
                                 reinterpret_cast<float*>(row_out), inter);
        continue;
      }
      if (dt == DType::BFloat16) {
        mega_swiglu_bf16_row_neon(reinterpret_cast<const uint16_t*>(gate_ptr),
                                  reinterpret_cast<const uint16_t*>(up_ptr),
                                  reinterpret_cast<uint16_t*>(row_out), inter);
        continue;
      }
#endif
      if (static_cast<int64_t>(tl_g.size()) < inter) {
        tl_g.resize(static_cast<size_t>(inter));
        tl_u.resize(static_cast<size_t>(inter));
        tl_o.resize(static_cast<size_t>(inter));
      }
      mega_load_to_f32(gate_ptr, dt, tl_g.data(), inter);
      mega_load_to_f32(up_ptr, dt, tl_u.data(), inter);
#if defined(TP_SDPA_SLEEF)
      if (use_avx2) {
        mega_swiglu_f32_row_avx2(tl_g.data(), tl_u.data(), tl_o.data(), inter);
      } else
#elif defined(__aarch64__)
      mega_swiglu_f32_row_neon(tl_g.data(), tl_u.data(), tl_o.data(), inter);
      if (false)
#endif
      {
        for (int64_t j = 0; j < inter; ++j) {
          const float g = tl_g[j];
          tl_o[j] = (g / (1.0f + std::exp(-g))) * tl_u[j];
        }
      }
      mega_store_from_f32(tl_o.data(), row_out, dt, inter);
    }
  };
  if (outer >= 4) {
    parallel::parallel_for_balanced(0, outer, 2, body);
  }
#if defined(__aarch64__)
  else if (outer == 1 && dt == DType::BFloat16 && inter >= 4096) {
    const auto* g0 = reinterpret_cast<const uint16_t*>(in_bytes);
    const auto* u0 = g0 + inter;
    auto* o0 = reinterpret_cast<uint16_t*>(out_bytes);
    const int64_t chunks = std::min<int64_t>(4, parallel::get_num_threads());
    const int64_t step = ((inter / chunks) + 7) & ~int64_t(7);
    parallel::parallel_for(0, inter, step, [&](int64_t b, int64_t e) {
      mega_swiglu_bf16_row_neon(g0 + b, u0 + b, o0 + b, e - b);
    });
  }
#endif
  else {
    body(0, outer);
  }
  return out;
}

Tensor cpu_rope_and_cache_write_kernel(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const Tensor& positions, const Tensor& slot_mapping,
    const Tensor& cos_cache, const Tensor& sin_cache,
    const Tensor& key_cache, const Tensor& value_cache,
    const std::optional<Tensor>& active_opt) {
  TP_CHECK(query.dim() == 3 && key.dim() == 3 && value.dim() == 3,
           "cpu_rope_and_cache_write: query/key/value must be 3-D [T, H, D]");
  const int64_t T = query.size(0);
  const int64_t Hq = query.size(1);
  const int64_t D = query.size(2);
  const int64_t Hkv = key.size(1);
  const int64_t Dv = value.size(2);
  TP_CHECK((D & 1) == 0 && key.size(0) == T && key.size(2) == D &&
           value.size(0) == T && value.size(1) == Hkv,
           "cpu_rope_and_cache_write: invalid Q/K/V dimensions");
  const int64_t half = D / 2;
  const DType qdt = query.dtype();
  const DType kcdt = key_cache.dtype();
  const DType vcdt = value_cache.dtype();
  const DType cdt = cos_cache.dtype();

  // Keep zero-copy strided access when rows are contiguous across [H, D]
  // (the exact layout produced by qkv.split((qw, kvw, kvw), dim=-1).view(...)).
  const bool q_direct = (query.stride(2) == 1 && (Hq == 1 || query.stride(1) == D));
  const bool k_direct = (key.stride(2) == 1 && (Hkv == 1 || key.stride(1) == D));
  const bool v_direct = (value.stride(2) == 1 && (Hkv == 1 || value.stride(1) == Dv));
  const Tensor q_ref = q_direct ? query : query.contiguous();
  const Tensor k_ref = k_direct ? key : key.contiguous();
  const Tensor v_ref = v_direct ? value : value.contiguous();
  const Tensor pos_c = positions.contiguous();
  const Tensor slot_c = slot_mapping.contiguous();
  const Tensor cos_c = cos_cache.contiguous();
  const Tensor sin_c = sin_cache.contiguous();
  const bool has_active = active_opt.has_value() && active_opt->defined();
  const Tensor act_c = has_active ? active_opt->contiguous() : Tensor();
  const bool* act_ptr = has_active ? act_c.data_ptr<bool>() : nullptr;

  Tensor q_out = Tensor::empty({T, Hq, D}, qdt, query.device());
  if (T == 0) return q_out;

  const int64_t q_s0 = q_ref.stride(0);
  const int64_t k_s0 = k_ref.stride(0);
  const int64_t v_s0 = v_ref.stride(0);
  const int64_t cos_stride = cos_c.size(cos_c.dim() - 1);
  const int64_t sin_stride = sin_c.size(sin_c.dim() - 1);
  const int64_t total_slots = key_cache.size(0) * key_cache.size(1);

  const auto* q_base = static_cast<const uint8_t*>(q_ref.data_ptr());
  const auto* k_base = static_cast<const uint8_t*>(k_ref.data_ptr());
  const auto* v_base = static_cast<const uint8_t*>(v_ref.data_ptr());
  const auto* cos_base = static_cast<const uint8_t*>(cos_c.data_ptr());
  const auto* sin_base = static_cast<const uint8_t*>(sin_c.data_ptr());
  auto* qo_base = static_cast<uint8_t*>(q_out.data_ptr());
  auto* kc_base = static_cast<uint8_t*>(key_cache.data_ptr());
  auto* vc_base = static_cast<uint8_t*>(value_cache.data_ptr());

  const size_t q_es = dtype_elem_bytes(qdt);
  const size_t kc_es = dtype_elem_bytes(kcdt);
  const size_t vc_es = dtype_elem_bytes(vcdt);
  const size_t c_es = dtype_elem_bytes(cdt);
  const bool same_k_dt = (qdt == kcdt);
  const bool same_v_dt = (value.dtype() == vcdt);
#if defined(TP_SDPA_SLEEF)
  const bool use_avx2 = flash_has_avx2_fma();
#endif

  auto body = [&](int64_t t0, int64_t t1) {
    thread_local std::vector<float> tl_cos, tl_sin, tl_tmp_in, tl_tmp_out;
    if (static_cast<int64_t>(tl_cos.size()) < half) {
      tl_cos.resize(static_cast<size_t>(half));
      tl_sin.resize(static_cast<size_t>(half));
    }
    const int64_t max_d = std::max(D, Dv);
    if (static_cast<int64_t>(tl_tmp_in.size()) < max_d) {
      tl_tmp_in.resize(static_cast<size_t>(max_d));
      tl_tmp_out.resize(static_cast<size_t>(max_d));
    }
    for (int64_t t = t0; t < t1; ++t) {
      uint8_t* qo_t = qo_base + static_cast<size_t>(t * Hq * D) * q_es;
      if (act_ptr != nullptr && !act_ptr[t]) {
        std::memset(qo_t, 0, static_cast<size_t>(Hq * D) * q_es);
        continue;
      }
      const int64_t pos = read_index_elem(pos_c, t);
      const uint8_t* c_src = cos_base + static_cast<size_t>(pos * cos_stride) * c_es;
      const uint8_t* s_src = sin_base + static_cast<size_t>(pos * sin_stride) * c_es;
      const float* cp = nullptr;
      const float* sp = nullptr;
      if (cdt == DType::Float32) {
        cp = reinterpret_cast<const float*>(c_src);
        sp = reinterpret_cast<const float*>(s_src);
      } else {
        mega_load_to_f32(c_src, cdt, tl_cos.data(), half);
        mega_load_to_f32(s_src, cdt, tl_sin.data(), half);
        cp = tl_cos.data();
        sp = tl_sin.data();
      }

      // Rotate Q
      const uint8_t* q_t = q_base + static_cast<size_t>(t * q_s0) * q_es;
      for (int64_t h = 0; h < Hq; ++h) {
        const uint8_t* src_h = q_t + static_cast<size_t>(h * D) * q_es;
        uint8_t* dst_h = qo_t + static_cast<size_t>(h * D) * q_es;
#if defined(TP_SDPA_SLEEF)
        if (use_avx2 && qdt == DType::Float32) {
          mega_rope_neox_f32_avx2(reinterpret_cast<const float*>(src_h), cp, sp,
                                  reinterpret_cast<float*>(dst_h), half);
          continue;
        }
        if (use_avx2 && qdt == DType::BFloat16) {
          mega_rope_neox_bf16_avx2(reinterpret_cast<const uint16_t*>(src_h), cp, sp,
                                   reinterpret_cast<uint16_t*>(dst_h), half);
          continue;
        }
#elif defined(__aarch64__)
        if (qdt == DType::Float32) {
          mega_rope_neox_f32_neon(reinterpret_cast<const float*>(src_h), cp, sp,
                                  reinterpret_cast<float*>(dst_h), half);
          continue;
        }
        if (qdt == DType::BFloat16) {
          mega_rope_neox_bf16_neon(reinterpret_cast<const uint16_t*>(src_h), cp, sp,
                                   reinterpret_cast<uint16_t*>(dst_h), half);
          continue;
        }
#endif
        mega_load_to_f32(src_h, qdt, tl_tmp_in.data(), D);
        for (int64_t j = 0; j < half; ++j) {
          const float x1 = tl_tmp_in[j], x2 = tl_tmp_in[half + j];
          tl_tmp_out[j] = x1 * cp[j] - x2 * sp[j];
          tl_tmp_out[half + j] = x2 * cp[j] + x1 * sp[j];
        }
        mega_store_from_f32(tl_tmp_out.data(), dst_h, qdt, D);
      }

      // Rotate K and scatter K, V to paged KV cache
      const int64_t slot = read_index_elem(slot_c, t);
      if (slot >= 0 && slot < total_slots) {
        const uint8_t* k_t = k_base + static_cast<size_t>(t * k_s0) * q_es;
        uint8_t* kc_slot = kc_base + static_cast<size_t>(slot * Hkv * D) * kc_es;
        for (int64_t h = 0; h < Hkv; ++h) {
          const uint8_t* src_h = k_t + static_cast<size_t>(h * D) * q_es;
          uint8_t* dst_h = kc_slot + static_cast<size_t>(h * D) * kc_es;
#if defined(TP_SDPA_SLEEF)
          if (use_avx2 && same_k_dt && qdt == DType::Float32) {
            mega_rope_neox_f32_avx2(reinterpret_cast<const float*>(src_h), cp, sp,
                                    reinterpret_cast<float*>(dst_h), half);
            continue;
          }
          if (use_avx2 && same_k_dt && qdt == DType::BFloat16) {
            mega_rope_neox_bf16_avx2(reinterpret_cast<const uint16_t*>(src_h), cp, sp,
                                     reinterpret_cast<uint16_t*>(dst_h), half);
            continue;
          }
#elif defined(__aarch64__)
          if (same_k_dt && qdt == DType::Float32) {
            mega_rope_neox_f32_neon(reinterpret_cast<const float*>(src_h), cp, sp,
                                    reinterpret_cast<float*>(dst_h), half);
            continue;
          }
          if (same_k_dt && qdt == DType::BFloat16) {
            mega_rope_neox_bf16_neon(reinterpret_cast<const uint16_t*>(src_h), cp, sp,
                                     reinterpret_cast<uint16_t*>(dst_h), half);
            continue;
          }
#endif
          mega_load_to_f32(src_h, qdt, tl_tmp_in.data(), D);
          for (int64_t j = 0; j < half; ++j) {
            const float x1 = tl_tmp_in[j], x2 = tl_tmp_in[half + j];
            tl_tmp_out[j] = x1 * cp[j] - x2 * sp[j];
            tl_tmp_out[half + j] = x2 * cp[j] + x1 * sp[j];
          }
          mega_store_from_f32(tl_tmp_out.data(), dst_h, kcdt, D);
        }

        const uint8_t* v_t = v_base + static_cast<size_t>(t * v_s0) * dtype_elem_bytes(value.dtype());
        uint8_t* vc_slot = vc_base + static_cast<size_t>(slot * Hkv * Dv) * vc_es;
        if (same_v_dt) {
          std::memcpy(vc_slot, v_t, static_cast<size_t>(Hkv * Dv) * vc_es);
        } else {
          for (int64_t h = 0; h < Hkv; ++h) {
            mega_load_to_f32(v_t + static_cast<size_t>(h * Dv) * dtype_elem_bytes(value.dtype()),
                             value.dtype(), tl_tmp_in.data(), Dv);
            mega_store_from_f32(tl_tmp_in.data(), vc_slot + static_cast<size_t>(h * Dv) * vc_es,
                                vcdt, Dv);
          }
        }
      }
    }
  };
  if (T >= 4) {
    parallel::parallel_for_balanced(0, T, 2, body);
  } else {
    body(0, T);
  }
  return q_out;
}

Tensor cpu_paged_attention_kernel(
    const Tensor& query, const Tensor& key_cache, const Tensor& value_cache,
    const Tensor& block_tables, const Tensor& sequence_lengths, double scale) {
  TP_CHECK(query.dim() == 3, "cpu_paged_attention: query must be 3-D [B, H, D]");
  TP_CHECK(key_cache.dim() == 4 && value_cache.dim() == 4,
           "cpu_paged_attention: caches must be 4-D [num_blocks, page_size, H_kv, D]");
  const Tensor q_c = query.contiguous();
  const Tensor bt_c = block_tables.contiguous();
  const Tensor sl_c = sequence_lengths.contiguous();

  const int64_t B = q_c.size(0);
  const int64_t Hq = q_c.size(1);
  const int64_t D = q_c.size(2);
  const int64_t page_size = key_cache.size(1);
  const int64_t Hkv = key_cache.size(2);
  const int64_t Dv = value_cache.size(3);
  const int64_t max_blocks = bt_c.size(1);
  TP_CHECK(key_cache.size(3) == D && Hq % Hkv == 0,
           "cpu_paged_attention: head_dim / GQA mismatch");
  const int64_t repeats = Hq / Hkv;
  const DType qdt = q_c.dtype();
  const DType kdt = key_cache.dtype();
  const DType vdt = value_cache.dtype();

  Tensor out = Tensor::empty({B, Hq, Dv}, qdt, q_c.device());
  if (B == 0) return out;

  const auto* q_base = static_cast<const uint8_t*>(q_c.data_ptr());
  const auto* k_base = static_cast<const uint8_t*>(key_cache.data_ptr());
  const auto* v_base = static_cast<const uint8_t*>(value_cache.data_ptr());
  auto* o_base = static_cast<uint8_t*>(out.data_ptr());
  const size_t q_es = dtype_elem_bytes(qdt);
  const size_t k_es = dtype_elem_bytes(kdt);
  const size_t v_es = dtype_elem_bytes(vdt);
  const float fscale = static_cast<float>(scale);

  // Split query-head group so all cores stay saturated even at B=1.
  const int64_t threads = std::max<int64_t>(1, parallel::get_num_threads());
  int64_t g_chunk = std::min<int64_t>(repeats, 4);
  if (B * Hkv < threads && repeats > 1) {
    g_chunk = std::max<int64_t>(1, (B * Hq + threads - 1) / threads);
    if (g_chunk > 4) g_chunk = 4;
    while (repeats % g_chunk != 0 && g_chunk > 1) --g_chunk;
  }
  const int64_t chunks_per_kv = repeats / g_chunk;
  const int64_t total_tasks = B * Hkv * chunks_per_kv;
#if defined(TP_SDPA_SLEEF)
  const bool use_avx2 = flash_has_avx2_fma();
#endif

  auto body = [&](int64_t t0, int64_t t1) {
    constexpr int64_t kTile = 32;
    thread_local std::vector<float> tl_q, tl_acc, tl_kf, tl_vf, tl_scores;
    const size_t q_need = static_cast<size_t>(g_chunk * D);
    const size_t acc_need = static_cast<size_t>(g_chunk * Dv);
    const size_t sc_need = static_cast<size_t>(g_chunk * kTile);
    if (tl_q.size() < q_need) tl_q.resize(q_need);
    if (tl_acc.size() < acc_need) tl_acc.resize(acc_need);
    if (static_cast<int64_t>(tl_kf.size()) < D) tl_kf.resize(static_cast<size_t>(D));
    if (static_cast<int64_t>(tl_vf.size()) < Dv) tl_vf.resize(static_cast<size_t>(Dv));
    if (tl_scores.size() < sc_need) tl_scores.resize(sc_need);

    for (int64_t task = t0; task < t1; ++task) {
      const int64_t chunk_id = task % chunks_per_kv;
      const int64_t bkv = task / chunks_per_kv;
      const int64_t b = bkv / Hkv;
      const int64_t hkv = bkv % Hkv;
      const int64_t h_start = hkv * repeats + chunk_id * g_chunk;
      const int64_t seq_len = read_index_elem(sl_c, b);

      if (seq_len <= 0) {
        std::memset(o_base + static_cast<size_t>((b * Hq + h_start) * Dv) * q_es,
                    0, static_cast<size_t>(g_chunk * Dv) * q_es);
        continue;
      }

      for (int64_t g = 0; g < g_chunk; ++g) {
        const uint8_t* qp = q_base + static_cast<size_t>((b * Hq + h_start + g) * D) * q_es;
        mega_load_to_f32(qp, qdt, tl_q.data() + g * D, D);
      }

      const int64_t n_pages = (seq_len + page_size - 1) / page_size;
#if defined(TP_SDPA_SLEEF)
      if (use_avx2 && kdt == vdt && (kdt == DType::BFloat16 || kdt == DType::Float32)) {
        thread_local std::vector<int64_t> tl_blks;
        if (static_cast<int64_t>(tl_blks.size()) < n_pages) {
          tl_blks.resize(static_cast<size_t>(n_pages));
        }
        for (int64_t p = 0; p < n_pages; ++p) {
          tl_blks[static_cast<size_t>(p)] = read_index_elem(bt_c, b * max_blocks + p);
        }
        if (kdt == DType::BFloat16) {
          mega_paged_decode_pages_avx2<true>(
              tl_q.data(), k_base, v_base, tl_blks.data(),
              n_pages, seq_len, page_size, Hkv, hkv, D, Dv, g_chunk, fscale, tl_acc.data());
        } else {
          mega_paged_decode_pages_avx2<false>(
              tl_q.data(), k_base, v_base, tl_blks.data(),
              n_pages, seq_len, page_size, Hkv, hkv, D, Dv, g_chunk, fscale, tl_acc.data());
        }
        for (int64_t g = 0; g < g_chunk; ++g) {
          uint8_t* op = o_base + static_cast<size_t>((b * Hq + h_start + g) * Dv) * q_es;
          mega_store_from_f32(tl_acc.data() + g * Dv, op, qdt, Dv);
        }
        continue;
      }
#elif defined(__aarch64__)
      if (kdt == vdt && (kdt == DType::BFloat16 || kdt == DType::Float32)) {
        thread_local std::vector<int64_t> tl_blks;
        if (static_cast<int64_t>(tl_blks.size()) < n_pages) {
          tl_blks.resize(static_cast<size_t>(n_pages));
        }
        for (int64_t p = 0; p < n_pages; ++p) {
          tl_blks[static_cast<size_t>(p)] = read_index_elem(bt_c, b * max_blocks + p);
        }
        if (kdt == DType::BFloat16) {
          mega_paged_decode_pages_neon<true>(
              tl_q.data(), k_base, v_base, tl_blks.data(),
              n_pages, seq_len, page_size, Hkv, hkv, D, Dv, g_chunk, fscale, tl_acc.data());
        } else {
          mega_paged_decode_pages_neon<false>(
              tl_q.data(), k_base, v_base, tl_blks.data(),
              n_pages, seq_len, page_size, Hkv, hkv, D, Dv, g_chunk, fscale, tl_acc.data());
        }
        for (int64_t g = 0; g < g_chunk; ++g) {
          uint8_t* op = o_base + static_cast<size_t>((b * Hq + h_start + g) * Dv) * q_es;
          mega_store_from_f32(tl_acc.data() + g * Dv, op, qdt, Dv);
        }
        continue;
      }
#endif
      float m_val[4];
      float l_val[4];
      for (int64_t g = 0; g < g_chunk; ++g) {
        m_val[g] = -std::numeric_limits<float>::infinity();
        l_val[g] = 0.0f;
      }
      std::memset(tl_acc.data(), 0, static_cast<size_t>(g_chunk * Dv) * sizeof(float));

      for (int64_t p = 0; p < n_pages; ++p) {
        const int64_t blk = read_index_elem(bt_c, b * max_blocks + p);
        const int64_t page_tokens = std::min<int64_t>(page_size, seq_len - p * page_size);
        for (int64_t off = 0; off < page_tokens; off += kTile) {
          const int64_t tlen = std::min<int64_t>(kTile, page_tokens - off);
          // 1. Scores for this tile: share each K vector across all g_chunk Q heads.
          for (int64_t t = 0; t < tlen; ++t) {
            const int64_t slot = blk * page_size + off + t;
            const uint8_t* kp = k_base + static_cast<size_t>((slot * Hkv + hkv) * D) * k_es;
            const float* kf = nullptr;
            if (kdt == DType::Float32) {
              kf = reinterpret_cast<const float*>(kp);
            } else {
              mega_load_to_f32(kp, kdt, tl_kf.data(), D);
              kf = tl_kf.data();
            }
            for (int64_t g = 0; g < g_chunk; ++g) {
              const float* qg = tl_q.data() + g * D;
              float dot = 0.0f;
#if defined(TP_SDPA_SLEEF)
              if (use_avx2) {
                dot = mega_dot_f32_avx2(qg, kf, D);
              } else
#endif
              {
                for (int64_t d = 0; d < D; ++d) dot += qg[d] * kf[d];
              }
              tl_scores[g * kTile + t] = dot * fscale;
            }
          }

          // 2. Online softmax update once per tile (16x-32x fewer exp/rescales!).
          for (int64_t g = 0; g < g_chunk; ++g) {
            float* sc = tl_scores.data() + g * kTile;
            float tmax = sc[0];
            for (int64_t t = 1; t < tlen; ++t) {
              if (sc[t] > tmax) tmax = sc[t];
            }
            const float new_m = (tmax > m_val[g]) ? tmax : m_val[g];
            if (m_val[g] > -std::numeric_limits<float>::infinity() && new_m > m_val[g]) {
              const float alpha = std::exp(m_val[g] - new_m);
              l_val[g] *= alpha;
#if defined(TP_SDPA_SLEEF)
              if (use_avx2) {
                mega_scale_f32_avx2(tl_acc.data() + g * Dv, alpha, Dv);
              } else
#endif
              {
                float* ag = tl_acc.data() + g * Dv;
                for (int64_t d = 0; d < Dv; ++d) ag[d] *= alpha;
              }
            }
            m_val[g] = new_m;
            for (int64_t t = 0; t < tlen; ++t) sc[t] -= new_m;
#if defined(TP_SDPA_SLEEF)
            if (use_avx2) {
              mega_exp_nonpos_inplace_avx2(sc, tlen);
            } else
#endif
            {
              for (int64_t t = 0; t < tlen; ++t) sc[t] = std::exp(sc[t]);
            }
            float sum = 0.0f;
            for (int64_t t = 0; t < tlen; ++t) sum += sc[t];
            l_val[g] += sum;
          }

          // 3. Weighted V accumulation: share each V vector across all g_chunk Q heads.
          for (int64_t t = 0; t < tlen; ++t) {
            const int64_t slot = blk * page_size + off + t;
            const uint8_t* vp = v_base + static_cast<size_t>((slot * Hkv + hkv) * Dv) * v_es;
            const float* vf = nullptr;
            if (vdt == DType::Float32) {
              vf = reinterpret_cast<const float*>(vp);
            } else {
              mega_load_to_f32(vp, vdt, tl_vf.data(), Dv);
              vf = tl_vf.data();
            }
            for (int64_t g = 0; g < g_chunk; ++g) {
              const float w = tl_scores[g * kTile + t];
              float* ag = tl_acc.data() + g * Dv;
#if defined(TP_SDPA_SLEEF)
              if (use_avx2) {
                mega_axpy_f32_avx2(ag, w, vf, Dv);
              } else
#endif
              {
                for (int64_t d = 0; d < Dv; ++d) ag[d] += w * vf[d];
              }
            }
          }
        }
      }

      // 4. Normalize and store back in query dtype.
      for (int64_t g = 0; g < g_chunk; ++g) {
        const float inv = (l_val[g] > 0.0f) ? (1.0f / l_val[g]) : 0.0f;
        float* ag = tl_acc.data() + g * Dv;
#if defined(TP_SDPA_SLEEF)
        if (use_avx2) {
          mega_scale_f32_avx2(ag, inv, Dv);
        } else
#endif
        {
          for (int64_t d = 0; d < Dv; ++d) ag[d] *= inv;
        }
        uint8_t* op = o_base + static_cast<size_t>((b * Hq + h_start + g) * Dv) * q_es;
        mega_store_from_f32(ag, op, qdt, Dv);
      }
    }
  };

  if (total_tasks > 1) {
    parallel::parallel_for_balanced(0, total_tasks, 1, body);
  } else {
    body(0, total_tasks);
  }
  return out;
}

Tensor cpu_varlen_paged_attention_kernel(
    const Tensor& query, const Tensor& key_cache, const Tensor& value_cache,
    const Tensor& block_tables, const Tensor& cu_seqlens_q,
    const Tensor& seqused_k, double scale, bool causal) {
  TP_CHECK(query.dim() == 3, "cpu_varlen_paged_attention: query must be 3-D [total_q, H, D]");
  TP_CHECK(key_cache.dim() == 4 && value_cache.dim() == 4,
           "cpu_varlen_paged_attention: caches must be 4-D [num_blocks, page_size, H_kv, D]");
  const Tensor q_c = query.contiguous();
  const Tensor bt_c = block_tables.contiguous();
  const Tensor cuq_c = cu_seqlens_q.contiguous();
  const Tensor seqk_c = seqused_k.contiguous();

  const int64_t total_q = q_c.size(0);
  const int64_t Hq = q_c.size(1);
  const int64_t D = q_c.size(2);
  const int64_t page_size = key_cache.size(1);
  const int64_t Hkv = key_cache.size(2);
  const int64_t Dv = value_cache.size(3);
  const int64_t max_blocks = bt_c.size(1);
  const int64_t B = cuq_c.numel() - 1;
  TP_CHECK(B >= 0 && key_cache.size(3) == D && Hq % Hkv == 0,
           "cpu_varlen_paged_attention: invalid dimensions");
  const int64_t repeats = Hq / Hkv;
  const DType qdt = q_c.dtype();
  const DType kdt = key_cache.dtype();
  const DType vdt = value_cache.dtype();

  Tensor out = Tensor::empty({total_q, Hq, Dv}, qdt, q_c.device());
  if (total_q == 0 || B == 0) return out;

  const auto* q_base = static_cast<const uint8_t*>(q_c.data_ptr());
  const auto* k_base = static_cast<const uint8_t*>(key_cache.data_ptr());
  const auto* v_base = static_cast<const uint8_t*>(value_cache.data_ptr());
  auto* o_base = static_cast<uint8_t*>(out.data_ptr());
  const size_t q_es = dtype_elem_bytes(qdt);
  const size_t k_es = dtype_elem_bytes(kdt);
  const size_t v_es = dtype_elem_bytes(vdt);
  const float fscale = static_cast<float>(scale);

  // Build flat task list: (seq_idx, h_kv, q_block_start, q_block_len)
  constexpr int64_t kQBlock = 32;
  constexpr int64_t kKvBlock = 256;
  struct PagedPrefillTask {
    int64_t b;
    int64_t hkv;
    int64_t qs_global;
    int64_t q_local;
    int64_t qb;
    int64_t context_len;
    int64_t kv_len;
  };
  std::vector<PagedPrefillTask> tasks;
  tasks.reserve(static_cast<size_t>(B * Hkv * 16));
  for (int64_t b = 0; b < B; ++b) {
    const int64_t qs = read_index_elem(cuq_c, b);
    const int64_t qe = read_index_elem(cuq_c, b + 1);
    const int64_t q_len = qe - qs;
    const int64_t kv_len = read_index_elem(seqk_c, b);
    const int64_t ctx_len = kv_len - q_len;
    if (q_len <= 0) continue;
    for (int64_t hkv = 0; hkv < Hkv; ++hkv) {
      for (int64_t ql = 0; ql < q_len; ql += kQBlock) {
        const int64_t qb = std::min<int64_t>(kQBlock, q_len - ql);
        tasks.push_back({b, hkv, qs + ql, ql, qb, ctx_len, kv_len});
      }
    }
  }
  const int64_t num_tasks = static_cast<int64_t>(tasks.size());
  if (num_tasks == 0) return out;

#if defined(TP_SDPA_SLEEF)
  const bool use_avx2 = flash_has_avx2_fma();
#endif

  auto body = [&](int64_t t0, int64_t t1) {
#ifdef USE_MKL
    FlashMklSingleThreadGuard mkl_guard;
#endif
    thread_local std::vector<float> tl_q, tl_k, tl_v, tl_s, tl_o, tl_m, tl_l;
    for (int64_t tid = t0; tid < t1; ++tid) {
      const auto& task = tasks[static_cast<size_t>(tid)];
      const int64_t rows = repeats * task.qb;
      const int64_t kv_limit = causal
          ? std::min<int64_t>(task.kv_len, task.context_len + task.q_local + task.qb)
          : task.kv_len;

      if (kv_limit <= 0) {
        for (int64_t r = 0; r < task.qb; ++r) {
          uint8_t* op = o_base + static_cast<size_t>(((task.qs_global + r) * Hq + task.hkv * repeats) * Dv) * q_es;
          std::memset(op, 0, static_cast<size_t>(repeats * Dv) * q_es);
        }
        continue;
      }

      if (static_cast<int64_t>(tl_q.size()) < rows * D) tl_q.resize(static_cast<size_t>(rows * D));
      if (static_cast<int64_t>(tl_o.size()) < rows * Dv) tl_o.resize(static_cast<size_t>(rows * Dv));
      if (static_cast<int64_t>(tl_m.size()) < rows) tl_m.resize(static_cast<size_t>(rows));
      if (static_cast<int64_t>(tl_l.size()) < rows) tl_l.resize(static_cast<size_t>(rows));
      const int64_t max_kvb = std::min<int64_t>(kKvBlock, kv_limit);
      if (static_cast<int64_t>(tl_k.size()) < max_kvb * D) tl_k.resize(static_cast<size_t>(max_kvb * D));
      if (static_cast<int64_t>(tl_v.size()) < max_kvb * Dv) tl_v.resize(static_cast<size_t>(max_kvb * Dv));
      if (static_cast<int64_t>(tl_s.size()) < rows * max_kvb) tl_s.resize(static_cast<size_t>(rows * max_kvb));

      // Pack Q tile [repeats, qb, D] -> contiguous FP32 [rows, D]
      for (int64_t rep = 0; rep < repeats; ++rep) {
        const int64_t hq = task.hkv * repeats + rep;
        for (int64_t r = 0; r < task.qb; ++r) {
          const uint8_t* qp = q_base + static_cast<size_t>(((task.qs_global + r) * Hq + hq) * D) * q_es;
          mega_load_to_f32(qp, qdt, tl_q.data() + (rep * task.qb + r) * D, D);
        }
      }

      const bool single_kv = (kv_limit <= kKvBlock);
      if (!single_kv) {
        std::fill(tl_m.begin(), tl_m.begin() + rows, -std::numeric_limits<float>::infinity());
        std::fill(tl_l.begin(), tl_l.begin() + rows, 0.0f);
        std::memset(tl_o.data(), 0, static_cast<size_t>(rows * Dv) * sizeof(float));
      }

      for (int64_t ks = 0; ks < kv_limit; ks += kKvBlock) {
        const int64_t kvb = std::min<int64_t>(kKvBlock, kv_limit - ks);
        // Gather K[kvb, D] and V[kvb, Dv] ONCE for all `repeats` query heads!
        for (int64_t k_idx = 0; k_idx < kvb; ) {
          const int64_t pos = ks + k_idx;
          const int64_t page_id = pos / page_size;
          const int64_t page_off = pos % page_size;
          const int64_t blk = read_index_elem(bt_c, task.b * max_blocks + page_id);
          const int64_t run = std::min<int64_t>(page_size - page_off, kvb - k_idx);
          for (int64_t j = 0; j < run; ++j) {
            const int64_t slot = blk * page_size + page_off + j;
            const uint8_t* kp = k_base + static_cast<size_t>((slot * Hkv + task.hkv) * D) * k_es;
            const uint8_t* vp = v_base + static_cast<size_t>((slot * Hkv + task.hkv) * Dv) * v_es;
            mega_load_to_f32(kp, kdt, tl_k.data() + (k_idx + j) * D, D);
            mega_load_to_f32(vp, vdt, tl_v.data() + (k_idx + j) * Dv, Dv);
          }
          k_idx += run;
        }

        // S[rows, kvb] = scale * Q[rows, D] @ K[kvb, D]^T
        flash_gemm<float>(false, true, rows, kvb, D, fscale,
                          tl_q.data(), D, tl_k.data(), D, 0.0f, tl_s.data(), kvb);

        if (single_kv) {
          // Exact single-tile softmax + single PV GEMM!
          for (int64_t rep = 0; rep < repeats; ++rep) {
            for (int64_t r = 0; r < task.qb; ++r) {
              float* sc = tl_s.data() + (rep * task.qb + r) * kvb;
              const int64_t valid = causal
                  ? std::min<int64_t>(kvb, std::max<int64_t>(0, task.context_len + task.q_local + r + 1))
                  : kvb;
              if (valid <= 0) {
                std::memset(sc, 0, static_cast<size_t>(kvb) * sizeof(float));
                continue;
              }
              float mx = sc[0];
              for (int64_t c = 1; c < valid; ++c) {
                if (sc[c] > mx) mx = sc[c];
              }
              for (int64_t c = 0; c < valid; ++c) sc[c] -= mx;
#if defined(TP_SDPA_SLEEF)
              if (use_avx2) {
                mega_exp_nonpos_inplace_avx2(sc, valid);
              } else
#elif defined(__aarch64__)
              mega_exp_nonpos_inplace_neon(sc, valid);
              if (false)
#endif
              {
                for (int64_t c = 0; c < valid; ++c) sc[c] = std::exp(sc[c]);
              }
              float sum = 0.0f;
              for (int64_t c = 0; c < valid; ++c) sum += sc[c];
              const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
#if defined(TP_SDPA_SLEEF)
              if (use_avx2) {
                mega_scale_f32_avx2(sc, inv, valid);
              } else
#elif defined(__aarch64__)
              mega_scale_f32_neon(sc, inv, valid);
              if (false)
#endif
              {
                for (int64_t c = 0; c < valid; ++c) sc[c] *= inv;
              }
              if (valid < kvb) {
                std::memset(sc + valid, 0, static_cast<size_t>(kvb - valid) * sizeof(float));
              }
            }
          }
          flash_gemm<float>(false, false, rows, Dv, kvb, 1.0f,
                            tl_s.data(), kvb, tl_v.data(), Dv, 0.0f, tl_o.data(), Dv);
        } else {
          // Multi-tile online softmax + rescale + accumulate PV GEMM
          for (int64_t rep = 0; rep < repeats; ++rep) {
            for (int64_t r = 0; r < task.qb; ++r) {
              const int64_t row = rep * task.qb + r;
              float* sc = tl_s.data() + row * kvb;
              const int64_t valid = causal
                  ? std::min<int64_t>(kvb, std::max<int64_t>(0, task.context_len + task.q_local + r + 1 - ks))
                  : kvb;
              if (valid <= 0) {
                std::memset(sc, 0, static_cast<size_t>(kvb) * sizeof(float));
                continue;
              }
              float tmax = sc[0];
              for (int64_t c = 1; c < valid; ++c) {
                if (sc[c] > tmax) tmax = sc[c];
              }
              const float old_m = tl_m[row];
              const float new_m = (tmax > old_m) ? tmax : old_m;
              if (old_m > -std::numeric_limits<float>::infinity() && new_m > old_m) {
                const float alpha = std::exp(old_m - new_m);
                tl_l[row] *= alpha;
#if defined(TP_SDPA_SLEEF)
                if (use_avx2) {
                  mega_scale_f32_avx2(tl_o.data() + row * Dv, alpha, Dv);
                } else
#elif defined(__aarch64__)
                mega_scale_f32_neon(tl_o.data() + row * Dv, alpha, Dv);
                if (false)
#endif
                {
                  float* orow = tl_o.data() + row * Dv;
                  for (int64_t d = 0; d < Dv; ++d) orow[d] *= alpha;
                }
              }
              tl_m[row] = new_m;
              for (int64_t c = 0; c < valid; ++c) sc[c] -= new_m;
#if defined(TP_SDPA_SLEEF)
              if (use_avx2) {
                mega_exp_nonpos_inplace_avx2(sc, valid);
              } else
#elif defined(__aarch64__)
              mega_exp_nonpos_inplace_neon(sc, valid);
              if (false)
#endif
              {
                for (int64_t c = 0; c < valid; ++c) sc[c] = std::exp(sc[c]);
              }
              float sum = 0.0f;
              for (int64_t c = 0; c < valid; ++c) sum += sc[c];
              tl_l[row] += sum;
              if (valid < kvb) {
                std::memset(sc + valid, 0, static_cast<size_t>(kvb - valid) * sizeof(float));
              }
            }
          }
          flash_gemm<float>(false, false, rows, Dv, kvb, 1.0f,
                            tl_s.data(), kvb, tl_v.data(), Dv, 1.0f, tl_o.data(), Dv);
        }
      }

      // Normalize (when multi-tile) and scatter back to out[qs_global + r, hq, Dv]
      for (int64_t rep = 0; rep < repeats; ++rep) {
        const int64_t hq = task.hkv * repeats + rep;
        for (int64_t r = 0; r < task.qb; ++r) {
          const int64_t row = rep * task.qb + r;
          float* orow = tl_o.data() + row * Dv;
          if (!single_kv) {
            const float inv = (tl_l[row] > 0.0f) ? (1.0f / tl_l[row]) : 0.0f;
#if defined(TP_SDPA_SLEEF)
            if (use_avx2) {
              mega_scale_f32_avx2(orow, inv, Dv);
            } else
#elif defined(__aarch64__)
            mega_scale_f32_neon(orow, inv, Dv);
            if (false)
#endif
            {
              for (int64_t d = 0; d < Dv; ++d) orow[d] *= inv;
            }
          }
          uint8_t* op = o_base + static_cast<size_t>(((task.qs_global + r) * Hq + hq) * Dv) * q_es;
          mega_store_from_f32(orow, op, qdt, Dv);
        }
      }
    }
  };

  if (num_tasks > 1) {
    parallel::parallel_for_balanced(0, num_tasks, 1, body);
  } else {
    body(0, num_tasks);
  }
  return out;
}


TENSORPLAY_LIBRARY_IMPL(CPU, TransformersKernels) {
  m.impl("scaled_dot_product_attention", sdpa_kernel_cpu);
  m.impl("scaled_dot_product_attention_backward", sdpa_backward_kernel_cpu);
  m.impl("_scaled_dot_product_attention_math", sdpa_math_kernel_cpu);
  m.impl("_scaled_dot_product_flash_attention_for_cpu", sdpa_flash_cpu_kernel);
  m.impl("_scaled_dot_product_flash_attention_for_cpu_backward",
         sdpa_flash_backward_cpu_kernel);
  m.impl("_native_multi_head_attention", native_multi_head_attention_cpu);
  m.impl("_fused_sdp_choice", fused_sdp_choice_cpu);
  m.impl("grouped_mm", grouped_mm_cpu);
  m.impl("rotary_embedding", rotary_embedding_cpu);
  m.impl("rotary_embedding_backward", rotary_embedding_backward_cpu);
  m.impl("fused_rope", fused_rope_cpu);
  m.impl("_fused_rope_neox", fused_rope_neox_cpu);
  m.impl("_fused_rope_neox_backward", fused_rope_neox_backward_cpu);
  m.impl("_cpu_swiglu", cpu_swiglu_kernel);
  m.impl("_cpu_rope_and_cache_write", cpu_rope_and_cache_write_kernel);
  m.impl("_cpu_paged_attention", cpu_paged_attention_kernel);
  m.impl("_cpu_varlen_paged_attention", cpu_varlen_paged_attention_kernel);
}

} // namespace cpu
} // namespace tensorplay
