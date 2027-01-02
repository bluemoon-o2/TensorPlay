#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "Parallel.h"
#include "QuantTensorOperators.h"
#include "cpu/vec/intrinsics.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tensorplay {
namespace cpu {

namespace {

template <typename T>
inline bool topk_is_nan(T value) {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
    return std::isnan(value);
  } else if constexpr (std::is_same_v<T, Half> || std::is_same_v<T, BFloat16>) {
    return std::isnan(static_cast<float>(value));
  } else {
    return false;
  }
}

template <typename T, bool HasNaN, bool Largest>
struct TopKCompare {
  bool operator()(const std::pair<T, int64_t>& lhs,
                  const std::pair<T, int64_t>& rhs) const {
    if constexpr (HasNaN) {
      const bool lhs_nan = topk_is_nan(lhs.first);
      const bool rhs_nan = topk_is_nan(rhs.first);
      if constexpr (Largest) {
        return (lhs_nan && !rhs_nan) || (lhs.first > rhs.first);
      }
      return (!lhs_nan && rhs_nan) || (lhs.first < rhs.first);
    }
    if constexpr (Largest) {
      return lhs.first > rhs.first;
    }
    return lhs.first < rhs.first;
  }
};

template <typename T, typename Compare>
inline void select_topk(std::vector<std::pair<T, int64_t>>& queue,
                        int64_t k, bool sorted, Compare compare) {
  const int64_t dim_size = static_cast<int64_t>(queue.size());
  if (k <= dim_size / 64) {
    std::partial_sort(queue.begin(), queue.begin() + k, queue.end(), compare);
  } else {
    std::nth_element(queue.begin(), queue.begin() + k - 1, queue.end(), compare);
    if (sorted) {
      std::sort(queue.begin(), queue.begin() + k, compare);
    }
  }
}

template <typename T, bool HasNaN>
inline void select_topk_dir(std::vector<std::pair<T, int64_t>>& queue,
                            int64_t k, bool sorted, bool largest) {
  // Which end is the top is known before the queue is partitioned, so it picks
  // a comparator rather than being asked of one: a selection runs the ordering
  // hundreds of times per element, and a question asked that often is worth
  // compiling away.
  if (largest) {
    select_topk(queue, k, sorted, TopKCompare<T, HasNaN, true>{});
  } else {
    select_topk(queue, k, sorted, TopKCompare<T, HasNaN, false>{});
  }
}

// Ordering with the value rule first and the index breaking a tie, so an equal
// value keeps the earlier occurrence.  That is the order a stable sort of the row
// answers with, and the bounded selection below needs a total order to hold the
// heap up.
template <typename T, bool Largest>
inline bool topk_ahead(const std::pair<T, int64_t>& lhs,
                       const std::pair<T, int64_t>& rhs) {
  using ValueRule = TopKCompare<T, false, Largest>;
  if (ValueRule{}(lhs, rhs)) return true;
  return !ValueRule{}(rhs, lhs) && lhs.second < rhs.second;
}

template <typename T, bool Largest>
struct TopKTotalOrder {
  bool operator()(const std::pair<T, int64_t>& lhs,
                  const std::pair<T, int64_t>& rhs) const {
    return topk_ahead<T, Largest>(lhs, rhs);
  }
};

// The best k entries seen so far, held in a heap of exactly k slots whose root is
// the worst of them.  A row is read once and nothing outside those slots is
// written, which is the whole point: the full queue costs a pair per element.
// Entries arrive in ascending index order, so a newcomer can only displace the
// root on its value - a tie with the root keeps the earlier index - and the
// ordinary rejection is one compare against the root's value.
//
// A row holding a NaN reports false instead of an answer: NaN is not placed by
// value, so the arrival test would drop it quietly, and the caller folds such a
// row with the full queue.
template <typename scalar_t, typename accscalar_t, bool Largest>
bool fill_topk_heap(const scalar_t* input_data, int64_t input_base,
                    int64_t inner, int64_t dim_size,
                    std::pair<accscalar_t, int64_t>* heap, int64_t k) {
  using elem_t = std::pair<accscalar_t, int64_t>;
  auto ahead = [](const elem_t& lhs, const elem_t& rhs) {
    return topk_ahead<accscalar_t, Largest>(lhs, rhs);
  };
  auto better_value = [](accscalar_t candidate, accscalar_t worst) {
    return Largest ? candidate > worst : candidate < worst;
  };
  int64_t filled = 0;
  for (int64_t column = 0; column < dim_size; ++column) {
    const accscalar_t value =
        static_cast<accscalar_t>(input_data[input_base + column * inner]);
    if (topk_is_nan(value)) return false;
    if (filled < k) {
      heap[filled] = elem_t{value, column};
      int64_t i = filled++;
      while (i > 0) {
        const int64_t parent = (i - 1) / 2;
        // The root is the worst entry, so a parent that is better than its child
        // is the violation to repair.
        if (!ahead(heap[parent], heap[i])) break;
        std::swap(heap[parent], heap[i]);
        i = parent;
      }
      continue;
    }
    if (!better_value(value, heap[0].first)) continue;
    heap[0] = elem_t{value, column};
    int64_t i = 0;
    for (;;) {
      const int64_t left = 2 * i + 1;
      const int64_t right = left + 1;
      int64_t worst = i;
      if (left < k && ahead(heap[worst], heap[left])) worst = left;
      if (right < k && ahead(heap[worst], heap[right])) worst = right;
      if (worst == i) break;
      std::swap(heap[worst], heap[i]);
      i = worst;
    }
  }
  return filled == k;
}

// Fast SIMD-filtered top-k heap scan for contiguous last-dim Float32 rows.
// After the first k elements populate a fixed-size stack heap, >98% of elements
// fail the threshold test and are skipped 16-32 at a time via SIMD compares
// that also catch NaNs (_CMP_NLE_UQ / _CMP_NGE_UQ on x86, vmvn(vcle/vcge) on NEON).
template <bool Largest>
inline void topk_heap_push_init_f32(std::pair<float, int64_t>* heap,
                                    int64_t& filled, float value, int64_t col) {
  heap[filled] = std::pair<float, int64_t>{value, col};
  int64_t i = filled++;
  while (i > 0) {
    const int64_t parent = (i - 1) / 2;
    if (!topk_ahead<float, Largest>(heap[parent], heap[i])) break;
    std::swap(heap[parent], heap[i]);
    i = parent;
  }
}

template <bool Largest>
inline void topk_heap_replace_root_f32(std::pair<float, int64_t>* heap,
                                       int64_t k, float value, int64_t col) {
  heap[0] = std::pair<float, int64_t>{value, col};
  int64_t i = 0;
  for (;;) {
    const int64_t left = 2 * i + 1;
    const int64_t right = left + 1;
    int64_t worst = i;
    if (left < k && topk_ahead<float, Largest>(heap[worst], heap[left])) worst = left;
    if (right < k && topk_ahead<float, Largest>(heap[worst], heap[right])) worst = right;
    if (worst == i) break;
    std::swap(heap[worst], heap[i]);
    i = worst;
  }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
template <bool Largest>
__attribute__((target("avx512f"), noinline))
static bool fill_topk_heap_f32_avx512(const float* __restrict row,
                                      int64_t dim_size,
                                      std::pair<float, int64_t>* heap,
                                      int64_t k) {
  // Pass 1: 32-lane vertical max/min (branchless). Any lane ending as NaN is
  // rejected before nth_element; any NaN overwritten by max/min is caught in
  // Pass 2 by unordered _CMP_NLT_UQ / _CMP_NLE_UQ comparisons.
  __m512 l0 = _mm512_loadu_ps(row + 0);
  __m512 l1 = _mm512_loadu_ps(row + 16);
  int64_t col = 32;
  for (; col + 32 <= dim_size; col += 32) {
    const __m512 v0 = _mm512_loadu_ps(row + col);
    const __m512 v1 = _mm512_loadu_ps(row + col + 16);
    if constexpr (Largest) {
      l0 = _mm512_max_ps(l0, v0);
      l1 = _mm512_max_ps(l1, v1);
    } else {
      l0 = _mm512_min_ps(l0, v0);
      l1 = _mm512_min_ps(l1, v1);
    }
  }
  const __mmask16 nan0 = _mm512_cmp_ps_mask(l0, l0, _CMP_UNORD_Q);
  const __mmask16 nan1 = _mm512_cmp_ps_mask(l1, l1, _CMP_UNORD_Q);
  if (__builtin_expect((nan0 | nan1) != 0, 0)) return false;

  alignas(64) float lanes[32];
  if (k <= 16) {
    if constexpr (Largest) l0 = _mm512_max_ps(l0, l1);
    else l0 = _mm512_min_ps(l0, l1);
    _mm512_store_ps(lanes, l0);
    for (; col < dim_size; ++col) {
      const float v = row[col];
      if (std::isnan(v)) return false;
      float& slot = lanes[col & 15];
      if constexpr (Largest) { if (v > slot) slot = v; }
      else { if (v < slot) slot = v; }
    }
    if constexpr (Largest) {
      std::nth_element(lanes, lanes + (k - 1), lanes + 16, std::greater<float>{});
    } else {
      std::nth_element(lanes, lanes + (k - 1), lanes + 16, std::less<float>{});
    }
  } else {
    _mm512_store_ps(lanes, l0);
    _mm512_store_ps(lanes + 16, l1);
    for (; col < dim_size; ++col) {
      const float v = row[col];
      if (std::isnan(v)) return false;
      float& slot = lanes[col & 31];
      if constexpr (Largest) { if (v > slot) slot = v; }
      else { if (v < slot) slot = v; }
    }
    if constexpr (Largest) {
      std::nth_element(lanes, lanes + (k - 1), lanes + 32, std::greater<float>{});
    } else {
      std::nth_element(lanes, lanes + (k - 1), lanes + 32, std::less<float>{});
    }
  }
  const float T = lanes[k - 1];

  // Pass 2: exact ascending-index heap fill filtered by >= T (tightened to > heap[0]
  // once k elements are collected, preserving exact tie-breaking and catching all NaNs).
  int64_t filled = 0;
  col = 0;
  constexpr int kCmpGe = Largest ? _CMP_NLT_UQ : _CMP_NGT_UQ;
  constexpr int kCmpGt = Largest ? _CMP_NLE_UQ : _CMP_NGE_UQ;
  const __m512 vT = _mm512_set1_ps(T);
  for (; col + 32 <= dim_size && filled < k; col += 32) {
    const __mmask16 m0 = _mm512_cmp_ps_mask(_mm512_loadu_ps(row + col), vT, kCmpGe);
    const __mmask16 m1 = _mm512_cmp_ps_mask(_mm512_loadu_ps(row + col + 16), vT, kCmpGe);
    uint32_t m = static_cast<uint32_t>(m0) | (static_cast<uint32_t>(m1) << 16);
    while (m != 0u) {
      const int bit = __builtin_ctz(m);
      m &= m - 1u;
      const int64_t c = col + bit;
      const float v = row[c];
      if (std::isnan(v)) return false;
      if (filled < k) {
        topk_heap_push_init_f32<Largest>(heap, filled, v, c);
      } else if (Largest ? (v > heap[0].first) : (v < heap[0].first)) {
        topk_heap_replace_root_f32<Largest>(heap, k, v, c);
      }
    }
  }
  if (filled == k) {
    __m512 vthresh = _mm512_set1_ps(heap[0].first);
    for (; col + 32 <= dim_size; col += 32) {
      const __mmask16 m0 = _mm512_cmp_ps_mask(_mm512_loadu_ps(row + col), vthresh, kCmpGt);
      const __mmask16 m1 = _mm512_cmp_ps_mask(_mm512_loadu_ps(row + col + 16), vthresh, kCmpGt);
      uint32_t m = static_cast<uint32_t>(m0) | (static_cast<uint32_t>(m1) << 16);
      if (__builtin_expect(m != 0u, 0)) {
        do {
          const int bit = __builtin_ctz(m);
          m &= m - 1u;
          const int64_t c = col + bit;
          const float v = row[c];
          if (std::isnan(v)) return false;
          if (Largest ? (v > heap[0].first) : (v < heap[0].first)) {
            topk_heap_replace_root_f32<Largest>(heap, k, v, c);
          }
        } while (m != 0u);
        vthresh = _mm512_set1_ps(heap[0].first);
      }
    }
  }
  for (; col < dim_size; ++col) {
    const float v = row[col];
    if (std::isnan(v)) return false;
    if (filled < k) {
      if (Largest ? (v >= T) : (v <= T)) {
        topk_heap_push_init_f32<Largest>(heap, filled, v, col);
      }
    } else if (Largest ? (v > heap[0].first) : (v < heap[0].first)) {
      topk_heap_replace_root_f32<Largest>(heap, k, v, col);
    }
  }
  return filled == k;
}

template <bool Largest>
__attribute__((target("avx2"), noinline))
static bool fill_topk_heap_f32_avx2(const float* __restrict row,
                                    int64_t dim_size,
                                    std::pair<float, int64_t>* heap,
                                    int64_t k) {
  __m256 l0 = _mm256_loadu_ps(row + 0);
  __m256 l1 = _mm256_loadu_ps(row + 8);
  __m256 l2 = _mm256_loadu_ps(row + 16);
  __m256 l3 = _mm256_loadu_ps(row + 24);
  int64_t col = 32;
  for (; col + 32 <= dim_size; col += 32) {
    const __m256 v0 = _mm256_loadu_ps(row + col);
    const __m256 v1 = _mm256_loadu_ps(row + col + 8);
    const __m256 v2 = _mm256_loadu_ps(row + col + 16);
    const __m256 v3 = _mm256_loadu_ps(row + col + 24);
    if constexpr (Largest) {
      l0 = _mm256_max_ps(l0, v0);
      l1 = _mm256_max_ps(l1, v1);
      l2 = _mm256_max_ps(l2, v2);
      l3 = _mm256_max_ps(l3, v3);
    } else {
      l0 = _mm256_min_ps(l0, v0);
      l1 = _mm256_min_ps(l1, v1);
      l2 = _mm256_min_ps(l2, v2);
      l3 = _mm256_min_ps(l3, v3);
    }
  }
  const __m256 lnan = _mm256_or_ps(
      _mm256_or_ps(_mm256_cmp_ps(l0, l0, _CMP_UNORD_Q), _mm256_cmp_ps(l1, l1, _CMP_UNORD_Q)),
      _mm256_or_ps(_mm256_cmp_ps(l2, l2, _CMP_UNORD_Q), _mm256_cmp_ps(l3, l3, _CMP_UNORD_Q)));
  if (__builtin_expect(_mm256_movemask_ps(lnan) != 0, 0)) return false;

  alignas(32) float lanes[32];
  if (k <= 16) {
    if constexpr (Largest) {
      l0 = _mm256_max_ps(l0, l2);
      l1 = _mm256_max_ps(l1, l3);
    } else {
      l0 = _mm256_min_ps(l0, l2);
      l1 = _mm256_min_ps(l1, l3);
    }
    _mm256_store_ps(lanes, l0);
    _mm256_store_ps(lanes + 8, l1);
    for (; col < dim_size; ++col) {
      const float v = row[col];
      if (std::isnan(v)) return false;
      float& slot = lanes[col & 15];
      if constexpr (Largest) { if (v > slot) slot = v; }
      else { if (v < slot) slot = v; }
    }
    if constexpr (Largest) {
      std::nth_element(lanes, lanes + (k - 1), lanes + 16, std::greater<float>{});
    } else {
      std::nth_element(lanes, lanes + (k - 1), lanes + 16, std::less<float>{});
    }
  } else {
    _mm256_store_ps(lanes, l0);
    _mm256_store_ps(lanes + 8, l1);
    _mm256_store_ps(lanes + 16, l2);
    _mm256_store_ps(lanes + 24, l3);
    for (; col < dim_size; ++col) {
      const float v = row[col];
      if (std::isnan(v)) return false;
      float& slot = lanes[col & 31];
      if constexpr (Largest) { if (v > slot) slot = v; }
      else { if (v < slot) slot = v; }
    }
    if constexpr (Largest) {
      std::nth_element(lanes, lanes + (k - 1), lanes + 32, std::greater<float>{});
    } else {
      std::nth_element(lanes, lanes + (k - 1), lanes + 32, std::less<float>{});
    }
  }
  const float T = lanes[k - 1];

  int64_t filled = 0;
  col = 0;
  constexpr int kCmpGe = Largest ? _CMP_NLT_UQ : _CMP_NGT_UQ;
  constexpr int kCmpGt = Largest ? _CMP_NLE_UQ : _CMP_NGE_UQ;
  const __m256 vT = _mm256_set1_ps(T);
  for (; col + 32 <= dim_size && filled < k; col += 32) {
    const uint32_t m0 = static_cast<uint32_t>(
        _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row + col), vT, kCmpGe)));
    const uint32_t m1 = static_cast<uint32_t>(
        _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row + col + 8), vT, kCmpGe)));
    const uint32_t m2 = static_cast<uint32_t>(
        _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row + col + 16), vT, kCmpGe)));
    const uint32_t m3 = static_cast<uint32_t>(
        _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row + col + 24), vT, kCmpGe)));
    uint32_t m = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
    while (m != 0u) {
      const int bit = __builtin_ctz(m);
      m &= m - 1u;
      const int64_t c = col + bit;
      const float v = row[c];
      if (std::isnan(v)) return false;
      if (filled < k) {
        topk_heap_push_init_f32<Largest>(heap, filled, v, c);
      } else if (Largest ? (v > heap[0].first) : (v < heap[0].first)) {
        topk_heap_replace_root_f32<Largest>(heap, k, v, c);
      }
    }
  }
  if (filled == k) {
    __m256 vthresh = _mm256_set1_ps(heap[0].first);
    for (; col + 32 <= dim_size; col += 32) {
      const uint32_t m0 = static_cast<uint32_t>(
          _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row + col), vthresh, kCmpGt)));
      const uint32_t m1 = static_cast<uint32_t>(
          _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row + col + 8), vthresh, kCmpGt)));
      const uint32_t m2 = static_cast<uint32_t>(
          _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row + col + 16), vthresh, kCmpGt)));
      const uint32_t m3 = static_cast<uint32_t>(
          _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row + col + 24), vthresh, kCmpGt)));
      uint32_t m = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
      if (__builtin_expect(m != 0u, 0)) {
        do {
          const int bit = __builtin_ctz(m);
          m &= m - 1u;
          const int64_t c = col + bit;
          const float v = row[c];
          if (std::isnan(v)) return false;
          if (Largest ? (v > heap[0].first) : (v < heap[0].first)) {
            topk_heap_replace_root_f32<Largest>(heap, k, v, c);
          }
        } while (m != 0u);
        vthresh = _mm256_set1_ps(heap[0].first);
      }
    }
  }
  for (; col < dim_size; ++col) {
    const float v = row[col];
    if (std::isnan(v)) return false;
    if (filled < k) {
      if (Largest ? (v >= T) : (v <= T)) {
        topk_heap_push_init_f32<Largest>(heap, filled, v, col);
      }
    } else if (Largest ? (v > heap[0].first) : (v < heap[0].first)) {
      topk_heap_replace_root_f32<Largest>(heap, k, v, col);
    }
  }
  return filled == k;
}
#elif defined(__aarch64__)
template <bool Largest>
static inline bool fill_topk_heap_f32_neon(const float* __restrict row,
                                           int64_t dim_size,
                                           std::pair<float, int64_t>* heap,
                                           int64_t k) {
  // Pass 1: 16-lane (k <= 16, zero callee-saved spills) or 32-lane vertical max/min.
  // ARM64 vmaxq_f32 / vminq_f32 propagate NaNs, so one final NaN check catches all vector NaNs.
  alignas(16) float lanes[32];
  int64_t col = 0;
  if (k <= 16) {
    float32x4_t l0 = vld1q_f32(row + 0);
    float32x4_t l1 = vld1q_f32(row + 4);
    float32x4_t l2 = vld1q_f32(row + 8);
    float32x4_t l3 = vld1q_f32(row + 12);
    col = 16;
    for (; col + 16 <= dim_size; col += 16) {
      const float32x4_t v0 = vld1q_f32(row + col);
      const float32x4_t v1 = vld1q_f32(row + col + 4);
      const float32x4_t v2 = vld1q_f32(row + col + 8);
      const float32x4_t v3 = vld1q_f32(row + col + 12);
      if constexpr (Largest) {
        l0 = vmaxq_f32(l0, v0);
        l1 = vmaxq_f32(l1, v1);
        l2 = vmaxq_f32(l2, v2);
        l3 = vmaxq_f32(l3, v3);
      } else {
        l0 = vminq_f32(l0, v0);
        l1 = vminq_f32(l1, v1);
        l2 = vminq_f32(l2, v2);
        l3 = vminq_f32(l3, v3);
      }
    }
    const uint32x4_t ord = vandq_u32(
        vandq_u32(vceqq_f32(l0, l0), vceqq_f32(l1, l1)),
        vandq_u32(vceqq_f32(l2, l2), vceqq_f32(l3, l3)));
    if (__builtin_expect(vminvq_u32(ord) == 0u, 0)) return false;
    vst1q_f32(lanes + 0, l0);
    vst1q_f32(lanes + 4, l1);
    vst1q_f32(lanes + 8, l2);
    vst1q_f32(lanes + 12, l3);
    for (; col < dim_size; ++col) {
      const float v = row[col];
      if (std::isnan(v)) return false;
      float& slot = lanes[col & 15];
      if constexpr (Largest) { if (v > slot) slot = v; }
      else { if (v < slot) slot = v; }
    }
    if constexpr (Largest) {
      std::nth_element(lanes, lanes + (k - 1), lanes + 16, std::greater<float>{});
    } else {
      std::nth_element(lanes, lanes + (k - 1), lanes + 16, std::less<float>{});
    }
  } else {
    float32x4_t l0 = vld1q_f32(row + 0), l1 = vld1q_f32(row + 4);
    float32x4_t l2 = vld1q_f32(row + 8), l3 = vld1q_f32(row + 12);
    float32x4_t l4 = vld1q_f32(row + 16), l5 = vld1q_f32(row + 20);
    float32x4_t l6 = vld1q_f32(row + 24), l7 = vld1q_f32(row + 28);
    col = 32;
    for (; col + 32 <= dim_size; col += 32) {
      if constexpr (Largest) {
        l0 = vmaxq_f32(l0, vld1q_f32(row + col + 0));
        l1 = vmaxq_f32(l1, vld1q_f32(row + col + 4));
        l2 = vmaxq_f32(l2, vld1q_f32(row + col + 8));
        l3 = vmaxq_f32(l3, vld1q_f32(row + col + 12));
        l4 = vmaxq_f32(l4, vld1q_f32(row + col + 16));
        l5 = vmaxq_f32(l5, vld1q_f32(row + col + 20));
        l6 = vmaxq_f32(l6, vld1q_f32(row + col + 24));
        l7 = vmaxq_f32(l7, vld1q_f32(row + col + 28));
      } else {
        l0 = vminq_f32(l0, vld1q_f32(row + col + 0));
        l1 = vminq_f32(l1, vld1q_f32(row + col + 4));
        l2 = vminq_f32(l2, vld1q_f32(row + col + 8));
        l3 = vminq_f32(l3, vld1q_f32(row + col + 12));
        l4 = vminq_f32(l4, vld1q_f32(row + col + 16));
        l5 = vminq_f32(l5, vld1q_f32(row + col + 20));
        l6 = vminq_f32(l6, vld1q_f32(row + col + 24));
        l7 = vminq_f32(l7, vld1q_f32(row + col + 28));
      }
    }
    const uint32x4_t ord0 = vandq_u32(
        vandq_u32(vceqq_f32(l0, l0), vceqq_f32(l1, l1)),
        vandq_u32(vceqq_f32(l2, l2), vceqq_f32(l3, l3)));
    const uint32x4_t ord1 = vandq_u32(
        vandq_u32(vceqq_f32(l4, l4), vceqq_f32(l5, l5)),
        vandq_u32(vceqq_f32(l6, l6), vceqq_f32(l7, l7)));
    if (__builtin_expect(vminvq_u32(vandq_u32(ord0, ord1)) == 0u, 0)) return false;
    vst1q_f32(lanes + 0, l0); vst1q_f32(lanes + 4, l1);
    vst1q_f32(lanes + 8, l2); vst1q_f32(lanes + 12, l3);
    vst1q_f32(lanes + 16, l4); vst1q_f32(lanes + 20, l5);
    vst1q_f32(lanes + 24, l6); vst1q_f32(lanes + 28, l7);
    for (; col < dim_size; ++col) {
      const float v = row[col];
      if (std::isnan(v)) return false;
      float& slot = lanes[col & 31];
      if constexpr (Largest) { if (v > slot) slot = v; }
      else { if (v < slot) slot = v; }
    }
    if constexpr (Largest) {
      std::nth_element(lanes, lanes + (k - 1), lanes + 32, std::greater<float>{});
    } else {
      std::nth_element(lanes, lanes + (k - 1), lanes + 32, std::less<float>{});
    }
  }
  const float T = lanes[k - 1];

  int64_t filled = 0;
  col = 0;
  const float32x4_t vT = vdupq_n_f32(T);
  for (; col + 16 <= dim_size && filled < k; col += 16) {
    const float32x4_t v0 = vld1q_f32(row + col);
    const float32x4_t v1 = vld1q_f32(row + col + 4);
    const float32x4_t v2 = vld1q_f32(row + col + 8);
    const float32x4_t v3 = vld1q_f32(row + col + 12);
    const uint32x4_t c0 = Largest ? vmvnq_u32(vcltq_f32(v0, vT)) : vmvnq_u32(vcgtq_f32(v0, vT));
    const uint32x4_t c1 = Largest ? vmvnq_u32(vcltq_f32(v1, vT)) : vmvnq_u32(vcgtq_f32(v1, vT));
    const uint32x4_t c2 = Largest ? vmvnq_u32(vcltq_f32(v2, vT)) : vmvnq_u32(vcgtq_f32(v2, vT));
    const uint32x4_t c3 = Largest ? vmvnq_u32(vcltq_f32(v3, vT)) : vmvnq_u32(vcgtq_f32(v3, vT));
    const uint32x4_t any = vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3));
    if (__builtin_expect(vmaxvq_u32(any) != 0u, 0)) {
      for (int64_t c = col; c < col + 16; ++c) {
        const float v = row[c];
        if (std::isnan(v)) return false;
        if (filled < k) {
          if (Largest ? (v >= T) : (v <= T)) {
            topk_heap_push_init_f32<Largest>(heap, filled, v, c);
          }
        } else if (Largest ? (v > heap[0].first) : (v < heap[0].first)) {
          topk_heap_replace_root_f32<Largest>(heap, k, v, c);
        }
      }
    }
  }
  if (filled == k) {
    float32x4_t vthresh = vdupq_n_f32(heap[0].first);
    for (; col + 16 <= dim_size; col += 16) {
      const float32x4_t v0 = vld1q_f32(row + col);
      const float32x4_t v1 = vld1q_f32(row + col + 4);
      const float32x4_t v2 = vld1q_f32(row + col + 8);
      const float32x4_t v3 = vld1q_f32(row + col + 12);
      const uint32x4_t c0 = Largest ? vmvnq_u32(vcleq_f32(v0, vthresh)) : vmvnq_u32(vcgeq_f32(v0, vthresh));
      const uint32x4_t c1 = Largest ? vmvnq_u32(vcleq_f32(v1, vthresh)) : vmvnq_u32(vcgeq_f32(v1, vthresh));
      const uint32x4_t c2 = Largest ? vmvnq_u32(vcleq_f32(v2, vthresh)) : vmvnq_u32(vcgeq_f32(v2, vthresh));
      const uint32x4_t c3 = Largest ? vmvnq_u32(vcleq_f32(v3, vthresh)) : vmvnq_u32(vcgeq_f32(v3, vthresh));
      const uint32x4_t any = vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3));
      if (__builtin_expect(vmaxvq_u32(any) != 0u, 0)) {
        for (int64_t c = col; c < col + 16; ++c) {
          const float v = row[c];
          if (std::isnan(v)) return false;
          if (Largest ? (v > heap[0].first) : (v < heap[0].first)) {
            topk_heap_replace_root_f32<Largest>(heap, k, v, c);
          }
        }
        vthresh = vdupq_n_f32(heap[0].first);
      }
    }
  }
  for (; col < dim_size; ++col) {
    const float v = row[col];
    if (std::isnan(v)) return false;
    if (filled < k) {
      if (Largest ? (v >= T) : (v <= T)) {
        topk_heap_push_init_f32<Largest>(heap, filled, v, col);
      }
    } else if (Largest ? (v > heap[0].first) : (v < heap[0].first)) {
      topk_heap_replace_root_f32<Largest>(heap, k, v, col);
    }
  }
  return filled == k;
}
#endif

template <bool Largest>
void topk_f32_lastdim_fast(const float* __restrict input_data,
                           float* __restrict value_data,
                           int64_t* __restrict index_data,
                           int64_t outer, int64_t dim_size,
                           int64_t k, bool sorted) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  static const bool has_avx512 = ::tp_cpu_supports_avx512();
  static const bool has_avx2 = ::tp_cpu_supports_avx2();
#endif
  auto run_range = [&](int64_t rb, int64_t re) {
    std::pair<float, int64_t> heap[32];
    std::vector<std::pair<float, int64_t>> queue;
    for (int64_t row = rb; row < re; ++row) {
      const float* row_in = input_data + row * dim_size;
      float* row_val = value_data + row * k;
      int64_t* row_idx = index_data + row * k;
      bool clean = false;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
      if (has_avx512) {
        clean = fill_topk_heap_f32_avx512<Largest>(row_in, dim_size, heap, k);
      } else if (has_avx2) {
        clean = fill_topk_heap_f32_avx2<Largest>(row_in, dim_size, heap, k);
      } else {
        clean = fill_topk_heap<float, float, Largest>(row_in, 0, 1, dim_size, heap, k);
      }
#elif defined(__aarch64__)
      clean = fill_topk_heap_f32_neon<Largest>(row_in, dim_size, heap, k);
#else
      clean = fill_topk_heap<float, float, Largest>(row_in, 0, 1, dim_size, heap, k);
#endif
      if (__builtin_expect(clean, 1)) {
        std::sort(heap, heap + k, TopKTotalOrder<float, Largest>{});
        for (int64_t c = 0; c < k; ++c) {
          row_val[c] = heap[c].first;
          row_idx[c] = heap[c].second;
        }
        continue;
      }
      if (queue.size() < static_cast<size_t>(dim_size)) {
        queue.resize(static_cast<size_t>(dim_size));
      }
      for (int64_t c = 0; c < dim_size; ++c) {
        queue[static_cast<size_t>(c)] = {row_in[c], c};
      }
      select_topk_dir<float, true>(queue, k, sorted, Largest);
      for (int64_t c = 0; c < k; ++c) {
        row_val[c] = queue[static_cast<size_t>(c)].first;
        row_idx[c] = queue[static_cast<size_t>(c)].second;
      }
    }
  };
  const int64_t total_elems = outer * dim_size;
  if (total_elems <= parallel::GRAIN_SIZE || outer <= 1 ||
      parallel::get_num_threads() <= 1 || parallel::in_parallel_region()) {
    run_range(0, outer);
  } else {
    const int64_t row_grain = std::max<int64_t>(1, parallel::GRAIN_SIZE / dim_size);
    parallel::parallel_for(0, outer, row_grain, run_range);
  }
}

template <typename scalar_t, typename accscalar_t>
void topk_kernel_cpu_impl(const Tensor& input, Tensor& values, Tensor& indices,
                          int64_t k, bool largest, bool sorted,
                          int64_t outer, int64_t inner, int64_t dim_size) {
  using elem_t = std::pair<accscalar_t, int64_t>;
  const scalar_t* input_data = input.data_ptr<scalar_t>();
  scalar_t* value_data = values.data_ptr<scalar_t>();
  int64_t* index_data = indices.data_ptr<int64_t>();
  const int64_t rows = outer * inner;
  if (rows == 0 || k == 0) return;
  // A row is long enough relative to k for the bounded walk to pay for itself.
  // Below that the queue is already small, and sifting a heap whose depth grows
  // with k costs more than the partition it would replace.
  const bool use_heap = k * 32 <= dim_size;

#pragma omp parallel
  {
    // Only a row that meets a NaN needs the full queue, so its pages are touched
    // on the first such row rather than by every thread up front.
    std::vector<elem_t> queue;
    std::vector<elem_t> heap;
    if (use_heap) heap.resize(static_cast<size_t>(k));
#pragma omp for schedule(static)
    for (int64_t row = 0; row < rows; ++row) {
      const int64_t outer_index = row / inner;
      const int64_t inner_index = row % inner;
      const int64_t input_base = outer_index * dim_size * inner + inner_index;
      const int64_t output_base = outer_index * k * inner + inner_index;
      bool row_is_clean = false;
      if (use_heap) {
        elem_t* slots = heap.data();
        row_is_clean = largest
            ? fill_topk_heap<scalar_t, accscalar_t, true>(
                  input_data, input_base, inner, dim_size, slots, k)
            : fill_topk_heap<scalar_t, accscalar_t, false>(
                  input_data, input_base, inner, dim_size, slots, k);
        if (row_is_clean) {
          // The full-queue route answers this row in order even when the caller
          // did not ask for it, because that is what a partial sort leaves behind;
          // the bounded walk keeps that answer instead of a heap order.
          if (largest) {
            std::sort(heap.begin(), heap.end(),
                      TopKTotalOrder<accscalar_t, true>{});
          } else {
            std::sort(heap.begin(), heap.end(),
                      TopKTotalOrder<accscalar_t, false>{});
          }
          for (int64_t column = 0; column < k; ++column) {
            value_data[output_base + column * inner] =
                static_cast<scalar_t>(heap[static_cast<size_t>(column)].first);
            index_data[output_base + column * inner] =
                heap[static_cast<size_t>(column)].second;
          }
          continue;
        }
      }
      if (queue.size() < static_cast<size_t>(dim_size)) {
        queue.resize(static_cast<size_t>(dim_size));
      }
      bool has_nan = false;
      for (int64_t column = 0; column < dim_size; ++column) {
        const accscalar_t value = static_cast<accscalar_t>(
            input_data[input_base + column * inner]);
        queue[static_cast<size_t>(column)] = {value, column};
        has_nan |= topk_is_nan(value);
      }
      if (has_nan) {
        select_topk_dir<accscalar_t, true>(queue, k, sorted, largest);
      } else {
        select_topk_dir<accscalar_t, false>(queue, k, sorted, largest);
      }
      for (int64_t column = 0; column < k; ++column) {
        value_data[output_base + column * inner] =
            static_cast<scalar_t>(queue[static_cast<size_t>(column)].first);
        index_data[output_base + column * inner] =
            queue[static_cast<size_t>(column)].second;
      }
    }
  }
}

} // namespace

std::tuple<Tensor, Tensor> topk_kernel_cpu(const Tensor& self, int64_t k, int64_t dim,
                                           bool largest, bool sorted, int64_t impl) {
  if (isQuantizedType(self.dtype())) {
    quantized::q_scale(self);
    auto result = topk_kernel_cpu(quantized::storage_view(self), k, dim, largest, sorted, impl);
    return {quantized::with_quantizer(std::get<0>(result), self), std::get<1>(result)};
  }
  (void)impl;
  Tensor input = self.contiguous();
  const int64_t ndim = input.dim();
  if (ndim == 0) {
    TP_CHECK(dim == 0 || dim == -1, "topk: dimension out of range");
  } else {
    if (dim < 0) dim += ndim;
    TP_CHECK(dim >= 0 && dim < ndim, "topk: dimension out of range");
  }
  const int64_t dim_size = ndim == 0 ? 1 : input.size(dim);
  if (k < 0 || k > dim_size) {
    TP_THROW(RuntimeError, "topk: k must be in [0, dimension size]");
  }

  std::vector<int64_t> shape = static_cast<std::vector<int64_t>>(input.shape());
  if (ndim != 0) shape[static_cast<size_t>(dim)] = k;
  Tensor values;
  Tensor indices;
  if (input.device().is_cpu() && subByteElementPerByte(input.dtype()) == 1) {
    int64_t out_numel = 1;
    for (int64_t s : shape) out_numel *= s;
    Storage v_storage(static_cast<size_t>(out_numel) * elementSize(input.dtype()),
                      getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
    Storage i_storage(static_cast<size_t>(out_numel) * sizeof(int64_t),
                      getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
    std::vector<int64_t> idx_shape = shape;
    values = Tensor(make_intrusive<TensorImpl>(
        std::move(v_storage), std::move(shape), input.dtype()));
    indices = Tensor(make_intrusive<TensorImpl>(
        std::move(i_storage), std::move(idx_shape), DType::Int64));
  } else {
    values = Tensor::empty(shape, input.dtype(), input.device());
    indices = Tensor::empty(shape, DType::Int64, input.device());
  }
  if (k == 0 || input.numel() == 0) return {values, indices};

  int64_t outer = 1;
  int64_t inner = 1;
  for (int64_t axis = 0; axis < (ndim == 0 ? 0 : dim); ++axis) outer *= input.size(axis);
  for (int64_t axis = ndim == 0 ? 0 : dim + 1; axis < ndim; ++axis) inner *= input.size(axis);

  if (input.dtype() == DType::Float32 && inner == 1 && k >= 1 && k <= 32 &&
      k * 16 <= dim_size && dim_size >= 64) {
    if (largest) {
      topk_f32_lastdim_fast<true>(input.data_ptr<float>(), values.data_ptr<float>(),
                                  indices.data_ptr<int64_t>(), outer, dim_size, k, sorted);
    } else {
      topk_f32_lastdim_fast<false>(input.data_ptr<float>(), values.data_ptr<float>(),
                                   indices.data_ptr<int64_t>(), outer, dim_size, k, sorted);
    }
    return {values, indices};
  }

  switch (input.dtype()) {
    case DType::UInt8:
      topk_kernel_cpu_impl<uint8_t, uint8_t>(input, values, indices, k, largest, sorted, outer, inner, dim_size);
      break;
    case DType::Int8:
      topk_kernel_cpu_impl<int8_t, int8_t>(input, values, indices, k, largest, sorted, outer, inner, dim_size);
      break;
    case DType::Int16:
      topk_kernel_cpu_impl<int16_t, int16_t>(input, values, indices, k, largest, sorted, outer, inner, dim_size);
      break;
    case DType::Int32:
      topk_kernel_cpu_impl<int32_t, int32_t>(input, values, indices, k, largest, sorted, outer, inner, dim_size);
      break;
    case DType::Int64:
      topk_kernel_cpu_impl<int64_t, int64_t>(input, values, indices, k, largest, sorted, outer, inner, dim_size);
      break;
    case DType::UInt16:
      topk_kernel_cpu_impl<uint16_t, uint16_t>(input, values, indices, k, largest, sorted, outer, inner, dim_size);
      break;
    case DType::UInt32:
      topk_kernel_cpu_impl<uint32_t, uint32_t>(input, values, indices, k, largest, sorted, outer, inner, dim_size);
      break;
    case DType::UInt64:
      topk_kernel_cpu_impl<uint64_t, uint64_t>(input, values, indices, k, largest, sorted, outer, inner, dim_size);
      break;
    case DType::Float16:
      topk_kernel_cpu_impl<Half, Half>(input, values, indices, k, largest, sorted, outer, inner, dim_size);
      break;
    case DType::BFloat16:
      topk_kernel_cpu_impl<BFloat16, float>(input, values, indices, k, largest, sorted, outer, inner, dim_size);
      break;
    case DType::Float32:
      topk_kernel_cpu_impl<float, float>(input, values, indices, k, largest, sorted, outer, inner, dim_size);
      break;
    case DType::Float64:
      topk_kernel_cpu_impl<double, double>(input, values, indices, k, largest, sorted, outer, inner, dim_size);
      break;
    case DType::Bool:
    case DType::ComplexFloat:
    case DType::ComplexDouble:
    case DType::ComplexHalf:
    case DType::BComplex32:
    case DType::Float8_e4m3fn:
    case DType::Float8_e5m2:
    case DType::Float8_e4m3fnuz:
    case DType::Float8_e5m2fnuz:
    case DType::Float8_e8m0fnu:
    case DType::Undefined:
    case DType::NumOptions:
      TP_THROW(NotImplementedError, "topk: unsupported dtype");
  }
  return {values, indices};
}

TENSORPLAY_LIBRARY_IMPL(CPU, TopKKernels) {
  m.impl("topk", topk_kernel_cpu);
}

} // namespace cpu
} // namespace tensorplay
