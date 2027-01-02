#include "Tensor.h"
#include "Allocator.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "Parallel.h"
#include "cpu/VecUnary.h"

#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tensorplay {
namespace cpu {
namespace {

using namespace tensorplay::parallel;

// ------------------------------------------------------------------
// Horizontal batch scheduling for foreach ops.
//
// The naive map-over-tensors schedule pays one dispatcher round trip and
// one parallel-region barrier per tensor; a transformer-like group of 100
// small (128,128) tensors therefore runs serialized behind the slowest
// worker.  These helpers flatten every tensor into one chunked work list
// and schedule that list exactly once with plain vectorizable loops.
// They require a uniform contiguous fp32/fp64 CPU group and fall back to
// the per-tensor dispatcher path otherwise.
// ------------------------------------------------------------------

constexpr int64_t kForeachGrain = 32768;

inline Tensor alloc_contiguous_cpu_foreach(const Tensor& like, DType dt,
                                           std::vector<int64_t>& shape_buf) {
    const IntArrayRef sz = like.sizes();
    shape_buf.assign(sz.begin(), sz.end());
    const size_t nbytes = static_cast<size_t>(like.numel()) * elementSize(dt);
    Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
    auto impl = make_intrusive<TensorImpl>(std::move(storage), shape_buf, dt);
    return Tensor(std::move(impl));
}

inline Tensor alloc_contiguous_cpu_foreach(const Tensor& like, DType dt) {
    std::vector<int64_t> shape_buf;
    return alloc_contiguous_cpu_foreach(like, dt, shape_buf);
}

inline Tensor alloc_scalar_cpu_foreach(DType dt) {
    static const std::vector<int64_t> kEmptyShape;
    Storage storage(elementSize(dt), getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
    auto impl = make_intrusive<TensorImpl>(std::move(storage), kEmptyShape, dt);
    return Tensor(std::move(impl));
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
inline bool foreach_has_avx512f() {
    static const bool ok = __builtin_cpu_supports("avx512f") != 0;
    return ok;
}

__attribute__((target("avx512f"), noinline))
void foreach_binop_f32_avx512(int op_kind, float* __restrict o, const float* __restrict x,
                              const float* __restrict y, float alpha, int64_t b, int64_t e,
                              bool stream_store = false) {
    int64_t i = b;
    const __m512 va = _mm512_set1_ps(alpha);
    const bool use_nt = stream_store && (e - b >= 256) &&
                        (o != x) && (o != y) &&
                        ((reinterpret_cast<uintptr_t>(o) & 3u) == 0);
    if (use_nt && (op_kind == 0 || op_kind == 1 || op_kind == 2)) {
        while (i < e && (reinterpret_cast<uintptr_t>(o + i) & 63u) != 0) {
            if (op_kind == 0) o[i] = x[i] + y[i];
            else if (op_kind == 1) o[i] = x[i] + alpha * y[i];
            else o[i] = x[i] * y[i];
            ++i;
        }
        if (op_kind == 0) {
            for (; i + 64 <= e; i += 64) {
                _mm512_stream_ps(o + i,      _mm512_add_ps(_mm512_loadu_ps(x + i),      _mm512_loadu_ps(y + i)));
                _mm512_stream_ps(o + i + 16, _mm512_add_ps(_mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(y + i + 16)));
                _mm512_stream_ps(o + i + 32, _mm512_add_ps(_mm512_loadu_ps(x + i + 32), _mm512_loadu_ps(y + i + 32)));
                _mm512_stream_ps(o + i + 48, _mm512_add_ps(_mm512_loadu_ps(x + i + 48), _mm512_loadu_ps(y + i + 48)));
            }
            for (; i + 16 <= e; i += 16) _mm512_stream_ps(o + i, _mm512_add_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
            _mm_sfence();
            for (; i < e; ++i) o[i] = x[i] + y[i];
        } else if (op_kind == 1) {
            for (; i + 64 <= e; i += 64) {
                _mm512_stream_ps(o + i,      _mm512_fmadd_ps(va, _mm512_loadu_ps(y + i),      _mm512_loadu_ps(x + i)));
                _mm512_stream_ps(o + i + 16, _mm512_fmadd_ps(va, _mm512_loadu_ps(y + i + 16), _mm512_loadu_ps(x + i + 16)));
                _mm512_stream_ps(o + i + 32, _mm512_fmadd_ps(va, _mm512_loadu_ps(y + i + 32), _mm512_loadu_ps(x + i + 32)));
                _mm512_stream_ps(o + i + 48, _mm512_fmadd_ps(va, _mm512_loadu_ps(y + i + 48), _mm512_loadu_ps(x + i + 48)));
            }
            for (; i + 16 <= e; i += 16) _mm512_stream_ps(o + i, _mm512_fmadd_ps(va, _mm512_loadu_ps(y + i), _mm512_loadu_ps(x + i)));
            _mm_sfence();
            for (; i < e; ++i) o[i] = x[i] + alpha * y[i];
        } else {
            for (; i + 64 <= e; i += 64) {
                _mm512_stream_ps(o + i,      _mm512_mul_ps(_mm512_loadu_ps(x + i),      _mm512_loadu_ps(y + i)));
                _mm512_stream_ps(o + i + 16, _mm512_mul_ps(_mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(y + i + 16)));
                _mm512_stream_ps(o + i + 32, _mm512_mul_ps(_mm512_loadu_ps(x + i + 32), _mm512_loadu_ps(y + i + 32)));
                _mm512_stream_ps(o + i + 48, _mm512_mul_ps(_mm512_loadu_ps(x + i + 48), _mm512_loadu_ps(y + i + 48)));
            }
            for (; i + 16 <= e; i += 16) _mm512_stream_ps(o + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
            _mm_sfence();
            for (; i < e; ++i) o[i] = x[i] * y[i];
        }
        return;
    }
    const uintptr_t dx = (reinterpret_cast<uintptr_t>(o) - reinterpret_cast<uintptr_t>(x)) & 4095u;
    const uintptr_t dy = (reinterpret_cast<uintptr_t>(o) - reinterpret_cast<uintptr_t>(y)) & 4095u;
    const bool use_bwd = !use_nt && (e - b >= 256) &&
                         (op_kind == 0 || op_kind == 1 || op_kind == 2) &&
                         (o != x) && (o != y) &&
                         (dx < 768u || dy < 768u) && dx <= 3328u && dy <= 3328u;
    if (use_bwd) {
        int64_t j = e;
        if (op_kind == 0) {
            for (; j - 64 >= b; j -= 64) {
                const __m512 r3 = _mm512_add_ps(_mm512_loadu_ps(x + j - 16), _mm512_loadu_ps(y + j - 16));
                const __m512 r2 = _mm512_add_ps(_mm512_loadu_ps(x + j - 32), _mm512_loadu_ps(y + j - 32));
                const __m512 r1 = _mm512_add_ps(_mm512_loadu_ps(x + j - 48), _mm512_loadu_ps(y + j - 48));
                const __m512 r0 = _mm512_add_ps(_mm512_loadu_ps(x + j - 64), _mm512_loadu_ps(y + j - 64));
                _mm512_storeu_ps(o + j - 16, r3);
                _mm512_storeu_ps(o + j - 32, r2);
                _mm512_storeu_ps(o + j - 48, r1);
                _mm512_storeu_ps(o + j - 64, r0);
            }
            for (; j - 16 >= b; j -= 16) _mm512_storeu_ps(o + j - 16, _mm512_add_ps(_mm512_loadu_ps(x + j - 16), _mm512_loadu_ps(y + j - 16)));
            for (int64_t t = b; t < j; ++t) o[t] = x[t] + y[t];
        } else if (op_kind == 1) {
            for (; j - 64 >= b; j -= 64) {
                const __m512 r3 = _mm512_fmadd_ps(va, _mm512_loadu_ps(y + j - 16), _mm512_loadu_ps(x + j - 16));
                const __m512 r2 = _mm512_fmadd_ps(va, _mm512_loadu_ps(y + j - 32), _mm512_loadu_ps(x + j - 32));
                const __m512 r1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(y + j - 48), _mm512_loadu_ps(x + j - 48));
                const __m512 r0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(y + j - 64), _mm512_loadu_ps(x + j - 64));
                _mm512_storeu_ps(o + j - 16, r3);
                _mm512_storeu_ps(o + j - 32, r2);
                _mm512_storeu_ps(o + j - 48, r1);
                _mm512_storeu_ps(o + j - 64, r0);
            }
            for (; j - 16 >= b; j -= 16) _mm512_storeu_ps(o + j - 16, _mm512_fmadd_ps(va, _mm512_loadu_ps(y + j - 16), _mm512_loadu_ps(x + j - 16)));
            for (int64_t t = b; t < j; ++t) o[t] = x[t] + alpha * y[t];
        } else {
            for (; j - 64 >= b; j -= 64) {
                const __m512 r3 = _mm512_mul_ps(_mm512_loadu_ps(x + j - 16), _mm512_loadu_ps(y + j - 16));
                const __m512 r2 = _mm512_mul_ps(_mm512_loadu_ps(x + j - 32), _mm512_loadu_ps(y + j - 32));
                const __m512 r1 = _mm512_mul_ps(_mm512_loadu_ps(x + j - 48), _mm512_loadu_ps(y + j - 48));
                const __m512 r0 = _mm512_mul_ps(_mm512_loadu_ps(x + j - 64), _mm512_loadu_ps(y + j - 64));
                _mm512_storeu_ps(o + j - 16, r3);
                _mm512_storeu_ps(o + j - 32, r2);
                _mm512_storeu_ps(o + j - 48, r1);
                _mm512_storeu_ps(o + j - 64, r0);
            }
            for (; j - 16 >= b; j -= 16) _mm512_storeu_ps(o + j - 16, _mm512_mul_ps(_mm512_loadu_ps(x + j - 16), _mm512_loadu_ps(y + j - 16)));
            for (int64_t t = b; t < j; ++t) o[t] = x[t] * y[t];
        }
        return;
    }
    if (op_kind == 0) {
        for (; i + 64 <= e; i += 64) {
            const __m512 r0 = _mm512_add_ps(_mm512_loadu_ps(x + i),      _mm512_loadu_ps(y + i));
            const __m512 r1 = _mm512_add_ps(_mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(y + i + 16));
            const __m512 r2 = _mm512_add_ps(_mm512_loadu_ps(x + i + 32), _mm512_loadu_ps(y + i + 32));
            const __m512 r3 = _mm512_add_ps(_mm512_loadu_ps(x + i + 48), _mm512_loadu_ps(y + i + 48));
            _mm512_storeu_ps(o + i,      r0);
            _mm512_storeu_ps(o + i + 16, r1);
            _mm512_storeu_ps(o + i + 32, r2);
            _mm512_storeu_ps(o + i + 48, r3);
        }
        for (; i + 16 <= e; i += 16) _mm512_storeu_ps(o + i, _mm512_add_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
        for (; i < e; ++i) o[i] = x[i] + y[i];
    } else if (op_kind == 1) {
        for (; i + 64 <= e; i += 64) {
            const __m512 r0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(y + i),      _mm512_loadu_ps(x + i));
            const __m512 r1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(y + i + 16), _mm512_loadu_ps(x + i + 16));
            const __m512 r2 = _mm512_fmadd_ps(va, _mm512_loadu_ps(y + i + 32), _mm512_loadu_ps(x + i + 32));
            const __m512 r3 = _mm512_fmadd_ps(va, _mm512_loadu_ps(y + i + 48), _mm512_loadu_ps(x + i + 48));
            _mm512_storeu_ps(o + i,      r0);
            _mm512_storeu_ps(o + i + 16, r1);
            _mm512_storeu_ps(o + i + 32, r2);
            _mm512_storeu_ps(o + i + 48, r3);
        }
        for (; i + 16 <= e; i += 16) _mm512_storeu_ps(o + i, _mm512_fmadd_ps(va, _mm512_loadu_ps(y + i), _mm512_loadu_ps(x + i)));
        for (; i < e; ++i) o[i] = x[i] + alpha * y[i];
    } else if (op_kind == 2) {
        for (; i + 64 <= e; i += 64) {
            const __m512 r0 = _mm512_mul_ps(_mm512_loadu_ps(x + i),      _mm512_loadu_ps(y + i));
            const __m512 r1 = _mm512_mul_ps(_mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(y + i + 16));
            const __m512 r2 = _mm512_mul_ps(_mm512_loadu_ps(x + i + 32), _mm512_loadu_ps(y + i + 32));
            const __m512 r3 = _mm512_mul_ps(_mm512_loadu_ps(x + i + 48), _mm512_loadu_ps(y + i + 48));
            _mm512_storeu_ps(o + i,      r0);
            _mm512_storeu_ps(o + i + 16, r1);
            _mm512_storeu_ps(o + i + 32, r2);
            _mm512_storeu_ps(o + i + 48, r3);
        }
        for (; i + 16 <= e; i += 16) _mm512_storeu_ps(o + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
        for (; i < e; ++i) o[i] = x[i] * y[i];
    } else {
        for (; i + 64 <= e; i += 64) {
            const __m512 r0 = _mm512_div_ps(_mm512_loadu_ps(x + i),      _mm512_loadu_ps(y + i));
            const __m512 r1 = _mm512_div_ps(_mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(y + i + 16));
            const __m512 r2 = _mm512_div_ps(_mm512_loadu_ps(x + i + 32), _mm512_loadu_ps(y + i + 32));
            const __m512 r3 = _mm512_div_ps(_mm512_loadu_ps(x + i + 48), _mm512_loadu_ps(y + i + 48));
            _mm512_storeu_ps(o + i,      r0);
            _mm512_storeu_ps(o + i + 16, r1);
            _mm512_storeu_ps(o + i + 32, r2);
            _mm512_storeu_ps(o + i + 48, r3);
        }
        for (; i + 16 <= e; i += 16) _mm512_storeu_ps(o + i, _mm512_div_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
        for (; i < e; ++i) o[i] = x[i] / y[i];
    }
}

__attribute__((target("avx512f"), noinline))
void foreach_binop_f64_avx512(int op_kind, double* __restrict o, const double* __restrict x,
                              const double* __restrict y, double alpha, int64_t b, int64_t e) {
    int64_t i = b;
    const __m512d va = _mm512_set1_pd(alpha);
    if (op_kind == 0) {
        for (; i + 32 <= e; i += 32) {
            const __m512d r0 = _mm512_add_pd(_mm512_loadu_pd(x + i),      _mm512_loadu_pd(y + i));
            const __m512d r1 = _mm512_add_pd(_mm512_loadu_pd(x + i + 8),  _mm512_loadu_pd(y + i + 8));
            const __m512d r2 = _mm512_add_pd(_mm512_loadu_pd(x + i + 16), _mm512_loadu_pd(y + i + 16));
            const __m512d r3 = _mm512_add_pd(_mm512_loadu_pd(x + i + 24), _mm512_loadu_pd(y + i + 24));
            _mm512_storeu_pd(o + i,      r0);
            _mm512_storeu_pd(o + i + 8,  r1);
            _mm512_storeu_pd(o + i + 16, r2);
            _mm512_storeu_pd(o + i + 24, r3);
        }
        for (; i + 8 <= e; i += 8) _mm512_storeu_pd(o + i, _mm512_add_pd(_mm512_loadu_pd(x + i), _mm512_loadu_pd(y + i)));
        for (; i < e; ++i) o[i] = x[i] + y[i];
    } else if (op_kind == 1) {
        for (; i + 32 <= e; i += 32) {
            const __m512d r0 = _mm512_fmadd_pd(va, _mm512_loadu_pd(y + i),      _mm512_loadu_pd(x + i));
            const __m512d r1 = _mm512_fmadd_pd(va, _mm512_loadu_pd(y + i + 8),  _mm512_loadu_pd(x + i + 8));
            const __m512d r2 = _mm512_fmadd_pd(va, _mm512_loadu_pd(y + i + 16), _mm512_loadu_pd(x + i + 16));
            const __m512d r3 = _mm512_fmadd_pd(va, _mm512_loadu_pd(y + i + 24), _mm512_loadu_pd(x + i + 24));
            _mm512_storeu_pd(o + i,      r0);
            _mm512_storeu_pd(o + i + 8,  r1);
            _mm512_storeu_pd(o + i + 16, r2);
            _mm512_storeu_pd(o + i + 24, r3);
        }
        for (; i + 8 <= e; i += 8) _mm512_storeu_pd(o + i, _mm512_fmadd_pd(va, _mm512_loadu_pd(y + i), _mm512_loadu_pd(x + i)));
        for (; i < e; ++i) o[i] = x[i] + alpha * y[i];
    } else if (op_kind == 2) {
        for (; i + 32 <= e; i += 32) {
            const __m512d r0 = _mm512_mul_pd(_mm512_loadu_pd(x + i),      _mm512_loadu_pd(y + i));
            const __m512d r1 = _mm512_mul_pd(_mm512_loadu_pd(x + i + 8),  _mm512_loadu_pd(y + i + 8));
            const __m512d r2 = _mm512_mul_pd(_mm512_loadu_pd(x + i + 16), _mm512_loadu_pd(y + i + 16));
            const __m512d r3 = _mm512_mul_pd(_mm512_loadu_pd(x + i + 24), _mm512_loadu_pd(y + i + 24));
            _mm512_storeu_pd(o + i,      r0);
            _mm512_storeu_pd(o + i + 8,  r1);
            _mm512_storeu_pd(o + i + 16, r2);
            _mm512_storeu_pd(o + i + 24, r3);
        }
        for (; i + 8 <= e; i += 8) _mm512_storeu_pd(o + i, _mm512_mul_pd(_mm512_loadu_pd(x + i), _mm512_loadu_pd(y + i)));
        for (; i < e; ++i) o[i] = x[i] * y[i];
    } else {
        for (; i + 32 <= e; i += 32) {
            const __m512d r0 = _mm512_div_pd(_mm512_loadu_pd(x + i),      _mm512_loadu_pd(y + i));
            const __m512d r1 = _mm512_div_pd(_mm512_loadu_pd(x + i + 8),  _mm512_loadu_pd(y + i + 8));
            const __m512d r2 = _mm512_div_pd(_mm512_loadu_pd(x + i + 16), _mm512_loadu_pd(y + i + 16));
            const __m512d r3 = _mm512_div_pd(_mm512_loadu_pd(x + i + 24), _mm512_loadu_pd(y + i + 24));
            _mm512_storeu_pd(o + i,      r0);
            _mm512_storeu_pd(o + i + 8,  r1);
            _mm512_storeu_pd(o + i + 16, r2);
            _mm512_storeu_pd(o + i + 24, r3);
        }
        for (; i + 8 <= e; i += 8) _mm512_storeu_pd(o + i, _mm512_div_pd(_mm512_loadu_pd(x + i), _mm512_loadu_pd(y + i)));
        for (; i < e; ++i) o[i] = x[i] / y[i];
    }
}

__attribute__((target("avx2,fma"), noinline))
void foreach_binop_f32_avx2(int op_kind, float* __restrict o, const float* __restrict x,
                            const float* __restrict y, float alpha, int64_t b, int64_t e,
                            bool stream_store = false) {
    int64_t i = b;
    const __m256 va = _mm256_set1_ps(alpha);
    const bool use_nt = stream_store && (e - b >= 256) &&
                        (o != x) && (o != y) &&
                        ((reinterpret_cast<uintptr_t>(o) & 3u) == 0);
    if (use_nt && (op_kind == 0 || op_kind == 1 || op_kind == 2)) {
        while (i < e && (reinterpret_cast<uintptr_t>(o + i) & 31u) != 0) {
            if (op_kind == 0) o[i] = x[i] + y[i];
            else if (op_kind == 1) o[i] = x[i] + alpha * y[i];
            else o[i] = x[i] * y[i];
            ++i;
        }
        if (op_kind == 0) {
            for (; i + 32 <= e; i += 32) {
                _mm256_stream_ps(o + i,      _mm256_add_ps(_mm256_loadu_ps(x + i),      _mm256_loadu_ps(y + i)));
                _mm256_stream_ps(o + i + 8,  _mm256_add_ps(_mm256_loadu_ps(x + i + 8),  _mm256_loadu_ps(y + i + 8)));
                _mm256_stream_ps(o + i + 16, _mm256_add_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16)));
                _mm256_stream_ps(o + i + 24, _mm256_add_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24)));
            }
            for (; i + 8 <= e; i += 8) _mm256_stream_ps(o + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
            _mm_sfence();
            for (; i < e; ++i) o[i] = x[i] + y[i];
        } else if (op_kind == 1) {
            for (; i + 32 <= e; i += 32) {
                _mm256_stream_ps(o + i,      _mm256_fmadd_ps(va, _mm256_loadu_ps(y + i),      _mm256_loadu_ps(x + i)));
                _mm256_stream_ps(o + i + 8,  _mm256_fmadd_ps(va, _mm256_loadu_ps(y + i + 8),  _mm256_loadu_ps(x + i + 8)));
                _mm256_stream_ps(o + i + 16, _mm256_fmadd_ps(va, _mm256_loadu_ps(y + i + 16), _mm256_loadu_ps(x + i + 16)));
                _mm256_stream_ps(o + i + 24, _mm256_fmadd_ps(va, _mm256_loadu_ps(y + i + 24), _mm256_loadu_ps(x + i + 24)));
            }
            for (; i + 8 <= e; i += 8) _mm256_stream_ps(o + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(y + i), _mm256_loadu_ps(x + i)));
            _mm_sfence();
            for (; i < e; ++i) o[i] = x[i] + alpha * y[i];
        } else {
            for (; i + 32 <= e; i += 32) {
                _mm256_stream_ps(o + i,      _mm256_mul_ps(_mm256_loadu_ps(x + i),      _mm256_loadu_ps(y + i)));
                _mm256_stream_ps(o + i + 8,  _mm256_mul_ps(_mm256_loadu_ps(x + i + 8),  _mm256_loadu_ps(y + i + 8)));
                _mm256_stream_ps(o + i + 16, _mm256_mul_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16)));
                _mm256_stream_ps(o + i + 24, _mm256_mul_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24)));
            }
            for (; i + 8 <= e; i += 8) _mm256_stream_ps(o + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
            _mm_sfence();
            for (; i < e; ++i) o[i] = x[i] * y[i];
        }
        return;
    }
    const uintptr_t dx = (reinterpret_cast<uintptr_t>(o) - reinterpret_cast<uintptr_t>(x)) & 4095u;
    const uintptr_t dy = (reinterpret_cast<uintptr_t>(o) - reinterpret_cast<uintptr_t>(y)) & 4095u;
    const bool use_bwd = !use_nt && (e - b >= 256) &&
                         (op_kind == 0 || op_kind == 1 || op_kind == 2) &&
                         (o != x) && (o != y) &&
                         (dx < 512u || dy < 512u) && dx <= 3584u && dy <= 3584u;
    if (use_bwd) {
        int64_t j = e;
        if (op_kind == 0) {
            for (; j - 32 >= b; j -= 32) {
                const __m256 r3 = _mm256_add_ps(_mm256_loadu_ps(x + j - 8),  _mm256_loadu_ps(y + j - 8));
                const __m256 r2 = _mm256_add_ps(_mm256_loadu_ps(x + j - 16), _mm256_loadu_ps(y + j - 16));
                const __m256 r1 = _mm256_add_ps(_mm256_loadu_ps(x + j - 24), _mm256_loadu_ps(y + j - 24));
                const __m256 r0 = _mm256_add_ps(_mm256_loadu_ps(x + j - 32), _mm256_loadu_ps(y + j - 32));
                _mm256_storeu_ps(o + j - 8,  r3);
                _mm256_storeu_ps(o + j - 16, r2);
                _mm256_storeu_ps(o + j - 24, r1);
                _mm256_storeu_ps(o + j - 32, r0);
            }
            for (; j - 8 >= b; j -= 8) _mm256_storeu_ps(o + j - 8, _mm256_add_ps(_mm256_loadu_ps(x + j - 8), _mm256_loadu_ps(y + j - 8)));
            for (int64_t t = b; t < j; ++t) o[t] = x[t] + y[t];
        } else if (op_kind == 1) {
            for (; j - 32 >= b; j -= 32) {
                const __m256 r3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(y + j - 8),  _mm256_loadu_ps(x + j - 8));
                const __m256 r2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(y + j - 16), _mm256_loadu_ps(x + j - 16));
                const __m256 r1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(y + j - 24), _mm256_loadu_ps(x + j - 24));
                const __m256 r0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(y + j - 32), _mm256_loadu_ps(x + j - 32));
                _mm256_storeu_ps(o + j - 8,  r3);
                _mm256_storeu_ps(o + j - 16, r2);
                _mm256_storeu_ps(o + j - 24, r1);
                _mm256_storeu_ps(o + j - 32, r0);
            }
            for (; j - 8 >= b; j -= 8) _mm256_storeu_ps(o + j - 8, _mm256_fmadd_ps(va, _mm256_loadu_ps(y + j - 8), _mm256_loadu_ps(x + j - 8)));
            for (int64_t t = b; t < j; ++t) o[t] = x[t] + alpha * y[t];
        } else {
            for (; j - 32 >= b; j -= 32) {
                const __m256 r3 = _mm256_mul_ps(_mm256_loadu_ps(x + j - 8),  _mm256_loadu_ps(y + j - 8));
                const __m256 r2 = _mm256_mul_ps(_mm256_loadu_ps(x + j - 16), _mm256_loadu_ps(y + j - 16));
                const __m256 r1 = _mm256_mul_ps(_mm256_loadu_ps(x + j - 24), _mm256_loadu_ps(y + j - 24));
                const __m256 r0 = _mm256_mul_ps(_mm256_loadu_ps(x + j - 32), _mm256_loadu_ps(y + j - 32));
                _mm256_storeu_ps(o + j - 8,  r3);
                _mm256_storeu_ps(o + j - 16, r2);
                _mm256_storeu_ps(o + j - 24, r1);
                _mm256_storeu_ps(o + j - 32, r0);
            }
            for (; j - 8 >= b; j -= 8) _mm256_storeu_ps(o + j - 8, _mm256_mul_ps(_mm256_loadu_ps(x + j - 8), _mm256_loadu_ps(y + j - 8)));
            for (int64_t t = b; t < j; ++t) o[t] = x[t] * y[t];
        }
        return;
    }
    if (op_kind == 0) {  // add (alpha == 1)
        for (; i + 32 <= e; i += 32) {
            const __m256 r0 = _mm256_add_ps(_mm256_loadu_ps(x + i),      _mm256_loadu_ps(y + i));
            const __m256 r1 = _mm256_add_ps(_mm256_loadu_ps(x + i + 8),  _mm256_loadu_ps(y + i + 8));
            const __m256 r2 = _mm256_add_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16));
            const __m256 r3 = _mm256_add_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24));
            _mm256_storeu_ps(o + i,      r0);
            _mm256_storeu_ps(o + i + 8,  r1);
            _mm256_storeu_ps(o + i + 16, r2);
            _mm256_storeu_ps(o + i + 24, r3);
        }
        for (; i + 8 <= e; i += 8) _mm256_storeu_ps(o + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
        for (; i < e; ++i) o[i] = x[i] + y[i];
    } else if (op_kind == 1) {  // add scaled
        for (; i + 32 <= e; i += 32) {
            const __m256 r0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(y + i),      _mm256_loadu_ps(x + i));
            const __m256 r1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(y + i + 8),  _mm256_loadu_ps(x + i + 8));
            const __m256 r2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(y + i + 16), _mm256_loadu_ps(x + i + 16));
            const __m256 r3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(y + i + 24), _mm256_loadu_ps(x + i + 24));
            _mm256_storeu_ps(o + i,      r0);
            _mm256_storeu_ps(o + i + 8,  r1);
            _mm256_storeu_ps(o + i + 16, r2);
            _mm256_storeu_ps(o + i + 24, r3);
        }
        for (; i + 8 <= e; i += 8) _mm256_storeu_ps(o + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(y + i), _mm256_loadu_ps(x + i)));
        for (; i < e; ++i) o[i] = x[i] + alpha * y[i];
    } else if (op_kind == 2) {  // mul
        for (; i + 32 <= e; i += 32) {
            const __m256 r0 = _mm256_mul_ps(_mm256_loadu_ps(x + i),      _mm256_loadu_ps(y + i));
            const __m256 r1 = _mm256_mul_ps(_mm256_loadu_ps(x + i + 8),  _mm256_loadu_ps(y + i + 8));
            const __m256 r2 = _mm256_mul_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16));
            const __m256 r3 = _mm256_mul_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24));
            _mm256_storeu_ps(o + i,      r0);
            _mm256_storeu_ps(o + i + 8,  r1);
            _mm256_storeu_ps(o + i + 16, r2);
            _mm256_storeu_ps(o + i + 24, r3);
        }
        for (; i + 8 <= e; i += 8) _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
        for (; i < e; ++i) o[i] = x[i] * y[i];
    } else {  // div
        for (; i + 32 <= e; i += 32) {
            const __m256 r0 = _mm256_div_ps(_mm256_loadu_ps(x + i),      _mm256_loadu_ps(y + i));
            const __m256 r1 = _mm256_div_ps(_mm256_loadu_ps(x + i + 8),  _mm256_loadu_ps(y + i + 8));
            const __m256 r2 = _mm256_div_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16));
            const __m256 r3 = _mm256_div_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24));
            _mm256_storeu_ps(o + i,      r0);
            _mm256_storeu_ps(o + i + 8,  r1);
            _mm256_storeu_ps(o + i + 16, r2);
            _mm256_storeu_ps(o + i + 24, r3);
        }
        for (; i + 8 <= e; i += 8) _mm256_storeu_ps(o + i, _mm256_div_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
        for (; i < e; ++i) o[i] = x[i] / y[i];
    }
}

__attribute__((target("avx2,fma"), noinline))
void foreach_binop_f64_avx2(int op_kind, double* __restrict o, const double* __restrict x,
                            const double* __restrict y, double alpha, int64_t b, int64_t e) {
    int64_t i = b;
    const __m256d va = _mm256_set1_pd(alpha);
    if (op_kind == 0) {
        for (; i + 16 <= e; i += 16) {
            const __m256d r0 = _mm256_add_pd(_mm256_loadu_pd(x + i),      _mm256_loadu_pd(y + i));
            const __m256d r1 = _mm256_add_pd(_mm256_loadu_pd(x + i + 4),  _mm256_loadu_pd(y + i + 4));
            const __m256d r2 = _mm256_add_pd(_mm256_loadu_pd(x + i + 8),  _mm256_loadu_pd(y + i + 8));
            const __m256d r3 = _mm256_add_pd(_mm256_loadu_pd(x + i + 12), _mm256_loadu_pd(y + i + 12));
            _mm256_storeu_pd(o + i,      r0);
            _mm256_storeu_pd(o + i + 4,  r1);
            _mm256_storeu_pd(o + i + 8,  r2);
            _mm256_storeu_pd(o + i + 12, r3);
        }
        for (; i + 4 <= e; i += 4) _mm256_storeu_pd(o + i, _mm256_add_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
        for (; i < e; ++i) o[i] = x[i] + y[i];
    } else if (op_kind == 1) {
        for (; i + 16 <= e; i += 16) {
            const __m256d r0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(y + i),      _mm256_loadu_pd(x + i));
            const __m256d r1 = _mm256_fmadd_pd(va, _mm256_loadu_pd(y + i + 4),  _mm256_loadu_pd(x + i + 4));
            const __m256d r2 = _mm256_fmadd_pd(va, _mm256_loadu_pd(y + i + 8),  _mm256_loadu_pd(x + i + 8));
            const __m256d r3 = _mm256_fmadd_pd(va, _mm256_loadu_pd(y + i + 12), _mm256_loadu_pd(x + i + 12));
            _mm256_storeu_pd(o + i,      r0);
            _mm256_storeu_pd(o + i + 4,  r1);
            _mm256_storeu_pd(o + i + 8,  r2);
            _mm256_storeu_pd(o + i + 12, r3);
        }
        for (; i + 4 <= e; i += 4) _mm256_storeu_pd(o + i, _mm256_fmadd_pd(va, _mm256_loadu_pd(y + i), _mm256_loadu_pd(x + i)));
        for (; i < e; ++i) o[i] = x[i] + alpha * y[i];
    } else if (op_kind == 2) {
        for (; i + 16 <= e; i += 16) {
            const __m256d r0 = _mm256_mul_pd(_mm256_loadu_pd(x + i),      _mm256_loadu_pd(y + i));
            const __m256d r1 = _mm256_mul_pd(_mm256_loadu_pd(x + i + 4),  _mm256_loadu_pd(y + i + 4));
            const __m256d r2 = _mm256_mul_pd(_mm256_loadu_pd(x + i + 8),  _mm256_loadu_pd(y + i + 8));
            const __m256d r3 = _mm256_mul_pd(_mm256_loadu_pd(x + i + 12), _mm256_loadu_pd(y + i + 12));
            _mm256_storeu_pd(o + i,      r0);
            _mm256_storeu_pd(o + i + 4,  r1);
            _mm256_storeu_pd(o + i + 8,  r2);
            _mm256_storeu_pd(o + i + 12, r3);
        }
        for (; i + 4 <= e; i += 4) _mm256_storeu_pd(o + i, _mm256_mul_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
        for (; i < e; ++i) o[i] = x[i] * y[i];
    } else {
        for (; i + 16 <= e; i += 16) {
            const __m256d r0 = _mm256_div_pd(_mm256_loadu_pd(x + i),      _mm256_loadu_pd(y + i));
            const __m256d r1 = _mm256_div_pd(_mm256_loadu_pd(x + i + 4),  _mm256_loadu_pd(y + i + 4));
            const __m256d r2 = _mm256_div_pd(_mm256_loadu_pd(x + i + 8),  _mm256_loadu_pd(y + i + 8));
            const __m256d r3 = _mm256_div_pd(_mm256_loadu_pd(x + i + 12), _mm256_loadu_pd(y + i + 12));
            _mm256_storeu_pd(o + i,      r0);
            _mm256_storeu_pd(o + i + 4,  r1);
            _mm256_storeu_pd(o + i + 8,  r2);
            _mm256_storeu_pd(o + i + 12, r3);
        }
        for (; i + 4 <= e; i += 4) _mm256_storeu_pd(o + i, _mm256_div_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
        for (; i < e; ++i) o[i] = x[i] / y[i];
    }
}

__attribute__((target("avx512f"), noinline))
double foreach_norm2_sq_f32_avx512(const float* x, int64_t b, int64_t e) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
    __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
    int64_t i = b;
    for (; i + 128 <= e; i += 128) {
        const __m512 v0 = _mm512_loadu_ps(x + i);
        const __m512 v1 = _mm512_loadu_ps(x + i + 16);
        const __m512 v2 = _mm512_loadu_ps(x + i + 32);
        const __m512 v3 = _mm512_loadu_ps(x + i + 48);
        const __m512 v4 = _mm512_loadu_ps(x + i + 64);
        const __m512 v5 = _mm512_loadu_ps(x + i + 80);
        const __m512 v6 = _mm512_loadu_ps(x + i + 96);
        const __m512 v7 = _mm512_loadu_ps(x + i + 112);
        a0 = _mm512_fmadd_ps(v0, v0, a0);
        a1 = _mm512_fmadd_ps(v1, v1, a1);
        a2 = _mm512_fmadd_ps(v2, v2, a2);
        a3 = _mm512_fmadd_ps(v3, v3, a3);
        a4 = _mm512_fmadd_ps(v4, v4, a4);
        a5 = _mm512_fmadd_ps(v5, v5, a5);
        a6 = _mm512_fmadd_ps(v6, v6, a6);
        a7 = _mm512_fmadd_ps(v7, v7, a7);
    }
    a0 = _mm512_add_ps(a0, a4);
    a1 = _mm512_add_ps(a1, a5);
    a2 = _mm512_add_ps(a2, a6);
    a3 = _mm512_add_ps(a3, a7);
    for (; i + 64 <= e; i += 64) {
        const __m512 v0 = _mm512_loadu_ps(x + i);
        const __m512 v1 = _mm512_loadu_ps(x + i + 16);
        const __m512 v2 = _mm512_loadu_ps(x + i + 32);
        const __m512 v3 = _mm512_loadu_ps(x + i + 48);
        a0 = _mm512_fmadd_ps(v0, v0, a0);
        a1 = _mm512_fmadd_ps(v1, v1, a1);
        a2 = _mm512_fmadd_ps(v2, v2, a2);
        a3 = _mm512_fmadd_ps(v3, v3, a3);
    }
    __m512 sum = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
    for (; i + 16 <= e; i += 16) {
        const __m512 v = _mm512_loadu_ps(x + i);
        sum = _mm512_fmadd_ps(v, v, sum);
    }
    alignas(64) float lanes[16];
    _mm512_store_ps(lanes, sum);
    double acc = 0.0;
    for (int l = 0; l < 16; ++l) acc += static_cast<double>(lanes[l]);
    for (; i < e; ++i) acc += static_cast<double>(x[i]) * x[i];
    if (!std::isfinite(acc)) {
        acc = 0.0;
        for (int64_t t = b; t < e; ++t) acc += static_cast<double>(x[t]) * x[t];
    }
    return acc;
}

__attribute__((target("avx512f"), noinline))
double foreach_norm2_sq_f64_avx512(const double* x, int64_t b, int64_t e) {
    __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
    __m512d a2 = _mm512_setzero_pd(), a3 = _mm512_setzero_pd();
    int64_t i = b;
    for (; i + 32 <= e; i += 32) {
        const __m512d v0 = _mm512_loadu_pd(x + i);
        const __m512d v1 = _mm512_loadu_pd(x + i + 8);
        const __m512d v2 = _mm512_loadu_pd(x + i + 16);
        const __m512d v3 = _mm512_loadu_pd(x + i + 24);
        a0 = _mm512_fmadd_pd(v0, v0, a0);
        a1 = _mm512_fmadd_pd(v1, v1, a1);
        a2 = _mm512_fmadd_pd(v2, v2, a2);
        a3 = _mm512_fmadd_pd(v3, v3, a3);
    }
    __m512d sum = _mm512_add_pd(_mm512_add_pd(a0, a1), _mm512_add_pd(a2, a3));
    for (; i + 8 <= e; i += 8) {
        const __m512d v = _mm512_loadu_pd(x + i);
        sum = _mm512_fmadd_pd(v, v, sum);
    }
    alignas(64) double lanes[8];
    _mm512_store_pd(lanes, sum);
    double acc = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +
                 ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for (; i < e; ++i) acc += x[i] * x[i];
    return acc;
}

__attribute__((target("avx2,fma"), noinline))
double foreach_norm2_sq_f32_avx2(const float* x, int64_t b, int64_t e) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    int64_t i = b;
    for (; i + 32 <= e; i += 32) {
        const __m256 v0 = _mm256_loadu_ps(x + i);
        const __m256 v1 = _mm256_loadu_ps(x + i + 8);
        const __m256 v2 = _mm256_loadu_ps(x + i + 16);
        const __m256 v3 = _mm256_loadu_ps(x + i + 24);
        a0 = _mm256_fmadd_ps(v0, v0, a0);
        a1 = _mm256_fmadd_ps(v1, v1, a1);
        a2 = _mm256_fmadd_ps(v2, v2, a2);
        a3 = _mm256_fmadd_ps(v3, v3, a3);
    }
    for (; i + 8 <= e; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(v, v, a0);
    }
    const __m256 sum = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, sum);
    double acc = static_cast<double>(lanes[0]) + lanes[1] + lanes[2] + lanes[3] +
                 lanes[4] + lanes[5] + lanes[6] + lanes[7];
    for (; i < e; ++i) acc += static_cast<double>(x[i]) * x[i];
    if (!std::isfinite(acc)) {
        acc = 0.0;
        for (int64_t t = b; t < e; ++t) acc += static_cast<double>(x[t]) * x[t];
    }
    return acc;
}

__attribute__((target("avx2,fma"), noinline))
double foreach_norm2_sq_f64_avx2(const double* x, int64_t b, int64_t e) {
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
    int64_t i = b;
    for (; i + 16 <= e; i += 16) {
        const __m256d v0 = _mm256_loadu_pd(x + i);
        const __m256d v1 = _mm256_loadu_pd(x + i + 4);
        const __m256d v2 = _mm256_loadu_pd(x + i + 8);
        const __m256d v3 = _mm256_loadu_pd(x + i + 12);
        a0 = _mm256_fmadd_pd(v0, v0, a0);
        a1 = _mm256_fmadd_pd(v1, v1, a1);
        a2 = _mm256_fmadd_pd(v2, v2, a2);
        a3 = _mm256_fmadd_pd(v3, v3, a3);
    }
    for (; i + 4 <= e; i += 4) {
        const __m256d v = _mm256_loadu_pd(x + i);
        a0 = _mm256_fmadd_pd(v, v, a0);
    }
    const __m256d sum = _mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3));
    alignas(32) double lanes[4];
    _mm256_store_pd(lanes, sum);
    double acc = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; i < e; ++i) acc += x[i] * x[i];
    return acc;
}
#elif defined(__aarch64__)
inline void foreach_binop_f32_neon(int op_kind, float* __restrict o, const float* __restrict x,
                                   const float* __restrict y, float alpha, int64_t b, int64_t e) {
    int64_t i = b;
    if (op_kind == 0) {
        for (; i + 16 <= e; i += 16) {
            const float32x4_t r0 = vaddq_f32(vld1q_f32(x + i),      vld1q_f32(y + i));
            const float32x4_t r1 = vaddq_f32(vld1q_f32(x + i + 4),  vld1q_f32(y + i + 4));
            const float32x4_t r2 = vaddq_f32(vld1q_f32(x + i + 8),  vld1q_f32(y + i + 8));
            const float32x4_t r3 = vaddq_f32(vld1q_f32(x + i + 12), vld1q_f32(y + i + 12));
            vst1q_f32(o + i,      r0);
            vst1q_f32(o + i + 4,  r1);
            vst1q_f32(o + i + 8,  r2);
            vst1q_f32(o + i + 12, r3);
        }
        for (; i + 4 <= e; i += 4) vst1q_f32(o + i, vaddq_f32(vld1q_f32(x + i), vld1q_f32(y + i)));
        for (; i < e; ++i) o[i] = x[i] + y[i];
    } else if (op_kind == 1) {
        const float32x4_t va = vdupq_n_f32(alpha);
        for (; i + 16 <= e; i += 16) {
            const float32x4_t r0 = vfmaq_f32(vld1q_f32(x + i),      vld1q_f32(y + i),      va);
            const float32x4_t r1 = vfmaq_f32(vld1q_f32(x + i + 4),  vld1q_f32(y + i + 4),  va);
            const float32x4_t r2 = vfmaq_f32(vld1q_f32(x + i + 8),  vld1q_f32(y + i + 8),  va);
            const float32x4_t r3 = vfmaq_f32(vld1q_f32(x + i + 12), vld1q_f32(y + i + 12), va);
            vst1q_f32(o + i,      r0);
            vst1q_f32(o + i + 4,  r1);
            vst1q_f32(o + i + 8,  r2);
            vst1q_f32(o + i + 12, r3);
        }
        for (; i + 4 <= e; i += 4) vst1q_f32(o + i, vfmaq_f32(vld1q_f32(x + i), vld1q_f32(y + i), va));
        for (; i < e; ++i) o[i] = x[i] + alpha * y[i];
    } else if (op_kind == 2) {
        for (; i + 16 <= e; i += 16) {
            const float32x4_t r0 = vmulq_f32(vld1q_f32(x + i),      vld1q_f32(y + i));
            const float32x4_t r1 = vmulq_f32(vld1q_f32(x + i + 4),  vld1q_f32(y + i + 4));
            const float32x4_t r2 = vmulq_f32(vld1q_f32(x + i + 8),  vld1q_f32(y + i + 8));
            const float32x4_t r3 = vmulq_f32(vld1q_f32(x + i + 12), vld1q_f32(y + i + 12));
            vst1q_f32(o + i,      r0);
            vst1q_f32(o + i + 4,  r1);
            vst1q_f32(o + i + 8,  r2);
            vst1q_f32(o + i + 12, r3);
        }
        for (; i + 4 <= e; i += 4) vst1q_f32(o + i, vmulq_f32(vld1q_f32(x + i), vld1q_f32(y + i)));
        for (; i < e; ++i) o[i] = x[i] * y[i];
    } else {
        for (; i + 16 <= e; i += 16) {
            const float32x4_t r0 = vdivq_f32(vld1q_f32(x + i),      vld1q_f32(y + i));
            const float32x4_t r1 = vdivq_f32(vld1q_f32(x + i + 4),  vld1q_f32(y + i + 4));
            const float32x4_t r2 = vdivq_f32(vld1q_f32(x + i + 8),  vld1q_f32(y + i + 8));
            const float32x4_t r3 = vdivq_f32(vld1q_f32(x + i + 12), vld1q_f32(y + i + 12));
            vst1q_f32(o + i,      r0);
            vst1q_f32(o + i + 4,  r1);
            vst1q_f32(o + i + 8,  r2);
            vst1q_f32(o + i + 12, r3);
        }
        for (; i + 4 <= e; i += 4) vst1q_f32(o + i, vdivq_f32(vld1q_f32(x + i), vld1q_f32(y + i)));
        for (; i < e; ++i) o[i] = x[i] / y[i];
    }
}

inline void foreach_binop_f64_neon(int op_kind, double* __restrict o, const double* __restrict x,
                                   const double* __restrict y, double alpha, int64_t b, int64_t e) {
    int64_t i = b;
    if (op_kind == 0) {
        for (; i + 8 <= e; i += 8) {
            const float64x2_t r0 = vaddq_f64(vld1q_f64(x + i),     vld1q_f64(y + i));
            const float64x2_t r1 = vaddq_f64(vld1q_f64(x + i + 2), vld1q_f64(y + i + 2));
            const float64x2_t r2 = vaddq_f64(vld1q_f64(x + i + 4), vld1q_f64(y + i + 4));
            const float64x2_t r3 = vaddq_f64(vld1q_f64(x + i + 6), vld1q_f64(y + i + 6));
            vst1q_f64(o + i,     r0);
            vst1q_f64(o + i + 2, r1);
            vst1q_f64(o + i + 4, r2);
            vst1q_f64(o + i + 6, r3);
        }
        for (; i + 2 <= e; i += 2) vst1q_f64(o + i, vaddq_f64(vld1q_f64(x + i), vld1q_f64(y + i)));
        for (; i < e; ++i) o[i] = x[i] + y[i];
    } else if (op_kind == 1) {
        const float64x2_t va = vdupq_n_f64(alpha);
        for (; i + 8 <= e; i += 8) {
            const float64x2_t r0 = vfmaq_f64(vld1q_f64(x + i),     vld1q_f64(y + i),     va);
            const float64x2_t r1 = vfmaq_f64(vld1q_f64(x + i + 2), vld1q_f64(y + i + 2), va);
            const float64x2_t r2 = vfmaq_f64(vld1q_f64(x + i + 4), vld1q_f64(y + i + 4), va);
            const float64x2_t r3 = vfmaq_f64(vld1q_f64(x + i + 6), vld1q_f64(y + i + 6), va);
            vst1q_f64(o + i,     r0);
            vst1q_f64(o + i + 2, r1);
            vst1q_f64(o + i + 4, r2);
            vst1q_f64(o + i + 6, r3);
        }
        for (; i + 2 <= e; i += 2) vst1q_f64(o + i, vfmaq_f64(vld1q_f64(x + i), vld1q_f64(y + i), va));
        for (; i < e; ++i) o[i] = x[i] + alpha * y[i];
    } else if (op_kind == 2) {
        for (; i + 8 <= e; i += 8) {
            const float64x2_t r0 = vmulq_f64(vld1q_f64(x + i),     vld1q_f64(y + i));
            const float64x2_t r1 = vmulq_f64(vld1q_f64(x + i + 2), vld1q_f64(y + i + 2));
            const float64x2_t r2 = vmulq_f64(vld1q_f64(x + i + 4), vld1q_f64(y + i + 4));
            const float64x2_t r3 = vmulq_f64(vld1q_f64(x + i + 6), vld1q_f64(y + i + 6));
            vst1q_f64(o + i,     r0);
            vst1q_f64(o + i + 2, r1);
            vst1q_f64(o + i + 4, r2);
            vst1q_f64(o + i + 6, r3);
        }
        for (; i + 2 <= e; i += 2) vst1q_f64(o + i, vmulq_f64(vld1q_f64(x + i), vld1q_f64(y + i)));
        for (; i < e; ++i) o[i] = x[i] * y[i];
    } else {
        for (; i + 8 <= e; i += 8) {
            const float64x2_t r0 = vdivq_f64(vld1q_f64(x + i),     vld1q_f64(y + i));
            const float64x2_t r1 = vdivq_f64(vld1q_f64(x + i + 2), vld1q_f64(y + i + 2));
            const float64x2_t r2 = vdivq_f64(vld1q_f64(x + i + 4), vld1q_f64(y + i + 4));
            const float64x2_t r3 = vdivq_f64(vld1q_f64(x + i + 6), vld1q_f64(y + i + 6));
            vst1q_f64(o + i,     r0);
            vst1q_f64(o + i + 2, r1);
            vst1q_f64(o + i + 4, r2);
            vst1q_f64(o + i + 6, r3);
        }
        for (; i + 2 <= e; i += 2) vst1q_f64(o + i, vdivq_f64(vld1q_f64(x + i), vld1q_f64(y + i)));
        for (; i < e; ++i) o[i] = x[i] / y[i];
    }
}

inline double foreach_norm2_sq_f32_neon(const float* x, int64_t b, int64_t e) {
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = a0, a2 = a0, a3 = a0;
    int64_t i = b;
    for (; i + 16 <= e; i += 16) {
        const float32x4_t v0 = vld1q_f32(x + i);
        const float32x4_t v1 = vld1q_f32(x + i + 4);
        const float32x4_t v2 = vld1q_f32(x + i + 8);
        const float32x4_t v3 = vld1q_f32(x + i + 12);
        a0 = vfmaq_f32(a0, v0, v0);
        a1 = vfmaq_f32(a1, v1, v1);
        a2 = vfmaq_f32(a2, v2, v2);
        a3 = vfmaq_f32(a3, v3, v3);
    }
    for (; i + 4 <= e; i += 4) {
        const float32x4_t v = vld1q_f32(x + i);
        a0 = vfmaq_f32(a0, v, v);
    }
    double acc = static_cast<double>(vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))));
    for (; i < e; ++i) acc += static_cast<double>(x[i]) * x[i];
    if (!std::isfinite(acc)) {
        acc = 0.0;
        for (int64_t t = b; t < e; ++t) acc += static_cast<double>(x[t]) * x[t];
    }
    return acc;
}

inline double foreach_norm2_sq_f64_neon(const double* x, int64_t b, int64_t e) {
    float64x2_t a0 = vdupq_n_f64(0.0);
    float64x2_t a1 = a0, a2 = a0, a3 = a0;
    int64_t i = b;
    for (; i + 8 <= e; i += 8) {
        const float64x2_t v0 = vld1q_f64(x + i);
        const float64x2_t v1 = vld1q_f64(x + i + 2);
        const float64x2_t v2 = vld1q_f64(x + i + 4);
        const float64x2_t v3 = vld1q_f64(x + i + 6);
        a0 = vfmaq_f64(a0, v0, v0);
        a1 = vfmaq_f64(a1, v1, v1);
        a2 = vfmaq_f64(a2, v2, v2);
        a3 = vfmaq_f64(a3, v3, v3);
    }
    for (; i + 2 <= e; i += 2) {
        const float64x2_t v = vld1q_f64(x + i);
        a0 = vfmaq_f64(a0, v, v);
    }
    double acc = vaddvq_f64(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
    for (; i < e; ++i) acc += x[i] * x[i];
    return acc;
}
#endif

struct FlatChunk {
    int64_t list_index;
    int64_t begin;
    int64_t end;
};

bool flat_group_ok(const std::vector<const std::vector<Tensor>*>& lists) {
    if (lists.empty() || lists[0]->empty()) return false;
    const size_t n = lists[0]->size();
    const DType dtype = (*lists[0])[0].dtype();
    if (dtype != DType::Float32 && dtype != DType::Float64) return false;
    for (const std::vector<Tensor>* list : lists) {
        if (list->size() != n) return false;
        for (const Tensor& t : *list) {
            if (!t.is_contiguous() || t.dtype() != dtype ||
                t.device() != (*lists[0])[0].device() ||
                t.device().type() != DeviceType::CPU) {
                return false;
            }
        }
    }
    return true;
}

std::vector<FlatChunk> flat_chunks(const size_t n,
                                   const std::vector<int64_t>& numels) {
    std::vector<FlatChunk> work;
    work.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        for (int64_t b = 0; b < numels[i]; b += kForeachGrain) {
            work.push_back({static_cast<int64_t>(i), b,
                            std::min<int64_t>(b + kForeachGrain, numels[i])});
        }
    }
    return work;
}

void flat_bump(std::vector<Tensor>& xs) {
    for (Tensor& t : xs) t.unsafeGetTensorImpl()->bump_version();
}

template <typename F32, typename F64>
bool try_flat1_inplace(std::vector<Tensor>& xs, F32&& f32, F64&& f64) {
    if (!flat_group_ok({&xs})) return false;
    const bool is32 = xs[0].dtype() == DType::Float32;
    const size_t n = xs.size();
    std::vector<void*> ptrs(n);
    std::vector<int64_t> numels(n);
    for (size_t i = 0; i < n; ++i) {
        ptrs[i] = xs[i].data_ptr();
        numels[i] = xs[i].numel();
    }
    const auto work = flat_chunks(n, numels);
    parallel_for(0, static_cast<int64_t>(work.size()), 1,
                 [&](int64_t wb, int64_t we) {
        for (int64_t k = wb; k < we; ++k) {
            const FlatChunk c = work[static_cast<size_t>(k)];
            void* p = ptrs[static_cast<size_t>(c.list_index)];
            if (is32) f32(static_cast<float*>(p), c.begin, c.end);
            else f64(static_cast<double*>(p), c.begin, c.end);
        }
    });
    flat_bump(xs);
    return true;
}

template <typename F32, typename F64>
bool try_flat2_inplace(std::vector<Tensor>& xs, const std::vector<Tensor>& ys,
                       F32&& f32, F64&& f64) {
    if (!flat_group_ok({&xs, &ys})) return false;
    const bool is32 = xs[0].dtype() == DType::Float32;
    const size_t n = xs.size();
    std::vector<void*> xp(n), yp(n);
    std::vector<int64_t> numels(n);
    for (size_t i = 0; i < n; ++i) {
        if (ys[i].numel() != xs[i].numel()) return false;
        xp[i] = xs[i].data_ptr();
        yp[i] = ys[i].data_ptr();
        numels[i] = xs[i].numel();
    }
    const auto work = flat_chunks(n, numels);
    parallel_for(0, static_cast<int64_t>(work.size()), 1,
                 [&](int64_t wb, int64_t we) {
        for (int64_t k = wb; k < we; ++k) {
            const FlatChunk c = work[static_cast<size_t>(k)];
            const size_t li = static_cast<size_t>(c.list_index);
            if (is32) {
                f32(static_cast<float*>(xp[li]),
                    static_cast<const float*>(yp[li]), c.begin, c.end);
            } else {
                f64(static_cast<double*>(xp[li]),
                    static_cast<const double*>(yp[li]), c.begin, c.end);
            }
        }
    });
    flat_bump(xs);
    return true;
}

template <typename F32, typename F64>
bool try_flat2_scalar_inplace(std::vector<Tensor>& xs,
                              const std::vector<Scalar>& sc,
                              F32&& f32, F64&& f64) {
    if (!flat_group_ok({&xs})) return false;
    if (sc.size() == 1) {
        // one scalar broadcast over the whole group
        const bool is32 = xs[0].dtype() == DType::Float32;
        const size_t n = xs.size();
        std::vector<void*> ptrs(n);
        std::vector<int64_t> numels(n);
        for (size_t i = 0; i < n; ++i) {
            ptrs[i] = xs[i].data_ptr();
            numels[i] = xs[i].numel();
        }
        const auto work = flat_chunks(n, numels);
        if (is32) {
            const float v = sc[0].to<float>();
            parallel_for(0, static_cast<int64_t>(work.size()), 1,
                         [&](int64_t wb, int64_t we) {
                for (int64_t k = wb; k < we; ++k) {
                    const FlatChunk c = work[static_cast<size_t>(k)];
                    f32(static_cast<float*>(
                            ptrs[static_cast<size_t>(c.list_index)]),
                        v, c.begin, c.end);
                }
            });
        } else {
            const double v = sc[0].to<double>();
            parallel_for(0, static_cast<int64_t>(work.size()), 1,
                         [&](int64_t wb, int64_t we) {
                for (int64_t k = wb; k < we; ++k) {
                    const FlatChunk c = work[static_cast<size_t>(k)];
                    f64(static_cast<double*>(
                            ptrs[static_cast<size_t>(c.list_index)]),
                        v, c.begin, c.end);
                }
            });
        }
        flat_bump(xs);
        return true;
    }
    // per-tensor scalars: same chunking, per-list value
    if (sc.size() != xs.size()) return false;
    const bool is32 = xs[0].dtype() == DType::Float32;
    const size_t n = xs.size();
    std::vector<void*> ptrs(n);
    std::vector<int64_t> numels(n);
    for (size_t i = 0; i < n; ++i) {
        ptrs[i] = xs[i].data_ptr();
        numels[i] = xs[i].numel();
    }
    const auto work = flat_chunks(n, numels);
    parallel_for(0, static_cast<int64_t>(work.size()), 1,
                 [&](int64_t wb, int64_t we) {
        for (int64_t k = wb; k < we; ++k) {
            const FlatChunk c = work[static_cast<size_t>(k)];
            const size_t li = static_cast<size_t>(c.list_index);
            if (is32) f32(static_cast<float*>(ptrs[li]),
                          sc[li].to<float>(), c.begin, c.end);
            else f64(static_cast<double*>(ptrs[li]),
                     sc[li].to<double>(), c.begin, c.end);
        }
    });
    flat_bump(xs);
    return true;
}

bool flat_group_ok2(const std::vector<Tensor>& xs, const std::vector<Tensor>& ys) {
    const size_t n = xs.size();
    if (n == 0 || ys.size() != n) return false;
    const DType dtype = xs[0].dtype();
    if (dtype != DType::Float32 && dtype != DType::Float64) return false;
    const Device device = xs[0].device();
    if (device.type() != DeviceType::CPU) return false;
    for (size_t i = 0; i < n; ++i) {
        if (!xs[i].is_contiguous() || !ys[i].is_contiguous() ||
            xs[i].dtype() != dtype || ys[i].dtype() != dtype ||
            xs[i].device() != device || ys[i].device() != device ||
            xs[i].sizes() != ys[i].sizes()) {
            return false;
        }
    }
    return true;
}

template <typename F32, typename F64>
bool try_flat2_out(const std::vector<Tensor>& xs, const std::vector<Tensor>& ys,
                   std::vector<Tensor>& out, F32&& f32, F64&& f64) {
    if (!flat_group_ok2(xs, ys)) return false;
    const size_t n = xs.size();
    const DType dtype = xs[0].dtype();
    out.clear();
    out.reserve(n);

    void* op_stack[64];
    const void* xp_stack[64];
    const void* yp_stack[64];
    int64_t numel_stack[64];
    std::vector<void*> op_heap;
    std::vector<const void*> xp_heap, yp_heap;
    std::vector<int64_t> numel_heap;
    void** op = op_stack;
    const void** xp = xp_stack;
    const void** yp = yp_stack;
    int64_t* numels = numel_stack;
    if (n > 64) {
        op_heap.resize(n);
        xp_heap.resize(n);
        yp_heap.resize(n);
        numel_heap.resize(n);
        op = op_heap.data();
        xp = xp_heap.data();
        yp = yp_heap.data();
        numels = numel_heap.data();
    }

    int64_t total_elems = 0;
    std::vector<int64_t> shape_buf;
    for (size_t i = 0; i < n; ++i) {
        out.push_back(alloc_contiguous_cpu_foreach(xs[i], dtype, shape_buf));
        op[i] = out[i].data_ptr();
        xp[i] = xs[i].data_ptr();
        yp[i] = ys[i].data_ptr();
        numels[i] = xs[i].numel();
        total_elems += numels[i];
    }

    const bool is32 = (dtype == DType::Float32);
    // Keep outputs < 32 MiB temporal so Xeon L3-resident groups (e.g. 16x64k =
    // 4 MiB) never bypass L3 into slow DRAM; use NT stores only for >= 32 MiB.
    const bool stream_out = is32 && (total_elems * static_cast<int64_t>(sizeof(float)) >= (int64_t(32) << 20));
    auto call_f32 = [&](float* o, const float* x, const float* y, int64_t b, int64_t e) {
        if constexpr (std::is_invocable_v<F32, float*, const float*, const float*, int64_t, int64_t, bool>) {
            f32(o, x, y, b, e, stream_out);
        } else {
            f32(o, x, y, b, e);
        }
    };
    if (total_elems <= kForeachGrain || get_num_threads() <= 1 || in_parallel_region()) {
        for (size_t i = 0; i < n; ++i) {
            if (numels[i] == 0) continue;
            if (is32) {
                call_f32(static_cast<float*>(op[i]),
                         static_cast<const float*>(xp[i]),
                         static_cast<const float*>(yp[i]), 0, numels[i]);
            } else {
                f64(static_cast<double*>(op[i]),
                    static_cast<const double*>(xp[i]),
                    static_cast<const double*>(yp[i]), 0, numels[i]);
            }
        }
        return true;
    }

    const int64_t chunk_sz = std::max<int64_t>(
        kForeachGrain, total_elems / std::max<int64_t>(1, get_num_threads() * 8));
    FlatChunk work_stack[128];
    std::vector<FlatChunk> work_heap;
    size_t work_count = 0;
    for (size_t i = 0; i < n; ++i) {
        if (numels[i] == 0) continue;
        work_count += static_cast<size_t>((numels[i] + chunk_sz - 1) / chunk_sz);
    }
    FlatChunk* work = work_stack;
    if (work_count > 128) {
        work_heap.resize(work_count);
        work = work_heap.data();
    }
    size_t wi = 0;
    for (size_t i = 0; i < n; ++i) {
        for (int64_t b = 0; b < numels[i]; b += chunk_sz) {
            work[wi++] = {static_cast<int64_t>(i), b,
                          std::min<int64_t>(b + chunk_sz, numels[i])};
        }
    }
    parallel_for(0, static_cast<int64_t>(wi), 1,
                 [&](int64_t wb, int64_t we) {
        for (int64_t k = wb; k < we; ++k) {
            const FlatChunk c = work[static_cast<size_t>(k)];
            const size_t li = static_cast<size_t>(c.list_index);
            if (is32) {
                call_f32(static_cast<float*>(op[li]),
                         static_cast<const float*>(xp[li]),
                         static_cast<const float*>(yp[li]), c.begin, c.end);
            } else {
                f64(static_cast<double*>(op[li]),
                    static_cast<const double*>(xp[li]),
                    static_cast<const double*>(yp[li]), c.begin, c.end);
            }
        }
    });
    return true;
}

template <typename F32, typename F64>
bool try_flat_scalar_out(const std::vector<Tensor>& xs, const Scalar& sc,
                         std::vector<Tensor>& out, F32&& f32, F64&& f64) {
    if (!flat_group_ok({&xs})) return false;
    const size_t n = xs.size();
    const DType dtype = xs[0].dtype();
    out.clear();
    out.reserve(n);
    std::vector<void*> op(n);
    std::vector<const void*> xp(n);
    std::vector<int64_t> numels(n);
    for (size_t i = 0; i < n; ++i) {
        out.push_back(alloc_contiguous_cpu_foreach(xs[i], dtype));
        op[i] = out[i].data_ptr();
        xp[i] = xs[i].data_ptr();
        numels[i] = xs[i].numel();
    }
    const auto work = flat_chunks(n, numels);
    if (dtype == DType::Float32) {
        const float v = sc.to<float>();
        parallel_for(0, static_cast<int64_t>(work.size()), 1,
                     [&](int64_t wb, int64_t we) {
            for (int64_t k = wb; k < we; ++k) {
                const FlatChunk c = work[static_cast<size_t>(k)];
                const size_t li = static_cast<size_t>(c.list_index);
                f32(static_cast<float*>(op[li]),
                    static_cast<const float*>(xp[li]), v, c.begin, c.end);
            }
        });
    } else {
        const double v = sc.to<double>();
        parallel_for(0, static_cast<int64_t>(work.size()), 1,
                     [&](int64_t wb, int64_t we) {
            for (int64_t k = wb; k < we; ++k) {
                const FlatChunk c = work[static_cast<size_t>(k)];
                const size_t li = static_cast<size_t>(c.list_index);
                f64(static_cast<double*>(op[li]),
                    static_cast<const double*>(xp[li]), v, c.begin, c.end);
            }
        });
    }
    return true;
}

template <typename F32, typename F64>
bool try_flat3_inplace(std::vector<Tensor>& xs, const std::vector<Tensor>& t1,
                       const std::vector<Tensor>& t2, Scalar value,
                       F32&& f32, F64&& f64) {
    if (!flat_group_ok({&xs, &t1, &t2})) return false;
    const bool is32 = xs[0].dtype() == DType::Float32;
    const size_t n = xs.size();
    std::vector<void*> xp(n), x1(n), x2(n);
    std::vector<int64_t> numels(n);
    for (size_t i = 0; i < n; ++i) {
        if (t1[i].numel() != xs[i].numel() || t2[i].numel() != xs[i].numel())
            return false;
        xp[i] = xs[i].data_ptr();
        x1[i] = t1[i].data_ptr();
        x2[i] = t2[i].data_ptr();
        numels[i] = xs[i].numel();
    }
    const auto work = flat_chunks(n, numels);
    if (is32) {
        const float v = value.to<float>();
        parallel_for(0, static_cast<int64_t>(work.size()), 1,
                     [&](int64_t wb, int64_t we) {
            for (int64_t k = wb; k < we; ++k) {
                const FlatChunk c = work[static_cast<size_t>(k)];
                const size_t li = static_cast<size_t>(c.list_index);
                f32(static_cast<float*>(xp[li]),
                    static_cast<const float*>(x1[li]),
                    static_cast<const float*>(x2[li]), v, c.begin, c.end);
            }
        });
    } else {
        const double v = value.to<double>();
        parallel_for(0, static_cast<int64_t>(work.size()), 1,
                     [&](int64_t wb, int64_t we) {
            for (int64_t k = wb; k < we; ++k) {
                const FlatChunk c = work[static_cast<size_t>(k)];
                const size_t li = static_cast<size_t>(c.list_index);
                f64(static_cast<double*>(xp[li]),
                    static_cast<const double*>(x1[li]),
                    static_cast<const double*>(x2[li]), v, c.begin, c.end);
            }
        });
    }
    flat_bump(xs);
    return true;
}

std::vector<Scalar> unpack_packed_scalar_tensor(const Tensor& scalars,
                                                size_t expected_length) {
    if (scalars.device().type() != DeviceType::CPU) {
        TP_THROW(RuntimeError, "Expected scalars to be on CPU, got " +
            scalars.device().toString() + " instead.");
    }
    if (!scalars.is_contiguous()) {
        TP_THROW(RuntimeError, "Expected scalars to be contiguous.");
    }
    if (scalars.dim() != 1) {
        TP_THROW(RuntimeError,
            "Expected packed scalar Tensor to be of dimension 1. Got " +
            std::to_string(scalars.dim()) + " instead.");
    }
    if (scalars.size(0) != static_cast<int64_t>(expected_length)) {
        TP_THROW(RuntimeError,
            "Expected length of scalars to match input of length " +
            std::to_string(expected_length) + " but got " +
            std::to_string(scalars.size(0)) + " instead.");
    }
    std::vector<Scalar> result;
    result.reserve(expected_length);
    for (size_t i = 0; i < expected_length; ++i) {
        result.push_back(scalars.select(0, static_cast<int64_t>(i)).item());
    }
    return result;
}

// One count shared by a whole group reaches every tensor unchanged, so it has
// to name a single lane; a payload of another shape would leave the walk
// pairing tensors against lanes it never asked for.
void check_lone_count(const Tensor& scalar) {
    TP_CHECK_VALUE(scalar.dim() == 0 && scalar.numel() == 1,
                   "scalar tensor expected to be 0 dim but it has ",
                   scalar.dim(), " dimensions and ", scalar.numel(),
                   " elements");
}

template <typename F>
std::vector<Tensor> map_tensors(const std::vector<Tensor>& self, F&& fn) {
    std::vector<Tensor> result;
    result.reserve(self.size());
    for (const Tensor& value : self) {
        result.push_back(fn(value));
    }
    return result;
}

template <typename F>
std::vector<Tensor> map_tensors_inplace(std::vector<Tensor> self, F&& fn) {
    for (Tensor& value : self) {
        fn(value);
    }
    return self;
}

template <typename F>
std::vector<Tensor> map_tensor_lists(const std::vector<Tensor>& self,
                                     const std::vector<Tensor>& other,
                                     F&& fn) {
    if (self.size() != other.size()) {
        TP_THROW(ValueError, "foreach tensor list arguments must have the same length");
    }
    std::vector<Tensor> result;
    result.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
        result.push_back(fn(self[i], other[i]));
    }
    return result;
}

template <typename F>
std::vector<Tensor> map_tensor_lists_inplace(std::vector<Tensor> self,
                                             const std::vector<Tensor>& other,
                                             F&& fn) {
    if (self.size() != other.size()) {
        TP_THROW(ValueError, "foreach tensor list arguments must have the same length");
    }
    for (size_t i = 0; i < self.size(); ++i) {
        fn(self[i], other[i]);
    }
    return self;
}

template <typename F>
std::vector<Tensor> map_scalar_lists(const std::vector<Tensor>& self,
                                     const std::vector<Scalar>& scalars,
                                     F&& fn) {
    if (self.size() != scalars.size()) {
        TP_THROW(ValueError, "foreach tensor and scalar lists must have the same length");
    }
    std::vector<Tensor> result;
    result.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
        result.push_back(fn(self[i], scalars[i]));
    }
    return result;
}

template <typename F>
std::vector<Tensor> map_scalar_lists_inplace(std::vector<Tensor> self,
                                             const std::vector<Scalar>& scalars,
                                             F&& fn) {
    if (self.size() != scalars.size()) {
        TP_THROW(ValueError, "foreach tensor and scalar lists must have the same length");
    }
    for (size_t i = 0; i < self.size(); ++i) {
        fn(self[i], scalars[i]);
    }
    return self;
}

template <typename F>
std::vector<Tensor> map_ternary_lists(const std::vector<Tensor>& self,
                                      const std::vector<Tensor>& tensor1,
                                      const std::vector<Tensor>& tensor2,
                                      F&& fn) {
    if (self.size() != tensor1.size() || self.size() != tensor2.size()) {
        TP_THROW(ValueError, "foreach ternary tensor lists must have the same length");
    }
    std::vector<Tensor> result;
    result.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
        result.push_back(fn(self[i], tensor1[i], tensor2[i]));
    }
    return result;
}

template <typename F>
std::vector<Tensor> map_ternary_lists_inplace(std::vector<Tensor> self,
                                              const std::vector<Tensor>& tensor1,
                                              const std::vector<Tensor>& tensor2,
                                              F&& fn) {
    if (self.size() != tensor1.size() || self.size() != tensor2.size()) {
        TP_THROW(ValueError, "foreach ternary tensor lists must have the same length");
    }
    for (size_t i = 0; i < self.size(); ++i) {
        fn(self[i], tensor1[i], tensor2[i]);
    }
    return self;
}

template <typename F>
std::vector<Tensor> map_ternary_scalar_lists(const std::vector<Tensor>& self,
                                             const std::vector<Tensor>& tensor1,
                                             const std::vector<Tensor>& tensor2,
                                             const std::vector<Scalar>& scalars,
                                             F&& fn) {
    if (self.size() != tensor1.size() || self.size() != tensor2.size() ||
        self.size() != scalars.size()) {
        TP_THROW(ValueError, "foreach ternary tensor/scalar lists must have the same length");
    }
    std::vector<Tensor> result;
    result.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
        result.push_back(fn(self[i], tensor1[i], tensor2[i], scalars[i]));
    }
    return result;
}

template <typename F>
std::vector<Tensor> map_ternary_scalar_lists_inplace(std::vector<Tensor> self,
                                                     const std::vector<Tensor>& tensor1,
                                                     const std::vector<Tensor>& tensor2,
                                                     const std::vector<Scalar>& scalars,
                                                     F&& fn) {
    if (self.size() != tensor1.size() || self.size() != tensor2.size() ||
        self.size() != scalars.size()) {
        TP_THROW(ValueError, "foreach ternary tensor/scalar lists must have the same length");
    }
    for (size_t i = 0; i < self.size(); ++i) {
        fn(self[i], tensor1[i], tensor2[i], scalars[i]);
    }
    return self;
}

template <typename F>
std::vector<Tensor> map_pair_scalar_lists(const std::vector<Tensor>& self,
                                          const std::vector<Tensor>& other,
                                          const std::vector<Scalar>& scalars,
                                          F&& fn) {
    if (self.size() != other.size() || self.size() != scalars.size()) {
        TP_THROW(ValueError, "foreach tensor/scalar lists must have the same length");
    }
    std::vector<Tensor> result;
    result.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
        result.push_back(fn(self[i], other[i], scalars[i]));
    }
    return result;
}

template <typename F>
std::vector<Tensor> map_pair_scalar_lists_inplace(std::vector<Tensor> self,
                                                  const std::vector<Tensor>& other,
                                                  const std::vector<Scalar>& scalars,
                                                  F&& fn) {
    if (self.size() != other.size() || self.size() != scalars.size()) {
        TP_THROW(ValueError, "foreach tensor/scalar lists must have the same length");
    }
    for (size_t i = 0; i < self.size(); ++i) {
        fn(self[i], other[i], scalars[i]);
    }
    return self;
}

std::vector<Tensor> foreach_add_scalar_cpu(const std::vector<Tensor>& self, Scalar scalar) {
    std::vector<Tensor> out;
    if (try_flat_scalar_out(self, scalar, out,
            [](float* o, const float* x, float v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) o[i] = x[i] + v;
            },
            [](double* o, const double* x, double v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) o[i] = x[i] + v;
            })) return out;
    return map_tensors(self, [&](const Tensor& value) { return value.add(scalar); });
}
std::vector<Tensor> foreach_add_list_cpu(const std::vector<Tensor>& self, const std::vector<Tensor>& other, const Scalar& alpha) {
    if (self.size() == other.size()) {
        std::vector<Tensor> out;
        const double a = alpha.to<double>();
        if (a == 1.0) {
            if (try_flat2_out(self, other, out,
                    [](float* o, const float* x, const float* y, int64_t b, int64_t e, bool nt) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                        if (foreach_has_avx512f()) {
                            foreach_binop_f32_avx512(0, o, x, y, 1.0f, b, e, nt);
                            return;
                        }
                        if (vecunary::avx2_available() && vecunary::fma_available()) {
                            foreach_binop_f32_avx2(0, o, x, y, 1.0f, b, e, nt);
                            return;
                        }
#elif defined(__aarch64__)
                        (void)nt;
                        foreach_binop_f32_neon(0, o, x, y, 1.0f, b, e);
                        return;
#else
                        (void)nt;
#endif
                        for (int64_t i = b; i < e; ++i) o[i] = x[i] + y[i];
                    },
                    [](double* o, const double* x, const double* y, int64_t b, int64_t e) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                        if (foreach_has_avx512f()) {
                            foreach_binop_f64_avx512(0, o, x, y, 1.0, b, e);
                            return;
                        }
                        if (vecunary::avx2_available() && vecunary::fma_available()) {
                            foreach_binop_f64_avx2(0, o, x, y, 1.0, b, e);
                            return;
                        }
#elif defined(__aarch64__)
                        foreach_binop_f64_neon(0, o, x, y, 1.0, b, e);
                        return;
#endif
                        for (int64_t i = b; i < e; ++i) o[i] = x[i] + y[i];
                    })) return out;
        } else {
            const float af = static_cast<float>(a);
            if (try_flat2_out(self, other, out,
                    [af](float* o, const float* x, const float* y, int64_t b, int64_t e, bool nt) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                        if (foreach_has_avx512f()) {
                            foreach_binop_f32_avx512(1, o, x, y, af, b, e, nt);
                            return;
                        }
                        if (vecunary::avx2_available() && vecunary::fma_available()) {
                            foreach_binop_f32_avx2(1, o, x, y, af, b, e, nt);
                            return;
                        }
#elif defined(__aarch64__)
                        (void)nt;
                        foreach_binop_f32_neon(1, o, x, y, af, b, e);
                        return;
#else
                        (void)nt;
#endif
                        for (int64_t i = b; i < e; ++i) o[i] = x[i] + af * y[i];
                    },
                    [a](double* o, const double* x, const double* y, int64_t b, int64_t e) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                        if (foreach_has_avx512f()) {
                            foreach_binop_f64_avx512(1, o, x, y, a, b, e);
                            return;
                        }
                        if (vecunary::avx2_available() && vecunary::fma_available()) {
                            foreach_binop_f64_avx2(1, o, x, y, a, b, e);
                            return;
                        }
#elif defined(__aarch64__)
                        foreach_binop_f64_neon(1, o, x, y, a, b, e);
                        return;
#endif
                        for (int64_t i = b; i < e; ++i) o[i] = x[i] + a * y[i];
                    })) return out;
        }
    }
    return map_tensor_lists(self, other, [&](const Tensor& value, const Tensor& rhs) { return value.add(rhs, alpha); });
}
std::vector<Tensor> foreach_add_scalar_list_cpu(const std::vector<Tensor>& self, const std::vector<Scalar>& scalars) {
    return map_scalar_lists(self, scalars, [&](const Tensor& value, Scalar scalar) { return value.add(scalar); });
}
std::vector<Tensor> foreach_add_tensor_cpu(const std::vector<Tensor>& self, const Tensor& other, const Scalar& alpha) {
    check_lone_count(other);
    return map_tensors(self, [&](const Tensor& value) { return value.add(other, alpha); });
}
void foreach_add_scalar_inplace_cpu(std::vector<Tensor> self, Scalar scalar) {
    map_tensors_inplace(std::move(self), [&](Tensor& value) { value.add_(scalar); });
}
void foreach_add_list_inplace_cpu(std::vector<Tensor> self, const std::vector<Tensor>& other, Scalar alpha) {
    map_tensor_lists_inplace(std::move(self), other, [&](Tensor& value, const Tensor& rhs) { value.add_(rhs, alpha); });
}
void foreach_add_scalar_list_inplace_cpu(std::vector<Tensor> self, const std::vector<Scalar>& scalars) {
    map_scalar_lists_inplace(std::move(self), scalars, [&](Tensor& value, Scalar scalar) { value.add_(scalar); });
}
void foreach_add_tensor_inplace_cpu(std::vector<Tensor> self, const Tensor& other, const Scalar& alpha) {
    check_lone_count(other);
    // Broadcast singleton fast path (optimizer state-step bumps): one flat
    // schedule instead of 100+ dispatcher round trips.
    if (other.defined() && other.numel() == 1 && other.is_contiguous() &&
        !self.empty() && self[0].dtype() == other.dtype() &&
        (other.dtype() == DType::Float32 || other.dtype() == DType::Float64)) {
        const Scalar s = alpha.to<double>() != 1.0
            ? Scalar(other.item().toDouble() * alpha.to<double>())
            : Scalar(other.item().toDouble());
        if (try_flat2_scalar_inplace(self, std::vector<Scalar>{s},
                [](float* x, float v, int64_t b, int64_t e) {
                    for (int64_t i = b; i < e; ++i) x[i] += v;
                },
                [](double* x, double v, int64_t b, int64_t e) {
                    for (int64_t i = b; i < e; ++i) x[i] += v;
                })) return;
    }
    map_tensors_inplace(std::move(self), [&](Tensor& value) { value.add_(other, alpha); });
}

#define DEFINE_FOREACH_OP(NAME, METHOD, OP_SYM, AVX_KIND) \
std::vector<Tensor> foreach_##NAME##_scalar_cpu(const std::vector<Tensor>& self, const Scalar& scalar) { \
    std::vector<Tensor> out; \
    if (try_flat_scalar_out(self, scalar, out, \
            [](float* o, const float* x, float v, int64_t b, int64_t e) { \
                for (int64_t i = b; i < e; ++i) o[i] = x[i] OP_SYM v; \
            }, \
            [](double* o, const double* x, double v, int64_t b, int64_t e) { \
                for (int64_t i = b; i < e; ++i) o[i] = x[i] OP_SYM v; \
            })) return out; \
    return map_tensors(self, [&](const Tensor& value) { return value.METHOD(scalar); }); \
} \
std::vector<Tensor> foreach_##NAME##_list_cpu(const std::vector<Tensor>& self, const std::vector<Tensor>& other) { \
    if (self.size() == other.size()) { \
        std::vector<Tensor> out; \
        if (try_flat2_out(self, other, out, \
                [](float* o, const float* x, const float* y, int64_t b, int64_t e, bool nt) { \
                    _foreach_dispatch_binop_f32(AVX_KIND, o, x, y, b, e, nt); \
                }, \
                [](double* o, const double* x, const double* y, int64_t b, int64_t e) { \
                    _foreach_dispatch_binop_f64(AVX_KIND, o, x, y, b, e); \
                })) return out; \
    } \
    return map_tensor_lists(self, other, [&](const Tensor& value, const Tensor& rhs) { return value.METHOD(rhs); }); \
} \
std::vector<Tensor> foreach_##NAME##_scalar_list_cpu(const std::vector<Tensor>& self, const std::vector<Scalar>& scalars) { \
    return map_scalar_lists(self, scalars, [&](const Tensor& value, const Scalar& scalar) { return value.METHOD(scalar); }); \
} \
std::vector<Tensor> foreach_##NAME##_tensor_cpu(const std::vector<Tensor>& self, const Tensor& other) { \
    check_lone_count(other); \
    return map_tensors(self, [&](const Tensor& value) { return value.METHOD(other); }); \
} \
void foreach_##NAME##_tensor_inplace_cpu(std::vector<Tensor> self, const Tensor& other) { \
    check_lone_count(other); \
    map_tensors_inplace(std::move(self), [&](Tensor& value) { value.copy_(value.METHOD(other)); }); \
} \
void foreach_##NAME##_scalar_inplace_cpu(std::vector<Tensor> self, const Scalar& scalar) { \
    map_tensors_inplace(std::move(self), [&](Tensor& value) { value.copy_(value.METHOD(scalar)); }); \
} \
void foreach_##NAME##_list_inplace_cpu(std::vector<Tensor> self, const std::vector<Tensor>& other) { \
    map_tensor_lists_inplace(std::move(self), other, [&](Tensor& value, const Tensor& rhs) { value.copy_(value.METHOD(rhs)); }); \
} \
void foreach_##NAME##_scalar_list_inplace_cpu(std::vector<Tensor> self, const std::vector<Scalar>& scalars) { \
    map_scalar_lists_inplace(std::move(self), scalars, [&](Tensor& value, const Scalar& scalar) { value.copy_(value.METHOD(scalar)); }); \
}

inline void _foreach_dispatch_binop_f32(int kind, float* o, const float* x, const float* y, int64_t b, int64_t e, bool nt = false) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (foreach_has_avx512f()) {
        foreach_binop_f32_avx512(kind, o, x, y, 1.0f, b, e, nt);
        return;
    }
    if (vecunary::avx2_available() && vecunary::fma_available()) {
        foreach_binop_f32_avx2(kind, o, x, y, 1.0f, b, e, nt);
        return;
    }
#elif defined(__aarch64__)
    (void)nt;
    foreach_binop_f32_neon(kind, o, x, y, 1.0f, b, e);
    return;
#else
    (void)nt;
#endif
    if (kind == 2) {
        for (int64_t i = b; i < e; ++i) o[i] = x[i] * y[i];
    } else {
        for (int64_t i = b; i < e; ++i) o[i] = x[i] / y[i];
    }
}

inline void _foreach_dispatch_binop_f64(int kind, double* o, const double* x, const double* y, int64_t b, int64_t e) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (foreach_has_avx512f()) {
        foreach_binop_f64_avx512(kind, o, x, y, 1.0, b, e);
        return;
    }
    if (vecunary::avx2_available() && vecunary::fma_available()) {
        foreach_binop_f64_avx2(kind, o, x, y, 1.0, b, e);
        return;
    }
#elif defined(__aarch64__)
    foreach_binop_f64_neon(kind, o, x, y, 1.0, b, e);
    return;
#endif
    if (kind == 2) {
        for (int64_t i = b; i < e; ++i) o[i] = x[i] * y[i];
    } else {
        for (int64_t i = b; i < e; ++i) o[i] = x[i] / y[i];
    }
}

DEFINE_FOREACH_OP(mul, mul, *, 2)
DEFINE_FOREACH_OP(div, div, /, 3)
#undef DEFINE_FOREACH_OP

// sub's out variants call the base kernels with an alpha, following the
// hand-written add kernels above), so spell them out instead of using
// DEFINE_FOREACH_OP.
std::vector<Tensor> foreach_sub_scalar_cpu(const std::vector<Tensor>& self, const Scalar& scalar) {
    return map_tensors(self, [&](const Tensor& value) { return value.sub(scalar); });
}
std::vector<Tensor> foreach_sub_list_cpu(const std::vector<Tensor>& self, const std::vector<Tensor>& other, const Scalar& alpha) {
    return map_tensor_lists(self, other, [&](const Tensor& value, const Tensor& rhs) { return value.sub(rhs, alpha); });
}
std::vector<Tensor> foreach_sub_scalar_list_cpu(const std::vector<Tensor>& self, const std::vector<Scalar>& scalars) {
    return map_scalar_lists(self, scalars, [&](const Tensor& value, Scalar scalar) { return value.sub(scalar); });
}
std::vector<Tensor> foreach_sub_tensor_cpu(const std::vector<Tensor>& self, const Tensor& other, const Scalar& alpha) {
    check_lone_count(other);
    return map_tensors(self, [&](const Tensor& value) { return value.sub(other, alpha); });
}
void foreach_sub_tensor_inplace_cpu(std::vector<Tensor> self, const Tensor& other, const Scalar& alpha) {
    check_lone_count(other);
    if (other.defined() && other.numel() == 1 && other.is_contiguous() &&
        !self.empty() && self[0].dtype() == other.dtype() &&
        (other.dtype() == DType::Float32 || other.dtype() == DType::Float64)) {
        const double v = other.item().toDouble() * alpha.to<double>();
        if (try_flat2_scalar_inplace(self, std::vector<Scalar>{Scalar(v)},
                [v](float* x, float, int64_t b, int64_t e) {
                    for (int64_t i = b; i < e; ++i) x[i] -= static_cast<float>(v);
                },
                [v](double* x, double, int64_t b, int64_t e) {
                    for (int64_t i = b; i < e; ++i) x[i] -= v;
                })) return;
    }
    map_tensors_inplace(std::move(self), [&](Tensor& value) { value.copy_(value.sub(other, alpha)); });
}
void foreach_sub_scalar_inplace_cpu(std::vector<Tensor> self, const Scalar& scalar) {
    map_tensors_inplace(std::move(self), [&](Tensor& value) { value.copy_(value.sub(scalar)); });
}
void foreach_sub_list_inplace_cpu(std::vector<Tensor> self, const std::vector<Tensor>& other, const Scalar& alpha) {
    map_tensor_lists_inplace(std::move(self), other, [&](Tensor& value, const Tensor& rhs) { value.copy_(value.sub(rhs, alpha)); });
}
void foreach_sub_scalar_list_inplace_cpu(std::vector<Tensor> self, const std::vector<Scalar>& scalars) {
    map_scalar_lists_inplace(std::move(self), scalars, [&](Tensor& value, Scalar scalar) { value.copy_(value.sub(scalar)); });
}

#define DEFINE_FOREACH_UNARY(NAME, METHOD) \
std::vector<Tensor> foreach_##NAME##_cpu(const std::vector<Tensor>& self) { \
    return map_tensors(self, [&](const Tensor& value) { return value.METHOD(); }); \
} \
void foreach_##NAME##_inplace_cpu(std::vector<Tensor> self) { \
    map_tensors_inplace(std::move(self), [&](Tensor& value) { value.copy_(value.METHOD()); }); \
}

DEFINE_FOREACH_UNARY(sqrt, sqrt)
DEFINE_FOREACH_UNARY(rsqrt, rsqrt)
DEFINE_FOREACH_UNARY(neg, neg)
DEFINE_FOREACH_UNARY(abs, abs)
DEFINE_FOREACH_UNARY(sign, sign)
DEFINE_FOREACH_UNARY(acos, acos)
DEFINE_FOREACH_UNARY(asin, asin)
DEFINE_FOREACH_UNARY(atan, atan)
DEFINE_FOREACH_UNARY(ceil, ceil)
DEFINE_FOREACH_UNARY(cos, cos)
DEFINE_FOREACH_UNARY(cosh, cosh)
DEFINE_FOREACH_UNARY(erf, erf)
DEFINE_FOREACH_UNARY(erfc, erfc)
DEFINE_FOREACH_UNARY(exp, exp)
DEFINE_FOREACH_UNARY(expm1, expm1)
DEFINE_FOREACH_UNARY(floor, floor)
DEFINE_FOREACH_UNARY(frac, frac)
DEFINE_FOREACH_UNARY(lgamma, lgamma)
DEFINE_FOREACH_UNARY(log, log)
DEFINE_FOREACH_UNARY(log10, log10)
DEFINE_FOREACH_UNARY(log1p, log1p)
DEFINE_FOREACH_UNARY(log2, log2)
DEFINE_FOREACH_UNARY(round, round)
DEFINE_FOREACH_UNARY(sigmoid, sigmoid)
DEFINE_FOREACH_UNARY(sin, sin)
DEFINE_FOREACH_UNARY(sinh, sinh)
DEFINE_FOREACH_UNARY(tan, tan)
DEFINE_FOREACH_UNARY(tanh, tanh)
DEFINE_FOREACH_UNARY(trunc, trunc)
#undef DEFINE_FOREACH_UNARY

std::vector<Tensor> foreach_max_cpu(const std::vector<Tensor>& self) {
    return map_tensors(self, [](const Tensor& value) { return value.max(); });
}

std::vector<Tensor> foreach_norm_cpu(const std::vector<Tensor>& self,
                                     const Scalar& ord,
                                     std::optional<DType> dtype) {
    const double p = ord.toDouble();
    const bool supported_p = (p == 2.0 || p == 1.0 || (std::isinf(p) && p > 0.0));
    if (supported_p && flat_group_ok({&self})) {
        const DType src_dt = self[0].dtype();
        const DType out_dt = dtype.value_or(src_dt);
        if (out_dt == src_dt) {
            const size_t n = self.size();
            const bool is32 = (src_dt == DType::Float32);

            const void* ptrs_stack[64];
            int64_t numels_stack[64];
            double totals_stack[64];
            std::vector<const void*> ptrs_heap;
            std::vector<int64_t> numels_heap;
            std::vector<double> totals_heap;
            const void** ptrs = ptrs_stack;
            int64_t* numels = numels_stack;
            double* totals = totals_stack;
            if (n > 64) {
                ptrs_heap.resize(n);
                numels_heap.resize(n);
                totals_heap.resize(n);
                ptrs = ptrs_heap.data();
                numels = numels_heap.data();
                totals = totals_heap.data();
            }

            int64_t total_elems = 0;
            for (size_t i = 0; i < n; ++i) {
                ptrs[i] = self[i].data_ptr();
                numels[i] = self[i].numel();
                totals[i] = 0.0;
                total_elems += numels[i];
            }

            auto reduce_range = [&](const void* ptr, int64_t b, int64_t e) -> double {
                if (is32) {
                    const float* x = static_cast<const float*>(ptr);
                    if (p == 2.0) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                        if (foreach_has_avx512f()) {
                            return foreach_norm2_sq_f32_avx512(x, b, e);
                        }
                        if (vecunary::avx2_available() && vecunary::fma_available()) {
                            return foreach_norm2_sq_f32_avx2(x, b, e);
                        }
#elif defined(__aarch64__)
                        return foreach_norm2_sq_f32_neon(x, b, e);
#endif
                        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                        int64_t i = b;
                        for (; i + 4 <= e; i += 4) {
                            const double a = x[i], bv = x[i + 1], d = x[i + 2], ev = x[i + 3];
                            s0 += a * a; s1 += bv * bv; s2 += d * d; s3 += ev * ev;
                        }
                        double s = (s0 + s1) + (s2 + s3);
                        for (; i < e; ++i) s += static_cast<double>(x[i]) * x[i];
                        return s;
                    } else if (p == 1.0) {
                        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                        int64_t i = b;
                        for (; i + 4 <= e; i += 4) {
                            s0 += std::abs(static_cast<double>(x[i]));
                            s1 += std::abs(static_cast<double>(x[i + 1]));
                            s2 += std::abs(static_cast<double>(x[i + 2]));
                            s3 += std::abs(static_cast<double>(x[i + 3]));
                        }
                        double s = (s0 + s1) + (s2 + s3);
                        for (; i < e; ++i) s += std::abs(static_cast<double>(x[i]));
                        return s;
                    } else {
                        double m = 0.0;
                        for (int64_t i = b; i < e; ++i) {
                            const double v = std::abs(static_cast<double>(x[i]));
                            if (std::isnan(v) || v > m) m = v;
                        }
                        return m;
                    }
                } else {
                    const double* x = static_cast<const double*>(ptr);
                    if (p == 2.0) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                        if (foreach_has_avx512f()) {
                            return foreach_norm2_sq_f64_avx512(x, b, e);
                        }
                        if (vecunary::avx2_available() && vecunary::fma_available()) {
                            return foreach_norm2_sq_f64_avx2(x, b, e);
                        }
#elif defined(__aarch64__)
                        return foreach_norm2_sq_f64_neon(x, b, e);
#endif
                        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                        int64_t i = b;
                        for (; i + 4 <= e; i += 4) {
                            s0 += x[i] * x[i];
                            s1 += x[i + 1] * x[i + 1];
                            s2 += x[i + 2] * x[i + 2];
                            s3 += x[i + 3] * x[i + 3];
                        }
                        double s = (s0 + s1) + (s2 + s3);
                        for (; i < e; ++i) s += x[i] * x[i];
                        return s;
                    } else if (p == 1.0) {
                        double s = 0.0;
                        for (int64_t i = b; i < e; ++i) s += std::abs(x[i]);
                        return s;
                    } else {
                        double m = 0.0;
                        for (int64_t i = b; i < e; ++i) {
                            const double v = std::abs(x[i]);
                            if (std::isnan(v) || v > m) m = v;
                        }
                        return m;
                    }
                }
            };

            if (total_elems <= kForeachGrain || get_num_threads() <= 1 || in_parallel_region()) {
                for (size_t i = 0; i < n; ++i) {
                    if (numels[i] > 0) totals[i] = reduce_range(ptrs[i], 0, numels[i]);
                }
            } else {
                const int64_t chunk_sz = std::max<int64_t>(
                    kForeachGrain, total_elems / std::max<int64_t>(1, get_num_threads() * 8));
                FlatChunk work_stack[128];
                std::vector<FlatChunk> work_heap;
                size_t work_count = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (numels[i] == 0) continue;
                    work_count += static_cast<size_t>((numels[i] + chunk_sz - 1) / chunk_sz);
                }
                FlatChunk* work = work_stack;
                if (work_count > 128) {
                    work_heap.resize(work_count);
                    work = work_heap.data();
                }
                size_t wi = 0;
                for (size_t i = 0; i < n; ++i) {
                    for (int64_t b = 0; b < numels[i]; b += chunk_sz) {
                        work[wi++] = {static_cast<int64_t>(i), b,
                                      std::min<int64_t>(b + chunk_sz, numels[i])};
                    }
                }
                struct alignas(64) PaddedDouble { double v = 0.0; };
                PaddedDouble chunk_res_stack[128];
                std::vector<PaddedDouble> chunk_res_heap;
                PaddedDouble* chunk_res = chunk_res_stack;
                if (wi > 128) {
                    chunk_res_heap.resize(wi);
                    chunk_res = chunk_res_heap.data();
                }
                parallel_for(0, static_cast<int64_t>(wi), 1,
                             [&](int64_t wb, int64_t we) {
                    for (int64_t k = wb; k < we; ++k) {
                        const FlatChunk c = work[static_cast<size_t>(k)];
                        chunk_res[static_cast<size_t>(k)].v =
                            reduce_range(ptrs[static_cast<size_t>(c.list_index)], c.begin, c.end);
                    }
                });
                const bool is_inf = std::isinf(p);
                for (size_t k = 0; k < wi; ++k) {
                    const size_t li = static_cast<size_t>(work[k].list_index);
                    const double v = chunk_res[k].v;
                    if (is_inf) {
                        if (std::isnan(v) || (!std::isnan(totals[li]) && v > totals[li])) {
                            totals[li] = v;
                        }
                    } else {
                        totals[li] += v;
                    }
                }
            }

            std::vector<Tensor> result;
            result.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                const double val = (p == 2.0) ? std::sqrt(totals[i]) : totals[i];
                Tensor t = alloc_scalar_cpu_foreach(out_dt);
                if (is32) *t.data_ptr<float>() = static_cast<float>(val);
                else *t.data_ptr<double>() = val;
                result.push_back(std::move(t));
            }
            return result;
        }
    }
    return map_tensors(self, [&](const Tensor& value) {
        Tensor input = dtype.has_value() ? value.to(*dtype) : value;
        return input.norm(p);
    });
}

std::vector<Tensor> foreach_powsum_cpu(const std::vector<Tensor>& self,
                                       const Scalar& ord,
                                       std::optional<DType> dtype) {
    return map_tensors(self, [&](const Tensor& value) {
        Tensor input = dtype.has_value() ? value.to(*dtype) : value;
        return input.abs().pow(ord).sum();
    });
}

std::vector<Tensor> foreach_clone_cpu(
        const std::vector<Tensor>& self,
        std::optional<int64_t> /*memory_format*/) {
    return map_tensors(self, [](const Tensor& value) { return value.clone(); });
}

std::vector<Tensor> foreach_copy_cpu(const std::vector<Tensor>& self,
                                     const std::vector<Tensor>& src,
                                     bool /*non_blocking*/) {
    return map_tensor_lists(self, src,
        [](const Tensor& /*destination*/, const Tensor& source) {
            return source.clone();
        });
}

std::vector<Tensor> foreach_mm_cpu(const std::vector<Tensor>& self,
                                   const std::vector<Tensor>& mat2) {
    return map_tensor_lists(self, mat2,
        [](const Tensor& lhs, const Tensor& rhs) { return lhs.mm(rhs); });
}

// Taking the reciprocal is the one place a counting payload answers in a wider
// width than it came in: a count has no negative power to fold into itself, so
// the walk keeps the measured shape the formula needs rather than refusing.
std::vector<Tensor> foreach_reciprocal_cpu(const std::vector<Tensor>& self) {
    return map_tensors(self, [&](const Tensor& value) {
        return value.reciprocal();
    });
}
void foreach_reciprocal_inplace_cpu(std::vector<Tensor> self) {
    map_tensors_inplace(std::move(self), [&](Tensor& value) {
        value.reciprocal_();
    });
}

std::vector<Tensor> foreach_addcmul_scalar_cpu(
        const std::vector<Tensor>& self, const std::vector<Tensor>& tensor1,
        const std::vector<Tensor>& tensor2, const Scalar& value) {
    return map_ternary_lists(self, tensor1, tensor2,
        [&](const Tensor& x, const Tensor& a, const Tensor& b) {
            return x.addcmul(a, b, value);
        });
}
void foreach_addcmul_scalar_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Tensor>& tensor1,
        const std::vector<Tensor>& tensor2, Scalar value) {
    map_ternary_lists_inplace(std::move(self), tensor1, tensor2,
        [&](Tensor& x, const Tensor& a, const Tensor& b) { x.addcmul_(a, b, value); });
}
std::vector<Tensor> foreach_addcdiv_scalar_cpu(
        const std::vector<Tensor>& self, const std::vector<Tensor>& tensor1,
        const std::vector<Tensor>& tensor2, const Scalar& value) {
    return map_ternary_lists(self, tensor1, tensor2,
        [&](const Tensor& x, const Tensor& a, const Tensor& b) {
            return x.addcdiv(a, b, value);
        });
}
void foreach_addcdiv_scalar_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Tensor>& tensor1,
        const std::vector<Tensor>& tensor2, Scalar value) {
    map_ternary_lists_inplace(std::move(self), tensor1, tensor2,
        [&](Tensor& x, const Tensor& a, const Tensor& b) { x.addcdiv_(a, b, value); });
}

std::vector<Tensor> foreach_addcmul_scalar_list_cpu(
        const std::vector<Tensor>& self, const std::vector<Tensor>& tensor1,
        const std::vector<Tensor>& tensor2, const std::vector<Scalar>& scalars) {
    return map_ternary_scalar_lists(self, tensor1, tensor2, scalars,
        [&](const Tensor& x, const Tensor& a, const Tensor& b, Scalar value) {
            return x.addcmul(a, b, value);
        });
}
void foreach_addcmul_scalar_list_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Tensor>& tensor1,
        const std::vector<Tensor>& tensor2, const std::vector<Scalar>& scalars) {
    map_ternary_scalar_lists_inplace(std::move(self), tensor1, tensor2, scalars,
        [&](Tensor& x, const Tensor& a, const Tensor& b, Scalar value) {
            x.addcmul_(a, b, value);
        });
}
std::vector<Tensor> foreach_addcmul_tensor_cpu(
        const std::vector<Tensor>& self, const std::vector<Tensor>& tensor1,
        const std::vector<Tensor>& tensor2, const Tensor& scalars) {
    const auto scalar_values = unpack_packed_scalar_tensor(scalars, self.size());
    return map_ternary_scalar_lists(self, tensor1, tensor2, scalar_values,
        [&](const Tensor& x, const Tensor& a, const Tensor& b, Scalar value) {
            return x.addcmul(a, b, value);
        });
}
void foreach_addcmul_tensor_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Tensor>& tensor1,
        const std::vector<Tensor>& tensor2, const Tensor& scalars) {
    const auto scalar_values = unpack_packed_scalar_tensor(scalars, self.size());
    map_ternary_scalar_lists_inplace(std::move(self), tensor1, tensor2,
        scalar_values,
        [&](Tensor& x, const Tensor& a, const Tensor& b, Scalar value) {
            x.addcmul_(a, b, value);
        });
}

std::vector<Tensor> foreach_addcdiv_scalar_list_cpu(
        const std::vector<Tensor>& self, const std::vector<Tensor>& tensor1,
        const std::vector<Tensor>& tensor2, const std::vector<Scalar>& scalars) {
    return map_ternary_scalar_lists(self, tensor1, tensor2, scalars,
        [&](const Tensor& x, const Tensor& a, const Tensor& b, Scalar value) {
            return x.addcdiv(a, b, value);
        });
}
void foreach_addcdiv_scalar_list_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Tensor>& tensor1,
        const std::vector<Tensor>& tensor2, const std::vector<Scalar>& scalars) {
    map_ternary_scalar_lists_inplace(std::move(self), tensor1, tensor2, scalars,
        [&](Tensor& x, const Tensor& a, const Tensor& b, Scalar value) {
            x.addcdiv_(a, b, value);
        });
}
std::vector<Tensor> foreach_addcdiv_tensor_cpu(
        const std::vector<Tensor>& self, const std::vector<Tensor>& tensor1,
        const std::vector<Tensor>& tensor2, const Tensor& scalars) {
    const auto scalar_values = unpack_packed_scalar_tensor(scalars, self.size());
    return map_ternary_scalar_lists(self, tensor1, tensor2, scalar_values,
        [&](const Tensor& x, const Tensor& a, const Tensor& b, Scalar value) {
            return x.addcdiv(a, b, value);
        });
}
void foreach_addcdiv_tensor_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Tensor>& tensor1,
        const std::vector<Tensor>& tensor2, const Tensor& scalars) {
    const auto scalar_values = unpack_packed_scalar_tensor(scalars, self.size());
    map_ternary_scalar_lists_inplace(std::move(self), tensor1, tensor2,
        scalar_values,
        [&](Tensor& x, const Tensor& a, const Tensor& b, Scalar value) {
            x.addcdiv_(a, b, value);
        });
}

std::vector<Tensor> foreach_lerp_scalar_cpu(
        const std::vector<Tensor>& self, const std::vector<Tensor>& end, const Scalar& weight) {
    return map_tensor_lists(self, end,
        [&](const Tensor& x, const Tensor& y) { return x.lerp(y, weight); });
}
std::vector<Tensor> foreach_lerp_list_cpu(
        const std::vector<Tensor>& self, const std::vector<Tensor>& end,
        const std::vector<Tensor>& weight) {
    if (self.size() != end.size() || self.size() != weight.size()) {
        TP_THROW(ValueError, "foreach lerp lists must have the same length");
    }
    std::vector<Tensor> result;
    result.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) result.push_back(self[i].lerp(end[i], weight[i]));
    return result;
}
void foreach_lerp_scalar_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Tensor>& end, Scalar weight) {
    map_tensor_lists_inplace(std::move(self), end,
        [&](Tensor& x, const Tensor& y) { x.copy_(x.lerp(y, weight)); });
}
void foreach_lerp_list_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Tensor>& end,
        const std::vector<Tensor>& weight) {
    if (self.size() != end.size() || self.size() != weight.size()) {
        TP_THROW(ValueError, "foreach lerp lists must have the same length");
    }
    for (size_t i = 0; i < self.size(); ++i) self[i].copy_(self[i].lerp(end[i], weight[i]));
}
std::vector<Tensor> foreach_lerp_scalar_list_cpu(
        const std::vector<Tensor>& self, const std::vector<Tensor>& end,
        const std::vector<Scalar>& weight) {
    return map_pair_scalar_lists(self, end, weight,
        [&](const Tensor& x, const Tensor& y, Scalar w) { return x.lerp(y, w); });
}
void foreach_lerp_scalar_list_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Tensor>& end,
        const std::vector<Scalar>& weight) {
    map_pair_scalar_lists_inplace(std::move(self), end, weight,
        [&](Tensor& x, const Tensor& y, Scalar w) { x.copy_(x.lerp(y, w)); });
}

std::vector<Tensor> foreach_pow_scalar_cpu(const std::vector<Tensor>& self, const Scalar& exponent) {
    return map_tensors(self, [&](const Tensor& value) { return value.pow(exponent); });
}
std::vector<Tensor> foreach_pow_scalar_tensor_cpu(
        const Scalar& self, const std::vector<Tensor>& exponent) {
    return map_tensors(exponent, [&](const Tensor& value) {
        Tensor base = Tensor::full({}, self, value.dtype(), value.device());
        return base.pow(value);
    });
}
std::vector<Tensor> foreach_pow_tensor_tensor_cpu(
        const Tensor& self, const std::vector<Tensor>& exponent) {
    return map_tensors(exponent, [&](const Tensor& value) {
        return self.pow(value);
    });
}
std::vector<Tensor> foreach_pow_list_cpu(const std::vector<Tensor>& self, const std::vector<Tensor>& exponent) {
    return map_tensor_lists(self, exponent, [&](const Tensor& value, const Tensor& rhs) { return value.pow(rhs); });
}
void foreach_pow_scalar_inplace_cpu(std::vector<Tensor> self, const Scalar& exponent) {
    map_tensors_inplace(std::move(self), [&](Tensor& value) { value.copy_(value.pow(exponent)); });
}
void foreach_pow_list_inplace_cpu(std::vector<Tensor> self, const std::vector<Tensor>& exponent) {
    map_tensor_lists_inplace(std::move(self), exponent, [&](Tensor& value, const Tensor& rhs) { value.copy_(value.pow(rhs)); });
}
std::vector<Tensor> foreach_pow_scalar_list_cpu(
        const std::vector<Tensor>& self, const std::vector<Scalar>& exponent) {
    return map_scalar_lists(self, exponent,
        [&](const Tensor& value, Scalar rhs) { return value.pow(rhs); });
}
void foreach_pow_scalar_list_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Scalar>& exponent) {
    map_scalar_lists_inplace(std::move(self), exponent,
        [&](Tensor& value, Scalar rhs) { value.copy_(value.pow(rhs)); });
}

std::vector<Tensor> foreach_clamp_min_scalar_cpu(const std::vector<Tensor>& self, const Scalar& scalar) {
    return map_tensors(self, [&](const Tensor& value) { return value.clamp(scalar, std::nullopt); });
}
std::vector<Tensor> foreach_clamp_max_scalar_cpu(const std::vector<Tensor>& self, const Scalar& scalar) {
    return map_tensors(self, [&](const Tensor& value) { return value.clamp(std::nullopt, scalar); });
}
void foreach_clamp_min_scalar_inplace_cpu(std::vector<Tensor> self, Scalar scalar) {
    map_tensors_inplace(std::move(self), [&](Tensor& value) { value.copy_(value.clamp(scalar, std::nullopt)); });
}
void foreach_clamp_max_scalar_inplace_cpu(std::vector<Tensor> self, Scalar scalar) {
    map_tensors_inplace(std::move(self), [&](Tensor& value) { value.copy_(value.clamp(std::nullopt, scalar)); });
}

std::vector<Tensor> foreach_clamp_min_list_cpu(
        const std::vector<Tensor>& self, const std::vector<Tensor>& other) {
    return map_tensor_lists(self, other,
        [&](const Tensor& value, const Tensor& rhs) { return Tensor::maximum(value, rhs); });
}
void foreach_clamp_min_list_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Tensor>& other) {
    map_tensor_lists_inplace(std::move(self), other,
        [&](Tensor& value, const Tensor& rhs) { value.copy_(Tensor::maximum(value, rhs)); });
}
std::vector<Tensor> foreach_clamp_max_list_cpu(
        const std::vector<Tensor>& self, const std::vector<Tensor>& other) {
    return map_tensor_lists(self, other,
        [&](const Tensor& value, const Tensor& rhs) { return Tensor::minimum(value, rhs); });
}
void foreach_clamp_max_list_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Tensor>& other) {
    map_tensor_lists_inplace(std::move(self), other,
        [&](Tensor& value, const Tensor& rhs) { value.copy_(Tensor::minimum(value, rhs)); });
}
std::vector<Tensor> foreach_clamp_min_scalar_list_cpu(
        const std::vector<Tensor>& self, const std::vector<Scalar>& scalars) {
    return map_scalar_lists(self, scalars,
        [&](const Tensor& value, Scalar rhs) { return value.clamp(rhs, std::nullopt); });
}
void foreach_clamp_min_scalar_list_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Scalar>& scalars) {
    map_scalar_lists_inplace(std::move(self), scalars,
        [&](Tensor& value, Scalar rhs) { value.copy_(value.clamp(rhs, std::nullopt)); });
}
std::vector<Tensor> foreach_clamp_max_scalar_list_cpu(
        const std::vector<Tensor>& self, const std::vector<Scalar>& scalars) {
    return map_scalar_lists(self, scalars,
        [&](const Tensor& value, Scalar rhs) { return value.clamp(std::nullopt, rhs); });
}
void foreach_clamp_max_scalar_list_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Scalar>& scalars) {
    map_scalar_lists_inplace(std::move(self), scalars,
        [&](Tensor& value, Scalar rhs) { value.copy_(value.clamp(std::nullopt, rhs)); });
}

std::vector<Tensor> foreach_maximum_scalar_cpu(const std::vector<Tensor>& self, const Scalar& scalar) {
    return foreach_clamp_min_scalar_cpu(self, scalar);
}
std::vector<Tensor> foreach_minimum_scalar_cpu(const std::vector<Tensor>& self, const Scalar& scalar) {
    return foreach_clamp_max_scalar_cpu(self, scalar);
}
void foreach_maximum_scalar_inplace_cpu(std::vector<Tensor> self, const Scalar& scalar) {
    foreach_clamp_min_scalar_inplace_cpu(std::move(self), scalar);
}
void foreach_minimum_scalar_inplace_cpu(std::vector<Tensor> self, const Scalar& scalar) {
    foreach_clamp_max_scalar_inplace_cpu(std::move(self), scalar);
}

std::vector<Tensor> foreach_maximum_list_cpu(
        const std::vector<Tensor>& self, const std::vector<Tensor>& other) {
    return map_tensor_lists(self, other,
        [&](const Tensor& value, const Tensor& rhs) { return Tensor::maximum(value, rhs); });
}
void foreach_maximum_list_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Tensor>& other) {
    map_tensor_lists_inplace(std::move(self), other,
        [&](Tensor& value, const Tensor& rhs) { value.copy_(Tensor::maximum(value, rhs)); });
}
std::vector<Tensor> foreach_maximum_scalar_list_cpu(
        const std::vector<Tensor>& self, const std::vector<Scalar>& scalars) {
    return foreach_clamp_min_scalar_list_cpu(self, scalars);
}
void foreach_maximum_scalar_list_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Scalar>& scalars) {
    foreach_clamp_min_scalar_list_inplace_cpu(std::move(self), scalars);
}
std::vector<Tensor> foreach_minimum_list_cpu(
        const std::vector<Tensor>& self, const std::vector<Tensor>& other) {
    return map_tensor_lists(self, other,
        [&](const Tensor& value, const Tensor& rhs) { return Tensor::minimum(value, rhs); });
}
void foreach_minimum_list_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Tensor>& other) {
    map_tensor_lists_inplace(std::move(self), other,
        [&](Tensor& value, const Tensor& rhs) { value.copy_(Tensor::minimum(value, rhs)); });
}
std::vector<Tensor> foreach_minimum_scalar_list_cpu(
        const std::vector<Tensor>& self, const std::vector<Scalar>& scalars) {
    return foreach_clamp_max_scalar_list_cpu(self, scalars);
}
void foreach_minimum_scalar_list_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Scalar>& scalars) {
    foreach_clamp_max_scalar_list_inplace_cpu(std::move(self), scalars);
}

void foreach_copy_inplace_cpu(
        std::vector<Tensor> self, const std::vector<Tensor>& src, bool non_blocking) {
    map_tensor_lists_inplace(std::move(self), src,
        [&](Tensor& value, const Tensor& rhs) { value.copy_(rhs, non_blocking); });
}
std::vector<Tensor> foreach_zero_cpu(const std::vector<Tensor>& self) {
    return map_tensors(self, [](const Tensor& value) {
        return value.clone().zero_();
    });
}
void foreach_zero_inplace_cpu(std::vector<Tensor> self) {
    for (Tensor& value : self) value.zero_();
}

// tensors.  Compute the list first so aliasing between `out` and an input has
// the same non-destructive behavior as the native foreach kernels, then copy
// each result into its corresponding output handle.
void copy_foreach_out_cpu(std::vector<Tensor> result,
                          std::vector<Tensor> out,
                          const char* op_name) {
    if (result.size() != out.size()) {
        TP_THROW(ValueError, std::string(op_name) +
            ": output list must have the same length as the input list");
    }
    for (size_t i = 0; i < result.size(); ++i) {
        out[i].copy_(result[i]);
    }
}

#define DEFINE_FOREACH_UNARY_OUT(NAME) \
void foreach_##NAME##_out_cpu(const std::vector<Tensor>& self, \
                              std::vector<Tensor> out) { \
    copy_foreach_out_cpu(foreach_##NAME##_cpu(self), std::move(out), \
                         "_foreach_" #NAME ".out"); \
}
DEFINE_FOREACH_UNARY_OUT(sqrt)
DEFINE_FOREACH_UNARY_OUT(rsqrt)
DEFINE_FOREACH_UNARY_OUT(neg)
DEFINE_FOREACH_UNARY_OUT(abs)
DEFINE_FOREACH_UNARY_OUT(reciprocal)
DEFINE_FOREACH_UNARY_OUT(sign)
DEFINE_FOREACH_UNARY_OUT(acos)
DEFINE_FOREACH_UNARY_OUT(asin)
DEFINE_FOREACH_UNARY_OUT(atan)
DEFINE_FOREACH_UNARY_OUT(ceil)
DEFINE_FOREACH_UNARY_OUT(cos)
DEFINE_FOREACH_UNARY_OUT(cosh)
DEFINE_FOREACH_UNARY_OUT(erf)
DEFINE_FOREACH_UNARY_OUT(erfc)
DEFINE_FOREACH_UNARY_OUT(exp)
DEFINE_FOREACH_UNARY_OUT(expm1)
DEFINE_FOREACH_UNARY_OUT(floor)
DEFINE_FOREACH_UNARY_OUT(frac)
DEFINE_FOREACH_UNARY_OUT(lgamma)
DEFINE_FOREACH_UNARY_OUT(log)
DEFINE_FOREACH_UNARY_OUT(log10)
DEFINE_FOREACH_UNARY_OUT(log1p)
DEFINE_FOREACH_UNARY_OUT(log2)
DEFINE_FOREACH_UNARY_OUT(round)
DEFINE_FOREACH_UNARY_OUT(sigmoid)
DEFINE_FOREACH_UNARY_OUT(sin)
DEFINE_FOREACH_UNARY_OUT(sinh)
DEFINE_FOREACH_UNARY_OUT(tan)
DEFINE_FOREACH_UNARY_OUT(tanh)
DEFINE_FOREACH_UNARY_OUT(trunc)
#undef DEFINE_FOREACH_UNARY_OUT

#define DEFINE_FOREACH_ADD_SUB_OUT(NAME) \
void foreach_##NAME##_scalar_out_cpu(const std::vector<Tensor>& self, const Scalar& scalar, \
                                     std::vector<Tensor> out) { \
    copy_foreach_out_cpu(foreach_##NAME##_scalar_cpu(self, scalar), std::move(out), \
                         "_foreach_" #NAME ".Scalar_out"); \
} \
void foreach_##NAME##_list_out_cpu(const std::vector<Tensor>& self, \
                                   const std::vector<Tensor>& other, const Scalar& alpha, \
                                   std::vector<Tensor> out) { \
    copy_foreach_out_cpu(foreach_##NAME##_list_cpu(self, other, alpha), std::move(out), \
                         "_foreach_" #NAME ".List_out"); \
} \
void foreach_##NAME##_scalar_list_out_cpu(const std::vector<Tensor>& self, \
                                          const std::vector<Scalar>& scalars, \
                                          std::vector<Tensor> out) { \
    copy_foreach_out_cpu(foreach_##NAME##_scalar_list_cpu(self, scalars), std::move(out), \
                         "_foreach_" #NAME ".ScalarList_out"); \
} \
void foreach_##NAME##_tensor_out_cpu(const std::vector<Tensor>& self, const Tensor& other, \
                                     const Scalar& alpha, std::vector<Tensor> out) { \
    copy_foreach_out_cpu(foreach_##NAME##_tensor_cpu(self, other, alpha), std::move(out), \
                         "_foreach_" #NAME ".Tensor_out"); \
}
DEFINE_FOREACH_ADD_SUB_OUT(add)
DEFINE_FOREACH_ADD_SUB_OUT(sub)
#undef DEFINE_FOREACH_ADD_SUB_OUT

#define DEFINE_FOREACH_MUL_DIV_OUT(NAME) \
void foreach_##NAME##_scalar_out_cpu(const std::vector<Tensor>& self, const Scalar& scalar, \
                                     std::vector<Tensor> out) { \
    copy_foreach_out_cpu(foreach_##NAME##_scalar_cpu(self, scalar), std::move(out), \
                         "_foreach_" #NAME ".Scalar_out"); \
} \
void foreach_##NAME##_list_out_cpu(const std::vector<Tensor>& self, \
                                   const std::vector<Tensor>& other, \
                                   std::vector<Tensor> out) { \
    copy_foreach_out_cpu(foreach_##NAME##_list_cpu(self, other), std::move(out), \
                         "_foreach_" #NAME ".List_out"); \
} \
void foreach_##NAME##_scalar_list_out_cpu(const std::vector<Tensor>& self, \
                                          const std::vector<Scalar>& scalars, \
                                          std::vector<Tensor> out) { \
    copy_foreach_out_cpu(foreach_##NAME##_scalar_list_cpu(self, scalars), std::move(out), \
                         "_foreach_" #NAME ".ScalarList_out"); \
} \
void foreach_##NAME##_tensor_out_cpu(const std::vector<Tensor>& self, const Tensor& other, \
                                     std::vector<Tensor> out) { \
    copy_foreach_out_cpu(foreach_##NAME##_tensor_cpu(self, other), std::move(out), \
                         "_foreach_" #NAME ".Tensor_out"); \
}
DEFINE_FOREACH_MUL_DIV_OUT(mul)
DEFINE_FOREACH_MUL_DIV_OUT(div)
#undef DEFINE_FOREACH_MUL_DIV_OUT

#define DEFINE_FOREACH_TERNARY_OUT(NAME) \
void foreach_##NAME##_scalar_out_cpu(const std::vector<Tensor>& self, \
                                     const std::vector<Tensor>& tensor1, \
                                     const std::vector<Tensor>& tensor2, const Scalar& value, \
                                     std::vector<Tensor> out) { \
    copy_foreach_out_cpu(foreach_##NAME##_scalar_cpu(self, tensor1, tensor2, value), \
                         std::move(out), "_foreach_" #NAME ".Scalar_out"); \
} \
void foreach_##NAME##_scalar_list_out_cpu(const std::vector<Tensor>& self, \
                                          const std::vector<Tensor>& tensor1, \
                                          const std::vector<Tensor>& tensor2, \
                                          const std::vector<Scalar>& scalars, \
                                          std::vector<Tensor> out) { \
    copy_foreach_out_cpu(foreach_##NAME##_scalar_list_cpu(self, tensor1, tensor2, scalars), \
                         std::move(out), "_foreach_" #NAME ".ScalarList_out"); \
} \
void foreach_##NAME##_tensor_out_cpu(const std::vector<Tensor>& self, \
                                     const std::vector<Tensor>& tensor1, \
                                     const std::vector<Tensor>& tensor2, const Tensor& scalars, \
                                     std::vector<Tensor> out) { \
    copy_foreach_out_cpu(foreach_##NAME##_tensor_cpu(self, tensor1, tensor2, scalars), \
                         std::move(out), "_foreach_" #NAME ".Tensor_out"); \
}
DEFINE_FOREACH_TERNARY_OUT(addcmul)
DEFINE_FOREACH_TERNARY_OUT(addcdiv)
#undef DEFINE_FOREACH_TERNARY_OUT

void foreach_lerp_scalar_out_cpu(const std::vector<Tensor>& self,
                                  const std::vector<Tensor>& end,
                                  const Scalar& weight, std::vector<Tensor> out) {
    copy_foreach_out_cpu(foreach_lerp_scalar_cpu(self, end, weight), std::move(out),
                         "_foreach_lerp.Scalar_out");
}
void foreach_lerp_list_out_cpu(const std::vector<Tensor>& self,
                               const std::vector<Tensor>& end,
                               const std::vector<Tensor>& weight,
                               std::vector<Tensor> out) {
    copy_foreach_out_cpu(foreach_lerp_list_cpu(self, end, weight), std::move(out),
                         "_foreach_lerp.List_out");
}
void foreach_lerp_scalar_list_out_cpu(const std::vector<Tensor>& self,
                                      const std::vector<Tensor>& end,
                                      const std::vector<Scalar>& weight,
                                      std::vector<Tensor> out) {
    copy_foreach_out_cpu(foreach_lerp_scalar_list_cpu(self, end, weight), std::move(out),
                         "_foreach_lerp.ScalarList_out");
}

#define DEFINE_FOREACH_CLAMP_OUT(NAME) \
void foreach_##NAME##_scalar_out_cpu(const std::vector<Tensor>& self, const Scalar& scalar, \
                                     std::vector<Tensor> out) { \
    copy_foreach_out_cpu(foreach_##NAME##_scalar_cpu(self, scalar), std::move(out), \
                         "_foreach_" #NAME ".Scalar_out"); \
} \
void foreach_##NAME##_list_out_cpu(const std::vector<Tensor>& self, \
                                   const std::vector<Tensor>& other, \
                                   std::vector<Tensor> out) { \
    copy_foreach_out_cpu(foreach_##NAME##_list_cpu(self, other), std::move(out), \
                         "_foreach_" #NAME ".List_out"); \
} \
void foreach_##NAME##_scalar_list_out_cpu(const std::vector<Tensor>& self, \
                                          const std::vector<Scalar>& scalars, \
                                          std::vector<Tensor> out) { \
    copy_foreach_out_cpu(foreach_##NAME##_scalar_list_cpu(self, scalars), std::move(out), \
                         "_foreach_" #NAME ".ScalarList_out"); \
}
DEFINE_FOREACH_CLAMP_OUT(clamp_min)
DEFINE_FOREACH_CLAMP_OUT(clamp_max)
DEFINE_FOREACH_CLAMP_OUT(maximum)
DEFINE_FOREACH_CLAMP_OUT(minimum)
#undef DEFINE_FOREACH_CLAMP_OUT

void foreach_clone_out_cpu(const std::vector<Tensor>& self,
                           std::optional<int64_t> memory_format,
                           std::vector<Tensor> out) {
    copy_foreach_out_cpu(foreach_clone_cpu(self, memory_format), std::move(out),
                         "_foreach_clone.out");
}
void foreach_copy_out_cpu(const std::vector<Tensor>& self,
                          const std::vector<Tensor>& src,
                          bool non_blocking, std::vector<Tensor> out) {
    copy_foreach_out_cpu(foreach_copy_cpu(self, src, non_blocking), std::move(out),
                         "_foreach_copy.out");
}
void foreach_max_out_cpu(const std::vector<Tensor>& self, std::vector<Tensor> out) {
    copy_foreach_out_cpu(foreach_max_cpu(self), std::move(out), "_foreach_max.out");
}
void foreach_norm_out_cpu(const std::vector<Tensor>& self, const Scalar& ord,
                          std::optional<DType> dtype,
                          std::vector<Tensor> out) {
    copy_foreach_out_cpu(foreach_norm_cpu(self, ord, dtype), std::move(out),
                         "_foreach_norm.Scalar_out");
}
void foreach_pow_scalar_out_cpu(const std::vector<Tensor>& self, const Scalar& exponent,
                                std::vector<Tensor> out) {
    copy_foreach_out_cpu(foreach_pow_scalar_cpu(self, exponent), std::move(out),
                         "_foreach_pow.Scalar_out");
}
void foreach_pow_list_out_cpu(const std::vector<Tensor>& self,
                              const std::vector<Tensor>& exponent,
                              std::vector<Tensor> out) {
    copy_foreach_out_cpu(foreach_pow_list_cpu(self, exponent), std::move(out),
                         "_foreach_pow.List_out");
}
void foreach_pow_scalar_list_out_cpu(const std::vector<Tensor>& self,
                                     const std::vector<Scalar>& exponent,
                                     std::vector<Tensor> out) {
    copy_foreach_out_cpu(foreach_pow_scalar_list_cpu(self, exponent), std::move(out),
                         "_foreach_pow.ScalarList_out");
}
void foreach_powsum_out_cpu(const std::vector<Tensor>& self, const Scalar& ord,
                            std::optional<DType> dtype,
                            std::vector<Tensor> out) {
    copy_foreach_out_cpu(foreach_powsum_cpu(self, ord, dtype), std::move(out),
                         "_foreach_powsum.Scalar_out");
}
void foreach_zero_out_cpu(const std::vector<Tensor>& self, std::vector<Tensor> out) {
    copy_foreach_out_cpu(foreach_zero_cpu(self), std::move(out), "_foreach_zero.out");
}

} // namespace


// ------------------------------------------------------------------
// Fast-path wrappers: flat single-schedule execution for the hot
// optimizer foreach ops, falling back to the per-tensor dispatcher
// implementations whenever the flat contract can't be met
// (non-contiguous, mixed dtype/device, non-fp32/64, non-CPU).
// ------------------------------------------------------------------

void foreach_add_scalar_fast_cpu(std::vector<Tensor> self, const Scalar& s) {
    if (try_flat2_scalar_inplace(self, std::vector<Scalar>{s},
            [](float* x, float v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) x[i] += v;
            },
            [](double* x, double v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) x[i] += v;
            })) return;
    foreach_add_scalar_inplace_cpu(std::move(self), s);
}

void foreach_add_scalar_list_fast_cpu(std::vector<Tensor> self,
                                      const std::vector<Scalar>& sc) {
    if (try_flat2_scalar_inplace(self, sc,
            [](float* x, float v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) x[i] += v;
            },
            [](double* x, double v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) x[i] += v;
            })) return;
    foreach_add_scalar_list_inplace_cpu(std::move(self), sc);
}

void foreach_add_list_fast_cpu(std::vector<Tensor> self,
                               const std::vector<Tensor>& other, const Scalar& a) {
    if (try_flat2_inplace(self, other,
            [a](float* x, const float* y, int64_t b, int64_t e) {
                const float av = a.to<float>();
                for (int64_t i = b; i < e; ++i) x[i] += av * y[i];
            },
            [a](double* x, const double* y, int64_t b, int64_t e) {
                const double av = a.to<double>();
                for (int64_t i = b; i < e; ++i) x[i] += av * y[i];
            })) return;
    foreach_add_list_inplace_cpu(std::move(self), other, a);
}

#define TP_FAST_BINARY_SCALAR(NAME, OP)                                       \
void foreach_##NAME##_scalar_fast_cpu(std::vector<Tensor> self, const Scalar& s) {   \
    if (try_flat2_scalar_inplace(self, std::vector<Scalar>{s},                \
            [](float* x, float v, int64_t b, int64_t e) {                     \
                for (int64_t i = b; i < e; ++i) x[i] = x[i] OP v;             \
            },                                                                \
            [](double* x, double v, int64_t b, int64_t e) {                   \
                for (int64_t i = b; i < e; ++i) x[i] = x[i] OP v;             \
            })) return;                                                       \
    foreach_##NAME##_scalar_inplace_cpu(std::move(self), s);                    \
}                                                                             \
void foreach_##NAME##_scalar_list_fast_cpu(std::vector<Tensor> self,            \
                                         const std::vector<Scalar>& sc) {     \
    if (try_flat2_scalar_inplace(self, sc,                                    \
            [](float* x, float v, int64_t b, int64_t e) {                     \
                for (int64_t i = b; i < e; ++i) x[i] = x[i] OP v;             \
            },                                                                \
            [](double* x, double v, int64_t b, int64_t e) {                   \
                for (int64_t i = b; i < e; ++i) x[i] = x[i] OP v;             \
            })) return;                                                       \
    foreach_##NAME##_scalar_list_inplace_cpu(std::move(self), sc);              \
}                                                                             \
void foreach_##NAME##_list_fast_cpu(std::vector<Tensor> self,                   \
                                  const std::vector<Tensor>& other) {         \
    if (try_flat2_inplace(self, other,                                        \
            [](float* x, const float* y, int64_t b, int64_t e) {              \
                for (int64_t i = b; i < e; ++i) x[i] = x[i] OP y[i];          \
            },                                                                \
            [](double* x, const double* y, int64_t b, int64_t e) {            \
                for (int64_t i = b; i < e; ++i) x[i] = x[i] OP y[i];          \
            })) return;                                                       \
    foreach_##NAME##_list_inplace_cpu(std::move(self), other);                  \
}

TP_FAST_BINARY_SCALAR(div, /)
TP_FAST_BINARY_SCALAR(mul, *)
#undef TP_FAST_BINARY_SCALAR

void foreach_sub_scalar_list_fast_cpu(std::vector<Tensor> self,
                                      const std::vector<Scalar>& sc) {
    if (try_flat2_scalar_inplace(self, sc,
            [](float* x, float v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) x[i] -= v;
            },
            [](double* x, double v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) x[i] -= v;
            })) return;
    foreach_sub_scalar_list_inplace_cpu(std::move(self), sc);
}

void foreach_sub_list_fast_cpu(std::vector<Tensor> self,
                               const std::vector<Tensor>& other, const Scalar& alpha) {
    const double a = alpha.to<double>();
    if (try_flat2_inplace(self, other,
            [a](float* x, const float* y, int64_t b, int64_t e) {
                const float af = static_cast<float>(a);
                for (int64_t i = b; i < e; ++i) x[i] -= af * y[i];
            },
            [a](double* x, const double* y, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) x[i] -= a * y[i];
            })) return;
    foreach_sub_list_inplace_cpu(std::move(self), other, alpha);
}

void foreach_sub_scalar_fast_cpu(std::vector<Tensor> self, const Scalar& s) {
    if (try_flat2_scalar_inplace(self, std::vector<Scalar>{s},
            [](float* x, float v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) x[i] -= v;
            },
            [](double* x, double v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) x[i] -= v;
            })) return;
    foreach_sub_scalar_inplace_cpu(std::move(self), s);
}

void foreach_sqrt_fast_cpu(std::vector<Tensor> self) {
    if (try_flat1_inplace(self,
            [](float* x, int64_t b, int64_t e) {
                vecunary::run_f32(vecunary::VOp::Sqrt, {}, x, x, b, e);
            },
            [](double* x, int64_t b, int64_t e) {
                vecunary::run_f64(vecunary::VOp::Sqrt, {}, x, x, b, e);
            })) return;
    foreach_sqrt_inplace_cpu(std::move(self));
}

void foreach_rsqrt_fast_cpu(std::vector<Tensor> self) {
    if (try_flat1_inplace(self,
            [](float* x, int64_t b, int64_t e) {
                vecunary::run_f32(vecunary::VOp::Rsqrt, {}, x, x, b, e);
            },
            [](double* x, int64_t b, int64_t e) {
                vecunary::run_f64(vecunary::VOp::Rsqrt, {}, x, x, b, e);
            })) return;
    foreach_rsqrt_inplace_cpu(std::move(self));
}

void foreach_neg_fast_cpu(std::vector<Tensor> self) {
    if (try_flat1_inplace(self,
            [](float* x, int64_t b, int64_t e) {
                vecunary::run_f32(vecunary::VOp::Neg, {}, x, x, b, e);
            },
            [](double* x, int64_t b, int64_t e) {
                vecunary::run_f64(vecunary::VOp::Neg, {}, x, x, b, e);
            })) return;
    foreach_neg_inplace_cpu(std::move(self));
}

void foreach_abs_fast_cpu(std::vector<Tensor> self) {
    if (try_flat1_inplace(self,
            [](float* x, int64_t b, int64_t e) {
                vecunary::run_f32(vecunary::VOp::Abs, {}, x, x, b, e);
            },
            [](double* x, int64_t b, int64_t e) {
                vecunary::run_f64(vecunary::VOp::Abs, {}, x, x, b, e);
            })) return;
    foreach_abs_inplace_cpu(std::move(self));
}

void foreach_reciprocal_fast_cpu(std::vector<Tensor> self) {
    if (try_flat1_inplace(self,
            [](float* x, int64_t b, int64_t e) {
                vecunary::run_f32(vecunary::VOp::Reciprocal, {}, x, x, b, e);
            },
            [](double* x, int64_t b, int64_t e) {
                vecunary::run_f64(vecunary::VOp::Reciprocal, {}, x, x, b, e);
            })) return;
    foreach_reciprocal_inplace_cpu(std::move(self));
}

void foreach_maximum_list_fast_cpu(std::vector<Tensor> self,
                                   const std::vector<Tensor>& other) {
    if (try_flat2_inplace(self, other,
            [](float* x, const float* y, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i)
                    if (y[i] > x[i]) x[i] = y[i];
            },
            [](double* x, const double* y, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i)
                    if (y[i] > x[i]) x[i] = y[i];
            })) return;
    foreach_maximum_list_inplace_cpu(std::move(self), other);
}

void foreach_lerp_scalar_fast_cpu(std::vector<Tensor> self,
                                  const std::vector<Tensor>& end,
                                  const Scalar& weight) {
    if (try_flat2_inplace(self, end,
            [weight](float* x, const float* y, int64_t b, int64_t e) {
                const float w = weight.to<float>();
                for (int64_t i = b; i < e; ++i) x[i] += w * (y[i] - x[i]);
            },
            [weight](double* x, const double* y, int64_t b, int64_t e) {
                const double w = weight.to<double>();
                for (int64_t i = b; i < e; ++i) x[i] += w * (y[i] - x[i]);
            })) return;
    foreach_lerp_scalar_inplace_cpu(std::move(self), end, weight);
}

void foreach_addcmul_scalar_fast_cpu(std::vector<Tensor> self,
                                     const std::vector<Tensor>& t1,
                                     const std::vector<Tensor>& t2,
                                     const Scalar& value) {
    if (!flat_group_ok({&self, &t1, &t2})) {
        foreach_addcmul_scalar_inplace_cpu(std::move(self), t1, t2, value);
        return;
    }
    const bool is32 = self[0].dtype() == DType::Float32;
    const size_t n = self.size();
    std::vector<void*> xp(n), x1(n), x2(n);
    std::vector<int64_t> numels(n);
    for (size_t i = 0; i < n; ++i) {
        // Broadcast tensor lists are not supported by the flat schedule.
        if (t1[i].numel() != self[i].numel() || t2[i].numel() != self[i].numel()) {
            foreach_addcmul_scalar_inplace_cpu(std::move(self), t1, t2, value);
            return;
        }
        xp[i] = self[i].data_ptr(); x1[i] = t1[i].data_ptr();
        x2[i] = t2[i].data_ptr(); numels[i] = self[i].numel();
    }
    const auto work = flat_chunks(n, numels);
    if (is32) {
        const float v = value.to<float>();
        parallel_for(0, static_cast<int64_t>(work.size()), 1,
                     [&](int64_t wb, int64_t we) {
            for (int64_t k = wb; k < we; ++k) {
                const FlatChunk c = work[static_cast<size_t>(k)];
                const size_t li = static_cast<size_t>(c.list_index);
                auto* x = static_cast<float*>(xp[li]);
                const auto* a = static_cast<const float*>(x1[li]);
                const auto* b = static_cast<const float*>(x2[li]);
                for (int64_t i = c.begin; i < c.end; ++i)
                    x[i] += v * a[i] * b[i];
            }
        });
    } else {
        const double v = value.to<double>();
        parallel_for(0, static_cast<int64_t>(work.size()), 1,
                     [&](int64_t wb, int64_t we) {
            for (int64_t k = wb; k < we; ++k) {
                const FlatChunk c = work[static_cast<size_t>(k)];
                const size_t li = static_cast<size_t>(c.list_index);
                auto* x = static_cast<double*>(xp[li]);
                const auto* a = static_cast<const double*>(x1[li]);
                const auto* b = static_cast<const double*>(x2[li]);
                for (int64_t i = c.begin; i < c.end; ++i)
                    x[i] += v * a[i] * b[i];
            }
        });
    }
    flat_bump(self);
}

void foreach_addcdiv_scalar_fast_cpu(std::vector<Tensor> self,
                                     const std::vector<Tensor>& t1,
                                     const std::vector<Tensor>& t2,
                                     const Scalar& value) {
    if (!flat_group_ok({&self, &t1, &t2})) {
        foreach_addcdiv_scalar_inplace_cpu(std::move(self), t1, t2, value);
        return;
    }
    const bool is32 = self[0].dtype() == DType::Float32;
    const size_t n = self.size();
    std::vector<void*> xp(n), x1(n), x2(n);
    std::vector<int64_t> numels(n);
    std::vector<char> bcast1(n), bcast2(n);
    for (size_t i = 0; i < n; ++i) {
        if (t1[i].numel() != 1 && t1[i].numel() != self[i].numel()) {
            foreach_addcdiv_scalar_inplace_cpu(std::move(self), t1, t2, value);
            return;
        }
        if (t2[i].numel() != 1 && t2[i].numel() != self[i].numel()) {
            foreach_addcdiv_scalar_inplace_cpu(std::move(self), t1, t2, value);
            return;
        }
        bcast1[i] = t1[i].numel() == 1;
        bcast2[i] = t2[i].numel() == 1;
        xp[i] = self[i].data_ptr(); x1[i] = t1[i].data_ptr();
        x2[i] = t2[i].data_ptr(); numels[i] = self[i].numel();
    }
    const auto work = flat_chunks(n, numels);
    if (is32) {
        const float v = value.to<float>();
        parallel_for(0, static_cast<int64_t>(work.size()), 1,
                     [&](int64_t wb, int64_t we) {
            for (int64_t k = wb; k < we; ++k) {
                const FlatChunk c = work[static_cast<size_t>(k)];
                const size_t li = static_cast<size_t>(c.list_index);
                auto* x = static_cast<float*>(xp[li]);
                const auto* a = static_cast<const float*>(x1[li]);
                const auto* b = static_cast<const float*>(x2[li]);
                for (int64_t i = c.begin; i < c.end; ++i)
                    x[i] += v * a[i] / b[i];
            }
        });
    } else {
        const double v = value.to<double>();
        parallel_for(0, static_cast<int64_t>(work.size()), 1,
                     [&](int64_t wb, int64_t we) {
            for (int64_t k = wb; k < we; ++k) {
                const FlatChunk c = work[static_cast<size_t>(k)];
                const size_t li = static_cast<size_t>(c.list_index);
                auto* x = static_cast<double*>(xp[li]);
                const auto* a = static_cast<const double*>(x1[li]);
                const auto* b = static_cast<const double*>(x2[li]);
                for (int64_t i = c.begin; i < c.end; ++i)
                    x[i] += v * a[i] / b[i];
            }
        });
    }
    flat_bump(self);
}

void foreach_clamp_min_scalar_fast_cpu(std::vector<Tensor> self, const Scalar& s) {
    if (try_flat2_scalar_inplace(self, std::vector<Scalar>{s},
            [](float* x, float v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) if (x[i] < v) x[i] = v;
            },
            [](double* x, double v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) if (x[i] < v) x[i] = v;
            })) return;
    foreach_clamp_min_scalar_inplace_cpu(std::move(self), s);
}

void foreach_clamp_max_scalar_fast_cpu(std::vector<Tensor> self, const Scalar& s) {
    if (try_flat2_scalar_inplace(self, std::vector<Scalar>{s},
            [](float* x, float v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) if (x[i] > v) x[i] = v;
            },
            [](double* x, double v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) if (x[i] > v) x[i] = v;
            })) return;
    foreach_clamp_max_scalar_inplace_cpu(std::move(self), s);
}

// ---- out-variant fast paths -------------------------------------------

template <typename F32, typename F64>
std::optional<std::vector<Tensor>> try_flat2_out(
        const std::vector<Tensor>& xs, const std::vector<Tensor>& ys,
        F32&& f32, F64&& f64) {
    if (!flat_group_ok({&xs, &ys})) return std::nullopt;
    std::vector<Tensor> out;
    out.reserve(xs.size());
    for (const Tensor& t : xs) out.push_back(Tensor::empty_like(t));
    const bool is32 = xs[0].dtype() == DType::Float32;
    const size_t n = xs.size();
    std::vector<void*> dp(n);
    std::vector<const void*> yp(n);
    std::vector<int64_t> numels(n);
    for (size_t i = 0; i < n; ++i) {
        dp[i] = out[i].data_ptr();
        yp[i] = ys[i].data_ptr();
        numels[i] = xs[i].numel();
    }
    const auto work = flat_chunks(n, numels);
    parallel_for(0, static_cast<int64_t>(work.size()), 1,
                 [&](int64_t wb, int64_t we) {
        for (int64_t k = wb; k < we; ++k) {
            const FlatChunk c = work[static_cast<size_t>(k)];
            const size_t li = static_cast<size_t>(c.list_index);
            if (is32) {
                f32(static_cast<float*>(dp[li]),
                    static_cast<const float*>(yp[li]), c.begin, c.end);
            } else {
                f64(static_cast<double*>(dp[li]),
                    static_cast<const double*>(yp[li]), c.begin, c.end);
            }
        }
    });
    return out;
}

template <typename F32, typename F64>
std::optional<std::vector<Tensor>> try_flat1_out(const std::vector<Tensor>& xs,
                                                 F32&& f32, F64&& f64);

std::vector<Tensor> foreach_neg_out_fast_cpu(const std::vector<Tensor>& self);

template <typename S32, typename S64>
static std::optional<std::vector<Tensor>> flat_unary_scalar_out(
        const std::vector<Tensor>& xs, S32&& s32, S64&& s64);

void foreach_mul_scalar_out_fast_cpu(const std::vector<Tensor>& self,
                                     const Scalar& s, std::vector<Tensor> out) {
    if (!flat_group_ok({&self}) || out.size() != self.size()) {
        foreach_mul_scalar_out_cpu(self, s, std::move(out));
        return;
    }
    const bool is32 = self[0].dtype() == DType::Float32;
    const size_t n = self.size();
    std::vector<void*> dp(n);
    std::vector<const void*> sp(n);
    std::vector<int64_t> numels(n);
    for (size_t i = 0; i < n; ++i) {
        dp[i] = out[i].data_ptr(); sp[i] = self[i].data_ptr();
        numels[i] = self[i].numel();
    }
    const auto work = flat_chunks(n, numels);
    if (is32) {
        const float v = s.to<float>();
        parallel_for(0, static_cast<int64_t>(work.size()), 1,
                     [&](int64_t wb, int64_t we) {
            for (int64_t k = wb; k < we; ++k) {
                const FlatChunk c = work[static_cast<size_t>(k)];
                const size_t li = static_cast<size_t>(c.list_index);
                auto* d = static_cast<float*>(dp[li]);
                const auto* x = static_cast<const float*>(sp[li]);
                for (int64_t i = c.begin; i < c.end; ++i) d[i] = x[i] * v;
            }
        });
    } else {
        const double v = s.to<double>();
        parallel_for(0, static_cast<int64_t>(work.size()), 1,
                     [&](int64_t wb, int64_t we) {
            for (int64_t k = wb; k < we; ++k) {
                const FlatChunk c = work[static_cast<size_t>(k)];
                const size_t li = static_cast<size_t>(c.list_index);
                auto* d = static_cast<double*>(dp[li]);
                const auto* x = static_cast<const double*>(sp[li]);
                for (int64_t i = c.begin; i < c.end; ++i) d[i] = x[i] * v;
            }
        });
    }
    return;
}





// ---- flat out-variant wrappers (hot optimizer ops); out filled in place --

static bool flat_unary_out_fill(const std::vector<Tensor>& xs,
                                std::vector<Tensor>& out,
                                const std::function<void(float*, const float*, int64_t, int64_t)>& f32,
                                const std::function<void(double*, const double*, int64_t, int64_t)>& f64) {
    if (!flat_group_ok({&xs})) return false;
    const bool is32 = xs[0].dtype() == DType::Float32;
    const size_t n = xs.size();
    std::vector<void*> dp(n);
    std::vector<const void*> sp(n);
    std::vector<int64_t> numels(n);
    for (size_t i = 0; i < n; ++i) {
        if (!out[i].defined() || out[i].numel() != xs[i].numel()) return false;
        dp[i] = out[i].data_ptr(); sp[i] = xs[i].data_ptr();
        numels[i] = xs[i].numel();
    }
    const auto work = flat_chunks(n, numels);
    parallel_for(0, static_cast<int64_t>(work.size()), 1,
                 [&](int64_t wb, int64_t we) {
        for (int64_t k = wb; k < we; ++k) {
            const FlatChunk c = work[static_cast<size_t>(k)];
            const size_t li = static_cast<size_t>(c.list_index);
            if (is32) f32(static_cast<float*>(dp[li]),
                          static_cast<const float*>(sp[li]), c.begin, c.end);
            else f64(static_cast<double*>(dp[li]),
                     static_cast<const double*>(sp[li]), c.begin, c.end);
        }
    });
    return true;
}

void foreach_sqrt_out_fast_cpu(const std::vector<Tensor>& self,
                               std::vector<Tensor> out) {
    if (!flat_unary_out_fill(self, out,
            [](float* d, const float* x, int64_t b, int64_t e) {
                vecunary::run_f32(vecunary::VOp::Sqrt, {}, x, d, b, e);
            },
            [](double* d, const double* x, int64_t b, int64_t e) {
                vecunary::run_f64(vecunary::VOp::Sqrt, {}, x, d, b, e);
            })) {
        foreach_sqrt_out_cpu(self, std::move(out));
    }
}

void foreach_neg_out_fast_cpu(const std::vector<Tensor>& self,
                              std::vector<Tensor> out) {
    if (!flat_unary_out_fill(self, out,
            [](float* d, const float* x, int64_t b, int64_t e) {
                vecunary::run_f32(vecunary::VOp::Neg, {}, x, d, b, e);
            },
            [](double* d, const double* x, int64_t b, int64_t e) {
                vecunary::run_f64(vecunary::VOp::Neg, {}, x, d, b, e);
            })) {
        foreach_neg_out_cpu(self, std::move(out));
    }
}

static bool flat_binary_scalar_out_fill(
        const std::vector<Tensor>& xs, Scalar s, std::vector<Tensor>& out,
        const std::function<void(float*, const float*, float, int64_t, int64_t)>& f32,
        const std::function<void(double*, const double*, double, int64_t, int64_t)>& f64) {
    if (!flat_group_ok({&xs})) return false;
    const bool is32 = xs[0].dtype() == DType::Float32;
    const size_t n = xs.size();
    std::vector<void*> dp(n);
    std::vector<const void*> sp(n);
    std::vector<int64_t> numels(n);
    for (size_t i = 0; i < n; ++i) {
        if (!out[i].defined() || out[i].numel() != xs[i].numel()) return false;
        dp[i] = out[i].data_ptr(); sp[i] = xs[i].data_ptr();
        numels[i] = xs[i].numel();
    }
    const auto work = flat_chunks(n, numels);
    if (is32) {
        const float v = s.to<float>();
        parallel_for(0, static_cast<int64_t>(work.size()), 1,
                     [&](int64_t wb, int64_t we) {
            for (int64_t k = wb; k < we; ++k) {
                const FlatChunk c = work[static_cast<size_t>(k)];
                const size_t li = static_cast<size_t>(c.list_index);
                f32(static_cast<float*>(dp[li]),
                    static_cast<const float*>(sp[li]), v, c.begin, c.end);
            }
        });
    } else {
        const double v = s.to<double>();
        parallel_for(0, static_cast<int64_t>(work.size()), 1,
                     [&](int64_t wb, int64_t we) {
            for (int64_t k = wb; k < we; ++k) {
                const FlatChunk c = work[static_cast<size_t>(k)];
                const size_t li = static_cast<size_t>(c.list_index);
                f64(static_cast<double*>(dp[li]),
                    static_cast<const double*>(sp[li]), v, c.begin, c.end);
            }
        });
    }
    return true;
}

void foreach_add_scalar_out_fast_cpu(const std::vector<Tensor>& self,
                                     const Scalar& s, std::vector<Tensor> out) {
    if (!flat_binary_scalar_out_fill(self, s, out,
            [](float* d, const float* x, float v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) d[i] = x[i] + v;
            },
            [](double* d, const double* x, double v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) d[i] = x[i] + v;
            })) {
        foreach_add_scalar_out_cpu(self, s, std::move(out));
    }
}

void foreach_sub_scalar_out_fast_cpu(const std::vector<Tensor>& self,
                                     const Scalar& s, std::vector<Tensor> out) {
    if (!flat_binary_scalar_out_fill(self, s, out,
            [](float* d, const float* x, float v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) d[i] = x[i] - v;
            },
            [](double* d, const double* x, double v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) d[i] = x[i] - v;
            })) {
        foreach_sub_scalar_out_cpu(self, s, std::move(out));
    }
}

void foreach_div_scalar_out_fast_cpu(const std::vector<Tensor>& self,
                                     const Scalar& s, std::vector<Tensor> out) {
    if (!flat_binary_scalar_out_fill(self, s, out,
            [](float* d, const float* x, float v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) d[i] = x[i] / v;
            },
            [](double* d, const double* x, double v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) d[i] = x[i] / v;
            })) {
        foreach_div_scalar_out_cpu(self, s, std::move(out));
    }
}

void foreach_pow_scalar_out_fast_cpu(const std::vector<Tensor>& self,
                                     const Scalar& s, std::vector<Tensor> out) {
    if (!flat_binary_scalar_out_fill(self, s, out,
            [](float* d, const float* x, float v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) d[i] = std::pow(x[i], v);
            },
            [](double* d, const double* x, double v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) d[i] = std::pow(x[i], v);
            })) {
        foreach_pow_scalar_out_cpu(self, s, std::move(out));
    }
}



// ---- flat returning-variant wrappers (allocate once, single schedule) --

std::vector<Tensor> foreach_alloc_like(const std::vector<Tensor>& xs) {
    std::vector<Tensor> out;
    out.reserve(xs.size());
    for (const Tensor& t : xs) out.push_back(Tensor::empty_like(t));
    return out;
}

template <typename S32, typename S64>
static bool flat_binary_scalar_ret(const std::vector<Tensor>& xs, Scalar s,
                                   std::vector<Tensor>& out,
                                   S32&& s32, S64&& s64) {
    if (!flat_group_ok({&xs})) return false;
    const bool is32 = xs[0].dtype() == DType::Float32;
    const size_t n = xs.size();
    std::vector<void*> dp(n);
    std::vector<const void*> sp(n);
    std::vector<int64_t> numels(n);
    for (size_t i = 0; i < n; ++i) {
        dp[i] = out[i].data_ptr(); sp[i] = xs[i].data_ptr();
        numels[i] = xs[i].numel();
    }
    const auto work = flat_chunks(n, numels);
    if (is32) {
        const float v = s.to<float>();
        parallel_for(0, static_cast<int64_t>(work.size()), 1,
                     [&](int64_t wb, int64_t we) {
            for (int64_t k = wb; k < we; ++k) {
                const FlatChunk c = work[static_cast<size_t>(k)];
                const size_t li = static_cast<size_t>(c.list_index);
                s32(static_cast<float*>(dp[li]),
                    static_cast<const float*>(sp[li]), v, c.begin, c.end);
            }
        });
    } else {
        const double v = s.to<double>();
        parallel_for(0, static_cast<int64_t>(work.size()), 1,
                     [&](int64_t wb, int64_t we) {
            for (int64_t k = wb; k < we; ++k) {
                const FlatChunk c = work[static_cast<size_t>(k)];
                const size_t li = static_cast<size_t>(c.list_index);
                s64(static_cast<double*>(dp[li]),
                    static_cast<const double*>(sp[li]), v, c.begin, c.end);
            }
        });
    }
    return true;
}

std::vector<Tensor> foreach_sub_scalar_ret_fast_cpu(
        const std::vector<Tensor>& self, const Scalar& s) {
    std::vector<Tensor> out = foreach_alloc_like(self);
    if (flat_binary_scalar_ret(self, s, out,
            [](float* d, const float* x, float v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) d[i] = x[i] - v;
            },
            [](double* d, const double* x, double v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) d[i] = x[i] - v;
            })) return out;
    return foreach_sub_scalar_cpu(self, s);
}

std::vector<Tensor> foreach_add_scalar_ret_fast_cpu(
        const std::vector<Tensor>& self, const Scalar& s) {
    std::vector<Tensor> out = foreach_alloc_like(self);
    if (flat_binary_scalar_ret(self, s, out,
            [](float* d, const float* x, float v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) d[i] = x[i] + v;
            },
            [](double* d, const double* x, double v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) d[i] = x[i] + v;
            })) return out;
    return foreach_add_scalar_cpu(self, s);
}

std::vector<Tensor> foreach_mul_scalar_ret_fast_cpu(
        const std::vector<Tensor>& self, const Scalar& s) {
    std::vector<Tensor> out = foreach_alloc_like(self);
    if (flat_binary_scalar_ret(self, s, out,
            [](float* d, const float* x, float v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) d[i] = x[i] * v;
            },
            [](double* d, const double* x, double v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) d[i] = x[i] * v;
            })) return out;
    return foreach_mul_scalar_cpu(self, s);
}

std::vector<Tensor> foreach_div_scalar_ret_fast_cpu(
        const std::vector<Tensor>& self, const Scalar& s) {
    std::vector<Tensor> out = foreach_alloc_like(self);
    if (flat_binary_scalar_ret(self, s, out,
            [](float* d, const float* x, float v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) d[i] = x[i] / v;
            },
            [](double* d, const double* x, double v, int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) d[i] = x[i] / v;
            })) return out;
    return foreach_div_scalar_cpu(self, s);
}

std::vector<Tensor> foreach_sqrt_ret_fast_cpu(const std::vector<Tensor>& self) {
    if (!flat_group_ok({&self})) return foreach_sqrt_cpu(self);
    std::vector<Tensor> out = foreach_alloc_like(self);
    const bool is32 = self[0].dtype() == DType::Float32;
    const size_t n = self.size();
    std::vector<void*> dp(n);
    std::vector<const void*> sp(n);
    std::vector<int64_t> numels(n);
    for (size_t i = 0; i < n; ++i) {
        dp[i] = out[i].data_ptr(); sp[i] = self[i].data_ptr();
        numels[i] = self[i].numel();
    }
    const auto work = flat_chunks(n, numels);
    parallel_for(0, static_cast<int64_t>(work.size()), 1,
                 [&](int64_t wb, int64_t we) {
        for (int64_t k = wb; k < we; ++k) {
            const FlatChunk c = work[static_cast<size_t>(k)];
            const size_t li = static_cast<size_t>(c.list_index);
            if (is32) {
                auto* d = static_cast<float*>(dp[li]);
                const auto* x = static_cast<const float*>(sp[li]);
                vecunary::run_f32(vecunary::VOp::Sqrt, {}, x, d,
                                  c.begin, c.end);
            } else {
                auto* d = static_cast<double*>(dp[li]);
                const auto* x = static_cast<const double*>(sp[li]);
                vecunary::run_f64(vecunary::VOp::Sqrt, {}, x, d,
                                  c.begin, c.end);
            }
        }
    });
    return out;
}


TENSORPLAY_LIBRARY_IMPL(CPU, ForeachKernels) {
    m.impl("_foreach_add.Scalar", foreach_add_scalar_ret_fast_cpu);
    m.impl("_foreach_add.List", foreach_add_list_cpu);
    m.impl("_foreach_add.ScalarList", foreach_add_scalar_list_cpu);
    m.impl("_foreach_add.Tensor", foreach_add_tensor_cpu);
    m.impl("_foreach_add_.Scalar", foreach_add_scalar_fast_cpu);
    m.impl("_foreach_add_.List", foreach_add_list_fast_cpu);
    m.impl("_foreach_add_.ScalarList", foreach_add_scalar_list_fast_cpu);
    m.impl("_foreach_add_.Tensor", foreach_add_tensor_inplace_cpu);

#define REGISTER_FOREACH_BINARY(NAME) \
    m.impl("_foreach_" #NAME ".Scalar", foreach_##NAME##_scalar_ret_fast_cpu); \
    m.impl("_foreach_" #NAME ".List", foreach_##NAME##_list_cpu); \
    m.impl("_foreach_" #NAME ".ScalarList", foreach_##NAME##_scalar_list_cpu); \
    m.impl("_foreach_" #NAME ".Tensor", foreach_##NAME##_tensor_cpu); \
    m.impl("_foreach_" #NAME "_.Scalar", foreach_##NAME##_scalar_fast_cpu); \
    m.impl("_foreach_" #NAME "_.List", foreach_##NAME##_list_fast_cpu); \
    m.impl("_foreach_" #NAME "_.ScalarList", foreach_##NAME##_scalar_list_fast_cpu); \
    m.impl("_foreach_" #NAME "_.Tensor", foreach_##NAME##_tensor_inplace_cpu);
    REGISTER_FOREACH_BINARY(sub)
    REGISTER_FOREACH_BINARY(mul)
    REGISTER_FOREACH_BINARY(div)
#undef REGISTER_FOREACH_BINARY

    m.impl("_foreach_add.List_out", foreach_add_list_out_cpu);
    m.impl("_foreach_add.ScalarList_out", foreach_add_scalar_list_out_cpu);
    m.impl("_foreach_add.Scalar_out", foreach_add_scalar_out_fast_cpu);
    m.impl("_foreach_add.Tensor_out", foreach_add_tensor_out_cpu);
    m.impl("_foreach_sub.List_out", foreach_sub_list_out_cpu);
    m.impl("_foreach_sub.ScalarList_out", foreach_sub_scalar_list_out_cpu);
    m.impl("_foreach_sub.Scalar_out", foreach_sub_scalar_out_fast_cpu);
    m.impl("_foreach_mul.List_out", foreach_mul_list_out_cpu);
    m.impl("_foreach_mul.ScalarList_out", foreach_mul_scalar_list_out_cpu);
    m.impl("_foreach_mul.Scalar_out", foreach_mul_scalar_out_fast_cpu);
    m.impl("_foreach_mul.Tensor_out", foreach_mul_tensor_out_cpu);
    m.impl("_foreach_div.List_out", foreach_div_list_out_cpu);
    m.impl("_foreach_div.ScalarList_out", foreach_div_scalar_list_out_cpu);
    m.impl("_foreach_div.Scalar_out", foreach_div_scalar_out_fast_cpu);
    m.impl("_foreach_div.Tensor_out", foreach_div_tensor_out_cpu);

#define REGISTER_FOREACH_UNARY(NAME) \
    m.impl("_foreach_" #NAME, foreach_##NAME##_cpu); \
    m.impl("_foreach_" #NAME "_", foreach_##NAME##_inplace_cpu); \
    m.impl("_foreach_" #NAME ".out", foreach_##NAME##_out_cpu);
    m.impl("_foreach_sqrt", foreach_sqrt_ret_fast_cpu);
    m.impl("_foreach_sqrt_", foreach_sqrt_fast_cpu);
    m.impl("_foreach_sqrt.out", foreach_sqrt_out_fast_cpu);
    REGISTER_FOREACH_UNARY(rsqrt)
    REGISTER_FOREACH_UNARY(neg)
    REGISTER_FOREACH_UNARY(abs)
    REGISTER_FOREACH_UNARY(reciprocal)
    REGISTER_FOREACH_UNARY(sign)
    REGISTER_FOREACH_UNARY(acos)
    REGISTER_FOREACH_UNARY(asin)
    REGISTER_FOREACH_UNARY(atan)
    REGISTER_FOREACH_UNARY(ceil)
    REGISTER_FOREACH_UNARY(cos)
    REGISTER_FOREACH_UNARY(cosh)
    REGISTER_FOREACH_UNARY(erf)
    REGISTER_FOREACH_UNARY(erfc)
    REGISTER_FOREACH_UNARY(exp)
    REGISTER_FOREACH_UNARY(expm1)
    REGISTER_FOREACH_UNARY(floor)
    REGISTER_FOREACH_UNARY(frac)
    REGISTER_FOREACH_UNARY(lgamma)
    REGISTER_FOREACH_UNARY(log)
    REGISTER_FOREACH_UNARY(log10)
    REGISTER_FOREACH_UNARY(log1p)
    REGISTER_FOREACH_UNARY(log2)
    REGISTER_FOREACH_UNARY(round)
    REGISTER_FOREACH_UNARY(sigmoid)
    REGISTER_FOREACH_UNARY(sin)
    REGISTER_FOREACH_UNARY(sinh)
    REGISTER_FOREACH_UNARY(tan)
    REGISTER_FOREACH_UNARY(tanh)
    REGISTER_FOREACH_UNARY(trunc)
#undef REGISTER_FOREACH_UNARY

    m.impl("_foreach_addcmul.Scalar", foreach_addcmul_scalar_cpu);
    m.impl("_foreach_addcmul_.Scalar", foreach_addcmul_scalar_fast_cpu);
    m.impl("_foreach_addcmul.ScalarList", foreach_addcmul_scalar_list_cpu);
    m.impl("_foreach_addcmul_.ScalarList", foreach_addcmul_scalar_list_inplace_cpu);
    m.impl("_foreach_addcmul.Tensor", foreach_addcmul_tensor_cpu);
    m.impl("_foreach_addcmul_.Tensor", foreach_addcmul_tensor_inplace_cpu);
    m.impl("_foreach_addcmul.Scalar_out", foreach_addcmul_scalar_out_cpu);
    m.impl("_foreach_addcmul.ScalarList_out", foreach_addcmul_scalar_list_out_cpu);
    m.impl("_foreach_addcmul.Tensor_out", foreach_addcmul_tensor_out_cpu);
    m.impl("_foreach_addcdiv.Scalar", foreach_addcdiv_scalar_cpu);
    m.impl("_foreach_addcdiv_.Scalar", foreach_addcdiv_scalar_fast_cpu);
    m.impl("_foreach_addcdiv.ScalarList", foreach_addcdiv_scalar_list_cpu);
    m.impl("_foreach_addcdiv_.ScalarList", foreach_addcdiv_scalar_list_inplace_cpu);
    m.impl("_foreach_addcdiv.Tensor", foreach_addcdiv_tensor_cpu);
    m.impl("_foreach_addcdiv_.Tensor", foreach_addcdiv_tensor_inplace_cpu);
    m.impl("_foreach_addcdiv.Scalar_out", foreach_addcdiv_scalar_out_cpu);
    m.impl("_foreach_addcdiv.ScalarList_out", foreach_addcdiv_scalar_list_out_cpu);
    m.impl("_foreach_addcdiv.Tensor_out", foreach_addcdiv_tensor_out_cpu);
    m.impl("_foreach_lerp.Scalar", foreach_lerp_scalar_cpu);
    m.impl("_foreach_lerp.List", foreach_lerp_list_cpu);
    m.impl("_foreach_lerp_.Scalar", foreach_lerp_scalar_fast_cpu);
    m.impl("_foreach_lerp_.List", foreach_lerp_list_inplace_cpu);
    m.impl("_foreach_lerp.ScalarList", foreach_lerp_scalar_list_cpu);
    m.impl("_foreach_lerp_.ScalarList", foreach_lerp_scalar_list_inplace_cpu);
    m.impl("_foreach_lerp.Scalar_out", foreach_lerp_scalar_out_cpu);
    m.impl("_foreach_lerp.List_out", foreach_lerp_list_out_cpu);
    m.impl("_foreach_lerp.ScalarList_out", foreach_lerp_scalar_list_out_cpu);
    m.impl("_foreach_pow.Scalar", foreach_pow_scalar_cpu);
    m.impl("_foreach_pow.ScalarAndTensor", foreach_pow_scalar_tensor_cpu);
    m.impl("_foreach_pow.TensorAndTensor", foreach_pow_tensor_tensor_cpu);
    m.impl("_foreach_pow.List", foreach_pow_list_cpu);
    m.impl("_foreach_pow_.Scalar", foreach_pow_scalar_inplace_cpu);
    m.impl("_foreach_pow_.List", foreach_pow_list_inplace_cpu);
    m.impl("_foreach_pow.ScalarList", foreach_pow_scalar_list_cpu);
    m.impl("_foreach_pow_.ScalarList", foreach_pow_scalar_list_inplace_cpu);
    m.impl("_foreach_clamp_min.Scalar", foreach_clamp_min_scalar_cpu);
    m.impl("_foreach_clamp_max.Scalar", foreach_clamp_max_scalar_cpu);
    m.impl("_foreach_clamp_min_.Scalar", foreach_clamp_min_scalar_fast_cpu);
    m.impl("_foreach_clamp_max_.Scalar", foreach_clamp_max_scalar_fast_cpu);
    m.impl("_foreach_clamp_min.List", foreach_clamp_min_list_cpu);
    m.impl("_foreach_clamp_min_.List", foreach_clamp_min_list_inplace_cpu);
    m.impl("_foreach_clamp_min.ScalarList", foreach_clamp_min_scalar_list_cpu);
    m.impl("_foreach_clamp_min_.ScalarList", foreach_clamp_min_scalar_list_inplace_cpu);
    m.impl("_foreach_clamp_max.List", foreach_clamp_max_list_cpu);
    m.impl("_foreach_clamp_max_.List", foreach_clamp_max_list_inplace_cpu);
    m.impl("_foreach_clamp_max.ScalarList", foreach_clamp_max_scalar_list_cpu);
    m.impl("_foreach_clamp_max_.ScalarList", foreach_clamp_max_scalar_list_inplace_cpu);
    m.impl("_foreach_maximum.Scalar", foreach_maximum_scalar_cpu);
    m.impl("_foreach_minimum.Scalar", foreach_minimum_scalar_cpu);
    m.impl("_foreach_maximum_.Scalar", foreach_maximum_scalar_inplace_cpu);
    m.impl("_foreach_minimum_.Scalar", foreach_minimum_scalar_inplace_cpu);
    m.impl("_foreach_maximum.List", foreach_maximum_list_cpu);
    m.impl("_foreach_maximum_.List", foreach_maximum_list_fast_cpu);
    m.impl("_foreach_maximum.ScalarList", foreach_maximum_scalar_list_cpu);
    m.impl("_foreach_maximum_.ScalarList", foreach_maximum_scalar_list_inplace_cpu);
    m.impl("_foreach_minimum.List", foreach_minimum_list_cpu);
    m.impl("_foreach_minimum_.List", foreach_minimum_list_inplace_cpu);
    m.impl("_foreach_minimum.ScalarList", foreach_minimum_scalar_list_cpu);
    m.impl("_foreach_minimum_.ScalarList", foreach_minimum_scalar_list_inplace_cpu);
    m.impl("_foreach_clamp_min.Scalar_out", foreach_clamp_min_scalar_out_cpu);
    m.impl("_foreach_clamp_min.List_out", foreach_clamp_min_list_out_cpu);
    m.impl("_foreach_clamp_min.ScalarList_out", foreach_clamp_min_scalar_list_out_cpu);
    m.impl("_foreach_clamp_max.Scalar_out", foreach_clamp_max_scalar_out_cpu);
    m.impl("_foreach_clamp_max.List_out", foreach_clamp_max_list_out_cpu);
    m.impl("_foreach_clamp_max.ScalarList_out", foreach_clamp_max_scalar_list_out_cpu);
    m.impl("_foreach_maximum.Scalar_out", foreach_maximum_scalar_out_cpu);
    m.impl("_foreach_maximum.List_out", foreach_maximum_list_out_cpu);
    m.impl("_foreach_maximum.ScalarList_out", foreach_maximum_scalar_list_out_cpu);
    m.impl("_foreach_minimum.Scalar_out", foreach_minimum_scalar_out_cpu);
    m.impl("_foreach_minimum.List_out", foreach_minimum_list_out_cpu);
    m.impl("_foreach_minimum.ScalarList_out", foreach_minimum_scalar_list_out_cpu);
    m.impl("_foreach_copy_", foreach_copy_inplace_cpu);
    m.impl("_foreach_zero", foreach_zero_cpu);
    m.impl("_foreach_zero_", foreach_zero_inplace_cpu);
    m.impl("_foreach_max", foreach_max_cpu);
    m.impl("_foreach_norm.Scalar", foreach_norm_cpu);
    m.impl("_foreach_powsum.Scalar", foreach_powsum_cpu);
    m.impl("_foreach_clone", foreach_clone_cpu);
    m.impl("_foreach_copy", foreach_copy_cpu);
    m.impl("_foreach_mm", foreach_mm_cpu);
    m.impl("_foreach_clone.out", foreach_clone_out_cpu);
    m.impl("_foreach_copy.out", foreach_copy_out_cpu);
    m.impl("_foreach_max.out", foreach_max_out_cpu);
    m.impl("_foreach_norm.Scalar_out", foreach_norm_out_cpu);
    m.impl("_foreach_pow.Scalar_out", foreach_pow_scalar_out_fast_cpu);
    m.impl("_foreach_pow.List_out", foreach_pow_list_out_cpu);
    m.impl("_foreach_pow.ScalarList_out", foreach_pow_scalar_list_out_cpu);
    m.impl("_foreach_powsum.Scalar_out", foreach_powsum_out_cpu);
    m.impl("_foreach_zero.out", foreach_zero_out_cpu);
}

} // namespace cpu
} // namespace tensorplay
