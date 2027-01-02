#include "Tensor.h"
#include "MaybeOwned.h"
#include "Complex.h"
#include "SparseKernels.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "OpMathType.h"
#include "TypePromotion.h"
#include "TypeProperties.h"
#include "TensorIterator.h"
#include "TensorIteratorOps.h"
#include "Utils.h"
#include "Exception.h"
#include "Parallel.h"
#include "OneDNNContext.h"
#include "Allocator.h"
#include "GradMode.h"
#include "OutWrite.h"
#include "cpu/VecComplex.h"
#include "cpu/VecReducedMath.h"
#include "cpu/VecBinaryMath.h"
#include "cpu/StreamDestination.h"
#include "cpu/ScalarArithVecKernels.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#ifdef USE_ONEDNN
#include "dnnl.hpp"
#endif

#ifdef USE_MKL
#include <mkl.h>
#elif defined(USE_BLAS)
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tensorplay {
namespace cpu {
using namespace tensorplay::parallel;

// Forward declarations for the scalar fallback used by the fused kernel.
Tensor add_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha);
Tensor mul_scalar_kernel(const Tensor& self, const Scalar& other);
Tensor& relu_inplace_kernel(Tensor& self);

// A wrapped scalar meets a reduced storage in the compute domain, and which of
// its bits survive the trip depends on the op.  add/sub round both alpha and
// the scalar to the storage width and keep their product in float32, while
// mul/div carry the float32 scalar straight into the loop.  Either way the
// result rounds once, on store.
namespace {

template <typename ctype>
inline constexpr bool is_reduced_storage_v =
    std::is_same_v<ctype, Half> || std::is_same_v<ctype, BFloat16>;

// The value a float takes after a round trip through the storage width.
template <typename ctype>
inline float storage_value(float value) {
    return static_cast<float>(static_cast<ctype>(value));
}

template <typename ctype>
inline float scalar_fold(const Scalar& alpha, const Scalar& other) {
    return storage_value<ctype>(alpha.to<float>()) *
           storage_value<ctype>(other.to<float>());
}

}  // namespace

// --- AVX-512 runtime-dispatched contiguous binary kernels -------------------
// Zen4-class CPUs run zmm natively; the build carries no global -mavx512f so
// these carry their own target attribute and are gated by cpuid at runtime.
// native fused multiply-add path, while mul/div are single IEEE ops.

// Zero-dispatcher contiguous CPU allocation for small/hot arithmetic fast paths.
static inline Tensor alloc_contiguous_cpu_arith(const Tensor& like, DType dt) {
    const IntArrayRef sz = like.sizes();
    const size_t nbytes = static_cast<size_t>(like.numel()) * elementSize(dt);
    Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
    auto out_impl = make_intrusive<TensorImpl>(
        std::move(storage),
        std::vector<int64_t>(sz.begin(), sz.end()),
        dt);
    return Tensor(std::move(out_impl));
}

// Operation codes shared by the runtime-dispatched x86 kernels below and the
// generic binary callers later in this file; the enum itself is portable.
enum : int { BIN_ADD = 0, BIN_MUL = 1, BIN_DIV = 2 };

#if defined(__x86_64__)
namespace {

inline bool cpu_has_avx512() {
    static const bool ok = __builtin_cpu_supports("avx512f") != 0 &&
                           __builtin_cpu_supports("avx512vl") != 0 &&
                           __builtin_cpu_supports("avx512dq") != 0;
    return ok;
}

// Client cores without the 512-bit datapath still carry AVX2+FMA; the
// broadcast kernels below run 256-bit loops there.
inline bool cpu_has_avx2f() {
    static const bool ok = __builtin_cpu_supports("avx2") != 0 &&
                           __builtin_cpu_supports("fma") != 0;
    return ok;
}

// Half storages need the convert pair as well; without it the narrow binary
// loops cannot widen a vector at a time.
inline bool cpu_has_f16c() {
    static const bool ok = cpu_has_avx2f() &&
                           __builtin_cpu_supports("f16c") != 0;
    return ok;
}

__attribute__((target("avx512f,fma")))
void binary_f32_avx512(int code, const float* a, const float* b, float* y,
                       int64_t n, float alpha) {
    const __m512 va = _mm512_set1_ps(alpha);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 x = _mm512_loadu_ps(a + i);
        __m512 w = _mm512_loadu_ps(b + i);
        __m512 r;
        switch (code) {
            case BIN_ADD:
                r = alpha == 1.0f   ? _mm512_add_ps(x, w)
                  : alpha == -1.0f  ? _mm512_sub_ps(x, w)
                                    : _mm512_fmadd_ps(va, w, x);
                break;
            case BIN_MUL: r = _mm512_mul_ps(x, w); break;
            default:      r = _mm512_div_ps(x, w); break;
        }
        _mm512_storeu_ps(y + i, r);
    }
    for (; i < n; ++i) {
        switch (code) {
            case BIN_ADD: y[i] = a[i] + alpha * b[i]; break;
            case BIN_MUL: y[i] = a[i] * b[i]; break;
            default:      y[i] = a[i] / b[i]; break;
        }
    }
}

__attribute__((target("avx512f")))
void binary_f64_avx512(int code, const double* a, const double* b, double* y,
                       int64_t n, double alpha) {
    const __m512d va = _mm512_set1_pd(alpha);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512d x = _mm512_loadu_pd(a + i);
        __m512d w = _mm512_loadu_pd(b + i);
        __m512d r;
        switch (code) {
            case BIN_ADD: r = _mm512_add_pd(x, _mm512_mul_pd(va, w)); break;
            case BIN_MUL: r = _mm512_mul_pd(x, w); break;
            default:      r = _mm512_div_pd(x, w); break;
        }
        _mm512_storeu_pd(y + i, r);
    }
    for (; i < n; ++i) {
        switch (code) {
            case BIN_ADD: y[i] = a[i] + alpha * b[i]; break;
            case BIN_MUL: y[i] = a[i] * b[i]; break;
            default:      y[i] = a[i] / b[i]; break;
        }
    }
}

__attribute__((target("avx512f")))
void add_f32_avx512(const float* a, const float* b, float* y, int64_t n) {
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        _mm512_storeu_ps(y + i, _mm512_add_ps(_mm512_loadu_ps(a + i),
                                              _mm512_loadu_ps(b + i)));
        _mm512_storeu_ps(y + i + 16, _mm512_add_ps(_mm512_loadu_ps(a + i + 16),
                                                    _mm512_loadu_ps(b + i + 16)));
        _mm512_storeu_ps(y + i + 32, _mm512_add_ps(_mm512_loadu_ps(a + i + 32),
                                                    _mm512_loadu_ps(b + i + 32)));
        _mm512_storeu_ps(y + i + 48, _mm512_add_ps(_mm512_loadu_ps(a + i + 48),
                                                    _mm512_loadu_ps(b + i + 48)));
    }
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(y + i, _mm512_add_ps(_mm512_loadu_ps(a + i),
                                              _mm512_loadu_ps(b + i)));
    }
    for (; i < n; ++i) y[i] = a[i] + b[i];
}

__attribute__((target("avx512f")))
void sub_f32_avx512(const float* a, const float* b, float* y, int64_t n) {
    // Dedicated row for alpha == -1 (x - y): keeps the subtraction on the
    // same unrolled schedule as addition instead of a fused mul-add chain,
    // so subtracting large contiguous tensors stays pure bandwidth.
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        _mm512_storeu_ps(y + i, _mm512_sub_ps(_mm512_loadu_ps(a + i),
                                              _mm512_loadu_ps(b + i)));
        _mm512_storeu_ps(y + i + 16, _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                                                    _mm512_loadu_ps(b + i + 16)));
        _mm512_storeu_ps(y + i + 32, _mm512_sub_ps(_mm512_loadu_ps(a + i + 32),
                                                    _mm512_loadu_ps(b + i + 32)));
        _mm512_storeu_ps(y + i + 48, _mm512_sub_ps(_mm512_loadu_ps(a + i + 48),
                                                    _mm512_loadu_ps(b + i + 48)));
    }
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(y + i, _mm512_sub_ps(_mm512_loadu_ps(a + i),
                                              _mm512_loadu_ps(b + i)));
    }
    for (; i < n; ++i) y[i] = a[i] - b[i];
}

__attribute__((target("avx512f")))
void add_f64_avx512(const double* a, const double* b, double* y, int64_t n) {
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        _mm512_storeu_pd(y + i, _mm512_add_pd(_mm512_loadu_pd(a + i),
                                              _mm512_loadu_pd(b + i)));
        _mm512_storeu_pd(y + i + 8, _mm512_add_pd(_mm512_loadu_pd(a + i + 8),
                                                  _mm512_loadu_pd(b + i + 8)));
        _mm512_storeu_pd(y + i + 16, _mm512_add_pd(_mm512_loadu_pd(a + i + 16),
                                                   _mm512_loadu_pd(b + i + 16)));
        _mm512_storeu_pd(y + i + 24, _mm512_add_pd(_mm512_loadu_pd(a + i + 24),
                                                   _mm512_loadu_pd(b + i + 24)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm512_storeu_pd(y + i, _mm512_add_pd(_mm512_loadu_pd(a + i),
                                              _mm512_loadu_pd(b + i)));
    }
    for (; i < n; ++i) y[i] = a[i] + b[i];
}

__attribute__((target("avx512f")))
void scalar_f32_avx512(int code, const float* a, float* y, int64_t n,
                       float scalar) {
    const __m512 vscalar = _mm512_set1_ps(scalar);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 x = _mm512_loadu_ps(a + i);
        __m512 r;
        switch (code) {
            case BIN_ADD: r = _mm512_add_ps(x, vscalar); break;
            case BIN_MUL: r = _mm512_mul_ps(x, vscalar); break;
            default:      r = _mm512_div_ps(x, vscalar); break;
        }
        _mm512_storeu_ps(y + i, r);
    }
    for (; i < n; ++i) {
        y[i] = code == BIN_ADD ? a[i] + scalar
             : code == BIN_MUL ? a[i] * scalar : a[i] / scalar;
    }
}

__attribute__((target("avx512f")))
void scalar_f64_avx512(int code, const double* a, double* y, int64_t n,
                       double scalar) {
    const __m512d vscalar = _mm512_set1_pd(scalar);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m512d x = _mm512_loadu_pd(a + i);
        __m512d r;
        switch (code) {
            case BIN_ADD: r = _mm512_add_pd(x, vscalar); break;
            case BIN_MUL: r = _mm512_mul_pd(x, vscalar); break;
            default:      r = _mm512_div_pd(x, vscalar); break;
        }
        _mm512_storeu_pd(y + i, r);
    }
    for (; i < n; ++i) {
        y[i] = code == BIN_ADD ? a[i] + scalar
             : code == BIN_MUL ? a[i] * scalar : a[i] / scalar;
    }
}

// 256-bit twins of the scalar kernels above for client cores whose 512-bit
// datapath is emulated: same op folding, half the lanes.
__attribute__((target("avx2")))
void scalar_f32_avx256(int code, const float* a, float* y, int64_t n,
                       float scalar) {
    const __m256 vscalar = _mm256_set1_ps(scalar);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(a + i);
        switch (code) {
            case BIN_ADD: _mm256_storeu_ps(y + i, _mm256_add_ps(x, vscalar)); break;
            case BIN_MUL: _mm256_storeu_ps(y + i, _mm256_mul_ps(x, vscalar)); break;
            default:      _mm256_storeu_ps(y + i, _mm256_div_ps(x, vscalar)); break;
        }
    }
    for (; i < n; ++i) {
        y[i] = code == BIN_ADD ? a[i] + scalar
             : code == BIN_MUL ? a[i] * scalar : a[i] / scalar;
    }
}

__attribute__((target("avx2")))
void scalar_f64_avx256(int code, const double* a, double* y, int64_t n,
                       double scalar) {
    const __m256d vscalar = _mm256_set1_pd(scalar);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d x = _mm256_loadu_pd(a + i);
        switch (code) {
            case BIN_ADD: _mm256_storeu_pd(y + i, _mm256_add_pd(x, vscalar)); break;
            case BIN_MUL: _mm256_storeu_pd(y + i, _mm256_mul_pd(x, vscalar)); break;
            default:      _mm256_storeu_pd(y + i, _mm256_div_pd(x, vscalar)); break;
        }
    }
    for (; i < n; ++i) {
        y[i] = code == BIN_ADD ? a[i] + scalar
             : code == BIN_MUL ? a[i] * scalar : a[i] / scalar;
    }
}

// Broadcast variants of the dense kernels above: one operand is constant
// along the inner run (its TensorIterator stride is zero), so it loads once
// and the dense side streams at full width.

__attribute__((target("avx512f,fma")))
void binary_f32_avx512_scalar_b(int code, const float* a, float b, float* y,
                                int64_t n, float alpha) {
    const __m512 vb = _mm512_set1_ps(b);
    const __m512 valpha = _mm512_set1_ps(alpha);
    int64_t i = 0;
    // The op selection stays outside the streaming loop: a branch per vector
    // costs issue slots at the rates these loops run.
    if (code == BIN_MUL) {
        for (; i + 32 <= n; i += 32) {
            _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_loadu_ps(a + i), vb));
            _mm512_storeu_ps(y + i + 16,
                             _mm512_mul_ps(_mm512_loadu_ps(a + i + 16), vb));
        }
        for (; i + 16 <= n; i += 16)
            _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_loadu_ps(a + i), vb));
    } else if (code == BIN_DIV) {
        for (; i + 32 <= n; i += 32) {
            _mm512_storeu_ps(y + i, _mm512_div_ps(_mm512_loadu_ps(a + i), vb));
            _mm512_storeu_ps(y + i + 16,
                             _mm512_div_ps(_mm512_loadu_ps(a + i + 16), vb));
        }
        for (; i + 16 <= n; i += 16)
            _mm512_storeu_ps(y + i, _mm512_div_ps(_mm512_loadu_ps(a + i), vb));
    } else if (alpha == 1.0f) {
        for (; i + 32 <= n; i += 32) {
            _mm512_storeu_ps(y + i, _mm512_add_ps(_mm512_loadu_ps(a + i), vb));
            _mm512_storeu_ps(y + i + 16,
                             _mm512_add_ps(_mm512_loadu_ps(a + i + 16), vb));
        }
        for (; i + 16 <= n; i += 16)
            _mm512_storeu_ps(y + i, _mm512_add_ps(_mm512_loadu_ps(a + i), vb));
    } else if (alpha == -1.0f) {
        for (; i + 32 <= n; i += 32) {
            _mm512_storeu_ps(y + i, _mm512_sub_ps(_mm512_loadu_ps(a + i), vb));
            _mm512_storeu_ps(y + i + 16,
                             _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), vb));
        }
        for (; i + 16 <= n; i += 16)
            _mm512_storeu_ps(y + i, _mm512_sub_ps(_mm512_loadu_ps(a + i), vb));
    } else {
        for (; i + 32 <= n; i += 32) {
            _mm512_storeu_ps(
                y + i, _mm512_fmadd_ps(valpha, vb, _mm512_loadu_ps(a + i)));
            _mm512_storeu_ps(y + i + 16,
                             _mm512_fmadd_ps(valpha, vb,
                                             _mm512_loadu_ps(a + i + 16)));
        }
        for (; i + 16 <= n; i += 16)
            _mm512_storeu_ps(
                y + i, _mm512_fmadd_ps(valpha, vb, _mm512_loadu_ps(a + i)));
    }
    for (; i < n; ++i) {
        switch (code) {
            case BIN_ADD: y[i] = a[i] + alpha * b; break;
            case BIN_MUL: y[i] = a[i] * b; break;
            default:      y[i] = a[i] / b; break;
        }
    }
}

__attribute__((target("avx512f,fma")))
void binary_f32_avx512_scalar_a(int code, float a, const float* b, float* y,
                                int64_t n, float alpha) {
    const __m512 va = _mm512_set1_ps(a);
    const __m512 valpha = _mm512_set1_ps(alpha);
    int64_t i = 0;
    if (code == BIN_MUL) {
        for (; i + 32 <= n; i += 32) {
            _mm512_storeu_ps(y + i, _mm512_mul_ps(va, _mm512_loadu_ps(b + i)));
            _mm512_storeu_ps(y + i + 16,
                             _mm512_mul_ps(va, _mm512_loadu_ps(b + i + 16)));
        }
        for (; i + 16 <= n; i += 16)
            _mm512_storeu_ps(y + i, _mm512_mul_ps(va, _mm512_loadu_ps(b + i)));
    } else if (code == BIN_DIV) {
        for (; i + 32 <= n; i += 32) {
            _mm512_storeu_ps(y + i, _mm512_div_ps(va, _mm512_loadu_ps(b + i)));
            _mm512_storeu_ps(y + i + 16,
                             _mm512_div_ps(va, _mm512_loadu_ps(b + i + 16)));
        }
        for (; i + 16 <= n; i += 16)
            _mm512_storeu_ps(y + i, _mm512_div_ps(va, _mm512_loadu_ps(b + i)));
    } else if (alpha == 1.0f) {
        for (; i + 32 <= n; i += 32) {
            _mm512_storeu_ps(y + i, _mm512_add_ps(va, _mm512_loadu_ps(b + i)));
            _mm512_storeu_ps(y + i + 16,
                             _mm512_add_ps(va, _mm512_loadu_ps(b + i + 16)));
        }
        for (; i + 16 <= n; i += 16)
            _mm512_storeu_ps(y + i, _mm512_add_ps(va, _mm512_loadu_ps(b + i)));
    } else if (alpha == -1.0f) {
        for (; i + 32 <= n; i += 32) {
            _mm512_storeu_ps(y + i, _mm512_sub_ps(va, _mm512_loadu_ps(b + i)));
            _mm512_storeu_ps(y + i + 16,
                             _mm512_sub_ps(va, _mm512_loadu_ps(b + i + 16)));
        }
        for (; i + 16 <= n; i += 16)
            _mm512_storeu_ps(y + i, _mm512_sub_ps(va, _mm512_loadu_ps(b + i)));
    } else {
        for (; i + 32 <= n; i += 32) {
            _mm512_storeu_ps(
                y + i, _mm512_fmadd_ps(valpha, _mm512_loadu_ps(b + i), va));
            _mm512_storeu_ps(y + i + 16,
                             _mm512_fmadd_ps(valpha,
                                             _mm512_loadu_ps(b + i + 16), va));
        }
        for (; i + 16 <= n; i += 16)
            _mm512_storeu_ps(
                y + i, _mm512_fmadd_ps(valpha, _mm512_loadu_ps(b + i), va));
    }
    for (; i < n; ++i) {
        switch (code) {
            case BIN_ADD: y[i] = a + alpha * b[i]; break;
            case BIN_MUL: y[i] = a * b[i]; break;
            default:      y[i] = a / b[i]; break;
        }
    }
}

__attribute__((target("avx512f,fma")))
void binary_f64_avx512_scalar_b(int code, const double* a, double b, double* y,
                                int64_t n, double alpha) {
    const __m512d vb = _mm512_set1_pd(b);
    const __m512d valpha = _mm512_set1_pd(alpha);
    int64_t i = 0;
    if (code == BIN_MUL) {
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_pd(y + i, _mm512_mul_pd(_mm512_loadu_pd(a + i), vb));
            _mm512_storeu_pd(y + i + 8,
                             _mm512_mul_pd(_mm512_loadu_pd(a + i + 8), vb));
        }
        for (; i + 8 <= n; i += 8)
            _mm512_storeu_pd(y + i, _mm512_mul_pd(_mm512_loadu_pd(a + i), vb));
    } else if (code == BIN_DIV) {
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_pd(y + i, _mm512_div_pd(_mm512_loadu_pd(a + i), vb));
            _mm512_storeu_pd(y + i + 8,
                             _mm512_div_pd(_mm512_loadu_pd(a + i + 8), vb));
        }
        for (; i + 8 <= n; i += 8)
            _mm512_storeu_pd(y + i, _mm512_div_pd(_mm512_loadu_pd(a + i), vb));
    } else if (alpha == 1.0) {
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_pd(y + i, _mm512_add_pd(_mm512_loadu_pd(a + i), vb));
            _mm512_storeu_pd(y + i + 8,
                             _mm512_add_pd(_mm512_loadu_pd(a + i + 8), vb));
        }
        for (; i + 8 <= n; i += 8)
            _mm512_storeu_pd(y + i, _mm512_add_pd(_mm512_loadu_pd(a + i), vb));
    } else if (alpha == -1.0) {
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_pd(y + i, _mm512_sub_pd(_mm512_loadu_pd(a + i), vb));
            _mm512_storeu_pd(y + i + 8,
                             _mm512_sub_pd(_mm512_loadu_pd(a + i + 8), vb));
        }
        for (; i + 8 <= n; i += 8)
            _mm512_storeu_pd(y + i, _mm512_sub_pd(_mm512_loadu_pd(a + i), vb));
    } else {
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_pd(
                y + i, _mm512_fmadd_pd(valpha, vb, _mm512_loadu_pd(a + i)));
            _mm512_storeu_pd(y + i + 8,
                             _mm512_fmadd_pd(valpha, vb,
                                             _mm512_loadu_pd(a + i + 8)));
        }
        for (; i + 8 <= n; i += 8)
            _mm512_storeu_pd(
                y + i, _mm512_fmadd_pd(valpha, vb, _mm512_loadu_pd(a + i)));
    }
    for (; i < n; ++i) {
        switch (code) {
            case BIN_ADD: y[i] = a[i] + alpha * b; break;
            case BIN_MUL: y[i] = a[i] * b; break;
            default:      y[i] = a[i] / b; break;
        }
    }
}

__attribute__((target("avx512f,fma")))
void binary_f64_avx512_scalar_a(int code, double a, const double* b, double* y,
                                int64_t n, double alpha) {
    const __m512d va = _mm512_set1_pd(a);
    const __m512d valpha = _mm512_set1_pd(alpha);
    int64_t i = 0;
    if (code == BIN_MUL) {
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_pd(y + i, _mm512_mul_pd(va, _mm512_loadu_pd(b + i)));
            _mm512_storeu_pd(y + i + 8,
                             _mm512_mul_pd(va, _mm512_loadu_pd(b + i + 8)));
        }
        for (; i + 8 <= n; i += 8)
            _mm512_storeu_pd(y + i, _mm512_mul_pd(va, _mm512_loadu_pd(b + i)));
    } else if (code == BIN_DIV) {
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_pd(y + i, _mm512_div_pd(va, _mm512_loadu_pd(b + i)));
            _mm512_storeu_pd(y + i + 8,
                             _mm512_div_pd(va, _mm512_loadu_pd(b + i + 8)));
        }
        for (; i + 8 <= n; i += 8)
            _mm512_storeu_pd(y + i, _mm512_div_pd(va, _mm512_loadu_pd(b + i)));
    } else if (alpha == 1.0) {
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_pd(y + i, _mm512_add_pd(va, _mm512_loadu_pd(b + i)));
            _mm512_storeu_pd(y + i + 8,
                             _mm512_add_pd(va, _mm512_loadu_pd(b + i + 8)));
        }
        for (; i + 8 <= n; i += 8)
            _mm512_storeu_pd(y + i, _mm512_add_pd(va, _mm512_loadu_pd(b + i)));
    } else if (alpha == -1.0) {
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_pd(y + i, _mm512_sub_pd(va, _mm512_loadu_pd(b + i)));
            _mm512_storeu_pd(y + i + 8,
                             _mm512_sub_pd(va, _mm512_loadu_pd(b + i + 8)));
        }
        for (; i + 8 <= n; i += 8)
            _mm512_storeu_pd(y + i, _mm512_sub_pd(va, _mm512_loadu_pd(b + i)));
    } else {
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_pd(
                y + i, _mm512_fmadd_pd(valpha, _mm512_loadu_pd(b + i), va));
            _mm512_storeu_pd(y + i + 8,
                             _mm512_fmadd_pd(valpha,
                                             _mm512_loadu_pd(b + i + 8), va));
        }
        for (; i + 8 <= n; i += 8)
            _mm512_storeu_pd(
                y + i, _mm512_fmadd_pd(valpha, _mm512_loadu_pd(b + i), va));
    }
    for (; i < n; ++i) {
        switch (code) {
            case BIN_ADD: y[i] = a + alpha * b[i]; break;
            case BIN_MUL: y[i] = a * b[i]; break;
            default:      y[i] = a / b[i]; break;
        }
    }
}

// --- 256-bit twins for hosts without the 512-bit datapath ------------------
// Same shapes as the zmm kernels above; every branch is hoisted out of the
// streaming loop and runs two-way unrolled.

__attribute__((target("avx2,fma")))
void binary_f32_avx256(int code, const float* a, const float* b, float* y,
                       int64_t n, float alpha) {
    const __m256 va = _mm256_set1_ps(alpha);
    int64_t i = 0;
    if (code == BIN_MUL) {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(a + i),
                                                  _mm256_loadu_ps(b + i)));
            _mm256_storeu_ps(y + i + 8, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8),
                                                      _mm256_loadu_ps(b + i + 8)));
            _mm256_storeu_ps(y + i + 16, _mm256_mul_ps(_mm256_loadu_ps(a + i + 16),
                                                       _mm256_loadu_ps(b + i + 16)));
            _mm256_storeu_ps(y + i + 24, _mm256_mul_ps(_mm256_loadu_ps(a + i + 24),
                                                       _mm256_loadu_ps(b + i + 24)));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(a + i),
                                                  _mm256_loadu_ps(b + i)));
    } else if (code == BIN_DIV) {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(y + i, _mm256_div_ps(_mm256_loadu_ps(a + i),
                                                  _mm256_loadu_ps(b + i)));
            _mm256_storeu_ps(y + i + 8, _mm256_div_ps(_mm256_loadu_ps(a + i + 8),
                                                      _mm256_loadu_ps(b + i + 8)));
            _mm256_storeu_ps(y + i + 16, _mm256_div_ps(_mm256_loadu_ps(a + i + 16),
                                                       _mm256_loadu_ps(b + i + 16)));
            _mm256_storeu_ps(y + i + 24, _mm256_div_ps(_mm256_loadu_ps(a + i + 24),
                                                       _mm256_loadu_ps(b + i + 24)));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(y + i, _mm256_div_ps(_mm256_loadu_ps(a + i),
                                                  _mm256_loadu_ps(b + i)));
    } else if (alpha == 1.0f) {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(a + i),
                                                  _mm256_loadu_ps(b + i)));
            _mm256_storeu_ps(y + i + 8, _mm256_add_ps(_mm256_loadu_ps(a + i + 8),
                                                      _mm256_loadu_ps(b + i + 8)));
            _mm256_storeu_ps(y + i + 16, _mm256_add_ps(_mm256_loadu_ps(a + i + 16),
                                                       _mm256_loadu_ps(b + i + 16)));
            _mm256_storeu_ps(y + i + 24, _mm256_add_ps(_mm256_loadu_ps(a + i + 24),
                                                       _mm256_loadu_ps(b + i + 24)));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(a + i),
                                                  _mm256_loadu_ps(b + i)));
    } else if (alpha == -1.0f) {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(y + i, _mm256_sub_ps(_mm256_loadu_ps(a + i),
                                                  _mm256_loadu_ps(b + i)));
            _mm256_storeu_ps(y + i + 8, _mm256_sub_ps(_mm256_loadu_ps(a + i + 8),
                                                      _mm256_loadu_ps(b + i + 8)));
            _mm256_storeu_ps(y + i + 16, _mm256_sub_ps(_mm256_loadu_ps(a + i + 16),
                                                       _mm256_loadu_ps(b + i + 16)));
            _mm256_storeu_ps(y + i + 24, _mm256_sub_ps(_mm256_loadu_ps(a + i + 24),
                                                       _mm256_loadu_ps(b + i + 24)));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(y + i, _mm256_sub_ps(_mm256_loadu_ps(a + i),
                                                  _mm256_loadu_ps(b + i)));
    } else {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(a + i),
                                                  _mm256_mul_ps(va, _mm256_loadu_ps(b + i))));
            _mm256_storeu_ps(y + i + 8, _mm256_add_ps(_mm256_loadu_ps(a + i + 8),
                                                      _mm256_mul_ps(va, _mm256_loadu_ps(b + i + 8))));
            _mm256_storeu_ps(y + i + 16, _mm256_add_ps(_mm256_loadu_ps(a + i + 16),
                                                       _mm256_mul_ps(va, _mm256_loadu_ps(b + i + 16))));
            _mm256_storeu_ps(y + i + 24, _mm256_add_ps(_mm256_loadu_ps(a + i + 24),
                                                       _mm256_mul_ps(va, _mm256_loadu_ps(b + i + 24))));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(a + i),
                                                  _mm256_mul_ps(va, _mm256_loadu_ps(b + i))));
    }
    for (; i < n; ++i) {
        switch (code) {
            case BIN_ADD: y[i] = a[i] + alpha * b[i]; break;
            case BIN_MUL: y[i] = a[i] * b[i]; break;
            default:      y[i] = a[i] / b[i]; break;
        }
    }
}

__attribute__((target("avx2,fma")))
void binary_f64_avx256(int code, const double* a, const double* b, double* y,
                       int64_t n, double alpha) {
    const __m256d va = _mm256_set1_pd(alpha);
    int64_t i = 0;
    if (code == BIN_MUL) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(y + i, _mm256_mul_pd(_mm256_loadu_pd(a + i),
                                                  _mm256_loadu_pd(b + i)));
            _mm256_storeu_pd(y + i + 4, _mm256_mul_pd(_mm256_loadu_pd(a + i + 4),
                                                      _mm256_loadu_pd(b + i + 4)));
            _mm256_storeu_pd(y + i + 8, _mm256_mul_pd(_mm256_loadu_pd(a + i + 8),
                                                      _mm256_loadu_pd(b + i + 8)));
            _mm256_storeu_pd(y + i + 12, _mm256_mul_pd(_mm256_loadu_pd(a + i + 12),
                                                       _mm256_loadu_pd(b + i + 12)));
        }
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(y + i, _mm256_mul_pd(_mm256_loadu_pd(a + i),
                                                  _mm256_loadu_pd(b + i)));
    } else if (code == BIN_DIV) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(y + i, _mm256_div_pd(_mm256_loadu_pd(a + i),
                                                  _mm256_loadu_pd(b + i)));
            _mm256_storeu_pd(y + i + 4, _mm256_div_pd(_mm256_loadu_pd(a + i + 4),
                                                      _mm256_loadu_pd(b + i + 4)));
            _mm256_storeu_pd(y + i + 8, _mm256_div_pd(_mm256_loadu_pd(a + i + 8),
                                                      _mm256_loadu_pd(b + i + 8)));
            _mm256_storeu_pd(y + i + 12, _mm256_div_pd(_mm256_loadu_pd(a + i + 12),
                                                       _mm256_loadu_pd(b + i + 12)));
        }
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(y + i, _mm256_div_pd(_mm256_loadu_pd(a + i),
                                                  _mm256_loadu_pd(b + i)));
    } else if (alpha == 1.0) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(y + i, _mm256_add_pd(_mm256_loadu_pd(a + i),
                                                  _mm256_loadu_pd(b + i)));
            _mm256_storeu_pd(y + i + 4, _mm256_add_pd(_mm256_loadu_pd(a + i + 4),
                                                      _mm256_loadu_pd(b + i + 4)));
            _mm256_storeu_pd(y + i + 8, _mm256_add_pd(_mm256_loadu_pd(a + i + 8),
                                                      _mm256_loadu_pd(b + i + 8)));
            _mm256_storeu_pd(y + i + 12, _mm256_add_pd(_mm256_loadu_pd(a + i + 12),
                                                       _mm256_loadu_pd(b + i + 12)));
        }
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(y + i, _mm256_add_pd(_mm256_loadu_pd(a + i),
                                                  _mm256_loadu_pd(b + i)));
    } else if (alpha == -1.0) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(y + i, _mm256_sub_pd(_mm256_loadu_pd(a + i),
                                                  _mm256_loadu_pd(b + i)));
            _mm256_storeu_pd(y + i + 4, _mm256_sub_pd(_mm256_loadu_pd(a + i + 4),
                                                      _mm256_loadu_pd(b + i + 4)));
            _mm256_storeu_pd(y + i + 8, _mm256_sub_pd(_mm256_loadu_pd(a + i + 8),
                                                      _mm256_loadu_pd(b + i + 8)));
            _mm256_storeu_pd(y + i + 12, _mm256_sub_pd(_mm256_loadu_pd(a + i + 12),
                                                       _mm256_loadu_pd(b + i + 12)));
        }
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(y + i, _mm256_sub_pd(_mm256_loadu_pd(a + i),
                                                  _mm256_loadu_pd(b + i)));
    } else {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(y + i, _mm256_add_pd(_mm256_loadu_pd(a + i),
                                                  _mm256_mul_pd(va, _mm256_loadu_pd(b + i))));
            _mm256_storeu_pd(y + i + 4, _mm256_add_pd(_mm256_loadu_pd(a + i + 4),
                                                      _mm256_mul_pd(va, _mm256_loadu_pd(b + i + 4))));
            _mm256_storeu_pd(y + i + 8, _mm256_add_pd(_mm256_loadu_pd(a + i + 8),
                                                      _mm256_mul_pd(va, _mm256_loadu_pd(b + i + 8))));
            _mm256_storeu_pd(y + i + 12, _mm256_add_pd(_mm256_loadu_pd(a + i + 12),
                                                       _mm256_mul_pd(va, _mm256_loadu_pd(b + i + 12))));
        }
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(y + i, _mm256_add_pd(_mm256_loadu_pd(a + i),
                                                  _mm256_mul_pd(va, _mm256_loadu_pd(b + i))));
    }
    for (; i < n; ++i) {
        switch (code) {
            case BIN_ADD: y[i] = a[i] + alpha * b[i]; break;
            case BIN_MUL: y[i] = a[i] * b[i]; break;
            default:      y[i] = a[i] / b[i]; break;
        }
    }
}

__attribute__((target("avx2,fma")))
void binary_f32_avx256_scalar_b(int code, const float* a, float b, float* y,
                                int64_t n, float alpha) {
    const __m256 vb = _mm256_set1_ps(b);
    const __m256 valpha = _mm256_set1_ps(alpha);
    int64_t i = 0;
    if (code == BIN_MUL) {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), vb));
            _mm256_storeu_ps(y + i + 8, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), vb));
            _mm256_storeu_ps(y + i + 16, _mm256_mul_ps(_mm256_loadu_ps(a + i + 16), vb));
            _mm256_storeu_ps(y + i + 24, _mm256_mul_ps(_mm256_loadu_ps(a + i + 24), vb));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), vb));
    } else if (code == BIN_DIV) {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(y + i, _mm256_div_ps(_mm256_loadu_ps(a + i), vb));
            _mm256_storeu_ps(y + i + 8, _mm256_div_ps(_mm256_loadu_ps(a + i + 8), vb));
            _mm256_storeu_ps(y + i + 16, _mm256_div_ps(_mm256_loadu_ps(a + i + 16), vb));
            _mm256_storeu_ps(y + i + 24, _mm256_div_ps(_mm256_loadu_ps(a + i + 24), vb));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(y + i, _mm256_div_ps(_mm256_loadu_ps(a + i), vb));
    } else if (alpha == 1.0f) {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(a + i), vb));
            _mm256_storeu_ps(y + i + 8, _mm256_add_ps(_mm256_loadu_ps(a + i + 8), vb));
            _mm256_storeu_ps(y + i + 16, _mm256_add_ps(_mm256_loadu_ps(a + i + 16), vb));
            _mm256_storeu_ps(y + i + 24, _mm256_add_ps(_mm256_loadu_ps(a + i + 24), vb));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(a + i), vb));
    } else if (alpha == -1.0f) {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(y + i, _mm256_sub_ps(_mm256_loadu_ps(a + i), vb));
            _mm256_storeu_ps(y + i + 8, _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), vb));
            _mm256_storeu_ps(y + i + 16, _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), vb));
            _mm256_storeu_ps(y + i + 24, _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), vb));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(y + i, _mm256_sub_ps(_mm256_loadu_ps(a + i), vb));
    } else {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(y + i, _mm256_fmadd_ps(valpha, vb, _mm256_loadu_ps(a + i)));
            _mm256_storeu_ps(y + i + 8, _mm256_fmadd_ps(valpha, vb, _mm256_loadu_ps(a + i + 8)));
            _mm256_storeu_ps(y + i + 16, _mm256_fmadd_ps(valpha, vb, _mm256_loadu_ps(a + i + 16)));
            _mm256_storeu_ps(y + i + 24, _mm256_fmadd_ps(valpha, vb, _mm256_loadu_ps(a + i + 24)));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(y + i, _mm256_fmadd_ps(valpha, vb, _mm256_loadu_ps(a + i)));
    }
    for (; i < n; ++i) {
        switch (code) {
            case BIN_ADD: y[i] = a[i] + alpha * b; break;
            case BIN_MUL: y[i] = a[i] * b; break;
            default:      y[i] = a[i] / b; break;
        }
    }
}

__attribute__((target("avx2,fma")))
void binary_f32_avx256_scalar_a(int code, float a, const float* b, float* y,
                                int64_t n, float alpha) {
    const __m256 va = _mm256_set1_ps(a);
    const __m256 valpha = _mm256_set1_ps(alpha);
    int64_t i = 0;
    if (code == BIN_MUL) {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(y + i, _mm256_mul_ps(va, _mm256_loadu_ps(b + i)));
            _mm256_storeu_ps(y + i + 8, _mm256_mul_ps(va, _mm256_loadu_ps(b + i + 8)));
            _mm256_storeu_ps(y + i + 16, _mm256_mul_ps(va, _mm256_loadu_ps(b + i + 16)));
            _mm256_storeu_ps(y + i + 24, _mm256_mul_ps(va, _mm256_loadu_ps(b + i + 24)));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(y + i, _mm256_mul_ps(va, _mm256_loadu_ps(b + i)));
    } else if (code == BIN_DIV) {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(y + i, _mm256_div_ps(va, _mm256_loadu_ps(b + i)));
            _mm256_storeu_ps(y + i + 8, _mm256_div_ps(va, _mm256_loadu_ps(b + i + 8)));
            _mm256_storeu_ps(y + i + 16, _mm256_div_ps(va, _mm256_loadu_ps(b + i + 16)));
            _mm256_storeu_ps(y + i + 24, _mm256_div_ps(va, _mm256_loadu_ps(b + i + 24)));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(y + i, _mm256_div_ps(va, _mm256_loadu_ps(b + i)));
    } else if (alpha == 1.0f) {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(y + i, _mm256_add_ps(va, _mm256_loadu_ps(b + i)));
            _mm256_storeu_ps(y + i + 8, _mm256_add_ps(va, _mm256_loadu_ps(b + i + 8)));
            _mm256_storeu_ps(y + i + 16, _mm256_add_ps(va, _mm256_loadu_ps(b + i + 16)));
            _mm256_storeu_ps(y + i + 24, _mm256_add_ps(va, _mm256_loadu_ps(b + i + 24)));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(y + i, _mm256_add_ps(va, _mm256_loadu_ps(b + i)));
    } else if (alpha == -1.0f) {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(y + i, _mm256_sub_ps(va, _mm256_loadu_ps(b + i)));
            _mm256_storeu_ps(y + i + 8, _mm256_sub_ps(va, _mm256_loadu_ps(b + i + 8)));
            _mm256_storeu_ps(y + i + 16, _mm256_sub_ps(va, _mm256_loadu_ps(b + i + 16)));
            _mm256_storeu_ps(y + i + 24, _mm256_sub_ps(va, _mm256_loadu_ps(b + i + 24)));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(y + i, _mm256_sub_ps(va, _mm256_loadu_ps(b + i)));
    } else {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(y + i, _mm256_fmadd_ps(valpha, _mm256_loadu_ps(b + i), va));
            _mm256_storeu_ps(y + i + 8, _mm256_fmadd_ps(valpha, _mm256_loadu_ps(b + i + 8), va));
            _mm256_storeu_ps(y + i + 16, _mm256_fmadd_ps(valpha, _mm256_loadu_ps(b + i + 16), va));
            _mm256_storeu_ps(y + i + 24, _mm256_fmadd_ps(valpha, _mm256_loadu_ps(b + i + 24), va));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(y + i, _mm256_fmadd_ps(valpha, _mm256_loadu_ps(b + i), va));
    }
    for (; i < n; ++i) {
        switch (code) {
            case BIN_ADD: y[i] = a + alpha * b[i]; break;
            case BIN_MUL: y[i] = a * b[i]; break;
            default:      y[i] = a / b[i]; break;
        }
    }
}

__attribute__((target("avx2,fma")))
void binary_f64_avx256_scalar_b(int code, const double* a, double b, double* y,
                                int64_t n, double alpha) {
    const __m256d vb = _mm256_set1_pd(b);
    const __m256d valpha = _mm256_set1_pd(alpha);
    int64_t i = 0;
    if (code == BIN_MUL) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(y + i, _mm256_mul_pd(_mm256_loadu_pd(a + i), vb));
            _mm256_storeu_pd(y + i + 4, _mm256_mul_pd(_mm256_loadu_pd(a + i + 4), vb));
            _mm256_storeu_pd(y + i + 8, _mm256_mul_pd(_mm256_loadu_pd(a + i + 8), vb));
            _mm256_storeu_pd(y + i + 12, _mm256_mul_pd(_mm256_loadu_pd(a + i + 12), vb));
        }
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(y + i, _mm256_mul_pd(_mm256_loadu_pd(a + i), vb));
    } else if (code == BIN_DIV) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(y + i, _mm256_div_pd(_mm256_loadu_pd(a + i), vb));
            _mm256_storeu_pd(y + i + 4, _mm256_div_pd(_mm256_loadu_pd(a + i + 4), vb));
            _mm256_storeu_pd(y + i + 8, _mm256_div_pd(_mm256_loadu_pd(a + i + 8), vb));
            _mm256_storeu_pd(y + i + 12, _mm256_div_pd(_mm256_loadu_pd(a + i + 12), vb));
        }
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(y + i, _mm256_div_pd(_mm256_loadu_pd(a + i), vb));
    } else if (alpha == 1.0) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(y + i, _mm256_add_pd(_mm256_loadu_pd(a + i), vb));
            _mm256_storeu_pd(y + i + 4, _mm256_add_pd(_mm256_loadu_pd(a + i + 4), vb));
            _mm256_storeu_pd(y + i + 8, _mm256_add_pd(_mm256_loadu_pd(a + i + 8), vb));
            _mm256_storeu_pd(y + i + 12, _mm256_add_pd(_mm256_loadu_pd(a + i + 12), vb));
        }
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(y + i, _mm256_add_pd(_mm256_loadu_pd(a + i), vb));
    } else if (alpha == -1.0) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(y + i, _mm256_sub_pd(_mm256_loadu_pd(a + i), vb));
            _mm256_storeu_pd(y + i + 4, _mm256_sub_pd(_mm256_loadu_pd(a + i + 4), vb));
            _mm256_storeu_pd(y + i + 8, _mm256_sub_pd(_mm256_loadu_pd(a + i + 8), vb));
            _mm256_storeu_pd(y + i + 12, _mm256_sub_pd(_mm256_loadu_pd(a + i + 12), vb));
        }
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(y + i, _mm256_sub_pd(_mm256_loadu_pd(a + i), vb));
    } else {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(y + i, _mm256_fmadd_pd(valpha, vb, _mm256_loadu_pd(a + i)));
            _mm256_storeu_pd(y + i + 4, _mm256_fmadd_pd(valpha, vb, _mm256_loadu_pd(a + i + 4)));
            _mm256_storeu_pd(y + i + 8, _mm256_fmadd_pd(valpha, vb, _mm256_loadu_pd(a + i + 8)));
            _mm256_storeu_pd(y + i + 12, _mm256_fmadd_pd(valpha, vb, _mm256_loadu_pd(a + i + 12)));
        }
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(y + i, _mm256_fmadd_pd(valpha, vb, _mm256_loadu_pd(a + i)));
    }
    for (; i < n; ++i) {
        switch (code) {
            case BIN_ADD: y[i] = a[i] + alpha * b; break;
            case BIN_MUL: y[i] = a[i] * b; break;
            default:      y[i] = a[i] / b; break;
        }
    }
}

__attribute__((target("avx2,fma")))
void binary_f64_avx256_scalar_a(int code, double a, const double* b, double* y,
                                int64_t n, double alpha) {
    const __m256d va = _mm256_set1_pd(a);
    const __m256d valpha = _mm256_set1_pd(alpha);
    int64_t i = 0;
    if (code == BIN_MUL) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(y + i, _mm256_mul_pd(va, _mm256_loadu_pd(b + i)));
            _mm256_storeu_pd(y + i + 4, _mm256_mul_pd(va, _mm256_loadu_pd(b + i + 4)));
            _mm256_storeu_pd(y + i + 8, _mm256_mul_pd(va, _mm256_loadu_pd(b + i + 8)));
            _mm256_storeu_pd(y + i + 12, _mm256_mul_pd(va, _mm256_loadu_pd(b + i + 12)));
        }
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(y + i, _mm256_mul_pd(va, _mm256_loadu_pd(b + i)));
    } else if (code == BIN_DIV) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(y + i, _mm256_div_pd(va, _mm256_loadu_pd(b + i)));
            _mm256_storeu_pd(y + i + 4, _mm256_div_pd(va, _mm256_loadu_pd(b + i + 4)));
            _mm256_storeu_pd(y + i + 8, _mm256_div_pd(va, _mm256_loadu_pd(b + i + 8)));
            _mm256_storeu_pd(y + i + 12, _mm256_div_pd(va, _mm256_loadu_pd(b + i + 12)));
        }
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(y + i, _mm256_div_pd(va, _mm256_loadu_pd(b + i)));
    } else if (alpha == 1.0) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(y + i, _mm256_add_pd(va, _mm256_loadu_pd(b + i)));
            _mm256_storeu_pd(y + i + 4, _mm256_add_pd(va, _mm256_loadu_pd(b + i + 4)));
            _mm256_storeu_pd(y + i + 8, _mm256_add_pd(va, _mm256_loadu_pd(b + i + 8)));
            _mm256_storeu_pd(y + i + 12, _mm256_add_pd(va, _mm256_loadu_pd(b + i + 12)));
        }
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(y + i, _mm256_add_pd(va, _mm256_loadu_pd(b + i)));
    } else if (alpha == -1.0) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(y + i, _mm256_sub_pd(va, _mm256_loadu_pd(b + i)));
            _mm256_storeu_pd(y + i + 4, _mm256_sub_pd(va, _mm256_loadu_pd(b + i + 4)));
            _mm256_storeu_pd(y + i + 8, _mm256_sub_pd(va, _mm256_loadu_pd(b + i + 8)));
            _mm256_storeu_pd(y + i + 12, _mm256_sub_pd(va, _mm256_loadu_pd(b + i + 12)));
        }
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(y + i, _mm256_sub_pd(va, _mm256_loadu_pd(b + i)));
    } else {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(y + i, _mm256_fmadd_pd(valpha, _mm256_loadu_pd(b + i), va));
            _mm256_storeu_pd(y + i + 4, _mm256_fmadd_pd(valpha, _mm256_loadu_pd(b + i + 4), va));
            _mm256_storeu_pd(y + i + 8, _mm256_fmadd_pd(valpha, _mm256_loadu_pd(b + i + 8), va));
            _mm256_storeu_pd(y + i + 12, _mm256_fmadd_pd(valpha, _mm256_loadu_pd(b + i + 12), va));
        }
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(y + i, _mm256_fmadd_pd(valpha, _mm256_loadu_pd(b + i), va));
    }
    for (; i < n; ++i) {
        switch (code) {
            case BIN_ADD: y[i] = a + alpha * b[i]; break;
            case BIN_MUL: y[i] = a * b[i]; break;
            default:      y[i] = a / b[i]; break;
        }
    }
}

// ISA selectors: keep every TensorIterator branch ISA-agnostic by picking
// the widest kernel the host actually runs.
static void binary_f32_vec(int code, const float* a, const float* b, float* y,
                           int64_t n, float alpha) {
    if (cpu_has_avx512()) binary_f32_avx512(code, a, b, y, n, alpha);
    else binary_f32_avx256(code, a, b, y, n, alpha);
}
static void binary_f32_vec_scalar_b(int code, const float* a, float b, float* y,
                                    int64_t n, float alpha) {
    if (cpu_has_avx512()) binary_f32_avx512_scalar_b(code, a, b, y, n, alpha);
    else binary_f32_avx256_scalar_b(code, a, b, y, n, alpha);
}
static void binary_f32_vec_scalar_a(int code, float a, const float* b, float* y,
                                    int64_t n, float alpha) {
    if (cpu_has_avx512()) binary_f32_avx512_scalar_a(code, a, b, y, n, alpha);
    else binary_f32_avx256_scalar_a(code, a, b, y, n, alpha);
}
static void binary_f64_vec(int code, const double* a, const double* b, double* y,
                           int64_t n, double alpha) {
    if (cpu_has_avx512()) binary_f64_avx512(code, a, b, y, n, alpha);
    else binary_f64_avx256(code, a, b, y, n, alpha);
}
static void binary_f64_vec_scalar_b(int code, const double* a, double b, double* y,
                                    int64_t n, double alpha) {
    if (cpu_has_avx512()) binary_f64_avx512_scalar_b(code, a, b, y, n, alpha);
    else binary_f64_avx256_scalar_b(code, a, b, y, n, alpha);
}
static void binary_f64_vec_scalar_a(int code, double a, const double* b, double* y,
                                    int64_t n, double alpha) {
    if (cpu_has_avx512()) binary_f64_avx512_scalar_a(code, a, b, y, n, alpha);
    else binary_f64_avx256_scalar_a(code, a, b, y, n, alpha);
}

constexpr int64_t kArithGrain = 32768;

// TensorIterator's native CPU kernels parallelize contiguous scalar and
// wrapped-scalar operations above kArithGrain while keeping <= 32768-element
// tensors serial to avoid thread-pool wakeup overhead.
inline void scalar_f32_contiguous(int code, const float* a, float* y,
                                   int64_t n, float scalar) {
    if (n <= kArithGrain) {
        if (cpu_has_avx512())
            scalar_f32_avx512(code, a, y, n, scalar);
        else
            scalar_f32_avx256(code, a, y, n, scalar);
        return;
    }
    parallel_for(0, n, kArithGrain, [&](int64_t begin, int64_t end) {
        if (cpu_has_avx512())
            scalar_f32_avx512(code, a + begin, y + begin, end - begin, scalar);
        else
            scalar_f32_avx256(code, a + begin, y + begin, end - begin, scalar);
    });
}

inline void scalar_f64_contiguous(int code, const double* a, double* y,
                                   int64_t n, double scalar) {
    if (n <= kArithGrain) {
        if (cpu_has_avx512())
            scalar_f64_avx512(code, a, y, n, scalar);
        else
            scalar_f64_avx256(code, a, y, n, scalar);
        return;
    }
    parallel_for(0, n, kArithGrain, [&](int64_t begin, int64_t end) {
        if (cpu_has_avx512())
            scalar_f64_avx512(code, a + begin, y + begin, end - begin, scalar);
        else
            scalar_f64_avx256(code, a + begin, y + begin, end - begin, scalar);
    });
}

inline void binary_f32_contiguous(int code, const float* a, const float* b,
                                   float* y, int64_t n, float alpha) {
    if (n <= kArithGrain) {
        if (cpu_has_avx512())
            binary_f32_avx512(code, a, b, y, n, alpha);
        else
            binary_f32_avx256(code, a, b, y, n, alpha);
        return;
    }
    parallel_for(0, n, kArithGrain, [&](int64_t begin, int64_t end) {
        if (cpu_has_avx512())
            binary_f32_avx512(code, a + begin, b + begin, y + begin,
                              end - begin, alpha);
        else
            binary_f32_avx256(code, a + begin, b + begin, y + begin,
                              end - begin, alpha);
    });
}

inline void binary_f64_contiguous(int code, const double* a, const double* b,
                                   double* y, int64_t n, double alpha) {
    if (n <= kArithGrain) {
        if (cpu_has_avx512())
            binary_f64_avx512(code, a, b, y, n, alpha);
        else
            binary_f64_avx256(code, a, b, y, n, alpha);
        return;
    }
    parallel_for(0, n, kArithGrain, [&](int64_t begin, int64_t end) {
        if (cpu_has_avx512())
            binary_f64_avx512(code, a + begin, b + begin, y + begin,
                              end - begin, alpha);
        else
            binary_f64_avx256(code, a + begin, b + begin, y + begin,
                              end - begin, alpha);
    });
}

__attribute__((target("avx512f,fma"), noinline))
static void bcast_3d_a1c_1bc_f32_avx512(
        int code, const float* __restrict ap, const float* __restrict bp,
        float* __restrict rp, int64_t a0, int64_t a1, int64_t B, int64_t C,
        float alpha, bool swapped) {
    const __m512 valpha = _mm512_set1_ps(alpha);
    const bool unit_add = (code == BIN_ADD && alpha == 1.0f);
    const bool neg_add = (code == BIN_ADD && alpha == -1.0f);
    if (C == 64 && !swapped) {
        for (int64_t ia = a0; ia < a1; ++ia) {
            const float* arow = ap + ia * 64;
            const __m512 va0 = _mm512_loadu_ps(arow + 0);
            const __m512 va1 = _mm512_loadu_ps(arow + 16);
            const __m512 va2 = _mm512_loadu_ps(arow + 32);
            const __m512 va3 = _mm512_loadu_ps(arow + 48);
            float* rblk = rp + ia * B * 64;
            if (unit_add) {
                for (int64_t ib = 0; ib < B; ++ib) {
                    const float* brow = bp + ib * 64;
                    float* rrow = rblk + ib * 64;
                    _mm512_storeu_ps(rrow + 0,  _mm512_add_ps(va0, _mm512_loadu_ps(brow + 0)));
                    _mm512_storeu_ps(rrow + 16, _mm512_add_ps(va1, _mm512_loadu_ps(brow + 16)));
                    _mm512_storeu_ps(rrow + 32, _mm512_add_ps(va2, _mm512_loadu_ps(brow + 32)));
                    _mm512_storeu_ps(rrow + 48, _mm512_add_ps(va3, _mm512_loadu_ps(brow + 48)));
                }
            } else if (code == BIN_MUL) {
                for (int64_t ib = 0; ib < B; ++ib) {
                    const float* brow = bp + ib * 64;
                    float* rrow = rblk + ib * 64;
                    _mm512_storeu_ps(rrow + 0,  _mm512_mul_ps(va0, _mm512_loadu_ps(brow + 0)));
                    _mm512_storeu_ps(rrow + 16, _mm512_mul_ps(va1, _mm512_loadu_ps(brow + 16)));
                    _mm512_storeu_ps(rrow + 32, _mm512_mul_ps(va2, _mm512_loadu_ps(brow + 32)));
                    _mm512_storeu_ps(rrow + 48, _mm512_mul_ps(va3, _mm512_loadu_ps(brow + 48)));
                }
            } else if (neg_add) {
                for (int64_t ib = 0; ib < B; ++ib) {
                    const float* brow = bp + ib * 64;
                    float* rrow = rblk + ib * 64;
                    _mm512_storeu_ps(rrow + 0,  _mm512_sub_ps(va0, _mm512_loadu_ps(brow + 0)));
                    _mm512_storeu_ps(rrow + 16, _mm512_sub_ps(va1, _mm512_loadu_ps(brow + 16)));
                    _mm512_storeu_ps(rrow + 32, _mm512_sub_ps(va2, _mm512_loadu_ps(brow + 32)));
                    _mm512_storeu_ps(rrow + 48, _mm512_sub_ps(va3, _mm512_loadu_ps(brow + 48)));
                }
            } else if (code == BIN_ADD) {
                for (int64_t ib = 0; ib < B; ++ib) {
                    const float* brow = bp + ib * 64;
                    float* rrow = rblk + ib * 64;
                    _mm512_storeu_ps(rrow + 0,  _mm512_fmadd_ps(valpha, _mm512_loadu_ps(brow + 0), va0));
                    _mm512_storeu_ps(rrow + 16, _mm512_fmadd_ps(valpha, _mm512_loadu_ps(brow + 16), va1));
                    _mm512_storeu_ps(rrow + 32, _mm512_fmadd_ps(valpha, _mm512_loadu_ps(brow + 32), va2));
                    _mm512_storeu_ps(rrow + 48, _mm512_fmadd_ps(valpha, _mm512_loadu_ps(brow + 48), va3));
                }
            } else {
                for (int64_t ib = 0; ib < B; ++ib) {
                    const float* brow = bp + ib * 64;
                    float* rrow = rblk + ib * 64;
                    _mm512_storeu_ps(rrow + 0,  _mm512_div_ps(va0, _mm512_loadu_ps(brow + 0)));
                    _mm512_storeu_ps(rrow + 16, _mm512_div_ps(va1, _mm512_loadu_ps(brow + 16)));
                    _mm512_storeu_ps(rrow + 32, _mm512_div_ps(va2, _mm512_loadu_ps(brow + 32)));
                    _mm512_storeu_ps(rrow + 48, _mm512_div_ps(va3, _mm512_loadu_ps(brow + 48)));
                }
            }
        }
        return;
    }
    for (int64_t ia = a0; ia < a1; ++ia) {
        const float* arow = ap + ia * C;
        float* rblk = rp + ia * B * C;
        for (int64_t ib = 0; ib < B; ++ib) {
            const float* brow = bp + ib * C;
            const float* lhs = swapped ? brow : arow;
            const float* rhs = swapped ? arow : brow;
            float* rrow = rblk + ib * C;
            int64_t i = 0;
            if (unit_add) {
                for (; i + 64 <= C; i += 64) {
                    _mm512_storeu_ps(rrow + i + 0,  _mm512_add_ps(_mm512_loadu_ps(lhs + i + 0),  _mm512_loadu_ps(rhs + i + 0)));
                    _mm512_storeu_ps(rrow + i + 16, _mm512_add_ps(_mm512_loadu_ps(lhs + i + 16), _mm512_loadu_ps(rhs + i + 16)));
                    _mm512_storeu_ps(rrow + i + 32, _mm512_add_ps(_mm512_loadu_ps(lhs + i + 32), _mm512_loadu_ps(rhs + i + 32)));
                    _mm512_storeu_ps(rrow + i + 48, _mm512_add_ps(_mm512_loadu_ps(lhs + i + 48), _mm512_loadu_ps(rhs + i + 48)));
                }
                for (; i + 16 <= C; i += 16)
                    _mm512_storeu_ps(rrow + i, _mm512_add_ps(_mm512_loadu_ps(lhs + i), _mm512_loadu_ps(rhs + i)));
            } else if (code == BIN_MUL) {
                for (; i + 64 <= C; i += 64) {
                    _mm512_storeu_ps(rrow + i + 0,  _mm512_mul_ps(_mm512_loadu_ps(lhs + i + 0),  _mm512_loadu_ps(rhs + i + 0)));
                    _mm512_storeu_ps(rrow + i + 16, _mm512_mul_ps(_mm512_loadu_ps(lhs + i + 16), _mm512_loadu_ps(rhs + i + 16)));
                    _mm512_storeu_ps(rrow + i + 32, _mm512_mul_ps(_mm512_loadu_ps(lhs + i + 32), _mm512_loadu_ps(rhs + i + 32)));
                    _mm512_storeu_ps(rrow + i + 48, _mm512_mul_ps(_mm512_loadu_ps(lhs + i + 48), _mm512_loadu_ps(rhs + i + 48)));
                }
                for (; i + 16 <= C; i += 16)
                    _mm512_storeu_ps(rrow + i, _mm512_mul_ps(_mm512_loadu_ps(lhs + i), _mm512_loadu_ps(rhs + i)));
            } else if (neg_add) {
                for (; i + 16 <= C; i += 16)
                    _mm512_storeu_ps(rrow + i, _mm512_sub_ps(_mm512_loadu_ps(lhs + i), _mm512_loadu_ps(rhs + i)));
            } else if (code == BIN_ADD) {
                for (; i + 16 <= C; i += 16)
                    _mm512_storeu_ps(rrow + i, _mm512_fmadd_ps(valpha, _mm512_loadu_ps(rhs + i), _mm512_loadu_ps(lhs + i)));
            } else {
                for (; i + 16 <= C; i += 16)
                    _mm512_storeu_ps(rrow + i, _mm512_div_ps(_mm512_loadu_ps(lhs + i), _mm512_loadu_ps(rhs + i)));
            }
            for (; i < C; ++i) {
                rrow[i] = code == BIN_MUL ? lhs[i] * rhs[i]
                        : code == BIN_DIV ? lhs[i] / rhs[i]
                                          : lhs[i] + alpha * rhs[i];
            }
        }
    }
}

__attribute__((target("avx2,fma"), noinline))
static void bcast_3d_a1c_1bc_f32_avx2(
        int code, const float* __restrict ap, const float* __restrict bp,
        float* __restrict rp, int64_t a0, int64_t a1, int64_t B, int64_t C,
        float alpha, bool swapped) {
    const __m256 valpha = _mm256_set1_ps(alpha);
    const bool unit_add = (code == BIN_ADD && alpha == 1.0f);
    const bool neg_add = (code == BIN_ADD && alpha == -1.0f);
    if (C == 64 && !swapped) {
        for (int64_t ia = a0; ia < a1; ++ia) {
            const float* arow = ap + ia * 64;
            const __m256 va0 = _mm256_loadu_ps(arow + 0);
            const __m256 va1 = _mm256_loadu_ps(arow + 8);
            const __m256 va2 = _mm256_loadu_ps(arow + 16);
            const __m256 va3 = _mm256_loadu_ps(arow + 24);
            const __m256 va4 = _mm256_loadu_ps(arow + 32);
            const __m256 va5 = _mm256_loadu_ps(arow + 40);
            const __m256 va6 = _mm256_loadu_ps(arow + 48);
            const __m256 va7 = _mm256_loadu_ps(arow + 56);
            float* rblk = rp + ia * B * 64;
            if (unit_add) {
                for (int64_t ib = 0; ib < B; ++ib) {
                    const float* brow = bp + ib * 64;
                    float* rrow = rblk + ib * 64;
                    _mm256_storeu_ps(rrow + 0,  _mm256_add_ps(va0, _mm256_loadu_ps(brow + 0)));
                    _mm256_storeu_ps(rrow + 8,  _mm256_add_ps(va1, _mm256_loadu_ps(brow + 8)));
                    _mm256_storeu_ps(rrow + 16, _mm256_add_ps(va2, _mm256_loadu_ps(brow + 16)));
                    _mm256_storeu_ps(rrow + 24, _mm256_add_ps(va3, _mm256_loadu_ps(brow + 24)));
                    _mm256_storeu_ps(rrow + 32, _mm256_add_ps(va4, _mm256_loadu_ps(brow + 32)));
                    _mm256_storeu_ps(rrow + 40, _mm256_add_ps(va5, _mm256_loadu_ps(brow + 40)));
                    _mm256_storeu_ps(rrow + 48, _mm256_add_ps(va6, _mm256_loadu_ps(brow + 48)));
                    _mm256_storeu_ps(rrow + 56, _mm256_add_ps(va7, _mm256_loadu_ps(brow + 56)));
                }
            } else if (code == BIN_MUL) {
                for (int64_t ib = 0; ib < B; ++ib) {
                    const float* brow = bp + ib * 64;
                    float* rrow = rblk + ib * 64;
                    _mm256_storeu_ps(rrow + 0,  _mm256_mul_ps(va0, _mm256_loadu_ps(brow + 0)));
                    _mm256_storeu_ps(rrow + 8,  _mm256_mul_ps(va1, _mm256_loadu_ps(brow + 8)));
                    _mm256_storeu_ps(rrow + 16, _mm256_mul_ps(va2, _mm256_loadu_ps(brow + 16)));
                    _mm256_storeu_ps(rrow + 24, _mm256_mul_ps(va3, _mm256_loadu_ps(brow + 24)));
                    _mm256_storeu_ps(rrow + 32, _mm256_mul_ps(va4, _mm256_loadu_ps(brow + 32)));
                    _mm256_storeu_ps(rrow + 40, _mm256_mul_ps(va5, _mm256_loadu_ps(brow + 40)));
                    _mm256_storeu_ps(rrow + 48, _mm256_mul_ps(va6, _mm256_loadu_ps(brow + 48)));
                    _mm256_storeu_ps(rrow + 56, _mm256_mul_ps(va7, _mm256_loadu_ps(brow + 56)));
                }
            } else if (neg_add) {
                for (int64_t ib = 0; ib < B; ++ib) {
                    const float* brow = bp + ib * 64;
                    float* rrow = rblk + ib * 64;
                    _mm256_storeu_ps(rrow + 0,  _mm256_sub_ps(va0, _mm256_loadu_ps(brow + 0)));
                    _mm256_storeu_ps(rrow + 8,  _mm256_sub_ps(va1, _mm256_loadu_ps(brow + 8)));
                    _mm256_storeu_ps(rrow + 16, _mm256_sub_ps(va2, _mm256_loadu_ps(brow + 16)));
                    _mm256_storeu_ps(rrow + 24, _mm256_sub_ps(va3, _mm256_loadu_ps(brow + 24)));
                    _mm256_storeu_ps(rrow + 32, _mm256_sub_ps(va4, _mm256_loadu_ps(brow + 32)));
                    _mm256_storeu_ps(rrow + 40, _mm256_sub_ps(va5, _mm256_loadu_ps(brow + 40)));
                    _mm256_storeu_ps(rrow + 48, _mm256_sub_ps(va6, _mm256_loadu_ps(brow + 48)));
                    _mm256_storeu_ps(rrow + 56, _mm256_sub_ps(va7, _mm256_loadu_ps(brow + 56)));
                }
            } else if (code == BIN_ADD) {
                for (int64_t ib = 0; ib < B; ++ib) {
                    const float* brow = bp + ib * 64;
                    float* rrow = rblk + ib * 64;
                    _mm256_storeu_ps(rrow + 0,  _mm256_fmadd_ps(valpha, _mm256_loadu_ps(brow + 0), va0));
                    _mm256_storeu_ps(rrow + 8,  _mm256_fmadd_ps(valpha, _mm256_loadu_ps(brow + 8), va1));
                    _mm256_storeu_ps(rrow + 16, _mm256_fmadd_ps(valpha, _mm256_loadu_ps(brow + 16), va2));
                    _mm256_storeu_ps(rrow + 24, _mm256_fmadd_ps(valpha, _mm256_loadu_ps(brow + 24), va3));
                    _mm256_storeu_ps(rrow + 32, _mm256_fmadd_ps(valpha, _mm256_loadu_ps(brow + 32), va4));
                    _mm256_storeu_ps(rrow + 40, _mm256_fmadd_ps(valpha, _mm256_loadu_ps(brow + 40), va5));
                    _mm256_storeu_ps(rrow + 48, _mm256_fmadd_ps(valpha, _mm256_loadu_ps(brow + 48), va6));
                    _mm256_storeu_ps(rrow + 56, _mm256_fmadd_ps(valpha, _mm256_loadu_ps(brow + 56), va7));
                }
            } else {
                for (int64_t ib = 0; ib < B; ++ib) {
                    const float* brow = bp + ib * 64;
                    float* rrow = rblk + ib * 64;
                    _mm256_storeu_ps(rrow + 0,  _mm256_div_ps(va0, _mm256_loadu_ps(brow + 0)));
                    _mm256_storeu_ps(rrow + 8,  _mm256_div_ps(va1, _mm256_loadu_ps(brow + 8)));
                    _mm256_storeu_ps(rrow + 16, _mm256_div_ps(va2, _mm256_loadu_ps(brow + 16)));
                    _mm256_storeu_ps(rrow + 24, _mm256_div_ps(va3, _mm256_loadu_ps(brow + 24)));
                    _mm256_storeu_ps(rrow + 32, _mm256_div_ps(va4, _mm256_loadu_ps(brow + 32)));
                    _mm256_storeu_ps(rrow + 40, _mm256_div_ps(va5, _mm256_loadu_ps(brow + 40)));
                    _mm256_storeu_ps(rrow + 48, _mm256_div_ps(va6, _mm256_loadu_ps(brow + 48)));
                    _mm256_storeu_ps(rrow + 56, _mm256_div_ps(va7, _mm256_loadu_ps(brow + 56)));
                }
            }
        }
        return;
    }
    for (int64_t ia = a0; ia < a1; ++ia) {
        const float* arow = ap + ia * C;
        float* rblk = rp + ia * B * C;
        for (int64_t ib = 0; ib < B; ++ib) {
            const float* brow = bp + ib * C;
            const float* lhs = swapped ? brow : arow;
            const float* rhs = swapped ? arow : brow;
            float* rrow = rblk + ib * C;
            int64_t i = 0;
            if (unit_add) {
                for (; i + 32 <= C; i += 32) {
                    _mm256_storeu_ps(rrow + i + 0,  _mm256_add_ps(_mm256_loadu_ps(lhs + i + 0),  _mm256_loadu_ps(rhs + i + 0)));
                    _mm256_storeu_ps(rrow + i + 8,  _mm256_add_ps(_mm256_loadu_ps(lhs + i + 8),  _mm256_loadu_ps(rhs + i + 8)));
                    _mm256_storeu_ps(rrow + i + 16, _mm256_add_ps(_mm256_loadu_ps(lhs + i + 16), _mm256_loadu_ps(rhs + i + 16)));
                    _mm256_storeu_ps(rrow + i + 24, _mm256_add_ps(_mm256_loadu_ps(lhs + i + 24), _mm256_loadu_ps(rhs + i + 24)));
                }
                for (; i + 8 <= C; i += 8)
                    _mm256_storeu_ps(rrow + i, _mm256_add_ps(_mm256_loadu_ps(lhs + i), _mm256_loadu_ps(rhs + i)));
            } else if (code == BIN_MUL) {
                for (; i + 32 <= C; i += 32) {
                    _mm256_storeu_ps(rrow + i + 0,  _mm256_mul_ps(_mm256_loadu_ps(lhs + i + 0),  _mm256_loadu_ps(rhs + i + 0)));
                    _mm256_storeu_ps(rrow + i + 8,  _mm256_mul_ps(_mm256_loadu_ps(lhs + i + 8),  _mm256_loadu_ps(rhs + i + 8)));
                    _mm256_storeu_ps(rrow + i + 16, _mm256_mul_ps(_mm256_loadu_ps(lhs + i + 16), _mm256_loadu_ps(rhs + i + 16)));
                    _mm256_storeu_ps(rrow + i + 24, _mm256_mul_ps(_mm256_loadu_ps(lhs + i + 24), _mm256_loadu_ps(rhs + i + 24)));
                }
                for (; i + 8 <= C; i += 8)
                    _mm256_storeu_ps(rrow + i, _mm256_mul_ps(_mm256_loadu_ps(lhs + i), _mm256_loadu_ps(rhs + i)));
            } else if (neg_add) {
                for (; i + 8 <= C; i += 8)
                    _mm256_storeu_ps(rrow + i, _mm256_sub_ps(_mm256_loadu_ps(lhs + i), _mm256_loadu_ps(rhs + i)));
            } else if (code == BIN_ADD) {
                for (; i + 8 <= C; i += 8)
                    _mm256_storeu_ps(rrow + i, _mm256_fmadd_ps(valpha, _mm256_loadu_ps(rhs + i), _mm256_loadu_ps(lhs + i)));
            } else {
                for (; i + 8 <= C; i += 8)
                    _mm256_storeu_ps(rrow + i, _mm256_div_ps(_mm256_loadu_ps(lhs + i), _mm256_loadu_ps(rhs + i)));
            }
            for (; i < C; ++i) {
                rrow[i] = code == BIN_MUL ? lhs[i] * rhs[i]
                        : code == BIN_DIV ? lhs[i] / rhs[i]
                                          : lhs[i] + alpha * rhs[i];
            }
        }
    }
}

static bool try_broadcast_lastdim_f32_x86(int code, const Tensor& a, const Tensor& b,
                                          Tensor& out, float alpha) {
    if (!a.is_contiguous() || !b.is_contiguous() || !out.is_contiguous() ||
        a.dtype() != DType::Float32 || b.dtype() != DType::Float32 ||
        out.dtype() != DType::Float32 || out.numel() == 0) {
        return false;
    }
    const int64_t na = a.dim(), nb = b.dim();
    if (na == 3 && nb == 3 && a.size(2) == b.size(2) && a.size(2) > 0) {
        const int64_t C = a.size(2);
        const bool a1c_1bc = (a.size(1) == 1 && b.size(0) == 1);
        const bool b1c_1ac = (!a1c_1bc && a.size(0) == 1 && b.size(1) == 1);
        if (a1c_1bc || b1c_1ac) {
            const int64_t A = a1c_1bc ? a.size(0) : b.size(0);
            const int64_t B = a1c_1bc ? b.size(1) : a.size(1);
            const float* ap = a1c_1bc ? a.data_ptr<float>() : b.data_ptr<float>();
            const float* bp = a1c_1bc ? b.data_ptr<float>() : a.data_ptr<float>();
            float* rp = out.data_ptr<float>();
            const bool commutative = (code == BIN_MUL || (code == BIN_ADD && alpha == 1.0f));
            const bool swapped = b1c_1ac && !commutative;
            auto run_range = [&](int64_t a0, int64_t a1) {
                if (cpu_has_avx512()) {
                    bcast_3d_a1c_1bc_f32_avx512(code, ap, bp, rp, a0, a1, B, C, alpha, swapped);
                } else {
                    bcast_3d_a1c_1bc_f32_avx2(code, ap, bp, rp, a0, a1, B, C, alpha, swapped);
                }
            };
            if (A * B * C <= 65536) {
                run_range(0, A);
            } else {
                const int64_t grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(B * C, 1));
                parallel_for(0, A, grain, run_range);
            }
            return true;
        }
    }
    return false;
}

static bool try_broadcast_3d_fast_f32(int code, const Tensor& a, const Tensor& b,
                                      float alpha, Tensor& out) {
    if (a.dim() != 3 || b.dim() != 3 ||
        a.dtype() != DType::Float32 || b.dtype() != DType::Float32 ||
        !a.is_contiguous() || !b.is_contiguous() ||
        a.size(2) != b.size(2) || a.size(2) <= 0) {
        return false;
    }
    const bool a1c_1bc = (a.size(1) == 1 && b.size(0) == 1);
    const bool b1c_1ac = (!a1c_1bc && a.size(0) == 1 && b.size(1) == 1);
    if (!a1c_1bc && !b1c_1ac) return false;
    if (!cpu_has_avx512() && !cpu_has_avx2f()) return false;
    const int64_t A = a1c_1bc ? a.size(0) : b.size(0);
    const int64_t B = a1c_1bc ? b.size(1) : a.size(1);
    const int64_t C = a.size(2);
    out = Tensor::empty({A, B, C}, DType::Float32, a.device());
    if (A * B * C == 0) return true;
    return try_broadcast_lastdim_f32_x86(code, a, b, out, alpha);
}

__attribute__((target("avx512f"), noinline))
static void add_relu_f32_avx512(const float* a, const float* b, float* y, int64_t n) {
    const __m512 zero = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        _mm512_storeu_ps(y + i + 0,  _mm512_max_ps(zero, _mm512_add_ps(_mm512_loadu_ps(a + i + 0),  _mm512_loadu_ps(b + i + 0))));
        _mm512_storeu_ps(y + i + 16, _mm512_max_ps(zero, _mm512_add_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16))));
        _mm512_storeu_ps(y + i + 32, _mm512_max_ps(zero, _mm512_add_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32))));
        _mm512_storeu_ps(y + i + 48, _mm512_max_ps(zero, _mm512_add_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48))));
    }
    for (; i + 16 <= n; i += 16)
        _mm512_storeu_ps(y + i, _mm512_max_ps(zero, _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i))));
    for (; i < n; ++i) {
        const float s = a[i] + b[i];
        y[i] = !(s <= 0.0f) ? s : 0.0f;
    }
}

__attribute__((target("avx2"), noinline))
static void add_relu_f32_avx2(const float* a, const float* b, float* y, int64_t n) {
    const __m256 zero = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        _mm256_storeu_ps(y + i + 0,  _mm256_max_ps(zero, _mm256_add_ps(_mm256_loadu_ps(a + i + 0),  _mm256_loadu_ps(b + i + 0))));
        _mm256_storeu_ps(y + i + 8,  _mm256_max_ps(zero, _mm256_add_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8))));
        _mm256_storeu_ps(y + i + 16, _mm256_max_ps(zero, _mm256_add_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16))));
        _mm256_storeu_ps(y + i + 24, _mm256_max_ps(zero, _mm256_add_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24))));
    }
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_max_ps(zero, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i))));
    for (; i < n; ++i) {
        const float s = a[i] + b[i];
        y[i] = !(s <= 0.0f) ? s : 0.0f;
    }
}

// 2D strided/broadcast SIMD loops for TensorIterator::for_each(loop2d_t).
// Hoisting the outer row loop inside the target-attributed functions removes
// per-row indirect callback and ISA dispatch overhead on strided and broadcast
// views.
__attribute__((target("avx2,fma")))
void binary_f32_avx256_2d(int code, const char* a_ptr, const char* b_ptr,
                          char* r_ptr, int64_t size0, int64_t size1,
                          int64_t os0, int64_t os1, int64_t os2, float alpha) {
    const __m256 va = _mm256_set1_ps(alpha);
    if (code == BIN_MUL) {
        for (int64_t j = 0; j < size1; ++j) {
            const float* a = reinterpret_cast<const float*>(a_ptr);
            const float* b = reinterpret_cast<const float*>(b_ptr);
            float* y = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
                _mm256_storeu_ps(y + i + 8, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
                _mm256_storeu_ps(y + i + 16, _mm256_mul_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16)));
                _mm256_storeu_ps(y + i + 24, _mm256_mul_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24)));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
            for (; i < size0; ++i) y[i] = a[i] * b[i];
            r_ptr += os0; a_ptr += os1; b_ptr += os2;
        }
    } else if (code == BIN_DIV) {
        for (int64_t j = 0; j < size1; ++j) {
            const float* a = reinterpret_cast<const float*>(a_ptr);
            const float* b = reinterpret_cast<const float*>(b_ptr);
            float* y = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(y + i, _mm256_div_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
                _mm256_storeu_ps(y + i + 8, _mm256_div_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
                _mm256_storeu_ps(y + i + 16, _mm256_div_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16)));
                _mm256_storeu_ps(y + i + 24, _mm256_div_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24)));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(y + i, _mm256_div_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
            for (; i < size0; ++i) y[i] = a[i] / b[i];
            r_ptr += os0; a_ptr += os1; b_ptr += os2;
        }
    } else if (alpha == 1.0f) {
        for (int64_t j = 0; j < size1; ++j) {
            const float* a = reinterpret_cast<const float*>(a_ptr);
            const float* b = reinterpret_cast<const float*>(b_ptr);
            float* y = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
                _mm256_storeu_ps(y + i + 8, _mm256_add_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
                _mm256_storeu_ps(y + i + 16, _mm256_add_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16)));
                _mm256_storeu_ps(y + i + 24, _mm256_add_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24)));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
            for (; i < size0; ++i) y[i] = a[i] + b[i];
            r_ptr += os0; a_ptr += os1; b_ptr += os2;
        }
    } else if (alpha == -1.0f) {
        for (int64_t j = 0; j < size1; ++j) {
            const float* a = reinterpret_cast<const float*>(a_ptr);
            const float* b = reinterpret_cast<const float*>(b_ptr);
            float* y = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(y + i, _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
                _mm256_storeu_ps(y + i + 8, _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
                _mm256_storeu_ps(y + i + 16, _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16)));
                _mm256_storeu_ps(y + i + 24, _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24)));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(y + i, _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
            for (; i < size0; ++i) y[i] = a[i] - b[i];
            r_ptr += os0; a_ptr += os1; b_ptr += os2;
        }
    } else {
        for (int64_t j = 0; j < size1; ++j) {
            const float* a = reinterpret_cast<const float*>(a_ptr);
            const float* b = reinterpret_cast<const float*>(b_ptr);
            float* y = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(b + i), _mm256_loadu_ps(a + i)));
                _mm256_storeu_ps(y + i + 8, _mm256_fmadd_ps(va, _mm256_loadu_ps(b + i + 8), _mm256_loadu_ps(a + i + 8)));
                _mm256_storeu_ps(y + i + 16, _mm256_fmadd_ps(va, _mm256_loadu_ps(b + i + 16), _mm256_loadu_ps(a + i + 16)));
                _mm256_storeu_ps(y + i + 24, _mm256_fmadd_ps(va, _mm256_loadu_ps(b + i + 24), _mm256_loadu_ps(a + i + 24)));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(b + i), _mm256_loadu_ps(a + i)));
            for (; i < size0; ++i) y[i] = a[i] + alpha * b[i];
            r_ptr += os0; a_ptr += os1; b_ptr += os2;
        }
    }
}

__attribute__((target("avx2,fma")))
void binary_f32_avx256_scalar_b_2d(int code, const char* a_ptr, const char* b_ptr,
                                   char* r_ptr, int64_t size0, int64_t size1,
                                   int64_t os0, int64_t os1, int64_t os2, float alpha) {
    if (code == BIN_MUL) {
        for (int64_t j = 0; j < size1; ++j) {
            const float* a = reinterpret_cast<const float*>(a_ptr);
            const float bv = *reinterpret_cast<const float*>(b_ptr);
            const __m256 vb = _mm256_set1_ps(bv);
            float* y = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), vb));
                _mm256_storeu_ps(y + i + 8, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), vb));
                _mm256_storeu_ps(y + i + 16, _mm256_mul_ps(_mm256_loadu_ps(a + i + 16), vb));
                _mm256_storeu_ps(y + i + 24, _mm256_mul_ps(_mm256_loadu_ps(a + i + 24), vb));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), vb));
            for (; i < size0; ++i) y[i] = a[i] * bv;
            r_ptr += os0; a_ptr += os1; b_ptr += os2;
        }
    } else if (code == BIN_DIV) {
        for (int64_t j = 0; j < size1; ++j) {
            const float* a = reinterpret_cast<const float*>(a_ptr);
            const float bv = *reinterpret_cast<const float*>(b_ptr);
            const __m256 vb = _mm256_set1_ps(bv);
            float* y = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(y + i, _mm256_div_ps(_mm256_loadu_ps(a + i), vb));
                _mm256_storeu_ps(y + i + 8, _mm256_div_ps(_mm256_loadu_ps(a + i + 8), vb));
                _mm256_storeu_ps(y + i + 16, _mm256_div_ps(_mm256_loadu_ps(a + i + 16), vb));
                _mm256_storeu_ps(y + i + 24, _mm256_div_ps(_mm256_loadu_ps(a + i + 24), vb));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(y + i, _mm256_div_ps(_mm256_loadu_ps(a + i), vb));
            for (; i < size0; ++i) y[i] = a[i] / bv;
            r_ptr += os0; a_ptr += os1; b_ptr += os2;
        }
    } else {
        for (int64_t j = 0; j < size1; ++j) {
            const float* a = reinterpret_cast<const float*>(a_ptr);
            const float bv = alpha * (*reinterpret_cast<const float*>(b_ptr));
            const __m256 vb = _mm256_set1_ps(bv);
            float* y = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(a + i), vb));
                _mm256_storeu_ps(y + i + 8, _mm256_add_ps(_mm256_loadu_ps(a + i + 8), vb));
                _mm256_storeu_ps(y + i + 16, _mm256_add_ps(_mm256_loadu_ps(a + i + 16), vb));
                _mm256_storeu_ps(y + i + 24, _mm256_add_ps(_mm256_loadu_ps(a + i + 24), vb));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(a + i), vb));
            for (; i < size0; ++i) y[i] = a[i] + bv;
            r_ptr += os0; a_ptr += os1; b_ptr += os2;
        }
    }
}

__attribute__((target("avx2,fma")))
void binary_f32_avx256_scalar_a_2d(int code, const char* a_ptr, const char* b_ptr,
                                   char* r_ptr, int64_t size0, int64_t size1,
                                   int64_t os0, int64_t os1, int64_t os2, float alpha) {
    const __m256 valpha = _mm256_set1_ps(alpha);
    if (code == BIN_MUL) {
        for (int64_t j = 0; j < size1; ++j) {
            const float av = *reinterpret_cast<const float*>(a_ptr);
            const __m256 va = _mm256_set1_ps(av);
            const float* b = reinterpret_cast<const float*>(b_ptr);
            float* y = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(y + i, _mm256_mul_ps(va, _mm256_loadu_ps(b + i)));
                _mm256_storeu_ps(y + i + 8, _mm256_mul_ps(va, _mm256_loadu_ps(b + i + 8)));
                _mm256_storeu_ps(y + i + 16, _mm256_mul_ps(va, _mm256_loadu_ps(b + i + 16)));
                _mm256_storeu_ps(y + i + 24, _mm256_mul_ps(va, _mm256_loadu_ps(b + i + 24)));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(y + i, _mm256_mul_ps(va, _mm256_loadu_ps(b + i)));
            for (; i < size0; ++i) y[i] = av * b[i];
            r_ptr += os0; a_ptr += os1; b_ptr += os2;
        }
    } else if (code == BIN_DIV) {
        for (int64_t j = 0; j < size1; ++j) {
            const float av = *reinterpret_cast<const float*>(a_ptr);
            const __m256 va = _mm256_set1_ps(av);
            const float* b = reinterpret_cast<const float*>(b_ptr);
            float* y = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(y + i, _mm256_div_ps(va, _mm256_loadu_ps(b + i)));
                _mm256_storeu_ps(y + i + 8, _mm256_div_ps(va, _mm256_loadu_ps(b + i + 8)));
                _mm256_storeu_ps(y + i + 16, _mm256_div_ps(va, _mm256_loadu_ps(b + i + 16)));
                _mm256_storeu_ps(y + i + 24, _mm256_div_ps(va, _mm256_loadu_ps(b + i + 24)));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(y + i, _mm256_div_ps(va, _mm256_loadu_ps(b + i)));
            for (; i < size0; ++i) y[i] = av / b[i];
            r_ptr += os0; a_ptr += os1; b_ptr += os2;
        }
    } else if (alpha == 1.0f) {
        for (int64_t j = 0; j < size1; ++j) {
            const float av = *reinterpret_cast<const float*>(a_ptr);
            const __m256 va = _mm256_set1_ps(av);
            const float* b = reinterpret_cast<const float*>(b_ptr);
            float* y = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(y + i, _mm256_add_ps(va, _mm256_loadu_ps(b + i)));
                _mm256_storeu_ps(y + i + 8, _mm256_add_ps(va, _mm256_loadu_ps(b + i + 8)));
                _mm256_storeu_ps(y + i + 16, _mm256_add_ps(va, _mm256_loadu_ps(b + i + 16)));
                _mm256_storeu_ps(y + i + 24, _mm256_add_ps(va, _mm256_loadu_ps(b + i + 24)));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(y + i, _mm256_add_ps(va, _mm256_loadu_ps(b + i)));
            for (; i < size0; ++i) y[i] = av + b[i];
            r_ptr += os0; a_ptr += os1; b_ptr += os2;
        }
    } else if (alpha == -1.0f) {
        for (int64_t j = 0; j < size1; ++j) {
            const float av = *reinterpret_cast<const float*>(a_ptr);
            const __m256 va = _mm256_set1_ps(av);
            const float* b = reinterpret_cast<const float*>(b_ptr);
            float* y = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(y + i, _mm256_sub_ps(va, _mm256_loadu_ps(b + i)));
                _mm256_storeu_ps(y + i + 8, _mm256_sub_ps(va, _mm256_loadu_ps(b + i + 8)));
                _mm256_storeu_ps(y + i + 16, _mm256_sub_ps(va, _mm256_loadu_ps(b + i + 16)));
                _mm256_storeu_ps(y + i + 24, _mm256_sub_ps(va, _mm256_loadu_ps(b + i + 24)));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(y + i, _mm256_sub_ps(va, _mm256_loadu_ps(b + i)));
            for (; i < size0; ++i) y[i] = av - b[i];
            r_ptr += os0; a_ptr += os1; b_ptr += os2;
        }
    } else {
        for (int64_t j = 0; j < size1; ++j) {
            const float av = *reinterpret_cast<const float*>(a_ptr);
            const __m256 va = _mm256_set1_ps(av);
            const float* b = reinterpret_cast<const float*>(b_ptr);
            float* y = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(y + i, _mm256_fmadd_ps(valpha, _mm256_loadu_ps(b + i), va));
                _mm256_storeu_ps(y + i + 8, _mm256_fmadd_ps(valpha, _mm256_loadu_ps(b + i + 8), va));
                _mm256_storeu_ps(y + i + 16, _mm256_fmadd_ps(valpha, _mm256_loadu_ps(b + i + 16), va));
                _mm256_storeu_ps(y + i + 24, _mm256_fmadd_ps(valpha, _mm256_loadu_ps(b + i + 24), va));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(y + i, _mm256_fmadd_ps(valpha, _mm256_loadu_ps(b + i), va));
            for (; i < size0; ++i) y[i] = av + alpha * b[i];
            r_ptr += os0; a_ptr += os1; b_ptr += os2;
        }
    }
}

__attribute__((target("avx2,fma")))
void scalar_f32_avx256_2d(int code, const char* a_ptr, char* r_ptr,
                          int64_t size0, int64_t size1,
                          int64_t os0, int64_t os1, float scalar) {
    const __m256 vs = _mm256_set1_ps(scalar);
    if (code == BIN_ADD) {
        for (int64_t j = 0; j < size1; ++j) {
            const float* a = reinterpret_cast<const float*>(a_ptr);
            float* y = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(a + i), vs));
                _mm256_storeu_ps(y + i + 8, _mm256_add_ps(_mm256_loadu_ps(a + i + 8), vs));
                _mm256_storeu_ps(y + i + 16, _mm256_add_ps(_mm256_loadu_ps(a + i + 16), vs));
                _mm256_storeu_ps(y + i + 24, _mm256_add_ps(_mm256_loadu_ps(a + i + 24), vs));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(a + i), vs));
            for (; i < size0; ++i) y[i] = a[i] + scalar;
            r_ptr += os0; a_ptr += os1;
        }
    } else if (code == BIN_MUL) {
        for (int64_t j = 0; j < size1; ++j) {
            const float* a = reinterpret_cast<const float*>(a_ptr);
            float* y = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), vs));
                _mm256_storeu_ps(y + i + 8, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), vs));
                _mm256_storeu_ps(y + i + 16, _mm256_mul_ps(_mm256_loadu_ps(a + i + 16), vs));
                _mm256_storeu_ps(y + i + 24, _mm256_mul_ps(_mm256_loadu_ps(a + i + 24), vs));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), vs));
            for (; i < size0; ++i) y[i] = a[i] * scalar;
            r_ptr += os0; a_ptr += os1;
        }
    } else {
        for (int64_t j = 0; j < size1; ++j) {
            const float* a = reinterpret_cast<const float*>(a_ptr);
            float* y = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(y + i, _mm256_div_ps(_mm256_loadu_ps(a + i), vs));
                _mm256_storeu_ps(y + i + 8, _mm256_div_ps(_mm256_loadu_ps(a + i + 8), vs));
                _mm256_storeu_ps(y + i + 16, _mm256_div_ps(_mm256_loadu_ps(a + i + 16), vs));
                _mm256_storeu_ps(y + i + 24, _mm256_div_ps(_mm256_loadu_ps(a + i + 24), vs));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(y + i, _mm256_div_ps(_mm256_loadu_ps(a + i), vs));
            for (; i < size0; ++i) y[i] = a[i] / scalar;
            r_ptr += os0; a_ptr += os1;
        }
    }
}

__attribute__((target("avx2,fma")))
void scalar_f64_avx256_2d(int code, const char* a_ptr, char* r_ptr,
                          int64_t size0, int64_t size1,
                          int64_t os0, int64_t os1, double scalar) {
    const __m256d vs = _mm256_set1_pd(scalar);
    if (code == BIN_ADD) {
        for (int64_t j = 0; j < size1; ++j) {
            const double* a = reinterpret_cast<const double*>(a_ptr);
            double* y = reinterpret_cast<double*>(r_ptr);
            int64_t i = 0;
            for (; i + 16 <= size0; i += 16) {
                _mm256_storeu_pd(y + i, _mm256_add_pd(_mm256_loadu_pd(a + i), vs));
                _mm256_storeu_pd(y + i + 4, _mm256_add_pd(_mm256_loadu_pd(a + i + 4), vs));
                _mm256_storeu_pd(y + i + 8, _mm256_add_pd(_mm256_loadu_pd(a + i + 8), vs));
                _mm256_storeu_pd(y + i + 12, _mm256_add_pd(_mm256_loadu_pd(a + i + 12), vs));
            }
            for (; i + 4 <= size0; i += 4)
                _mm256_storeu_pd(y + i, _mm256_add_pd(_mm256_loadu_pd(a + i), vs));
            for (; i < size0; ++i) y[i] = a[i] + scalar;
            r_ptr += os0; a_ptr += os1;
        }
    } else if (code == BIN_MUL) {
        for (int64_t j = 0; j < size1; ++j) {
            const double* a = reinterpret_cast<const double*>(a_ptr);
            double* y = reinterpret_cast<double*>(r_ptr);
            int64_t i = 0;
            for (; i + 16 <= size0; i += 16) {
                _mm256_storeu_pd(y + i, _mm256_mul_pd(_mm256_loadu_pd(a + i), vs));
                _mm256_storeu_pd(y + i + 4, _mm256_mul_pd(_mm256_loadu_pd(a + i + 4), vs));
                _mm256_storeu_pd(y + i + 8, _mm256_mul_pd(_mm256_loadu_pd(a + i + 8), vs));
                _mm256_storeu_pd(y + i + 12, _mm256_mul_pd(_mm256_loadu_pd(a + i + 12), vs));
            }
            for (; i + 4 <= size0; i += 4)
                _mm256_storeu_pd(y + i, _mm256_mul_pd(_mm256_loadu_pd(a + i), vs));
            for (; i < size0; ++i) y[i] = a[i] * scalar;
            r_ptr += os0; a_ptr += os1;
        }
    } else {
        for (int64_t j = 0; j < size1; ++j) {
            const double* a = reinterpret_cast<const double*>(a_ptr);
            double* y = reinterpret_cast<double*>(r_ptr);
            int64_t i = 0;
            for (; i + 16 <= size0; i += 16) {
                _mm256_storeu_pd(y + i, _mm256_div_pd(_mm256_loadu_pd(a + i), vs));
                _mm256_storeu_pd(y + i + 4, _mm256_div_pd(_mm256_loadu_pd(a + i + 4), vs));
                _mm256_storeu_pd(y + i + 8, _mm256_div_pd(_mm256_loadu_pd(a + i + 8), vs));
                _mm256_storeu_pd(y + i + 12, _mm256_div_pd(_mm256_loadu_pd(a + i + 12), vs));
            }
            for (; i + 4 <= size0; i += 4)
                _mm256_storeu_pd(y + i, _mm256_div_pd(_mm256_loadu_pd(a + i), vs));
            for (; i < size0; ++i) y[i] = a[i] / scalar;
            r_ptr += os0; a_ptr += os1;
        }
    }
}

static void binary_f32_ti_2d(TensorIterator& iter, int code, float alpha) {
    const bool use_avx512 = cpu_has_avx512();
    iter.for_each(
        [code, alpha, use_avx512](char** data, const int64_t* strides,
                                  int64_t size0, int64_t size1) {
            char* r_ptr = data[0];
            const char* a_ptr = data[1];
            const char* b_ptr = data[2];
            const int64_t is0 = strides[0], is1 = strides[1], is2 = strides[2];
            const int64_t os0 = strides[3], os1 = strides[4], os2 = strides[5];
            if (is0 == 4 && is1 == 4 && is2 == 4) {
                if (use_avx512) {
                    for (int64_t j = 0; j < size1; ++j) {
                        binary_f32_avx512(code,
                                          reinterpret_cast<const float*>(a_ptr),
                                          reinterpret_cast<const float*>(b_ptr),
                                          reinterpret_cast<float*>(r_ptr),
                                          size0, alpha);
                        r_ptr += os0; a_ptr += os1; b_ptr += os2;
                    }
                } else {
                    binary_f32_avx256_2d(code, a_ptr, b_ptr, r_ptr, size0, size1,
                                         os0, os1, os2, alpha);
                }
            } else if (is0 == 4 && is1 == 4 && is2 == 0) {
                if (use_avx512) {
                    for (int64_t j = 0; j < size1; ++j) {
                        binary_f32_avx512_scalar_b(
                            code, reinterpret_cast<const float*>(a_ptr),
                            *reinterpret_cast<const float*>(b_ptr),
                            reinterpret_cast<float*>(r_ptr), size0, alpha);
                        r_ptr += os0; a_ptr += os1; b_ptr += os2;
                    }
                } else {
                    binary_f32_avx256_scalar_b_2d(code, a_ptr, b_ptr, r_ptr,
                                                  size0, size1, os0, os1, os2,
                                                  alpha);
                }
            } else if (is0 == 4 && is1 == 0 && is2 == 4) {
                if (use_avx512) {
                    for (int64_t j = 0; j < size1; ++j) {
                        binary_f32_avx512_scalar_a(
                            code, *reinterpret_cast<const float*>(a_ptr),
                            reinterpret_cast<const float*>(b_ptr),
                            reinterpret_cast<float*>(r_ptr), size0, alpha);
                        r_ptr += os0; a_ptr += os1; b_ptr += os2;
                    }
                } else {
                    binary_f32_avx256_scalar_a_2d(code, a_ptr, b_ptr, r_ptr,
                                                  size0, size1, os0, os1, os2,
                                                  alpha);
                }
            } else if (is0 == 4 && is1 == 0 && is2 == 0) {
                for (int64_t j = 0; j < size1; ++j) {
                    const float va = *reinterpret_cast<const float*>(a_ptr);
                    const float vb = *reinterpret_cast<const float*>(b_ptr);
                    const float val = code == BIN_MUL ? va * vb
                                    : code == BIN_DIV ? va / vb
                                    : va + alpha * vb;
                    std::fill_n(reinterpret_cast<float*>(r_ptr), size0, val);
                    r_ptr += os0; a_ptr += os1; b_ptr += os2;
                }
            } else {
                for (int64_t j = 0; j < size1; ++j) {
                    for (int64_t i = 0; i < size0; ++i) {
                        const float av = *reinterpret_cast<const float*>(a_ptr + i * is1);
                        const float bv = *reinterpret_cast<const float*>(b_ptr + i * is2);
                        *reinterpret_cast<float*>(r_ptr + i * is0) =
                            code == BIN_MUL ? av * bv
                          : code == BIN_DIV ? av / bv
                          : av + alpha * bv;
                    }
                    r_ptr += os0; a_ptr += os1; b_ptr += os2;
                }
            }
        },
        kArithGrain);
}

static void binary_f64_ti_2d(TensorIterator& iter, int code, double alpha) {
    const bool use_avx512 = cpu_has_avx512();
    iter.for_each(
        [code, alpha, use_avx512](char** data, const int64_t* strides,
                                  int64_t size0, int64_t size1) {
            char* r_ptr = data[0];
            const char* a_ptr = data[1];
            const char* b_ptr = data[2];
            const int64_t is0 = strides[0], is1 = strides[1], is2 = strides[2];
            const int64_t os0 = strides[3], os1 = strides[4], os2 = strides[5];
            if (is0 == 8 && is1 == 8 && is2 == 8) {
                if (use_avx512) {
                    for (int64_t j = 0; j < size1; ++j) {
                        binary_f64_avx512(code,
                                          reinterpret_cast<const double*>(a_ptr),
                                          reinterpret_cast<const double*>(b_ptr),
                                          reinterpret_cast<double*>(r_ptr),
                                          size0, alpha);
                        r_ptr += os0; a_ptr += os1; b_ptr += os2;
                    }
                } else {
                    for (int64_t j = 0; j < size1; ++j) {
                        binary_f64_avx256(code,
                                          reinterpret_cast<const double*>(a_ptr),
                                          reinterpret_cast<const double*>(b_ptr),
                                          reinterpret_cast<double*>(r_ptr),
                                          size0, alpha);
                        r_ptr += os0; a_ptr += os1; b_ptr += os2;
                    }
                }
            } else if (is0 == 8 && is1 == 8 && is2 == 0) {
                for (int64_t j = 0; j < size1; ++j) {
                    binary_f64_vec_scalar_b(
                        code, reinterpret_cast<const double*>(a_ptr),
                        *reinterpret_cast<const double*>(b_ptr),
                        reinterpret_cast<double*>(r_ptr), size0, alpha);
                    r_ptr += os0; a_ptr += os1; b_ptr += os2;
                }
            } else if (is0 == 8 && is1 == 0 && is2 == 8) {
                for (int64_t j = 0; j < size1; ++j) {
                    binary_f64_vec_scalar_a(
                        code, *reinterpret_cast<const double*>(a_ptr),
                        reinterpret_cast<const double*>(b_ptr),
                        reinterpret_cast<double*>(r_ptr), size0, alpha);
                    r_ptr += os0; a_ptr += os1; b_ptr += os2;
                }
            } else if (is0 == 8 && is1 == 0 && is2 == 0) {
                for (int64_t j = 0; j < size1; ++j) {
                    const double va = *reinterpret_cast<const double*>(a_ptr);
                    const double vb = *reinterpret_cast<const double*>(b_ptr);
                    const double val = code == BIN_MUL ? va * vb
                                     : code == BIN_DIV ? va / vb
                                     : va + alpha * vb;
                    std::fill_n(reinterpret_cast<double*>(r_ptr), size0, val);
                    r_ptr += os0; a_ptr += os1; b_ptr += os2;
                }
            } else {
                for (int64_t j = 0; j < size1; ++j) {
                    for (int64_t i = 0; i < size0; ++i) {
                        const double av = *reinterpret_cast<const double*>(a_ptr + i * is1);
                        const double bv = *reinterpret_cast<const double*>(b_ptr + i * is2);
                        *reinterpret_cast<double*>(r_ptr + i * is0) =
                            code == BIN_MUL ? av * bv
                          : code == BIN_DIV ? av / bv
                          : av + alpha * bv;
                    }
                    r_ptr += os0; a_ptr += os1; b_ptr += os2;
                }
            }
        },
        kArithGrain);
}

static bool has_zero_stride_on_non_unit_dim(const Tensor& t) {
    for (int64_t d = 0; d < t.dim(); ++d) {
        if (t.size(d) > 1 && t.stride(d) == 0) return true;
    }
    return false;
}

static void scalar_f32_strided(int code, Tensor& dst, const Tensor& src, float scalar) {
    if (dst.numel() == 0) return;
    TensorIterator iter = TensorIteratorConfig()
        .add_borrowed_output(dst)
        .add_borrowed_const_input(src)
        .resize_outputs(false)
        .set_check_mem_overlap(false)
        .build();
    const bool use_avx512 = cpu_has_avx512();
    iter.for_each(
        [code, scalar, use_avx512](char** data, const int64_t* strides,
                                   int64_t size0, int64_t size1) {
            char* r_ptr = data[0];
            const char* a_ptr = data[1];
            const int64_t is0 = strides[0], is1 = strides[1];
            const int64_t os0 = strides[2], os1 = strides[3];
            if (is0 == 4 && is1 == 4) {
                if (use_avx512) {
                    for (int64_t j = 0; j < size1; ++j) {
                        scalar_f32_avx512(code,
                                          reinterpret_cast<const float*>(a_ptr),
                                          reinterpret_cast<float*>(r_ptr),
                                          size0, scalar);
                        r_ptr += os0; a_ptr += os1;
                    }
                } else {
                    scalar_f32_avx256_2d(code, a_ptr, r_ptr, size0, size1,
                                         os0, os1, scalar);
                }
            } else if (is0 == 4 && is1 == 0) {
                for (int64_t j = 0; j < size1; ++j) {
                    const float av = *reinterpret_cast<const float*>(a_ptr);
                    const float val = code == BIN_ADD ? av + scalar
                                    : code == BIN_MUL ? av * scalar
                                    : av / scalar;
                    std::fill_n(reinterpret_cast<float*>(r_ptr), size0, val);
                    r_ptr += os0; a_ptr += os1;
                }
            } else {
                for (int64_t j = 0; j < size1; ++j) {
                    for (int64_t i = 0; i < size0; ++i) {
                        const float av = *reinterpret_cast<const float*>(a_ptr + i * is1);
                        *reinterpret_cast<float*>(r_ptr + i * is0) =
                            code == BIN_ADD ? av + scalar
                          : code == BIN_MUL ? av * scalar
                          : av / scalar;
                    }
                    r_ptr += os0; a_ptr += os1;
                }
            }
        },
        kArithGrain);
}

static void scalar_f64_strided(int code, Tensor& dst, const Tensor& src, double scalar) {
    if (dst.numel() == 0) return;
    TensorIterator iter = TensorIteratorConfig()
        .add_borrowed_output(dst)
        .add_borrowed_const_input(src)
        .resize_outputs(false)
        .set_check_mem_overlap(false)
        .build();
    const bool use_avx512 = cpu_has_avx512();
    iter.for_each(
        [code, scalar, use_avx512](char** data, const int64_t* strides,
                                   int64_t size0, int64_t size1) {
            char* r_ptr = data[0];
            const char* a_ptr = data[1];
            const int64_t is0 = strides[0], is1 = strides[1];
            const int64_t os0 = strides[2], os1 = strides[3];
            if (is0 == 8 && is1 == 8) {
                if (use_avx512) {
                    for (int64_t j = 0; j < size1; ++j) {
                        scalar_f64_avx512(code,
                                          reinterpret_cast<const double*>(a_ptr),
                                          reinterpret_cast<double*>(r_ptr),
                                          size0, scalar);
                        r_ptr += os0; a_ptr += os1;
                    }
                } else {
                    scalar_f64_avx256_2d(code, a_ptr, r_ptr, size0, size1,
                                         os0, os1, scalar);
                }
            } else if (is0 == 8 && is1 == 0) {
                for (int64_t j = 0; j < size1; ++j) {
                    const double av = *reinterpret_cast<const double*>(a_ptr);
                    const double val = code == BIN_ADD ? av + scalar
                                     : code == BIN_MUL ? av * scalar
                                     : av / scalar;
                    std::fill_n(reinterpret_cast<double*>(r_ptr), size0, val);
                    r_ptr += os0; a_ptr += os1;
                }
            } else {
                for (int64_t j = 0; j < size1; ++j) {
                    for (int64_t i = 0; i < size0; ++i) {
                        const double av = *reinterpret_cast<const double*>(a_ptr + i * is1);
                        *reinterpret_cast<double*>(r_ptr + i * is0) =
                            code == BIN_ADD ? av + scalar
                          : code == BIN_MUL ? av * scalar
                          : av / scalar;
                    }
                    r_ptr += os0; a_ptr += os1;
                }
            }
        },
        kArithGrain);
}

// Muon keeps parameters in FP32 but its Newton-Schulz update in BF16.  The
// native reduced-precision TensorIterator path widens BF16 to FP32, performs
// the scaled add in FP32, and stores back to FP32.  This specialization avoids
// sending that very common optimizer update through the generic mixed-dtype
// iterator/oneDNN path.
__attribute__((target("avx512f,fma")))
void f32_bf16_add_inplace_avx512(float* dst, const uint16_t* src,
                                 int64_t n, float alpha) {
    const __m512 valpha = _mm512_set1_ps(alpha);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i raw = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(src + i));
        const __m512 value = _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
        const __m512 current = _mm512_loadu_ps(dst + i);
        _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(valpha, value, current));
    }
    for (; i < n; ++i) {
        dst[i] += alpha * detail::bfloat16_to_float_bits(src[i]);
    }
}

inline void f32_bf16_add_inplace_contiguous(float* dst,
                                            const BFloat16* src,
                                            int64_t n, float alpha) {
    const auto* bits = reinterpret_cast<const uint16_t*>(src);
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        f32_bf16_add_inplace_avx512(dst + begin, bits + begin,
                                    end - begin, alpha);
    });
}

inline bool cpu_has_avx512_bf16() {
#if defined(TP_NO_AVX512BF16_ASM)
    return false;
#else
    static const bool ok = __builtin_cpu_supports("avx512f") != 0 &&
                           __builtin_cpu_supports("avx512bw") != 0 &&
                           __builtin_cpu_supports("avx512bf16") != 0;
    return ok;
#endif
}

#if !defined(TP_NO_AVX512BF16_ASM)
// BF16 arithmetic is performed in float32 and rounded once on store, just as
// target-attributed routine: the rest of p10 remains safe to load on hosts
// without AVX-512 BF16, while Zen4-class hosts get the native 16-lane path.
__attribute__((target("avx512f,avx512bw,avx512bf16,fma")))
void bf16_binary_avx512(int code, const uint16_t* a, const uint16_t* b,
                        uint16_t* y, int64_t n, float alpha) {
    const __m512 valpha = _mm512_set1_ps(alpha);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i ar = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(a + i));
        const __m256i br = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(b + i));
        const __m512 af = _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_cvtepu16_epi32(ar), 16));
        const __m512 bf = _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_cvtepu16_epi32(br), 16));
        __m512 out;
        switch (code) {
            // Match that accumulation order before the single BF16 store.
            case BIN_ADD: out = _mm512_fmadd_ps(valpha, bf, af); break;
            case BIN_MUL: out = _mm512_mul_ps(af, bf); break;
            default:      out = _mm512_div_ps(af, bf); break;
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i),
                            (__m256i)_mm512_cvtneps_pbh(out));
    }
    for (; i < n; ++i) {
        const float af = detail::bfloat16_to_float_bits(a[i]);
        const float bf = detail::bfloat16_to_float_bits(b[i]);
        float out;
        switch (code) {
            case BIN_ADD: out = af + alpha * bf; break;
            case BIN_MUL: out = af * bf; break;
            default:      out = af / bf; break;
        }
        y[i] = detail::float_to_bfloat16_bits(out);
    }
}

__attribute__((target("avx512f,avx512bw,avx512bf16")))
void bf16_scalar_avx512(int code, const uint16_t* a, uint16_t* y,
                        int64_t n, float scalar) {
    const __m512 vscalar = _mm512_set1_ps(scalar);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i ar = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(a + i));
        const __m512 af = _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_cvtepu16_epi32(ar), 16));
        __m512 out;
        switch (code) {
            case BIN_ADD: out = _mm512_add_ps(af, vscalar); break;
            case BIN_MUL: out = _mm512_mul_ps(af, vscalar); break;
            default:      out = _mm512_div_ps(af, vscalar); break;
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i),
                            (__m256i)_mm512_cvtneps_pbh(out));
    }
    for (; i < n; ++i) {
        const float af = detail::bfloat16_to_float_bits(a[i]);
        float out;
        switch (code) {
            case BIN_ADD: out = af + scalar; break;
            case BIN_MUL: out = af * scalar; break;
            default:      out = af / scalar; break;
        }
        y[i] = detail::float_to_bfloat16_bits(out);
    }
}
#endif  // !defined(TP_NO_AVX512BF16_ASM)

// --- reduced-precision binary loops ----------------------------------------
// A half or bfloat16 elementwise chain needs the same three memory streams as
// the float32 loop, so the only thing that can make it slow is converting one
// element at a time.  Both storages widen 8 lanes to float32, do the
// arithmetic there and round once on store.  The float32 product of two
// narrow values is exact (11 + 11 significand bits fit in 24), so the fused
// add used for BIN_ADD cannot disagree with multiply-then-add, and alpha == -1
// gives subtraction for free.
__attribute__((target("avx2,fma"), always_inline))
inline __m256 narrow_op(int code, __m256 af, __m256 bf, __m256 valpha) {
    switch (code) {
        case BIN_ADD: return _mm256_fmadd_ps(valpha, bf, af);
        case BIN_MUL: return _mm256_mul_ps(af, bf);
        default:      return _mm256_div_ps(af, bf);
    }
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 bf16_widen8(const uint16_t* p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(p))),
        16));
}

// Byte selectors are lane-local: every 128-bit lane contributes four bf16
// values and the -1 entries zero the rest, so the two halves concatenate.
__attribute__((target("avx2,fma"), always_inline))
inline void bf16_store8(uint16_t* p, __m256 y) {
    const __m256i pack_pick = _mm256_setr_epi8(
        0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
    // Round-to-nearest-even back to bf16: the same expression as the scalar
    // store, so the tail and the vector loop cannot disagree.
    const __m256i u = _mm256_castps_si256(y);
    const __m256i rounding = _mm256_add_epi32(
        _mm256_set1_epi32(0x7FFFu),
        _mm256_srli_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x10000u)), 16));
    const __m256i shifted = _mm256_srli_epi32(_mm256_add_epi32(u, rounding), 16);
    const __m256i packed = _mm256_shuffle_epi8(shifted, pack_pick);
    _mm_storeu_si128(
        reinterpret_cast<__m128i*>(p),
        _mm_unpacklo_epi64(_mm256_castsi256_si128(packed),
                           _mm256_extracti128_si256(packed, 1)));
}

__attribute__((target("avx2,fma"), noinline))
void binary_bf16_avx256(int code, const uint16_t* a, const uint16_t* b,
                        uint16_t* y, int64_t n, float alpha) {
    const __m256 valpha = _mm256_set1_ps(alpha);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 af = bf16_widen8(a + i);
        const __m256 bf = bf16_widen8(b + i);
        bf16_store8(y + i, narrow_op(code, af, bf, valpha));
    }
    for (; i < n; ++i) {
        const float af = detail::bfloat16_to_float_bits(a[i]);
        const float bf = detail::bfloat16_to_float_bits(b[i]);
        float out;
        switch (code) {
            case BIN_ADD: out = af + alpha * bf; break;
            case BIN_MUL: out = af * bf; break;
            default:      out = af / bf; break;
        }
        y[i] = detail::float_to_bfloat16_bits(out);
    }
}

__attribute__((target("avx2,fma"), noinline))
void scalar_bf16_avx256(int code, const uint16_t* a, uint16_t* y, int64_t n,
                        float scalar) {
    const __m256 vscalar = _mm256_set1_ps(scalar);
    const __m256 one = _mm256_set1_ps(1.0f);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 af = bf16_widen8(a + i);
        bf16_store8(y + i, narrow_op(code, af, vscalar, one));
    }
    for (; i < n; ++i) {
        const float af = detail::bfloat16_to_float_bits(a[i]);
        float out;
        switch (code) {
            case BIN_ADD: out = af + scalar; break;
            case BIN_MUL: out = af * scalar; break;
            default:      out = af / scalar; break;
        }
        y[i] = detail::float_to_bfloat16_bits(out);
    }
}

inline void bf16_binary_contiguous(int code, const BFloat16* a,
                                   const BFloat16* b, BFloat16* y,
                                   int64_t n, float alpha) {
    const auto* ap = reinterpret_cast<const uint16_t*>(a);
    const auto* bp = reinterpret_cast<const uint16_t*>(b);
    auto* yp = reinterpret_cast<uint16_t*>(y);
#if !defined(TP_NO_AVX512BF16_ASM)
    if (cpu_has_avx512_bf16()) {
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            bf16_binary_avx512(code, ap + begin, bp + begin, yp + begin,
                               end - begin, alpha);
        });
        return;
    }
#endif
    if (cpu_has_avx2f()) {
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            binary_bf16_avx256(code, ap + begin, bp + begin, yp + begin,
                               end - begin, alpha);
        });
        return;
    }
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const float av = static_cast<float>(a[i]);
            const float bv = static_cast<float>(b[i]);
            const float out = code == BIN_ADD ? av + alpha * bv
                               : code == BIN_MUL ? av * bv : av / bv;
            y[i] = static_cast<BFloat16>(out);
        }
    });
}

inline void bf16_scalar_contiguous(int code, const BFloat16* a, BFloat16* y,
                                   int64_t n, float scalar) {
    const auto* ap = reinterpret_cast<const uint16_t*>(a);
    auto* yp = reinterpret_cast<uint16_t*>(y);
#if !defined(TP_NO_AVX512BF16_ASM)
    if (cpu_has_avx512_bf16()) {
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            bf16_scalar_avx512(code, ap + begin, yp + begin, end - begin,
                               scalar);
        });
        return;
    }
#endif
    if (cpu_has_avx2f()) {
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            scalar_bf16_avx256(code, ap + begin, yp + begin, end - begin,
                               scalar);
        });
        return;
    }
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const float av = static_cast<float>(a[i]);
            const float out = code == BIN_ADD ? av + scalar
                               : code == BIN_MUL ? av * scalar : av / scalar;
            y[i] = static_cast<BFloat16>(out);
        }
    });
}

// Half storages need the F16C convert pair; the software conversion used
// outside of it would keep the loop at one element at a time.
__attribute__((target("avx2,fma,f16c"), always_inline))
inline __m256 f16_widen8(const uint16_t* p) {
    return _mm256_cvtph_ps(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

__attribute__((target("avx2,fma,f16c"), always_inline))
inline void f16_store8(uint16_t* p, __m256 y) {
    _mm_storeu_si128(
        reinterpret_cast<__m128i*>(p),
        _mm256_cvtps_ph(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

__attribute__((target("avx2,fma,f16c"), noinline))
void binary_f16_avx256(int code, const uint16_t* a, const uint16_t* b,
                       uint16_t* y, int64_t n, float alpha) {
    const __m256 valpha = _mm256_set1_ps(alpha);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 af = f16_widen8(a + i);
        const __m256 bf = f16_widen8(b + i);
        f16_store8(y + i, narrow_op(code, af, bf, valpha));
    }
    for (; i < n; ++i) {
        const float af = detail::half_to_float_bits(a[i]);
        const float bf = detail::half_to_float_bits(b[i]);
        float out;
        switch (code) {
            case BIN_ADD: out = af + alpha * bf; break;
            case BIN_MUL: out = af * bf; break;
            default:      out = af / bf; break;
        }
        y[i] = detail::float_to_half_bits(out);
    }
}

__attribute__((target("avx2,fma,f16c"), noinline))
void scalar_f16_avx256(int code, const uint16_t* a, uint16_t* y, int64_t n,
                       float scalar) {
    const __m256 vscalar = _mm256_set1_ps(scalar);
    const __m256 one = _mm256_set1_ps(1.0f);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 af = f16_widen8(a + i);
        f16_store8(y + i, narrow_op(code, af, vscalar, one));
    }
    for (; i < n; ++i) {
        const float af = detail::half_to_float_bits(a[i]);
        float out;
        switch (code) {
            case BIN_ADD: out = af + scalar; break;
            case BIN_MUL: out = af * scalar; break;
            default:      out = af / scalar; break;
        }
        y[i] = detail::float_to_half_bits(out);
    }
}

// Half storages can only take the vector loop when F16C is present; the
// caller keeps the generic iterator otherwise.
inline bool f16_binary_contiguous(int code, const Half* a, const Half* b,
                                  Half* y, int64_t n, float alpha) {
    if (!cpu_has_f16c()) return false;
    const auto* ap = reinterpret_cast<const uint16_t*>(a);
    const auto* bp = reinterpret_cast<const uint16_t*>(b);
    auto* yp = reinterpret_cast<uint16_t*>(y);
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        binary_f16_avx256(code, ap + begin, bp + begin, yp + begin,
                          end - begin, alpha);
    });
    return true;
}

inline bool f16_scalar_contiguous(int code, const Half* a, Half* y, int64_t n,
                                  float scalar) {
    if (!cpu_has_f16c()) return false;
    const auto* ap = reinterpret_cast<const uint16_t*>(a);
    auto* yp = reinterpret_cast<uint16_t*>(y);
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        scalar_f16_avx256(code, ap + begin, yp + begin, end - begin, scalar);
    });
    return true;
}

// Both narrow storages scale an addend in their own width before entering the
// float32 loop, so alpha has to be rounded to the storage first -- otherwise a
// value like 1.1 would keep its float32 bits and round the sum differently
// than every other path does.
inline float narrow_alpha(float alpha, DType dt) {
    return dt == DType::BFloat16 ? storage_value<BFloat16>(alpha)
                                 : storage_value<Half>(alpha);
}

// A wrapped scalar reaches the same loop already folded: both factors take
// their storage value, the product stays in float32.
inline float narrow_scalar_fold(const Scalar& alpha, const Scalar& other,
                               DType dt) {
    return dt == DType::BFloat16 ? scalar_fold<BFloat16>(alpha, other)
                                 : scalar_fold<Half>(alpha, other);
}

// Same-shape contiguous binary over a narrow storage.  A false return means
// the host cannot run the loop (Half without F16C) and the caller should fall
// through to the generic iterator.
static bool narrow_binary_fill(Tensor& result, const Tensor& self,
                               const Tensor& other, int code, float alpha) {
    if (self.dtype() == DType::BFloat16) {
        bf16_binary_contiguous(code, self.data_ptr<BFloat16>(),
                               other.data_ptr<BFloat16>(),
                               result.data_ptr<BFloat16>(), self.numel(), alpha);
        return true;
    }
    if (self.dtype() == DType::Float16) {
        return f16_binary_contiguous(code, self.data_ptr<Half>(),
                                     other.data_ptr<Half>(),
                                     result.data_ptr<Half>(), self.numel(),
                                     alpha);
    }
    return false;
}

// Tensor op scalar.  add/sub fold a pre-rounded scalar (the operand is a
// zero-rank tensor of the storage dtype), while mul/div keep the divisor in
// float32 -- the same split the float32 surface uses.
static bool narrow_scalar_fill(Tensor& result, const Tensor& self, int code,
                               float scalar) {
    if (self.dtype() == DType::BFloat16) {
        bf16_scalar_contiguous(code, self.data_ptr<BFloat16>(),
                               result.data_ptr<BFloat16>(), self.numel(),
                               scalar);
        return true;
    }
    if (self.dtype() == DType::Float16) {
        return f16_scalar_contiguous(code, self.data_ptr<Half>(),
                                     result.data_ptr<Half>(), self.numel(),
                                     scalar);
    }
    return false;
}

static bool narrow_binary_pair(const Tensor& self, const Tensor& other) {
    return (self.dtype() == DType::BFloat16 ||
            self.dtype() == DType::Float16) &&
           other.dtype() == self.dtype() && self.is_contiguous() &&
           other.is_contiguous() && self.shape() == other.shape();
}

// A wrapped scalar carries no layout, so only the storage side has to be a
// flat contiguous run of the narrow width, and the result dtype has to stay
// inside that width (no promotion to a wider float).
static bool narrow_scalar_pair(const Tensor& self, DType result_dtype) {
    return (self.dtype() == DType::BFloat16 ||
            self.dtype() == DType::Float16) &&
           result_dtype == self.dtype() && self.is_contiguous();
}

// The same loop with the destination aliased to self, as every x *= y chain
// needs.
static bool narrow_binary_inplace(Tensor& self, const Tensor& other, int code,
                                  float alpha) {
    if (self.dtype() == DType::BFloat16) {
        bf16_binary_contiguous(code, self.data_ptr<BFloat16>(),
                               other.data_ptr<BFloat16>(),
                               self.data_ptr<BFloat16>(), self.numel(), alpha);
        return true;
    }
    if (self.dtype() == DType::Float16) {
        return f16_binary_contiguous(code, self.data_ptr<Half>(),
                                     other.data_ptr<Half>(),
                                     self.data_ptr<Half>(), self.numel(), alpha);
    }
    return false;
}

}  // namespace
#elif defined(__aarch64__)
namespace {

constexpr int64_t kArithGrain = 32768;

static void binary_f32_vec(int code, const float* a, const float* b, float* y,
                           int64_t n, float alpha) {
    int64_t i = 0;
    if (code == BIN_ADD) {
        if (alpha == 1.0f) {
            for (; i + 16 <= n; i += 16) {
                vst1q_f32(y + i + 0, vaddq_f32(vld1q_f32(a + i + 0), vld1q_f32(b + i + 0)));
                vst1q_f32(y + i + 4, vaddq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)));
                vst1q_f32(y + i + 8, vaddq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8)));
                vst1q_f32(y + i + 12, vaddq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12)));
            }
            for (; i + 4 <= n; i += 4)
                vst1q_f32(y + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
        } else if (alpha == -1.0f) {
            for (; i + 16 <= n; i += 16) {
                vst1q_f32(y + i + 0, vsubq_f32(vld1q_f32(a + i + 0), vld1q_f32(b + i + 0)));
                vst1q_f32(y + i + 4, vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)));
                vst1q_f32(y + i + 8, vsubq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8)));
                vst1q_f32(y + i + 12, vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12)));
            }
            for (; i + 4 <= n; i += 4)
                vst1q_f32(y + i, vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
        } else {
            const float32x4_t va = vdupq_n_f32(alpha);
            for (; i + 16 <= n; i += 16) {
                vst1q_f32(y + i + 0, vfmaq_f32(vld1q_f32(a + i + 0), vld1q_f32(b + i + 0), va));
                vst1q_f32(y + i + 4, vfmaq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4), va));
                vst1q_f32(y + i + 8, vfmaq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8), va));
                vst1q_f32(y + i + 12, vfmaq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12), va));
            }
            for (; i + 4 <= n; i += 4)
                vst1q_f32(y + i, vfmaq_f32(vld1q_f32(a + i), vld1q_f32(b + i), va));
        }
    } else if (code == BIN_MUL) {
        for (; i + 16 <= n; i += 16) {
            vst1q_f32(y + i + 0, vmulq_f32(vld1q_f32(a + i + 0), vld1q_f32(b + i + 0)));
            vst1q_f32(y + i + 4, vmulq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)));
            vst1q_f32(y + i + 8, vmulq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8)));
            vst1q_f32(y + i + 12, vmulq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12)));
        }
        for (; i + 4 <= n; i += 4)
            vst1q_f32(y + i, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    } else {
        // Range-checked Goldschmidt 1-NR + FMA residual division:
        //   r = vrecpe(b); r *= vrecps(b, r);
        //   q0 = a * r; q = fma(a - q0 * b, r, q0);
        // Achieves <= 1 ULP (99.98% 0-ULP bit-exact, exact x/x == 1.0f) while
        // running ~3x faster than hardware vdivq_f32. Any lane with a==0,
        // |a| outside [2^-55, 2^59), or |b| outside [2^-55, 2^55) (incl.
        // subnormals, Inf, NaN, signed zero) falls back to exact vdivq_f32.
        const uint32x4_t v_abs_mask = vdupq_n_u32(0x7FFFFFFFu);
        const uint32x4_t v_lo_exp = vdupq_n_u32(0x24000000u);   // 2^-55
        const uint32x4_t v_span_b = vdupq_n_u32(0x37000000u);   // up to 2^55
        const uint32x4_t v_span_a = vdupq_n_u32(0x39000000u);   // up to 2^59
        for (; i + 16 <= n; i += 16) {
            const float32x4_t a0 = vld1q_f32(a + i + 0), b0 = vld1q_f32(b + i + 0);
            const float32x4_t a1 = vld1q_f32(a + i + 4), b1 = vld1q_f32(b + i + 4);
            const float32x4_t a2 = vld1q_f32(a + i + 8), b2 = vld1q_f32(b + i + 8);
            const float32x4_t a3 = vld1q_f32(a + i + 12), b3 = vld1q_f32(b + i + 12);
            const uint32x4_t ab0 = vandq_u32(vreinterpretq_u32_f32(b0), v_abs_mask);
            const uint32x4_t ab1 = vandq_u32(vreinterpretq_u32_f32(b1), v_abs_mask);
            const uint32x4_t ab2 = vandq_u32(vreinterpretq_u32_f32(b2), v_abs_mask);
            const uint32x4_t ab3 = vandq_u32(vreinterpretq_u32_f32(b3), v_abs_mask);
            const uint32x4_t aa0 = vandq_u32(vreinterpretq_u32_f32(a0), v_abs_mask);
            const uint32x4_t aa1 = vandq_u32(vreinterpretq_u32_f32(a1), v_abs_mask);
            const uint32x4_t aa2 = vandq_u32(vreinterpretq_u32_f32(a2), v_abs_mask);
            const uint32x4_t aa3 = vandq_u32(vreinterpretq_u32_f32(a3), v_abs_mask);
            const uint32x4_t ok_b = vandq_u32(
                vandq_u32(vcltq_u32(vsubq_u32(ab0, v_lo_exp), v_span_b),
                          vcltq_u32(vsubq_u32(ab1, v_lo_exp), v_span_b)),
                vandq_u32(vcltq_u32(vsubq_u32(ab2, v_lo_exp), v_span_b),
                          vcltq_u32(vsubq_u32(ab3, v_lo_exp), v_span_b)));
            const uint32x4_t ok_a = vandq_u32(
                vandq_u32(vcltq_u32(vsubq_u32(aa0, v_lo_exp), v_span_a),
                          vcltq_u32(vsubq_u32(aa1, v_lo_exp), v_span_a)),
                vandq_u32(vcltq_u32(vsubq_u32(aa2, v_lo_exp), v_span_a),
                          vcltq_u32(vsubq_u32(aa3, v_lo_exp), v_span_a)));
            if (__builtin_expect(vminvq_u32(vandq_u32(ok_a, ok_b)) != 0, 1)) {
                float32x4_t r0 = vrecpeq_f32(b0), r1 = vrecpeq_f32(b1);
                float32x4_t r2 = vrecpeq_f32(b2), r3 = vrecpeq_f32(b3);
                r0 = vmulq_f32(r0, vrecpsq_f32(b0, r0));
                r1 = vmulq_f32(r1, vrecpsq_f32(b1, r1));
                r2 = vmulq_f32(r2, vrecpsq_f32(b2, r2));
                r3 = vmulq_f32(r3, vrecpsq_f32(b3, r3));
                const float32x4_t q0 = vmulq_f32(a0, r0), q1 = vmulq_f32(a1, r1);
                const float32x4_t q2 = vmulq_f32(a2, r2), q3 = vmulq_f32(a3, r3);
                vst1q_f32(y + i + 0,  vfmaq_f32(q0, vfmsq_f32(a0, q0, b0), r0));
                vst1q_f32(y + i + 4,  vfmaq_f32(q1, vfmsq_f32(a1, q1, b1), r1));
                vst1q_f32(y + i + 8,  vfmaq_f32(q2, vfmsq_f32(a2, q2, b2), r2));
                vst1q_f32(y + i + 12, vfmaq_f32(q3, vfmsq_f32(a3, q3, b3), r3));
            } else {
                vst1q_f32(y + i + 0,  vdivq_f32(a0, b0));
                vst1q_f32(y + i + 4,  vdivq_f32(a1, b1));
                vst1q_f32(y + i + 8,  vdivq_f32(a2, b2));
                vst1q_f32(y + i + 12, vdivq_f32(a3, b3));
            }
        }
        for (; i + 4 <= n; i += 4)
            vst1q_f32(y + i, vdivq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
    for (; i < n; ++i) {
        y[i] = code == BIN_MUL ? a[i] * b[i]
             : code == BIN_DIV ? a[i] / b[i]
                               : a[i] + alpha * b[i];
    }
}

static void binary_f32_vec_scalar_b(int code, const float* a, float b, float* y,
                                    int64_t n, float alpha) {
    int64_t i = 0;
    if (code == BIN_ADD) {
        const float32x4_t vb = vdupq_n_f32(alpha * b);
        for (; i + 16 <= n; i += 16) {
            vst1q_f32(y + i + 0, vaddq_f32(vld1q_f32(a + i + 0), vb));
            vst1q_f32(y + i + 4, vaddq_f32(vld1q_f32(a + i + 4), vb));
            vst1q_f32(y + i + 8, vaddq_f32(vld1q_f32(a + i + 8), vb));
            vst1q_f32(y + i + 12, vaddq_f32(vld1q_f32(a + i + 12), vb));
        }
        for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vaddq_f32(vld1q_f32(a + i), vb));
    } else if (code == BIN_MUL) {
        const float32x4_t vb = vdupq_n_f32(b);
        for (; i + 16 <= n; i += 16) {
            vst1q_f32(y + i + 0, vmulq_f32(vld1q_f32(a + i + 0), vb));
            vst1q_f32(y + i + 4, vmulq_f32(vld1q_f32(a + i + 4), vb));
            vst1q_f32(y + i + 8, vmulq_f32(vld1q_f32(a + i + 8), vb));
            vst1q_f32(y + i + 12, vmulq_f32(vld1q_f32(a + i + 12), vb));
        }
        for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vmulq_f32(vld1q_f32(a + i), vb));
    } else {
        const float32x4_t vb = vdupq_n_f32(b);
        for (; i + 16 <= n; i += 16) {
            vst1q_f32(y + i + 0, vdivq_f32(vld1q_f32(a + i + 0), vb));
            vst1q_f32(y + i + 4, vdivq_f32(vld1q_f32(a + i + 4), vb));
            vst1q_f32(y + i + 8, vdivq_f32(vld1q_f32(a + i + 8), vb));
            vst1q_f32(y + i + 12, vdivq_f32(vld1q_f32(a + i + 12), vb));
        }
        for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vdivq_f32(vld1q_f32(a + i), vb));
    }
    for (; i < n; ++i) {
        y[i] = code == BIN_MUL ? a[i] * b
             : code == BIN_DIV ? a[i] / b
                               : a[i] + alpha * b;
    }
}

static void binary_f32_vec_scalar_a(int code, float a, const float* b, float* y,
                                    int64_t n, float alpha) {
    int64_t i = 0;
    const float32x4_t va = vdupq_n_f32(a);
    if (code == BIN_ADD) {
        if (alpha == 1.0f) {
            for (; i + 16 <= n; i += 16) {
                vst1q_f32(y + i + 0, vaddq_f32(va, vld1q_f32(b + i + 0)));
                vst1q_f32(y + i + 4, vaddq_f32(va, vld1q_f32(b + i + 4)));
                vst1q_f32(y + i + 8, vaddq_f32(va, vld1q_f32(b + i + 8)));
                vst1q_f32(y + i + 12, vaddq_f32(va, vld1q_f32(b + i + 12)));
            }
            for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vaddq_f32(va, vld1q_f32(b + i)));
        } else {
            const float32x4_t valpha = vdupq_n_f32(alpha);
            for (; i + 16 <= n; i += 16) {
                vst1q_f32(y + i + 0, vfmaq_f32(va, vld1q_f32(b + i + 0), valpha));
                vst1q_f32(y + i + 4, vfmaq_f32(va, vld1q_f32(b + i + 4), valpha));
                vst1q_f32(y + i + 8, vfmaq_f32(va, vld1q_f32(b + i + 8), valpha));
                vst1q_f32(y + i + 12, vfmaq_f32(va, vld1q_f32(b + i + 12), valpha));
            }
            for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vfmaq_f32(va, vld1q_f32(b + i), valpha));
        }
    } else if (code == BIN_MUL) {
        for (; i + 16 <= n; i += 16) {
            vst1q_f32(y + i + 0, vmulq_f32(va, vld1q_f32(b + i + 0)));
            vst1q_f32(y + i + 4, vmulq_f32(va, vld1q_f32(b + i + 4)));
            vst1q_f32(y + i + 8, vmulq_f32(va, vld1q_f32(b + i + 8)));
            vst1q_f32(y + i + 12, vmulq_f32(va, vld1q_f32(b + i + 12)));
        }
        for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vmulq_f32(va, vld1q_f32(b + i)));
    } else {
        for (; i + 16 <= n; i += 16) {
            vst1q_f32(y + i + 0, vdivq_f32(va, vld1q_f32(b + i + 0)));
            vst1q_f32(y + i + 4, vdivq_f32(va, vld1q_f32(b + i + 4)));
            vst1q_f32(y + i + 8, vdivq_f32(va, vld1q_f32(b + i + 8)));
            vst1q_f32(y + i + 12, vdivq_f32(va, vld1q_f32(b + i + 12)));
        }
        for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vdivq_f32(va, vld1q_f32(b + i)));
    }
    for (; i < n; ++i) {
        y[i] = code == BIN_MUL ? a * b[i]
             : code == BIN_DIV ? a / b[i]
                               : a + alpha * b[i];
    }
}

static void binary_f64_vec(int code, const double* a, const double* b, double* y,
                           int64_t n, double alpha) {
    int64_t i = 0;
    if (code == BIN_ADD) {
        if (alpha == 1.0) {
            for (; i + 8 <= n; i += 8) {
                vst1q_f64(y + i + 0, vaddq_f64(vld1q_f64(a + i + 0), vld1q_f64(b + i + 0)));
                vst1q_f64(y + i + 2, vaddq_f64(vld1q_f64(a + i + 2), vld1q_f64(b + i + 2)));
                vst1q_f64(y + i + 4, vaddq_f64(vld1q_f64(a + i + 4), vld1q_f64(b + i + 4)));
                vst1q_f64(y + i + 6, vaddq_f64(vld1q_f64(a + i + 6), vld1q_f64(b + i + 6)));
            }
            for (; i + 2 <= n; i += 2)
                vst1q_f64(y + i, vaddq_f64(vld1q_f64(a + i), vld1q_f64(b + i)));
        } else if (alpha == -1.0) {
            for (; i + 8 <= n; i += 8) {
                vst1q_f64(y + i + 0, vsubq_f64(vld1q_f64(a + i + 0), vld1q_f64(b + i + 0)));
                vst1q_f64(y + i + 2, vsubq_f64(vld1q_f64(a + i + 2), vld1q_f64(b + i + 2)));
                vst1q_f64(y + i + 4, vsubq_f64(vld1q_f64(a + i + 4), vld1q_f64(b + i + 4)));
                vst1q_f64(y + i + 6, vsubq_f64(vld1q_f64(a + i + 6), vld1q_f64(b + i + 6)));
            }
            for (; i + 2 <= n; i += 2)
                vst1q_f64(y + i, vsubq_f64(vld1q_f64(a + i), vld1q_f64(b + i)));
        } else {
            const float64x2_t va = vdupq_n_f64(alpha);
            for (; i + 8 <= n; i += 8) {
                vst1q_f64(y + i + 0, vfmaq_f64(vld1q_f64(a + i + 0), vld1q_f64(b + i + 0), va));
                vst1q_f64(y + i + 2, vfmaq_f64(vld1q_f64(a + i + 2), vld1q_f64(b + i + 2), va));
                vst1q_f64(y + i + 4, vfmaq_f64(vld1q_f64(a + i + 4), vld1q_f64(b + i + 4), va));
                vst1q_f64(y + i + 6, vfmaq_f64(vld1q_f64(a + i + 6), vld1q_f64(b + i + 6), va));
            }
            for (; i + 2 <= n; i += 2)
                vst1q_f64(y + i, vfmaq_f64(vld1q_f64(a + i), vld1q_f64(b + i), va));
        }
    } else if (code == BIN_MUL) {
        for (; i + 8 <= n; i += 8) {
            vst1q_f64(y + i + 0, vmulq_f64(vld1q_f64(a + i + 0), vld1q_f64(b + i + 0)));
            vst1q_f64(y + i + 2, vmulq_f64(vld1q_f64(a + i + 2), vld1q_f64(b + i + 2)));
            vst1q_f64(y + i + 4, vmulq_f64(vld1q_f64(a + i + 4), vld1q_f64(b + i + 4)));
            vst1q_f64(y + i + 6, vmulq_f64(vld1q_f64(a + i + 6), vld1q_f64(b + i + 6)));
        }
        for (; i + 2 <= n; i += 2)
            vst1q_f64(y + i, vmulq_f64(vld1q_f64(a + i), vld1q_f64(b + i)));
    } else {
        for (; i + 8 <= n; i += 8) {
            vst1q_f64(y + i + 0, vdivq_f64(vld1q_f64(a + i + 0), vld1q_f64(b + i + 0)));
            vst1q_f64(y + i + 2, vdivq_f64(vld1q_f64(a + i + 2), vld1q_f64(b + i + 2)));
            vst1q_f64(y + i + 4, vdivq_f64(vld1q_f64(a + i + 4), vld1q_f64(b + i + 4)));
            vst1q_f64(y + i + 6, vdivq_f64(vld1q_f64(a + i + 6), vld1q_f64(b + i + 6)));
        }
        for (; i + 2 <= n; i += 2)
            vst1q_f64(y + i, vdivq_f64(vld1q_f64(a + i), vld1q_f64(b + i)));
    }
    for (; i < n; ++i) {
        y[i] = code == BIN_MUL ? a[i] * b[i]
             : code == BIN_DIV ? a[i] / b[i]
                               : a[i] + alpha * b[i];
    }
}

static void binary_f64_vec_scalar_b(int code, const double* a, double b, double* y,
                                    int64_t n, double alpha) {
    int64_t i = 0;
    if (code == BIN_ADD) {
        const float64x2_t vb = vdupq_n_f64(alpha * b);
        for (; i + 2 <= n; i += 2) vst1q_f64(y + i, vaddq_f64(vld1q_f64(a + i), vb));
    } else if (code == BIN_MUL) {
        const float64x2_t vb = vdupq_n_f64(b);
        for (; i + 2 <= n; i += 2) vst1q_f64(y + i, vmulq_f64(vld1q_f64(a + i), vb));
    } else {
        const float64x2_t vb = vdupq_n_f64(b);
        for (; i + 2 <= n; i += 2) vst1q_f64(y + i, vdivq_f64(vld1q_f64(a + i), vb));
    }
    for (; i < n; ++i) {
        y[i] = code == BIN_MUL ? a[i] * b
             : code == BIN_DIV ? a[i] / b
                               : a[i] + alpha * b;
    }
}

static void binary_f64_vec_scalar_a(int code, double a, const double* b, double* y,
                                    int64_t n, double alpha) {
    int64_t i = 0;
    const float64x2_t va = vdupq_n_f64(a);
    if (code == BIN_ADD) {
        const float64x2_t valpha = vdupq_n_f64(alpha);
        for (; i + 2 <= n; i += 2) vst1q_f64(y + i, vfmaq_f64(va, vld1q_f64(b + i), valpha));
    } else if (code == BIN_MUL) {
        for (; i + 2 <= n; i += 2) vst1q_f64(y + i, vmulq_f64(va, vld1q_f64(b + i)));
    } else {
        for (; i + 2 <= n; i += 2) vst1q_f64(y + i, vdivq_f64(va, vld1q_f64(b + i)));
    }
    for (; i < n; ++i) {
        y[i] = code == BIN_MUL ? a * b[i]
             : code == BIN_DIV ? a / b[i]
                               : a + alpha * b[i];
    }
}

inline void binary_f32_contiguous(int code, const float* a, const float* b,
                                  float* y, int64_t n, float alpha) {
    if (n <= kArithGrain) {
        binary_f32_vec(code, a, b, y, n, alpha);
        return;
    }
    parallel_for(0, n, kArithGrain, [&](int64_t begin, int64_t end) {
        binary_f32_vec(code, a + begin, b + begin, y + begin, end - begin, alpha);
    });
}

inline void binary_f64_contiguous(int code, const double* a, const double* b,
                                  double* y, int64_t n, double alpha) {
    if (n <= kArithGrain) {
        binary_f64_vec(code, a, b, y, n, alpha);
        return;
    }
    parallel_for(0, n, kArithGrain, [&](int64_t begin, int64_t end) {
        binary_f64_vec(code, a + begin, b + begin, y + begin, end - begin, alpha);
    });
}

inline void scalar_f32_contiguous(int code, const float* a, float* y,
                                  int64_t n, float scalar) {
    if (n <= kArithGrain) {
        binary_f32_vec_scalar_b(code, a, scalar, y, n, 1.0f);
        return;
    }
    parallel_for(0, n, kArithGrain, [&](int64_t begin, int64_t end) {
        binary_f32_vec_scalar_b(code, a + begin, scalar, y + begin, end - begin, 1.0f);
    });
}

inline void scalar_f64_contiguous(int code, const double* a, double* y,
                                  int64_t n, double scalar) {
    if (n <= kArithGrain) {
        binary_f64_vec_scalar_b(code, a, scalar, y, n, 1.0);
        return;
    }
    parallel_for(0, n, kArithGrain, [&](int64_t begin, int64_t end) {
        binary_f64_vec_scalar_b(code, a + begin, scalar, y + begin, end - begin, 1.0);
    });
}

// Direct fast path for contiguous 3D outer-mid broadcast:
//   [A, 1, C] op [1, B, C]  or  [1, B, C] op [A, 1, C]
// Avoids TensorIterator allocation, dim reordering, and per-row dispatch.
static bool try_broadcast_lastdim_f32_neon(int code, const Tensor& a, const Tensor& b,
                                           Tensor& out, float alpha) {
    if (!a.is_contiguous() || !b.is_contiguous() || !out.is_contiguous() ||
        a.dtype() != DType::Float32 || b.dtype() != DType::Float32 ||
        out.dtype() != DType::Float32 || out.numel() == 0) {
        return false;
    }
    const int64_t na = a.dim(), nb = b.dim();
    if (na == 3 && nb == 3 && a.size(2) == b.size(2) && a.size(2) > 0) {
        const int64_t C = a.size(2);
        if (a.size(1) == 1 && b.size(0) == 1) {
            const int64_t A = a.size(0), B = b.size(1);
            const float* __restrict ap = a.data_ptr<float>();
            const float* __restrict bp = b.data_ptr<float>();
            float* __restrict rp = out.data_ptr<float>();
            auto run_range = [&](int64_t a0, int64_t a1) {
                if (C == 64 && ((code == BIN_ADD && alpha == 1.0f) || code == BIN_MUL)) {
                    for (int64_t ia = a0; ia < a1; ++ia) {
                        const float* arow = ap + ia * 64;
                        const float32x4_t va0 = vld1q_f32(arow + 0);
                        const float32x4_t va1 = vld1q_f32(arow + 4);
                        const float32x4_t va2 = vld1q_f32(arow + 8);
                        const float32x4_t va3 = vld1q_f32(arow + 12);
                        const float32x4_t va4 = vld1q_f32(arow + 16);
                        const float32x4_t va5 = vld1q_f32(arow + 20);
                        const float32x4_t va6 = vld1q_f32(arow + 24);
                        const float32x4_t va7 = vld1q_f32(arow + 28);
                        const float32x4_t va8 = vld1q_f32(arow + 32);
                        const float32x4_t va9 = vld1q_f32(arow + 36);
                        const float32x4_t va10 = vld1q_f32(arow + 40);
                        const float32x4_t va11 = vld1q_f32(arow + 44);
                        const float32x4_t va12 = vld1q_f32(arow + 48);
                        const float32x4_t va13 = vld1q_f32(arow + 52);
                        const float32x4_t va14 = vld1q_f32(arow + 56);
                        const float32x4_t va15 = vld1q_f32(arow + 60);
                        float* rblk = rp + ia * B * 64;
                        if (code == BIN_ADD) {
                            for (int64_t ib = 0; ib < B; ++ib) {
                                const float* brow = bp + ib * 64;
                                float* rrow = rblk + ib * 64;
                                vst1q_f32(rrow + 0,  vaddq_f32(va0,  vld1q_f32(brow + 0)));
                                vst1q_f32(rrow + 4,  vaddq_f32(va1,  vld1q_f32(brow + 4)));
                                vst1q_f32(rrow + 8,  vaddq_f32(va2,  vld1q_f32(brow + 8)));
                                vst1q_f32(rrow + 12, vaddq_f32(va3,  vld1q_f32(brow + 12)));
                                vst1q_f32(rrow + 16, vaddq_f32(va4,  vld1q_f32(brow + 16)));
                                vst1q_f32(rrow + 20, vaddq_f32(va5,  vld1q_f32(brow + 20)));
                                vst1q_f32(rrow + 24, vaddq_f32(va6,  vld1q_f32(brow + 24)));
                                vst1q_f32(rrow + 28, vaddq_f32(va7,  vld1q_f32(brow + 28)));
                                vst1q_f32(rrow + 32, vaddq_f32(va8,  vld1q_f32(brow + 32)));
                                vst1q_f32(rrow + 36, vaddq_f32(va9,  vld1q_f32(brow + 36)));
                                vst1q_f32(rrow + 40, vaddq_f32(va10, vld1q_f32(brow + 40)));
                                vst1q_f32(rrow + 44, vaddq_f32(va11, vld1q_f32(brow + 44)));
                                vst1q_f32(rrow + 48, vaddq_f32(va12, vld1q_f32(brow + 48)));
                                vst1q_f32(rrow + 52, vaddq_f32(va13, vld1q_f32(brow + 52)));
                                vst1q_f32(rrow + 56, vaddq_f32(va14, vld1q_f32(brow + 56)));
                                vst1q_f32(rrow + 60, vaddq_f32(va15, vld1q_f32(brow + 60)));
                            }
                        } else {
                            for (int64_t ib = 0; ib < B; ++ib) {
                                const float* brow = bp + ib * 64;
                                float* rrow = rblk + ib * 64;
                                vst1q_f32(rrow + 0,  vmulq_f32(va0,  vld1q_f32(brow + 0)));
                                vst1q_f32(rrow + 4,  vmulq_f32(va1,  vld1q_f32(brow + 4)));
                                vst1q_f32(rrow + 8,  vmulq_f32(va2,  vld1q_f32(brow + 8)));
                                vst1q_f32(rrow + 12, vmulq_f32(va3,  vld1q_f32(brow + 12)));
                                vst1q_f32(rrow + 16, vmulq_f32(va4,  vld1q_f32(brow + 16)));
                                vst1q_f32(rrow + 20, vmulq_f32(va5,  vld1q_f32(brow + 20)));
                                vst1q_f32(rrow + 24, vmulq_f32(va6,  vld1q_f32(brow + 24)));
                                vst1q_f32(rrow + 28, vmulq_f32(va7,  vld1q_f32(brow + 28)));
                                vst1q_f32(rrow + 32, vmulq_f32(va8,  vld1q_f32(brow + 32)));
                                vst1q_f32(rrow + 36, vmulq_f32(va9,  vld1q_f32(brow + 36)));
                                vst1q_f32(rrow + 40, vmulq_f32(va10, vld1q_f32(brow + 40)));
                                vst1q_f32(rrow + 44, vmulq_f32(va11, vld1q_f32(brow + 44)));
                                vst1q_f32(rrow + 48, vmulq_f32(va12, vld1q_f32(brow + 48)));
                                vst1q_f32(rrow + 52, vmulq_f32(va13, vld1q_f32(brow + 52)));
                                vst1q_f32(rrow + 56, vmulq_f32(va14, vld1q_f32(brow + 56)));
                                vst1q_f32(rrow + 60, vmulq_f32(va15, vld1q_f32(brow + 60)));
                            }
                        }
                    }
                    return;
                }
                for (int64_t ia = a0; ia < a1; ++ia) {
                    const float* arow = ap + ia * C;
                    float* rblk = rp + ia * B * C;
                    if (code == BIN_ADD && alpha == 1.0f) {
                        for (int64_t ib = 0; ib < B; ++ib) {
                            const float* brow = bp + ib * C;
                            float* rrow = rblk + ib * C;
                            int64_t i = 0;
                            for (; i + 16 <= C; i += 16) {
                                vst1q_f32(rrow + i,      vaddq_f32(vld1q_f32(arow + i),      vld1q_f32(brow + i)));
                                vst1q_f32(rrow + i + 4,  vaddq_f32(vld1q_f32(arow + i + 4),  vld1q_f32(brow + i + 4)));
                                vst1q_f32(rrow + i + 8,  vaddq_f32(vld1q_f32(arow + i + 8),  vld1q_f32(brow + i + 8)));
                                vst1q_f32(rrow + i + 12, vaddq_f32(vld1q_f32(arow + i + 12), vld1q_f32(brow + i + 12)));
                            }
                            for (; i + 4 <= C; i += 4)
                                vst1q_f32(rrow + i, vaddq_f32(vld1q_f32(arow + i), vld1q_f32(brow + i)));
                            for (; i < C; ++i) rrow[i] = arow[i] + brow[i];
                        }
                    } else if (code == BIN_MUL) {
                        for (int64_t ib = 0; ib < B; ++ib) {
                            const float* brow = bp + ib * C;
                            float* rrow = rblk + ib * C;
                            int64_t i = 0;
                            for (; i + 16 <= C; i += 16) {
                                vst1q_f32(rrow + i,      vmulq_f32(vld1q_f32(arow + i),      vld1q_f32(brow + i)));
                                vst1q_f32(rrow + i + 4,  vmulq_f32(vld1q_f32(arow + i + 4),  vld1q_f32(brow + i + 4)));
                                vst1q_f32(rrow + i + 8,  vmulq_f32(vld1q_f32(arow + i + 8),  vld1q_f32(brow + i + 8)));
                                vst1q_f32(rrow + i + 12, vmulq_f32(vld1q_f32(arow + i + 12), vld1q_f32(brow + i + 12)));
                            }
                            for (; i + 4 <= C; i += 4)
                                vst1q_f32(rrow + i, vmulq_f32(vld1q_f32(arow + i), vld1q_f32(brow + i)));
                            for (; i < C; ++i) rrow[i] = arow[i] * brow[i];
                        }
                    } else {
                        for (int64_t ib = 0; ib < B; ++ib) {
                            binary_f32_vec(code, arow, bp + ib * C, rblk + ib * C, C, alpha);
                        }
                    }
                }
            };
            if (A * B * C <= 65536) {
                run_range(0, A);
            } else {
                const int64_t grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(B * C, 1));
                parallel_for(0, A, grain, run_range);
            }
            return true;
        }
        if (a.size(0) == 1 && b.size(1) == 1) {
            const int64_t A = b.size(0), B = a.size(1);
            const float* __restrict ap = a.data_ptr<float>();
            const float* __restrict bp = b.data_ptr<float>();
            float* __restrict rp = out.data_ptr<float>();
            auto run_range = [&](int64_t a0, int64_t a1) {
                for (int64_t ia = a0; ia < a1; ++ia) {
                    const float* brow = bp + ia * C;
                    float* rblk = rp + ia * B * C;
                    for (int64_t ib = 0; ib < B; ++ib) {
                        binary_f32_vec(code, ap + ib * C, brow, rblk + ib * C, C, alpha);
                    }
                }
            };
            if (A * B * C <= 65536) {
                run_range(0, A);
            } else {
                const int64_t grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(B * C, 1));
                parallel_for(0, A, grain, run_range);
            }
            return true;
        }
    }
    return false;
}

static bool try_broadcast_3d_fast_f32(int code, const Tensor& a, const Tensor& b,
                                      float alpha, Tensor& out) {
    if (a.dim() != 3 || b.dim() != 3 ||
        a.dtype() != DType::Float32 || b.dtype() != DType::Float32 ||
        !a.is_contiguous() || !b.is_contiguous() ||
        a.size(2) != b.size(2) || a.size(2) <= 0) {
        return false;
    }
    const bool a1c_1bc = (a.size(1) == 1 && b.size(0) == 1);
    const bool b1c_1ac = (!a1c_1bc && a.size(0) == 1 && b.size(1) == 1);
    if (!a1c_1bc && !b1c_1ac) return false;
    const int64_t A = a1c_1bc ? a.size(0) : b.size(0);
    const int64_t B = a1c_1bc ? b.size(1) : a.size(1);
    const int64_t C = a.size(2);
    out = Tensor::empty({A, B, C}, DType::Float32, a.device());
    if (A * B * C == 0) return true;
    return try_broadcast_lastdim_f32_neon(code, a, b, out, alpha);
}

static void binary_f32_ti_2d(TensorIterator& iter, int code, float alpha) {
    iter.for_each(
        [code, alpha](char** data, const int64_t* strides, int64_t size0, int64_t size1) {
            char* r_ptr = data[0];
            const char* a_ptr = data[1];
            const char* b_ptr = data[2];
            const int64_t is0 = strides[0], is1 = strides[1], is2 = strides[2];
            const int64_t os0 = strides[3], os1 = strides[4], os2 = strides[5];
            if (is0 == 4 && is1 == 4 && is2 == 4) {
                for (int64_t j = 0; j < size1; ++j) {
                    binary_f32_vec(code, reinterpret_cast<const float*>(a_ptr),
                                   reinterpret_cast<const float*>(b_ptr),
                                   reinterpret_cast<float*>(r_ptr), size0, alpha);
                    r_ptr += os0; a_ptr += os1; b_ptr += os2;
                }
            } else if (is0 == 4 && is1 == 4 && is2 == 0) {
                for (int64_t j = 0; j < size1; ++j) {
                    binary_f32_vec_scalar_b(code, reinterpret_cast<const float*>(a_ptr),
                                            *reinterpret_cast<const float*>(b_ptr),
                                            reinterpret_cast<float*>(r_ptr), size0, alpha);
                    r_ptr += os0; a_ptr += os1; b_ptr += os2;
                }
            } else if (is0 == 4 && is1 == 0 && is2 == 4) {
                for (int64_t j = 0; j < size1; ++j) {
                    binary_f32_vec_scalar_a(code, *reinterpret_cast<const float*>(a_ptr),
                                            reinterpret_cast<const float*>(b_ptr),
                                            reinterpret_cast<float*>(r_ptr), size0, alpha);
                    r_ptr += os0; a_ptr += os1; b_ptr += os2;
                }
            } else {
                for (int64_t j = 0; j < size1; ++j) {
                    for (int64_t i = 0; i < size0; ++i) {
                        const float av = *reinterpret_cast<const float*>(a_ptr + i * is1);
                        const float bv = *reinterpret_cast<const float*>(b_ptr + i * is2);
                        *reinterpret_cast<float*>(r_ptr + i * is0) =
                            code == BIN_MUL ? av * bv : code == BIN_DIV ? av / bv : av + alpha * bv;
                    }
                    r_ptr += os0; a_ptr += os1; b_ptr += os2;
                }
            }
        },
        kArithGrain);
}

static void binary_f64_ti_2d(TensorIterator& iter, int code, double alpha) {
    iter.for_each(
        [code, alpha](char** data, const int64_t* strides, int64_t size0, int64_t size1) {
            char* r_ptr = data[0];
            const char* a_ptr = data[1];
            const char* b_ptr = data[2];
            const int64_t is0 = strides[0], is1 = strides[1], is2 = strides[2];
            const int64_t os0 = strides[3], os1 = strides[4], os2 = strides[5];
            if (is0 == 8 && is1 == 8 && is2 == 8) {
                for (int64_t j = 0; j < size1; ++j) {
                    binary_f64_vec(code, reinterpret_cast<const double*>(a_ptr),
                                   reinterpret_cast<const double*>(b_ptr),
                                   reinterpret_cast<double*>(r_ptr), size0, alpha);
                    r_ptr += os0; a_ptr += os1; b_ptr += os2;
                }
            } else if (is0 == 8 && is1 == 8 && is2 == 0) {
                for (int64_t j = 0; j < size1; ++j) {
                    binary_f64_vec_scalar_b(code, reinterpret_cast<const double*>(a_ptr),
                                            *reinterpret_cast<const double*>(b_ptr),
                                            reinterpret_cast<double*>(r_ptr), size0, alpha);
                    r_ptr += os0; a_ptr += os1; b_ptr += os2;
                }
            } else if (is0 == 8 && is1 == 0 && is2 == 8) {
                for (int64_t j = 0; j < size1; ++j) {
                    binary_f64_vec_scalar_a(code, *reinterpret_cast<const double*>(a_ptr),
                                            reinterpret_cast<const double*>(b_ptr),
                                            reinterpret_cast<double*>(r_ptr), size0, alpha);
                    r_ptr += os0; a_ptr += os1; b_ptr += os2;
                }
            } else {
                for (int64_t j = 0; j < size1; ++j) {
                    for (int64_t i = 0; i < size0; ++i) {
                        const double av = *reinterpret_cast<const double*>(a_ptr + i * is1);
                        const double bv = *reinterpret_cast<const double*>(b_ptr + i * is2);
                        *reinterpret_cast<double*>(r_ptr + i * is0) =
                            code == BIN_MUL ? av * bv : code == BIN_DIV ? av / bv : av + alpha * bv;
                    }
                    r_ptr += os0; a_ptr += os1; b_ptr += os2;
                }
            }
        },
        kArithGrain);
}

}  // namespace
#endif  // __x86_64__ / __aarch64__

// --- Helper for Binary Ops ---

template <typename ctype>
inline ctype add_scalar_element(ctype a, const Scalar& alpha,
                                const Scalar& other) {
    if constexpr (is_reduced_storage_v<ctype>) {
        return static_cast<ctype>(static_cast<float>(a) +
                                  scalar_fold<ctype>(alpha, other));
    } else {
        return static_cast<ctype>(a + alpha.to<ctype>() * other.to<ctype>());
    }
}

template <typename ctype>
inline ctype sub_scalar_element(ctype a, const Scalar& alpha,
                                const Scalar& other) {
    if constexpr (is_reduced_storage_v<ctype>) {
        return static_cast<ctype>(static_cast<float>(a) -
                                  scalar_fold<ctype>(alpha, other));
    } else {
        return static_cast<ctype>(a - alpha.to<ctype>() * other.to<ctype>());
    }
}

template <typename ctype>
inline ctype mul_scalar_element(ctype a, const Scalar& other) {
    if constexpr (is_reduced_storage_v<ctype>) {
        return static_cast<ctype>(static_cast<float>(a) * other.to<float>());
    } else {
        return static_cast<ctype>(a * other.to<ctype>());
    }
}

// Scalar-division element step. Arithmetic happens in the compute domain
// (opmath) so Half/BFloat16 inputs divide in float, and reduced complex
// values divide in a float complex domain.
template <typename ctype>
ctype div_scalar_element(ctype a, const Scalar& other) {
    if constexpr (is_complex_type_v<ctype>) {
        using math_t = opmath_type<ctype>;
        const math_t am(a.real(), a.imag());
        const math_t bm = other.to<math_t>();
        const math_t rm = am / bm;
        return ctype(static_cast<typename ctype::value_type>(rm.real()),
                     static_cast<typename ctype::value_type>(rm.imag()));
    } else {
        using math_t = opmath_type<ctype>;
        return static_cast<ctype>(static_cast<math_t>(a) / other.to<math_t>());
    }
}

// Same-shape elementwise results keep a channels-last operand layout, so
// residual chains around channels-last convolutions stay repack-free.
static bool binary_keep_channels_last(const Tensor& a, const Tensor& b) {
    return a.dim() == 4 && a.dim() == b.dim() &&
           static_cast<std::vector<int64_t>>(a.shape()) ==
               static_cast<std::vector<int64_t>>(b.shape()) &&
           a.is_contiguous(MemoryFormat::ChannelsLast) &&
           b.is_contiguous(MemoryFormat::ChannelsLast);
}

static Tensor empty_binary_result(const Tensor& a, const Tensor& b,
                                  const std::vector<int64_t>& out_shape, DType dt) {
    Tensor result = Tensor::empty(out_shape, dt, a.device());
    if (binary_keep_channels_last(a, b)) {
        result = result.as_strided(out_shape, get_channels_last_strides(out_shape), 0);
    }
    return result;
}

// A scalar operand carries no layout, so a channels-last tensor keeps its
// layout through scalar arithmetic.
static Tensor empty_scalar_result(const Tensor& self, DType dt) {
    const auto sizes = static_cast<std::vector<int64_t>>(self.shape());
    Tensor result = Tensor::empty(sizes, dt, self.device());
    if (self.dim() == 4 && self.is_contiguous(MemoryFormat::ChannelsLast)) {
        result = result.as_strided(sizes, get_channels_last_strides(sizes), 0);
    }
    return result;
}

template<typename Op, typename MklOp>
Tensor binary_op_kernel_impl(const Tensor& self, const Tensor& other, Op op, MklOp mkl_op, bool use_mkl_op = false, bool force_float = false, int vec_code = -1) {
    std::vector<int64_t> out_shape = broadcast_shapes(self.sizes(), other.sizes());
    DType result_dtype = native::result_type(self, other);
    if (force_float && isIntegralType(result_dtype, true)) {
        result_dtype = DType::Float32;
    }

    Tensor result = empty_binary_result(self, other, out_shape, result_dtype);

    bool optimized = false;
    if (result_dtype == DType::Float32 &&
        self.dtype() == DType::Float32 &&
        other.dtype() == DType::Float32 &&
        self.is_contiguous() && other.is_contiguous() && result.is_contiguous() &&
        self.shape() == other.shape()) {
        
        #if defined(__x86_64__)
        if (vec_code >= 0 && (cpu_has_avx512() || cpu_has_avx2f())) {
            binary_f32_contiguous(vec_code, self.data_ptr<float>(),
                                  other.data_ptr<float>(),
                                  result.data_ptr<float>(), self.numel(), 1.0f);
            optimized = true;
        }
        #elif defined(__aarch64__)
        if (vec_code >= 0) {
            binary_f32_contiguous(vec_code, self.data_ptr<float>(),
                                  other.data_ptr<float>(),
                                  result.data_ptr<float>(), self.numel(), 1.0f);
            optimized = true;
        }
        #endif
        #ifdef USE_MKL
        if (!optimized && use_mkl_op && self.numel() >= GRAIN_SIZE) {
            int64_t n = self.numel();
            mkl_op((int)n, self.data_ptr<float>(), other.data_ptr<float>(), result.data_ptr<float>());
            optimized = true;
        }
        #endif
    }
    
    if (!optimized) {
        Tensor self_casted = (self.dtype() == result_dtype) ? self : self.to(result_dtype);
        Tensor other_casted = (other.dtype() == result_dtype) ? other : other.to(result_dtype);

#if defined(__x86_64__)
        // The four arithmetic callers pass a BIN_* code so the vector
        // kernels can take over: TensorIterator hands the inner run with
        // per-operand strides, and a zero stride is a value constant along
        // the run (a broadcast operand), which the vector kernels accept as
        // a scalar.  Everything else keeps the generic iterator loop below.
        if (vec_code >= 0 && cpu_has_avx2f() &&
            (result_dtype == DType::Float32 || result_dtype == DType::Float64)) {
            if (result_dtype == DType::Float32 &&
                try_broadcast_lastdim_f32_x86(vec_code, self_casted, other_casted, result, 1.0f)) {
                return result;
            }
            // Fast path for contiguous inner-broadcast: (outer, inner) op (outer, 1)
            // or (outer, 1) op (outer, inner). Avoids per-row TensorIterator callback
            // overhead on narrow inner broadcast patterns (e.g. [E, H, D] * [E, H, 1]).
            if (self_casted.is_contiguous() && other_casted.is_contiguous() &&
                result.is_contiguous() && self_casted.dim() == other_casted.dim() &&
                self_casted.dim() >= 2 && result.numel() > 0) {
                const int64_t nd = self_casted.dim();
                int64_t split = nd;
                bool a_has_inner = false, b_has_inner = false;
                // Find trailing block where one operand is all-1s and the other matches out_shape
                for (int64_t d = nd - 1; d >= 1; --d) {
                    const int64_t sa = self_casted.size(d);
                    const int64_t sb = other_casted.size(d);
                    if (sa == 1 && sb == 1) {
                        split = d;
                    } else if (sa == sb) {
                        break;
                    } else if (sb == 1 && !b_has_inner) {
                        a_has_inner = true;
                        split = d;
                    } else if (sa == 1 && !a_has_inner) {
                        b_has_inner = true;
                        split = d;
                    } else {
                        a_has_inner = b_has_inner = false;
                        break;
                    }
                }
                bool prefix_match = (a_has_inner != b_has_inner);
                int64_t outer = 1, inner = 1;
                if (prefix_match) {
                    for (int64_t d = 0; d < split; ++d) {
                        if (self_casted.size(d) != other_casted.size(d)) {
                            prefix_match = false;
                            break;
                        }
                        outer *= self_casted.size(d);
                    }
                    for (int64_t d = split; d < nd; ++d) {
                        inner *= out_shape[static_cast<size_t>(d)];
                    }
                }
                const int64_t bcast_numel =
                    a_has_inner ? other_casted.numel() : self_casted.numel();
                if (prefix_match && outer > 0 && inner > 1 &&
                    bcast_numel == outer && outer * inner == result.numel()) {
                    const int64_t row_grain = std::max<int64_t>(1, kArithGrain / inner);
                    if (result_dtype == DType::Float32) {
                        float* rp = result.data_ptr<float>();
                        const float* ap = self_casted.data_ptr<float>();
                        const float* bp = other_casted.data_ptr<float>();
                        if (a_has_inner) {
                            parallel_for(0, outer, row_grain, [&](int64_t bg, int64_t ed) {
                                if (cpu_has_avx512()) {
                                    for (int64_t o = bg; o < ed; ++o) {
                                        binary_f32_avx512_scalar_b(vec_code, ap + o * inner, bp[o],
                                                                   rp + o * inner, inner, 1.0f);
                                    }
                                } else {
                                    binary_f32_avx256_scalar_b_2d(
                                        vec_code,
                                        reinterpret_cast<const char*>(ap + bg * inner),
                                        reinterpret_cast<const char*>(bp + bg),
                                        reinterpret_cast<char*>(rp + bg * inner),
                                        inner, ed - bg,
                                        inner * static_cast<int64_t>(sizeof(float)),
                                        inner * static_cast<int64_t>(sizeof(float)),
                                        static_cast<int64_t>(sizeof(float)),
                                        1.0f);
                                }
                            });
                        } else {
                            parallel_for(0, outer, row_grain, [&](int64_t bg, int64_t ed) {
                                if (cpu_has_avx512()) {
                                    for (int64_t o = bg; o < ed; ++o) {
                                        binary_f32_avx512_scalar_a(vec_code, ap[o], bp + o * inner,
                                                                   rp + o * inner, inner, 1.0f);
                                    }
                                } else {
                                    binary_f32_avx256_scalar_a_2d(
                                        vec_code,
                                        reinterpret_cast<const char*>(ap + bg),
                                        reinterpret_cast<const char*>(bp + bg * inner),
                                        reinterpret_cast<char*>(rp + bg * inner),
                                        inner, ed - bg,
                                        inner * static_cast<int64_t>(sizeof(float)),
                                        static_cast<int64_t>(sizeof(float)),
                                        inner * static_cast<int64_t>(sizeof(float)),
                                        1.0f);
                                }
                            });
                        }
                    } else {
                        double* rp = result.data_ptr<double>();
                        const double* ap = self_casted.data_ptr<double>();
                        const double* bp = other_casted.data_ptr<double>();
                        if (a_has_inner) {
                            parallel_for(0, outer, row_grain, [&](int64_t bg, int64_t ed) {
                                for (int64_t o = bg; o < ed; ++o) {
                                    binary_f64_vec_scalar_b(vec_code, ap + o * inner, bp[o],
                                                            rp + o * inner, inner, 1.0);
                                }
                            });
                        } else {
                            parallel_for(0, outer, row_grain, [&](int64_t bg, int64_t ed) {
                                for (int64_t o = bg; o < ed; ++o) {
                                    binary_f64_vec_scalar_a(vec_code, ap[o], bp + o * inner,
                                                            rp + o * inner, inner, 1.0);
                                }
                            });
                        }
                    }
                    return result;
                }
            }

            TensorIterator iter = TensorIterator::binary_op(result, self_casted, other_casted);
            if (result_dtype == DType::Float32) {
                binary_f32_ti_2d(iter, vec_code, 1.0f);
            } else {
                binary_f64_ti_2d(iter, vec_code, 1.0);
            }
            return result;
        }
#elif defined(__aarch64__)
        if (vec_code >= 0 &&
            (result_dtype == DType::Float32 || result_dtype == DType::Float64)) {
            if (result_dtype == DType::Float32 &&
                try_broadcast_lastdim_f32_neon(vec_code, self_casted, other_casted, result, 1.0f)) {
                return result;
            }
            TensorIterator iter = TensorIterator::binary_op(result, self_casted, other_casted);
            if (result_dtype == DType::Float32) {
                binary_f32_ti_2d(iter, vec_code, 1.0f);
            } else {
                binary_f64_ti_2d(iter, vec_code, 1.0);
            }
            return result;
        }
#endif

        // Route through the shared TensorIterator: it broadcasts, reorders
        // dimensions for memory locality, coalesces adjacent dims and
        // parallelizes the inner loop (the old path was a serial recursion).
        TensorIterator iter = TensorIterator::binary_op(result, self_casted, other_casted);

        #define TI_OP_CASE(ctype, name) \
        case DType::name: { \
            iter.for_each([&op](char** data, const int64_t* strides, int64_t n) { \
                char* r = data[0]; \
                const char* a = data[1]; \
                const char* b = data[2]; \
                /* strides are in bytes */ \
                if (strides[0] == static_cast<int64_t>(sizeof(ctype)) && \
                    strides[1] == static_cast<int64_t>(sizeof(ctype)) && \
                    strides[2] == static_cast<int64_t>(sizeof(ctype))) { \
                    ctype* rp = reinterpret_cast<ctype*>(r); \
                    const ctype* ap = reinterpret_cast<const ctype*>(a); \
                    const ctype* bp = reinterpret_cast<const ctype*>(b); \
                    for (int64_t i = 0; i < n; ++i) rp[i] = op(ap[i], bp[i]); \
                } else { \
                    for (int64_t i = 0; i < n; ++i) { \
                        *reinterpret_cast<ctype*>(r + i * strides[0]) = op( \
                            *reinterpret_cast<const ctype*>(a + i * strides[1]), \
                            *reinterpret_cast<const ctype*>(b + i * strides[2])); \
                    } \
                } \
            }); \
            break; \
        }

        switch (result_dtype) {
            // defined component-wise over the complex dtypes.
            TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TI_OP_CASE)
            default: TP_THROW(TypeError, "binary_op: unsupported dtype");
        }
        #undef TI_OP_CASE
    }
    
    return result;
}

// --- Binary Kernels ---

// alpha * y with per-dtype semantics.  Template + if constexpr so each
// instantiation only compiles its own branch (a non-template context would
// semantically check discarded branches too, breaking e.g. y.real() on
// integral dtypes).  Complex values scale the low-precision components via
// double, matching the real-path alpha.toDouble() behavior.
template <typename T>
inline T tp_alpha_scaled(const tensorplay::Scalar& alpha, const T& y) {
    if constexpr (is_complex_type_v<T>) {
        using v_t = typename is_complex_type<T>::value_type;
        const v_t a = static_cast<v_t>(alpha.toDouble());
        return T(a * y.real(), a * y.imag());
    } else if constexpr (std::is_floating_point_v<T>) {
        return alpha.to<T>() * y;
    } else if constexpr (std::is_integral_v<T>) {
        return static_cast<T>(alpha.to<int64_t>()) * y;
    } else {
        // Half/BFloat16 and other low-precision scalars: compute in float.
        return static_cast<T>(static_cast<float>(alpha.toDouble()) *
                              static_cast<float>(y));
    }
}

DType add_result_dtype(DType self_dtype, DType other_dtype,
                       const Scalar& alpha) {
    DType result_dtype = promoteTypes(self_dtype, other_dtype);
    if (alpha.isFloatingPoint() && !isFloatingType(result_dtype)) {
        result_dtype = promoteTypes(result_dtype, DType::Float32);
    }
    return result_dtype;
}

// The bytes a view actually reaches into its storage: every dimension's stride
// times the elements it spans, plus the element at the base.  A packed storage
// counts one byte per element, which over-claims the range -- the safe direction
// for a question about whether two views touch the same memory.
int64_t view_footprint_bytes(const Tensor& t) {
    int64_t reach = 0;
    for (int64_t d = 0; d < t.dim(); ++d) {
        const int64_t len = t.size(d);
        const int64_t step = t.stride(d);
        reach += (len > 0 ? len - 1 : 0) * (step < 0 ? -step : step);
    }
    return (reach + 1) * static_cast<int64_t>(t.itemsize());
}

// Whether an operand that shares addresses with the destination keeps the fused
// loop from writing in place.  Layouts that match element for element let the
// loop write an element back to the address it was read from, so no value a
// later iteration still needs is disturbed -- unless the destination spreads two
// of its indices over one address, where the surviving value would depend on
// which chunk wrote last.  Any other touch of the same bytes puts a write in
// front of a read, and only a pass that finishes the result before storing it
// answers that.
bool in_place_alias_blocked(const Tensor& out, const Tensor& input) {
    if (out.numel() == 0 || input.numel() == 0) {
        return false;
    }
    if (out.dtype() == input.dtype() && out.dim() == input.dim() &&
        out.data_ptr() == input.data_ptr()) {
        for (int64_t d = 0; d < out.dim(); ++d) {
            const int64_t len = out.size(d);
            if (len != input.size(d) || out.stride(d) != input.stride(d) ||
                (len > 1 && out.stride(d) == 0)) {
                return true;
            }
        }
        return false;
    }
    const char* out_base = static_cast<const char*>(out.data_ptr());
    const char* input_base = static_cast<const char*>(input.data_ptr());
    return out_base < input_base + view_footprint_bytes(input) &&
           input_base < out_base + view_footprint_bytes(out);
}

// The writer for a dense float pair that already has its destination.  Both
// widths come here: the general iterator pays its setup for a loop the flat
// kernels run without it.
bool try_add_float_out(const Tensor& self, const Tensor& other,
                       Scalar alpha, Tensor& out) {
    const DType dt = self.dtype();
    if ((dt != DType::Float32 && dt != DType::Float64) ||
        other.dtype() != dt || out.dtype() != dt ||
        self.shape() != other.shape() || self.shape() != out.shape() ||
        !self.is_contiguous() || !other.is_contiguous() ||
        !out.is_contiguous() ||
        in_place_alias_blocked(out, self) ||
        in_place_alias_blocked(out, other)) {
        return false;
    }

    const int64_t n = self.numel();
    if (dt == DType::Float64) {
        const double alpha_val = alpha.toDouble();
        const double* self_ptr = self.data_ptr<double>();
        const double* other_ptr = other.data_ptr<double>();
        double* out_ptr = out.data_ptr<double>();
#if defined(__x86_64__) || defined(__aarch64__)
        binary_f64_contiguous(BIN_ADD, self_ptr, other_ptr, out_ptr, n,
                              alpha_val);
#else
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                out_ptr[i] = self_ptr[i] + alpha_val * other_ptr[i];
            }
        });
#endif
        return true;
    }
    const float alpha_val = alpha.to<float>();
    const float* self_ptr = self.data_ptr<float>();
    const float* other_ptr = other.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();

#if defined(__x86_64__)
    if (cpu_has_avx512()) {
        if (alpha_val == 1.0f) {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                add_f32_avx512(self_ptr + begin, other_ptr + begin,
                               out_ptr + begin, end - begin);
            });
        } else if (alpha_val == -1.0f) {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                sub_f32_avx512(self_ptr + begin, other_ptr + begin,
                               out_ptr + begin, end - begin);
            });
        } else {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                binary_f32_avx512(BIN_ADD, self_ptr + begin,
                                  other_ptr + begin, out_ptr + begin,
                                  end - begin, alpha_val);
            });
        }
        return true;
    }

    // The contiguous pair is the best case the writer can claim, so it has to
    // reach the same vector loop as the allocating kernel: one element per
    // iteration leaves most of each cache line's bandwidth unused.
    if (cpu_has_avx2f()) {
        binary_f32_contiguous(BIN_ADD, self_ptr, other_ptr, out_ptr, n,
                              alpha_val);
        return true;
    }
#elif defined(__aarch64__)
    binary_f32_contiguous(BIN_ADD, self_ptr, other_ptr, out_ptr, n,
                          alpha_val);
    return true;
#endif

    parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            out_ptr[i] = self_ptr[i] + alpha_val * other_ptr[i];
        }
    });
    return true;
}

// The same fused loop over a reduced storage.  alpha takes its storage value,
// the sum stays in float32 and rounds once on store.
bool try_add_narrow_out(const Tensor& self, const Tensor& other, Scalar alpha,
                        Tensor& out) {
#if defined(__x86_64__)
    if (!narrow_binary_pair(self, other) || out.dtype() != self.dtype() ||
        self.shape() != out.shape() || !out.is_contiguous() ||
        alpha.isComplex() || in_place_alias_blocked(out, self) ||
        in_place_alias_blocked(out, other)) {
        return false;
    }
    return narrow_binary_fill(
        out, self, other, BIN_ADD,
        narrow_alpha(alpha.to<float>(), self.dtype()));
#else
    return false;
#endif
}

bool try_add_tensor_iterator_out(const Tensor& self, const Tensor& other,
                                 Scalar alpha, DType result_dtype,
                                 Tensor& out) {
    if (in_place_alias_blocked(out, self) ||
        in_place_alias_blocked(out, other)) {
        return false;
    }

    Tensor self_casted =
        (self.dtype() == result_dtype) ? self : self.to(result_dtype);
    Tensor other_casted =
        (other.dtype() == result_dtype) ? other : other.to(result_dtype);
    TensorIterator iter =
        TensorIterator::binary_op(out, self_casted, other_casted);

#if defined(__x86_64__)
    if (result_dtype == DType::Float32 && cpu_has_avx2f()) {
        const float alpha_val = alpha.to<float>();
        iter.for_each([&](char** data, const int64_t* strides, int64_t n) {
            if (strides[0] == 4 && strides[1] == 4 && strides[2] == 4) {
                binary_f32_vec(
                    BIN_ADD, reinterpret_cast<const float*>(data[1]),
                    reinterpret_cast<const float*>(data[2]),
                    reinterpret_cast<float*>(data[0]), n, alpha_val);
                return;
            }
            if (strides[0] == 4 && strides[1] == 4 && strides[2] == 0) {
                binary_f32_vec_scalar_b(
                    BIN_ADD, reinterpret_cast<const float*>(data[1]),
                    *reinterpret_cast<const float*>(data[2]),
                    reinterpret_cast<float*>(data[0]), n, alpha_val);
                return;
            }
            if (strides[0] == 4 && strides[1] == 0 && strides[2] == 4) {
                binary_f32_vec_scalar_a(
                    BIN_ADD, *reinterpret_cast<const float*>(data[1]),
                    reinterpret_cast<const float*>(data[2]),
                    reinterpret_cast<float*>(data[0]), n, alpha_val);
                return;
            }
            for (int64_t i = 0; i < n; ++i) {
                *reinterpret_cast<float*>(data[0] + i * strides[0]) =
                    *reinterpret_cast<const float*>(data[1] + i * strides[1]) +
                    alpha_val *
                        *reinterpret_cast<const float*>(data[2] + i * strides[2]);
            }
        });
        return true;
    }

    // The wider storage needs the same shape of fast lane: leaving it out of
    // the branch list runs a double-by-double loop where the allocating kernel
    // moves four doubles per instruction.
    if (result_dtype == DType::Float64 && cpu_has_avx2f()) {
        const double alpha_val = alpha.toDouble();
        iter.for_each([&](char** data, const int64_t* strides, int64_t n) {
            if (strides[0] == 8 && strides[1] == 8 && strides[2] == 8) {
                binary_f64_vec(
                    BIN_ADD, reinterpret_cast<const double*>(data[1]),
                    reinterpret_cast<const double*>(data[2]),
                    reinterpret_cast<double*>(data[0]), n, alpha_val);
                return;
            }
            if (strides[0] == 8 && strides[1] == 8 && strides[2] == 0) {
                binary_f64_vec_scalar_b(
                    BIN_ADD, reinterpret_cast<const double*>(data[1]),
                    *reinterpret_cast<const double*>(data[2]),
                    reinterpret_cast<double*>(data[0]), n, alpha_val);
                return;
            }
            if (strides[0] == 8 && strides[1] == 0 && strides[2] == 8) {
                binary_f64_vec_scalar_a(
                    BIN_ADD, *reinterpret_cast<const double*>(data[1]),
                    reinterpret_cast<const double*>(data[2]),
                    reinterpret_cast<double*>(data[0]), n, alpha_val);
                return;
            }
            for (int64_t i = 0; i < n; ++i) {
                *reinterpret_cast<double*>(data[0] + i * strides[0]) =
                    *reinterpret_cast<const double*>(data[1] + i * strides[1]) +
                    alpha_val *
                        *reinterpret_cast<const double*>(data[2] + i * strides[2]);
            }
        });
        return true;
    }
#endif

#define TI_ADD_OUT_CASE(ctype, name) \
    case DType::name: { \
        using ctype_ = ctype; \
        iter.for_each([&alpha](char** data, const int64_t* strides, int64_t n) { \
            for (int64_t i = 0; i < n; ++i) { \
                auto* dst = reinterpret_cast<ctype_*>(data[0] + i * strides[0]); \
                const auto* lhs = reinterpret_cast<const ctype_*>( \
                    data[1] + i * strides[1]); \
                const auto* rhs = reinterpret_cast<const ctype_*>( \
                    data[2] + i * strides[2]); \
                *dst = *lhs + tp_alpha_scaled(alpha, *rhs); \
            } \
        }); \
        break; \
    }
    switch (result_dtype) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TI_ADD_OUT_CASE)
        default: TP_THROW(TypeError, "add.out: unsupported dtype");
    }
#undef TI_ADD_OUT_CASE
    return true;
}

#if defined(_M_X64)
// Same-shape, same-dtype, both-contiguous real operands: one unit-stride pass
// through the tier-compiled walk in ScalarArithVecKernelsImpl.cpp.  The GCC
// build answers this shape from the AVX2/AVX512 blocks inside each kernel
// below, which carry per-function target attributes; MSVC cannot compile those
// blocks, and the generic iterator a kernel otherwise lands on costs about
// 4 us to build -- more than the whole pass over 4K elements.  Returns false
// (and leaves `out` untouched) when the pair is not the flat one, so the
// caller keeps its broadcast / promotion / layout handling.
enum : int { kFlatAdd = 0, kFlatSub = 1, kFlatMul = 2, kFlatDiv = 3 };

static bool flat_binary_pair(const Tensor& self, const Tensor& other,
                             int code, Tensor& out) {
    const DType dt = self.dtype();
    if (dt != DType::Float32 && dt != DType::Float64) return false;
    if (other.dtype() != dt || !(self.shape() == other.shape())) return false;
    if (!self.is_contiguous() || !other.is_contiguous()) return false;
#ifdef USE_ONEDNN
    if (self.unsafeGetTensorImpl()->has_onednn_md() ||
        other.unsafeGetTensorImpl()->has_onednn_md()) return false;
#endif
    const int64_t n = self.numel();
    out = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), dt,
                        self.device());
    const int udt = static_cast<int>(dt);
    if (dt == DType::Float32) {
        const float* a = self.data_ptr<float>();
        const float* b = other.data_ptr<float>();
        float* y = out.data_ptr<float>();
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            binary_vec_stub(DeviceType::CPU, a + begin, b + begin, y + begin,
                            end - begin, code, udt);
        });
    } else {
        const double* a = self.data_ptr<double>();
        const double* b = other.data_ptr<double>();
        double* y = out.data_ptr<double>();
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            binary_vec_stub(DeviceType::CPU, a + begin, b + begin, y + begin,
                            end - begin, code, udt);
        });
    }
    return true;
}
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// Load 8 floats at stride 2 (indices 0,2,4,6,8,10,12,14) via two 256-bit
// unaligned loads + shuffle + 64-bit lane permute.
__attribute__((target("avx2"), always_inline))
static inline __m256 load8_stride2_f32_avx2(const float* p) {
    const __m256 a = _mm256_loadu_ps(p);      // [0,1,2,3 | 4,5,6,7]
    const __m256 b = _mm256_loadu_ps(p + 8);  // [8,9,10,11 | 12,13,14,15]
    // [0,2,8,10 | 4,6,12,14]
    const __m256 shuf = _mm256_shuffle_ps(a, b, 0x88);
    // Permute 64-bit pairs: [0,2, 4,6, 8,10, 12,14] -> control 0xD8 (3,1,2,0)
    return _mm256_castpd_ps(
        _mm256_permute4x64_pd(_mm256_castps_pd(shuf), 0xD8));
}

// Op: 0 = add(alpha), 1 = mul, 2 = div
template <int Op>
__attribute__((target("avx2,fma"), noinline))
static void binary_stride2_rows_f32_avx2(
    float* __restrict dst_base,
    const float* a_base, const int64_t* as,
    const float* b_base, const int64_t* bs,
    const int64_t* dims, int64_t n_outer,
    int64_t inner, int64_t r0, int64_t r1, float alpha) {
    const __m256 valpha = _mm256_set1_ps(alpha);
    const bool unit_alpha = (alpha == 1.0f);
    const bool neg_alpha = (alpha == -1.0f);
    int64_t coords[16] = {};
    int64_t ao = 0, bo = 0;
    {
        int64_t rem = r0;
        for (int64_t d = n_outer - 1; d >= 0; --d) {
            const int64_t idx = rem % dims[d];
            rem /= dims[d];
            coords[d] = idx;
            ao += idx * as[d];
            bo += idx * bs[d];
        }
    }
    for (int64_t row = r0; row < r1; ++row) {
        float* __restrict dst = dst_base + row * inner;
        const float* a = a_base + ao;
        const float* b = b_base + bo;
        int64_t i = 0;
        // Strict `< inner` ensures the second half of the paired load never
        // reads the odd element past the last valid element a[2*(inner-1)].
        for (; i + 16 < inner; i += 16) {
            const __m256 a0 = load8_stride2_f32_avx2(a + 2 * i);
            const __m256 a1 = load8_stride2_f32_avx2(a + 2 * i + 16);
            const __m256 b0 = load8_stride2_f32_avx2(b + 2 * i);
            const __m256 b1 = load8_stride2_f32_avx2(b + 2 * i + 16);
            if constexpr (Op == 0) {
                if (unit_alpha) {
                    _mm256_storeu_ps(dst + i,     _mm256_add_ps(a0, b0));
                    _mm256_storeu_ps(dst + i + 8, _mm256_add_ps(a1, b1));
                } else if (neg_alpha) {
                    _mm256_storeu_ps(dst + i,     _mm256_sub_ps(a0, b0));
                    _mm256_storeu_ps(dst + i + 8, _mm256_sub_ps(a1, b1));
                } else {
                    _mm256_storeu_ps(dst + i,     _mm256_fmadd_ps(valpha, b0, a0));
                    _mm256_storeu_ps(dst + i + 8, _mm256_fmadd_ps(valpha, b1, a1));
                }
            } else if constexpr (Op == 1) {
                _mm256_storeu_ps(dst + i,     _mm256_mul_ps(a0, b0));
                _mm256_storeu_ps(dst + i + 8, _mm256_mul_ps(a1, b1));
            } else {
                _mm256_storeu_ps(dst + i,     _mm256_div_ps(a0, b0));
                _mm256_storeu_ps(dst + i + 8, _mm256_div_ps(a1, b1));
            }
        }
        for (; i + 8 < inner; i += 8) {
            const __m256 av = load8_stride2_f32_avx2(a + 2 * i);
            const __m256 bv = load8_stride2_f32_avx2(b + 2 * i);
            if constexpr (Op == 0) {
                if (unit_alpha) _mm256_storeu_ps(dst + i, _mm256_add_ps(av, bv));
                else if (neg_alpha) _mm256_storeu_ps(dst + i, _mm256_sub_ps(av, bv));
                else _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(valpha, bv, av));
            } else if constexpr (Op == 1) {
                _mm256_storeu_ps(dst + i, _mm256_mul_ps(av, bv));
            } else {
                _mm256_storeu_ps(dst + i, _mm256_div_ps(av, bv));
            }
        }
        for (; i < inner; ++i) {
            if constexpr (Op == 0) dst[i] = a[2 * i] + alpha * b[2 * i];
            else if constexpr (Op == 1) dst[i] = a[2 * i] * b[2 * i];
            else dst[i] = a[2 * i] / b[2 * i];
        }
        for (int64_t d = n_outer - 1; d >= 0; --d) {
            ++coords[d];
            ao += as[d];
            bo += bs[d];
            if (coords[d] < dims[d]) break;
            ao -= coords[d] * as[d];
            bo -= coords[d] * bs[d];
            coords[d] = 0;
        }
    }
}
#elif defined(__aarch64__)
template <int Op>
static void binary_stride2_rows_f32_neon(
    float* __restrict dst_base,
    const float* a_base, const int64_t* as,
    const float* b_base, const int64_t* bs,
    const int64_t* dims, int64_t n_outer,
    int64_t inner, int64_t r0, int64_t r1, float alpha) {
    const float32x4_t valpha = vdupq_n_f32(alpha);
    const bool unit_alpha = (alpha == 1.0f);
    const bool neg_alpha = (alpha == -1.0f);
    int64_t coords[16] = {};
    int64_t ao = 0, bo = 0;
    {
        int64_t rem = r0;
        for (int64_t d = n_outer - 1; d >= 0; --d) {
            const int64_t idx = rem % dims[d];
            rem /= dims[d];
            coords[d] = idx;
            ao += idx * as[d];
            bo += idx * bs[d];
        }
    }
    for (int64_t row = r0; row < r1; ++row) {
        float* __restrict dst = dst_base + row * inner;
        const float* a = a_base + ao;
        const float* b = b_base + bo;
        int64_t i = 0;
        for (; i + 8 < inner; i += 8) {
            const float32x4_t a0 = vld2q_f32(a + 2 * i).val[0];
            const float32x4_t a1 = vld2q_f32(a + 2 * i + 8).val[0];
            const float32x4_t b0 = vld2q_f32(b + 2 * i).val[0];
            const float32x4_t b1 = vld2q_f32(b + 2 * i + 8).val[0];
            if constexpr (Op == 0) {
                if (unit_alpha) {
                    vst1q_f32(dst + i,     vaddq_f32(a0, b0));
                    vst1q_f32(dst + i + 4, vaddq_f32(a1, b1));
                } else if (neg_alpha) {
                    vst1q_f32(dst + i,     vsubq_f32(a0, b0));
                    vst1q_f32(dst + i + 4, vsubq_f32(a1, b1));
                } else {
                    vst1q_f32(dst + i,     vfmaq_f32(a0, valpha, b0));
                    vst1q_f32(dst + i + 4, vfmaq_f32(a1, valpha, b1));
                }
            } else if constexpr (Op == 1) {
                vst1q_f32(dst + i,     vmulq_f32(a0, b0));
                vst1q_f32(dst + i + 4, vmulq_f32(a1, b1));
            } else {
                vst1q_f32(dst + i,     vdivq_f32(a0, b0));
                vst1q_f32(dst + i + 4, vdivq_f32(a1, b1));
            }
        }
        for (; i + 4 < inner; i += 4) {
            const float32x4_t av = vld2q_f32(a + 2 * i).val[0];
            const float32x4_t bv = vld2q_f32(b + 2 * i).val[0];
            if constexpr (Op == 0) {
                if (unit_alpha) vst1q_f32(dst + i, vaddq_f32(av, bv));
                else if (neg_alpha) vst1q_f32(dst + i, vsubq_f32(av, bv));
                else vst1q_f32(dst + i, vfmaq_f32(av, valpha, bv));
            } else if constexpr (Op == 1) {
                vst1q_f32(dst + i, vmulq_f32(av, bv));
            } else {
                vst1q_f32(dst + i, vdivq_f32(av, bv));
            }
        }
        for (; i < inner; ++i) {
            if constexpr (Op == 0) dst[i] = a[2 * i] + alpha * b[2 * i];
            else if constexpr (Op == 1) dst[i] = a[2 * i] * b[2 * i];
            else dst[i] = a[2 * i] / b[2 * i];
        }
        for (int64_t d = n_outer - 1; d >= 0; --d) {
            ++coords[d];
            ao += as[d];
            bo += bs[d];
            if (coords[d] < dims[d]) break;
            ao -= coords[d] * as[d];
            bo -= coords[d] * bs[d];
            coords[d] = 0;
        }
    }
}
#endif

template <int Op>
static bool try_binary_stride2_f32(const Tensor& self, const Tensor& other,
                                   float alpha, Tensor& out) {
    if (self.dtype() != DType::Float32 || other.dtype() != DType::Float32 ||
        self.dim() < 1 || self.dim() > 16 || self.shape() != other.shape()) {
        return false;
    }
    const int64_t nd = self.dim();
    if (self.stride(nd - 1) != 2 || other.stride(nd - 1) != 2) return false;
    const int64_t inner = self.size(nd - 1);
    if (inner < 8) return false;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!cpu_has_avx2f()) return false;
#elif !defined(__aarch64__)
    return false;
#endif
    const int64_t numel = self.numel();
    if (numel == 0) return false;
    int64_t dims[16], as[16], bs[16];
    for (int64_t d = 0; d < nd; ++d) {
        dims[d] = self.size(d);
        as[d] = self.stride(d);
        bs[d] = other.stride(d);
    }
    out = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                        DType::Float32, self.device());
    const int64_t outer = numel / inner;
    const int64_t n_outer = nd - 1;
    float* dst_base = out.data_ptr<float>();
    const float* a_base = self.data_ptr<float>();
    const float* b_base = other.data_ptr<float>();
    auto run = [&](int64_t r0, int64_t r1) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        binary_stride2_rows_f32_avx2<Op>(
            dst_base, a_base, as, b_base, bs, dims, n_outer, inner, r0, r1, alpha);
#elif defined(__aarch64__)
        binary_stride2_rows_f32_neon<Op>(
            dst_base, a_base, as, b_base, bs, dims, n_outer, inner, r0, r1, alpha);
#endif
    };
    if (numel <= 32768 || outer <= 1) {
        run(0, outer);
    } else {
        const int64_t row_grain = std::max<int64_t>(1, 16384 / std::max<int64_t>(inner, 1));
        parallel_for(0, outer, row_grain, run);
    }
    return true;
}

Tensor add_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    const bool both_contig = self.is_contiguous() && other.is_contiguous();
    if (!both_contig) {
        Tensor s2_out;
        if (try_binary_stride2_f32<0>(self, other, alpha.to<float>(), s2_out)) {
            return s2_out;
        }
    }
#if defined(__x86_64__)
    bool plain_layout = true;
#ifdef USE_ONEDNN
    plain_layout =
        !self.unsafeGetTensorImpl()->has_onednn_md() &&
        !other.unsafeGetTensorImpl()->has_onednn_md();
#endif
    if (plain_layout && self.dtype() == DType::Float32 &&
        other.dtype() == DType::Float32 && !alpha.isComplex() &&
        both_contig) {
        const float fast_alpha = alpha.to<float>();
        if (self.sizes() == other.sizes() &&
            (cpu_has_avx512() || cpu_has_avx2f())) {
            Tensor result = alloc_contiguous_cpu_arith(self, DType::Float32);
            const int64_t n = self.numel();
            const float* a = self.data_ptr<float>();
            const float* b = other.data_ptr<float>();
            float* y = result.data_ptr<float>();
            if (n == 1) {
                y[0] = (fast_alpha == 1.0f) ? (a[0] + b[0]) : (a[0] + fast_alpha * b[0]);
                return result;
            }
            if (cpu_has_avx512() && (fast_alpha == 1.0f || fast_alpha == -1.0f)) {
                if (n <= kArithGrain) {
                    if (fast_alpha == 1.0f) add_f32_avx512(a, b, y, n);
                    else sub_f32_avx512(a, b, y, n);
                } else {
                    parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                        if (fast_alpha == 1.0f) add_f32_avx512(a + begin, b + begin, y + begin, end - begin);
                        else sub_f32_avx512(a + begin, b + begin, y + begin, end - begin);
                    });
                }
            } else {
                binary_f32_contiguous(BIN_ADD, a, b, y, n, fast_alpha);
            }
            return result;
        }
        Tensor bcast_out;
        if (try_broadcast_3d_fast_f32(BIN_ADD, self, other, fast_alpha, bcast_out)) {
            return bcast_out;
        }
    }

    if (plain_layout && (cpu_has_avx512() || cpu_has_avx2f()) &&
        (self.dtype() == DType::ComplexFloat || self.dtype() == DType::ComplexDouble) &&
        other.dtype() == self.dtype() && self.shape() == other.shape() &&
        self.is_contiguous() && other.is_contiguous() && !alpha.isComplex()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), self.dtype(),
            self.device());
        if (self.dtype() == DType::ComplexFloat) {
            binary_f32_contiguous(
                BIN_ADD,
                reinterpret_cast<const float*>(self.data_ptr<complex<float>>()),
                reinterpret_cast<const float*>(other.data_ptr<complex<float>>()),
                reinterpret_cast<float*>(result.data_ptr<complex<float>>()),
                self.numel() * 2, alpha.to<float>());
        } else {
            binary_f64_contiguous(
                BIN_ADD,
                reinterpret_cast<const double*>(self.data_ptr<complex<double>>()),
                reinterpret_cast<const double*>(other.data_ptr<complex<double>>()),
                reinterpret_cast<double*>(result.data_ptr<complex<double>>()),
                self.numel() * 2, alpha.to<double>());
        }
        return result;
    }

    // Operands that share one dense layout stream flat in storage order:
    // allocate the result with the same strides so a permuted pair (e.g.
    // two transposes) runs one unit-stride pass instead of gathering a
    // cache line per element.  A pair that is already packed needs neither
    // the stride list nor the re-view: the canonical strides the answer is
    // allocated with are the ones its operands are read with.
    if (plain_layout && (cpu_has_avx512() || cpu_has_avx2f()) &&
        (self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        other.dtype() == self.dtype() && self.shape() == other.shape() &&
        !alpha.isComplex()) {
        const std::vector<int64_t> sizes =
            static_cast<std::vector<int64_t>>(self.shape());
        const bool packed = self.is_contiguous() && other.is_contiguous();
        std::vector<int64_t> strides;
        bool shared_layout = packed;
        if (!packed) {
            strides = static_cast<std::vector<int64_t>>(self.strides());
            shared_layout =
                strides == static_cast<std::vector<int64_t>>(other.strides()) &&
                SizesAndStrides::is_non_overlapping_and_dense(sizes, strides);
        }
        if (shared_layout) {
            Tensor result = Tensor::empty(sizes, self.dtype(), self.device());
            if (!packed) {
                result = result.as_strided(sizes, strides, 0);
            }
            const int64_t n = self.numel();
            // One unit-stride pass over the whole extent still has to be cut
            // into per-thread ranges: the flat loop saturates a single core's
            // share of the memory system well before the part is busy.
            if (self.dtype() == DType::Float32) {
                const float alpha_val = alpha.to<float>();
                const float* self_ptr = self.data_ptr<float>();
                const float* other_ptr = other.data_ptr<float>();
                float* result_ptr = result.data_ptr<float>();
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                    binary_f32_vec(BIN_ADD, self_ptr + begin, other_ptr + begin,
                                   result_ptr + begin, end - begin, alpha_val);
                });
            } else {
                const double alpha_val = alpha.toDouble();
                const double* self_ptr = self.data_ptr<double>();
                const double* other_ptr = other.data_ptr<double>();
                double* result_ptr = result.data_ptr<double>();
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                    binary_f64_vec(BIN_ADD, self_ptr + begin, other_ptr + begin,
                                   result_ptr + begin, end - begin, alpha_val);
                });
            }
            return result;
        }
    }
#elif defined(__aarch64__)
    if (both_contig && self.dtype() == DType::Float32 && other.dtype() == DType::Float32 &&
        !alpha.isComplex()) {
        if (self.sizes() == other.sizes()) {
            Tensor result = alloc_contiguous_cpu_arith(self, DType::Float32);
            const int64_t n = self.numel();
            const float fast_alpha = alpha.to<float>();
            if (n == 1) {
                result.data_ptr<float>()[0] =
                    (fast_alpha == 1.0f)
                        ? (self.data_ptr<float>()[0] + other.data_ptr<float>()[0])
                        : (self.data_ptr<float>()[0] + fast_alpha * other.data_ptr<float>()[0]);
                return result;
            }
            binary_f32_contiguous(BIN_ADD, self.data_ptr<float>(),
                                  other.data_ptr<float>(),
                                  result.data_ptr<float>(), n, fast_alpha);
            return result;
        }
        Tensor bcast_out;
        if (try_broadcast_3d_fast_f32(BIN_ADD, self, other, alpha.to<float>(), bcast_out)) {
            return bcast_out;
        }
    } else if (both_contig && self.dtype() == DType::Float64 && other.dtype() == DType::Float64 &&
               self.sizes() == other.sizes() && !alpha.isComplex()) {
        Tensor result = alloc_contiguous_cpu_arith(self, DType::Float64);
        binary_f64_contiguous(BIN_ADD, self.data_ptr<double>(),
                              other.data_ptr<double>(),
                              result.data_ptr<double>(), self.numel(),
                              alpha.toDouble());
        return result;
    }
#endif
    #ifdef USE_ONEDNN
    if (OneDNNContext::is_enabled()) {
        const auto& self_impl = self.unsafeGetTensorImpl();
        const auto& other_impl = other.unsafeGetTensorImpl();
        bool self_blocked = self_impl->has_onednn_md();
        bool other_blocked = other_impl->has_onednn_md();

        if (self_blocked || other_blocked) {
            bool match = false;
            if (self_blocked && other_blocked) {
                auto md1 = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
                auto md2 = std::static_pointer_cast<dnnl::memory::desc>(other_impl->get_onednn_md());
                if (*md1 == *md2) match = true;
            }

            if (match) {
                 // Optimization: Treat as contiguous 1D array
                 auto md = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());

                 std::vector<int64_t> out_shape = broadcast_shapes(self.sizes(), other.sizes());

                 DType result_dtype = promoteTypes(self.dtype(), other.dtype());
                 if (alpha.isFloatingPoint() && !isFloatingType(result_dtype)) {
                     result_dtype = promoteTypes(result_dtype, DType::Float32);
                 }
                 Tensor result = Tensor::empty(out_shape, result_dtype, self.device());

                 size_t req_size = md->get_size();
                 if (result.numel() * sizeof(float) < req_size) {
                      Allocator* allocator = getAllocator(result.device().type());
                      Storage new_storage(req_size, allocator);
                      result.unsafeGetTensorImpl()->set_storage(new_storage);
                 }
                 result.unsafeGetTensorImpl()->set_onednn_md(self_impl->get_onednn_md());

                 int64_t n = req_size / sizeof(float);
                 float alpha_val = alpha.to<float>();
                 float* r_ptr = result.data_ptr<float>();
                 const float* s_ptr = self.data_ptr<float>();
                 const float* o_ptr = other.data_ptr<float>();

                 // Reuse AVX logic
                 #if defined(__AVX512F__)
                 if (std::abs(alpha_val - 1.0f) < 1e-6) {
                      parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                      for (int64_t i = begin; i < end; i += 16) {
                          if (i + 16 <= end) {
                              __m512 a = _mm512_loadu_ps(s_ptr + i);
                              __m512 b = _mm512_loadu_ps(o_ptr + i);
                              _mm512_storeu_ps(r_ptr + i, _mm512_add_ps(a, b));
                          } else {
                              for (int64_t j = i; j < end; ++j) r_ptr[j] = s_ptr[j] + o_ptr[j];
                          }
                      }
                      });
                 } else if (std::abs(alpha_val + 1.0f) < 1e-6) {
                      parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                      for (int64_t i = begin; i < end; i += 16) {
                          if (i + 16 <= end) {
                              __m512 a = _mm512_loadu_ps(s_ptr + i);
                              __m512 b = _mm512_loadu_ps(o_ptr + i);
                              _mm512_storeu_ps(r_ptr + i, _mm512_sub_ps(a, b));
                          } else {
                              for (int64_t j = i; j < end; ++j) r_ptr[j] = s_ptr[j] - o_ptr[j];
                          }
                      }
                      });
                 } else {
                      __m512 valpha = _mm512_set1_ps(alpha_val);
                      parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                      for (int64_t i = begin; i < end; i += 16) {
                          if (i + 16 <= end) {
                              __m512 a = _mm512_loadu_ps(s_ptr + i);
                              __m512 b = _mm512_loadu_ps(o_ptr + i);
                              _mm512_storeu_ps(r_ptr + i, _mm512_fmadd_ps(valpha, b, a));
                          } else {
                              for (int64_t j = i; j < end; ++j) r_ptr[j] = s_ptr[j] + alpha_val * o_ptr[j];
                          }
                      }
                      });
                 }
                 #elif defined(__AVX2__)
                 if (std::abs(alpha_val - 1.0f) < 1e-6) {
                      parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                      for (int64_t i = begin; i < end; i += 8) {
                          if (i + 8 <= end) {
                              __m256 a = _mm256_loadu_ps(s_ptr + i);
                              __m256 b = _mm256_loadu_ps(o_ptr + i);
                              _mm256_storeu_ps(r_ptr + i, _mm256_add_ps(a, b));
                          } else {
                              for (int64_t j = i; j < end; ++j) r_ptr[j] = s_ptr[j] + o_ptr[j];
                          }
                      }
                      });
                 } else if (std::abs(alpha_val + 1.0f) < 1e-6) {
                      parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                      for (int64_t i = begin; i < end; i += 8) {
                          if (i + 8 <= end) {
                              __m256 a = _mm256_loadu_ps(s_ptr + i);
                              __m256 b = _mm256_loadu_ps(o_ptr + i);
                              _mm256_storeu_ps(r_ptr + i, _mm256_sub_ps(a, b));
                          } else {
                              for (int64_t j = i; j < end; ++j) r_ptr[j] = s_ptr[j] - o_ptr[j];
                          }
                      }
                      });
                 } else {
                      __m256 valpha = _mm256_set1_ps(alpha_val);
                      parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                      for (int64_t i = begin; i < end; i += 8) {
                          if (i + 8 <= end) {
                              __m256 a = _mm256_loadu_ps(s_ptr + i);
                              __m256 b = _mm256_loadu_ps(o_ptr + i);
                              _mm256_storeu_ps(r_ptr + i, _mm256_add_ps(a, _mm256_mul_ps(valpha, b)));
                          } else {
                              for (int64_t j = i; j < end; ++j) r_ptr[j] = s_ptr[j] + alpha_val * o_ptr[j];
                          }
                      }
                      });
                 }
                 #else
                 for(int64_t i=0; i<n; ++i) r_ptr[i] = s_ptr[i] + alpha_val * o_ptr[i];
                 #endif
                 
                 return result;
            } else {
                 // Reorder to NCHW
                 auto& eng = OneDNNContext::get_engine();
                 auto& s = OneDNNContext::get_stream();
                 
                 Tensor self_nchw = self;
                 if (self_blocked) {
                      auto md = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
                      dnnl::memory::dims dims = static_cast<std::vector<int64_t>>(self.shape());
                      auto nchw_md = dnnl::memory::desc(dims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::nchw);
                      self_nchw = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
                      auto src_mem = dnnl::memory(*md, eng, self.data_ptr<float>());
                      auto dst_mem = dnnl::memory(nchw_md, eng, self_nchw.data_ptr<float>());
                      dnnl::reorder(src_mem, dst_mem).execute(s, src_mem, dst_mem);
                 }
                 
                 Tensor other_nchw = other;
                 if (other_blocked) {
                      auto md = std::static_pointer_cast<dnnl::memory::desc>(other_impl->get_onednn_md());
                      dnnl::memory::dims dims = static_cast<std::vector<int64_t>>(other.shape());
                      auto nchw_md = dnnl::memory::desc(dims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::nchw);
                      other_nchw = Tensor::empty(static_cast<std::vector<int64_t>>(other.shape()), other.dtype(), other.device());
                      auto src_mem = dnnl::memory(*md, eng, other.data_ptr<float>());
                      auto dst_mem = dnnl::memory(nchw_md, eng, other_nchw.data_ptr<float>());
                      dnnl::reorder(src_mem, dst_mem).execute(s, src_mem, dst_mem);
                 }
                 if (self_blocked || other_blocked) s.wait();
                 
                 return add_kernel(self_nchw, other_nchw, alpha);
            }
        }
    }
    #endif

    std::vector<int64_t> out_shape = broadcast_shapes(self.sizes(), other.sizes());
    DType result_dtype = native::result_type(self, other);
    if (alpha.isFloatingPoint() && !isFloatingType(result_dtype)) {
        result_dtype = promoteTypes(result_dtype, DType::Float32);
    }
    Tensor result = empty_binary_result(self, other, out_shape, result_dtype);

    bool optimized = false;
    // Flat iteration needs one consistent storage order: channels-last
    // operands are consumed in their own physical order, everything else
    // normalizes to row-major.
    const bool flat_cl = binary_keep_channels_last(self, other) &&
                         result.is_contiguous(MemoryFormat::ChannelsLast);
    // A strided pair that is unit-stride or zero-stride (expanded/broadcast)
    // along its last dimension is left to the vector branch of the iterator
    // path: each run gets the wide vector or broadcast-scalar loop without
    // allocating contiguous copies (e.g. expanded scalar grads from SumBackward).
    const bool fast_iter_last_dim =
        self.dim() > 0 && other.dim() > 0 &&
        self.size(self.dim() - 1) >= 8 &&
        (self.stride(self.dim() - 1) == 1 || self.stride(self.dim() - 1) == 0) &&
        (other.stride(other.dim() - 1) == 1 || other.stride(other.dim() - 1) == 0);
    const bool defer_strided_pair =
        fast_iter_last_dim && !flat_cl && !(self.is_contiguous() && other.is_contiguous());
    // Optimization for same-shape tensors already laid out in one physical order
    if (result_dtype == DType::Float32 &&
        self.dtype() == DType::Float32 &&
        other.dtype() == DType::Float32 &&
        self.shape() == other.shape() &&
        !defer_strided_pair) {

        // Create contiguous accessors (might trigger copy)
        Tensor self_contig = (flat_cl || self.is_contiguous()) ? self : self.contiguous();
        Tensor other_contig = (flat_cl || other.is_contiguous()) ? other : other.contiguous();
        // Result matches the chosen order (allocated channels-last above when
        // both operands are channels-last), but check to be safe or if passed in
        Tensor result_contig = (flat_cl || result.is_contiguous()) ? result : result.contiguous();

        int64_t n = self_contig.numel();
        float alpha_val = alpha.to<float>();
        float* r_ptr = result_contig.data_ptr<float>();
        const float* s_ptr = self_contig.data_ptr<float>();
        const float* o_ptr = other_contig.data_ptr<float>();

#if defined(__x86_64__)
        // AVX-512 / AVX2 runtime dispatch: full-width add for any alpha.
        // Avoids MKL VML's internal OpenMP team spawn overhead on small tensors.
        if (cpu_has_avx512()) {
            if (alpha_val == 1.0f) {
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                    add_f32_avx512(s_ptr + begin, o_ptr + begin, r_ptr + begin,
                                   end - begin);
                });
            } else {
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                    binary_f32_avx512(BIN_ADD, s_ptr + begin, o_ptr + begin,
                                      r_ptr + begin, end - begin, alpha_val);
                });
            }
            optimized = true;
        } else if (cpu_has_avx2f()) {
            binary_f32_contiguous(BIN_ADD, s_ptr, o_ptr, r_ptr, n, alpha_val);
            optimized = true;
        }
#elif defined(__aarch64__)
        binary_f32_contiguous(BIN_ADD, s_ptr, o_ptr, r_ptr, n, alpha_val);
        optimized = true;
#endif
        #ifdef USE_MKL
        if (!optimized && n >= GRAIN_SIZE) {
            if (std::abs(alpha_val - 1.0f) < 1e-6) {
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                    if (begin < end) {
                        vsAdd(end - begin, s_ptr + begin, o_ptr + begin, r_ptr + begin);
                    }
                });
                optimized = true;
            } else if (std::abs(alpha_val + 1.0f) < 1e-6) {
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                    if (begin < end) {
                        vsSub(end - begin, s_ptr + begin, o_ptr + begin, r_ptr + begin);
                    }
                });
                optimized = true;
            }
        }
        #endif
        
        if (!optimized) {
            #if defined(__AVX512F__)
            if (std::abs(alpha_val - 1.0f) < 1e-6) {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 16) {
                     if (i + 16 <= end) {
                         __m512 a = _mm512_loadu_ps(s_ptr + i);
                         __m512 b = _mm512_loadu_ps(o_ptr + i);
                         _mm512_storeu_ps(r_ptr + i, _mm512_add_ps(a, b));
                     } else {
                         for (int64_t j = i; j < end; ++j) r_ptr[j] = s_ptr[j] + o_ptr[j];
                     }
                 }
                 });
            } else if (std::abs(alpha_val + 1.0f) < 1e-6) {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 16) {
                     if (i + 16 <= end) {
                         __m512 a = _mm512_loadu_ps(s_ptr + i);
                         __m512 b = _mm512_loadu_ps(o_ptr + i);
                         _mm512_storeu_ps(r_ptr + i, _mm512_sub_ps(a, b));
                     } else {
                         for (int64_t j = i; j < end; ++j) r_ptr[j] = s_ptr[j] - o_ptr[j];
                     }
                 }
                 });
            } else {
                 __m512 valpha = _mm512_set1_ps(alpha_val);
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 16) {
                     if (i + 16 <= end) {
                         __m512 a = _mm512_loadu_ps(s_ptr + i);
                         __m512 b = _mm512_loadu_ps(o_ptr + i);
                         _mm512_storeu_ps(r_ptr + i, _mm512_fmadd_ps(valpha, b, a));
                     } else {
                         for (int64_t j = i; j < end; ++j) r_ptr[j] = s_ptr[j] + alpha_val * o_ptr[j];
                     }
                 }
                 });
            }
            #elif defined(__AVX2__)
            #if defined(_M_X64)
            // MSVC: this TU is /arch:AVX2, so the 8-wide loop below is what the
            // compiler can inline; on an AVX-512 host the tier-compiled stub
            // runs the same sum at full width.  Plain + and - only -- the alpha
            // forms keep the loop.
            if (self_contig.is_contiguous() && other_contig.is_contiguous() &&
                result_contig.is_contiguous() &&
                (std::abs(alpha_val - 1.0f) < 1e-6 ||
                 std::abs(alpha_val + 1.0f) < 1e-6)) {
                const int code = std::abs(alpha_val - 1.0f) < 1e-6 ? kFlatAdd : kFlatSub;
                const int udt = static_cast<int>(DType::Float32);
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                    binary_vec_stub(DeviceType::CPU, s_ptr + begin, o_ptr + begin,
                                    r_ptr + begin, end - begin, code, udt);
                });
            } else
            #endif
            if (std::abs(alpha_val - 1.0f) < 1e-6) {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 8) {
                     if (i + 8 <= end) {
                         __m256 a = _mm256_loadu_ps(s_ptr + i);
                         __m256 b = _mm256_loadu_ps(o_ptr + i);
                         _mm256_storeu_ps(r_ptr + i, _mm256_add_ps(a, b));
                     } else {
                         for (int64_t j = i; j < end; ++j) r_ptr[j] = s_ptr[j] + o_ptr[j];
                     }
                 }
                 });
            } else if (std::abs(alpha_val + 1.0f) < 1e-6) {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 8) {
                     if (i + 8 <= end) {
                         __m256 a = _mm256_loadu_ps(s_ptr + i);
                         __m256 b = _mm256_loadu_ps(o_ptr + i);
                         _mm256_storeu_ps(r_ptr + i, _mm256_sub_ps(a, b));
                     } else {
                         for (int64_t j = i; j < end; ++j) r_ptr[j] = s_ptr[j] - o_ptr[j];
                     }
                 }
                 });
            } else {
                 __m256 valpha = _mm256_set1_ps(alpha_val);
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 8) {
                     if (i + 8 <= end) {
                         __m256 a = _mm256_loadu_ps(s_ptr + i);
                         __m256 b = _mm256_loadu_ps(o_ptr + i);
                         // Use mul+add instead of fmadd to be safe with AVX2 but no FMA3
                         _mm256_storeu_ps(r_ptr + i, _mm256_add_ps(a, _mm256_mul_ps(valpha, b)));
                     } else {
                         for (int64_t j = i; j < end; ++j) r_ptr[j] = s_ptr[j] + alpha_val * o_ptr[j];
                     }
                 }
                 });
            }
            #else
            if (std::abs(alpha_val - 1.0f) < 1e-6) {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; ++i) {
                     r_ptr[i] = s_ptr[i] + o_ptr[i];
                 }
                 });
             } else if (std::abs(alpha_val + 1.0f) < 1e-6) {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; ++i) {
                     r_ptr[i] = s_ptr[i] - o_ptr[i];
                 }
                 });
             } else {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; ++i) {
                     r_ptr[i] = s_ptr[i] + alpha_val * o_ptr[i];
                 }
                 });
             }
            #endif
            optimized = true;
        }
    }
    
#if defined(__x86_64__)
    // Native BF16/Half add: widen once, apply alpha in float32, and round once
    // on store.  The generic TensorIterator path is scalar for these dtypes.
    if (narrow_binary_pair(self, other) && !alpha.isComplex()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), self.dtype(),
            self.device());
        if (narrow_binary_fill(result, self, other, BIN_ADD,
                               narrow_alpha(alpha.to<float>(),
                                            self.dtype()))) {
            return result;
        }
    }
#endif

    // AVX2 complex fast path (cpu/VecComplex.h): contiguous same-shape
    // add/sub with alpha == +/-1 (bit-identical to the generic path since
    // v_t(±1.0)*x == ±x exactly); other alphas keep the iterator loop.
    if (!optimized &&
        (self.dtype() == DType::ComplexFloat ||
         self.dtype() == DType::ComplexDouble) &&
        other.dtype() == self.dtype() && self.shape() == other.shape() &&
        self.numel() >= 4096) {
        const double a = alpha.toDouble();
        if (a == 1.0 || a == -1.0) {
            const bool flat_cl = binary_keep_channels_last(self, other);
            Tensor self_contig = (flat_cl || self.is_contiguous()) ? self : self.contiguous();
            Tensor other_contig = (flat_cl || other.is_contiguous()) ? other : other.contiguous();
            Tensor out = empty_binary_result(self, other,
                static_cast<std::vector<int64_t>>(self.shape()), self.dtype());
            const veccomplex::Op vop =
                a == 1.0 ? veccomplex::Op::Add : veccomplex::Op::Sub;
            if (veccomplex::try_binary(self_contig.data_ptr(),
                                       other_contig.data_ptr(), out.data_ptr(),
                                       self.numel(), self.dtype(), vop)) {
                return out;
            }
        }
    }

#if defined(__x86_64__)
    // AVX-512 runtime dispatch for float64 same-shape add (no fast path
    // existed before -- f64 went through the TensorIterator scalar loop).
    if (!optimized && cpu_has_avx512() &&
        result_dtype == DType::Float64 &&
        self.dtype() == DType::Float64 &&
        other.dtype() == DType::Float64 &&
        self.shape() == other.shape()) {
        const bool flat_cl = binary_keep_channels_last(self, other) &&
                             result.is_contiguous(MemoryFormat::ChannelsLast);
        Tensor self_contig = (flat_cl || self.is_contiguous()) ? self : self.contiguous();
        Tensor other_contig = (flat_cl || other.is_contiguous()) ? other : other.contiguous();
        Tensor result_contig = (flat_cl || result.is_contiguous()) ? result : result.contiguous();
        int64_t n = self_contig.numel();
        const double alpha_val = alpha.toDouble();
        double* r_ptr = result_contig.data_ptr<double>();
        const double* s_ptr = self_contig.data_ptr<double>();
        const double* o_ptr = other_contig.data_ptr<double>();
        if (alpha_val == 1.0) {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                add_f64_avx512(s_ptr + begin, o_ptr + begin, r_ptr + begin,
                               end - begin);
            });
        } else {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                binary_f64_avx512(BIN_ADD, s_ptr + begin, o_ptr + begin,
                                  r_ptr + begin, end - begin, alpha_val);
            });
        }
        optimized = true;
    }
#endif

    if (!optimized) {
        Tensor self_casted = (self.dtype() == result_dtype) ? self : self.to(result_dtype);
        Tensor other_casted = (other.dtype() == result_dtype) ? other : other.to(result_dtype);

#if defined(__x86_64__)
        if (result_dtype == DType::Float32 && (cpu_has_avx512() || cpu_has_avx2f()) &&
            try_broadcast_lastdim_f32_x86(BIN_ADD, self_casted, other_casted, result, alpha.to<float>())) {
            return result;
        }
#elif defined(__aarch64__)
        if (result_dtype == DType::Float32 &&
            try_broadcast_lastdim_f32_neon(BIN_ADD, self_casted, other_casted, result, alpha.to<float>())) {
            return result;
        }
#endif

        // alpha * y with per-dtype semantics; a template so the if constexpr
        // branches are truly discarded per instantiation.
        TensorIterator iter = TensorIterator::binary_op(result, self_casted, other_casted);

#if defined(__x86_64__)
        if (result_dtype == DType::Float32 && cpu_has_avx2f()) {
            binary_f32_ti_2d(iter, BIN_ADD, alpha.to<float>());
            optimized = true;
        } else if (result_dtype == DType::Float64 && cpu_has_avx2f()) {
            binary_f64_ti_2d(iter, BIN_ADD, alpha.toDouble());
            optimized = true;
        }
#elif defined(__aarch64__)
        if (result_dtype == DType::Float32) {
            binary_f32_ti_2d(iter, BIN_ADD, alpha.to<float>());
            optimized = true;
        } else if (result_dtype == DType::Float64) {
            binary_f64_ti_2d(iter, BIN_ADD, alpha.toDouble());
            optimized = true;
        }
#endif

        if (!optimized) {
        #define TI_ALPHA_CASE(ctype, name) \
        case DType::name: { \
            using ctype_ = ctype; \
            iter.for_each([&alpha](char** data, const int64_t* strides, int64_t n) { \
                auto op = [alpha](ctype_ x, ctype_ y) -> ctype_ { \
                    return x + tp_alpha_scaled(alpha, y); \
                }; \
                for (int64_t i = 0; i < n; ++i) \
                    *reinterpret_cast<ctype_*>(data[0] + i * strides[0]) = op( \
                        *reinterpret_cast<const ctype_*>(data[1] + i * strides[1]), \
                        *reinterpret_cast<const ctype_*>(data[2] + i * strides[2])); \
            }); \
            break; \
        }
        switch (result_dtype) {
            TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TI_ALPHA_CASE)
            default: TP_THROW(TypeError, "add_out: unsupported dtype");
        }
        #undef TI_ALPHA_CASE
        }
    }
    return result;
}

Tensor& add_out_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha,
                       Tensor& out) {
    if (self.device() != other.device() || self.device() != out.device()) {
        TP_THROW(DeviceMismatchError,
                 "add.out: all tensors must be on the same device");
    }
    if (GradMode::is_enabled() &&
        (self.requires_grad() || other.requires_grad() || out.requires_grad())) {
        TP_THROW(RuntimeError,
                 "add.out: functions with out arguments do not support automatic differentiation");
    }

    const DType result_dtype =
        add_result_dtype(self.dtype(), other.dtype(), alpha);
    if (out.dtype() != result_dtype) {
        TP_THROW(RuntimeError,
                 "add.out: expected output dtype ",
                 static_cast<int>(result_dtype), ", but got ",
                 static_cast<int>(out.dtype()));
    }

    const std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(other.shape()));
    if (static_cast<std::vector<int64_t>>(out.shape()) == out_shape) {
        if (try_add_float_out(self, other, alpha, out) ||
            try_add_narrow_out(self, other, alpha, out) ||
            try_add_tensor_iterator_out(self, other, alpha, result_dtype, out)) {
            return out;
        }
    }

    Tensor result = add_kernel(self, other, alpha);
    if (out.shape() == result.shape()) {
        out.copy_(result);
    } else {
        out.unsafeGetTensorImpl()->copy_metadata_from(
            *result.unsafeGetTensorImpl());
    }
    return out;
}

Tensor add_relu_same_shape(const Tensor& self, const Tensor& other) {
    Tensor result = alloc_contiguous_cpu_arith(self, DType::Float32);
    const int64_t n = self.numel();
    const float* self_ptr = self.data_ptr<float>();
    const float* other_ptr = other.data_ptr<float>();
    float* result_ptr = result.data_ptr<float>();

    auto run_range = [&](int64_t begin, int64_t end) {
        const int64_t len = end - begin;
#if defined(__x86_64__)
        if (cpu_has_avx512()) {
            add_relu_f32_avx512(self_ptr + begin, other_ptr + begin, result_ptr + begin, len);
            return;
        }
        if (cpu_has_avx2f()) {
            add_relu_f32_avx2(self_ptr + begin, other_ptr + begin, result_ptr + begin, len);
            return;
        }
#elif defined(__aarch64__)
        const float* a = self_ptr + begin;
        const float* b = other_ptr + begin;
        float* y = result_ptr + begin;
        const float32x4_t zero = vdupq_n_f32(0.0f);
        int64_t i = 0;
        for (; i + 16 <= len; i += 16) {
            vst1q_f32(y + i,      vmaxq_f32(zero, vaddq_f32(vld1q_f32(a + i),      vld1q_f32(b + i))));
            vst1q_f32(y + i + 4,  vmaxq_f32(zero, vaddq_f32(vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4))));
            vst1q_f32(y + i + 8,  vmaxq_f32(zero, vaddq_f32(vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8))));
            vst1q_f32(y + i + 12, vmaxq_f32(zero, vaddq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12))));
        }
        for (; i + 4 <= len; i += 4) {
            vst1q_f32(y + i, vmaxq_f32(zero, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i))));
        }
        for (; i < len; ++i) {
            const float s = a[i] + b[i];
            y[i] = !(s <= 0.0f) ? s : 0.0f;
        }
        return;
#endif
        for (int64_t i = begin; i < end; ++i) {
            const float s = self_ptr[i] + other_ptr[i];
            result_ptr[i] = !(s <= 0.0f) ? s : 0.0f;
        }
    };
    if (n <= 32768) {
        run_range(0, n);
    } else {
        parallel_for(0, n, GRAIN_SIZE, run_range);
    }
    return result;
}

Tensor add_relu_cpu(const Tensor& self, const Tensor& other) {
    bool plain_layout = true;
#ifdef USE_ONEDNN
    plain_layout =
        !self.unsafeGetTensorImpl()->has_onednn_md() &&
        !other.unsafeGetTensorImpl()->has_onednn_md();
#endif
    if (self.dtype() == DType::Float32 && other.dtype() == DType::Float32 &&
        self.shape() == other.shape() && self.is_contiguous() &&
        other.is_contiguous() && plain_layout) {
        return add_relu_same_shape(self, other);
    }

    Tensor result = add_kernel(self, other, Scalar(1));
    return relu_inplace_kernel(result);
}

Tensor sub_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (self.dtype() == DType::Bool && other.dtype() == DType::Bool) {
        TP_THROW(RuntimeError,
                 "Subtraction, the `-` operator, with two bool tensors is not "
                 "supported. Use the `^` or `logical_xor()` operator instead.");
    }
    if (alpha.isFloatingPoint()) {
        return add_kernel(self, other, Scalar(-alpha.toDouble()));
    } else {
        if (alpha.isIntegral()) {
             return add_kernel(self, other, Scalar(-alpha.to<int64_t>()));
        }
        return add_kernel(self, other, Scalar(-alpha.to<double>()));
    }
}

Tensor mul_kernel(const Tensor& self, const Tensor& other) {
    const bool both_contig = self.is_contiguous() && other.is_contiguous();
    if (!both_contig) {
        Tensor s2_out;
        if (try_binary_stride2_f32<1>(self, other, 1.0f, s2_out)) {
            return s2_out;
        }
    }
#if defined(__x86_64__)
    // Operands that share one dense layout stream flat in storage order:
    // allocate the result with the same strides so a permuted pair (e.g.
    // two transposes) runs one unit-stride pass instead of gathering a
    // cache line per element.  A pair that is already packed needs neither
    // the stride list nor the re-view: the canonical strides the answer is
    // allocated with are the ones its operands are read with.
    bool plain_layout = true;
#ifdef USE_ONEDNN
    plain_layout =
        !self.unsafeGetTensorImpl()->has_onednn_md() &&
        !other.unsafeGetTensorImpl()->has_onednn_md();
#endif
    if (plain_layout && both_contig && self.dtype() == DType::Float32 &&
        other.dtype() == DType::Float32 && (cpu_has_avx512() || cpu_has_avx2f())) {
        if (self.sizes() == other.sizes()) {
            Tensor result = alloc_contiguous_cpu_arith(self, DType::Float32);
            binary_f32_contiguous(BIN_MUL, self.data_ptr<float>(),
                                  other.data_ptr<float>(),
                                  result.data_ptr<float>(), self.numel(), 1.0f);
            return result;
        }
        Tensor bcast_out;
        if (try_broadcast_3d_fast_f32(BIN_MUL, self, other, 1.0f, bcast_out)) {
            return bcast_out;
        }
    }
    if (plain_layout && (cpu_has_avx512() || cpu_has_avx2f()) &&
        (self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        other.dtype() == self.dtype() && self.shape() == other.shape()) {
        const std::vector<int64_t> sizes =
            static_cast<std::vector<int64_t>>(self.shape());
        const bool packed = self.is_contiguous() && other.is_contiguous();
        std::vector<int64_t> strides;
        bool shared_layout = packed;
        if (!packed) {
            strides = static_cast<std::vector<int64_t>>(self.strides());
            shared_layout =
                strides == static_cast<std::vector<int64_t>>(other.strides()) &&
                SizesAndStrides::is_non_overlapping_and_dense(sizes, strides);
        }
        if (shared_layout) {
            Tensor result = Tensor::empty(sizes, self.dtype(), self.device());
            if (!packed) {
                result = result.as_strided(sizes, strides, 0);
            }
            const int64_t n = self.numel();
            if (self.dtype() == DType::Float32) {
                binary_f32_contiguous(BIN_MUL, self.data_ptr<float>(),
                                      other.data_ptr<float>(),
                                      result.data_ptr<float>(), n, 1.0f);
            } else {
                binary_f64_contiguous(BIN_MUL, self.data_ptr<double>(),
                                      other.data_ptr<double>(),
                                      result.data_ptr<double>(), n, 1.0);
            }
            return result;
        }
    }
#elif defined(__aarch64__)
    if (both_contig && self.dtype() == DType::Float32 && other.dtype() == DType::Float32) {
        if (self.sizes() == other.sizes()) {
            Tensor result = alloc_contiguous_cpu_arith(self, DType::Float32);
            binary_f32_contiguous(BIN_MUL, self.data_ptr<float>(),
                                  other.data_ptr<float>(),
                                  result.data_ptr<float>(), self.numel(), 1.0f);
            return result;
        }
        Tensor bcast_out;
        if (try_broadcast_3d_fast_f32(BIN_MUL, self, other, 1.0f, bcast_out)) {
            return bcast_out;
        }
    } else if (both_contig && self.dtype() == DType::Float64 && other.dtype() == DType::Float64 &&
               self.sizes() == other.sizes()) {
        Tensor result = alloc_contiguous_cpu_arith(self, DType::Float64);
        binary_f64_contiguous(BIN_MUL, self.data_ptr<double>(),
                              other.data_ptr<double>(),
                              result.data_ptr<double>(), self.numel(), 1.0);
        return result;
    }
#endif
    #ifdef USE_ONEDNN
    if (OneDNNContext::is_enabled()) {
        const auto& self_impl = self.unsafeGetTensorImpl();
        const auto& other_impl = other.unsafeGetTensorImpl();
        bool self_blocked = self_impl->has_onednn_md();
        bool other_blocked = other_impl->has_onednn_md();

        if (self_blocked || other_blocked) {
            bool match = false;
            if (self_blocked && other_blocked) {
                auto md1 = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
                auto md2 = std::static_pointer_cast<dnnl::memory::desc>(other_impl->get_onednn_md());
                if (*md1 == *md2) match = true;
            }

            if (match) {
                 auto md = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
                 std::vector<int64_t> out_shape = broadcast_shapes(self.sizes(), other.sizes());
                 DType result_dtype = promoteTypes(self.dtype(), other.dtype());
                 Tensor result = Tensor::empty(out_shape, result_dtype, self.device());

                 size_t req_size = md->get_size();
                 if (result.numel() * sizeof(float) < req_size) {
                      Allocator* allocator = getAllocator(result.device().type());
                      Storage new_storage(req_size, allocator);
                      result.unsafeGetTensorImpl()->set_storage(new_storage);
                 }
                 result.unsafeGetTensorImpl()->set_onednn_md(self_impl->get_onednn_md());

                 int64_t n = req_size / sizeof(float);
                 float* r_ptr = result.data_ptr<float>();
                 const float* s_ptr = self.data_ptr<float>();
                 const float* o_ptr = other.data_ptr<float>();

                 #if defined(__AVX512F__)
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 16) {
                     if (i + 16 <= end) {
                         __m512 a = _mm512_loadu_ps(s_ptr + i);
                         __m512 b = _mm512_loadu_ps(o_ptr + i);
                         _mm512_storeu_ps(r_ptr + i, _mm512_mul_ps(a, b));
                     } else {
                         for (int64_t j = i; j < end; ++j) r_ptr[j] = s_ptr[j] * o_ptr[j];
                     }
                 }
                 });
                 #elif defined(__AVX2__)
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 8) {
                     if (i + 8 <= end) {
                         __m256 a = _mm256_loadu_ps(s_ptr + i);
                         __m256 b = _mm256_loadu_ps(o_ptr + i);
                         _mm256_storeu_ps(r_ptr + i, _mm256_mul_ps(a, b));
                     } else {
                         for (int64_t j = i; j < end; ++j) r_ptr[j] = s_ptr[j] * o_ptr[j];
                     }
                 }
                 });
                 #else
                 for(int64_t i=0; i<n; ++i) r_ptr[i] = s_ptr[i] * o_ptr[i];
                 #endif
                 return result;
            } else {
                 // Reorder to NCHW
                 auto& eng = OneDNNContext::get_engine();
                 auto& s = OneDNNContext::get_stream();
                 
                 Tensor self_nchw = self;
                 if (self_blocked) {
                      auto md = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
                      dnnl::memory::dims dims = static_cast<std::vector<int64_t>>(self.shape());
                      auto nchw_md = dnnl::memory::desc(dims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::nchw);
                      self_nchw = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
                      auto src_mem = dnnl::memory(*md, eng, self.data_ptr<float>());
                      auto dst_mem = dnnl::memory(nchw_md, eng, self_nchw.data_ptr<float>());
                      dnnl::reorder(src_mem, dst_mem).execute(s, src_mem, dst_mem);
                 }
                 
                 Tensor other_nchw = other;
                 if (other_blocked) {
                      auto md = std::static_pointer_cast<dnnl::memory::desc>(other_impl->get_onednn_md());
                      dnnl::memory::dims dims = static_cast<std::vector<int64_t>>(other.shape());
                      auto nchw_md = dnnl::memory::desc(dims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::nchw);
                      other_nchw = Tensor::empty(static_cast<std::vector<int64_t>>(other.shape()), other.dtype(), other.device());
                      auto src_mem = dnnl::memory(*md, eng, other.data_ptr<float>());
                      auto dst_mem = dnnl::memory(nchw_md, eng, other_nchw.data_ptr<float>());
                      dnnl::reorder(src_mem, dst_mem).execute(s, src_mem, dst_mem);
                 }
                 if (self_blocked || other_blocked) s.wait();
                 return mul_kernel(self_nchw, other_nchw);
            }
        }
    }
    #endif

#if defined(__x86_64__)
    if (narrow_binary_pair(self, other)) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), self.dtype(),
            self.device());
        if (narrow_binary_fill(result, self, other, BIN_MUL, 1.0f)) {
            return result;
        }
    }
#endif

    // AVX2 complex fast path (cpu/VecComplex.h): contiguous same-shape mul,
    // plus contiguous inner-broadcast (outer, inner) * (outer, 1) and
    // outer-broadcast (B, inner) * (1, inner).
    if ((self.dtype() == DType::ComplexFloat ||
         self.dtype() == DType::ComplexDouble) &&
        other.dtype() == self.dtype()) {
        if (self.shape() == other.shape() && self.numel() >= 4096) {
            auto self_contig = self.expect_contiguous();
            auto other_contig = other.expect_contiguous();
            Tensor out = Tensor::empty(
                static_cast<std::vector<int64_t>>(self.shape()), self.dtype(),
                self.device());
            if (veccomplex::try_binary(self_contig->data_ptr(),
                                       other_contig->data_ptr(), out.data_ptr(),
                                       self.numel(), self.dtype(),
                                       veccomplex::Op::Mul)) {
                return out;
            }
        } else if (self.is_contiguous() && other.is_contiguous() &&
                   self.dim() == other.dim() && self.dim() >= 2 &&
                   self.numel() > 0 && other.numel() > 0) {
            const int64_t nd = self.dim();
            // Outer-broadcast: (B, ...) * (1, ...) or (1, ...) * (B, ...)
            bool outer_bcast = true;
            for (int64_t d = 1; d < nd; ++d) {
                if (self.size(d) != other.size(d)) { outer_bcast = false; break; }
            }
            if (outer_bcast && ((self.size(0) == 1 && other.size(0) > 1) ||
                                (other.size(0) == 1 && self.size(0) > 1))) {
                const bool a_is_bcast = (self.size(0) == 1);
                const Tensor& big = a_is_bcast ? other : self;
                const Tensor& sml = a_is_bcast ? self : other;
                const int64_t B = big.size(0);
                const int64_t inner = sml.numel();
                Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(big.shape()),
                                           self.dtype(), self.device());
                const size_t esz = self.dtype() == DType::ComplexFloat
                    ? sizeof(complex<float>) : sizeof(complex<double>);
                const char* bp = static_cast<const char*>(big.data_ptr());
                const char* sp = static_cast<const char*>(sml.data_ptr());
                char* op_ptr = static_cast<char*>(out.data_ptr());
                bool ok = true;
                for (int64_t bi = 0; bi < B; ++bi) {
                    if (!veccomplex::try_binary(bp + bi * inner * esz, sp,
                                                op_ptr + bi * inner * esz,
                                                inner, self.dtype(),
                                                veccomplex::Op::Mul)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) return out;
            }
            // Inner-broadcast: (..., L) * (..., 1) or (..., 1) * (..., L)
            bool inner_bcast = true;
            for (int64_t d = 0; d < nd - 1; ++d) {
                if (self.size(d) != other.size(d)) { inner_bcast = false; break; }
            }
            if (inner_bcast && ((self.size(nd - 1) == 1 && other.size(nd - 1) > 1) ||
                                (other.size(nd - 1) == 1 && self.size(nd - 1) > 1))) {
                const bool a_is_bcast = (self.size(nd - 1) == 1);
                const Tensor& big = a_is_bcast ? other : self;
                const Tensor& sml = a_is_bcast ? self : other;
                const int64_t inner = big.size(nd - 1);
                const int64_t outer = sml.numel();
                Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(big.shape()),
                                           self.dtype(), self.device());
                const int64_t row_grain = std::max<int64_t>(1, GRAIN_SIZE / inner);
                if (self.dtype() == DType::ComplexFloat) {
                    const complex<float>* ap = big.data_ptr<complex<float>>();
                    const complex<float>* sp = sml.data_ptr<complex<float>>();
                    complex<float>* rp = out.data_ptr<complex<float>>();
                    parallel_for(0, outer, row_grain, [&](int64_t bg, int64_t ed) {
                        for (int64_t o = bg; o < ed; ++o) {
                            const float br = sp[o].real(), bi = sp[o].imag();
                            const complex<float>* row = ap + o * inner;
                            complex<float>* dst = rp + o * inner;
                            for (int64_t j = 0; j < inner; ++j) {
                                const float ar = row[j].real(), ai = row[j].imag();
                                dst[j] = complex<float>(ar * br - ai * bi, ar * bi + ai * br);
                            }
                        }
                    });
                } else {
                    const complex<double>* ap = big.data_ptr<complex<double>>();
                    const complex<double>* sp = sml.data_ptr<complex<double>>();
                    complex<double>* rp = out.data_ptr<complex<double>>();
                    parallel_for(0, outer, row_grain, [&](int64_t bg, int64_t ed) {
                        for (int64_t o = bg; o < ed; ++o) {
                            const double br = sp[o].real(), bi = sp[o].imag();
                            const complex<double>* row = ap + o * inner;
                            complex<double>* dst = rp + o * inner;
                            for (int64_t j = 0; j < inner; ++j) {
                                const double ar = row[j].real(), ai = row[j].imag();
                                dst[j] = complex<double>(ar * br - ai * bi, ar * bi + ai * br);
                            }
                        }
                    });
                }
                return out;
            }
        }
    }

#if defined(__x86_64__)
    // AVX-512 runtime dispatch: contiguous same-shape real mul.
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        other.dtype() == self.dtype() && self.shape() == other.shape() &&
        self.numel() >= 4096 && cpu_has_avx512()) {
        auto a = self.expect_contiguous();
        auto b = other.expect_contiguous();
        Tensor out = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), self.dtype(),
            self.device());
        const bool f32 = self.dtype() == DType::Float32;
        parallel_for(0, self.numel(), GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            if (f32)
                binary_f32_avx512(BIN_MUL, a->data_ptr<float>() + begin,
                                  b->data_ptr<float>() + begin,
                                  out.data_ptr<float>() + begin, end - begin, 0.f);
            else
                binary_f64_avx512(BIN_MUL, a->data_ptr<double>() + begin,
                                  b->data_ptr<double>() + begin,
                                  out.data_ptr<double>() + begin, end - begin, 0.0);
        });
        return out;
    }
#endif

    auto op = [](auto a, auto b) { return a * b; };
    auto mkl_op = [](int n, float* a, float* b, float* y) {
        #ifdef USE_MKL
        vsMul(n, a, b, y);
        #endif
    };
#if defined(_M_X64)
    {
        Tensor flat;
        if (flat_binary_pair(self, other, kFlatMul, flat)) return flat;
    }
#endif
    return binary_op_kernel_impl(self, other, op, mkl_op, true, false, BIN_MUL);
}

Tensor div_kernel(const Tensor& self, const Tensor& other) {
    const bool both_contig = self.is_contiguous() && other.is_contiguous();
    if (!both_contig) {
        Tensor s2_out;
        if (try_binary_stride2_f32<2>(self, other, 1.0f, s2_out)) {
            return s2_out;
        }
    }
#if defined(__x86_64__)
    // Operands that share one dense layout stream flat in storage order:
    // allocate the result with the same strides so a permuted pair (e.g.
    // two transposes) runs one unit-stride pass instead of gathering a
    // cache line per element.  A pair that is already packed needs neither
    // the stride list nor the re-view: the canonical strides the answer is
    // allocated with are the ones its operands are read with.
    bool plain_layout = true;
#ifdef USE_ONEDNN
    plain_layout =
        !self.unsafeGetTensorImpl()->has_onednn_md() &&
        !other.unsafeGetTensorImpl()->has_onednn_md();
#endif
    if (plain_layout && both_contig && (cpu_has_avx512() || cpu_has_avx2f()) &&
        (self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        other.dtype() == self.dtype() && self.sizes() == other.sizes()) {
        Tensor result = alloc_contiguous_cpu_arith(self, self.dtype());
        const int64_t n = self.numel();
        if (self.dtype() == DType::Float32) {
            binary_f32_contiguous(BIN_DIV, self.data_ptr<float>(),
                                  other.data_ptr<float>(),
                                  result.data_ptr<float>(), n, 1.0f);
        } else {
            binary_f64_contiguous(BIN_DIV, self.data_ptr<double>(),
                                  other.data_ptr<double>(),
                                  result.data_ptr<double>(), n, 1.0);
        }
        return result;
    }
    if (plain_layout && (cpu_has_avx512() || cpu_has_avx2f()) &&
        (self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        other.dtype() == self.dtype() && self.shape() == other.shape()) {
        const std::vector<int64_t> sizes =
            static_cast<std::vector<int64_t>>(self.shape());
        const bool packed = both_contig;
        std::vector<int64_t> strides;
        bool shared_layout = packed;
        if (!packed) {
            strides = static_cast<std::vector<int64_t>>(self.strides());
            shared_layout =
                strides == static_cast<std::vector<int64_t>>(other.strides()) &&
                SizesAndStrides::is_non_overlapping_and_dense(sizes, strides);
        }
        if (shared_layout) {
            Tensor result = Tensor::empty(sizes, self.dtype(), self.device());
            if (!packed) {
                result = result.as_strided(sizes, strides, 0);
            }
            const int64_t n = self.numel();
            if (self.dtype() == DType::Float32) {
                const float* self_ptr = self.data_ptr<float>();
                const float* other_ptr = other.data_ptr<float>();
                float* result_ptr = result.data_ptr<float>();
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                    binary_f32_vec(BIN_DIV, self_ptr + begin, other_ptr + begin,
                                   result_ptr + begin, end - begin, 1.0f);
                });
            } else {
                const double* self_ptr = self.data_ptr<double>();
                const double* other_ptr = other.data_ptr<double>();
                double* result_ptr = result.data_ptr<double>();
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                    binary_f64_vec(BIN_DIV, self_ptr + begin, other_ptr + begin,
                                   result_ptr + begin, end - begin, 1.0);
                });
            }
            return result;
        }
    }
#elif defined(__aarch64__)
    if (both_contig && (self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        other.dtype() == self.dtype() && self.sizes() == other.sizes()) {
        Tensor result = alloc_contiguous_cpu_arith(self, self.dtype());
        if (self.dtype() == DType::Float32) {
            binary_f32_contiguous(BIN_DIV, self.data_ptr<float>(),
                                  other.data_ptr<float>(),
                                  result.data_ptr<float>(), self.numel(), 1.0f);
        } else {
            binary_f64_contiguous(BIN_DIV, self.data_ptr<double>(),
                                  other.data_ptr<double>(),
                                  result.data_ptr<double>(), self.numel(), 1.0);
        }
        return result;
    }
#endif
    #ifdef USE_ONEDNN
    if (OneDNNContext::is_enabled()) {
        const auto& self_impl = self.unsafeGetTensorImpl();
        const auto& other_impl = other.unsafeGetTensorImpl();
        bool self_blocked = self_impl->has_onednn_md();
        bool other_blocked = other_impl->has_onednn_md();

        if (self_blocked || other_blocked) {
            bool match = false;
            if (self_blocked && other_blocked) {
                auto md1 = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
                auto md2 = std::static_pointer_cast<dnnl::memory::desc>(other_impl->get_onednn_md());
                if (*md1 == *md2) match = true;
            }

            if (match) {
                 auto md = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
                 std::vector<int64_t> out_shape = broadcast_shapes(self.sizes(), other.sizes());
                 DType result_dtype = promoteTypes(self.dtype(), other.dtype());
                 if (result_dtype != DType::Float32) result_dtype = DType::Float32; // Div always produces float
                 Tensor result = Tensor::empty(out_shape, result_dtype, self.device());

                 size_t req_size = md->get_size();
                 if (result.numel() * sizeof(float) < req_size) {
                      Allocator* allocator = getAllocator(result.device().type());
                      Storage new_storage(req_size, allocator);
                      result.unsafeGetTensorImpl()->set_storage(new_storage);
                 }
                 result.unsafeGetTensorImpl()->set_onednn_md(self_impl->get_onednn_md());

                 int64_t n = req_size / sizeof(float);
                 float* r_ptr = result.data_ptr<float>();
                 const float* s_ptr = self.data_ptr<float>();
                 const float* o_ptr = other.data_ptr<float>();

                 #if defined(__AVX512F__)
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 16) {
                     if (i + 16 <= end) {
                         __m512 a = _mm512_loadu_ps(s_ptr + i);
                         __m512 b = _mm512_loadu_ps(o_ptr + i);
                         _mm512_storeu_ps(r_ptr + i, _mm512_div_ps(a, b));
                     } else {
                         for (int64_t j = i; j < end; ++j) r_ptr[j] = s_ptr[j] / o_ptr[j];
                     }
                 }
                 });
                 #elif defined(__AVX2__)
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 8) {
                     if (i + 8 <= end) {
                         __m256 a = _mm256_loadu_ps(s_ptr + i);
                         __m256 b = _mm256_loadu_ps(o_ptr + i);
                         _mm256_storeu_ps(r_ptr + i, _mm256_div_ps(a, b));
                     } else {
                         for (int64_t j = i; j < end; ++j) r_ptr[j] = s_ptr[j] / o_ptr[j];
                     }
                 }
                 });
                 #else
                 for(int64_t i=0; i<n; ++i) r_ptr[i] = s_ptr[i] / o_ptr[i];
                 #endif
                 return result;
            } else {
                 // Reorder to NCHW
                 auto& eng = OneDNNContext::get_engine();
                 auto& s = OneDNNContext::get_stream();
                 
                 Tensor self_nchw = self;
                 if (self_blocked) {
                      auto md = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
                      dnnl::memory::dims dims = static_cast<std::vector<int64_t>>(self.shape());
                      auto nchw_md = dnnl::memory::desc(dims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::nchw);
                      self_nchw = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
                      auto src_mem = dnnl::memory(*md, eng, self.data_ptr<float>());
                      auto dst_mem = dnnl::memory(nchw_md, eng, self_nchw.data_ptr<float>());
                      dnnl::reorder(src_mem, dst_mem).execute(s, src_mem, dst_mem);
                 }
                 
                 Tensor other_nchw = other;
                 if (other_blocked) {
                      auto md = std::static_pointer_cast<dnnl::memory::desc>(other_impl->get_onednn_md());
                      dnnl::memory::dims dims = static_cast<std::vector<int64_t>>(other.shape());
                      auto nchw_md = dnnl::memory::desc(dims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::nchw);
                      other_nchw = Tensor::empty(static_cast<std::vector<int64_t>>(other.shape()), other.dtype(), other.device());
                      auto src_mem = dnnl::memory(*md, eng, other.data_ptr<float>());
                      auto dst_mem = dnnl::memory(nchw_md, eng, other_nchw.data_ptr<float>());
                      dnnl::reorder(src_mem, dst_mem).execute(s, src_mem, dst_mem);
                 }
                 if (self_blocked || other_blocked) s.wait();
                 return div_kernel(self_nchw, other_nchw);
            }
        }
    }
    #endif

#if defined(__x86_64__)
    if (narrow_binary_pair(self, other)) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), self.dtype(),
            self.device());
        if (narrow_binary_fill(result, self, other, BIN_DIV, 1.0f)) {
            return result;
        }
    }
#endif

    // AVX2 complex fast path (cpu/VecComplex.h): contiguous same-shape div
    if ((self.dtype() == DType::ComplexFloat ||
         self.dtype() == DType::ComplexDouble) &&
        other.dtype() == self.dtype() && self.shape() == other.shape() &&
        self.numel() >= 4096) {
        auto self_contig = self.expect_contiguous();
        auto other_contig = other.expect_contiguous();
        Tensor out = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), self.dtype(),
            self.device());
        if (veccomplex::try_binary(self_contig->data_ptr(),
                                   other_contig->data_ptr(), out.data_ptr(),
                                   self.numel(), self.dtype(),
                                   veccomplex::Op::Div)) {
            return out;
        }
    }

#if defined(__x86_64__)
    // AVX-512 runtime dispatch: contiguous same-shape real div (IEEE vdivps,
    // up here).
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        other.dtype() == self.dtype() && self.shape() == other.shape() &&
        self.numel() >= 4096 && cpu_has_avx512()) {
        auto a = self.expect_contiguous();
        auto b = other.expect_contiguous();
        Tensor out = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), self.dtype(),
            self.device());
        const bool f32 = self.dtype() == DType::Float32;
        parallel_for(0, self.numel(), GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            if (f32)
                binary_f32_avx512(BIN_DIV, a->data_ptr<float>() + begin,
                                  b->data_ptr<float>() + begin,
                                  out.data_ptr<float>() + begin, end - begin, 0.f);
            else
                binary_f64_avx512(BIN_DIV, a->data_ptr<double>() + begin,
                                  b->data_ptr<double>() + begin,
                                  out.data_ptr<double>() + begin, end - begin, 0.0);
        });
        return out;
    }
#endif

    auto op = [](auto a, auto b) {
        using T = std::decay_t<decltype(a)>;
        if constexpr (std::is_same_v<T, bool>) return static_cast<float>(a) / static_cast<float>(b);
        else if constexpr (is_complex_type_v<T>) {
            // Reduced-precision complex elements compute in their opmath
            // domain; float/double complex divide in their own precision.
            using F = opmath_type<T>;
            const F af(a.real(), a.imag());
            const F bf(b.real(), b.imag());
            const F rf = af / bf;
            return T(static_cast<typename T::value_type>(rf.real()),
                     static_cast<typename T::value_type>(rf.imag()));
        } else return a / b;
    };
    auto mkl_op = [](int n, float* a, float* b, float* y) {
        #ifdef USE_MKL
        vsDiv(n, a, b, y);
        #endif
    };
#if defined(_M_X64)
    {
        Tensor flat;
        if (flat_binary_pair(self, other, kFlatDiv, flat)) return flat;
    }
#endif
    return binary_op_kernel_impl(self, other, op, mkl_op, true, true, BIN_DIV);
}

// Stax pointwise fusion primitive.  Keep the generic path on the existing
// p10 kernels so broadcasting, promotion, layouts, and future devices retain
// their established semantics.  The contiguous float32 path is the hot path
// emitted by the Stax scheduler and performs one allocation and one parallel
// pass for mul+add.
Tensor fused_mul_add_kernel(const Tensor& self, const Tensor& other, const Tensor& addend) {
    if (self.device() == other.device() && self.device() == addend.device() &&
        self.dtype() == DType::Float32 && other.dtype() == DType::Float32 &&
        addend.dtype() == DType::Float32 && self.is_contiguous() &&
        other.is_contiguous() && addend.is_contiguous() &&
        self.shape() == other.shape() && self.shape() == addend.shape()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::Float32, self.device());
        const float* self_ptr = self.data_ptr<float>();
        const float* other_ptr = other.data_ptr<float>();
        const float* addend_ptr = addend.data_ptr<float>();
        float* result_ptr = result.data_ptr<float>();
        const int64_t n = self.numel();
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                result_ptr[i] = self_ptr[i] * other_ptr[i] + addend_ptr[i];
            }
        });
        return result;
    }

    return add_kernel(mul_kernel(self, other), addend, Scalar(1));
}

Tensor fused_mul_add_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& addend) {
    if (self.dtype() == DType::Float32 && self.is_contiguous()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::Float32, self.device());
        const float* self_ptr = self.data_ptr<float>();
        float* result_ptr = result.data_ptr<float>();
        const float mul_value = static_cast<float>(other.toDouble());
        const float add_value = static_cast<float>(addend.toDouble());
        const int64_t n = self.numel();
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                result_ptr[i] = self_ptr[i] * mul_value + add_value;
            }
        });
        return result;
    }

    return add_scalar_kernel(mul_scalar_kernel(self, other), addend, Scalar(1));
}

// --- Inplace Binary Kernels ---

Tensor& add_inplace_kernel(Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (other.is_sparse()) {
        return add_sparse_to_dense_cpu(self, other, alpha);
    }
    std::vector<int64_t> out_shape = broadcast_shapes(self.sizes(), other.sizes());

    if (static_cast<std::vector<int64_t>>(self.shape()) != out_shape) {
        TP_THROW(RuntimeError, "output with shape " + self.shape().toString() + " doesn't match the broadcast shape " + Size(out_shape).toString());
    }

    if (self.shape() != other.shape()) {
    }

#if defined(__x86_64__)
    if (narrow_binary_pair(self, other) && !alpha.isComplex()) {
        if (narrow_binary_inplace(self, other, BIN_ADD,
                                  narrow_alpha(alpha.to<float>(),
                                               self.dtype()))) {
            return self;
        }
    }

    // Muon's common mixed-precision update: FP32 parameter plus BF16 update.
    // Compute in FP32 and keep the destination dtype unchanged, matching the
    // native TensorIterator opmath path.
    if (self.dtype() == DType::Float32 && other.dtype() == DType::BFloat16 &&
        self.is_contiguous() && other.is_contiguous() &&
        self.shape() == other.shape() && !alpha.isComplex() &&
        cpu_has_avx512()) {
        f32_bf16_add_inplace_contiguous(
            self.data_ptr<float>(), other.data_ptr<BFloat16>(), self.numel(),
            alpha.to<float>());
        return self;
    }

    // Match the contiguous FP32 tensor-add path used by the native optimizer
    // kernels without paying the generic iterator or BLAS wrapper overhead.
    if (self.dtype() == DType::Float32 && other.dtype() == DType::Float32 &&
        self.is_contiguous() && other.is_contiguous() &&
        self.shape() == other.shape() && !alpha.isComplex() &&
        (cpu_has_avx512() || cpu_has_avx2f())) {
        binary_f32_contiguous(BIN_ADD, self.data_ptr<float>(),
                              other.data_ptr<float>(), self.data_ptr<float>(),
                              self.numel(), alpha.to<float>());
        return self;
    }
    if (self.dtype() == DType::Float64 && other.dtype() == DType::Float64 &&
        self.is_contiguous() && other.is_contiguous() &&
        self.shape() == other.shape() && !alpha.isComplex() &&
        (cpu_has_avx512() || cpu_has_avx2f())) {
        binary_f64_contiguous(BIN_ADD, self.data_ptr<double>(),
                              other.data_ptr<double>(), self.data_ptr<double>(),
                              self.numel(), alpha.to<double>());
        return self;
    }
    if (self.dtype() == DType::ComplexFloat && other.dtype() == DType::ComplexFloat &&
        self.is_contiguous() && other.is_contiguous() &&
        self.shape() == other.shape() && !alpha.isComplex() &&
        (cpu_has_avx512() || cpu_has_avx2f())) {
        auto* sp = reinterpret_cast<float*>(self.data_ptr<complex<float>>());
        const auto* op = reinterpret_cast<const float*>(other.data_ptr<complex<float>>());
        binary_f32_contiguous(BIN_ADD, sp, op, sp, self.numel() * 2, alpha.to<float>());
        return self;
    }
    if (self.dtype() == DType::ComplexDouble && other.dtype() == DType::ComplexDouble &&
        self.is_contiguous() && other.is_contiguous() &&
        self.shape() == other.shape() && !alpha.isComplex() &&
        (cpu_has_avx512() || cpu_has_avx2f())) {
        auto* sp = reinterpret_cast<double*>(self.data_ptr<complex<double>>());
        const auto* op = reinterpret_cast<const double*>(other.data_ptr<complex<double>>());
        binary_f64_contiguous(BIN_ADD, sp, op, sp, self.numel() * 2, alpha.to<double>());
        return self;
    }
#endif

    #ifdef USE_ONEDNN
    if (OneDNNContext::is_enabled()) {
        const auto& self_impl = self.unsafeGetTensorImpl();
        const auto& other_impl = other.unsafeGetTensorImpl();
        bool self_blocked = self_impl->has_onednn_md();
        bool other_blocked = other_impl->has_onednn_md();
        
        if (self_blocked && self.shape() != other.shape()) {
            // Broadcasting required. Unblock self (convert to dense).
            auto& eng = OneDNNContext::get_engine();
            auto& s = OneDNNContext::get_stream();
            auto md = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
            
            dnnl::memory::dims dims = static_cast<std::vector<int64_t>>(self.shape());
            auto nchw_md = dnnl::memory::desc(dims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::nchw);

            Tensor self_nchw = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
            auto src_mem = dnnl::memory(*md, eng, self.data_ptr<float>());
            auto dst_mem = dnnl::memory(nchw_md, eng, self_nchw.data_ptr<float>());
            
            try {
                dnnl::reorder(src_mem, dst_mem).execute(s, src_mem, dst_mem);
                s.wait();
            } catch (const dnnl::error& e) {
                TP_THROW(RuntimeError, "OneDNN reorder failed in add_inplace_kernel (unblock): " + std::string(e.message));
            }
            
            // Replace storage and clear MD
            self.unsafeGetTensorImpl()->set_storage(self_nchw.unsafeGetTensorImpl()->storage());
            self.unsafeGetTensorImpl()->set_onednn_md(nullptr);
            self_blocked = false;
        }

        if (self_blocked) {
             // Self is blocked, we MUST preserve it.
             Tensor other_matching = other;
             bool match = false;
             if (other_blocked) {
                 auto md1 = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
                 auto md2 = std::static_pointer_cast<dnnl::memory::desc>(other_impl->get_onednn_md());
                 if (*md1 == *md2) match = true;
             }
             
             if (!match) {
                  auto& eng = OneDNNContext::get_engine();
                  auto& s = OneDNNContext::get_stream();
                  auto md = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
                  
                  size_t req_size = md->get_size();
                  
                  Tensor temp = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
                  if (temp.numel() * sizeof(float) < req_size) {
                      Allocator* allocator = getAllocator(self.device().type());
                      Storage new_storage(req_size, allocator);
                      temp.unsafeGetTensorImpl()->set_storage(new_storage);
                  }
                  temp.unsafeGetTensorImpl()->set_onednn_md(self_impl->get_onednn_md());
                  
                  auto dst_mem = dnnl::memory(*md, eng, temp.data_ptr<float>());
                  
                  try {
                       if (other_blocked) {
                            auto other_md = std::static_pointer_cast<dnnl::memory::desc>(other_impl->get_onednn_md());
                            auto src_mem = dnnl::memory(*other_md, eng, other.data_ptr<float>());
                            dnnl::reorder(src_mem, dst_mem).execute(s, src_mem, dst_mem);
                       } else {
                            dnnl::memory::dims dims = static_cast<std::vector<int64_t>>(other.shape());
                            auto src_md = dnnl::memory::desc(dims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::nchw);
                            auto src_mem = dnnl::memory(src_md, eng, other.data_ptr<float>());
                            dnnl::reorder(src_mem, dst_mem).execute(s, src_mem, dst_mem);
                       }
                       s.wait();
                   } catch (const std::exception& e) {
                      TP_THROW(RuntimeError, "OneDNN reorder failed in add_inplace_kernel (match block): " + std::string(e.what()));
                  }
                  other_matching = temp;
             }
             
             float alpha_val = alpha.to<float>();
             auto md = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
             int64_t n = md->get_size() / sizeof(float);
             
             float* s_ptr = self.data_ptr<float>();
             const float* o_ptr = other_matching.data_ptr<float>();
             
             #if defined(__AVX512F__)
             if (std::abs(alpha_val - 1.0f) < 1e-6) {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 16) {
                     if (i + 16 <= end) {
                         __m512 a = _mm512_loadu_ps(s_ptr + i);
                         __m512 b = _mm512_loadu_ps(o_ptr + i);
                         _mm512_storeu_ps(s_ptr + i, _mm512_add_ps(a, b));
                     } else {
                         for (int64_t j = i; j < end; ++j) s_ptr[j] += o_ptr[j];
                     }
                 }
                 });
             } else if (std::abs(alpha_val + 1.0f) < 1e-6) {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 16) {
                     if (i + 16 <= end) {
                         __m512 a = _mm512_loadu_ps(s_ptr + i);
                         __m512 b = _mm512_loadu_ps(o_ptr + i);
                         _mm512_storeu_ps(s_ptr + i, _mm512_sub_ps(a, b));
                     } else {
                         for (int64_t j = i; j < end; ++j) s_ptr[j] -= o_ptr[j];
                     }
                 }
                 });
             } else {
                 __m512 valpha = _mm512_set1_ps(alpha_val);
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 16) {
                     if (i + 16 <= end) {
                         __m512 a = _mm512_loadu_ps(s_ptr + i);
                         __m512 b = _mm512_loadu_ps(o_ptr + i);
                         _mm512_storeu_ps(s_ptr + i, _mm512_fmadd_ps(valpha, b, a));
                     } else {
                         for (int64_t j = i; j < end; ++j) s_ptr[j] += alpha_val * o_ptr[j];
                     }
                 }
                 });
             }
             #elif defined(__AVX2__)
             if (std::abs(alpha_val - 1.0f) < 1e-6) {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 8) {
                     if (i + 8 <= end) {
                         __m256 a = _mm256_loadu_ps(s_ptr + i);
                         __m256 b = _mm256_loadu_ps(o_ptr + i);
                         _mm256_storeu_ps(s_ptr + i, _mm256_add_ps(a, b));
                     } else {
                         for (int64_t j = i; j < end; ++j) s_ptr[j] += o_ptr[j];
                     }
                 }
                 });
             } else if (std::abs(alpha_val + 1.0f) < 1e-6) {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 8) {
                     if (i + 8 <= end) {
                         __m256 a = _mm256_loadu_ps(s_ptr + i);
                         __m256 b = _mm256_loadu_ps(o_ptr + i);
                         _mm256_storeu_ps(s_ptr + i, _mm256_sub_ps(a, b));
                     } else {
                         for (int64_t j = i; j < end; ++j) s_ptr[j] -= o_ptr[j];
                     }
                 }
                 });
             } else {
                 __m256 valpha = _mm256_set1_ps(alpha_val);
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 8) {
                     if (i + 8 <= end) {
                         __m256 a = _mm256_loadu_ps(s_ptr + i);
                         __m256 b = _mm256_loadu_ps(o_ptr + i);
                         _mm256_storeu_ps(s_ptr + i, _mm256_add_ps(a, _mm256_mul_ps(valpha, b)));
                     } else {
                         for (int64_t j = i; j < end; ++j) s_ptr[j] += alpha_val * o_ptr[j];
                     }
                 }
                 });
             }
             #else
             for (int64_t i = 0; i < n; ++i) s_ptr[i] += alpha_val * o_ptr[i];
             #endif
             return self;
        } else if (other_blocked) {
             auto& eng = OneDNNContext::get_engine();
             auto& s = OneDNNContext::get_stream();
             auto md = std::static_pointer_cast<dnnl::memory::desc>(other_impl->get_onednn_md());
             dnnl::memory::dims dims = static_cast<std::vector<int64_t>>(other.shape());
             auto nchw_md = dnnl::memory::desc(dims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::nchw);
             
             Tensor other_nchw = Tensor::empty(static_cast<std::vector<int64_t>>(other.shape()), other.dtype(), other.device());
             try {
                 auto src_mem = dnnl::memory(*md, eng, other.data_ptr<float>());
                 auto dst_mem = dnnl::memory(nchw_md, eng, other_nchw.data_ptr<float>());
                 dnnl::reorder(src_mem, dst_mem).execute(s, src_mem, dst_mem);
                 s.wait();
             } catch (const std::exception& e) {
                 TP_THROW(RuntimeError, "OneDNN reorder failed in add_inplace_kernel (other_blocked): " + std::string(e.what()));
             }
             
             return add_inplace_kernel(self, other_nchw, alpha);
        }
    }
    #endif

    bool optimized = false;
    if (self.dtype() == DType::Float32 && 
        other.dtype() == DType::Float32 &&
        self.is_contiguous() && other.is_contiguous() &&
        self.shape() == other.shape()) {
        
        float alpha_val = alpha.to<float>();
        int64_t n = self.numel();

        #if defined(USE_MKL) || defined(USE_BLAS)
        cblas_saxpy((int)n, alpha_val, other.data_ptr<float>(), 1, self.data_ptr<float>(), 1);
        optimized = true;
        #endif

        if (!optimized) {
             float* s_ptr = self.data_ptr<float>();
             const float* o_ptr = other.data_ptr<float>();
             
             #if defined(__AVX512F__)
             if (std::abs(alpha_val - 1.0f) < 1e-6) {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 16) {
                     if (i + 16 <= end) {
                         __m512 a = _mm512_loadu_ps(s_ptr + i);
                         __m512 b = _mm512_loadu_ps(o_ptr + i);
                         _mm512_storeu_ps(s_ptr + i, _mm512_add_ps(a, b));
                     } else {
                         for (int64_t j = i; j < end; ++j) s_ptr[j] += o_ptr[j];
                     }
                 }
                 });
             } else if (std::abs(alpha_val + 1.0f) < 1e-6) {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 16) {
                     if (i + 16 <= end) {
                         __m512 a = _mm512_loadu_ps(s_ptr + i);
                         __m512 b = _mm512_loadu_ps(o_ptr + i);
                         _mm512_storeu_ps(s_ptr + i, _mm512_sub_ps(a, b));
                     } else {
                         for (int64_t j = i; j < end; ++j) s_ptr[j] -= o_ptr[j];
                     }
                 }
                 });
             } else {
                 __m512 valpha = _mm512_set1_ps(alpha_val);
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 16) {
                     if (i + 16 <= end) {
                         __m512 a = _mm512_loadu_ps(s_ptr + i);
                         __m512 b = _mm512_loadu_ps(o_ptr + i);
                         _mm512_storeu_ps(s_ptr + i, _mm512_fmadd_ps(valpha, b, a));
                     } else {
                         for (int64_t j = i; j < end; ++j) s_ptr[j] += alpha_val * o_ptr[j];
                     }
                 }
                 });
             }
             #elif defined(__AVX2__)
             if (std::abs(alpha_val - 1.0f) < 1e-6) {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 8) {
                     if (i + 8 <= end) {
                         __m256 a = _mm256_loadu_ps(s_ptr + i);
                         __m256 b = _mm256_loadu_ps(o_ptr + i);
                         _mm256_storeu_ps(s_ptr + i, _mm256_add_ps(a, b));
                     } else {
                         for (int64_t j = i; j < end; ++j) s_ptr[j] += o_ptr[j];
                     }
                 }
                 });
             } else if (std::abs(alpha_val + 1.0f) < 1e-6) {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 8) {
                     if (i + 8 <= end) {
                         __m256 a = _mm256_loadu_ps(s_ptr + i);
                         __m256 b = _mm256_loadu_ps(o_ptr + i);
                         _mm256_storeu_ps(s_ptr + i, _mm256_sub_ps(a, b));
                     } else {
                         for (int64_t j = i; j < end; ++j) s_ptr[j] -= o_ptr[j];
                     }
                 }
                 });
             } else {
                 __m256 valpha = _mm256_set1_ps(alpha_val);
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; i += 8) {
                     if (i + 8 <= end) {
                         __m256 a = _mm256_loadu_ps(s_ptr + i);
                         __m256 b = _mm256_loadu_ps(o_ptr + i);
                         _mm256_storeu_ps(s_ptr + i, _mm256_add_ps(a, _mm256_mul_ps(valpha, b)));
                     } else {
                         for (int64_t j = i; j < end; ++j) s_ptr[j] += alpha_val * o_ptr[j];
                     }
                 }
                 });
             }
             #else
             if (std::abs(alpha_val - 1.0f) < 1e-6) {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; ++i) {
                     s_ptr[i] += o_ptr[i];
                 }
                 });
             } else if (std::abs(alpha_val + 1.0f) < 1e-6) {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; ++i) {
                     s_ptr[i] -= o_ptr[i];
                 }
                 });
             } else {
                 parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                 for (int64_t i = begin; i < end; ++i) {
                     s_ptr[i] += alpha_val * o_ptr[i];
                 }
                 });
             }
             #endif
             optimized = true;
        }
    }
    
    if (!optimized) {
        Tensor other_c = (other.dtype() == self.dtype()) ? other : other.to(self.dtype());
#if defined(__x86_64__)
        if (!alpha.isComplex() && cpu_has_avx2f() &&
            (self.dtype() == DType::Float32 || self.dtype() == DType::Float64)) {
            TensorIterator iter = TensorIterator::binary_op(self, self, other_c);
            if (self.dtype() == DType::Float32) {
                binary_f32_ti_2d(iter, BIN_ADD, alpha.to<float>());
            } else {
                binary_f64_ti_2d(iter, BIN_ADD, alpha.toDouble());
            }
            return self;
        }
#endif
        { auto op = [alpha](auto x, auto y) {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_floating_point_v<T> || is_complex_type_v<T>) return x + alpha.to<T>() * y;
            else if (alpha.isFloatingPoint()) return static_cast<T>(x + alpha.toDouble() * y);
            else return static_cast<T>(x + alpha.to<int64_t>() * y);
        };
            ti_apply_arith(self, self, other_c, op);
        }
    }
    return self;
}

Tensor& sub_inplace_kernel(Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (alpha.isFloatingPoint()) {
        return add_inplace_kernel(self, other, Scalar(-alpha.toDouble()));
    } else {
        if (alpha.isIntegral()) {
             return add_inplace_kernel(self, other, Scalar(-alpha.to<int64_t>()));
        }
        return add_inplace_kernel(self, other, Scalar(-alpha.to<double>()));
    }
}

Tensor& mul_inplace_kernel(Tensor& self, const Tensor& other) {
    std::vector<int64_t> out_shape = broadcast_shapes(self.sizes(), other.sizes());
    if (static_cast<std::vector<int64_t>>(self.shape()) != out_shape) TP_THROW(RuntimeError, "mul_: shape mismatch");

    #ifdef USE_ONEDNN
    if (OneDNNContext::is_enabled()) {
        const auto& self_impl = self.unsafeGetTensorImpl();
        const auto& other_impl = other.unsafeGetTensorImpl();
        bool self_blocked = self_impl->has_onednn_md();
        bool other_blocked = other_impl->has_onednn_md();
        
        if (self_blocked) {
             Tensor other_matching = other;
             bool match = false;
             if (other_blocked) {
                 auto md1 = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
                 auto md2 = std::static_pointer_cast<dnnl::memory::desc>(other_impl->get_onednn_md());
                 if (*md1 == *md2) match = true;
             }
             
             if (!match) {
                  auto& eng = OneDNNContext::get_engine();
                  auto& s = OneDNNContext::get_stream();
                  auto md = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
                  
                  size_t req_size = md->get_size();
                  Tensor temp = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
                  if (temp.numel() * sizeof(float) < req_size) {
                      Allocator* allocator = getAllocator(self.device().type());
                      Storage new_storage(req_size, allocator);
                      temp.unsafeGetTensorImpl()->set_storage(new_storage);
                  }
                  temp.unsafeGetTensorImpl()->set_onednn_md(self_impl->get_onednn_md());
                  
                  auto dst_mem = dnnl::memory(*md, eng, temp.data_ptr<float>());
                  
                  if (other_blocked) {
                       auto other_md = std::static_pointer_cast<dnnl::memory::desc>(other_impl->get_onednn_md());
                       auto src_mem = dnnl::memory(*other_md, eng, other.data_ptr<float>());
                       dnnl::reorder(src_mem, dst_mem).execute(s, src_mem, dst_mem);
                  } else {
                       dnnl::memory::dims dims = static_cast<std::vector<int64_t>>(other.shape());
                       auto nchw_md = dnnl::memory::desc(dims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::nchw);
                       auto src_mem = dnnl::memory(nchw_md, eng, other.data_ptr<float>());
                       dnnl::reorder(src_mem, dst_mem).execute(s, src_mem, dst_mem);
                  }
                  s.wait();
                  other_matching = temp;
             }
             
             auto md = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
             int64_t n = md->get_size() / sizeof(float);
             
             float* s_ptr = self.data_ptr<float>();
             const float* o_ptr = other_matching.data_ptr<float>();
             
             #if defined(__AVX512F__)
             parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
             for (int64_t i = begin; i < end; i += 16) {
                 if (i + 16 <= end) {
                     __m512 a = _mm512_loadu_ps(s_ptr + i);
                     __m512 b = _mm512_loadu_ps(o_ptr + i);
                     _mm512_storeu_ps(s_ptr + i, _mm512_mul_ps(a, b));
                 } else {
                     for (int64_t j = i; j < end; ++j) s_ptr[j] *= o_ptr[j];
                 }
             }
             });
             #elif defined(__AVX2__)
             parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
             for (int64_t i = begin; i < end; i += 8) {
                 if (i + 8 <= end) {
                     __m256 a = _mm256_loadu_ps(s_ptr + i);
                     __m256 b = _mm256_loadu_ps(o_ptr + i);
                     _mm256_storeu_ps(s_ptr + i, _mm256_mul_ps(a, b));
                 } else {
                     for (int64_t j = i; j < end; ++j) s_ptr[j] *= o_ptr[j];
                 }
             }
             });
             #else
             for (int64_t i = 0; i < n; ++i) s_ptr[i] *= o_ptr[i];
             #endif
             return self;
        } else if (other_blocked) {
             auto& eng = OneDNNContext::get_engine();
             auto& s = OneDNNContext::get_stream();
             auto md = std::static_pointer_cast<dnnl::memory::desc>(other_impl->get_onednn_md());
             dnnl::memory::dims dims = static_cast<std::vector<int64_t>>(other.shape());
             auto nchw_md = dnnl::memory::desc(dims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::nchw);
             
             Tensor other_nchw = Tensor::empty(static_cast<std::vector<int64_t>>(other.shape()), other.dtype(), other.device());
             auto src_mem = dnnl::memory(*md, eng, other.data_ptr<float>());
             auto dst_mem = dnnl::memory(nchw_md, eng, other_nchw.data_ptr<float>());
             dnnl::reorder(src_mem, dst_mem).execute(s, src_mem, dst_mem);
             s.wait();
             
             return mul_inplace_kernel(self, other_nchw);
        }
    }
    #endif

    // The destination is also an operand here, and VML leaves that alias alone:
    // every x *= y over packed float32 data came back unchanged while the
    // out-of-place form stayed correct.  Fold the two buffers in one pass
    // instead, reading self and storing the product back over it.
    bool optimized = false;
    if (self.dtype() == DType::Float32 && other.dtype() == DType::Float32 &&
        self.is_contiguous() && other.is_contiguous() && self.shape() == other.shape()) {
#if defined(__x86_64__)
        if (cpu_has_avx512() || cpu_has_avx2f()) {
            binary_f32_contiguous(BIN_MUL, self.data_ptr<float>(),
                                  other.data_ptr<float>(),
                                  self.data_ptr<float>(), self.numel(), 1.0f);
            optimized = true;
        }
#endif
        if (!optimized) {
            int64_t n = self.numel();
            float* s_ptr = self.data_ptr<float>();
            const float* o_ptr = other.data_ptr<float>();
            for (int64_t i = 0; i < n; ++i) s_ptr[i] *= o_ptr[i];
            optimized = true;
        }
    } else if (self.dtype() == DType::Float64 && other.dtype() == DType::Float64 &&
               self.is_contiguous() && other.is_contiguous() && self.shape() == other.shape()) {
#if defined(__x86_64__)
        if (cpu_has_avx512() || cpu_has_avx2f()) {
            binary_f64_contiguous(BIN_MUL, self.data_ptr<double>(),
                                  other.data_ptr<double>(),
                                  self.data_ptr<double>(), self.numel(), 1.0);
            optimized = true;
        }
#endif
    }

#if defined(__x86_64__)
    // The out-of-place form already runs a vectorized loop over a reduced
    // storage; an in-place chain has to reach it through the same door.
    if (!optimized && narrow_binary_pair(self, other)) {
        optimized = narrow_binary_inplace(self, other, BIN_MUL, 1.0f);
    }
#endif

    if (!optimized) {
        Tensor other_c = (other.dtype() == self.dtype()) ? other : other.to(self.dtype());
#if defined(__x86_64__)
        if (cpu_has_avx2f() &&
            (self.dtype() == DType::Float32 || self.dtype() == DType::Float64)) {
            TensorIterator iter = TensorIterator::binary_op(self, self, other_c);
            if (self.dtype() == DType::Float32) {
                binary_f32_ti_2d(iter, BIN_MUL, 1.0f);
            } else {
                binary_f64_ti_2d(iter, BIN_MUL, 1.0);
            }
            return self;
        }
#endif
        { auto op = [](auto x, auto y) { return x * y; };
            ti_apply_arith(self, self, other_c, op);
        }
    }
    return self;
}

Tensor& div_inplace_kernel(Tensor& self, const Tensor& other) {
    std::vector<int64_t> out_shape = broadcast_shapes(self.sizes(), other.sizes());
    if (static_cast<std::vector<int64_t>>(self.shape()) != out_shape) TP_THROW(RuntimeError, "div_: shape mismatch");

#if defined(__x86_64__)
    // Muon's norm is a 0-d FP32 tensor while the working matrix is BF16.
    // TensorIterator handles that broadcast correctly, but its per-element
    // dtype dispatch is needlessly expensive for this hot scalar-broadcast
    // case.  Load the scalar once and use the same float32-widen/BF16-store
    // kernel as the tensor-scalar operator.  A one-element tensor with a
    // non-scalar shape (e.g. [1]) is broadcast identically here.
    if (self.dtype() == DType::BFloat16 && self.is_contiguous() &&
        self.numel() >= 4096 && other.numel() == 1 &&
        other.is_contiguous() && !other.is_sparse()) {
        float divisor = 0.0f;
        bool scalar_loaded = true;
        switch (other.dtype()) {
            case DType::Float32:
                divisor = other.data_ptr<float>()[0];
                break;
            case DType::Float64:
                divisor = static_cast<float>(other.data_ptr<double>()[0]);
                break;
            case DType::Float16:
                divisor = static_cast<float>(other.data_ptr<Half>()[0]);
                break;
            case DType::BFloat16:
                divisor = static_cast<float>(other.data_ptr<BFloat16>()[0]);
                break;
            default:
                scalar_loaded = false;
                break;
        }
        if (scalar_loaded) {
            bf16_scalar_contiguous(BIN_DIV, self.data_ptr<BFloat16>(),
                                   self.data_ptr<BFloat16>(), self.numel(),
                                   divisor);
            return self;
        }
    }
#endif

    #ifdef USE_ONEDNN
    if (OneDNNContext::is_enabled()) {
        const auto& self_impl = self.unsafeGetTensorImpl();
        const auto& other_impl = other.unsafeGetTensorImpl();
        bool self_blocked = self_impl->has_onednn_md();
        bool other_blocked = other_impl->has_onednn_md();
        
        if (self_blocked) {
             Tensor other_matching = other;
             bool match = false;
             if (other_blocked) {
                 auto md1 = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
                 auto md2 = std::static_pointer_cast<dnnl::memory::desc>(other_impl->get_onednn_md());
                 if (*md1 == *md2) match = true;
             }
             
             if (!match) {
                  auto& eng = OneDNNContext::get_engine();
                  auto& s = OneDNNContext::get_stream();
                  auto md = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
                  
                  size_t req_size = md->get_size();
                  Tensor temp = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
                  if (temp.numel() * sizeof(float) < req_size) {
                      Allocator* allocator = getAllocator(self.device().type());
                      Storage new_storage(req_size, allocator);
                      temp.unsafeGetTensorImpl()->set_storage(new_storage);
                  }
                  temp.unsafeGetTensorImpl()->set_onednn_md(self_impl->get_onednn_md());
                  
                  auto dst_mem = dnnl::memory(*md, eng, temp.data_ptr<float>());
                  
                  if (other_blocked) {
                       auto other_md = std::static_pointer_cast<dnnl::memory::desc>(other_impl->get_onednn_md());
                       auto src_mem = dnnl::memory(*other_md, eng, other.data_ptr<float>());
                       dnnl::reorder(src_mem, dst_mem).execute(s, src_mem, dst_mem);
                  } else {
                       dnnl::memory::dims dims = static_cast<std::vector<int64_t>>(other.shape());
                       auto nchw_md = dnnl::memory::desc(dims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::nchw);
                       auto src_mem = dnnl::memory(nchw_md, eng, other.data_ptr<float>());
                       dnnl::reorder(src_mem, dst_mem).execute(s, src_mem, dst_mem);
                  }
                  s.wait();
                  other_matching = temp;
             }
             
             auto md = std::static_pointer_cast<dnnl::memory::desc>(self_impl->get_onednn_md());
             int64_t n = md->get_size() / sizeof(float);
             
             float* s_ptr = self.data_ptr<float>();
             const float* o_ptr = other_matching.data_ptr<float>();
             
             #if defined(__AVX512F__)
             parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
             for (int64_t i = begin; i < end; i += 16) {
                 if (i + 16 <= end) {
                     __m512 a = _mm512_loadu_ps(s_ptr + i);
                     __m512 b = _mm512_loadu_ps(o_ptr + i);
                     _mm512_storeu_ps(s_ptr + i, _mm512_div_ps(a, b));
                 } else {
                     for (int64_t j = i; j < end; ++j) s_ptr[j] /= o_ptr[j];
                 }
             }
             });
             #elif defined(__AVX2__)
             parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
             for (int64_t i = begin; i < end; i += 8) {
                 if (i + 8 <= end) {
                     __m256 a = _mm256_loadu_ps(s_ptr + i);
                     __m256 b = _mm256_loadu_ps(o_ptr + i);
                     _mm256_storeu_ps(s_ptr + i, _mm256_div_ps(a, b));
                 } else {
                     for (int64_t j = i; j < end; ++j) s_ptr[j] /= o_ptr[j];
                 }
             }
             });
             #else
             for (int64_t i = 0; i < n; ++i) s_ptr[i] /= o_ptr[i];
             #endif
             return self;
        } else if (other_blocked) {
             auto& eng = OneDNNContext::get_engine();
             auto& s = OneDNNContext::get_stream();
             auto md = std::static_pointer_cast<dnnl::memory::desc>(other_impl->get_onednn_md());
             dnnl::memory::dims dims = static_cast<std::vector<int64_t>>(other.shape());
             auto nchw_md = dnnl::memory::desc(dims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::nchw);
             
             Tensor other_nchw = Tensor::empty(static_cast<std::vector<int64_t>>(other.shape()), other.dtype(), other.device());
             auto src_mem = dnnl::memory(*md, eng, other.data_ptr<float>());
             auto dst_mem = dnnl::memory(nchw_md, eng, other_nchw.data_ptr<float>());
             dnnl::reorder(src_mem, dst_mem).execute(s, src_mem, dst_mem);
             s.wait();
             
             return div_inplace_kernel(self, other_nchw);
        }
    }
    #endif

    bool optimized = false;
    if (self.dtype() == DType::Float32 && other.dtype() == DType::Float32 &&
        self.is_contiguous() && other.is_contiguous() && self.shape() == other.shape()) {
        #if defined(__x86_64__)
        if (cpu_has_avx512() || cpu_has_avx2f()) {
            binary_f32_contiguous(BIN_DIV, self.data_ptr<float>(),
                                  other.data_ptr<float>(),
                                  self.data_ptr<float>(), self.numel(), 1.0f);
            optimized = true;
        }
        #endif
        #ifdef USE_MKL
        if (!optimized && self.numel() >= GRAIN_SIZE) {
            int64_t n = self.numel();
            vsDiv((int)n, self.data_ptr<float>(), other.data_ptr<float>(), self.data_ptr<float>());
            optimized = true;
        }
        #endif
    }

#if defined(__x86_64__)
    if (!optimized && narrow_binary_pair(self, other)) {
        optimized = narrow_binary_inplace(self, other, BIN_DIV, 1.0f);
    }
#endif

    if (!optimized) {
        Tensor other_c = (other.dtype() == self.dtype()) ? other : other.to(self.dtype());
#if defined(__x86_64__)
        if (cpu_has_avx2f() &&
            (self.dtype() == DType::Float32 || self.dtype() == DType::Float64)) {
            TensorIterator iter = TensorIterator::binary_op(self, self, other_c);
            if (self.dtype() == DType::Float32) {
                binary_f32_ti_2d(iter, BIN_DIV, 1.0f);
            } else {
                binary_f64_ti_2d(iter, BIN_DIV, 1.0);
            }
            return self;
        }
#endif
        { auto op = [](auto x, auto y) {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, bool>) return static_cast<bool>(static_cast<int>(x) / static_cast<int>(y));
            else return x / y;
        };
            ti_apply_arith(self, self, other_c, op);
        }
    }
    return self;
}



DEFINE_DISPATCH(scalar_vec_stub);
DEFINE_DISPATCH(binary_vec_stub);

#if defined(_M_X64)
namespace {
// MSVC has no per-function ISA target attributes, so the contiguous
// wrapped-scalar walks go through the tier-compiled stub declared in
// cpu/ScalarArithVecKernels.h (implemented in ScalarArithVecKernelsImpl.cpp):
// the DEFAULT copy is a plain loop and the AVX2/AVX512 copies inherit the
// tier's own /arch flag.  Without this, the scalar forms of add/sub/mul/div
// fall into the recursive per-element functor and run 20-60x behind their
// tensor forms, which is where every `x + eps` composite pays for it.
enum : int { SCALAR_VEC_ADD = 0, SCALAR_VEC_MUL = 1, SCALAR_VEC_DIV = 2 };

template <typename T>
inline void scalar_vec_run(int code, const T* a, T* y, int64_t n, double scalar) {
    const int dtype = static_cast<int>(std::is_same_v<T, double>
                                           ? DType::Float64
                                           : DType::Float32);
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        scalar_vec_stub(DeviceType::CPU, a + begin, y + begin, end - begin,
                        scalar, code, dtype);
    });
}
} // namespace
#endif

// --- Scalar Kernels ---

namespace {
// complex scalar widens any REAL tensor to its complex width (float64 ->
// complex128, everything else -> complex64); a wrapped float promotes
// integral tensors to Float32.
inline DType scalar_result_dtype(DType self_dt, const Scalar& other,
                                 const Scalar* alpha = nullptr) {
    DType dt = result_type(other, self_dt);
    // A real or complex alpha scales the scalar in its own category, so it
    // moves the result the way such a scalar would.
    if (alpha != nullptr && (alpha->isFloatingPoint() || alpha->isComplex())) {
        dt = result_type(*alpha, dt);
    }
    return dt;
}
} // namespace

Tensor add_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    DType result_dtype = scalar_result_dtype(self.dtype(), other, &alpha);

#if defined(_M_X64)
    // Same fold as the x86-64 block below, through the tier-compiled walk.
    if (self.dtype() == DType::Float32 && result_dtype == DType::Float32 &&
        !other.isComplex() && !alpha.isComplex() && self.is_contiguous()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::Float32,
            self.device());
        const float scalar = alpha.to<float>() * other.to<float>();
        scalar_vec_run(SCALAR_VEC_ADD, self.data_ptr<float>(),
                       result.data_ptr<float>(), self.numel(), scalar);
        return result;
    }
    if (self.dtype() == DType::Float64 && result_dtype == DType::Float64 &&
        !other.isComplex() && !alpha.isComplex() && self.is_contiguous()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::Float64,
            self.device());
        const double scalar = alpha.to<double>() * other.to<double>();
        scalar_vec_run(SCALAR_VEC_ADD, self.data_ptr<double>(),
                       result.data_ptr<double>(), self.numel(), scalar);
        return result;
    }
#endif

#if defined(__x86_64__)
    // Native add.Scalar lowers a wrapped scalar to the same vectorized
    // TensorIterator loop as add.Tensor.  Keep the scalar product in the
    // tensor dtype before entering the SIMD loop so promotion and rounding
    // agree with the generic path.
    if (self.dtype() == DType::Float32 && result_dtype == DType::Float32 &&
        !other.isComplex() && !alpha.isComplex() &&
        (cpu_has_avx512() || cpu_has_avx2f())) {
        const float scalar = alpha.to<float>() * other.to<float>();
        if (self.is_contiguous()) {
            Tensor result = alloc_contiguous_cpu_arith(self, DType::Float32);
            const int64_t n = self.numel();
            if (n == 1) {
                result.data_ptr<float>()[0] = self.data_ptr<float>()[0] + scalar;
                return result;
            }
            scalar_f32_contiguous(BIN_ADD, self.data_ptr<float>(),
                                  result.data_ptr<float>(), n, scalar);
            return result;
        }
        Tensor result = empty_scalar_result(self, DType::Float32);
        scalar_f32_strided(BIN_ADD, result, self, scalar);
        return result;
    }
    if (self.dtype() == DType::Float64 && result_dtype == DType::Float64 &&
        !other.isComplex() && !alpha.isComplex() &&
        (cpu_has_avx512() || cpu_has_avx2f())) {
        const double scalar = alpha.to<double>() * other.to<double>();
        if (self.is_contiguous()) {
            Tensor result = alloc_contiguous_cpu_arith(self, DType::Float64);
            scalar_f64_contiguous(BIN_ADD, self.data_ptr<double>(),
                                  result.data_ptr<double>(), self.numel(), scalar);
            return result;
        }
        Tensor result = empty_scalar_result(self, DType::Float64);
        scalar_f64_strided(BIN_ADD, result, self, scalar);
        return result;
    }
    // Reduced storages fold the scaled scalar in float32 and round once on
    // store; the recursive functor would also round the product, which shifts
    // every sum whose product is not representable.
    if (narrow_scalar_pair(self, result_dtype) && !other.isComplex() &&
        !alpha.isComplex()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), result_dtype,
            self.device());
        if (narrow_scalar_fill(result, self, BIN_ADD,
                               narrow_scalar_fold(alpha, other, self.dtype()))) {
            return result;
        }
    }
#elif defined(__aarch64__)
    if (self.dtype() == DType::Float32 && result_dtype == DType::Float32 &&
        !other.isComplex() && !alpha.isComplex() && self.is_contiguous()) {
        Tensor result = alloc_contiguous_cpu_arith(self, DType::Float32);
        scalar_f32_contiguous(BIN_ADD, self.data_ptr<float>(),
                              result.data_ptr<float>(), self.numel(),
                              alpha.to<float>() * other.to<float>());
        return result;
    }
    if (self.dtype() == DType::Float64 && result_dtype == DType::Float64 &&
        !other.isComplex() && !alpha.isComplex() && self.is_contiguous()) {
        Tensor result = alloc_contiguous_cpu_arith(self, DType::Float64);
        scalar_f64_contiguous(BIN_ADD, self.data_ptr<double>(),
                              result.data_ptr<double>(), self.numel(),
                              alpha.to<double>() * other.to<double>());
        return result;
    }
#endif

    Tensor result = empty_scalar_result(self, result_dtype);
    Tensor self_casted = (self.dtype() == result_dtype) ? self : self.to(result_dtype);

    #define OP_CASE(ctype, name) \
    case DType::name: { \
        auto op = [other, alpha](ctype a) -> ctype { \
            return add_scalar_element(a, alpha, other); \
        }; \
        apply_unary_op_recursive<ctype>(result.data_ptr<ctype>(), result.strides(), \
                                       self_casted, self_casted.strides(), \
                                       0, 0, 0, static_cast<std::vector<int64_t>>(self.shape()), op); \
        break; \
    }

    switch (result_dtype) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(OP_CASE)
        default: TP_THROW(TypeError, "add_scalar: unsupported dtype");
    }
    #undef OP_CASE

    return result;
}

Tensor sub_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    DType result_dtype = scalar_result_dtype(self.dtype(), other, &alpha);

#if defined(_M_X64)
    // Subtracting a product is one negated sum, so it takes the add walk.
    if (self.dtype() == DType::Float32 && result_dtype == DType::Float32 &&
        !other.isComplex() && !alpha.isComplex() && self.is_contiguous()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::Float32,
            self.device());
        const float scalar = alpha.to<float>() * other.to<float>();
        scalar_vec_run(SCALAR_VEC_ADD, self.data_ptr<float>(),
                       result.data_ptr<float>(), self.numel(),
                       static_cast<double>(-scalar));
        return result;
    }
    if (self.dtype() == DType::Float64 && result_dtype == DType::Float64 &&
        !other.isComplex() && !alpha.isComplex() && self.is_contiguous()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::Float64,
            self.device());
        const double scalar = alpha.to<double>() * other.to<double>();
        scalar_vec_run(SCALAR_VEC_ADD, self.data_ptr<double>(),
                       result.data_ptr<double>(), self.numel(), -scalar);
        return result;
    }
#endif

#if defined(__x86_64__)
    // x - alpha*other folds into one scalar term, so float surfaces take the
    // same vectorized loop as add.Scalar with the negated product instead of
    // the recursive elementwise functor.
    if (self.dtype() == DType::Float32 && result_dtype == DType::Float32 &&
        !other.isComplex() && !alpha.isComplex() &&
        (cpu_has_avx512() || cpu_has_avx2f())) {
        const float scalar = alpha.to<float>() * other.to<float>();
        if (self.is_contiguous()) {
            Tensor result = Tensor::empty(
                static_cast<std::vector<int64_t>>(self.shape()), DType::Float32,
                self.device());
            scalar_f32_contiguous(BIN_ADD, self.data_ptr<float>(),
                                  result.data_ptr<float>(), self.numel(), -scalar);
            return result;
        }
        Tensor result = empty_scalar_result(self, DType::Float32);
        scalar_f32_strided(BIN_ADD, result, self, -scalar);
        return result;
    }
    if (self.dtype() == DType::Float64 && result_dtype == DType::Float64 &&
        !other.isComplex() && !alpha.isComplex() &&
        (cpu_has_avx512() || cpu_has_avx2f())) {
        const double scalar = alpha.to<double>() * other.to<double>();
        if (self.is_contiguous()) {
            Tensor result = Tensor::empty(
                static_cast<std::vector<int64_t>>(self.shape()), DType::Float64,
                self.device());
            scalar_f64_contiguous(BIN_ADD, self.data_ptr<double>(),
                                  result.data_ptr<double>(), self.numel(), -scalar);
            return result;
        }
        Tensor result = empty_scalar_result(self, DType::Float64);
        scalar_f64_strided(BIN_ADD, result, self, -scalar);
        return result;
    }
    // The negated fold enters the same add loop: subtracting a product is the
    // round trip of one sum, so no separate code is needed.
    if (narrow_scalar_pair(self, result_dtype) && !other.isComplex() &&
        !alpha.isComplex()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), result_dtype,
            self.device());
        if (narrow_scalar_fill(
                result, self, BIN_ADD,
                -narrow_scalar_fold(alpha, other, self.dtype()))) {
            return result;
        }
    }
#elif defined(__aarch64__)
    if (self.dtype() == DType::Float32 && result_dtype == DType::Float32 &&
        !other.isComplex() && !alpha.isComplex() && self.is_contiguous()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::Float32,
            self.device());
        scalar_f32_contiguous(BIN_ADD, self.data_ptr<float>(),
                              result.data_ptr<float>(), self.numel(),
                              -(alpha.to<float>() * other.to<float>()));
        return result;
    }
    if (self.dtype() == DType::Float64 && result_dtype == DType::Float64 &&
        !other.isComplex() && !alpha.isComplex() && self.is_contiguous()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::Float64,
            self.device());
        scalar_f64_contiguous(BIN_ADD, self.data_ptr<double>(),
                              result.data_ptr<double>(), self.numel(),
                              -(alpha.to<double>() * other.to<double>()));
        return result;
    }
#endif

    Tensor result = empty_scalar_result(self, result_dtype);
    Tensor self_casted = (self.dtype() == result_dtype) ? self : self.to(result_dtype);

    #define OP_CASE(ctype, name) \
    case DType::name: { \
        auto op = [other, alpha](ctype a) -> ctype { \
            return sub_scalar_element(a, alpha, other); \
        }; \
        apply_unary_op_recursive<ctype>(result.data_ptr<ctype>(), result.strides(), \
                                       self_casted, self_casted.strides(), \
                                       0, 0, 0, static_cast<std::vector<int64_t>>(self.shape()), op); \
        break; \
    }

    switch (result_dtype) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(OP_CASE)
        default: TP_THROW(TypeError, "sub_scalar: unsupported dtype");
    }
    #undef OP_CASE

    return result;
}

Tensor mul_scalar_kernel(const Tensor& self, const Scalar& other) {
    DType result_dtype = scalar_result_dtype(self.dtype(), other);

#if defined(_M_X64)
    if (self.dtype() == DType::Float32 && result_dtype == DType::Float32 &&
        !other.isComplex() && self.is_contiguous()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::Float32,
            self.device());
        scalar_vec_run(SCALAR_VEC_MUL, self.data_ptr<float>(),
                       result.data_ptr<float>(), self.numel(),
                       static_cast<double>(other.to<float>()));
        return result;
    }
    if (self.dtype() == DType::Float64 && result_dtype == DType::Float64 &&
        !other.isComplex() && self.is_contiguous()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::Float64,
            self.device());
        scalar_vec_run(SCALAR_VEC_MUL, self.data_ptr<double>(),
                       result.data_ptr<double>(), self.numel(),
                       other.to<double>());
        return result;
    }
#endif

#if defined(__x86_64__)
    if (self.dtype() == DType::Float32 && result_dtype == DType::Float32 &&
        !other.isComplex() && (cpu_has_avx512() || cpu_has_avx2f())) {
        if (self.is_contiguous()) {
            Tensor result = alloc_contiguous_cpu_arith(self, DType::Float32);
            const int64_t n = self.numel();
            const float s = other.to<float>();
            if (n == 1) {
                result.data_ptr<float>()[0] = self.data_ptr<float>()[0] * s;
                return result;
            }
            scalar_f32_contiguous(BIN_MUL, self.data_ptr<float>(),
                                  result.data_ptr<float>(), n, s);
            return result;
        }
        Tensor result = empty_scalar_result(self, DType::Float32);
        scalar_f32_strided(BIN_MUL, result, self, other.to<float>());
        return result;
    }
    if (self.dtype() == DType::Float64 && result_dtype == DType::Float64 &&
        !other.isComplex() && (cpu_has_avx512() || cpu_has_avx2f())) {
        if (self.is_contiguous()) {
            Tensor result = alloc_contiguous_cpu_arith(self, DType::Float64);
            scalar_f64_contiguous(BIN_MUL, self.data_ptr<double>(),
                                  result.data_ptr<double>(), self.numel(),
                                  other.to<double>());
            return result;
        }
        Tensor result = empty_scalar_result(self, DType::Float64);
        scalar_f64_strided(BIN_MUL, result, self, other.to<double>());
        return result;
    }
    if (self.dtype() == DType::ComplexFloat && result_dtype == DType::ComplexFloat &&
        !other.isComplex() && self.is_contiguous() && (cpu_has_avx512() || cpu_has_avx2f())) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::ComplexFloat,
            self.device());
        scalar_f32_contiguous(
            BIN_MUL,
            reinterpret_cast<const float*>(self.data_ptr<complex<float>>()),
            reinterpret_cast<float*>(result.data_ptr<complex<float>>()),
            self.numel() * 2, other.to<float>());
        return result;
    }
    if (self.dtype() == DType::ComplexDouble && result_dtype == DType::ComplexDouble &&
        !other.isComplex() && self.is_contiguous() && (cpu_has_avx512() || cpu_has_avx2f())) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::ComplexDouble,
            self.device());
        scalar_f64_contiguous(
            BIN_MUL,
            reinterpret_cast<const double*>(self.data_ptr<complex<double>>()),
            reinterpret_cast<double*>(result.data_ptr<complex<double>>()),
            self.numel() * 2, other.to<double>());
        return result;
    }
#endif

#if defined(__x86_64__)
    // A wrapped multiplier keeps its float32 bits on a reduced storage, so it
    // enters the loop without a round trip through the storage width.
    if (narrow_scalar_pair(self, result_dtype) && !other.isComplex()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), result_dtype,
            self.device());
        if (narrow_scalar_fill(result, self, BIN_MUL, other.to<float>())) {
            return result;
        }
    }
#elif defined(__aarch64__)
    if (self.dtype() == DType::Float32 && result_dtype == DType::Float32 &&
        !other.isComplex() && self.is_contiguous()) {
        Tensor result = alloc_contiguous_cpu_arith(self, DType::Float32);
        const int64_t n = self.numel();
        const float s = other.to<float>();
        if (n == 1) {
            result.data_ptr<float>()[0] = self.data_ptr<float>()[0] * s;
            return result;
        }
        scalar_f32_contiguous(BIN_MUL, self.data_ptr<float>(),
                              result.data_ptr<float>(), n, s);
        return result;
    }
    if (self.dtype() == DType::Float64 && result_dtype == DType::Float64 &&
        !other.isComplex() && self.is_contiguous()) {
        Tensor result = alloc_contiguous_cpu_arith(self, DType::Float64);
        scalar_f64_contiguous(BIN_MUL, self.data_ptr<double>(),
                              result.data_ptr<double>(), self.numel(),
                              other.to<double>());
        return result;
    }
#endif

    Tensor result = empty_scalar_result(self, result_dtype);
    Tensor self_casted = (self.dtype() == result_dtype) ? self : self.to(result_dtype);

    #define OP_CASE(ctype, name) \
    case DType::name: { \
        auto op = [other](ctype a) -> ctype { \
            return mul_scalar_element(a, other); \
        }; \
        apply_unary_op_recursive<ctype>(result.data_ptr<ctype>(), result.strides(), \
                                       self_casted, self_casted.strides(), \
                                       0, 0, 0, static_cast<std::vector<int64_t>>(self.shape()), op); \
        break; \
    }

    switch (result_dtype) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(OP_CASE)
        default: TP_THROW(TypeError, "mul_scalar: unsupported dtype");
    }
    #undef OP_CASE

    return result;
}

Tensor div_scalar_kernel(const Tensor& self, const Scalar& other) {
    // True division promotes integral tensors to Float32 (or ComplexFloat
    // for a wrapped complex divisor), while preserving floating tensor
    DType result_dtype = self.dtype();
    if (!isFloatingOrComplexType(result_dtype)) {
        result_dtype = other.isComplex() ? DType::ComplexFloat : DType::Float32;
    } else if (!isComplexType(result_dtype) && other.isComplex()) {
        result_dtype = promoteTypes(toComplexType(result_dtype), other.dtype());
    }

#if defined(_M_X64)
    if (self.dtype() == DType::Float32 && result_dtype == DType::Float32 &&
        !other.isComplex() && self.is_contiguous()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::Float32,
            self.device());
        scalar_vec_run(SCALAR_VEC_DIV, self.data_ptr<float>(),
                       result.data_ptr<float>(), self.numel(),
                       static_cast<double>(other.to<float>()));
        return result;
    }
    if (self.dtype() == DType::Float64 && result_dtype == DType::Float64 &&
        !other.isComplex() && self.is_contiguous()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::Float64,
            self.device());
        scalar_vec_run(SCALAR_VEC_DIV, self.data_ptr<double>(),
                       result.data_ptr<double>(), self.numel(),
                       other.to<double>());
        return result;
    }
#endif

#if defined(__x86_64__)
    if (self.dtype() == DType::Float32 && result_dtype == DType::Float32 &&
        !other.isComplex() && (cpu_has_avx512() || cpu_has_avx2f())) {
        if (self.is_contiguous()) {
            Tensor result = Tensor::empty(
                static_cast<std::vector<int64_t>>(self.shape()), DType::Float32,
                self.device());
            scalar_f32_contiguous(BIN_DIV, self.data_ptr<float>(),
                                  result.data_ptr<float>(), self.numel(),
                                  other.to<float>());
            return result;
        }
        Tensor result = empty_scalar_result(self, DType::Float32);
        scalar_f32_strided(BIN_DIV, result, self, other.to<float>());
        return result;
    }
    if (self.dtype() == DType::Float64 && result_dtype == DType::Float64 &&
        !other.isComplex() && (cpu_has_avx512() || cpu_has_avx2f())) {
        if (self.is_contiguous()) {
            Tensor result = Tensor::empty(
                static_cast<std::vector<int64_t>>(self.shape()), DType::Float64,
                self.device());
            scalar_f64_contiguous(BIN_DIV, self.data_ptr<double>(),
                                  result.data_ptr<double>(), self.numel(),
                                  other.to<double>());
            return result;
        }
        Tensor result = empty_scalar_result(self, DType::Float64);
        scalar_f64_strided(BIN_DIV, result, self, other.to<double>());
        return result;
    }
    if (self.dtype() == DType::ComplexFloat && result_dtype == DType::ComplexFloat &&
        !other.isComplex() && self.is_contiguous() && (cpu_has_avx512() || cpu_has_avx2f())) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::ComplexFloat,
            self.device());
        scalar_f32_contiguous(
            BIN_DIV,
            reinterpret_cast<const float*>(self.data_ptr<complex<float>>()),
            reinterpret_cast<float*>(result.data_ptr<complex<float>>()),
            self.numel() * 2, other.to<float>());
        return result;
    }
    if (self.dtype() == DType::ComplexDouble && result_dtype == DType::ComplexDouble &&
        !other.isComplex() && self.is_contiguous() && (cpu_has_avx512() || cpu_has_avx2f())) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::ComplexDouble,
            self.device());
        scalar_f64_contiguous(
            BIN_DIV,
            reinterpret_cast<const double*>(self.data_ptr<complex<double>>()),
            reinterpret_cast<double*>(result.data_ptr<complex<double>>()),
            self.numel() * 2, other.to<double>());
        return result;
    }
#endif

#if defined(__x86_64__)
    // The divisor likewise stays in float32.
    if (narrow_scalar_pair(self, result_dtype) && !other.isComplex()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), result_dtype,
            self.device());
        if (narrow_scalar_fill(result, self, BIN_DIV, other.to<float>())) {
            return result;
        }
    }
#elif defined(__aarch64__)
    if (self.dtype() == DType::Float32 && result_dtype == DType::Float32 &&
        !other.isComplex() && self.is_contiguous()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::Float32,
            self.device());
        scalar_f32_contiguous(BIN_DIV, self.data_ptr<float>(),
                              result.data_ptr<float>(), self.numel(),
                              other.to<float>());
        return result;
    }
    if (self.dtype() == DType::Float64 && result_dtype == DType::Float64 &&
        !other.isComplex() && self.is_contiguous()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), DType::Float64,
            self.device());
        scalar_f64_contiguous(BIN_DIV, self.data_ptr<double>(),
                              result.data_ptr<double>(), self.numel(),
                              other.to<double>());
        return result;
    }
#endif

    Tensor result = empty_scalar_result(self, result_dtype);
    Tensor self_casted = (self.dtype() == result_dtype) ? self : self.to(result_dtype);

    // Half/BFloat16 element types do not model a floating-point type, so the
    // division runs in a float complex domain. The template makes the branch
    // dependent; a lambda inside the switch would still semantically check
    // the dead branch for every element type the macro expands.
    #define OP_CASE(ctype, name) \
    case DType::name: { \
        auto op = [other](ctype a) -> ctype { \
            return div_scalar_element(a, other); \
        }; \
        apply_unary_op_recursive<ctype>(result.data_ptr<ctype>(), result.strides(), \
                                       self_casted, self_casted.strides(), \
                                       0, 0, 0, static_cast<std::vector<int64_t>>(self.shape()), op); \
        break; \
    }

    switch (result_dtype) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(OP_CASE)
        default: TP_THROW(TypeError, "div_scalar: unsupported dtype");
    }
    #undef OP_CASE

    return result;
}

// Inplace Scalar
Tensor& add_scalar_inplace_kernel(Tensor& self, const Scalar& other, const Scalar& alpha) {
#if defined(_M_X64)
    // The in-place form walks the same buffer as source and destination; the
    // tier walk loads a lane before it stores it, so aliasing is safe.
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        !other.isComplex() && !alpha.isComplex() && self.is_contiguous()) {
        if (self.dtype() == DType::Float32) {
            const float scalar = alpha.to<float>() * other.to<float>();
            scalar_vec_run(SCALAR_VEC_ADD, self.data_ptr<float>(),
                           self.data_ptr<float>(), self.numel(), scalar);
        } else {
            const double scalar = alpha.to<double>() * other.to<double>();
            scalar_vec_run(SCALAR_VEC_ADD, self.data_ptr<double>(),
                           self.data_ptr<double>(), self.numel(), scalar);
        }
        return self;
    }
#endif

#if defined(__x86_64__)
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        !other.isComplex() && !alpha.isComplex() &&
        (cpu_has_avx512() || cpu_has_avx2f())) {
        if (self.is_contiguous()) {
            if (self.dtype() == DType::Float32) {
                const float scalar = alpha.to<float>() * other.to<float>();
                scalar_f32_contiguous(BIN_ADD, self.data_ptr<float>(),
                                      self.data_ptr<float>(), self.numel(), scalar);
            } else {
                const double scalar = alpha.to<double>() * other.to<double>();
                scalar_f64_contiguous(BIN_ADD, self.data_ptr<double>(),
                                      self.data_ptr<double>(), self.numel(), scalar);
            }
            return self;
        }
        if (!has_zero_stride_on_non_unit_dim(self)) {
            if (self.dtype() == DType::Float32) {
                scalar_f32_strided(BIN_ADD, self, self, alpha.to<float>() * other.to<float>());
            } else {
                scalar_f64_strided(BIN_ADD, self, self, alpha.to<double>() * other.to<double>());
            }
            return self;
        }
    }
    if (narrow_scalar_pair(self, self.dtype()) && !other.isComplex() &&
        !alpha.isComplex()) {
        if (narrow_scalar_fill(self, self, BIN_ADD,
                               narrow_scalar_fold(alpha, other, self.dtype()))) {
            return self;
        }
    }
#elif defined(__aarch64__)
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        !other.isComplex() && !alpha.isComplex() && self.is_contiguous()) {
        if (self.dtype() == DType::Float32) {
            scalar_f32_contiguous(BIN_ADD, self.data_ptr<float>(),
                                  self.data_ptr<float>(), self.numel(),
                                  alpha.to<float>() * other.to<float>());
        } else {
            scalar_f64_contiguous(BIN_ADD, self.data_ptr<double>(),
                                  self.data_ptr<double>(), self.numel(),
                                  alpha.to<double>() * other.to<double>());
        }
        return self;
    }
#endif

    #define OP_CASE(ctype, name) \
    case DType::name: { \
        auto op = [other, alpha](ctype a) -> ctype { \
            return add_scalar_element(a, alpha, other); \
        }; \
        apply_unary_op_recursive<ctype>(self.data_ptr<ctype>(), self.strides(), \
                                       self, self.strides(), \
                                       0, 0, 0, static_cast<std::vector<int64_t>>(self.shape()), op); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(OP_CASE)
        default: TP_THROW(TypeError, "add_scalar_: unsupported dtype");
    }
    #undef OP_CASE
    return self;
}

Tensor& sub_scalar_inplace_kernel(Tensor& self, const Scalar& other, const Scalar& alpha) {
#if defined(_M_X64)
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        !other.isComplex() && !alpha.isComplex() && self.is_contiguous()) {
        if (self.dtype() == DType::Float32) {
            const float scalar = alpha.to<float>() * other.to<float>();
            scalar_vec_run(SCALAR_VEC_ADD, self.data_ptr<float>(),
                           self.data_ptr<float>(), self.numel(),
                           static_cast<double>(-scalar));
        } else {
            const double scalar = alpha.to<double>() * other.to<double>();
            scalar_vec_run(SCALAR_VEC_ADD, self.data_ptr<double>(),
                           self.data_ptr<double>(), self.numel(), -scalar);
        }
        return self;
    }
#endif

#if defined(__x86_64__)
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        !other.isComplex() && !alpha.isComplex() &&
        (cpu_has_avx512() || cpu_has_avx2f())) {
        if (self.is_contiguous()) {
            if (self.dtype() == DType::Float32) {
                const float scalar = alpha.to<float>() * other.to<float>();
                scalar_f32_contiguous(BIN_ADD, self.data_ptr<float>(),
                                      self.data_ptr<float>(), self.numel(), -scalar);
            } else {
                const double scalar = alpha.to<double>() * other.to<double>();
                scalar_f64_contiguous(BIN_ADD, self.data_ptr<double>(),
                                      self.data_ptr<double>(), self.numel(), -scalar);
            }
            return self;
        }
        if (!has_zero_stride_on_non_unit_dim(self)) {
            if (self.dtype() == DType::Float32) {
                scalar_f32_strided(BIN_ADD, self, self, -(alpha.to<float>() * other.to<float>()));
            } else {
                scalar_f64_strided(BIN_ADD, self, self, -(alpha.to<double>() * other.to<double>()));
            }
            return self;
        }
    }
    if (narrow_scalar_pair(self, self.dtype()) && !other.isComplex() &&
        !alpha.isComplex()) {
        if (narrow_scalar_fill(
                self, self, BIN_ADD,
                -narrow_scalar_fold(alpha, other, self.dtype()))) {
            return self;
        }
    }
#elif defined(__aarch64__)
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        !other.isComplex() && !alpha.isComplex() && self.is_contiguous()) {
        if (self.dtype() == DType::Float32) {
            scalar_f32_contiguous(BIN_ADD, self.data_ptr<float>(),
                                  self.data_ptr<float>(), self.numel(),
                                  -(alpha.to<float>() * other.to<float>()));
        } else {
            scalar_f64_contiguous(BIN_ADD, self.data_ptr<double>(),
                                  self.data_ptr<double>(), self.numel(),
                                  -(alpha.to<double>() * other.to<double>()));
        }
        return self;
    }
#endif

    #define OP_CASE(ctype, name) \
    case DType::name: { \
        auto op = [other, alpha](ctype a) -> ctype { \
            return sub_scalar_element(a, alpha, other); \
        }; \
        apply_unary_op_recursive<ctype>(self.data_ptr<ctype>(), self.strides(), \
                                        self, self.strides(), \
                                        0, 0, 0, static_cast<std::vector<int64_t>>(self.shape()), op); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(OP_CASE)
        default: TP_THROW(TypeError, "sub_scalar_: unsupported dtype");
    }
    #undef OP_CASE
    return self;
}

Tensor& mul_scalar_inplace_kernel(Tensor& self, const Scalar& other) {
#if defined(_M_X64)
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        !other.isComplex() && self.is_contiguous()) {
        if (self.dtype() == DType::Float32) {
            scalar_vec_run(SCALAR_VEC_MUL, self.data_ptr<float>(),
                           self.data_ptr<float>(), self.numel(),
                           static_cast<double>(other.to<float>()));
        } else {
            scalar_vec_run(SCALAR_VEC_MUL, self.data_ptr<double>(),
                           self.data_ptr<double>(), self.numel(),
                           other.to<double>());
        }
        return self;
    }
#endif

#if defined(__x86_64__)
    if (self.dtype() == DType::Float32 && !other.isComplex() &&
        (cpu_has_avx512() || cpu_has_avx2f())) {
        if (self.is_contiguous()) {
            scalar_f32_contiguous(BIN_MUL, self.data_ptr<float>(),
                                  self.data_ptr<float>(), self.numel(),
                                  other.to<float>());
            return self;
        }
        if (!has_zero_stride_on_non_unit_dim(self)) {
            scalar_f32_strided(BIN_MUL, self, self, other.to<float>());
            return self;
        }
    }
    if (self.dtype() == DType::Float64 && !other.isComplex() &&
        (cpu_has_avx512() || cpu_has_avx2f())) {
        if (self.is_contiguous()) {
            scalar_f64_contiguous(BIN_MUL, self.data_ptr<double>(),
                                  self.data_ptr<double>(), self.numel(),
                                  other.to<double>());
            return self;
        }
        if (!has_zero_stride_on_non_unit_dim(self)) {
            scalar_f64_strided(BIN_MUL, self, self, other.to<double>());
            return self;
        }
    }
    if (self.dtype() == DType::ComplexFloat && !other.isComplex() &&
        self.is_contiguous() && (cpu_has_avx512() || cpu_has_avx2f())) {
        auto* sp = reinterpret_cast<float*>(self.data_ptr<complex<float>>());
        scalar_f32_contiguous(BIN_MUL, sp, sp, self.numel() * 2, other.to<float>());
        return self;
    }
    if (self.dtype() == DType::ComplexDouble && !other.isComplex() &&
        self.is_contiguous() && (cpu_has_avx512() || cpu_has_avx2f())) {
        auto* sp = reinterpret_cast<double*>(self.data_ptr<complex<double>>());
        scalar_f64_contiguous(BIN_MUL, sp, sp, self.numel() * 2, other.to<double>());
        return self;
    }
#endif

#if defined(__x86_64__)
    if (narrow_scalar_pair(self, self.dtype()) && !other.isComplex()) {
        if (narrow_scalar_fill(self, self, BIN_MUL, other.to<float>())) {
            return self;
        }
    }
#elif defined(__aarch64__)
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        !other.isComplex() && self.is_contiguous()) {
        if (self.dtype() == DType::Float32) {
            scalar_f32_contiguous(BIN_MUL, self.data_ptr<float>(),
                                  self.data_ptr<float>(), self.numel(),
                                  other.to<float>());
        } else {
            scalar_f64_contiguous(BIN_MUL, self.data_ptr<double>(),
                                  self.data_ptr<double>(), self.numel(),
                                  other.to<double>());
        }
        return self;
    }
#endif

    #define OP_CASE(ctype, name) \
    case DType::name: { \
        auto op = [other](ctype a) -> ctype { \
            return mul_scalar_element(a, other); \
        }; \
        apply_unary_op_recursive<ctype>(self.data_ptr<ctype>(), self.strides(), \
                                       self, self.strides(), \
                                       0, 0, 0, static_cast<std::vector<int64_t>>(self.shape()), op); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(OP_CASE)
        default: TP_THROW(TypeError, "mul_scalar_: unsupported dtype");
    }
    #undef OP_CASE
    return self;
}

Tensor& div_scalar_inplace_kernel(Tensor& self, const Scalar& other) {
#if defined(_M_X64)
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        !other.isComplex() && self.is_contiguous()) {
        if (self.dtype() == DType::Float32) {
            scalar_vec_run(SCALAR_VEC_DIV, self.data_ptr<float>(),
                           self.data_ptr<float>(), self.numel(),
                           static_cast<double>(other.to<float>()));
        } else {
            scalar_vec_run(SCALAR_VEC_DIV, self.data_ptr<double>(),
                           self.data_ptr<double>(), self.numel(),
                           other.to<double>());
        }
        return self;
    }
#endif

#if defined(__x86_64__)
    if (self.dtype() == DType::Float32 && !other.isComplex() &&
        (cpu_has_avx512() || cpu_has_avx2f())) {
        if (self.is_contiguous()) {
            scalar_f32_contiguous(BIN_DIV, self.data_ptr<float>(),
                                  self.data_ptr<float>(), self.numel(),
                                  other.to<float>());
            return self;
        }
        if (!has_zero_stride_on_non_unit_dim(self)) {
            scalar_f32_strided(BIN_DIV, self, self, other.to<float>());
            return self;
        }
    }
    if (self.dtype() == DType::Float64 && !other.isComplex() &&
        (cpu_has_avx512() || cpu_has_avx2f())) {
        if (self.is_contiguous()) {
            scalar_f64_contiguous(BIN_DIV, self.data_ptr<double>(),
                                  self.data_ptr<double>(), self.numel(),
                                  other.to<double>());
            return self;
        }
        if (!has_zero_stride_on_non_unit_dim(self)) {
            scalar_f64_strided(BIN_DIV, self, self, other.to<double>());
            return self;
        }
    }
    if (self.dtype() == DType::ComplexFloat && !other.isComplex() &&
        self.is_contiguous() && (cpu_has_avx512() || cpu_has_avx2f())) {
        auto* sp = reinterpret_cast<float*>(self.data_ptr<complex<float>>());
        scalar_f32_contiguous(BIN_DIV, sp, sp, self.numel() * 2, other.to<float>());
        return self;
    }
    if (self.dtype() == DType::ComplexDouble && !other.isComplex() &&
        self.is_contiguous() && (cpu_has_avx512() || cpu_has_avx2f())) {
        auto* sp = reinterpret_cast<double*>(self.data_ptr<complex<double>>());
        scalar_f64_contiguous(BIN_DIV, sp, sp, self.numel() * 2, other.to<double>());
        return self;
    }
#endif

#if defined(__x86_64__)
    if (narrow_scalar_pair(self, self.dtype()) && !other.isComplex()) {
        if (narrow_scalar_fill(self, self, BIN_DIV, other.to<float>())) {
            return self;
        }
    }
#endif

    #define OP_CASE(ctype, name) \
    case DType::name: { \
        auto op = [other](ctype a) -> ctype { \
            return div_scalar_element(a, other); \
        }; \
        apply_unary_op_recursive<ctype>(self.data_ptr<ctype>(), self.strides(), \
                                       self, self.strides(), \
                                       0, 0, 0, static_cast<std::vector<int64_t>>(self.shape()), op); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(OP_CASE)
        default: TP_THROW(TypeError, "div_scalar_: unsupported dtype");
    }
    #undef OP_CASE
    return self;
}

// Keep the common contiguous float32 case fused, and use one native ternary
// traversal for every broadcasted/promotion path.  The latter is important:
// composing mul() and add() here would reintroduce the Python/composite
// implementation that this operator is meant to replace.
#if defined(TP_VECREDUCED_X86)
// The reduced width crosses between the two widths once per step of the
// formula.  The hardware crossing does that in one instruction, where the
// software one takes several and stands in the way of the walk vectorizing.
//
// The steps are the ones the software walk takes, in the same order: the
// scaled product is narrowed before it is applied, so the answer of one
// step is the one the next step reads.  Every step therefore lands on the
// pattern the software walk lands on.
//
// The elements that do not fill a step are answered by the software walk,
// one element at a time.
template <bool Stream>
TP_VECRED_AVX2_F16C_NOINLINE
void addcmul_half_avx2(const tensorplay::Half* self,
                       const tensorplay::Half* tensor1,
                       const tensorplay::Half* tensor2, float alpha,
                       tensorplay::Half* result, int64_t begin, int64_t end) {
    const auto* self_bits = reinterpret_cast<const uint16_t*>(self);
    const auto* t1_bits = reinterpret_cast<const uint16_t*>(tensor1);
    const auto* t2_bits = reinterpret_cast<const uint16_t*>(tensor2);
    auto* out_bits = reinterpret_cast<uint16_t*>(result);
    const __m256 scale = _mm256_set1_ps(alpha);
    int64_t i = begin;
    if constexpr (Stream) {
        // A streamed store writes a whole 32-byte block, and the span the
        // thread was handed begins wherever the split left it, so the
        // elements before the first block are answered one at a time.
        while (i < end &&
               (reinterpret_cast<uintptr_t>(out_bits + i) & 31u) != 0) {
            const float product = alpha * static_cast<float>(tensor1[i]);
            result[i] = tensorplay::Half(
                static_cast<float>(self[i]) +
                product * static_cast<float>(tensor2[i]));
            ++i;
        }
    }
    // A step answers two blocks of sixteen.  Both blocks' operands are taken
    // whole at the head of the step, then the leading block is crossed and
    // answered before the trailing block is crossed, so one block's answers
    // are in flight at a time while the memory of both has already been
    // asked for.
    for (; i + 32 <= end; i += 32) {
        const __m256i s_a =
            tensorplay::cpu::vecreduced::load_f16_16(self_bits + i);
        const __m256i x_a =
            tensorplay::cpu::vecreduced::load_f16_16(t1_bits + i);
        const __m256i y_a =
            tensorplay::cpu::vecreduced::load_f16_16(t2_bits + i);
        const __m256i s_b =
            tensorplay::cpu::vecreduced::load_f16_16(self_bits + i + 16);
        const __m256i x_b =
            tensorplay::cpu::vecreduced::load_f16_16(t1_bits + i + 16);
        const __m256i y_b =
            tensorplay::cpu::vecreduced::load_f16_16(t2_bits + i + 16);
        __m256 s0, s1, x0, x1, y0, y1;
        tensorplay::cpu::vecreduced::widen_f16_16_block(s_a, s0, s1);
        tensorplay::cpu::vecreduced::widen_f16_16_block(x_a, x0, x1);
        tensorplay::cpu::vecreduced::widen_f16_16_block(y_a, y0, y1);
        const __m256i leading = tensorplay::cpu::vecreduced::narrow_f16_block(
            _mm256_add_ps(s0, _mm256_mul_ps(_mm256_mul_ps(scale, x0), y0)),
            _mm256_add_ps(s1, _mm256_mul_ps(_mm256_mul_ps(scale, x1), y1)));
        tensorplay::cpu::vecreduced::widen_f16_16_block(s_b, s0, s1);
        tensorplay::cpu::vecreduced::widen_f16_16_block(x_b, x0, x1);
        tensorplay::cpu::vecreduced::widen_f16_16_block(y_b, y0, y1);
        const __m256i trailing = tensorplay::cpu::vecreduced::narrow_f16_block(
            _mm256_add_ps(s0, _mm256_mul_ps(_mm256_mul_ps(scale, x0), y0)),
            _mm256_add_ps(s1, _mm256_mul_ps(_mm256_mul_ps(scale, x1), y1)));
        tensorplay::cpu::vecreduced::store_f16_block<Stream>(out_bits + i,
                                                             leading);
        tensorplay::cpu::vecreduced::store_f16_block<Stream>(out_bits + i + 16,
                                                             trailing);
    }
    for (; i + 8 <= end; i += 8) {
        const __m256 s = tensorplay::cpu::vecreduced::widen8(self_bits + i);
        const __m256 x = tensorplay::cpu::vecreduced::widen8(t1_bits + i);
        const __m256 y = tensorplay::cpu::vecreduced::widen8(t2_bits + i);
        const __m256 product = _mm256_mul_ps(scale, x);
        const __m256 scaled = _mm256_mul_ps(product, y);
        tensorplay::cpu::vecreduced::lay_f16_8<Stream>(
            out_bits + i, _mm256_add_ps(s, scaled));
    }
    for (; i < end; ++i) {
        const float product = alpha * static_cast<float>(tensor1[i]);
        result[i] = tensorplay::Half(static_cast<float>(self[i]) +
                                      product * static_cast<float>(tensor2[i]));
    }
    if constexpr (Stream) {
        // The streamed blocks are complete once this returns; what reads the
        // destination afterwards has to see them in order.
        _mm_sfence();
    }
}

template <bool Stream>
TP_VECRED_AVX2_F16C_NOINLINE
void addcdiv_half_avx2(const tensorplay::Half* self,
                       const tensorplay::Half* tensor1,
                       const tensorplay::Half* tensor2, float alpha,
                       tensorplay::Half* result, int64_t begin, int64_t end) {
    const auto* self_bits = reinterpret_cast<const uint16_t*>(self);
    const auto* t1_bits = reinterpret_cast<const uint16_t*>(tensor1);
    const auto* t2_bits = reinterpret_cast<const uint16_t*>(tensor2);
    auto* out_bits = reinterpret_cast<uint16_t*>(result);
    const __m256 scale = _mm256_set1_ps(alpha);
    int64_t i = begin;
    if constexpr (Stream) {
        // A streamed store writes a whole 32-byte block, and the span the
        // thread was handed begins wherever the split left it, so the
        // elements before the first block are answered one at a time.
        while (i < end &&
               (reinterpret_cast<uintptr_t>(out_bits + i) & 31u) != 0) {
            const float product = alpha * static_cast<float>(tensor1[i]);
            result[i] = tensorplay::Half(
                static_cast<float>(self[i]) +
                product / static_cast<float>(tensor2[i]));
            ++i;
        }
    }
    // A step answers two blocks of sixteen.  Both blocks' operands are taken
    // whole at the head of the step, then the leading block is crossed and
    // answered before the trailing block is crossed, so one block's
    // quotients are in flight at a time while the memory of both has already
    // been asked for.
    for (; i + 32 <= end; i += 32) {
        const __m256i s_a =
            tensorplay::cpu::vecreduced::load_f16_16(self_bits + i);
        const __m256i x_a =
            tensorplay::cpu::vecreduced::load_f16_16(t1_bits + i);
        const __m256i y_a =
            tensorplay::cpu::vecreduced::load_f16_16(t2_bits + i);
        const __m256i s_b =
            tensorplay::cpu::vecreduced::load_f16_16(self_bits + i + 16);
        const __m256i x_b =
            tensorplay::cpu::vecreduced::load_f16_16(t1_bits + i + 16);
        const __m256i y_b =
            tensorplay::cpu::vecreduced::load_f16_16(t2_bits + i + 16);
        __m256 s0, s1, x0, x1, y0, y1;
        tensorplay::cpu::vecreduced::widen_f16_16_block(s_a, s0, s1);
        tensorplay::cpu::vecreduced::widen_f16_16_block(x_a, x0, x1);
        tensorplay::cpu::vecreduced::widen_f16_16_block(y_a, y0, y1);
        const __m256i leading = tensorplay::cpu::vecreduced::narrow_f16_block(
            _mm256_add_ps(s0, _mm256_div_ps(_mm256_mul_ps(scale, x0), y0)),
            _mm256_add_ps(s1, _mm256_div_ps(_mm256_mul_ps(scale, x1), y1)));
        tensorplay::cpu::vecreduced::widen_f16_16_block(s_b, s0, s1);
        tensorplay::cpu::vecreduced::widen_f16_16_block(x_b, x0, x1);
        tensorplay::cpu::vecreduced::widen_f16_16_block(y_b, y0, y1);
        const __m256i trailing = tensorplay::cpu::vecreduced::narrow_f16_block(
            _mm256_add_ps(s0, _mm256_div_ps(_mm256_mul_ps(scale, x0), y0)),
            _mm256_add_ps(s1, _mm256_div_ps(_mm256_mul_ps(scale, x1), y1)));
        tensorplay::cpu::vecreduced::store_f16_block<Stream>(out_bits + i,
                                                             leading);
        tensorplay::cpu::vecreduced::store_f16_block<Stream>(out_bits + i + 16,
                                                             trailing);
    }
    for (; i + 8 <= end; i += 8) {
        const __m256 s = tensorplay::cpu::vecreduced::widen8(self_bits + i);
        const __m256 x = tensorplay::cpu::vecreduced::widen8(t1_bits + i);
        const __m256 y = tensorplay::cpu::vecreduced::widen8(t2_bits + i);
        const __m256 product = _mm256_mul_ps(scale, x);
        const __m256 scaled = _mm256_div_ps(product, y);
        tensorplay::cpu::vecreduced::lay_f16_8<Stream>(
            out_bits + i, _mm256_add_ps(s, scaled));
    }
    for (; i < end; ++i) {
        const float product = alpha * static_cast<float>(tensor1[i]);
        result[i] = tensorplay::Half(static_cast<float>(self[i]) +
                                      product / static_cast<float>(tensor2[i]));
    }
    if constexpr (Stream) {
        // The streamed blocks are complete once this returns; what reads the
        // destination afterwards has to see them in order.
        _mm_sfence();
    }
}
// The other reduced width crosses by a shift of the single-precision
// pattern, so its walk is the same shape as the half one.
TP_VECRED_AVX2_FMA_NOINLINE
void addcmul_bf16_walk(const tensorplay::BFloat16* self,
                        const tensorplay::BFloat16* tensor1,
                        const tensorplay::BFloat16* tensor2, float alpha,
                        tensorplay::BFloat16* result, int64_t begin, int64_t end) {
    const auto* self_bits = reinterpret_cast<const uint16_t*>(self);
    const auto* t1_bits = reinterpret_cast<const uint16_t*>(tensor1);
    const auto* t2_bits = reinterpret_cast<const uint16_t*>(tensor2);
    auto* out_bits = reinterpret_cast<uint16_t*>(result);
    const __m256 scale = _mm256_set1_ps(alpha);
    int64_t i = begin;
    // Four answers are built before any of them is stored: the crossing into
    // and out of single precision and the multiplication are independent per
    // answer, so a wider step keeps more of them in flight.
    for (; i + 32 <= end; i += 32) {
        __m256 s0, s1, x0, x1, y0, y1;
        tensorplay::cpu::vecreduced::widen_bf16_16(self_bits + i, s0, s1);
        tensorplay::cpu::vecreduced::widen_bf16_16(t1_bits + i, x0, x1);
        tensorplay::cpu::vecreduced::widen_bf16_16(t2_bits + i, y0, y1);
        __m256 s2, s3, x2, x3, y2, y3;
        tensorplay::cpu::vecreduced::widen_bf16_16(self_bits + i + 16, s2, s3);
        tensorplay::cpu::vecreduced::widen_bf16_16(t1_bits + i + 16, x2, x3);
        tensorplay::cpu::vecreduced::widen_bf16_16(t2_bits + i + 16, y2, y3);
        tensorplay::cpu::vecreduced::store_bf16_16_pair(
            out_bits + i,
            _mm256_fmadd_ps(_mm256_mul_ps(scale, x0), y0, s0),
            _mm256_fmadd_ps(_mm256_mul_ps(scale, x1), y1, s1));
        tensorplay::cpu::vecreduced::store_bf16_16_pair(
            out_bits + i + 16,
            _mm256_fmadd_ps(_mm256_mul_ps(scale, x2), y2, s2),
            _mm256_fmadd_ps(_mm256_mul_ps(scale, x3), y3, s3));
    }
    for (; i + 16 <= end; i += 16) {
        __m256 s0, s1, x0, x1, y0, y1;
        tensorplay::cpu::vecreduced::widen_bf16_16(self_bits + i, s0, s1);
        tensorplay::cpu::vecreduced::widen_bf16_16(t1_bits + i, x0, x1);
        tensorplay::cpu::vecreduced::widen_bf16_16(t2_bits + i, y0, y1);
        const __m256 p0 = _mm256_mul_ps(scale, x0);
        const __m256 q0 = _mm256_mul_ps(p0, y0);
        const __m256 p1 = _mm256_mul_ps(scale, x1);
        const __m256 q1 = _mm256_mul_ps(p1, y1);
        tensorplay::cpu::vecreduced::store_bf16_16_pair(
            out_bits + i, _mm256_add_ps(s0, q0), _mm256_add_ps(s1, q1));
    }
    for (; i + 8 <= end; i += 8) {
        const __m256 s = tensorplay::cpu::vecreduced::widen_bf16_8(self_bits + i);
        const __m256 x = tensorplay::cpu::vecreduced::widen_bf16_8(t1_bits + i);
        const __m256 y = tensorplay::cpu::vecreduced::widen_bf16_8(t2_bits + i);
        const __m256 product = _mm256_mul_ps(scale, x);
        const __m256 scaled = _mm256_mul_ps(product, y);
        tensorplay::cpu::vecreduced::store_bf16_8(
            out_bits + i, _mm256_add_ps(s, scaled));
    }
    for (; i < end; ++i) {
        const float product = alpha * static_cast<float>(tensor1[i]);
        result[i] = tensorplay::BFloat16(static_cast<float>(self[i]) +
                                          product * static_cast<float>(tensor2[i]));
    }
}

TP_VECRED_AVX2_FMA_NOINLINE
void addcdiv_bf16_walk(const tensorplay::BFloat16* self,
                        const tensorplay::BFloat16* tensor1,
                        const tensorplay::BFloat16* tensor2, float alpha,
                        tensorplay::BFloat16* result, int64_t begin, int64_t end) {
    const auto* self_bits = reinterpret_cast<const uint16_t*>(self);
    const auto* t1_bits = reinterpret_cast<const uint16_t*>(tensor1);
    const auto* t2_bits = reinterpret_cast<const uint16_t*>(tensor2);
    auto* out_bits = reinterpret_cast<uint16_t*>(result);
    const __m256 scale = _mm256_set1_ps(alpha);
    int64_t i = begin;
    // The division is the long pole, so four of them are in flight before
    // the first answer is stored.
    for (; i + 32 <= end; i += 32) {
        __m256 s0, s1, x0, x1, y0, y1;
        tensorplay::cpu::vecreduced::widen_bf16_16(self_bits + i, s0, s1);
        tensorplay::cpu::vecreduced::widen_bf16_16(t1_bits + i, x0, x1);
        tensorplay::cpu::vecreduced::widen_bf16_16(t2_bits + i, y0, y1);
        __m256 s2, s3, x2, x3, y2, y3;
        tensorplay::cpu::vecreduced::widen_bf16_16(self_bits + i + 16, s2, s3);
        tensorplay::cpu::vecreduced::widen_bf16_16(t1_bits + i + 16, x2, x3);
        tensorplay::cpu::vecreduced::widen_bf16_16(t2_bits + i + 16, y2, y3);
        tensorplay::cpu::vecreduced::store_bf16_16_pair(
            out_bits + i,
            _mm256_add_ps(s0, _mm256_div_ps(_mm256_mul_ps(scale, x0), y0)),
            _mm256_add_ps(s1, _mm256_div_ps(_mm256_mul_ps(scale, x1), y1)));
        tensorplay::cpu::vecreduced::store_bf16_16_pair(
            out_bits + i + 16,
            _mm256_add_ps(s2, _mm256_div_ps(_mm256_mul_ps(scale, x2), y2)),
            _mm256_add_ps(s3, _mm256_div_ps(_mm256_mul_ps(scale, x3), y3)));
    }
    for (; i + 16 <= end; i += 16) {
        __m256 s0, s1, x0, x1, y0, y1;
        tensorplay::cpu::vecreduced::widen_bf16_16(self_bits + i, s0, s1);
        tensorplay::cpu::vecreduced::widen_bf16_16(t1_bits + i, x0, x1);
        tensorplay::cpu::vecreduced::widen_bf16_16(t2_bits + i, y0, y1);
        const __m256 p0 = _mm256_mul_ps(scale, x0);
        const __m256 q0 = _mm256_div_ps(p0, y0);
        const __m256 p1 = _mm256_mul_ps(scale, x1);
        const __m256 q1 = _mm256_div_ps(p1, y1);
        tensorplay::cpu::vecreduced::store_bf16_16_pair(
            out_bits + i, _mm256_add_ps(s0, q0), _mm256_add_ps(s1, q1));
    }
    for (; i + 8 <= end; i += 8) {
        const __m256 s = tensorplay::cpu::vecreduced::widen_bf16_8(self_bits + i);
        const __m256 x = tensorplay::cpu::vecreduced::widen_bf16_8(t1_bits + i);
        const __m256 y = tensorplay::cpu::vecreduced::widen_bf16_8(t2_bits + i);
        const __m256 product = _mm256_mul_ps(scale, x);
        const __m256 scaled = _mm256_div_ps(product, y);
        tensorplay::cpu::vecreduced::store_bf16_8(
            out_bits + i, _mm256_add_ps(s, scaled));
    }
    for (; i < end; ++i) {
        const float product = alpha * static_cast<float>(tensor1[i]);
        result[i] = tensorplay::BFloat16(static_cast<float>(self[i]) +
                                          product / static_cast<float>(tensor2[i]));
    }
}

// The single precision and the double precision walks walk eight and four
// elements at a time.  The scaled product is rounded before it is applied,
// the same way the scalar walk rounds it.
template <bool Stream>
TP_VECRED_AVX2_FMA_NOINLINE
void addcmul_f32_avx2(const float* self, const float* tensor1,
                      const float* tensor2, float alpha, float* result,
                      int64_t begin, int64_t end) {
    const __m256 scale = _mm256_set1_ps(alpha);
    using tensorplay::cpu::streamdst::lay_f32_block;
    int64_t i = begin;
    if constexpr (Stream) {
        // A streamed store writes a whole 32-byte block, and the span the
        // thread was handed begins wherever the split left it, so the
        // elements before the first block are answered one at a time.
        while (i < end &&
               (reinterpret_cast<uintptr_t>(result + i) & 31u) != 0) {
            result[i] = self[i] + alpha * tensor1[i] * tensor2[i];
            ++i;
        }
    }
    // Four answers are built before any of them is stored: the loads and the
    // multiplication of one do not wait on the next, so a wider step keeps
    // more of the walk in flight.
    for (; i + 32 <= end; i += 32) {
        if constexpr (Stream) {
            // A walk with this much to carry waits on the memory rather than
            // on the arithmetic, so the pair of lines each operand reads four
            // blocks ahead is asked for while this block is answered.  The
            // destination is left out: it goes past the cache anyway, and
            // fetching a line only to overwrite it is the cost the streamed
            // store exists to avoid.
            _mm_prefetch(reinterpret_cast<const char*>(self + i + 128),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(self + i + 144),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(tensor1 + i + 128),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(tensor1 + i + 144),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(tensor2 + i + 128),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(tensor2 + i + 144),
                         _MM_HINT_T0);
        }
        const __m256 s0 = _mm256_loadu_ps(self + i);
        const __m256 x0 = _mm256_loadu_ps(tensor1 + i);
        const __m256 y0 = _mm256_loadu_ps(tensor2 + i);
        const __m256 s1 = _mm256_loadu_ps(self + i + 8);
        const __m256 x1 = _mm256_loadu_ps(tensor1 + i + 8);
        const __m256 y1 = _mm256_loadu_ps(tensor2 + i + 8);
        const __m256 s2 = _mm256_loadu_ps(self + i + 16);
        const __m256 x2 = _mm256_loadu_ps(tensor1 + i + 16);
        const __m256 y2 = _mm256_loadu_ps(tensor2 + i + 16);
        const __m256 s3 = _mm256_loadu_ps(self + i + 24);
        const __m256 x3 = _mm256_loadu_ps(tensor1 + i + 24);
        const __m256 y3 = _mm256_loadu_ps(tensor2 + i + 24);
        lay_f32_block<Stream>(
            result + i, _mm256_fmadd_ps(_mm256_mul_ps(scale, x0), y0, s0));
        lay_f32_block<Stream>(
            result + i + 8, _mm256_fmadd_ps(_mm256_mul_ps(scale, x1), y1, s1));
        lay_f32_block<Stream>(
            result + i + 16, _mm256_fmadd_ps(_mm256_mul_ps(scale, x2), y2, s2));
        lay_f32_block<Stream>(
            result + i + 24, _mm256_fmadd_ps(_mm256_mul_ps(scale, x3), y3, s3));
    }
    for (; i + 16 <= end; i += 16) {
        const __m256 s0 = _mm256_loadu_ps(self + i);
        const __m256 x0 = _mm256_loadu_ps(tensor1 + i);
        const __m256 y0 = _mm256_loadu_ps(tensor2 + i);
        const __m256 s1 = _mm256_loadu_ps(self + i + 8);
        const __m256 x1 = _mm256_loadu_ps(tensor1 + i + 8);
        const __m256 y1 = _mm256_loadu_ps(tensor2 + i + 8);
        lay_f32_block<Stream>(
            result + i, _mm256_fmadd_ps(_mm256_mul_ps(scale, x0), y0, s0));
        lay_f32_block<Stream>(
            result + i + 8, _mm256_fmadd_ps(_mm256_mul_ps(scale, x1), y1, s1));
    }
    for (; i + 8 <= end; i += 8) {
        const __m256 s = _mm256_loadu_ps(self + i);
        const __m256 x = _mm256_loadu_ps(tensor1 + i);
        const __m256 y = _mm256_loadu_ps(tensor2 + i);
        lay_f32_block<Stream>(
            result + i, _mm256_fmadd_ps(_mm256_mul_ps(scale, x), y, s));
    }
    for (; i < end; ++i) {
        result[i] = self[i] + alpha * tensor1[i] * tensor2[i];
    }
    if constexpr (Stream) {
        // The streamed blocks are complete once this returns; what reads the
        // destination afterwards has to see them in order.
        _mm_sfence();
    }
}

template <bool Stream>
TP_VECRED_AVX2_FMA_NOINLINE
void addcdiv_f32_avx2(const float* self, const float* tensor1,
                      const float* tensor2, float alpha, float* result,
                      int64_t begin, int64_t end) {
    const __m256 scale = _mm256_set1_ps(alpha);
    using tensorplay::cpu::streamdst::lay_f32_block;
    int64_t i = begin;
    if constexpr (Stream) {
        // A streamed store writes a whole 32-byte block, and the span the
        // thread was handed begins wherever the split left it, so the
        // elements before the first block are answered one at a time.
        while (i < end &&
               (reinterpret_cast<uintptr_t>(result + i) & 31u) != 0) {
            result[i] = self[i] + alpha * tensor1[i] / tensor2[i];
            ++i;
        }
    }
    // The division is the long pole, so four of them are in flight before
    // the first answer is stored.
    for (; i + 32 <= end; i += 32) {
        if constexpr (Stream) {
            // The three operands are asked for four blocks ahead, the way the
            // multiply asks for them: the answer waits on the lines, not on
            // the arithmetic.
            _mm_prefetch(reinterpret_cast<const char*>(self + i + 128),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(self + i + 144),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(tensor1 + i + 128),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(tensor1 + i + 144),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(tensor2 + i + 128),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(tensor2 + i + 144),
                         _MM_HINT_T0);
        }
        const __m256 s0 = _mm256_loadu_ps(self + i);
        const __m256 x0 = _mm256_loadu_ps(tensor1 + i);
        const __m256 y0 = _mm256_loadu_ps(tensor2 + i);
        const __m256 s1 = _mm256_loadu_ps(self + i + 8);
        const __m256 x1 = _mm256_loadu_ps(tensor1 + i + 8);
        const __m256 y1 = _mm256_loadu_ps(tensor2 + i + 8);
        const __m256 s2 = _mm256_loadu_ps(self + i + 16);
        const __m256 x2 = _mm256_loadu_ps(tensor1 + i + 16);
        const __m256 y2 = _mm256_loadu_ps(tensor2 + i + 16);
        const __m256 s3 = _mm256_loadu_ps(self + i + 24);
        const __m256 x3 = _mm256_loadu_ps(tensor1 + i + 24);
        const __m256 y3 = _mm256_loadu_ps(tensor2 + i + 24);
        lay_f32_block<Stream>(
            result + i,
            _mm256_add_ps(s0, _mm256_div_ps(_mm256_mul_ps(scale, x0), y0)));
        lay_f32_block<Stream>(
            result + i + 8,
            _mm256_add_ps(s1, _mm256_div_ps(_mm256_mul_ps(scale, x1), y1)));
        lay_f32_block<Stream>(
            result + i + 16,
            _mm256_add_ps(s2, _mm256_div_ps(_mm256_mul_ps(scale, x2), y2)));
        lay_f32_block<Stream>(
            result + i + 24,
            _mm256_add_ps(s3, _mm256_div_ps(_mm256_mul_ps(scale, x3), y3)));
    }
    for (; i + 16 <= end; i += 16) {
        const __m256 s0 = _mm256_loadu_ps(self + i);
        const __m256 x0 = _mm256_loadu_ps(tensor1 + i);
        const __m256 y0 = _mm256_loadu_ps(tensor2 + i);
        const __m256 s1 = _mm256_loadu_ps(self + i + 8);
        const __m256 x1 = _mm256_loadu_ps(tensor1 + i + 8);
        const __m256 y1 = _mm256_loadu_ps(tensor2 + i + 8);
        lay_f32_block<Stream>(
            result + i,
            _mm256_add_ps(s0, _mm256_div_ps(_mm256_mul_ps(scale, x0), y0)));
        lay_f32_block<Stream>(
            result + i + 8,
            _mm256_add_ps(s1, _mm256_div_ps(_mm256_mul_ps(scale, x1), y1)));
    }
    for (; i + 8 <= end; i += 8) {
        const __m256 s = _mm256_loadu_ps(self + i);
        const __m256 x = _mm256_loadu_ps(tensor1 + i);
        const __m256 y = _mm256_loadu_ps(tensor2 + i);
        lay_f32_block<Stream>(
            result + i,
            _mm256_add_ps(s, _mm256_div_ps(_mm256_mul_ps(scale, x), y)));
    }
    for (; i < end; ++i) {
        result[i] = self[i] + alpha * tensor1[i] / tensor2[i];
    }
    if constexpr (Stream) {
        // The streamed blocks are complete once this returns; what reads the
        // destination afterwards has to see them in order.
        _mm_sfence();
    }
}

TP_VECRED_AVX2_FMA_NOINLINE
void addcmul_f64_avx2(const double* self, const double* tensor1,
                      const double* tensor2, double alpha, double* result,
                      int64_t begin, int64_t end) {
    const __m256d scale = _mm256_set1_pd(alpha);
    int64_t i = begin;
    for (; i + 8 <= end; i += 8) {
        const __m256d s0 = _mm256_loadu_pd(self + i);
        const __m256d x0 = _mm256_loadu_pd(tensor1 + i);
        const __m256d y0 = _mm256_loadu_pd(tensor2 + i);
        const __m256d s1 = _mm256_loadu_pd(self + i + 4);
        const __m256d x1 = _mm256_loadu_pd(tensor1 + i + 4);
        const __m256d y1 = _mm256_loadu_pd(tensor2 + i + 4);
        _mm256_storeu_pd(
            result + i,
            _mm256_fmadd_pd(_mm256_mul_pd(scale, x0), y0, s0));
        _mm256_storeu_pd(
            result + i + 4,
            _mm256_fmadd_pd(_mm256_mul_pd(scale, x1), y1, s1));
    }
    for (; i + 4 <= end; i += 4) {
        const __m256d s = _mm256_loadu_pd(self + i);
        const __m256d x = _mm256_loadu_pd(tensor1 + i);
        const __m256d y = _mm256_loadu_pd(tensor2 + i);
        _mm256_storeu_pd(result + i,
                         _mm256_fmadd_pd(_mm256_mul_pd(scale, x), y, s));
    }
    for (; i < end; ++i) {
        result[i] = self[i] + alpha * tensor1[i] * tensor2[i];
    }
}

TP_VECRED_AVX2_FMA_NOINLINE
void addcdiv_f64_avx2(const double* self, const double* tensor1,
                      const double* tensor2, double alpha, double* result,
                      int64_t begin, int64_t end) {
    const __m256d scale = _mm256_set1_pd(alpha);
    int64_t i = begin;
    for (; i + 8 <= end; i += 8) {
        const __m256d s0 = _mm256_loadu_pd(self + i);
        const __m256d x0 = _mm256_loadu_pd(tensor1 + i);
        const __m256d y0 = _mm256_loadu_pd(tensor2 + i);
        const __m256d s1 = _mm256_loadu_pd(self + i + 4);
        const __m256d x1 = _mm256_loadu_pd(tensor1 + i + 4);
        const __m256d y1 = _mm256_loadu_pd(tensor2 + i + 4);
        _mm256_storeu_pd(
            result + i,
            _mm256_add_pd(s0, _mm256_div_pd(_mm256_mul_pd(scale, x0), y0)));
        _mm256_storeu_pd(
            result + i + 4,
            _mm256_add_pd(s1, _mm256_div_pd(_mm256_mul_pd(scale, x1), y1)));
    }
    for (; i + 4 <= end; i += 4) {
        const __m256d s = _mm256_loadu_pd(self + i);
        const __m256d x = _mm256_loadu_pd(tensor1 + i);
        const __m256d y = _mm256_loadu_pd(tensor2 + i);
        _mm256_storeu_pd(result + i,
                         _mm256_add_pd(
                             s, _mm256_div_pd(_mm256_mul_pd(scale, x), y)));
    }
    for (; i < end; ++i) {
        result[i] = self[i] + alpha * tensor1[i] / tensor2[i];
    }
}

#endif  // TP_VECREDUCED_X86

// The dense walk: element i of each operand lands on element i of the answer,
// which the caller either hands over as the destination it wants filled or
// leaves undefined for a block of its own.  The product is scaled before it is
// applied, so the value is taken at the width the answer comes in.
template <typename T>
void addcmul_dense_walk(const Tensor& self, const Tensor& tensor1,
                        const Tensor& tensor2, const Scalar& value,
                        Tensor& result) {
    // A reduced width carries its arithmetic through single precision, so
    // the answer is computed there and narrowed once.  The scale is taken
    // at that width too: narrowing it first would move it away from the
    // value the caller handed in.
    using compute_t = typename OpMathType<T>::type;
    const T* self_ptr = self.data_ptr<T>();
    const T* tensor1_ptr = tensor1.data_ptr<T>();
    const T* tensor2_ptr = tensor2.data_ptr<T>();
    T* result_ptr = result.data_ptr<T>();
    const compute_t alpha = value.to<compute_t>();
    const int64_t n = self.numel();
#if defined(TP_VECREDUCED_X86)
    if constexpr (std::is_same_v<T, tensorplay::Half>) {
        if (tensorplay::cpu::vecreduced::f16c_available()) {
            const float scale = static_cast<float>(alpha);
            if (tensorplay::cpu::streamdst::ternary_works_past_cache(
                    n, result_ptr, self_ptr, tensor1_ptr, tensor2_ptr)) {
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                    addcmul_half_avx2<true>(self_ptr, tensor1_ptr, tensor2_ptr,
                                            scale, result_ptr, begin, end);
                });
                return;
            }
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                addcmul_half_avx2<false>(self_ptr, tensor1_ptr, tensor2_ptr,
                                         scale, result_ptr, begin, end);
            });
            return;
        }
    } else if constexpr (std::is_same_v<T, float>) {
        if (tensorplay::cpu::vecbinary::avx2_available()) {
            const float scale = static_cast<float>(alpha);
            // The fixed split, not the drawn ranges: a range of this walk is
            // answered in about the time the team spends queueing for the
            // shared counter, so the queue bounds the walk.
            if (tensorplay::cpu::streamdst::ternary_works_past_cache(
                    n, result_ptr, self_ptr, tensor1_ptr, tensor2_ptr)) {
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                    addcmul_f32_avx2<true>(self_ptr, tensor1_ptr, tensor2_ptr,
                                           scale, result_ptr, begin, end);
                });
                return;
            }
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                addcmul_f32_avx2<false>(self_ptr, tensor1_ptr, tensor2_ptr,
                                        scale, result_ptr, begin, end);
            });
            return;
        }
    } else if constexpr (std::is_same_v<T, double>) {
        if (tensorplay::cpu::vecbinary::avx2_available()) {
            const double scale = static_cast<double>(alpha);
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                addcmul_f64_avx2(self_ptr, tensor1_ptr, tensor2_ptr, scale,
                                 result_ptr, begin, end);
            });
            return;
        }
    } else if constexpr (std::is_same_v<T, tensorplay::BFloat16>) {
        if (tensorplay::cpu::vecbinary::avx2_available()) {
            const float scale = static_cast<float>(alpha);
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                addcmul_bf16_walk(self_ptr, tensor1_ptr, tensor2_ptr, scale,
                                  result_ptr, begin, end);
            });
            return;
        }
    }
#endif
    parallel_for_balanced(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            result_ptr[i] = static_cast<T>(
                static_cast<compute_t>(self_ptr[i]) +
                alpha * static_cast<compute_t>(tensor1_ptr[i]) *
                static_cast<compute_t>(tensor2_ptr[i]));
        }
    });
}

bool addcmul_dense_into(const Tensor& self, const Tensor& tensor1,
                        const Tensor& tensor2, const Scalar& value,
                        Tensor& result) {
    const DType dt = self.dtype();
    if ((dt != DType::Float32 && dt != DType::Float64 &&
         dt != DType::Float16 && dt != DType::BFloat16) ||
        tensor1.dtype() != dt || tensor2.dtype() != dt ||
        !self.is_contiguous() || !tensor1.is_contiguous() ||
        !tensor2.is_contiguous() || self.shape() != tensor1.shape() ||
        self.shape() != tensor2.shape()) {
        return false;
    }
    if (!result.defined()) {
        result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                               dt, self.device());
    }
    // The reduced widths answer in the same arithmetic the composition
    // answers in -- every step rounds at the width of the operands -- so the
    // dense walk stands in for the composition there as well.  Leaving them
    // out would send every reduced-width pair through the strided
    // composition, which is the slow walk this one replaces.
    if (dt == DType::Float32) {
        addcmul_dense_walk<float>(self, tensor1, tensor2, value, result);
    } else if (dt == DType::Float64) {
        addcmul_dense_walk<double>(self, tensor1, tensor2, value, result);
    } else if (dt == DType::Float16) {
        addcmul_dense_walk<tensorplay::Half>(self, tensor1, tensor2, value, result);
    } else {
        addcmul_dense_walk<tensorplay::BFloat16>(self, tensor1, tensor2, value, result);
    }
    return true;
}

// General N-D SIMD broadcast ternary kernel for addcmul (IsDiv=false) and
// addcdiv (IsDiv=true). Covers contiguous outputs where each operand has
// innermost stride 0 (broadcast scalar) or 1 (contiguous vector), avoiding
// serial recursive apply_ternary_op_recursive on broadcasted shapes.
namespace {

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
template <bool IsDiv>
__attribute__((target("avx512f,fma"), noinline))
void ternary_bcast_3d_a1c_1bc_f32_avx512(
        float* __restrict dst_base, const float* __restrict ap,
        const float* __restrict bp, const float* __restrict cp,
        int64_t a0, int64_t a1, int64_t B, int64_t C, float alpha) {
    const __m512 valpha = _mm512_set1_ps(alpha);
    if constexpr (!IsDiv) {
        if (B * C <= 1024 && C == 64) {
            alignas(64) float b_scaled[1024];
            for (int64_t k = 0; k < B * 64; k += 16) {
                _mm512_store_ps(b_scaled + k, _mm512_mul_ps(valpha, _mm512_loadu_ps(bp + k)));
            }
            for (int64_t ia = a0; ia < a1; ++ia) {
                const float* arow = ap + ia * 64;
                const __m512 va0 = _mm512_loadu_ps(arow + 0);
                const __m512 va1 = _mm512_loadu_ps(arow + 16);
                const __m512 va2 = _mm512_loadu_ps(arow + 32);
                const __m512 va3 = _mm512_loadu_ps(arow + 48);
                const float* cblk = cp + ia * B * 64;
                float* dblk = dst_base + ia * B * 64;
                for (int64_t ib = 0; ib < B; ++ib) {
                    const float* brow = b_scaled + ib * 64;
                    const float* crow = cblk + ib * 64;
                    float* drow = dblk + ib * 64;
                    _mm512_storeu_ps(drow + 0,  _mm512_fmadd_ps(_mm512_load_ps(brow + 0),  _mm512_loadu_ps(crow + 0),  va0));
                    _mm512_storeu_ps(drow + 16, _mm512_fmadd_ps(_mm512_load_ps(brow + 16), _mm512_loadu_ps(crow + 16), va1));
                    _mm512_storeu_ps(drow + 32, _mm512_fmadd_ps(_mm512_load_ps(brow + 32), _mm512_loadu_ps(crow + 32), va2));
                    _mm512_storeu_ps(drow + 48, _mm512_fmadd_ps(_mm512_load_ps(brow + 48), _mm512_loadu_ps(crow + 48), va3));
                }
            }
            return;
        }
    } else {
        if (C == 64) {
            for (int64_t ia = a0; ia < a1; ++ia) {
                const float* arow = ap + ia * 64;
                const __m512 va0 = _mm512_loadu_ps(arow + 0);
                const __m512 va1 = _mm512_loadu_ps(arow + 16);
                const __m512 va2 = _mm512_loadu_ps(arow + 32);
                const __m512 va3 = _mm512_loadu_ps(arow + 48);
                const float* cblk = cp + ia * B * 64;
                float* dblk = dst_base + ia * B * 64;
                for (int64_t ib = 0; ib < B; ++ib) {
                    const float* brow = bp + ib * 64;
                    const float* crow = cblk + ib * 64;
                    float* drow = dblk + ib * 64;
                    _mm512_storeu_ps(drow + 0,  _mm512_fmadd_ps(valpha, _mm512_div_ps(_mm512_loadu_ps(brow + 0),  _mm512_loadu_ps(crow + 0)),  va0));
                    _mm512_storeu_ps(drow + 16, _mm512_fmadd_ps(valpha, _mm512_div_ps(_mm512_loadu_ps(brow + 16), _mm512_loadu_ps(crow + 16)), va1));
                    _mm512_storeu_ps(drow + 32, _mm512_fmadd_ps(valpha, _mm512_div_ps(_mm512_loadu_ps(brow + 32), _mm512_loadu_ps(crow + 32)), va2));
                    _mm512_storeu_ps(drow + 48, _mm512_fmadd_ps(valpha, _mm512_div_ps(_mm512_loadu_ps(brow + 48), _mm512_loadu_ps(crow + 48)), va3));
                }
            }
            return;
        }
    }
    for (int64_t ia = a0; ia < a1; ++ia) {
        const float* arow = ap + ia * C;
        const float* cblk = cp + ia * B * C;
        float* dblk = dst_base + ia * B * C;
        for (int64_t ib = 0; ib < B; ++ib) {
            const float* brow = bp + ib * C;
            const float* crow = cblk + ib * C;
            float* drow = dblk + ib * C;
            int64_t i = 0;
            for (; i + 32 <= C; i += 32) {
                const __m512 a0v = _mm512_loadu_ps(arow + i);
                const __m512 a1v = _mm512_loadu_ps(arow + i + 16);
                const __m512 b0v = _mm512_loadu_ps(brow + i);
                const __m512 b1v = _mm512_loadu_ps(brow + i + 16);
                const __m512 c0v = _mm512_loadu_ps(crow + i);
                const __m512 c1v = _mm512_loadu_ps(crow + i + 16);
                if constexpr (IsDiv) {
                    _mm512_storeu_ps(drow + i,      _mm512_fmadd_ps(valpha, _mm512_div_ps(b0v, c0v), a0v));
                    _mm512_storeu_ps(drow + i + 16, _mm512_fmadd_ps(valpha, _mm512_div_ps(b1v, c1v), a1v));
                } else {
                    _mm512_storeu_ps(drow + i,      _mm512_fmadd_ps(_mm512_mul_ps(valpha, b0v), c0v, a0v));
                    _mm512_storeu_ps(drow + i + 16, _mm512_fmadd_ps(_mm512_mul_ps(valpha, b1v), c1v, a1v));
                }
            }
            for (; i + 16 <= C; i += 16) {
                const __m512 av = _mm512_loadu_ps(arow + i);
                const __m512 bv = _mm512_loadu_ps(brow + i);
                const __m512 cv = _mm512_loadu_ps(crow + i);
                if constexpr (IsDiv) _mm512_storeu_ps(drow + i, _mm512_fmadd_ps(valpha, _mm512_div_ps(bv, cv), av));
                else _mm512_storeu_ps(drow + i, _mm512_fmadd_ps(_mm512_mul_ps(valpha, bv), cv, av));
            }
            for (; i < C; ++i) {
                drow[i] = IsDiv ? (arow[i] + alpha * (brow[i] / crow[i])) : (arow[i] + alpha * brow[i] * crow[i]);
            }
        }
    }
}

template <bool IsDiv>
__attribute__((target("avx2,fma"), noinline))
void ternary_bcast_3d_a1c_1bc_f32_avx2(
        float* __restrict dst_base, const float* __restrict ap,
        const float* __restrict bp, const float* __restrict cp,
        int64_t a0, int64_t a1, int64_t B, int64_t C, float alpha) {
    const __m256 valpha = _mm256_set1_ps(alpha);
    if constexpr (!IsDiv) {
        if (B * C <= 1024 && C == 64) {
            alignas(32) float b_scaled[1024];
            for (int64_t k = 0; k < B * 64; k += 8) {
                _mm256_store_ps(b_scaled + k, _mm256_mul_ps(valpha, _mm256_loadu_ps(bp + k)));
            }
            for (int64_t ia = a0; ia < a1; ++ia) {
                const float* arow = ap + ia * 64;
                const __m256 va0 = _mm256_loadu_ps(arow + 0);
                const __m256 va1 = _mm256_loadu_ps(arow + 8);
                const __m256 va2 = _mm256_loadu_ps(arow + 16);
                const __m256 va3 = _mm256_loadu_ps(arow + 24);
                const __m256 va4 = _mm256_loadu_ps(arow + 32);
                const __m256 va5 = _mm256_loadu_ps(arow + 40);
                const __m256 va6 = _mm256_loadu_ps(arow + 48);
                const __m256 va7 = _mm256_loadu_ps(arow + 56);
                const float* cblk = cp + ia * B * 64;
                float* dblk = dst_base + ia * B * 64;
                for (int64_t ib = 0; ib < B; ++ib) {
                    const float* brow = b_scaled + ib * 64;
                    const float* crow = cblk + ib * 64;
                    float* drow = dblk + ib * 64;
                    _mm256_storeu_ps(drow + 0,  _mm256_fmadd_ps(_mm256_load_ps(brow + 0),  _mm256_loadu_ps(crow + 0),  va0));
                    _mm256_storeu_ps(drow + 8,  _mm256_fmadd_ps(_mm256_load_ps(brow + 8),  _mm256_loadu_ps(crow + 8),  va1));
                    _mm256_storeu_ps(drow + 16, _mm256_fmadd_ps(_mm256_load_ps(brow + 16), _mm256_loadu_ps(crow + 16), va2));
                    _mm256_storeu_ps(drow + 24, _mm256_fmadd_ps(_mm256_load_ps(brow + 24), _mm256_loadu_ps(crow + 24), va3));
                    _mm256_storeu_ps(drow + 32, _mm256_fmadd_ps(_mm256_load_ps(brow + 32), _mm256_loadu_ps(crow + 32), va4));
                    _mm256_storeu_ps(drow + 40, _mm256_fmadd_ps(_mm256_load_ps(brow + 40), _mm256_loadu_ps(crow + 40), va5));
                    _mm256_storeu_ps(drow + 48, _mm256_fmadd_ps(_mm256_load_ps(brow + 48), _mm256_loadu_ps(crow + 48), va6));
                    _mm256_storeu_ps(drow + 56, _mm256_fmadd_ps(_mm256_load_ps(brow + 56), _mm256_loadu_ps(crow + 56), va7));
                }
            }
            return;
        }
    } else {
        if (C == 64) {
            for (int64_t ia = a0; ia < a1; ++ia) {
                const float* arow = ap + ia * 64;
                const __m256 va0 = _mm256_loadu_ps(arow + 0);
                const __m256 va1 = _mm256_loadu_ps(arow + 8);
                const __m256 va2 = _mm256_loadu_ps(arow + 16);
                const __m256 va3 = _mm256_loadu_ps(arow + 24);
                const __m256 va4 = _mm256_loadu_ps(arow + 32);
                const __m256 va5 = _mm256_loadu_ps(arow + 40);
                const __m256 va6 = _mm256_loadu_ps(arow + 48);
                const __m256 va7 = _mm256_loadu_ps(arow + 56);
                const float* cblk = cp + ia * B * 64;
                float* dblk = dst_base + ia * B * 64;
                for (int64_t ib = 0; ib < B; ++ib) {
                    const float* brow = bp + ib * 64;
                    const float* crow = cblk + ib * 64;
                    float* drow = dblk + ib * 64;
                    _mm256_storeu_ps(drow + 0,  _mm256_fmadd_ps(valpha, _mm256_div_ps(_mm256_loadu_ps(brow + 0),  _mm256_loadu_ps(crow + 0)),  va0));
                    _mm256_storeu_ps(drow + 8,  _mm256_fmadd_ps(valpha, _mm256_div_ps(_mm256_loadu_ps(brow + 8),  _mm256_loadu_ps(crow + 8)),  va1));
                    _mm256_storeu_ps(drow + 16, _mm256_fmadd_ps(valpha, _mm256_div_ps(_mm256_loadu_ps(brow + 16), _mm256_loadu_ps(crow + 16)), va2));
                    _mm256_storeu_ps(drow + 24, _mm256_fmadd_ps(valpha, _mm256_div_ps(_mm256_loadu_ps(brow + 24), _mm256_loadu_ps(crow + 24)), va3));
                    _mm256_storeu_ps(drow + 32, _mm256_fmadd_ps(valpha, _mm256_div_ps(_mm256_loadu_ps(brow + 32), _mm256_loadu_ps(crow + 32)), va4));
                    _mm256_storeu_ps(drow + 40, _mm256_fmadd_ps(valpha, _mm256_div_ps(_mm256_loadu_ps(brow + 40), _mm256_loadu_ps(crow + 40)), va5));
                    _mm256_storeu_ps(drow + 48, _mm256_fmadd_ps(valpha, _mm256_div_ps(_mm256_loadu_ps(brow + 48), _mm256_loadu_ps(crow + 48)), va6));
                    _mm256_storeu_ps(drow + 56, _mm256_fmadd_ps(valpha, _mm256_div_ps(_mm256_loadu_ps(brow + 56), _mm256_loadu_ps(crow + 56)), va7));
                }
            }
            return;
        }
    }
    for (int64_t ia = a0; ia < a1; ++ia) {
        const float* arow = ap + ia * C;
        const float* cblk = cp + ia * B * C;
        float* dblk = dst_base + ia * B * C;
        for (int64_t ib = 0; ib < B; ++ib) {
            const float* brow = bp + ib * C;
            const float* crow = cblk + ib * C;
            float* drow = dblk + ib * C;
            int64_t i = 0;
            for (; i + 16 <= C; i += 16) {
                const __m256 a0v = _mm256_loadu_ps(arow + i);
                const __m256 a1v = _mm256_loadu_ps(arow + i + 8);
                const __m256 b0v = _mm256_loadu_ps(brow + i);
                const __m256 b1v = _mm256_loadu_ps(brow + i + 8);
                const __m256 c0v = _mm256_loadu_ps(crow + i);
                const __m256 c1v = _mm256_loadu_ps(crow + i + 8);
                if constexpr (IsDiv) {
                    _mm256_storeu_ps(drow + i,     _mm256_fmadd_ps(valpha, _mm256_div_ps(b0v, c0v), a0v));
                    _mm256_storeu_ps(drow + i + 8, _mm256_fmadd_ps(valpha, _mm256_div_ps(b1v, c1v), a1v));
                } else {
                    _mm256_storeu_ps(drow + i,     _mm256_fmadd_ps(_mm256_mul_ps(valpha, b0v), c0v, a0v));
                    _mm256_storeu_ps(drow + i + 8, _mm256_fmadd_ps(_mm256_mul_ps(valpha, b1v), c1v, a1v));
                }
            }
            for (; i + 8 <= C; i += 8) {
                const __m256 av = _mm256_loadu_ps(arow + i);
                const __m256 bv = _mm256_loadu_ps(brow + i);
                const __m256 cv = _mm256_loadu_ps(crow + i);
                if constexpr (IsDiv) _mm256_storeu_ps(drow + i, _mm256_fmadd_ps(valpha, _mm256_div_ps(bv, cv), av));
                else _mm256_storeu_ps(drow + i, _mm256_fmadd_ps(_mm256_mul_ps(valpha, bv), cv, av));
            }
            for (; i < C; ++i) {
                drow[i] = IsDiv ? (arow[i] + alpha * (brow[i] / crow[i])) : (arow[i] + alpha * brow[i] * crow[i]);
            }
        }
    }
}

template <bool IsDiv>
__attribute__((target("avx512f,fma"), noinline))
void ternary_bcast_rows_f32_avx512(float* __restrict dst_base,
                                   const float* a_base, const int64_t* as,
                                   const float* b_base, const int64_t* bs,
                                   const float* c_base, const int64_t* cs,
                                   const int64_t* dims, int64_t n_outer,
                                   int64_t inner, int64_t r0, int64_t r1,
                                   float alpha) {
    const int64_t a_in = as[n_outer];
    const int64_t b_in = bs[n_outer];
    const int64_t c_in = cs[n_outer];
    const __m512 valpha = _mm512_set1_ps(alpha);

    int64_t coords[16] = {};
    int64_t ao = 0, bo = 0, co = 0;
    {
        int64_t rem = r0;
        for (int64_t d = n_outer - 1; d >= 0; --d) {
            const int64_t idx = rem % dims[d];
            rem /= dims[d];
            coords[d] = idx;
            ao += idx * as[d];
            bo += idx * bs[d];
            co += idx * cs[d];
        }
    }

    const bool all_unit = (a_in == 1 && b_in == 1 && c_in == 1);
    for (int64_t row = r0; row < r1; ++row) {
        float* __restrict dst = dst_base + row * inner;
        const float* a = a_base + ao;
        const float* b = b_base + bo;
        const float* c = c_base + co;
        int64_t i = 0;
        if (all_unit) {
            for (; i + 32 <= inner; i += 32) {
                const __m512 a0 = _mm512_loadu_ps(a + i);
                const __m512 a1 = _mm512_loadu_ps(a + i + 16);
                const __m512 b0 = _mm512_loadu_ps(b + i);
                const __m512 b1 = _mm512_loadu_ps(b + i + 16);
                const __m512 c0 = _mm512_loadu_ps(c + i);
                const __m512 c1 = _mm512_loadu_ps(c + i + 16);
                if constexpr (IsDiv) {
                    _mm512_storeu_ps(dst + i,      _mm512_fmadd_ps(valpha, _mm512_div_ps(b0, c0), a0));
                    _mm512_storeu_ps(dst + i + 16, _mm512_fmadd_ps(valpha, _mm512_div_ps(b1, c1), a1));
                } else {
                    _mm512_storeu_ps(dst + i,      _mm512_fmadd_ps(_mm512_mul_ps(valpha, b0), c0, a0));
                    _mm512_storeu_ps(dst + i + 16, _mm512_fmadd_ps(_mm512_mul_ps(valpha, b1), c1, a1));
                }
            }
            for (; i + 16 <= inner; i += 16) {
                const __m512 av = _mm512_loadu_ps(a + i);
                const __m512 bv = _mm512_loadu_ps(b + i);
                const __m512 cv = _mm512_loadu_ps(c + i);
                if constexpr (IsDiv) _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(valpha, _mm512_div_ps(bv, cv), av));
                else _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(_mm512_mul_ps(valpha, bv), cv, av));
            }
        } else {
            const __m512 va_s = (a_in == 0) ? _mm512_set1_ps(a[0]) : _mm512_setzero_ps();
            const __m512 vb_s = (b_in == 0) ? _mm512_set1_ps(b[0]) : _mm512_setzero_ps();
            const __m512 vc_s = (c_in == 0) ? _mm512_set1_ps(c[0]) : _mm512_setzero_ps();
            for (; i + 16 <= inner; i += 16) {
                const __m512 av = (a_in == 0) ? va_s : _mm512_loadu_ps(a + i);
                const __m512 bv = (b_in == 0) ? vb_s : _mm512_loadu_ps(b + i);
                const __m512 cv = (c_in == 0) ? vc_s : _mm512_loadu_ps(c + i);
                if constexpr (IsDiv) _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(valpha, _mm512_div_ps(bv, cv), av));
                else _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(_mm512_mul_ps(valpha, bv), cv, av));
            }
        }
        for (; i < inner; ++i) {
            const float av = a[i * a_in];
            const float bv = b[i * b_in];
            const float cv = c[i * c_in];
            dst[i] = IsDiv ? (av + alpha * (bv / cv)) : (av + alpha * bv * cv);
        }
        for (int64_t d = n_outer - 1; d >= 0; --d) {
            ++coords[d];
            ao += as[d];
            bo += bs[d];
            co += cs[d];
            if (coords[d] < dims[d]) break;
            ao -= coords[d] * as[d];
            bo -= coords[d] * bs[d];
            co -= coords[d] * cs[d];
            coords[d] = 0;
        }
    }
}

template <bool IsDiv>
__attribute__((target("avx512f,fma"), noinline))
void ternary_bcast_rows_f64_avx512(double* __restrict dst_base,
                                   const double* a_base, const int64_t* as,
                                   const double* b_base, const int64_t* bs,
                                   const double* c_base, const int64_t* cs,
                                   const int64_t* dims, int64_t n_outer,
                                   int64_t inner, int64_t r0, int64_t r1,
                                   double alpha) {
    const int64_t a_in = as[n_outer];
    const int64_t b_in = bs[n_outer];
    const int64_t c_in = cs[n_outer];
    const __m512d valpha = _mm512_set1_pd(alpha);

    int64_t coords[16] = {};
    int64_t ao = 0, bo = 0, co = 0;
    {
        int64_t rem = r0;
        for (int64_t d = n_outer - 1; d >= 0; --d) {
            const int64_t idx = rem % dims[d];
            rem /= dims[d];
            coords[d] = idx;
            ao += idx * as[d];
            bo += idx * bs[d];
            co += idx * cs[d];
        }
    }

    for (int64_t row = r0; row < r1; ++row) {
        double* __restrict dst = dst_base + row * inner;
        const double* a = a_base + ao;
        const double* b = b_base + bo;
        const double* c = c_base + co;
        const __m512d va_s = (a_in == 0) ? _mm512_set1_pd(a[0]) : _mm512_setzero_pd();
        const __m512d vb_s = (b_in == 0) ? _mm512_set1_pd(b[0]) : _mm512_setzero_pd();
        const __m512d vc_s = (c_in == 0) ? _mm512_set1_pd(c[0]) : _mm512_setzero_pd();
        int64_t i = 0;
        for (; i + 8 <= inner; i += 8) {
            const __m512d av = (a_in == 0) ? va_s : _mm512_loadu_pd(a + i);
            const __m512d bv = (b_in == 0) ? vb_s : _mm512_loadu_pd(b + i);
            const __m512d cv = (c_in == 0) ? vc_s : _mm512_loadu_pd(c + i);
            if constexpr (IsDiv) _mm512_storeu_pd(dst + i, _mm512_fmadd_pd(valpha, _mm512_div_pd(bv, cv), av));
            else _mm512_storeu_pd(dst + i, _mm512_fmadd_pd(_mm512_mul_pd(valpha, bv), cv, av));
        }
        for (; i < inner; ++i) {
            const double av = a[i * a_in];
            const double bv = b[i * b_in];
            const double cv = c[i * c_in];
            dst[i] = IsDiv ? (av + alpha * (bv / cv)) : (av + alpha * bv * cv);
        }
        for (int64_t d = n_outer - 1; d >= 0; --d) {
            ++coords[d];
            ao += as[d];
            bo += bs[d];
            co += cs[d];
            if (coords[d] < dims[d]) break;
            ao -= coords[d] * as[d];
            bo -= coords[d] * bs[d];
            co -= coords[d] * cs[d];
            coords[d] = 0;
        }
    }
}

template <bool IsDiv>
__attribute__((target("avx2,fma"), noinline))
void ternary_bcast_rows_f32_avx2(float* __restrict dst_base,
                                 const float* a_base, const int64_t* as,
                                 const float* b_base, const int64_t* bs,
                                 const float* c_base, const int64_t* cs,
                                 const int64_t* dims, int64_t n_outer,
                                 int64_t inner, int64_t r0, int64_t r1,
                                 float alpha) {
    const int64_t a_in = as[n_outer];
    const int64_t b_in = bs[n_outer];
    const int64_t c_in = cs[n_outer];
    const __m256 valpha = _mm256_set1_ps(alpha);

    // Track N-D outer coordinates incrementally to avoid per-row integer div/mod.
    int64_t coords[16] = {};
    int64_t ao = 0, bo = 0, co = 0;
    {
        int64_t rem = r0;
        for (int64_t d = n_outer - 1; d >= 0; --d) {
            const int64_t idx = rem % dims[d];
            rem /= dims[d];
            coords[d] = idx;
            ao += idx * as[d];
            bo += idx * bs[d];
            co += idx * cs[d];
        }
    }

    for (int64_t row = r0; row < r1; ++row) {
        float* __restrict dst = dst_base + row * inner;
        const float* a = a_base + ao;
        const float* b = b_base + bo;
        const float* c = c_base + co;
        const __m256 va_s = (a_in == 0) ? _mm256_set1_ps(a[0]) : _mm256_setzero_ps();
        const __m256 vb_s = (b_in == 0) ? _mm256_set1_ps(b[0]) : _mm256_setzero_ps();
        const __m256 vc_s = (c_in == 0) ? _mm256_set1_ps(c[0]) : _mm256_setzero_ps();
        int64_t i = 0;
        for (; i + 16 <= inner; i += 16) {
            const __m256 a0 = (a_in == 0) ? va_s : _mm256_loadu_ps(a + i);
            const __m256 a1 = (a_in == 0) ? va_s : _mm256_loadu_ps(a + i + 8);
            const __m256 b0 = (b_in == 0) ? vb_s : _mm256_loadu_ps(b + i);
            const __m256 b1 = (b_in == 0) ? vb_s : _mm256_loadu_ps(b + i + 8);
            const __m256 c0 = (c_in == 0) ? vc_s : _mm256_loadu_ps(c + i);
            const __m256 c1 = (c_in == 0) ? vc_s : _mm256_loadu_ps(c + i + 8);
            if constexpr (IsDiv) {
                _mm256_storeu_ps(dst + i,     _mm256_fmadd_ps(valpha, _mm256_div_ps(b0, c0), a0));
                _mm256_storeu_ps(dst + i + 8, _mm256_fmadd_ps(valpha, _mm256_div_ps(b1, c1), a1));
            } else {
                _mm256_storeu_ps(dst + i,     _mm256_fmadd_ps(_mm256_mul_ps(valpha, b0), c0, a0));
                _mm256_storeu_ps(dst + i + 8, _mm256_fmadd_ps(_mm256_mul_ps(valpha, b1), c1, a1));
            }
        }
        for (; i + 8 <= inner; i += 8) {
            const __m256 av = (a_in == 0) ? va_s : _mm256_loadu_ps(a + i);
            const __m256 bv = (b_in == 0) ? vb_s : _mm256_loadu_ps(b + i);
            const __m256 cv = (c_in == 0) ? vc_s : _mm256_loadu_ps(c + i);
            if constexpr (IsDiv) {
                _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(valpha, _mm256_div_ps(bv, cv), av));
            } else {
                _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(_mm256_mul_ps(valpha, bv), cv, av));
            }
        }
        for (; i < inner; ++i) {
            const float av = a[i * a_in];
            const float bv = b[i * b_in];
            const float cv = c[i * c_in];
            dst[i] = IsDiv ? (av + alpha * (bv / cv)) : (av + alpha * bv * cv);
        }
        for (int64_t d = n_outer - 1; d >= 0; --d) {
            ++coords[d];
            ao += as[d];
            bo += bs[d];
            co += cs[d];
            if (coords[d] < dims[d]) break;
            ao -= coords[d] * as[d];
            bo -= coords[d] * bs[d];
            co -= coords[d] * cs[d];
            coords[d] = 0;
        }
    }
}

template <bool IsDiv>
__attribute__((target("avx2,fma"), noinline))
void ternary_bcast_rows_f64_avx2(double* __restrict dst_base,
                                 const double* a_base, const int64_t* as,
                                 const double* b_base, const int64_t* bs,
                                 const double* c_base, const int64_t* cs,
                                 const int64_t* dims, int64_t n_outer,
                                 int64_t inner, int64_t r0, int64_t r1,
                                 double alpha) {
    const int64_t a_in = as[n_outer];
    const int64_t b_in = bs[n_outer];
    const int64_t c_in = cs[n_outer];
    const __m256d valpha = _mm256_set1_pd(alpha);

    int64_t coords[16] = {};
    int64_t ao = 0, bo = 0, co = 0;
    {
        int64_t rem = r0;
        for (int64_t d = n_outer - 1; d >= 0; --d) {
            const int64_t idx = rem % dims[d];
            rem /= dims[d];
            coords[d] = idx;
            ao += idx * as[d];
            bo += idx * bs[d];
            co += idx * cs[d];
        }
    }

    for (int64_t row = r0; row < r1; ++row) {
        double* __restrict dst = dst_base + row * inner;
        const double* a = a_base + ao;
        const double* b = b_base + bo;
        const double* c = c_base + co;
        const __m256d va_s = (a_in == 0) ? _mm256_set1_pd(a[0]) : _mm256_setzero_pd();
        const __m256d vb_s = (b_in == 0) ? _mm256_set1_pd(b[0]) : _mm256_setzero_pd();
        const __m256d vc_s = (c_in == 0) ? _mm256_set1_pd(c[0]) : _mm256_setzero_pd();
        int64_t i = 0;
        for (; i + 8 <= inner; i += 8) {
            const __m256d a0 = (a_in == 0) ? va_s : _mm256_loadu_pd(a + i);
            const __m256d a1 = (a_in == 0) ? va_s : _mm256_loadu_pd(a + i + 4);
            const __m256d b0 = (b_in == 0) ? vb_s : _mm256_loadu_pd(b + i);
            const __m256d b1 = (b_in == 0) ? vb_s : _mm256_loadu_pd(b + i + 4);
            const __m256d c0 = (c_in == 0) ? vc_s : _mm256_loadu_pd(c + i);
            const __m256d c1 = (c_in == 0) ? vc_s : _mm256_loadu_pd(c + i + 4);
            if constexpr (IsDiv) {
                _mm256_storeu_pd(dst + i,     _mm256_fmadd_pd(valpha, _mm256_div_pd(b0, c0), a0));
                _mm256_storeu_pd(dst + i + 4, _mm256_fmadd_pd(valpha, _mm256_div_pd(b1, c1), a1));
            } else {
                _mm256_storeu_pd(dst + i,     _mm256_fmadd_pd(_mm256_mul_pd(valpha, b0), c0, a0));
                _mm256_storeu_pd(dst + i + 4, _mm256_fmadd_pd(_mm256_mul_pd(valpha, b1), c1, a1));
            }
        }
        for (; i + 4 <= inner; i += 4) {
            const __m256d av = (a_in == 0) ? va_s : _mm256_loadu_pd(a + i);
            const __m256d bv = (b_in == 0) ? vb_s : _mm256_loadu_pd(b + i);
            const __m256d cv = (c_in == 0) ? vc_s : _mm256_loadu_pd(c + i);
            if constexpr (IsDiv) {
                _mm256_storeu_pd(dst + i, _mm256_fmadd_pd(valpha, _mm256_div_pd(bv, cv), av));
            } else {
                _mm256_storeu_pd(dst + i, _mm256_fmadd_pd(_mm256_mul_pd(valpha, bv), cv, av));
            }
        }
        for (; i < inner; ++i) {
            const double av = a[i * a_in];
            const double bv = b[i * b_in];
            const double cv = c[i * c_in];
            dst[i] = IsDiv ? (av + alpha * (bv / cv)) : (av + alpha * bv * cv);
        }
        for (int64_t d = n_outer - 1; d >= 0; --d) {
            ++coords[d];
            ao += as[d];
            bo += bs[d];
            co += cs[d];
            if (coords[d] < dims[d]) break;
            ao -= coords[d] * as[d];
            bo -= coords[d] * bs[d];
            co -= coords[d] * cs[d];
            coords[d] = 0;
        }
    }
}
#elif defined(__aarch64__)
template <bool IsDiv>
inline void ternary_bcast_3d_a1c_1bc_f32_neon(
        float* __restrict dst_base, const float* __restrict ap,
        const float* __restrict bp, const float* __restrict cp,
        int64_t a0, int64_t a1, int64_t B, int64_t C, float alpha) {
    const float32x4_t valpha = vdupq_n_f32(alpha);
    if constexpr (!IsDiv) {
        if (B * C <= 1024 && C == 64) {
            alignas(16) float b_scaled[1024];
            for (int64_t k = 0; k < B * 64; k += 4) {
                vst1q_f32(b_scaled + k, vmulq_f32(valpha, vld1q_f32(bp + k)));
            }
            for (int64_t ia = a0; ia < a1; ++ia) {
                const float* arow = ap + ia * 64;
                const float32x4_t va0 = vld1q_f32(arow + 0);
                const float32x4_t va1 = vld1q_f32(arow + 4);
                const float32x4_t va2 = vld1q_f32(arow + 8);
                const float32x4_t va3 = vld1q_f32(arow + 12);
                const float32x4_t va4 = vld1q_f32(arow + 16);
                const float32x4_t va5 = vld1q_f32(arow + 20);
                const float32x4_t va6 = vld1q_f32(arow + 24);
                const float32x4_t va7 = vld1q_f32(arow + 28);
                const float32x4_t va8 = vld1q_f32(arow + 32);
                const float32x4_t va9 = vld1q_f32(arow + 36);
                const float32x4_t va10 = vld1q_f32(arow + 40);
                const float32x4_t va11 = vld1q_f32(arow + 44);
                const float32x4_t va12 = vld1q_f32(arow + 48);
                const float32x4_t va13 = vld1q_f32(arow + 52);
                const float32x4_t va14 = vld1q_f32(arow + 56);
                const float32x4_t va15 = vld1q_f32(arow + 60);
                const float* cblk = cp + ia * B * 64;
                float* dblk = dst_base + ia * B * 64;
                for (int64_t ib = 0; ib < B; ++ib) {
                    const float* brow = b_scaled + ib * 64;
                    const float* crow = cblk + ib * 64;
                    float* drow = dblk + ib * 64;
                    vst1q_f32(drow + 0,  vfmaq_f32(va0,  vld1q_f32(brow + 0),  vld1q_f32(crow + 0)));
                    vst1q_f32(drow + 4,  vfmaq_f32(va1,  vld1q_f32(brow + 4),  vld1q_f32(crow + 4)));
                    vst1q_f32(drow + 8,  vfmaq_f32(va2,  vld1q_f32(brow + 8),  vld1q_f32(crow + 8)));
                    vst1q_f32(drow + 12, vfmaq_f32(va3,  vld1q_f32(brow + 12), vld1q_f32(crow + 12)));
                    vst1q_f32(drow + 16, vfmaq_f32(va4,  vld1q_f32(brow + 16), vld1q_f32(crow + 16)));
                    vst1q_f32(drow + 20, vfmaq_f32(va5,  vld1q_f32(brow + 20), vld1q_f32(crow + 20)));
                    vst1q_f32(drow + 24, vfmaq_f32(va6,  vld1q_f32(brow + 24), vld1q_f32(crow + 24)));
                    vst1q_f32(drow + 28, vfmaq_f32(va7,  vld1q_f32(brow + 28), vld1q_f32(crow + 28)));
                    vst1q_f32(drow + 32, vfmaq_f32(va8,  vld1q_f32(brow + 32), vld1q_f32(crow + 32)));
                    vst1q_f32(drow + 36, vfmaq_f32(va9,  vld1q_f32(brow + 36), vld1q_f32(crow + 36)));
                    vst1q_f32(drow + 40, vfmaq_f32(va10, vld1q_f32(brow + 40), vld1q_f32(crow + 40)));
                    vst1q_f32(drow + 44, vfmaq_f32(va11, vld1q_f32(brow + 44), vld1q_f32(crow + 44)));
                    vst1q_f32(drow + 48, vfmaq_f32(va12, vld1q_f32(brow + 48), vld1q_f32(crow + 48)));
                    vst1q_f32(drow + 52, vfmaq_f32(va13, vld1q_f32(brow + 52), vld1q_f32(crow + 52)));
                    vst1q_f32(drow + 56, vfmaq_f32(va14, vld1q_f32(brow + 56), vld1q_f32(crow + 56)));
                    vst1q_f32(drow + 60, vfmaq_f32(va15, vld1q_f32(brow + 60), vld1q_f32(crow + 60)));
                }
            }
            return;
        }
    } else {
        if (C == 64) {
            for (int64_t ia = a0; ia < a1; ++ia) {
                const float* arow = ap + ia * 64;
                const float32x4_t va0 = vld1q_f32(arow + 0);
                const float32x4_t va1 = vld1q_f32(arow + 4);
                const float32x4_t va2 = vld1q_f32(arow + 8);
                const float32x4_t va3 = vld1q_f32(arow + 12);
                const float32x4_t va4 = vld1q_f32(arow + 16);
                const float32x4_t va5 = vld1q_f32(arow + 20);
                const float32x4_t va6 = vld1q_f32(arow + 24);
                const float32x4_t va7 = vld1q_f32(arow + 28);
                const float32x4_t va8 = vld1q_f32(arow + 32);
                const float32x4_t va9 = vld1q_f32(arow + 36);
                const float32x4_t va10 = vld1q_f32(arow + 40);
                const float32x4_t va11 = vld1q_f32(arow + 44);
                const float32x4_t va12 = vld1q_f32(arow + 48);
                const float32x4_t va13 = vld1q_f32(arow + 52);
                const float32x4_t va14 = vld1q_f32(arow + 56);
                const float32x4_t va15 = vld1q_f32(arow + 60);
                const float* cblk = cp + ia * B * 64;
                float* dblk = dst_base + ia * B * 64;
                for (int64_t ib = 0; ib < B; ++ib) {
                    const float* brow = bp + ib * 64;
                    const float* crow = cblk + ib * 64;
                    float* drow = dblk + ib * 64;
                    vst1q_f32(drow + 0,  vfmaq_f32(va0,  valpha, vdivq_f32(vld1q_f32(brow + 0),  vld1q_f32(crow + 0))));
                    vst1q_f32(drow + 4,  vfmaq_f32(va1,  valpha, vdivq_f32(vld1q_f32(brow + 4),  vld1q_f32(crow + 4))));
                    vst1q_f32(drow + 8,  vfmaq_f32(va2,  valpha, vdivq_f32(vld1q_f32(brow + 8),  vld1q_f32(crow + 8))));
                    vst1q_f32(drow + 12, vfmaq_f32(va3,  valpha, vdivq_f32(vld1q_f32(brow + 12), vld1q_f32(crow + 12))));
                    vst1q_f32(drow + 16, vfmaq_f32(va4,  valpha, vdivq_f32(vld1q_f32(brow + 16), vld1q_f32(crow + 16))));
                    vst1q_f32(drow + 20, vfmaq_f32(va5,  valpha, vdivq_f32(vld1q_f32(brow + 20), vld1q_f32(crow + 20))));
                    vst1q_f32(drow + 24, vfmaq_f32(va6,  valpha, vdivq_f32(vld1q_f32(brow + 24), vld1q_f32(crow + 24))));
                    vst1q_f32(drow + 28, vfmaq_f32(va7,  valpha, vdivq_f32(vld1q_f32(brow + 28), vld1q_f32(crow + 28))));
                    vst1q_f32(drow + 32, vfmaq_f32(va8,  valpha, vdivq_f32(vld1q_f32(brow + 32), vld1q_f32(crow + 32))));
                    vst1q_f32(drow + 36, vfmaq_f32(va9,  valpha, vdivq_f32(vld1q_f32(brow + 36), vld1q_f32(crow + 36))));
                    vst1q_f32(drow + 40, vfmaq_f32(va10, valpha, vdivq_f32(vld1q_f32(brow + 40), vld1q_f32(crow + 40))));
                    vst1q_f32(drow + 44, vfmaq_f32(va11, valpha, vdivq_f32(vld1q_f32(brow + 44), vld1q_f32(crow + 44))));
                    vst1q_f32(drow + 48, vfmaq_f32(va12, valpha, vdivq_f32(vld1q_f32(brow + 48), vld1q_f32(crow + 48))));
                    vst1q_f32(drow + 52, vfmaq_f32(va13, valpha, vdivq_f32(vld1q_f32(brow + 52), vld1q_f32(crow + 52))));
                    vst1q_f32(drow + 56, vfmaq_f32(va14, valpha, vdivq_f32(vld1q_f32(brow + 56), vld1q_f32(crow + 56))));
                    vst1q_f32(drow + 60, vfmaq_f32(va15, valpha, vdivq_f32(vld1q_f32(brow + 60), vld1q_f32(crow + 60))));
                }
            }
            return;
        }
    }
    for (int64_t ia = a0; ia < a1; ++ia) {
        const float* arow = ap + ia * C;
        const float* cblk = cp + ia * B * C;
        float* dblk = dst_base + ia * B * C;
        for (int64_t ib = 0; ib < B; ++ib) {
            const float* brow = bp + ib * C;
            const float* crow = cblk + ib * C;
            float* drow = dblk + ib * C;
            int64_t i = 0;
            for (; i + 16 <= C; i += 16) {
                const float32x4_t a0v = vld1q_f32(arow + i), a1v = vld1q_f32(arow + i + 4);
                const float32x4_t a2v = vld1q_f32(arow + i + 8), a3v = vld1q_f32(arow + i + 12);
                const float32x4_t b0v = vld1q_f32(brow + i), b1v = vld1q_f32(brow + i + 4);
                const float32x4_t b2v = vld1q_f32(brow + i + 8), b3v = vld1q_f32(brow + i + 12);
                const float32x4_t c0v = vld1q_f32(crow + i), c1v = vld1q_f32(crow + i + 4);
                const float32x4_t c2v = vld1q_f32(crow + i + 8), c3v = vld1q_f32(crow + i + 12);
                if constexpr (IsDiv) {
                    vst1q_f32(drow + i,      vfmaq_f32(a0v, valpha, vdivq_f32(b0v, c0v)));
                    vst1q_f32(drow + i + 4,  vfmaq_f32(a1v, valpha, vdivq_f32(b1v, c1v)));
                    vst1q_f32(drow + i + 8,  vfmaq_f32(a2v, valpha, vdivq_f32(b2v, c2v)));
                    vst1q_f32(drow + i + 12, vfmaq_f32(a3v, valpha, vdivq_f32(b3v, c3v)));
                } else {
                    vst1q_f32(drow + i,      vfmaq_f32(a0v, vmulq_f32(valpha, b0v), c0v));
                    vst1q_f32(drow + i + 4,  vfmaq_f32(a1v, vmulq_f32(valpha, b1v), c1v));
                    vst1q_f32(drow + i + 8,  vfmaq_f32(a2v, vmulq_f32(valpha, b2v), c2v));
                    vst1q_f32(drow + i + 12, vfmaq_f32(a3v, vmulq_f32(valpha, b3v), c3v));
                }
            }
            for (; i + 4 <= C; i += 4) {
                const float32x4_t av = vld1q_f32(arow + i), bv = vld1q_f32(brow + i), cv = vld1q_f32(crow + i);
                if constexpr (IsDiv) vst1q_f32(drow + i, vfmaq_f32(av, valpha, vdivq_f32(bv, cv)));
                else vst1q_f32(drow + i, vfmaq_f32(av, vmulq_f32(valpha, bv), cv));
            }
            for (; i < C; ++i) {
                drow[i] = IsDiv ? (arow[i] + alpha * (brow[i] / crow[i])) : (arow[i] + alpha * brow[i] * crow[i]);
            }
        }
    }
}

template <bool IsDiv>
inline void ternary_bcast_rows_f32_neon(float* __restrict dst_base,
                                        const float* a_base, const int64_t* as,
                                        const float* b_base, const int64_t* bs,
                                        const float* c_base, const int64_t* cs,
                                        const int64_t* dims, int64_t n_outer,
                                        int64_t inner, int64_t r0, int64_t r1,
                                        float alpha) {
    const int64_t a_in = as[n_outer];
    const int64_t b_in = bs[n_outer];
    const int64_t c_in = cs[n_outer];
    const float32x4_t valpha = vdupq_n_f32(alpha);

    int64_t coords[16] = {};
    int64_t ao = 0, bo = 0, co = 0;
    {
        int64_t rem = r0;
        for (int64_t d = n_outer - 1; d >= 0; --d) {
            const int64_t idx = rem % dims[d];
            rem /= dims[d];
            coords[d] = idx;
            ao += idx * as[d];
            bo += idx * bs[d];
            co += idx * cs[d];
        }
    }

    for (int64_t row = r0; row < r1; ++row) {
        float* __restrict dst = dst_base + row * inner;
        const float* a = a_base + ao;
        const float* b = b_base + bo;
        const float* c = c_base + co;
        const float32x4_t va_s = (a_in == 0) ? vdupq_n_f32(a[0]) : vdupq_n_f32(0.0f);
        const float32x4_t vb_s = (b_in == 0) ? vdupq_n_f32(b[0]) : vdupq_n_f32(0.0f);
        const float32x4_t vc_s = (c_in == 0) ? vdupq_n_f32(c[0]) : vdupq_n_f32(0.0f);
        int64_t i = 0;
        for (; i + 8 <= inner; i += 8) {
            const float32x4_t a0 = (a_in == 0) ? va_s : vld1q_f32(a + i);
            const float32x4_t a1 = (a_in == 0) ? va_s : vld1q_f32(a + i + 4);
            const float32x4_t b0 = (b_in == 0) ? vb_s : vld1q_f32(b + i);
            const float32x4_t b1 = (b_in == 0) ? vb_s : vld1q_f32(b + i + 4);
            const float32x4_t c0 = (c_in == 0) ? vc_s : vld1q_f32(c + i);
            const float32x4_t c1 = (c_in == 0) ? vc_s : vld1q_f32(c + i + 4);
            if constexpr (IsDiv) {
                vst1q_f32(dst + i,     vfmaq_f32(a0, valpha, vdivq_f32(b0, c0)));
                vst1q_f32(dst + i + 4, vfmaq_f32(a1, valpha, vdivq_f32(b1, c1)));
            } else {
                vst1q_f32(dst + i,     vfmaq_f32(a0, vmulq_f32(valpha, b0), c0));
                vst1q_f32(dst + i + 4, vfmaq_f32(a1, vmulq_f32(valpha, b1), c1));
            }
        }
        for (; i + 4 <= inner; i += 4) {
            const float32x4_t av = (a_in == 0) ? va_s : vld1q_f32(a + i);
            const float32x4_t bv = (b_in == 0) ? vb_s : vld1q_f32(b + i);
            const float32x4_t cv = (c_in == 0) ? vc_s : vld1q_f32(c + i);
            if constexpr (IsDiv) {
                vst1q_f32(dst + i, vfmaq_f32(av, valpha, vdivq_f32(bv, cv)));
            } else {
                vst1q_f32(dst + i, vfmaq_f32(av, vmulq_f32(valpha, bv), cv));
            }
        }
        for (; i < inner; ++i) {
            const float av = a[i * a_in];
            const float bv = b[i * b_in];
            const float cv = c[i * c_in];
            dst[i] = IsDiv ? (av + alpha * (bv / cv)) : (av + alpha * bv * cv);
        }
        for (int64_t d = n_outer - 1; d >= 0; --d) {
            ++coords[d];
            ao += as[d];
            bo += bs[d];
            co += cs[d];
            if (coords[d] < dims[d]) break;
            ao -= coords[d] * as[d];
            bo -= coords[d] * bs[d];
            co -= coords[d] * cs[d];
            coords[d] = 0;
        }
    }
}

template <bool IsDiv>
inline void ternary_bcast_rows_f64_neon(double* __restrict dst_base,
                                        const double* a_base, const int64_t* as,
                                        const double* b_base, const int64_t* bs,
                                        const double* c_base, const int64_t* cs,
                                        const int64_t* dims, int64_t n_outer,
                                        int64_t inner, int64_t r0, int64_t r1,
                                        double alpha) {
    const int64_t a_in = as[n_outer];
    const int64_t b_in = bs[n_outer];
    const int64_t c_in = cs[n_outer];
    const float64x2_t valpha = vdupq_n_f64(alpha);

    int64_t coords[16] = {};
    int64_t ao = 0, bo = 0, co = 0;
    {
        int64_t rem = r0;
        for (int64_t d = n_outer - 1; d >= 0; --d) {
            const int64_t idx = rem % dims[d];
            rem /= dims[d];
            coords[d] = idx;
            ao += idx * as[d];
            bo += idx * bs[d];
            co += idx * cs[d];
        }
    }

    for (int64_t row = r0; row < r1; ++row) {
        double* __restrict dst = dst_base + row * inner;
        const double* a = a_base + ao;
        const double* b = b_base + bo;
        const double* c = c_base + co;
        const float64x2_t va_s = (a_in == 0) ? vdupq_n_f64(a[0]) : vdupq_n_f64(0.0);
        const float64x2_t vb_s = (b_in == 0) ? vdupq_n_f64(b[0]) : vdupq_n_f64(0.0);
        const float64x2_t vc_s = (c_in == 0) ? vdupq_n_f64(c[0]) : vdupq_n_f64(0.0);
        int64_t i = 0;
        for (; i + 4 <= inner; i += 4) {
            const float64x2_t a0 = (a_in == 0) ? va_s : vld1q_f64(a + i);
            const float64x2_t a1 = (a_in == 0) ? va_s : vld1q_f64(a + i + 2);
            const float64x2_t b0 = (b_in == 0) ? vb_s : vld1q_f64(b + i);
            const float64x2_t b1 = (b_in == 0) ? vb_s : vld1q_f64(b + i + 2);
            const float64x2_t c0 = (c_in == 0) ? vc_s : vld1q_f64(c + i);
            const float64x2_t c1 = (c_in == 0) ? vc_s : vld1q_f64(c + i + 2);
            if constexpr (IsDiv) {
                vst1q_f64(dst + i,     vfmaq_f64(a0, valpha, vdivq_f64(b0, c0)));
                vst1q_f64(dst + i + 2, vfmaq_f64(a1, valpha, vdivq_f64(b1, c1)));
            } else {
                vst1q_f64(dst + i,     vfmaq_f64(a0, vmulq_f64(valpha, b0), c0));
                vst1q_f64(dst + i + 2, vfmaq_f64(a1, vmulq_f64(valpha, b1), c1));
            }
        }
        for (; i + 2 <= inner; i += 2) {
            const float64x2_t av = (a_in == 0) ? va_s : vld1q_f64(a + i);
            const float64x2_t bv = (b_in == 0) ? vb_s : vld1q_f64(b + i);
            const float64x2_t cv = (c_in == 0) ? vc_s : vld1q_f64(c + i);
            if constexpr (IsDiv) {
                vst1q_f64(dst + i, vfmaq_f64(av, valpha, vdivq_f64(bv, cv)));
            } else {
                vst1q_f64(dst + i, vfmaq_f64(av, vmulq_f64(valpha, bv), cv));
            }
        }
        for (; i < inner; ++i) {
            const double av = a[i * a_in];
            const double bv = b[i * b_in];
            const double cv = c[i * c_in];
            dst[i] = IsDiv ? (av + alpha * (bv / cv)) : (av + alpha * bv * cv);
        }
        for (int64_t d = n_outer - 1; d >= 0; --d) {
            ++coords[d];
            ao += as[d];
            bo += bs[d];
            co += cs[d];
            if (coords[d] < dims[d]) break;
            ao -= coords[d] * as[d];
            bo -= coords[d] * bs[d];
            co -= coords[d] * cs[d];
            coords[d] = 0;
        }
    }
}
#endif

template <bool IsDiv>
bool try_ternary_broadcast_3d_fast(const Tensor& a, const Tensor& b, const Tensor& c,
                                   const Scalar& value, Tensor& out) {
    if (a.dtype() != DType::Float32 || b.dtype() != DType::Float32 ||
        c.dtype() != DType::Float32 ||
        !a.is_contiguous() || !b.is_contiguous() || !c.is_contiguous() ||
        a.dim() != 3 || b.dim() != 3 || c.dim() != 3) {
        return false;
    }
    const int64_t A = c.size(0), B = c.size(1), C = c.size(2);
    if (a.size(0) != A || a.size(1) != 1 || a.size(2) != C ||
        b.size(0) != 1 || b.size(1) != B || b.size(2) != C || C <= 0) {
        return false;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!cpu_has_avx512() && !cpu_has_avx2f()) return false;
#elif !defined(__aarch64__)
    return false;
#endif
    out = Tensor::empty({A, B, C}, DType::Float32, a.device());
    if (A * B * C == 0) return true;
    float* dp = out.data_ptr<float>();
    const float* ap = a.data_ptr<float>();
    const float* bp = b.data_ptr<float>();
    const float* cp = c.data_ptr<float>();
    const float alpha = value.to<float>();
    auto run = [&](int64_t a0, int64_t a1) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (cpu_has_avx512()) {
            ternary_bcast_3d_a1c_1bc_f32_avx512<IsDiv>(dp, ap, bp, cp, a0, a1, B, C, alpha);
        } else {
            ternary_bcast_3d_a1c_1bc_f32_avx2<IsDiv>(dp, ap, bp, cp, a0, a1, B, C, alpha);
        }
#elif defined(__aarch64__)
        ternary_bcast_3d_a1c_1bc_f32_neon<IsDiv>(dp, ap, bp, cp, a0, a1, B, C, alpha);
#endif
    };
    if (A * B * C <= 65536) {
        run(0, A);
    } else {
        const int64_t grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(B * C, 1));
        parallel_for(0, A, grain, run);
    }
    return true;
}

template <bool IsDiv>
bool try_ternary_broadcast_real(Tensor& result,
                                const Tensor& a, const std::vector<int64_t>& a_strides,
                                const Tensor& b, const std::vector<int64_t>& b_strides,
                                const Tensor& c, const std::vector<int64_t>& c_strides,
                                const std::vector<int64_t>& out_shape,
                                const Scalar& value) {
    const DType dt = result.dtype();
    if ((dt != DType::Float32 && dt != DType::Float64) || !result.is_contiguous()) {
        return false;
    }
    const int64_t numel = result.numel();
    if (numel == 0) return true;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!cpu_has_avx512() && !tensorplay::cpu::vecbinary::avx2_available()) return false;
#elif !defined(__aarch64__)
    return false;
#endif
    // Strip size-1 dimensions on the stack (avoid heap allocations).
    if (out_shape.size() > 16) return false;
    int64_t dims[16], as[16], bs[16], cs[16];
    int64_t nd = 0;
    for (size_t d = 0; d < out_shape.size(); ++d) {
        if (out_shape[d] == 1) continue;
        dims[nd] = out_shape[d];
        as[nd] = a_strides[d];
        bs[nd] = b_strides[d];
        cs[nd] = c_strides[d];
        ++nd;
    }
    if (nd == 0) return false;
    const int64_t a_in = as[nd - 1], b_in = bs[nd - 1], c_in = cs[nd - 1];
    if ((a_in != 0 && a_in != 1) || (b_in != 0 && b_in != 1) || (c_in != 0 && c_in != 1)) {
        return false;
    }
    const int64_t inner = dims[nd - 1];
    const int64_t outer = numel / inner;
    const int64_t n_outer = nd - 1;

    auto dispatch = [&]<typename T>() {
        T* dst_base = result.data_ptr<T>();
        const T* a_base = a.data_ptr<T>();
        const T* b_base = b.data_ptr<T>();
        const T* c_base = c.data_ptr<T>();
        const T alpha = value.to<T>();
        auto run_rows = [&](int64_t r0, int64_t r1) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (cpu_has_avx512()) {
                if constexpr (std::is_same_v<T, float>) {
                    ternary_bcast_rows_f32_avx512<IsDiv>(
                        dst_base, a_base, as, b_base, bs, c_base, cs,
                        dims, n_outer, inner, r0, r1, alpha);
                } else {
                    ternary_bcast_rows_f64_avx512<IsDiv>(
                        dst_base, a_base, as, b_base, bs, c_base, cs,
                        dims, n_outer, inner, r0, r1, alpha);
                }
                return;
            }
            if constexpr (std::is_same_v<T, float>) {
                ternary_bcast_rows_f32_avx2<IsDiv>(
                    dst_base, a_base, as, b_base, bs, c_base, cs,
                    dims, n_outer, inner, r0, r1, alpha);
            } else {
                ternary_bcast_rows_f64_avx2<IsDiv>(
                    dst_base, a_base, as, b_base, bs, c_base, cs,
                    dims, n_outer, inner, r0, r1, alpha);
            }
#elif defined(__aarch64__)
            if constexpr (std::is_same_v<T, float>) {
                ternary_bcast_rows_f32_neon<IsDiv>(
                    dst_base, a_base, as, b_base, bs, c_base, cs,
                    dims, n_outer, inner, r0, r1, alpha);
            } else {
                ternary_bcast_rows_f64_neon<IsDiv>(
                    dst_base, a_base, as, b_base, bs, c_base, cs,
                    dims, n_outer, inner, r0, r1, alpha);
            }
#endif
        };
        if (numel <= 65536 || outer <= 1) {
            run_rows(0, outer);
        } else {
            const int64_t row_grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(inner, 1));
            parallel_for(0, outer, row_grain, run_rows);
        }
    };
    if (dt == DType::Float32) dispatch.template operator()<float>();
    else dispatch.template operator()<double>();
    return true;
}

}  // namespace

// The composition for operands that need a promotion or a broadcast.  The
// answer is laid down in `result`, which the caller either hands over as the
// destination it wants filled or creates for itself.
static void addcmul_composition(const Tensor& self, const Tensor& tensor1,
                                const Tensor& tensor2, const Scalar& value,
                                Tensor& result) {
    const std::vector<int64_t> out_shape =
        static_cast<std::vector<int64_t>>(result.shape());
    const DType result_dtype = result.dtype();
    Tensor a = self.dtype() == result_dtype ? self : self.to(result_dtype);
    Tensor b = tensor1.dtype() == result_dtype ? tensor1 : tensor1.to(result_dtype);
    Tensor c = tensor2.dtype() == result_dtype ? tensor2 : tensor2.to(result_dtype);
    auto a_strides = broadcast_strides(a, out_shape);
    auto b_strides = broadcast_strides(b, out_shape);
    auto c_strides = broadcast_strides(c, out_shape);
    if (try_ternary_broadcast_real<false>(
            result, a, a_strides, b, b_strides, c, c_strides, out_shape, value)) {
        return;
    }

    #define ADDCMUL_CASE(ctype, name) \
        case DType::name: { \
            using addcmul_compute_t = typename OpMathType<ctype>::type; \
            const addcmul_compute_t alpha = value.to<addcmul_compute_t>(); \
            auto op = [alpha](ctype x, ctype y, ctype z) -> ctype { \
                return static_cast<ctype>( \
                    static_cast<addcmul_compute_t>(x) + \
                    alpha * static_cast<addcmul_compute_t>(y) * \
                    static_cast<addcmul_compute_t>(z)); \
            }; \
            apply_ternary_op_recursive<ctype, ctype>( \
                result.data_ptr<ctype>(), result.strides(), a, a_strides, \
                b, b_strides, c, c_strides, 0, 0, 0, 0, 0, out_shape, op); \
            break; \
        }
    switch (result_dtype) {
        TENSORPLAY_FORALL_SCALAR_TYPES(ADDCMUL_CASE)
        case DType::ComplexFloat: {
            const tensorplay::complex<float> alpha = value.to<tensorplay::complex<float>>();
            auto op = [alpha](tensorplay::complex<float> x, tensorplay::complex<float> y,
                              tensorplay::complex<float> z) { return x + alpha * y * z; };
            apply_ternary_op_recursive<tensorplay::complex<float>, tensorplay::complex<float>>( \
                result.data_ptr<tensorplay::complex<float>>(), result.strides(), a, a_strides, \
                b, b_strides, c, c_strides, 0, 0, 0, 0, 0, out_shape, op);
            break;
        }
        case DType::ComplexDouble: {
            const tensorplay::complex<double> alpha = value.to<tensorplay::complex<double>>();
            auto op = [alpha](tensorplay::complex<double> x, tensorplay::complex<double> y,
                              tensorplay::complex<double> z) { return x + alpha * y * z; };
            apply_ternary_op_recursive<tensorplay::complex<double>, tensorplay::complex<double>>( \
                result.data_ptr<tensorplay::complex<double>>(), result.strides(), a, a_strides, \
                b, b_strides, c, c_strides, 0, 0, 0, 0, 0, out_shape, op);
            break;
        }
        default: TP_THROW(TypeError, "addcmul: unsupported dtype");
    }
    #undef ADDCMUL_CASE
}

// The width the answer comes in at.
static DType addcmul_result_dtype(const Tensor& self, const Tensor& tensor1,
                                  const Tensor& tensor2) {
    return promoteTypes(
        promoteTypes(self.dtype(), tensor1.dtype()), tensor2.dtype());
}

// A destination takes the composition when it already stands packed in the width
// and the broadcast shape the promotion answers in.  A destination reached at a
// stride is left to the copy: the walk laid over it is the scalar one, while a
// packed answer of its own can be drawn by the dense walk and then handed over.
// Each element of an operand is read before the store lands on it, so the very
// view being written is allowed while a second window of those bytes is not; an
// operand that the promotion carries to another width brings a block of its own
// and cannot be in the way.
static bool addcmul_composition_takes(const Tensor& self, const Tensor& tensor1,
                                      const Tensor& tensor2, const Tensor& out) {
    const DType want = addcmul_result_dtype(self, tensor1, tensor2);
    const std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(tensor1.shape()),
        static_cast<std::vector<int64_t>>(tensor2.shape()));
    if (out.dtype() != want || !out.is_contiguous() ||
        static_cast<std::vector<int64_t>>(out.shape()) != out_shape) {
        return false;
    }
    for (const Tensor& operand : {self, tensor1, tensor2}) {
        if (operand.dtype() == want && !read_while_write_is_safe(operand, out)) {
            return false;
        }
    }
    return true;
}

Tensor addcmul_cpu(const Tensor& self, const Tensor& tensor1,
                   const Tensor& tensor2, const Scalar& value) {
    Tensor dense;
    if (addcmul_dense_into(self, tensor1, tensor2, value, dense)) {
        return dense;
    }
    if (try_ternary_broadcast_3d_fast<false>(self, tensor1, tensor2, value, dense)) {
        return dense;
    }
    std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(tensor1.shape()),
        static_cast<std::vector<int64_t>>(tensor2.shape()));
    Tensor result = Tensor::empty(out_shape,
                                  addcmul_result_dtype(self, tensor1, tensor2),
                                  self.device());
    addcmul_composition(self, tensor1, tensor2, value, result);
    return result;
}

Tensor& addcmul_inplace_cpu(Tensor& self, const Tensor& tensor1,
                            const Tensor& tensor2, const Scalar& value) {
    // The in-place form is the same walk with the input as its own destination:
    // element i is read before the answer lands on it, so an operand that is the
    // very view being written stays correct, while a second window of those
    // bytes is left to the strided composition below.
    if (destination_takes_flat(self, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self, tensor1) &&
        read_while_write_is_safe(tensor2, self)) {
        Tensor destination = self;
        if (addcmul_dense_into(self, tensor1, tensor2, value, destination)) {
            return self;
        }
    }

    std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(tensor1.shape()),
        static_cast<std::vector<int64_t>>(tensor2.shape()));
    if (out_shape != static_cast<std::vector<int64_t>>(self.shape())) {
        TP_THROW(RuntimeError, "addcmul_: output shape does not match self");
    }
    Tensor b = tensor1.dtype() == self.dtype() ? tensor1 : tensor1.to(self.dtype());
    Tensor c = tensor2.dtype() == self.dtype() ? tensor2 : tensor2.to(self.dtype());
    auto self_strides = self.strides();
    auto b_strides = broadcast_strides(b, out_shape);
    auto c_strides = broadcast_strides(c, out_shape);
    if (read_while_write_is_safe(b, self) && read_while_write_is_safe(c, self) &&
        try_ternary_broadcast_real<false>(
            self, self, self_strides, b, b_strides, c, c_strides, out_shape, value)) {
        return self;
    }
    #define ADDCMUL_INPLACE_CASE(ctype, name) \
        case DType::name: { \
            const ctype alpha = value.to<ctype>(); \
            auto op = [alpha](ctype x, ctype y, ctype z) -> ctype { \
                return x + alpha * y * z; \
            }; \
            apply_ternary_op_recursive<ctype, ctype>( \
                self.data_ptr<ctype>(), self_strides, self, self_strides, \
                b, b_strides, c, c_strides, 0, 0, 0, 0, 0, out_shape, op); \
            break; \
        }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(ADDCMUL_INPLACE_CASE)
        case DType::ComplexFloat: {
            const tensorplay::complex<float> alpha = value.to<tensorplay::complex<float>>();
            auto op = [alpha](tensorplay::complex<float> x, tensorplay::complex<float> y,
                              tensorplay::complex<float> z) { return x + alpha * y * z; };
            apply_ternary_op_recursive<tensorplay::complex<float>, tensorplay::complex<float>>( \
                self.data_ptr<tensorplay::complex<float>>(), self_strides, self, self_strides, \
                b, b_strides, c, c_strides, 0, 0, 0, 0, 0, out_shape, op);
            break;
        }
        case DType::ComplexDouble: {
            const tensorplay::complex<double> alpha = value.to<tensorplay::complex<double>>();
            auto op = [alpha](tensorplay::complex<double> x, tensorplay::complex<double> y,
                              tensorplay::complex<double> z) { return x + alpha * y * z; };
            apply_ternary_op_recursive<tensorplay::complex<double>, tensorplay::complex<double>>( \
                self.data_ptr<tensorplay::complex<double>>(), self_strides, self, self_strides, \
                b, b_strides, c, c_strides, 0, 0, 0, 0, 0, out_shape, op);
            break;
        }
        default: TP_THROW(TypeError, "addcmul_: unsupported dtype");
    }
    #undef ADDCMUL_INPLACE_CASE
    return self;
}

Tensor& addcmul_out_cpu(const Tensor& self, const Tensor& tensor1,
                        const Tensor& tensor2, const Scalar& value, Tensor& out) {
    // The dense walk pairs element i of every operand with element i of the
    // destination, so the destination has to be packed at the operands' own
    // shape and width and no operand may be a second window of the bytes it
    // writes; the very view being written is the exception, each element being
    // read before the store lands on it.
    if (destination_takes_flat(out, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self, tensor1) &&
        read_while_write_is_safe(tensor2, out) &&
        addcmul_dense_into(self, tensor1, tensor2, value, out)) {
        return out;
    }
    if (addcmul_composition_takes(self, tensor1, tensor2, out)) {
        addcmul_composition(self, tensor1, tensor2, value, out);
        return out;
    }
    write_out(out, addcmul_cpu(self, tensor1, tensor2, value));
    return out;
}

// The dense walk, filling whichever tensor the caller is answering into.  The
// divisor is applied last, so the scaled numerator is taken at the width the
// answer comes in.
template <typename T>
void addcdiv_dense_walk(const Tensor& self, const Tensor& tensor1,
                        const Tensor& tensor2, const Scalar& value,
                        Tensor& result) {
    using compute_t = typename OpMathType<T>::type;
    const T* self_ptr = self.data_ptr<T>();
    const T* tensor1_ptr = tensor1.data_ptr<T>();
    const T* tensor2_ptr = tensor2.data_ptr<T>();
    T* result_ptr = result.data_ptr<T>();
    const compute_t alpha = value.to<compute_t>();
    const int64_t n = self.numel();
#if defined(TP_VECREDUCED_X86)
    if constexpr (std::is_same_v<T, tensorplay::Half>) {
        if (tensorplay::cpu::vecreduced::f16c_available()) {
            const float scale = static_cast<float>(alpha);
            if (tensorplay::cpu::streamdst::ternary_works_past_cache(
                    n, result_ptr, self_ptr, tensor1_ptr, tensor2_ptr)) {
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                    addcdiv_half_avx2<true>(self_ptr, tensor1_ptr, tensor2_ptr,
                                            scale, result_ptr, begin, end);
                });
                return;
            }
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                addcdiv_half_avx2<false>(self_ptr, tensor1_ptr, tensor2_ptr,
                                         scale, result_ptr, begin, end);
            });
            return;
        }
    } else if constexpr (std::is_same_v<T, float>) {
        if (tensorplay::cpu::vecbinary::avx2_available()) {
            const float scale = static_cast<float>(alpha);
            // The fixed split, as in addcmul: the walk answers a range in
            // about the time the team spends queueing for the shared counter.
            if (tensorplay::cpu::streamdst::ternary_works_past_cache(
                    n, result_ptr, self_ptr, tensor1_ptr, tensor2_ptr)) {
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                    addcdiv_f32_avx2<true>(self_ptr, tensor1_ptr, tensor2_ptr,
                                           scale, result_ptr, begin, end);
                });
                return;
            }
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                addcdiv_f32_avx2<false>(self_ptr, tensor1_ptr, tensor2_ptr,
                                        scale, result_ptr, begin, end);
            });
            return;
        }
    } else if constexpr (std::is_same_v<T, double>) {
        if (tensorplay::cpu::vecbinary::avx2_available()) {
            const double scale = static_cast<double>(alpha);
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                addcdiv_f64_avx2(self_ptr, tensor1_ptr, tensor2_ptr, scale,
                                 result_ptr, begin, end);
            });
            return;
        }
    } else if constexpr (std::is_same_v<T, tensorplay::BFloat16>) {
        if (tensorplay::cpu::vecbinary::avx2_available()) {
            const float scale = static_cast<float>(alpha);
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                addcdiv_bf16_walk(self_ptr, tensor1_ptr, tensor2_ptr, scale,
                                  result_ptr, begin, end);
            });
            return;
        }
    }
#endif
    parallel_for_balanced(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            result_ptr[i] = static_cast<T>(
                static_cast<compute_t>(self_ptr[i]) +
                alpha * static_cast<compute_t>(tensor1_ptr[i]) /
                static_cast<compute_t>(tensor2_ptr[i]));
        }
    });
}

bool addcdiv_dense_into(const Tensor& self, const Tensor& tensor1,
                        const Tensor& tensor2, const Scalar& value,
                        Tensor& result) {
    const DType dt = self.dtype();
    if ((dt != DType::Float32 && dt != DType::Float64 &&
         dt != DType::Float16 && dt != DType::BFloat16) ||
        tensor1.dtype() != dt || tensor2.dtype() != dt ||
        !self.is_contiguous() || !tensor1.is_contiguous() ||
        !tensor2.is_contiguous() || self.shape() != tensor1.shape() ||
        self.shape() != tensor2.shape()) {
        return false;
    }
    if (!result.defined()) {
        result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                               dt, self.device());
    }
    // The reduced widths answer in the same arithmetic the composition
    // answers in -- every step rounds at the width of the operands -- so the
    // dense walk stands in for the composition there as well.
    if (dt == DType::Float32) {
        addcdiv_dense_walk<float>(self, tensor1, tensor2, value, result);
    } else if (dt == DType::Float64) {
        addcdiv_dense_walk<double>(self, tensor1, tensor2, value, result);
    } else if (dt == DType::Float16) {
        addcdiv_dense_walk<tensorplay::Half>(self, tensor1, tensor2, value, result);
    } else {
        addcdiv_dense_walk<tensorplay::BFloat16>(self, tensor1, tensor2, value, result);
    }
    return true;
}

// The composition for operands that need a promotion or a broadcast, laid down
// in whichever tensor the caller is answering into.
static void addcdiv_composition(const Tensor& self, const Tensor& tensor1,
                                const Tensor& tensor2, const Scalar& value,
                                Tensor& result) {
    const std::vector<int64_t> out_shape =
        static_cast<std::vector<int64_t>>(result.shape());
    const DType result_dtype = result.dtype();
    Tensor a = self.dtype() == result_dtype ? self : self.to(result_dtype);
    Tensor b = tensor1.dtype() == result_dtype ? tensor1 : tensor1.to(result_dtype);
    Tensor c = tensor2.dtype() == result_dtype ? tensor2 : tensor2.to(result_dtype);
    auto a_strides = broadcast_strides(a, out_shape);
    auto b_strides = broadcast_strides(b, out_shape);
    auto c_strides = broadcast_strides(c, out_shape);
    if (try_ternary_broadcast_real<true>(
            result, a, a_strides, b, b_strides, c, c_strides, out_shape, value)) {
        return;
    }
    #define ADDCDIV_CASE(ctype, name) \
        case DType::name: { \
            using addcdiv_compute_t = typename OpMathType<ctype>::type; \
            const addcdiv_compute_t alpha = value.to<addcdiv_compute_t>(); \
            auto op = [alpha](ctype x, ctype y, ctype z) -> ctype { \
                return static_cast<ctype>( \
                    static_cast<addcdiv_compute_t>(x) + \
                    alpha * (static_cast<addcdiv_compute_t>(y) / \
                             static_cast<addcdiv_compute_t>(z))); \
            }; \
            apply_ternary_op_recursive<ctype, ctype>( \
                result.data_ptr<ctype>(), result.strides(), a, a_strides, \
                b, b_strides, c, c_strides, 0, 0, 0, 0, 0, out_shape, op); \
            break; \
        }
    switch (result_dtype) {
        TENSORPLAY_FORALL_SCALAR_TYPES(ADDCDIV_CASE)
        case DType::ComplexFloat: {
            const tensorplay::complex<float> alpha = value.to<tensorplay::complex<float>>();
            auto op = [alpha](tensorplay::complex<float> x, tensorplay::complex<float> y,
                              tensorplay::complex<float> z) { return x + alpha * (y / z); };
            apply_ternary_op_recursive<tensorplay::complex<float>, tensorplay::complex<float>>( \
                result.data_ptr<tensorplay::complex<float>>(), result.strides(), a, a_strides, \
                b, b_strides, c, c_strides, 0, 0, 0, 0, 0, out_shape, op);
            break;
        }
        case DType::ComplexDouble: {
            const tensorplay::complex<double> alpha = value.to<tensorplay::complex<double>>();
            auto op = [alpha](tensorplay::complex<double> x, tensorplay::complex<double> y,
                              tensorplay::complex<double> z) { return x + alpha * (y / z); };
            apply_ternary_op_recursive<tensorplay::complex<double>, tensorplay::complex<double>>( \
                result.data_ptr<tensorplay::complex<double>>(), result.strides(), a, a_strides, \
                b, b_strides, c, c_strides, 0, 0, 0, 0, 0, out_shape, op);
            break;
        }
        default: TP_THROW(TypeError, "addcdiv: unsupported dtype");
    }
    #undef ADDCDIV_CASE
}

// Integral operands are answered in float32, so that is the width the answer
// comes in at even when every operand is a whole number.
static DType addcdiv_result_dtype(const Tensor& self, const Tensor& tensor1,
                                  const Tensor& tensor2) {
    DType want = promoteTypes(
        promoteTypes(self.dtype(), tensor1.dtype()), tensor2.dtype());
    if (isIntegralType(want)) want = DType::Float32;
    return want;
}

// A destination takes the composition when it already stands packed in that
// width and shape; one reached at a stride is left to the copy, for the same
// reason as the product form.  Each element of an operand is read before the
// store lands on it, so the very view being written is allowed while a second
// window of those bytes is not; an operand carried to another width brings a
// block of its own.
static bool addcdiv_composition_takes(const Tensor& self, const Tensor& tensor1,
                                      const Tensor& tensor2, const Tensor& out) {
    const DType want = addcdiv_result_dtype(self, tensor1, tensor2);
    const std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(tensor1.shape()),
        static_cast<std::vector<int64_t>>(tensor2.shape()));
    if (out.dtype() != want || !out.is_contiguous() ||
        static_cast<std::vector<int64_t>>(out.shape()) != out_shape) {
        return false;
    }
    for (const Tensor& operand : {self, tensor1, tensor2}) {
        if (operand.dtype() == want && !read_while_write_is_safe(operand, out)) {
            return false;
        }
    }
    return true;
}

Tensor addcdiv_cpu(const Tensor& self, const Tensor& tensor1,
                   const Tensor& tensor2, const Scalar& value) {
    if (isIntegralType(tensor1.dtype(), true) && isIntegralType(tensor2.dtype(), true)) {
        TP_THROW(RuntimeError, "Integer division with addcdiv is not supported");
    }
    Tensor dense;
    if (addcdiv_dense_into(self, tensor1, tensor2, value, dense)) {
        return dense;
    }
    if (try_ternary_broadcast_3d_fast<true>(self, tensor1, tensor2, value, dense)) {
        return dense;
    }
    std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(tensor1.shape()),
        static_cast<std::vector<int64_t>>(tensor2.shape()));
    Tensor result = Tensor::empty(out_shape,
                                  addcdiv_result_dtype(self, tensor1, tensor2),
                                  self.device());
    addcdiv_composition(self, tensor1, tensor2, value, result);
    return result;
}

// The destination-taking form: the dense walk is one pass over the bytes it
// writes, so a packed destination at the operands' own shape and width is
// filled where it stands, with the same reading of an overlap as the fused
// product form takes.  Everything else is computed and handed over.
Tensor& addcdiv_out_cpu(const Tensor& self, const Tensor& tensor1,
                        const Tensor& tensor2, const Scalar& value,
                        Tensor& out) {
    if (isIntegralType(tensor1.dtype(), true) && isIntegralType(tensor2.dtype(), true)) {
        TP_THROW(RuntimeError, "Integer division with addcdiv is not supported");
    }
    if (destination_takes_flat(out, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self, tensor1) &&
        read_while_write_is_safe(tensor2, out) &&
        addcdiv_dense_into(self, tensor1, tensor2, value, out)) {
        return out;
    }
    if (addcdiv_composition_takes(self, tensor1, tensor2, out)) {
        addcdiv_composition(self, tensor1, tensor2, value, out);
        return out;
    }
    write_out(out, addcdiv_cpu(self, tensor1, tensor2, value));
    return out;
}

Tensor& addcdiv_inplace_cpu(Tensor& self, const Tensor& tensor1,
                            const Tensor& tensor2, const Scalar& value) {
    if (isIntegralType(tensor1.dtype(), true) && isIntegralType(tensor2.dtype(), true)) {
        TP_THROW(RuntimeError, "Integer division with addcdiv is not supported");
    }
    if (destination_takes_flat(self, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self, tensor1) &&
        read_while_write_is_safe(tensor2, self)) {
        Tensor destination = self;
        if (addcdiv_dense_into(self, tensor1, tensor2, value, destination)) {
            return self;
        }
    }

    std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(tensor1.shape()),
        static_cast<std::vector<int64_t>>(tensor2.shape()));
    if (out_shape != static_cast<std::vector<int64_t>>(self.shape())) {
        TP_THROW(RuntimeError, "addcdiv_: output shape does not match self");
    }
    Tensor b = tensor1.dtype() == self.dtype() ? tensor1 : tensor1.to(self.dtype());
    Tensor c = tensor2.dtype() == self.dtype() ? tensor2 : tensor2.to(self.dtype());
    auto self_strides = self.strides();
    auto b_strides = broadcast_strides(b, out_shape);
    auto c_strides = broadcast_strides(c, out_shape);
    if (read_while_write_is_safe(b, self) && read_while_write_is_safe(c, self) &&
        try_ternary_broadcast_real<true>(
            self, self, self_strides, b, b_strides, c, c_strides, out_shape, value)) {
        return self;
    }
    #define ADDCDIV_INPLACE_CASE(ctype, name) \
        case DType::name: { \
            const ctype alpha = value.to<ctype>(); \
            auto op = [alpha](ctype x, ctype y, ctype z) -> ctype { \
                return x + alpha * (y / z); \
            }; \
            apply_ternary_op_recursive<ctype, ctype>( \
                self.data_ptr<ctype>(), self_strides, self, self_strides, \
                b, b_strides, c, c_strides, 0, 0, 0, 0, 0, out_shape, op); \
            break; \
        }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(ADDCDIV_INPLACE_CASE)
        case DType::ComplexFloat: {
            const tensorplay::complex<float> alpha = value.to<tensorplay::complex<float>>();
            auto op = [alpha](tensorplay::complex<float> x, tensorplay::complex<float> y,
                              tensorplay::complex<float> z) { return x + alpha * (y / z); };
            apply_ternary_op_recursive<tensorplay::complex<float>, tensorplay::complex<float>>( \
                self.data_ptr<tensorplay::complex<float>>(), self_strides, self, self_strides, \
                b, b_strides, c, c_strides, 0, 0, 0, 0, 0, out_shape, op);
            break;
        }
        case DType::ComplexDouble: {
            const tensorplay::complex<double> alpha = value.to<tensorplay::complex<double>>();
            auto op = [alpha](tensorplay::complex<double> x, tensorplay::complex<double> y,
                              tensorplay::complex<double> z) { return x + alpha * (y / z); };
            apply_ternary_op_recursive<tensorplay::complex<double>, tensorplay::complex<double>>( \
                self.data_ptr<tensorplay::complex<double>>(), self_strides, self, self_strides, \
                b, b_strides, c, c_strides, 0, 0, 0, 0, 0, out_shape, op);
            break;
        }
        default: TP_THROW(TypeError, "addcdiv_: unsupported dtype");
    }
    #undef ADDCDIV_INPLACE_CASE
    return self;
}

// Registration
TENSORPLAY_LIBRARY_IMPL(CPU, ArithmeticKernels) {
    m.impl("add.Tensor", add_kernel);
    m.impl("add.out", add_out_kernel);
    m.impl("add_relu", add_relu_cpu);
    m.impl("sub.Tensor", sub_kernel);
    m.impl("mul.Tensor", mul_kernel);
    m.impl("div.Tensor", div_kernel);
    m.impl("addcmul", addcmul_cpu);
    m.impl("addcmul_", addcmul_inplace_cpu);
    m.impl("addcmul.out", addcmul_out_cpu);
    m.impl("addcdiv", addcdiv_cpu);
    m.impl("addcdiv.out", addcdiv_out_cpu);
    m.impl("addcdiv_", addcdiv_inplace_cpu);
    m.impl("fused_mul_add", fused_mul_add_kernel);
    m.impl("fused_mul_add.Scalar", fused_mul_add_scalar_kernel);

    m.impl("add_.Tensor", add_inplace_kernel);
    m.impl("sub_.Tensor", sub_inplace_kernel);
    m.impl("mul_.Tensor", mul_inplace_kernel);
    m.impl("div_.Tensor", div_inplace_kernel);

    m.impl("add.Scalar", add_scalar_kernel);
    m.impl("sub.Scalar", sub_scalar_kernel);
    m.impl("mul.Scalar", mul_scalar_kernel);
    m.impl("div.Scalar", div_scalar_kernel);

    m.impl("add_.Scalar", add_scalar_inplace_kernel);
    m.impl("sub_.Scalar", sub_scalar_inplace_kernel);
    m.impl("mul_.Scalar", mul_scalar_inplace_kernel);
    m.impl("div_.Scalar", div_scalar_inplace_kernel);
}

// A sparse operand outranks the dense one when the dispatch key is derived
// from the arguments, so in-place accumulation of a sparse tensor into a
// dense destination registers under the sparse backend; the kernel itself
// keeps branching on whether the trailing operand is sparse.
TENSORPLAY_LIBRARY_IMPL(SparseCPU, ArithSparseInplace) {
    m.impl("add_.Tensor", add_inplace_kernel);
}

} // namespace cpu
} // namespace tensorplay
