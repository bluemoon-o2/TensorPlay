#include "Tensor.h"
#include "Allocator.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Utils.h"
#include "TensorIteratorOps.h"
#include "Exception.h"
#include "Parallel.h"
#include "ReductionKernels.h"
#include "TypePromotion.h"
#include "Context.h"
#include "DTypeNames.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <complex>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <tuple>
#include <utility>
#include <vector>
#include "OutWrite.h"
#include "cpu/vec/vec.h"
#include "cpu/vec/SleefShims.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define TP_REDUCE_CPU_X86_AVX2 1
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#define TP_REDUCE_CPU_ARM64_NEON 1
#endif

namespace tensorplay {
namespace cpu {
using namespace tensorplay::parallel;

namespace ops = tensorplay::tpx::ops;

Tensor isnan_cpu(const Tensor& self);

namespace {

inline int64_t wrap_dim(int64_t dim, int64_t ndim) {
    const int64_t min = -ndim;
    const int64_t max = ndim - 1;
    if (dim < min || dim > max) {
        TP_THROW(IndexError, "Dimension out of range (expected to be in range of [",
                 min, ", ", max, "], but got ", dim, ")");
    }
    return dim < 0 ? dim + ndim : dim;
}

inline int64_t wrap_scan_dim(int64_t dim, int64_t ndim) {
    if (ndim == 0) {
        if (dim == -1 || dim == 0) return 0;
        TP_THROW(IndexError,
                 "Dimension out of range for a scalar tensor (expected -1 or 0, but got ",
                 dim, ")");
    }
    return wrap_dim(dim, ndim);
}

inline void outer_inner(const std::vector<int64_t>& shape, int64_t dim,
                        int64_t& outer, int64_t& inner) {
    outer = 1;
    inner = 1;
    for (int64_t i = 0; i < dim; ++i) outer *= shape[i];
    for (int64_t i = dim + 1; i < static_cast<int64_t>(shape.size()); ++i)
        inner *= shape[i];
}

template <class AccT, class Step, class Done>
Tensor reduce_dims_impl(const Tensor& self, std::vector<int64_t> dims_in,
                        bool keepdim, DType out_dtype, AccT init, Step step,
                        Done done) {
    const int64_t nd = self.dim();
    std::vector<bool> reduced(static_cast<size_t>(nd), false);
    for (auto& d : dims_in) {
        d = wrap_dim(d, nd);
        reduced[static_cast<size_t>(d)] = true;
    }
    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < nd; ++i) {
        if (!reduced[static_cast<size_t>(i)]) out_shape.push_back(self.size(i));
        else if (keepdim) out_shape.push_back(1);
    }
    std::vector<int64_t> strides(static_cast<size_t>(nd), 0);
    int64_t stride = 1;
    for (int64_t i = nd - 1; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = stride;
        stride *= self.size(i);
    }

    Tensor sc = self.contiguous();
    Tensor out = Tensor::empty(out_shape, out_dtype, self.device());
    const int64_t out_numel = out.numel();
    if (out_numel == 0) return out;

    std::vector<int64_t> red_dims;
    std::vector<int64_t> red_strides;
    std::vector<int64_t> nonred_sizes;
    std::vector<int64_t> nonred_strides;
    for (int64_t i = 0; i < nd; ++i) {
        if (reduced[static_cast<size_t>(i)]) {
            red_dims.push_back(i);
            red_strides.push_back(strides[static_cast<size_t>(i)]);
        } else {
            nonred_sizes.push_back(self.size(i));
            nonred_strides.push_back(strides[static_cast<size_t>(i)]);
        }
    }
    std::vector<int64_t> nonred_output_strides(nonred_sizes.size(), 1);
    for (int64_t i = static_cast<int64_t>(nonred_sizes.size()) - 2; i >= 0; --i) {
        nonred_output_strides[static_cast<size_t>(i)] =
            nonred_output_strides[static_cast<size_t>(i + 1)] *
            nonred_sizes[static_cast<size_t>(i + 1)];
    }
    int64_t total_red = 1;
    for (const int64_t dim : red_dims) total_red *= self.size(dim);

#define TP_REDUCE_FORALL_SCALAR_TYPES(_) \
    _(uint8_t, UInt8) \
    _(int8_t, Int8) \
    _(int16_t, Int16) \
    _(int32_t, Int32) \
    _(int64_t, Int64) \
    _(uint16_t, UInt16) \
    _(uint32_t, UInt32) \
    _(uint64_t, UInt64) \
    _(float, Float32) \
    _(double, Float64) \
    _(tensorplay::Half, Float16) \
    _(tensorplay::BFloat16, BFloat16) \
    _(bool, Bool)

#define TP_REDUCE_RUN_OUTPUT(output_ctype, output_name) \
    case DType::output_name: { \
        output_ctype* output_ptr = out.data_ptr<output_ctype>(); \
        parallel_for(0, out_numel, GRAIN_SIZE, [&](int64_t begin, int64_t end) { \
            std::vector<int64_t> coords(red_dims.size(), 0); \
            for (int64_t oi = begin; oi < end; ++oi) { \
                int64_t base = 0; \
                int64_t rest = oi; \
                for (size_t i = 0; i < nonred_sizes.size(); ++i) { \
                    const int64_t coord = rest / nonred_output_strides[i]; \
                    rest %= nonred_output_strides[i]; \
                    base += coord * nonred_strides[i]; \
                } \
                AccT acc = init; \
                std::fill(coords.begin(), coords.end(), 0); \
                for (int64_t c = 0; c < total_red; ++c) { \
                    int64_t offset = base; \
                    for (size_t r = 0; r < red_dims.size(); ++r) \
                        offset += coords[r] * red_strides[r]; \
                    acc = step(acc, static_cast<double>(input_ptr[offset])); \
                    for (int64_t r = static_cast<int64_t>(red_dims.size()) - 1; \
                         r >= 0; --r) { \
                        if (++coords[static_cast<size_t>(r)] < \
                            self.size(red_dims[static_cast<size_t>(r)])) \
                            break; \
                        coords[static_cast<size_t>(r)] = 0; \
                    } \
                } \
                output_ptr[oi] = static_cast<output_ctype>(done(acc)); \
            } \
        }); \
        break; \
    }

#define TP_REDUCE_RUN_INPUT(input_ctype, input_name) \
    case DType::input_name: { \
        const input_ctype* input_ptr = sc.data_ptr<input_ctype>(); \
        switch (out_dtype) { \
            TENSORPLAY_FORALL_SCALAR_TYPES(TP_REDUCE_RUN_OUTPUT) \
            default: TP_THROW(TypeError, "reduce: unsupported output dtype"); \
        } \
        break; \
    }
    switch (sc.dtype()) {
        TP_REDUCE_FORALL_SCALAR_TYPES(TP_REDUCE_RUN_INPUT)
        default: TP_THROW(TypeError, "reduce: unsupported dtype");
    }
#undef TP_REDUCE_RUN_INPUT
#undef TP_REDUCE_RUN_OUTPUT
#undef TP_REDUCE_FORALL_SCALAR_TYPES
    return out;
}

}  // namespace

static void zero_numel_check_dims(const Tensor& self,
                                  const std::vector<int64_t>& dims,
                                  const char* fn_name) {
    if (dims.empty()) {
        TP_THROW(RuntimeError, fn_name,
                 ": Expected reduction dim to be specified for input.numel() == 0. "
                 "Specify the reduction dim with the 'dim' argument.");
    }
    const int64_t nd = self.dim();
    for (int64_t d : dims) {
        if (d < 0) d += nd;
        TP_CHECK_INDEX(self.size(d) != 0, fn_name,
                       ": Expected reduction dim ", d,
                       " to have non-zero size.");
    }
}

Tensor amax_cpu(const Tensor& self, const std::vector<int64_t>& dim_in,
                bool keepdim) {
    if (self.numel() == 0) zero_numel_check_dims(self, dim_in, "amax()");
    if (dim_in.empty() && self.numel() > 0) {
        Tensor r = max_stub(DeviceType::CPU, self);
        return keepdim ? r.reshape(std::vector<int64_t>(self.dim(), 1)) : r;
    }
    std::vector<int64_t> resolved = dim_in;
    if (resolved.empty()) {
        for (int64_t i = 0; i < self.dim(); ++i) resolved.push_back(i);
    }
    return extrema_dim_stub(DeviceType::CPU, self, resolved, keepdim, true);
}

Tensor amin_cpu(const Tensor& self, const std::vector<int64_t>& dim_in,
                bool keepdim) {
    if (self.numel() == 0) zero_numel_check_dims(self, dim_in, "amin()");
    if (dim_in.empty() && self.numel() > 0) {
        Tensor r = min_stub(DeviceType::CPU, self);
        return keepdim ? r.reshape(std::vector<int64_t>(self.dim(), 1)) : r;
    }
    std::vector<int64_t> resolved = dim_in;
    if (resolved.empty()) {
        for (int64_t i = 0; i < self.dim(); ++i) resolved.push_back(i);
    }
    return extrema_dim_stub(DeviceType::CPU, self, resolved, keepdim, false);
}

namespace {

#if defined(TP_REDUCE_CPU_X86_AVX2)
__attribute__((target("avx512f"), noinline))
void aminmax_f32_chunk_avx512(const float* __restrict p, int64_t n, float& out_min, float& out_max) {
    int64_t i = 0;
    float lo = p[0], hi = p[0];
    if (n >= 64) {
        __m512 mn0 = _mm512_loadu_ps(p),      mx0 = mn0;
        __m512 mn1 = _mm512_loadu_ps(p + 16), mx1 = mn1;
        __m512 mn2 = _mm512_loadu_ps(p + 32), mx2 = mn2;
        __m512 mn3 = _mm512_loadu_ps(p + 48), mx3 = mn3;
        __m512 nan_acc = _mm512_add_ps(_mm512_add_ps(mn0, mn1), _mm512_add_ps(mn2, mn3));
        i = 64;
        for (; i + 64 <= n; i += 64) {
            const __m512 v0 = _mm512_loadu_ps(p + i);
            const __m512 v1 = _mm512_loadu_ps(p + i + 16);
            const __m512 v2 = _mm512_loadu_ps(p + i + 32);
            const __m512 v3 = _mm512_loadu_ps(p + i + 48);
            mn0 = _mm512_min_ps(mn0, v0); mx0 = _mm512_max_ps(mx0, v0);
            mn1 = _mm512_min_ps(mn1, v1); mx1 = _mm512_max_ps(mx1, v1);
            mn2 = _mm512_min_ps(mn2, v2); mx2 = _mm512_max_ps(mx2, v2);
            mn3 = _mm512_min_ps(mn3, v3); mx3 = _mm512_max_ps(mx3, v3);
            nan_acc = _mm512_add_ps(nan_acc, _mm512_add_ps(_mm512_add_ps(v0, v1), _mm512_add_ps(v2, v3)));
        }
        mn0 = _mm512_min_ps(_mm512_min_ps(mn0, mn1), _mm512_min_ps(mn2, mn3));
        mx0 = _mm512_max_ps(_mm512_max_ps(mx0, mx1), _mm512_max_ps(mx2, mx3));
        for (; i + 16 <= n; i += 16) {
            const __m512 v = _mm512_loadu_ps(p + i);
            mn0 = _mm512_min_ps(mn0, v);
            mx0 = _mm512_max_ps(mx0, v);
            nan_acc = _mm512_add_ps(nan_acc, v);
        }
        if (__builtin_expect(_mm512_cmp_ps_mask(nan_acc, nan_acc, _CMP_UNORD_Q) != 0, 0)) {
            for (int64_t j = 0; j < n; ++j) {
                if (std::isnan(p[j])) { out_min = p[j]; out_max = p[j]; return; }
            }
        }
        const __m256 mn256 = _mm256_min_ps(_mm512_castps512_ps256(mn0),
                                           _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(mn0), 1)));
        const __m256 mx256 = _mm256_max_ps(_mm512_castps512_ps256(mx0),
                                           _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(mx0), 1)));
        __m128 mn4 = _mm_min_ps(_mm256_castps256_ps128(mn256), _mm256_extractf128_ps(mn256, 1));
        __m128 mx4 = _mm_max_ps(_mm256_castps256_ps128(mx256), _mm256_extractf128_ps(mx256, 1));
        mn4 = _mm_min_ps(mn4, _mm_movehl_ps(mn4, mn4));
        mx4 = _mm_max_ps(mx4, _mm_movehl_ps(mx4, mx4));
        lo = _mm_cvtss_f32(_mm_min_ss(mn4, _mm_shuffle_ps(mn4, mn4, 1)));
        hi = _mm_cvtss_f32(_mm_max_ss(mx4, _mm_shuffle_ps(mx4, mx4, 1)));
    }
    for (; i < n; ++i) {
        const float v = p[i];
        if (std::isnan(v)) { out_min = v; out_max = v; return; }
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    out_min = lo;
    out_max = hi;
}

__attribute__((target("avx2"), noinline))
void aminmax_f32_chunk_avx2(const float* __restrict p, int64_t n, float& out_min, float& out_max) {
    int64_t i = 0;
    float lo = p[0], hi = p[0];
    if (n >= 32) {
        __m256 mn0 = _mm256_loadu_ps(p),      mx0 = mn0;
        __m256 mn1 = _mm256_loadu_ps(p + 8),  mx1 = mn1;
        __m256 mn2 = _mm256_loadu_ps(p + 16), mx2 = mn2;
        __m256 mn3 = _mm256_loadu_ps(p + 24), mx3 = mn3;
        __m256 nan_acc = _mm256_add_ps(_mm256_add_ps(mn0, mn1), _mm256_add_ps(mn2, mn3));
        i = 32;
        for (; i + 32 <= n; i += 32) {
            const __m256 v0 = _mm256_loadu_ps(p + i);
            const __m256 v1 = _mm256_loadu_ps(p + i + 8);
            const __m256 v2 = _mm256_loadu_ps(p + i + 16);
            const __m256 v3 = _mm256_loadu_ps(p + i + 24);
            mn0 = _mm256_min_ps(mn0, v0); mx0 = _mm256_max_ps(mx0, v0);
            mn1 = _mm256_min_ps(mn1, v1); mx1 = _mm256_max_ps(mx1, v1);
            mn2 = _mm256_min_ps(mn2, v2); mx2 = _mm256_max_ps(mx2, v2);
            mn3 = _mm256_min_ps(mn3, v3); mx3 = _mm256_max_ps(mx3, v3);
            nan_acc = _mm256_add_ps(nan_acc, _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3)));
        }
        mn0 = _mm256_min_ps(_mm256_min_ps(mn0, mn1), _mm256_min_ps(mn2, mn3));
        mx0 = _mm256_max_ps(_mm256_max_ps(mx0, mx1), _mm256_max_ps(mx2, mx3));
        for (; i + 8 <= n; i += 8) {
            const __m256 v = _mm256_loadu_ps(p + i);
            mn0 = _mm256_min_ps(mn0, v);
            mx0 = _mm256_max_ps(mx0, v);
            nan_acc = _mm256_add_ps(nan_acc, v);
        }
        if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(nan_acc, nan_acc, _CMP_UNORD_Q)) != 0, 0)) {
            for (int64_t j = 0; j < n; ++j) {
                if (std::isnan(p[j])) { out_min = p[j]; out_max = p[j]; return; }
            }
        }
        __m128 mn4 = _mm_min_ps(_mm256_castps256_ps128(mn0), _mm256_extractf128_ps(mn0, 1));
        __m128 mx4 = _mm_max_ps(_mm256_castps256_ps128(mx0), _mm256_extractf128_ps(mx0, 1));
        mn4 = _mm_min_ps(mn4, _mm_movehl_ps(mn4, mn4));
        mx4 = _mm_max_ps(mx4, _mm_movehl_ps(mx4, mx4));
        lo = _mm_cvtss_f32(_mm_min_ss(mn4, _mm_shuffle_ps(mn4, mn4, 1)));
        hi = _mm_cvtss_f32(_mm_max_ss(mx4, _mm_shuffle_ps(mx4, mx4, 1)));
    }
    for (; i < n; ++i) {
        const float v = p[i];
        if (std::isnan(v)) { out_min = v; out_max = v; return; }
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    out_min = lo;
    out_max = hi;
}
#elif defined(TP_REDUCE_CPU_ARM64_NEON)
inline void aminmax_f32_chunk_neon(const float* __restrict p, int64_t n, float& out_min, float& out_max) {
    // AArch64 FMIN/FMAX/FMINV/FMAXV natively propagate NaN.
    int64_t i = 0;
    float lo = p[0], hi = p[0];
    if (n >= 16) {
        float32x4_t mn0 = vld1q_f32(p),      mx0 = mn0;
        float32x4_t mn1 = vld1q_f32(p + 4),  mx1 = mn1;
        float32x4_t mn2 = vld1q_f32(p + 8),  mx2 = mn2;
        float32x4_t mn3 = vld1q_f32(p + 12), mx3 = mn3;
        i = 16;
        for (; i + 16 <= n; i += 16) {
            const float32x4_t v0 = vld1q_f32(p + i);
            const float32x4_t v1 = vld1q_f32(p + i + 4);
            const float32x4_t v2 = vld1q_f32(p + i + 8);
            const float32x4_t v3 = vld1q_f32(p + i + 12);
            mn0 = vminq_f32(mn0, v0); mx0 = vmaxq_f32(mx0, v0);
            mn1 = vminq_f32(mn1, v1); mx1 = vmaxq_f32(mx1, v1);
            mn2 = vminq_f32(mn2, v2); mx2 = vmaxq_f32(mx2, v2);
            mn3 = vminq_f32(mn3, v3); mx3 = vmaxq_f32(mx3, v3);
        }
        mn0 = vminq_f32(vminq_f32(mn0, mn1), vminq_f32(mn2, mn3));
        mx0 = vmaxq_f32(vmaxq_f32(mx0, mx1), vmaxq_f32(mx2, mx3));
        for (; i + 4 <= n; i += 4) {
            const float32x4_t v = vld1q_f32(p + i);
            mn0 = vminq_f32(mn0, v);
            mx0 = vmaxq_f32(mx0, v);
        }
        lo = vminvq_f32(mn0);
        hi = vmaxvq_f32(mx0);
    }
    for (; i < n; ++i) {
        const float v = p[i];
        if (std::isnan(v)) { out_min = v; out_max = v; return; }
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    out_min = lo;
    out_max = hi;
}
#endif

inline Tensor make_scalar_reduce_tensor_f32(float val, const std::vector<int64_t>& shape) {
    Storage storage(sizeof(float), getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
    *static_cast<float*>(storage.data()) = val;
    auto impl = make_intrusive<TensorImpl>(std::move(storage), shape, DType::Float32);
    return Tensor(std::move(impl));
}

inline bool reduces_all_dims(const Tensor& self, const std::vector<int64_t>& dim_in) {
    if (dim_in.empty()) return true;
    const int64_t ndim = self.dim();
    if (ndim == 0 || static_cast<int64_t>(dim_in.size()) != ndim) return false;
    if (ndim > 64) return false;
    uint64_t mask = 0;
    for (int64_t d : dim_in) {
        const int64_t wd = d < 0 ? d + ndim : d;
        if (wd < 0 || wd >= ndim) return false;
        mask |= (uint64_t(1) << wd);
    }
    const uint64_t full = (ndim == 64) ? ~uint64_t(0) : ((uint64_t(1) << ndim) - 1);
    return mask == full;
}

} // namespace

std::tuple<Tensor, Tensor> aminmax_cpu(
    const Tensor& self, const std::vector<int64_t>& dim_in, bool keepdim) {
    if (self.numel() == 0) {
        if (dim_in.empty()) {
            TP_THROW(RuntimeError,
                     "aminmax(): cannot compute aminmax over an empty dimension as "
                     "the operation has no identity.");
        }
        zero_numel_check_dims(self, dim_in, "aminmax");
    }
    if (self.numel() > 0 && self.dtype() == DType::Float32 && self.is_contiguous() &&
        self.device().type() == DeviceType::CPU && reduces_all_dims(self, dim_in)) {
        const int64_t n = self.numel();
        const float* p = self.data_ptr<float>();
        auto run_chunk = [&](const float* ptr, int64_t len, float& mn, float& mx) {
#if defined(TP_REDUCE_CPU_X86_AVX2)
            static const bool has_512 = __builtin_cpu_supports("avx512f") != 0;
            static const bool has_256 = __builtin_cpu_supports("avx2") != 0;
            if (has_512) { aminmax_f32_chunk_avx512(ptr, len, mn, mx); return; }
            if (has_256) { aminmax_f32_chunk_avx2(ptr, len, mn, mx); return; }
#elif defined(TP_REDUCE_CPU_ARM64_NEON)
            aminmax_f32_chunk_neon(ptr, len, mn, mx);
            return;
#endif
            float lo = ptr[0], hi = ptr[0];
            for (int64_t i = 0; i < len; ++i) {
                const float v = ptr[i];
                if (std::isnan(v)) { mn = v; mx = v; return; }
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
            mn = lo; mx = hi;
        };
        float lo = 0.0f, hi = 0.0f;
        constexpr int64_t kChunk = 32768;
        const int64_t nthreads = in_parallel_region() ? 1 : std::max<int64_t>(1, get_num_threads());
        const int64_t n_parts = std::min<int64_t>(nthreads, (n + kChunk - 1) / kChunk);
        if (n_parts <= 1) {
            run_chunk(p, n, lo, hi);
        } else {
            struct alignas(64) PartMinMax { float lo, hi; };
            PartMinMax part_stack[64];
            std::vector<PartMinMax> part_heap;
            PartMinMax* parts = part_stack;
            if (n_parts > 64) {
                part_heap.resize(static_cast<size_t>(n_parts));
                parts = part_heap.data();
            }
            const int64_t stride_elems = ((n + n_parts - 1) / n_parts + 63) & ~int64_t(63);
            parallel_for(0, n_parts, 1, [&](int64_t pb, int64_t pe) {
                for (int64_t pi = pb; pi < pe; ++pi) {
                    const int64_t b = pi * stride_elems;
                    if (b >= n) {
                        parts[pi].lo = p[0];
                        parts[pi].hi = p[0];
                        continue;
                    }
                    const int64_t e = std::min<int64_t>(b + stride_elems, n);
                    run_chunk(p + b, e - b, parts[pi].lo, parts[pi].hi);
                }
            });
            lo = parts[0].lo;
            hi = parts[0].hi;
            for (int64_t pi = 1; pi < n_parts; ++pi) {
                if (std::isnan(parts[pi].lo) || parts[pi].lo < lo) lo = parts[pi].lo;
                if (std::isnan(parts[pi].hi) || parts[pi].hi > hi) hi = parts[pi].hi;
            }
        }
        const std::vector<int64_t> out_shape =
            keepdim ? std::vector<int64_t>(static_cast<size_t>(self.dim()), 1)
                    : std::vector<int64_t>{};
        return {make_scalar_reduce_tensor_f32(lo, out_shape),
                make_scalar_reduce_tensor_f32(hi, out_shape)};
    }
    std::vector<int64_t> resolved = dim_in;
    if (resolved.empty()) {
        for (int64_t i = 0; i < self.dim(); ++i) resolved.push_back(i);
    }
    return {amin_cpu(self, resolved, keepdim),
            amax_cpu(self, resolved, keepdim)};
}

std::tuple<Tensor, Tensor> aminmax_all_cpu(const Tensor& self) {
    return aminmax_cpu(self, {}, false);
}

std::tuple<Tensor, Tensor> aminmax_dim_cpu(const Tensor& self, int64_t dim,
                                           bool keepdim) {
    return aminmax_cpu(self, {dim}, keepdim);
}

#if defined(TP_REDUCE_CPU_X86_AVX2)
inline bool reduce_has_avx2() {
    static const bool supported = __builtin_cpu_supports("avx2");
    return supported;
}

inline bool reduce_has_avx2_fma() {
    static const bool supported =
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return supported;
}

inline bool reduce_has_avx512f() {
    static const bool supported = __builtin_cpu_supports("avx512f");
    return supported;
}

inline bool reduce_has_avx512bw() {
    static const bool supported =
        __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
    return supported;
}

__attribute__((target("avx512f"), always_inline))
static inline __m512 fast_exp_nonpos_f32_avx512(__m512 x) {
    // Degree-5 minimax exp(x) for x <= 0: x = n * ln(2) + r, |r| <= ln(2)/2.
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

    const __mmask16 underflow = _mm512_cmp_ps_mask(x, ln_min, _CMP_LT_OS);
    const __m512 xc = _mm512_max_ps(x, ln_min);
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

__attribute__((target("avx512f"), noinline))
static void logsumexp_lastdim_f32_avx512_range(
        const float* __restrict__ src, float* __restrict__ dst,
        int64_t begin, int64_t end, int64_t D) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (int64_t r = begin; r < end; ++r) {
        const float* row = src + r * D;
        __m512 vmax0 = _mm512_set1_ps(neg_inf);
        __m512 vmax1 = vmax0;
        __mmask16 nan_mask = 0;
        int64_t j = 0;
        for (; j + 32 <= D; j += 32) {
            const __m512 v0 = _mm512_loadu_ps(row + j);
            const __m512 v1 = _mm512_loadu_ps(row + j + 16);
            nan_mask = static_cast<__mmask16>(
                nan_mask | _mm512_cmp_ps_mask(v0, v0, _CMP_UNORD_Q) |
                _mm512_cmp_ps_mask(v1, v1, _CMP_UNORD_Q));
            vmax0 = _mm512_max_ps(vmax0, v0);
            vmax1 = _mm512_max_ps(vmax1, v1);
        }
        __m512 vmax = _mm512_max_ps(vmax0, vmax1);
        for (; j + 16 <= D; j += 16) {
            const __m512 v = _mm512_loadu_ps(row + j);
            nan_mask = static_cast<__mmask16>(
                nan_mask | _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q));
            vmax = _mm512_max_ps(vmax, v);
        }
        bool has_nan = (nan_mask != 0);
        float mx = _mm512_reduce_max_ps(vmax);
        for (; j < D; ++j) {
            const float v = row[j];
            if (std::isnan(v)) has_nan = true;
            else if (v > mx) mx = v;
        }
        if (has_nan) {
            dst[r] = qnan;
            continue;
        }
        if (std::isinf(mx)) {
            dst[r] = mx;
            continue;
        }
        const __m512 vmx = _mm512_set1_ps(mx);
        __m512 vsum0 = _mm512_setzero_ps();
        __m512 vsum1 = _mm512_setzero_ps();
        j = 0;
        for (; j + 32 <= D; j += 32) {
            const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(row + j), vmx);
            const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(row + j + 16), vmx);
            vsum0 = _mm512_add_ps(vsum0, fast_exp_nonpos_f32_avx512(d0));
            vsum1 = _mm512_add_ps(vsum1, fast_exp_nonpos_f32_avx512(d1));
        }
        __m512 vsum = _mm512_add_ps(vsum0, vsum1);
        for (; j + 16 <= D; j += 16) {
            const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(row + j), vmx);
            vsum = _mm512_add_ps(vsum, fast_exp_nonpos_f32_avx512(d));
        }
        float sum = _mm512_reduce_add_ps(vsum);
        for (; j < D; ++j) {
            sum += std::exp(row[j] - mx);
        }
        dst[r] = mx + std::log(sum);
    }
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256 fast_exp_nonpos_f32_avx2(__m256 x) {
    // Degree-5 minimax exp(x) for x <= 0: x = n * ln(2) + r, |r| <= ln(2)/2.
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

    const __m256 underflow = _mm256_cmp_ps(x, ln_min, _CMP_LT_OS);
    const __m256 xc = _mm256_max_ps(x, ln_min);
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
void logsumexp_lastdim_f32_avx2_range(
        const float* __restrict__ src, float* __restrict__ dst,
        int64_t begin, int64_t end, int64_t D) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (int64_t r = begin; r < end; ++r) {
        const float* row = src + r * D;
        __m256 vmax0 = _mm256_set1_ps(neg_inf);
        __m256 vmax1 = vmax0;
        __m256 vnan = _mm256_setzero_ps();
        int64_t j = 0;
        for (; j + 16 <= D; j += 16) {
            const __m256 v0 = _mm256_loadu_ps(row + j);
            const __m256 v1 = _mm256_loadu_ps(row + j + 8);
            vnan = _mm256_or_ps(vnan, _mm256_cmp_ps(v0, v0, _CMP_UNORD_Q));
            vnan = _mm256_or_ps(vnan, _mm256_cmp_ps(v1, v1, _CMP_UNORD_Q));
            vmax0 = _mm256_max_ps(vmax0, v0);
            vmax1 = _mm256_max_ps(vmax1, v1);
        }
        __m256 vmax = _mm256_max_ps(vmax0, vmax1);
        for (; j + 8 <= D; j += 8) {
            const __m256 v = _mm256_loadu_ps(row + j);
            vnan = _mm256_or_ps(vnan, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
            vmax = _mm256_max_ps(vmax, v);
        }
        bool has_nan = (_mm256_movemask_ps(vnan) != 0);
        __m128 hi = _mm256_extractf128_ps(vmax, 1);
        __m128 lo = _mm256_castps256_ps128(vmax);
        __m128 m4 = _mm_max_ps(lo, hi);
        __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
        float mx = _mm_cvtss_f32(m1);
        for (; j < D; ++j) {
            const float v = row[j];
            if (std::isnan(v)) has_nan = true;
            else if (v > mx) mx = v;
        }
        if (has_nan) {
            dst[r] = qnan;
            continue;
        }
        if (std::isinf(mx)) {
            dst[r] = mx;
            continue;
        }
        const __m256 vmx = _mm256_set1_ps(mx);
        __m256 vsum0 = _mm256_setzero_ps();
        __m256 vsum1 = _mm256_setzero_ps();
        j = 0;
        for (; j + 16 <= D; j += 16) {
            const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(row + j), vmx);
            const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(row + j + 8), vmx);
            vsum0 = _mm256_add_ps(vsum0, fast_exp_nonpos_f32_avx2(d0));
            vsum1 = _mm256_add_ps(vsum1, fast_exp_nonpos_f32_avx2(d1));
        }
        __m256 vsum = _mm256_add_ps(vsum0, vsum1);
        for (; j + 8 <= D; j += 8) {
            const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(row + j), vmx);
            vsum = _mm256_add_ps(vsum, fast_exp_nonpos_f32_avx2(d));
        }
        __m128 sh = _mm256_extractf128_ps(vsum, 1);
        __m128 sl = _mm256_castps256_ps128(vsum);
        __m128 s4 = _mm_add_ps(sl, sh);
        __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        float sum = _mm_cvtss_f32(s1);
        for (; j < D; ++j) {
            sum += std::exp(row[j] - mx);
        }
        dst[r] = mx + std::log(sum);
    }
}
#endif

#if defined(TP_REDUCE_CPU_ARM64_NEON)
static inline float32x4_t fast_exp_nonpos_f32_neon(float32x4_t x) {
    // Degree-5 minimax exp(x) for x <= 0: x = n * ln(2) + r, |r| <= ln(2)/2.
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
    const float32x4_t xc = vmaxnmq_f32(x, ln_min);
    const float32x4_t fx = vrndmq_f32(vfmaq_f32(half, xc, log2e));
    const float32x4_t r = vfmsq_f32(xc, fx, ln2);
    float32x4_t poly = vfmaq_f32(c4, r, c5);
    poly = vfmaq_f32(c3, r, poly);
    poly = vfmaq_f32(c2, r, poly);
    poly = vfmaq_f32(c1, r, poly);
    poly = vfmaq_f32(one, r, poly);
    const int32x4_t exp_i = vshlq_n_s32(
        vaddq_s32(vcvtnq_s32_f32(vsubq_f32(fx, one)), bias), 23);
    const float32x4_t scale = vbslq_f32(underflow, zero, vreinterpretq_f32_s32(exp_i));
    return vmulq_f32(vmulq_f32(poly, scale), two);
}

static void logsumexp_lastdim_f32_neon_range(
        const float* __restrict__ src, float* __restrict__ dst,
        int64_t begin, int64_t end, int64_t D) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (int64_t r = begin; r < end; ++r) {
        const float* row = src + r * D;
        float32x4_t vmax0 = vdupq_n_f32(neg_inf);
        float32x4_t vmax1 = vmax0;
        float32x4_t vmax2 = vmax0;
        float32x4_t vmax3 = vmax0;
        int64_t j = 0;
        // ARMv8 vmaxq_f32 / vmaxvq_f32 propagate NaN natively.
        for (; j + 16 <= D; j += 16) {
            vmax0 = vmaxq_f32(vmax0, vld1q_f32(row + j));
            vmax1 = vmaxq_f32(vmax1, vld1q_f32(row + j + 4));
            vmax2 = vmaxq_f32(vmax2, vld1q_f32(row + j + 8));
            vmax3 = vmaxq_f32(vmax3, vld1q_f32(row + j + 12));
        }
        float32x4_t vmax = vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3));
        for (; j + 4 <= D; j += 4) {
            vmax = vmaxq_f32(vmax, vld1q_f32(row + j));
        }
        float mx = vmaxvq_f32(vmax);
        for (; j < D; ++j) {
            const float v = row[j];
            if (std::isnan(v)) {
                mx = qnan;
                break;
            }
            if (!std::isnan(mx) && v > mx) mx = v;
        }
        if (std::isnan(mx)) {
            dst[r] = qnan;
            continue;
        }
        if (std::isinf(mx)) {
            dst[r] = mx;
            continue;
        }
        const float32x4_t vmx = vdupq_n_f32(mx);
        float32x4_t vsum0 = vdupq_n_f32(0.0f);
        float32x4_t vsum1 = vsum0;
        float32x4_t vsum2 = vsum0;
        float32x4_t vsum3 = vsum0;
        j = 0;
        for (; j + 16 <= D; j += 16) {
            vsum0 = vaddq_f32(vsum0, fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(row + j), vmx)));
            vsum1 = vaddq_f32(vsum1, fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(row + j + 4), vmx)));
            vsum2 = vaddq_f32(vsum2, fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(row + j + 8), vmx)));
            vsum3 = vaddq_f32(vsum3, fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(row + j + 12), vmx)));
        }
        float32x4_t vsum = vaddq_f32(vaddq_f32(vsum0, vsum1), vaddq_f32(vsum2, vsum3));
        for (; j + 4 <= D; j += 4) {
            vsum = vaddq_f32(vsum, fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(row + j), vmx)));
        }
        float sum = vaddvq_f32(vsum);
        for (; j < D; ++j) {
            sum += std::exp(row[j] - mx);
        }
        dst[r] = mx + std::log(sum);
    }
}
#endif

// Every listed dimension is reduced in one pass; an empty list reduces them
// all.  Integer and boolean inputs answer in the default floating type.
Tensor logsumexp_cpu(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
    const bool integral = isIntegralType(self.dtype(), true);
    const bool complex_input = isComplexType(self.dtype());
    if (!isFloatingType(self.dtype()) && !integral && !complex_input)
        TP_THROW(RuntimeError, "logsumexp(): Expected floating point type, got ",
                 scalarTypeName(self.dtype()));
    const DType out_dtype = integral ? globalContext().defaultDType() : self.dtype();
    const int64_t nd = self.dim();
    std::vector<int64_t> dims;
    std::vector<bool> seen(static_cast<size_t>(std::max<int64_t>(nd, 1)), false);
    for (int64_t d : dim) {
        const int64_t wrapped = wrap_dim(d, std::max<int64_t>(nd, 1));
        TP_CHECK(!seen[static_cast<size_t>(wrapped)], "logsumexp(): dim ", wrapped,
                 " appears multiple times in the list of dims");
        seen[static_cast<size_t>(wrapped)] = true;
        dims.push_back(wrapped);
    }
    if (nd == 0) {
        // A zero-dim tensor reduces along dim 0 or -1 as one value along one
        // axis, and one value is its own log-sum-exp.
        return self.to(out_dtype).clone();
    }
    if (dims.empty()) {
        for (int64_t i = 0; i < nd; ++i) dims.push_back(i);
    }
#if defined(TP_REDUCE_CPU_X86_AVX2) || defined(TP_REDUCE_CPU_ARM64_NEON)
    if (self.dtype() == DType::Float32 && dims.size() == 1 &&
        dims[0] == nd - 1 && self.is_contiguous() && self.numel() > 0) {
#if defined(TP_REDUCE_CPU_X86_AVX2)
        const bool use_avx512 = reduce_has_avx512f();
        const bool use_avx2 = !use_avx512 && reduce_has_avx2_fma();
        if (use_avx512 || use_avx2) {
            const int64_t D = self.size(nd - 1);
            const int64_t outer = self.numel() / D;
            std::vector<int64_t> out_shape;
            out_shape.reserve(static_cast<size_t>(nd));
            for (int64_t i = 0; i < nd - 1; ++i) out_shape.push_back(self.size(i));
            if (keepdim) out_shape.push_back(1);
            Tensor out = Tensor::empty(out_shape, DType::Float32, self.device());
            const float* src_ptr = self.data_ptr<float>();
            float* dst_ptr = out.data_ptr<float>();
            const int64_t grain = std::max<int64_t>(1, 8192 / std::max<int64_t>(1, D));
            parallel_for(0, outer, grain, [&](int64_t begin, int64_t end) {
                if (use_avx512) {
                    logsumexp_lastdim_f32_avx512_range(src_ptr, dst_ptr, begin, end, D);
                } else {
                    logsumexp_lastdim_f32_avx2_range(src_ptr, dst_ptr, begin, end, D);
                }
            });
            return out;
        }
#elif defined(TP_REDUCE_CPU_ARM64_NEON)
        const int64_t D = self.size(nd - 1);
        const int64_t outer = self.numel() / D;
        std::vector<int64_t> out_shape;
        out_shape.reserve(static_cast<size_t>(nd));
        for (int64_t i = 0; i < nd - 1; ++i) out_shape.push_back(self.size(i));
        if (keepdim) out_shape.push_back(1);
        Tensor out = Tensor::empty(out_shape, DType::Float32, self.device());
        const float* src_ptr = self.data_ptr<float>();
        float* dst_ptr = out.data_ptr<float>();
        const int64_t grain = std::max<int64_t>(1, 8192 / std::max<int64_t>(1, D));
        parallel_for(0, outer, grain, [&](int64_t begin, int64_t end) {
            logsumexp_lastdim_f32_neon_range(src_ptr, dst_ptr, begin, end, D);
        });
        return out;
#endif
    }
#endif
    // The answer is built the way the reference runtime builds it: the
    // maximum over the reduced axes, the exponentials of the difference to
    // it, their sum, and the logarithm of that sum.  Every step is one of
    // the vectorized kernels, where a single walk over the values with a
    // running state would have to touch them one at a time.
    Tensor x = self;
    if (isReducedFloatingType(x.dtype())) {
        // A narrow input is walked at single precision.
        x = x.to(DType::Float32);
    } else if (integral) {
        x = x.to(out_dtype);
    }
    if (x.numel() == 0) {
        Tensor sums = sum_dim_stub(DeviceType::CPU, x.exp(), dims, keepdim, out_dtype);
        return sums.log();
    }
    // A complex maximum is taken over the real parts so that the shift stays
    // a real scalar and the exponential is evaluated around that axis.
    Tensor maxes = complex_input
        ? amax_cpu(ops::real(x), dims, /*keepdim=*/true)
        : amax_cpu(x, dims, /*keepdim=*/true);
    // An infinite maximum would make every exponential overflow, so it is
    // set to zero; the sum then carries the infinity on its own.
    const double infinity = std::numeric_limits<double>::infinity();
    Tensor safe = maxes.masked_fill(maxes.abs().eq(Scalar(infinity)),
                                    Scalar(0.0));
    Tensor shifted = x.sub(safe);
    shifted.exp_();
    Tensor sums = sum_dim_stub(DeviceType::CPU, shifted, dims, keepdim, out_dtype);
    Tensor result = sums.log_();
    if (keepdim) {
        result = result.add(safe);
    } else {
        // The maximum is squeezed axis by axis, from the last one back, so
        // that the axis numbers of the ones before it stay valid.
        std::vector<int64_t> descending(dims);
        std::sort(descending.rbegin(), descending.rend());
        Tensor flat = safe;
        for (int64_t d : descending) flat = flat.squeeze(d);
        result = result.add(flat);
    }
    return result.to(out_dtype);
}

Tensor nansum_cpu(const Tensor& self, const std::vector<int64_t>& dim_in,
                  bool keepdim) {
    if (isComplexType(self.dtype())) {
        TP_THROW(RuntimeError, "nansum on CPU does not support complex inputs");
    }
    const int64_t nd = self.dim();
    const DType out_dt = isFloatingType(self.dtype()) ? self.dtype() : DType::Int64;
    std::vector<int64_t> dim = dim_in;
    if (dim.empty()) {
        for (int64_t i = 0; i < nd; ++i) dim.push_back(i);
    }
    for (int64_t& d : dim) d = wrap_dim(d, std::max<int64_t>(nd, 1));

    // Contiguous float rows go to the vector team: one masked pass when the
    // fold collapses to a single value, otherwise the NaN lanes are zeroed
    // and the plain reduction's row plans carry the rest.
    bool handled = false;
    Tensor out = nansum_dim_stub(DeviceType::CPU, self, dim, keepdim, out_dt,
                                 &handled);
    if (handled) {
        return out;
    }
    return reduce_dims_impl<double>(
        self, dim, keepdim, out_dt, 0.0,
        [](double acc, double value) {
            return (value != value) ? acc : acc + value;
        },
        [](double acc) { return acc; });
}

std::tuple<Tensor, Tensor> cummax_cpu(const Tensor& self, int64_t dim) {
    const int64_t nd = self.dim();
    dim = wrap_scan_dim(dim, nd);
    Tensor sc = self.contiguous();
    Tensor vals = Tensor::empty(static_cast<std::vector<int64_t>>(sc.shape()),
                                sc.dtype(), sc.device());
    Tensor idxs = Tensor::empty(static_cast<std::vector<int64_t>>(sc.shape()),
                                DType::Int64, sc.device());
    if (nd == 0) {
        vals.copy_(sc);
        idxs.fill_(Scalar(0));
        return {vals, idxs};
    }
    const int64_t d_size = sc.size(dim);
    if (d_size == 0 || sc.numel() == 0) return {vals, idxs};
    int64_t outer = 1;
    int64_t inner = 1;
    outer_inner(static_cast<std::vector<int64_t>>(sc.shape()), dim, outer, inner);
#define TP_CUMMAX_CASE(ctype, name_) \
    case DType::name_: { \
        const ctype* sp = sc.data_ptr<ctype>(); \
        ctype* vp = vals.data_ptr<ctype>(); \
        int64_t* ip = idxs.data_ptr<int64_t>(); \
        /* A column at a time reads and writes one line per element and    \
           revisits those lines once per column.  A block of columns that   \
           fills a line advances every lane of it together, so each line of \
           the scanned axis is read and written once. */ \
        constexpr int64_t kLanes = std::max<int64_t>(1, 64 / static_cast<int64_t>(sizeof(ctype))); \
        if (inner >= kLanes) { \
            const int64_t col_blocks = (inner + kLanes - 1) / kLanes; \
            const int64_t block_grain = std::max<int64_t>(1, GRAIN_SIZE / d_size); \
            parallel_for(0, outer * col_blocks, block_grain, [&](int64_t b, int64_t e) { \
                for (int64_t flat = b; flat < e; ++flat) { \
                    const int64_t o = flat / col_blocks; \
                    const int64_t c0 = (flat - o * col_blocks) * kLanes; \
                    const int64_t cols = std::min(kLanes, inner - c0); \
                    const ctype* base = sp + o * d_size * inner + c0; \
                    ctype* vbase = vp + o * d_size * inner + c0; \
                    int64_t* ibase = ip + o * d_size * inner + c0; \
                    if (cols == kLanes) { \
                        ctype best[kLanes]; \
                        int64_t best_i[kLanes]; \
                        for (int64_t c = 0; c < kLanes; ++c) { \
                            best[c] = base[c]; \
                            best_i[c] = 0; \
                            vbase[c] = best[c]; \
                            ibase[c] = 0; \
                        } \
                        for (int64_t j = 1; j < d_size; ++j) { \
                            const ctype* row = base + j * inner; \
                            ctype* vrow = vbase + j * inner; \
                            int64_t* irow = ibase + j * inner; \
                            for (int64_t c = 0; c < kLanes; ++c) { \
                                const ctype current = row[c]; \
                                if (current != current || \
                                    (best[c] == best[c] && current >= best[c])) { \
                                    best[c] = current; \
                                    best_i[c] = j; \
                                } \
                                vrow[c] = best[c]; \
                                irow[c] = best_i[c]; \
                            } \
                        } \
                    } else { \
                        for (int64_t c = 0; c < cols; ++c) { \
                            const ctype* src = base + c; \
                            ctype* dst = vbase + c; \
                            int64_t* out_i = ibase + c; \
                            ctype best = src[0]; \
                            int64_t best_i = 0; \
                            dst[0] = best; out_i[0] = 0; \
                            for (int64_t j = 1; j < d_size; ++j) { \
                                const ctype current = src[j * inner]; \
                                if (current != current || \
                                    (best == best && current >= best)) { \
                                    best = current; best_i = j; \
                                } \
                                dst[j * inner] = best; out_i[j * inner] = best_i; \
                            } \
                        } \
                    } \
                } \
            }); \
            break; \
        } \
        const int64_t slice_grain = \
            std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(d_size, 1)); \
        parallel_for(0, outer * inner, slice_grain, [&](int64_t b, int64_t e) { \
            for (int64_t si = b; si < e; ++si) { \
                const int64_t o = si / inner, in2 = si % inner; \
                const ctype* src = sp + o * d_size * inner + in2; \
                ctype* dst = vp + o * d_size * inner + in2; \
                int64_t* out_i = ip + o * d_size * inner + in2; \
                ctype best = src[0]; \
                int64_t best_i = 0; \
                dst[0] = best; out_i[0] = 0; \
                for (int64_t j = 1; j < d_size; ++j) { \
                    const ctype current = src[j * inner]; \
                    if (current != current || (best == best && current >= best)) { \
                        best = current; best_i = j; \
                    } \
                    dst[j * inner] = best; out_i[j * inner] = best_i; \
                } \
            } \
        }); \
        break; \
    }
    switch (sc.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_CUMMAX_CASE)
        default: TP_THROW(TypeError, "cummax: unsupported dtype");
    }
#undef TP_CUMMAX_CASE
    return {vals, idxs};
}

std::tuple<Tensor, Tensor> cummin_cpu(const Tensor& self, int64_t dim) {
    const int64_t nd = self.dim();
    dim = wrap_scan_dim(dim, nd);
    Tensor sc = self.contiguous();
    Tensor vals = Tensor::empty(static_cast<std::vector<int64_t>>(sc.shape()),
                                sc.dtype(), sc.device());
    Tensor idxs = Tensor::empty(static_cast<std::vector<int64_t>>(sc.shape()),
                                DType::Int64, sc.device());
    if (nd == 0) {
        vals.copy_(sc);
        idxs.fill_(Scalar(0));
        return {vals, idxs};
    }
    const int64_t d_size = sc.size(dim);
    if (d_size == 0 || sc.numel() == 0) return {vals, idxs};
    int64_t outer = 1;
    int64_t inner = 1;
    outer_inner(static_cast<std::vector<int64_t>>(sc.shape()), dim, outer, inner);
#define TP_CUMMIN_CASE(ctype, name_) \
    case DType::name_: { \
        const ctype* sp = sc.data_ptr<ctype>(); \
        ctype* vp = vals.data_ptr<ctype>(); \
        int64_t* ip = idxs.data_ptr<int64_t>(); \
        /* A column at a time reads and writes one line per element and    \
           revisits those lines once per column.  A block of columns that   \
           fills a line advances every lane of it together, so each line of \
           the scanned axis is read and written once. */ \
        constexpr int64_t kLanes = std::max<int64_t>(1, 64 / static_cast<int64_t>(sizeof(ctype))); \
        if (inner >= kLanes) { \
            const int64_t col_blocks = (inner + kLanes - 1) / kLanes; \
            const int64_t block_grain = std::max<int64_t>(1, GRAIN_SIZE / d_size); \
            parallel_for(0, outer * col_blocks, block_grain, [&](int64_t b, int64_t e) { \
                for (int64_t flat = b; flat < e; ++flat) { \
                    const int64_t o = flat / col_blocks; \
                    const int64_t c0 = (flat - o * col_blocks) * kLanes; \
                    const int64_t cols = std::min(kLanes, inner - c0); \
                    const ctype* base = sp + o * d_size * inner + c0; \
                    ctype* vbase = vp + o * d_size * inner + c0; \
                    int64_t* ibase = ip + o * d_size * inner + c0; \
                    if (cols == kLanes) { \
                        ctype best[kLanes]; \
                        int64_t best_i[kLanes]; \
                        for (int64_t c = 0; c < kLanes; ++c) { \
                            best[c] = base[c]; \
                            best_i[c] = 0; \
                            vbase[c] = best[c]; \
                            ibase[c] = 0; \
                        } \
                        for (int64_t j = 1; j < d_size; ++j) { \
                            const ctype* row = base + j * inner; \
                            ctype* vrow = vbase + j * inner; \
                            int64_t* irow = ibase + j * inner; \
                            for (int64_t c = 0; c < kLanes; ++c) { \
                                const ctype current = row[c]; \
                                if (current != current || \
                                    (best[c] == best[c] && current <= best[c])) { \
                                    best[c] = current; \
                                    best_i[c] = j; \
                                } \
                                vrow[c] = best[c]; \
                                irow[c] = best_i[c]; \
                            } \
                        } \
                    } else { \
                        for (int64_t c = 0; c < cols; ++c) { \
                            const ctype* src = base + c; \
                            ctype* dst = vbase + c; \
                            int64_t* out_i = ibase + c; \
                            ctype best = src[0]; \
                            int64_t best_i = 0; \
                            dst[0] = best; out_i[0] = 0; \
                            for (int64_t j = 1; j < d_size; ++j) { \
                                const ctype current = src[j * inner]; \
                                if (current != current || \
                                    (best == best && current <= best)) { \
                                    best = current; best_i = j; \
                                } \
                                dst[j * inner] = best; out_i[j * inner] = best_i; \
                            } \
                        } \
                    } \
                } \
            }); \
            break; \
        } \
        const int64_t slice_grain = \
            std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(d_size, 1)); \
        parallel_for(0, outer * inner, slice_grain, [&](int64_t b, int64_t e) { \
            for (int64_t si = b; si < e; ++si) { \
                const int64_t o = si / inner, in2 = si % inner; \
                const ctype* src = sp + o * d_size * inner + in2; \
                ctype* dst = vp + o * d_size * inner + in2; \
                int64_t* out_i = ip + o * d_size * inner + in2; \
                ctype best = src[0]; \
                int64_t best_i = 0; \
                dst[0] = best; out_i[0] = 0; \
                for (int64_t j = 1; j < d_size; ++j) { \
                    const ctype current = src[j * inner]; \
                    if (current != current || (best == best && current <= best)) { \
                        best = current; best_i = j; \
                    } \
                    dst[j * inner] = best; out_i[j * inner] = best_i; \
                } \
            } \
        }); \
        break; \
    }
    switch (sc.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_CUMMIN_CASE)
        default: TP_THROW(TypeError, "cummin: unsupported dtype");
    }
#undef TP_CUMMIN_CASE
    return {vals, idxs};
}

std::tuple<Tensor, Tensor> std_mean_cpu(const Tensor& self,
                                        const std::vector<int64_t>& dim,
                                        bool unbiased, bool keepdim) {
    auto vr_mean = var_mean_stub(
        DeviceType::CPU, self, dim, unbiased ? int64_t(1) : int64_t(0),
        keepdim);
    return {vr_mean.first.sqrt(), vr_mean.second};
}

std::tuple<Tensor, Tensor> var_mean_cpu(const Tensor& self,
                                        const std::vector<int64_t>& dim,
                                        bool unbiased, bool keepdim) {
    return var_mean_stub(
        DeviceType::CPU, self, dim, unbiased ? int64_t(1) : int64_t(0),
        keepdim);
}

Tensor nanmedian_cpu(const Tensor& self) {
    const bool floating = isFloatingType(self.dtype());
    const DType out_dtype = floating ? self.dtype() : DType::Int64;
    Tensor flat = self.reshape({self.numel()});
    Scalar picked;
    // Filter and select in the operand's own width: widening to double
    // doubles the memory traffic and the comparisons for nothing.
    if (floating && self.dtype() == DType::Float32) {
        std::vector<float> values;
        values.reserve(flat.numel());
        const float* data = flat.contiguous().data_ptr<float>();
        for (int64_t i = 0; i < flat.numel(); ++i) {
            if (!(data[i] != data[i])) values.push_back(data[i]);
        }
        if (values.empty()) {
            return Tensor::zeros({}, out_dtype, self.device())
                .fill_(Scalar(std::numeric_limits<float>::quiet_NaN()));
        }
        const auto middle =
            values.begin() + static_cast<std::ptrdiff_t>((values.size() - 1) / 2);
        std::nth_element(values.begin(), middle, values.end());
        picked = Scalar(*middle);
    } else if (floating) {
        Tensor wide = self.to(DType::Float64).reshape({self.numel()});
        std::vector<double> values;
        values.reserve(wide.numel());
        const double* data = wide.data_ptr<double>();
        for (int64_t i = 0; i < wide.numel(); ++i) {
            if (!(data[i] != data[i])) values.push_back(data[i]);
        }
        if (values.empty()) {
            return Tensor::zeros({}, out_dtype, self.device())
                .fill_(Scalar(std::numeric_limits<double>::quiet_NaN()));
        }
        const auto middle =
            values.begin() + static_cast<std::ptrdiff_t>((values.size() - 1) / 2);
        std::nth_element(values.begin(), middle, values.end());
        picked = Scalar(*middle);
    } else {
        // The whole-number reading is 64 bits wide whatever the operand is, so
        // the elements are widened before they are read; reading the buffer
        // through an int64 pointer would step over several narrow elements at
        // a time and run past the end.
        Tensor wide = self.to(DType::Int64).reshape({self.numel()});
        std::vector<int64_t> values(static_cast<size_t>(wide.numel()));
        if (!values.empty()) {
            const int64_t* data = wide.data_ptr<int64_t>();
            std::copy(data, data + values.size(), values.begin());
        }
        if (values.empty()) {
            return Tensor::zeros({}, out_dtype, self.device())
                .fill_(Scalar(std::numeric_limits<int64_t>::min()));
        }
        const auto middle =
            values.begin() + static_cast<std::ptrdiff_t>((values.size() - 1) / 2);
        std::nth_element(values.begin(), middle, values.end());
        picked = Scalar(*middle);
    }
    return Tensor::zeros({}, out_dtype, self.device()).fill_(picked);
}

std::tuple<Tensor, Tensor> nanmedian_dim_cpu(const Tensor& self, int64_t dim,
                                             bool keepdim) {
    const int64_t nd = self.dim();
    TP_CHECK(nd > 0,
             "nanmedian(): expects a tensor with at least one dimension");
    dim = wrap_dim(dim, nd);
    TP_CHECK(isFloatingType(self.dtype()),
             "nanmedian(): only floating point dtypes are supported");
    Tensor sc = self.contiguous();
    const int64_t d_size = sc.size(dim);
    TP_CHECK(d_size > 0, "nanmedian(): Expected reduction dim ", dim,
             " to have non-zero size");
    int64_t outer = 1;
    int64_t inner = 1;
    outer_inner(static_cast<std::vector<int64_t>>(sc.shape()), dim, outer, inner);
    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < nd; ++i)
        out_shape.push_back(i == dim ? 1 : sc.size(i));
    if (!keepdim) out_shape.erase(out_shape.begin() + dim);
    Tensor values = Tensor::empty(out_shape, sc.dtype(), sc.device());
    Tensor indices = Tensor::empty(out_shape, DType::Int64, sc.device());

#define TP_NANMEDIAN_CASE(ctype, name_) \
    case DType::name_: { \
        const ctype* sp = sc.data_ptr<ctype>(); \
        ctype* vp = values.data_ptr<ctype>(); \
        int64_t* ip = indices.data_ptr<int64_t>(); \
        const int64_t slice_grain = \
            std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(d_size, 1)); \
        parallel_for(0, outer * inner, slice_grain, [&](int64_t b, int64_t e) { \
            std::vector<std::pair<ctype, int64_t>> buf( \
                static_cast<size_t>(std::max<int64_t>(d_size, 1))); \
            for (int64_t si = b; si < e; ++si) { \
                const int64_t o = si / inner, in2 = si % inner; \
                const ctype* src = sp + o * d_size * inner + in2; \
                int64_t valid = 0; \
                for (int64_t j = 0; j < d_size; ++j) { \
                    const ctype value = src[j * inner]; \
                    if (value != value) continue; \
                    buf[static_cast<size_t>(valid++)] = {value, j}; \
                } \
                const int64_t oi = keepdim ? si : (o * inner + in2); \
                if (valid == 0) { \
                    vp[oi] = std::numeric_limits<ctype>::quiet_NaN(); \
                    ip[oi] = 0; \
                    continue; \
                } \
                const int64_t middle = (valid - 1) / 2; \
                std::nth_element(buf.begin(), buf.begin() + middle, \
                                 buf.begin() + valid, \
                                 [](const auto& a, const auto& b) { \
                    if (a.first != b.first) return a.first < b.first; \
                    return a.second < b.second; \
                }); \
                vp[oi] = buf[static_cast<size_t>(middle)].first; \
                ip[oi] = buf[static_cast<size_t>(middle)].second; \
            } \
        }); \
        break; \
    }
    switch (sc.dtype()) {
        TP_NANMEDIAN_CASE(float, Float32)
        TP_NANMEDIAN_CASE(double, Float64)
        default: TP_THROW(TypeError, "nanmedian: unsupported dtype ",
                          toString(sc.dtype()));
    }
#undef TP_NANMEDIAN_CASE
    return {values, indices};
}

std::tuple<Tensor, Tensor> nanmedian_dim_values_cpu(
    const Tensor& self, int64_t dim, bool keepdim, Tensor& values,
    Tensor& indices) {
    auto result = nanmedian_dim_cpu(self, dim, keepdim);
    write_out(values, std::get<0>(result));
    write_out(indices, std::get<1>(result));
    return {values, indices};
}

std::tuple<Tensor, Tensor> median_dim_cpu(const Tensor& self, int64_t dim,
                                          bool keepdim);

std::tuple<Tensor, Tensor> median_dim_values_cpu(
    const Tensor& self, int64_t dim, bool keepdim, Tensor& values,
    Tensor& indices) {
    auto result = median_dim_cpu(self, dim, keepdim);
    write_out(values, std::get<0>(result));
    write_out(indices, std::get<1>(result));
    return {values, indices};
}

template <typename T>
inline bool summary_value_is_nan(T value) {
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
        return std::isnan(value);
    } else if constexpr (std::is_same_v<T, Half> ||
                         std::is_same_v<T, BFloat16>) {
        return std::isnan(static_cast<float>(value));
    } else {
        return false;
    }
}

// Two entries an ordered line may treat as one run.  A NaN is equal only to
// another NaN, so it never lengthens the run of the number it lands beside once
// ordered; reading this as "neither is less" would do exactly that, because
// every comparison with a NaN is false.
template <typename T>
inline bool summary_same_value(T lhs, T rhs) {
    const bool lhs_nan = summary_value_is_nan(lhs);
    const bool rhs_nan = summary_value_is_nan(rhs);
    if (lhs_nan || rhs_nan) return lhs_nan && rhs_nan;
    return lhs == rhs;
}

// Order for a run count: numbers ascending, then NaNs after every number with
// their input positions ascending, so a stretch of NaNs sits in one run.
template <typename T>
inline bool summary_value_less(
        const std::pair<T, int64_t>& lhs, const std::pair<T, int64_t>& rhs) {
    const bool lhs_nan = summary_value_is_nan(lhs.first);
    const bool rhs_nan = summary_value_is_nan(rhs.first);
    if (lhs_nan != rhs_nan) return !lhs_nan;
    if (lhs_nan) return lhs.second < rhs.second;
    if (!summary_same_value(lhs.first, rhs.first)) return lhs.first < rhs.first;
    return lhs.second < rhs.second;
}

constexpr size_t kMaxReduceTlsBytes = 1u << 20;  // 1 MiB cap per retained TLS buffer

template <typename T>
inline std::vector<T>& acquire_bounded_scratch(
        std::vector<T>& tl_buf, std::vector<T>& local_buf, int64_t need) {
    const size_t n = static_cast<size_t>(need);
    constexpr size_t kElemBytes = std::is_same_v<T, bool> ? size_t{1} : sizeof(T);
    if (n <= kMaxReduceTlsBytes / kElemBytes) {
        if (tl_buf.size() < n) {
            tl_buf.reserve(n);
            tl_buf.resize(n);
        }
        return tl_buf;
    }
    if (local_buf.size() < n) {
        local_buf.reserve(n);
        local_buf.resize(n);
    }
    return local_buf;
}

// Fast O(N) single-pass hash-table mode for non-NaN 32-bit/64-bit numeric slices.
// Uses <= 25% load factor (L1d-resident for d_size <= 1024) so empty-slot probes
// terminate on probe #0 ~87.5% of the time; aborts to sort fallback on NaN or
// pathological hash collisions.
template <typename T>
static bool mode_slice_hash(const T* src, int64_t d_size, int64_t inner,
                            T& out_val, int64_t& out_idx) {
    if (d_size < 16 || d_size > 8192) return false;
    using KeyT = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
    size_t cap = 64;
    while (cap < static_cast<size_t>(d_size) * 4u) cap <<= 1;
    static thread_local std::vector<uint16_t> tl_cnt;
    static thread_local std::vector<KeyT> tl_key;
    if (tl_cnt.size() < cap) {
        tl_cnt.reserve(cap);
        tl_cnt.resize(cap);
        tl_key.reserve(cap);
        tl_key.resize(cap);
    }
    uint16_t* cnt = tl_cnt.data();
    KeyT* key = tl_key.data();
    std::memset(cnt, 0, cap * sizeof(uint16_t));
    const size_t mask = cap - 1u;

    uint32_t best_count = 0;
    T best_val{};
    int64_t best_first = 0;
    for (int64_t j = 0; j < d_size; ++j) {
        const T v = (inner == 1) ? src[j] : src[j * inner];
        KeyT k;
        if constexpr (std::is_same_v<T, float>) {
            uint32_t bits;
            std::memcpy(&bits, &v, sizeof(bits));
            if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return false;
            k = (bits == 0x80000000u) ? 0u : bits;
        } else if constexpr (std::is_same_v<T, double>) {
            uint64_t bits;
            std::memcpy(&bits, &v, sizeof(bits));
            if ((bits & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL) return false;
            k = (bits == 0x8000000000000000ULL) ? 0ULL : bits;
        } else {
            k = static_cast<KeyT>(v);
        }
        size_t slot;
        if constexpr (sizeof(KeyT) == 4) {
            uint32_t h = (k ^ (k >> 16)) * 0x9e3779b1u;
            h ^= h >> 16;
            slot = static_cast<size_t>(h) & mask;
        } else {
            uint64_t h = (k ^ (k >> 33)) * 0xff51afd7ed558ccdULL;
            h ^= h >> 33;
            slot = static_cast<size_t>(h) & mask;
        }
        uint32_t probes = 0;
        while (cnt[slot] != 0 && key[slot] != k) {
            slot = (slot + 1u) & mask;
            if (++probes > 64u) return false;
        }
        const uint32_t c = static_cast<uint32_t>(++cnt[slot]);
        if (c == 1u) {
            key[slot] = k;
        }
        if (c > best_count || (c == best_count && v < best_val)) {
            best_count = c;
            best_val = v;
            best_first = j;
        }
    }
    if (best_count == 1u) {
        out_val = best_val;
        out_idx = best_first;
        return true;
    }
    for (int64_t j = 0; j < d_size; ++j) {
        const T v = (inner == 1) ? src[j] : src[j * inner];
        if (v == best_val) {
            out_val = v;
            out_idx = j;
            return true;
        }
    }
    return false;
}

template <typename T>
static void mode_slice_byte_hist(const T* src, int64_t d_size, int64_t inner,
                                 T& out_val, int64_t& out_idx) {
    if constexpr (std::is_same_v<T, bool>) {
        int64_t trues = 0;
        int64_t first_false = -1;
        int64_t first_true = -1;
        for (int64_t j = 0; j < d_size; ++j) {
            const bool v = (inner == 1) ? src[j] : src[j * inner];
            if (v) {
                ++trues;
                if (first_true < 0) first_true = j;
            } else {
                if (first_false < 0) first_false = j;
            }
        }
        const bool best_val = (trues > d_size - trues);
        out_val = best_val;
        out_idx = best_val ? first_true : first_false;
        return;
    }
    int64_t hist[256] = {};
    constexpr uint8_t kFlip = std::is_signed_v<T> ? 0x80u : 0x00u;
    for (int64_t j = 0; j < d_size; ++j) {
        const T v = (inner == 1) ? src[j] : src[j * inner];
        const uint8_t bucket = static_cast<uint8_t>(static_cast<uint8_t>(v) ^ kFlip);
        ++hist[bucket];
    }
    int64_t best_count = 0;
    int best_bucket = 0;
    for (int b = 0; b < 256; ++b) {
        if (hist[b] > best_count) {
            best_count = hist[b];
            best_bucket = b;
        }
    }
    const T best_val = static_cast<T>(static_cast<uint8_t>(best_bucket ^ kFlip));
    int64_t best_index = 0;
    for (int64_t j = 0; j < d_size; ++j) {
        const T v = (inner == 1) ? src[j] : src[j * inner];
        if (v == best_val) {
            best_index = j;
            break;
        }
    }
    out_val = best_val;
    out_idx = best_index;
}

std::tuple<Tensor, Tensor> mode_cpu(const Tensor& self, int64_t dim,
                                    bool keepdim) {
    const int64_t nd = self.dim();
    if (nd == 0) {
        if (dim != 0 && dim != -1) {
            TP_THROW(IndexError,
                     "Dimension out of range for scalar mode input: ", dim);
        }
        Tensor values = Tensor::empty({}, self.dtype(), self.device());
        Tensor indices = Tensor::zeros({}, DType::Int64, self.device());
        values.copy_(self);
        return {values, indices};
    }
    dim = wrap_dim(dim, nd);
    Tensor sc_owned;
    const Tensor& sc = self.is_contiguous() ? self : (sc_owned = self.contiguous());
    const int64_t d_size = sc.size(dim);
    if (d_size == 0) {
        TP_THROW(RuntimeError,
                 "mode(): Expected reduction dim ", dim,
                 " to have non-zero size");
    }
    int64_t outer = 1;
    int64_t inner = 1;
    outer_inner(static_cast<std::vector<int64_t>>(sc.shape()), dim, outer, inner);
    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < nd; ++i)
        out_shape.push_back(i == dim ? 1 : sc.size(i));
    if (!keepdim) out_shape.erase(out_shape.begin() + dim);
    Tensor values = Tensor::empty(out_shape, sc.dtype(), sc.device());
    Tensor indices = Tensor::empty(out_shape, DType::Int64, sc.device());
#define TP_MODE_CASE(ctype, name_) \
    case DType::name_: { \
        const ctype* sp = sc.data_ptr<ctype>(); \
        ctype* vp = values.data_ptr<ctype>(); \
        int64_t* ip = indices.data_ptr<int64_t>(); \
        const int64_t slice_grain = std::max<int64_t>( \
            1, GRAIN_SIZE / std::max<int64_t>(d_size * 4, 1)); \
        parallel_for(0, outer * inner, slice_grain, [&](int64_t b, int64_t e) { \
            using pair_t = std::pair<ctype, int64_t>; \
            static thread_local std::vector<pair_t> tl_buf; \
            static thread_local std::vector<ctype> tl_vbuf; \
            std::vector<pair_t> local_buf; \
            std::vector<ctype> local_vbuf; \
            for (int64_t si = b; si < e; ++si) { \
                const int64_t o = (inner == 1) ? si : (si / inner); \
                const int64_t in2 = (inner == 1) ? 0 : (si % inner); \
                const ctype* src = sp + o * d_size * inner + in2; \
                if (d_size == 1) { \
                    vp[si] = src[0]; \
                    ip[si] = 0; \
                    continue; \
                } \
                if constexpr (std::is_same_v<ctype, bool>) { \
                    ctype bv{}; \
                    int64_t bi = 0; \
                    mode_slice_byte_hist<ctype>(src, d_size, inner, bv, bi); \
                    vp[si] = bv; \
                    ip[si] = bi; \
                    continue; \
                } else if constexpr (std::is_same_v<ctype, uint8_t> || \
                                     std::is_same_v<ctype, int8_t>) { \
                    if (d_size >= 16) { \
                        ctype bv{}; \
                        int64_t bi = 0; \
                        mode_slice_byte_hist<ctype>(src, d_size, inner, bv, bi); \
                        vp[si] = bv; \
                        ip[si] = bi; \
                        continue; \
                    } \
                } else if constexpr (std::is_same_v<ctype, float> || \
                                     std::is_same_v<ctype, double> || \
                                     std::is_same_v<ctype, int32_t> || \
                                     std::is_same_v<ctype, uint32_t> || \
                                     std::is_same_v<ctype, int64_t> || \
                                     std::is_same_v<ctype, uint64_t>) { \
                    ctype bv{}; \
                    int64_t bi = 0; \
                    if (mode_slice_hash<ctype>(src, d_size, inner, bv, bi)) { \
                        vp[si] = bv; \
                        ip[si] = bi; \
                        continue; \
                    } \
                } \
                auto& vbuf = acquire_bounded_scratch(tl_vbuf, local_vbuf, d_size); \
                if (inner == 1) { \
                    std::copy_n(src, d_size, vbuf.begin()); \
                } else { \
                    for (int64_t j = 0; j < d_size; ++j) vbuf[j] = src[j * inner]; \
                } \
                bool has_nan = false; \
                for (int64_t j = 0; j < d_size; ++j) { \
                    if (summary_value_is_nan(vbuf[j])) { has_nan = true; break; } \
                } \
                ctype best_value{}; \
                int64_t best_index = 0; \
                if (!has_nan) { \
                    std::sort(vbuf.begin(), vbuf.begin() + d_size); \
                    int64_t best_count = 0, run = 0; \
                    for (int64_t j = 0; j < d_size; ++j) { \
                        run = (j > 0 && vbuf[j] == vbuf[j - 1]) ? run + 1 : 1; \
                        if (run > best_count) { best_count = run; best_value = vbuf[j]; } \
                    } \
                    best_index = -1; \
                    for (int64_t j = 0; j < d_size && best_index < 0; ++j) { \
                        if (src[j * inner] == best_value) best_index = j; \
                    } \
                } else { \
                    auto& buf = acquire_bounded_scratch(tl_buf, local_buf, d_size); \
                    for (int64_t j = 0; j < d_size; ++j) buf[j] = {vbuf[j], j}; \
                    std::sort(buf.begin(), buf.begin() + d_size, summary_value_less<ctype>); \
                    int64_t best_count = 0, run = 0; \
                    best_value = buf[0].first; best_index = buf[0].second; \
                    for (int64_t j = 0; j < d_size; ++j) { \
                        const bool same = j > 0 && \
                            summary_same_value(buf[j].first, buf[j - 1].first); \
                        run = same ? run + 1 : 1; \
                        if (run > best_count) { \
                            best_count = run; best_value = buf[j].first; best_index = buf[j].second; \
                        } \
                    } \
                } \
                vp[si] = best_value; ip[si] = best_index; \
            } \
        }); \
        break; \
    }
    switch (sc.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_MODE_CASE)
        default: TP_THROW(TypeError, "mode: unsupported dtype");
    }
#undef TP_MODE_CASE
    return {values, indices};
}

template <typename T>
struct KthValueLess {
    bool operator()(const std::pair<T, int64_t>& lhs,
                    const std::pair<T, int64_t>& rhs) const {
        const bool lhs_nan = summary_value_is_nan(lhs.first);
        const bool rhs_nan = summary_value_is_nan(rhs.first);
        if (lhs_nan != rhs_nan) return !lhs_nan;
        if (lhs_nan) return lhs.second < rhs.second;
        if (lhs.first != rhs.first) return lhs.first < rhs.first;
        return lhs.second < rhs.second;
    }
};

#if defined(TP_REDUCE_CPU_X86_AVX2)
__attribute__((target("avx512f"), noinline))
static bool kthvalue_small_k_f32_avx512(const float* src, int64_t d_size, int64_t k,
                                        float* top_v, int64_t* top_i) {
    float thresh = top_v[k - 1];
    __m512 vthresh = _mm512_set1_ps(thresh);
    int64_t j = k;
    for (; j + 16 <= d_size; j += 16) {
        const __m512 v = _mm512_loadu_ps(src + j);
        uint32_t bad = static_cast<uint32_t>(_mm512_cmp_ps_mask(v, vthresh, _CMP_NGE_UQ));
        if (__builtin_expect(bad != 0u, 0)) {
            while (bad != 0u) {
                const int lane = __builtin_ctz(bad);
                bad &= bad - 1u;
                const int64_t idx = j + lane;
                const float val = src[idx];
                if (std::isnan(val)) return false;
                if (val < thresh) {
                    int64_t pos = k - 1;
                    while (pos > 0 && val < top_v[pos - 1]) {
                        top_v[pos] = top_v[pos - 1];
                        top_i[pos] = top_i[pos - 1];
                        --pos;
                    }
                    top_v[pos] = val;
                    top_i[pos] = idx;
                    thresh = top_v[k - 1];
                }
            }
            vthresh = _mm512_set1_ps(thresh);
        }
    }
    for (; j < d_size; ++j) {
        const float val = src[j];
        if (__builtin_expect(!(val >= thresh), 0)) {
            if (std::isnan(val)) return false;
            int64_t pos = k - 1;
            while (pos > 0 && val < top_v[pos - 1]) {
                top_v[pos] = top_v[pos - 1];
                top_i[pos] = top_i[pos - 1];
                --pos;
            }
            top_v[pos] = val;
            top_i[pos] = j;
            thresh = top_v[k - 1];
        }
    }
    return true;
}

__attribute__((target("avx2"), noinline))
static bool kthvalue_small_k_f32_avx2(const float* src, int64_t d_size, int64_t k,
                                      float* top_v, int64_t* top_i) {
    float thresh = top_v[k - 1];
    __m256 vthresh = _mm256_set1_ps(thresh);
    int64_t j = k;
    for (; j + 8 <= d_size; j += 8) {
        const __m256 v = _mm256_loadu_ps(src + j);
        uint32_t bad = static_cast<uint32_t>(
            _mm256_movemask_ps(_mm256_cmp_ps(v, vthresh, _CMP_NGE_UQ)));
        if (__builtin_expect(bad != 0u, 0)) {
            while (bad != 0u) {
                const int lane = __builtin_ctz(bad);
                bad &= bad - 1u;
                const int64_t idx = j + lane;
                const float val = src[idx];
                if (std::isnan(val)) return false;
                if (val < thresh) {
                    int64_t pos = k - 1;
                    while (pos > 0 && val < top_v[pos - 1]) {
                        top_v[pos] = top_v[pos - 1];
                        top_i[pos] = top_i[pos - 1];
                        --pos;
                    }
                    top_v[pos] = val;
                    top_i[pos] = idx;
                    thresh = top_v[k - 1];
                }
            }
            vthresh = _mm256_set1_ps(thresh);
        }
    }
    for (; j < d_size; ++j) {
        const float val = src[j];
        if (__builtin_expect(!(val >= thresh), 0)) {
            if (std::isnan(val)) return false;
            int64_t pos = k - 1;
            while (pos > 0 && val < top_v[pos - 1]) {
                top_v[pos] = top_v[pos - 1];
                top_i[pos] = top_i[pos - 1];
                --pos;
            }
            top_v[pos] = val;
            top_i[pos] = j;
            thresh = top_v[k - 1];
        }
    }
    return true;
}
#endif

#if defined(TP_REDUCE_CPU_ARM64_NEON)
static bool kthvalue_small_k_f32_neon(const float* src, int64_t d_size, int64_t k,
                                      float* top_v, int64_t* top_i) {
    float thresh = top_v[k - 1];
    float32x4_t vthresh = vdupq_n_f32(thresh);
    int64_t j = k;
    for (; j + 8 <= d_size; j += 8) {
        const float32x4_t v0 = vld1q_f32(src + j);
        const float32x4_t v1 = vld1q_f32(src + j + 4);
        const uint32x4_t ok = vandq_u32(vcgeq_f32(v0, vthresh), vcgeq_f32(v1, vthresh));
        if (__builtin_expect(vminvq_u32(ok) == 0u, 0)) {
            for (int64_t lane = 0; lane < 8; ++lane) {
                const int64_t idx = j + lane;
                const float val = src[idx];
                if (__builtin_expect(!(val >= thresh), 0)) {
                    if (std::isnan(val)) return false;
                    int64_t pos = k - 1;
                    while (pos > 0 && val < top_v[pos - 1]) {
                        top_v[pos] = top_v[pos - 1];
                        top_i[pos] = top_i[pos - 1];
                        --pos;
                    }
                    top_v[pos] = val;
                    top_i[pos] = idx;
                    thresh = top_v[k - 1];
                }
            }
            vthresh = vdupq_n_f32(thresh);
        }
    }
    for (; j < d_size; ++j) {
        const float val = src[j];
        if (__builtin_expect(!(val >= thresh), 0)) {
            if (std::isnan(val)) return false;
            int64_t pos = k - 1;
            while (pos > 0 && val < top_v[pos - 1]) {
                top_v[pos] = top_v[pos - 1];
                top_i[pos] = top_i[pos - 1];
                --pos;
            }
            top_v[pos] = val;
            top_i[pos] = j;
            thresh = top_v[k - 1];
        }
    }
    return true;
}
#endif

template <typename T>
static bool kthvalue_small_k_fp(const T* src, int64_t d_size, int64_t inner,
                                int64_t k, T& out_val, int64_t& out_idx) {
    T top_v[8] = {};
    int64_t top_i[8] = {};
    for (int64_t j = 0; j < k; ++j) {
        const T val = (inner == 1) ? src[j] : src[j * inner];
        if (std::isnan(val)) return false;
        int64_t pos = j;
        while (pos > 0 && val < top_v[pos - 1]) {
            top_v[pos] = top_v[pos - 1];
            top_i[pos] = top_i[pos - 1];
            --pos;
        }
        top_v[pos] = val;
        top_i[pos] = j;
    }
    if constexpr (std::is_same_v<T, float>) {
        if (inner == 1) {
#if defined(TP_REDUCE_CPU_X86_AVX2)
            static const bool has_avx512 = reduce_has_avx512f();
            static const bool has_avx2 = reduce_has_avx2();
            if (has_avx512) {
                if (!kthvalue_small_k_f32_avx512(src, d_size, k, top_v, top_i)) return false;
                out_val = top_v[k - 1];
                out_idx = top_i[k - 1];
                return true;
            }
            if (has_avx2) {
                if (!kthvalue_small_k_f32_avx2(src, d_size, k, top_v, top_i)) return false;
                out_val = top_v[k - 1];
                out_idx = top_i[k - 1];
                return true;
            }
#elif defined(TP_REDUCE_CPU_ARM64_NEON)
            if (!kthvalue_small_k_f32_neon(src, d_size, k, top_v, top_i)) return false;
            out_val = top_v[k - 1];
            out_idx = top_i[k - 1];
            return true;
#endif
        }
    }
    T thresh = top_v[k - 1];
    for (int64_t j = k; j < d_size; ++j) {
        const T val = (inner == 1) ? src[j] : src[j * inner];
        if (__builtin_expect(!(val >= thresh), 0)) {
            if (std::isnan(val)) return false;
            int64_t pos = k - 1;
            while (pos > 0 && val < top_v[pos - 1]) {
                top_v[pos] = top_v[pos - 1];
                top_i[pos] = top_i[pos - 1];
                --pos;
            }
            top_v[pos] = val;
            top_i[pos] = j;
            thresh = top_v[k - 1];
        }
    }
    out_val = top_v[k - 1];
    out_idx = top_i[k - 1];
    return true;
}

// `nan_is_answer` decides what a slice holding a NaN reports: the k-th smallest
// element of the whole slice (kthvalue), or that NaN together with the position
// it occupies (median).  Both answers come out of the same walk, so the NaN
// search rides along with the copy that already runs and costs no extra pass.
std::tuple<Tensor, Tensor> kthvalue_dim_impl(const Tensor& self, int64_t k,
                                             int64_t dim, bool keepdim,
                                             bool nan_is_answer) {
    const int64_t nd = self.dim();
    if (nd == 0) {
        if (dim != 0 && dim != -1) {
            TP_THROW(IndexError,
                     "Dimension out of range for scalar kthvalue input: ", dim);
        }
        if (k != 1) {
            TP_THROW(RuntimeError,
                     "kthvalue(): selected number k out of range for dim 0");
        }
        Tensor values = Tensor::empty({}, self.dtype(), self.device());
        Tensor indices = Tensor::zeros({}, DType::Int64, self.device());
        values.copy_(self);
        return {values, indices};
    }
    dim = wrap_dim(dim, nd);
    Tensor sc_owned;
    const Tensor& sc = self.is_contiguous() ? self : (sc_owned = self.contiguous());
    const int64_t d_size = sc.size(dim);
    if (k < 1 || k > d_size)
        TP_THROW(RuntimeError, "kthvalue(): selected number k out of range for dim ", dim);
    int64_t outer = 1;
    int64_t inner = 1;
    outer_inner(static_cast<std::vector<int64_t>>(sc.shape()), dim, outer, inner);
    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < nd; ++i)
        out_shape.push_back(i == dim ? 1 : sc.size(i));
    if (!keepdim) out_shape.erase(out_shape.begin() + dim);
    Tensor values = Tensor::empty(out_shape, sc.dtype(), sc.device());
    Tensor indices = Tensor::empty(out_shape, DType::Int64, sc.device());
#define TP_KTH_CASE(ctype, name_) \
    case DType::name_: { \
        const ctype* sp = sc.data_ptr<ctype>(); \
        ctype* vp = values.data_ptr<ctype>(); \
        int64_t* ip = indices.data_ptr<int64_t>(); \
        const int64_t slice_grain = \
            std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(d_size, 1)); \
        parallel_for(0, outer * inner, slice_grain, [&](int64_t b, int64_t e) { \
            static thread_local std::vector<std::pair<ctype, int64_t>> tl_buf; \
            static thread_local std::vector<ctype> tl_vals; \
            std::vector<std::pair<ctype, int64_t>> local_buf; \
            std::vector<ctype> local_vals; \
            for (int64_t si = b; si < e; ++si) { \
                const int64_t o = (inner == 1) ? si : (si / inner); \
                const int64_t in2 = (inner == 1) ? 0 : (si % inner); \
                const ctype* src = sp + o * d_size * inner + in2; \
                const int64_t oi = keepdim ? si : (o * inner + in2); \
                int64_t first_nan = -1; \
                if constexpr (std::is_same_v<ctype, float> || std::is_same_v<ctype, double>) { \
                    if (k <= 8 && d_size >= 16) { \
                        ctype out_v{}; \
                        int64_t out_i = 0; \
                        if (kthvalue_small_k_fp<ctype>(src, d_size, inner, k, out_v, out_i)) { \
                            vp[oi] = out_v; \
                            ip[oi] = out_i; \
                            continue; \
                        } \
                    } \
                    auto& vals = acquire_bounded_scratch(tl_vals, local_vals, d_size); \
                    bool has_nan = false; \
                    for (int64_t j = 0; j < d_size; ++j) { \
                        const ctype v = src[j * inner]; \
                        vals[static_cast<size_t>(j)] = v; \
                        has_nan |= std::isnan(v); \
                    } \
                    if (has_nan && nan_is_answer) { \
                        first_nan = 0; \
                        while (!std::isnan(src[first_nan * inner])) ++first_nan; \
                        vp[oi] = std::numeric_limits<ctype>::quiet_NaN(); \
                        ip[oi] = first_nan; \
                        continue; \
                    } \
                    if (!has_nan) { \
                        std::nth_element(vals.begin(), vals.begin() + (k - 1), \
                                         vals.begin() + d_size); \
                        const ctype v = vals[static_cast<size_t>(k - 1)]; \
                        int64_t less = 0; \
                        for (int64_t j = 0; j < d_size; ++j) \
                            less += (src[j * inner] < v) ? 1 : 0; \
                        int64_t idx = 0; \
                        while (src[idx * inner] != v) ++idx; \
                        int64_t rank = (k - 1) - less; \
                        for (int64_t j = idx + 1; rank > 0 && j < d_size; ++j) { \
                            if (src[j * inner] == v && --rank == 0) idx = j; \
                        } \
                        vp[oi] = v; \
                        ip[oi] = idx; \
                        continue; \
                    } \
                } else if (nan_is_answer) { \
                    auto& buf = acquire_bounded_scratch(tl_buf, local_buf, d_size); \
                    for (int64_t j = 0; j < d_size; ++j) { \
                        const ctype v = src[j * inner]; \
                        buf[static_cast<size_t>(j)] = {v, j}; \
                        if (first_nan < 0 && summary_value_is_nan(v)) first_nan = j; \
                    } \
                    if (first_nan >= 0) { \
                        vp[oi] = std::numeric_limits<ctype>::quiet_NaN(); \
                        ip[oi] = first_nan; \
                        continue; \
                    } \
                } \
                auto& buf = acquire_bounded_scratch(tl_buf, local_buf, d_size); \
                for (int64_t j = 0; j < d_size; ++j) buf[j] = {src[j * inner], j}; \
                std::nth_element(buf.begin(), buf.begin() + (k - 1), \
                                 buf.begin() + d_size, KthValueLess<ctype>{}); \
                vp[oi] = buf[static_cast<size_t>(k - 1)].first; \
                ip[oi] = buf[static_cast<size_t>(k - 1)].second; \
            } \
        }); \
        break; \
    }
    switch (sc.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_KTH_CASE)
        default: TP_THROW(TypeError, "kthvalue: unsupported dtype");
    }
#undef TP_KTH_CASE
    return {values, indices};
}

std::tuple<Tensor, Tensor> kthvalue_cpu(const Tensor& self, int64_t k,
                                        int64_t dim, bool keepdim) {
    return kthvalue_dim_impl(self, k, dim, keepdim, /*nan_is_answer=*/false);
}

// The median asks the same order statistic, except that a slice holding a NaN
// reports that NaN rather than the value the non-NaN entries would put there.
std::tuple<Tensor, Tensor> median_dim_cpu(const Tensor& self, int64_t dim,
                                          bool keepdim) {
    const int64_t n = self.size(wrap_dim(dim, self.dim()));
    return kthvalue_dim_impl(self, (n + 1) / 2, dim, keepdim,
                             /*nan_is_answer=*/true);
}

template <typename scalar_t>
inline bool count_nonzero_value(const scalar_t& value) {
    if constexpr (is_complex_type_v<scalar_t>) {
        using component_t = typename is_complex_type<scalar_t>::value_type;
        const component_t zero(0);
        return value.real() != zero || value.imag() != zero;
    } else {
        return static_cast<bool>(value);
    }
}

#if defined(TP_REDUCE_CPU_X86_AVX2)
__attribute__((target("avx512f,popcnt"), noinline))
static int64_t count_nonzero_f32_avx512(const float* p, int64_t n) {
    const __m512 zero = _mm512_setzero_ps();
    int64_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const uint32_t m0 = static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(p + i), zero, _CMP_NEQ_UQ));
        const uint32_t m1 = static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(p + i + 16), zero, _CMP_NEQ_UQ));
        const uint32_t m2 = static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(p + i + 32), zero, _CMP_NEQ_UQ));
        const uint32_t m3 = static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(p + i + 48), zero, _CMP_NEQ_UQ));
        c0 += __builtin_popcount(m0);
        c1 += __builtin_popcount(m1);
        c2 += __builtin_popcount(m2);
        c3 += __builtin_popcount(m3);
    }
    int64_t cnt = c0 + c1 + c2 + c3;
    for (; i + 16 <= n; i += 16) {
        const uint32_t m = static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(p + i), zero, _CMP_NEQ_UQ));
        cnt += __builtin_popcount(m);
    }
    for (; i < n; ++i) cnt += (p[i] != 0.0f) ? 1 : 0;
    return cnt;
}

__attribute__((target("avx2"), noinline))
static int64_t count_nonzero_f32_avx2(const float* p, int64_t n) {
    const __m256 zero = _mm256_setzero_ps();
    int64_t total = 0;
    int64_t i = 0;
    constexpr int64_t kChunk = 1 << 24;
    while (i + 32 <= n) {
        const int64_t chunk_end = std::min(n, i + kChunk);
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        for (; i + 32 <= chunk_end; i += 32) {
            a0 = _mm256_sub_epi32(a0, _mm256_castps_si256(_mm256_cmp_ps(_mm256_loadu_ps(p + i), zero, _CMP_NEQ_UQ)));
            a1 = _mm256_sub_epi32(a1, _mm256_castps_si256(_mm256_cmp_ps(_mm256_loadu_ps(p + i + 8), zero, _CMP_NEQ_UQ)));
            a2 = _mm256_sub_epi32(a2, _mm256_castps_si256(_mm256_cmp_ps(_mm256_loadu_ps(p + i + 16), zero, _CMP_NEQ_UQ)));
            a3 = _mm256_sub_epi32(a3, _mm256_castps_si256(_mm256_cmp_ps(_mm256_loadu_ps(p + i + 24), zero, _CMP_NEQ_UQ)));
        }
        const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
        alignas(32) uint32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
        for (int k = 0; k < 8; ++k) total += static_cast<int64_t>(lanes[k]);
    }
    for (; i < n; ++i) total += (p[i] != 0.0f) ? 1 : 0;
    return total;
}

__attribute__((target("avx512f,popcnt"), noinline))
static int64_t count_nonzero_f64_avx512(const double* p, int64_t n) {
    const __m512d zero = _mm512_setzero_pd();
    int64_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const uint32_t m0 = static_cast<uint32_t>(_mm512_cmp_pd_mask(_mm512_loadu_pd(p + i), zero, _CMP_NEQ_UQ));
        const uint32_t m1 = static_cast<uint32_t>(_mm512_cmp_pd_mask(_mm512_loadu_pd(p + i + 8), zero, _CMP_NEQ_UQ));
        const uint32_t m2 = static_cast<uint32_t>(_mm512_cmp_pd_mask(_mm512_loadu_pd(p + i + 16), zero, _CMP_NEQ_UQ));
        const uint32_t m3 = static_cast<uint32_t>(_mm512_cmp_pd_mask(_mm512_loadu_pd(p + i + 24), zero, _CMP_NEQ_UQ));
        c0 += __builtin_popcount(m0);
        c1 += __builtin_popcount(m1);
        c2 += __builtin_popcount(m2);
        c3 += __builtin_popcount(m3);
    }
    int64_t cnt = c0 + c1 + c2 + c3;
    for (; i + 8 <= n; i += 8) {
        const uint32_t m = static_cast<uint32_t>(_mm512_cmp_pd_mask(_mm512_loadu_pd(p + i), zero, _CMP_NEQ_UQ));
        cnt += __builtin_popcount(m);
    }
    for (; i < n; ++i) cnt += (p[i] != 0.0) ? 1 : 0;
    return cnt;
}

__attribute__((target("avx2"), noinline))
static int64_t count_nonzero_f64_avx2(const double* p, int64_t n) {
    const __m256d zero = _mm256_setzero_pd();
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_sub_epi64(a0, _mm256_castpd_si256(_mm256_cmp_pd(_mm256_loadu_pd(p + i), zero, _CMP_NEQ_UQ)));
        a1 = _mm256_sub_epi64(a1, _mm256_castpd_si256(_mm256_cmp_pd(_mm256_loadu_pd(p + i + 4), zero, _CMP_NEQ_UQ)));
        a2 = _mm256_sub_epi64(a2, _mm256_castpd_si256(_mm256_cmp_pd(_mm256_loadu_pd(p + i + 8), zero, _CMP_NEQ_UQ)));
        a3 = _mm256_sub_epi64(a3, _mm256_castpd_si256(_mm256_cmp_pd(_mm256_loadu_pd(p + i + 12), zero, _CMP_NEQ_UQ)));
    }
    const __m256i sum = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    alignas(32) int64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
    int64_t total = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; i < n; ++i) total += (p[i] != 0.0) ? 1 : 0;
    return total;
}

__attribute__((target("avx512f,popcnt"), noinline))
static int64_t count_nonzero_u32_avx512(const uint32_t* p, int64_t n) {
    const __m512i zero = _mm512_setzero_si512();
    int64_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        c0 += __builtin_popcount(static_cast<uint32_t>(_mm512_cmpneq_epi32_mask(_mm512_loadu_si512(p + i), zero)));
        c1 += __builtin_popcount(static_cast<uint32_t>(_mm512_cmpneq_epi32_mask(_mm512_loadu_si512(p + i + 16), zero)));
        c2 += __builtin_popcount(static_cast<uint32_t>(_mm512_cmpneq_epi32_mask(_mm512_loadu_si512(p + i + 32), zero)));
        c3 += __builtin_popcount(static_cast<uint32_t>(_mm512_cmpneq_epi32_mask(_mm512_loadu_si512(p + i + 48), zero)));
    }
    int64_t cnt = c0 + c1 + c2 + c3;
    for (; i + 16 <= n; i += 16) {
        cnt += __builtin_popcount(static_cast<uint32_t>(_mm512_cmpneq_epi32_mask(_mm512_loadu_si512(p + i), zero)));
    }
    for (; i < n; ++i) cnt += (p[i] != 0u) ? 1 : 0;
    return cnt;
}

__attribute__((target("avx2"), noinline))
static int64_t count_nonzero_u32_avx2(const uint32_t* p, int64_t n) {
    const __m256i zero = _mm256_setzero_si256();
    int64_t zeros = 0;
    int64_t i = 0;
    constexpr int64_t kChunk = 1 << 24;
    while (i + 32 <= n) {
        const int64_t chunk_end = std::min(n, i + kChunk);
        __m256i z0 = _mm256_setzero_si256();
        __m256i z1 = _mm256_setzero_si256();
        __m256i z2 = _mm256_setzero_si256();
        __m256i z3 = _mm256_setzero_si256();
        for (; i + 32 <= chunk_end; i += 32) {
            z0 = _mm256_sub_epi32(z0, _mm256_cmpeq_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i)), zero));
            z1 = _mm256_sub_epi32(z1, _mm256_cmpeq_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 8)), zero));
            z2 = _mm256_sub_epi32(z2, _mm256_cmpeq_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 16)), zero));
            z3 = _mm256_sub_epi32(z3, _mm256_cmpeq_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 24)), zero));
        }
        const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(z0, z1), _mm256_add_epi32(z2, z3));
        alignas(32) uint32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
        for (int k = 0; k < 8; ++k) zeros += static_cast<int64_t>(lanes[k]);
    }
    int64_t nonzero = i - zeros;
    for (; i < n; ++i) nonzero += (p[i] != 0u) ? 1 : 0;
    return nonzero;
}

__attribute__((target("avx512f,popcnt"), noinline))
static int64_t count_nonzero_u64_avx512(const uint64_t* p, int64_t n) {
    const __m512i zero = _mm512_setzero_si512();
    int64_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        c0 += __builtin_popcount(static_cast<uint32_t>(_mm512_cmpneq_epi64_mask(_mm512_loadu_si512(p + i), zero)));
        c1 += __builtin_popcount(static_cast<uint32_t>(_mm512_cmpneq_epi64_mask(_mm512_loadu_si512(p + i + 8), zero)));
        c2 += __builtin_popcount(static_cast<uint32_t>(_mm512_cmpneq_epi64_mask(_mm512_loadu_si512(p + i + 16), zero)));
        c3 += __builtin_popcount(static_cast<uint32_t>(_mm512_cmpneq_epi64_mask(_mm512_loadu_si512(p + i + 24), zero)));
    }
    int64_t cnt = c0 + c1 + c2 + c3;
    for (; i + 8 <= n; i += 8) {
        cnt += __builtin_popcount(static_cast<uint32_t>(_mm512_cmpneq_epi64_mask(_mm512_loadu_si512(p + i), zero)));
    }
    for (; i < n; ++i) cnt += (p[i] != 0ULL) ? 1 : 0;
    return cnt;
}

__attribute__((target("avx2"), noinline))
static int64_t count_nonzero_u64_avx2(const uint64_t* p, int64_t n) {
    const __m256i zero = _mm256_setzero_si256();
    __m256i z0 = _mm256_setzero_si256();
    __m256i z1 = _mm256_setzero_si256();
    __m256i z2 = _mm256_setzero_si256();
    __m256i z3 = _mm256_setzero_si256();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        z0 = _mm256_sub_epi64(z0, _mm256_cmpeq_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i)), zero));
        z1 = _mm256_sub_epi64(z1, _mm256_cmpeq_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 4)), zero));
        z2 = _mm256_sub_epi64(z2, _mm256_cmpeq_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 8)), zero));
        z3 = _mm256_sub_epi64(z3, _mm256_cmpeq_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 12)), zero));
    }
    const __m256i sum = _mm256_add_epi64(_mm256_add_epi64(z0, z1), _mm256_add_epi64(z2, z3));
    alignas(32) int64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
    int64_t nonzero = i - (lanes[0] + lanes[1] + lanes[2] + lanes[3]);
    for (; i < n; ++i) nonzero += (p[i] != 0ULL) ? 1 : 0;
    return nonzero;
}

__attribute__((target("avx512f,avx512bw,popcnt"), noinline))
static int64_t count_nonzero_u16_avx512(const void* raw, int64_t n, uint16_t mask_bits) {
    const auto* bp = static_cast<const uint8_t*>(raw);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i vmask = _mm512_set1_epi16(static_cast<short>(mask_bits));
    int64_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int64_t i = 0;
    for (; i + 128 <= n; i += 128) {
        c0 += __builtin_popcount(static_cast<uint32_t>(_mm512_cmpneq_epi16_mask(_mm512_and_si512(_mm512_loadu_si512(bp + i * 2), vmask), zero)));
        c1 += __builtin_popcount(static_cast<uint32_t>(_mm512_cmpneq_epi16_mask(_mm512_and_si512(_mm512_loadu_si512(bp + (i + 32) * 2), vmask), zero)));
        c2 += __builtin_popcount(static_cast<uint32_t>(_mm512_cmpneq_epi16_mask(_mm512_and_si512(_mm512_loadu_si512(bp + (i + 64) * 2), vmask), zero)));
        c3 += __builtin_popcount(static_cast<uint32_t>(_mm512_cmpneq_epi16_mask(_mm512_and_si512(_mm512_loadu_si512(bp + (i + 96) * 2), vmask), zero)));
    }
    int64_t cnt = c0 + c1 + c2 + c3;
    for (; i + 32 <= n; i += 32) {
        cnt += __builtin_popcount(static_cast<uint32_t>(_mm512_cmpneq_epi16_mask(_mm512_and_si512(_mm512_loadu_si512(bp + i * 2), vmask), zero)));
    }
    for (; i < n; ++i) {
        uint16_t v;
        std::memcpy(&v, bp + i * 2, sizeof(v));
        cnt += ((v & mask_bits) != 0u) ? 1 : 0;
    }
    return cnt;
}

__attribute__((target("avx2"), noinline))
static int64_t count_nonzero_u16_avx2(const void* raw, int64_t n, uint16_t mask_bits) {
    const auto* bp = static_cast<const uint8_t*>(raw);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i vmask = _mm256_set1_epi16(static_cast<short>(mask_bits));
    int64_t zeros = 0;
    int64_t i = 0;
    // <= 1024 iters * 64 elems = 65536 elems -> max lane in sum <= 4096 << 65535.
    constexpr int64_t kChunk = 1 << 16;
    while (i + 64 <= n) {
        const int64_t chunk_end = std::min(n, i + kChunk);
        __m256i z0 = _mm256_setzero_si256();
        __m256i z1 = _mm256_setzero_si256();
        __m256i z2 = _mm256_setzero_si256();
        __m256i z3 = _mm256_setzero_si256();
        for (; i + 64 <= chunk_end; i += 64) {
            z0 = _mm256_sub_epi16(z0, _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + i * 2)), vmask), zero));
            z1 = _mm256_sub_epi16(z1, _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + (i + 16) * 2)), vmask), zero));
            z2 = _mm256_sub_epi16(z2, _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + (i + 32) * 2)), vmask), zero));
            z3 = _mm256_sub_epi16(z3, _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + (i + 48) * 2)), vmask), zero));
        }
        const __m256i sum = _mm256_add_epi16(_mm256_add_epi16(z0, z1), _mm256_add_epi16(z2, z3));
        alignas(32) uint16_t lanes[16];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
        for (int k = 0; k < 16; ++k) zeros += static_cast<int64_t>(lanes[k]);
    }
    int64_t nonzero = i - zeros;
    for (; i < n; ++i) {
        uint16_t v;
        std::memcpy(&v, bp + i * 2, sizeof(v));
        nonzero += ((v & mask_bits) != 0u) ? 1 : 0;
    }
    return nonzero;
}

__attribute__((target("avx512f,avx512bw,popcnt"), noinline))
static int64_t count_nonzero_u8_avx512(const uint8_t* p, int64_t n) {
    const __m512i zero = _mm512_setzero_si512();
    int64_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int64_t i = 0;
    for (; i + 256 <= n; i += 256) {
        c0 += __builtin_popcountll(static_cast<uint64_t>(_mm512_cmpneq_epi8_mask(_mm512_loadu_si512(p + i), zero)));
        c1 += __builtin_popcountll(static_cast<uint64_t>(_mm512_cmpneq_epi8_mask(_mm512_loadu_si512(p + i + 64), zero)));
        c2 += __builtin_popcountll(static_cast<uint64_t>(_mm512_cmpneq_epi8_mask(_mm512_loadu_si512(p + i + 128), zero)));
        c3 += __builtin_popcountll(static_cast<uint64_t>(_mm512_cmpneq_epi8_mask(_mm512_loadu_si512(p + i + 192), zero)));
    }
    int64_t cnt = c0 + c1 + c2 + c3;
    for (; i + 64 <= n; i += 64) {
        cnt += __builtin_popcountll(static_cast<uint64_t>(_mm512_cmpneq_epi8_mask(_mm512_loadu_si512(p + i), zero)));
    }
    for (; i < n; ++i) cnt += (p[i] != 0u) ? 1 : 0;
    return cnt;
}

__attribute__((target("avx2"), noinline))
static int64_t count_nonzero_u8_avx2(const uint8_t* p, int64_t n) {
    const __m256i zero = _mm256_setzero_si256();
    int64_t zeros = 0;
    int64_t i = 0;
    // 60 iters * 128 bytes = 7680 bytes -> each lane in z0..z3 <= 60, sum <= 240 <= 255.
    constexpr int64_t kChunk = 60 * 128;
    while (i + 128 <= n) {
        const int64_t chunk_end = std::min(n, i + kChunk);
        __m256i z0 = _mm256_setzero_si256();
        __m256i z1 = _mm256_setzero_si256();
        __m256i z2 = _mm256_setzero_si256();
        __m256i z3 = _mm256_setzero_si256();
        for (; i + 128 <= chunk_end; i += 128) {
            z0 = _mm256_sub_epi8(z0, _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i)), zero));
            z1 = _mm256_sub_epi8(z1, _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 32)), zero));
            z2 = _mm256_sub_epi8(z2, _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 64)), zero));
            z3 = _mm256_sub_epi8(z3, _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 96)), zero));
        }
        const __m256i sum = _mm256_add_epi8(_mm256_add_epi8(z0, z1), _mm256_add_epi8(z2, z3));
        const __m256i sad = _mm256_sad_epu8(sum, zero);
        alignas(32) uint64_t lanes[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sad);
        zeros += static_cast<int64_t>(lanes[0] + lanes[1] + lanes[2] + lanes[3]);
    }
    int64_t nonzero = i - zeros;
    for (; i < n; ++i) nonzero += (p[i] != 0u) ? 1 : 0;
    return nonzero;
}
#endif

#if defined(TP_REDUCE_CPU_ARM64_NEON)
static int64_t count_nonzero_f32_neon(const float* p, int64_t n) {
    uint64_t zeros = 0;
    int64_t i = 0;
    constexpr int64_t kChunk = 1 << 24;
    while (i + 16 <= n) {
        const int64_t chunk_end = std::min(n, i + kChunk);
        uint32x4_t z0 = vdupq_n_u32(0);
        uint32x4_t z1 = vdupq_n_u32(0);
        uint32x4_t z2 = vdupq_n_u32(0);
        uint32x4_t z3 = vdupq_n_u32(0);
        for (; i + 16 <= chunk_end; i += 16) {
            z0 = vsubq_u32(z0, vceqzq_f32(vld1q_f32(p + i)));
            z1 = vsubq_u32(z1, vceqzq_f32(vld1q_f32(p + i + 4)));
            z2 = vsubq_u32(z2, vceqzq_f32(vld1q_f32(p + i + 8)));
            z3 = vsubq_u32(z3, vceqzq_f32(vld1q_f32(p + i + 12)));
        }
        const uint32x4_t sum = vaddq_u32(vaddq_u32(z0, z1), vaddq_u32(z2, z3));
        zeros += vaddlvq_u32(sum);
    }
    int64_t nonzero = i - static_cast<int64_t>(zeros);
    for (; i < n; ++i) nonzero += (p[i] != 0.0f) ? 1 : 0;
    return nonzero;
}

static int64_t count_nonzero_f64_neon(const double* p, int64_t n) {
    uint64x2_t z0 = vdupq_n_u64(0);
    uint64x2_t z1 = vdupq_n_u64(0);
    uint64x2_t z2 = vdupq_n_u64(0);
    uint64x2_t z3 = vdupq_n_u64(0);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        z0 = vsubq_u64(z0, vceqzq_f64(vld1q_f64(p + i)));
        z1 = vsubq_u64(z1, vceqzq_f64(vld1q_f64(p + i + 2)));
        z2 = vsubq_u64(z2, vceqzq_f64(vld1q_f64(p + i + 4)));
        z3 = vsubq_u64(z3, vceqzq_f64(vld1q_f64(p + i + 6)));
    }
    const uint64x2_t sum = vaddq_u64(vaddq_u64(z0, z1), vaddq_u64(z2, z3));
    int64_t nonzero = i - static_cast<int64_t>(vaddvq_u64(sum));
    for (; i < n; ++i) nonzero += (p[i] != 0.0) ? 1 : 0;
    return nonzero;
}

static int64_t count_nonzero_u32_neon(const uint32_t* p, int64_t n) {
    uint64_t zeros = 0;
    int64_t i = 0;
    constexpr int64_t kChunk = 1 << 24;
    while (i + 16 <= n) {
        const int64_t chunk_end = std::min(n, i + kChunk);
        uint32x4_t z0 = vdupq_n_u32(0);
        uint32x4_t z1 = vdupq_n_u32(0);
        uint32x4_t z2 = vdupq_n_u32(0);
        uint32x4_t z3 = vdupq_n_u32(0);
        for (; i + 16 <= chunk_end; i += 16) {
            z0 = vsubq_u32(z0, vceqzq_u32(vld1q_u32(p + i)));
            z1 = vsubq_u32(z1, vceqzq_u32(vld1q_u32(p + i + 4)));
            z2 = vsubq_u32(z2, vceqzq_u32(vld1q_u32(p + i + 8)));
            z3 = vsubq_u32(z3, vceqzq_u32(vld1q_u32(p + i + 12)));
        }
        const uint32x4_t sum = vaddq_u32(vaddq_u32(z0, z1), vaddq_u32(z2, z3));
        zeros += vaddlvq_u32(sum);
    }
    int64_t nonzero = i - static_cast<int64_t>(zeros);
    for (; i < n; ++i) nonzero += (p[i] != 0u) ? 1 : 0;
    return nonzero;
}

static int64_t count_nonzero_u64_neon(const uint64_t* p, int64_t n) {
    uint64x2_t z0 = vdupq_n_u64(0);
    uint64x2_t z1 = vdupq_n_u64(0);
    uint64x2_t z2 = vdupq_n_u64(0);
    uint64x2_t z3 = vdupq_n_u64(0);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        z0 = vsubq_u64(z0, vceqzq_u64(vld1q_u64(p + i)));
        z1 = vsubq_u64(z1, vceqzq_u64(vld1q_u64(p + i + 2)));
        z2 = vsubq_u64(z2, vceqzq_u64(vld1q_u64(p + i + 4)));
        z3 = vsubq_u64(z3, vceqzq_u64(vld1q_u64(p + i + 6)));
    }
    const uint64x2_t sum = vaddq_u64(vaddq_u64(z0, z1), vaddq_u64(z2, z3));
    int64_t nonzero = i - static_cast<int64_t>(vaddvq_u64(sum));
    for (; i < n; ++i) nonzero += (p[i] != 0ULL) ? 1 : 0;
    return nonzero;
}

static int64_t count_nonzero_u16_neon(const void* raw, int64_t n, uint16_t mask_bits) {
    const auto* bp = static_cast<const uint8_t*>(raw);
    const uint16x8_t vmask = vdupq_n_u16(mask_bits);
    uint64_t zeros = 0;
    int64_t i = 0;
    // <= 2048 iters * 32 elems = 65536 elems -> max lane in sum <= 8192 << 65535.
    constexpr int64_t kChunk = 1 << 16;
    while (i + 32 <= n) {
        const int64_t chunk_end = std::min(n, i + kChunk);
        uint16x8_t z0 = vdupq_n_u16(0);
        uint16x8_t z1 = vdupq_n_u16(0);
        uint16x8_t z2 = vdupq_n_u16(0);
        uint16x8_t z3 = vdupq_n_u16(0);
        for (; i + 32 <= chunk_end; i += 32) {
            z0 = vsubq_u16(z0, vceqzq_u16(vandq_u16(vreinterpretq_u16_u8(vld1q_u8(bp + i * 2)), vmask)));
            z1 = vsubq_u16(z1, vceqzq_u16(vandq_u16(vreinterpretq_u16_u8(vld1q_u8(bp + (i + 8) * 2)), vmask)));
            z2 = vsubq_u16(z2, vceqzq_u16(vandq_u16(vreinterpretq_u16_u8(vld1q_u8(bp + (i + 16) * 2)), vmask)));
            z3 = vsubq_u16(z3, vceqzq_u16(vandq_u16(vreinterpretq_u16_u8(vld1q_u8(bp + (i + 24) * 2)), vmask)));
        }
        const uint16x8_t sum = vaddq_u16(vaddq_u16(z0, z1), vaddq_u16(z2, z3));
        zeros += static_cast<uint64_t>(vaddlvq_u16(sum));
    }
    int64_t nonzero = i - static_cast<int64_t>(zeros);
    for (; i < n; ++i) {
        uint16_t v;
        std::memcpy(&v, bp + i * 2, sizeof(v));
        nonzero += ((v & mask_bits) != 0u) ? 1 : 0;
    }
    return nonzero;
}

static int64_t count_nonzero_u8_neon(const uint8_t* p, int64_t n) {
    uint64_t zeros = 0;
    int64_t i = 0;
    // 60 iters * 64 bytes = 3840 bytes -> each lane in z0..z3 <= 60, sum <= 240 <= 255.
    constexpr int64_t kChunk = 60 * 64;
    while (i + 64 <= n) {
        const int64_t chunk_end = std::min(n, i + kChunk);
        uint8x16_t z0 = vdupq_n_u8(0);
        uint8x16_t z1 = vdupq_n_u8(0);
        uint8x16_t z2 = vdupq_n_u8(0);
        uint8x16_t z3 = vdupq_n_u8(0);
        for (; i + 64 <= chunk_end; i += 64) {
            z0 = vsubq_u8(z0, vceqzq_u8(vld1q_u8(p + i)));
            z1 = vsubq_u8(z1, vceqzq_u8(vld1q_u8(p + i + 16)));
            z2 = vsubq_u8(z2, vceqzq_u8(vld1q_u8(p + i + 32)));
            z3 = vsubq_u8(z3, vceqzq_u8(vld1q_u8(p + i + 48)));
        }
        const uint8x16_t sum = vaddq_u8(vaddq_u8(z0, z1), vaddq_u8(z2, z3));
        zeros += static_cast<uint64_t>(vaddlvq_u8(sum));
    }
    int64_t nonzero = i - static_cast<int64_t>(zeros);
    for (; i < n; ++i) nonzero += (p[i] != 0u) ? 1 : 0;
    return nonzero;
}
#endif

template <typename scalar_t>
static int64_t count_nonzero_contiguous_range(const scalar_t* p, int64_t n) {
    if (n <= 0) return 0;
#if defined(TP_REDUCE_CPU_X86_AVX2)
    static const bool has_avx512f = reduce_has_avx512f();
    static const bool has_avx512bw = reduce_has_avx512bw();
    static const bool has_avx2 = reduce_has_avx2();
    if constexpr (std::is_same_v<scalar_t, float>) {
        if (has_avx512f) return count_nonzero_f32_avx512(p, n);
        if (has_avx2) return count_nonzero_f32_avx2(p, n);
    } else if constexpr (std::is_same_v<scalar_t, double>) {
        if (has_avx512f) return count_nonzero_f64_avx512(p, n);
        if (has_avx2) return count_nonzero_f64_avx2(p, n);
    } else if constexpr (std::is_same_v<scalar_t, int32_t> || std::is_same_v<scalar_t, uint32_t>) {
        const auto* up = reinterpret_cast<const uint32_t*>(p);
        if (has_avx512f) return count_nonzero_u32_avx512(up, n);
        if (has_avx2) return count_nonzero_u32_avx2(up, n);
    } else if constexpr (std::is_same_v<scalar_t, int64_t> || std::is_same_v<scalar_t, uint64_t>) {
        const auto* up = reinterpret_cast<const uint64_t*>(p);
        if (has_avx512f) return count_nonzero_u64_avx512(up, n);
        if (has_avx2) return count_nonzero_u64_avx2(up, n);
    } else if constexpr (std::is_same_v<scalar_t, int16_t> || std::is_same_v<scalar_t, uint16_t>) {
        if (has_avx512bw) return count_nonzero_u16_avx512(p, n, 0xFFFFu);
        if (has_avx2) return count_nonzero_u16_avx2(p, n, 0xFFFFu);
    } else if constexpr (std::is_same_v<scalar_t, Half> || std::is_same_v<scalar_t, BFloat16>) {
        if (has_avx512bw) return count_nonzero_u16_avx512(p, n, 0x7FFFu);
        if (has_avx2) return count_nonzero_u16_avx2(p, n, 0x7FFFu);
    } else if constexpr (std::is_same_v<scalar_t, uint8_t> || std::is_same_v<scalar_t, int8_t> ||
                         std::is_same_v<scalar_t, bool>) {
        const auto* up = reinterpret_cast<const uint8_t*>(p);
        if (has_avx512bw) return count_nonzero_u8_avx512(up, n);
        if (has_avx2) return count_nonzero_u8_avx2(up, n);
    }
#elif defined(TP_REDUCE_CPU_ARM64_NEON)
    if constexpr (std::is_same_v<scalar_t, float>) {
        return count_nonzero_f32_neon(p, n);
    } else if constexpr (std::is_same_v<scalar_t, double>) {
        return count_nonzero_f64_neon(p, n);
    } else if constexpr (std::is_same_v<scalar_t, int32_t> || std::is_same_v<scalar_t, uint32_t>) {
        return count_nonzero_u32_neon(reinterpret_cast<const uint32_t*>(p), n);
    } else if constexpr (std::is_same_v<scalar_t, int64_t> || std::is_same_v<scalar_t, uint64_t>) {
        return count_nonzero_u64_neon(reinterpret_cast<const uint64_t*>(p), n);
    } else if constexpr (std::is_same_v<scalar_t, int16_t> || std::is_same_v<scalar_t, uint16_t>) {
        return count_nonzero_u16_neon(p, n, 0xFFFFu);
    } else if constexpr (std::is_same_v<scalar_t, Half> || std::is_same_v<scalar_t, BFloat16>) {
        return count_nonzero_u16_neon(p, n, 0x7FFFu);
    } else if constexpr (std::is_same_v<scalar_t, uint8_t> || std::is_same_v<scalar_t, int8_t> ||
                         std::is_same_v<scalar_t, bool>) {
        return count_nonzero_u8_neon(reinterpret_cast<const uint8_t*>(p), n);
    }
#endif
    int64_t local_count = 0;
    for (int64_t i = 0; i < n; ++i) {
        local_count += count_nonzero_value(p[i]) ? 1 : 0;
    }
    return local_count;
}

template <typename scalar_t>
int64_t count_nonzero_flat_cpu_impl(const Tensor& self) {
    Tensor owned;
    const Tensor& input = self.is_contiguous() ? self : (owned = self.contiguous());
    const int64_t n = input.numel();
    if (n == 0) return 0;
    const scalar_t* input_data = input.data_ptr<scalar_t>();
    const int64_t nthreads = get_num_threads();
    const int64_t grain = std::max<int64_t>(
        1, static_cast<int64_t>(65536u / std::max<size_t>(sizeof(scalar_t), 1u)));
    if (n <= grain || nthreads <= 1 || in_parallel_region()) {
        return count_nonzero_contiguous_range<scalar_t>(input_data, n);
    }
    struct alignas(64) PaddedCount {
        int64_t value = 0;
    };
    PaddedCount stack_counts[64];
    std::vector<PaddedCount> heap_counts;
    PaddedCount* counts = stack_counts;
    const size_t nslots = static_cast<size_t>(nthreads);
    if (nslots > 64u) {
        heap_counts.resize(nslots);
        counts = heap_counts.data();
    }
    parallel_for(0, n, grain, [&](int64_t begin, int64_t end) {
        const int64_t local_count =
            count_nonzero_contiguous_range<scalar_t>(input_data + begin, end - begin);
        counts[static_cast<size_t>(get_thread_num())].value += local_count;
    });
    int64_t count = 0;
    for (size_t t = 0; t < nslots; ++t) count += counts[t].value;
    return count;
}

// Counts the elements that are not zero along one reduced dimension.  The
// buffer splits into (outer, dim_size, inner), so each count reads the
// elements of one row: a packed sequence when the dimension is the last one
// and a strided one otherwise.  The count of an outer slot and an inner
// position lands at the same place in the answer as the pair they name.
template <typename scalar_t>
Tensor count_nonzero_one_dim_cpu_impl(const Tensor& self, int64_t dim) {
    const int64_t nd = self.dim();
    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < nd; ++i) {
        if (i != dim) out_shape.push_back(self.size(i));
    }
    int64_t outer = 1, inner = 1;
    for (int64_t i = 0; i < dim; ++i) outer *= self.size(i);
    for (int64_t i = dim + 1; i < nd; ++i) inner *= self.size(i);
    const int64_t dim_size = self.size(dim);

    Tensor sc_owned;
    const Tensor& sc = self.is_contiguous() ? self : (sc_owned = self.contiguous());
    Tensor out = Tensor::empty(out_shape, DType::Int64, self.device());
    const int64_t tasks = outer * inner;
    if (tasks == 0) return out;
    if (dim_size == 0) {
        // A row with no element holds no lane that stands, so every answer the
        // walk would have written is a zero rather than whatever the allocator
        // left behind.
        return out.zero_();
    }

    const scalar_t* in = sc.data_ptr<scalar_t>();
    int64_t* op = out.data_ptr<int64_t>();
    // One task counts one row, so the grain counts the rows a chunk covers.
    const int64_t grain = std::max<int64_t>(
        1, GRAIN_SIZE / std::max<int64_t>(dim_size * inner, 1));
    if (inner == 1) {
        parallel_for(0, outer, grain, [&](int64_t begin, int64_t end) {
            for (int64_t o = begin; o < end; ++o) {
                op[o] = count_nonzero_contiguous_range<scalar_t>(
                    in + o * dim_size, dim_size);
            }
        });
        return out;
    }
    parallel_for(0, tasks, grain, [&](int64_t begin, int64_t end) {
        for (int64_t t = begin; t < end; ++t) {
            const int64_t o = t / inner;
            const int64_t in_off = t % inner;
            const int64_t base = o * dim_size * inner + in_off;
            int64_t count = 0;
            for (int64_t k = 0; k < dim_size; ++k) {
                count += count_nonzero_value(in[base + k * inner]) ? 1 : 0;
            }
            op[t] = count;
        }
    });
    return out;
}

Tensor count_nonzero_cpu(const Tensor& self, const std::vector<int64_t>& dim) {
    if (dim.empty()) {
        int64_t count = 0;
#define TP_COUNT_CASE(ctype, name_) \
    case DType::name_: count = count_nonzero_flat_cpu_impl<ctype>(self); break;
        switch (self.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_COUNT_CASE)
            default: TP_THROW(TypeError, "count_nonzero: unsupported dtype");
        }
#undef TP_COUNT_CASE
        Tensor out = Tensor::empty({}, DType::Int64, self.device());
        *out.data_ptr<int64_t>() = count;
        return out;
    }
    // One reduced dimension has a walk of its own; more than one falls back
    // to the composed reduction.
    const int64_t nd = self.dim();
    std::vector<bool> reduced(static_cast<size_t>(nd), false);
    std::vector<int64_t> dims;
    for (const int64_t d : dim) {
        const int64_t w = wrap_dim(d, nd);
        if (!reduced[static_cast<size_t>(w)]) {
            reduced[static_cast<size_t>(w)] = true;
            dims.push_back(w);
        }
    }
    if (dims.size() == 1) {
#define TP_COUNT_DIM_CASE(ctype, name_) \
    case DType::name_: \
        return count_nonzero_one_dim_cpu_impl<ctype>(self, dims[0]);
        switch (self.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_COUNT_DIM_CASE)
            default: TP_THROW(TypeError, "count_nonzero: unsupported dtype");
        }
#undef TP_COUNT_DIM_CASE
    }
    return reduce_dims_impl<double>(
        self, dim, false, DType::Int64, 0.0,
        [](double acc, double value) { return value != 0.0 ? acc + 1.0 : acc; },
        [](double acc) { return acc; });
}

Tensor dist_cpu(const Tensor& self, const Tensor& other, const Scalar& p) {
    return (self - other).norm(p.toDouble());
}

Tensor renorm_cpu(const Tensor& self, const Scalar& p, int64_t dim, const Scalar& maxnorm) {
    if (p.isComplex()) {
        TP_THROW(TypeError, "renorm: p must be real-valued");
    }
    const double pd = p.toDouble();
    if (!(pd > 0.0)) {
        TP_THROW(ValueError, "renorm: norm order must be positive");
    }
    if (maxnorm.isComplex()) {
        TP_THROW(TypeError, "renorm: maxnorm must be real-valued");
    }
    const double max_norm = maxnorm.toDouble();
    if (!(max_norm >= 0.0)) {
        TP_THROW(ValueError, "renorm: maxnorm must be non-negative");
    }
    if (!isFloatingOrComplexType(self.dtype())) {
        TP_THROW(TypeError, "renorm: input must have a floating or complex dtype");
    }
    const int64_t nd = self.dim();
    if (nd <= 1) {
        TP_THROW(RuntimeError, "renorm: input must have at least 2 dimensions");
    }
    dim = wrap_dim(dim, nd);

    std::vector<int64_t> reduce_dims;
    reduce_dims.reserve(static_cast<size_t>(nd - 1));
    for (int64_t axis = 0; axis < nd; ++axis) {
        if (axis != dim) reduce_dims.push_back(axis);
    }

    Tensor norms = ops::norm(self, reduce_dims, pd, true);

    // A slice along the leading dimension of a contiguous block is one
    // contiguous run, so the shrink collapses into a single pass over the
    // rows: each row reads its norm, takes the factor, and stores itself
    // scaled, with no intermediate factor tensors.  A norm that is not a
    // number fails the comparison and leaves its row untouched.
    if (dim == 0 && self.is_contiguous() && self.numel() > 0 &&
        norms.numel() == self.size(0) && norms.dtype() == self.dtype() &&
        (self.dtype() == DType::Float32 || self.dtype() == DType::Float64)) {
        const int64_t nrows = self.size(0);
        const int64_t row_len = self.numel() / nrows;
        Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                                   self.dtype(), self.device());
        const int64_t row_grain =
            std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(row_len, 1));
        if (self.dtype() == DType::Float32) {
            const float* in = self.data_ptr<float>();
            const float* np = norms.data_ptr<float>();
            float* op = out.data_ptr<float>();
            const float max_t = static_cast<float>(max_norm);
            constexpr float kEps = 1e-7f;
            parallel_for(0, nrows, row_grain, [&](int64_t b, int64_t e) {
                for (int64_t r = b; r < e; ++r) {
                    const float n = np[r];
                    const float f = (n > max_t) ? max_t / (n + kEps) : 1.0f;
                    const float* src = in + r * row_len;
                    float* dst = op + r * row_len;
                    using Vec = vec::Vectorized<float>;
                    constexpr int64_t kW = static_cast<int64_t>(Vec::size());
                    const Vec fv(f);
                    int64_t j = 0;
                    for (; j + kW <= row_len; j += kW)
                        (Vec::loadu(src + j) * fv).store(dst + j);
                    for (; j < row_len; ++j) dst[j] = src[j] * f;
                }
            });
        } else {
            const double* in = self.data_ptr<double>();
            const double* np = norms.data_ptr<double>();
            double* op = out.data_ptr<double>();
            const double max_t = max_norm;
            constexpr double kEps = 1e-7;
            parallel_for(0, nrows, row_grain, [&](int64_t b, int64_t e) {
                for (int64_t r = b; r < e; ++r) {
                    const double n = np[r];
                    const double f = (n > max_t) ? max_t / (n + kEps) : 1.0;
                    const double* src = in + r * row_len;
                    double* dst = op + r * row_len;
                    using Vec = vec::Vectorized<double>;
                    constexpr int64_t kW = static_cast<int64_t>(Vec::size());
                    const Vec fv(f);
                    int64_t j = 0;
                    for (; j + kW <= row_len; j += kW)
                        (Vec::loadu(src + j) * fv).store(dst + j);
                    for (; j < row_len; ++j) dst[j] = src[j] * f;
                }
            });
        }
        return out;
    }

    Tensor factors = ops::where(
        ops::gt(norms, Scalar(max_norm)),
        ops::div(
            Tensor::full_like(norms, Scalar(max_norm), norms.dtype(), norms.device()),
            ops::add(norms, Scalar(1e-7))),
        Scalar(1.0));
    Tensor result = ops::mul(self, factors);
    return result.dtype() == self.dtype() ? result : result.to(self.dtype());
}

Tensor nanmean_cpu(const Tensor& self, std::optional<int64_t> dim_opt,
                  bool keepdim, std::optional<DType> dtype) {
    DType acc_dt = dtype.value_or(DType::Undefined);
    if (!isFloatingType(self.dtype()) && !isComplexType(self.dtype())) {
        TP_THROW(TypeError,
                 "nanmean(): expected input to have floating point or complex dtype but got ",
                 toString(self.dtype()));
    }
    if (acc_dt != DType::Undefined && !isFloatingType(acc_dt) &&
        !isComplexType(acc_dt)) {
        TP_THROW(TypeError,
                 "nanmean(): could not infer output dtype. Optional dtype must be either a floating point or complex dtype. Got: ",
                 toString(acc_dt));
    }
    Tensor x = self;
    const bool complex_output_from_real =
        acc_dt != DType::Undefined && isComplexType(acc_dt) &&
        !isComplexType(x.dtype());
    if (acc_dt != DType::Undefined && x.dtype() != acc_dt &&
        !complex_output_from_real) {
        x = x.to(acc_dt);
    } else if (isReducedFloatingType(x.dtype()) && acc_dt == DType::Undefined) {
        x = x.to(DType::Float32);
    }
    std::vector<int64_t> dims;
    if (dim_opt.has_value()) {
        dims.push_back(*dim_opt);
    } else {
        for (int64_t i = 0; i < x.dim(); ++i) dims.push_back(i);
    }
    Tensor total = nansum_cpu(x, dims, keepdim);
    // The denominator counts the finite rows; the plain reduction walks the
    // byte mask far faster than a per-element accumulator.
    Tensor count = sum_dim_stub(DeviceType::CPU, isnan_cpu(x).logical_not(),
                                dims, keepdim, DType::Int64);
    Tensor zero = count.eq(Scalar(0.0));
    Tensor quot = total.div(count);
    // The quotient is formed in the accumulation lane; the answer returns in
    // the operand's own width when the caller did not pin one, so a narrow
    // float keeps its width the same way the plain mean does.
    return quot.masked_fill(
                zero, Scalar(std::numeric_limits<double>::quiet_NaN()))
        .to(acc_dt != DType::Undefined ? acc_dt : self.dtype());
}

TENSORPLAY_LIBRARY_IMPL(CPU, ReduceKernels) {
    m.impl("amax", amax_cpu);
    m.impl("amin", amin_cpu);
    m.impl("aminmax", aminmax_cpu);
    m.impl("_aminmax", aminmax_all_cpu);
    m.impl("_aminmax.dim", aminmax_dim_cpu);
    m.impl("logsumexp", logsumexp_cpu);
    m.impl("nansum", nansum_cpu);
    m.impl("nanmedian", nanmedian_cpu);
    m.impl("nanmedian.dim", nanmedian_dim_cpu);
    m.impl("nanmedian.dim_values", nanmedian_dim_values_cpu);
    m.impl("cummax", cummax_cpu);
    m.impl("cummin", cummin_cpu);
    m.impl("std_mean", std_mean_cpu);
    m.impl("var_mean", var_mean_cpu);
    m.impl("mode", mode_cpu);
    m.impl("kthvalue", kthvalue_cpu);
    m.impl("median.dim", median_dim_cpu);
    m.impl("median.dim_values", median_dim_values_cpu);
    m.impl("count_nonzero", count_nonzero_cpu);
    m.impl("dist", dist_cpu);
    m.impl("renorm", renorm_cpu);
    m.impl("nanmean", nanmean_cpu);
}
}  // namespace cpu
}  // namespace tensorplay
