#pragma once

// Shared helpers for the CPU pointwise kernel shards under
// pointwise_shards/ so unary math, activations, softmax, clamp, pow,
// and lerp compile in parallel across separate translation units.

#include "QuantTensorOperators.h"
#include "Tensor.h"
#include "Complex.h"
#include "Dispatcher.h"
#include "Utils.h"
#include "ErrorReporting.h"
#include "TensorIteratorOps.h"
#include "TypePromotion.h"
#include "OneDNNContext.h"
#include "Allocator.h"
#include "OutWrite.h"
#include "Parallel.h"
#include "cpu/PairMath.h"
#include "cpu/VecUnary.h"
#include "cpu/VecReducedMath.h"
#include "cpu/ComplexUnary.h"
#include "cpu/SoftmaxStridedKernels.h"
#include "cpu/SoftmaxRowKernels.h"
#include "cpu/UnaryVecKernels.h"
#include "cpu/SelectVecKernels.h"
#include "cpu/VecComplex.h"
#include "cpu/ActivationUnaryKernels.h"
#include "cpu/StreamDestination.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <limits>
#include <type_traits>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif


#ifdef USE_ONEDNN
#include "dnnl.hpp"
#endif

#ifdef USE_MKL
#include <mkl.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tensorplay {
namespace cpu {
using namespace tensorplay::parallel;

namespace ops = tensorplay::tpx::ops;

// Reused from ArithmeticKernels.cpp so the binary kernel below keeps
// broadcasting, promotion and complex support without a second loop.
Tensor sub_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha);
Tensor mul_kernel(const Tensor& self, const Tensor& other);
Tensor& add_out_kernel(const Tensor& self, const Tensor& other,
                       const Scalar& alpha, Tensor& out);
Tensor square_kernel(const Tensor& self);
Tensor sqrt_kernel(const Tensor& self);
Tensor rsqrt_kernel(const Tensor& self);


#ifdef USE_ONEDNN
void onednn_eltwise(const Tensor& src, Tensor& dst, dnnl::algorithm algo,
                    float alpha = 0.0f, float beta = 0.0f);
#endif

// The vec chain covers the four floating storages: f32/f64 run their own
// kernels, f16/bf16 widen to f32, compute, and narrow back with
// round-to-nearest-even.  Templating the dispatch (instead of if-constexpr at
// the macro site) matters: the switch below expands with a concrete ctype
// inside this non-template function, and a discarded constexpr branch there
// would still be fully type-checked.  Every other ctype must stay off this
// path -- the vec_ok gate next to each call site lists exactly these dtypes.
template <typename T>
inline void vec_run(vecunary::VOp op, const vecunary::VParams& prm,
                    const T* src, T* dst, int64_t begin, int64_t end) {
    if constexpr (std::is_same_v<T, float>) {
        vecunary::run_f32(op, prm, src, dst, begin, end);
    } else if constexpr (std::is_same_v<T, double>) {
        vecunary::run_f64(op, prm, src, dst, begin, end);
    } else if constexpr (std::is_same_v<T, tensorplay::Half>) {
        vecunary::run_f16(op, prm, reinterpret_cast<const uint16_t*>(src),
                          reinterpret_cast<uint16_t*>(dst), begin, end);
    } else if constexpr (std::is_same_v<T, tensorplay::BFloat16>) {
        vecunary::run_bf16(op, prm, reinterpret_cast<const uint16_t*>(src),
                           reinterpret_cast<uint16_t*>(dst), begin, end);
    }
}

// Elementwise kernels use a finer grain than the global default: with the
// spinning intraop pool a chunk handoff costs ~1-2us, so splitting small-ish
// tensors across all workers wins far more than the handoff costs.  2048
// elements per thread-chunk ceiling keeps mid-size tensors (2k-160k elements)
// on every worker: compute-bound transcendental walks at 100k elements lose
// ~1.5x when the grain lets only two thirds of the pool join, and a 2048-wide
// chunk still amortizes the handoff by three orders of magnitude.
#ifdef _MSC_VER
// On MSVC the region is a vcomp fork-join (the build has -openmp and no
// per-function ISA attributes to route around it), measured at ~3 us per call
// against ~1 us for the native pool's spinning handoff.  That moves the
// crossover up: a 4K-element exp walk (0.3 us a thousand) is faster on the
// calling thread than split two ways, and 4K-element abs/neg/relu/square walks
// are a few hundred ns of work altogether, so those keep the global grain.
constexpr int64_t kUnaryGrain = 4096;
constexpr int64_t kFlatUnaryGrain = 32768;
#else
constexpr int64_t kUnaryGrain = 2048;
constexpr int64_t kFlatUnaryGrain = 2048;
#endif

// Elementwise compute is storage-order agnostic, so a channels-last input is
// processed in its own physical order and the result keeps that layout
// instead of being repacked row-major.
inline bool pointwise_keep_channels_last(const Tensor& t) {
    return t.dim() == 4 && t.is_contiguous(MemoryFormat::ChannelsLast);
}

inline Tensor empty_like_in_input_order(const Tensor& t, DType dt) {
    if (t.is_contiguous() && t.device().is_cpu() &&
        (t.dim() != 4 || !t.is_contiguous(MemoryFormat::ChannelsLast))) {
        const IntArrayRef sz = t.sizes();
        const size_t nbytes = static_cast<size_t>(t.numel()) * elementSize(dt);
        Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
        auto out_impl = make_intrusive<TensorImpl>(
            std::move(storage),
            std::vector<int64_t>(sz.begin(), sz.end()),
            dt);
        return Tensor(std::move(out_impl));
    }
    const auto sizes = static_cast<std::vector<int64_t>>(t.shape());
    Tensor result = Tensor::empty(sizes, dt, t.device());
    if (pointwise_keep_channels_last(t)) {
        result = result.as_strided(sizes, get_channels_last_strides(sizes), 0);
    } else if (!t.is_contiguous() && t.dim() > 1) {
        // A dense permuted view (e.g. transpose) keeps its layout in the
        // output: the elementwise pass then runs over unit-stride runs on
        // both sides instead of gathering one cache line per element.
        const std::vector<int64_t> t_strides = t.strides();
        if (SizesAndStrides::is_non_overlapping_and_dense(sizes, t_strides)) {
            result = result.as_strided(sizes, t_strides, 0);
        }
    }
    return result;
}

// True when source and result share one storage-order traversal: identical
// strides that tile memory exactly (contiguous, channels-last, or a dense
// permuted view).  Element i in the source's storage then maps to element i
// in the result's storage, so the op can run as one flat pass over data_ptr
// instead of per-run addressing.
inline bool flat_layout_pair(const Tensor& t, const Tensor& result) {
    if (t.is_contiguous() && result.is_contiguous()) return true;
    const std::vector<int64_t> ts = t.strides();
    if (ts != static_cast<std::vector<int64_t>>(result.strides())) return false;
    const auto sizes = static_cast<std::vector<int64_t>>(t.shape());
    return SizesAndStrides::is_non_overlapping_and_dense(sizes, ts);
}

// Whether a value computed from `self` may be written straight into a destination
// the caller already holds, instead of into a fresh tensor that is copied over
// afterwards.
//
// Two things have to hold.  The destination must carry what the compute produces
// -- the caller's device, that dtype, those sizes -- and it must be laid out so
// that the pass's flat loops meet one element at each storage place: packed, or
// permuted exactly the way the operand is, which is the layout the allocating
// helper would have handed the pass anyway.  And the pass must not read bytes it
// is also writing: the loops pair element i of the source with element i of the
// destination, so two views of one block that step differently would leave
// whichever value the chunks stored last.  A destination that fails either test
// is served the old way, by computing and handing the result over.
inline bool destination_writable(const Tensor& self, const Tensor& out,
                                 DType want) {
    if (!out.defined() || out.device() != self.device()) return false;
    if (out.dtype() != want) return false;
    const auto sizes = static_cast<std::vector<int64_t>>(self.shape());
    if (static_cast<std::vector<int64_t>>(out.shape()) != sizes) return false;
    // A packed destination every pass can walk.  A permutation of one is only
    // safe when the operand carries that very permutation, because then the two
    // flat loops step through the same storage order; a run whose destination
    // stride is not one would be written as though it were packed, leaving the
    // places between the steps untouched.
    if (!out.is_contiguous() && !flat_layout_pair(self, out)) return false;
    const auto& self_impl = self.unsafeGetTensorImpl();
    const auto& out_impl = out.unsafeGetTensorImpl();
    const bool one_block = self_impl && out_impl &&
        self_impl->storage().defined() && out_impl->storage().defined() &&
        self_impl->storage().data() == out_impl->storage().data();
    if (one_block) {
        return self.data_ptr() == out.data_ptr() && flat_layout_pair(self, out);
    }
    return true;
}

// An outer dim of a strided_unary_loop walk, with byte steps on both sides.
// Kept outside the template so the vector and the sort over them are
// instantiated once rather than once per loop body.
struct StridedOuterDim { int64_t size, src_step, dst_step; };

// Outermost first (descending source stride) so the fastest-varying outer
// step takes the shortest source jumps.
inline void sort_outer_dims(std::vector<StridedOuterDim>& dims) {
    std::sort(dims.begin(), dims.end(),
              [](const StridedOuterDim& a, const StridedOuterDim& b) {
                  return a.src_step > b.src_step;
              });
}

// Elementwise work over a strided source without a materialization copy.
// The result carries the input's layout (dense permuted views keep their
// strides), so the innermost dim -- unit stride on the result side -- is
// chosen as:
//   * a dim that is unit-stride on the source too, when long enough -- the
//     body then sees adjacent runs on both sides and can vectorize (slices,
//     batch offsets, channels-last rows, transposed views);
//   * otherwise the last non-degenerate dim, with the body reading the
//     source at a constant byte step (layouts with holes, e.g. strided
//     slices, whose output is plain contiguous).
// body(src_run, src_step, dst_run, len) must handle any len.  Returns false
// only for a 0-dim input, where the caller's flat path is trivial.
template <class Body>
inline bool strided_unary_loop(const Tensor& self, Tensor& result,
                               int64_t min_run, Body&& body) {
    const int64_t ndim = self.dim();
    if (ndim == 0) return false;
    const std::vector<int64_t> sizes = static_cast<std::vector<int64_t>>(self.shape());
    const std::vector<int64_t> src_strides = self.strides();

    // Destination strides come from the result itself: plain contiguous
    // except where the input's dense permuted layout was preserved.
    const std::vector<int64_t> dst_strides = result.strides();

    int64_t inner_dim = -1;
    for (int64_t d = 0; d < ndim; ++d) {
        if (sizes[d] > 1 && src_strides[d] == 1 && dst_strides[d] == 1 &&
            sizes[d] >= min_run) {
            inner_dim = d;
            break;
        }
    }
    if (inner_dim < 0) {
        for (int64_t d = ndim - 1; d >= 0; --d) {
            if (sizes[d] > 1) {
                inner_dim = d;
                break;
            }
        }
        if (inner_dim < 0) return false;  // scalar tensor
        // Gather reads pull one cache line per element when the inner step
        // is large.  A 2D layout still prefers that cost onto the blocked
        // copy + vector pass; deeper permutes have no such blocked copy, so
        // the direct gather wins there regardless of the step.
        const int64_t step_bytes =
            src_strides[inner_dim] * static_cast<int64_t>(self.itemsize());
        if (ndim == 2 && step_bytes > 256) return false;
    }
    const int64_t inner_size = sizes[inner_dim];
    const int64_t src_inner_step =
        src_strides[inner_dim] * static_cast<int64_t>(self.itemsize());

    // Outer dims, outermost first (descending source stride) so the
    // fastest-varying outer step takes the shortest source jumps.  Offsets
    // are byte-based: the two tensors may have different item sizes.
    std::vector<StridedOuterDim> dims;
    dims.reserve(ndim);
    for (int64_t d = 0; d < ndim; ++d) {
        if (d == inner_dim || sizes[d] <= 1) continue;
        dims.push_back({sizes[d],
                        src_strides[d] * static_cast<int64_t>(self.itemsize()),
                        dst_strides[d] * static_cast<int64_t>(result.itemsize())});
    }
    sort_outer_dims(dims);

    int64_t outer_count = 1;
    for (const StridedOuterDim& od : dims) outer_count *= od.size;
    const int64_t grain_iters = std::max<int64_t>(
        1, kUnaryGrain / std::max<int64_t>(inner_size, 1));

    const char* src_base = static_cast<const char*>(self.data_ptr());
    char* dst_base = static_cast<char*>(result.data_ptr());
    const int ndims = static_cast<int>(dims.size());

    parallel_for(0, outer_count, grain_iters, [&](int64_t begin, int64_t end) {
        std::vector<int64_t> idx(ndims, 0);
        int64_t src_off = 0, dst_off = 0;
        int64_t linear = begin;
        for (int j = ndims - 1; j >= 0; --j) {
            const int64_t v = linear % dims[j].size;
            linear /= dims[j].size;
            idx[j] = v;
            src_off += v * dims[j].src_step;
            dst_off += v * dims[j].dst_step;
        }
        for (int64_t o = begin; o < end; ++o) {
            body(src_base + src_off, src_inner_step, dst_base + dst_off, inner_size);
            for (int j = ndims - 1; j >= 0; --j) {
                if (++idx[j] < dims[j].size) {
                    src_off += dims[j].src_step;
                    dst_off += dims[j].dst_step;
                    break;
                }
                // idx[j] wraps size-1 -> 0: its contribution (size-1)*step
                // leaves the sum.
                idx[j] = 0;
                src_off -= dims[j].src_step * (dims[j].size - 1);
                dst_off -= dims[j].dst_step * (dims[j].size - 1);
            }
        }
    });
    return true;
}

// Helper for operations that preserve dtype (e.g. abs, neg, square).
// vec_op selects the AVX2 fast path (see cpu/VecUnary.h) for the floating
// storages; the scalar lambda stays as the fallback for the other dtypes and
// for hosts without the vector kernels.
template<typename Func>
Tensor unary_op_kernel(const Tensor& self, Func func,
                       vecunary::VOp vec_op = vecunary::VOp::None,
                       vecunary::VParams vec_prm = {},
                       const Tensor* destination = nullptr) {
    const DType dt = self.dtype();
    if (vec_op != vecunary::VOp::None && vecunary::vec_ready() &&
        (dt == DType::Float32 || dt == DType::Float64) &&
        self.is_contiguous() && self.device().is_cpu() &&
        (destination == nullptr || destination->is_contiguous()) &&
        (self.dim() != 4 || !self.is_contiguous(MemoryFormat::ChannelsLast))) {
        Tensor result = destination != nullptr
            ? *destination
            : empty_like_in_input_order(self, dt);
        const int64_t n = self.numel();
        if (n == 0) return result;
        if (dt == DType::Float32) {
            const float* src = self.data_ptr<float>();
            float* dst = result.data_ptr<float>();
            if (n <= kUnaryGrain) {
                vecunary::run_f32(vec_op, vec_prm, src, dst, 0, n);
            } else {
                parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                    vecunary::run_f32(vec_op, vec_prm, src, dst, begin, end);
                });
            }
        } else {
            const double* src = self.data_ptr<double>();
            double* dst = result.data_ptr<double>();
            if (n <= kUnaryGrain) {
                vecunary::run_f64(vec_op, vec_prm, src, dst, 0, n);
            } else {
                parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                    vecunary::run_f64(vec_op, vec_prm, src, dst, begin, end);
                });
            }
        }
        return result;
    }

    // A caller that has already judged its own destination hands it over, so the
    // pass writes where the values have to end up instead of being copied there.
    Tensor result = destination != nullptr
        ? *destination
        : empty_like_in_input_order(self, dt);
    int64_t n = self.numel();

    // f16 needs F16C for its widen/narrow pair; bf16 shifts, so plain AVX2
    // suffices.  Anything outside these four dtypes takes the scalar lambda.
    const bool vec_ok = vecunary::vec_ready() && vec_op != vecunary::VOp::None
        && (dt == DType::Float32 || dt == DType::Float64
            || (dt == DType::Float16 && vecunary::f16c_available())
            || dt == DType::BFloat16);
    const bool contiguous_path = flat_layout_pair(self, result);

#if defined(_M_X64)
    // MSVC: the vector bodies of VecUnary.h carry GCC target attributes, so
    // vec_ready() is false here and the walk below is the scalar lambda, one
    // element at a time (abs over 4K elements measured 3.5 us against 0.3 us
    // for the vector walk).  A contiguous Float32 map whose tier body exists
    // in UnaryVecKernelsImpl.cpp takes that stub; the rest keeps the walk.
    if (vec_op != vecunary::VOp::None && contiguous_path &&
        dt == DType::Float32 &&
        (vec_op == vecunary::VOp::Abs || vec_op == vecunary::VOp::Neg ||
         vec_op == vecunary::VOp::Square || vec_op == vecunary::VOp::Relu)) {
        const float* src = self.data_ptr<float>();
        float* dst = result.data_ptr<float>();
        const int uop = static_cast<int>(vec_op);
        const int udt = static_cast<int>(DType::Float32);
        parallel_for(0, n, kFlatUnaryGrain, [&](int64_t begin, int64_t end) {
            if (!unary_vec_stub(DeviceType::CPU, src, dst, begin, end, uop,
                                vec_prm.p0, vec_prm.p1, vec_prm.p2, udt)) {
                for (int64_t i = begin; i < end; ++i) dst[i] = func(src[i]);
            }
        });
        return result;
    }
#endif

    #define OP_CASE(ctype, name) \
    case DType::name: { \
        ctype* dst = result.data_ptr<ctype>(); \
        if (!contiguous_path) { \
            const bool strided = strided_unary_loop( \
                self, result, /*min_run=*/vec_ok ? 8 : 1, \
                [&](const char* sp, int64_t sstep, char* dp, int64_t len) { \
                    ctype* d = reinterpret_cast<ctype*>(dp); \
                    if (sstep == static_cast<int64_t>(sizeof(ctype))) { \
                        const ctype* s = reinterpret_cast<const ctype*>(sp); \
                        if (vec_ok) { \
                            vec_run(vec_op, vec_prm, s, d, 0, len); \
                        } else { \
                            for (int64_t i = 0; i < len; ++i) d[i] = func(s[i]); \
                        } \
                    } else { \
                        for (int64_t i = 0; i < len; ++i) { \
                            ctype v; \
                            std::memcpy(&v, sp + i * sstep, sizeof(ctype)); \
                            d[i] = func(v); \
                        } \
                    } \
                }); \
            if (strided) break; \
        } \
        Tensor self_contig = contiguous_path ? self : self.contiguous(); \
        const ctype* src = self_contig.data_ptr<ctype>(); \
        if (vec_ok) { \
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) { \
            vec_run(vec_op, vec_prm, src, dst, begin, end); \
            }); \
            break; \
        } \
        parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) { \
        for(int64_t i = begin; i < end; ++i) dst[i] = func(src[i]); \
        }); \
        break; \
    }

    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(OP_CASE)
        default: TP_THROW(TypeError, "Unsupported dtype");
    }
    #undef OP_CASE

    return result;
}

// The real-number maps widen a boolean operand to single precision.  The
// activation family and the angle map keep a float-only contract instead, so
// they call this first and refuse the operand rather than answering it.
inline void reject_boolean_operand(const Tensor& self) {
    if (self.dtype() == DType::Bool) {
        TP_THROW(TypeError, "Unsupported dtype (expected float)");
    }
}

// Helper for operations that promote an integral or boolean input to float
// (e.g. sin, cos, exp).
// vec_op selects the AVX2 fast path (see cpu/VecUnary.h) for float/double and
// the widen-compute-narrow paths for half/bfloat16; the scalar lambda remains
// as fallback.
template<typename Func>
Tensor unary_float_op_kernel(const Tensor& self, Func func,
                             vecunary::VOp vec_op = vecunary::VOp::None,
                             vecunary::VParams vec_prm = {},
                             const Tensor* destination = nullptr) {
    const DType in_dt = self.dtype();
    if (vec_op != vecunary::VOp::None && vecunary::vec_ready() &&
        (in_dt == DType::Float32 || in_dt == DType::Float64) &&
        self.is_contiguous() && self.device().is_cpu() &&
        (destination == nullptr || destination->is_contiguous()) &&
        (self.dim() != 4 || !self.is_contiguous(MemoryFormat::ChannelsLast))) {
        Tensor result = destination != nullptr
            ? *destination
            : empty_like_in_input_order(self, in_dt);
        const int64_t n = self.numel();
        if (n == 0) return result;
        if (in_dt == DType::Float32) {
            const float* src = self.data_ptr<float>();
            float* dst = result.data_ptr<float>();
            if (n <= kUnaryGrain) {
                vecunary::run_f32(vec_op, vec_prm, src, dst, 0, n);
            } else {
                parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                    vecunary::run_f32(vec_op, vec_prm, src, dst, begin, end);
                });
            }
        } else {
            const double* src = self.data_ptr<double>();
            double* dst = result.data_ptr<double>();
            if (n <= kUnaryGrain) {
                vecunary::run_f64(vec_op, vec_prm, src, dst, 0, n);
            } else {
                parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                    vecunary::run_f64(vec_op, vec_prm, src, dst, begin, end);
                });
            }
        }
        return result;
    }

    DType out_dtype = in_dt;
    if (isIntegralType(out_dtype, /*includeBool=*/true)) {
        out_dtype = DType::Float32;
    }
    // A caller that has already judged its own destination hands it over, so the
    // pass writes where the values have to end up instead of being copied there.
    Tensor result = destination != nullptr
        ? *destination
        : empty_like_in_input_order(self, out_dtype);
    int64_t n = self.numel();

    // Vector fast paths cover f32/f64 plus the widen-compute-narrow f16/bf16
    // kernels; integral inputs stay on the scalar-lambda fallback.
    const bool vec_ok = vecunary::vec_ready() && vec_op != vecunary::VOp::None
        && (self.dtype() == DType::Float32 || self.dtype() == DType::Float64
            || self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16);
    const bool contiguous_path = flat_layout_pair(self, result);

    if (isIntegralType(self.dtype(), /*includeBool=*/true)) {
        // Input int, Output float
        #define INT_CASE(ctype, name) \
        case DType::name: { \
            float* dst = result.data_ptr<float>(); \
            if (!contiguous_path) { \
                const bool strided = strided_unary_loop( \
                    self, result, /*min_run=*/1, \
                    [&](const char* sp, int64_t sstep, char* dp, int64_t len) { \
                        float* d = reinterpret_cast<float*>(dp); \
                        for (int64_t i = 0; i < len; ++i) { \
                            ctype v; \
                            std::memcpy(&v, sp + i * sstep, sizeof(ctype)); \
                            d[i] = static_cast<float>(func(static_cast<float>(v))); \
                        } \
                    }); \
                if (strided) break; \
            } \
            Tensor self_contig = contiguous_path ? self : self.contiguous(); \
            const ctype* src = self_contig.data_ptr<ctype>(); \
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) { \
            for(int64_t i = begin; i < end; ++i) dst[i] = static_cast<float>(func(static_cast<float>(src[i]))); \
            }); \
            break; \
        }
        switch (self.dtype()) {
            // Only the integral and boolean dtypes reach this branch; a case
            // per float dtype would be two more instantiated loops per map for
            // nothing.
            TENSORPLAY_FORALL_INT_TYPES(INT_CASE)
            // Bool carries only 0 and 1, and the same widening applies.
            INT_CASE(bool, Bool)
            default: TP_THROW(TypeError, "Unsupported dtype");
        }
        #undef INT_CASE
    } else if (self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16) {
        int64_t n = self.numel();
        if (self.dtype() == DType::Float16) {
            Half* dst = result.data_ptr<Half>();
            if (!contiguous_path) {
                const bool strided = strided_unary_loop(
                    self, result, /*min_run=*/(vec_ok && vecunary::f16c_available()) ? 8 : 1,
                    [&](const char* sp, int64_t sstep, char* dp, int64_t len) {
                        Half* d = reinterpret_cast<Half*>(dp);
                        if (sstep == 2 && vec_ok && vecunary::f16c_available()) {
                            vecunary::run_f16(vec_op, vec_prm,
                                              reinterpret_cast<const uint16_t*>(sp),
                                              reinterpret_cast<uint16_t*>(d), 0, len);
                        } else {
                            for (int64_t i = 0; i < len; ++i) {
                                Half h;
                                std::memcpy(&h, sp + i * sstep, sizeof(Half));
                                d[i] = static_cast<Half>(func(static_cast<float>(h)));
                            }
                        }
                    });
                if (strided) return result;
            }
            const Half* src = contiguous_path
                ? self.data_ptr<Half>() : self.contiguous().data_ptr<Half>();
            if (vec_ok && vecunary::f16c_available()) {
                parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                vecunary::run_f16(vec_op, vec_prm,
                                  reinterpret_cast<const uint16_t*>(src),
                                  reinterpret_cast<uint16_t*>(dst), begin, end);
                });
            } else {
                parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                for(int64_t i = begin; i < end; ++i) dst[i] = static_cast<Half>(func(static_cast<float>(src[i])));
                });
            }
        } else {
            BFloat16* dst = result.data_ptr<BFloat16>();
            if (!contiguous_path) {
                const bool strided = strided_unary_loop(
                    self, result, /*min_run=*/vec_ok ? 8 : 1,
                    [&](const char* sp, int64_t sstep, char* dp, int64_t len) {
                        BFloat16* d = reinterpret_cast<BFloat16*>(dp);
                        if (sstep == 2 && vec_ok) {
                            vecunary::run_bf16(vec_op, vec_prm,
                                               reinterpret_cast<const uint16_t*>(sp),
                                               reinterpret_cast<uint16_t*>(d), 0, len);
                        } else {
                            for (int64_t i = 0; i < len; ++i) {
                                BFloat16 h;
                                std::memcpy(&h, sp + i * sstep, sizeof(BFloat16));
                                d[i] = static_cast<BFloat16>(func(static_cast<float>(h)));
                            }
                        }
                    });
                if (strided) return result;
            }
            const BFloat16* src = contiguous_path
                ? self.data_ptr<BFloat16>() : self.contiguous().data_ptr<BFloat16>();
            if (vec_ok) {
                parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                vecunary::run_bf16(vec_op, vec_prm,
                                   reinterpret_cast<const uint16_t*>(src),
                                   reinterpret_cast<uint16_t*>(dst), begin, end);
                });
            } else {
                parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                for(int64_t i = begin; i < end; ++i) dst[i] = static_cast<BFloat16>(func(static_cast<float>(src[i])));
                });
            }
        }
    } else {
        // Input float, Output float
        #define FLOAT_CASE(ctype, name) \
        case DType::name: { \
            ctype* dst = result.data_ptr<ctype>(); \
            if (!contiguous_path) { \
                const bool strided = strided_unary_loop( \
                    self, result, /*min_run=*/vec_ok ? 8 : 1, \
                    [&](const char* sp, int64_t sstep, char* dp, int64_t len) { \
                        ctype* d = reinterpret_cast<ctype*>(dp); \
                        if (sstep == static_cast<int64_t>(sizeof(ctype))) { \
                            const ctype* s = reinterpret_cast<const ctype*>(sp); \
                            for (int64_t i = 0; i < len; ++i) d[i] = func(s[i]); \
                        } else { \
                            for (int64_t i = 0; i < len; ++i) { \
                                ctype v; \
                                std::memcpy(&v, sp + i * sstep, sizeof(ctype)); \
                                d[i] = func(v); \
                            } \
                        } \
                    }); \
                if (strided) break; \
            } \
            Tensor self_contig = contiguous_path ? self : self.contiguous(); \
            const ctype* src = self_contig.data_ptr<ctype>(); \
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) { \
            for(int64_t i = begin; i < end; ++i) dst[i] = func(src[i]); \
            }); \
            break; \
        }
        switch (self.dtype()) {
            case DType::Float32: {
                 float* dst = result.data_ptr<float>();
                 if (!contiguous_path) {
                     const bool strided = strided_unary_loop(
                         self, result, /*min_run=*/vec_ok ? 8 : 1,
                         [&](const char* sp, int64_t sstep, char* dp, int64_t len) {
                             float* d = reinterpret_cast<float*>(dp);
                             if (sstep == 4) {
                                 const float* s = reinterpret_cast<const float*>(sp);
                                 if (vec_ok) {
                                     vecunary::run_f32(vec_op, vec_prm, s, d, 0, len);
                                 } else {
                                     for (int64_t i = 0; i < len; ++i) d[i] = func(s[i]);
                                 }
                             } else {
                                 for (int64_t i = 0; i < len; ++i) {
                                     float v;
                                     std::memcpy(&v, sp + i * sstep, sizeof(float));
                                     d[i] = func(v);
                                 }
                             }
                         });
                     if (strided) break;
                 }
                 Tensor self_contig = contiguous_path ? self : self.contiguous();
                 const float* src = self_contig.data_ptr<float>();
#if defined(_M_X64)
                 // Tier-compiled transcendental walk: the vector bodies in
                 // VecUnary.h need GCC target attributes, so the same chunk is
                 // answered by UnaryVecKernelsImpl.cpp at this host's width.
                 // An op without a tier body falls back per chunk.
                 if (vec_op != vecunary::VOp::None) {
                     const int uop = static_cast<int>(vec_op);
                     const int udt = static_cast<int>(DType::Float32);
                     // Drawn ranges rather than an even split prevent a single
                     // straggling worker from holding up a 1M element unary call.
                     parallel_for_balanced(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                         if (!unary_vec_stub(DeviceType::CPU, src, dst, begin,
                                             end, uop, vec_prm.p0, vec_prm.p1,
                                             vec_prm.p2, udt)) {
                             for (int64_t i = begin; i < end; ++i) {
                                 dst[i] = func(src[i]);
                             }
                         }
                     });
                     break;
                 }
#endif
                 if (vec_ok) {
                     parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                         vecunary::run_f32(vec_op, vec_prm, src, dst, begin, end);
                     });
                     break;
                 }
                 parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) { \
                 for(int64_t i = begin; i < end; ++i) dst[i] = func(src[i]);
                 });
                 break;
            }
            case DType::Float64: {
                 double* dst = result.data_ptr<double>();
                 if (!contiguous_path) {
                     const bool strided = strided_unary_loop(
                         self, result, /*min_run=*/vec_ok ? 8 : 1,
                         [&](const char* sp, int64_t sstep, char* dp, int64_t len) {
                             double* d = reinterpret_cast<double*>(dp);
                             if (sstep == 8) {
                                 const double* s = reinterpret_cast<const double*>(sp);
                                 if (vec_ok) {
                                     vecunary::run_f64(vec_op, vec_prm, s, d, 0, len);
                                 } else {
                                     for (int64_t i = 0; i < len; ++i) d[i] = func(s[i]);
                                 }
                             } else {
                                 for (int64_t i = 0; i < len; ++i) {
                                     double v;
                                     std::memcpy(&v, sp + i * sstep, sizeof(double));
                                     d[i] = func(v);
                                 }
                             }
                         });
                     if (strided) break;
                 }
                 Tensor self_contig = contiguous_path ? self : self.contiguous();
                 const double* src = self_contig.data_ptr<double>();
                 if (vec_ok) {
                     parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) { \
                     vecunary::run_f64(vec_op, vec_prm, src, dst, begin, end);
                     });
                     break;
                 }
                 parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) { \
                 for(int64_t i = begin; i < end; ++i) dst[i] = func(src[i]);
                 });
                 break;
            }
            default: TP_THROW(TypeError, "Unsupported dtype (expected float)");
        }
        #undef FLOAT_CASE
    }

    return result;
}

// Writes the map of `self` into a destination the caller holds.  Where the
// destination can take the pass directly, no result tensor is made and nothing
// is copied; everywhere else -- a cast, a different shape, a destination that
// reaches the source's bytes by another step, a dtype the allocating kernel
// handles by some other route (complex, quantized) -- the value is computed by
// that same kernel and handed over.  `allocating` is whatever spells the same
// map in the form that fills a fresh tensor, so a map carrying parameters can
// hand its own bound values to both spellings.
template<typename Func, typename Alloc>
Tensor& unary_float_out_kernel(const Tensor& self, Tensor& out,
                               Alloc allocating, Func func,
                               vecunary::VOp vec_op,
                               vecunary::VParams vec_prm = {}) {
    // A boolean operand goes to the allocating kernel, which decides whether
    // the map widens it or refuses it; the single pass below answers every map
    // the same way.
    if (self.dtype() == DType::Bool) {
        return write_out(out, allocating(self));
    }
    const DType want = isIntegralType(self.dtype())
                           ? DType::Float32
                           : self.dtype();
    const bool plain_float =
        !isComplexType(self.dtype()) && !isQuantizedType(self.dtype());
    if (plain_float && destination_writable(self, out, want)) {
        unary_float_op_kernel(self, func, vec_op, vec_prm, &out);
        return out;
    }
    return write_out(out, allocating(self));
}

// The same judgment for the ops that keep their input's dtype.  `straight` says
// that the single pass below is what the allocating kernel does for this dtype;
// where it is not -- an integral input that floor leaves alone, a complex input,
// a destination the judge rejects -- the value comes from that kernel and is
// handed over.
template<typename Func, typename Alloc>
Tensor& unary_out_kernel(const Tensor& self, Tensor& out,
                         Alloc allocating, Func func,
                         vecunary::VOp vec_op,
                         vecunary::VParams vec_prm = {},
                         bool straight = true) {
    const bool one_pass = straight && !isComplexType(self.dtype()) &&
                          !isQuantizedType(self.dtype());
    if (one_pass && destination_writable(self, out, self.dtype())) {
        unary_op_kernel(self, func, vec_op, vec_prm, &out);
        return out;
    }
    return write_out(out, allocating(self));
}

// The same judgment for the maps whose composite keeps the answer's width: a
// destination of another dtype or on another device is refused there rather than
// cast, and only a destination of another shape is grown.  The single pass is
// offered first; a destination it cannot take is served this hand-over, so the
// refusals stay what the composite made.
template<typename Func, typename Alloc>
Tensor& unary_float_strict_out_kernel(const Tensor& self, Tensor& out,
                                      const char* op, Alloc allocating, Func func,
                                      vecunary::VOp vec_op,
                                      vecunary::VParams vec_prm = {}) {
    // A boolean operand goes to the allocating kernel, which decides whether
    // the map widens it or refuses it; the single pass below answers every map
    // the same way.
    if (self.dtype() == DType::Bool) {
        return write_out(out, allocating(self));
    }
    const DType want = isIntegralType(self.dtype())
                           ? DType::Float32
                           : self.dtype();
    const bool plain_float =
        !isComplexType(self.dtype()) && !isQuantizedType(self.dtype());
    if (plain_float && destination_writable(self, out, want)) {
        unary_float_op_kernel(self, func, vec_op, vec_prm, &out);
        return out;
    }
    Tensor value = allocating(self);
    if (!out.defined()) {
        out = std::move(value);
        return out;
    }
    if (out.dtype() != value.dtype()) {
        TP_THROW(TypeError, op, ": output dtype must match input dtype");
    }
    if (out.device() != value.device()) {
        TP_THROW(DeviceMismatchError,
                 op, ": output device must match input device");
    }
    const auto target = static_cast<std::vector<int64_t>>(value.shape());
    if (static_cast<std::vector<int64_t>>(out.shape()) != target) {
        out.resize_(target);
    }
    out.copy_(value);
    return out;
}


// Vectorized complex unary fast path (cpu/VecComplex.h): contiguous
// Complex{Float,Double} inputs run the AVX2+libmvec cores; reduced complexes,
// non-contiguous input and pre-AVX2 hosts keep the scalar driver below.
template <typename F>
inline Tensor cplx_unary_vec(const Tensor& self, veccomplex::Op op, F fb) {
    if ((self.dtype() == DType::ComplexFloat ||
         self.dtype() == DType::ComplexDouble) &&
        self.is_contiguous() && self.numel() > 0 &&
        veccomplex::unary_supported(op) && veccomplex::avx2_available()) {
        Tensor out = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), self.dtype(),
            self.device());
        if (veccomplex::try_unary(self.data_ptr(), out.data_ptr(),
                                  self.numel(), self.dtype(), op))
            return out;
    }
    return complex_unary_op_kernel(self, fb);
}

// True when every logical element of `t` reads the same storage element
// (e.g. a 0-dim scalar or a scalar expanded to an arbitrary shape with
// 0-strides along all non-singleton dimensions). Lets backward kernels avoid
// materializing a contiguous copy of broadcast gradients from sum()/mean().
inline bool is_zero_stride_scalar(const Tensor& t) {
    if (t.numel() == 0) return false;
    const int64_t nd = t.dim();
    for (int64_t d = 0; d < nd; ++d) {
        if (t.size(d) > 1 && t.stride(d) != 0) return false;
    }
    return true;
}

// The type an activation computes in: double for double, float for the rest
// (reduced-precision inputs widen to float, as their vector paths do).
template <typename T>
using activation_math_t = std::conditional_t<std::is_same_v<T, double>, double, float>;

template<typename Func>
Tensor activation_backward_kernel(const Tensor& grad_output, const Tensor& self, Func func) {
    DType out_dtype = grad_output.dtype();
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(grad_output.shape()), out_dtype, grad_output.device());
    int64_t n = grad_output.numel();
    if (n == 0) return result;

    const bool grad_scalar = is_zero_stride_scalar(grad_output);
    Tensor grad_contig = grad_scalar ? grad_output : grad_output.contiguous();
    Tensor self_contig = self.contiguous();

    #define BACKWARD_CASE(ctype, name) \
    case DType::name: { \
        const ctype* dy = grad_contig.data_ptr<ctype>(); \
        const ctype* x = self_contig.data_ptr<ctype>(); \
        ctype* dst = result.data_ptr<ctype>(); \
        if (grad_scalar) { \
            const auto g0 = static_cast<activation_math_t<ctype>>(dy[0]); \
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) { \
                for (int64_t i = begin; i < end; ++i) { \
                    using M = activation_math_t<ctype>; \
                    dst[i] = static_cast<ctype>(func(g0, static_cast<M>(x[i]))); \
                } \
            }); \
        } else { \
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) { \
                for (int64_t i = begin; i < end; ++i) { \
                    using M = activation_math_t<ctype>; \
                    dst[i] = static_cast<ctype>(func(static_cast<M>(dy[i]), static_cast<M>(x[i]))); \
                } \
            }); \
        } \
        break; \
    }
    switch (out_dtype) {
        TENSORPLAY_FORALL_SCALAR_TYPES(BACKWARD_CASE)
        default: TP_THROW(TypeError, "Unsupported dtype for activation backward");
    }
    #undef BACKWARD_CASE
    return result;
}

// Hands a computed gradient to the tensor the caller holds.  Most of these maps
// are served by a backend-neutral form that refuses a destination of a width it
// does not answer at, so that refusal is kept here; the few served by a plain
// copy take a safe cast into the destination instead.  Either way a destination
// of another shape is resized before the values move in.
inline Tensor& write_backward_out(const char* op, Tensor value, Tensor& grad_input,
                                  bool refuse_a_cast) {
    if (!grad_input.defined()) {
        grad_input = std::move(value);
        return grad_input;
    }
    if (!refuse_a_cast) return write_out(grad_input, value);
    if (grad_input.dtype() != value.dtype()) {
        TP_THROW(TypeError, op, ": output dtype must match input dtype");
    }
    if (grad_input.device() != value.device()) {
        TP_THROW(DeviceMismatchError, op, ": output device must match input device");
    }
    const auto target = static_cast<std::vector<int64_t>>(value.shape());
    if (static_cast<std::vector<int64_t>>(grad_input.shape()) != target) {
        grad_input.resize_(target);
    }
    grad_input.copy_(value);
    return grad_input;
}

// The same map with the gradient the caller already holds.  A backward map reads
// the incoming gradient and the value the forward saved at the same position, so
// it is the two operands' own order that defines the answer; when the destination
// is the width and shape that pair answers at, the iterator walks it in whatever
// layout it arrives in -- including one of the operands itself, which the
// iterator judges -- and the gradient is stored once, into the caller's buffer.
// An operand pair the map is not defined on (two widths, two shapes) and a
// destination that needs a cast or a resize take the value from the allocating
// map, so the answer never depends on which of the two routes ran.
template <typename Alloc, typename Func>
Tensor& activation_backward_out_kernel(const Tensor& grad_output, const Tensor& self,
                                       Tensor& grad_input, const char* op,
                                       Alloc allocating, Func func,
                                       bool refuse_a_cast) {
    const DType want = grad_output.dtype();
    const std::vector<int64_t> shape =
        static_cast<std::vector<int64_t>>(grad_output.shape());
    if (!isComplexType(want) && !isQuantizedType(want) && self.dtype() == want &&
        static_cast<std::vector<int64_t>>(self.shape()) == shape &&
        destination_takes(grad_input, grad_output.device(), want, shape)) {
        ti_apply_binary(grad_input, grad_output, self, func);
        return grad_input;
    }
    return write_backward_out(op, allocating(grad_output, self), grad_input,
                              refuse_a_cast);
}


} // namespace cpu
} // namespace tensorplay
