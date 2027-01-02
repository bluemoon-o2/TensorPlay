// BLAS-level products outside the matmul family proper: addbmm, addmv,
// addr, vdot.  Native device implementations; the GEMV-shaped work runs
// through the shared cuBLAS GEMM wrapper (N = 1), addr is one elementwise
// pass, and vdot uses the conjugating/non-conjugating BLAS dot kernels.

#include "Tensor.h"
#include "TypePromotion.h"
#include "CUDAContext.h"
#include "CUDARuntime.h"
#include "CudaGemm.h"
#include "../BlasComposite.h"
#include "Exception.h"
#include "Scalar.h"
#include "Utils.h"
#include "Complex.h"
#include "Half.h"
#include "BFloat16.h"
#include "StreamingAccess.cuh"

#include <cublas_v2.h>
#include <cuComplex.h>
#include <cuda_runtime.h>
#if !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM) && !defined(USE_DCU) && !defined(USE_COREX)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

#include <vector>
#include <algorithm>
#include <cmath>

namespace tensorplay {
namespace cuda {

namespace {

#define CUBLAS_CHECK(condition)                                              \
    do {                                                                     \
        const cublasStatus_t _tp_cublas_status = (condition);                \
        if (_tp_cublas_status != CUBLAS_STATUS_SUCCESS) {                    \
            TP_THROW(RuntimeError,                                           \
                     "cuBLAS Error " +                                       \
                         std::to_string(static_cast<int>(_tp_cublas_status))); \
        }                                                                    \
    } while (0)

#define CUDA_CHECK(condition)                                                \
    do {                                                                     \
        const cudaError_t _tp_cuda_err = (condition);                        \
        if (_tp_cuda_err != cudaSuccess) {                                   \
            TP_THROW(RuntimeError,                                           \
                     "CUDA Error: " + std::string(cudaGetErrorString(        \
                         _tp_cuda_err)));                                    \
        }                                                                    \
    } while (0)

constexpr int kThreads = 256;

inline dim3 element_grid(int64_t work) {
    return dim3(static_cast<unsigned>((work + kThreads - 1) / kThreads));
}

// Whether all three operands are floating -- what the kernels here serve,
// mixed precisions included; complex, whole-number and truth-value operands
// are composed from the products.
bool all_floating(const Tensor& self, const Tensor& a, const Tensor& b) {
    return isFloatingType(self.dtype()) && isFloatingType(a.dtype()) && isFloatingType(b.dtype());
}

template <typename T, typename AccT>
__device__ __forceinline__ AccT addr_to_acc(T v) {
    return static_cast<AccT>(v);
}

template <typename T, typename AccT>
__device__ __forceinline__ T addr_from_acc(AccT v) {
    return static_cast<T>(v);
}

// 2-D row-tiled strided kernel: eliminates 64-bit i/k and i%k divisions,
// skips reading self entirely when BETA_ZERO is true (so self NaN/Inf cannot
// propagate), and casts mixed floating inputs directly in registers.
template <typename OutT, typename SelfT, typename V1T, typename V2T,
          typename AccT, bool BETA_ZERO>
__global__ void addr_strided_kernel(
    int64_t m, int64_t k,
    int64_t self_sr, int64_t self_sc, int64_t v1_s, int64_t v2_s,
    AccT beta, AccT alpha,
    const SelfT* self_p, const V1T* v1, const V2T* v2, OutT* out) {
    for (int64_t r = static_cast<int64_t>(blockIdx.y); r < m;
         r += static_cast<int64_t>(gridDim.y)) {
        const AccT av = alpha * addr_to_acc<V1T, AccT>(v1[r * v1_s]);
        const SelfT* self_row = BETA_ZERO ? nullptr : (self_p + r * self_sr);
        OutT* out_row = out + r * k;
        for (int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             c < k; c += static_cast<int64_t>(blockDim.x) * gridDim.x) {
            const AccT prod = av * addr_to_acc<V2T, AccT>(v2[c * v2_s]);
            if constexpr (BETA_ZERO) {
                out_row[c] = addr_from_acc<OutT, AccT>(prod);
            } else {
                out_row[c] = addr_from_acc<OutT, AccT>(
                    beta * addr_to_acc<SelfT, AccT>(self_row[c * self_sc]) + prod);
            }
        }
    }
}

// 16-byte vectorized contiguous kernel for matching dtypes when rows are
// 16-byte aligned (float4 for fp32, uint4 packing 8 values for fp16/bf16).
template <bool BETA_ZERO>
__global__ void addr_vec4_f32_kernel(
    int64_t m, int64_t k4, float beta, float alpha,
    const float4* self_p, const float* __restrict__ v1,
    const float4* __restrict__ v2, float4* out) {
    for (int64_t r = static_cast<int64_t>(blockIdx.y); r < m;
         r += static_cast<int64_t>(gridDim.y)) {
        const float av = alpha * v1[r];
        const float4* self_row = BETA_ZERO ? nullptr : (self_p + r * k4);
        float4* out_row = out + r * k4;
        for (int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             c < k4; c += static_cast<int64_t>(blockDim.x) * gridDim.x) {
            const float4 vv = v2[c];
            float4 res;
            if constexpr (BETA_ZERO) {
                res.x = av * vv.x;
                res.y = av * vv.y;
                res.z = av * vv.z;
                res.w = av * vv.w;
            } else {
                const float4 sv = tp_ldcs(self_row + c);
                res.x = fmaf(av, vv.x, beta * sv.x);
                res.y = fmaf(av, vv.y, beta * sv.y);
                res.z = fmaf(av, vv.z, beta * sv.z);
                res.w = fmaf(av, vv.w, beta * sv.w);
            }
            tp_stcs(out_row + c, res);
        }
    }
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM) && !defined(USE_DCU) && !defined(USE_COREX)
template <typename T, bool BETA_ZERO>
__global__ void addr_vec8_h16_kernel(
    int64_t m, int64_t k8, float beta, float alpha,
    const uint4* self_p, const T* __restrict__ v1,
    const uint4* __restrict__ v2, uint4* out) {
    for (int64_t r = static_cast<int64_t>(blockIdx.y); r < m;
         r += static_cast<int64_t>(gridDim.y)) {
        const float av = alpha * static_cast<float>(v1[r]);
        const uint4* self_row = BETA_ZERO ? nullptr : (self_p + r * k8);
        uint4* out_row = out + r * k8;
        for (int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             c < k8; c += static_cast<int64_t>(blockDim.x) * gridDim.x) {
            const uint4 vv = v2[c];
            const uint4 sv = BETA_ZERO ? make_uint4(0, 0, 0, 0)
                                       : tp_ldcs(self_row + c);
            uint4 res;
            const uint32_t* vp = reinterpret_cast<const uint32_t*>(&vv);
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(&sv);
            uint32_t* rp = reinterpret_cast<uint32_t*>(&res);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 vf;
                float2 sf;
                if constexpr (std::is_same_v<T, Half>) {
                    vf = __half22float2(*reinterpret_cast<const __half2*>(vp + i));
                    sf = BETA_ZERO
                             ? make_float2(0.0f, 0.0f)
                             : __half22float2(*reinterpret_cast<const __half2*>(sp + i));
                } else {
                    vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp + i));
                    sf = BETA_ZERO
                             ? make_float2(0.0f, 0.0f)
                             : __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sp + i));
                }
                const float2 rf = BETA_ZERO
                    ? make_float2(av * vf.x, av * vf.y)
                    : make_float2(fmaf(av, vf.x, beta * sf.x),
                                  fmaf(av, vf.y, beta * sf.y));
                if constexpr (std::is_same_v<T, Half>) {
                    const __half2 packed = __float22half2_rn(rf);
                    rp[i] = *reinterpret_cast<const uint32_t*>(&packed);
                } else {
                    const __nv_bfloat162 packed = __float22bfloat162_rn(rf);
                    rp[i] = *reinterpret_cast<const uint32_t*>(&packed);
                }
            }
            tp_stcs(out_row + c, res);
        }
    }
}
#endif

template <typename OutT, typename SelfT, typename V1T, typename V2T, typename AccT>
void launch_addr_typed(int64_t m, int64_t k,
                       int64_t self_sr, int64_t self_sc, int64_t v1_s, int64_t v2_s,
                       const SelfT* self_p, const V1T* v1_p, const V2T* v2_p,
                       OutT* out_p, double beta_v, double alpha_v) {
    if (m == 0 || k == 0) return;
    const auto stream = getCurrentCUDAStream().stream();
    const bool beta_zero = (beta_v == 0.0);
    const AccT beta = static_cast<AccT>(beta_v);
    const AccT alpha = static_cast<AccT>(alpha_v);
    const unsigned grid_y = static_cast<unsigned>(std::min<int64_t>(m, 65535));
    const bool self_contig = (self_sc == 1 && self_sr == k);
    const bool vec_ok =
        std::is_same_v<OutT, SelfT> && std::is_same_v<OutT, V1T> &&
        std::is_same_v<OutT, V2T> && (beta_zero || self_contig) &&
        v1_s == 1 && v2_s == 1 &&
        ((reinterpret_cast<uintptr_t>(out_p) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(v2_p) & 15u) == 0) &&
        (beta_zero || ((reinterpret_cast<uintptr_t>(self_p) & 15u) == 0));
    if (vec_ok) {
        if constexpr (std::is_same_v<OutT, float>) {
            if ((k & 3) == 0) {
                const int64_t k4 = k >> 2;
                const unsigned gx = static_cast<unsigned>(
                    std::min<int64_t>((k4 + kThreads - 1) / kThreads, 65535));
                const dim3 grid(std::max<unsigned>(1, gx), grid_y);
                if (beta_zero) {
                    addr_vec4_f32_kernel<true><<<grid, kThreads, 0, stream>>>(
                        m, k4, beta, alpha, nullptr, v1_p,
                        reinterpret_cast<const float4*>(v2_p),
                        reinterpret_cast<float4*>(out_p));
                } else {
                    addr_vec4_f32_kernel<false><<<grid, kThreads, 0, stream>>>(
                        m, k4, beta, alpha,
                        reinterpret_cast<const float4*>(self_p), v1_p,
                        reinterpret_cast<const float4*>(v2_p),
                        reinterpret_cast<float4*>(out_p));
                }
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
#if !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM) && !defined(USE_DCU) && !defined(USE_COREX)
        if constexpr (std::is_same_v<OutT, Half> || std::is_same_v<OutT, BFloat16>) {
            if ((k & 7) == 0) {
                const int64_t k8 = k >> 3;
                const unsigned gx = static_cast<unsigned>(
                    std::min<int64_t>((k8 + kThreads - 1) / kThreads, 65535));
                const dim3 grid(std::max<unsigned>(1, gx), grid_y);
                if (beta_zero) {
                    addr_vec8_h16_kernel<OutT, true><<<grid, kThreads, 0, stream>>>(
                        m, k8, beta, alpha, nullptr, v1_p,
                        reinterpret_cast<const uint4*>(v2_p),
                        reinterpret_cast<uint4*>(out_p));
                } else {
                    addr_vec8_h16_kernel<OutT, false><<<grid, kThreads, 0, stream>>>(
                        m, k8, beta, alpha,
                        reinterpret_cast<const uint4*>(self_p), v1_p,
                        reinterpret_cast<const uint4*>(v2_p),
                        reinterpret_cast<uint4*>(out_p));
                }
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
#endif
    }
    const unsigned gx = static_cast<unsigned>(
        std::min<int64_t>((k + kThreads - 1) / kThreads, 65535));
    const dim3 grid(std::max<unsigned>(1, gx), grid_y);
    if (beta_zero) {
        addr_strided_kernel<OutT, SelfT, V1T, V2T, AccT, true>
            <<<grid, kThreads, 0, stream>>>(
                m, k, self_sr, self_sc, v1_s, v2_s, beta, alpha,
                self_p, v1_p, v2_p, out_p);
    } else {
        addr_strided_kernel<OutT, SelfT, V1T, V2T, AccT, false>
            <<<grid, kThreads, 0, stream>>>(
                m, k, self_sr, self_sc, v1_s, v2_s, beta, alpha,
                self_p, v1_p, v2_p, out_p);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_addr_direct(const Tensor& self_b, const Tensor& v1, const Tensor& v2,
                        Tensor& out, double beta_v, double alpha_v) {
    const int64_t m = out.size(0), k = out.size(1);
    if (m == 0 || k == 0) return;
    const DType dt = out.dtype();
    const bool same =
        self_b.dtype() == dt && v1.dtype() == dt && v2.dtype() == dt;
    const Tensor s_t = (same || beta_v == 0.0 || self_b.dtype() == dt)
        ? self_b : self_b.to(dt);
    const Tensor v1_t = (same || v1.dtype() == dt) ? v1 : v1.to(dt);
    const Tensor v2_t = (same || v2.dtype() == dt) ? v2 : v2.to(dt);
    const int64_t s_sr = (beta_v == 0.0) ? 0 : s_t.stride(0);
    const int64_t s_sc = (beta_v == 0.0) ? 0 : s_t.stride(1);
    const int64_t v1_s = v1_t.stride(0);
    const int64_t v2_s = v2_t.stride(0);
    switch (dt) {
        case DType::Float32:
            launch_addr_typed<float, float, float, float, float>(
                m, k, s_sr, s_sc, v1_s, v2_s,
                beta_v == 0.0 ? nullptr : s_t.data_ptr<float>(),
                v1_t.data_ptr<float>(), v2_t.data_ptr<float>(),
                out.data_ptr<float>(), beta_v, alpha_v);
            break;
        case DType::Float64:
            launch_addr_typed<double, double, double, double, double>(
                m, k, s_sr, s_sc, v1_s, v2_s,
                beta_v == 0.0 ? nullptr : s_t.data_ptr<double>(),
                v1_t.data_ptr<double>(), v2_t.data_ptr<double>(),
                out.data_ptr<double>(), beta_v, alpha_v);
            break;
        case DType::Float16:
            launch_addr_typed<Half, Half, Half, Half, float>(
                m, k, s_sr, s_sc, v1_s, v2_s,
                beta_v == 0.0 ? nullptr : s_t.data_ptr<Half>(),
                v1_t.data_ptr<Half>(), v2_t.data_ptr<Half>(),
                out.data_ptr<Half>(), beta_v, alpha_v);
            break;
        case DType::BFloat16:
            launch_addr_typed<BFloat16, BFloat16, BFloat16, BFloat16, float>(
                m, k, s_sr, s_sc, v1_s, v2_s,
                beta_v == 0.0 ? nullptr : s_t.data_ptr<BFloat16>(),
                v1_t.data_ptr<BFloat16>(), v2_t.data_ptr<BFloat16>(),
                out.data_ptr<BFloat16>(), beta_v, alpha_v);
            break;
        default:
            TP_THROW(NotImplementedError, "addr: unsupported floating dtype on CUDA");
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// addmv: beta * self + alpha * (mat @ vec)
// ---------------------------------------------------------------------------

Tensor addmv_cuda(const Tensor& self, const Tensor& mat, const Tensor& vec,
                  const Scalar& beta, const Scalar& alpha) {
    if (!all_floating(self, mat, vec)) {
        return blas_composite::addmv(self, mat, vec, beta, alpha);
    }
    if (mat.dim() != 2) TP_THROW(RuntimeError, "addmv: mat must be a matrix");
    if (vec.dim() != 1) TP_THROW(RuntimeError, "addmv: vec must be a vector");
    const int64_t m = mat.size(0), k = mat.size(1);
    if (vec.numel() != k)
        TP_THROW(RuntimeError, "addmv: both args should have matching shapes");
    const DType dt = promoteTypes(promoteTypes(mat.dtype(), vec.dtype()), self.dtype());
    check_cublas_gemm_dtype(dt);
    const double alpha_v = alpha.toDouble();
    const double beta_v = beta.toDouble();

    Tensor mc = mat.dtype() == dt ? mat.contiguous() : mat.to(dt).contiguous();
    Tensor vc = vec.dtype() == dt ? vec.contiguous() : vec.to(dt).contiguous();
    // Seed y with the broadcast self; beta == 0 leaves y unread, so the seed
    // copy is skipped and the output stays uninitialized.
    Tensor result = beta_v != 0.0
        ? (self.dtype() == dt ? detail::contiguous_clone(self.expand({m}))
                              : detail::contiguous_clone(self.expand({m}).to(dt)))
        : Tensor::empty({m}, dt, mat.device());
    if (m == 0) return result;
    if (k == 0) {
        // Empty contraction: the product contributes nothing.
        if (beta_v == 0.0) result.zero_();
        return result;
    }
    Tensor v2d = vc.reshape({k, 1});
    Tensor y2d = result.reshape({m, 1});
    gemm_impl(mc, v2d, y2d, alpha_v, beta_v, nullptr);
    return result;
}

bool try_addmv_inplace(Tensor& self, const Tensor& mat, const Tensor& vec,
                       double beta, double alpha) {
    if (!all_floating(self, mat, vec)) return false;
    if (mat.dim() != 2 || vec.dim() != 1) return false;
    const int64_t m = mat.size(0), k = mat.size(1);
    if (vec.numel() != k) return false;
    // The seed must already be the destination vector in the promoted type:
    // anything else needs a reshape/convert, which the caller's copy fallback
    // handles at the same cost.
    const DType dt = promoteTypes(promoteTypes(mat.dtype(), vec.dtype()), self.dtype());
    if (self.dtype() != dt || self.dim() != 1 || self.size(0) != m ||
        !self.is_contiguous()) {
        return false;
    }
    if (m == 0) return true;
    if (k == 0) {
        // Empty contraction: the product contributes nothing and only the
        // seed's own weight survives.
        if (beta == 0.0) {
            self.zero_();
        } else if (beta != 1.0) {
            self.mul_(beta);
        }
        return true;
    }
    Tensor mc = mat.dtype() == dt ? mat.contiguous() : mat.to(dt).contiguous();
    Tensor vc = vec.dtype() == dt ? vec.contiguous() : vec.to(dt).contiguous();
    Tensor v2d = vc.reshape({k, 1});
    Tensor y2d = self.reshape({m, 1});
    gemm_impl(mc, v2d, y2d, alpha, beta, nullptr);
    return true;
}

// ---------------------------------------------------------------------------
// addbmm: beta * self + alpha * sum_i batch1[i] @ batch2[i]
// ---------------------------------------------------------------------------

Tensor addbmm_cuda(const Tensor& self, const Tensor& batch1, const Tensor& batch2,
                   const Scalar& beta_arg, const Scalar& alpha) {
    Scalar beta = beta_arg;
    if (!all_floating(self, batch1, batch2)) {
        return blas_composite::addbmm(self, batch1, batch2, beta, alpha);
    }
    if (batch1.dim() != 3) TP_THROW(RuntimeError, "batch1 must be a 3D tensor");
    if (batch2.dim() != 3) TP_THROW(RuntimeError, "batch2 must be a 3D tensor");
    if (batch1.size(0) != batch2.size(0) || batch1.size(2) != batch2.size(1)) {
        TP_THROW(RuntimeError, "Incompatible matrix sizes for bmm (",
                 batch1.size(1), "x", batch1.size(2), " and ",
                 batch2.size(1), "x", batch2.size(2), ")");
    }
    const int64_t b = batch1.size(0), n = batch1.size(1);
    const int64_t p = batch1.size(2), m = batch2.size(2);
    const DType dt = promoteTypes(batch1.dtype(), batch2.dtype());
    check_cublas_gemm_dtype(dt);
    const double beta_v = beta.toDouble();
    const double alpha_v = alpha.toDouble();

    if (b == 0 || p == 0) {
        Tensor result = dt == self.dtype()
            ? detail::contiguous_clone(self.expand({n, m}))
            : detail::contiguous_clone(self.expand({n, m}).to(dt));
        // No contraction happens, so the seed answers on its own at its own
        // weight: a standing seed is scaled by beta, and no weight at all
        // answers nothing rather than the seed's own numbers.
        if (beta_v == 0.0) {
            result.zero_();
        } else if (beta_v != 1.0) {
            result.mul_(beta);
        }
        return result;
    }
    Tensor b1 = batch1.dtype() == dt ? batch1.contiguous() : batch1.to(dt).contiguous();
    Tensor b2 = batch2.dtype() == dt ? batch2.contiguous() : batch2.to(dt).contiguous();
    // Run a single strided-batched GEMM plus reduction when the temporary
    // batch product fits comfortably in memory; this replaces b sequential
    // GEMM launches with one batched launch.
    if (b > 1 && n > 0 && m > 0 &&
        b <= (64LL << 20) / std::max<int64_t>(1, n * m)) {
        Tensor prod = Tensor::empty({b, n, m}, dt, b1.device());
        gemm_strided_batched_3d(b1, b2, prod, b, n, m, p,
                                static_cast<long long>(n) * p,
                                static_cast<long long>(p) * m,
                                alpha_v, 0.0);
        Tensor summed = prod.sum(0);
        if (beta_v == 0.0) {
            return summed;
        }
        Tensor result = dt == self.dtype()
            ? detail::contiguous_clone(self.expand({n, m}))
            : detail::contiguous_clone(self.expand({n, m}).to(dt));
        if (beta_v != 1.0) {
            result.mul_(beta);
        }
        result.add_(summed);
        return result;
    }
    Tensor result = dt == self.dtype()
        ? detail::contiguous_clone(self.expand({n, m}))
        : detail::contiguous_clone(self.expand({n, m}).to(dt));
    for (int64_t bi = 0; bi < b; ++bi) {
        gemm_impl(b1.select(0, bi), b2.select(0, bi), result,
                  alpha_v, bi == 0 ? beta_v : 1.0, nullptr);
    }
    return result;
}

// ---------------------------------------------------------------------------
// addr: beta * self + alpha * vec1 (outer) vec2
// ---------------------------------------------------------------------------

Tensor addr_cuda(const Tensor& self, const Tensor& vec1, const Tensor& vec2,
                 const Scalar& beta, const Scalar& alpha) {
    if (!all_floating(self, vec1, vec2)) {
        return blas_composite::addr(self, vec1, vec2, beta, alpha);
    }
    if (vec1.dim() != 1) {
        TP_THROW(RuntimeError, "addr: Expected 1-D argument vec1, but got ",
                 vec1.dim(), "-D");
    }
    if (vec2.dim() != 1) {
        TP_THROW(RuntimeError, "addr: Expected 1-D argument vec2, but got ",
                 vec2.dim(), "-D");
    }
    const int64_t m = vec1.size(0), k = vec2.size(0);
    const DType dt = promoteTypes(promoteTypes(vec1.dtype(), vec2.dtype()), self.dtype());
    blas_composite::check_scalar(dt, beta, "beta");
    blas_composite::check_scalar(dt, alpha, "alpha");
    const Tensor self_b = self.expand({m, k});
    Tensor out = Tensor::empty({m, k}, dt, self.device());
    launch_addr_direct(self_b, vec1, vec2, out, beta.toDouble(), alpha.toDouble());
    return out;
}

// ---------------------------------------------------------------------------
// vdot: conj(a) . b over the flattened operands
// ---------------------------------------------------------------------------

Tensor vdot_cuda(const Tensor& a_in, const Tensor& b_in) {
    Tensor a = a_in.contiguous().reshape({a_in.numel()});
    Tensor b = b_in.contiguous().reshape({b_in.numel()});
    if (a.numel() != b.numel()) TP_THROW(RuntimeError, "vdot: sizes don't match");
    const DType dt = a_in.dtype();
    Tensor bmatch = b.dtype() == dt ? b : b.to(dt).contiguous();
    Tensor result = Tensor::empty({}, dt, a.device());
    const int64_t n = a.numel();
    if (n == 0) return result.zero_();

    cublasHandle_t handle = CUDAContext::getCublasHandle();
    switch (dt) {
        case DType::Float32: {
            CublasPointerModeGuard mode_guard(handle, CUBLAS_POINTER_MODE_DEVICE);
            CUBLAS_CHECK(cublasSdot(handle, static_cast<int>(n),
                                    a.data_ptr<float>(), 1,
                                    bmatch.data_ptr<float>(), 1,
                                    result.data_ptr<float>()));
            return result;
        }
        case DType::Float64: {
            CublasPointerModeGuard mode_guard(handle, CUBLAS_POINTER_MODE_DEVICE);
            CUBLAS_CHECK(cublasDdot(handle, static_cast<int>(n),
                                    a.data_ptr<double>(), 1,
                                    bmatch.data_ptr<double>(), 1,
                                    result.data_ptr<double>()));
            return result;
        }
        case DType::Float16:
        case DType::BFloat16: {
            // fp32 accumulation contract, native storage for the scalar.
            CublasPointerModeGuard mode_guard(handle, CUBLAS_POINTER_MODE_DEVICE);
            const cudaDataType_t cuda_type =
                dt == DType::Float16 ? CUDA_R_16F : CUDA_R_16BF;
            CUBLAS_CHECK(cublasDotEx(handle, static_cast<int>(n),
                                     a.data_ptr(), cuda_type, 1,
                                     bmatch.data_ptr(), cuda_type, 1,
                                     result.data_ptr(), cuda_type, CUDA_R_32F));
            return result;
        }
        case DType::ComplexFloat: {
            // Conjugating dot: sum conj(a[i]) * b[i].
#if defined(USE_ROCM)
            // The HIP entry takes the result through an out-parameter
            // instead of returning it by value.
            hipComplex out_c;
            CUBLAS_CHECK(hipblasCdotc(
                handle, static_cast<int>(n),
                reinterpret_cast<const hipComplex*>(a.data_ptr<tensorplay::complex<float>>()), 1,
                reinterpret_cast<const hipComplex*>(bmatch.data_ptr<tensorplay::complex<float>>()), 1,
                &out_c));
            result = Tensor::full({}, Scalar(tensorplay::complex<float>(out_c.x, out_c.y)), dt, a.device());
#else
            cuComplex out;
            CUBLAS_CHECK(cublasCdotc(
                handle, static_cast<int>(n),
                reinterpret_cast<const cuComplex*>(a.data_ptr<tensorplay::complex<float>>()), 1,
                reinterpret_cast<const cuComplex*>(bmatch.data_ptr<tensorplay::complex<float>>()), 1,
                &out));
            result = Tensor::full({}, Scalar(tensorplay::complex<float>(out.x, out.y)), dt, a.device());
#endif
            return result;
        }
        case DType::ComplexDouble: {
#if defined(USE_ROCM)
            hipDoubleComplex out_z;
            CUBLAS_CHECK(hipblasZdotc(
                handle, static_cast<int>(n),
                reinterpret_cast<const hipDoubleComplex*>(a.data_ptr<tensorplay::complex<double>>()), 1,
                reinterpret_cast<const hipDoubleComplex*>(bmatch.data_ptr<tensorplay::complex<double>>()), 1,
                &out_z));
            result = Tensor::full({}, Scalar(tensorplay::complex<double>(out_z.x, out_z.y)), dt, a.device());
#else
            cuDoubleComplex out;
            CUBLAS_CHECK(cublasZdotc(
                handle, static_cast<int>(n),
                reinterpret_cast<const cuDoubleComplex*>(a.data_ptr<tensorplay::complex<double>>()), 1,
                reinterpret_cast<const cuDoubleComplex*>(bmatch.data_ptr<tensorplay::complex<double>>()), 1,
                &out));
            result = Tensor::full({}, Scalar(tensorplay::complex<double>(out.x, out.y)), dt, a.device());
#endif
            return result;
        }
        default:
            TP_THROW(NotImplementedError, "vdot: unsupported dtype on CUDA");
    }
}

Tensor& addr_out_cuda(const Tensor& self, const Tensor& vec1, const Tensor& vec2,
                      const Scalar& beta, const Scalar& alpha, Tensor& out) {
    // The kernel reads each input element before writing the matching output
    // element, so launching straight into the destination is race-free when
    // the destination already has the unbroadcast output shape (or beta == 0).
    if (all_floating(self, vec1, vec2) && vec1.dim() == 1 && vec2.dim() == 1 &&
        out.is_contiguous() && out.dim() == 2 &&
        out.size(0) == vec1.size(0) && out.size(1) == vec2.size(0) &&
        self.dim() == 2 && self.size(0) == vec1.size(0) &&
        self.size(1) == vec2.size(0) && self.is_contiguous()) {
        const DType dt = promoteTypes(promoteTypes(vec1.dtype(), vec2.dtype()), self.dtype());
        blas_composite::check_scalar(dt, beta, "beta");
        blas_composite::check_scalar(dt, alpha, "alpha");
        if (dt == out.dtype() &&
            (dt == DType::Float32 || dt == DType::Float64 ||
             dt == DType::Float16 || dt == DType::BFloat16)) {
            launch_addr_direct(self, vec1, vec2, out,
                               beta.toDouble(), alpha.toDouble());
            return out;
        }
    }
    out.copy_(addr_cuda(self, vec1, vec2, beta, alpha));
    return out;
}

TENSORPLAY_LIBRARY_IMPL(CUDA, Blas) {
    m.impl("addbmm", addbmm_cuda);
    m.impl("addmv", addmv_cuda);
    m.impl("addr", addr_cuda);
    m.impl("addr.out", addr_out_cuda);
    m.impl("vdot", vdot_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
