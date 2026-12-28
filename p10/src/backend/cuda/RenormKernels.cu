#include "ReduceKernels.cuh"
#include "CUDALoops.cuh"
#include "OutWrite.h"
#include "Half.h"
#include "BFloat16.h"

namespace tensorplay {
namespace cuda {

namespace {


Tensor renorm_composite_cuda(const Tensor& self, const Scalar& p, int64_t dim, const Scalar& maxnorm) {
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
    int64_t nd = self.dim();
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
    Tensor factors = ops::where(
        ops::gt(norms, Scalar(max_norm)),
        ops::div(
            Tensor::full_like(norms, Scalar(max_norm), norms.dtype(), norms.device()),
            ops::add(norms, Scalar(1e-7))),
        Scalar(1.0));
    Tensor result = ops::mul(self, factors);
    return result.dtype() == self.dtype() ? result : result.to(self.dtype());
}

// Destination form for real floating widths: one reduce for the slice norms,
// then a single elementwise pass that folds the cap-and-epsilon factor into
// the scale.  The pass walks contiguous storage and indexes the norms buffer
// per slice, so writing self in place reads each element exactly once.
// Everything else keeps the composite route.
namespace {

template <typename T>
__global__ void renorm_rows_l2_kernel(const T* input, T* output, int64_t columns,
                                      T max_norm) {
    __shared__ T partial[256];
    const int64_t base = static_cast<int64_t>(blockIdx.x) * columns;
    T sum = 0;
    for (int64_t col = threadIdx.x; col < columns; col += blockDim.x) {
        T value = input[base + col];
        sum += value * value;
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int step = 128; step; step >>= 1) {
        if (threadIdx.x < step) partial[threadIdx.x] += partial[threadIdx.x + step];
        __syncthreads();
    }
    T norm = ::sqrt(partial[0]);
    T factor = norm > max_norm ? max_norm / (norm + static_cast<T>(1e-7)) : T(1);
    for (int64_t col = threadIdx.x; col < columns; col += blockDim.x) {
        output[base + col] = input[base + col] * factor;
    }
}

// norms keeps one value per position along `dim` (every other axis reduced
// and kept as a size-1 axis): its flat slot is the element's index along dim.
template <typename T>
__global__ void renorm_apply_kernel(int64_t numel, int64_t slice_span,
                                    int64_t inner, const T* self,
                                    const T* norms, T* out, double max_norm) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; i < numel; i += stride) {
        const T n = norms[(i % slice_span) / inner];
        const T limit = static_cast<T>(max_norm);
        const T f = n > limit ? limit / (n + static_cast<T>(1e-7))
                              : static_cast<T>(1);
        out[i] = self[i] * f;
    }
}

}  // namespace

Tensor& renorm_out_cuda(const Tensor& self, const Scalar& p, int64_t dim,
                        const Scalar& maxnorm, Tensor& out) {
    const DType dt = self.dtype();
    if ((dt == DType::Float32 || dt == DType::Float64) &&
        self.is_contiguous() && out.is_contiguous() &&
        destination_takes(out, self.device(), dt,
                          static_cast<std::vector<int64_t>>(self.shape())) &&
        read_while_write_is_safe(self, out)) {
        if (p.isComplex()) TP_THROW(TypeError, "renorm: p must be real-valued");
        if (maxnorm.isComplex()) TP_THROW(TypeError, "renorm: maxnorm must be real-valued");
        const double pd = p.toDouble();
        const double max_norm = maxnorm.toDouble();
        if (!(pd > 0.0)) TP_THROW(ValueError, "renorm: norm order must be positive");
        if (!(max_norm >= 0.0)) TP_THROW(ValueError, "renorm: maxnorm must be non-negative");
        int64_t nd = self.dim();
        if (nd <= 1) TP_THROW(RuntimeError, "renorm: input must have at least 2 dimensions");
        dim = wrap_dim(dim, nd);
        if (nd == 2 && dim == 0 && pd == 2.0 && max_norm >= 0.0 &&
            self.size(0) >= 32 && self.size(0) <= 65535 &&
            self.size(1) > 0 && self.size(1) <= 4096) {
            auto stream = getCurrentCUDAStream().stream();
            if (dt == DType::Float64) {
                renorm_rows_l2_kernel<double><<<static_cast<unsigned>(self.size(0)), 256, 0, stream>>>(
                    self.data_ptr<double>(), out.data_ptr<double>(), self.size(1), max_norm);
            } else {
                renorm_rows_l2_kernel<float><<<static_cast<unsigned>(self.size(0)), 256, 0, stream>>>(
                    self.data_ptr<float>(), out.data_ptr<float>(), self.size(1), static_cast<float>(max_norm));
            }
            CUDA_CHECK(cudaGetLastError());
            return out;
        }
        std::vector<int64_t> reduce_dims;
        reduce_dims.reserve(static_cast<size_t>(nd - 1));
        for (int64_t axis = 0; axis < nd; ++axis) {
            if (axis != dim) reduce_dims.push_back(axis);
        }
        Tensor norms = ops::norm(self, reduce_dims, pd, true);
        const std::vector<int64_t> sizes =
            static_cast<std::vector<int64_t>>(self.shape());
        int64_t slice_span = 1;
        for (int64_t axis = dim; axis < nd; ++axis) slice_span *= sizes[axis];
        int64_t inner = 1;
        for (int64_t axis = dim + 1; axis < nd; ++axis) inner *= sizes[axis];
        const int64_t numel = self.numel();
        if (numel > 0) {
            auto stream = getCurrentCUDAStream().stream();
            const int64_t threads = 256;
            const int64_t blocks =
                std::min<int64_t>((numel + threads - 1) / threads, 4096);
            if (dt == DType::Float64) {
                renorm_apply_kernel<double><<<static_cast<unsigned>(blocks),
                                              static_cast<unsigned>(threads), 0,
                                              stream>>>(
                    numel, slice_span, inner, self.data_ptr<double>(),
                    norms.data_ptr<double>(), out.data_ptr<double>(), max_norm);
            } else {
                renorm_apply_kernel<float><<<static_cast<unsigned>(blocks),
                                             static_cast<unsigned>(threads), 0,
                                             stream>>>(
                    numel, slice_span, inner, self.data_ptr<float>(),
                    norms.data_ptr<float>(), out.data_ptr<float>(), max_norm);
            }
            CUDA_CHECK(cudaGetLastError());
        }
        return out;
    }
    return write_out(out, renorm_composite_cuda(self, p, dim, maxnorm));
}

Tensor renorm_cuda(const Tensor& self, const Scalar& p, int64_t dim,
                   const Scalar& maxnorm) {
    // The functional form hands a fresh destination to the out kernel, which
    // folds the cap factor into one elementwise pass and keeps the composite
    // route for layouts it cannot walk.
    Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                               self.dtype(), self.device());
    renorm_out_cuda(self, p, dim, maxnorm, out);
    return out;
}

// ---------------------------------------------------------------------------
// Fused CUDA weight normalization forward & backward kernels
// ---------------------------------------------------------------------------

constexpr int kWeightNormBlock = 256;
constexpr int kWeightNormTileW = 16;
constexpr int kWeightNormTileH = 64;

template <typename acc_t>
__device__ __forceinline__ acc_t wn_sqrt(acc_t x) {
    if constexpr (std::is_same_v<acc_t, double>) {
        return ::sqrt(x);
    } else {
        return ::sqrtf(x);
    }
}

template <typename acc_t>
__device__ __forceinline__ void wn_reduce_block_into_lanes(
        acc_t* smem, acc_t val, int lanes) {
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int block_size = blockDim.x * blockDim.y;
    if (block_size >= 64) {
        smem[tid] = val;
        __syncthreads();
    }
    for (int step = (block_size >> 1); step >= 64; step >>= 1) {
        if (tid < step) {
            smem[tid] += smem[tid + step];
        }
        __syncthreads();
    }
    if (tid < 32) {
        acc_t acc = (block_size >= 64) ? (smem[tid] + smem[tid + 32]) : val;
        for (int offset = 16; offset >= lanes; offset >>= 1) {
#if defined(USE_ROCM) || defined(USE_DCU)
            acc += __shfl_down(acc, offset, 32);
#else
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
#endif
        }
        if (tid < lanes) {
            smem[tid] = acc;
        }
    }
    __syncthreads();
}

template <typename scalar_t, typename acc_t>
__global__ void weight_norm_fwd_first_dim_kernel(
        scalar_t* __restrict__ w,
        acc_t* __restrict__ norms,
        const scalar_t* __restrict__ v,
        const scalar_t* __restrict__ g,
        const int64_t num_rows,
        const int64_t row_size) {
    extern __shared__ char smem_raw[];
    acc_t* smem = reinterpret_cast<acc_t*>(smem_raw);
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    for (int64_t row = blockIdx.x; row < num_rows; row += gridDim.x) {
        const int64_t base = row * row_size;
        acc_t sum = acc_t(0);
        for (int64_t i = tid; i < row_size; i += stride) {
            const acc_t val = static_cast<acc_t>(v[base + i]);
            sum += val * val;
        }
        wn_reduce_block_into_lanes(smem, sum, 1);
        const acc_t norm_val = wn_sqrt(smem[0]);
        if (tid == 0) {
            norms[row] = norm_val;
        }
        const acc_t scale = static_cast<acc_t>(g[row]) / norm_val;
        for (int64_t i = tid; i < row_size; i += stride) {
            w[base + i] = static_cast<scalar_t>(static_cast<acc_t>(v[base + i]) * scale);
        }
        __syncthreads();
    }
}

template <typename scalar_t, typename acc_t>
__global__ void weight_norm_fwd_last_dim_kernel(
        scalar_t* __restrict__ w,
        acc_t* __restrict__ norms,
        const scalar_t* __restrict__ v,
        const scalar_t* __restrict__ g,
        const int64_t fast_dim_size,
        const int64_t slower_dims_size) {
    const int64_t fast_idx = static_cast<int64_t>(threadIdx.x) +
                             static_cast<int64_t>(blockIdx.x) * blockDim.x;
    extern __shared__ char smem_raw[];
    acc_t* alloc = reinterpret_cast<acc_t*>(smem_raw);
    acc_t* smem = alloc;
    acc_t* scales = alloc + blockDim.x * blockDim.y;

    acc_t sum = acc_t(0);
    if (fast_idx < fast_dim_size) {
        for (int64_t r = threadIdx.y; r < slower_dims_size; r += blockDim.y) {
            const acc_t val = static_cast<acc_t>(v[r * fast_dim_size + fast_idx]);
            sum += val * val;
        }
    }
    wn_reduce_block_into_lanes(smem, sum, blockDim.x);

    if (threadIdx.y == 0) {
        if (fast_idx < fast_dim_size) {
            const acc_t norm_val = wn_sqrt(smem[threadIdx.x]);
            norms[fast_idx] = norm_val;
            scales[threadIdx.x] = static_cast<acc_t>(g[fast_idx]) / norm_val;
        } else {
            scales[threadIdx.x] = acc_t(0);
        }
    }
    __syncthreads();

    if (fast_idx < fast_dim_size) {
        const acc_t scale = scales[threadIdx.x];
        for (int64_t r = threadIdx.y; r < slower_dims_size; r += blockDim.y) {
            const int64_t idx = r * fast_dim_size + fast_idx;
            w[idx] = static_cast<scalar_t>(static_cast<acc_t>(v[idx]) * scale);
        }
    }
}

template <typename scalar_t, typename acc_t>
__global__ void weight_norm_bwd_first_dim_kernel(
        scalar_t* __restrict__ grad_v,
        scalar_t* __restrict__ grad_g,
        const scalar_t* __restrict__ grad_w,
        const scalar_t* __restrict__ saved_v,
        const scalar_t* __restrict__ saved_g,
        const acc_t* __restrict__ saved_norms,
        const int64_t num_rows,
        const int64_t row_size) {
    extern __shared__ char smem_raw[];
    acc_t* smem = reinterpret_cast<acc_t*>(smem_raw);
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    for (int64_t row = blockIdx.x; row < num_rows; row += gridDim.x) {
        const int64_t base = row * row_size;
        acc_t dot = acc_t(0);
        for (int64_t i = tid; i < row_size; i += stride) {
            dot += static_cast<acc_t>(grad_w[base + i]) *
                   static_cast<acc_t>(saved_v[base + i]);
        }
        wn_reduce_block_into_lanes(smem, dot, 1);
        const acc_t total_dot = smem[0];
        const acc_t rnorm = acc_t(1) / saved_norms[row];
        const acc_t rnorm3 = rnorm * rnorm * rnorm;
        if (tid == 0) {
            grad_g[row] = static_cast<scalar_t>(total_dot * rnorm);
        }
        const acc_t g_val = static_cast<acc_t>(saved_g[row]);
        const acc_t c1 = g_val * rnorm;
        const acc_t c2 = g_val * rnorm3 * total_dot;
        for (int64_t i = tid; i < row_size; i += stride) {
            const acc_t gv = c1 * static_cast<acc_t>(grad_w[base + i]) -
                             c2 * static_cast<acc_t>(saved_v[base + i]);
            grad_v[base + i] = static_cast<scalar_t>(gv);
        }
        __syncthreads();
    }
}

template <typename scalar_t, typename acc_t>
__global__ void weight_norm_bwd_last_dim_kernel(
        scalar_t* __restrict__ grad_v,
        scalar_t* __restrict__ grad_g,
        const scalar_t* __restrict__ grad_w,
        const scalar_t* __restrict__ saved_v,
        const scalar_t* __restrict__ saved_g,
        const acc_t* __restrict__ saved_norms,
        const int64_t fast_dim_size,
        const int64_t slower_dims_size) {
    const int64_t fast_idx = static_cast<int64_t>(threadIdx.x) +
                             static_cast<int64_t>(blockIdx.x) * blockDim.x;
    extern __shared__ char smem_raw[];
    acc_t* smem = reinterpret_cast<acc_t*>(smem_raw);

    acc_t dot = acc_t(0);
    if (fast_idx < fast_dim_size) {
        for (int64_t r = threadIdx.y; r < slower_dims_size; r += blockDim.y) {
            const int64_t idx = r * fast_dim_size + fast_idx;
            dot += static_cast<acc_t>(grad_w[idx]) * static_cast<acc_t>(saved_v[idx]);
        }
    }
    wn_reduce_block_into_lanes(smem, dot, blockDim.x);

    if (fast_idx < fast_dim_size) {
        const acc_t total_dot = smem[threadIdx.x];
        const acc_t rnorm = acc_t(1) / saved_norms[fast_idx];
        const acc_t rnorm3 = rnorm * rnorm * rnorm;
        if (threadIdx.y == 0) {
            grad_g[fast_idx] = static_cast<scalar_t>(total_dot * rnorm);
        }
        const acc_t g_val = static_cast<acc_t>(saved_g[fast_idx]);
        const acc_t c1 = g_val * rnorm;
        const acc_t c2 = g_val * rnorm3 * total_dot;
        for (int64_t r = threadIdx.y; r < slower_dims_size; r += blockDim.y) {
            const int64_t idx = r * fast_dim_size + fast_idx;
            const acc_t gv = c1 * static_cast<acc_t>(grad_w[idx]) -
                             c2 * static_cast<acc_t>(saved_v[idx]);
            grad_v[idx] = static_cast<scalar_t>(gv);
        }
    }
}

inline bool is_fused_wn_cuda_dtype(DType dt) {
    return dt == DType::Float32 || dt == DType::Float64 ||
           dt == DType::Float16 || dt == DType::BFloat16;
}

inline DType wn_cuda_acc_dtype(DType dt) {
    return (dt == DType::Float16 || dt == DType::BFloat16) ? DType::Float32 : dt;
}

std::tuple<Tensor, Tensor> weight_norm_interface_cuda(
        const Tensor& v_in, const Tensor& g_in, int64_t dim) {
    TP_CHECK(v_in.device() == g_in.device(),
             "weight_norm: expected the direction and the magnitude to share a device");
    const int64_t ndim = v_in.dim();
    const DType dt = v_in.dtype();
    if (!is_fused_wn_cuda_dtype(dt) || g_in.dtype() != dt ||
        (dim != 0 && dim != ndim - 1) ||
        g_in.numel() != v_in.size(dim)) {
        // Middle dim or non-standard dtype: compute via composite ops.
        const int64_t axis = dim % ndim + (dim % ndim < 0 ? ndim : 0);
        std::vector<int64_t> reduced;
        for (int64_t d = 0; d < ndim; ++d) {
            if (d != axis) reduced.push_back(d);
        }
        const DType acc_dt = wn_cuda_acc_dtype(dt);
        const Tensor v_acc = (dt == acc_dt) ? v_in : ops::to(v_in, acc_dt);
        const Tensor norm_acc = ops::norm(v_acc, reduced, 2.0, true);
        const Tensor norm_div = (norm_acc.dtype() == g_in.dtype())
            ? norm_acc : ops::to(norm_acc, g_in.dtype());
        std::vector<int64_t> bcast(static_cast<size_t>(ndim), 1);
        bcast[static_cast<size_t>(axis)] = g_in.numel();
        const Tensor scale = ops::div(ops::reshape(g_in, bcast), norm_div);
        const Tensor norm_out = ops::reshape(
            norm_acc, static_cast<std::vector<int64_t>>(g_in.shape()));
        return {ops::mul(v_in, scale), norm_out};
    }

    CUDAGuard device_guard(v_in.device());
    const Tensor v = v_in.is_contiguous() ? v_in : v_in.contiguous();
    const Tensor g = g_in.is_contiguous() ? g_in : g_in.contiguous();
    const DType acc_dt = wn_cuda_acc_dtype(dt);
    Tensor w = Tensor::empty(static_cast<std::vector<int64_t>>(v.shape()), dt, v.device());
    Tensor norms = Tensor::empty(static_cast<std::vector<int64_t>>(g.shape()), acc_dt, g.device());
    if (v.numel() == 0) {
        return {w, norms};
    }

    cudaStream_t stream = getCurrentCUDAStream(v.device().index()).stream();
    const bool first_dim = (dim == 0);
    auto launch = [&](auto scalar_tag, auto acc_tag) {
        using scalar_t = decltype(scalar_tag);
        using acc_t = decltype(acc_tag);
        if (first_dim) {
            const int64_t num_rows = v.size(0);
            const int64_t row_size = v.numel() / num_rows;
            const unsigned grid = static_cast<unsigned>(
                std::min<int64_t>(num_rows, 65535));
            weight_norm_fwd_first_dim_kernel<scalar_t, acc_t>
                <<<grid, kWeightNormBlock, kWeightNormBlock * sizeof(acc_t), stream>>>(
                    w.data_ptr<scalar_t>(), norms.data_ptr<acc_t>(),
                    v.data_ptr<scalar_t>(), g.data_ptr<scalar_t>(),
                    num_rows, row_size);
        } else {
            const int64_t fast_dim = v.size(ndim - 1);
            const int64_t slower_dims = v.numel() / fast_dim;
            const unsigned grid = static_cast<unsigned>(
                (fast_dim + kWeightNormTileW - 1) / kWeightNormTileW);
            const size_t smem_bytes =
                (kWeightNormTileW * kWeightNormTileH + kWeightNormTileW) * sizeof(acc_t);
            weight_norm_fwd_last_dim_kernel<scalar_t, acc_t>
                <<<grid, dim3(kWeightNormTileW, kWeightNormTileH), smem_bytes, stream>>>(
                    w.data_ptr<scalar_t>(), norms.data_ptr<acc_t>(),
                    v.data_ptr<scalar_t>(), g.data_ptr<scalar_t>(),
                    fast_dim, slower_dims);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    switch (dt) {
        case DType::Float32: launch(float{}, float{}); break;
        case DType::Float64: launch(double{}, double{}); break;
        case DType::Float16: launch(Half{}, float{}); break;
        case DType::BFloat16: launch(BFloat16{}, float{}); break;
        default: break;
    }
    return {w, norms};
}

std::tuple<Tensor, Tensor> weight_norm_interface_backward_cuda(
        const Tensor& grad_w_in, const Tensor& saved_v_in,
        const Tensor& saved_g_in, const Tensor& saved_norms_in, int64_t dim) {
    const int64_t ndim = saved_v_in.dim();
    const DType dt = saved_v_in.dtype();
    const DType acc_dt = wn_cuda_acc_dtype(dt);
    if (!is_fused_wn_cuda_dtype(dt) || grad_w_in.dtype() != dt ||
        saved_g_in.dtype() != dt || saved_norms_in.dtype() != acc_dt ||
        (dim != 0 && dim != ndim - 1) ||
        saved_g_in.numel() != saved_v_in.size(dim) ||
        saved_norms_in.numel() != saved_v_in.size(dim)) {
        const int64_t axis = dim % ndim + (dim % ndim < 0 ? ndim : 0);
        std::vector<int64_t> reduced;
        for (int64_t d = 0; d < ndim; ++d) {
            if (d != axis) reduced.push_back(d);
        }
        std::vector<int64_t> bcast(static_cast<size_t>(ndim), 1);
        bcast[static_cast<size_t>(axis)] = saved_g_in.numel();
        const Tensor norm_c = (saved_norms_in.dtype() == saved_g_in.dtype())
            ? saved_norms_in : ops::to(saved_norms_in, saved_g_in.dtype());
        const Tensor norm = ops::reshape(norm_c, bcast);
        const Tensor g = ops::reshape(saved_g_in, bcast);
        const Tensor vhat = ops::div(saved_v_in, norm);
        const Tensor proj = ops::sum(ops::mul(grad_w_in, vhat), reduced, true);
        Tensor grad_v = ops::mul(ops::div(g, norm),
                                 ops::sub(grad_w_in, ops::mul(vhat, proj)));
        Tensor grad_g = ops::reshape(
            proj, static_cast<std::vector<int64_t>>(saved_g_in.shape()));
        return {grad_v, grad_g};
    }

    CUDAGuard device_guard(saved_v_in.device());
    const Tensor grad_w = grad_w_in.is_contiguous() ? grad_w_in : grad_w_in.contiguous();
    const Tensor saved_v = saved_v_in.is_contiguous() ? saved_v_in : saved_v_in.contiguous();
    const Tensor saved_g = saved_g_in.is_contiguous() ? saved_g_in : saved_g_in.contiguous();
    const Tensor saved_norms = saved_norms_in.is_contiguous() ? saved_norms_in : saved_norms_in.contiguous();

    Tensor grad_v = Tensor::empty(static_cast<std::vector<int64_t>>(saved_v.shape()), dt, saved_v.device());
    Tensor grad_g = Tensor::empty(static_cast<std::vector<int64_t>>(saved_g.shape()), dt, saved_g.device());
    if (saved_v.numel() == 0) {
        return {grad_v, grad_g};
    }

    cudaStream_t stream = getCurrentCUDAStream(saved_v.device().index()).stream();
    const bool first_dim = (dim == 0);
    auto launch = [&](auto scalar_tag, auto acc_tag) {
        using scalar_t = decltype(scalar_tag);
        using acc_t = decltype(acc_tag);
        if (first_dim) {
            const int64_t num_rows = saved_v.size(0);
            const int64_t row_size = saved_v.numel() / num_rows;
            const unsigned grid = static_cast<unsigned>(
                std::min<int64_t>(num_rows, 65535));
            weight_norm_bwd_first_dim_kernel<scalar_t, acc_t>
                <<<grid, kWeightNormBlock, kWeightNormBlock * sizeof(acc_t), stream>>>(
                    grad_v.data_ptr<scalar_t>(), grad_g.data_ptr<scalar_t>(),
                    grad_w.data_ptr<scalar_t>(), saved_v.data_ptr<scalar_t>(),
                    saved_g.data_ptr<scalar_t>(), saved_norms.data_ptr<acc_t>(),
                    num_rows, row_size);
        } else {
            const int64_t fast_dim = saved_v.size(ndim - 1);
            const int64_t slower_dims = saved_v.numel() / fast_dim;
            const unsigned grid = static_cast<unsigned>(
                (fast_dim + kWeightNormTileW - 1) / kWeightNormTileW);
            const size_t smem_bytes =
                kWeightNormTileW * kWeightNormTileH * sizeof(acc_t);
            weight_norm_bwd_last_dim_kernel<scalar_t, acc_t>
                <<<grid, dim3(kWeightNormTileW, kWeightNormTileH), smem_bytes, stream>>>(
                    grad_v.data_ptr<scalar_t>(), grad_g.data_ptr<scalar_t>(),
                    grad_w.data_ptr<scalar_t>(), saved_v.data_ptr<scalar_t>(),
                    saved_g.data_ptr<scalar_t>(), saved_norms.data_ptr<acc_t>(),
                    fast_dim, slower_dims);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    switch (dt) {
        case DType::Float32: launch(float{}, float{}); break;
        case DType::Float64: launch(double{}, double{}); break;
        case DType::Float16: launch(Half{}, float{}); break;
        case DType::BFloat16: launch(BFloat16{}, float{}); break;
        default: break;
    }
    return {grad_v, grad_g};
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, RenormKernels) {
    m.impl("renorm", renorm_cuda);
    m.impl("renorm.out", renorm_out_cuda);
    m.impl("_weight_norm_interface", weight_norm_interface_cuda);
    m.impl("_weight_norm_interface_backward", weight_norm_interface_backward_cuda);
}

} // namespace cuda
} // namespace tensorplay
