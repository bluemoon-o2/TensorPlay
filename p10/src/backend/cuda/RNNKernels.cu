// Fused RNN cell kernels: forward/backward LSTM and GRU cell updates in a
// single elementwise pass.  Gates are row-major (N, G) with G = 4*H (LSTM) /
// 3*H (GRU), states are (N, H), biases are (G,) or absent.

#include "RNNCudaKernels.h"

#include "Context.h"
#include "CUDAContext.h"
#include "CUDARuntime.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "GradMode.h"
#include "InferenceMode.h"
#include "TensorImpl.h"
#ifdef USE_CUDNN
#include <cudnn.h>
#endif
#include <cuda_runtime.h>
#include <array>
#include <cstring>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <vector>
#include "tensorplay/ops/TensorRedispatchGenerated.h"
#include "CudaDispatchHelpers.cuh"

namespace tensorplay {
namespace cuda {
namespace rnn {
namespace {

#define CUDA_CHECK(condition)                                    \
    do {                                                         \
        cudaError_t error = condition;                           \
        if (error != cudaSuccess) {                              \
            TP_THROW(RuntimeError, std::string("CUDA Error: ") + \
                                       cudaGetErrorString(error)); \
        }                                                        \
    } while (0)

template <typename T>
struct AccTraits {
    using type = T;
};
template <>
struct AccTraits<tensorplay::Half> {
    using type = float;
};
template <>
struct AccTraits<tensorplay::BFloat16> {
    using type = float;
};

template <typename T>
__device__ inline typename AccTraits<T>::type ldv(const T* p) {
    return static_cast<typename AccTraits<T>::type>(*p);
}
template <typename T>
__device__ inline void stv(T* p, typename AccTraits<T>::type v) {
    *p = static_cast<T>(v);
}

template <typename M>
__device__ inline M msigmoid(M x) {
    return M(1) / (M(1) + ::exp(-x));
}

constexpr int64_t kThreads = 256;

inline dim3 make_grid(int64_t n) {
    int64_t g = (n + kThreads - 1) / kThreads;
    return dim3(static_cast<unsigned int>(g));
}

// ---------------------------------------------------------------------------
// LSTM cell forward
// ---------------------------------------------------------------------------
template <typename T>
__global__ void lstm_cell_forward_kernel(
        int64_t total, int64_t hsz,
        const T* input_gates, const T* hidden_gates,
        const T* bias1, const T* bias2,
        const T* cx, T* hy, T* cy, T* workspace) {
    using M = typename AccTraits<T>::type;
    for (int64_t li = blockIdx.x * blockDim.x + threadIdx.x;
         li < total;
         li += gridDim.x * blockDim.x) {
        const int64_t off = (li / hsz) * 4 * hsz + li % hsz;

        const M iig = ldv(input_gates + off);
        const M ifg = ldv(input_gates + off + hsz);
        const M icg = ldv(input_gates + off + 2 * hsz);
        const M iog = ldv(input_gates + off + 3 * hsz);

        const M hig = ldv(hidden_gates + off);
        const M hfg = ldv(hidden_gates + off + hsz);
        const M hcg = ldv(hidden_gates + off + 2 * hsz);
        const M hog = ldv(hidden_gates + off + 3 * hsz);

        const bool has_bias = bias1 != nullptr;
        const int64_t b = li % hsz;
        M b1i = 0, b1f = 0, b1c = 0, b1o = 0;
        M b2i = 0, b2f = 0, b2c = 0, b2o = 0;
        if (has_bias) {
            b1i = ldv(bias1 + b);            b1f = ldv(bias1 + b + hsz);
            b1c = ldv(bias1 + b + 2 * hsz);  b1o = ldv(bias1 + b + 3 * hsz);
            b2i = ldv(bias2 + b);            b2f = ldv(bias2 + b + hsz);
            b2c = ldv(bias2 + b + 2 * hsz);  b2o = ldv(bias2 + b + 3 * hsz);
        }

        const M ig = msigmoid(iig + hig + b1i + b2i);
        const M fg = msigmoid(ifg + hfg + b1f + b2f);
        const M cg = ::tanh(icg + hcg + b1c + b2c);
        const M og = msigmoid(iog + hog + b1o + b2o);

        const M cv = fg * ldv(cx + li) + ig * cg;
        stv(cy + li, cv);
        stv(hy + li, og * ::tanh(cv));

        // Saved for backward: gate activations in workspace.
        stv(workspace + off, ig);
        stv(workspace + off + hsz, fg);
        stv(workspace + off + 2 * hsz, cg);
        stv(workspace + off + 3 * hsz, og);
    }
}

// ---------------------------------------------------------------------------
// LSTM cell backward
// ---------------------------------------------------------------------------
template <typename T>
__global__ void lstm_cell_backward_kernel(
        int64_t total, int64_t hsz,
        const T* grad_hy, const T* grad_cy,
        const T* cx, const T* cy, const T* workspace,
        T* grad_gates, T* grad_cx) {
    using M = typename AccTraits<T>::type;
    for (int64_t li = blockIdx.x * blockDim.x + threadIdx.x;
         li < total;
         li += gridDim.x * blockDim.x) {
        const int64_t off = (li / hsz) * 4 * hsz + li % hsz;

        const M ig = ldv(workspace + off);
        const M fg = ldv(workspace + off + hsz);
        const M cg = ldv(workspace + off + 2 * hsz);
        const M og = ldv(workspace + off + 3 * hsz);

        const M cxv = ldv(cx + li);
        const M cyv = ldv(cy + li);

        const M go = grad_hy != nullptr ? ldv(grad_hy + li) : M(0);
        const M goc = grad_cy != nullptr ? ldv(grad_cy + li) : M(0);

        M gcx = ::tanh(cyv);

        M gog = go * gcx;
        gcx = go * og * (M(1) - gcx * gcx) + goc;

        M gig = gcx * cg;
        M gfg = gcx * cxv;
        M gcg = gcx * ig;

        gcx = gcx * fg;

        gig = gig * (M(1) - ig) * ig;
        gfg = gfg * (M(1) - fg) * fg;
        gcg = gcg * (M(1) - cg * cg);
        gog = gog * (M(1) - og) * og;

        stv(grad_gates + off, gig);
        stv(grad_gates + off + hsz, gfg);
        stv(grad_gates + off + 2 * hsz, gcg);
        stv(grad_gates + off + 3 * hsz, gog);
        stv(grad_cx + li, gcx);
    }
}

// ---------------------------------------------------------------------------
// GRU cell forward
// ---------------------------------------------------------------------------
template <typename T>
__global__ void gru_cell_forward_kernel(
        int64_t total, int64_t hsz,
        const T* input_gates, const T* hidden_gates,
        const T* bias1, const T* bias2,
        const T* hx, T* hy, T* workspace) {
    using M = typename AccTraits<T>::type;
    for (int64_t li = blockIdx.x * blockDim.x + threadIdx.x;
         li < total;
         li += gridDim.x * blockDim.x) {
        int64_t off = (li / hsz) * 3 * hsz + li % hsz;

        const M ir = ldv(input_gates + off);
        const M ii = ldv(input_gates + off + hsz);
        const M in = ldv(input_gates + off + 2 * hsz);
        const M hr = ldv(hidden_gates + off);
        const M hi = ldv(hidden_gates + off + hsz);
        const M hn = ldv(hidden_gates + off + 2 * hsz);

        const M hxv = ldv(hx + li);

        const bool has_bias = bias1 != nullptr;
        const int64_t b = li % hsz;
        M b1r = 0, b1i = 0, b1n = 0, b2r = 0, b2i = 0, b2n = 0;
        if (has_bias) {
            b1r = ldv(bias1 + b);            b1i = ldv(bias1 + b + hsz);
            b1n = ldv(bias1 + b + 2 * hsz);
            b2r = ldv(bias2 + b);            b2i = ldv(bias2 + b + hsz);
            b2n = ldv(bias2 + b + 2 * hsz);
        }

        const int64_t woff = (li / hsz) * 5 * hsz + li % hsz;

        const M rg = msigmoid(ir + hr + b1r + b2r);
        const M ig = msigmoid(ii + hi + b1i + b2i);
        M ng = in + b1n + rg * (hn + b2n);
        ng = ::tanh(ng);
        stv(hy + li, ng + ig * (hxv - ng));

        // Workspace layout (5H): rg, ig, ng, hx, hn+b_hn.
        stv(workspace + woff, rg);
        stv(workspace + woff + hsz, ig);
        stv(workspace + woff + 2 * hsz, ng);
        stv(workspace + woff + 3 * hsz, hxv);
        stv(workspace + woff + 4 * hsz, hn + b2n);
    }
}

// ---------------------------------------------------------------------------
// GRU cell backward
// ---------------------------------------------------------------------------
template <typename T>
__global__ void gru_cell_backward_kernel(
        int64_t total, int64_t hsz,
        const T* grad_hy, const T* workspace,
        T* grad_input_gates, T* grad_hidden_gates, T* grad_hx) {
    using M = typename AccTraits<T>::type;
    for (int64_t li = blockIdx.x * blockDim.x + threadIdx.x;
         li < total;
         li += gridDim.x * blockDim.x) {
        const int64_t woff = (li / hsz) * 5 * hsz + li % hsz;

        const M rg = ldv(workspace + woff);
        const M ig = ldv(workspace + woff + hsz);
        const M ng = ldv(workspace + woff + 2 * hsz);
        const M hx = ldv(workspace + woff + 3 * hsz);
        const M hn = ldv(workspace + woff + 4 * hsz);

        const M go = ldv(grad_hy + li);

        const int64_t off = (li / hsz) * 3 * hsz + li % hsz;

        const M gig = go * (hx - ng) * (M(1) - ig) * ig;
        const M ghx = go * ig;
        const M gin = go * (M(1) - ig) * (M(1) - ng * ng);
        const M ghn = gin * rg;
        const M grg = gin * hn * (M(1) - rg) * rg;

        stv(grad_input_gates + off, grg);
        stv(grad_input_gates + off + hsz, gig);
        stv(grad_input_gates + off + 2 * hsz, gin);

        stv(grad_hidden_gates + off, grg);
        stv(grad_hidden_gates + off + hsz, gig);
        stv(grad_hidden_gates + off + 2 * hsz, ghn);
        stv(grad_hx + li, ghx);
    }
}

inline Tensor cont(const Tensor& t) { return t.is_contiguous() ? t : t.contiguous(); }

// Dispatch across supported floating-point element types.
#define TP_RNN_DISPATCH(FN)                                                    \
    switch (dtype) {                                                           \
        case DType::Float32: FN(float{}); break;                               \
        case DType::Float64: FN(double{}); break;                              \
        case DType::Float16: FN(tensorplay::Half{}); break;                    \
        case DType::BFloat16: FN(tensorplay::BFloat16{}); break;               \
        default:                                                               \
            TP_THROW(NotImplementedError,                                      \
                     "CUDA RNN kernels support Float16/BFloat16/Float32/Float64 only"); \
    }

} // namespace

std::tuple<Tensor, Tensor, Tensor> fused_lstm_cell(
        const Tensor& input_gates, const Tensor& hidden_gates,
        const Tensor& cx, const Tensor& input_bias, const Tensor& hidden_bias) {
    CUDAGuard device_guard(cx.device());
    const DType dtype = input_gates.dtype();
    Tensor ig = cont(input_gates);
    Tensor hg = cont(hidden_gates);
    Tensor c = cont(cx);
    const bool has_bias = input_bias.defined() && input_bias.numel() > 0 &&
                           hidden_bias.defined() && hidden_bias.numel() > 0;
    Tensor b1 = has_bias ? cont(input_bias) : Tensor();
    Tensor b2 = has_bias ? cont(hidden_bias) : Tensor();

    const int64_t N = c.size(0);
    const int64_t H = c.size(1);
    const int64_t total = N * H;

    Tensor hy = Tensor::empty({N, H}, dtype, c.device());
    Tensor cy = Tensor::empty_like(hy, DType::Undefined, hy.device());
    Tensor workspace = Tensor::empty({N, 4 * H}, dtype, c.device());
    if (total == 0) return {hy, cy, workspace};

    auto launch = [&](auto tag) -> void {
        using T = decltype(tag);
        const T* b1p = has_bias ? b1.data_ptr<T>() : nullptr;
        const T* b2p = has_bias ? b2.data_ptr<T>() : nullptr;
        lstm_cell_forward_kernel<T><<<make_grid(total), kThreads, 0,
                                     getCurrentCUDAStream(c.device().index()).stream()>>>(
            total, H, ig.data_ptr<T>(), hg.data_ptr<T>(), b1p, b2p,
            c.data_ptr<T>(), hy.data_ptr<T>(), cy.data_ptr<T>(),
            workspace.data_ptr<T>());
        CUDA_CHECK(cudaGetLastError());
    };
    TP_RNN_DISPATCH(launch)
    return {hy, cy, workspace};
}

std::tuple<Tensor, Tensor> fused_gru_cell(
        const Tensor& input_gates, const Tensor& hidden_gates,
        const Tensor& hx, const Tensor& input_bias, const Tensor& hidden_bias) {
    CUDAGuard device_guard(hx.device());
    const DType dtype = input_gates.dtype();
    Tensor ig = cont(input_gates);
    Tensor hg = cont(hidden_gates);
    Tensor h = cont(hx);
    const bool has_bias = input_bias.defined() && input_bias.numel() > 0 &&
                           hidden_bias.defined() && hidden_bias.numel() > 0;
    Tensor b1 = has_bias ? cont(input_bias) : Tensor();
    Tensor b2 = has_bias ? cont(hidden_bias) : Tensor();

    const int64_t N = h.size(0);
    const int64_t H = h.size(1);
    const int64_t total = N * H;

    Tensor hy = Tensor::empty_like(h, DType::Undefined, h.device());
    Tensor workspace = Tensor::empty({N, 5 * H}, dtype, h.device());
    if (total == 0) return {hy, workspace};

    auto launch = [&](auto tag) -> void {
        using T = decltype(tag);
        const T* b1p = has_bias ? b1.data_ptr<T>() : nullptr;
        const T* b2p = has_bias ? b2.data_ptr<T>() : nullptr;
        gru_cell_forward_kernel<T><<<make_grid(total), kThreads, 0,
                                    getCurrentCUDAStream(h.device().index()).stream()>>>(
            total, H, ig.data_ptr<T>(), hg.data_ptr<T>(), b1p, b2p,
            h.data_ptr<T>(), hy.data_ptr<T>(), workspace.data_ptr<T>());
        CUDA_CHECK(cudaGetLastError());
    };
    TP_RNN_DISPATCH(launch)
    return {hy, workspace};
}

std::tuple<Tensor, Tensor, Tensor> fused_lstm_cell_backward_impl(
        const Tensor& grad_hy, const Tensor& grad_cy,
        const Tensor& cx, const Tensor& cy, const Tensor& workspace) {
    CUDAGuard device_guard(workspace.device());
    const DType dtype = workspace.dtype();
    if (!grad_hy.defined() && !grad_cy.defined()) {
        TP_THROW(RuntimeError, "lstm cell backward: both gradients undefined");
    }
    Tensor c = cont(cx);
    Tensor y = cont(cy);
    Tensor ws = cont(workspace);

    const int64_t N = c.size(0);
    const int64_t H = c.size(1);
    const int64_t total = N * H;

    Tensor grad_gates = Tensor::empty_like(ws, DType::Undefined, ws.device());
    Tensor grad_cx_out = Tensor::empty_like(c, DType::Undefined, c.device());
    if (total == 0) {
        Tensor zero;
        return {grad_gates, grad_cx_out, zero};
    }

    const bool has_hy = grad_hy.defined() && grad_hy.numel() > 0;
    const bool has_cy = grad_cy.defined() && grad_cy.numel() > 0;
    if (!has_hy && !has_cy) {
        TP_THROW(RuntimeError, "lstm cell backward: both gradients empty");
    }
    Tensor gh = has_hy ? cont(grad_hy) : Tensor();
    Tensor gc = has_cy ? cont(grad_cy) : Tensor();

    auto launch = [&](auto tag) -> void {
        using T = decltype(tag);
        const T* ghp = has_hy ? gh.data_ptr<T>() : nullptr;
        const T* gcp = has_cy ? gc.data_ptr<T>() : nullptr;
        lstm_cell_backward_kernel<T><<<make_grid(total), kThreads, 0,
                                      getCurrentCUDAStream(ws.device().index()).stream()>>>(
            total, H, ghp, gcp, c.data_ptr<T>(), y.data_ptr<T>(),
            ws.data_ptr<T>(), grad_gates.data_ptr<T>(),
            grad_cx_out.data_ptr<T>());
        CUDA_CHECK(cudaGetLastError());
    };
    TP_RNN_DISPATCH(launch)

    Tensor zero;
    return {grad_gates, grad_cx_out, zero};
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> fused_gru_cell_backward(
        const Tensor& grad_hy, const Tensor& workspace) {
    CUDAGuard device_guard(workspace.device());
    const DType dtype = workspace.dtype();
    Tensor gh = cont(grad_hy);
    Tensor ws = cont(workspace);

    const int64_t N = ws.size(0);
    const int64_t H = ws.size(1) / 5;
    const int64_t total = N * H;

    Tensor grad_ig = Tensor::empty({N, 3 * H}, dtype, ws.device());
    Tensor grad_hg = Tensor::empty({N, 3 * H}, dtype, ws.device());
    Tensor grad_hx = Tensor::empty_like(gh, DType::Undefined, gh.device());
    if (total == 0) {
        Tensor zero;
        return {grad_ig, grad_hg, grad_hx, zero, zero};
    }

    auto launch = [&](auto tag) -> void {
        using T = decltype(tag);
        gru_cell_backward_kernel<T><<<make_grid(total), kThreads, 0,
                                     getCurrentCUDAStream(ws.device().index()).stream()>>>(
            total, H, gh.data_ptr<T>(), ws.data_ptr<T>(),
            grad_ig.data_ptr<T>(), grad_hg.data_ptr<T>(),
            grad_hx.data_ptr<T>());
        CUDA_CHECK(cudaGetLastError());
    };
    TP_RNN_DISPATCH(launch)

    Tensor zero;
    // consumed at the composite level (fused gru cell backward).
    return {grad_ig, grad_hg, grad_hx, zero, zero};
}

// ---------------------------------------------------------------------------
// cuDNN v8/v9 fused sequence-level RNN forward & backward
// ---------------------------------------------------------------------------
#if defined(USE_CUDNN) && !defined(USE_ROCM) && defined(CUDNN_VERSION) && (CUDNN_VERSION >= 8000)

namespace {

struct RnnNoGradGuard {
    RnnNoGradGuard() : prev_(GradMode::is_enabled()) { GradMode::set_enabled(false); }
    ~RnnNoGradGuard() { GradMode::set_enabled(prev_); }
    bool prev_;
};

int rnn_device_sm_major(int dev_idx) {
    static std::array<int, 16> cached{};
    if (dev_idx >= 0 && dev_idx < 16 && cached[static_cast<size_t>(dev_idx)] > 0) {
        return cached[static_cast<size_t>(dev_idx)];
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev_idx) != cudaSuccess) return 0;
    if (dev_idx >= 0 && dev_idx < 16) {
        cached[static_cast<size_t>(dev_idx)] = prop.major;
    }
    return prop.major;
}

bool cudnn_rnn_dtypes(DType dt, int dev_idx, cudnnDataType_t& data_dt,
                      cudnnDataType_t& math_prec) {
    switch (dt) {
        case DType::Float32:
            data_dt = CUDNN_DATA_FLOAT;
            math_prec = CUDNN_DATA_FLOAT;
            return true;
        case DType::Float16:
            data_dt = CUDNN_DATA_HALF;
            math_prec = CUDNN_DATA_FLOAT;
            return true;
        case DType::Float64:
            data_dt = CUDNN_DATA_DOUBLE;
            math_prec = CUDNN_DATA_DOUBLE;
            return true;
#if CUDNN_VERSION >= 91300
        case DType::BFloat16:
            if (rnn_device_sm_major(dev_idx) >= 8) {
                data_dt = CUDNN_DATA_BFLOAT16;
                math_prec = CUDNN_DATA_FLOAT;
                return true;
            }
            return false;
#endif
        default:
            return false;
    }
}

cudnnRNNMode_t cudnn_mode_for_kind(int kind) {
    switch (kind) {
        case 0: return CUDNN_LSTM;
        case 1: return CUDNN_GRU;
        case 2: return CUDNN_RNN_TANH;
        case 3: return CUDNN_RNN_RELU;
        default: return CUDNN_LSTM;
    }
}

int cudnn_num_lin_layers(int kind) {
    if (kind == 0) return 8;
    if (kind == 1) return 6;
    return 2;
}

cudnnRNNAlgo_t cudnn_preferred_algo(int kind, DType dt, int64_t H, int dev_idx) {
    if (dt != DType::Float64 && rnn_device_sm_major(dev_idx) >= 6) {
        if ((kind <= 1 && H <= 128) || (kind >= 2 && H <= 256)) {
            return CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H;
        }
    }
    return CUDNN_RNN_ALGO_STANDARD;
}

struct RnnPlanKey {
    int dev_idx;
    int kind;
    int64_t input_size;
    int64_t hidden_size;
    int64_t num_layers;
    bool bidirectional;
    int dtype;
    bool allow_tf32;
    int algo;

    bool operator==(const RnnPlanKey& o) const {
        return dev_idx == o.dev_idx && kind == o.kind &&
               input_size == o.input_size && hidden_size == o.hidden_size &&
               num_layers == o.num_layers && bidirectional == o.bidirectional &&
               dtype == o.dtype && allow_tf32 == o.allow_tf32 && algo == o.algo;
    }
};

struct RnnPlanKeyHash {
    size_t operator()(const RnnPlanKey& k) const {
        size_t h = static_cast<size_t>(k.dev_idx);
        auto mix = [&](size_t v) {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(static_cast<size_t>(k.kind));
        mix(static_cast<size_t>(k.input_size));
        mix(static_cast<size_t>(k.hidden_size));
        mix(static_cast<size_t>(k.num_layers));
        mix(static_cast<size_t>(k.bidirectional));
        mix(static_cast<size_t>(k.dtype));
        mix(static_cast<size_t>(k.allow_tf32));
        mix(static_cast<size_t>(k.algo));
        return h;
    }
};

struct ParamSlice {
    size_t offset_bytes = 0;
    size_t num_bytes = 0;
};

struct ParamGroupLayout {
    std::vector<ParamSlice> slices;
    bool contiguous = false;
    size_t total_offset = 0;
    size_t total_bytes = 0;
};

struct LayerLayout {
    ParamGroupLayout w_ih;
    ParamGroupLayout w_hh;
    ParamGroupLayout b_ih;
    ParamGroupLayout b_hh;
};

struct CudnnRnnPlan {
    cudnnDropoutDescriptor_t drop_desc = nullptr;
    cudnnRNNDescriptor_t rnn_desc = nullptr;
    size_t weight_space_size = 0;
    cudnnDataType_t data_dt = CUDNN_DATA_FLOAT;
    std::vector<LayerLayout> layers;
};

void finalize_group(ParamGroupLayout& g) {
    g.total_bytes = 0;
    if (g.slices.empty()) {
        g.contiguous = false;
        g.total_offset = 0;
        return;
    }
    g.total_offset = g.slices[0].offset_bytes;
    g.contiguous = true;
    size_t expected = g.total_offset;
    for (const auto& s : g.slices) {
        if (s.offset_bytes != expected) {
            g.contiguous = false;
        }
        expected = s.offset_bytes + s.num_bytes;
        g.total_bytes += s.num_bytes;
    }
}

const CudnnRnnPlan* get_or_build_rnn_plan(
    cudnnHandle_t handle, const RnnPlanKey& key, const Device& device,
    DType dt) {
    // Heap-allocated thread-local map so descriptors are never destroyed after
    // CUDA driver shutdown at process teardown.
    static thread_local auto* plans =
        new std::unordered_map<RnnPlanKey, CudnnRnnPlan, RnnPlanKeyHash>();
    auto it = plans->find(key);
    if (it != plans->end()) {
        return &it->second;
    }
    if (plans->size() >= 128) {
        auto victim = plans->begin();
        if (victim->second.rnn_desc) cudnnDestroyRNNDescriptor(victim->second.rnn_desc);
        if (victim->second.drop_desc) cudnnDestroyDropoutDescriptor(victim->second.drop_desc);
        plans->erase(victim);
    }

    cudnnDataType_t data_dt{}, math_prec{};
    if (!cudnn_rnn_dtypes(dt, key.dev_idx, data_dt, math_prec)) {
        return nullptr;
    }

    CudnnRnnPlan plan;
    plan.data_dt = data_dt;
    auto cleanup = [&]() {
        if (plan.rnn_desc) cudnnDestroyRNNDescriptor(plan.rnn_desc);
        if (plan.drop_desc) cudnnDestroyDropoutDescriptor(plan.drop_desc);
        plan.rnn_desc = nullptr;
        plan.drop_desc = nullptr;
    };

    if (cudnnCreateDropoutDescriptor(&plan.drop_desc) != CUDNN_STATUS_SUCCESS ||
        cudnnSetDropoutDescriptor(plan.drop_desc, handle, 0.0f, nullptr, 0, 0) != CUDNN_STATUS_SUCCESS ||
        cudnnCreateRNNDescriptor(&plan.rnn_desc) != CUDNN_STATUS_SUCCESS) {
        cleanup();
        return nullptr;
    }

    cudnnMathType_t math_type = CUDNN_DEFAULT_MATH;
    if (rnn_device_sm_major(key.dev_idx) >= 7) {
        if (data_dt == CUDNN_DATA_HALF ||
#if CUDNN_VERSION >= 91300
            data_dt == CUDNN_DATA_BFLOAT16 ||
#endif
            false) {
            math_type = CUDNN_TENSOR_OP_MATH;
        } else if (data_dt == CUDNN_DATA_FLOAT && !key.allow_tf32) {
            math_type = CUDNN_FMA_MATH;
        }
    }

    cudnnStatus_t st = cudnnSetRNNDescriptor_v8(
        plan.rnn_desc,
        static_cast<cudnnRNNAlgo_t>(key.algo),
        cudnn_mode_for_kind(key.kind),
        CUDNN_RNN_DOUBLE_BIAS,
        key.bidirectional ? CUDNN_BIDIRECTIONAL : CUDNN_UNIDIRECTIONAL,
        CUDNN_LINEAR_INPUT,
        data_dt,
        math_prec,
        math_type,
        static_cast<int32_t>(key.input_size),
        static_cast<int32_t>(key.hidden_size),
        static_cast<int32_t>(key.hidden_size),
        static_cast<int32_t>(key.num_layers),
        plan.drop_desc,
        CUDNN_RNN_PADDED_IO_ENABLED);
    if (st != CUDNN_STATUS_SUCCESS) {
        cleanup();
        return nullptr;
    }

    if (cudnnGetRNNWeightSpaceSize(handle, plan.rnn_desc, &plan.weight_space_size) !=
            CUDNN_STATUS_SUCCESS ||
        plan.weight_space_size == 0) {
        cleanup();
        return nullptr;
    }

    Tensor probe = Tensor::empty(
        {static_cast<int64_t>(plan.weight_space_size)}, DType::UInt8, device);
    const char* base = reinterpret_cast<const char*>(probe.data_ptr());
    const size_t elem_size = elementSize(dt);
    const int num_lin = cudnn_num_lin_layers(key.kind);
    const int half = num_lin / 2;
    const int64_t total_layers = key.num_layers * (key.bidirectional ? 2 : 1);
    plan.layers.resize(static_cast<size_t>(total_layers));

    cudnnTensorDescriptor_t m_desc = nullptr;
    cudnnTensorDescriptor_t b_desc = nullptr;
    if (cudnnCreateTensorDescriptor(&m_desc) != CUDNN_STATUS_SUCCESS ||
        cudnnCreateTensorDescriptor(&b_desc) != CUDNN_STATUS_SUCCESS) {
        if (m_desc) cudnnDestroyTensorDescriptor(m_desc);
        if (b_desc) cudnnDestroyTensorDescriptor(b_desc);
        cleanup();
        return nullptr;
    }

    auto desc_numel = [](cudnnTensorDescriptor_t td) -> size_t {
        cudnnDataType_t qdt{};
        int nb = 0;
        int dims[5] = {1, 1, 1, 1, 1};
        int strides[5] = {1, 1, 1, 1, 1};
        if (cudnnGetTensorNdDescriptor(td, 5, &qdt, &nb, dims, strides) !=
            CUDNN_STATUS_SUCCESS) {
            return 0;
        }
        size_t total = 1;
        for (int i = 0; i < nb; ++i) total *= static_cast<size_t>(dims[i]);
        return total;
    };

    bool ok = true;
    for (int64_t pl = 0; pl < total_layers && ok; ++pl) {
        LayerLayout& ll = plan.layers[static_cast<size_t>(pl)];
        for (int lid = 0; lid < num_lin && ok; ++lid) {
            void* m_addr = nullptr;
            void* b_addr = nullptr;
            if (cudnnGetRNNWeightParams(
                    handle, plan.rnn_desc, static_cast<int32_t>(pl),
                    plan.weight_space_size, probe.data_ptr(), lid,
                    m_desc, &m_addr, b_desc, &b_addr) != CUDNN_STATUS_SUCCESS) {
                ok = false;
                break;
            }
            const size_t m_bytes = desc_numel(m_desc) * elem_size;
            const size_t b_bytes = desc_numel(b_desc) * elem_size;
            if (!m_addr || m_bytes == 0 || !b_addr || b_bytes == 0) {
                ok = false;
                break;
            }
            ParamSlice ms{
                static_cast<size_t>(reinterpret_cast<const char*>(m_addr) - base),
                m_bytes};
            ParamSlice bs{
                static_cast<size_t>(reinterpret_cast<const char*>(b_addr) - base),
                b_bytes};
            if (lid < half) {
                ll.w_ih.slices.push_back(ms);
                ll.b_ih.slices.push_back(bs);
            } else {
                ll.w_hh.slices.push_back(ms);
                ll.b_hh.slices.push_back(bs);
            }
        }
        finalize_group(ll.w_ih);
        finalize_group(ll.w_hh);
        finalize_group(ll.b_ih);
        finalize_group(ll.b_hh);
    }

    cudnnDestroyTensorDescriptor(m_desc);
    cudnnDestroyTensorDescriptor(b_desc);
    if (!ok) {
        cleanup();
        return nullptr;
    }

    auto [inserted, _] = plans->emplace(key, std::move(plan));
    return &inserted->second;
}

struct TensorTag {
    weak_intrusive_ptr<TensorImpl> weak_impl;
    const TensorImpl* raw_impl = nullptr;
    const void* data_ptr = nullptr;
    uint32_t version = 0;

    static TensorTag from(const Tensor& t) {
        TensorTag tag;
        if (t.defined()) {
            tag.weak_impl = weak_intrusive_ptr<TensorImpl>(t.impl());
            tag.raw_impl = t.unsafeGetTensorImpl().get();
            tag.data_ptr = t.data_ptr();
            tag.version = tag.raw_impl->version();
        }
        return tag;
    }

    bool expired() const {
        return raw_impl != nullptr && weak_impl.expired();
    }

    bool matches(const Tensor& t) const {
        if (!t.defined()) return raw_impl == nullptr;
        if (raw_impl == nullptr || weak_impl.expired()) return false;
        const TensorImpl* cur = t.unsafeGetTensorImpl().get();
        return cur == raw_impl && t.data_ptr() == data_ptr &&
               cur->version() == version;
    }
};

struct PackedWeightEntry {
    RnnPlanKey key;
    bool has_biases = false;
    std::vector<TensorTag> param_tags;
    Tensor weight_buf;
};

bool copy_param_into_buf(const Tensor& param_in, const ParamGroupLayout& grp,
                         uint8_t* dst_base, cudaStream_t stream,
                         DType compute_dt) {
    Tensor p = (param_in.dtype() == compute_dt) ? param_in : param_in.to(compute_dt);
    if (!p.is_contiguous()) p = p.contiguous();
    const size_t total_bytes =
        static_cast<size_t>(p.numel()) * static_cast<size_t>(p.itemsize());
    if (total_bytes != grp.total_bytes) return false;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(p.data_ptr());
    if (grp.contiguous) {
        return cudaMemcpyAsync(dst_base + grp.total_offset, src, total_bytes,
                               cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
    }
    size_t src_off = 0;
    for (const auto& s : grp.slices) {
        if (cudaMemcpyAsync(dst_base + s.offset_bytes, src + src_off, s.num_bytes,
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            return false;
        }
        src_off += s.num_bytes;
    }
    return true;
}

bool copy_param_from_buf(const uint8_t* src_base, const ParamGroupLayout& grp,
                         Tensor& dst_param, cudaStream_t stream) {
    const size_t total_bytes =
        static_cast<size_t>(dst_param.numel()) * static_cast<size_t>(dst_param.itemsize());
    if (total_bytes != grp.total_bytes) return false;
    uint8_t* dst = reinterpret_cast<uint8_t*>(dst_param.data_ptr());
    if (grp.contiguous) {
        return cudaMemcpyAsync(dst, src_base + grp.total_offset, total_bytes,
                               cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
    }
    size_t dst_off = 0;
    for (const auto& s : grp.slices) {
        if (cudaMemcpyAsync(dst + dst_off, src_base + s.offset_bytes, s.num_bytes,
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            return false;
        }
        dst_off += s.num_bytes;
    }
    return true;
}

std::optional<Tensor> pack_cudnn_weights(
    const CudnnRnnPlan* plan, const RnnPlanKey& key,
    const std::vector<Tensor>& params, bool has_biases,
    const Device& device, cudaStream_t stream, DType compute_dt) {
    // Heap-allocated process-wide cache so forward and autograd worker threads
    // share packed weight buffers and teardown never races CUDA driver unload.
    static auto* wcache_mu = new std::mutex();
    static auto* wcache = new std::deque<PackedWeightEntry>();
    {
        std::lock_guard<std::mutex> lock(*wcache_mu);
        for (auto it = wcache->rbegin(); it != wcache->rend(); ++it) {
            if (it->key == key && it->has_biases == has_biases &&
                it->param_tags.size() == params.size()) {
                bool all_match = true;
                for (size_t i = 0; i < params.size(); ++i) {
                    if (!it->param_tags[i].matches(params[i])) {
                        all_match = false;
                        break;
                    }
                }
                if (all_match) {
                    return it->weight_buf;
                }
            }
        }
    }

    Tensor weight_buf = Tensor::zeros(
        {static_cast<int64_t>(plan->weight_space_size)}, DType::UInt8, device);
    uint8_t* base = reinterpret_cast<uint8_t*>(weight_buf.data_ptr());
    const size_t stride = has_biases ? 4 : 2;
    if (params.size() != plan->layers.size() * stride) {
        return std::nullopt;
    }
    for (size_t pl = 0; pl < plan->layers.size(); ++pl) {
        const LayerLayout& ll = plan->layers[pl];
        const size_t base_i = pl * stride;
        if (!copy_param_into_buf(params[base_i], ll.w_ih, base, stream, compute_dt) ||
            !copy_param_into_buf(params[base_i + 1], ll.w_hh, base, stream, compute_dt)) {
            return std::nullopt;
        }
        if (has_biases) {
            const Tensor& b_ih = params[base_i + 2];
            const Tensor& b_hh = params[base_i + 3];
            if (b_ih.defined() && b_ih.numel() > 0 &&
                !copy_param_into_buf(b_ih, ll.b_ih, base, stream, compute_dt)) {
                return std::nullopt;
            }
            if (b_hh.defined() && b_hh.numel() > 0 &&
                !copy_param_into_buf(b_hh, ll.b_hh, base, stream, compute_dt)) {
                return std::nullopt;
            }
        }
    }

    PackedWeightEntry entry;
    entry.key = key;
    entry.has_biases = has_biases;
    entry.param_tags.reserve(params.size());
    for (const auto& p : params) entry.param_tags.push_back(TensorTag::from(p));
    entry.weight_buf = weight_buf;
    std::vector<PackedWeightEntry> evicted;
    {
        std::lock_guard<std::mutex> lock(*wcache_mu);
        for (auto it = wcache->begin(); it != wcache->end();) {
            bool dead = false;
            for (const auto& tag : it->param_tags) {
                if (tag.expired()) {
                    dead = true;
                    break;
                }
            }
            if (dead) {
                evicted.push_back(std::move(*it));
                it = wcache->erase(it);
            } else {
                ++it;
            }
        }
        if (wcache->size() >= 16) {
            evicted.push_back(std::move(wcache->front()));
            wcache->pop_front();
        }
        wcache->push_back(std::move(entry));
    }
    return weight_buf;
}

struct RnnIoDescs {
    cudnnRNNDataDescriptor_t x_desc = nullptr;
    cudnnRNNDataDescriptor_t y_desc = nullptr;
    cudnnTensorDescriptor_t h_desc = nullptr;
    cudnnTensorDescriptor_t c_desc = nullptr;

    ~RnnIoDescs() {
        if (x_desc) cudnnDestroyRNNDataDescriptor(x_desc);
        if (y_desc) cudnnDestroyRNNDataDescriptor(y_desc);
        if (h_desc) cudnnDestroyTensorDescriptor(h_desc);
        if (c_desc) cudnnDestroyTensorDescriptor(c_desc);
    }

    bool init(cudnnDataType_t dt, int64_t T, int64_t N, int64_t F,
              int64_t H, int64_t L, int64_t dirs, bool is_lstm) {
        std::vector<int> seq_lens(static_cast<size_t>(N), static_cast<int>(T));
        if (cudnnCreateRNNDataDescriptor(&x_desc) != CUDNN_STATUS_SUCCESS ||
            cudnnCreateRNNDataDescriptor(&y_desc) != CUDNN_STATUS_SUCCESS ||
            cudnnCreateTensorDescriptor(&h_desc) != CUDNN_STATUS_SUCCESS) {
            return false;
        }
        if (cudnnSetRNNDataDescriptor(
                x_desc, dt, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
                static_cast<int>(T), static_cast<int>(N), static_cast<int>(F),
                seq_lens.data(), nullptr) != CUDNN_STATUS_SUCCESS) {
            return false;
        }
        if (cudnnSetRNNDataDescriptor(
                y_desc, dt, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
                static_cast<int>(T), static_cast<int>(N),
                static_cast<int>(H * dirs), seq_lens.data(), nullptr) !=
            CUDNN_STATUS_SUCCESS) {
            return false;
        }
        int dims[5] = {static_cast<int>(L * dirs), static_cast<int>(N),
                       static_cast<int>(H), 1, 1};
        int strides[5] = {static_cast<int>(N * H), static_cast<int>(H), 1, 1, 1};
        if (cudnnSetTensorNdDescriptor(h_desc, dt, 5, dims, strides) !=
            CUDNN_STATUS_SUCCESS) {
            return false;
        }
        if (is_lstm) {
            if (cudnnCreateTensorDescriptor(&c_desc) != CUDNN_STATUS_SUCCESS ||
                cudnnSetTensorNdDescriptor(c_desc, dt, 5, dims, strides) !=
                    CUDNN_STATUS_SUCCESS) {
                return false;
            }
        }
        return true;
    }
};

struct CudnnRnnFwdCacheEntry {
    RnnPlanKey key;
    bool has_biases = false;
    bool batch_first = false;
    int64_t T = 0;
    int64_t N = 0;
    TensorTag input_tag;
    std::vector<TensorTag> hx_tags;
    std::vector<TensorTag> param_tags;
    Tensor y_seq;
    Tensor weight_buf;
    Tensor reserve_space;
};

std::mutex& cudnn_rnn_fwd_cache_mutex() {
    static auto* mu = new std::mutex();
    return *mu;
}

std::deque<CudnnRnnFwdCacheEntry>& cudnn_rnn_fwd_cache() {
    // Shared across forward and autograd device worker threads so backward
    // reuses forward reserve space instead of replaying cuDNN forward.
    static auto* cache = new std::deque<CudnnRnnFwdCacheEntry>();
    return *cache;
}

inline Tensor to_seq_major(const Tensor& t, bool batch_first, int64_t T,
                           int64_t N, int64_t C) {
    if (!batch_first) return t.is_contiguous() ? t : t.contiguous();
    if (T == 1) {
        Tensor c = t.is_contiguous() ? t : t.contiguous();
        return c.reshape({1, N, C});
    }
    return t.transpose(0, 1).contiguous();
}

inline Tensor from_seq_major(const Tensor& t_seq, bool batch_first, int64_t T,
                             int64_t N, int64_t C) {
    if (!batch_first) return t_seq;
    if (T == 1) return t_seq.reshape({N, 1, C});
    return t_seq.transpose(0, 1).contiguous();
}

} // namespace

std::optional<std::tuple<Tensor, Tensor, Tensor>> cudnn_rnn_forward_impl(
    int kind, const Tensor& input, const std::vector<Tensor>& hx,
    const std::vector<Tensor>& params, bool has_biases, int64_t num_layers,
    bool bidirectional, bool batch_first, double dropout_p, bool training,
    bool need_reserve) {
    if (!input.device().is_cuda() || input.dim() != 3) return std::nullopt;
    if (dropout_p != 0.0 && training && num_layers > 1) return std::nullopt;
    if (hx.empty() || (kind == 0 && hx.size() != 2)) return std::nullopt;
    const int64_t T = batch_first ? input.size(1) : input.size(0);
    const int64_t N = batch_first ? input.size(0) : input.size(1);
    const int64_t F = input.size(2);
    const int64_t H = hx[0].size(-1);
    const int64_t dirs = bidirectional ? 2 : 1;
    if (T <= 0 || N <= 0 || F <= 0 || H <= 0 || num_layers <= 0) {
        return std::nullopt;
    }
    if (kind == 0 && hx[0].size(-1) != hx[1].size(-1)) return std::nullopt;
    const DType dt = input.dtype();
    const Device dev = input.device();
    const int dev_idx = dev.index();
    // Promote small-H BFloat16 RNNs to Float32 inside cuDNN so cuDNN executes
    // its fused persistent small-H kernel instead of launching per-timestep
    // micro-kernels; outputs and gradients are cast back to BFloat16.
    const bool promote_bf16_to_f32 =
        (dt == DType::BFloat16) &&
        (cudnn_preferred_algo(kind, DType::Float32, H, dev_idx) ==
         CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H);
    const DType compute_dt = promote_bf16_to_f32 ? DType::Float32 : dt;
    cudnnDataType_t data_dt{}, math_prec{};
    if (!cudnn_rnn_dtypes(compute_dt, dev_idx, data_dt, math_prec)) return std::nullopt;
    for (const auto& h : hx) {
        if (!h.defined() || h.device() != dev || h.dtype() != dt) return std::nullopt;
    }
    for (const auto& p : params) {
        if (!p.defined() || p.device() != dev || p.dtype() != dt) return std::nullopt;
    }

    CUDAGuard device_guard(dev);
    RnnNoGradGuard no_grad;
    cudnnHandle_t handle = CUDAContext::getCudnnHandle();
    const cudaStream_t stream = getCurrentCUDAStream(dev_idx).stream();
    const bool allow_tf32 = tensorplay::globalContext().allowTF32CuDNN();

    const cudnnRNNAlgo_t first_algo = cudnn_preferred_algo(kind, compute_dt, H, dev_idx);
    const cudnnRNNAlgo_t algos[2] = {first_algo, CUDNN_RNN_ALGO_STANDARD};
    const int num_algos = (first_algo == CUDNN_RNN_ALGO_STANDARD) ? 1 : 2;

    Tensor x_seq = to_seq_major(input, batch_first, T, N, F);
    Tensor hx_c = hx[0].is_contiguous() ? hx[0] : hx[0].contiguous();
    Tensor cx_c = (kind == 0)
        ? (hx[1].is_contiguous() ? hx[1] : hx[1].contiguous())
        : Tensor();
    if (compute_dt != dt) {
        x_seq = x_seq.to(compute_dt);
        hx_c = hx_c.to(compute_dt);
        if (cx_c.defined()) cx_c = cx_c.to(compute_dt);
    }

    RnnIoDescs io;
    if (!io.init(data_dt, T, N, F, H, num_layers, dirs, kind == 0)) {
        return std::nullopt;
    }

    const cudnnForwardMode_t fwd_mode =
        need_reserve ? CUDNN_FWD_MODE_TRAINING : CUDNN_FWD_MODE_INFERENCE;

    for (int ai = 0; ai < num_algos; ++ai) {
        RnnPlanKey key{dev_idx, kind, F, H, num_layers, bidirectional,
                       static_cast<int>(compute_dt), allow_tf32,
                       static_cast<int>(algos[ai])};
        const CudnnRnnPlan* plan = get_or_build_rnn_plan(handle, key, dev, compute_dt);
        if (!plan) continue;

        size_t ws_size = 0;
        size_t rs_size = 0;
        if (cudnnGetRNNTempSpaceSizes(
                handle, plan->rnn_desc, fwd_mode, io.x_desc, &ws_size,
                need_reserve ? &rs_size : nullptr) != CUDNN_STATUS_SUCCESS) {
            continue;
        }

        auto wbuf_opt =
            pack_cudnn_weights(plan, key, params, has_biases, dev, stream, compute_dt);
        if (!wbuf_opt.has_value()) continue;
        Tensor weight_buf = std::move(*wbuf_opt);

        Tensor y_seq = Tensor::empty({T, N, H * dirs}, compute_dt, dev);
        Tensor hy = Tensor::empty({num_layers * dirs, N, H}, compute_dt, dev);
        Tensor cy = (kind == 0)
            ? Tensor::empty({num_layers * dirs, N, H}, compute_dt, dev)
            : Tensor();
        Tensor workspace = ws_size > 0
            ? Tensor::empty({static_cast<int64_t>(ws_size)}, DType::UInt8, dev)
            : Tensor();
        Tensor reserve = (need_reserve && rs_size > 0)
            ? Tensor::empty({static_cast<int64_t>(rs_size)}, DType::UInt8, dev)
            : Tensor();

        cudnnStatus_t st = cudnnRNNForward(
            handle,
            plan->rnn_desc,
            fwd_mode,
            nullptr,
            io.x_desc,
            x_seq.data_ptr(),
            io.y_desc,
            y_seq.data_ptr(),
            io.h_desc,
            hx_c.data_ptr(),
            hy.data_ptr(),
            kind == 0 ? io.c_desc : nullptr,
            kind == 0 ? cx_c.data_ptr() : nullptr,
            kind == 0 ? cy.data_ptr() : nullptr,
            plan->weight_space_size,
            weight_buf.data_ptr(),
            ws_size,
            ws_size > 0 ? workspace.data_ptr() : nullptr,
            need_reserve ? rs_size : 0,
            (need_reserve && rs_size > 0) ? reserve.data_ptr() : nullptr);
        if (st != CUDNN_STATUS_SUCCESS) {
            continue;
        }

        if (need_reserve) {
            CudnnRnnFwdCacheEntry ce;
            ce.key = key;
            ce.has_biases = has_biases;
            ce.batch_first = batch_first;
            ce.T = T;
            ce.N = N;
            ce.input_tag = TensorTag::from(input);
            ce.hx_tags.reserve(hx.size());
            for (const auto& h : hx) ce.hx_tags.push_back(TensorTag::from(h));
            ce.param_tags.reserve(params.size());
            for (const auto& p : params) ce.param_tags.push_back(TensorTag::from(p));
            ce.y_seq = y_seq;
            ce.weight_buf = weight_buf;
            ce.reserve_space = reserve;
            std::vector<CudnnRnnFwdCacheEntry> evicted;
            {
                std::lock_guard<std::mutex> lock(cudnn_rnn_fwd_cache_mutex());
                auto& fc = cudnn_rnn_fwd_cache();
                for (auto it = fc.begin(); it != fc.end();) {
                    if (it->input_tag.expired()) {
                        evicted.push_back(std::move(*it));
                        it = fc.erase(it);
                    } else {
                        ++it;
                    }
                }
                if (fc.size() >= 64) {
                    evicted.push_back(std::move(fc.front()));
                    fc.pop_front();
                }
                fc.push_back(std::move(ce));
            }
        }

        Tensor y_out = (compute_dt == dt) ? y_seq : y_seq.to(dt);
        Tensor y = from_seq_major(y_out, batch_first, T, N, H * dirs);
        if (compute_dt != dt) {
            hy = hy.to(dt);
            if (cy.defined()) cy = cy.to(dt);
        }
        return std::make_tuple(std::move(y), std::move(hy), std::move(cy));
    }

    return std::nullopt;
}

std::optional<std::tuple<Tensor, std::vector<Tensor>, std::vector<Tensor>>>
cudnn_rnn_backward(int kind, const Tensor& grad_y, const Tensor& grad_hy,
                   const Tensor& grad_cy, const Tensor& input,
                   const std::vector<Tensor>& hx,
                   const std::vector<Tensor>& params, bool has_biases,
                   int64_t num_layers, bool bidirectional, bool batch_first) {
    if (!input.device().is_cuda() || input.dim() != 3) return std::nullopt;
    if (hx.empty() || (kind == 0 && hx.size() != 2)) return std::nullopt;
    const int64_t T = batch_first ? input.size(1) : input.size(0);
    const int64_t N = batch_first ? input.size(0) : input.size(1);
    const int64_t F = input.size(2);
    const int64_t H = hx[0].size(-1);
    const int64_t dirs = bidirectional ? 2 : 1;
    if (T <= 0 || N <= 0 || F <= 0 || H <= 0 || num_layers <= 0) {
        return std::nullopt;
    }
    if (kind == 0 && hx[0].size(-1) != hx[1].size(-1)) return std::nullopt;
    const DType dt = input.dtype();
    const Device dev = input.device();
    const int dev_idx = dev.index();
    const bool promote_bf16_to_f32 =
        (dt == DType::BFloat16) &&
        (cudnn_preferred_algo(kind, DType::Float32, H, dev_idx) ==
         CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H);
    const DType compute_dt = promote_bf16_to_f32 ? DType::Float32 : dt;
    cudnnDataType_t data_dt{}, math_prec{};
    if (!cudnn_rnn_dtypes(compute_dt, dev_idx, data_dt, math_prec)) return std::nullopt;
    for (const auto& h : hx) {
        if (!h.defined() || h.device() != dev || h.dtype() != dt) return std::nullopt;
    }
    for (const auto& p : params) {
        if (!p.defined() || p.device() != dev || p.dtype() != dt) return std::nullopt;
    }

    CUDAGuard device_guard(dev);
    RnnNoGradGuard no_grad;
    cudnnHandle_t handle = CUDAContext::getCudnnHandle();
    const cudaStream_t stream = getCurrentCUDAStream(dev_idx).stream();
    const bool allow_tf32 = tensorplay::globalContext().allowTF32CuDNN();

    Tensor x_seq = to_seq_major(input, batch_first, T, N, F);
    Tensor dy_seq = to_seq_major(grad_y, batch_first, T, N, H * dirs);
    Tensor hx_c = hx[0].is_contiguous() ? hx[0] : hx[0].contiguous();
    Tensor cx_c = (kind == 0)
        ? (hx[1].is_contiguous() ? hx[1] : hx[1].contiguous())
        : Tensor();
    Tensor dhy_c = (grad_hy.defined() && grad_hy.numel() > 0)
        ? (grad_hy.is_contiguous() ? grad_hy : grad_hy.contiguous())
        : Tensor();
    Tensor dcy_c = (kind == 0 && grad_cy.defined() && grad_cy.numel() > 0)
        ? (grad_cy.is_contiguous() ? grad_cy : grad_cy.contiguous())
        : Tensor();
    if (compute_dt != dt) {
        x_seq = x_seq.to(compute_dt);
        dy_seq = dy_seq.to(compute_dt);
        hx_c = hx_c.to(compute_dt);
        if (cx_c.defined()) cx_c = cx_c.to(compute_dt);
        if (dhy_c.defined()) dhy_c = dhy_c.to(compute_dt);
        if (dcy_c.defined()) dcy_c = dcy_c.to(compute_dt);
    }

    RnnIoDescs io;
    if (!io.init(data_dt, T, N, F, H, num_layers, dirs, kind == 0)) {
        return std::nullopt;
    }

    // Look up cached forward (y_seq, weight_buf, reserve_space) LIFO.
    Tensor y_seq;
    Tensor weight_buf;
    Tensor reserve_space;
    const CudnnRnnPlan* plan = nullptr;
    RnnPlanKey matched_key{};
    bool cache_hit = false;
    {
        std::lock_guard<std::mutex> lock(cudnn_rnn_fwd_cache_mutex());
        auto& fc = cudnn_rnn_fwd_cache();
        for (size_t idx = fc.size(); idx-- > 0;) {
            const auto& e = fc[idx];
            if (e.key.dev_idx == dev_idx && e.key.kind == kind &&
                e.key.input_size == F && e.key.hidden_size == H &&
                e.key.num_layers == num_layers &&
                e.key.bidirectional == bidirectional &&
                e.key.dtype == static_cast<int>(compute_dt) &&
                e.key.allow_tf32 == allow_tf32 &&
                e.has_biases == has_biases && e.batch_first == batch_first &&
                e.T == T && e.N == N && e.hx_tags.size() == hx.size() &&
                e.param_tags.size() == params.size() &&
                e.input_tag.matches(input)) {
                bool ok = true;
                for (size_t i = 0; i < hx.size() && ok; ++i) {
                    if (!e.hx_tags[i].matches(hx[i])) ok = false;
                }
                for (size_t i = 0; i < params.size() && ok; ++i) {
                    if (!e.param_tags[i].matches(params[i])) ok = false;
                }
                if (ok) {
                    matched_key = e.key;
                    y_seq = std::move(fc[idx].y_seq);
                    weight_buf = std::move(fc[idx].weight_buf);
                    reserve_space = std::move(fc[idx].reserve_space);
                    fc.erase(fc.begin() + static_cast<ptrdiff_t>(idx));
                    cache_hit = true;
                    break;
                }
            }
        }
    }
    if (cache_hit) {
        plan = get_or_build_rnn_plan(handle, matched_key, dev, compute_dt);
    }

    size_t ws_size = 0;
    size_t rs_size = 0;
    if (!plan || !y_seq.defined() || !weight_buf.defined()) {
        // Cache miss (e.g. retain_graph=True second backward): replay forward
        // training in cuDNN once to materialize (y_seq, reserve_space).
        const cudnnRNNAlgo_t first_algo =
            cudnn_preferred_algo(kind, compute_dt, H, dev_idx);
        const cudnnRNNAlgo_t algos[2] = {first_algo, CUDNN_RNN_ALGO_STANDARD};
        const int num_algos = (first_algo == CUDNN_RNN_ALGO_STANDARD) ? 1 : 2;
        bool replayed = false;
        for (int ai = 0; ai < num_algos; ++ai) {
            RnnPlanKey key{dev_idx, kind, F, H, num_layers, bidirectional,
                           static_cast<int>(compute_dt), allow_tf32,
                           static_cast<int>(algos[ai])};
            const CudnnRnnPlan* cand = get_or_build_rnn_plan(handle, key, dev, compute_dt);
            if (!cand) continue;
            if (cudnnGetRNNTempSpaceSizes(
                    handle, cand->rnn_desc, CUDNN_FWD_MODE_TRAINING,
                    io.x_desc, &ws_size, &rs_size) != CUDNN_STATUS_SUCCESS) {
                continue;
            }
            auto wbuf_opt =
                pack_cudnn_weights(cand, key, params, has_biases, dev, stream, compute_dt);
            if (!wbuf_opt.has_value()) continue;
            Tensor y_tmp = Tensor::empty({T, N, H * dirs}, compute_dt, dev);
            Tensor hy_tmp = Tensor::empty({num_layers * dirs, N, H}, compute_dt, dev);
            Tensor cy_tmp = (kind == 0)
                ? Tensor::empty({num_layers * dirs, N, H}, compute_dt, dev)
                : Tensor();
            Tensor ws_tmp = ws_size > 0
                ? Tensor::empty({static_cast<int64_t>(ws_size)}, DType::UInt8, dev)
                : Tensor();
            Tensor rs_tmp = rs_size > 0
                ? Tensor::empty({static_cast<int64_t>(rs_size)}, DType::UInt8, dev)
                : Tensor();
            if (cudnnRNNForward(
                    handle, cand->rnn_desc, CUDNN_FWD_MODE_TRAINING, nullptr,
                    io.x_desc, x_seq.data_ptr(), io.y_desc, y_tmp.data_ptr(),
                    io.h_desc, hx_c.data_ptr(), hy_tmp.data_ptr(),
                    kind == 0 ? io.c_desc : nullptr,
                    kind == 0 ? cx_c.data_ptr() : nullptr,
                    kind == 0 ? cy_tmp.data_ptr() : nullptr,
                    cand->weight_space_size, wbuf_opt->data_ptr(),
                    ws_size, ws_size > 0 ? ws_tmp.data_ptr() : nullptr,
                    rs_size, rs_size > 0 ? rs_tmp.data_ptr() : nullptr) !=
                CUDNN_STATUS_SUCCESS) {
                continue;
            }
            plan = cand;
            y_seq = std::move(y_tmp);
            weight_buf = std::move(*wbuf_opt);
            reserve_space = std::move(rs_tmp);
            replayed = true;
            break;
        }
        if (!replayed) return std::nullopt;
    } else {
        if (cudnnGetRNNTempSpaceSizes(
                handle, plan->rnn_desc, CUDNN_FWD_MODE_TRAINING,
                io.x_desc, &ws_size, &rs_size) != CUDNN_STATUS_SUCCESS) {
            return std::nullopt;
        }
    }

    const size_t actual_rs = reserve_space.defined()
        ? static_cast<size_t>(reserve_space.numel())
        : 0;
    Tensor workspace = ws_size > 0
        ? Tensor::empty({static_cast<int64_t>(ws_size)}, DType::UInt8, dev)
        : Tensor();
    Tensor dx_seq = Tensor::empty({T, N, F}, compute_dt, dev);
    Tensor dhx = Tensor::empty({num_layers * dirs, N, H}, compute_dt, dev);
    Tensor dcx = (kind == 0)
        ? Tensor::empty({num_layers * dirs, N, H}, compute_dt, dev)
        : Tensor();

    if (cudnnRNNBackwardData_v8(
            handle,
            plan->rnn_desc,
            nullptr,
            io.y_desc,
            y_seq.data_ptr(),
            dy_seq.data_ptr(),
            io.x_desc,
            dx_seq.data_ptr(),
            io.h_desc,
            hx_c.data_ptr(),
            dhy_c.defined() ? dhy_c.data_ptr() : nullptr,
            dhx.data_ptr(),
            kind == 0 ? io.c_desc : nullptr,
            kind == 0 ? cx_c.data_ptr() : nullptr,
            (kind == 0 && dcy_c.defined()) ? dcy_c.data_ptr() : nullptr,
            kind == 0 ? dcx.data_ptr() : nullptr,
            plan->weight_space_size,
            weight_buf.data_ptr(),
            ws_size,
            ws_size > 0 ? workspace.data_ptr() : nullptr,
            actual_rs,
            actual_rs > 0 ? reserve_space.data_ptr() : nullptr) !=
        CUDNN_STATUS_SUCCESS) {
        return std::nullopt;
    }

    Tensor dweight_buf = Tensor::zeros(
        {static_cast<int64_t>(plan->weight_space_size)}, DType::UInt8, dev);
    if (cudnnRNNBackwardWeights_v8(
            handle,
            plan->rnn_desc,
            CUDNN_WGRAD_MODE_ADD,
            nullptr,
            io.x_desc,
            x_seq.data_ptr(),
            io.h_desc,
            hx_c.data_ptr(),
            io.y_desc,
            y_seq.data_ptr(),
            plan->weight_space_size,
            dweight_buf.data_ptr(),
            ws_size,
            ws_size > 0 ? workspace.data_ptr() : nullptr,
            actual_rs,
            actual_rs > 0 ? reserve_space.data_ptr() : nullptr) !=
        CUDNN_STATUS_SUCCESS) {
        return std::nullopt;
    }

    const uint8_t* dw_base =
        reinterpret_cast<const uint8_t*>(dweight_buf.data_ptr());
    const size_t pstride = has_biases ? 4 : 2;
    if (params.size() != plan->layers.size() * pstride) {
        return std::nullopt;
    }
    std::vector<Tensor> grad_params(params.size());
    for (size_t pl = 0; pl < plan->layers.size(); ++pl) {
        const LayerLayout& ll = plan->layers[pl];
        const size_t base_i = pl * pstride;
        grad_params[base_i] = Tensor::empty(
            static_cast<std::vector<int64_t>>(params[base_i].shape()), compute_dt, dev);
        grad_params[base_i + 1] = Tensor::empty(
            static_cast<std::vector<int64_t>>(params[base_i + 1].shape()), compute_dt, dev);
        if (!copy_param_from_buf(dw_base, ll.w_ih, grad_params[base_i], stream) ||
            !copy_param_from_buf(dw_base, ll.w_hh, grad_params[base_i + 1], stream)) {
            return std::nullopt;
        }
        if (has_biases) {
            grad_params[base_i + 2] = Tensor::empty(
                static_cast<std::vector<int64_t>>(params[base_i + 2].shape()), compute_dt, dev);
            grad_params[base_i + 3] = Tensor::empty(
                static_cast<std::vector<int64_t>>(params[base_i + 3].shape()), compute_dt, dev);
            if (!copy_param_from_buf(dw_base, ll.b_ih, grad_params[base_i + 2], stream) ||
                !copy_param_from_buf(dw_base, ll.b_hh, grad_params[base_i + 3], stream)) {
                return std::nullopt;
            }
        }
    }
    if (compute_dt != dt) {
        for (auto& gp : grad_params) {
            if (gp.defined()) gp = gp.to(dt);
        }
        dx_seq = dx_seq.to(dt);
        dhx = dhx.to(dt);
        if (dcx.defined()) dcx = dcx.to(dt);
    }

    Tensor grad_input = from_seq_major(dx_seq, batch_first, T, N, F);
    std::vector<Tensor> hx_grads;
    hx_grads.push_back(std::move(dhx));
    if (kind == 0) {
        hx_grads.push_back(std::move(dcx));
    }
    return std::make_tuple(std::move(grad_input), std::move(hx_grads),
                           std::move(grad_params));
}

#else

std::optional<std::tuple<Tensor, std::vector<Tensor>, std::vector<Tensor>>>
cudnn_rnn_backward(int /*kind*/, const Tensor& /*grad_y*/,
                   const Tensor& /*grad_hy*/, const Tensor& /*grad_cy*/,
                   const Tensor& /*input*/, const std::vector<Tensor>& /*hx*/,
                   const std::vector<Tensor>& /*params*/, bool /*has_biases*/,
                   int64_t /*num_layers*/, bool /*bidirectional*/,
                   bool /*batch_first*/) {
    return std::nullopt;
}

#endif

} // namespace rnn

// ---------------------------------------------------------------------------
// Sequence runner: layers of (LSTMCell / GRUCell / SimpleCell) driving the
// fused-cell primitives above, one sequence-wide input-side GEMM per
// layer+direction and a per-timestep hidden-side GEMM + cell update.
// ---------------------------------------------------------------------------

namespace {

inline Tensor rnn_row_gates(const Tensor& x2d, const Tensor& w,
                            const Tensor& b, int64_t t, int64_t N) {
    // Gates for timestep t: mm(x[t], w^T) + b  ((N,G)).
    Tensor g = x2d.narrow(0, t * N, N).mm(w.t());
    if (b.numel() > 0) g = g + b;
    return g;
}

// The rnn autograd wrapper attaches the RNN backward nodes to the outputs and
// those replay the forward themselves (RNNBackward.h); the graph the per-op
// wrappers would build inside rnn_cuda_impl is never consumed.  Suppress it.
struct RnnForwardNoGrad {
    RnnForwardNoGrad() : prev_(GradMode::is_enabled()) { GradMode::set_enabled(false); }
    ~RnnForwardNoGrad() { GradMode::set_enabled(prev_); }
    bool prev_;
};

static std::tuple<Tensor, Tensor, Tensor> rnn_cuda_impl(
    int kind,  // 0=lstm, 1=gru, 2=tanh, 3=relu
    const Tensor& input, const std::vector<Tensor>& hx,
    const std::vector<Tensor>& params, bool has_biases, int64_t num_layers,
    bool bidirectional, bool batch_first,
    double dropout_p, bool training) {
    CUDAGuard device_guard(input.device());
#if defined(USE_CUDNN) && !defined(USE_ROCM) && defined(CUDNN_VERSION) && (CUDNN_VERSION >= 8000)
    bool need_reserve = false;
    if (GradMode::is_enabled() && !InferenceMode::is_enabled() &&
        !autograd_dispatch_excluded()) {
        need_reserve = input.requires_grad();
        for (const auto& h : hx) {
            if (need_reserve) break;
            if (h.defined() && h.requires_grad()) need_reserve = true;
        }
        for (const auto& p : params) {
            if (need_reserve) break;
            if (p.defined() && p.requires_grad()) need_reserve = true;
        }
    }
    if (auto cudnn_res = tensorplay::cuda::rnn::cudnn_rnn_forward_impl(
            kind, input, hx, params, has_biases, num_layers, bidirectional,
            batch_first, dropout_p, training, need_reserve)) {
        return std::move(*cudnn_res);
    }
#endif
    RnnForwardNoGrad no_grad_guard;
    using tensorplay::cuda::rnn::fused_gru_cell;
    using tensorplay::cuda::rnn::fused_lstm_cell;

    Tensor x = batch_first ? input.transpose(0, 1).contiguous() : input.contiguous();
    const int64_t T = x.size(0), N = x.size(1);
    if (hx.empty()) TP_THROW(RuntimeError, "rnn: hx required");
    // two hidden states"); an undersized hx would read past the vector.
    if (kind == 0 && hx.size() != 2) TP_THROW(RuntimeError, "lstm expects two hidden states");
    const int64_t L = num_layers;
    const int64_t dirs = bidirectional ? 2 : 1;
    const int64_t H = hx[0].size(-1);
    const DType dt = x.dtype();

    if (T == 0 || N == 0) {
        std::vector<int64_t> out_shape = batch_first
            ? std::vector<int64_t>{N, T, H * dirs}
            : std::vector<int64_t>{T, N, H * dirs};
        return {Tensor::empty(out_shape, dt, x.device()),
                hx[0].clone(),
                kind == 0 ? hx[1].clone() : Tensor()};
    }

    Tensor hn_out = Tensor::zeros({L * dirs, N, H}, hx[0].dtype(), x.device());
    Tensor cn_out = kind == 0
        ? Tensor::zeros({L * dirs, N, H}, hx[0].dtype(), x.device())
        : Tensor();

    size_t ppi = 0;  // params cursor: per layer/direction w_ih, w_hh[, b_ih, b_hh]
    auto param_at = [&](void) -> const Tensor& {
        return params.at(ppi++);
    };

    for (int64_t layer = 0; layer < L; ++layer) {
        // Per-direction outputs written through Tensor::select views (narrow
        // must not be used as an assignment target), concatenated along the
        // feature dim afterwards.
        std::vector<Tensor> dir_outs;
        for (int64_t dir = 0; dir < dirs; ++dir) {
            const int64_t state_idx = layer * dirs + dir;
            Tensor h = hx[0].select(0, state_idx).contiguous();
            Tensor c = kind == 0 ? hx[1].select(0, state_idx).contiguous() : h;

            const Tensor& w_ih = param_at();
            const Tensor& w_hh = param_at();
            Tensor b_ih, b_hh;
            if (has_biases) {
                b_ih = param_at();
                b_hh = param_at();
                if (!b_ih.defined() || b_ih.numel() == 0) b_ih = Tensor();
                if (!b_hh.defined() || b_hh.numel() == 0) b_hh = Tensor();
            }

            // Input-side gates for the whole sequence in one GEMM:
            // (T*N, feat) @ (feat, G)^T -> (T*N, G).
            Tensor x2d = x.reshape({T * N, x.size(2)});
            Tensor in_gates = x2d.mm(w_ih.t());
            if (b_ih.defined() && b_ih.numel() > 0) in_gates = in_gates + b_ih;
            const int64_t G = in_gates.size(1);

            Tensor dir_out = Tensor::zeros({T, N, H}, dt, x.device());
            for (int64_t t = 0; t < T; ++t) {
                const int64_t tt = dir == 0 ? t : (T - 1 - t);
                Tensor ig_row = in_gates.narrow(0, tt * N, N);
                Tensor hg_row = h.mm(w_hh.t());
                if (b_hh.defined() && b_hh.numel() > 0) hg_row = hg_row + b_hh;

                if (kind == 0) {
                    auto r = fused_lstm_cell(ig_row, hg_row, c, Tensor(), Tensor());
                    h = std::get<0>(r);
                    c = std::get<1>(r);
                } else if (kind == 1) {
                    auto r = fused_gru_cell(ig_row, hg_row, h, Tensor(), Tensor());
                    h = std::get<0>(r);
                } else {
                    Tensor gates = ig_row + hg_row;
                    h = (kind == 2) ? gates.tanh() : gates.relu();
                }

                dir_out.select(0, tt).copy_(h);
                hn_out.select(0, state_idx).copy_(h);
                if (kind == 0) cn_out.select(0, state_idx).copy_(c);
            }
            dir_outs.push_back(dir_out);
        }
        Tensor layer_out;
        if (dirs == 1) {
            layer_out = dir_outs[0];
        } else {
            layer_out = Tensor::cat({dir_outs[0], dir_outs[1]}, 2);
        }
        x = layer_out;
        // Dropout applies to every layer's output except the last one.
        if (dropout_p != 0 && training && layer < L - 1) {
            x = ::tensorplay::detail::redispatch_dropout_function(x, dropout_p, true);
        }
    }
    Tensor y = batch_first ? x.transpose(0, 1).contiguous() : x;
    return {y, hn_out, cn_out};
}

}  // namespace

std::tuple<Tensor, Tensor, Tensor> lstm_cuda(const Tensor& input,
                                             const std::vector<Tensor>& hx,
                                             const std::vector<Tensor>& params,
                                             bool has_biases, int64_t num_layers,
                                             double dropout_p, bool training,
                                             bool bidirectional, bool batch_first) {
    return rnn_cuda_impl(0, input, hx, params, has_biases, num_layers,
                         bidirectional, batch_first, dropout_p, training);
}
std::tuple<Tensor, Tensor> gru_cuda(const Tensor& input, const std::vector<Tensor>& hx,
                                    const std::vector<Tensor>& params, bool has_biases,
                                    int64_t num_layers, double dropout_p, bool training,
                                    bool bidirectional, bool batch_first) {
    auto r = rnn_cuda_impl(1, input, hx, params, has_biases, num_layers,
                           bidirectional, batch_first, dropout_p, training);
    return {std::get<0>(r), std::get<1>(r)};
}
std::tuple<Tensor, Tensor> rnn_relu_cuda(const Tensor& input, const std::vector<Tensor>& hx,
                                         const std::vector<Tensor>& params, bool has_biases,
                                         int64_t num_layers, double dropout_p, bool training,
                                         bool bidirectional, bool batch_first) {
    auto r = rnn_cuda_impl(3, input, hx, params, has_biases, num_layers,
                           bidirectional, batch_first, dropout_p, training);
    return {std::get<0>(r), std::get<1>(r)};
}
std::tuple<Tensor, Tensor> rnn_tanh_cuda(const Tensor& input, const std::vector<Tensor>& hx,
                                         const std::vector<Tensor>& params, bool has_biases,
                                         int64_t num_layers, double dropout_p, bool training,
                                         bool bidirectional, bool batch_first) {
    auto r = rnn_cuda_impl(2, input, hx, params, has_biases, num_layers,
                           bidirectional, batch_first, dropout_p, training);
    return {std::get<0>(r), std::get<1>(r)};
}

TENSORPLAY_LIBRARY_IMPL(CUDA, RnnSequence) {
    m.impl("lstm", lstm_cuda);
    m.impl("gru", gru_cuda);
    m.impl("rnn_relu", rnn_relu_cuda);
    m.impl("rnn_tanh", rnn_tanh_cuda);
}

namespace {


Tensor gate_slice(const Tensor& gates, int64_t idx, int64_t total_gates) {
    const int64_t span = gates.size(-1) / total_gates;
    return gates.narrow(-1, idx * span, span);
}


std::tuple<Tensor, Tensor> interop__thnn_fused_gru_cell_cuda(
        const Tensor& input_gates, const Tensor& hidden_gates,
        const Tensor& hx, const std::optional<Tensor>& input_bias,
        const std::optional<Tensor>& hidden_bias) {
    Tensor gi = input_gates;
    Tensor gh = hidden_gates;
    if (input_bias.has_value() && input_bias->defined()) {
        gi = ops::add(gi, *input_bias);
    }
    if (hidden_bias.has_value() && hidden_bias->defined()) {
        gh = ops::add(gh, *hidden_bias);
    }
    Tensor r = ops::sigmoid(ops::add(gate_slice(gi, 0, 3), gate_slice(gh, 0, 3)));
    Tensor z = ops::sigmoid(ops::add(gate_slice(gi, 1, 3), gate_slice(gh, 1, 3)));
    Tensor n = ops::tanh(ops::add(gate_slice(gi, 2, 3),
                                  ops::mul(r, gate_slice(gh, 2, 3))));
    Tensor hy = ops::add(n, ops::mul(z, ops::sub(hx, n)));
    // Workspace layout: [r, z, n, hx, gh_n + b_n].
    Tensor workspace = ops::cat(
        {r, z, n, hx, gate_slice(gh, 2, 3)}, -1);
    return std::make_tuple(hy, workspace);
}


// ---------------------------------------------------------------------------
// _thnn_fused_lstm_cell: gates run along the last dimension in
// [input, forget, cell, output] order.
//
// cy = f * cx + i * c, hy = o * tanh(cy).  The workspace saves [i, f, c, o].
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor, Tensor> interop__thnn_fused_lstm_cell_cuda(
        const Tensor& input_gates, const Tensor& hidden_gates,
        const Tensor& cx, const std::optional<Tensor>& input_bias,
        const std::optional<Tensor>& hidden_bias) {
    Tensor gi = input_gates;
    Tensor gh = hidden_gates;
    if (input_bias.has_value() && input_bias->defined()) {
        gi = ops::add(gi, *input_bias);
    }
    if (hidden_bias.has_value() && hidden_bias->defined()) {
        gh = ops::add(gh, *hidden_bias);
    }
    Tensor i = ops::sigmoid(ops::add(gate_slice(gi, 0, 4), gate_slice(gh, 0, 4)));
    Tensor f = ops::sigmoid(ops::add(gate_slice(gi, 1, 4), gate_slice(gh, 1, 4)));
    Tensor c = ops::tanh(ops::add(gate_slice(gi, 2, 4), gate_slice(gh, 2, 4)));
    Tensor o = ops::sigmoid(ops::add(gate_slice(gi, 3, 4), gate_slice(gh, 3, 4)));
    Tensor cy = ops::add(ops::mul(f, cx), ops::mul(i, c));
    Tensor hy = ops::mul(o, ops::tanh(cy));
    Tensor workspace = ops::cat({i, f, c, o}, -1);
    return std::make_tuple(hy, cy, workspace);
}


std::tuple<Tensor, Tensor, Tensor> interop__thnn_fused_lstm_cell_backward_impl_cuda(
        const std::optional<Tensor>& grad_hy,
        const std::optional<Tensor>& grad_cy, const Tensor& cx,
        const Tensor& cy, const Tensor& workspace, bool has_bias) {
    const bool has_ghy = grad_hy.has_value() && grad_hy->defined();
    const bool has_gcy = grad_cy.has_value() && grad_cy->defined();
    if (!has_ghy && !has_gcy) {
        return std::tuple<Tensor, Tensor, Tensor>();
    }
    Tensor i = gate_slice(workspace, 0, 4);
    Tensor f = gate_slice(workspace, 1, 4);
    Tensor c = gate_slice(workspace, 2, 4);
    Tensor o = gate_slice(workspace, 3, 4);
    Tensor tanh_cy = ops::tanh(cy);
    Tensor go = has_ghy ? *grad_hy : Tensor();
    Tensor goc = has_gcy ? *grad_cy : Tensor();
    // hy = o * tanh(cy); cy = f * cx + i * c.
    Tensor gog = has_ghy ? ops::mul(go, tanh_cy) : Tensor();
    // gcx accumulates the total cell gradient before the forget gate.
    Tensor gcx;
    if (has_ghy) {
        Tensor tanh_cy_sq = ops::mul(tanh_cy, tanh_cy);
        gcx = ops::add(ops::mul(go, ops::mul(o,
                                  ops::sub(ops::ones_like(tanh_cy_sq),
                                           tanh_cy_sq))),
                       has_gcy ? goc : ops::zeros_like(cy));
    } else {
        gcx = goc;
    }
    Tensor gig = ops::mul(gcx, c);
    Tensor gfg = ops::mul(gcx, cx);
    Tensor gcg = ops::mul(gcx, i);
    Tensor grad_cx = ops::mul(gcx, f);
    gig = ops::mul(gig, ops::mul(ops::sub(ops::ones_like(i), i), i));
    gfg = ops::mul(gfg, ops::mul(ops::sub(ops::ones_like(f), f), f));
    gcg = ops::mul(gcg, ops::sub(ops::ones_like(ops::mul(c, c)), ops::mul(c, c)));
    if (has_ghy) {
        gog = ops::mul(gog, ops::mul(ops::sub(ops::ones_like(o), o), o));
    } else {
        gog = ops::zeros_like(o);
    }
    Tensor grad_gates = ops::cat({gig, gfg, gcg, gog}, -1);
    Tensor grad_bias;
    if (has_bias) {
        std::vector<int64_t> reduce_dims;
        for (int64_t d = 0; d < grad_gates.dim() - 1; ++d) {
            reduce_dims.push_back(d);
        }
        grad_bias = ops::sum(grad_gates, reduce_dims, false);
    }
    return std::make_tuple(grad_gates, grad_cx, grad_bias);
}


std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor>
interop__thnn_fused_gru_cell_backward_cuda(const Tensor& grad_hy,
                                           const Tensor& workspace,
                                           bool has_bias) {
    // Workspace slices (per hidden unit): r, z, n, hx, hgn.
    Tensor r = gate_slice(workspace, 0, 5);
    Tensor z = gate_slice(workspace, 1, 5);
    Tensor n = gate_slice(workspace, 2, 5);
    Tensor hx = gate_slice(workspace, 3, 5);
    Tensor hgn = gate_slice(workspace, 4, 5);
    Tensor go = grad_hy;
    // hy = n + z * (hx - n):
    //   dz = go * (hx - n) * z * (1 - z)
    //   dn = go * (1 - z) * (1 - n^2)
    //   dhx = go * z
    //   dr = dn * hgn * r * (1 - r)
    // gate grads: input [dr, dz, dn]; hidden [dr, dz, r * dn].
    Tensor sig_z = ops::mul(z, ops::sub(ops::ones_like(z), z));
    Tensor sig_r = ops::mul(r, ops::sub(ops::ones_like(r), r));
    Tensor gz = ops::mul(ops::mul(go, ops::sub(hx, n)), sig_z);
    Tensor gn = ops::mul(ops::mul(go, ops::sub(ops::ones_like(z), z)),
                         ops::sub(ops::ones_like(ops::mul(n, n)), ops::mul(n, n)));
    Tensor gr = ops::mul(ops::mul(gn, hgn), sig_r);
    Tensor grad_hx = ops::mul(go, z);
    Tensor grad_input_gates = ops::cat({gr, gz, gn}, -1);
    Tensor grad_hidden_gates = ops::cat({gr, gz, ops::mul(r, gn)}, -1);
    Tensor grad_input_bias;
    Tensor grad_hidden_bias;
    if (has_bias) {
        // Bias gradients sum over every batch axis.
        std::vector<int64_t> reduce_dims;
        for (int64_t d = 0; d < grad_input_gates.dim() - 1; ++d) {
            reduce_dims.push_back(d);
        }
        grad_input_bias = ops::sum(grad_input_gates, reduce_dims, false);
        grad_hidden_bias = ops::sum(grad_hidden_gates, reduce_dims, false);
    }
    return std::make_tuple(grad_input_gates, grad_hidden_gates, grad_hx,
                           grad_input_bias, grad_hidden_bias);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, RnnInterop) {
    // fused rnn cells
    m.impl("_thnn_fused_gru_cell", interop__thnn_fused_gru_cell_cuda);
    m.impl("_thnn_fused_gru_cell_backward", interop__thnn_fused_gru_cell_backward_cuda);
    m.impl("_thnn_fused_lstm_cell", interop__thnn_fused_lstm_cell_cuda);
    m.impl("_thnn_fused_lstm_cell_backward_impl", interop__thnn_fused_lstm_cell_backward_impl_cuda);
}

namespace {

std::tuple<Tensor, Tensor, Tensor> lstm_meta(
    const Tensor& input, const std::vector<Tensor>& hx,
    const std::vector<Tensor>& /*params*/, bool /*has_biases*/,
    int64_t num_layers, double /*dropout_p*/, bool /*training*/,
    bool bidirectional, bool batch_first) {
    const int64_t dirs = bidirectional ? 2 : 1;
    const int64_t T = batch_first ? input.size(1) : input.size(0);
    const int64_t N = batch_first ? input.size(0) : input.size(1);
    const int64_t H = hx[0].size(-1);
    const int64_t C = hx.size() > 1 ? hx[1].size(-1) : H;
    std::vector<int64_t> out_shape = batch_first
        ? std::vector<int64_t>{N, T, H * dirs}
        : std::vector<int64_t>{T, N, H * dirs};
    const Device meta(DeviceType::Meta);
    return {Tensor::empty(out_shape, input.dtype(), meta),
            Tensor::empty({num_layers * dirs, N, H}, hx[0].dtype(), meta),
            Tensor::empty({num_layers * dirs, N, C}, hx[0].dtype(), meta)};
}

std::tuple<Tensor, Tensor> one_hidden_rnn_meta(
    const Tensor& input, const std::vector<Tensor>& hx,
    const std::vector<Tensor>& /*params*/, bool /*has_biases*/,
    int64_t num_layers, double /*dropout_p*/, bool /*training*/,
    bool bidirectional, bool batch_first) {
    const int64_t dirs = bidirectional ? 2 : 1;
    const int64_t T = batch_first ? input.size(1) : input.size(0);
    const int64_t N = batch_first ? input.size(0) : input.size(1);
    const int64_t H = hx[0].size(-1);
    std::vector<int64_t> out_shape = batch_first
        ? std::vector<int64_t>{N, T, H * dirs}
        : std::vector<int64_t>{T, N, H * dirs};
    const Device meta(DeviceType::Meta);
    return {Tensor::empty(out_shape, input.dtype(), meta),
            Tensor::empty({num_layers * dirs, N, H}, hx[0].dtype(), meta)};
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(Meta, RnnSequenceMeta) {
    m.impl("lstm", lstm_meta);
    m.impl("gru", one_hidden_rnn_meta);
    m.impl("rnn_tanh", one_hidden_rnn_meta);
    m.impl("rnn_relu", one_hidden_rnn_meta);
}

}  // namespace cuda
}  // namespace tensorplay
