// Shape-only kernels for scaled dot-product attention on the meta
// device.  The composed attention builds its answer from recordable
// primitives -- a transposed score product, an optional additive mask,
// a last-dim softmax and a weighted value product -- so the checks the
// primitives would run are run here, and the result keeps the score
// product's batch geometry with the query's row extent and the value's
// head extent.  The log-sum-exp plane drops the score plane's last
// extent and is always reported in single precision.
#include "MetaCommon.h"

#include "Tensor.h"
#include "TensorImpl.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "Scalar.h"
#include "DType.h"
#include "DTypeNames.h"
#include "TypeProperties.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#if defined(USE_CUDA) && !defined(USE_ROCM) && !defined(USE_METAX) && \
    !defined(USE_COREX) &&                                            \
    __has_include("../cuda/transformers/flash/flash.h") &&            \
    __has_include("cute/tensor.hpp")
#define TP_META_HAS_NATIVE_CUTE_FLASH 1
#include "CUDARuntime.h"
#include "backend/cuda/CUDADevice.h"
#endif

#include <optional>
#include <tuple>
#include <vector>

namespace tensorplay {
namespace meta {
namespace {

namespace ops = tpx::ops;

constexpr int64_t kFusedMaxHeadDim = 256;

inline bool meta_flash_sm80_ready() {
#if defined(TP_META_HAS_NATIVE_CUTE_FLASH)
    // Avoid creating a CUDA context during pure-CPU or standalone meta tracing;
    // once CUDA is initialized, check the active device's compute capability.
    if (!tensorplay::cuda::isCudaInitialized()) {
        return true;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                               tensorplay::cuda::currentDevice()) != cudaSuccess) {
        return false;
    }
    return major >= 8;
#else
    return false;
#endif
}

inline int meta_flash_bwd_smem_bytes(int64_t d) {
    switch (d) {
        case 32:  return 98304;
        case 64:  return 73728;
        case 96:  return 94208;
        case 128: return 81920;
        case 192: return 98304;
        case 256: return 98304;
        default:  return -1;
    }
}

inline bool meta_flash_bwd_schedule_serves(int64_t d) {
    const int wanted = meta_flash_bwd_smem_bytes(d);
    if (wanted < 0) return false;
#if defined(TP_META_HAS_NATIVE_CUTE_FLASH)
    if (!tensorplay::cuda::isCudaInitialized()) {
        return true;
    }
    int max_smem = 0;
    if (cudaDeviceGetAttribute(&max_smem,
                               cudaDevAttrMaxSharedMemoryPerBlockOptin,
                               tensorplay::cuda::currentDevice()) != cudaSuccess) {
        return false;
    }
    return wanted <= max_smem;
#else
    return false;
#endif
}

inline bool is_flash_half_head_dim(int64_t d) {
    return d == 32 || d == 64 || d == 96 || d == 128 || d == 192 || d == 256;
}

inline bool is_flash_fp32_head_dim(int64_t d) {
    return d == 64 || d == 128;
}

inline bool is_flash_fwd_supported(DType dt, int64_t d) {
    if (dt == DType::Float16 || dt == DType::BFloat16) {
        return is_flash_half_head_dim(d);
    }
    if (dt == DType::Float32) {
        return is_flash_fp32_head_dim(d);
    }
    return false;
}

// Sequence-major [B, H, T, D] layout represented as [B, T, H, D].transpose(1, 2)
// with strides (T * H * D, D, H * D, 1).  Inputs whose last dimension is not
// unit-strided are materialized to BHSD before the fused kernel runs.
inline bool is_seq_major_layout(const Tensor& t) {
    if (t.dim() != 4) return false;
    const int64_t H = t.size(1);
    const int64_t T = t.size(2);
    const int64_t D = t.size(3);
    if (t.stride(3) != 1) return false;
    return T > 1 && t.stride(1) == D && t.stride(2) >= H * D;
}

inline Tensor empty_meta_bshd_view(int64_t B, int64_t H, int64_t T, int64_t D,
                                   DType dtype, const Device& device) {
    return empty_meta_strided({B, H, T, D}, {T * H * D, D, H * D, 1},
                              dtype, device);
}

inline bool meta_fp32_tiled_sdp_allowed(const Context& ctx) {
    return ctx.userEnabledMemEfficientSDP() ||
           (ctx.userEnabledFlashSDP() && !ctx.userEnabledMathSDP());
}

// Whether the CUDA fused forward kernel allocates sequence-major (BSHD)
// output strides for this `scaled_dot_product_attention` invocation.
inline bool sdpa_uses_seq_major_out(const Tensor& query, const Tensor& key,
                                    const Tensor& value,
                                    const std::optional<Tensor>& attn_mask,
                                    double dropout_p,
                                    std::optional<double> scale,
                                    bool enable_gqa,
                                    std::optional<double> softcap) {
    if (!meta_flash_sm80_ready() || !is_seq_major_layout(query)) {
        return false;
    }
    if (attn_mask.has_value() || dropout_p != 0.0) {
        return false;
    }
    if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4) {
        return false;
    }
    const DType dt = query.dtype();
    if (key.dtype() != dt || value.dtype() != dt) {
        return false;
    }
    const int64_t B = query.size(0);
    const int64_t Hq = query.size(1);
    const int64_t Tq = query.size(2);
    const int64_t D = query.size(3);
    const int64_t Hkv = key.size(1);
    const int64_t Tkv = key.size(2);
    if (B <= 0 || Hq <= 0 || Hkv <= 0 || Tq <= 1 || Tkv <= 0 || D <= 0 ||
        D > kFusedMaxHeadDim) {
        return false;
    }
    if (key.size(0) != B || value.size(0) != B || value.size(1) != Hkv ||
        value.size(2) != Tkv || key.size(3) != D || value.size(3) != D) {
        return false;
    }
    const bool grouped = Hq != Hkv;
    if (enable_gqa ? (Hq % Hkv != 0) : grouped) {
        return false;
    }
    auto& ctx = globalContext();
    const bool has_softcap = softcap.has_value() && *softcap > 0.0;
    const bool fp32_tiled_ok = meta_fp32_tiled_sdp_allowed(ctx);
    for (SDPBackend backend : ctx.sdpPriorityOrder()) {
        if (backend == SDPBackend::flash_attention && ctx.userEnabledFlashSDP()) {
            if (dt == DType::Float32 && !fp32_tiled_ok) {
                continue;
            }
            if (has_softcap) {
                return is_flash_fwd_supported(dt, D);
            }
            const bool square = !grouped && Tq == Tkv;
            const bool reduced = dt == DType::Float16 || dt == DType::BFloat16;
            if (square && !scale.has_value()) {
                return is_flash_fwd_supported(dt, D);
            }
            if (reduced) {
                return true;
            }
            if (dt == DType::Float32 && D == 128 && Tq != Tkv &&
                !scale.has_value()) {
                return false;
            }
            if (dt == DType::Float32 && ctx.userEnabledMemEfficientSDP()) {
                continue;
            }
            return false;
        }
        if (backend == SDPBackend::efficient_attention &&
            ctx.userEnabledMemEfficientSDP()) {
            return is_flash_fwd_supported(dt, D);
        }
        if (backend == SDPBackend::math && ctx.userEnabledMathSDP()) {
            return false;
        }
    }
    return false;
}

// Whether `_scaled_dot_product_attention_with_lse` routes through the fused
// CUDA forward schedule and allocates sequence-major (BSHD) output strides.
inline bool sdpa_with_lse_uses_seq_major_out(const Tensor& query,
                                             const Tensor& key,
                                             const Tensor& value,
                                             int64_t impl) {
    if (!meta_flash_sm80_ready() || !is_seq_major_layout(query)) {
        return false;
    }
    if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4 ||
        query.numel() == 0 || key.numel() == 0) {
        return false;
    }
    const DType dt = query.dtype();
    if (key.dtype() != dt || value.dtype() != dt) {
        return false;
    }
    if (dt == DType::Float32 && impl == 0 &&
        !meta_fp32_tiled_sdp_allowed(globalContext())) {
        return false;
    }
    const bool is_reduced = dt == DType::Float16 || dt == DType::BFloat16;
    const bool heads_ok = is_reduced
                              ? (key.size(1) > 0 && query.size(1) % key.size(1) == 0 &&
                                 key.size(1) == value.size(1))
                              : (query.size(1) == key.size(1) &&
                                 key.size(1) == value.size(1));
    if (query.size(0) != key.size(0) || key.size(0) != value.size(0) ||
        !heads_ok ||
        key.size(2) != value.size(2) || query.size(3) != key.size(3) ||
        key.size(3) != value.size(3)) {
        return false;
    }
    const int64_t D = query.size(3);
    const bool same_len = query.size(2) == key.size(2);
    if (same_len) {
        return (impl == 0 || impl == 5 || impl == 6 || impl == 7) &&
               is_flash_fwd_supported(dt, D);
    }
    if (impl != 0) {
        return false;
    }
    if (dt == DType::Float16 || dt == DType::BFloat16) {
        return D > 0 && D <= kFusedMaxHeadDim;
    }
    return dt == DType::Float32 && (D == 64 || D == 128);
}

// Allocates meta backward gradient tensors matching the fused CUDA backward
// layout policy: fused [B, S, 3, H, D] slices when Q/K/V arrive from a packed
// QKV projection, sequence-major BSHD views when inputs are sequence-major,
// and contiguous BHSD otherwise.
inline std::tuple<Tensor, Tensor, Tensor> empty_meta_fused_sdpa_bwd(
    const Tensor& query, const Tensor& key, const Tensor& value) {
    const int64_t B = query.size(0);
    const int64_t H = query.size(1);
    const int64_t Hkv = key.size(1);
    const int64_t group = H / Hkv;
    const int64_t lq = query.size(2);
    const int64_t lk = key.size(2);
    const int64_t d = query.size(3);
    const bool q_fc = query.stride(3) == 1;
    const bool k_fc = key.stride(3) == 1;
    const bool v_fc = value.stride(3) == 1;
    const int64_t qkv_row_stride = 3 * H * d;
    const int64_t qkv_batch_stride = lq * qkv_row_stride;
    const bool fused_qkv_layout =
        group == 1 && lq == lk && lq > 1 && q_fc && k_fc && v_fc &&
        query.stride(1) == d && key.stride(1) == d && value.stride(1) == d &&
        query.stride(2) == qkv_row_stride && key.stride(2) == qkv_row_stride &&
        value.stride(2) == qkv_row_stride &&
        (B == 1 || (query.stride(0) == qkv_batch_stride &&
                    key.stride(0) == qkv_batch_stride &&
                    value.stride(0) == qkv_batch_stride));
    if (fused_qkv_layout) {
        const std::vector<int64_t> shape = {B, H, lq, d};
        const std::vector<int64_t> strides = {
            qkv_batch_stride, d, qkv_row_stride, 1};
        return {empty_meta_strided(shape, strides, query.dtype(), query.device()),
                empty_meta_strided(shape, strides, key.dtype(), key.device()),
                empty_meta_strided(shape, strides, value.dtype(), value.device())};
    }
    Tensor d_q = is_seq_major_layout(query)
                     ? empty_meta_bshd_view(B, H, lq, d, query.dtype(), query.device())
                     : empty_meta(shape_of(query), query.dtype(), query.device());
    Tensor d_k = (group == 1 && is_seq_major_layout(key))
                     ? empty_meta_bshd_view(B, Hkv, lk, d, key.dtype(), key.device())
                     : empty_meta(shape_of(key), key.dtype(), key.device());
    Tensor d_v = (group == 1 && is_seq_major_layout(value))
                     ? empty_meta_bshd_view(B, Hkv, lk, d, value.dtype(), value.device())
                     : empty_meta(shape_of(value), value.dtype(), value.device());
    return {std::move(d_q), std::move(d_k), std::move(d_v)};
}

// What the composed attention the call describes requires of its operands:
// one head dimension read from the query, a key and a value that describe
// the same weights, and head counts that differ only by whole groups when
// grouped attention is asked for.  `key_shape` and `value_shape` come back
// with the query's head count when the group expansion applies, because the
// composed form repeats the key/value heads before any product runs.
void check_attention_shapes(const Tensor& query, const Tensor& key,
                            const Tensor& value, bool enable_gqa,
                            std::vector<int64_t>& key_shape,
                            std::vector<int64_t>& value_shape) {
    key_shape = shape_of(key);
    value_shape = shape_of(value);
    if (enable_gqa) {
        if (query.dim() < 3 || key.dim() < 3) {
            TP_THROW(ValueError, "sdpa math: enable_gqa requires 4D inputs");
        }
        const int64_t hq = query.size(-3);
        const int64_t hk = key.size(-3);
        if (hq != hk) {
            if (hk == 0 || hq % hk != 0) {
                TP_THROW(ValueError,
                         "sdpa math: enable_gqa requires the query head count "
                         "to be divisible by the key/value head count");
            }
            key_shape[key_shape.size() - 3] = hq;
            value_shape[value_shape.size() - 3] = hq;
        }
    }
    if (key_shape != value_shape) {
        TP_THROW(ValueError, "sdpa math: key and value shapes must match");
    }
    if (key.size(-1) != query.size(-1)) {
        TP_THROW(ValueError, "sdpa math: query and key head dims must match");
    }
    if (query.dim() >= 3 && key.dim() == query.dim()) {
        std::vector<int64_t> q_lead = shape_of(query);
        q_lead.resize(q_lead.size() - 2);
        std::vector<int64_t> k_lead(key_shape.begin(), key_shape.end() - 2);
        if (q_lead != k_lead) {
            TP_THROW(ValueError,
                     "sdpa math: query and key/value leading dims must match");
        }
    }
}

// The composed attention is built from recordable primitives, so the checks
// the primitives would run are run here against real meta tensors: the
// transposed score product and the weighted value product both go through
// the meta matrix product (rank, inner extent, element type and batch
// broadcast contracts), and an additive mask is lifted to the accumulation
// type first and then goes through the meta add (broadcast contract).
std::tuple<Tensor, Tensor> sdpa_planes(const Tensor& query, Tensor key,
                                       Tensor value,
                                       const std::optional<Tensor>& attn_mask,
                                       DType working) {
    Tensor scores = ops::matmul(query, ops::transpose(key, -2, -1));
    if (attn_mask.has_value()) {
        scores = ops::add(scores, ops::to(*attn_mask, working));
    }
    Tensor out = ops::matmul(scores, value);
    std::vector<int64_t> lse = shape_of(scores);
    lse.pop_back();
    return {out, empty_meta(lse, DType::Float32, query.device())};
}

Tensor sdpa_kernel(const Tensor& query, const Tensor& key, const Tensor& value,
                   const std::optional<Tensor>& attn_mask, double dropout_p,
                   bool /*is_causal*/, std::optional<double> scale,
                   bool enable_gqa, std::optional<double> softcap) {
    if (softcap.has_value() && *softcap > 0.0 && dropout_p > 0.0) {
        TP_THROW(RuntimeError, "Softcapping does not support dropout for now");
    }
    const DType origin = query.dtype();
    if (origin != DType::Float32 && origin != DType::Float64 &&
        origin != DType::Float16 && origin != DType::BFloat16) {
        TP_THROW(NotImplementedError,
                 "sdpa math: expected float32/float64/float16/bfloat16");
    }
    if (query.size(-1) == 0) {
        TP_THROW(ValueError, "sdpa math: head dimension must be non-zero");
    }
    std::vector<int64_t> key_shape;
    std::vector<int64_t> value_shape;
    check_attention_shapes(query, key, value, enable_gqa, key_shape,
                           value_shape);
    // The group expansion repeats the key and value heads before the score
    // product runs; meta tensors carry no data, so empty planes stand in for
    // the expanded operands and every contract still runs on their shapes.
    const Tensor k = empty_meta(key_shape, key.dtype(), key.device());
    const Tensor v = empty_meta(value_shape, value.dtype(), value.device());
    // Reduced-width operands accumulate in single precision; every other
    // width computes in its own type.
    const DType working = (origin == DType::Float16 || origin == DType::BFloat16)
                              ? DType::Float32
                              : origin;
    Tensor out;
    Tensor lse;
    std::tie(out, lse) = sdpa_planes(query, k, v, attn_mask, working);
    (void)lse;
    // Preserve sequence-major output strides when the fused CUDA path runs.
    if (sdpa_uses_seq_major_out(query, key, value, attn_mask, dropout_p, scale,
                                enable_gqa, softcap)) {
        return empty_meta_bshd_view(out.size(0), out.size(1), out.size(2),
                                    out.size(3), origin, query.device());
    }
    // ... and come back to the width they arrived in.
    return empty_meta(shape_of(out), origin, query.device());
}

// The variant that also reports the softmax normalizing constant skips the
// key/value geometry checks the plain form makes: its score product runs on
// whatever it is handed, and a disagreement surfaces as the matrix product's
// own refusal.
std::tuple<Tensor, Tensor> sdpa_with_lse_kernel(const Tensor& query,
                                                const Tensor& key,
                                                const Tensor& value,
                                                bool /*is_causal*/,
                                                int64_t impl) {
    const DType origin = query.dtype();
    if (origin != DType::Float32 && origin != DType::Float64 &&
        origin != DType::Float16 && origin != DType::BFloat16) {
        TP_THROW(NotImplementedError,
                 "sdpa math: expected float32/float64/float16/bfloat16");
    }
    Tensor k = key;
    Tensor v = value;
    if (query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
        query.size(1) != key.size(1)) {
        std::vector<int64_t> key_shape;
        std::vector<int64_t> value_shape;
        check_attention_shapes(query, key, value, /*enable_gqa=*/true,
                               key_shape, value_shape);
        k = empty_meta(key_shape, key.dtype(), key.device());
        v = empty_meta(value_shape, value.dtype(), value.device());
    }
    Tensor out;
    Tensor lse;
    std::tie(out, lse) = sdpa_planes(query, k, v, std::nullopt, origin);
    if (sdpa_with_lse_uses_seq_major_out(query, key, value, impl)) {
        return {empty_meta_bshd_view(out.size(0), out.size(1), out.size(2),
                                     out.size(3), query.dtype(), query.device()),
                lse};
    }
    return {empty_meta(shape_of(out), query.dtype(), query.device()), lse};
}

std::tuple<Tensor, Tensor, Tensor> sdpa_backward_kernel(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, const std::optional<Tensor>& attn_mask,
    double dropout_p, bool /*is_causal*/, std::optional<double> /*scale*/,
    bool enable_gqa, std::optional<double> /*softcap*/) {
    std::vector<int64_t> key_shape;
    std::vector<int64_t> value_shape;
    check_attention_shapes(query, key, value, enable_gqa, key_shape, value_shape);
    const DType dt = query.dtype();
    const bool fused_bwd =
        meta_flash_sm80_ready() && !attn_mask.has_value() && dropout_p == 0.0 &&
        (dt == DType::Float16 || dt == DType::BFloat16) &&
        key.dtype() == dt && value.dtype() == dt && grad_output.dtype() == dt &&
        query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
        grad_output.dim() == 4 && query.numel() > 0 && key.numel() > 0 &&
        query.size(0) == key.size(0) && key.size(0) == value.size(0) &&
        key.size(1) == value.size(1) && key.size(2) == value.size(2) &&
        query.size(3) == key.size(3) && key.size(3) == value.size(3) &&
        shape_of(grad_output) == shape_of(query) &&
        (enable_gqa ? (query.size(1) % key.size(1) == 0)
                    : (query.size(1) == key.size(1))) &&
        meta_flash_bwd_schedule_serves(query.size(3));
    if (fused_bwd) {
        return empty_meta_fused_sdpa_bwd(query, key, value);
    }
    return {empty_meta(shape_of(query), query.dtype(), query.device()),
            empty_meta(shape_of(key), key.dtype(), key.device()),
            empty_meta(shape_of(value), value.dtype(), value.device())};
}

Tensor sdpa_mask_backward_kernel(
    const Tensor& /*grad_output*/, const Tensor& query, const Tensor& key,
    const Tensor& value, const std::optional<Tensor>& attn_mask,
    double /*dropout_p*/, bool /*is_causal*/, std::optional<double> /*scale*/,
    bool enable_gqa, std::optional<double> /*softcap*/) {
    if (!attn_mask.has_value() || !attn_mask->defined() ||
        !isFloatingType(attn_mask->dtype())) {
        return Tensor();
    }
    std::vector<int64_t> key_shape;
    std::vector<int64_t> value_shape;
    check_attention_shapes(query, key, value, enable_gqa, key_shape, value_shape);
    return empty_meta(shape_of(*attn_mask), attn_mask->dtype(),
                      attn_mask->device());
}

std::tuple<Tensor, Tensor, Tensor> sdpa_backward_with_lse_kernel(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, const Tensor& output, const Tensor& logsumexp,
    bool /*is_causal*/, int64_t impl) {
    const DType dt = query.dtype();
    const bool fused_bwd =
        meta_flash_sm80_ready() && impl == 0 &&
        (dt == DType::Float16 || dt == DType::BFloat16) &&
        key.dtype() == dt && value.dtype() == dt &&
        output.dtype() == dt && grad_output.dtype() == dt &&
        query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
        output.dim() == 4 && grad_output.dim() == 4 &&
        query.numel() > 0 && key.numel() > 0 &&
        query.size(0) == key.size(0) &&
        key.size(1) > 0 && query.size(1) % key.size(1) == 0 &&
        shape_of(key) == shape_of(value) &&
        shape_of(query) == shape_of(output) &&
        shape_of(query) == shape_of(grad_output) &&
        query.size(3) == key.size(3) &&
        logsumexp.dtype() == DType::Float32 && logsumexp.is_contiguous() &&
        logsumexp.numel() == query.size(0) * query.size(1) * query.size(2) &&
        meta_flash_bwd_schedule_serves(query.size(3));
    if (fused_bwd) {
        return empty_meta_fused_sdpa_bwd(query, key, value);
    }
    return {empty_meta(shape_of(query), query.dtype(), query.device()),
            empty_meta(shape_of(key), key.dtype(), key.device()),
            empty_meta(shape_of(value), value.dtype(), value.device())};
}

std::tuple<Tensor, Tensor> sdpa_math_kernel(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
    const std::optional<Tensor>& /*dropout_mask*/, std::optional<double> scale,
    bool enable_gqa, std::optional<double> softcap) {
    Tensor out = sdpa_kernel(query, key, value, attn_mask, dropout_p, is_causal,
                             scale, enable_gqa, softcap);
    std::vector<int64_t> attn_shape = shape_of(query);
    attn_shape.back() = key.size(-2);
    // The composed math kernel always produces contiguous BHSD outputs.
    return {empty_meta(shape_of(out), out.dtype(), out.device()),
            empty_meta(attn_shape, query.dtype(), query.device())};
}

Tensor rotary_embedding_meta(const Tensor& input, const Tensor& /*cos*/,
                             const Tensor& /*sin*/, int64_t /*position_offset*/) {
    return empty_meta_like_layout(input, input.dtype());
}

Tensor rotary_embedding_backward_meta(const Tensor& grad_out,
                                      const Tensor& /*cos*/,
                                      const Tensor& /*sin*/,
                                      int64_t /*position_offset*/) {
    return empty_meta_like_layout(grad_out, grad_out.dtype());
}

std::tuple<Tensor, Tensor> fused_rope_meta(const Tensor& query,
                                           const Tensor& key,
                                           const Tensor& cos,
                                           const Tensor& sin,
                                           int64_t /*position_offset*/) {
    check_all_meta(query, key);
    check_all_meta(query, cos);
    check_all_meta(query, sin);
    if (query.dtype() != key.dtype()) {
        TP_THROW(RuntimeError,
                 "fused_rope: query and key must have the same dtype");
    }
    if (query.dim() != key.dim() || query.size(-1) != key.size(-1)) {
        TP_THROW(RuntimeError,
                 "fused_rope: query and key must have matching rank and head dimension");
    }
    return {empty_meta_like_layout(query, query.dtype()),
            empty_meta_like_layout(key, key.dtype())};
}

Tensor fused_rope_neox_meta(const Tensor& input, const Tensor& cos,
                            const Tensor& sin) {
    check_all_meta(input, cos);
    check_all_meta(input, sin);
    if (input.dim() != 4) {
        TP_THROW(RuntimeError,
                 "fused_rope_neox: input must be 4D [batch, heads, tokens, width]");
    }
    if ((input.size(3) & 1) != 0) {
        TP_THROW(RuntimeError, "fused_rope_neox: the head width must be even");
    }
    return empty_meta(shape_of(input), input.dtype(), input.device());
}

Tensor fused_rope_neox_backward_meta(const Tensor& grad_out,
                                     const Tensor& /*input*/,
                                     const Tensor& cos, const Tensor& sin) {
    return fused_rope_neox_meta(grad_out, cos, sin);
}

Tensor gdn_chunk_decay_meta(const Tensor& g) {
    TP_CHECK(g.dim() >= 1, "_gdn_chunk_decay: expected tensor with dim >= 1");
    auto out_shape = shape_of(g);
    out_shape.push_back(g.size(-1));
    return empty_meta(out_shape, g.dtype(), g.device());
}

Tensor gdn_chunk_decay_backward_meta(const Tensor& /*grad_decay*/,
                                     const Tensor& /*decay*/,
                                     const Tensor& g) {
    TP_CHECK(g.dim() >= 1,
             "_gdn_chunk_decay_backward: expected tensor with dim >= 1");
    return empty_meta(shape_of(g), g.dtype(), g.device());
}

Tensor gdn_unit_lower_tri_inv_meta(const Tensor& strict_lower) {
    TP_CHECK(strict_lower.dim() >= 2 &&
                 strict_lower.size(-1) == strict_lower.size(-2),
             "_gdn_unit_lower_tri_inv: expected square matrix in last two dims");
    return empty_meta(shape_of(strict_lower), strict_lower.dtype(),
                      strict_lower.device());
}

Tensor gdn_unit_lower_tri_inv_backward_meta(const Tensor& /*grad_inv*/,
                                            const Tensor& inv) {
    TP_CHECK(inv.dim() >= 2 && inv.size(-1) == inv.size(-2),
             "_gdn_unit_lower_tri_inv_backward: expected square matrix in last two dims");
    return empty_meta(shape_of(inv), inv.dtype(), inv.device());
}

std::tuple<Tensor, Tensor, Tensor, Tensor> gdn_chunk_scan_meta(
    const Tensor& value,
    const Tensor& k_cumdecay,
    const Tensor& q_scaled,
    const Tensor& attn_all,
    const Tensor& last_exp,
    const Tensor& k_decay_t,
    const Tensor& initial_state) {
    check_all_meta(value, k_cumdecay);
    check_all_meta(value, q_scaled);
    check_all_meta(value, attn_all);
    check_all_meta(value, last_exp);
    check_all_meta(value, k_decay_t);
    check_all_meta(value, initial_state);
    TP_CHECK(value.dim() == 4 && k_cumdecay.dim() == 4,
             "_gdn_chunk_scan: expected 4D value and k_cumdecay tensors");
    const int64_t bh = value.size(0);
    const int64_t nc = value.size(1);
    const int64_t c = value.size(2);
    const int64_t dv = value.size(3);
    const int64_t dk = k_cumdecay.size(3);
    const DType mat_dtype = value.dtype();
    const Device dev = value.device();
    return {
        empty_meta({bh, nc, c, dv}, mat_dtype, dev),
        empty_meta({bh, dk, dv}, DType::Float32, dev),
        empty_meta({nc + 1, bh, dk, dv}, DType::Float32, dev),
        empty_meta({bh, nc, c, dv}, mat_dtype, dev),
    };
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor>
gdn_chunk_scan_backward_meta(
    const Tensor& grad_out,
    const std::optional<Tensor>& grad_final_state,
    const Tensor& k_cumdecay,
    const Tensor& q_scaled,
    const Tensor& attn_all,
    const Tensor& last_exp,
    const Tensor& k_decay_t,
    const Tensor& states_hist,
    const Tensor& v_new_all) {
    check_all_meta(grad_out, k_cumdecay);
    check_all_meta(grad_out, q_scaled);
    check_all_meta(grad_out, attn_all);
    check_all_meta(grad_out, last_exp);
    check_all_meta(grad_out, k_decay_t);
    check_all_meta(grad_out, states_hist);
    check_all_meta(grad_out, v_new_all);
    if (grad_final_state.has_value() && grad_final_state->defined()) {
        check_all_meta(grad_out, *grad_final_state);
    }
    TP_CHECK(grad_out.dim() == 4 && k_cumdecay.dim() == 4,
             "_gdn_chunk_scan_backward: expected 4D grad_out and k_cumdecay tensors");
    const int64_t bh = grad_out.size(0);
    const int64_t dv = grad_out.size(3);
    const int64_t dk = k_cumdecay.size(3);
    const Device dev = grad_out.device();
    return {
        empty_meta(shape_of(grad_out), grad_out.dtype(), dev),
        empty_meta(shape_of(k_cumdecay), k_cumdecay.dtype(), dev),
        empty_meta(shape_of(q_scaled), q_scaled.dtype(), dev),
        empty_meta(shape_of(attn_all), attn_all.dtype(), dev),
        empty_meta(shape_of(last_exp), last_exp.dtype(), dev),
        empty_meta(shape_of(k_decay_t), k_decay_t.dtype(), dev),
        empty_meta({bh, dk, dv}, DType::Float32, dev),
    };
}
} // anonymous namespace
TENSORPLAY_LIBRARY_IMPL(Meta, MetaAttention) {
    m.impl("scaled_dot_product_attention", sdpa_kernel);
    m.impl("_scaled_dot_product_attention_with_lse", sdpa_with_lse_kernel);
    m.impl("scaled_dot_product_attention_backward", sdpa_backward_kernel);
    m.impl("_scaled_dot_product_attention_mask_backward",
           sdpa_mask_backward_kernel);
    m.impl("_scaled_dot_product_attention_backward_with_lse",
           sdpa_backward_with_lse_kernel);
    m.impl("_scaled_dot_product_attention_math", sdpa_math_kernel);
    m.impl("rotary_embedding", rotary_embedding_meta);
    m.impl("rotary_embedding_backward", rotary_embedding_backward_meta);
    m.impl("fused_rope", fused_rope_meta);
    m.impl("_fused_rope_neox", fused_rope_neox_meta);
    m.impl("_fused_rope_neox_backward", fused_rope_neox_backward_meta);
    m.impl("_gdn_chunk_decay", gdn_chunk_decay_meta);
    m.impl("_gdn_chunk_decay_backward", gdn_chunk_decay_backward_meta);
    m.impl("_gdn_unit_lower_tri_inv", gdn_unit_lower_tri_inv_meta);
    m.impl("_gdn_unit_lower_tri_inv_backward",
           gdn_unit_lower_tri_inv_backward_meta);
    m.impl("_gdn_chunk_scan", gdn_chunk_scan_meta);
    m.impl("_gdn_chunk_scan_backward", gdn_chunk_scan_backward_meta);
}

} // namespace meta
} // namespace tensorplay
