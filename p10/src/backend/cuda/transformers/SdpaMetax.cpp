// Scaled dot-product attention backed by the MetaX / HPCC FlashAttention v2
// library (libhcFlashAttn.so / libmcFlashAttn.so).
//
// Supports forward and backward passes for FP16 and BF16 tensors with causal
// masking, grouped-query / multi-query attention, custom softmax scale,
// logit softcapping, sliding windows, ALiBi slopes, packed varlen sequences,
// and zero-copy BHSD / BSHD strided layouts.  Calls outside the library's
// envelope or when flash attention is disabled fall back cleanly to the
// composed math schedule.

#include "Tensor.h"
#include "Dispatcher.h"
#include "Context.h"
#include "Exception.h"
#include "CUDARuntime.h"
#include "../composite/AttentionComposite.h"
#include "../composite/AttentionPrivate.h"

#include <flash_attn.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <tuple>
#include <vector>

namespace tensorplay {
namespace cuda {

namespace {

// Bridge HPCC (hc*) and MACA (mc*) FlashAttention C API spellings.
#if defined(TP_METAX_IS_HPCC)
using FaExtendParam_t = hcflashattnExtendParameter_t;
using FaDataType_t = hcflashattnDataType_t;
using FaStatus_t = hcflashattnStatus_t;
using FaStream_t = hcStream_t;
constexpr FaDataType_t kFaDTypeFp16 = HCFLASHATTN_DATATYPE_FP16;
constexpr FaDataType_t kFaDTypeBf16 = HCFLASHATTN_DATATYPE_BF16;
constexpr FaDataType_t kFaDTypeFp32 = HCFLASHATTN_DATATYPE_FP32;
constexpr FaDataType_t kFaDTypeInt32 = HCFLASHATTN_DATATYPE_INT32;
constexpr FaDataType_t kFaDTypeInt64 = HCFLASHATTN_DATATYPE_INT64;
constexpr FaStatus_t kFaStatusSuccess = HCFLASHATTN_STATUS_SUCCESS;
#else
using FaExtendParam_t = mcflashattnExtendParameter_t;
using FaDataType_t = mcflashattnDataType_t;
using FaStatus_t = mcflashattnStatus_t;
using FaStream_t = mcStream_t;
constexpr FaDataType_t kFaDTypeFp16 = MCFLASHATTN_DATATYPE_FP16;
constexpr FaDataType_t kFaDTypeBf16 = MCFLASHATTN_DATATYPE_BF16;
constexpr FaDataType_t kFaDTypeFp32 = MCFLASHATTN_DATATYPE_FP32;
constexpr FaDataType_t kFaDTypeInt32 = MCFLASHATTN_DATATYPE_INT32;
constexpr FaDataType_t kFaDTypeInt64 = MCFLASHATTN_DATATYPE_INT64;
constexpr FaStatus_t kFaStatusSuccess = MCFLASHATTN_STATUS_SUCCESS;
#endif

// RAII wrappers for FlashAttention C descriptors.
struct FaTensorGuard {
  ::Tensor_t ptr = nullptr;
  explicit FaTensorGuard(::Tensor_t p = nullptr) : ptr(p) {}
  ~FaTensorGuard() {
    if (ptr != nullptr) release_tensor(ptr);
  }
  FaTensorGuard(const FaTensorGuard&) = delete;
  FaTensorGuard& operator=(const FaTensorGuard&) = delete;
  FaTensorGuard(FaTensorGuard&& o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
  FaTensorGuard& operator=(FaTensorGuard&& o) noexcept {
    if (this != &o) {
      if (ptr != nullptr) release_tensor(ptr);
      ptr = o.ptr;
      o.ptr = nullptr;
    }
    return *this;
  }
  ::Tensor_t get() const { return ptr; }
};

struct FaExtendGuard {
  FaExtendParam_t ptr = nullptr;
  explicit FaExtendGuard(FaExtendParam_t p = nullptr) : ptr(p) {}
  ~FaExtendGuard() {
    if (ptr != nullptr) release_extend_param(ptr);
  }
  FaExtendGuard(const FaExtendGuard&) = delete;
  FaExtendGuard& operator=(const FaExtendGuard&) = delete;
  FaExtendGuard(FaExtendGuard&& o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
  FaExtendGuard& operator=(FaExtendGuard&& o) noexcept {
    if (this != &o) {
      if (ptr != nullptr) release_extend_param(ptr);
      ptr = o.ptr;
      o.ptr = nullptr;
    }
    return *this;
  }
  FaExtendParam_t get() const { return ptr; }
};

inline bool to_fa_dtype(DType dt, FaDataType_t* out) {
  switch (dt) {
    case DType::Float16:
      *out = kFaDTypeFp16;
      return true;
    case DType::BFloat16:
      *out = kFaDTypeBf16;
      return true;
    default:
      return false;
  }
}

inline Tensor ensure_last_dim_contiguous(const Tensor& t) {
  if (t.dim() <= 0) return t;
  return (t.stride(t.dim() - 1) == 1) ? t : t.contiguous();
}

// Wrap a 4D tensor into libhcFlashAttn's [B, S, H, D] logical order.
// When bhsd=true, input has shape [B, H, S, D] and H/S axes are mapped via
// strides with zero copy.
inline FaTensorGuard wrap_4d(const Tensor& t, bool bhsd,
                             FaDataType_t dt) {
  if (bhsd) {
    return FaTensorGuard(make_tensor4d(
        const_cast<void*>(t.data_ptr()), dt,
        static_cast<int>(t.size(0)), static_cast<int>(t.size(2)),
        static_cast<int>(t.size(1)), static_cast<int>(t.size(3)),
        static_cast<int>(t.stride(0)), static_cast<int>(t.stride(2)),
        static_cast<int>(t.stride(1)), static_cast<int>(t.stride(3))));
  }
  return FaTensorGuard(make_tensor4d(
      const_cast<void*>(t.data_ptr()), dt,
      static_cast<int>(t.size(0)), static_cast<int>(t.size(1)),
      static_cast<int>(t.size(2)), static_cast<int>(t.size(3)),
      static_cast<int>(t.stride(0)), static_cast<int>(t.stride(1)),
      static_cast<int>(t.stride(2)), static_cast<int>(t.stride(3))));
}

inline FaTensorGuard wrap_3d(const Tensor& t, FaDataType_t dt) {
  return FaTensorGuard(make_tensor3d(
      const_cast<void*>(t.data_ptr()), dt,
      static_cast<int>(t.size(0)), static_cast<int>(t.size(1)),
      static_cast<int>(t.size(2)),
      static_cast<int>(t.stride(0)), static_cast<int>(t.stride(1)),
      static_cast<int>(t.stride(2))));
}

inline FaTensorGuard wrap_alibi(const std::optional<Tensor>& alibi_opt,
                                Tensor* storage_keep) {
  if (!alibi_opt.has_value() || !alibi_opt->defined()) return FaTensorGuard();
  Tensor a = (alibi_opt->dtype() == DType::Float32 ? *alibi_opt
                                                   : alibi_opt->to(DType::Float32))
                 .contiguous();
  *storage_keep = a;
  if (a.dim() == 1) {
    return FaTensorGuard(make_contiguous_tensor1d(
        a.data_ptr(), kFaDTypeFp32, static_cast<int>(a.size(0))));
  }
  if (a.dim() == 2) {
    return FaTensorGuard(make_contiguous_tensor2d(
        a.data_ptr(), kFaDTypeFp32, static_cast<int>(a.size(0)),
        static_cast<int>(a.size(1))));
  }
  return FaTensorGuard();
}

inline bool flash_attention_allowed_by_context() {
  return globalContext().userEnabledFlashSDP() ||
         globalContext().userEnabledMemEfficientSDP();
}

inline int64_t round_up(int64_t x, int64_t m) {
  return ((x + m - 1) / m) * m;
}

bool fa_sdpa_eligible(const Tensor& query, const Tensor& key,
                      const Tensor& value,
                      const std::optional<Tensor>& attn_mask,
                      double dropout_p, bool enable_gqa) {
  if (!flash_attention_allowed_by_context()) return false;
  if (attn_mask.has_value()) return false;
  if (dropout_p < 0.0 || dropout_p >= 1.0) return false;
  if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4) return false;

  FaDataType_t dt;
  if (!to_fa_dtype(query.dtype(), &dt)) return false;
  if (key.dtype() != query.dtype() || value.dtype() != query.dtype()) {
    return false;
  }

  const int64_t B = query.size(0);
  const int64_t Hq = query.size(1);
  const int64_t Sq = query.size(2);
  const int64_t D = query.size(3);
  const int64_t Hkv = key.size(1);
  const int64_t Sk = key.size(2);

  if (B <= 0 || Hq <= 0 || Hkv <= 0 || Sq <= 0 || Sk <= 0 || D <= 0) {
    return false;
  }
  if (D > 256 || (D % 8) != 0) return false;
  if (key.size(0) != B || value.size(0) != B) return false;
  if (value.size(1) != Hkv || value.size(2) != Sk) return false;
  if (key.size(3) != D || value.size(3) != D) return false;
  if (enable_gqa ? (Hq % Hkv != 0) : (Hq != Hkv)) return false;
  return true;
}

bool run_fa_forward_4d(const Tensor& query_in, const Tensor& key_in,
                       const Tensor& value_in, bool bhsd, bool is_causal,
                       double dropout_p, std::optional<double> scale,
                       int window_left, int window_right,
                       const std::optional<Tensor>& alibi_slopes,
                       std::optional<double> softcap, bool need_lse,
                       Tensor* out_tensor, Tensor* lse_tensor,
                       Tensor* rng_state_out = nullptr) {
  FaDataType_t dt;
  if (!to_fa_dtype(query_in.dtype(), &dt)) return false;

  Tensor q = ensure_last_dim_contiguous(query_in);
  Tensor k = ensure_last_dim_contiguous(key_in);
  Tensor v = ensure_last_dim_contiguous(value_in);

  const int64_t B = q.size(0);
  const int64_t Hq = bhsd ? q.size(1) : q.size(2);
  const int64_t Sq = bhsd ? q.size(2) : q.size(1);
  const int64_t D = q.size(3);
  const int64_t Hkv = bhsd ? k.size(1) : k.size(2);
  const int64_t Sk = bhsd ? k.size(2) : k.size(1);

  std::vector<int64_t> out_shape =
      bhsd ? std::vector<int64_t>{B, Hq, Sq, D}
           : std::vector<int64_t>{B, Sq, Hq, D};
  Tensor out = Tensor::empty(out_shape, q.dtype(), q.device());
  Tensor lse = Tensor::empty({B, Hq, Sq}, DType::Float32, q.device());
  Tensor rng = dropout_p == 0.0
                   ? Tensor::empty({2}, DType::Int64, q.device())
                   : Tensor::zeros({2}, DType::Int64, q.device());

  FaTensorGuard q_g = wrap_4d(q, bhsd, dt);
  FaTensorGuard k_g = wrap_4d(k, bhsd, dt);
  FaTensorGuard v_g = wrap_4d(v, bhsd, dt);
  FaTensorGuard o_g = wrap_4d(out, bhsd, dt);
  FaTensorGuard lse_g(make_contiguous_tensor3d(
      lse.data_ptr(), kFaDTypeFp32,
      static_cast<int>(B), static_cast<int>(Hq), static_cast<int>(Sq)));
  FaTensorGuard rng_g(make_contiguous_tensor1d(
      rng.data_ptr(), kFaDTypeInt64, 2));

  Tensor alibi_keep;
  FaTensorGuard alibi_g = wrap_alibi(alibi_slopes, &alibi_keep);

  FaExtendGuard ext_g;
  if (composite::softcap_active(softcap)) {
    ext_g = FaExtendGuard(make_extend_param());
    set_extend_parameter_softcap(ext_g.get(), static_cast<float>(*softcap));
  }

  const float sm_scale = static_cast<float>(
      scale.has_value() ? *scale : (1.0 / std::sqrt(static_cast<double>(D))));
  const int w_right = is_causal ? 0 : window_right;
  FaStream_t stream =
      reinterpret_cast<FaStream_t>(getCurrentCUDAStream().stream());

  const FaStatus_t st = mha_fwd(
      B, Sq, Hq, Sk, Hkv, D,
      q_g.get(), k_g.get(), v_g.get(), o_g.get(),
      alibi_g.get(), /*attn_mask=*/nullptr, lse_g.get(),
      /*p=*/nullptr, rng_g.get(),
      static_cast<float>(dropout_p), sm_scale, is_causal,
      window_left, w_right, stream, ext_g.get());
  if (st != kFaStatusSuccess) {
    return false;
  }

  *out_tensor = std::move(out);
  if (need_lse && lse_tensor != nullptr) {
    *lse_tensor = std::move(lse);
  }
  if (rng_state_out != nullptr) {
    *rng_state_out = std::move(rng);
  }
  return true;
}

bool run_fa_backward_4d(const Tensor& grad_out_in, const Tensor& query_in,
                        const Tensor& key_in, const Tensor& value_in,
                        const Tensor& out_in, const Tensor& lse_in, bool bhsd,
                        bool is_causal, double dropout_p,
                        std::optional<double> scale, int window_left,
                        int window_right,
                        const std::optional<Tensor>& alibi_slopes,
                        std::optional<double> softcap,
                        const Tensor* rng_state_in,
                        Tensor* dq_out, Tensor* dk_out, Tensor* dv_out) {
  FaDataType_t dt;
  if (!to_fa_dtype(query_in.dtype(), &dt)) return false;

  Tensor go = ensure_last_dim_contiguous(grad_out_in);
  Tensor q = ensure_last_dim_contiguous(query_in);
  Tensor k = ensure_last_dim_contiguous(key_in);
  Tensor v = ensure_last_dim_contiguous(value_in);
  Tensor o = ensure_last_dim_contiguous(out_in);
  Tensor lse = lse_in.is_contiguous() ? lse_in : lse_in.contiguous();

  const int64_t B = q.size(0);
  const int64_t Hq = bhsd ? q.size(1) : q.size(2);
  const int64_t Sq = bhsd ? q.size(2) : q.size(1);
  const int64_t D = q.size(3);
  const int64_t Hkv = bhsd ? k.size(1) : k.size(2);
  const int64_t Sk = bhsd ? k.size(2) : k.size(1);

  if (lse.dtype() != DType::Float32 || lse.numel() != B * Hq * Sq) {
    return false;
  }

  const bool is_gqa = (Hq != Hkv);
  std::vector<int64_t> q_shape =
      bhsd ? std::vector<int64_t>{B, Hq, Sq, D}
           : std::vector<int64_t>{B, Sq, Hq, D};
  // Per flash_attn.h, mha_bwd writes expanded dk/dv with Hq heads for GQA/MQA,
  // and the caller sums across each head group down to Hkv.
  std::vector<int64_t> kv_expanded_shape =
      bhsd ? std::vector<int64_t>{B, Hq, Sk, D}
           : std::vector<int64_t>{B, Sk, Hq, D};

  Tensor dq = Tensor::empty(q_shape, q.dtype(), q.device());
  Tensor dk_exp = Tensor::empty(kv_expanded_shape, k.dtype(), k.device());
  Tensor dv_exp = Tensor::empty(kv_expanded_shape, v.dtype(), v.device());

  const int64_t sq_rounded = round_up(Sq, 128);
  const int64_t d_rounded = head_size_pad(static_cast<int>(D));
  Tensor softmax_d =
      Tensor::empty({B, Hq, sq_rounded}, DType::Float32, q.device());
  Tensor dq_accum = Tensor::zeros(
      {B, sq_rounded, Hq, d_rounded}, DType::Float32, q.device());

  Tensor rng;
  if (rng_state_in != nullptr && rng_state_in->defined() &&
      rng_state_in->numel() >= 2) {
    rng = (rng_state_in->device().type() == DeviceType::CUDA
               ? *rng_state_in
               : rng_state_in->to(q.device()))
              .to(DType::Int64)
              .contiguous();
  } else {
    rng = Tensor::zeros({2}, DType::Int64, q.device());
  }

  FaTensorGuard go_g = wrap_4d(go, bhsd, dt);
  FaTensorGuard q_g = wrap_4d(q, bhsd, dt);
  FaTensorGuard k_g = wrap_4d(k, bhsd, dt);
  FaTensorGuard v_g = wrap_4d(v, bhsd, dt);
  FaTensorGuard o_g = wrap_4d(o, bhsd, dt);
  FaTensorGuard dq_g = wrap_4d(dq, bhsd, dt);
  FaTensorGuard dk_g = wrap_4d(dk_exp, bhsd, dt);
  FaTensorGuard dv_g = wrap_4d(dv_exp, bhsd, dt);
  FaTensorGuard sd_g(make_contiguous_tensor3d(
      softmax_d.data_ptr(), kFaDTypeFp32,
      static_cast<int>(B), static_cast<int>(Hq), static_cast<int>(sq_rounded)));
  FaTensorGuard lse_g(make_contiguous_tensor3d(
      lse.data_ptr(), kFaDTypeFp32,
      static_cast<int>(B), static_cast<int>(Hq), static_cast<int>(Sq)));
  FaTensorGuard dq_acc_g(make_contiguous_tensor4d(
      dq_accum.data_ptr(), kFaDTypeFp32,
      static_cast<int>(B), static_cast<int>(sq_rounded),
      static_cast<int>(Hq), static_cast<int>(d_rounded)));
  FaTensorGuard rng_g(make_contiguous_tensor1d(
      rng.data_ptr(), kFaDTypeInt64, 2));

  Tensor alibi_keep;
  FaTensorGuard alibi_g = wrap_alibi(alibi_slopes, &alibi_keep);

  FaExtendGuard ext_g;
  if (composite::softcap_active(softcap)) {
    ext_g = FaExtendGuard(make_extend_param());
    set_extend_parameter_softcap(ext_g.get(), static_cast<float>(*softcap));
  }

  const float sm_scale = static_cast<float>(
      scale.has_value() ? *scale : (1.0 / std::sqrt(static_cast<double>(D))));
  const int w_right = is_causal ? 0 : window_right;
  FaStream_t stream =
      reinterpret_cast<FaStream_t>(getCurrentCUDAStream().stream());

  const FaStatus_t st = mha_bwd(
      B, Sq, Hq, Sk, Hkv, D,
      go_g.get(), q_g.get(), k_g.get(), v_g.get(), o_g.get(),
      sd_g.get(), lse_g.get(),
      dq_g.get(), dk_g.get(), dv_g.get(), dq_acc_g.get(),
      alibi_g.get(), /*attn_mask=*/nullptr, rng_g.get(),
      static_cast<float>(dropout_p), sm_scale, is_causal,
      window_left, w_right, /*deterministic=*/false, stream, ext_g.get());
  if (st != kFaStatusSuccess) {
    return false;
  }

  if (is_gqa) {
    const int64_t group = Hq / Hkv;
    if (bhsd) {
      *dk_out = dk_exp.view({B, Hkv, group, Sk, D}).sum({2}, false, k.dtype());
      *dv_out = dv_exp.view({B, Hkv, group, Sk, D}).sum({2}, false, v.dtype());
    } else {
      *dk_out = dk_exp.view({B, Sk, Hkv, group, D}).sum({3}, false, k.dtype());
      *dv_out = dv_exp.view({B, Sk, Hkv, group, D}).sum({3}, false, v.dtype());
    }
  } else {
    *dk_out = std::move(dk_exp);
    *dv_out = std::move(dv_exp);
  }
  *dq_out = std::move(dq);
  return true;
}

Tensor sdpa_metax(const Tensor& query, const Tensor& key, const Tensor& value,
                  const std::optional<Tensor>& attn_mask, double dropout_p,
                  bool is_causal, std::optional<double> scale,
                  bool enable_gqa, std::optional<double> softcap) {
  composite::check_softcap_dropout(softcap, dropout_p);
  if (fa_sdpa_eligible(query, key, value, attn_mask, dropout_p, enable_gqa)) {
    Tensor out;
    if (run_fa_forward_4d(query, key, value, /*bhsd=*/true, is_causal,
                          dropout_p, scale, /*window_left=*/-1,
                          /*window_right=*/-1, std::nullopt, softcap,
                          /*need_lse=*/false, &out, nullptr)) {
      return out;
    }
  }
  return std::get<0>(composite::sdpa_math_composite(
      query, key, value, attn_mask, dropout_p, is_causal, std::nullopt, scale,
      enable_gqa, softcap));
}

std::tuple<Tensor, Tensor> sdpa_metax_with_lse(
    const Tensor& query, const Tensor& key, const Tensor& value, bool is_causal,
    int64_t impl) {
  const bool enable_gqa =
      query.dim() == 4 && key.dim() == 4 && query.size(1) != key.size(1);
  if (impl == 0 &&
      fa_sdpa_eligible(query, key, value, std::nullopt, 0.0, enable_gqa)) {
    Tensor out, lse;
    if (run_fa_forward_4d(query, key, value, /*bhsd=*/true, is_causal, 0.0,
                          std::nullopt, -1, -1, std::nullopt, std::nullopt,
                          /*need_lse=*/true, &out, &lse)) {
      return {std::move(out), std::move(lse)};
    }
  }
  return composite::sdpa_math_composite_with_lse(
      query, key, value, std::nullopt, 0.0, is_causal, std::nullopt,
      std::nullopt, enable_gqa);
}

std::tuple<Tensor, Tensor, Tensor> sdpa_metax_backward(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, const std::optional<Tensor>& attn_mask,
    double dropout_p, bool is_causal, std::optional<double> scale,
    bool enable_gqa, std::optional<double> softcap) {
  composite::check_softcap_dropout(softcap, dropout_p);
  if (dropout_p == 0.0 && grad_output.defined() &&
      grad_output.dtype() == query.dtype() &&
      fa_sdpa_eligible(query, key, value, attn_mask, 0.0, enable_gqa)) {
    Tensor out, lse, rng, dq, dk, dv;
    if (run_fa_forward_4d(query, key, value, /*bhsd=*/true, is_causal, 0.0,
                          scale, -1, -1, std::nullopt, softcap,
                          /*need_lse=*/true, &out, &lse, &rng) &&
        run_fa_backward_4d(grad_output, query, key, value, out, lse,
                           /*bhsd=*/true, is_causal, 0.0, scale, -1, -1,
                           std::nullopt, softcap, &rng, &dq, &dk, &dv)) {
      return {std::move(dq), std::move(dk), std::move(dv)};
    }
  }
  return composite::sdpa_math_backward_composite(
      grad_output, query, key, value, attn_mask, dropout_p, is_causal, scale,
      enable_gqa, softcap);
}

std::tuple<Tensor, Tensor, Tensor> sdpa_metax_backward_with_lse(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, const Tensor& output, const Tensor& logsumexp,
    bool is_causal, int64_t impl) {
  const bool enable_gqa =
      query.dim() == 4 && key.dim() == 4 && query.size(1) != key.size(1);
  if (impl == 0 && grad_output.defined() && output.defined() &&
      logsumexp.defined() && grad_output.dtype() == query.dtype() &&
      output.dtype() == query.dtype() &&
      fa_sdpa_eligible(query, key, value, std::nullopt, 0.0, enable_gqa)) {
    Tensor dq, dk, dv;
    if (run_fa_backward_4d(grad_output, query, key, value, output, logsumexp,
                           /*bhsd=*/true, is_causal, 0.0, std::nullopt, -1, -1,
                           std::nullopt, std::nullopt, nullptr, &dq, &dk,
                           &dv)) {
      return {std::move(dq), std::move(dk), std::move(dv)};
    }
  }
  return composite::sdpa_math_backward_composite(
      grad_output, query, key, value, std::nullopt, 0.0, is_causal,
      std::nullopt, enable_gqa);
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> flash_attention_forward_metax(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& cum_seq_q,
    const std::optional<Tensor>& cum_seq_k, int64_t max_q, int64_t max_k,
    double dropout_p, bool is_causal, bool return_debug_mask,
    std::optional<double> scale, std::optional<int64_t> window_size_left,
    std::optional<int64_t> window_size_right,
    const std::optional<Tensor>& seqused_k,
    const std::optional<Tensor>& alibi_slopes,
    const std::optional<Tensor>& block_table,
    std::optional<int64_t> num_splits,
    std::optional<double> softcap) {
  composite::check_softcap_dropout(softcap, dropout_p);
  const int w_left = static_cast<int>(window_size_left.value_or(-1));
  const int w_right = is_causal ? 0 : static_cast<int>(window_size_right.value_or(-1));
  const bool packed = cum_seq_q.has_value() && cum_seq_k.has_value();

  FaDataType_t dt;
  if (!return_debug_mask && to_fa_dtype(query.dtype(), &dt) &&
      key.dtype() == query.dtype() && value.dtype() == query.dtype() &&
      dropout_p >= 0.0 && dropout_p < 1.0) {
    // 1. Padded 4D [B, S, H, D] path (no block_table / seqused_k).
    if (!packed && !cum_seq_q.has_value() && !cum_seq_k.has_value() &&
        !seqused_k.has_value() && !block_table.has_value() &&
        query.dim() == 4 && key.dim() == 4 && value.dim() == 4) {
      const int64_t B = query.size(0);
      const int64_t Sq = query.size(1);
      const int64_t Hq = query.size(2);
      const int64_t D = query.size(3);
      const int64_t Sk = key.size(1);
      const int64_t Hkv = key.size(2);
      if (B > 0 && Sq > 0 && Sk > 0 && Hq > 0 && Hkv > 0 && D > 0 &&
          D <= 256 && (D % 8) == 0 && (Hq % Hkv) == 0 && key.size(0) == B &&
          value.size(0) == B && value.size(1) == Sk && value.size(2) == Hkv &&
          key.size(3) == D && value.size(3) == D) {
        Tensor out, lse, rng;
        if (run_fa_forward_4d(query, key, value, /*bhsd=*/false, is_causal,
                              dropout_p, scale, w_left, w_right, alibi_slopes,
                              softcap, /*need_lse=*/true, &out, &lse, &rng)) {
          Tensor unused = Tensor::empty({0}, DType::Float32, query.device());
          Tensor dbg = Tensor::empty({0}, query.dtype(), query.device());
          return {std::move(out), std::move(lse), std::move(rng),
                  std::move(unused), std::move(dbg)};
        }
      }
    }

    // 2. Packed varlen 3D [total, H, D] path (supports paged block_table too).
    if (packed && query.dim() == 3 &&
        (block_table.has_value() ? (key.dim() == 4 && value.dim() == 4)
                                 : (key.dim() == 3 && value.dim() == 3))) {
      Tensor q = ensure_last_dim_contiguous(query);
      Tensor k = ensure_last_dim_contiguous(key);
      Tensor v = ensure_last_dim_contiguous(value);
      Tensor cu_q = cum_seq_q->to(DType::Int32).contiguous();
      Tensor cu_k = cum_seq_k->to(DType::Int32).contiguous();
      const int64_t B = cu_q.size(0) - 1;
      const int64_t total_q = q.size(0);
      const int64_t Hq = q.size(1);
      const int64_t D = q.size(2);
      const int64_t total_k = k.size(0);
      const int64_t Hkv = block_table.has_value() ? k.size(2) : k.size(1);
      if (B > 0 && total_q > 0 && Hq > 0 && Hkv > 0 && D > 0 && D <= 256 &&
          (D % 8) == 0 && (Hq % Hkv) == 0 && max_q > 0 && max_k > 0) {
        Tensor out = Tensor::empty({total_q, Hq, D}, q.dtype(), q.device());
        Tensor lse = Tensor::empty({B, Hq, max_q}, DType::Float32, q.device());
        Tensor rng = dropout_p == 0.0
                         ? Tensor::empty({2}, DType::Int64, q.device())
                         : Tensor::zeros({2}, DType::Int64, q.device());

        FaTensorGuard q_g = wrap_3d(q, dt);
        FaTensorGuard k_g = block_table.has_value() ? wrap_4d(k, false, dt)
                                                    : wrap_3d(k, dt);
        FaTensorGuard v_g = block_table.has_value() ? wrap_4d(v, false, dt)
                                                    : wrap_3d(v, dt);
        FaTensorGuard o_g = wrap_3d(out, dt);
        FaTensorGuard cu_q_g(make_contiguous_tensor1d(
            cu_q.data_ptr(), kFaDTypeInt32,
            static_cast<int>(cu_q.size(0))));
        FaTensorGuard cu_k_g(make_contiguous_tensor1d(
            cu_k.data_ptr(), kFaDTypeInt32,
            static_cast<int>(cu_k.size(0))));

        Tensor seqk_keep;
        FaTensorGuard seqk_g;
        if (seqused_k.has_value() && seqused_k->defined()) {
          seqk_keep = seqused_k->to(DType::Int32).contiguous();
          seqk_g = FaTensorGuard(make_contiguous_tensor1d(
              seqk_keep.data_ptr(), kFaDTypeInt32,
              static_cast<int>(seqk_keep.size(0))));
        }

        Tensor alibi_keep;
        FaTensorGuard alibi_g = wrap_alibi(alibi_slopes, &alibi_keep);
        FaTensorGuard lse_g(make_contiguous_tensor3d(
            lse.data_ptr(), kFaDTypeFp32,
            static_cast<int>(B), static_cast<int>(Hq),
            static_cast<int>(max_q)));
        FaTensorGuard rng_g(make_contiguous_tensor1d(
            rng.data_ptr(), kFaDTypeInt64, 2));

        Tensor bt_keep;
        FaExtendGuard ext_g;
        if (composite::softcap_active(softcap) || block_table.has_value()) {
          ext_g = FaExtendGuard(make_extend_param());
          if (composite::softcap_active(softcap)) {
            set_extend_parameter_softcap(ext_g.get(),
                                         static_cast<float>(*softcap));
          }
          if (block_table.has_value() && block_table->defined()) {
            bt_keep = block_table->to(DType::Int32).contiguous();
            set_extend_parameter_block_table(
                ext_g.get(), bt_keep.data_ptr(),
                static_cast<int>(bt_keep.size(0)),
                static_cast<int>(bt_keep.size(1)));
          }
        }

        const float sm_scale = static_cast<float>(
            scale.has_value() ? *scale
                              : (1.0 / std::sqrt(static_cast<double>(D))));
        FaStream_t stream =
            reinterpret_cast<FaStream_t>(getCurrentCUDAStream().stream());

        // Dedicated split-KV paged decode path when every sequence has a
        // single query token and KV cache is indexed by block_table.
        static const bool use_kvcache_decode = []() {
          const char* env = std::getenv("TP_METAX_FA_KVCACHE");
          return env == nullptr || env[0] != '0';
        }();
        if (use_kvcache_decode && block_table.has_value() &&
            block_table->defined() && seqused_k.has_value() &&
            seqused_k->defined() && max_q == 1 && total_q == B &&
            dropout_p == 0.0) {
          FaTensorGuard q_kv(make_tensor4d(
              const_cast<void*>(q.data_ptr()), dt, static_cast<int>(B), 1,
              static_cast<int>(Hq), static_cast<int>(D),
              static_cast<int>(q.stride(0)), static_cast<int>(q.stride(0)),
              static_cast<int>(q.stride(1)), static_cast<int>(q.stride(2))));
          FaTensorGuard o_kv(make_tensor4d(
              out.data_ptr(), dt, static_cast<int>(B), 1,
              static_cast<int>(Hq), static_cast<int>(D),
              static_cast<int>(out.stride(0)), static_cast<int>(out.stride(0)),
              static_cast<int>(out.stride(1)), static_cast<int>(out.stride(2))));
          FaTensorGuard bt_g(make_contiguous_tensor2d(
              bt_keep.data_ptr(), kFaDTypeInt32,
              static_cast<int>(bt_keep.size(0)),
              static_cast<int>(bt_keep.size(1))));
          FaExtendGuard kv_ext_g;
          if (composite::softcap_active(softcap)) {
            kv_ext_g = FaExtendGuard(make_extend_param());
            set_extend_parameter_softcap(kv_ext_g.get(),
                                         static_cast<float>(*softcap));
          }
          int splits = 1;
          if (num_splits.has_value() && *num_splits > 0) {
            splits = static_cast<int>(*num_splits);
          } else {
            splits = compute_num_splits(static_cast<int>(B),
                                        static_cast<int>(Hq),
                                        static_cast<int>(D),
                                        static_cast<int>(max_k), 1);
            if (splits < 1) splits = 1;
            if (splits > 128) splits = 128;
          }
          Tensor lse_accum, out_accum;
          FaTensorGuard lse_acc_g, out_acc_g;
          if (splits > 1) {
            const int64_t d_pad = round_up(D, 32);
            lse_accum = Tensor::empty({splits, B, Hq, 1}, DType::Float32,
                                      q.device());
            out_accum = Tensor::empty({splits, B, Hq, 1, d_pad},
                                      DType::Float32, q.device());
            lse_acc_g = FaTensorGuard(make_contiguous_tensor4d(
                lse_accum.data_ptr(), kFaDTypeFp32, splits,
                static_cast<int>(B), static_cast<int>(Hq), 1));
            out_acc_g = FaTensorGuard(make_contiguous_tensor5d(
                out_accum.data_ptr(), kFaDTypeFp32, splits,
                static_cast<int>(B), static_cast<int>(Hq), 1,
                static_cast<int>(d_pad)));
          }
          FaStatus_t kv_st = mha_fwd_kvcache(
              q_kv.get(), k_g.get(), v_g.get(),
              /*k=*/nullptr, /*v=*/nullptr, seqk_g.get(),
              /*rotary_cos=*/nullptr, /*rotary_sin=*/nullptr,
              /*cache_batch_idx=*/nullptr, bt_g.get(), alibi_g.get(),
              lse_g.get(), o_kv.get(), sm_scale, is_causal, w_left, w_right,
              /*is_rotary_interleaved=*/false, stream, splits,
              lse_acc_g.get(), out_acc_g.get(), kv_ext_g.get());
          if (kv_st != kFaStatusSuccess && splits > 1) {
            kv_st = mha_fwd_kvcache(
                q_kv.get(), k_g.get(), v_g.get(), nullptr, nullptr,
                seqk_g.get(), nullptr, nullptr, nullptr, bt_g.get(),
                alibi_g.get(), lse_g.get(), o_kv.get(), sm_scale, is_causal,
                w_left, w_right, false, stream, 1, nullptr, nullptr,
                kv_ext_g.get());
          }
          if (kv_st == kFaStatusSuccess) {
            Tensor unused = Tensor::empty({0}, DType::Float32, query.device());
            Tensor dbg = Tensor::empty({0}, query.dtype(), query.device());
            return {std::move(out), std::move(lse), std::move(rng),
                    std::move(unused), std::move(dbg)};
          }
        }

        const FaStatus_t st = mha_varlen_fwd(
            B, total_q, Hq, total_k, Hkv, D,
            q_g.get(), k_g.get(), v_g.get(), o_g.get(),
            cu_q_g.get(), cu_k_g.get(), seqk_g.get(), alibi_g.get(),
            lse_g.get(), /*p=*/nullptr, rng_g.get(),
            static_cast<int>(max_q), static_cast<int>(max_k),
            static_cast<float>(dropout_p), sm_scale, is_causal,
            w_left, w_right, stream, ext_g.get());
        if (st == kFaStatusSuccess) {
          Tensor unused = Tensor::empty({0}, DType::Float32, query.device());
          Tensor dbg = Tensor::empty({0}, query.dtype(), query.device());
          return {std::move(out), std::move(lse), std::move(rng),
                  std::move(unused), std::move(dbg)};
        }
      }
    }
  }

  return composite::attention::flash_forward(
      query, key, value, cum_seq_q, cum_seq_k, max_q, max_k, dropout_p,
      is_causal, return_debug_mask, scale, window_size_left, window_size_right,
      seqused_k, alibi_slopes, block_table, num_splits, softcap);
}

std::tuple<Tensor, Tensor, Tensor> flash_attention_backward_metax(
    const Tensor& grad_out, const Tensor& query, const Tensor& key,
    const Tensor& value, const Tensor& out, const Tensor& logsumexp,
    const Tensor& cum_seq_q, const Tensor& cum_seq_k, int64_t max_q,
    int64_t max_k, double dropout_p, bool is_causal, const Tensor& rng_state,
    const Tensor& unused, std::optional<double> scale,
    std::optional<int64_t> window_size_left,
    std::optional<int64_t> window_size_right,
    const std::optional<Tensor>& alibi_slopes,
    std::optional<double> softcap) {
  composite::check_softcap_dropout(softcap, dropout_p);
  const int w_left = static_cast<int>(window_size_left.value_or(-1));
  const int w_right = is_causal ? 0 : static_cast<int>(window_size_right.value_or(-1));
  const bool packed = cum_seq_q.defined() && cum_seq_k.defined() &&
                      cum_seq_q.numel() > 0 && cum_seq_k.numel() > 0;

  FaDataType_t dt;
  if (grad_out.defined() && to_fa_dtype(query.dtype(), &dt) &&
      key.dtype() == query.dtype() && value.dtype() == query.dtype() &&
      grad_out.dtype() == query.dtype() && out.dtype() == query.dtype() &&
      dropout_p >= 0.0 && dropout_p < 1.0) {
    if (!packed && query.dim() == 4 && key.dim() == 4 && value.dim() == 4) {
      const int64_t B = query.size(0);
      const int64_t Sq = query.size(1);
      const int64_t Hq = query.size(2);
      const int64_t D = query.size(3);
      const int64_t Sk = key.size(1);
      const int64_t Hkv = key.size(2);
      if (B > 0 && Sq > 0 && Sk > 0 && Hq > 0 && Hkv > 0 && D > 0 &&
          D <= 256 && (D % 8) == 0 && (Hq % Hkv) == 0 && key.size(0) == B &&
          value.size(0) == B && value.size(1) == Sk && value.size(2) == Hkv &&
          key.size(3) == D && value.size(3) == D) {
        Tensor dq, dk, dv;
        if (run_fa_backward_4d(grad_out, query, key, value, out, logsumexp,
                               /*bhsd=*/false, is_causal, dropout_p, scale,
                               w_left, w_right, alibi_slopes, softcap,
                               &rng_state, &dq, &dk, &dv)) {
          return {std::move(dq), std::move(dk), std::move(dv)};
        }
      }
    }

    if (packed && query.dim() == 3 && key.dim() == 3 && value.dim() == 3) {
      Tensor go = ensure_last_dim_contiguous(grad_out);
      Tensor q = ensure_last_dim_contiguous(query);
      Tensor k = ensure_last_dim_contiguous(key);
      Tensor v = ensure_last_dim_contiguous(value);
      Tensor o = ensure_last_dim_contiguous(out);
      Tensor lse = logsumexp.is_contiguous() ? logsumexp : logsumexp.contiguous();
      Tensor cu_q = cum_seq_q.to(DType::Int32).contiguous();
      Tensor cu_k = cum_seq_k.to(DType::Int32).contiguous();
      const int64_t B = cu_q.size(0) - 1;
      const int64_t total_q = q.size(0);
      const int64_t Hq = q.size(1);
      const int64_t D = q.size(2);
      const int64_t total_k = k.size(0);
      const int64_t Hkv = k.size(1);
      if (B > 0 && total_q > 0 && total_k > 0 && Hq > 0 && Hkv > 0 && D > 0 &&
          D <= 256 && (D % 8) == 0 && (Hq % Hkv) == 0 && max_q > 0 &&
          max_k > 0 && lse.dtype() == DType::Float32) {
        const bool is_gqa = (Hq != Hkv);
        const int64_t mq_rounded = round_up(max_q, 128);
        const int64_t d_rounded = head_size_pad(static_cast<int>(D));
        Tensor dq = Tensor::empty({total_q, Hq, D}, q.dtype(), q.device());
        Tensor dk_exp = Tensor::empty({total_k, Hq, D}, k.dtype(), k.device());
        Tensor dv_exp = Tensor::empty({total_k, Hq, D}, v.dtype(), v.device());
        Tensor softmax_d =
            Tensor::empty({B, Hq, mq_rounded}, DType::Float32, q.device());
        Tensor dq_accum = Tensor::zeros(
            {total_q + 128 * B, Hq, d_rounded}, DType::Float32, q.device());
        Tensor rng =
            (rng_state.defined() && rng_state.numel() >= 2)
                ? (rng_state.device().type() == DeviceType::CUDA
                       ? rng_state
                       : rng_state.to(q.device()))
                      .to(DType::Int64)
                      .contiguous()
                : Tensor::zeros({2}, DType::Int64, q.device());

        FaTensorGuard go_g = wrap_3d(go, dt);
        FaTensorGuard q_g = wrap_3d(q, dt);
        FaTensorGuard k_g = wrap_3d(k, dt);
        FaTensorGuard v_g = wrap_3d(v, dt);
        FaTensorGuard o_g = wrap_3d(o, dt);
        FaTensorGuard dq_g = wrap_3d(dq, dt);
        FaTensorGuard dk_g = wrap_3d(dk_exp, dt);
        FaTensorGuard dv_g = wrap_3d(dv_exp, dt);
        FaTensorGuard sd_g(make_contiguous_tensor3d(
            softmax_d.data_ptr(), kFaDTypeFp32,
            static_cast<int>(B), static_cast<int>(Hq),
            static_cast<int>(mq_rounded)));
        FaTensorGuard lse_g(make_contiguous_tensor3d(
            lse.data_ptr(), kFaDTypeFp32,
            static_cast<int>(B), static_cast<int>(Hq),
            static_cast<int>(max_q)));
        FaTensorGuard dq_acc_g(make_contiguous_tensor3d(
            dq_accum.data_ptr(), kFaDTypeFp32,
            static_cast<int>(total_q + 128 * B), static_cast<int>(Hq),
            static_cast<int>(d_rounded)));
        FaTensorGuard cu_q_g(make_contiguous_tensor1d(
            cu_q.data_ptr(), kFaDTypeInt32,
            static_cast<int>(cu_q.size(0))));
        FaTensorGuard cu_k_g(make_contiguous_tensor1d(
            cu_k.data_ptr(), kFaDTypeInt32,
            static_cast<int>(cu_k.size(0))));
        Tensor alibi_keep;
        FaTensorGuard alibi_g = wrap_alibi(alibi_slopes, &alibi_keep);
        FaTensorGuard rng_g(make_contiguous_tensor1d(
            rng.data_ptr(), kFaDTypeInt64, 2));

        FaExtendGuard ext_g;
        if (composite::softcap_active(softcap)) {
          ext_g = FaExtendGuard(make_extend_param());
          set_extend_parameter_softcap(ext_g.get(),
                                       static_cast<float>(*softcap));
        }

        const float sm_scale = static_cast<float>(
            scale.has_value() ? *scale
                              : (1.0 / std::sqrt(static_cast<double>(D))));
        FaStream_t stream =
            reinterpret_cast<FaStream_t>(getCurrentCUDAStream().stream());

        const FaStatus_t st = mha_varlen_bwd(
            B, total_q, Hq, total_k, Hkv, D,
            go_g.get(), q_g.get(), k_g.get(), v_g.get(), o_g.get(),
            sd_g.get(), lse_g.get(),
            dq_g.get(), dk_g.get(), dv_g.get(), dq_acc_g.get(),
            cu_q_g.get(), cu_k_g.get(), alibi_g.get(), rng_g.get(),
            static_cast<int>(max_q), static_cast<int>(max_k),
            static_cast<float>(dropout_p), sm_scale, is_causal,
            w_left, w_right, /*deterministic=*/false, stream, ext_g.get());
        if (st == kFaStatusSuccess) {
          if (is_gqa) {
            const int64_t group = Hq / Hkv;
            Tensor dk = dk_exp.view({total_k, Hkv, group, D})
                            .sum({2}, false, k.dtype());
            Tensor dv = dv_exp.view({total_k, Hkv, group, D})
                            .sum({2}, false, v.dtype());
            return {std::move(dq), std::move(dk), std::move(dv)};
          }
          return {std::move(dq), std::move(dk_exp), std::move(dv_exp)};
        }
      }
    }
  }

  return composite::attention::flash_backward(
      grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k, max_q,
      max_k, dropout_p, is_causal, rng_state, unused, scale, window_size_left,
      window_size_right, alibi_slopes, softcap);
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, SdpaMetax) {
  m.impl("scaled_dot_product_attention", sdpa_metax);
  m.impl("scaled_dot_product_attention_backward", sdpa_metax_backward);
  m.impl("_scaled_dot_product_attention_with_lse", sdpa_metax_with_lse);
  m.impl("_scaled_dot_product_attention_backward_with_lse",
         sdpa_metax_backward_with_lse);
  m.impl("_flash_attention_forward", flash_attention_forward_metax);
  m.impl("_flash_attention_backward", flash_attention_backward_metax);
}

}  // namespace cuda
}  // namespace tensorplay
