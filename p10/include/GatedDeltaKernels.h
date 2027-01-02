#pragma once

#include "Macros.h"
#include "Tensor.h"

#include <optional>
#include <tuple>

namespace tensorplay {
namespace cuda {

// Fused chunk decay matrix: decay[n, i, j] = (j <= i) ? exp(min(g[n, i] - g[n, j], 0)) : 0.
P10_API Tensor gdn_chunk_decay_fwd_cuda(const Tensor& g);
P10_API Tensor gdn_chunk_decay_bwd_cuda(const Tensor& grad_decay,
                                        const Tensor& decay,
                                        const Tensor& g);

// Exact unit lower-triangular inverse A = (I - tril(strict_lower, -1))^{-1} for C <= 64.
P10_API Tensor gdn_unit_lower_tri_inv_fwd_cuda(const Tensor& strict_lower);
P10_API Tensor gdn_unit_lower_tri_inv_bwd_cuda(const Tensor& grad_inv,
                                               const Tensor& inv);

// Fused inter-chunk gated delta recurrence (forward & exact reverse-mode backward).
// Input shapes:
//   value:         [BH, num_chunks, C, Dv]
//   k_cumdecay:    [BH, num_chunks, C, Dk]
//   q_scaled:      [BH, num_chunks, C, Dk]
//   attn_all:      [BH, num_chunks, C, C]
//   last_exp:      [BH, num_chunks]
//   k_decay_t:     [BH, num_chunks, Dk, C]
//   initial_state: [BH, Dk, Dv]
// Forward returns: (out, final_state, states_hist, v_new_all).
P10_API std::tuple<Tensor, Tensor, Tensor, Tensor> gdn_chunk_scan_fwd_cuda(
    const Tensor& value,
    const Tensor& k_cumdecay,
    const Tensor& q_scaled,
    const Tensor& attn_all,
    const Tensor& last_exp,
    const Tensor& k_decay_t,
    const Tensor& initial_state);

// Backward returns:
//   (grad_value, grad_k_cumdecay, grad_q_scaled, grad_attn_all,
//    grad_last_exp, grad_k_decay_t, grad_initial_state).
P10_API std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor>
gdn_chunk_scan_bwd_cuda(
    const Tensor& grad_out,
    const std::optional<Tensor>& grad_final_state,
    const Tensor& k_cumdecay,
    const Tensor& q_scaled,
    const Tensor& attn_all,
    const Tensor& last_exp,
    const Tensor& k_decay_t,
    const Tensor& states_hist,
    const Tensor& v_new_all);

P10_API Tensor gdn_conv1d_silu_step_cuda(
    Tensor& conv_state,
    const Tensor& x,
    const Tensor& weight,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& active_mask);

P10_API Tensor gdn_decode_step_cuda(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& a,
    const Tensor& b,
    const Tensor& A_log,
    const Tensor& dt_bias,
    Tensor& state,
    const Tensor& norm_weight,
    const Tensor& z,
    const std::optional<Tensor>& active_mask,
    double scale,
    double eps,
    bool output_gate_sigmoid);

P10_API Tensor sdpa_decode_gqa_cuda(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const std::optional<Tensor>& attn_mask,
    std::optional<double> scale_opt);

P10_API std::tuple<Tensor, Tensor> sdpa_decode_gqa_with_lse_cuda(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const std::optional<Tensor>& attn_mask,
    std::optional<double> scale_opt);

P10_API void kv_cache_update_cuda(
    Tensor& k_cache,
    Tensor& v_cache,
    const Tensor& k_new,
    const Tensor& v_new,
    const Tensor& cache_pos);

}  // namespace cuda

namespace mps {

P10_API Tensor gdn_conv1d_silu_step_mps(
    Tensor& conv_state,
    const Tensor& x,
    const Tensor& weight,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& active_mask);

P10_API Tensor gdn_decode_step_mps(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& a,
    const Tensor& b,
    const Tensor& A_log,
    const Tensor& dt_bias,
    Tensor& state,
    const Tensor& norm_weight,
    const Tensor& z,
    const std::optional<Tensor>& active_mask,
    double scale,
    double eps,
    bool output_gate_sigmoid);

P10_API void kv_cache_update_mps(
    Tensor& k_cache,
    Tensor& v_cache,
    const Tensor& k_new,
    const Tensor& v_new,
    const Tensor& cache_pos);

P10_API std::tuple<Tensor, Tensor> fused_rope_neox_qk_mps(
    const Tensor& query,
    const Tensor& key,
    const Tensor& cos,
    const Tensor& sin,
    bool negate_sin = false);

}  // namespace mps
}  // namespace tensorplay
