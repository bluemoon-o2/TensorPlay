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

}  // namespace cuda
}  // namespace tensorplay
