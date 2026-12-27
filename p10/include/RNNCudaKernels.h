#pragma once

// Fused RNN cell primitives.
// Layout contract: gate tensors are contiguous row-major (N, G) with
// G = 4*H (LSTM) or 3*H (GRU); states are contiguous (N, H); biases are
// contiguous (G,) or undefined. Half/BFloat16 compute in float32

#include "Tensor.h"
#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

namespace tensorplay {
namespace cuda {
namespace rnn {

std::tuple<Tensor, Tensor, Tensor> fused_lstm_cell(
    const Tensor& input_gates, const Tensor& hidden_gates,
    const Tensor& cx, const Tensor& input_bias, const Tensor& hidden_bias);

std::tuple<Tensor, Tensor> fused_gru_cell(
    const Tensor& input_gates, const Tensor& hidden_gates,
    const Tensor& hx, const Tensor& input_bias, const Tensor& hidden_bias);

// grad_hy / grad_cy may be undefined tensors (absent gradients).
std::tuple<Tensor, Tensor, Tensor> fused_lstm_cell_backward_impl(
    const Tensor& grad_hy, const Tensor& grad_cy,
    const Tensor& cx, const Tensor& cy, const Tensor& workspace);

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> fused_gru_cell_backward(
    const Tensor& grad_hy, const Tensor& workspace);

// Fused cuDNN sequence-level RNN backward (LSTM / GRU / RNN_TANH / RNN_RELU).
// Returns (grad_input, {grad_hx[, grad_cx]}, grad_params), or std::nullopt
// to fall back to the decomposed replay path when cuDNN is unavailable or
// the shape/dtype/options are unsupported.
std::optional<std::tuple<Tensor, std::vector<Tensor>, std::vector<Tensor>>>
cudnn_rnn_backward(int kind, const Tensor& grad_y, const Tensor& grad_hy,
                   const Tensor& grad_cy, const Tensor& input,
                   const std::vector<Tensor>& hx,
                   const std::vector<Tensor>& params, bool has_biases,
                   int64_t num_layers, bool bidirectional, bool batch_first);

} // namespace rnn
} // namespace cuda
} // namespace tensorplay
