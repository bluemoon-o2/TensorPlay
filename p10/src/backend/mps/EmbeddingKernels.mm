#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "GradMode.h"
#include "Scalar.h"

#include "backend/mps/MPSDevice.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/MPSStream.h"
#include "backend/mps/kernels/Embedding.h"

#include <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "tensorplay/ops/TPXOpsGenerated.h"

namespace tensorplay {
namespace mps {

namespace ops = tpx::ops;

namespace {

struct MpsEmbedNoGradGuard {
  bool prev;
  MpsEmbedNoGradGuard() : prev(GradMode::is_enabled()) {
    GradMode::set_enabled(false);
  }
  ~MpsEmbedNoGradGuard() {
    GradMode::set_enabled(prev);
  }
};

struct SegmentReduceParamsHost {
  uint64_t outer_size;
  uint64_t segment_count;
  uint64_t inner_size;
  uint64_t data_axis_size;
  uint64_t offsets_row_stride;
  float initial_val;
  uint32_t has_initial;
  uint32_t mode;
};

uint32_t parse_segment_reduce_mode(const std::string& reduce) {
  if (reduce == "max" || reduce == "amax") return 0u;
  if (reduce == "mean") return 1u;
  if (reduce == "min" || reduce == "amin") return 2u;
  if (reduce == "sum") return 3u;
  if (reduce == "prod") return 4u;
  TP_THROW(RuntimeError,
           "reduce argument must be either sum, prod, mean, amax or amin, got ",
           reduce);
}

int64_t wrap_seg_axis(int64_t axis, int64_t ndim) {
  if (axis < -ndim || axis >= ndim) {
    TP_THROW(IndexError, "Dimension out of range (expected to be in range of [",
             -ndim, ", ", ndim - 1, "], but got ", axis, ")");
  }
  return axis < 0 ? axis + ndim : axis;
}

// Builds cumulative offsets of shape (*leading, segment_count + 1) from a
// contiguous `lengths` tensor of shape (*leading, segment_count) on GPU.
Tensor lengths_to_offsets_mps(const Tensor& lengths) {
  std::vector<int64_t> zshape =
      static_cast<std::vector<int64_t>>(lengths.shape());
  zshape.back() = 1;
  Tensor zeros = Tensor::zeros(zshape, DType::Int64, lengths.device());
  Tensor cs = ops::cumsum(lengths, -1, DType::Int64);
  return ops::cat({zeros, cs}, -1);
}

Tensor segment_reduce_fwd_impl(const Tensor& data_in,
                               const std::string& reduce,
                               const std::optional<Tensor>& lengths_opt,
                               const std::optional<Tensor>& offsets_opt,
                               int64_t axis, bool check_lengths,
                               const std::optional<Scalar>& initial) {
  axis = wrap_seg_axis(axis, data_in.dim());
  const bool has_len = lengths_opt.has_value() && lengths_opt->defined();
  const bool has_off = offsets_opt.has_value() && offsets_opt->defined();
  TP_CHECK(has_len || has_off,
           "segment_reduce(): Either lengths or offsets must be defined.");
  const uint32_t mode = parse_segment_reduce_mode(reduce);
  const DType dt = data_in.dtype();
  if (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16) {
    TP_THROW(NotImplementedError,
             "segment_reduce: unsupported input dtype on MPS");
  }

  Tensor offsets;
  if (has_off) {
    const Tensor& off = *offsets_opt;
    TP_CHECK(data_in.device() == off.device(),
             "segment_reduce: data and offsets must be on the same device");
    TP_CHECK(data_in.dim() >= off.dim() && axis == off.dim() - 1,
             "segment_reduce(): Expected axis to be the last dimension of "
             "offsets");
    TP_CHECK(off.dtype() == DType::Int32 || off.dtype() == DType::Int64,
             "segment_reduce: offsets must be int32 or int64");
    offsets = materializeForGraph(off);
  } else {
    const Tensor& len = *lengths_opt;
    TP_CHECK(data_in.device() == len.device(),
             "segment_reduce: data and lengths must be on the same device");
    TP_CHECK(data_in.dim() >= len.dim() && axis == len.dim() - 1,
             "segment_reduce(): Expected axis to be the last dimension of "
             "lengths");
    TP_CHECK(len.dtype() == DType::Int32 || len.dtype() == DType::Int64,
             "segment_reduce: lengths must be int32 or int64");
    if (check_lengths && len.numel() > 0) {
      TP_CHECK(!ops::any(ops::lt(len, Scalar(0))).item().to<bool>(),
               "lengths contains negative value!");
      Tensor row_sums =
          ops::sum(len, std::vector<int64_t>{len.dim() - 1}, false);
      const bool sums_match =
          ops::all(ops::eq(row_sums, Scalar(data_in.size(axis))))
              .item()
              .to<bool>();
      TP_CHECK(sums_match,
               "segment_reduce(): Expected all rows of lengths along axis ",
               axis, " to sum to data.size(lengths.dim()-1).");
    }
    offsets = materializeForGraph(lengths_to_offsets_mps(len));
  }

  const int64_t segment_count = offsets.size(axis) - 1;
  TP_CHECK(segment_count >= 0,
           "segment_reduce: offsets must have length >= 1 along axis");
  std::vector<int64_t> out_shape =
      static_cast<std::vector<int64_t>>(data_in.shape());
  out_shape[static_cast<size_t>(axis)] = segment_count;
  Tensor output = Tensor::empty(out_shape, dt, data_in.device());
  if (output.numel() == 0) {
    return output;
  }

  Tensor data_c = materializeForGraph(data_in);
  int64_t outer_size = 1;
  int64_t inner_size = 1;
  for (int64_t d = 0; d < axis; ++d) outer_size *= out_shape[static_cast<size_t>(d)];
  for (int64_t d = axis + 1; d < data_in.dim(); ++d) {
    inner_size *= out_shape[static_cast<size_t>(d)];
  }
  const int64_t total_out = outer_size * segment_count * inner_size;

  SegmentReduceParamsHost params{};
  params.outer_size = static_cast<uint64_t>(outer_size);
  params.segment_count = static_cast<uint64_t>(segment_count);
  params.inner_size = static_cast<uint64_t>(inner_size);
  params.data_axis_size = static_cast<uint64_t>(data_c.size(axis));
  params.offsets_row_stride = static_cast<uint64_t>(segment_count + 1);
  params.initial_val = initial.has_value() ? initial->to<float>() : 0.0f;
  params.has_initial = initial.has_value() ? 1u : 0u;
  params.mode = mode;

  const std::string kernel = "segment_reduce_fwd_" +
      scalarToMetalTypeString(dt) + "_" +
      scalarToMetalTypeString(offsets.dtype());
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, data_c, offsets, output, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(total_out));
    }
  });
  return output;
}

} // namespace

// Accumulates grad rows into an embedding weight by index.
//   grad: (*indices.shape, D)
//   indices: any shape
//   output: (num_weights, D)
Tensor embedding_dense_backward_kernel(const Tensor& grad_,
                                       const Tensor& indices_,
                                       int64_t num_weights,
                                       int64_t padding_idx,
                                       bool scale_grad_by_freq) {
  if (!grad_.device().is_mps() || !indices_.device().is_mps()) {
    TP_THROW(RuntimeError,
             "embedding_dense_backward: tensors must be on the MPS device");
  }
  const DType grad_dt = grad_.dtype();
  if (grad_dt != DType::Float32 && grad_dt != DType::Float16 &&
      grad_dt != DType::BFloat16) {
    TP_THROW(RuntimeError,
             "embedding_dense_backward: grad must be float32, float16 or "
             "bfloat16");
  }
  const DType idx_dt = indices_.dtype();
  if (idx_dt != DType::Int64 && idx_dt != DType::Int32) {
    TP_THROW(RuntimeError,
             "embedding_dense_backward: indices must be int32 or int64");
  }

  const int64_t D = grad_.size(-1);
  const int64_t num_indices = indices_.numel();
  if (num_indices == 0 || D == 0 || num_weights == 0) {
    return Tensor::zeros({num_weights, D}, grad_dt, grad_.device());
  }

  Tensor grad = materializeForGraph(grad_);
  Tensor indices = materializeForGraph(indices_);

  const int64_t outer_ndim = indices.dim();
  if (grad.dim() != outer_ndim + 1) {
    TP_THROW(RuntimeError,
             "embedding_dense_backward: grad dim (",
             grad.dim(),
             ") must equal indices dim + 1 (",
             outer_ndim + 1,
             ")");
  }

  const bool low_prec =
      grad_dt == DType::Float16 || grad_dt == DType::BFloat16;
  const DType acc_dt = low_prec ? DType::Float32 : grad_dt;
  Tensor grad_weight_acc =
      Tensor::zeros({num_weights, D}, acc_dt, grad.device());

  const std::string idx_type = scalarToMetalTypeString(idx_dt);
  const std::string grad_type = scalarToMetalTypeString(grad_dt);

  Tensor counts;
  if (scale_grad_by_freq) {
    counts = Tensor::zeros({num_weights}, DType::UInt32, grad.device());
  }

  const uint32_t feature_u = static_cast<uint32_t>(D);
  const uint32_t num_idx_u = static_cast<uint32_t>(num_indices);
  const uint32_t scale_u = scale_grad_by_freq ? 1u : 0u;

  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> countPSO = scale_grad_by_freq
      ? lib.getPipelineStateForFunc("embedding_dense_backward_count_dense_" +
                                    idx_type)
      : nil;
  id<MTLComputePipelineState> bwdPSO = lib.getPipelineStateForFunc(
      "embedding_dense_backward_dense_" + grad_type + "_" + idx_type);
  const Tensor counts_buf = scale_grad_by_freq ? counts : grad_weight_acc;

  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();

      if (scale_grad_by_freq) {
        [computeEncoder setComputePipelineState:countPSO];
        mtl_setArgs(computeEncoder, indices, counts, num_idx_u, num_weights,
                    padding_idx);
        mtl_dispatch1DJob(computeEncoder, countPSO,
                          static_cast<NSUInteger>(num_indices));
      }

      [computeEncoder setComputePipelineState:bwdPSO];
      mtl_setArgs(computeEncoder, grad, indices, counts_buf, grad_weight_acc,
                  feature_u, num_idx_u, num_weights, padding_idx, scale_u);
      mtl_dispatch3DJob(computeEncoder, bwdPSO, static_cast<NSUInteger>(D),
                        static_cast<NSUInteger>(num_indices), 1);
    }
  });

  return low_prec ? grad_weight_acc.to(grad_dt) : grad_weight_acc;
}

Tensor embedding_sparse_backward_kernel(const Tensor& grad,
                                        const Tensor& indices,
                                        int64_t num_weights,
                                        int64_t padding_idx,
                                        bool scale_grad_by_freq) {
  if (scale_grad_by_freq) {
    TP_THROW(RuntimeError,
             "embedding_backward: scale_grad_by_freq not supported with sparse "
             "gradients");
  }
  if (indices.dtype() != DType::Int64 && indices.dtype() != DType::Int32) {
    TP_THROW(TypeError,
             "embedding_sparse_backward: indices must be Int64 or Int32");
  }
  if (grad.dim() == 0) {
    TP_THROW(RuntimeError,
             "embedding_sparse_backward: grad must have a feature dimension");
  }
  if (indices.device() != grad.device()) {
    TP_THROW(DeviceMismatchError,
             "embedding_backward: grad and indices must be on the same MPS "
             "device");
  }
  const int64_t num_indices = indices.numel();
  const int64_t row_size = grad.size(grad.dim() - 1);
  if (grad.numel() != num_indices * row_size) {
    TP_THROW(RuntimeError,
             "embedding_sparse_backward: incompatible grad and indices shapes");
  }
  Tensor grad_c = grad.contiguous().reshape({num_indices, row_size});
  Tensor idx_flat = (indices.dtype() == DType::Int64)
      ? indices.contiguous().reshape({num_indices})
      : indices.to(DType::Int64).contiguous().reshape({num_indices});

  if (num_indices == 0) {
    return Tensor::make_sparse_coo_tensor(
        Tensor::empty({1, 0}, DType::Int64, grad.device()),
        Tensor::empty({0, row_size}, grad.dtype(), grad.device()),
        {num_weights, row_size}, true);
  }
  if (padding_idx == -1) {
    return Tensor::make_sparse_coo_tensor(
        idx_flat.reshape({1, num_indices}), grad_c, {num_weights, row_size},
        false);
  }
  Tensor keep = ops::ne(idx_flat, Scalar(padding_idx));
  Tensor pos = ops::reshape(ops::nonzero(keep), {-1});
  const int64_t selected = pos.numel();
  if (selected == 0) {
    return Tensor::make_sparse_coo_tensor(
        Tensor::empty({1, 0}, DType::Int64, grad.device()),
        Tensor::empty({0, row_size}, grad.dtype(), grad.device()),
        {num_weights, row_size}, true);
  }
  Tensor out_idx = ops::index_select(idx_flat, 0, pos).reshape({1, selected});
  Tensor out_val = ops::index_select(grad_c, 0, pos);
  return Tensor::make_sparse_coo_tensor(
      out_idx, out_val, {num_weights, row_size}, false);
}

Tensor embedding_backward_kernel(const Tensor& grad_output,
                                 const Tensor& indices, int64_t num_weights,
                                 int64_t padding_idx, bool scale_grad_by_freq,
                                 bool sparse) {
  if (sparse) {
    return embedding_sparse_backward_kernel(grad_output, indices, num_weights,
                                            padding_idx, scale_grad_by_freq);
  }
  return embedding_dense_backward_kernel(grad_output, indices, num_weights,
                                         padding_idx, scale_grad_by_freq);
}

Tensor& embedding_renorm_kernel(Tensor& self, const Tensor& indices,
                                double max_norm, double norm_type) {
  MpsEmbedNoGradGuard no_grad;
  if (self.dim() != 2) {
    TP_THROW(RuntimeError,
             "embedding_renorm_: weight must be 2-D, got dim ", self.dim());
  }
  if (indices.dtype() != DType::Int64 && indices.dtype() != DType::Int32) {
    TP_THROW(TypeError, "embedding_renorm_: indices must be Int64 or Int32");
  }
  if (self.device() != indices.device()) {
    TP_THROW(DeviceMismatchError,
             "embedding_renorm_: weight and indices must be on the same device");
  }
  const DType dt = self.dtype();
  if (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16) {
    TP_THROW(NotImplementedError,
             "embedding_renorm_: unsupported weight dtype on MPS");
  }
  const int64_t num_indices = indices.numel();
  if (num_indices == 0 || self.size(1) == 0) {
    return self;
  }
  const int64_t num_weights = self.size(0);
  TP_CHECK(num_weights > 0, "embedding_renorm_: weight must have rows");

  // Wrap negative indices and deduplicate on GPU so each unique row is
  // renormalized at most once with zero threadgroup write conflicts.
  Tensor idx64 = (indices.dtype() == DType::Int64)
      ? indices.reshape({num_indices})
      : indices.to(DType::Int64).reshape({num_indices});
  Tensor wrapped = ops::where(
      ops::lt(idx64, Scalar(0)), ops::add(idx64, Scalar(num_weights)), idx64);
  Tensor uniq = std::get<0>(ops::unique(wrapped, true, false, false));
  uniq = materializeForGraph(uniq);
  const int64_t n_uniq = uniq.numel();
  if (n_uniq == 0) {
    return self;
  }

  const bool direct = self.is_contiguous() && self.storage_offset() == 0;
  Tensor work = direct ? self : materializeForGraph(self);
  const uint32_t dim_u = static_cast<uint32_t>(work.size(1));
  const uint32_t n_uniq_u = static_cast<uint32_t>(n_uniq);
  const float max_norm_f = static_cast<float>(max_norm);
  const float norm_type_f = static_cast<float>(norm_type);

  const std::string kernel =
      "embedding_renorm_" + scalarToMetalTypeString(dt) + "_long";
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  const NSUInteger tg = std::min<NSUInteger>(
      256, [pso maxTotalThreadsPerThreadgroup]);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, work, uniq, max_norm_f, norm_type_f, dim_u, n_uniq_u,
                  num_weights, stream->errorBuffer());
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_uniq), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
  });
  if (!direct) {
    self.copy_(work);
  }
  return self;
}

// ---------------------------------------------------------------------------
// Public embedding_bag / _embedding_bag_backward wrappers
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor, Tensor, Tensor> embedding_bag_public_kernel(
    const Tensor& weight, const Tensor& indices, const Tensor& offsets,
    bool scale_grad_by_freq, int64_t mode, bool sparse,
    const std::optional<Tensor>& per_sample_weights,
    bool include_last_offset) {
  return ops::_embedding_bag(weight, indices, offsets, scale_grad_by_freq, mode,
                             sparse, per_sample_weights, include_last_offset,
                             -1);
}

std::tuple<Tensor, Tensor, Tensor, Tensor> embedding_bag_padding_idx_kernel(
    const Tensor& weight, const Tensor& indices, const Tensor& offsets,
    bool scale_grad_by_freq, int64_t mode, bool sparse,
    const std::optional<Tensor>& per_sample_weights, bool include_last_offset,
    std::optional<int64_t> padding_idx) {
  return ops::_embedding_bag(weight, indices, offsets, scale_grad_by_freq, mode,
                             sparse, per_sample_weights, include_last_offset,
                             padding_idx.value_or(-1));
}

Tensor embedding_bag_backward_wrapper_kernel(
    const Tensor& grad, const Tensor& indices, const Tensor& offsets,
    const Tensor& offset2bag, const Tensor& bag_size,
    const Tensor& maximum_indices, int64_t num_weights,
    bool scale_grad_by_freq, int64_t mode, bool sparse,
    const std::optional<Tensor>& per_sample_weights, int64_t padding_idx) {
  (void)offsets;
  const Tensor safe_max_indices =
      (mode == 2 || (maximum_indices.defined() && maximum_indices.numel() > 0))
          ? maximum_indices
          : Tensor::zeros({1}, indices.dtype(), indices.device());
  Tensor result = ops::_embedding_bag_dense_backward(
      grad, indices, offset2bag, bag_size, safe_max_indices, num_weights,
      scale_grad_by_freq, mode, per_sample_weights, padding_idx);
  return sparse ? ops::to_sparse(result) : result;
}

// ---------------------------------------------------------------------------
// segment_reduce / _segment_reduce / _segment_reduce_backward
// ---------------------------------------------------------------------------

Tensor segment_reduce_kernel(const Tensor& data, const std::string& reduce,
                             const std::optional<Tensor>& lengths,
                             const std::optional<Tensor>& indices,
                             const std::optional<Tensor>& offsets, int64_t axis,
                             bool unsafe,
                             const std::optional<Scalar>& initial) {
  TP_CHECK(!indices.has_value() || !indices->defined(),
           "segment_reduce(): indices based reduction is not supported yet.");
  return segment_reduce_fwd_impl(data, reduce, lengths, offsets, axis, !unsafe,
                                 initial);
}

Tensor _segment_reduce_kernel(const Tensor& data, const std::string& reduce,
                              const std::optional<Tensor>& lengths,
                              const std::optional<Tensor>& offsets,
                              int64_t axis,
                              const std::optional<Scalar>& initial) {
  const bool has_len = lengths.has_value() && lengths->defined();
  const bool has_off = offsets.has_value() && offsets->defined();
  TP_CHECK(has_len != has_off,
           "_segment_reduce(): exactly one of lengths or offsets must be "
           "defined.");
  return segment_reduce_fwd_impl(data, reduce, lengths, offsets, axis, true,
                                 initial);
}

Tensor _segment_reduce_backward_kernel(const Tensor& grad_output,
                                       const Tensor& output, const Tensor& data,
                                       const std::string& reduce,
                                       const std::optional<Tensor>& lengths,
                                       const std::optional<Tensor>& offsets,
                                       int64_t axis,
                                       const std::optional<Scalar>& initial) {
  axis = wrap_seg_axis(axis, data.dim());
  const bool has_len = lengths.has_value() && lengths->defined();
  const bool has_off = offsets.has_value() && offsets->defined();
  TP_CHECK(has_len || has_off,
           "segment_reduce(): Either lengths or offsets must be defined.");
  const uint32_t mode = parse_segment_reduce_mode(reduce);
  const DType dt = data.dtype();
  if (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16) {
    TP_THROW(NotImplementedError,
             "_segment_reduce_backward: unsupported input dtype on MPS");
  }

  Tensor offsets_c = has_off
      ? materializeForGraph(*offsets)
      : materializeForGraph(lengths_to_offsets_mps(*lengths));
  const int64_t segment_count = offsets_c.size(axis) - 1;
  Tensor grad_in = Tensor::zeros(
      static_cast<std::vector<int64_t>>(data.shape()), dt, data.device());
  if (grad_in.numel() == 0 || output.numel() == 0 || segment_count <= 0) {
    return grad_in;
  }

  Tensor grad_c = materializeForGraph(grad_output);
  Tensor out_c = materializeForGraph(output);
  Tensor data_c = materializeForGraph(data);

  int64_t outer_size = 1;
  int64_t inner_size = 1;
  for (int64_t d = 0; d < axis; ++d) outer_size *= out_c.size(d);
  for (int64_t d = axis + 1; d < out_c.dim(); ++d) inner_size *= out_c.size(d);
  const int64_t total_out = outer_size * segment_count * inner_size;

  SegmentReduceParamsHost params{};
  params.outer_size = static_cast<uint64_t>(outer_size);
  params.segment_count = static_cast<uint64_t>(segment_count);
  params.inner_size = static_cast<uint64_t>(inner_size);
  params.data_axis_size = static_cast<uint64_t>(data_c.size(axis));
  params.offsets_row_stride = static_cast<uint64_t>(segment_count + 1);
  params.initial_val = initial.has_value() ? initial->to<float>() : 0.0f;
  params.has_initial = initial.has_value() ? 1u : 0u;
  params.mode = mode;

  const std::string kernel = "segment_reduce_bwd_" +
      scalarToMetalTypeString(dt) + "_" +
      scalarToMetalTypeString(offsets_c.dtype());
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, grad_c, out_c, data_c, offsets_c, grad_in, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(total_out));
    }
  });
  return grad_in;
}

TENSORPLAY_LIBRARY_IMPL(MPS, EmbeddingKernels) {
  m.impl("embedding_dense_backward", embedding_dense_backward_kernel);
  m.impl("embedding_sparse_backward", embedding_sparse_backward_kernel);
  m.impl("embedding_backward", embedding_backward_kernel);
  m.impl("embedding_renorm_", embedding_renorm_kernel);
  m.impl("embedding_bag", embedding_bag_public_kernel);
  m.impl("embedding_bag.padding_idx", embedding_bag_padding_idx_kernel);
  m.impl("_embedding_bag_backward", embedding_bag_backward_wrapper_kernel);
  m.impl("segment_reduce", segment_reduce_kernel);
  m.impl("_segment_reduce", _segment_reduce_kernel);
  m.impl("_segment_reduce_backward", _segment_reduce_backward_kernel);
}

} // namespace mps
} // namespace tensorplay