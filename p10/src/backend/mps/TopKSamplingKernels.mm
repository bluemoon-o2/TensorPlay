#include "Tensor.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Exception.h"

#include "backend/mps/MPSDevice.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/MPSStream.h"

#include <Metal/Metal.h>

#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include "tensorplay/ops/TPXOpsGenerated.h"

namespace tensorplay {
namespace mps {

namespace ops = tpx::ops;

namespace {

int64_t wrap_dim(int64_t dim, int64_t ndim) {
  int64_t d = dim < 0 ? dim + ndim : dim;
  if (d < 0 || d >= ndim) {
    TP_THROW(IndexError, "Dimension out of range (expected to be in range of [",
             -ndim, ", ", ndim - 1, "], but got ", dim, ")");
  }
  return d;
}

// Slices `[0, k)` along `dim` of a sorted tensor.
Tensor take_front(const Tensor& t, int64_t dim, int64_t k) {
  if (k <= 0) {
    std::vector<int64_t> shape = static_cast<std::vector<int64_t>>(t.shape());
    shape[static_cast<size_t>(dim)] = 0;
    return Tensor::empty(shape, t.dtype(), t.device());
  }
  return ops::slice(t, dim, 0, k, 1);
}

bool supports_small_k_topk(DType dt) {
  switch (dt) {
    case DType::Float32:
    case DType::Float16:
    case DType::BFloat16:
    case DType::Int64:
    case DType::Int32:
    case DType::Int16:
    case DType::Int8:
    case DType::UInt8:
      return true;
    default:
      return false;
  }
}

} // namespace

// topk: fast register-only Metal path for 1 <= k <= 8 (zero full-row sort,
// zero temporary allocation — critical for MoE top-2 gating and top-k decoding),
// falling back to GPU sort + slice for larger k.
std::tuple<Tensor, Tensor> topk_kernel(const Tensor& self, int64_t k,
                                       int64_t dim, bool largest, bool sorted,
                                       int64_t impl) {
  (void)impl;
  if (self.dim() == 0) {
    TP_THROW(RuntimeError, "topk(): input must be at least 1-dimensional");
  }
  const int64_t ndim = self.dim();
  dim = wrap_dim(dim, ndim);
  const int64_t dim_size = self.size(dim);
  if (k < 0 || k > dim_size) {
    TP_THROW(RuntimeError,
             "topk(): k (", k, ") must be in the range [0, ", dim_size, "]");
  }
  std::vector<int64_t> out_shape =
      static_cast<std::vector<int64_t>>(self.shape());
  out_shape[static_cast<size_t>(dim)] = k;
  if (k == 0 || self.numel() == 0) {
    return {Tensor::empty(out_shape, self.dtype(), self.device()),
            Tensor::empty(out_shape, DType::Int64, self.device())};
  }

  // Fast register-only small-K Metal kernel (1 <= k <= 8).
  if (k <= 8 && supports_small_k_topk(self.dtype()) &&
      dim_size <= std::numeric_limits<uint32_t>::max()) {
    Tensor self_c = materializeForGraph(self);
    int64_t outer = 1;
    int64_t inner = 1;
    for (int64_t i = 0; i < dim; ++i) outer *= self_c.size(i);
    for (int64_t i = dim + 1; i < ndim; ++i) inner *= self_c.size(i);
    const int64_t num_slices = outer * inner;

    if (num_slices <= std::numeric_limits<uint32_t>::max() &&
        inner <= std::numeric_limits<uint32_t>::max()) {
      Tensor values = Tensor::empty(out_shape, self_c.dtype(), self_c.device());
      Tensor indices = Tensor::empty(out_shape, DType::Int64, self_c.device());

      float f_sent = 0.0f;
      Half h_sent(0.0f);
      BFloat16 b_sent(0.0f);
      int64_t l_sent = 0;
      int32_t i_sent = 0;
      int16_t s_sent = 0;
      int8_t c_sent = 0;
      uint8_t uc_sent = 0;
      const void* sentinel_ptr = nullptr;
      size_t sentinel_size = 0;
      switch (self_c.dtype()) {
        case DType::Float32:
          f_sent = largest ? -std::numeric_limits<float>::infinity()
                           : std::numeric_limits<float>::quiet_NaN();
          sentinel_ptr = &f_sent;
          sentinel_size = sizeof(float);
          break;
        case DType::Float16:
          h_sent = Half(largest ? -std::numeric_limits<float>::infinity()
                                : std::numeric_limits<float>::quiet_NaN());
          sentinel_ptr = &h_sent;
          sentinel_size = sizeof(Half);
          break;
        case DType::BFloat16:
          b_sent = BFloat16(largest ? -std::numeric_limits<float>::infinity()
                                    : std::numeric_limits<float>::quiet_NaN());
          sentinel_ptr = &b_sent;
          sentinel_size = sizeof(BFloat16);
          break;
        case DType::Int64:
          l_sent = largest ? std::numeric_limits<int64_t>::lowest()
                           : std::numeric_limits<int64_t>::max();
          sentinel_ptr = &l_sent;
          sentinel_size = sizeof(int64_t);
          break;
        case DType::Int32:
          i_sent = largest ? std::numeric_limits<int32_t>::lowest()
                           : std::numeric_limits<int32_t>::max();
          sentinel_ptr = &i_sent;
          sentinel_size = sizeof(int32_t);
          break;
        case DType::Int16:
          s_sent = largest ? std::numeric_limits<int16_t>::lowest()
                           : std::numeric_limits<int16_t>::max();
          sentinel_ptr = &s_sent;
          sentinel_size = sizeof(int16_t);
          break;
        case DType::Int8:
          c_sent = largest ? std::numeric_limits<int8_t>::lowest()
                           : std::numeric_limits<int8_t>::max();
          sentinel_ptr = &c_sent;
          sentinel_size = sizeof(int8_t);
          break;
        case DType::UInt8:
          uc_sent = largest ? std::numeric_limits<uint8_t>::lowest()
                            : std::numeric_limits<uint8_t>::max();
          sentinel_ptr = &uc_sent;
          sentinel_size = sizeof(uint8_t);
          break;
        default:
          break;
      }

      const uint32_t dim_u = static_cast<uint32_t>(dim_size);
      const uint32_t inner_u = static_cast<uint32_t>(inner);
      const uint32_t slices_u = static_cast<uint32_t>(num_slices);
      const uint32_t k_u = static_cast<uint32_t>(k);
      const uint32_t largest_u = largest ? 1u : 0u;
      const std::string dt_str = scalarToMetalTypeString(self_c.dtype());
      auto& lib = MetalShaderLibrary::getBundledLibrary();
      MPSStream* stream = getCurrentMPSStream();

      if (dim_size <= 256) {
        auto pso = lib.getPipelineStateForFunc("topk_small_k_1t_" + dt_str);
        run_serialized(stream->queue(), ^() {
          @autoreleasepool {
            auto encoder = stream->commandEncoder();
            [encoder setComputePipelineState:pso];
            mtl_setArgs(encoder, self_c, values, indices, dim_u, inner_u,
                        slices_u, k_u, largest_u);
            [encoder setBytes:sentinel_ptr length:sentinel_size atIndex:8];
            mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(slices_u));
          }
        });
      } else {
        auto pso = lib.getPipelineStateForFunc("topk_small_k_tg_" + dt_str);
        run_serialized(stream->queue(), ^() {
          @autoreleasepool {
            auto encoder = stream->commandEncoder();
            [encoder setComputePipelineState:pso];
            mtl_setArgs(encoder, self_c, values, indices, dim_u, inner_u, k_u,
                        largest_u);
            [encoder setBytes:sentinel_ptr length:sentinel_size atIndex:7];
            [encoder dispatchThreadgroups:MTLSizeMake(slices_u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }
        });
      }
      return {values, indices};
    }
  }

  if (!sorted && k == dim_size) {
    // Full slice is already sorted by construction; the flag only affects
    // the ordering guarantee of the returned values.
    sorted = true;
  }
  auto [values, indices] = ops::sort(self, dim, /*descending=*/largest);
  return {take_front(values, dim, k), take_front(indices, dim, k)};
}

// GPU-composed nucleus/top-k sampling:
//   1. logits /= temperature, softmax
//   2. top_k threshold masking (keep values >= k-th largest)
//   3. top_p nucleus filtering on the sorted distribution + renormalize
//   4. cumulative distribution, then binary-search each row's uniform draw
//      with the searchsorted shader and gather the original token ids.
Tensor sample_kernel(const Tensor& logits, double temperature, int64_t top_k,
                     double top_p, int64_t impl) {
  (void)impl;
  if (temperature <= 0) {
    TP_THROW(RuntimeError, "sample: temperature must be > 0");
  }
  if (top_p <= 0 || top_p > 1.0) {
    TP_THROW(RuntimeError, "sample: top_p must be in (0, 1]");
  }
  if (logits.dim() != 2) {
    TP_THROW(RuntimeError, "sample: logits must be 2D [batch, vocab]");
  }
  const int64_t rows = logits.size(0);
  const int64_t cols = logits.size(1);
  if (cols == 0) {
    TP_THROW(RuntimeError, "sample: vocab size must be > 0");
  }

  Tensor input = logits.is_contiguous() ? logits : logits.contiguous();
  if (input.dtype() != DType::Float32) {
    input = input.to(DType::Float32);
  }
  if (rows == 0) {
    return Tensor::empty({0}, DType::Int64, input.device());
  }

  // 1. Temperature-scaled probabilities.
  Tensor scaled = ops::div(input, Scalar(temperature));
  Tensor probs = ops::softmax(scaled, -1, DType::Undefined);

  // 2. top-k threshold masking on the raw logits (before softmax is already
  //    applied, so threshold on probabilities is equivalent for ranking).
  if (top_k > 0 && top_k < cols) {
    auto [sorted_vals, sorted_idx] = ops::sort(probs, -1, /*descending=*/true);
    Tensor kth = take_front(sorted_vals, -1, top_k);
    kth = ops::slice(kth, -1, top_k - 1, top_k, 1);  // [rows, 1]
    probs = ops::where(ops::ge(probs, kth), probs, Tensor::full(
        static_cast<std::vector<int64_t>>(probs.shape()), 0.0, DType::Float32,
        probs.device()));
    (void)sorted_idx;
  }

  // 3. Nucleus filtering on the sorted probabilities.
  if (top_p < 1.0) {
    auto [sorted_probs, sorted_idx] = ops::sort(probs, -1, /*descending=*/true);
    Tensor csum = ops::cumsum(sorted_probs, -1);
    // Keep the smallest set whose cumulative mass reaches top_p.
    Tensor keep = ops::le(ops::sub(csum, sorted_probs), Scalar(top_p));
    Tensor filtered = ops::where(keep, sorted_probs, Tensor::full(
        static_cast<std::vector<int64_t>>(sorted_probs.shape()), 0.0,
        DType::Float32, sorted_probs.device()));
    Tensor total = ops::sum(filtered, std::vector<int64_t>{-1},
                            /*keepdim=*/true);
    Tensor renorm = ops::div(filtered, total);
    Tensor cdf = ops::cumsum(renorm, -1);

    // 4. Sample each row with a uniform draw.
    Tensor u = ops::rand({rows, 1}, DType::Float32, input.device());
    Tensor pos = ops::searchsorted(cdf, u, /*out_int32=*/false,
                                 /*right=*/true);
    pos = ops::squeeze(pos, -1);  // [rows]
    Tensor pos_2d = ops::unsqueeze(pos, -1);  // [rows, 1]
    Tensor token_sorted = ops::gather(sorted_idx, -1, pos_2d);  // [rows, 1]
    return ops::squeeze(token_sorted, -1);
  }

  // No nucleus filtering: sample directly from the full distribution.
  Tensor cdf = ops::cumsum(probs, -1);
  Tensor u = ops::rand({rows, 1}, DType::Float32, input.device());
  Tensor pos = ops::searchsorted(cdf, u, /*out_int32=*/false, /*right=*/true);
  pos = ops::squeeze(pos, -1);
  Tensor pos_2d = ops::unsqueeze(pos, -1);
  return ops::squeeze(pos_2d, -1);  // token id == position in unsorted cdf
}

// multinomial: replacement=True samples via inverse-CDF (cumsum + random +
// searchsorted); replacement=False uses the Gumbel-top-k trick (add Gumbel
// noise to log probabilities, take top-k).  Both paths stay on the GPU.
Tensor multinomial_kernel(const Tensor& self, int64_t num_samples,
                          bool replacement,
                          std::optional<Generator> generator) {
  (void)generator;
  if (num_samples < 0) {
    TP_THROW(RuntimeError, "multinomial: num_samples must be >= 0");
  }
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "multinomial: tensor must be on the MPS device");
  }
  if (self.dim() != 1 && self.dim() != 2) {
    TP_THROW(RuntimeError, "multinomial: input must be 1D or 2D");
  }
  const bool is_1d = self.dim() == 1;
  const int64_t rows = is_1d ? 1 : self.size(0);
  const int64_t cols = is_1d ? self.numel() : self.size(1);
  if (cols == 0 && num_samples > 0) {
    TP_THROW(RuntimeError, "multinomial: input must have at least one category");
  }
  const std::vector<int64_t> out_shape =
      is_1d ? std::vector<int64_t>{num_samples}
            : std::vector<int64_t>{rows, num_samples};
  if (num_samples == 0) {
    return Tensor::empty(out_shape, DType::Int64, self.device());
  }

  Tensor probs =
      self.dtype() == DType::Float32 ? self : self.to(DType::Float32);

  if (replacement) {
    // Unnormalized CDF, sampled with u in [0, total); searchsorted gives the
    // category index, clamped to [0, cols-1].
    Tensor cdf = ops::cumsum(probs, -1, DType::Float32);
    Tensor totals = ops::unsqueeze(ops::select(cdf, -1, cols - 1), -1);
    Tensor uniform =
        ops::mul(ops::rand(out_shape, DType::Float32, self.device()), totals);
    Tensor indices = ops::searchsorted(cdf, uniform, false, true,
                                       std::nullopt, std::nullopt);
    return ops::clamp(indices, Scalar(0), Scalar(cols - 1));
  }

  // Without replacement: Gumbel-top-k on log probabilities.  Zero-probability
  // categories get -inf scores and are naturally avoided.
  Tensor u = ops::clamp_min(ops::rand({rows, cols}, DType::Float32,
                                       self.device()),
                            Scalar(1e-9f));
  Tensor gumbel = ops::neg(ops::log(ops::neg(ops::log(u))));
  Tensor scores = ops::add(ops::log(probs), gumbel);
  auto top = ops::topk(scores, num_samples, -1, true, true);
  // topk returns [rows, num_samples]; flatten the leading singleton back to
  // the 1-D [num_samples] shape expected for a 1-D input.
  Tensor indices = std::get<1>(top);
  if (is_1d) {
    indices = ops::reshape(indices, {num_samples});
  }
  return indices;
}

// kthvalue: ascending GPU sort + native run-start binary search so equal values
// and NaNs return the smallest original index with exact tie-breaking.
std::tuple<Tensor, Tensor> kthvalue_kernel(const Tensor& self, int64_t k,
                                           int64_t dim, bool keepdim) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "kthvalue: tensor must be on the MPS device");
  }
  const int64_t nd = self.dim();
  if (nd == 0) {
    if (dim != 0 && dim != -1) {
      TP_THROW(IndexError,
               "Dimension out of range for scalar kthvalue input: ", dim);
    }
    if (k != 1) {
      TP_THROW(RuntimeError,
               "kthvalue(): selected number k out of range for dim 0");
    }
    Tensor values = self.clone();
    Tensor indices = Tensor::zeros({}, DType::Int64, self.device());
    return {values, indices};
  }
  dim = wrap_dim(dim, nd);
  const int64_t d_size = self.size(dim);
  if (k < 1 || k > d_size) {
    TP_THROW(RuntimeError,
             "kthvalue(): selected number k out of range for dim ", dim);
  }
  std::vector<int64_t> out_shape =
      static_cast<std::vector<int64_t>>(self.shape());
  if (keepdim) {
    out_shape[static_cast<size_t>(dim)] = 1;
  } else {
    out_shape.erase(out_shape.begin() + dim);
  }
  if (self.numel() == 0) {
    return {Tensor::empty(out_shape, self.dtype(), self.device()),
            Tensor::empty(out_shape, DType::Int64, self.device())};
  }

  const bool is_bool = (self.dtype() == DType::Bool);
  Tensor work = is_bool ? self.to(DType::UInt8) : self;
  std::tuple<Tensor, Tensor> sorted_pair =
      ops::sort(work, dim, /*descending=*/false);
  Tensor sorted_vals = materializeForGraph(std::get<0>(sorted_pair));
  Tensor sorted_idx = materializeForGraph(std::get<1>(sorted_pair));

  int64_t outer = 1;
  int64_t inner = 1;
  for (int64_t i = 0; i < dim; ++i) outer *= work.size(i);
  for (int64_t i = dim + 1; i < nd; ++i) inner *= work.size(i);
  const int64_t n_slices = outer * inner;

  Tensor values_out = Tensor::empty(out_shape, work.dtype(), self.device());
  Tensor indices_out = Tensor::empty(out_shape, DType::Int64, self.device());
  const uint64_t n_slices_u = static_cast<uint64_t>(n_slices);
  const uint64_t d_size_u = static_cast<uint64_t>(d_size);
  const uint64_t inner_u = static_cast<uint64_t>(inner);
  const uint64_t k_u = static_cast<uint64_t>(k);

  const std::string kernel =
      "kthvalue_from_sorted_" + scalarToMetalTypeString(work.dtype());
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, sorted_vals, sorted_idx, values_out, indices_out,
                  n_slices_u, d_size_u, inner_u, k_u);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(n_slices));
    }
  });
  if (is_bool) {
    values_out = values_out.to(DType::Bool);
  }
  return {values_out, indices_out};
}

TENSORPLAY_LIBRARY_IMPL(MPS, TopKSamplingKernels) {
  m.impl("topk", topk_kernel);
  m.impl("sample", sample_kernel);
  m.impl("multinomial", multinomial_kernel);
  m.impl("kthvalue", kthvalue_kernel);
}

} // namespace mps
} // namespace tensorplay