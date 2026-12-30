#include "Dispatcher.h"
#include "Exception.h"
#include "GradMode.h"
#include "MemoryFormat.h"
#include "Scalar.h"
#include "Tensor.h"

#include "backend/mps/MPSAllocator.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSStream.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"

#include <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tensorplay/ops/TPXOpsGenerated.h"

namespace tensorplay {
namespace mps {

namespace {

constexpr uint32_t kForeachBatchMaxTensors = 64u;
constexpr uint32_t kForeachBatchMaxTGs = 256u;
constexpr int64_t kForeachBatchChunkSize = 32768;

// Exact ABI match with ForeachOps.metal (2864 bytes).
struct ForeachBatchMetaHost {
  uint64_t numels[kForeachBatchMaxTensors];
  uint32_t tg_to_chunk[kForeachBatchMaxTGs];
  uint16_t tg_to_tensor[kForeachBatchMaxTGs];
  float scalars[kForeachBatchMaxTensors];
  float aux_scalars[kForeachBatchMaxTensors];
  uint32_t global_idx[kForeachBatchMaxTensors];
  uint64_t aligned_mask;
  uint32_t op_code;
  uint32_t flags;
  float param0;
  float param1;
  float param2;
  float param3;
  float param4;
  uint32_t tg_base_offset;
  int64_t scalar_stride;
};
static_assert(sizeof(ForeachBatchMetaHost) == 2864,
              "ForeachBatchMetaHost layout must match ForeachOps.metal");

// Exact ABI match with ForeachOps.metal (520 bytes).
struct ForeachReduceFinalizeMetaHost {
  uint32_t starts[kForeachBatchMaxTensors];
  uint32_t ends[kForeachBatchMaxTensors];
  uint32_t op_code;
  uint32_t out_base;
};
static_assert(sizeof(ForeachReduceFinalizeMetaHost) == 520,
              "ForeachReduceFinalizeMetaHost layout must match ForeachOps.metal");

struct ForeachNoGradGuard {
  bool prev;
  ForeachNoGradGuard() : prev(GradMode::is_enabled()) {
    GradMode::set_enabled(false);
  }
  ~ForeachNoGradGuard() {
    GradMode::set_enabled(prev);
  }
};

id<MTLComputePipelineState> get_cached_foreach_pso(const std::string& kernel) {
  thread_local std::unordered_map<std::string, id<MTLComputePipelineState>> cache;
  auto it = cache.find(kernel);
  if (it != cache.end()) {
    return it->second;
  }
  id<MTLComputePipelineState> pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  cache.emplace(kernel, pso);
  return pso;
}

std::pair<id<MTLBuffer>, NSUInteger> foreach_mtl_buf_and_offset(const Tensor& t) {
  const NSUInteger byte_offset =
      static_cast<NSUInteger>(t.storage_offset()) *
      static_cast<NSUInteger>(t.itemsize());
  void* buf = getMTLBufferFromPointer(t.impl()->storage().data());
  if (!buf && byte_offset == 0) {
    buf = getMTLBufferFromPointer(t.data_ptr());
  }
  if (!buf) {
    TP_THROW(RuntimeError,
             "MPS tensor storage is not managed by the MPS allocator");
  }
  return {(__bridge id<MTLBuffer>)buf, byte_offset};
}

bool is_mps_float_dtype(DType dt) {
  return dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16;
}

bool is_real_scalar(const Scalar& s) {
  return !s.isComplex();
}

bool all_real_scalars(const std::vector<Scalar>& scalars) {
  for (const Scalar& s : scalars) {
    if (s.isComplex()) {
      return false;
    }
  }
  return true;
}

void check_scalar_tensor_0d(const Tensor& other, const char* op) {
  TP_CHECK_VALUE(other.defined() && other.dim() == 0 && other.numel() == 1,
                 op, ": scalar tensor expected to be 0 dim with 1 element");
}

void check_equal_len(size_t a, size_t b, const char* op) {
  if (a != b) {
    TP_THROW(ValueError, op, ": tensor/scalar list arguments must have the same length");
  }
}

void check_equal_len3(size_t a, size_t b, size_t c, const char* op) {
  if (a != b || a != c) {
    TP_THROW(ValueError, op, ": ternary tensor list arguments must have the same length");
  }
}

Scalar read_cpu_scalar(const Tensor& t, const char* op) {
  switch (t.dtype()) {
    case DType::Float32:
      return Scalar(static_cast<double>(*t.data_ptr<float>()));
    case DType::Float64:
      return Scalar(*t.data_ptr<double>());
    case DType::Float16:
      return Scalar(static_cast<double>(static_cast<float>(*t.data_ptr<Half>())));
    case DType::BFloat16:
      return Scalar(static_cast<double>(static_cast<float>(*t.data_ptr<BFloat16>())));
    case DType::Int64:
      return Scalar(*t.data_ptr<int64_t>());
    case DType::Int32:
      return Scalar(static_cast<int64_t>(*t.data_ptr<int32_t>()));
    case DType::Int16:
      return Scalar(static_cast<int64_t>(*t.data_ptr<int16_t>()));
    case DType::Int8:
      return Scalar(static_cast<int64_t>(*t.data_ptr<int8_t>()));
    case DType::UInt8:
      return Scalar(static_cast<int64_t>(*t.data_ptr<uint8_t>()));
    case DType::Bool:
      return Scalar(*t.data_ptr<bool>());
    default:
      TP_THROW(RuntimeError, op, ": unsupported scalar tensor dtype");
  }
}

double read_cpu_scalar_double(const Tensor& t, const char* op) {
  return read_cpu_scalar(t, op).toDouble();
}

// Reads a 0-D or 1-D tensor (on CPU or MPS unified memory) into host Scalars
// without allocating a CPU copy. Used only on fallback paths when the inputs
// cannot take the zero-sync GPU fast path.
std::vector<Scalar> read_ternary_scalars_host(const Tensor& scalars,
                                              size_t count,
                                              const char* op) {
  if (!scalars.defined()) {
    TP_THROW(ValueError, op, ": scalars tensor must be defined");
  }
  const bool is_0d = (scalars.dim() == 0 && scalars.numel() == 1);
  const bool is_1d =
      (scalars.dim() == 1 && static_cast<size_t>(scalars.size(0)) == count);
  if (!is_0d && !is_1d) {
    TP_THROW(ValueError,
             op, ": scalars tensor must be 0-D or 1-D matching input list length");
  }
  Tensor s_contig = scalars.is_contiguous() ? scalars : scalars.contiguous();
  if (s_contig.device().is_mps()) {
    s_contig = materializeForGraph(s_contig);
    synchronizeHostAccess();
  }
  auto read_at = [&](int64_t idx) -> Scalar {
    const int64_t off = is_0d ? 0 : idx;
    switch (s_contig.dtype()) {
      case DType::Float32:
        return Scalar(static_cast<double>(s_contig.data_ptr<float>()[off]));
      case DType::Float64:
        return Scalar(s_contig.data_ptr<double>()[off]);
      case DType::Float16:
        return Scalar(static_cast<double>(
            static_cast<float>(s_contig.data_ptr<Half>()[off])));
      case DType::BFloat16:
        return Scalar(static_cast<double>(
            static_cast<float>(s_contig.data_ptr<BFloat16>()[off])));
      case DType::Int64:
        return Scalar(s_contig.data_ptr<int64_t>()[off]);
      case DType::Int32:
        return Scalar(static_cast<int64_t>(s_contig.data_ptr<int32_t>()[off]));
      case DType::Int16:
        return Scalar(static_cast<int64_t>(s_contig.data_ptr<int16_t>()[off]));
      case DType::Int8:
        return Scalar(static_cast<int64_t>(s_contig.data_ptr<int8_t>()[off]));
      case DType::UInt8:
        return Scalar(static_cast<int64_t>(s_contig.data_ptr<uint8_t>()[off]));
      case DType::Bool:
        return Scalar(s_contig.data_ptr<bool>()[off]);
      default:
        TP_THROW(RuntimeError, op, ": unsupported scalars tensor dtype");
    }
  };
  std::vector<Scalar> vals;
  vals.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    vals.push_back(read_at(static_cast<int64_t>(i)));
  }
  return vals;
}

bool eligible_float_list(const std::vector<Tensor>& xs, DType& out_dt) {
  if (xs.empty()) {
    return false;
  }
  const Tensor& ref = xs[0];
  if (!ref.defined() || ref.is_sparse() || !ref.device().is_mps() ||
      !ref.is_contiguous() || !is_mps_float_dtype(ref.dtype())) {
    return false;
  }
  const Device dev = ref.device();
  const DType dt = ref.dtype();
  for (size_t i = 1; i < xs.size(); ++i) {
    const Tensor& t = xs[i];
    if (!t.defined() || t.is_sparse() || t.device() != dev ||
        t.dtype() != dt || !t.is_contiguous()) {
      return false;
    }
  }
  out_dt = dt;
  return true;
}

bool eligible_raw_copy_list(const std::vector<Tensor>& xs, DType& out_dt) {
  if (xs.empty()) {
    return false;
  }
  const Tensor& ref = xs[0];
  if (!ref.defined() || ref.is_sparse() || !ref.device().is_mps() ||
      !ref.is_contiguous()) {
    return false;
  }
  const DType dt = ref.dtype();
  if (!is_mps_float_dtype(dt) && dt != DType::Int32 && dt != DType::Int64) {
    return false;
  }
  const Device dev = ref.device();
  for (size_t i = 1; i < xs.size(); ++i) {
    const Tensor& t = xs[i];
    if (!t.defined() || t.is_sparse() || t.device() != dev ||
        t.dtype() != dt || !t.is_contiguous()) {
      return false;
    }
  }
  out_dt = dt;
  return true;
}

bool eligible_float_pair(const std::vector<Tensor>& a,
                         const std::vector<Tensor>& b,
                         DType& out_dt) {
  if (a.size() != b.size() || !eligible_float_list(a, out_dt)) {
    return false;
  }
  const Device dev = a[0].device();
  for (size_t i = 0; i < a.size(); ++i) {
    const Tensor& t = b[i];
    if (!t.defined() || t.is_sparse() || t.device() != dev ||
        t.dtype() != out_dt || !t.is_contiguous() || t.shape() != a[i].shape()) {
      return false;
    }
  }
  return true;
}

bool eligible_float_ternary(const std::vector<Tensor>& a,
                            const std::vector<Tensor>& b,
                            const std::vector<Tensor>& c,
                            DType& out_dt) {
  return eligible_float_pair(a, b, out_dt) && eligible_float_pair(a, c, out_dt);
}

std::vector<Tensor> alloc_contiguous_like(const std::vector<Tensor>& xs) {
  std::vector<Tensor> out;
  out.reserve(xs.size());
  for (const Tensor& t : xs) {
    out.push_back(Tensor::empty(t.shape(), t.dtype(), t.device()));
  }
  return out;
}

// Generic zero-allocation multi-tensor batched encoder supporting Depth 1..5,
// up to 64 tensors and 256 threadgroups per Metal dispatch.
template <size_t Depth, typename BindExtraFn>
void encode_foreach_batches(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    const std::array<const std::vector<Tensor>*, Depth>& lists,
    const std::array<MTLResourceUsage, Depth>& usages,
    const ForeachBatchMetaHost& base_meta,
    const std::vector<float>* per_tensor_scalars,
    const std::vector<float>* per_tensor_aux,
    uint32_t desired_tptg,
    BindExtraFn&& bind_extra) {
  const size_t n = lists[0]->size();
  if (n == 0) {
    return;
  }
  [enc setComputePipelineState:pso];
  const uint32_t max_tptg =
      static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]);
  const MTLSize tg_size =
      MTLSizeMake(std::min<uint32_t>(max_tptg, desired_tptg), 1, 1);

  constexpr size_t kTableSlots = Depth * kForeachBatchMaxTensors;
  GpuAddressTable<kTableSlots> addr_table(enc);

  ForeachBatchMetaHost meta = base_meta;
  uint32_t tensor_loc = 0u;
  uint32_t tg_loc = 0u;
  uint32_t tg_base = base_meta.tg_base_offset;

  auto bind_slot = [&](size_t tensor_idx, uint32_t slot) {
    bool all_aligned16 = true;
    for (size_t d = 0; d < Depth; ++d) {
      const auto bo = foreach_mtl_buf_and_offset((*lists[d])[tensor_idx]);
      if ((bo.second & 15u) != 0u) {
        all_aligned16 = false;
      }
      addr_table.bind(
          d * kForeachBatchMaxTensors + static_cast<size_t>(slot),
          bo.first,
          static_cast<uint64_t>(bo.second),
          usages[d]);
    }
    if (all_aligned16) {
      meta.aligned_mask |= (1ULL << slot);
    }
    meta.numels[slot] = static_cast<uint64_t>((*lists[0])[tensor_idx].numel());
    meta.global_idx[slot] = static_cast<uint32_t>(tensor_idx);
    if (per_tensor_scalars != nullptr) {
      meta.scalars[slot] = (*per_tensor_scalars)[tensor_idx];
    }
    if (per_tensor_aux != nullptr) {
      meta.aux_scalars[slot] = (*per_tensor_aux)[tensor_idx];
    }
  };

  auto flush_batch = [&]() {
    meta.tg_base_offset = tg_base;
    addr_table.bindToEncoder(0, kTableSlots);
    [enc setBytes:&meta length:sizeof(meta) atIndex:1];
    bind_extra(enc);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(tg_loc), 1, 1)
        threadsPerThreadgroup:tg_size];
    tg_base += tg_loc;
  };

  auto reset_batch = [&]() {
    tg_loc = 0u;
    addr_table.clear();
    meta.aligned_mask = 0ULL;
  };

  for (size_t i = 0; i < n; ++i) {
    const int64_t numel = (*lists[0])[i].numel();
    if (numel == 0) {
      continue;
    }
    bind_slot(i, tensor_loc);
    tensor_loc++;

    const int64_t chunks =
        (numel + kForeachBatchChunkSize - 1) / kForeachBatchChunkSize;
    for (int64_t chunk = 0; chunk < chunks; ++chunk) {
      meta.tg_to_tensor[tg_loc] = static_cast<uint16_t>(tensor_loc - 1u);
      meta.tg_to_chunk[tg_loc] = static_cast<uint32_t>(chunk);
      tg_loc++;

      const bool tensor_full =
          (tensor_loc == kForeachBatchMaxTensors) && (chunk == chunks - 1);
      const bool blocks_full = (tg_loc == kForeachBatchMaxTGs);
      if (tensor_full || blocks_full) {
        flush_batch();
        reset_batch();
        if (chunk == chunks - 1) {
          tensor_loc = 0u;
        } else {
          bind_slot(i, 0u);
          tensor_loc = 1u;
        }
      }
    }
  }
  if (tg_loc != 0u) {
    flush_batch();
  }
}

std::vector<float> scalars_to_f32(const std::vector<Scalar>& scalars) {
  std::vector<float> out;
  out.reserve(scalars.size());
  for (const Scalar& s : scalars) {
    out.push_back(static_cast<float>(s.toDouble()));
  }
  return out;
}

// ---------------------------------------------------------------------------
// Generic Multi-Tensor Launchers (Unary, Scalar, DevScalar, Binary, Ternary)
// ---------------------------------------------------------------------------

bool launch_foreach_unary_inplace(std::vector<Tensor>& self, uint32_t op_code) {
  DType dt = DType::Undefined;
  if (!eligible_float_list(self, dt)) {
    return false;
  }
  id<MTLComputePipelineState> pso = get_cached_foreach_pso(
      "tp_foreach_unary_inplace_" + scalarToMetalTypeString(dt));
  ForeachBatchMetaHost meta;
  std::memset(&meta, 0, sizeof(meta));
  meta.op_code = op_code;

  const std::array<const std::vector<Tensor>*, 1> lists{&self};
  const std::array<MTLResourceUsage, 1> usages{
      MTLResourceUsageRead | MTLResourceUsageWrite};

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      encode_foreach_batches<1>(
          enc, pso, lists, usages, meta, nullptr, nullptr, 512u,
          [](id<MTLComputeCommandEncoder>) {});
    }
  });
  return true;
}

bool launch_foreach_unary_out(const std::vector<Tensor>& self,
                              uint32_t op_code,
                              std::vector<Tensor>& out) {
  DType dt = DType::Undefined;
  if (!eligible_float_list(self, dt)) {
    return false;
  }
  out = alloc_contiguous_like(self);
  id<MTLComputePipelineState> pso = get_cached_foreach_pso(
      "tp_foreach_unary_out_" + scalarToMetalTypeString(dt));
  ForeachBatchMetaHost meta;
  std::memset(&meta, 0, sizeof(meta));
  meta.op_code = op_code;

  const std::array<const std::vector<Tensor>*, 2> lists{&self, &out};
  const std::array<MTLResourceUsage, 2> usages{
      MTLResourceUsageRead, MTLResourceUsageWrite};

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      encode_foreach_batches<2>(
          enc, pso, lists, usages, meta, nullptr, nullptr, 512u,
          [](id<MTLComputeCommandEncoder>) {});
    }
  });
  return true;
}

bool launch_foreach_scalar_inplace(std::vector<Tensor>& self,
                                   uint32_t op_code,
                                   const Scalar& scalar) {
  DType dt = DType::Undefined;
  if (!is_real_scalar(scalar) || !eligible_float_list(self, dt)) {
    return false;
  }
  id<MTLComputePipelineState> pso = get_cached_foreach_pso(
      "tp_foreach_scalar_inplace_" + scalarToMetalTypeString(dt));
  ForeachBatchMetaHost meta;
  std::memset(&meta, 0, sizeof(meta));
  meta.op_code = op_code;
  meta.flags = 0u;
  meta.param0 = static_cast<float>(scalar.toDouble());

  const std::array<const std::vector<Tensor>*, 1> lists{&self};
  const std::array<MTLResourceUsage, 1> usages{
      MTLResourceUsageRead | MTLResourceUsageWrite};

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      encode_foreach_batches<1>(
          enc, pso, lists, usages, meta, nullptr, nullptr, 512u,
          [](id<MTLComputeCommandEncoder>) {});
    }
  });
  return true;
}

bool launch_foreach_scalar_out(const std::vector<Tensor>& self,
                               uint32_t op_code,
                               const Scalar& scalar,
                               std::vector<Tensor>& out) {
  DType dt = DType::Undefined;
  if (!is_real_scalar(scalar) || !eligible_float_list(self, dt)) {
    return false;
  }
  out = alloc_contiguous_like(self);
  id<MTLComputePipelineState> pso = get_cached_foreach_pso(
      "tp_foreach_scalar_out_" + scalarToMetalTypeString(dt));
  ForeachBatchMetaHost meta;
  std::memset(&meta, 0, sizeof(meta));
  meta.op_code = op_code;
  meta.flags = 0u;
  meta.param0 = static_cast<float>(scalar.toDouble());

  const std::array<const std::vector<Tensor>*, 2> lists{&self, &out};
  const std::array<MTLResourceUsage, 2> usages{
      MTLResourceUsageRead, MTLResourceUsageWrite};

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      encode_foreach_batches<2>(
          enc, pso, lists, usages, meta, nullptr, nullptr, 512u,
          [](id<MTLComputeCommandEncoder>) {});
    }
  });
  return true;
}

bool launch_foreach_scalar_list_inplace(std::vector<Tensor>& self,
                                        uint32_t op_code,
                                        const std::vector<Scalar>& scalars) {
  DType dt = DType::Undefined;
  if (!all_real_scalars(scalars) || !eligible_float_list(self, dt)) {
    return false;
  }
  const std::vector<float> vals = scalars_to_f32(scalars);
  id<MTLComputePipelineState> pso = get_cached_foreach_pso(
      "tp_foreach_scalar_inplace_" + scalarToMetalTypeString(dt));
  ForeachBatchMetaHost meta;
  std::memset(&meta, 0, sizeof(meta));
  meta.op_code = op_code;
  meta.flags = 1u;

  const std::array<const std::vector<Tensor>*, 1> lists{&self};
  const std::array<MTLResourceUsage, 1> usages{
      MTLResourceUsageRead | MTLResourceUsageWrite};

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      encode_foreach_batches<1>(
          enc, pso, lists, usages, meta, &vals, nullptr, 512u,
          [](id<MTLComputeCommandEncoder>) {});
    }
  });
  return true;
}

bool launch_foreach_scalar_list_out(const std::vector<Tensor>& self,
                                    uint32_t op_code,
                                    const std::vector<Scalar>& scalars,
                                    std::vector<Tensor>& out) {
  DType dt = DType::Undefined;
  if (!all_real_scalars(scalars) || !eligible_float_list(self, dt)) {
    return false;
  }
  out = alloc_contiguous_like(self);
  const std::vector<float> vals = scalars_to_f32(scalars);
  id<MTLComputePipelineState> pso = get_cached_foreach_pso(
      "tp_foreach_scalar_out_" + scalarToMetalTypeString(dt));
  ForeachBatchMetaHost meta;
  std::memset(&meta, 0, sizeof(meta));
  meta.op_code = op_code;
  meta.flags = 1u;

  const std::array<const std::vector<Tensor>*, 2> lists{&self, &out};
  const std::array<MTLResourceUsage, 2> usages{
      MTLResourceUsageRead, MTLResourceUsageWrite};

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      encode_foreach_batches<2>(
          enc, pso, lists, usages, meta, &vals, nullptr, 512u,
          [](id<MTLComputeCommandEncoder>) {});
    }
  });
  return true;
}

bool launch_foreach_dev_scalar_inplace(std::vector<Tensor>& self,
                                       uint32_t op_code,
                                       const Tensor& other,
                                       const Scalar& alpha,
                                       const char* op_name) {
  DType dt = DType::Undefined;
  if (!is_real_scalar(alpha) || !eligible_float_list(self, dt)) {
    return false;
  }
  if (other.device().is_cpu()) {
    const double raw = read_cpu_scalar_double(other, op_name);
    const double eff = (op_code <= 1u) ? (raw * alpha.toDouble()) : raw;
    return launch_foreach_scalar_inplace(self, op_code, Scalar(eff));
  }
  if (!other.device().is_mps() || other.is_sparse() ||
      other.dtype() == DType::ComplexFloat ||
      other.dtype() == DType::ComplexDouble ||
      other.dtype() == DType::Float64) {
    return false;
  }
  Tensor s_f32 = (other.dtype() == DType::Float32)
                     ? materializeForGraph(other)
                     : materializeForGraph(other.to(DType::Float32));
  const auto s_bo = foreach_mtl_buf_and_offset(s_f32);
  id<MTLBuffer> s_buf = s_bo.first;
  const NSUInteger s_off = s_bo.second;

  id<MTLComputePipelineState> pso = get_cached_foreach_pso(
      "tp_foreach_dev_scalar_inplace_" + scalarToMetalTypeString(dt));
  ForeachBatchMetaHost meta;
  std::memset(&meta, 0, sizeof(meta));
  meta.op_code = op_code;
  meta.param0 = static_cast<float>(alpha.toDouble());

  const std::array<const std::vector<Tensor>*, 1> lists{&self};
  const std::array<MTLResourceUsage, 1> usages{
      MTLResourceUsageRead | MTLResourceUsageWrite};

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      encode_foreach_batches<1>(
          enc, pso, lists, usages, meta, nullptr, nullptr, 512u,
          [&](id<MTLComputeCommandEncoder> ce) {
            [ce setBuffer:s_buf offset:s_off atIndex:2];
          });
    }
  });
  return true;
}

bool launch_foreach_dev_scalar_out(const std::vector<Tensor>& self,
                                   uint32_t op_code,
                                   const Tensor& other,
                                   const Scalar& alpha,
                                   const char* op_name,
                                   std::vector<Tensor>& out) {
  DType dt = DType::Undefined;
  if (!is_real_scalar(alpha) || !eligible_float_list(self, dt)) {
    return false;
  }
  if (other.device().is_cpu()) {
    const double raw = read_cpu_scalar_double(other, op_name);
    const double eff = (op_code <= 1u) ? (raw * alpha.toDouble()) : raw;
    return launch_foreach_scalar_out(self, op_code, Scalar(eff), out);
  }
  if (!other.device().is_mps() || other.is_sparse() ||
      other.dtype() == DType::ComplexFloat ||
      other.dtype() == DType::ComplexDouble ||
      other.dtype() == DType::Float64) {
    return false;
  }
  Tensor s_f32 = (other.dtype() == DType::Float32)
                     ? materializeForGraph(other)
                     : materializeForGraph(other.to(DType::Float32));
  out = alloc_contiguous_like(self);
  const auto s_bo = foreach_mtl_buf_and_offset(s_f32);
  id<MTLBuffer> s_buf = s_bo.first;
  const NSUInteger s_off = s_bo.second;

  id<MTLComputePipelineState> pso = get_cached_foreach_pso(
      "tp_foreach_dev_scalar_out_" + scalarToMetalTypeString(dt));
  ForeachBatchMetaHost meta;
  std::memset(&meta, 0, sizeof(meta));
  meta.op_code = op_code;
  meta.param0 = static_cast<float>(alpha.toDouble());

  const std::array<const std::vector<Tensor>*, 2> lists{&self, &out};
  const std::array<MTLResourceUsage, 2> usages{
      MTLResourceUsageRead, MTLResourceUsageWrite};

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      encode_foreach_batches<2>(
          enc, pso, lists, usages, meta, nullptr, nullptr, 512u,
          [&](id<MTLComputeCommandEncoder> ce) {
            [ce setBuffer:s_buf offset:s_off atIndex:2];
          });
    }
  });
  return true;
}

bool launch_foreach_binary_inplace(std::vector<Tensor>& self,
                                   const std::vector<Tensor>& other,
                                   uint32_t op_code,
                                   const Scalar& param_scalar,
                                   const std::vector<Scalar>* scalar_list) {
  DType dt = DType::Undefined;
  if (!eligible_float_pair(self, other, dt)) {
    return false;
  }
  if (scalar_list != nullptr) {
    if (!all_real_scalars(*scalar_list)) {
      return false;
    }
  } else if (!is_real_scalar(param_scalar)) {
    return false;
  }
  std::vector<float> vals;
  if (scalar_list != nullptr) {
    vals = scalars_to_f32(*scalar_list);
  }
  id<MTLComputePipelineState> pso = get_cached_foreach_pso(
      "tp_foreach_binary_inplace_" + scalarToMetalTypeString(dt));
  ForeachBatchMetaHost meta;
  std::memset(&meta, 0, sizeof(meta));
  meta.op_code = op_code;
  meta.flags = (scalar_list != nullptr) ? 1u : 0u;
  meta.param0 =
      (scalar_list != nullptr) ? 0.0f : static_cast<float>(param_scalar.toDouble());

  const std::array<const std::vector<Tensor>*, 2> lists{&self, &other};
  const std::array<MTLResourceUsage, 2> usages{
      MTLResourceUsageRead | MTLResourceUsageWrite, MTLResourceUsageRead};

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      encode_foreach_batches<2>(
          enc, pso, lists, usages, meta,
          scalar_list != nullptr ? &vals : nullptr, nullptr, 512u,
          [](id<MTLComputeCommandEncoder>) {});
    }
  });
  return true;
}

bool launch_foreach_binary_out(const std::vector<Tensor>& self,
                               const std::vector<Tensor>& other,
                               uint32_t op_code,
                               const Scalar& param_scalar,
                               const std::vector<Scalar>* scalar_list,
                               std::vector<Tensor>& out) {
  DType dt = DType::Undefined;
  if (!eligible_float_pair(self, other, dt)) {
    return false;
  }
  if (scalar_list != nullptr) {
    if (!all_real_scalars(*scalar_list)) {
      return false;
    }
  } else if (!is_real_scalar(param_scalar)) {
    return false;
  }
  out = alloc_contiguous_like(self);
  std::vector<float> vals;
  if (scalar_list != nullptr) {
    vals = scalars_to_f32(*scalar_list);
  }
  id<MTLComputePipelineState> pso = get_cached_foreach_pso(
      "tp_foreach_binary_out_" + scalarToMetalTypeString(dt));
  ForeachBatchMetaHost meta;
  std::memset(&meta, 0, sizeof(meta));
  meta.op_code = op_code;
  meta.flags = (scalar_list != nullptr) ? 1u : 0u;
  meta.param0 =
      (scalar_list != nullptr) ? 0.0f : static_cast<float>(param_scalar.toDouble());

  const std::array<const std::vector<Tensor>*, 3> lists{&self, &other, &out};
  const std::array<MTLResourceUsage, 3> usages{
      MTLResourceUsageRead, MTLResourceUsageRead, MTLResourceUsageWrite};

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      encode_foreach_batches<3>(
          enc, pso, lists, usages, meta,
          scalar_list != nullptr ? &vals : nullptr, nullptr, 512u,
          [](id<MTLComputeCommandEncoder>) {});
    }
  });
  return true;
}

bool launch_foreach_ternary_inplace(std::vector<Tensor>& self,
                                    const std::vector<Tensor>& t1,
                                    const std::vector<Tensor>& t2,
                                    uint32_t op_code,
                                    uint32_t flags,
                                    float host_scalar,
                                    const std::vector<float>* scalar_list,
                                    const Tensor* dev_scalars_opt,
                                    int64_t scalar_stride) {
  DType dt = DType::Undefined;
  if (!eligible_float_ternary(self, t1, t2, dt)) {
    return false;
  }
  Tensor dev_f32;
  id<MTLBuffer> s_buf = nil;
  NSUInteger s_off = 0;
  if (flags == 2u) {
    if (dev_scalars_opt == nullptr || !dev_scalars_opt->defined() ||
        !dev_scalars_opt->device().is_mps() || dev_scalars_opt->is_sparse() ||
        dev_scalars_opt->dtype() == DType::ComplexFloat ||
        dev_scalars_opt->dtype() == DType::ComplexDouble ||
        dev_scalars_opt->dtype() == DType::Float64) {
      return false;
    }
    dev_f32 = (dev_scalars_opt->dtype() == DType::Float32)
                  ? materializeForGraph(*dev_scalars_opt)
                  : materializeForGraph(dev_scalars_opt->to(DType::Float32));
    const auto s_bo = foreach_mtl_buf_and_offset(dev_f32);
    s_buf = s_bo.first;
    s_off = s_bo.second;
  }
  id<MTLComputePipelineState> pso = get_cached_foreach_pso(
      "tp_foreach_ternary_inplace_" + scalarToMetalTypeString(dt));
  ForeachBatchMetaHost meta;
  std::memset(&meta, 0, sizeof(meta));
  meta.op_code = op_code;
  meta.flags = flags;
  meta.param0 = host_scalar;
  meta.scalar_stride = scalar_stride;

  const std::array<const std::vector<Tensor>*, 3> lists{&self, &t1, &t2};
  const std::array<MTLResourceUsage, 3> usages{
      MTLResourceUsageRead | MTLResourceUsageWrite,
      MTLResourceUsageRead,
      MTLResourceUsageRead};

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      encode_foreach_batches<3>(
          enc, pso, lists, usages, meta, scalar_list, nullptr, 512u,
          [&](id<MTLComputeCommandEncoder> ce) {
            [ce setBuffer:s_buf offset:s_off atIndex:2];
          });
    }
  });
  return true;
}

bool launch_foreach_ternary_out(const std::vector<Tensor>& self,
                                const std::vector<Tensor>& t1,
                                const std::vector<Tensor>& t2,
                                uint32_t op_code,
                                uint32_t flags,
                                float host_scalar,
                                const std::vector<float>* scalar_list,
                                const Tensor* dev_scalars_opt,
                                int64_t scalar_stride,
                                std::vector<Tensor>& out) {
  DType dt = DType::Undefined;
  if (!eligible_float_ternary(self, t1, t2, dt)) {
    return false;
  }
  Tensor dev_f32;
  id<MTLBuffer> s_buf = nil;
  NSUInteger s_off = 0;
  if (flags == 2u) {
    if (dev_scalars_opt == nullptr || !dev_scalars_opt->defined() ||
        !dev_scalars_opt->device().is_mps() || dev_scalars_opt->is_sparse() ||
        dev_scalars_opt->dtype() == DType::ComplexFloat ||
        dev_scalars_opt->dtype() == DType::ComplexDouble ||
        dev_scalars_opt->dtype() == DType::Float64) {
      return false;
    }
    dev_f32 = (dev_scalars_opt->dtype() == DType::Float32)
                  ? materializeForGraph(*dev_scalars_opt)
                  : materializeForGraph(dev_scalars_opt->to(DType::Float32));
    const auto s_bo = foreach_mtl_buf_and_offset(dev_f32);
    s_buf = s_bo.first;
    s_off = s_bo.second;
  }
  out = alloc_contiguous_like(self);
  id<MTLComputePipelineState> pso = get_cached_foreach_pso(
      "tp_foreach_ternary_out_" + scalarToMetalTypeString(dt));
  ForeachBatchMetaHost meta;
  std::memset(&meta, 0, sizeof(meta));
  meta.op_code = op_code;
  meta.flags = flags;
  meta.param0 = host_scalar;
  meta.scalar_stride = scalar_stride;

  const std::array<const std::vector<Tensor>*, 4> lists{&self, &t1, &t2, &out};
  const std::array<MTLResourceUsage, 4> usages{
      MTLResourceUsageRead,
      MTLResourceUsageRead,
      MTLResourceUsageRead,
      MTLResourceUsageWrite};

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      encode_foreach_batches<4>(
          enc, pso, lists, usages, meta, scalar_list, nullptr, 512u,
          [&](id<MTLComputeCommandEncoder> ce) {
            [ce setBuffer:s_buf offset:s_off atIndex:2];
          });
    }
  });
  return true;
}

// ---------------------------------------------------------------------------
// Group A: Multi-Tensor Optimizer Ops (_foreach_sgd, _foreach_adam)
// ---------------------------------------------------------------------------

void validate_opt_lists(const std::vector<Tensor>& params,
                        const std::vector<Tensor>& grads,
                        const std::vector<Tensor>& state1,
                        const std::vector<Tensor>& state2,
                        const std::vector<Tensor>& state3,
                        bool req1,
                        bool req2,
                        bool req3,
                        const char* op) {
  const size_t n = params.size();
  if (grads.size() != n ||
      ((req1 || !state1.empty()) && state1.size() != n) ||
      ((req2 || !state2.empty()) && state2.size() != n) ||
      ((req3 || !state3.empty()) && state3.size() != n)) {
    TP_THROW(ValueError, op, ": tensor list sizes must match");
  }
  if (n == 0) {
    return;
  }
  const DType dt = params[0].dtype();
  const Device dev = params[0].device();
  if (!dev.is_mps() || !is_mps_float_dtype(dt)) {
    TP_THROW(NotImplementedError,
             op, ": supports float32/float16/bfloat16 MPS tensors");
  }
  auto check_state = [&](const Tensor& s, const Tensor& p, const char* label) {
    if (!s.defined()) {
      TP_THROW(ValueError, op, ": ", label, " is undefined");
    }
    if (!s.is_contiguous() || s.shape() != p.shape() ||
        s.dtype() != dt || s.device() != dev) {
      TP_THROW(NotImplementedError,
               op, ": ", label, " must be contiguous and match parameter layout");
    }
  };
  for (size_t i = 0; i < n; ++i) {
    const Tensor& p = params[i];
    const Tensor& g = grads[i];
    if (!p.defined() || !g.defined()) {
      TP_THROW(ValueError, op, ": parameters and gradients must be defined");
    }
    if (!p.is_contiguous() || !g.is_contiguous() || p.shape() != g.shape() ||
        p.dtype() != dt || g.dtype() != dt ||
        p.device() != dev || g.device() != dev) {
      TP_THROW(NotImplementedError,
               op, ": requires contiguous same-device/same-dtype parameter and gradient pairs");
    }
    if (req1 && !state1.empty()) check_state(state1[i], p, "optimizer state");
    if (req2 && !state2.empty()) check_state(state2[i], p, "optimizer state");
    if (req3) {
      if (state3.empty()) {
        TP_THROW(ValueError, op, ": required AMSGrad state list is empty");
      }
      check_state(state3[i], p, "AMSGrad state");
    }
  }
}

std::vector<Tensor> foreach_sgd_mps(
    const std::vector<Tensor>& params,
    const std::vector<Tensor>& grads,
    const std::vector<Tensor>& momentum_buffers,
    double lr,
    double momentum,
    double dampening,
    double weight_decay,
    bool nesterov,
    bool first_momentum_step) {
  ForeachNoGradGuard no_grad;
  const std::vector<Tensor> empty_vec;
  const bool use_mom = (momentum != 0.0);
  validate_opt_lists(params, grads, momentum_buffers, empty_vec, empty_vec,
                     use_mom, false, false, "_foreach_sgd");
  if (params.empty()) {
    return params;
  }
  if (use_mom && momentum_buffers.empty()) {
    TP_THROW(ValueError,
             "_foreach_sgd: momentum_buffers required when momentum != 0");
  }
  const std::string dt_str = scalarToMetalTypeString(params[0].dtype());
  ForeachBatchMetaHost meta;
  std::memset(&meta, 0, sizeof(meta));
  meta.param0 = static_cast<float>(lr);
  meta.param1 = static_cast<float>(momentum);
  meta.param2 = static_cast<float>(dampening);
  meta.param3 = static_cast<float>(weight_decay);
  meta.flags = (nesterov ? 1u : 0u) | (first_momentum_step ? 2u : 0u);

  MPSStream* stream = getCurrentMPSStream();
  if (!use_mom) {
    id<MTLComputePipelineState> pso =
        get_cached_foreach_pso("tp_foreach_opt_sgd_" + dt_str);
    const std::array<const std::vector<Tensor>*, 2> lists{&params, &grads};
    const std::array<MTLResourceUsage, 2> usages{
        MTLResourceUsageRead | MTLResourceUsageWrite, MTLResourceUsageRead};
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
        encode_foreach_batches<2>(
            enc, pso, lists, usages, meta, nullptr, nullptr, 512u,
            [](id<MTLComputeCommandEncoder>) {});
      }
    });
  } else {
    id<MTLComputePipelineState> pso =
        get_cached_foreach_pso("tp_foreach_opt_sgd_mom_" + dt_str);
    const std::array<const std::vector<Tensor>*, 3> lists{
        &params, &grads, &momentum_buffers};
    const std::array<MTLResourceUsage, 3> usages{
        MTLResourceUsageRead | MTLResourceUsageWrite,
        MTLResourceUsageRead,
        MTLResourceUsageRead | MTLResourceUsageWrite};
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
        encode_foreach_batches<3>(
            enc, pso, lists, usages, meta, nullptr, nullptr, 512u,
            [](id<MTLComputeCommandEncoder>) {});
      }
    });
  }
  return params;
}

std::vector<Tensor> foreach_adam_mps(
    const std::vector<Tensor>& params,
    const std::vector<Tensor>& grads,
    const std::vector<Tensor>& exp_avgs,
    const std::vector<Tensor>& exp_avg_sqs,
    const std::vector<Tensor>& max_exp_avg_sqs,
    const std::vector<int64_t>& steps,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double weight_decay,
    bool amsgrad) {
  ForeachNoGradGuard no_grad;
  if (steps.size() != params.size()) {
    TP_THROW(ValueError,
             "_foreach_adam: step list size must match parameter list");
  }
  validate_opt_lists(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs,
                     true, true, amsgrad, "_foreach_adam");
  if (params.empty()) {
    return params;
  }
  const size_t n = params.size();
  std::vector<float> step_sizes(n);
  std::vector<float> inv_bc2_sqrts(n);
  for (size_t i = 0; i < n; ++i) {
    const double st = static_cast<double>(steps[i]);
    const double bc1 = 1.0 - std::pow(beta1, st);
    const double bc2 = 1.0 - std::pow(beta2, st);
    step_sizes[i] = static_cast<float>(lr / bc1);
    inv_bc2_sqrts[i] = static_cast<float>(1.0 / std::sqrt(bc2));
  }

  const std::string dt_str = scalarToMetalTypeString(params[0].dtype());
  ForeachBatchMetaHost meta;
  std::memset(&meta, 0, sizeof(meta));
  meta.param0 = static_cast<float>(lr);
  meta.param1 = static_cast<float>(beta1);
  meta.param2 = static_cast<float>(beta2);
  meta.param3 = static_cast<float>(eps);
  meta.param4 = static_cast<float>(weight_decay);

  MPSStream* stream = getCurrentMPSStream();
  if (!amsgrad) {
    id<MTLComputePipelineState> pso =
        get_cached_foreach_pso("tp_foreach_opt_adam_" + dt_str);
    const std::array<const std::vector<Tensor>*, 4> lists{
        &params, &grads, &exp_avgs, &exp_avg_sqs};
    const std::array<MTLResourceUsage, 4> usages{
        MTLResourceUsageRead | MTLResourceUsageWrite,
        MTLResourceUsageRead,
        MTLResourceUsageRead | MTLResourceUsageWrite,
        MTLResourceUsageRead | MTLResourceUsageWrite};
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
        encode_foreach_batches<4>(
            enc, pso, lists, usages, meta, &step_sizes, &inv_bc2_sqrts, 512u,
            [](id<MTLComputeCommandEncoder>) {});
      }
    });
  } else {
    id<MTLComputePipelineState> pso =
        get_cached_foreach_pso("tp_foreach_opt_adam_amsgrad_" + dt_str);
    const std::array<const std::vector<Tensor>*, 5> lists{
        &params, &grads, &exp_avgs, &exp_avg_sqs, &max_exp_avg_sqs};
    const std::array<MTLResourceUsage, 5> usages{
        MTLResourceUsageRead | MTLResourceUsageWrite,
        MTLResourceUsageRead,
        MTLResourceUsageRead | MTLResourceUsageWrite,
        MTLResourceUsageRead | MTLResourceUsageWrite,
        MTLResourceUsageRead | MTLResourceUsageWrite};
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
        encode_foreach_batches<5>(
            enc, pso, lists, usages, meta, &step_sizes, &inv_bc2_sqrts, 512u,
            [](id<MTLComputeCommandEncoder>) {});
      }
    });
  }
  return params;
}

// ---------------------------------------------------------------------------
// Group B: All 30 Unary Foreach Ops (60 registrations: functional + inplace)
// ---------------------------------------------------------------------------

#define DEFINE_FOREACH_UNARY_MPS(NAME, OPCODE, FALLBACK_EXPR)                  \
  std::vector<Tensor> foreach_##NAME##_mps(const std::vector<Tensor>& self) {  \
    ForeachNoGradGuard no_grad;                                                \
    if (self.empty()) {                                                        \
      return {};                                                               \
    }                                                                          \
    std::vector<Tensor> out;                                                   \
    if (launch_foreach_unary_out(self, OPCODE, out)) {                         \
      return out;                                                              \
    }                                                                          \
    out.reserve(self.size());                                                  \
    for (const Tensor& x : self) {                                             \
      out.push_back(FALLBACK_EXPR);                                            \
    }                                                                          \
    return out;                                                                \
  }                                                                            \
  void foreach_##NAME##_inplace_mps(std::vector<Tensor> self) {                \
    ForeachNoGradGuard no_grad;                                                \
    if (self.empty()) {                                                        \
      return;                                                                  \
    }                                                                          \
    if (launch_foreach_unary_inplace(self, OPCODE)) {                          \
      return;                                                                  \
    }                                                                          \
    for (Tensor& x : self) {                                                   \
      x.copy_(FALLBACK_EXPR);                                                  \
    }                                                                          \
  }

DEFINE_FOREACH_UNARY_MPS(sqrt,       0u,  tpx::ops::sqrt(x))
DEFINE_FOREACH_UNARY_MPS(rsqrt,      1u,  tpx::ops::rsqrt(x))
DEFINE_FOREACH_UNARY_MPS(neg,        2u,  tpx::ops::neg(x))
DEFINE_FOREACH_UNARY_MPS(abs,        3u,  tpx::ops::abs(x))
DEFINE_FOREACH_UNARY_MPS(sign,       4u,  tpx::ops::sign(x))
DEFINE_FOREACH_UNARY_MPS(reciprocal, 5u,  tpx::ops::reciprocal(x))
DEFINE_FOREACH_UNARY_MPS(acos,       6u,  tpx::ops::acos(x))
DEFINE_FOREACH_UNARY_MPS(asin,       7u,  tpx::ops::asin(x))
DEFINE_FOREACH_UNARY_MPS(atan,       8u,  tpx::ops::atan(x))
DEFINE_FOREACH_UNARY_MPS(ceil,       9u,  tpx::ops::ceil(x))
DEFINE_FOREACH_UNARY_MPS(cos,        10u, tpx::ops::cos(x))
DEFINE_FOREACH_UNARY_MPS(cosh,       11u, tpx::ops::cosh(x))
DEFINE_FOREACH_UNARY_MPS(erf,        12u, tpx::ops::erf(x))
DEFINE_FOREACH_UNARY_MPS(erfc,       13u, tpx::ops::erfc(x))
DEFINE_FOREACH_UNARY_MPS(exp,        14u, tpx::ops::exp(x))
DEFINE_FOREACH_UNARY_MPS(expm1,      15u, tpx::ops::expm1(x))
DEFINE_FOREACH_UNARY_MPS(floor,      16u, tpx::ops::floor(x))
DEFINE_FOREACH_UNARY_MPS(frac,       17u, tpx::ops::frac(x))
DEFINE_FOREACH_UNARY_MPS(lgamma,     18u, tpx::ops::lgamma(x))
DEFINE_FOREACH_UNARY_MPS(log,        19u, tpx::ops::log(x))
DEFINE_FOREACH_UNARY_MPS(log10,      20u, tpx::ops::log10(x))
DEFINE_FOREACH_UNARY_MPS(log1p,      21u, tpx::ops::log1p(x))
DEFINE_FOREACH_UNARY_MPS(log2,       22u, tpx::ops::log2(x))
DEFINE_FOREACH_UNARY_MPS(round,      23u, tpx::ops::round(x))
DEFINE_FOREACH_UNARY_MPS(sigmoid,    24u, tpx::ops::sigmoid(x))
DEFINE_FOREACH_UNARY_MPS(sin,        25u, tpx::ops::sin(x))
DEFINE_FOREACH_UNARY_MPS(sinh,       26u, tpx::ops::sinh(x))
DEFINE_FOREACH_UNARY_MPS(tan,        27u, tpx::ops::tan(x))
DEFINE_FOREACH_UNARY_MPS(tanh,       28u, tpx::ops::tanh(x))
DEFINE_FOREACH_UNARY_MPS(trunc,      29u, tpx::ops::trunc(x))
#undef DEFINE_FOREACH_UNARY_MPS

// ---------------------------------------------------------------------------
// Group C: Binary Pointwise Foreach Ops (add, sub, mul, div, pow, clamp, min/max)
// (Note: _foreach_add_.Scalar, _foreach_mul_.Scalar, _foreach_mul_.Tensor
//  already live in FusedOptimizerKernels.mm and are NOT re-registered here.)
// ---------------------------------------------------------------------------

// --- add ---
std::vector<Tensor> foreach_add_scalar_mps(const std::vector<Tensor>& self,
                                           const Scalar& scalar) {
  ForeachNoGradGuard no_grad;
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_scalar_out(self, 0u, scalar, out)) return out;
  out.reserve(self.size());
  for (const Tensor& x : self) out.push_back(tpx::ops::add(x, scalar));
  return out;
}

std::vector<Tensor> foreach_add_list_mps(const std::vector<Tensor>& self,
                                         const std::vector<Tensor>& other,
                                         const Scalar& alpha) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), other.size(), "_foreach_add.List");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_binary_out(self, other, 0u, alpha, nullptr, out)) return out;
  out.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    out.push_back(tpx::ops::add(self[i], other[i], alpha));
  }
  return out;
}

void foreach_add_list_inplace_mps(std::vector<Tensor> self,
                                  const std::vector<Tensor>& other,
                                  const Scalar& alpha) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), other.size(), "_foreach_add_.List");
  if (self.empty()) return;
  if (launch_foreach_binary_inplace(self, other, 0u, alpha, nullptr)) return;
  for (size_t i = 0; i < self.size(); ++i) {
    tpx::ops::add_(self[i], other[i], alpha);
  }
}

std::vector<Tensor> foreach_add_scalar_list_mps(
    const std::vector<Tensor>& self,
    const std::vector<Scalar>& scalars) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), scalars.size(), "_foreach_add.ScalarList");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_scalar_list_out(self, 0u, scalars, out)) return out;
  out.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    out.push_back(tpx::ops::add(self[i], scalars[i]));
  }
  return out;
}

void foreach_add_scalar_list_inplace_mps(std::vector<Tensor> self,
                                         const std::vector<Scalar>& scalars) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), scalars.size(), "_foreach_add_.ScalarList");
  if (self.empty()) return;
  if (launch_foreach_scalar_list_inplace(self, 0u, scalars)) return;
  for (size_t i = 0; i < self.size(); ++i) {
    tpx::ops::add_(self[i], scalars[i]);
  }
}

std::vector<Tensor> foreach_add_tensor_mps(const std::vector<Tensor>& self,
                                           const Tensor& other,
                                           const Scalar& alpha) {
  ForeachNoGradGuard no_grad;
  check_scalar_tensor_0d(other, "_foreach_add.Tensor");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_dev_scalar_out(self, 0u, other, alpha, "_foreach_add.Tensor", out)) {
    return out;
  }
  out.reserve(self.size());
  if (other.device().is_cpu()) {
    const Scalar s = read_cpu_scalar(other, "_foreach_add.Tensor");
    for (const Tensor& x : self) out.push_back(tpx::ops::add(x, s, alpha));
  } else {
    for (const Tensor& x : self) out.push_back(tpx::ops::add(x, other, alpha));
  }
  return out;
}

void foreach_add_tensor_inplace_mps(std::vector<Tensor> self,
                                    const Tensor& other,
                                    const Scalar& alpha) {
  ForeachNoGradGuard no_grad;
  check_scalar_tensor_0d(other, "_foreach_add_.Tensor");
  if (self.empty()) return;
  if (launch_foreach_dev_scalar_inplace(self, 0u, other, alpha, "_foreach_add_.Tensor")) {
    return;
  }
  if (other.device().is_cpu()) {
    const Scalar s = read_cpu_scalar(other, "_foreach_add_.Tensor");
    for (Tensor& x : self) tpx::ops::add_(x, s, alpha);
  } else {
    for (Tensor& x : self) tpx::ops::add_(x, other, alpha);
  }
}

// --- sub ---
std::vector<Tensor> foreach_sub_scalar_mps(const std::vector<Tensor>& self,
                                           const Scalar& scalar) {
  ForeachNoGradGuard no_grad;
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_scalar_out(self, 1u, scalar, out)) return out;
  out.reserve(self.size());
  for (const Tensor& x : self) out.push_back(tpx::ops::sub(x, scalar));
  return out;
}

void foreach_sub_scalar_inplace_mps(std::vector<Tensor> self,
                                    const Scalar& scalar) {
  ForeachNoGradGuard no_grad;
  if (self.empty()) return;
  if (launch_foreach_scalar_inplace(self, 1u, scalar)) return;
  for (Tensor& x : self) tpx::ops::sub_(x, scalar);
}

std::vector<Tensor> foreach_sub_list_mps(const std::vector<Tensor>& self,
                                         const std::vector<Tensor>& other,
                                         const Scalar& alpha) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), other.size(), "_foreach_sub.List");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_binary_out(self, other, 1u, alpha, nullptr, out)) return out;
  out.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    out.push_back(tpx::ops::sub(self[i], other[i], alpha));
  }
  return out;
}

void foreach_sub_list_inplace_mps(std::vector<Tensor> self,
                                  const std::vector<Tensor>& other,
                                  const Scalar& alpha) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), other.size(), "_foreach_sub_.List");
  if (self.empty()) return;
  if (launch_foreach_binary_inplace(self, other, 1u, alpha, nullptr)) return;
  for (size_t i = 0; i < self.size(); ++i) {
    tpx::ops::sub_(self[i], other[i], alpha);
  }
}

std::vector<Tensor> foreach_sub_scalar_list_mps(
    const std::vector<Tensor>& self,
    const std::vector<Scalar>& scalars) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), scalars.size(), "_foreach_sub.ScalarList");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_scalar_list_out(self, 1u, scalars, out)) return out;
  out.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    out.push_back(tpx::ops::sub(self[i], scalars[i]));
  }
  return out;
}

void foreach_sub_scalar_list_inplace_mps(std::vector<Tensor> self,
                                         const std::vector<Scalar>& scalars) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), scalars.size(), "_foreach_sub_.ScalarList");
  if (self.empty()) return;
  if (launch_foreach_scalar_list_inplace(self, 1u, scalars)) return;
  for (size_t i = 0; i < self.size(); ++i) {
    tpx::ops::sub_(self[i], scalars[i]);
  }
}

std::vector<Tensor> foreach_sub_tensor_mps(const std::vector<Tensor>& self,
                                           const Tensor& other,
                                           const Scalar& alpha) {
  ForeachNoGradGuard no_grad;
  check_scalar_tensor_0d(other, "_foreach_sub.Tensor");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_dev_scalar_out(self, 1u, other, alpha, "_foreach_sub.Tensor", out)) {
    return out;
  }
  out.reserve(self.size());
  if (other.device().is_cpu()) {
    const Scalar s = read_cpu_scalar(other, "_foreach_sub.Tensor");
    for (const Tensor& x : self) out.push_back(tpx::ops::sub(x, s, alpha));
  } else {
    for (const Tensor& x : self) out.push_back(tpx::ops::sub(x, other, alpha));
  }
  return out;
}

void foreach_sub_tensor_inplace_mps(std::vector<Tensor> self,
                                    const Tensor& other,
                                    const Scalar& alpha) {
  ForeachNoGradGuard no_grad;
  check_scalar_tensor_0d(other, "_foreach_sub_.Tensor");
  if (self.empty()) return;
  if (launch_foreach_dev_scalar_inplace(self, 1u, other, alpha, "_foreach_sub_.Tensor")) {
    return;
  }
  if (other.device().is_cpu()) {
    const Scalar s = read_cpu_scalar(other, "_foreach_sub_.Tensor");
    for (Tensor& x : self) tpx::ops::sub_(x, s, alpha);
  } else {
    for (Tensor& x : self) tpx::ops::sub_(x, other, alpha);
  }
}

// --- mul ---
std::vector<Tensor> foreach_mul_scalar_mps(const std::vector<Tensor>& self,
                                           const Scalar& scalar) {
  ForeachNoGradGuard no_grad;
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_scalar_out(self, 2u, scalar, out)) return out;
  out.reserve(self.size());
  for (const Tensor& x : self) out.push_back(tpx::ops::mul(x, scalar));
  return out;
}

std::vector<Tensor> foreach_mul_list_mps(const std::vector<Tensor>& self,
                                         const std::vector<Tensor>& other) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), other.size(), "_foreach_mul.List");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_binary_out(self, other, 2u, Scalar(1), nullptr, out)) return out;
  out.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    out.push_back(tpx::ops::mul(self[i], other[i]));
  }
  return out;
}

void foreach_mul_list_inplace_mps(std::vector<Tensor> self,
                                  const std::vector<Tensor>& other) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), other.size(), "_foreach_mul_.List");
  if (self.empty()) return;
  if (launch_foreach_binary_inplace(self, other, 2u, Scalar(1), nullptr)) return;
  for (size_t i = 0; i < self.size(); ++i) {
    tpx::ops::mul_(self[i], other[i]);
  }
}

std::vector<Tensor> foreach_mul_scalar_list_mps(
    const std::vector<Tensor>& self,
    const std::vector<Scalar>& scalars) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), scalars.size(), "_foreach_mul.ScalarList");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_scalar_list_out(self, 2u, scalars, out)) return out;
  out.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    out.push_back(tpx::ops::mul(self[i], scalars[i]));
  }
  return out;
}

void foreach_mul_scalar_list_inplace_mps(std::vector<Tensor> self,
                                         const std::vector<Scalar>& scalars) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), scalars.size(), "_foreach_mul_.ScalarList");
  if (self.empty()) return;
  if (launch_foreach_scalar_list_inplace(self, 2u, scalars)) return;
  for (size_t i = 0; i < self.size(); ++i) {
    tpx::ops::mul_(self[i], scalars[i]);
  }
}

std::vector<Tensor> foreach_mul_tensor_mps(const std::vector<Tensor>& self,
                                           const Tensor& other) {
  ForeachNoGradGuard no_grad;
  check_scalar_tensor_0d(other, "_foreach_mul.Tensor");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_dev_scalar_out(self, 2u, other, Scalar(1), "_foreach_mul.Tensor", out)) {
    return out;
  }
  out.reserve(self.size());
  if (other.device().is_cpu()) {
    const Scalar s = read_cpu_scalar(other, "_foreach_mul.Tensor");
    for (const Tensor& x : self) out.push_back(tpx::ops::mul(x, s));
  } else {
    for (const Tensor& x : self) out.push_back(tpx::ops::mul(x, other));
  }
  return out;
}

// --- div ---
std::vector<Tensor> foreach_div_scalar_mps(const std::vector<Tensor>& self,
                                           const Scalar& scalar) {
  ForeachNoGradGuard no_grad;
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_scalar_out(self, 3u, scalar, out)) return out;
  out.reserve(self.size());
  for (const Tensor& x : self) out.push_back(tpx::ops::div(x, scalar));
  return out;
}

void foreach_div_scalar_inplace_mps(std::vector<Tensor> self,
                                    const Scalar& scalar) {
  ForeachNoGradGuard no_grad;
  if (self.empty()) return;
  if (launch_foreach_scalar_inplace(self, 3u, scalar)) return;
  for (Tensor& x : self) tpx::ops::div_(x, scalar);
}

std::vector<Tensor> foreach_div_list_mps(const std::vector<Tensor>& self,
                                         const std::vector<Tensor>& other) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), other.size(), "_foreach_div.List");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_binary_out(self, other, 3u, Scalar(1), nullptr, out)) return out;
  out.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    out.push_back(tpx::ops::div(self[i], other[i]));
  }
  return out;
}

void foreach_div_list_inplace_mps(std::vector<Tensor> self,
                                  const std::vector<Tensor>& other) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), other.size(), "_foreach_div_.List");
  if (self.empty()) return;
  if (launch_foreach_binary_inplace(self, other, 3u, Scalar(1), nullptr)) return;
  for (size_t i = 0; i < self.size(); ++i) {
    tpx::ops::div_(self[i], other[i]);
  }
}

std::vector<Tensor> foreach_div_scalar_list_mps(
    const std::vector<Tensor>& self,
    const std::vector<Scalar>& scalars) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), scalars.size(), "_foreach_div.ScalarList");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_scalar_list_out(self, 3u, scalars, out)) return out;
  out.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    out.push_back(tpx::ops::div(self[i], scalars[i]));
  }
  return out;
}

void foreach_div_scalar_list_inplace_mps(std::vector<Tensor> self,
                                         const std::vector<Scalar>& scalars) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), scalars.size(), "_foreach_div_.ScalarList");
  if (self.empty()) return;
  if (launch_foreach_scalar_list_inplace(self, 3u, scalars)) return;
  for (size_t i = 0; i < self.size(); ++i) {
    tpx::ops::div_(self[i], scalars[i]);
  }
}

std::vector<Tensor> foreach_div_tensor_mps(const std::vector<Tensor>& self,
                                           const Tensor& other) {
  ForeachNoGradGuard no_grad;
  check_scalar_tensor_0d(other, "_foreach_div.Tensor");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_dev_scalar_out(self, 3u, other, Scalar(1), "_foreach_div.Tensor", out)) {
    return out;
  }
  out.reserve(self.size());
  if (other.device().is_cpu()) {
    const Scalar s = read_cpu_scalar(other, "_foreach_div.Tensor");
    for (const Tensor& x : self) out.push_back(tpx::ops::div(x, s));
  } else {
    for (const Tensor& x : self) out.push_back(tpx::ops::div(x, other));
  }
  return out;
}

void foreach_div_tensor_inplace_mps(std::vector<Tensor> self,
                                    const Tensor& other) {
  ForeachNoGradGuard no_grad;
  check_scalar_tensor_0d(other, "_foreach_div_.Tensor");
  if (self.empty()) return;
  if (launch_foreach_dev_scalar_inplace(self, 3u, other, Scalar(1), "_foreach_div_.Tensor")) {
    return;
  }
  if (other.device().is_cpu()) {
    const Scalar s = read_cpu_scalar(other, "_foreach_div_.Tensor");
    for (Tensor& x : self) tpx::ops::div_(x, s);
  } else {
    for (Tensor& x : self) tpx::ops::div_(x, other);
  }
}

// --- pow ---
std::vector<Tensor> foreach_pow_scalar_mps(const std::vector<Tensor>& self,
                                           const Scalar& exponent) {
  ForeachNoGradGuard no_grad;
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_scalar_out(self, 4u, exponent, out)) return out;
  out.reserve(self.size());
  for (const Tensor& x : self) out.push_back(tpx::ops::pow(x, exponent));
  return out;
}

void foreach_pow_scalar_inplace_mps(std::vector<Tensor> self,
                                    const Scalar& exponent) {
  ForeachNoGradGuard no_grad;
  if (self.empty()) return;
  if (launch_foreach_scalar_inplace(self, 4u, exponent)) return;
  for (Tensor& x : self) x.copy_(tpx::ops::pow(x, exponent));
}

std::vector<Tensor> foreach_pow_scalar_and_tensor_mps(
    const Scalar& self,
    const std::vector<Tensor>& exponent) {
  ForeachNoGradGuard no_grad;
  if (exponent.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_scalar_out(exponent, 7u, self, out)) return out;
  out.reserve(exponent.size());
  for (const Tensor& e : exponent) out.push_back(tpx::ops::pow(self, e));
  return out;
}

std::vector<Tensor> foreach_pow_list_mps(const std::vector<Tensor>& self,
                                         const std::vector<Tensor>& exponent) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), exponent.size(), "_foreach_pow.List");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_binary_out(self, exponent, 4u, Scalar(1), nullptr, out)) return out;
  out.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    out.push_back(tpx::ops::pow(self[i], exponent[i]));
  }
  return out;
}

void foreach_pow_list_inplace_mps(std::vector<Tensor> self,
                                  const std::vector<Tensor>& exponent) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), exponent.size(), "_foreach_pow_.List");
  if (self.empty()) return;
  if (launch_foreach_binary_inplace(self, exponent, 4u, Scalar(1), nullptr)) return;
  for (size_t i = 0; i < self.size(); ++i) {
    self[i].copy_(tpx::ops::pow(self[i], exponent[i]));
  }
}

std::vector<Tensor> foreach_pow_scalar_list_mps(
    const std::vector<Tensor>& self,
    const std::vector<Scalar>& exponent) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), exponent.size(), "_foreach_pow.ScalarList");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_scalar_list_out(self, 4u, exponent, out)) return out;
  out.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    out.push_back(tpx::ops::pow(self[i], exponent[i]));
  }
  return out;
}

void foreach_pow_scalar_list_inplace_mps(std::vector<Tensor> self,
                                         const std::vector<Scalar>& exponent) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), exponent.size(), "_foreach_pow_.ScalarList");
  if (self.empty()) return;
  if (launch_foreach_scalar_list_inplace(self, 4u, exponent)) return;
  for (size_t i = 0; i < self.size(); ++i) {
    self[i].copy_(tpx::ops::pow(self[i], exponent[i]));
  }
}

// --- clamp_min / maximum & clamp_max / minimum ---
#define DEFINE_FOREACH_MINMAX_MPS(NAME, OPCODE, SCALAR_OP, LIST_OP)            \
  std::vector<Tensor> foreach_##NAME##_scalar_mps(                             \
      const std::vector<Tensor>& self, const Scalar& scalar) {                 \
    ForeachNoGradGuard no_grad;                                                \
    if (self.empty()) return {};                                               \
    std::vector<Tensor> out;                                                   \
    if (launch_foreach_scalar_out(self, OPCODE, scalar, out)) return out;      \
    out.reserve(self.size());                                                  \
    for (const Tensor& x : self) out.push_back(tpx::ops::SCALAR_OP(x, scalar));\
    return out;                                                                \
  }                                                                            \
  void foreach_##NAME##_scalar_inplace_mps(                                    \
      std::vector<Tensor> self, const Scalar& scalar) {                        \
    ForeachNoGradGuard no_grad;                                                \
    if (self.empty()) return;                                                  \
    if (launch_foreach_scalar_inplace(self, OPCODE, scalar)) return;           \
    for (Tensor& x : self) x.copy_(tpx::ops::SCALAR_OP(x, scalar));            \
  }                                                                            \
  std::vector<Tensor> foreach_##NAME##_list_mps(                               \
      const std::vector<Tensor>& self, const std::vector<Tensor>& other) {     \
    ForeachNoGradGuard no_grad;                                                \
    check_equal_len(self.size(), other.size(), "_foreach_" #NAME ".List");     \
    if (self.empty()) return {};                                               \
    std::vector<Tensor> out;                                                   \
    if (launch_foreach_binary_out(self, other, OPCODE, Scalar(0), nullptr, out)) \
      return out;                                                              \
    out.reserve(self.size());                                                  \
    for (size_t i = 0; i < self.size(); ++i) {                                 \
      out.push_back(tpx::ops::LIST_OP(self[i], other[i]));                     \
    }                                                                          \
    return out;                                                                \
  }                                                                            \
  void foreach_##NAME##_list_inplace_mps(                                      \
      std::vector<Tensor> self, const std::vector<Tensor>& other) {            \
    ForeachNoGradGuard no_grad;                                                \
    check_equal_len(self.size(), other.size(), "_foreach_" #NAME "_.List");    \
    if (self.empty()) return;                                                  \
    if (launch_foreach_binary_inplace(self, other, OPCODE, Scalar(0), nullptr)) \
      return;                                                                  \
    for (size_t i = 0; i < self.size(); ++i) {                                 \
      self[i].copy_(tpx::ops::LIST_OP(self[i], other[i]));                     \
    }                                                                          \
  }                                                                            \
  std::vector<Tensor> foreach_##NAME##_scalar_list_mps(                        \
      const std::vector<Tensor>& self, const std::vector<Scalar>& scalars) {   \
    ForeachNoGradGuard no_grad;                                                \
    check_equal_len(self.size(), scalars.size(), "_foreach_" #NAME ".ScalarList"); \
    if (self.empty()) return {};                                               \
    std::vector<Tensor> out;                                                   \
    if (launch_foreach_scalar_list_out(self, OPCODE, scalars, out)) return out;\
    out.reserve(self.size());                                                  \
    for (size_t i = 0; i < self.size(); ++i) {                                 \
      out.push_back(tpx::ops::SCALAR_OP(self[i], scalars[i]));                 \
    }                                                                          \
    return out;                                                                \
  }                                                                            \
  void foreach_##NAME##_scalar_list_inplace_mps(                               \
      std::vector<Tensor> self, const std::vector<Scalar>& scalars) {          \
    ForeachNoGradGuard no_grad;                                                \
    check_equal_len(self.size(), scalars.size(), "_foreach_" #NAME "_.ScalarList"); \
    if (self.empty()) return;                                                  \
    if (launch_foreach_scalar_list_inplace(self, OPCODE, scalars)) return;     \
    for (size_t i = 0; i < self.size(); ++i) {                                 \
      self[i].copy_(tpx::ops::SCALAR_OP(self[i], scalars[i]));                 \
    }                                                                          \
  }

DEFINE_FOREACH_MINMAX_MPS(clamp_min, 5u, clamp_min, maximum)
DEFINE_FOREACH_MINMAX_MPS(clamp_max, 6u, clamp_max, minimum)
DEFINE_FOREACH_MINMAX_MPS(maximum,   5u, clamp_min, maximum)
DEFINE_FOREACH_MINMAX_MPS(minimum,   6u, clamp_max, minimum)
#undef DEFINE_FOREACH_MINMAX_MPS

// ---------------------------------------------------------------------------
// Group D: Ternary Foreach Ops (addcmul, addcdiv, lerp)
// ---------------------------------------------------------------------------

#define DEFINE_FOREACH_ADDCMUL_DIV_MPS(NAME, OPCODE, OP_FN, OP_FN_INPLACE)     \
  std::vector<Tensor> foreach_##NAME##_scalar_mps(                             \
      const std::vector<Tensor>& self,                                         \
      const std::vector<Tensor>& t1,                                           \
      const std::vector<Tensor>& t2,                                           \
      const Scalar& value) {                                                   \
    ForeachNoGradGuard no_grad;                                                \
    check_equal_len3(self.size(), t1.size(), t2.size(),                        \
                     "_foreach_" #NAME ".Scalar");                             \
    if (self.empty()) return {};                                               \
    std::vector<Tensor> out;                                                   \
    if (is_real_scalar(value) &&                                               \
        launch_foreach_ternary_out(self, t1, t2, OPCODE, 0u,                   \
                                   static_cast<float>(value.toDouble()),       \
                                   nullptr, nullptr, 0, out)) {                \
      return out;                                                              \
    }                                                                          \
    out.reserve(self.size());                                                  \
    for (size_t i = 0; i < self.size(); ++i) {                                 \
      out.push_back(tpx::ops::OP_FN(self[i], t1[i], t2[i], value));            \
    }                                                                          \
    return out;                                                                \
  }                                                                            \
  void foreach_##NAME##_scalar_inplace_mps(                                    \
      std::vector<Tensor> self,                                                \
      const std::vector<Tensor>& t1,                                           \
      const std::vector<Tensor>& t2,                                           \
      const Scalar& value) {                                                   \
    ForeachNoGradGuard no_grad;                                                \
    check_equal_len3(self.size(), t1.size(), t2.size(),                        \
                     "_foreach_" #NAME "_.Scalar");                            \
    if (self.empty()) return;                                                  \
    if (is_real_scalar(value) &&                                               \
        launch_foreach_ternary_inplace(self, t1, t2, OPCODE, 0u,               \
                                       static_cast<float>(value.toDouble()),   \
                                       nullptr, nullptr, 0)) {                 \
      return;                                                                  \
    }                                                                          \
    for (size_t i = 0; i < self.size(); ++i) {                                 \
      tpx::ops::OP_FN_INPLACE(self[i], t1[i], t2[i], value);                   \
    }                                                                          \
  }                                                                            \
  std::vector<Tensor> foreach_##NAME##_scalar_list_mps(                        \
      const std::vector<Tensor>& self,                                         \
      const std::vector<Tensor>& t1,                                           \
      const std::vector<Tensor>& t2,                                           \
      const std::vector<Scalar>& scalars) {                                    \
    ForeachNoGradGuard no_grad;                                                \
    check_equal_len3(self.size(), t1.size(), t2.size(),                        \
                     "_foreach_" #NAME ".ScalarList");                         \
    check_equal_len(self.size(), scalars.size(),                               \
                    "_foreach_" #NAME ".ScalarList");                          \
    if (self.empty()) return {};                                               \
    std::vector<Tensor> out;                                                   \
    if (all_real_scalars(scalars)) {                                           \
      const std::vector<float> vals = scalars_to_f32(scalars);                 \
      if (launch_foreach_ternary_out(self, t1, t2, OPCODE, 1u, 0.0f,           \
                                     &vals, nullptr, 0, out)) {                \
        return out;                                                            \
      }                                                                        \
    }                                                                          \
    out.reserve(self.size());                                                  \
    for (size_t i = 0; i < self.size(); ++i) {                                 \
      out.push_back(tpx::ops::OP_FN(self[i], t1[i], t2[i], scalars[i]));       \
    }                                                                          \
    return out;                                                                \
  }                                                                            \
  void foreach_##NAME##_scalar_list_inplace_mps(                               \
      std::vector<Tensor> self,                                                \
      const std::vector<Tensor>& t1,                                           \
      const std::vector<Tensor>& t2,                                           \
      const std::vector<Scalar>& scalars) {                                    \
    ForeachNoGradGuard no_grad;                                                \
    check_equal_len3(self.size(), t1.size(), t2.size(),                        \
                     "_foreach_" #NAME "_.ScalarList");                        \
    check_equal_len(self.size(), scalars.size(),                               \
                    "_foreach_" #NAME "_.ScalarList");                         \
    if (self.empty()) return;                                                  \
    if (all_real_scalars(scalars)) {                                           \
      const std::vector<float> vals = scalars_to_f32(scalars);                 \
      if (launch_foreach_ternary_inplace(self, t1, t2, OPCODE, 1u, 0.0f,       \
                                         &vals, nullptr, 0)) {                 \
        return;                                                                \
      }                                                                        \
    }                                                                          \
    for (size_t i = 0; i < self.size(); ++i) {                                 \
      tpx::ops::OP_FN_INPLACE(self[i], t1[i], t2[i], scalars[i]);              \
    }                                                                          \
  }                                                                            \
  std::vector<Tensor> foreach_##NAME##_tensor_mps(                             \
      const std::vector<Tensor>& self,                                         \
      const std::vector<Tensor>& t1,                                           \
      const std::vector<Tensor>& t2,                                           \
      const Tensor& scalars) {                                                 \
    ForeachNoGradGuard no_grad;                                                \
    check_equal_len3(self.size(), t1.size(), t2.size(),                        \
                     "_foreach_" #NAME ".Tensor");                             \
    if (!scalars.defined()) {                                                  \
      TP_THROW(ValueError, "_foreach_" #NAME ".Tensor: scalars must be defined"); \
    }                                                                          \
    const bool is_0d = (scalars.dim() == 0 && scalars.numel() == 1);           \
    const bool is_1d =                                                         \
        (scalars.dim() == 1 && static_cast<size_t>(scalars.size(0)) == self.size()); \
    if (!is_0d && !is_1d) {                                                    \
      TP_THROW(ValueError,                                                     \
               "_foreach_" #NAME ".Tensor: scalars must be 0-D or 1-D matching list length"); \
    }                                                                          \
    if (self.empty()) return {};                                               \
    std::vector<Tensor> out;                                                   \
    if (scalars.device().is_mps()) {                                           \
      const int64_t stride = is_0d ? 0 : 1;                                    \
      if (launch_foreach_ternary_out(self, t1, t2, OPCODE, 2u, 0.0f,           \
                                     nullptr, &scalars, stride, out)) {        \
        return out;                                                            \
      }                                                                        \
    } else if (scalars.device().is_cpu()) {                                    \
      const std::vector<Scalar> host_vals =                                    \
          read_ternary_scalars_host(scalars, self.size(),                      \
                                    "_foreach_" #NAME ".Tensor");              \
      if (all_real_scalars(host_vals)) {                                       \
        const std::vector<float> fvals = scalars_to_f32(host_vals);            \
        if (launch_foreach_ternary_out(self, t1, t2, OPCODE, 1u, 0.0f,         \
                                       &fvals, nullptr, 0, out)) {             \
          return out;                                                          \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    const std::vector<Scalar> host_vals =                                      \
        read_ternary_scalars_host(scalars, self.size(),                        \
                                  "_foreach_" #NAME ".Tensor");                \
    out.reserve(self.size());                                                  \
    for (size_t i = 0; i < self.size(); ++i) {                                 \
      out.push_back(tpx::ops::OP_FN(self[i], t1[i], t2[i], host_vals[i]));     \
    }                                                                          \
    return out;                                                                \
  }                                                                            \
  void foreach_##NAME##_tensor_inplace_mps(                                    \
      std::vector<Tensor> self,                                                \
      const std::vector<Tensor>& t1,                                           \
      const std::vector<Tensor>& t2,                                           \
      const Tensor& scalars) {                                                 \
    ForeachNoGradGuard no_grad;                                                \
    check_equal_len3(self.size(), t1.size(), t2.size(),                        \
                     "_foreach_" #NAME "_.Tensor");                            \
    if (!scalars.defined()) {                                                  \
      TP_THROW(ValueError, "_foreach_" #NAME "_.Tensor: scalars must be defined"); \
    }                                                                          \
    const bool is_0d = (scalars.dim() == 0 && scalars.numel() == 1);           \
    const bool is_1d =                                                         \
        (scalars.dim() == 1 && static_cast<size_t>(scalars.size(0)) == self.size()); \
    if (!is_0d && !is_1d) {                                                    \
      TP_THROW(ValueError,                                                     \
               "_foreach_" #NAME "_.Tensor: scalars must be 0-D or 1-D matching list length"); \
    }                                                                          \
    if (self.empty()) return;                                                  \
    if (scalars.device().is_mps()) {                                           \
      const int64_t stride = is_0d ? 0 : 1;                                    \
      if (launch_foreach_ternary_inplace(self, t1, t2, OPCODE, 2u, 0.0f,       \
                                         nullptr, &scalars, stride)) {         \
        return;                                                                \
      }                                                                        \
    } else if (scalars.device().is_cpu()) {                                    \
      const std::vector<Scalar> host_vals =                                    \
          read_ternary_scalars_host(scalars, self.size(),                      \
                                    "_foreach_" #NAME "_.Tensor");             \
      if (all_real_scalars(host_vals)) {                                       \
        const std::vector<float> fvals = scalars_to_f32(host_vals);            \
        if (launch_foreach_ternary_inplace(self, t1, t2, OPCODE, 1u, 0.0f,     \
                                           &fvals, nullptr, 0)) {              \
          return;                                                              \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    const std::vector<Scalar> host_vals =                                      \
        read_ternary_scalars_host(scalars, self.size(),                        \
                                  "_foreach_" #NAME "_.Tensor");               \
    for (size_t i = 0; i < self.size(); ++i) {                                 \
      tpx::ops::OP_FN_INPLACE(self[i], t1[i], t2[i], host_vals[i]);            \
    }                                                                          \
  }

DEFINE_FOREACH_ADDCMUL_DIV_MPS(addcmul, 0u, addcmul, addcmul_)
DEFINE_FOREACH_ADDCMUL_DIV_MPS(addcdiv, 1u, addcdiv, addcdiv_)
#undef DEFINE_FOREACH_ADDCMUL_DIV_MPS

// --- lerp ---
std::vector<Tensor> foreach_lerp_scalar_mps(
    const std::vector<Tensor>& self,
    const std::vector<Tensor>& tensors1,
    const Scalar& weight) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), tensors1.size(), "_foreach_lerp.Scalar");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_binary_out(self, tensors1, 7u, weight, nullptr, out)) {
    return out;
  }
  out.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    out.push_back(tpx::ops::lerp(self[i], tensors1[i], weight));
  }
  return out;
}

void foreach_lerp_scalar_inplace_mps(
    std::vector<Tensor> self,
    const std::vector<Tensor>& tensors1,
    const Scalar& weight) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), tensors1.size(), "_foreach_lerp_.Scalar");
  if (self.empty()) return;
  if (launch_foreach_binary_inplace(self, tensors1, 7u, weight, nullptr)) {
    return;
  }
  for (size_t i = 0; i < self.size(); ++i) {
    self[i].copy_(tpx::ops::lerp(self[i], tensors1[i], weight));
  }
}

std::vector<Tensor> foreach_lerp_scalar_list_mps(
    const std::vector<Tensor>& self,
    const std::vector<Tensor>& tensors1,
    const std::vector<Scalar>& weight) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), tensors1.size(), "_foreach_lerp.ScalarList");
  check_equal_len(self.size(), weight.size(), "_foreach_lerp.ScalarList");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_binary_out(self, tensors1, 7u, Scalar(0), &weight, out)) {
    return out;
  }
  out.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    out.push_back(tpx::ops::lerp(self[i], tensors1[i], weight[i]));
  }
  return out;
}

void foreach_lerp_scalar_list_inplace_mps(
    std::vector<Tensor> self,
    const std::vector<Tensor>& tensors1,
    const std::vector<Scalar>& weight) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), tensors1.size(), "_foreach_lerp_.ScalarList");
  check_equal_len(self.size(), weight.size(), "_foreach_lerp_.ScalarList");
  if (self.empty()) return;
  if (launch_foreach_binary_inplace(self, tensors1, 7u, Scalar(0), &weight)) {
    return;
  }
  for (size_t i = 0; i < self.size(); ++i) {
    self[i].copy_(tpx::ops::lerp(self[i], tensors1[i], weight[i]));
  }
}

std::vector<Tensor> foreach_lerp_list_mps(
    const std::vector<Tensor>& self,
    const std::vector<Tensor>& tensors1,
    const std::vector<Tensor>& weights) {
  ForeachNoGradGuard no_grad;
  check_equal_len3(self.size(), tensors1.size(), weights.size(),
                   "_foreach_lerp.List");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_ternary_out(self, tensors1, weights, 2u, 0u, 0.0f,
                                 nullptr, nullptr, 0, out)) {
    return out;
  }
  out.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    out.push_back(tpx::ops::lerp(self[i], tensors1[i], weights[i]));
  }
  return out;
}

void foreach_lerp_list_inplace_mps(
    std::vector<Tensor> self,
    const std::vector<Tensor>& tensors1,
    const std::vector<Tensor>& weights) {
  ForeachNoGradGuard no_grad;
  check_equal_len3(self.size(), tensors1.size(), weights.size(),
                   "_foreach_lerp_.List");
  if (self.empty()) return;
  if (launch_foreach_ternary_inplace(self, tensors1, weights, 2u, 0u, 0.0f,
                                     nullptr, nullptr, 0)) {
    return;
  }
  for (size_t i = 0; i < self.size(); ++i) {
    self[i].copy_(tpx::ops::lerp(self[i], tensors1[i], weights[i]));
  }
}

// ---------------------------------------------------------------------------
// Group E: Reductions & Misc (_foreach_max, _foreach_powsum, _foreach_clone,
//                             _foreach_copy, _foreach_mm)
// ---------------------------------------------------------------------------

std::vector<Tensor> launch_foreach_reduction(const std::vector<Tensor>& self,
                                             uint32_t op_code,
                                             uint32_t flags,
                                             float ord_f,
                                             DType in_dt,
                                             DType out_dt) {
  const size_t n = self.size();
  const Device dev = self[0].device();
  std::vector<uint32_t> tg_starts(n, 0u);
  std::vector<uint32_t> tg_ends(n, 0u);
  uint32_t total_tgs = 0u;
  for (size_t i = 0; i < n; ++i) {
    tg_starts[i] = total_tgs;
    const int64_t numel = self[i].numel();
    if (numel > 0) {
      total_tgs += static_cast<uint32_t>(
          (numel + kForeachBatchChunkSize - 1) / kForeachBatchChunkSize);
    }
    tg_ends[i] = total_tgs;
  }

  Tensor flat_out = Tensor::zeros({static_cast<int64_t>(n)}, out_dt, dev);
  if (total_tgs > 0u) {
    Tensor partials =
        Tensor::empty({static_cast<int64_t>(total_tgs)}, DType::Float32, dev);
    const auto part_bo = foreach_mtl_buf_and_offset(partials);
    id<MTLBuffer> part_buf = part_bo.first;
    const NSUInteger part_off = part_bo.second;
    const auto out_bo = foreach_mtl_buf_and_offset(flat_out);
    id<MTLBuffer> out_buf = out_bo.first;
    const NSUInteger out_off = out_bo.second;

    id<MTLComputePipelineState> part_pso = get_cached_foreach_pso(
        "tp_foreach_reduce_partials_" + scalarToMetalTypeString(in_dt));
    id<MTLComputePipelineState> fin_pso = get_cached_foreach_pso(
        "tp_foreach_reduce_finalize_" + scalarToMetalTypeString(out_dt));
    const uint32_t fin_tptg = std::min<uint32_t>(
        256u, static_cast<uint32_t>([fin_pso maxTotalThreadsPerThreadgroup]));

    ForeachBatchMetaHost meta;
    std::memset(&meta, 0, sizeof(meta));
    meta.op_code = op_code;
    meta.flags = flags;
    meta.param0 = ord_f;

    const std::array<const std::vector<Tensor>*, 1> lists{&self};
    const std::array<MTLResourceUsage, 1> usages{MTLResourceUsageRead};

    MPSStream* stream = getCurrentMPSStream();
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
        encode_foreach_batches<1>(
            enc, part_pso, lists, usages, meta, nullptr, nullptr, 256u,
            [&](id<MTLComputeCommandEncoder> ce) {
              [ce setBuffer:part_buf offset:part_off atIndex:2];
            });

        [enc setComputePipelineState:fin_pso];
        for (size_t base = 0; base < n;
             base += static_cast<size_t>(kForeachBatchMaxTensors)) {
          const size_t count = std::min<size_t>(
              n - base, static_cast<size_t>(kForeachBatchMaxTensors));
          ForeachReduceFinalizeMetaHost fmeta;
          std::memset(&fmeta, 0, sizeof(fmeta));
          for (size_t k = 0; k < count; ++k) {
            fmeta.starts[k] = tg_starts[base + k];
            fmeta.ends[k] = tg_ends[base + k];
          }
          fmeta.op_code = op_code;
          fmeta.out_base = static_cast<uint32_t>(base);
          [enc setBuffer:part_buf offset:part_off atIndex:0];
          [enc setBuffer:out_buf offset:out_off atIndex:1];
          [enc setBytes:&fmeta length:sizeof(fmeta) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(count), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(fin_tptg, 1, 1)];
        }
      }
    });
  }

  std::vector<Tensor> result;
  result.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    result.push_back(flat_out.select(0, static_cast<int64_t>(i)));
  }
  return result;
}

std::vector<Tensor> foreach_max_mps(const std::vector<Tensor>& self) {
  ForeachNoGradGuard no_grad;
  if (self.empty()) return {};
  for (const Tensor& t : self) {
    if (t.numel() == 0) {
      TP_THROW(RuntimeError,
               "_foreach_max: cannot compute maximum on an empty tensor");
    }
  }
  DType dt = DType::Undefined;
  if (eligible_float_list(self, dt)) {
    return launch_foreach_reduction(self, 0u, 0u, 0.0f, dt, dt);
  }
  std::vector<Tensor> out;
  out.reserve(self.size());
  for (const Tensor& t : self) {
    out.push_back(tpx::ops::max(t));
  }
  return out;
}

std::vector<Tensor> foreach_powsum_scalar_mps(const std::vector<Tensor>& self,
                                              const Scalar& ord,
                                              std::optional<DType> dtype) {
  ForeachNoGradGuard no_grad;
  if (self.empty()) return {};
  DType in_dt = DType::Undefined;
  const DType out_dt =
      dtype.value_or(self[0].defined() ? self[0].dtype() : DType::Float32);
  if (is_real_scalar(ord) && eligible_float_list(self, in_dt) &&
      is_mps_float_dtype(out_dt) &&
      (out_dt == in_dt || out_dt == DType::Float32)) {
    const double p = ord.toDouble();
    if (std::isfinite(p)) {
      uint32_t flags = 3u;
      if (p == 2.0) {
        flags = 0u;
      } else if (p == 1.0) {
        flags = 1u;
      } else if (p == 0.0) {
        flags = 2u;
      }
      return launch_foreach_reduction(
          self, 1u, flags, static_cast<float>(p), in_dt, out_dt);
    }
  }
  std::vector<Tensor> out;
  out.reserve(self.size());
  for (const Tensor& t : self) {
    Tensor input = dtype.has_value() ? t.to(*dtype) : t;
    out.push_back(tpx::ops::sum(tpx::ops::pow(tpx::ops::abs(input), ord)));
  }
  return out;
}

bool launch_foreach_copy_batched(const std::vector<Tensor>& src,
                                 std::vector<Tensor>& out) {
  DType dt = DType::Undefined;
  if (!eligible_raw_copy_list(src, dt)) {
    return false;
  }
  out = alloc_contiguous_like(src);
  const std::string kernel = is_mps_float_dtype(dt)
      ? ("tp_foreach_unary_out_" + scalarToMetalTypeString(dt))
      : ("tp_foreach_copy_raw_" + scalarToMetalTypeString(dt));
  id<MTLComputePipelineState> pso = get_cached_foreach_pso(kernel);
  ForeachBatchMetaHost meta;
  std::memset(&meta, 0, sizeof(meta));
  meta.op_code = 30u;

  const std::array<const std::vector<Tensor>*, 2> lists{&src, &out};
  const std::array<MTLResourceUsage, 2> usages{
      MTLResourceUsageRead, MTLResourceUsageWrite};

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      encode_foreach_batches<2>(
          enc, pso, lists, usages, meta, nullptr, nullptr, 512u,
          [](id<MTLComputeCommandEncoder>) {});
    }
  });
  return true;
}

std::vector<Tensor> foreach_clone_mps(const std::vector<Tensor>& self,
                                      std::optional<int64_t> memory_format) {
  ForeachNoGradGuard no_grad;
  if (self.empty()) return {};
  const bool default_contig_fmt =
      !memory_format.has_value() ||
      *memory_format == static_cast<int64_t>(MemoryFormat::Contiguous) ||
      *memory_format == static_cast<int64_t>(MemoryFormat::Preserve);
  if (default_contig_fmt) {
    std::vector<Tensor> out;
    if (launch_foreach_copy_batched(self, out)) {
      return out;
    }
  }
  std::vector<Tensor> out;
  out.reserve(self.size());
  for (const Tensor& t : self) {
    out.push_back(tpx::ops::clone(t, memory_format));
  }
  return out;
}

std::vector<Tensor> foreach_copy_mps(const std::vector<Tensor>& self,
                                     const std::vector<Tensor>& src,
                                     bool /*non_blocking*/) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), src.size(), "_foreach_copy");
  if (self.empty()) return {};
  std::vector<Tensor> out;
  if (launch_foreach_copy_batched(src, out)) {
    return out;
  }
  out.reserve(src.size());
  for (const Tensor& s : src) {
    out.push_back(s.clone());
  }
  return out;
}

std::vector<Tensor> foreach_mm_mps(const std::vector<Tensor>& self,
                                   const std::vector<Tensor>& mat2) {
  ForeachNoGradGuard no_grad;
  check_equal_len(self.size(), mat2.size(), "_foreach_mm");
  std::vector<Tensor> out;
  out.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    out.push_back(self[i].mm(mat2[i]));
  }
  return out;
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(MPS, ForeachKernels) {
  // Group A: Multi-tensor optimizers (2)
  m.impl("_foreach_sgd", foreach_sgd_mps);
  m.impl("_foreach_adam", foreach_adam_mps);

  // Group B: Unary ops — 30 functional + 30 inplace (60)
  m.impl("_foreach_sqrt", foreach_sqrt_mps);
  m.impl("_foreach_sqrt_", foreach_sqrt_inplace_mps);
  m.impl("_foreach_rsqrt", foreach_rsqrt_mps);
  m.impl("_foreach_rsqrt_", foreach_rsqrt_inplace_mps);
  m.impl("_foreach_neg", foreach_neg_mps);
  m.impl("_foreach_neg_", foreach_neg_inplace_mps);
  m.impl("_foreach_abs", foreach_abs_mps);
  m.impl("_foreach_abs_", foreach_abs_inplace_mps);
  m.impl("_foreach_sign", foreach_sign_mps);
  m.impl("_foreach_sign_", foreach_sign_inplace_mps);
  m.impl("_foreach_reciprocal", foreach_reciprocal_mps);
  m.impl("_foreach_reciprocal_", foreach_reciprocal_inplace_mps);
  m.impl("_foreach_acos", foreach_acos_mps);
  m.impl("_foreach_acos_", foreach_acos_inplace_mps);
  m.impl("_foreach_asin", foreach_asin_mps);
  m.impl("_foreach_asin_", foreach_asin_inplace_mps);
  m.impl("_foreach_atan", foreach_atan_mps);
  m.impl("_foreach_atan_", foreach_atan_inplace_mps);
  m.impl("_foreach_ceil", foreach_ceil_mps);
  m.impl("_foreach_ceil_", foreach_ceil_inplace_mps);
  m.impl("_foreach_cos", foreach_cos_mps);
  m.impl("_foreach_cos_", foreach_cos_inplace_mps);
  m.impl("_foreach_cosh", foreach_cosh_mps);
  m.impl("_foreach_cosh_", foreach_cosh_inplace_mps);
  m.impl("_foreach_erf", foreach_erf_mps);
  m.impl("_foreach_erf_", foreach_erf_inplace_mps);
  m.impl("_foreach_erfc", foreach_erfc_mps);
  m.impl("_foreach_erfc_", foreach_erfc_inplace_mps);
  m.impl("_foreach_exp", foreach_exp_mps);
  m.impl("_foreach_exp_", foreach_exp_inplace_mps);
  m.impl("_foreach_expm1", foreach_expm1_mps);
  m.impl("_foreach_expm1_", foreach_expm1_inplace_mps);
  m.impl("_foreach_floor", foreach_floor_mps);
  m.impl("_foreach_floor_", foreach_floor_inplace_mps);
  m.impl("_foreach_frac", foreach_frac_mps);
  m.impl("_foreach_frac_", foreach_frac_inplace_mps);
  m.impl("_foreach_lgamma", foreach_lgamma_mps);
  m.impl("_foreach_lgamma_", foreach_lgamma_inplace_mps);
  m.impl("_foreach_log", foreach_log_mps);
  m.impl("_foreach_log_", foreach_log_inplace_mps);
  m.impl("_foreach_log10", foreach_log10_mps);
  m.impl("_foreach_log10_", foreach_log10_inplace_mps);
  m.impl("_foreach_log1p", foreach_log1p_mps);
  m.impl("_foreach_log1p_", foreach_log1p_inplace_mps);
  m.impl("_foreach_log2", foreach_log2_mps);
  m.impl("_foreach_log2_", foreach_log2_inplace_mps);
  m.impl("_foreach_round", foreach_round_mps);
  m.impl("_foreach_round_", foreach_round_inplace_mps);
  m.impl("_foreach_sigmoid", foreach_sigmoid_mps);
  m.impl("_foreach_sigmoid_", foreach_sigmoid_inplace_mps);
  m.impl("_foreach_sin", foreach_sin_mps);
  m.impl("_foreach_sin_", foreach_sin_inplace_mps);
  m.impl("_foreach_sinh", foreach_sinh_mps);
  m.impl("_foreach_sinh_", foreach_sinh_inplace_mps);
  m.impl("_foreach_tan", foreach_tan_mps);
  m.impl("_foreach_tan_", foreach_tan_inplace_mps);
  m.impl("_foreach_tanh", foreach_tanh_mps);
  m.impl("_foreach_tanh_", foreach_tanh_inplace_mps);
  m.impl("_foreach_trunc", foreach_trunc_mps);
  m.impl("_foreach_trunc_", foreach_trunc_inplace_mps);

  // Group C: Pointwise binary ops (60)
  // (_foreach_add_.Scalar, _foreach_mul_.Scalar, _foreach_mul_.Tensor live in
  //  FusedOptimizerKernels.mm)
  m.impl("_foreach_add.Scalar", foreach_add_scalar_mps);
  m.impl("_foreach_add.List", foreach_add_list_mps);
  m.impl("_foreach_add.ScalarList", foreach_add_scalar_list_mps);
  m.impl("_foreach_add.Tensor", foreach_add_tensor_mps);
  m.impl("_foreach_add_.List", foreach_add_list_inplace_mps);
  m.impl("_foreach_add_.ScalarList", foreach_add_scalar_list_inplace_mps);
  m.impl("_foreach_add_.Tensor", foreach_add_tensor_inplace_mps);

  m.impl("_foreach_sub.Scalar", foreach_sub_scalar_mps);
  m.impl("_foreach_sub.List", foreach_sub_list_mps);
  m.impl("_foreach_sub.ScalarList", foreach_sub_scalar_list_mps);
  m.impl("_foreach_sub.Tensor", foreach_sub_tensor_mps);
  m.impl("_foreach_sub_.Scalar", foreach_sub_scalar_inplace_mps);
  m.impl("_foreach_sub_.List", foreach_sub_list_inplace_mps);
  m.impl("_foreach_sub_.ScalarList", foreach_sub_scalar_list_inplace_mps);
  m.impl("_foreach_sub_.Tensor", foreach_sub_tensor_inplace_mps);

  m.impl("_foreach_mul.Scalar", foreach_mul_scalar_mps);
  m.impl("_foreach_mul.List", foreach_mul_list_mps);
  m.impl("_foreach_mul.ScalarList", foreach_mul_scalar_list_mps);
  m.impl("_foreach_mul.Tensor", foreach_mul_tensor_mps);
  m.impl("_foreach_mul_.List", foreach_mul_list_inplace_mps);
  m.impl("_foreach_mul_.ScalarList", foreach_mul_scalar_list_inplace_mps);

  m.impl("_foreach_div.Scalar", foreach_div_scalar_mps);
  m.impl("_foreach_div.List", foreach_div_list_mps);
  m.impl("_foreach_div.ScalarList", foreach_div_scalar_list_mps);
  m.impl("_foreach_div.Tensor", foreach_div_tensor_mps);
  m.impl("_foreach_div_.Scalar", foreach_div_scalar_inplace_mps);
  m.impl("_foreach_div_.List", foreach_div_list_inplace_mps);
  m.impl("_foreach_div_.ScalarList", foreach_div_scalar_list_inplace_mps);
  m.impl("_foreach_div_.Tensor", foreach_div_tensor_inplace_mps);

  m.impl("_foreach_pow.Scalar", foreach_pow_scalar_mps);
  m.impl("_foreach_pow.ScalarAndTensor", foreach_pow_scalar_and_tensor_mps);
  m.impl("_foreach_pow.List", foreach_pow_list_mps);
  m.impl("_foreach_pow.ScalarList", foreach_pow_scalar_list_mps);
  m.impl("_foreach_pow_.Scalar", foreach_pow_scalar_inplace_mps);
  m.impl("_foreach_pow_.List", foreach_pow_list_inplace_mps);
  m.impl("_foreach_pow_.ScalarList", foreach_pow_scalar_list_inplace_mps);

  m.impl("_foreach_clamp_min.Scalar", foreach_clamp_min_scalar_mps);
  m.impl("_foreach_clamp_min_.Scalar", foreach_clamp_min_scalar_inplace_mps);
  m.impl("_foreach_clamp_min.List", foreach_clamp_min_list_mps);
  m.impl("_foreach_clamp_min_.List", foreach_clamp_min_list_inplace_mps);
  m.impl("_foreach_clamp_min.ScalarList", foreach_clamp_min_scalar_list_mps);
  m.impl("_foreach_clamp_min_.ScalarList", foreach_clamp_min_scalar_list_inplace_mps);

  m.impl("_foreach_clamp_max.Scalar", foreach_clamp_max_scalar_mps);
  m.impl("_foreach_clamp_max_.Scalar", foreach_clamp_max_scalar_inplace_mps);
  m.impl("_foreach_clamp_max.List", foreach_clamp_max_list_mps);
  m.impl("_foreach_clamp_max_.List", foreach_clamp_max_list_inplace_mps);
  m.impl("_foreach_clamp_max.ScalarList", foreach_clamp_max_scalar_list_mps);
  m.impl("_foreach_clamp_max_.ScalarList", foreach_clamp_max_scalar_list_inplace_mps);

  m.impl("_foreach_maximum.Scalar", foreach_maximum_scalar_mps);
  m.impl("_foreach_maximum_.Scalar", foreach_maximum_scalar_inplace_mps);
  m.impl("_foreach_maximum.List", foreach_maximum_list_mps);
  m.impl("_foreach_maximum_.List", foreach_maximum_list_inplace_mps);
  m.impl("_foreach_maximum.ScalarList", foreach_maximum_scalar_list_mps);
  m.impl("_foreach_maximum_.ScalarList", foreach_maximum_scalar_list_inplace_mps);

  m.impl("_foreach_minimum.Scalar", foreach_minimum_scalar_mps);
  m.impl("_foreach_minimum_.Scalar", foreach_minimum_scalar_inplace_mps);
  m.impl("_foreach_minimum.List", foreach_minimum_list_mps);
  m.impl("_foreach_minimum_.List", foreach_minimum_list_inplace_mps);
  m.impl("_foreach_minimum.ScalarList", foreach_minimum_scalar_list_mps);
  m.impl("_foreach_minimum_.ScalarList", foreach_minimum_scalar_list_inplace_mps);

  // Group D: Ternary ops (18)
  m.impl("_foreach_addcmul.Scalar", foreach_addcmul_scalar_mps);
  m.impl("_foreach_addcmul_.Scalar", foreach_addcmul_scalar_inplace_mps);
  m.impl("_foreach_addcmul.ScalarList", foreach_addcmul_scalar_list_mps);
  m.impl("_foreach_addcmul_.ScalarList", foreach_addcmul_scalar_list_inplace_mps);
  m.impl("_foreach_addcmul.Tensor", foreach_addcmul_tensor_mps);
  m.impl("_foreach_addcmul_.Tensor", foreach_addcmul_tensor_inplace_mps);

  m.impl("_foreach_addcdiv.Scalar", foreach_addcdiv_scalar_mps);
  m.impl("_foreach_addcdiv_.Scalar", foreach_addcdiv_scalar_inplace_mps);
  m.impl("_foreach_addcdiv.ScalarList", foreach_addcdiv_scalar_list_mps);
  m.impl("_foreach_addcdiv_.ScalarList", foreach_addcdiv_scalar_list_inplace_mps);
  m.impl("_foreach_addcdiv.Tensor", foreach_addcdiv_tensor_mps);
  m.impl("_foreach_addcdiv_.Tensor", foreach_addcdiv_tensor_inplace_mps);

  m.impl("_foreach_lerp.Scalar", foreach_lerp_scalar_mps);
  m.impl("_foreach_lerp_.Scalar", foreach_lerp_scalar_inplace_mps);
  m.impl("_foreach_lerp.List", foreach_lerp_list_mps);
  m.impl("_foreach_lerp_.List", foreach_lerp_list_inplace_mps);
  m.impl("_foreach_lerp.ScalarList", foreach_lerp_scalar_list_mps);
  m.impl("_foreach_lerp_.ScalarList", foreach_lerp_scalar_list_inplace_mps);

  // Group E: Reductions & Misc (5)
  m.impl("_foreach_max", foreach_max_mps);
  m.impl("_foreach_powsum.Scalar", foreach_powsum_scalar_mps);
  m.impl("_foreach_clone", foreach_clone_mps);
  m.impl("_foreach_copy", foreach_copy_mps);
  m.impl("_foreach_mm", foreach_mm_mps);
}

}  // namespace mps
}  // namespace tensorplay
