#include "BatchingKernels.h"

#include <algorithm>
#include <numeric>
#include <string>

#include "Context.h"
#include "AdvancedIndex.h"
#include "Autograd.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#define TENSORPLAY_INDEXING_SKIP_TENSOR_MEMBERS
#include "TensorIndexing.h"
#undef TENSORPLAY_INDEXING_SKIP_TENSOR_MEMBERS
#include "TransformDispatch.h"

namespace tensorplay {
namespace transform {
namespace batch {
namespace {

struct Operand {
    Tensor value;
    std::optional<int64_t> bdim;
    int64_t level = -1;
};

const Layer& layer_for(int64_t level) {
    static thread_local Layer selected;
    const auto stack = layer_stack();
    for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
        if (it->level == level) {
            selected = *it;
            return selected;
        }
    }
    TP_THROW(RuntimeError, "batch tensor refers to an inactive transform level");
}

Operand unwrap_operand(const Tensor& input) {
    const auto active = current_layer();
    TP_CHECK(active.has_value(), "batch tensor refers to an inactive transform");
    if (!input.is_batched() || input.batch_level() != active->level) {
        return {input, std::nullopt, -1};
    }
    const int64_t level = active->level;
    auto unwrapped = unwrap_at_level(input, level);
    if (!std::get<1>(unwrapped).has_value()) {
        TP_THROW(RuntimeError, "failed to unwrap a batch tensor");
    }
    Tensor value = std::get<0>(unwrapped);
    return {std::move(value), std::get<1>(unwrapped), level};
}

int64_t normalize_dim(int64_t dim, int64_t ndim) {
    if (dim < 0) dim += ndim;
    if (dim < 0 || dim >= ndim) {
        TP_THROW(IndexError, "batch rule dimension is out of range");
    }
    return dim;
}

Tensor move_to_front(const Tensor& value, int64_t dim) {
    if (dim == 0) return value;
    return value.movedim(dim, 0);
}

template <typename Return, typename... Args>
Return call_next(const char* op, const Tensor& device_source, Args... args);

Tensor expand_unbatched(const Tensor& value, int64_t batch_size,
                        const std::vector<int64_t>& target_shape) {
    std::vector<int64_t> shape;
    shape.reserve(target_shape.size() + 1);
    shape.push_back(batch_size);
    shape.insert(shape.end(), target_shape.begin(), target_shape.end());
    // Dispatch onward instead of calling the view operators directly: a batch
    // rule runs above the transform layer, and going back through dispatch
    // restores the autograd layer so a primal that requires gradients keeps
    // its history.
    Tensor expanded = call_next<Tensor, const Tensor&, int64_t>(
        "unsqueeze", value, value, 0);
    return call_next<Tensor, const Tensor&, const std::vector<int64_t>&, bool>(
        "expand", expanded, expanded, shape, false);
}

std::vector<int64_t> logical_shape(const Operand& operand) {
    auto physical = static_cast<std::vector<int64_t>>(operand.value.shape());
    if (!operand.bdim.has_value()) return physical;
    const int64_t dim = *operand.bdim;
    if (dim < 0 || dim >= static_cast<int64_t>(physical.size())) {
        TP_THROW(RuntimeError, "batch dimension is inconsistent with tensor metadata");
    }
    physical.erase(physical.begin() + dim);
    return physical;
}

// Unwrap an operand only when it is batched at `level`; tensors batched at
// other levels keep their wrapper, so their public shape hides their own
// batch dim and the underlying operator re-dispatches through their level.
Operand operand_at_level(const Tensor& input, int64_t level) {
    if (!input.is_batched() || input.batch_level() != level) {
        return {input, std::nullopt, -1};
    }
    auto unwrapped = unwrap_at_level(input, level);
    if (!std::get<1>(unwrapped).has_value()) {
        TP_THROW(RuntimeError, "failed to unwrap a batch tensor");
    }
    return {std::get<0>(unwrapped), std::get<1>(unwrapped), level};
}

// Move the batch dim to the front and insert 1-sized dims right after it so
// the batch-dim-free rank reaches `logical_rank`.  Only operands mapped at
// the current level are padded; rank alignment from the right then lets the
// underlying operator broadcast the batch dim against everything else.
Tensor pad_to_logical_rank(const Tensor& value, int64_t bdim,
                           int64_t logical_rank) {
    Tensor front = move_to_front(value, bdim);
    const int64_t logical = front.dim() - 1;
    if (logical >= logical_rank) {
        return front;
    }
    std::vector<int64_t> shape;
    shape.reserve(static_cast<size_t>(logical_rank + 1));
    shape.push_back(front.size(0));
    for (int64_t i = logical; i < logical_rank; ++i) {
        shape.push_back(1);
    }
    for (int64_t d = 1; d < front.dim(); ++d) {
        shape.push_back(front.size(static_cast<size_t>(d)));
    }
    return tpx::ops::view(front, shape);
}

// Broadcast two operands at the current level: mapped batch dims move to the
// front, mapped operands are padded with 1s so both logical ranks match, and
// the underlying operator performs the elementwise broadcast.  Operands
// without a batch dim at this level — plain tensors, or tensors batched at
// outer levels whose public shape already hides their own batch dim — pass
// through unchanged so the operator re-dispatches through their level.
std::pair<Tensor, Tensor> broadcast_values(const Operand& left,
                                           const Operand& right) {
    const int64_t left_rank = static_cast<int64_t>(left.value.dim()) -
        (left.bdim.has_value() ? 1 : 0);
    const int64_t right_rank = static_cast<int64_t>(right.value.dim()) -
        (right.bdim.has_value() ? 1 : 0);
    const int64_t max_rank = std::max(left_rank, right_rank);
    Tensor left_value = left.bdim.has_value()
        ? pad_to_logical_rank(left.value, *left.bdim, max_rank)
        : left.value;
    Tensor right_value = right.bdim.has_value()
        ? pad_to_logical_rank(right.value, *right.bdim, max_rank)
        : right.value;
    if (left.bdim.has_value() && right.bdim.has_value() &&
        left_value.size(0) != right_value.size(0)) {
        TP_THROW(RuntimeError,
                 "operands mapped at the same level disagree on batch size: ",
                 left_value.size(0), " vs ", right_value.size(0));
    }
    return {std::move(left_value), std::move(right_value)};
}

// The key the step below a batch rule dispatches at.  An op that records
// nothing (sign, the fills, the composites) has no autograd kernel: its own
// wrapper goes straight to the backend, and so does the step here.
DispatchKey next_key(const OperatorHandle& handle, DispatchKey key) {
    return is_autograd_key(key) && !handle.getKernel(key) ? toBackendKey(key) : key;
}

template <typename Return, typename... Args>
Return call_next(const char* op, const Tensor& device_source, Args... args) {
    DispatchKey dispatch_key = dispatchKeyForTensorArgs(args...);
    if (dispatch_key == DispatchKey::EndOfKeys) {
        dispatch_key = computeDispatchKey(device_source.device());
    }
    const OperatorHandle handle = Dispatcher::singleton().findHandle(op);
    return DispatchStub<Return, Args...>::call(
        handle, next_key(handle, dispatch_key),
        std::forward<Args>(args)...);
}

template <typename Return, typename... Args>
Return call_device(const char* op, const Device& device, Args... args) {
    return DispatchStub<Return, Args...>::call(
        std::string(op), computeDispatchKey(device),
        std::forward<Args>(args)...);
}

Layer current_vmap_layer() {
    const auto active = current_layer();
    if (!active.has_value() || active->kind != Kind::Vmap) {
        TP_THROW(RuntimeError, "random batch rule requires an active vectorizing layer");
    }
    return *active;
}

void check_randomness(const Layer& layer) {
    if (layer.randomness == Randomness::Error) {
        TP_THROW(RuntimeError,
                 "random operations are not allowed under randomness=error");
    }
}

DType resolve_random_dtype(const std::optional<DType>& dtype) {
    if (dtype.has_value() && *dtype != DType::Undefined) return *dtype;
    return globalContext().defaultDType();
}

Device resolve_random_device(const std::optional<Device>& device) {
    return device.has_value() ? *device : globalContext().defaultDevice();
}

std::vector<int64_t> prepend_batch_size(const std::vector<int64_t>& shape,
                                        int64_t batch_size) {
    std::vector<int64_t> physical;
    physical.reserve(shape.size() + 1);
    physical.push_back(batch_size);
    physical.insert(physical.end(), shape.begin(), shape.end());
    return physical;
}

int64_t strided_storage_size(const std::vector<int64_t>& size,
                             const std::vector<int64_t>& stride) {
    TP_CHECK(size.size() == stride.size(),
             "new_empty_strided(sizes, strides): dimensionality of sizes (",
             size.size(), ") must match dimensionality of strides (",
             stride.size(), ")");
    int64_t storage_size = 1;
    for (size_t dim = 0; dim < size.size(); ++dim) {
        if (size[dim] == 0) {
            return 0;
        }
        storage_size += (size[dim] - 1) * stride[dim];
    }
    return storage_size;
}

Tensor expand_same_random(Tensor sample, const Layer& layer) {
    const auto shape = static_cast<std::vector<int64_t>>(sample.shape());
    Tensor expanded = sample.unsqueeze(0).expand(
        prepend_batch_size(shape, layer.batch_size));
    return make_batched(expanded, 0, layer.level);
}

Tensor random_factory(const char* op, const std::vector<int64_t>& shape,
                      std::optional<DType> dtype,
                      std::optional<Device> device) {
    const Layer layer = current_vmap_layer();
    check_randomness(layer);
    const Device target = resolve_random_device(device);
    if (layer.randomness == Randomness::Different) {
        Tensor result = call_device<Tensor, const std::vector<int64_t>&,
                                    std::optional<DType>, std::optional<Device>>(
            op, target, prepend_batch_size(shape, layer.batch_size), dtype,
            device);
        return make_batched(result, 0, layer.level);
    }
    Tensor sample = call_device<Tensor, const std::vector<int64_t>&,
                                std::optional<DType>, std::optional<Device>>(
        op, target, shape, dtype, device);
    return expand_same_random(std::move(sample), layer);
}

Tensor random_int_factory(const char* op, int64_t low, int64_t high,
                          const std::vector<int64_t>& shape, DType dtype,
                          std::optional<Device> device) {
    const Layer layer = current_vmap_layer();
    check_randomness(layer);
    const Device target = resolve_random_device(device);
    if (layer.randomness == Randomness::Different) {
        Tensor result = call_device<Tensor, int64_t, int64_t,
                                    const std::vector<int64_t>&, DType,
                                    std::optional<Device>>(
            op, target, low, high,
            prepend_batch_size(shape, layer.batch_size), dtype, device);
        return make_batched(result, 0, layer.level);
    }
    Tensor sample = call_device<Tensor, int64_t, int64_t,
                                const std::vector<int64_t>&, DType,
                                std::optional<Device>>(
        op, target, low, high, shape, dtype, device);
    return expand_same_random(std::move(sample), layer);
}

Tensor randperm_factory(int64_t n, DType dtype,
                        std::optional<Device> device) {
    const Layer layer = current_vmap_layer();
    check_randomness(layer);
    const Device target = resolve_random_device(device);
    const auto sample = [&]() {
        return call_device<Tensor, int64_t, DType, std::optional<Device>>(
            "randperm", target, n, dtype, device);
    };
    if (layer.randomness != Randomness::Different) {
        return expand_same_random(sample(), layer);
    }
    if (layer.batch_size == 0) {
        Tensor empty(std::vector<int64_t>{0, n}, dtype, target);
        return make_batched(empty, 0, layer.level);
    }
    std::vector<Tensor> values;
    values.reserve(static_cast<size_t>(layer.batch_size));
    for (int64_t i = 0; i < layer.batch_size; ++i) {
        values.push_back(sample());
    }
    Tensor result = call_device<Tensor, const std::vector<Tensor>&, int64_t>(
        "stack", target, values, 0);
    return make_batched(result, 0, layer.level);
}

Tensor random_like_factory(const char* op, const Tensor& input,
                           DType dtype, std::optional<Device> device) {
    const Layer active = current_vmap_layer();
    check_randomness(active);
    const DType output_dtype = dtype == DType::Undefined ? input.dtype() : dtype;
    const auto call = [&](const Tensor& value) {
        return call_next<Tensor, const Tensor&, DType, std::optional<Device>>(
            op, value, value, output_dtype, device);
    };

    if (input.is_batched() && input.batch_level() == active.level) {
        Operand operand = unwrap_operand(input);
        if (active.randomness == Randomness::Different) {
            Tensor result = call(operand.value);
            return make_batched(result, *operand.bdim, active.level);
        }
        Tensor sample = call_next<Tensor, const Tensor&, int64_t, int64_t>(
        "select.int", operand.value, operand.value, *operand.bdim, 0);
        sample = call(sample);
        Tensor expanded = sample.unsqueeze(*operand.bdim).expand(
            static_cast<std::vector<int64_t>>(operand.value.shape()));
        return make_batched(expanded, *operand.bdim, active.level);
    }

    if (active.randomness == Randomness::Same) {
        return expand_same_random(call(input), active);
    }
    Tensor template_value = input.unsqueeze(0).expand(
        prepend_batch_size(static_cast<std::vector<int64_t>>(input.shape()),
                           active.batch_size));
    Tensor result = call(template_value);
    return make_batched(result, 0, active.level);
}

template <typename Function>
Tensor random_like_impl(const Tensor& input, DType dtype,
                        std::optional<Device> device, Function&& call) {
    const Layer active = current_vmap_layer();
    check_randomness(active);
    const DType output_dtype = dtype == DType::Undefined ? input.dtype() : dtype;
    if (input.is_batched() && input.batch_level() == active.level) {
        Operand operand = unwrap_operand(input);
        if (active.randomness == Randomness::Different) {
            return make_batched(call(operand.value, output_dtype, device),
                                *operand.bdim, active.level);
        }
        Tensor sample = call_next<Tensor, const Tensor&, int64_t, int64_t>(
        "select.int", operand.value, operand.value, *operand.bdim, 0);
        sample = call(sample, output_dtype, device);
        Tensor expanded = sample.unsqueeze(*operand.bdim).expand(
            static_cast<std::vector<int64_t>>(operand.value.shape()));
        return make_batched(expanded, *operand.bdim, active.level);
    }
    if (active.randomness == Randomness::Same) {
        return expand_same_random(call(input, output_dtype, device), active);
    }
    Tensor template_value = input.unsqueeze(0).expand(
        prepend_batch_size(static_cast<std::vector<int64_t>>(input.shape()),
                           active.batch_size));
    return make_batched(call(template_value, output_dtype, device), 0,
                        active.level);
}

template <typename Function>
Tensor unary_impl(const Tensor& input, Function&& call) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "unary batch rule received an unbatched operand");
    }
    Tensor result = call(operand.value);
    return make_batched(result, *operand.bdim, operand.level);
}

template <typename Function>
Tensor binary_impl(const Tensor& left, const Tensor& right,
                   Function&& call) {
    // Each invocation peels only the innermost mapped level; operands batched
    // at outer levels keep their wrapper and re-dispatch through call_next,
    // which routes them to their own level's batch rule.  The result therefore
    // can itself still be batched at an outer level when this level's tag is
    // attached on top of it.
    const int64_t left_level = left.defined() && left.is_batched()
        ? left.batch_level() : -1;
    const int64_t right_level = right.defined() && right.is_batched()
        ? right.batch_level() : -1;
    const int64_t level = std::max(left_level, right_level);
    if (level < 0) {
        TP_THROW(RuntimeError, "binary batch rule received no mapped operand");
    }
    auto values = broadcast_values(operand_at_level(left, level),
                                   operand_at_level(right, level));
    Tensor result = call(values.first, values.second);
    return make_batched(result, 0, level);
}

} // namespace

Tensor unary(const char* op, const Tensor& input) {
    return unary_impl(input, [&](const Tensor& value) {
        return call_next<Tensor, const Tensor&>(op, value, value);
    });
}

Tensor binary(const char* op, const Tensor& left, const Tensor& right) {
    return binary_impl(left, right, [&](const Tensor& a, const Tensor& b) {
        return call_next<Tensor, const Tensor&, const Tensor&>(op, a, a, b);
    });
}

Tensor binary_alpha(const char* op, const Tensor& left, const Tensor& right,
                    Scalar alpha) {
    return binary_impl(left, right,
                       [&](const Tensor& a, const Tensor& b) {
        return call_next<Tensor, const Tensor&, const Tensor&, Scalar>(
            op, a, a, b, alpha);
    });
}

Tensor scalar(const char* op, const Tensor& input, Scalar value) {
    return unary_impl(input, [&](const Tensor& base) {
        return call_next<Tensor, const Tensor&, Scalar>(op, base, base, value);
    });
}

// Scalar-first overload: the constant is the leading argument of the op, so
// the re-dispatch order flips while the batch dimension still comes from the
// mapped operand.
Tensor scalar_left(const char* op, const Tensor& input, Scalar value) {
    return unary_impl(input, [&](const Tensor& base) {
        return call_next<Tensor, Scalar, const Tensor&>(op, base, value, base);
    });
}

Tensor scalar_alpha(const char* op, const Tensor& input, Scalar value,
                    Scalar alpha) {
    return unary_impl(input, [&](const Tensor& base) {
        return call_next<Tensor, const Tensor&, Scalar, Scalar>(
            op, base, base, value, alpha);
    });
}

Tensor tensor_pow(const Tensor& left, const Tensor& right) {
    return binary_impl(left, right,
                       [&](const Tensor& a, const Tensor& b) {
        return call_next<Tensor, const Tensor&, const Tensor&>(
            "pow.Tensor_Tensor", a, a, b);
    });
}

Tensor sum_all(const Tensor& input, DType dtype) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "sum batch rule received an unbatched operand");
    }
    const int64_t actual_bdim = *operand.bdim;
    const int64_t level = operand.level;
    const int64_t ndim = operand.value.dim();
    std::vector<int64_t> dims;
    dims.reserve(static_cast<size_t>(std::max<int64_t>(0, ndim - 1)));
    for (int64_t dim = 0; dim < ndim; ++dim) {
        if (dim != actual_bdim) dims.push_back(dim);
    }
    if (dims.empty()) {
        // The per-sample value is 0-d (the only physical dim is the batch
        // dim), so summing it leaves the batched value unchanged.
        return input;
    }
    Tensor result = call_next<Tensor, const Tensor&, const std::vector<int64_t>&,
                                 bool, DType>(
        "sum.dim_IntList", operand.value, operand.value, dims, false, dtype);
    return make_batched(result, 0, level);
}

Tensor sum_dim(const Tensor& input, const std::vector<int64_t>& dims,
               bool keepdim, DType dtype) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "sum batch rule received an unbatched operand");
    }
    const int64_t old_bdim = *operand.bdim;
    const int64_t level = operand.level;
    if (input.dim() == 0) {
        // A zero-dim sample is its own sum: reduce a trailing unit axis,
        // which also applies the requested result type.
        for (int64_t d : dims) normalize_dim(d, 1);
        const Tensor value = operand.value.unsqueeze(-1);
        Tensor result = call_next<Tensor, const Tensor&, const std::vector<int64_t>&,
                                     bool, DType>(
            "sum.dim_IntList", value, value, std::vector<int64_t>{value.dim() - 1},
            false, dtype);
        return make_batched(result, old_bdim, level);
    }
    // An empty list sums every dimension of each sample, never the batch one.
    std::vector<int64_t> public_dims = dims;
    if (public_dims.empty()) {
        for (int64_t d = 0; d < input.dim(); ++d) public_dims.push_back(d);
    }
    std::vector<int64_t> actual_dims;
    actual_dims.reserve(public_dims.size());
    for (int64_t dim : public_dims) {
        const int64_t public_dim = normalize_dim(dim, input.dim());
        const int64_t actual = public_dim < old_bdim ? public_dim : public_dim + 1;
        if (std::find(actual_dims.begin(), actual_dims.end(), actual) == actual_dims.end()) {
            actual_dims.push_back(actual);
        }
    }
    Tensor result = call_next<Tensor, const Tensor&, const std::vector<int64_t>&,
                                 bool, DType>(
        "sum.dim_IntList", operand.value, operand.value, actual_dims,
        keepdim, dtype);
    int64_t result_bdim = old_bdim;
    if (!keepdim) {
        result_bdim -= static_cast<int64_t>(std::count_if(
            actual_dims.begin(), actual_dims.end(),
            [old_bdim](int64_t dim) { return dim < old_bdim; }));
    }
    return make_batched(result, result_bdim, level);
}

Tensor view(const Tensor& input, const std::vector<int64_t>& shape) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "view batch rule received an unbatched operand");
    }
    const int64_t batch_size = layer_for(operand.level).batch_size;
    Tensor value = move_to_front(operand.value, *operand.bdim);
    std::vector<int64_t> physical_shape;
    physical_shape.reserve(shape.size() + 1);
    physical_shape.push_back(batch_size);
    physical_shape.insert(physical_shape.end(), shape.begin(), shape.end());
    Tensor result = call_next<Tensor, const Tensor&, const std::vector<int64_t>&>(
        "view", value, value, physical_shape);
    return make_batched(result, 0, operand.level);
}

Tensor permute(const Tensor& input, const std::vector<int64_t>& dims) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        return call_next<Tensor, const Tensor&, const std::vector<int64_t>&>(
            "permute", input, input, dims);
    }
    const int64_t logical_rank = input.dim();
    if (static_cast<int64_t>(dims.size()) != logical_rank) {
        TP_THROW(ValueError, "permute dimensions must cover every public dimension");
    }
    Tensor value = move_to_front(operand.value, *operand.bdim);
    std::vector<int64_t> physical_dims;
    physical_dims.reserve(dims.size() + 1);
    physical_dims.push_back(0);
    for (int64_t dim : dims) {
        physical_dims.push_back(normalize_dim(dim, logical_rank) + 1);
    }
    Tensor result = call_next<Tensor, const Tensor&, const std::vector<int64_t>&>(
        "permute", value, value, physical_dims);
    return make_batched(result, 0, operand.level);
}

Tensor transpose(const Tensor& input, int64_t dim0, int64_t dim1) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "transpose batch rule received an unbatched operand");
    }
    const int64_t ndim = input.dim();
    const int64_t public_dim0 = normalize_dim(dim0, ndim);
    const int64_t public_dim1 = normalize_dim(dim1, ndim);
    const int64_t actual_dim0 = public_dim0 < *operand.bdim
        ? public_dim0 : public_dim0 + 1;
    const int64_t actual_dim1 = public_dim1 < *operand.bdim
        ? public_dim1 : public_dim1 + 1;
    Tensor result = call_next<Tensor, const Tensor&, int64_t, int64_t>(
        "transpose", operand.value, operand.value, actual_dim0, actual_dim1);
    return make_batched(result, *operand.bdim, operand.level);
}

std::vector<int64_t> movedim_permutation(
    int64_t ndim, const std::vector<int64_t>& source,
    const std::vector<int64_t>& destination) {
    if (source.size() != destination.size()) {
        TP_THROW(ValueError, "movedim source and destination must have the same length");
    }
    std::vector<int64_t> normalized_source;
    std::vector<int64_t> normalized_destination;
    normalized_source.reserve(source.size());
    normalized_destination.reserve(destination.size());
    for (int64_t dim : source) {
        normalized_source.push_back(normalize_dim(dim, ndim));
    }
    for (int64_t dim : destination) {
        normalized_destination.push_back(normalize_dim(dim, ndim));
    }
    auto has_duplicate = [](const std::vector<int64_t>& dims) {
        std::vector<int64_t> sorted = dims;
        std::sort(sorted.begin(), sorted.end());
        return std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end();
    };
    if (has_duplicate(normalized_source) || has_duplicate(normalized_destination)) {
        TP_THROW(ValueError, "movedim source and destination must be unique");
    }
    std::vector<bool> source_seen(static_cast<size_t>(ndim), false);
    std::vector<bool> destination_seen(static_cast<size_t>(ndim), false);
    for (int64_t dim : normalized_source) source_seen[static_cast<size_t>(dim)] = true;
    for (int64_t dim : normalized_destination) {
        destination_seen[static_cast<size_t>(dim)] = true;
    }
    std::vector<int64_t> permutation(static_cast<size_t>(ndim), -1);
    for (size_t index = 0; index < normalized_source.size(); ++index) {
        permutation[static_cast<size_t>(normalized_destination[index])] =
            normalized_source[index];
    }
    int64_t cursor = 0;
    for (int64_t output_dim = 0; output_dim < ndim; ++output_dim) {
        if (destination_seen[static_cast<size_t>(output_dim)]) continue;
        while (cursor < ndim && source_seen[static_cast<size_t>(cursor)]) ++cursor;
        permutation[static_cast<size_t>(output_dim)] = cursor++;
    }
    return permutation;
}

Tensor movedim(const Tensor& input, const std::vector<int64_t>& source,
               const std::vector<int64_t>& destination) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "movedim batch rule received an unbatched operand");
    }
    return permute(input, movedim_permutation(input.dim(), source, destination));
}

Tensor reshape(const Tensor& input, const std::vector<int64_t>& shape) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "reshape batch rule received an unbatched operand");
    }
    const int64_t batch_size = layer_for(operand.level).batch_size;
    std::vector<int64_t> physical_shape;
    physical_shape.reserve(shape.size() + 1);
    physical_shape.push_back(batch_size);
    physical_shape.insert(physical_shape.end(), shape.begin(), shape.end());
    Tensor value = move_to_front(operand.value, *operand.bdim);
    Tensor result = call_next<Tensor, const Tensor&, const std::vector<int64_t>&>(
        "reshape", value, value, physical_shape);
    return make_batched(result, 0, operand.level);
}

Tensor expand(const Tensor& input, const std::vector<int64_t>& shape,
              bool implicit) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "expand batch rule received an unbatched operand");
    }
    const int64_t physical_rank = operand.value.dim();
    TP_CHECK(static_cast<int64_t>(shape.size()) >= physical_rank - 1,
             "expand: the number of sizes provided (", shape.size(),
             ") must be greater or equal to the number of dimensions in the tensor (",
             physical_rank - 1, ")");

    Tensor value = move_to_front(operand.value, *operand.bdim);
    const int64_t batch_size = value.size(0);
    std::vector<int64_t> physical_shape;
    physical_shape.reserve(shape.size() + 1);
    physical_shape.push_back(batch_size);
    physical_shape.insert(physical_shape.end(), shape.begin(), shape.end());

    const int64_t extra_dims =
        static_cast<int64_t>(shape.size()) - (physical_rank - 1);
    std::vector<int64_t> view_shape(physical_shape.size(), 1);
    view_shape[0] = batch_size;
    for (int64_t dim = 1; dim < physical_rank; ++dim) {
        view_shape[static_cast<size_t>(dim + extra_dims)] =
            value.size(static_cast<size_t>(dim));
    }
    value = call_next<Tensor, const Tensor&, const std::vector<int64_t>&>(
        "view", value, value, view_shape);
    Tensor result = call_next<Tensor, const Tensor&, const std::vector<int64_t>&,
                                 bool>(
        "expand", value, value, physical_shape, implicit);
    return make_batched(result, 0, operand.level);
}

Tensor squeeze(const Tensor& input) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "squeeze batch rule received an unbatched operand");
    }
    std::vector<int64_t> actual_dims;
    for (int64_t public_dim = 0; public_dim < input.dim(); ++public_dim) {
        const int64_t actual_dim = public_dim < *operand.bdim
            ? public_dim : public_dim + 1;
        if (operand.value.size(static_cast<size_t>(actual_dim)) == 1) {
            actual_dims.push_back(actual_dim);
        }
    }
    if (actual_dims.empty()) return input;
    Tensor result = call_next<Tensor, const Tensor&, const std::vector<int64_t>&>(
        "squeeze.dims", operand.value, operand.value, actual_dims);
    const int64_t result_bdim = *operand.bdim - static_cast<int64_t>(
        std::count_if(actual_dims.begin(), actual_dims.end(),
                      [bdim = *operand.bdim](int64_t dim) { return dim < bdim; }));
    return make_batched(result, result_bdim, operand.level);
}

Tensor squeeze_dim(const Tensor& input, int64_t dim) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "squeeze batch rule received an unbatched operand");
    }
    const int64_t public_dim = normalize_dim(dim, input.dim());
    const int64_t actual_dim = public_dim < *operand.bdim
        ? public_dim : public_dim + 1;
    if (operand.value.size(static_cast<size_t>(actual_dim)) != 1) return input;
    Tensor result = call_next<Tensor, const Tensor&, int64_t>(
        "squeeze.dim", operand.value, operand.value, actual_dim);
    const int64_t result_bdim = actual_dim < *operand.bdim
        ? *operand.bdim - 1 : *operand.bdim;
    return make_batched(result, result_bdim, operand.level);
}

Tensor squeeze_dims(const Tensor& input, const std::vector<int64_t>& dims) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "squeeze batch rule received an unbatched operand");
    }
    std::vector<int64_t> actual_dims;
    for (int64_t dim : dims) {
        const int64_t public_dim = normalize_dim(dim, input.dim());
        const int64_t actual_dim = public_dim < *operand.bdim
            ? public_dim : public_dim + 1;
        if (std::find(actual_dims.begin(), actual_dims.end(), actual_dim) ==
            actual_dims.end()) {
            actual_dims.push_back(actual_dim);
        }
    }
    std::sort(actual_dims.begin(), actual_dims.end());
    std::vector<int64_t> removed;
    for (int64_t actual_dim : actual_dims) {
        if (operand.value.size(static_cast<size_t>(actual_dim)) == 1) {
            removed.push_back(actual_dim);
        }
    }
    if (removed.empty()) return input;
    Tensor result = call_next<Tensor, const Tensor&, const std::vector<int64_t>&>(
        "squeeze.dims", operand.value, operand.value, removed);
    const int64_t result_bdim = *operand.bdim - static_cast<int64_t>(
        std::count_if(removed.begin(), removed.end(),
                      [bdim = *operand.bdim](int64_t dim) { return dim < bdim; }));
    return make_batched(result, result_bdim, operand.level);
}

Tensor unsqueeze(const Tensor& input, int64_t dim) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "unsqueeze batch rule received an unbatched operand");
    }
    const int64_t public_dim = normalize_dim(dim, input.dim() + 1);
    const int64_t actual_dim = public_dim <= *operand.bdim
        ? public_dim : public_dim + 1;
    Tensor result = call_next<Tensor, const Tensor&, int64_t>(
        "unsqueeze", operand.value, operand.value, actual_dim);
    const int64_t result_bdim = actual_dim <= *operand.bdim
        ? *operand.bdim + 1 : *operand.bdim;
    return make_batched(result, result_bdim, operand.level);
}

Tensor contiguous(const Tensor& input, int64_t memory_format) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "contiguous batch rule received an unbatched operand");
    }
    Tensor result = call_next<Tensor, const Tensor&, int64_t>(
        "contiguous", operand.value, operand.value, memory_format);
    return make_batched(result, *operand.bdim, operand.level);
}

Tensor select(const Tensor& input, int64_t dim, int64_t index) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "select batch rule received an unbatched operand");
    }
    const int64_t public_dim = normalize_dim(dim, input.dim());
    const int64_t actual_dim = public_dim < *operand.bdim ? public_dim : public_dim + 1;
    Tensor result = call_next<Tensor, const Tensor&, int64_t, int64_t>(
        "select.int", operand.value, operand.value, actual_dim, index);
    const int64_t result_bdim = actual_dim < *operand.bdim
        ? *operand.bdim - 1 : *operand.bdim;
    return make_batched(result, result_bdim, operand.level);
}

Tensor slice(const Tensor& input, int64_t dim,
             std::optional<int64_t> start, std::optional<int64_t> end,
             int64_t step) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "slice batch rule received an unbatched operand");
    }
    const int64_t public_dim = normalize_dim(dim, input.dim());
    const int64_t actual_dim = public_dim < *operand.bdim ? public_dim : public_dim + 1;
    Tensor result = call_next<Tensor, const Tensor&, int64_t,
                                 std::optional<int64_t>, std::optional<int64_t>, int64_t>(
        "slice.Tensor", operand.value, operand.value, actual_dim, start, end, step);
    return make_batched(result, actual_dim < *operand.bdim
                                    ? *operand.bdim : *operand.bdim,
                        operand.level);
}

Tensor index_select(const Tensor& input, int64_t dim, const Tensor& index) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "index_select batch rule received an unbatched operand");
    }
    if (index.is_batched()) {
        TP_THROW(NotImplementedError,
                 "index_select with a mapped index requires an index batch rule");
    }
    const int64_t public_dim = normalize_dim(dim, input.dim());
    const int64_t actual_dim = public_dim < *operand.bdim ? public_dim : public_dim + 1;
    Tensor result = call_next<Tensor, const Tensor&, int64_t, const Tensor&>(
        "index_select", operand.value, operand.value, actual_dim, index);
    return make_batched(result, actual_dim < *operand.bdim
                                    ? *operand.bdim : *operand.bdim,
                        operand.level);
}

Tensor narrow(const Tensor& input, int64_t dim, int64_t start, int64_t length) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "narrow batch rule received an unbatched operand");
    }
    const int64_t public_dim = normalize_dim(dim, input.dim());
    const int64_t actual_dim = public_dim < *operand.bdim
        ? public_dim : public_dim + 1;
    Tensor result = call_next<Tensor, const Tensor&, int64_t, int64_t, int64_t>(
        "narrow", operand.value, operand.value, actual_dim, start, length);
    return make_batched(result, *operand.bdim, operand.level);
}

std::pair<std::vector<Tensor>, int64_t> align_tensor_list(
    const std::vector<Tensor>& inputs) {
    const auto active = current_layer();
    if (!active.has_value()) {
        TP_THROW(RuntimeError, "tensor-list batch rule requires an active transform");
    }
    std::optional<Operand> mapped;
    std::vector<Operand> operands;
    operands.reserve(inputs.size());
    for (const Tensor& input : inputs) {
        Operand operand = unwrap_operand(input);
        if (operand.bdim.has_value() && !mapped.has_value()) mapped = operand;
        operands.push_back(std::move(operand));
    }
    if (!mapped.has_value()) {
        TP_THROW(RuntimeError, "tensor-list batch rule received no mapped operand");
    }
    const int64_t batch_size = active->batch_size;
    std::vector<Tensor> aligned;
    aligned.reserve(operands.size());
    for (const Operand& operand : operands) {
        if (operand.bdim.has_value()) {
            aligned.push_back(move_to_front(operand.value, *operand.bdim));
        } else {
            aligned.push_back(expand_unbatched(
                operand.value, batch_size, logical_shape(operand)));
        }
    }
    return {std::move(aligned), mapped->level};
}

Tensor cat(const std::vector<Tensor>& inputs, int64_t dim) {
    if (inputs.empty()) {
        TP_THROW(ValueError, "cat batch rule received an empty tensor list");
    }
    auto aligned = align_tensor_list(inputs);
    const int64_t logical_ndim = inputs.front().is_batched()
        ? inputs.front().dim() : aligned.first.front().dim() - 1;
    const int64_t public_dim = normalize_dim(dim, logical_ndim);
    Tensor result = call_next<Tensor, const std::vector<Tensor>&, int64_t>(
        "cat", aligned.first.front(), aligned.first, public_dim + 1);
    return make_batched(result, 0, aligned.second);
}

Tensor stack(const std::vector<Tensor>& inputs, int64_t dim) {
    if (inputs.empty()) {
        TP_THROW(ValueError, "stack batch rule received an empty tensor list");
    }
    auto aligned = align_tensor_list(inputs);
    const int64_t logical_ndim = inputs.front().is_batched()
        ? inputs.front().dim() : aligned.first.front().dim() - 1;
    const int64_t public_dim = normalize_dim(dim, logical_ndim + 1);
    Tensor result = call_next<Tensor, const std::vector<Tensor>&, int64_t>(
        "stack", aligned.first.front(), aligned.first, public_dim + 1);
    return make_batched(result, 0, aligned.second);
}

// Shared shape machinery for matmul-like rules.  Each operand unwraps only
// at the innermost mapped level; operands batched at outer levels keep their
// wrapper so their public shape hides their own batch dim and the matmul call
// re-dispatches through their level.  Mapped batch dims move to the front and
// the underlying matmul broadcasts mismatched batch extents.
std::pair<Tensor, Tensor> matmul_values(const Tensor& left, const Tensor& right,
                                        const Operand& a, const Operand& b) {
    Tensor a_value = a.bdim.has_value() ? move_to_front(a.value, *a.bdim)
                                        : left;
    Tensor b_value = b.bdim.has_value() ? move_to_front(b.value, *b.bdim)
                                        : right;
    return {std::move(a_value), std::move(b_value)};
}

Tensor mm(const Tensor& left, const Tensor& right) {
    const int64_t level = std::max(
        left.defined() && left.is_batched() ? left.batch_level() : -1,
        right.defined() && right.is_batched() ? right.batch_level() : -1);
    if (level < 0) {
        TP_THROW(RuntimeError, "mm batch rule received no mapped operand");
    }
    Operand a = operand_at_level(left, level);
    Operand b = operand_at_level(right, level);
    const int64_t left_rank =
        static_cast<int64_t>(a.value.dim()) - (a.bdim.has_value() ? 1 : 0);
    const int64_t right_rank =
        static_cast<int64_t>(b.value.dim()) - (b.bdim.has_value() ? 1 : 0);
    if (left_rank != 2 || right_rank != 2) {
        TP_THROW(RuntimeError,
                 "Shape mismatch: Got incorrect dims for mm(a, b). a has dim ",
                 left_rank, " and b has dim ", right_rank,
                 " but expected them to have dim 2 and dim 2");
    }
    auto values = matmul_values(left, right, a, b);
    Tensor result = call_next<Tensor, const Tensor&, const Tensor&>(
        "matmul", values.first, values.first, values.second);
    return make_batched(result, 0, level);
}

Tensor matmul(const Tensor& left, const Tensor& right) {
    const int64_t level = std::max(
        left.defined() && left.is_batched() ? left.batch_level() : -1,
        right.defined() && right.is_batched() ? right.batch_level() : -1);
    if (level < 0) {
        TP_THROW(RuntimeError,
                 "matmul batch rule received no mapped operand");
    }
    Operand a = operand_at_level(left, level);
    Operand b = operand_at_level(right, level);
    const int64_t left_ndim =
        static_cast<int64_t>(a.value.dim()) - (a.bdim.has_value() ? 1 : 0);
    const int64_t right_ndim =
        static_cast<int64_t>(b.value.dim()) - (b.bdim.has_value() ? 1 : 0);
    if (left_ndim == 1 && right_ndim == 1) {
        // Vector-vector product: mapped operands pair up through their batch
        // dims; an unmapped operand contracts against the transposed other.
        auto values = matmul_values(left, right, a, b);
        Tensor result;
        if (a.bdim.has_value() && b.bdim.has_value()) {
            Tensor a_col = call_next<Tensor, const Tensor&, int64_t>(
                "unsqueeze", values.first, values.first, -2);
            Tensor b_row = call_next<Tensor, const Tensor&, int64_t>(
                "unsqueeze", values.second, values.second, -1);
            Tensor product = call_next<Tensor, const Tensor&, const Tensor&>(
                "matmul", a_col, a_col, b_row);
            Tensor first = call_next<Tensor, const Tensor&, int64_t>(
                "squeeze.dim", product, product, -1);
            result = call_next<Tensor, const Tensor&, int64_t>(
                "squeeze.dim", first, first, -1);
        } else {
            // Exactly one operand is mapped.  The mapped 1-D operand acts as
            // a matrix whose leading dim is the batch: contract the plain
            // 1-D operand against it.
            if (b.bdim.has_value()) {
                Tensor b_mat = call_next<Tensor, const Tensor&, int64_t,
                                         int64_t>(
                    "transpose", values.second, values.second, 0, 1);
                result = call_next<Tensor, const Tensor&, const Tensor&>(
                    "matmul", values.first, values.first, b_mat);
            } else {
                result = call_next<Tensor, const Tensor&, const Tensor&>(
                    "matmul", values.first, values.first, values.second);
            }
        }
        return make_batched(result, 0, level);
    }
    auto values = matmul_values(left, right, a, b);
    auto unsqueeze_after_batch = [&](Tensor tensor, int64_t logical_rank,
                                     int64_t target_rank) {
        for (int64_t i = logical_rank; i < target_rank; ++i) {
            tensor = call_next<Tensor, const Tensor&, int64_t>(
                "unsqueeze", tensor, tensor, 1);
        }
        return tensor;
    };
    if (left_ndim == 1 && right_ndim >= 2) {
        // Batched 1-D left against an unbatched 2-D matrix is a single 2-D GEMM.
        if (a.bdim.has_value() && !b.bdim.has_value() && right_ndim == 2) {
            Tensor result = call_next<Tensor, const Tensor&, const Tensor&>(
                "matmul", values.first, values.first, values.second);
            return make_batched(result, 0, level);
        }
        Tensor a_mat = call_next<Tensor, const Tensor&, int64_t>(
            "unsqueeze", values.first, values.first, -2);
        const int64_t max_rank = std::max<int64_t>(2, right_ndim);
        if (a.bdim.has_value()) {
            a_mat = unsqueeze_after_batch(std::move(a_mat), 2, max_rank);
        }
        Tensor b_val = b.bdim.has_value()
            ? unsqueeze_after_batch(values.second, right_ndim, max_rank)
            : values.second;
        Tensor product = call_next<Tensor, const Tensor&, const Tensor&>(
            "matmul", a_mat, a_mat, b_val);
        Tensor result = call_next<Tensor, const Tensor&, int64_t>(
            "squeeze.dim", product, product, -2);
        return make_batched(result, 0, level);
    }
    // A mapped 1-D right operand contracts as a per-batch mat-vec against a
    // plain 2-D left operand: reshape to a matrix product over the
    // transposed batch, then lead the result with the batch dim.
    if (right_ndim == 1 && b.bdim.has_value() && !a.bdim.has_value() &&
        left_ndim == 2) {
        Tensor b_mat = call_next<Tensor, const Tensor&, int64_t, int64_t>(
            "transpose", values.second, values.second, 0, 1);
        Tensor product = call_next<Tensor, const Tensor&, const Tensor&>(
            "matmul", values.first, values.first, b_mat);
        Tensor result = call_next<Tensor, const Tensor&, int64_t, int64_t>(
            "transpose", product, product, 0, 1);
        return make_batched(result, 0, level);
    }
    if (right_ndim == 1 && left_ndim >= 2) {
        if (a.bdim.has_value() && !b.bdim.has_value()) {
            Tensor result = call_next<Tensor, const Tensor&, const Tensor&>(
                "matmul", values.first, values.first, values.second);
            return make_batched(result, 0, level);
        }
        Tensor b_mat = call_next<Tensor, const Tensor&, int64_t>(
            "unsqueeze", values.second, values.second, -1);
        const int64_t max_rank = std::max<int64_t>(left_ndim, 2);
        Tensor a_val = a.bdim.has_value()
            ? unsqueeze_after_batch(values.first, left_ndim, max_rank)
            : values.first;
        if (b.bdim.has_value()) {
            b_mat = unsqueeze_after_batch(std::move(b_mat), 2, max_rank);
        }
        Tensor product = call_next<Tensor, const Tensor&, const Tensor&>(
            "matmul", a_val, a_val, b_mat);
        Tensor result = call_next<Tensor, const Tensor&, int64_t>(
            "squeeze.dim", product, product, -1);
        return make_batched(result, 0, level);
    }
    const int64_t max_rank = std::max(left_ndim, right_ndim);
    Tensor a_val = a.bdim.has_value()
        ? unsqueeze_after_batch(values.first, left_ndim, max_rank)
        : values.first;
    Tensor b_val = b.bdim.has_value()
        ? unsqueeze_after_batch(values.second, right_ndim, max_rank)
        : values.second;
    Tensor result = call_next<Tensor, const Tensor&, const Tensor&>(
        "matmul", a_val, a_val, b_val);
    return make_batched(result, 0, level);
}

Tensor bmm(const Tensor& left, const Tensor& right) {
    const int64_t level = std::max(
        left.defined() && left.is_batched() ? left.batch_level() : -1,
        right.defined() && right.is_batched() ? right.batch_level() : -1);
    if (level < 0) {
        TP_THROW(RuntimeError, "bmm batch rule received no mapped operand");
    }
    Operand a = operand_at_level(left, level);
    Operand b = operand_at_level(right, level);
    const int64_t left_rank =
        static_cast<int64_t>(a.value.dim()) - (a.bdim.has_value() ? 1 : 0);
    const int64_t right_rank =
        static_cast<int64_t>(b.value.dim()) - (b.bdim.has_value() ? 1 : 0);
    if (left_rank != 3 || right_rank != 3) {
        TP_THROW(RuntimeError,
                 "Shape mismatch: Got incorrect dims for bmm(a, b). "
                 "a has dim ", left_rank, " and b has dim ", right_rank,
                 " but expected them to have dim 3 and dim 3");
    }
    auto values = matmul_values(left, right, a, b);
    Tensor result = call_next<Tensor, const Tensor&, const Tensor&>(
        "matmul", values.first, values.first, values.second);
    return make_batched(result, 0, level);
}

Tensor linear(const Tensor& input, const Tensor& weight,
              std::optional<Tensor> bias) {
    int64_t level = -1;
    if (input.defined() && input.is_batched()) {
        level = std::max(level, input.batch_level());
    }
    if (weight.defined() && weight.is_batched()) {
        level = std::max(level, weight.batch_level());
    }
    if (bias.has_value() && bias->defined() && bias->is_batched()) {
        level = std::max(level, bias->batch_level());
    }
    if (level < 0) {
        TP_THROW(RuntimeError, "linear batch rule received no mapped operand");
    }

    Operand input_operand = operand_at_level(input, level);
    Operand weight_operand = operand_at_level(weight, level);
    std::optional<Operand> bias_operand;
    if (bias.has_value() && bias->defined()) {
        bias_operand = operand_at_level(*bias, level);
    }

    const int64_t input_logical_ndim =
        static_cast<int64_t>(input_operand.value.dim()) -
        (input_operand.bdim.has_value() ? 1 : 0);
    const int64_t weight_logical_ndim =
        static_cast<int64_t>(weight_operand.value.dim()) -
        (weight_operand.bdim.has_value() ? 1 : 0);
    if (input_logical_ndim < 1) {
        TP_THROW(RuntimeError, "linear batch rule expects at least 1D input");
    }
    if (weight_logical_ndim != 2) {
        TP_THROW(RuntimeError, "linear batch rule expects a 2D weight");
    }

    Tensor input_value = input_operand.bdim.has_value()
        ? move_to_front(input_operand.value, *input_operand.bdim)
        : input_operand.value;
    Tensor weight_value = weight_operand.bdim.has_value()
        ? move_to_front(weight_operand.value, *weight_operand.bdim)
        : weight_operand.value;
    Tensor transposed_weight = call_next<Tensor, const Tensor&, int64_t, int64_t>(
        "transpose", weight_value, weight_value,
        weight_value.dim() - 2, weight_value.dim() - 1);

    Tensor result;
    if (weight_operand.bdim.has_value()) {
        if (input_logical_ndim == 1) {
            // Pair each batched/unbatched 1-D input vector with its matching
            // weight matrix slice without broadcasting (B, H_in) against
            // (B, H_in, H_out) into (B, B, H_out).
            Tensor input_row = call_next<Tensor, const Tensor&, int64_t>(
                "unsqueeze", input_value, input_value, -2);
            Tensor product = call_next<Tensor, const Tensor&, const Tensor&>(
                "matmul", input_row, input_row, transposed_weight);
            result = call_next<Tensor, const Tensor&, int64_t>(
                "squeeze.dim", product, product, -2);
        } else {
            // Align batched weight (B, H_in, H_out) to (B, 1, ..., H_in, H_out)
            // when logical input has leading batch/sequence dimensions.
            const int64_t target_dim = input_logical_ndim + 1;
            while (transposed_weight.dim() < target_dim) {
                transposed_weight = call_next<Tensor, const Tensor&, int64_t>(
                    "unsqueeze", transposed_weight, transposed_weight, 1);
            }
            result = call_next<Tensor, const Tensor&, const Tensor&>(
                "matmul", input_value, input_value, transposed_weight);
        }
    } else {
        // Keep unbatched 2-D weight unexpanded so 1-D batched input (B, H_in)
        // contracts via a single 2-D GEMM into (B, H_out), and higher-rank
        // batched or unbatched inputs broadcast naturally on the last dim.
        result = call_next<Tensor, const Tensor&, const Tensor&>(
            "matmul", input_value, input_value, transposed_weight);
    }

    if (bias_operand.has_value()) {
        if (bias_operand->bdim.has_value()) {
            Tensor bias_value = move_to_front(
                bias_operand->value, *bias_operand->bdim);
            const int64_t expected_batched_dim = input_logical_ndim + 1;
            while (bias_value.dim() < expected_batched_dim) {
                bias_value = call_next<Tensor, const Tensor&, int64_t>(
                    "unsqueeze", bias_value, bias_value, 1);
            }
            result = call_next<Tensor, const Tensor&, const Tensor&, Scalar>(
                "add.Tensor", result, result, bias_value, Scalar(1));
        } else {
            result = call_next<Tensor, const Tensor&, const Tensor&, Scalar>(
                "add.Tensor", result, result, bias_operand->value, Scalar(1));
        }
    }
    return make_batched(result, 0, level);
}

Tensor rand(const std::vector<int64_t>& shape, std::optional<DType> dtype,
            std::optional<Device> device) {
    return random_factory("rand", shape, dtype, device);
}

Tensor randn(const std::vector<int64_t>& shape, std::optional<DType> dtype,
             std::optional<Device> device) {
    return random_factory("randn", shape, dtype, device);
}

Tensor randint(int64_t low, int64_t high,
               const std::vector<int64_t>& shape, DType dtype,
               std::optional<Device> device) {
    return random_int_factory("randint", low, high, shape, dtype, device);
}

Tensor randperm(int64_t n, DType dtype, std::optional<Device> device) {
    return randperm_factory(n, dtype, device);
}

Tensor rand_like(const Tensor& input, DType dtype,
                 std::optional<Device> device) {
    return random_like_factory("rand_like", input, dtype, device);
}

Tensor randint_like(const Tensor& input, int64_t low, int64_t high,
                    DType dtype, std::optional<Device> device) {
    return random_like_impl(
        input, dtype, device,
        [&](const Tensor& value, DType output_dtype,
            std::optional<Device> output_device) {
            return call_next<Tensor, const Tensor&, int64_t, int64_t, DType,
                             std::optional<Device>>(
                "randint_like", value, value, low, high, output_dtype,
                output_device);
        });
}

Tensor randn_like(const Tensor& input, DType dtype,
                  std::optional<Device> device) {
    return random_like_factory("randn_like", input, dtype, device);
}

} // namespace batch
} // namespace transform
} // namespace tensorplay

namespace {

using namespace tensorplay;
using namespace tensorplay::transform::batch;
using tensorplay::transform::make_batched;
using tensorplay::transform::Layer;
using tensorplay::transform::Randomness;
using tensorplay::transform::current_layer;

#define TP_BATCH_UNARY(NAME, OP) \
    Tensor NAME(const Tensor& input) { return unary(OP, input); }
#define TP_BATCH_BINARY(NAME, OP) \
    Tensor NAME(const Tensor& left, const Tensor& right) { return binary(OP, left, right); }

TP_BATCH_UNARY(batch_neg, "neg")
TP_BATCH_UNARY(batch_negative, "negative")
TP_BATCH_UNARY(batch_abs, "abs")
TP_BATCH_UNARY(batch_exp, "exp")
TP_BATCH_UNARY(batch_log, "log")
TP_BATCH_UNARY(batch_sin, "sin")
TP_BATCH_UNARY(batch_cos, "cos")
TP_BATCH_UNARY(batch_sinh, "sinh")
TP_BATCH_UNARY(batch_cosh, "cosh")
TP_BATCH_UNARY(batch_tanh, "tanh")
TP_BATCH_UNARY(batch_sqrt, "sqrt")
TP_BATCH_UNARY(batch_rsqrt, "rsqrt")
TP_BATCH_UNARY(batch_sigmoid, "sigmoid")
TP_BATCH_UNARY(batch_relu, "relu")
TP_BATCH_UNARY(batch_floor, "floor")
TP_BATCH_UNARY(batch_ceil, "ceil")
TP_BATCH_UNARY(batch_round, "round")
TP_BATCH_UNARY(batch_trunc, "trunc")
TP_BATCH_UNARY(batch_erf, "erf")
TP_BATCH_UNARY(batch_erfc, "erfc")
TP_BATCH_UNARY(batch_log1p, "log1p")
TP_BATCH_UNARY(batch_expm1, "expm1")
TP_BATCH_UNARY(batch_bitwise_not, "bitwise_not")
// The conjugations, signs and reciprocals the backward formulas read.
TP_BATCH_UNARY(batch_conj, "conj")
TP_BATCH_UNARY(batch_resolve_conj, "resolve_conj")
TP_BATCH_UNARY(batch_conj_physical, "conj_physical")
TP_BATCH_UNARY(batch_conj_view, "_conj")
TP_BATCH_UNARY(batch_sgn, "sgn")
TP_BATCH_UNARY(batch_sign, "sign")
TP_BATCH_UNARY(batch_reciprocal, "reciprocal")
TP_BATCH_UNARY(batch_square, "square")

TP_BATCH_UNARY(batch_real, "real")
TP_BATCH_UNARY(batch_imag, "imag")
TP_BATCH_UNARY(batch_angle, "angle")
TP_BATCH_UNARY(batch_alias, "alias")
TP_BATCH_UNARY(batch_detach, "detach")
// view_as_real appends the (real, imaginary) dimension after the others.
TP_BATCH_UNARY(batch_view_as_real, "view_as_real")
TP_BATCH_UNARY(batch_acos, "acos")
TP_BATCH_UNARY(batch_acosh, "acosh")
TP_BATCH_UNARY(batch_asin, "asin")
TP_BATCH_UNARY(batch_asinh, "asinh")
TP_BATCH_UNARY(batch_atan, "atan")
TP_BATCH_UNARY(batch_atanh, "atanh")
TP_BATCH_UNARY(batch_tan, "tan")
TP_BATCH_UNARY(batch_deg2rad, "deg2rad")
TP_BATCH_UNARY(batch_rad2deg, "rad2deg")
TP_BATCH_UNARY(batch_digamma, "digamma")
TP_BATCH_UNARY(batch_lgamma, "lgamma")
TP_BATCH_UNARY(batch_erfinv, "erfinv")
TP_BATCH_UNARY(batch_exp2, "exp2")
TP_BATCH_UNARY(batch_log2, "log2")
TP_BATCH_UNARY(batch_log10, "log10")
TP_BATCH_UNARY(batch_frac, "frac")
TP_BATCH_UNARY(batch_sinc, "sinc")
TP_BATCH_UNARY(batch_i0, "i0")
TP_BATCH_UNARY(batch_isinf, "isinf")
TP_BATCH_UNARY(batch_isnan, "isnan")
TP_BATCH_UNARY(batch_isneginf, "isneginf")
TP_BATCH_UNARY(batch_isposinf, "isposinf")
TP_BATCH_UNARY(batch_signbit, "signbit")
TP_BATCH_UNARY(batch_hardsigmoid, "hardsigmoid")
TP_BATCH_UNARY(batch_hardswish, "hardswish")
TP_BATCH_UNARY(batch_mish, "mish")
TP_BATCH_UNARY(batch_silu, "silu")
TP_BATCH_UNARY(batch_special_entr, "special_entr")
TP_BATCH_UNARY(batch_special_erfcx, "special_erfcx")
TP_BATCH_UNARY(batch_special_i0e, "special_i0e")
TP_BATCH_UNARY(batch_special_i1, "special_i1")
TP_BATCH_UNARY(batch_special_i1e, "special_i1e")
TP_BATCH_UNARY(batch_special_ndtri, "special_ndtri")

// view_as_complex folds the last dimension, so the batch's goes first.
Tensor batch_view_as_complex(const Tensor& input) {
    Operand operand = unwrap_operand(input);
    TP_CHECK(operand.bdim.has_value(), "unary batch rule received an unbatched operand");
    TP_CHECK(operand.value.dim() > 1, "Input tensor must have one or more dimensions");
    Tensor value = move_to_front(operand.value, *operand.bdim);
    Tensor result = call_next<Tensor, const Tensor&>("view_as_complex", value, value);
    return make_batched(result, 0, operand.level);
}

// A pointwise op whose other arguments are not tensors keeps its operand's
// batch dimension and hands those arguments on unchanged.
template <typename... Extra>
Tensor unary_with(const char* op, const Tensor& input, Extra... extra) {
    return unary_impl(input, [&](const Tensor& value) {
        return call_next<Tensor, const Tensor&, Extra...>(op, value, value, extra...);
    });
}

Tensor batch_celu(const Tensor& input, const Scalar& alpha) {
    return unary_with<const Scalar&>("celu", input, alpha);
}

Tensor batch_elu(const Tensor& input, const Scalar& alpha, const Scalar& scale,
                 const Scalar& input_scale) {
    return unary_with<const Scalar&, const Scalar&, const Scalar&>(
        "elu", input, alpha, scale, input_scale);
}

Tensor batch_gelu(const Tensor& input, const std::string& approximate) {
    return unary_with<const std::string&>("gelu", input, approximate);
}

Tensor batch_hardshrink(const Tensor& input, const Scalar& lambd) {
    return unary_with<const Scalar&>("hardshrink", input, lambd);
}

Tensor batch_softshrink(const Tensor& input, const Scalar& lambd) {
    return unary_with<const Scalar&>("softshrink", input, lambd);
}

Tensor batch_hardtanh(const Tensor& input, const Scalar& min_val, const Scalar& max_val) {
    return unary_with<const Scalar&, const Scalar&>("hardtanh", input, min_val, max_val);
}

Tensor batch_leaky_relu(const Tensor& input, const Scalar& negative_slope) {
    return unary_with<const Scalar&>("leaky_relu", input, negative_slope);
}

Tensor batch_softplus(const Tensor& input, const Scalar& beta, const Scalar& threshold) {
    return unary_with<const Scalar&, const Scalar&>("softplus", input, beta, threshold);
}

Tensor batch_threshold(const Tensor& input, const Scalar& threshold, const Scalar& value) {
    return unary_with<const Scalar&, const Scalar&>("threshold", input, threshold, value);
}

Tensor batch_logit(const Tensor& input, const std::optional<Scalar>& eps) {
    return unary_with<const std::optional<Scalar>&>("logit", input, eps);
}

Tensor batch_mvlgamma(const Tensor& input, int64_t p) {
    return unary_with<int64_t>("mvlgamma", input, p);
}

Tensor batch_round_decimals(const Tensor& input, int64_t decimals) {
    return unary_with<int64_t>("round.decimals", input, decimals);
}

Tensor batch_nan_to_num(const Tensor& input, const Scalar& nan,
                        const std::optional<Scalar>& posinf,
                        const std::optional<Scalar>& neginf) {
    return unary_with<const Scalar&, const std::optional<Scalar>&, const std::optional<Scalar>&>(
        "nan_to_num", input, nan, posinf, neginf);
}

// A tensor filled like its operand keeps the operand's batch dimension.
// The dispatched schema leaves requires_grad to the caller's wrapper.
Tensor fill_like(const char* op, const Tensor& self, DType dtype,
                 std::optional<Device> device) {
    return unary_impl(self, [&](const Tensor& value) {
        return call_next<Tensor, const Tensor&, DType, std::optional<Device>>(
            op, value, value, dtype, device);
    });
}

Tensor batch_zeros_like(const Tensor& self, DType dtype, std::optional<Device> device) {
    return fill_like("zeros_like", self, dtype, device);
}

Tensor batch_ones_like(const Tensor& self, DType dtype, std::optional<Device> device) {
    return fill_like("ones_like", self, dtype, device);
}

Tensor batch_empty_like(const Tensor& self, DType dtype, std::optional<Device> device) {
    return fill_like("empty_like", self, dtype, device);
}

TP_BATCH_BINARY(batch_mul, "mul.Tensor")
TP_BATCH_BINARY(batch_div, "div.Tensor")
TP_BATCH_BINARY(batch_maximum, "maximum")
TP_BATCH_BINARY(batch_minimum, "minimum")
TP_BATCH_BINARY(batch_logical_and, "logical_and")
TP_BATCH_BINARY(batch_logical_or, "logical_or")
TP_BATCH_BINARY(batch_logical_xor, "logical_xor")
TP_BATCH_UNARY(batch_logical_not, "logical_not")
TP_BATCH_BINARY(batch_bitwise_and, "bitwise_and.Tensor")
TP_BATCH_BINARY(batch_bitwise_or, "bitwise_or.Tensor")
TP_BATCH_BINARY(batch_bitwise_xor, "bitwise_xor.Tensor")
TP_BATCH_BINARY(batch_bitwise_lshift, "bitwise_left_shift.Tensor")
TP_BATCH_BINARY(batch_bitwise_rshift, "bitwise_right_shift.Tensor")

Tensor batch_add(const Tensor& left, const Tensor& right, const Scalar& alpha) {
    return binary_alpha("add.Tensor", left, right, alpha);
}
Tensor batch_sub(const Tensor& left, const Tensor& right, const Scalar& alpha) {
    return binary_alpha("sub.Tensor", left, right, alpha);
}
Tensor batch_add_scalar(const Tensor& input, const Scalar& value, const Scalar& alpha) {
    return scalar_alpha("add.Scalar", input, value, alpha);
}
Tensor batch_sub_scalar(const Tensor& input, const Scalar& value, const Scalar& alpha) {
    return scalar_alpha("sub.Scalar", input, value, alpha);
}
Tensor batch_mul_scalar(const Tensor& input, const Scalar& value) {
    return scalar("mul.Scalar", input, value);
}
Tensor batch_div_scalar(const Tensor& input, const Scalar& value) {
    return scalar("div.Scalar", input, value);
}
Tensor batch_floor_divide_scalar(const Tensor& input, const Scalar& value) {
    return scalar("floor_divide.Scalar", input, value);
}
Tensor batch_remainder_scalar(const Tensor& input, const Scalar& value) {
    return scalar("remainder.Scalar", input, value);
}
Tensor batch_bitwise_and_scalar(const Tensor& input, const Scalar& value) {
    return scalar("bitwise_and.Scalar", input, value);
}
Tensor batch_bitwise_or_scalar(const Tensor& input, const Scalar& value) {
    return scalar("bitwise_or.Scalar", input, value);
}
Tensor batch_bitwise_xor_scalar(const Tensor& input, const Scalar& value) {
    return scalar("bitwise_xor.Scalar", input, value);
}
Tensor batch_bitwise_lshift_scalar(const Tensor& input, const Scalar& value) {
    return scalar("bitwise_left_shift.Tensor_Scalar", input, value);
}
Tensor batch_bitwise_rshift_scalar(const Tensor& input, const Scalar& value) {
    return scalar("bitwise_right_shift.Tensor_Scalar", input, value);
}
Tensor batch_bitwise_and_stensor(const Scalar& value, const Tensor& input) {
    return scalar_left("bitwise_and.Scalar_Tensor", input, value);
}
Tensor batch_bitwise_or_stensor(const Scalar& value, const Tensor& input) {
    return scalar_left("bitwise_or.Scalar_Tensor", input, value);
}
Tensor batch_bitwise_xor_stensor(const Scalar& value, const Tensor& input) {
    return scalar_left("bitwise_xor.Scalar_Tensor", input, value);
}
Tensor batch_bitwise_lshift_stensor(const Scalar& value, const Tensor& input) {
    return scalar_left("bitwise_left_shift.Scalar_Tensor", input, value);
}
Tensor batch_bitwise_rshift_stensor(const Scalar& value, const Tensor& input) {
    return scalar_left("bitwise_right_shift.Scalar_Tensor", input, value);
}
Tensor batch_pow_scalar(const Tensor& input, const Scalar& exponent) {
    return scalar("pow.Tensor_Scalar", input, exponent);
}
Tensor batch_pow_tensor(const Tensor& left, const Tensor& right) {
    return tensor_pow(left, right);
}
Tensor batch_sum(const Tensor& input, DType dtype) { return sum_all(input, dtype); }
Tensor batch_sum_dim(const Tensor& input, const std::vector<int64_t>& dims,
                     bool keepdim, DType dtype) {
    return sum_dim(input, dims, keepdim, dtype);
}
Tensor batch_permute(const Tensor& input, const std::vector<int64_t>& dims) {
    return permute(input, dims);
}
Tensor batch_view(const Tensor& input, const std::vector<int64_t>& shape) {
    return view(input, shape);
}
Tensor batch_transpose(const Tensor& input, int64_t dim0, int64_t dim1) {
    return transpose(input, dim0, dim1);
}
Tensor batch_movedim(const Tensor& input, const std::vector<int64_t>& source,
                     const std::vector<int64_t>& destination) {
    return movedim(input, source, destination);
}
Tensor batch_movedim_intlist(const Tensor& input, const std::vector<int64_t>& source,
                             const std::vector<int64_t>& destination) {
    return movedim(input, source, destination);
}
Tensor batch_movedim_int(const Tensor& input, int64_t source, int64_t destination) {
    return movedim(input, std::vector<int64_t>{source},
                   std::vector<int64_t>{destination});
}
std::vector<Tensor> split_sizes(const Tensor& input,
                                const std::vector<int64_t>& split_sizes,
                                int64_t dim) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "split batch rule received an unbatched operand");
    }
    const int64_t public_dim = normalize_dim(dim, input.dim());
    const int64_t actual_dim =
        public_dim < *operand.bdim ? public_dim : public_dim + 1;
    std::vector<Tensor> results;
    {
        transform::DynamicLayerBackGuard below;
        results = tpx::ops::split(operand.value, split_sizes, actual_dim);
    }
    for (Tensor& result : results) {
        result = make_batched(result, *operand.bdim, operand.level);
    }
    return results;
}
std::vector<Tensor> batch_split_int(const Tensor& input, int64_t split_size,
                                    int64_t dim) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "split batch rule received an unbatched operand");
    }
    const int64_t public_dim = normalize_dim(dim, input.dim());
    const int64_t actual_dim =
        public_dim < *operand.bdim ? public_dim : public_dim + 1;
    std::vector<Tensor> results;
    {
        transform::DynamicLayerBackGuard below;
        results = tpx::ops::split(operand.value, split_size, actual_dim);
    }
    for (Tensor& result : results) {
        result = make_batched(result, *operand.bdim, operand.level);
    }
    return results;
}
Tensor batch_unflatten_int(const Tensor& input, int64_t dim,
                           const std::vector<int64_t>& sizes) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "unflatten batch rule received an unbatched operand");
    }
    const int64_t public_dim = normalize_dim(dim, input.dim());
    const int64_t actual_dim =
        public_dim < *operand.bdim ? public_dim : public_dim + 1;
    Tensor result = call_next<Tensor, const Tensor&, int64_t,
                              const std::vector<int64_t>&>(
        "unflatten.int", operand.value, operand.value, actual_dim, sizes);
    const int64_t extra =
        std::max<int64_t>(static_cast<int64_t>(sizes.size()) - 1, 0);
    const int64_t result_bdim = actual_dim < *operand.bdim
        ? *operand.bdim + extra : *operand.bdim;
    return make_batched(result, result_bdim, operand.level);
}
Tensor batch_reshape(const Tensor& input, const std::vector<int64_t>& shape) {
    return reshape(input, shape);
}
Tensor batch_expand(const Tensor& input, const std::vector<int64_t>& shape,
                    bool implicit) {
    return expand(input, shape, implicit);
}
Tensor batch_squeeze(const Tensor& input) { return squeeze(input); }
Tensor batch_squeeze_dim(const Tensor& input, int64_t dim) {
    return squeeze_dim(input, dim);
}
Tensor batch_squeeze_dims(const Tensor& input, const std::vector<int64_t>& dims) {
    return squeeze_dims(input, dims);
}
Tensor batch_unsqueeze(const Tensor& input, int64_t dim) {
    return unsqueeze(input, dim);
}
Tensor batch_contiguous(const Tensor& input, int64_t memory_format) {
    return contiguous(input, memory_format);
}
Tensor batch_select(const Tensor& input, int64_t dim, int64_t index) {
    return select(input, dim, index);
}
Tensor batch_slice(const Tensor& input, int64_t dim,
                  std::optional<int64_t> start, std::optional<int64_t> end,
                  int64_t step) {
    return slice(input, dim, start, end, step);
}
Tensor batch_narrow(const Tensor& input, int64_t dim, int64_t start,
                    int64_t length) {
    return narrow(input, dim, start, length);
}
Tensor batch_index_select(const Tensor& input, int64_t dim, const Tensor& index) {
    return index_select(input, dim, index);
}
Tensor batch_cat(const std::vector<Tensor>& inputs, int64_t dim) {
    return cat(inputs, dim);
}
Tensor batch_stack(const std::vector<Tensor>& inputs, int64_t dim) {
    return stack(inputs, dim);
}
Tensor batch_mm(const Tensor& left, const Tensor& right) { return mm(left, right); }
Tensor batch_matmul(const Tensor& left, const Tensor& right) {
    return matmul(left, right);
}
Tensor batch_bmm(const Tensor& left, const Tensor& right) {
    return bmm(left, right);
}
Tensor batch_linear(const Tensor& input, const Tensor& weight,
                    const std::optional<Tensor>& bias) {
    return linear(input, weight, std::move(bias));
}

Tensor batch_rand(const std::vector<int64_t>& shape,
                  std::optional<DType> dtype,
                  std::optional<Device> device) {
    return rand(shape, dtype, device);
}
Tensor batch_randn(const std::vector<int64_t>& shape,
                   std::optional<DType> dtype,
                   std::optional<Device> device) {
    return randn(shape, dtype, device);
}
Tensor batch_randint(int64_t low, int64_t high,
                     const std::vector<int64_t>& shape, DType dtype,
                     std::optional<Device> device) {
    return randint(low, high, shape, dtype, device);
}
Tensor batch_randperm(int64_t n, DType dtype,
                      std::optional<Device> device) {
    return randperm(n, dtype, device);
}
Tensor batch_rand_like(const Tensor& input, DType dtype,
                       std::optional<Device> device) {
    return rand_like(input, dtype, device);
}
Tensor batch_randint_like(const Tensor& input, int64_t low, int64_t high,
                          DType dtype, std::optional<Device> device) {
    return randint_like(input, low, high, dtype, device);
}
Tensor batch_randn_like(const Tensor& input, DType dtype,
                        std::optional<Device> device) {
    return randn_like(input, dtype, device);
}

// ---------------------------------------------------------------------------
// Comparison predicates.
// ---------------------------------------------------------------------------

#define TP_BATCH_PREDICATE_TENSOR(NAME, OP) \
    Tensor NAME(const Tensor& left, const Tensor& right) { return binary(OP, left, right); }
#define TP_BATCH_PREDICATE_SCALAR(NAME, OP) \
    Tensor NAME(const Tensor& input, const Scalar& value) { return scalar(OP, input, value); }

TP_BATCH_PREDICATE_TENSOR(batch_eq_tensor, "eq.Tensor")
TP_BATCH_PREDICATE_TENSOR(batch_ne_tensor, "ne.Tensor")
TP_BATCH_PREDICATE_TENSOR(batch_lt_tensor, "lt.Tensor")
TP_BATCH_PREDICATE_TENSOR(batch_le_tensor, "le.Tensor")
TP_BATCH_PREDICATE_TENSOR(batch_gt_tensor, "gt.Tensor")
TP_BATCH_PREDICATE_TENSOR(batch_ge_tensor, "ge.Tensor")
TP_BATCH_PREDICATE_SCALAR(batch_eq_scalar, "eq.Scalar")
TP_BATCH_PREDICATE_SCALAR(batch_ne_scalar, "ne.Scalar")
TP_BATCH_PREDICATE_SCALAR(batch_lt_scalar, "lt.Scalar")
TP_BATCH_PREDICATE_SCALAR(batch_le_scalar, "le.Scalar")
TP_BATCH_PREDICATE_SCALAR(batch_gt_scalar, "gt.Scalar")
TP_BATCH_PREDICATE_SCALAR(batch_ge_scalar, "ge.Scalar")

// ---------------------------------------------------------------------------
// where: every overload maps the tensor operands onto the batch dimension.
// ---------------------------------------------------------------------------

Tensor batch_where_self(const Tensor& condition, const Tensor& self,
                        const Tensor& other) {
    auto aligned = align_tensor_list({condition, self, other});
    Tensor result = call_next<Tensor, const Tensor&, const Tensor&, const Tensor&>(
        "where.self", aligned.first[0], aligned.first[0], aligned.first[1],
        aligned.first[2]);
    return make_batched(result, 0, aligned.second);
}

Tensor batch_where_scalar_self(const Tensor& condition, const Scalar& self,
                               const Tensor& other) {
    auto aligned = align_tensor_list({condition, other});
    Tensor result = call_next<Tensor, const Tensor&, Scalar, const Tensor&>(
        "where.ScalarSelf", aligned.first[0], aligned.first[0], self,
        aligned.first[1]);
    return make_batched(result, 0, aligned.second);
}

Tensor batch_where_scalar_other(const Tensor& condition, const Tensor& self,
                                const Scalar& other) {
    auto aligned = align_tensor_list({condition, self});
    Tensor result = call_next<Tensor, const Tensor&, const Tensor&, Scalar>(
        "where.ScalarOther", aligned.first[0], aligned.first[0],
        aligned.first[1], other);
    return make_batched(result, 0, aligned.second);
}

Tensor batch_where_scalar(const Tensor& condition, const Scalar& self, const Scalar& other) {
    return unary_impl(condition, [&](const Tensor& value) {
        return call_next<Tensor, const Tensor&, Scalar, Scalar>(
            "where.Scalar", value, value, self, other);
    });
}

// ---------------------------------------------------------------------------
// Elementwise and reduction rules.  Dim-taking ops shift the public dim past
// the batch dimension and keep (or re-locate) the batch dimension on the
// output, following the shape rules of sum_dim above.
// ---------------------------------------------------------------------------

Tensor batch_clamp(const Tensor& input, const std::optional<Scalar>& min,
                   const std::optional<Scalar>& max) {
    return unary_impl(input, [&](const Tensor& value) {
        return call_next<Tensor, const Tensor&, std::optional<Scalar>,
                         std::optional<Scalar>>("clamp", value, value, min, max);
    });
}

Tensor batch_cumsum(const Tensor& input, int64_t dim,
                    std::optional<DType> dtype) {
    Operand operand = unwrap_operand(input);
    const int64_t public_dim = normalize_dim(dim, input.dim());
    const int64_t actual =
        public_dim < *operand.bdim ? public_dim : public_dim + 1;
    Tensor result = call_next<Tensor, const Tensor&, int64_t, std::optional<DType>>(
        "cumsum", operand.value, operand.value, actual, dtype);
    return make_batched(result, *operand.bdim, operand.level);
}

// Signal axes belong to each sample; the hidden batch axis is never transformed.
std::vector<int64_t> fft_batch_dims(const std::vector<int64_t>& dims,
                                  int64_t rank, int64_t bdim) {
    std::vector<int64_t> physical;
    physical.reserve(dims.size());
    for (int64_t dim : dims) {
        const int64_t logical = normalize_dim(dim, rank);
        physical.push_back(logical < bdim ? logical : logical + 1);
    }
    return physical;
}

Tensor batch_fft_1d(const char* op, const Tensor& input, int64_t n,
                    int64_t dim, const std::string& norm) {
    Operand operand = unwrap_operand(input);
    const auto physical = fft_batch_dims({dim}, input.dim(), *operand.bdim);
    Tensor result = call_next<Tensor, const Tensor&, int64_t, int64_t,
                              const std::string&>(
        op, operand.value, operand.value, n, physical[0], norm);
    return make_batched(result, *operand.bdim, operand.level);
}

#define TP_BATCH_FFT_1D(NAME) \
    Tensor batch_##NAME(const Tensor& input, int64_t n, int64_t dim, \
                        const std::string& norm) { \
        return batch_fft_1d(#NAME, input, n, dim, norm); \
    }
TP_BATCH_FFT_1D(fft_fft)
TP_BATCH_FFT_1D(fft_ifft)
TP_BATCH_FFT_1D(fft_rfft)
TP_BATCH_FFT_1D(fft_irfft)
#undef TP_BATCH_FFT_1D

#define TP_BATCH_FFT_HERMITIAN_1D(NAME) \
    Tensor batch_##NAME(const Tensor& input, std::optional<int64_t> n, \
                        int64_t dim, const std::optional<std::string>& norm) { \
        Operand operand = unwrap_operand(input); \
        const auto physical = fft_batch_dims({dim}, input.dim(), *operand.bdim); \
        Tensor result = call_next<Tensor, const Tensor&, std::optional<int64_t>, \
                                  int64_t, const std::optional<std::string>&>( \
            #NAME, operand.value, operand.value, n, physical[0], norm); \
        return make_batched(result, *operand.bdim, operand.level); \
    }
TP_BATCH_FFT_HERMITIAN_1D(fft_hfft)
TP_BATCH_FFT_HERMITIAN_1D(fft_ihfft)
#undef TP_BATCH_FFT_HERMITIAN_1D

template <typename Norm>
Tensor batch_fft_2d(const char* op, const Tensor& input,
                    const std::optional<std::vector<int64_t>>& shape,
                    const std::vector<int64_t>& dim, const Norm& norm) {
    Operand operand = unwrap_operand(input);
    const auto physical = fft_batch_dims(dim, input.dim(), *operand.bdim);
    Tensor result = call_next<Tensor, const Tensor&,
                              const std::optional<std::vector<int64_t>>&,
                              const std::vector<int64_t>&, const Norm&>(
        op, operand.value, operand.value, shape, physical, norm);
    return make_batched(result, *operand.bdim, operand.level);
}

#define TP_BATCH_FFT_2D(NAME, NORM) \
    Tensor batch_##NAME(const Tensor& input, \
                        const std::optional<std::vector<int64_t>>& shape, \
                        const std::vector<int64_t>& dim, const NORM& norm) { \
        return batch_fft_2d(#NAME, input, shape, dim, norm); \
    }
TP_BATCH_FFT_2D(fft_fft2, std::string)
TP_BATCH_FFT_2D(fft_ifft2, std::string)
TP_BATCH_FFT_2D(fft_rfft2, std::string)
TP_BATCH_FFT_2D(fft_irfft2, std::string)
TP_BATCH_FFT_2D(fft_hfft2, std::optional<std::string>)
TP_BATCH_FFT_2D(fft_ihfft2, std::optional<std::string>)
#undef TP_BATCH_FFT_2D

Tensor batch_fft_nd(const char* op, const Tensor& input,
                    const std::optional<std::vector<int64_t>>& shape,
                    const std::optional<std::vector<int64_t>>& dim,
                    const std::optional<std::string>& norm) {
    Operand operand = unwrap_operand(input);
    const int64_t rank = input.dim();
    std::vector<int64_t> logical;
    if (dim.has_value()) {
        logical = *dim;
    } else {
        const int64_t count = shape.has_value() ? shape->size() : rank;
        TP_CHECK(count <= rank, "Got shape with ", count,
                 " values but input tensor only has ", rank, " dimensions.");
        logical.resize(static_cast<size_t>(count));
        std::iota(logical.begin(), logical.end(), rank - count);
    }
    const std::optional<std::vector<int64_t>> physical =
        fft_batch_dims(logical, rank, *operand.bdim);
    Tensor result = call_next<Tensor, const Tensor&,
                              const std::optional<std::vector<int64_t>>&,
                              const std::optional<std::vector<int64_t>>&,
                              const std::optional<std::string>&>(
        op, operand.value, operand.value, shape, physical, norm);
    return make_batched(result, *operand.bdim, operand.level);
}

#define TP_BATCH_FFT_ND(NAME) \
    Tensor batch_##NAME(const Tensor& input, \
                        const std::optional<std::vector<int64_t>>& shape, \
                        const std::optional<std::vector<int64_t>>& dim, \
                        const std::optional<std::string>& norm) { \
        return batch_fft_nd(#NAME, input, shape, dim, norm); \
    }
TP_BATCH_FFT_ND(fft_fftn)
TP_BATCH_FFT_ND(fft_ifftn)
TP_BATCH_FFT_ND(fft_rfftn)
TP_BATCH_FFT_ND(fft_irfftn)
TP_BATCH_FFT_ND(fft_hfftn)
TP_BATCH_FFT_ND(fft_ihfftn)
#undef TP_BATCH_FFT_ND

#define TP_BATCH_FFT_PRIMITIVE(NAME, LAST_TYPE) \
    Tensor batch_##NAME(const Tensor& input, const std::vector<int64_t>& dim, \
                        int64_t normalization, LAST_TYPE last) { \
        Operand operand = unwrap_operand(input); \
        const auto physical = fft_batch_dims(dim, input.dim(), *operand.bdim); \
        Tensor result = call_next<Tensor, const Tensor&, \
                                  const std::vector<int64_t>&, int64_t, LAST_TYPE>( \
            #NAME, operand.value, operand.value, physical, normalization, last); \
        return make_batched(result, *operand.bdim, operand.level); \
    }
TP_BATCH_FFT_PRIMITIVE(_fft_c2c, bool)
TP_BATCH_FFT_PRIMITIVE(_fft_r2c, bool)
TP_BATCH_FFT_PRIMITIVE(_fft_c2r, int64_t)
#undef TP_BATCH_FFT_PRIMITIVE

#define TP_BATCH_FFT_SHIFT(NAME) \
    Tensor batch_##NAME(const Tensor& input, \
                        const std::optional<std::vector<int64_t>>& dim) { \
        Operand operand = unwrap_operand(input); \
        std::vector<int64_t> logical; \
        if (dim.has_value()) logical = *dim; \
        else { \
            logical.resize(static_cast<size_t>(input.dim())); \
            std::iota(logical.begin(), logical.end(), int64_t{0}); \
        } \
        const std::optional<std::vector<int64_t>> physical = \
            fft_batch_dims(logical, input.dim(), *operand.bdim); \
        Tensor result = call_next<Tensor, const Tensor&, \
                                  const std::optional<std::vector<int64_t>>&>( \
            #NAME, operand.value, operand.value, physical); \
        return make_batched(result, *operand.bdim, operand.level); \
    }
TP_BATCH_FFT_SHIFT(fft_fftshift)
TP_BATCH_FFT_SHIFT(fft_ifftshift)
#undef TP_BATCH_FFT_SHIFT

// Reverse transforms may map the incoming gradient, the signal, or both.
template <typename... Extra>
Tensor batch_fft_backward(const char* op, const Tensor& grad, const Tensor& self,
                          int64_t dim, const std::string& norm, Extra... extra) {
    auto aligned = align_tensor_list({grad, self});
    const int64_t physical = normalize_dim(dim, self.dim()) + 1;
    Tensor result = call_next<Tensor, const Tensor&, const Tensor&, int64_t,
                              const std::string&, Extra...>(
        op, aligned.first[0], aligned.first[0], aligned.first[1], physical, norm,
        extra...);
    return make_batched(result, 0, aligned.second);
}

#define TP_BATCH_FFT_BACKWARD(NAME) \
    Tensor batch_##NAME(const Tensor& grad, const Tensor& self, int64_t dim, \
                        const std::string& norm) { \
        return batch_fft_backward(#NAME, grad, self, dim, norm); \
    }
TP_BATCH_FFT_BACKWARD(fft_fft_backward)
TP_BATCH_FFT_BACKWARD(fft_ifft_backward)
TP_BATCH_FFT_BACKWARD(fft_irfft_backward)
#undef TP_BATCH_FFT_BACKWARD

Tensor batch_fft_rfft_backward(const Tensor& grad, const Tensor& self, int64_t dim,
                               const std::string& norm, int64_t n) {
    return batch_fft_backward("fft_rfft_backward", grad, self, dim, norm, n);
}

#define TP_BATCH_FFT_BACKWARD_2D(NAME) \
    Tensor batch_##NAME(const Tensor& grad, const Tensor& self, \
                        const std::optional<std::vector<int64_t>>& shape, \
                        const std::vector<int64_t>& dim, const std::string& norm) { \
        auto aligned = align_tensor_list({grad, self}); \
        const auto physical = fft_batch_dims(dim, self.dim(), 0); \
        Tensor result = call_next<Tensor, const Tensor&, const Tensor&, \
                                  const std::optional<std::vector<int64_t>>&, \
                                  const std::vector<int64_t>&, const std::string&>( \
            #NAME, aligned.first[0], aligned.first[0], aligned.first[1], \
            shape, physical, norm); \
        return make_batched(result, 0, aligned.second); \
    }
TP_BATCH_FFT_BACKWARD_2D(fft_fft2_backward)
TP_BATCH_FFT_BACKWARD_2D(fft_ifft2_backward)
TP_BATCH_FFT_BACKWARD_2D(fft_rfft2_backward)
TP_BATCH_FFT_BACKWARD_2D(fft_irfft2_backward)
#undef TP_BATCH_FFT_BACKWARD_2D

Tensor batch_constant_pad_nd(const Tensor& input, const std::vector<int64_t>& pad,
                              const Scalar& value) {
    Operand operand = unwrap_operand(input);
    TP_CHECK(pad.size() <= static_cast<size_t>(2 * input.dim()),
             "Padding length must not exceed twice the input dimension");
    Tensor front = move_to_front(operand.value, *operand.bdim);
    Tensor result = call_next<Tensor, const Tensor&, const std::vector<int64_t>&,
                              const Scalar&>("constant_pad_nd", front, front, pad, value);
    return make_batched(result, 0, operand.level);
}

Tensor batch_constant_pad_nd_backward(const Tensor& input,
                                      const std::vector<int64_t>& pad) {
    Operand operand = unwrap_operand(input);
    Tensor front = move_to_front(operand.value, *operand.bdim);
    Tensor result = call_next<Tensor, const Tensor&, const std::vector<int64_t>&>(
        "constant_pad_nd_backward", front, front, pad);
    return make_batched(result, 0, operand.level);
}

Tensor batch_slice_backward(const Tensor& grad, const Tensor& self, int64_t dim,
                            std::optional<int64_t> start,
                            std::optional<int64_t> end, int64_t step) {
    auto aligned = align_tensor_list({grad, self});
    Tensor result = call_next<Tensor, const Tensor&, const Tensor&, int64_t,
                              std::optional<int64_t>, std::optional<int64_t>, int64_t>(
        "slice_backward", aligned.first[0], aligned.first[0], aligned.first[1],
        normalize_dim(dim, self.dim()) + 1, start, end, step);
    return make_batched(result, 0, aligned.second);
}

Tensor batch_roll(const Tensor& input, const std::vector<int64_t>& shifts,
                  const std::vector<int64_t>& dims) {
    Operand operand = unwrap_operand(input);
    Tensor front = move_to_front(operand.value, *operand.bdim);
    std::vector<int64_t> physical = fft_batch_dims(dims, input.dim(), 0);
    const auto shape = static_cast<std::vector<int64_t>>(front.shape());
    if (dims.empty()) {
        front = tpx::ops::reshape(front, {front.size(0), input.numel()});
        physical = {1};
    }
    Tensor result = call_next<Tensor, const Tensor&, const std::vector<int64_t>&,
                              const std::vector<int64_t>&>(
        "roll", front, front, shifts, physical);
    if (dims.empty()) result = tpx::ops::reshape(result, shape);
    return make_batched(result, 0, operand.level);
}

// An empty list reduces every dimension of each sample, never the batch one,
// so it is spelled out before the dimensions move past the batch dimension.
Tensor batch_logsumexp(const Tensor& input, const std::vector<int64_t>& dim, bool keepdim) {
    Operand operand = unwrap_operand(input);
    const int64_t old_bdim = *operand.bdim;
    if (input.dim() == 0) {
        // A zero-dim sample is its own log-sum-exp: reduce a trailing unit
        // axis, which also gives integer samples the floating result type.
        for (int64_t d : dim) normalize_dim(d, 1);
        const Tensor value = operand.value.unsqueeze(-1);
        Tensor result = call_next<Tensor, const Tensor&, const std::vector<int64_t>&, bool>(
            "logsumexp", value, value, std::vector<int64_t>{value.dim() - 1}, false);
        return make_batched(result, old_bdim, operand.level);
    }
    std::vector<int64_t> public_dims = dim;
    if (public_dims.empty()) {
        for (int64_t d = 0; d < input.dim(); ++d) public_dims.push_back(d);
    }
    std::vector<int64_t> actual_dims;
    actual_dims.reserve(public_dims.size());
    for (int64_t d : public_dims) {
        const int64_t public_dim = normalize_dim(d, input.dim());
        actual_dims.push_back(public_dim < old_bdim ? public_dim : public_dim + 1);
    }
    Tensor result = call_next<Tensor, const Tensor&, const std::vector<int64_t>&, bool>(
        "logsumexp", operand.value, operand.value, actual_dims, keepdim);
    int64_t result_bdim = old_bdim;
    if (!keepdim) {
        result_bdim -= static_cast<int64_t>(std::count_if(
            actual_dims.begin(), actual_dims.end(),
            [old_bdim](int64_t d) { return d < old_bdim; }));
    }
    return make_batched(result, result_bdim, operand.level);
}

Tensor batch_all_dim(const Tensor& input, int64_t dim, bool keepdim) {
    Operand operand = unwrap_operand(input);
    const int64_t public_dim = normalize_dim(dim, input.dim());
    const int64_t actual =
        public_dim < *operand.bdim ? public_dim : public_dim + 1;
    Tensor result = call_next<Tensor, const Tensor&, int64_t, bool>(
        "all.dim", operand.value, operand.value, actual, keepdim);
    const int64_t result_bdim =
        keepdim ? *operand.bdim
                : (actual < *operand.bdim ? *operand.bdim - 1 : *operand.bdim);
    return make_batched(result, result_bdim, operand.level);
}

std::tuple<Tensor, Tensor> batch_max_dim(const Tensor& input, int64_t dim,
                                         bool keepdim) {
    Operand operand = unwrap_operand(input);
    const int64_t public_dim = normalize_dim(dim, input.dim());
    const int64_t actual =
        public_dim < *operand.bdim ? public_dim : public_dim + 1;
    auto result =
        call_next<std::tuple<Tensor, Tensor>, const Tensor&, int64_t, bool>(
            "max.dim", operand.value, operand.value, actual, keepdim);
    const int64_t result_bdim =
        keepdim ? *operand.bdim
                : (actual < *operand.bdim ? *operand.bdim - 1 : *operand.bdim);
    return std::make_tuple(
        make_batched(std::get<0>(result), result_bdim, operand.level),
        make_batched(std::get<1>(result), result_bdim, operand.level));
}

Tensor batch_argsort(const Tensor& input, int64_t dim, bool descending) {
    Operand operand = unwrap_operand(input);
    const int64_t public_dim = normalize_dim(dim, input.dim());
    const int64_t actual =
        public_dim < *operand.bdim ? public_dim : public_dim + 1;
    Tensor result = call_next<Tensor, const Tensor&, int64_t, bool>(
        "argsort", operand.value, operand.value, actual, descending);
    return make_batched(result, *operand.bdim, operand.level);
}

Tensor batch_argsort_stable(const Tensor& input, bool stable, int64_t dim,
                            bool descending) {
    Operand operand = unwrap_operand(input);
    const int64_t public_dim = normalize_dim(dim, input.dim());
    const int64_t actual =
        public_dim < *operand.bdim ? public_dim : public_dim + 1;
    Tensor result = call_next<Tensor, const Tensor&, bool, int64_t, bool>(
        "argsort.stable", operand.value, operand.value, stable, actual,
        descending);
    return make_batched(result, *operand.bdim, operand.level);
}

Tensor batch_gather(const Tensor& input, int64_t dim, const Tensor& index) {
    if (index.is_batched()) {
        TP_THROW(NotImplementedError,
                 "gather with a mapped index requires an index batch rule");
    }
    Operand operand = unwrap_operand(input);
    const int64_t public_dim = normalize_dim(dim, input.dim());
    const int64_t actual =
        public_dim < *operand.bdim ? public_dim : public_dim + 1;
    Tensor result = call_next<Tensor, const Tensor&, int64_t, const Tensor&>(
        "gather", operand.value, operand.value, actual, index);
    return make_batched(result, *operand.bdim, operand.level);
}

Tensor batch_repeat_interleave_self_int(const Tensor& input, int64_t repeats,
                                        std::optional<int64_t> dim,
                                        std::optional<int64_t> output_size) {
    if (!dim.has_value()) {
        TP_THROW(NotImplementedError,
                 "repeat_interleave without dim requires a flatten batch rule");
    }
    Operand operand = unwrap_operand(input);
    const int64_t public_dim = normalize_dim(*dim, input.dim());
    const int64_t actual =
        public_dim < *operand.bdim ? public_dim : public_dim + 1;
    Tensor result =
        call_next<Tensor, const Tensor&, int64_t, std::optional<int64_t>,
                  std::optional<int64_t>>(
            "repeat_interleave.self_int", operand.value, operand.value,
            repeats, actual, output_size);
    return make_batched(result, *operand.bdim, operand.level);
}

// The conversions are composites with no autograd kernel of their own, so
// the rule steps below this level itself -- where autograd is live again, as
// it is for an operator dispatched onward -- converts the unwrapped value and
// records the conversion there.  A value still mapped at an outer level goes
// through that level's rule.  A conversion that changes nothing hands back the
// input itself, as it does outside a transform.
template <typename... Args>
Tensor batch_convert(const char* op, const Tensor& input, Args... args) {
    Operand operand = unwrap_operand(input);
    if (!operand.bdim.has_value()) {
        TP_THROW(RuntimeError, "conversion batch rule received an unbatched operand");
    }
    const Tensor& value = operand.value;
    Tensor result;
    {
        transform::DynamicLayerBackGuard below;
        result = value.is_batched()
            ? call_next<Tensor, const Tensor&, Args...>(op, value, value, args...)
            : tpx::record_conversion(
                  value, call_device<Tensor, const Tensor&, Args...>(
                             op, value.device(), value, args...));
    }
    if (result.unsafeGetTensorImpl() == value.unsafeGetTensorImpl()) {
        return input;
    }
    return make_batched(result, *operand.bdim, operand.level);
}

Tensor batch_to_dtype(const Tensor& input, DType dtype, bool non_blocking,
                      bool copy, std::optional<int64_t> memory_format) {
    return batch_convert("to.dtype", input, dtype, non_blocking, copy,
                         memory_format);
}

Tensor batch_to_device(const Tensor& input, Device device, DType dtype,
                       bool non_blocking, bool copy,
                       std::optional<int64_t> memory_format) {
    return batch_convert("to.device", input, device, dtype, non_blocking, copy,
                         memory_format);
}

Tensor batch_to_dtype_layout(const Tensor& input, std::optional<DType> dtype,
                             std::optional<int64_t> layout,
                             std::optional<Device> device,
                             std::optional<bool> pin_memory, bool non_blocking,
                             bool copy, std::optional<int64_t> memory_format) {
    return batch_convert("to.dtype_layout", input, dtype, layout, device,
                         pin_memory, non_blocking, copy, memory_format);
}

Tensor batch_to_other(const Tensor& input, const Tensor& other,
                      bool non_blocking, bool copy,
                      std::optional<int64_t> memory_format) {
    // Only the template's dtype and device are read, so it may be mapped.
    return batch_convert("to.device", input, other.device(), other.dtype(),
                         non_blocking, copy, memory_format);
}

Tensor batch_to_copy(const Tensor& input, std::optional<DType> dtype,
                     std::optional<int64_t> layout,
                     std::optional<Device> device,
                     std::optional<bool> pin_memory, bool non_blocking,
                     std::optional<int64_t> memory_format) {
    return batch_convert("_to_copy", input, dtype, layout, device, pin_memory,
                         non_blocking, memory_format);
}

Tensor batch_tril(const Tensor& input, int64_t diagonal) {
    return unary_impl(input, [&](const Tensor& value) {
        return call_next<Tensor, const Tensor&, int64_t>(
            "tril", value, value, diagonal);
    });
}

// ---------------------------------------------------------------------------
// Factory-with-like-input rules: new_zeros/new_ones take the logical shape
// from the caller and gain a fresh batch dimension.
// ---------------------------------------------------------------------------

template <typename Function>
Tensor batch_new_like(const Tensor& self, const std::vector<int64_t>& size,
                      std::optional<DType> dtype,
                      std::optional<int64_t> layout,
                      std::optional<Device> device,
                      std::optional<bool> pin_memory,
                      Function&& function) {
    Operand operand = unwrap_operand(self);
    std::vector<int64_t> physical_size = size;
    if (operand.bdim.has_value()) {
        physical_size = prepend_batch_size(
            size, operand.value.size(*operand.bdim));
    }
    Tensor result = function(operand.value, physical_size, dtype, layout, device,
                             pin_memory);
    return operand.bdim.has_value()
        ? make_batched(result, 0, operand.level) : result;
}

Tensor batch_new_zeros(const Tensor& self, const std::vector<int64_t>& size,
                       std::optional<DType> dtype, std::optional<int64_t> layout,
                       std::optional<Device> device,
                       std::optional<bool> pin_memory) {
    return batch_new_like(self, size, dtype, layout, device, pin_memory,
                          [](const Tensor& value,
                             const std::vector<int64_t>& shape,
                             std::optional<DType> out_dtype,
                             std::optional<int64_t> out_layout,
                             std::optional<Device> out_device,
                             std::optional<bool> out_pin_memory) {
                              return tpx::ops::new_zeros(
                                  value, shape, out_dtype, out_layout,
                                  out_device, out_pin_memory);
                          });
}

Tensor batch_new_ones(const Tensor& self, const std::vector<int64_t>& size,
                      std::optional<DType> dtype, std::optional<int64_t> layout,
                      std::optional<Device> device,
                      std::optional<bool> pin_memory) {
    return batch_new_like(self, size, dtype, layout, device, pin_memory,
                          [](const Tensor& value,
                             const std::vector<int64_t>& shape,
                             std::optional<DType> out_dtype,
                             std::optional<int64_t> out_layout,
                             std::optional<Device> out_device,
                             std::optional<bool> out_pin_memory) {
                              return tpx::ops::new_ones(
                                  value, shape, out_dtype, out_layout,
                                  out_device, out_pin_memory);
                          });
}

Tensor batch_new_full(const Tensor& self, const std::vector<int64_t>& size,
                      const Scalar& fill_value, std::optional<DType> dtype,
                      std::optional<int64_t> layout,
                      std::optional<Device> device,
                      std::optional<bool> pin_memory) {
    return batch_new_like(self, size, dtype, layout, device, pin_memory,
                          [fill_value](const Tensor& value,
                                        const std::vector<int64_t>& shape,
                                        std::optional<DType> out_dtype,
                                        std::optional<int64_t> out_layout,
                                        std::optional<Device> out_device,
                                        std::optional<bool> out_pin_memory) {
                              return tpx::ops::new_full(
                                  value, shape, fill_value, out_dtype,
                                  out_layout, out_device, out_pin_memory);
                          });
}

Tensor batch_new_empty(const Tensor& self, const std::vector<int64_t>& size,
                       std::optional<DType> dtype, std::optional<int64_t> layout,
                       std::optional<Device> device,
                       std::optional<bool> pin_memory) {
    return batch_new_like(self, size, dtype, layout, device, pin_memory,
                          [](const Tensor& value,
                             const std::vector<int64_t>& shape,
                             std::optional<DType> out_dtype,
                             std::optional<int64_t> out_layout,
                             std::optional<Device> out_device,
                             std::optional<bool> out_pin_memory) {
                              return tpx::ops::new_empty(
                                  value, shape, out_dtype, out_layout,
                                  out_device, out_pin_memory);
                          });
}

Tensor batch_new_empty_strided(
    const Tensor& self, const std::vector<int64_t>& size,
    const std::vector<int64_t>& stride, std::optional<DType> dtype,
    std::optional<int64_t> layout, std::optional<Device> device,
    std::optional<bool> pin_memory) {
    Operand operand = unwrap_operand(self);
    std::vector<int64_t> physical_size = size;
    std::vector<int64_t> physical_stride = stride;
    if (operand.bdim.has_value()) {
        const int64_t batch_size = operand.value.size(*operand.bdim);
        const int64_t storage_size = strided_storage_size(size, stride);
        physical_size = prepend_batch_size(size, batch_size);
        std::vector<int64_t> batch_shape{batch_size};
        std::vector<int64_t> batch_strides =
            SizesAndStrides::compute_contiguous_strides(batch_shape);
        for (auto& batch_stride : batch_strides) {
            batch_stride *= storage_size;
        }
        physical_stride = std::move(batch_strides);
        physical_stride.insert(physical_stride.end(), stride.begin(),
                               stride.end());
    }
    Tensor result = tpx::ops::new_empty_strided(
        operand.value, physical_size, physical_stride, dtype, layout, device,
        pin_memory);
    return operand.bdim.has_value()
        ? make_batched(result, 0, operand.level) : result;
}

bool any_index_bdim(const std::vector<std::optional<int64_t>>& bdims) {
    for (const auto bdim : bdims) {
        if (bdim.has_value()) return true;
    }
    return false;
}

bool is_advanced_index(const std::optional<Tensor>& index) {
    return index.has_value() && index->defined();
}

int64_t num_leading_index_nones(
    const std::vector<std::optional<Tensor>>& indices) {
    int64_t result = 0;
    for (const auto& index : indices) {
        if (!is_advanced_index(index)) {
            ++result;
        } else {
            break;
        }
    }
    return result;
}

int64_t max_index_logical_rank(
    const std::vector<std::optional<Tensor>>& indices,
    const std::vector<std::optional<int64_t>>& indices_bdims) {
    TP_CHECK(
        indices.size() == indices_bdims.size(),
        "index batch rule received mismatched index metadata");
    int64_t result = -1;
    for (size_t i = 0; i < indices.size(); ++i) {
        if (!is_advanced_index(indices[i])) continue;
        const int64_t rank = indices[i]->dim() -
            (indices_bdims[i].has_value() ? 1 : 0);
        result = std::max(result, rank);
    }
    return result;
}

bool advanced_indices_are_adjacent(
    const std::vector<std::optional<Tensor>>& indices) {
    int64_t regions = 0;
    bool in_region = false;
    for (const auto& index : indices) {
        if (!in_region && is_advanced_index(index)) {
            ++regions;
            in_region = true;
        } else if (in_region && !is_advanced_index(index)) {
            in_region = false;
        }
    }
    return regions <= 1;
}

Tensor swap_index_regions(const Tensor& tensor, int64_t first_size,
                          int64_t second_size) {
    std::vector<int64_t> permutation(static_cast<size_t>(tensor.dim()));
    std::iota(permutation.begin(), permutation.end(), 0);
    std::rotate(
        permutation.begin() + 1,
        permutation.begin() + 1 + first_size,
        permutation.begin() + 1 + first_size + second_size);
    return tensor.permute(permutation);
}

Tensor ensure_index_batch_dim(const Tensor& tensor, bool has_bdim,
                              int64_t batch_size) {
    if (has_bdim) return tensor;
    std::vector<int64_t> shape;
    shape.reserve(static_cast<size_t>(tensor.dim() + 1));
    shape.push_back(batch_size);
    const auto logical_shape = static_cast<std::vector<int64_t>>(tensor.shape());
    shape.insert(shape.end(), logical_shape.begin(), logical_shape.end());
    return tensor.expand(shape);
}

Tensor maybe_pad_index_rank(const Tensor& tensor, std::optional<int64_t> bdim,
                            int64_t logical_rank) {
    if (!bdim.has_value()) return tensor;
    Tensor front = move_to_front(tensor, *bdim);
    const int64_t current_rank = front.dim() - 1;
    if (current_rank >= logical_rank) return front;
    std::vector<int64_t> shape;
    shape.reserve(static_cast<size_t>(logical_rank + 1));
    shape.push_back(front.size(0));
    for (int64_t i = current_rank; i < logical_rank; ++i) {
        shape.push_back(1);
    }
    for (int64_t d = 1; d < front.dim(); ++d) {
        shape.push_back(front.size(d));
    }
    return tpx::ops::view(front, shape);
}

std::vector<std::optional<Tensor>> batch_indices(
    const Tensor& options_source,
    const std::vector<std::optional<Tensor>>& indices,
    const std::vector<std::optional<int64_t>>& indices_bdims,
    int64_t batch_size,
    std::optional<int64_t> self_bdim,
    std::optional<int64_t> values_bdim = std::nullopt) {
    TP_CHECK(
        indices.size() == indices_bdims.size(),
        "index batch rule received mismatched index metadata");
    const int64_t max_logical_rank =
        max_index_logical_rank(indices, indices_bdims);
    const bool indices_batched = any_index_bdim(indices_bdims);
    const int64_t max_index_dim = max_logical_rank +
        ((indices_batched || values_bdim.has_value()) ? 1 : 0);

    std::vector<std::optional<Tensor>> result;
    result.reserve(indices.size() + 1);
    for (size_t i = 0; i < indices.size(); ++i) {
        const auto& index = indices[i];
        if (is_advanced_index(index) && index->numel() != 0) {
            if (index->dtype() == DType::Bool && indices_bdims[i].has_value()) {
                TP_THROW(
                    RuntimeError,
                    "vmap: batching an indexing operation with a boolean mask "
                    "is not supported because its output shape is dynamic");
            }
            result.emplace_back(maybe_pad_index_rank(
                *index, indices_bdims[i], max_logical_rank));
        } else {
            result.push_back(index);
        }
    }

    if (!indices_batched && self_bdim.has_value()) {
        result.insert(result.begin(), std::nullopt);
    } else if (indices_batched &&
               (self_bdim.has_value() || values_bdim.has_value())) {
        Tensor arange_index = tpx::ops::arange(
            Scalar(batch_size), DType::Int64, options_source.device());
        while (arange_index.dim() < max_index_dim) {
            arange_index = arange_index.unsqueeze(-1);
        }
        result.insert(result.begin(), std::move(arange_index));
    }
    return result;
}


Tensor batch_index(const Tensor& self,
                   const std::vector<std::optional<Tensor>>& indices) {
    const tensorplay::transform::Layer active = current_vmap_layer();
    const Operand self_operand = operand_at_level(self, active.level);
    const std::optional<int64_t> self_bdim = self_operand.bdim;

    std::vector<std::optional<Tensor>> index_values;
    std::vector<std::optional<int64_t>> index_bdims;
    index_values.reserve(indices.size());
    index_bdims.reserve(indices.size());
    for (const auto& maybe_index : indices) {
        if (!is_advanced_index(maybe_index)) {
            index_values.push_back(std::nullopt);
            index_bdims.push_back(std::nullopt);
            continue;
        }
        const Operand index_operand =
            operand_at_level(*maybe_index, active.level);
        index_values.push_back(index_operand.value);
        index_bdims.push_back(index_operand.bdim);
    }

    const bool indices_batched = any_index_bdim(index_bdims);
    TP_CHECK(
        self_bdim.has_value() || indices_batched,
        "index batch rule was called without a batched operand");
    const bool advanced_adjacent =
        advanced_indices_are_adjacent(index_values);
    const int64_t leading_nones = num_leading_index_nones(index_values);
    const int64_t max_index_dim =
        max_index_logical_rank(index_values, index_bdims);

    Tensor self_value = self_operand.value;
    if (self_bdim.has_value()) {
        self_value = move_to_front(self_value, *self_bdim);
    }
    const auto physical_indices = batch_indices(
        self_value, index_values, index_bdims, active.batch_size,
        self_bdim);
    Tensor result = call_next<Tensor, const Tensor&,
                              const std::vector<std::optional<Tensor>>&>(
        "index.Tensor", self_value, self_value, physical_indices);

    if (self_bdim.has_value() && !indices_batched) {
        return make_batched(
            result, advanced_adjacent ? 0 : max_index_dim, active.level);
    }
    if (!self_bdim.has_value() && indices_batched) {
        return make_batched(
            result, advanced_adjacent ? leading_nones : 0, active.level);
    }

    if (!advanced_adjacent || leading_nones == 0) {
        return make_batched(result, 0, active.level);
    }
    return make_batched(
        swap_index_regions(result, max_index_dim, leading_nones),
        0,
        active.level);
}

Tensor& batch_index_put_(Tensor& self,
                         const std::vector<std::optional<Tensor>>& indices,
                         const Tensor& values, bool accumulate) {
    const tensorplay::transform::Layer active = current_vmap_layer();
    const Operand self_operand = operand_at_level(self, active.level);
    if (!self_operand.bdim.has_value()) {
        TP_THROW(
            RuntimeError,
            "vmap: in-place index_put_ is not possible because self is not "
            "batched at the current vmap level");
    }

    std::vector<std::optional<Tensor>> index_values;
    std::vector<std::optional<int64_t>> index_bdims;
    index_values.reserve(indices.size());
    index_bdims.reserve(indices.size());
    for (const auto& index : indices) {
        if (!index.has_value() || !index->defined()) {
            index_values.push_back(std::nullopt);
            index_bdims.push_back(std::nullopt);
            continue;
        }
        const Operand index_operand = operand_at_level(*index, active.level);
        index_values.push_back(index_operand.value);
        index_bdims.push_back(index_operand.bdim);
    }
    Tensor values_on_device = values;
    if (values.device() != self.device() && values.numel() == 1 && values.dim() == 0) {
        values_on_device = values.to(self.device());
    }
    const Operand values_operand = operand_at_level(values_on_device, active.level);
    Tensor self_value = move_to_front(
        self_operand.value, *self_operand.bdim);
    Tensor values_value = values_operand.value;
    if (values_operand.bdim.has_value()) {
        values_value = move_to_front(values_value, *values_operand.bdim);
    }
    self_value = ensure_index_batch_dim(
        self_value, /*has_bdim=*/true, active.batch_size);
    values_value = ensure_index_batch_dim(
        values_value, values_operand.bdim.has_value(), active.batch_size);

    const auto physical_indices = batch_indices(
        self_value, index_values, index_bdims, active.batch_size,
        /*self_bdim=*/0, values_operand.bdim);
    const auto shape = indexing::native::indexed_shape(self_value, physical_indices);
    if (static_cast<int64_t>(shape.size()) > values_value.dim()) {
        const auto old_shape = static_cast<std::vector<int64_t>>(values_value.shape());
        const auto unit_dims = shape.size() - old_shape.size();
        std::vector<int64_t> new_shape(shape.size(), 1);
        new_shape[0] = active.batch_size;
        for (size_t d = 1; d < old_shape.size(); ++d) {
            new_shape[d + unit_dims] = old_shape[d];
        }
        values_value = tpx::ops::view(values_value, new_shape);
    }
    tpx::ops::index_put_(self_value, physical_indices, values_value, accumulate);
    return self;
}

Tensor& batch_copy_(Tensor& self, const Tensor& src, bool non_blocking) {
    Operand self_operand = unwrap_operand(self);
    Operand src_operand = unwrap_operand(src);
    if (!self_operand.bdim.has_value() && src_operand.bdim.has_value()) {
        TP_THROW(RuntimeError,
                 "vmap: inplace arithmetic (copy_) on an unbatched tensor is not possible "
                 "because there exists a Tensor other than 'self' in the "
                 "current vmap level");
    }
    const int64_t self_logical_rank = static_cast<int64_t>(self_operand.value.dim()) -
        (self_operand.bdim.has_value() ? 1 : 0);
    const int64_t src_logical_rank = static_cast<int64_t>(src_operand.value.dim()) -
        (src_operand.bdim.has_value() ? 1 : 0);
    const int64_t max_logical_rank =
        std::max(self_logical_rank, src_logical_rank);
    Tensor self_value = self_operand.bdim.has_value()
        ? pad_to_logical_rank(self_operand.value, *self_operand.bdim,
                              max_logical_rank)
        : self_operand.value;
    Tensor src_value = src_operand.bdim.has_value()
        ? pad_to_logical_rank(src_operand.value, *src_operand.bdim,
                              max_logical_rank)
        : src_operand.value;
    self_value.copy_(src_value, non_blocking);
    return self;
}

bool participates_at_level(const Tensor& value, int64_t level) {
    return tensorplay::transform::is_batched_at_level(value, level);
}

bool participates_at_level(const std::optional<Tensor>& value, int64_t level) {
    return value.has_value() && participates_at_level(*value, level);
}

template <typename T>
bool participates_at_level(const std::vector<T>& values, int64_t level) {
    if constexpr (std::is_same_v<T, Tensor> ||
                  std::is_same_v<T, std::optional<Tensor>>) {
        for (const auto& value : values) {
            if (participates_at_level(value, level)) return true;
        }
    }
    return false;
}

template <typename T>
bool participates_at_level(const T&, int64_t) { return false; }

template <auto Function, bool Random, typename Signature = decltype(Function)>
struct BatchRulePlumbing;

template <auto Function, bool Random, typename Return, typename... Args>
struct BatchRulePlumbing<Function, Random, Return (*)(Args...)> {
    static inline OperatorHandle handle;

    static Return call(Args... args) {
        // Every backend's vmap key: a batched meta, MPS or out-of-tree
        // tensor re-entering here would otherwise run its batch rule again.
        auto excluded = DispatchKeySet::vmap_keys();
        if constexpr (Random) excluded.add(DispatchKey::VmapMode);
        impl::ExcludeDispatchKeyGuard guard(excluded);
        const Layer layer = current_vmap_layer();
        if constexpr (!Random) {
            if (!(participates_at_level(args, layer.level) || ...)) {
                return DispatchStub<Return, Args...>::call(
                    handle, next_key(handle, dispatchKeyForTensorArgs(args...)),
                    std::forward<Args>(args)...);
            }
        }
        return Function(std::forward<Args>(args)...);
    }
};

template <auto Function, bool Random = false>
void register_batch_rule(tensorplay::Library& library, const char* name) {
    using Plumbing = BatchRulePlumbing<Function, Random>;
    Plumbing::handle = Dispatcher::singleton().findHandle(name);
    library.impl(name, &Plumbing::call);
    if constexpr (Random) {
        Dispatcher::singleton().registerKernel(
            name, DispatchKey::VmapMode, &Plumbing::call);
    }
}

// Forward-AD ops compose with vmap by aligning the primal's and tangent's
// batch dimensions and attaching the tangent to the physical payload; the
// tangent arithmetic then runs per-batch inside the regular kernels.
Tensor batch_make_dual(const Tensor& primal, const Tensor& tangent, int64_t level) {
    Operand p = unwrap_operand(primal);
    Operand t = unwrap_operand(tangent);
    Tensor pval = p.value;
    Tensor tval = t.value;
    if (p.bdim.has_value()) {
        pval = move_to_front(pval, *p.bdim);
        tval = t.bdim.has_value()
            ? move_to_front(tval, *t.bdim)
            : expand_unbatched(tval, pval.size(0),
                               static_cast<std::vector<int64_t>>(tval.shape()));
        Tensor out = call_next<Tensor, const Tensor&, const Tensor&, int64_t>(
            "_make_dual", pval, pval, tval, level);
        return make_batched(out, 0, p.level);
    }
    if (t.bdim.has_value()) {
        // Primal constant across the batch: the dual payload grows a batch
        // dim so every batch element pairs with its tangent.
        tval = move_to_front(tval, *t.bdim);
        pval = expand_unbatched(pval, tval.size(0),
                                static_cast<std::vector<int64_t>>(pval.shape()));
        Tensor out = call_next<Tensor, const Tensor&, const Tensor&, int64_t>(
            "_make_dual", pval, pval, tval, level);
        return make_batched(out, 0, t.level);
    }
    return call_next<Tensor, const Tensor&, const Tensor&, int64_t>(
        "_make_dual", pval, pval, tval, level);
}

Tensor batch_fw_primal(const Tensor& self, int64_t level) {
    Operand s = unwrap_operand(self);
    if (s.bdim.has_value()) {
        Tensor sv = move_to_front(s.value, *s.bdim);
        Tensor out = call_next<Tensor, const Tensor&, int64_t>(
            "_fw_primal", sv, sv, level);
        return make_batched(out, 0, s.level);
    }
    return call_next<Tensor, const Tensor&, int64_t>("_fw_primal", s.value,
                                                     s.value, level);
}

std::tuple<Tensor, Tensor> batch_unpack_dual(const Tensor& dual, int64_t level) {
    Operand s = unwrap_operand(dual);
    if (!s.bdim.has_value()) {
        return call_next<std::tuple<Tensor, Tensor>, const Tensor&, int64_t>(
            "_unpack_dual", s.value, s.value, level);
    }
    Tensor sv = move_to_front(s.value, *s.bdim);
    auto out = call_next<std::tuple<Tensor, Tensor>, const Tensor&, int64_t>(
        "_unpack_dual", sv, sv, level);
    // The tangent may be undefined when the dual carries none; it is passed
    // through unwrapped so the caller sees the absent tangent.
    Tensor tangent = std::get<1>(out);
    if (tangent.defined()) {
        tangent = make_batched(tangent, 0, s.level);
    }
    return std::make_tuple(
        make_batched(std::get<0>(out), 0, s.level), tangent);
}

// ---------------------------------------------------------------------------
// Core neural-network, reduction, loss, and linear-algebra batch rules.
// ---------------------------------------------------------------------------

Tensor fold_front_into(const Tensor& front, int64_t logical_dim) {
    // `front` has shape [B, d_0, d_1, ...]. Move dim 0 next to `logical_dim`
    // and merge (B, d_{logical_dim}) into one dimension of size B * d_{logical_dim}.
    const int64_t phys_dim = normalize_dim(logical_dim, front.dim() - 1);
    Tensor moved = phys_dim == 0 ? front : tpx::ops::movedim(front, 0, phys_dim);
    std::vector<int64_t> new_shape;
    new_shape.reserve(static_cast<size_t>(front.dim() - 1));
    for (int64_t d = 0; d < moved.dim(); ++d) {
        if (d == phys_dim) {
            new_shape.push_back(moved.size(static_cast<size_t>(d)) *
                                moved.size(static_cast<size_t>(d + 1)));
            ++d;
        } else {
            new_shape.push_back(moved.size(static_cast<size_t>(d)));
        }
    }
    return tpx::ops::reshape(moved, new_shape);
}

Tensor unfold_dim(const Tensor& tensor, int64_t dim, int64_t batch_size) {
    const int64_t d_norm = normalize_dim(dim, tensor.dim());
    std::vector<int64_t> new_shape;
    new_shape.reserve(static_cast<size_t>(tensor.dim() + 1));
    for (int64_t d = 0; d < tensor.dim(); ++d) {
        if (d == d_norm) {
            const int64_t total = tensor.size(static_cast<size_t>(d));
            const int64_t inner = batch_size == 0 ? 0 : (total / batch_size);
            new_shape.push_back(batch_size);
            new_shape.push_back(inner);
        } else {
            new_shape.push_back(tensor.size(static_cast<size_t>(d)));
        }
    }
    return tpx::ops::reshape(tensor, new_shape);
}

Tensor move_bdim_front_below(const Operand& op) {
    if (!op.bdim.has_value() || *op.bdim == 0) return op.value;
    return tpx::ops::movedim(op.value, *op.bdim, 0);
}

Tensor ensure_bdim_front_below(const Operand& op, int64_t batch_size) {
    if (op.bdim.has_value()) {
        return move_bdim_front_below(op);
    }
    std::vector<int64_t> shape;
    shape.reserve(static_cast<size_t>(op.value.dim() + 1));
    shape.push_back(batch_size);
    for (int64_t d = 0; d < op.value.dim(); ++d) {
        shape.push_back(op.value.size(static_cast<size_t>(d)));
    }
    return tpx::ops::expand(tpx::ops::unsqueeze(op.value, 0), shape, false);
}

// --- Convolutions (conv1d/2d/3d, conv_transpose1d/2d/3d, convolution) ---

Tensor batch_convolution_impl(
    const Tensor& input, const Tensor& weight,
    const std::optional<Tensor>& bias,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    bool transposed,
    const std::vector<int64_t>& output_padding,
    int64_t groups,
    int64_t spatial_dims) {
    Operand x_op = unwrap_operand(input);
    Operand w_op = unwrap_operand(weight);
    Operand b_op{Tensor(), std::nullopt, -1};
    const bool has_bias = bias.has_value() && bias->defined();
    if (has_bias) {
        b_op = unwrap_operand(*bias);
    }
    const Layer active = current_vmap_layer();
    const int64_t batch_size = active.batch_size;
    const int64_t x_logical_rank =
        static_cast<int64_t>(x_op.value.dim()) - (x_op.bdim.has_value() ? 1 : 0);
    const bool unbatched_n = (x_logical_rank == spatial_dims + 1);
    const bool separate_bias = has_bias && (w_op.bdim.has_value() || b_op.bdim.has_value());

    Tensor out;
    int64_t out_bdim = 0;
    {
        transform::DynamicLayerBackGuard below;
        std::optional<Tensor> conv_bias =
            (has_bias && !separate_bias) ? std::optional<Tensor>(b_op.value) : std::nullopt;

        auto run_conv = [&](const Tensor& xv, const Tensor& wv, int64_t g) -> Tensor {
            return tpx::ops::convolution(
                xv, wv, conv_bias, stride, padding, dilation,
                transposed, output_padding, g);
        };

        if (x_op.bdim.has_value() && !w_op.bdim.has_value()) {
            Tensor xf = move_bdim_front_below(x_op);
            if (unbatched_n) {
                // Logical [C, *] -> physical [B, C, *]: directly a batch of B samples.
                out = run_conv(xf, w_op.value, groups);
                out_bdim = 0;
            } else {
                // Logical [N, C, *] -> physical [B, N, C, *] -> [B*N, C, *].
                Tensor folded = fold_front_into(xf, 0);
                out = unfold_dim(run_conv(folded, w_op.value, groups), 0, batch_size);
                out_bdim = 0;
            }
        } else if (!x_op.bdim.has_value() && w_op.bdim.has_value()) {
            Tensor xv = unbatched_n ? tpx::ops::unsqueeze(x_op.value, 0) : x_op.value;
            Tensor wf = move_bdim_front_below(w_op);
            if (groups == 1) {
                const int64_t w_out_dim = transposed ? 1 : 0;
                Tensor folded_w = fold_front_into(wf, w_out_dim);
                Tensor y = run_conv(xv, folded_w, groups);
                // y has shape [N, B*O, *] -> [N, B, O, *].
                y = unfold_dim(y, 1, batch_size);
                out = unbatched_n ? tpx::ops::squeeze(y, 0) : y;
                out_bdim = unbatched_n ? 0 : 1;
            } else if (transposed) {
                // wf: [B, I, O, *] -> [I, B*O, *]
                Tensor folded_w = fold_front_into(wf, 1);
                Tensor y = run_conv(xv, folded_w, groups);
                // y: [N, G*B*O, *] -> [N, G, B, O, *] -> [N, B, G*O, *]
                y = unfold_dim(y, 1, groups);
                y = unfold_dim(y, 2, batch_size);
                y = tpx::ops::movedim(y, 2, 1);
                std::vector<int64_t> sh;
                sh.push_back(y.size(0));
                sh.push_back(batch_size);
                sh.push_back(y.size(2) * y.size(3));
                for (int64_t d = 4; d < y.dim(); ++d) sh.push_back(y.size(static_cast<size_t>(d)));
                y = tpx::ops::reshape(y, sh);
                out = unbatched_n ? tpx::ops::squeeze(y, 0) : y;
                out_bdim = unbatched_n ? 0 : 1;
            } else {
                // wf: [B, G*O, I, *] -> [B, G, O, I, *] -> [G*B*O, I, *]
                Tensor w_un = unfold_dim(wf, 1, groups);
                w_un = tpx::ops::movedim(w_un, 0, 1);  // [G, B, O, I, *]
                std::vector<int64_t> wsh;
                wsh.push_back(groups * batch_size * w_un.size(2));
                for (int64_t d = 3; d < w_un.dim(); ++d) wsh.push_back(w_un.size(static_cast<size_t>(d)));
                Tensor folded_w = tpx::ops::reshape(w_un, wsh);
                Tensor y = run_conv(xv, folded_w, groups);
                // y: [N, G*B*O, *] -> [N, G, B, O, *] -> [N, B, G*O, *]
                y = unfold_dim(y, 1, groups);
                y = unfold_dim(y, 2, batch_size);
                y = tpx::ops::movedim(y, 2, 1);
                std::vector<int64_t> sh;
                sh.push_back(y.size(0));
                sh.push_back(batch_size);
                sh.push_back(y.size(2) * y.size(3));
                for (int64_t d = 4; d < y.dim(); ++d) sh.push_back(y.size(static_cast<size_t>(d)));
                y = tpx::ops::reshape(y, sh);
                out = unbatched_n ? tpx::ops::squeeze(y, 0) : y;
                out_bdim = unbatched_n ? 0 : 1;
            }
        } else if (x_op.bdim.has_value() && w_op.bdim.has_value()) {
            Tensor xf = move_bdim_front_below(x_op);
            if (unbatched_n) {
                // [B, C, *] -> [B, 1, C, *]
                xf = tpx::ops::unsqueeze(xf, 1);
            }
            // Fold B into channels dim (logical dim 1): [N, B*C, *].
            Tensor folded_x = fold_front_into(xf, 1);
            Tensor wf = move_bdim_front_below(w_op);
            const int64_t w_group_dim = transposed ? 0 : 0;
            // Transposed weight is [I, O/g, *] (groups along I = dim 0);
            // standard weight is [O, I/g, *] (groups along O = dim 0).
            Tensor folded_w = fold_front_into(wf, w_group_dim);
            Tensor y = run_conv(folded_x, folded_w, groups * batch_size);
            // y: [N, B*O, *] -> [N, B, O, *].
            y = unfold_dim(y, 1, batch_size);
            out = unbatched_n ? tpx::ops::squeeze(y, 0) : y;
            out_bdim = unbatched_n ? 0 : 1;
        } else {
            // Only bias is batched.
            Tensor xv = unbatched_n ? tpx::ops::unsqueeze(x_op.value, 0) : x_op.value;
            Tensor y = run_conv(xv, w_op.value, groups);
            out = unbatched_n ? tpx::ops::squeeze(y, 0) : y;
            out_bdim = -1;
        }

        if (separate_bias) {
            Tensor a = (out_bdim >= 0)
                ? (out_bdim == 0 ? out : tpx::ops::movedim(out, out_bdim, 0))
                : tpx::ops::unsqueeze(out, 0);
            Tensor bv = b_op.bdim.has_value()
                ? move_bdim_front_below(b_op)
                : tpx::ops::unsqueeze(b_op.value, 0);
            // Align bias [B|1, C] -> [B|1, (1 if !unbatched_n), C, 1, ..., 1].
            std::vector<int64_t> bshape;
            bshape.push_back(bv.size(0));
            if (!unbatched_n) bshape.push_back(1);
            bshape.push_back(bv.size(1));
            for (int64_t s = 0; s < spatial_dims; ++s) bshape.push_back(1);
            bv = tpx::ops::reshape(bv, bshape);
            out = tpx::ops::add(a, bv, Scalar(1));
            out_bdim = 0;
        }
    }
    return make_batched(out, out_bdim, active.level);
}

Tensor batch_convolution(
    const Tensor& input, const Tensor& weight,
    const std::optional<Tensor>& bias,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    bool transposed,
    const std::vector<int64_t>& output_padding,
    int64_t groups) {
    const int64_t spatial_dims = static_cast<int64_t>(stride.size());
    return batch_convolution_impl(
        input, weight, bias, stride, padding, dilation,
        transposed, output_padding, groups, spatial_dims);
}

std::vector<int64_t> fill_spatial_vec(const std::vector<int64_t>& v,
                                      int64_t spatial_dims, int64_t def) {
    if (static_cast<int64_t>(v.size()) == spatial_dims) return v;
    if (v.size() == 1) return std::vector<int64_t>(static_cast<size_t>(spatial_dims), v[0]);
    return std::vector<int64_t>(static_cast<size_t>(spatial_dims), def);
}

template <int64_t SpatialDims>
Tensor batch_conv_nd(
    const Tensor& input, const Tensor& weight, const Tensor& bias,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    int64_t groups) {
    std::optional<Tensor> opt_bias =
        bias.defined() ? std::optional<Tensor>(bias) : std::nullopt;
    return batch_convolution_impl(
        input, weight, opt_bias,
        fill_spatial_vec(stride, SpatialDims, 1),
        fill_spatial_vec(padding, SpatialDims, 0),
        fill_spatial_vec(dilation, SpatialDims, 1),
        false,
        std::vector<int64_t>(static_cast<size_t>(SpatialDims), 0),
        groups, SpatialDims);
}

template <int64_t SpatialDims>
Tensor batch_conv_transpose_nd(
    const Tensor& input, const Tensor& weight, const Tensor& bias,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& output_padding,
    int64_t groups,
    const std::vector<int64_t>& dilation) {
    std::optional<Tensor> opt_bias =
        bias.defined() ? std::optional<Tensor>(bias) : std::nullopt;
    return batch_convolution_impl(
        input, weight, opt_bias,
        fill_spatial_vec(stride, SpatialDims, 1),
        fill_spatial_vec(padding, SpatialDims, 0),
        fill_spatial_vec(dilation, SpatialDims, 1),
        true,
        fill_spatial_vec(output_padding, SpatialDims, 0),
        groups, SpatialDims);
}

Tensor batch_conv1d(const Tensor& i, const Tensor& w, const Tensor& b,
                    const std::vector<int64_t>& s, const std::vector<int64_t>& p,
                    const std::vector<int64_t>& d, int64_t g) {
    return batch_conv_nd<1>(i, w, b, s, p, d, g);
}
Tensor batch_conv2d(const Tensor& i, const Tensor& w, const Tensor& b,
                    const std::vector<int64_t>& s, const std::vector<int64_t>& p,
                    const std::vector<int64_t>& d, int64_t g) {
    return batch_conv_nd<2>(i, w, b, s, p, d, g);
}
Tensor batch_conv3d(const Tensor& i, const Tensor& w, const Tensor& b,
                    const std::vector<int64_t>& s, const std::vector<int64_t>& p,
                    const std::vector<int64_t>& d, int64_t g) {
    return batch_conv_nd<3>(i, w, b, s, p, d, g);
}
Tensor batch_conv_transpose1d(const Tensor& i, const Tensor& w, const Tensor& b,
                              const std::vector<int64_t>& s, const std::vector<int64_t>& p,
                              const std::vector<int64_t>& op, int64_t g,
                              const std::vector<int64_t>& d) {
    return batch_conv_transpose_nd<1>(i, w, b, s, p, op, g, d);
}
Tensor batch_conv_transpose2d(const Tensor& i, const Tensor& w, const Tensor& b,
                              const std::vector<int64_t>& s, const std::vector<int64_t>& p,
                              const std::vector<int64_t>& op, int64_t g,
                              const std::vector<int64_t>& d) {
    return batch_conv_transpose_nd<2>(i, w, b, s, p, op, g, d);
}
Tensor batch_conv_transpose3d(const Tensor& i, const Tensor& w, const Tensor& b,
                              const std::vector<int64_t>& s, const std::vector<int64_t>& p,
                              const std::vector<int64_t>& op, int64_t g,
                              const std::vector<int64_t>& d) {
    return batch_conv_transpose_nd<3>(i, w, b, s, p, op, g, d);
}

// --- Scaled Dot-Product Attention ---

Tensor batch_scaled_dot_product_attention(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_mask,
    double dropout_p, bool is_causal,
    std::optional<double> scale, bool enable_gqa,
    std::optional<double> softcap) {
    const Layer active = current_vmap_layer();
    if (dropout_p > 0.0) {
        check_randomness(active);
    }

    Operand q_op = unwrap_operand(query);
    Operand k_op = unwrap_operand(key);
    Operand v_op = unwrap_operand(value);
    Operand m_op{Tensor(), std::nullopt, -1};
    const bool has_mask = attn_mask.has_value() && attn_mask->defined();
    if (has_mask) m_op = unwrap_operand(*attn_mask);

    const bool any_batched = q_op.bdim.has_value() || k_op.bdim.has_value() ||
                             v_op.bdim.has_value() || m_op.bdim.has_value();
    if (!any_batched) {
        if (dropout_p == 0.0 || active.randomness == Randomness::Same) {
            transform::DynamicLayerBackGuard below;
            return tpx::ops::scaled_dot_product_attention(
                query, key, value, attn_mask, dropout_p, is_causal, scale,
                enable_gqa, softcap);
        }
    }

    const int64_t batch_size = active.batch_size;
    const int64_t q_logical_rank =
        static_cast<int64_t>(q_op.value.dim()) - (q_op.bdim.has_value() ? 1 : 0);

    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor qv = ensure_bdim_front_below(q_op, batch_size);
        Tensor kv = ensure_bdim_front_below(k_op, batch_size);
        Tensor vv = ensure_bdim_front_below(v_op, batch_size);

        auto align_mask = [&](const Tensor& mv_raw, bool mask_batched,
                              int64_t target_rank) -> Tensor {
            Tensor mv = mask_batched ? mv_raw : tpx::ops::unsqueeze(mv_raw, 0);
            // Pad leading 1s after dim 0 until mv has `target_rank` dims.
            while (mv.dim() < target_rank) {
                mv = tpx::ops::unsqueeze(mv, 1);
            }
            if (!mask_batched && target_rank > 4) {
                std::vector<int64_t> esh = static_cast<std::vector<int64_t>>(mv.shape());
                esh[0] = batch_size;
                mv = tpx::ops::expand(mv, esh, false);
            }
            return mv;
        };

        std::optional<Tensor> mv_opt;
        if (has_mask) {
            Tensor mv_base = m_op.bdim.has_value() ? move_bdim_front_below(m_op) : m_op.value;
            if (q_logical_rank == 2) {
                // [B, L, D] -> [B, 1, L, D]; mask -> [B|1, 1, Lq, Lk]
                Tensor mv = align_mask(mv_base, m_op.bdim.has_value(), 4);
                mv_opt = mv;
            } else if (q_logical_rank == 3) {
                // [B, H, L, D]; mask -> [B|1, H|1, Lq, Lk]
                mv_opt = align_mask(mv_base, m_op.bdim.has_value(), 4);
            } else {
                // [B, N, H, L, D] -> fold B*N into dim 0
                Tensor mv = align_mask(mv_base, m_op.bdim.has_value(), q_logical_rank + 1);
                if (mv.size(0) == 1 && batch_size != 1) {
                    std::vector<int64_t> esh = static_cast<std::vector<int64_t>>(mv.shape());
                    esh[0] = batch_size;
                    mv = tpx::ops::expand(mv, esh, false);
                }
                if (mv.size(1) == 1 && qv.size(1) != 1) {
                    std::vector<int64_t> esh = static_cast<std::vector<int64_t>>(mv.shape());
                    esh[1] = qv.size(1);
                    mv = tpx::ops::expand(mv, esh, false);
                }
                mv_opt = fold_front_into(mv, 0);
            }
        }

        if (q_logical_rank == 2) {
            qv = tpx::ops::unsqueeze(qv, 1);
            kv = tpx::ops::unsqueeze(kv, 1);
            vv = tpx::ops::unsqueeze(vv, 1);
            out = tpx::ops::scaled_dot_product_attention(
                qv, kv, vv, mv_opt, dropout_p, is_causal, scale, enable_gqa, softcap);
            out = tpx::ops::squeeze(out, 1);
        } else if (q_logical_rank == 3) {
            out = tpx::ops::scaled_dot_product_attention(
                qv, kv, vv, mv_opt, dropout_p, is_causal, scale, enable_gqa, softcap);
        } else {
            // 4D+ logical: fold (B, leading_0) -> B * leading_0.
            qv = fold_front_into(qv, 0);
            kv = fold_front_into(kv, 0);
            vv = fold_front_into(vv, 0);
            out = tpx::ops::scaled_dot_product_attention(
                qv, kv, vv, mv_opt, dropout_p, is_causal, scale, enable_gqa, softcap);
            out = unfold_dim(out, 0, batch_size);
        }
    }
    return make_batched(out, 0, active.level);
}

// --- Normalization (layer_norm, native_layer_norm, rms_norm, group_norm, batch_norm) ---

Tensor pad_front_to_rank_below(const Tensor& t, bool has_bdim, int64_t target_logical_rank) {
    // `t` has batch dim at 0 if `has_bdim`, otherwise no batch dim.
    Tensor v = has_bdim ? t : tpx::ops::unsqueeze(t, 0);
    const int64_t logical = v.dim() - 1;
    if (logical >= target_logical_rank) return v;
    std::vector<int64_t> sh;
    sh.reserve(static_cast<size_t>(target_logical_rank + 1));
    sh.push_back(v.size(0));
    for (int64_t i = logical; i < target_logical_rank; ++i) sh.push_back(1);
    for (int64_t d = 1; d < v.dim(); ++d) sh.push_back(v.size(static_cast<size_t>(d)));
    return tpx::ops::reshape(v, sh);
}

Tensor batch_layer_norm(
    const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight, const std::optional<Tensor>& bias,
    double eps) {
    Operand x_op = unwrap_operand(input);
    Operand w_op{Tensor(), std::nullopt, -1};
    Operand b_op{Tensor(), std::nullopt, -1};
    const bool has_w = weight.has_value() && weight->defined();
    const bool has_b = bias.has_value() && bias->defined();
    if (has_w) w_op = unwrap_operand(*weight);
    if (has_b) b_op = unwrap_operand(*bias);

    const Layer active = current_vmap_layer();
    const int64_t x_logical_rank =
        static_cast<int64_t>(x_op.value.dim()) - (x_op.bdim.has_value() ? 1 : 0);

    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xv = x_op.bdim.has_value() ? move_bdim_front_below(x_op) : x_op.value;
        if (!w_op.bdim.has_value() && !b_op.bdim.has_value()) {
            out = tpx::ops::layer_norm(xv, normalized_shape, weight, bias, eps);
        } else {
            Tensor y = tpx::ops::layer_norm(xv, normalized_shape, std::nullopt, std::nullopt, eps);
            if (!x_op.bdim.has_value()) y = tpx::ops::unsqueeze(y, 0);
            if (has_w) {
                Tensor wv = w_op.bdim.has_value() ? move_bdim_front_below(w_op) : w_op.value;
                wv = pad_front_to_rank_below(wv, w_op.bdim.has_value(), x_logical_rank);
                y = tpx::ops::mul(y, wv);
            }
            if (has_b) {
                Tensor bv = b_op.bdim.has_value() ? move_bdim_front_below(b_op) : b_op.value;
                bv = pad_front_to_rank_below(bv, b_op.bdim.has_value(), x_logical_rank);
                y = tpx::ops::add(y, bv, Scalar(1));
            }
            out = y;
        }
    }
    return make_batched(out, 0, active.level);
}

std::tuple<Tensor, Tensor, Tensor> batch_native_layer_norm(
    const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight, const std::optional<Tensor>& bias,
    double eps) {
    Operand x_op = unwrap_operand(input);
    Operand w_op{Tensor(), std::nullopt, -1};
    Operand b_op{Tensor(), std::nullopt, -1};
    const bool has_w = weight.has_value() && weight->defined();
    const bool has_b = bias.has_value() && bias->defined();
    if (has_w) w_op = unwrap_operand(*weight);
    if (has_b) b_op = unwrap_operand(*bias);

    const Layer active = current_vmap_layer();
    const int64_t x_logical_rank =
        static_cast<int64_t>(x_op.value.dim()) - (x_op.bdim.has_value() ? 1 : 0);

    Tensor out, mean, rstd;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xv = x_op.bdim.has_value() ? move_bdim_front_below(x_op) : x_op.value;
        if (!w_op.bdim.has_value() && !b_op.bdim.has_value()) {
            auto res = tpx::ops::native_layer_norm(xv, normalized_shape, weight, bias, eps);
            out = std::get<0>(res);
            mean = std::get<1>(res);
            rstd = std::get<2>(res);
        } else {
            auto res = tpx::ops::native_layer_norm(xv, normalized_shape, std::nullopt, std::nullopt, eps);
            Tensor y = std::get<0>(res);
            mean = std::get<1>(res);
            rstd = std::get<2>(res);
            if (!x_op.bdim.has_value()) y = tpx::ops::unsqueeze(y, 0);
            if (has_w) {
                Tensor wv = w_op.bdim.has_value() ? move_bdim_front_below(w_op) : w_op.value;
                wv = pad_front_to_rank_below(wv, w_op.bdim.has_value(), x_logical_rank);
                y = tpx::ops::mul(y, wv);
            }
            if (has_b) {
                Tensor bv = b_op.bdim.has_value() ? move_bdim_front_below(b_op) : b_op.value;
                bv = pad_front_to_rank_below(bv, b_op.bdim.has_value(), x_logical_rank);
                y = tpx::ops::add(y, bv, Scalar(1));
            }
            out = y;
        }
    }
    return std::make_tuple(
        make_batched(out, 0, active.level),
        x_op.bdim.has_value() ? make_batched(mean, 0, active.level) : mean,
        x_op.bdim.has_value() ? make_batched(rstd, 0, active.level) : rstd);
}

Tensor batch_rms_norm(
    const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight, std::optional<double> eps) {
    Operand x_op = unwrap_operand(input);
    Operand w_op{Tensor(), std::nullopt, -1};
    const bool has_w = weight.has_value() && weight->defined();
    if (has_w) w_op = unwrap_operand(*weight);

    const Layer active = current_vmap_layer();
    const int64_t x_logical_rank =
        static_cast<int64_t>(x_op.value.dim()) - (x_op.bdim.has_value() ? 1 : 0);

    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xv = x_op.bdim.has_value() ? move_bdim_front_below(x_op) : x_op.value;
        if (!w_op.bdim.has_value()) {
            out = tpx::ops::rms_norm(xv, normalized_shape, weight, eps);
        } else {
            Tensor y = tpx::ops::rms_norm(xv, normalized_shape, std::nullopt, eps);
            if (!x_op.bdim.has_value()) y = tpx::ops::unsqueeze(y, 0);
            Tensor wv = move_bdim_front_below(w_op);
            wv = pad_front_to_rank_below(wv, true, x_logical_rank);
            out = tpx::ops::mul(y, wv);
        }
    }
    return make_batched(out, 0, active.level);
}

Tensor batch_group_norm(
    const Tensor& input, int64_t num_groups,
    const std::optional<Tensor>& weight, const std::optional<Tensor>& bias,
    double eps) {
    Operand x_op = unwrap_operand(input);
    Operand w_op{Tensor(), std::nullopt, -1};
    Operand b_op{Tensor(), std::nullopt, -1};
    const bool has_w = weight.has_value() && weight->defined();
    const bool has_b = bias.has_value() && bias->defined();
    if (has_w) w_op = unwrap_operand(*weight);
    if (has_b) b_op = unwrap_operand(*bias);

    const Layer active = current_vmap_layer();
    const int64_t batch_size = active.batch_size;
    const int64_t x_logical_rank =
        static_cast<int64_t>(x_op.value.dim()) - (x_op.bdim.has_value() ? 1 : 0);

    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor y;
        if (x_op.bdim.has_value()) {
            Tensor xf = move_bdim_front_below(x_op);
            Tensor folded = fold_front_into(xf, 0);
            if (!w_op.bdim.has_value() && !b_op.bdim.has_value()) {
                y = tpx::ops::group_norm(folded, num_groups, weight, bias, eps);
                out = unfold_dim(y, 0, batch_size);
                goto done_gn;
            }
            y = unfold_dim(
                tpx::ops::group_norm(folded, num_groups, std::nullopt, std::nullopt, eps),
                0, batch_size);
        } else {
            y = tpx::ops::unsqueeze(
                tpx::ops::group_norm(x_op.value, num_groups, std::nullopt, std::nullopt, eps),
                0);
        }
        if (has_w) {
            Tensor wv = w_op.bdim.has_value() ? move_bdim_front_below(w_op) : tpx::ops::unsqueeze(w_op.value, 0);
            std::vector<int64_t> sh(static_cast<size_t>(x_logical_rank + 1), 1);
            sh[0] = wv.size(0);
            sh[2] = wv.size(1);
            y = tpx::ops::mul(y, tpx::ops::reshape(wv, sh));
        }
        if (has_b) {
            Tensor bv = b_op.bdim.has_value() ? move_bdim_front_below(b_op) : tpx::ops::unsqueeze(b_op.value, 0);
            std::vector<int64_t> sh(static_cast<size_t>(x_logical_rank + 1), 1);
            sh[0] = bv.size(0);
            sh[2] = bv.size(1);
            y = tpx::ops::add(y, tpx::ops::reshape(bv, sh), Scalar(1));
        }
        out = y;
    }
done_gn:
    return make_batched(out, 0, active.level);
}

Tensor batch_batch_norm(
    const Tensor& input,
    const std::optional<Tensor>& weight, const std::optional<Tensor>& bias,
    const std::optional<Tensor>& running_mean,
    const std::optional<Tensor>& running_var,
    bool training, double momentum, double eps) {
    Operand x_op = unwrap_operand(input);
    Operand w_op{Tensor(), std::nullopt, -1};
    Operand b_op{Tensor(), std::nullopt, -1};
    Operand rm_op{Tensor(), std::nullopt, -1};
    Operand rv_op{Tensor(), std::nullopt, -1};
    const bool has_w = weight.has_value() && weight->defined();
    const bool has_b = bias.has_value() && bias->defined();
    const bool has_rm = running_mean.has_value() && running_mean->defined();
    const bool has_rv = running_var.has_value() && running_var->defined();
    if (has_w) w_op = unwrap_operand(*weight);
    if (has_b) b_op = unwrap_operand(*bias);
    if (has_rm) rm_op = unwrap_operand(*running_mean);
    if (has_rv) rv_op = unwrap_operand(*running_var);

    TP_CHECK(
        !training || !x_op.bdim.has_value() ||
        ((!has_rm || rm_op.bdim.has_value()) && (!has_rv || rv_op.bdim.has_value())),
        "vmap: batch_norm in training mode cannot update unbatched running_mean or running_var in place");

    const Layer active = current_vmap_layer();
    const int64_t batch_size = active.batch_size;
    const int64_t x_logical_rank =
        static_cast<int64_t>(x_op.value.dim()) - (x_op.bdim.has_value() ? 1 : 0);

    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor y;
        const bool fold_stats =
            x_op.bdim.has_value() || rm_op.bdim.has_value() || rv_op.bdim.has_value();
        if (!fold_stats) {
            const int64_t c = x_op.value.size(1);
            Tensor dw = tpx::ops::ones({c}, x_op.value.dtype(), x_op.value.device(), false);
            Tensor db = tpx::ops::zeros({c}, x_op.value.dtype(), x_op.value.device(), false);
            y = tpx::ops::unsqueeze(
                tpx::ops::batch_norm(x_op.value, dw, db, running_mean, running_var, training, momentum, eps),
                0);
        } else {
            Tensor xf = ensure_bdim_front_below(x_op, batch_size);
            // Fold B into channels dim (logical dim 1): [B, N, C, *] -> [N, B*C, *].
            Tensor folded_x = fold_front_into(xf, 1);
            std::optional<Tensor> rm_folded, rv_folded;
            if (has_rm) {
                Tensor rmf = ensure_bdim_front_below(rm_op, batch_size);
                rm_folded = fold_front_into(rmf, 0).contiguous();
            }
            if (has_rv) {
                Tensor rvf = ensure_bdim_front_below(rv_op, batch_size);
                rv_folded = fold_front_into(rvf, 0).contiguous();
            }
            const int64_t bc = folded_x.size(1);
            Tensor dw = tpx::ops::ones({bc}, folded_x.dtype(), folded_x.device(), false);
            Tensor db = tpx::ops::zeros({bc}, folded_x.dtype(), folded_x.device(), false);
            y = tpx::ops::batch_norm(
                folded_x, dw, db, rm_folded, rv_folded, training, momentum, eps);
            if (training && has_rm && rm_op.bdim.has_value()) {
                Tensor dst = move_bdim_front_below(rm_op);
                dst.copy_(unfold_dim(*rm_folded, 0, batch_size));
            }
            if (training && has_rv && rv_op.bdim.has_value()) {
                Tensor dst = move_bdim_front_below(rv_op);
                dst.copy_(unfold_dim(*rv_folded, 0, batch_size));
            }
            // [N, B*C, *] -> [N, B, C, *] -> [B, N, C, *].
            y = unfold_dim(y, 1, batch_size);
            y = tpx::ops::movedim(y, 1, 0);
        }
        if (has_w) {
            Tensor wv = w_op.bdim.has_value() ? move_bdim_front_below(w_op) : tpx::ops::unsqueeze(w_op.value, 0);
            std::vector<int64_t> sh(static_cast<size_t>(x_logical_rank + 1), 1);
            sh[0] = wv.size(0);
            sh[2] = wv.size(1);
            y = tpx::ops::mul(y, tpx::ops::reshape(wv, sh));
        }
        if (has_b) {
            Tensor bv = b_op.bdim.has_value() ? move_bdim_front_below(b_op) : tpx::ops::unsqueeze(b_op.value, 0);
            std::vector<int64_t> sh(static_cast<size_t>(x_logical_rank + 1), 1);
            sh[0] = bv.size(0);
            sh[2] = bv.size(1);
            y = tpx::ops::add(y, tpx::ops::reshape(bv, sh), Scalar(1));
        }
        out = y;
    }
    return make_batched(out, 0, active.level);
}

// --- Pooling (max_pool1d/2d/3d, avg_pool1d/2d/3d, adaptive_avg_pool1d/2d/3d) ---

template <int64_t SpatialDims, typename PoolFn>
Tensor batch_pool_single_impl(const Tensor& input, PoolFn&& fn) {
    Operand x_op = unwrap_operand(input);
    const Layer active = current_vmap_layer();
    const int64_t batch_size = active.batch_size;
    const int64_t logical_rank = static_cast<int64_t>(x_op.value.dim()) - 1;
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xf = move_bdim_front_below(x_op);
        if (logical_rank == SpatialDims + 1) {
            out = fn(xf);
        } else {
            Tensor folded = fold_front_into(xf, 0);
            out = unfold_dim(fn(folded), 0, batch_size);
        }
    }
    return make_batched(out, 0, active.level);
}

Tensor batch_max_pool1d(const Tensor& x, const std::vector<int64_t>& k,
                        const std::vector<int64_t>& s, const std::vector<int64_t>& p,
                        const std::vector<int64_t>& d, bool cm) {
    return batch_pool_single_impl<1>(x, [&](const Tensor& v) {
        return tpx::ops::max_pool1d(v, k, s, p, d, cm);
    });
}
Tensor batch_max_pool2d(const Tensor& x, const std::vector<int64_t>& k,
                        const std::vector<int64_t>& s, const std::vector<int64_t>& p,
                        const std::vector<int64_t>& d, bool cm) {
    return batch_pool_single_impl<2>(x, [&](const Tensor& v) {
        return tpx::ops::max_pool2d(v, k, s, p, d, cm);
    });
}
Tensor batch_max_pool3d(const Tensor& x, const std::vector<int64_t>& k,
                        const std::vector<int64_t>& s, const std::vector<int64_t>& p,
                        const std::vector<int64_t>& d, bool cm) {
    return batch_pool_single_impl<3>(x, [&](const Tensor& v) {
        return tpx::ops::max_pool3d(v, k, s, p, d, cm);
    });
}
std::tuple<Tensor, Tensor> batch_max_pool2d_with_indices(
    const Tensor& x, const std::vector<int64_t>& k,
    const std::vector<int64_t>& s, const std::vector<int64_t>& p,
    const std::vector<int64_t>& d, bool cm) {
    Operand x_op = unwrap_operand(x);
    const Layer active = current_vmap_layer();
    const int64_t batch_size = active.batch_size;
    const int64_t logical_rank = static_cast<int64_t>(x_op.value.dim()) - 1;
    Tensor out, idx;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xf = move_bdim_front_below(x_op);
        if (logical_rank == 3) {
            auto r = tpx::ops::max_pool2d_with_indices(xf, k, s, p, d, cm);
            out = std::get<0>(r);
            idx = std::get<1>(r);
        } else {
            Tensor folded = fold_front_into(xf, 0);
            auto r = tpx::ops::max_pool2d_with_indices(folded, k, s, p, d, cm);
            out = unfold_dim(std::get<0>(r), 0, batch_size);
            idx = unfold_dim(std::get<1>(r), 0, batch_size);
        }
    }
    return std::make_tuple(make_batched(out, 0, active.level),
                           make_batched(idx, 0, active.level));
}
Tensor batch_avg_pool1d(const Tensor& x, const std::vector<int64_t>& k,
                        const std::vector<int64_t>& s, const std::vector<int64_t>& p,
                        bool cm, bool cip) {
    return batch_pool_single_impl<1>(x, [&](const Tensor& v) {
        return tpx::ops::avg_pool1d(v, k, s, p, cm, cip);
    });
}
Tensor batch_avg_pool2d(const Tensor& x, const std::vector<int64_t>& k,
                        const std::vector<int64_t>& s, const std::vector<int64_t>& p,
                        bool cm, bool cip, std::optional<int64_t> div) {
    return batch_pool_single_impl<2>(x, [&](const Tensor& v) {
        return tpx::ops::avg_pool2d(v, k, s, p, cm, cip, div);
    });
}
Tensor batch_avg_pool3d(const Tensor& x, const std::vector<int64_t>& k,
                        const std::vector<int64_t>& s, const std::vector<int64_t>& p,
                        bool cm, bool cip, std::optional<int64_t> div) {
    return batch_pool_single_impl<3>(x, [&](const Tensor& v) {
        return tpx::ops::avg_pool3d(v, k, s, p, cm, cip, div);
    });
}
Tensor batch_adaptive_avg_pool1d(const Tensor& x, const std::vector<int64_t>& os) {
    return batch_pool_single_impl<1>(x, [&](const Tensor& v) {
        return tpx::ops::adaptive_avg_pool1d(v, os);
    });
}
Tensor batch_adaptive_avg_pool2d(const Tensor& x, const std::vector<int64_t>& os) {
    return batch_pool_single_impl<2>(x, [&](const Tensor& v) {
        return tpx::ops::adaptive_avg_pool2d(v, os);
    });
}
Tensor batch_adaptive_avg_pool3d(const Tensor& x, const std::vector<int64_t>& os) {
    return batch_pool_single_impl<3>(x, [&](const Tensor& v) {
        return tpx::ops::adaptive_avg_pool3d(v, os);
    });
}

// --- Embedding ---

Tensor batch_embedding(const Tensor& weight, const Tensor& indices,
                       int64_t padding_idx, bool scale_grad_by_freq, bool sparse) {
    Operand w_op = unwrap_operand(weight);
    Operand idx_op = unwrap_operand(indices);
    const Layer active = current_vmap_layer();
    const int64_t batch_size = active.batch_size;
    Tensor out;
    int64_t out_bdim = 0;
    {
        transform::DynamicLayerBackGuard below;
        if (!w_op.bdim.has_value() && idx_op.bdim.has_value()) {
            out = tpx::ops::embedding(w_op.value, idx_op.value, padding_idx,
                                      scale_grad_by_freq, sparse);
            out_bdim = *idx_op.bdim;
        } else if (w_op.bdim.has_value() && !idx_op.bdim.has_value()) {
            // [B, E, D] -> [E, B*D] -> embedding -> [*, B*D] -> [*, B, D]
            Tensor wf = move_bdim_front_below(w_op);
            Tensor folded_w = fold_front_into(wf, 1);
            out = tpx::ops::embedding(folded_w, idx_op.value, padding_idx,
                                      scale_grad_by_freq, sparse);
            out = unfold_dim(out, out.dim() - 1, batch_size);
            out_bdim = out.dim() - 2;
        } else {
            // Both batched: offset indices by [0, E, 2E, ..., (B-1)E] into [B*E, D].
            Tensor wf = move_bdim_front_below(w_op);
            const int64_t num_embeddings = wf.size(1);
            Tensor folded_w = fold_front_into(wf, 0);
            Tensor idx_f = move_bdim_front_below(idx_op);
            std::vector<int64_t> step_shape(static_cast<size_t>(idx_f.dim()), 1);
            step_shape[0] = batch_size;
            Tensor step = tpx::ops::arange(
                Scalar(0), Scalar(batch_size * num_embeddings), Scalar(num_embeddings),
                idx_f.dtype(), idx_f.device(), false);
            step = tpx::ops::reshape(step, step_shape);
            Tensor shifted = tpx::ops::add(idx_f, step, Scalar(1));
            out = tpx::ops::embedding(folded_w, shifted, -1, scale_grad_by_freq, sparse);
            out_bdim = 0;
        }
    }
    return make_batched(out, out_bdim, active.level);
}

// --- Softmax & Reductions ---

Tensor batch_softmax(const Tensor& self, int64_t dim, DType dtype) {
    Operand op = unwrap_operand(self);
    const int64_t pdim = normalize_dim(dim, self.dim());
    const int64_t adim = pdim < *op.bdim ? pdim : pdim + 1;
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        out = tpx::ops::softmax(op.value, adim, dtype);
    }
    return make_batched(out, *op.bdim, op.level);
}

Tensor batch_log_softmax(const Tensor& self, int64_t dim, DType dtype) {
    Operand op = unwrap_operand(self);
    const int64_t pdim = normalize_dim(dim, self.dim());
    const int64_t adim = pdim < *op.bdim ? pdim : pdim + 1;
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        out = tpx::ops::log_softmax(op.value, adim, dtype);
    }
    return make_batched(out, *op.bdim, op.level);
}

Tensor batch__softmax(const Tensor& self, int64_t dim, bool half_to_float) {
    Operand op = unwrap_operand(self);
    const int64_t pdim = normalize_dim(dim, self.dim());
    const int64_t adim = pdim < *op.bdim ? pdim : pdim + 1;
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        out = tpx::ops::_softmax(op.value, adim, half_to_float);
    }
    return make_batched(out, *op.bdim, op.level);
}

Tensor batch__log_softmax(const Tensor& self, int64_t dim, bool half_to_float) {
    Operand op = unwrap_operand(self);
    const int64_t pdim = normalize_dim(dim, self.dim());
    const int64_t adim = pdim < *op.bdim ? pdim : pdim + 1;
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        out = tpx::ops::_log_softmax(op.value, adim, half_to_float);
    }
    return make_batched(out, *op.bdim, op.level);
}

std::vector<int64_t> map_reduce_dims_front(const std::vector<int64_t>& dims,
                                           int64_t logical_ndim) {
    std::vector<int64_t> out;
    if (dims.empty()) {
        for (int64_t d = 0; d < logical_ndim; ++d) out.push_back(d + 1);
    } else {
        out.reserve(dims.size());
        for (int64_t d : dims) out.push_back(normalize_dim(d, logical_ndim) + 1);
    }
    return out;
}

Tensor batch_mean(const Tensor& self, DType dtype) {
    Operand op = unwrap_operand(self);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xf = move_bdim_front_below(op);
        if (xf.dim() == 1) {
            out = (dtype != DType::Undefined && xf.dtype() != dtype)
                ? xf.to(dtype) : xf;
        } else {
            out = tpx::ops::mean(xf, map_reduce_dims_front({}, xf.dim() - 1), false, dtype);
        }
    }
    return make_batched(out, 0, op.level);
}

Tensor batch_mean_dim(const Tensor& self, const std::vector<int64_t>& dim,
                      bool keepdim, DType dtype) {
    Operand op = unwrap_operand(self);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xf = move_bdim_front_below(op);
        auto mapped = map_reduce_dims_front(dim, xf.dim() - 1);
        out = mapped.empty()
            ? ((dtype != DType::Undefined && xf.dtype() != dtype) ? xf.to(dtype) : xf)
            : tpx::ops::mean(xf, mapped, keepdim, dtype);
    }
    return make_batched(out, 0, op.level);
}

Tensor batch_prod(const Tensor& self, DType dtype) {
    Operand op = unwrap_operand(self);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xf = move_bdim_front_below(op);
        if (xf.dim() == 1) {
            out = (dtype != DType::Undefined && xf.dtype() != dtype)
                ? xf.to(dtype) : xf;
        } else {
            out = tpx::ops::prod(xf, map_reduce_dims_front({}, xf.dim() - 1), false, dtype);
        }
    }
    return make_batched(out, 0, op.level);
}

Tensor batch_prod_dim(const Tensor& self, const std::vector<int64_t>& dim,
                      bool keepdim, DType dtype) {
    Operand op = unwrap_operand(self);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xf = move_bdim_front_below(op);
        auto mapped = map_reduce_dims_front(dim, xf.dim() - 1);
        out = mapped.empty()
            ? ((dtype != DType::Undefined && xf.dtype() != dtype) ? xf.to(dtype) : xf)
            : tpx::ops::prod(xf, mapped, keepdim, dtype);
    }
    return make_batched(out, 0, op.level);
}

Tensor batch_var(const Tensor& self, int64_t correction) {
    Operand op = unwrap_operand(self);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xf = move_bdim_front_below(op);
        out = tpx::ops::var(xf, map_reduce_dims_front({}, xf.dim() - 1), correction, false);
    }
    return make_batched(out, 0, op.level);
}

Tensor batch_var_dim(const Tensor& self, const std::vector<int64_t>& dim,
                     int64_t correction, bool keepdim) {
    Operand op = unwrap_operand(self);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xf = move_bdim_front_below(op);
        out = tpx::ops::var(xf, map_reduce_dims_front(dim, xf.dim() - 1), correction, keepdim);
    }
    return make_batched(out, 0, op.level);
}

Tensor batch_std(const Tensor& self, int64_t correction) {
    Operand op = unwrap_operand(self);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xf = move_bdim_front_below(op);
        out = tpx::ops::std(xf, map_reduce_dims_front({}, xf.dim() - 1), correction, false);
    }
    return make_batched(out, 0, op.level);
}

Tensor batch_std_dim(const Tensor& self, const std::vector<int64_t>& dim,
                     int64_t correction, bool keepdim) {
    Operand op = unwrap_operand(self);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xf = move_bdim_front_below(op);
        out = tpx::ops::std(xf, map_reduce_dims_front(dim, xf.dim() - 1), correction, keepdim);
    }
    return make_batched(out, 0, op.level);
}

Tensor batch_amax(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
    Operand op = unwrap_operand(self);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xf = move_bdim_front_below(op);
        auto mapped = map_reduce_dims_front(dim, xf.dim() - 1);
        out = mapped.empty() ? xf : tpx::ops::amax(xf, mapped, keepdim);
    }
    return make_batched(out, 0, op.level);
}

Tensor batch_amin(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
    Operand op = unwrap_operand(self);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xf = move_bdim_front_below(op);
        auto mapped = map_reduce_dims_front(dim, xf.dim() - 1);
        out = mapped.empty() ? xf : tpx::ops::amin(xf, mapped, keepdim);
    }
    return make_batched(out, 0, op.level);
}

Tensor batch_argmax(const Tensor& self, std::optional<int64_t> dim, bool keepdim) {
    Operand op = unwrap_operand(self);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xf = move_bdim_front_below(op);
        if (!dim.has_value()) {
            const int64_t b = xf.size(0);
            Tensor flat = tpx::ops::reshape(xf, {b, -1});
            out = tpx::ops::argmax(flat, 1, false);
        } else {
            const int64_t mapped = normalize_dim(*dim, xf.dim() - 1) + 1;
            out = tpx::ops::argmax(xf, mapped, keepdim);
        }
    }
    return make_batched(out, 0, op.level);
}

Tensor batch_argmin(const Tensor& self, std::optional<int64_t> dim, bool keepdim) {
    Operand op = unwrap_operand(self);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xf = move_bdim_front_below(op);
        if (!dim.has_value()) {
            const int64_t b = xf.size(0);
            Tensor flat = tpx::ops::reshape(xf, {b, -1});
            out = tpx::ops::argmin(flat, 1, false);
        } else {
            const int64_t mapped = normalize_dim(*dim, xf.dim() - 1) + 1;
            out = tpx::ops::argmin(xf, mapped, keepdim);
        }
    }
    return make_batched(out, 0, op.level);
}

// --- Losses (mse, l1, smooth_l1, huber, bce, bce_with_logits, nll, cross_entropy) ---

Tensor reduce_batched_loss_below(const Tensor& unreduced, int64_t reduction) {
    // `unreduced` has shape [B, *logical].
    if (reduction == 0 || unreduced.dim() == 1) return unreduced;
    std::vector<int64_t> dims;
    for (int64_t d = 1; d < unreduced.dim(); ++d) dims.push_back(d);
    if (reduction == 2) return tpx::ops::sum(unreduced, dims, false, DType::Undefined);
    return tpx::ops::mean(unreduced, dims, false, DType::Undefined);
}

template <typename LossFn>
Tensor batch_pointwise_loss(const Tensor& self, const Tensor& target,
                            int64_t reduction, LossFn&& fn) {
    Operand s_op = unwrap_operand(self);
    Operand t_op = unwrap_operand(target);
    const Layer active = current_vmap_layer();
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor sv = ensure_bdim_front_below(s_op, active.batch_size);
        Tensor tv = ensure_bdim_front_below(t_op, active.batch_size);
        Tensor unreduced = fn(sv, tv);
        out = reduce_batched_loss_below(unreduced, reduction);
    }
    return make_batched(out, 0, active.level);
}

Tensor batch_mse_loss(const Tensor& s, const Tensor& t, int64_t reduction) {
    return batch_pointwise_loss(s, t, reduction, [](const Tensor& a, const Tensor& b) {
        return tpx::ops::mse_loss(a, b, 0);
    });
}
Tensor batch_l1_loss(const Tensor& s, const Tensor& t, int64_t reduction) {
    return batch_pointwise_loss(s, t, reduction, [](const Tensor& a, const Tensor& b) {
        return tpx::ops::l1_loss(a, b, 0);
    });
}
Tensor batch_smooth_l1_loss(const Tensor& s, const Tensor& t, int64_t reduction, double beta) {
    return batch_pointwise_loss(s, t, reduction, [beta](const Tensor& a, const Tensor& b) {
        return tpx::ops::smooth_l1_loss(a, b, 0, beta);
    });
}
Tensor batch_huber_loss(const Tensor& s, const Tensor& t, int64_t reduction, double delta) {
    return batch_pointwise_loss(s, t, reduction, [delta](const Tensor& a, const Tensor& b) {
        return tpx::ops::huber_loss(a, b, 0, delta);
    });
}

Tensor batch_binary_cross_entropy(
    const Tensor& self, const Tensor& target,
    const std::optional<Tensor>& weight, int64_t reduction) {
    Operand s_op = unwrap_operand(self);
    Operand t_op = unwrap_operand(target);
    Operand w_op{Tensor(), std::nullopt, -1};
    const bool has_w = weight.has_value() && weight->defined();
    if (has_w) w_op = unwrap_operand(*weight);
    const Layer active = current_vmap_layer();
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor sv = ensure_bdim_front_below(s_op, active.batch_size);
        Tensor tv = ensure_bdim_front_below(t_op, active.batch_size);
        Tensor unreduced = tpx::ops::binary_cross_entropy(sv, tv, std::nullopt, 0);
        if (has_w) {
            Tensor wv = w_op.bdim.has_value()
                ? move_bdim_front_below(w_op)
                : tpx::ops::unsqueeze(w_op.value, 0);
            unreduced = tpx::ops::mul(unreduced, wv);
        }
        out = reduce_batched_loss_below(unreduced, reduction);
    }
    return make_batched(out, 0, active.level);
}

Tensor batch_binary_cross_entropy_with_logits(
    const Tensor& self, const Tensor& target,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& pos_weight, int64_t reduction) {
    Operand s_op = unwrap_operand(self);
    Operand t_op = unwrap_operand(target);
    Operand w_op{Tensor(), std::nullopt, -1};
    Operand pw_op{Tensor(), std::nullopt, -1};
    const bool has_w = weight.has_value() && weight->defined();
    const bool has_pw = pos_weight.has_value() && pos_weight->defined();
    if (has_w) w_op = unwrap_operand(*weight);
    if (has_pw) pw_op = unwrap_operand(*pos_weight);
    const Layer active = current_vmap_layer();
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor sv = ensure_bdim_front_below(s_op, active.batch_size);
        Tensor tv = ensure_bdim_front_below(t_op, active.batch_size);
        std::optional<Tensor> pw_aligned;
        if (has_pw) {
            pw_aligned = pw_op.bdim.has_value()
                ? move_bdim_front_below(pw_op)
                : pw_op.value;
        }
        Tensor unreduced = tpx::ops::binary_cross_entropy_with_logits(
            sv, tv, std::nullopt, pw_aligned, 0);
        if (has_w) {
            Tensor wv = w_op.bdim.has_value()
                ? move_bdim_front_below(w_op)
                : tpx::ops::unsqueeze(w_op.value, 0);
            unreduced = tpx::ops::mul(unreduced, wv);
        }
        out = reduce_batched_loss_below(unreduced, reduction);
    }
    return make_batched(out, 0, active.level);
}

template <typename ClassLossFn>
Tensor batch_class_loss_impl(
    const Tensor& self, const Tensor& target,
    const std::optional<Tensor>& weight,
    int64_t reduction, int64_t ignore_index,
    ClassLossFn&& fn) {
    Operand s_op = unwrap_operand(self);
    Operand t_op = unwrap_operand(target);
    Operand w_op{Tensor(), std::nullopt, -1};
    const bool has_w = weight.has_value() && weight->defined();
    if (has_w) w_op = unwrap_operand(*weight);
    TP_CHECK(!has_w || !w_op.bdim.has_value(),
             "vmap: batched class weight for nll_loss/cross_entropy_loss is not supported natively");

    const Layer active = current_vmap_layer();
    const int64_t batch_size = active.batch_size;
    const int64_t s_logical_rank =
        static_cast<int64_t>(s_op.value.dim()) - (s_op.bdim.has_value() ? 1 : 0);

    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor sv = ensure_bdim_front_below(s_op, batch_size);
        Tensor tv = ensure_bdim_front_below(t_op, batch_size);
        if (s_logical_rank == 1) {
            // Logical input [C], target [] -> physical [B, C], [B].
            out = fn(sv, tv, weight);
        } else {
            // Logical input [N, C, *], target [N, *] -> fold B*N into dim 0.
            Tensor sv_f = fold_front_into(sv, 0);
            Tensor tv_f = fold_front_into(tv, 0);
            Tensor unreduced = unfold_dim(fn(sv_f, tv_f, weight), 0, batch_size);
            if (reduction == 0) {
                out = unreduced;
            } else if (reduction == 2) {
                out = reduce_batched_loss_below(unreduced, 2);
            } else {
                // Mean: account for ignore_index and optional class weights.
                Tensor valid = tpx::ops::ne(tv, Scalar(ignore_index));
                Tensor denom_elem;
                if (has_w) {
                    Tensor safe_t = tpx::ops::where(valid, tv, Scalar(0));
                    Tensor gathered = tpx::ops::embedding(
                        tpx::ops::unsqueeze(w_op.value, -1), safe_t, -1, false, false);
                    gathered = tpx::ops::squeeze(gathered, -1);
                    denom_elem = tpx::ops::where(valid, gathered, Scalar(0));
                } else {
                    denom_elem = valid.to(unreduced.dtype());
                }
                Tensor num = reduce_batched_loss_below(unreduced, 2);
                Tensor den = reduce_batched_loss_below(denom_elem, 2);
                out = tpx::ops::div(num, den);
            }
        }
    }
    return make_batched(out, 0, active.level);
}

Tensor batch_nll_loss(const Tensor& self, const Tensor& target,
                      const std::optional<Tensor>& weight,
                      int64_t reduction, int64_t ignore_index) {
    return batch_class_loss_impl(
        self, target, weight, reduction, ignore_index,
        [ignore_index](const Tensor& s, const Tensor& t, const std::optional<Tensor>& w) {
            return tpx::ops::nll_loss(s, t, w, 0, ignore_index);
        });
}

Tensor batch_cross_entropy_loss(const Tensor& self, const Tensor& target,
                                const std::optional<Tensor>& weight,
                                int64_t reduction, int64_t ignore_index,
                                double label_smoothing) {
    return batch_class_loss_impl(
        self, target, weight, reduction, ignore_index,
        [ignore_index, label_smoothing](const Tensor& s, const Tensor& t,
                                        const std::optional<Tensor>& w) {
            return tpx::ops::cross_entropy_loss(s, t, w, 0, ignore_index, label_smoothing);
        });
}

// --- Linear Algebra (natively supports arbitrary leading batch dims) ---

Tensor batch_linalg_cholesky(const Tensor& A, bool upper) {
    Operand op = unwrap_operand(A);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        out = tpx::ops::linalg_cholesky(move_bdim_front_below(op), upper);
    }
    return make_batched(out, 0, op.level);
}

Tensor batch_linalg_inv(const Tensor& A) {
    Operand op = unwrap_operand(A);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        out = tpx::ops::linalg_inv(move_bdim_front_below(op));
    }
    return make_batched(out, 0, op.level);
}

Tensor batch_linalg_det(const Tensor& A) {
    Operand op = unwrap_operand(A);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        out = tpx::ops::linalg_det(move_bdim_front_below(op));
    }
    return make_batched(out, 0, op.level);
}

std::tuple<Tensor, Tensor> batch_linalg_slogdet(const Tensor& A) {
    Operand op = unwrap_operand(A);
    Tensor sign, logabsdet;
    {
        transform::DynamicLayerBackGuard below;
        auto res = tpx::ops::linalg_slogdet(move_bdim_front_below(op));
        sign = std::get<0>(res);
        logabsdet = std::get<1>(res);
    }
    return std::make_tuple(make_batched(sign, 0, op.level),
                           make_batched(logabsdet, 0, op.level));
}

Tensor batch_linalg_solve(const Tensor& A, const Tensor& B, bool left) {
    Operand a_op = unwrap_operand(A);
    Operand b_op = unwrap_operand(B);
    const Layer active = current_vmap_layer();
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor av = ensure_bdim_front_below(a_op, active.batch_size);
        Tensor bv = ensure_bdim_front_below(b_op, active.batch_size);
        out = tpx::ops::linalg_solve(av, bv, left);
    }
    return make_batched(out, 0, active.level);
}

std::tuple<Tensor, Tensor> batch_linalg_qr(const Tensor& A, const std::string& mode) {
    Operand op = unwrap_operand(A);
    Tensor Q, R;
    {
        transform::DynamicLayerBackGuard below;
        auto res = tpx::ops::linalg_qr(move_bdim_front_below(op), mode);
        Q = std::get<0>(res);
        R = std::get<1>(res);
    }
    return std::make_tuple(make_batched(Q, 0, op.level),
                           make_batched(R, 0, op.level));
}

std::tuple<Tensor, Tensor, Tensor> batch_linalg_svd(
    const Tensor& A, bool full_matrices, const std::optional<std::string>& driver) {
    Operand op = unwrap_operand(A);
    Tensor U, S, Vh;
    {
        transform::DynamicLayerBackGuard below;
        auto res = tpx::ops::linalg_svd(move_bdim_front_below(op), full_matrices, driver);
        U = std::get<0>(res);
        S = std::get<1>(res);
        Vh = std::get<2>(res);
    }
    return std::make_tuple(make_batched(U, 0, op.level),
                           make_batched(S, 0, op.level),
                           make_batched(Vh, 0, op.level));
}

std::tuple<Tensor, Tensor> batch_linalg_eigh(const Tensor& A, const std::string& UPLO) {
    Operand op = unwrap_operand(A);
    Tensor L, V;
    {
        transform::DynamicLayerBackGuard below;
        auto res = tpx::ops::linalg_eigh(move_bdim_front_below(op), UPLO);
        L = std::get<0>(res);
        V = std::get<1>(res);
    }
    return std::make_tuple(make_batched(L, 0, op.level),
                           make_batched(V, 0, op.level));
}

Tensor batch_linalg_eigvalsh(const Tensor& A, const std::string& UPLO) {
    Operand op = unwrap_operand(A);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        out = tpx::ops::linalg_eigvalsh(move_bdim_front_below(op), UPLO);
    }
    return make_batched(out, 0, op.level);
}

Tensor batch_linalg_vector_norm(
    const Tensor& self, const Scalar& ord,
    const std::optional<std::vector<int64_t>>& dim,
    bool keepdim, std::optional<DType> dtype) {
    Operand op = unwrap_operand(self);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xf = move_bdim_front_below(op);
        std::vector<int64_t> mapped = map_reduce_dims_front(
            dim.has_value() ? *dim : std::vector<int64_t>{}, xf.dim() - 1);
        out = tpx::ops::linalg_vector_norm(xf, ord, mapped, keepdim, dtype);
    }
    return make_batched(out, 0, op.level);
}

Tensor batch_linalg_matrix_norm(
    const Tensor& self, const Scalar& ord,
    const std::vector<int64_t>& dim,
    bool keepdim, std::optional<DType> dtype) {
    Operand op = unwrap_operand(self);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xf = move_bdim_front_below(op);
        std::vector<int64_t> mapped = map_reduce_dims_front(dim, xf.dim() - 1);
        out = tpx::ops::linalg_matrix_norm(xf, ord, mapped, keepdim, dtype);
    }
    return make_batched(out, 0, op.level);
}

Tensor batch_linalg_norm(
    const Tensor& self, const std::optional<Scalar>& ord,
    const std::optional<std::vector<int64_t>>& dim,
    bool keepdim, std::optional<DType> dtype) {
    Operand op = unwrap_operand(self);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor xf = move_bdim_front_below(op);
        std::vector<int64_t> mapped = map_reduce_dims_front(
            dim.has_value() ? *dim : std::vector<int64_t>{}, xf.dim() - 1);
        out = tpx::ops::linalg_norm(xf, ord, mapped, keepdim, dtype);
    }
    return make_batched(out, 0, op.level);
}

// ---------------------------------------------------------------------------
// Randomness batch rules (registered on VmapMode so unbatched calls under
// vmap also enforce Randomness::Error and honor Same / Different semantics).
// ---------------------------------------------------------------------------

Tensor batch_dropout(const Tensor& input, double p, bool train) {
    const Layer active = current_vmap_layer();
    Operand op = unwrap_operand(input);
    if (train) {
        check_randomness(active);
    }
    if (!train) {
        if (!op.bdim.has_value()) {
            transform::DynamicLayerBackGuard below;
            return tpx::ops::dropout(op.value, p, false);
        }
        Tensor out;
        {
            transform::DynamicLayerBackGuard below;
            out = tpx::ops::dropout(op.value, p, false);
        }
        return make_batched(out, *op.bdim, active.level);
    }
    if (active.randomness == Randomness::Different) {
        Tensor out;
        {
            transform::DynamicLayerBackGuard below;
            Tensor val = ensure_bdim_front_below(op, active.batch_size);
            out = tpx::ops::dropout(val, p, true);
        }
        return make_batched(out, 0, active.level);
    }
    // Randomness::Same
    if (!op.bdim.has_value()) {
        transform::DynamicLayerBackGuard below;
        return tpx::ops::dropout(op.value, p, true);
    }
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor front = move_bdim_front_below(op);
        std::vector<int64_t> lshape;
        lshape.reserve(static_cast<size_t>(std::max<int64_t>(0, front.dim() - 1)));
        for (int64_t d = 1; d < front.dim(); ++d) {
            lshape.push_back(front.size(static_cast<size_t>(d)));
        }
        Tensor ones = Tensor::ones(lshape, front.dtype(), front.device());
        Tensor scaled_mask = tpx::ops::dropout(ones, p, true);
        out = tpx::ops::mul(front, scaled_mask);
    }
    return make_batched(out, 0, active.level);
}

std::tuple<Tensor, Tensor> batch_native_dropout(
    const Tensor& input, double p, std::optional<bool> train) {
    const Layer active = current_vmap_layer();
    Operand op = unwrap_operand(input);
    const bool is_train = !train.has_value() || *train;
    if (is_train) {
        check_randomness(active);
    }
    if (!is_train) {
        if (!op.bdim.has_value()) {
            transform::DynamicLayerBackGuard below;
            return tpx::ops::native_dropout(op.value, p, train);
        }
        std::tuple<Tensor, Tensor> res;
        {
            transform::DynamicLayerBackGuard below;
            res = tpx::ops::native_dropout(op.value, p, train);
        }
        return std::make_tuple(
            make_batched(std::get<0>(res), *op.bdim, active.level),
            make_batched(std::get<1>(res), *op.bdim, active.level));
    }
    if (active.randomness == Randomness::Different) {
        std::tuple<Tensor, Tensor> res;
        {
            transform::DynamicLayerBackGuard below;
            Tensor val = ensure_bdim_front_below(op, active.batch_size);
            res = tpx::ops::native_dropout(val, p, train);
        }
        return std::make_tuple(
            make_batched(std::get<0>(res), 0, active.level),
            make_batched(std::get<1>(res), 0, active.level));
    }
    // Randomness::Same
    if (!op.bdim.has_value()) {
        transform::DynamicLayerBackGuard below;
        return tpx::ops::native_dropout(op.value, p, train);
    }
    Tensor out;
    Tensor mask_exp;
    {
        transform::DynamicLayerBackGuard below;
        Tensor front = move_bdim_front_below(op);
        std::vector<int64_t> lshape;
        lshape.reserve(static_cast<size_t>(std::max<int64_t>(0, front.dim() - 1)));
        for (int64_t d = 1; d < front.dim(); ++d) {
            lshape.push_back(front.size(static_cast<size_t>(d)));
        }
        Tensor ones = Tensor::ones(lshape, front.dtype(), front.device());
        auto [scaled_mask, bool_mask] = tpx::ops::native_dropout(ones, p, true);
        out = tpx::ops::mul(front, scaled_mask);
        mask_exp = tpx::ops::expand(
            tpx::ops::unsqueeze(bool_mask, 0),
            prepend_batch_size(lshape, active.batch_size), false);
    }
    return std::make_tuple(
        make_batched(out, 0, active.level),
        make_batched(mask_exp, 0, active.level));
}

Tensor batch_bernoulli(const Tensor& self, std::optional<Generator> generator) {
    const Layer active = current_vmap_layer();
    check_randomness(active);
    Operand op = unwrap_operand(self);
    if (active.randomness == Randomness::Different) {
        Tensor out;
        {
            transform::DynamicLayerBackGuard below;
            Tensor val = ensure_bdim_front_below(op, active.batch_size);
            out = tpx::ops::bernoulli(val, generator);
        }
        return make_batched(out, 0, active.level);
    }
    if (op.bdim.has_value()) {
        TP_THROW(RuntimeError,
                 "vmap: randomness='same' is not supported for bernoulli with a batched input tensor");
    }
    transform::DynamicLayerBackGuard below;
    return tpx::ops::bernoulli(op.value, generator);
}

Tensor batch_bernoulli_p(const Tensor& self, double p,
                         std::optional<Generator> generator) {
    const Layer active = current_vmap_layer();
    check_randomness(active);
    Operand op = unwrap_operand(self);
    if (active.randomness == Randomness::Different) {
        Tensor out;
        {
            transform::DynamicLayerBackGuard below;
            Tensor val = ensure_bdim_front_below(op, active.batch_size);
            out = tpx::ops::bernoulli(val, p, generator);
        }
        return make_batched(out, 0, active.level);
    }
    if (!op.bdim.has_value()) {
        transform::DynamicLayerBackGuard below;
        return tpx::ops::bernoulli(op.value, p, generator);
    }
    Tensor sample;
    {
        transform::DynamicLayerBackGuard below;
        Tensor tmpl = Tensor::empty(
            logical_shape(op), op.value.dtype(), op.value.device());
        sample = tpx::ops::bernoulli(tmpl, p, generator);
    }
    return expand_same_random(std::move(sample), active);
}

Tensor batch_poisson(const Tensor& self, std::optional<Generator> generator) {
    const Layer active = current_vmap_layer();
    check_randomness(active);
    Operand op = unwrap_operand(self);
    if (active.randomness == Randomness::Different) {
        Tensor out;
        {
            transform::DynamicLayerBackGuard below;
            Tensor val = ensure_bdim_front_below(op, active.batch_size);
            out = tpx::ops::poisson(val, generator);
        }
        return make_batched(out, 0, active.level);
    }
    if (op.bdim.has_value()) {
        TP_THROW(RuntimeError,
                 "vmap: randomness='same' is not supported for poisson with a batched input tensor");
    }
    transform::DynamicLayerBackGuard below;
    return tpx::ops::poisson(op.value, generator);
}

Tensor batch_normal_tensor_float(const Tensor& mean, double std,
                                 std::optional<Generator> generator) {
    const Layer active = current_vmap_layer();
    check_randomness(active);
    Operand op = unwrap_operand(mean);
    if (active.randomness == Randomness::Different) {
        Tensor out;
        {
            transform::DynamicLayerBackGuard below;
            Tensor val = ensure_bdim_front_below(op, active.batch_size);
            out = tpx::ops::normal(val, std, generator);
        }
        return make_batched(out, 0, active.level);
    }
    if (!op.bdim.has_value()) {
        transform::DynamicLayerBackGuard below;
        return tpx::ops::normal(op.value, std, generator);
    }
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor front = move_bdim_front_below(op);
        Tensor noise = tpx::ops::normal(
            0.0, std, logical_shape(op), generator, front.dtype(),
            std::nullopt, front.device(), std::nullopt);
        out = tpx::ops::add(front, noise, Scalar(1));
    }
    return make_batched(out, 0, active.level);
}

Tensor batch_normal_float_tensor(double mean, const Tensor& std,
                                 std::optional<Generator> generator) {
    const Layer active = current_vmap_layer();
    check_randomness(active);
    Operand op = unwrap_operand(std);
    if (active.randomness == Randomness::Different) {
        Tensor out;
        {
            transform::DynamicLayerBackGuard below;
            Tensor val = ensure_bdim_front_below(op, active.batch_size);
            out = tpx::ops::normal(mean, val, generator);
        }
        return make_batched(out, 0, active.level);
    }
    if (!op.bdim.has_value()) {
        transform::DynamicLayerBackGuard below;
        return tpx::ops::normal(mean, op.value, generator);
    }
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor front = move_bdim_front_below(op);
        Tensor z = tpx::ops::normal(
            0.0, 1.0, logical_shape(op), generator, front.dtype(),
            std::nullopt, front.device(), std::nullopt);
        out = tpx::ops::add(tpx::ops::mul(front, z), Scalar(mean), Scalar(1));
    }
    return make_batched(out, 0, active.level);
}

Tensor batch_normal_tensor_tensor(const Tensor& mean, const Tensor& std,
                                  std::optional<Generator> generator) {
    const Layer active = current_vmap_layer();
    check_randomness(active);
    Operand m_op = unwrap_operand(mean);
    Operand s_op = unwrap_operand(std);
    const bool any_batched = m_op.bdim.has_value() || s_op.bdim.has_value();
    if (active.randomness == Randomness::Different) {
        Tensor out;
        {
            transform::DynamicLayerBackGuard below;
            if (!any_batched) {
                Tensor m_exp = ensure_bdim_front_below(m_op, active.batch_size);
                out = tpx::ops::normal(m_exp, s_op.value, generator);
            } else {
                auto vals = broadcast_values(m_op, s_op);
                out = tpx::ops::normal(vals.first, vals.second, generator);
            }
        }
        return make_batched(out, 0, active.level);
    }
    if (!any_batched) {
        transform::DynamicLayerBackGuard below;
        return tpx::ops::normal(m_op.value, s_op.value, generator);
    }
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        auto vals = broadcast_values(m_op, s_op);
        Tensor zero_like = tpx::ops::add(vals.first, vals.second, Scalar(0));
        std::vector<int64_t> lshape;
        lshape.reserve(static_cast<size_t>(std::max<int64_t>(0, zero_like.dim() - 1)));
        for (int64_t d = 1; d < zero_like.dim(); ++d) {
            lshape.push_back(zero_like.size(static_cast<size_t>(d)));
        }
        Tensor z = tpx::ops::normal(
            0.0, 1.0, lshape, generator, zero_like.dtype(),
            std::nullopt, zero_like.device(), std::nullopt);
        out = tpx::ops::add(vals.first, tpx::ops::mul(vals.second, z), Scalar(1));
    }
    return make_batched(out, 0, active.level);
}

Tensor batch_normal_float_float(
    double mean, double std, const std::vector<int64_t>& size,
    std::optional<Generator> generator, std::optional<DType> dtype,
    std::optional<int64_t> layout, std::optional<Device> device,
    std::optional<bool> pin_memory) {
    const Layer active = current_vmap_layer();
    check_randomness(active);
    if (active.randomness == Randomness::Different) {
        Tensor out;
        {
            transform::DynamicLayerBackGuard below;
            out = tpx::ops::normal(
                mean, std, prepend_batch_size(size, active.batch_size),
                generator, dtype, layout, device, pin_memory);
        }
        return make_batched(out, 0, active.level);
    }
    Tensor sample;
    {
        transform::DynamicLayerBackGuard below;
        sample = tpx::ops::normal(
            mean, std, size, generator, dtype, layout, device, pin_memory);
    }
    return expand_same_random(std::move(sample), active);
}

Tensor& batch_uniform_(Tensor& self, double from, double to,
                       std::optional<Generator> generator) {
    const Layer active = current_vmap_layer();
    check_randomness(active);
    Operand op = unwrap_operand(self);
    if (active.randomness == Randomness::Different) {
        TP_CHECK(op.bdim.has_value(),
                 "vmap: cannot use different inplace randomness (uniform_) on an unbatched tensor");
        transform::DynamicLayerBackGuard below;
        Tensor front = move_bdim_front_below(op);
        tpx::ops::uniform_(front, from, to, generator);
        return self;
    }
    transform::DynamicLayerBackGuard below;
    if (!op.bdim.has_value()) {
        tpx::ops::uniform_(op.value, from, to, generator);
        return self;
    }
    Tensor tmp = Tensor::empty(
        logical_shape(op), op.value.dtype(), op.value.device());
    tpx::ops::uniform_(tmp, from, to, generator);
    Tensor front = move_bdim_front_below(op);
    front.copy_(tmp);
    return self;
}

Tensor& batch_normal_(Tensor& self, double mean, double std,
                      std::optional<Generator> generator) {
    const Layer active = current_vmap_layer();
    check_randomness(active);
    Operand op = unwrap_operand(self);
    if (active.randomness == Randomness::Different) {
        TP_CHECK(op.bdim.has_value(),
                 "vmap: cannot use different inplace randomness (normal_) on an unbatched tensor");
        transform::DynamicLayerBackGuard below;
        Tensor front = move_bdim_front_below(op);
        tpx::ops::normal_(front, mean, std, generator);
        return self;
    }
    transform::DynamicLayerBackGuard below;
    if (!op.bdim.has_value()) {
        tpx::ops::normal_(op.value, mean, std, generator);
        return self;
    }
    Tensor tmp = Tensor::empty(
        logical_shape(op), op.value.dtype(), op.value.device());
    tpx::ops::normal_(tmp, mean, std, generator);
    Tensor front = move_bdim_front_below(op);
    front.copy_(tmp);
    return self;
}

Tensor batch_multinomial(const Tensor& self, int64_t num_samples,
                         bool replacement, std::optional<Generator> generator) {
    const Layer active = current_vmap_layer();
    check_randomness(active);
    Operand op = unwrap_operand(self);
    if (active.randomness == Randomness::Different) {
        const int64_t logical_rank =
            static_cast<int64_t>(op.value.dim()) - (op.bdim.has_value() ? 1 : 0);
        Tensor out;
        {
            transform::DynamicLayerBackGuard below;
            Tensor val = ensure_bdim_front_below(op, active.batch_size);
            if (logical_rank == 2) {
                val = fold_front_into(val, 0);
                out = tpx::ops::multinomial(val, num_samples, replacement, generator);
                out = unfold_dim(out, 0, active.batch_size);
            } else {
                out = tpx::ops::multinomial(val, num_samples, replacement, generator);
            }
        }
        return make_batched(out, 0, active.level);
    }
    if (op.bdim.has_value()) {
        TP_THROW(RuntimeError,
                 "vmap: randomness='same' is not supported for multinomial with a batched input tensor");
    }
    transform::DynamicLayerBackGuard below;
    return tpx::ops::multinomial(op.value, num_samples, replacement, generator);
}

// ---------------------------------------------------------------------------
// Native batch rules for BLAS fused ops, masked_fill, topk, sort, diagonal,
// triu, einsum, and in-place arithmetic / fills.
// ---------------------------------------------------------------------------

Tensor batch_addmm(const Tensor& self, const Tensor& mat1, const Tensor& mat2,
                   const Scalar& beta, const Scalar& alpha) {
    const Layer active = current_vmap_layer();
    const int64_t B = active.batch_size;
    Operand s_op = unwrap_operand(self);
    Operand m1_op = unwrap_operand(mat1);
    Operand m2_op = unwrap_operand(mat2);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor m1 = ensure_bdim_front_below(m1_op, B);
        Tensor m2 = ensure_bdim_front_below(m2_op, B);
        const int64_t M = m1.size(1);
        const int64_t N = m2.size(2);
        Tensor s_base = s_op.bdim.has_value() ? move_bdim_front_below(s_op) : s_op.value;
        Tensor s_padded = pad_front_to_rank_below(s_base, s_op.bdim.has_value(), 2);
        Tensor s_exp = tpx::ops::expand(s_padded, {B, M, N}, false);
        out = tpx::ops::baddbmm(s_exp, m1, m2, beta, alpha);
    }
    return make_batched(out, 0, active.level);
}

Tensor batch_baddbmm(const Tensor& self, const Tensor& batch1, const Tensor& batch2,
                     const Scalar& beta, const Scalar& alpha) {
    const Layer active = current_vmap_layer();
    const int64_t B = active.batch_size;
    Operand s_op = unwrap_operand(self);
    Operand b1_op = unwrap_operand(batch1);
    Operand b2_op = unwrap_operand(batch2);
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor b1 = ensure_bdim_front_below(b1_op, B);
        Tensor b2 = ensure_bdim_front_below(b2_op, B);
        const int64_t G = b1.size(1);
        const int64_t M = b1.size(2);
        const int64_t P = b2.size(3);
        Tensor s_base = s_op.bdim.has_value() ? move_bdim_front_below(s_op) : s_op.value;
        Tensor s_padded = pad_front_to_rank_below(s_base, s_op.bdim.has_value(), 3);
        Tensor s_exp = tpx::ops::expand(s_padded, {B, G, M, P}, false);
        Tensor s_flat = fold_front_into(s_exp, 0);
        Tensor b1_flat = fold_front_into(b1, 0);
        Tensor b2_flat = fold_front_into(b2, 0);
        out = tpx::ops::baddbmm(s_flat, b1_flat, b2_flat, beta, alpha);
        out = unfold_dim(out, 0, B);
    }
    return make_batched(out, 0, active.level);
}

Tensor batch_masked_fill_scalar_impl(const char* op_name, const Tensor& self,
                                     const Tensor& mask, const Scalar& value) {
    return binary_impl(self, mask, [&](const Tensor& a, const Tensor& m) {
        return call_next<Tensor, const Tensor&, const Tensor&, const Scalar&>(
            op_name, a, a, m, value);
    });
}

Tensor batch_masked_fill(const Tensor& self, const Tensor& mask,
                         const Scalar& value) {
    return batch_masked_fill_scalar_impl("masked_fill", self, mask, value);
}

Tensor batch_masked_fill_scalar(const Tensor& self, const Tensor& mask,
                                const Scalar& value) {
    return batch_masked_fill_scalar_impl("masked_fill.Scalar", self, mask, value);
}

Tensor batch_masked_fill_tensor(const Tensor& self, const Tensor& mask,
                                const Tensor& value) {
    const Layer active = current_vmap_layer();
    Operand s_op = unwrap_operand(self);
    Operand m_op = unwrap_operand(mask);
    Operand v_op = unwrap_operand(value);
    if (!v_op.bdim.has_value()) {
        return binary_impl(self, mask, [&](const Tensor& a, const Tensor& m) {
            return call_next<Tensor, const Tensor&, const Tensor&, const Tensor&>(
                "masked_fill.Tensor", a, a, m, value);
        });
    }
    // Batched scalar value: lower to vectorized where(mask, value, self).
    const int64_t s_rank =
        static_cast<int64_t>(s_op.value.dim()) - (s_op.bdim.has_value() ? 1 : 0);
    const int64_t m_rank =
        static_cast<int64_t>(m_op.value.dim()) - (m_op.bdim.has_value() ? 1 : 0);
    const int64_t v_rank =
        static_cast<int64_t>(v_op.value.dim()) - (v_op.bdim.has_value() ? 1 : 0);
    const int64_t max_rank = std::max({s_rank, m_rank, v_rank});
    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        Tensor sv = s_op.bdim.has_value()
            ? pad_front_to_rank_below(move_bdim_front_below(s_op), true, max_rank)
            : s_op.value;
        Tensor mv = m_op.bdim.has_value()
            ? pad_front_to_rank_below(move_bdim_front_below(m_op), true, max_rank)
            : m_op.value;
        Tensor vv = pad_front_to_rank_below(move_bdim_front_below(v_op), true, max_rank);
        if (vv.dtype() != sv.dtype()) {
            vv = vv.to(sv.dtype());
        }
        out = tpx::ops::where(mv, vv, sv);
    }
    return make_batched(out, 0, active.level);
}

std::tuple<Tensor, Tensor> batch_topk(const Tensor& self, int64_t k, int64_t dim,
                                      bool largest, bool sorted, int64_t impl) {
    Operand op = unwrap_operand(self);
    const int64_t public_dim = normalize_dim(dim, self.dim());
    const int64_t actual = public_dim < *op.bdim ? public_dim : public_dim + 1;
    auto res = call_next<std::tuple<Tensor, Tensor>, const Tensor&, int64_t,
                         int64_t, bool, bool, int64_t>(
        "topk", op.value, op.value, k, actual, largest, sorted, impl);
    return std::make_tuple(
        make_batched(std::get<0>(res), *op.bdim, op.level),
        make_batched(std::get<1>(res), *op.bdim, op.level));
}

std::tuple<Tensor, Tensor> batch_sort(const Tensor& self, int64_t dim,
                                      bool descending) {
    Operand op = unwrap_operand(self);
    const int64_t public_dim = normalize_dim(dim, self.dim());
    const int64_t actual = public_dim < *op.bdim ? public_dim : public_dim + 1;
    auto res = call_next<std::tuple<Tensor, Tensor>, const Tensor&, int64_t, bool>(
        "sort", op.value, op.value, actual, descending);
    return std::make_tuple(
        make_batched(std::get<0>(res), *op.bdim, op.level),
        make_batched(std::get<1>(res), *op.bdim, op.level));
}

std::tuple<Tensor, Tensor> batch_sort_stable(const Tensor& self,
                                             std::optional<bool> stable,
                                             int64_t dim, bool descending) {
    Operand op = unwrap_operand(self);
    const int64_t public_dim = normalize_dim(dim, self.dim());
    const int64_t actual = public_dim < *op.bdim ? public_dim : public_dim + 1;
    auto res = call_next<std::tuple<Tensor, Tensor>, const Tensor&,
                         std::optional<bool>, int64_t, bool>(
        "sort.stable", op.value, op.value, stable, actual, descending);
    return std::make_tuple(
        make_batched(std::get<0>(res), *op.bdim, op.level),
        make_batched(std::get<1>(res), *op.bdim, op.level));
}

Tensor batch_diagonal(const Tensor& self, int64_t offset, int64_t dim1,
                      int64_t dim2) {
    Operand op = unwrap_operand(self);
    const int64_t rank = self.dim();
    const int64_t d1 = normalize_dim(dim1, rank) + 1;
    const int64_t d2 = normalize_dim(dim2, rank) + 1;
    Tensor front = move_to_front(op.value, *op.bdim);
    Tensor out = call_next<Tensor, const Tensor&, int64_t, int64_t, int64_t>(
        "diagonal", front, front, offset, d1, d2);
    return make_batched(out, 0, op.level);
}

Tensor batch_triu(const Tensor& input, int64_t diagonal) {
    Operand op = unwrap_operand(input);
    Tensor front = move_to_front(op.value, *op.bdim);
    Tensor out = call_next<Tensor, const Tensor&, int64_t>(
        "triu", front, front, diagonal);
    return make_batched(out, 0, op.level);
}

Tensor batch_einsum(const std::string& equation,
                    const std::vector<Tensor>& operands,
                    const std::vector<int64_t>& path) {
    const Layer active = current_vmap_layer();
    std::vector<Operand> unwrapped;
    unwrapped.reserve(operands.size());
    for (const Tensor& t : operands) {
        unwrapped.push_back(unwrap_operand(t));
    }

    // Choose a fresh subscript letter not present in `equation`.
    char batch_char = 0;
    for (char c = 'a'; c <= 'z'; ++c) {
        if (equation.find(c) == std::string::npos) {
            batch_char = c;
            break;
        }
    }
    if (batch_char == 0) {
        for (char c = 'A'; c <= 'Z'; ++c) {
            if (equation.find(c) == std::string::npos) {
                batch_char = c;
                break;
            }
        }
    }
    TP_CHECK(batch_char != 0,
             "vmap(einsum): no unused subscript letter available for batch dimension");

    const size_t arrow = equation.find("->");
    const std::string lhs = arrow == std::string::npos ? equation : equation.substr(0, arrow);
    const bool has_rhs = arrow != std::string::npos;
    std::string rhs = has_rhs ? equation.substr(arrow + 2) : std::string();

    auto trim = [](const std::string& s) {
        size_t b = 0;
        while (b < s.size() && (s[b] == ' ' || s[b] == '\t')) ++b;
        size_t e = s.size();
        while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t')) --e;
        return s.substr(b, e - b);
    };

    std::vector<std::string> terms;
    size_t start = 0;
    while (true) {
        const size_t comma = lhs.find(',', start);
        if (comma == std::string::npos) {
            terms.push_back(trim(lhs.substr(start)));
            break;
        }
        terms.push_back(trim(lhs.substr(start, comma - start)));
        start = comma + 1;
    }
    TP_CHECK(terms.size() == operands.size(),
             "vmap(einsum): equation operand count does not match tensor list");

    if (!has_rhs) {
        // Compute implicit output subscripts (alphabetical letters with count 1,
        // preserving leading ellipsis if present).
        int counts[128] = {};
        bool has_ellipsis = false;
        for (const auto& term : terms) {
            if (term.find("...") != std::string::npos) has_ellipsis = true;
            for (char ch : term) {
                if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')) {
                    ++counts[static_cast<unsigned char>(ch)];
                }
            }
        }
        if (has_ellipsis) rhs += "...";
        for (int c = 'A'; c <= 'Z'; ++c) {
            if (counts[c] == 1) rhs.push_back(static_cast<char>(c));
        }
        for (int c = 'a'; c <= 'z'; ++c) {
            if (counts[c] == 1) rhs.push_back(static_cast<char>(c));
        }
    } else {
        rhs = trim(rhs);
    }

    std::string new_eq;
    for (size_t i = 0; i < terms.size(); ++i) {
        if (i > 0) new_eq.push_back(',');
        if (unwrapped[i].bdim.has_value()) {
            new_eq.push_back(batch_char);
        }
        new_eq += terms[i];
    }
    new_eq += "->";
    new_eq.push_back(batch_char);
    new_eq += rhs;

    Tensor out;
    {
        transform::DynamicLayerBackGuard below;
        std::vector<Tensor> phys_ops;
        phys_ops.reserve(unwrapped.size());
        for (const auto& op : unwrapped) {
            phys_ops.push_back(
                op.bdim.has_value() ? move_bdim_front_below(op) : op.value);
        }
        out = tpx::ops::einsum(new_eq, phys_ops, path);
    }
    return make_batched(out, 0, active.level);
}

Tensor& batch_add__tensor(Tensor& self, const Tensor& other, const Scalar& alpha) {
    Operand s_op = unwrap_operand(self);
    Operand o_op = unwrap_operand(other);
    if (!s_op.bdim.has_value() && o_op.bdim.has_value()) {
        TP_THROW(RuntimeError,
                 "vmap: inplace arithmetic (add_) on an unbatched tensor is not possible because "
                 "there exists a Tensor other than 'self' in the current vmap level");
    }
    const int64_t s_rank =
        static_cast<int64_t>(s_op.value.dim()) - (s_op.bdim.has_value() ? 1 : 0);
    {
        transform::DynamicLayerBackGuard below;
        Tensor s_front = move_bdim_front_below(s_op);
        Tensor o_val = o_op.bdim.has_value()
            ? pad_front_to_rank_below(move_bdim_front_below(o_op), true, s_rank)
            : o_op.value;
        tpx::ops::add_(s_front, o_val, alpha);
    }
    return self;
}

Tensor& batch_add__scalar(Tensor& self, const Scalar& other, const Scalar& alpha) {
    Operand s_op = unwrap_operand(self);
    {
        transform::DynamicLayerBackGuard below;
        tpx::ops::add_(s_op.value, other, alpha);
    }
    return self;
}

Tensor& batch_mul__tensor(Tensor& self, const Tensor& other) {
    Operand s_op = unwrap_operand(self);
    Operand o_op = unwrap_operand(other);
    if (!s_op.bdim.has_value() && o_op.bdim.has_value()) {
        TP_THROW(RuntimeError,
                 "vmap: inplace arithmetic (mul_) on an unbatched tensor is not possible because "
                 "there exists a Tensor other than 'self' in the current vmap level");
    }
    const int64_t s_rank =
        static_cast<int64_t>(s_op.value.dim()) - (s_op.bdim.has_value() ? 1 : 0);
    {
        transform::DynamicLayerBackGuard below;
        Tensor s_front = move_bdim_front_below(s_op);
        Tensor o_val = o_op.bdim.has_value()
            ? pad_front_to_rank_below(move_bdim_front_below(o_op), true, s_rank)
            : o_op.value;
        tpx::ops::mul_(s_front, o_val);
    }
    return self;
}

Tensor& batch_mul__scalar(Tensor& self, const Scalar& other) {
    Operand s_op = unwrap_operand(self);
    {
        transform::DynamicLayerBackGuard below;
        tpx::ops::mul_(s_op.value, other);
    }
    return self;
}

Tensor& batch_fill__scalar(Tensor& self, const Scalar& value) {
    Operand s_op = unwrap_operand(self);
    {
        transform::DynamicLayerBackGuard below;
        tpx::ops::fill_(s_op.value, value);
    }
    return self;
}

Tensor& batch_fill__tensor(Tensor& self, const Tensor& value) {
    Operand s_op = unwrap_operand(self);
    Operand v_op = unwrap_operand(value);
    if (!s_op.bdim.has_value() && v_op.bdim.has_value()) {
        TP_THROW(RuntimeError,
                 "vmap: inplace arithmetic (fill_) on an unbatched tensor is not possible because "
                 "there exists a Tensor other than 'self' in the current vmap level");
    }
    {
        transform::DynamicLayerBackGuard below;
        if (!v_op.bdim.has_value()) {
            tpx::ops::fill_(s_op.value, v_op.value);
        } else {
            Tensor s_front = move_bdim_front_below(s_op);
            Tensor v_front = move_bdim_front_below(v_op);
            while (v_front.dim() < s_front.dim()) {
                v_front = tpx::ops::unsqueeze(v_front, -1);
            }
            s_front.copy_(v_front);
        }
    }
    return self;
}

Tensor& batch_zero_(Tensor& self) {
    Operand s_op = unwrap_operand(self);
    {
        transform::DynamicLayerBackGuard below;
        tpx::ops::zero_(s_op.value);
    }
    return self;
}

// ---------------------------------------------------------------------------
// Generic boxed loop fallback for operators without a dedicated batch rule.
// Unwraps every batched operand at the active level, loops over the batch
// dimension via boxed dispatch beneath the current transform layer (so
// autograd and nested vmap layers remain active), and stacks tensor outputs.
// ---------------------------------------------------------------------------

enum class FallbackSlotKind : uint8_t {
    PassThrough = 0,
    TensorVal = 1,
    MutableTensorRef = 2,
    OptTensorVal = 3,
    VecTensorVal = 4,
    VecOptTensorVal = 5,
};

struct FallbackArgInfo {
    FallbackSlotKind kind = FallbackSlotKind::PassThrough;
    bool has_batched = false;
    Tensor front;  // unwrapped & moved to dim 0 (single-tensor kinds)
    Tensor* orig_mutable = nullptr;
    std::vector<Tensor> vec_front;
    std::vector<bool> vec_batched;
    std::vector<bool> vec_present;
};

DispatchKey dispatch_key_from_boxed_stack(const BoxedStack& stack,
                                          DispatchKey default_backend) {
    DispatchKey result = DispatchKey::EndOfKeys;
    auto consider_tensor = [&](const Tensor& t) {
        if (!t.defined()) return;
        const DispatchKey k = dispatchKeyForTensorArg(t);
        if (k == DispatchKey::EndOfKeys) return;
        if (result == DispatchKey::EndOfKeys ||
            static_cast<uint8_t>(k) > static_cast<uint8_t>(result)) {
            result = k;
        }
    };
    for (const auto& slot : stack) {
        if (auto* t = slot.get_if<Tensor>()) {
            consider_tensor(*t);
        } else if (auto* r = slot.get_if<std::reference_wrapper<const Tensor>>()) {
            consider_tensor(r->get());
        } else if (auto* mr = slot.get_if<std::reference_wrapper<Tensor>>()) {
            consider_tensor(mr->get());
        } else if (auto* ot = slot.get_if<std::optional<Tensor>>()) {
            if (ot->has_value()) consider_tensor(**ot);
        } else if (auto* or_ = slot.get_if<std::reference_wrapper<const std::optional<Tensor>>>()) {
            if (or_->get().has_value()) consider_tensor(*or_->get());
        } else if (auto* vt = slot.get_if<std::vector<Tensor>>()) {
            for (const auto& t : *vt) consider_tensor(t);
        } else if (auto* vr = slot.get_if<std::reference_wrapper<const std::vector<Tensor>>>()) {
            for (const auto& t : vr->get()) consider_tensor(t);
        } else if (auto* vot = slot.get_if<std::vector<std::optional<Tensor>>>()) {
            for (const auto& ot : *vot) if (ot.has_value()) consider_tensor(*ot);
        } else if (auto* vor = slot.get_if<std::reference_wrapper<const std::vector<std::optional<Tensor>>>>()) {
            for (const auto& ot : vor->get()) if (ot.has_value()) consider_tensor(*ot);
        }
    }
    return result == DispatchKey::EndOfKeys ? default_backend : result;
}

Tensor safe_stack_fallback(const std::vector<Tensor>& slices) {
    bool any_defined = false;
    bool all_defined = true;
    for (const auto& t : slices) {
        if (t.defined()) any_defined = true;
        else all_defined = false;
    }
    if (!any_defined) return Tensor();
    TP_CHECK(all_defined,
             "vmap fallback received a mix of defined and undefined tensor outputs");
    return tpx::ops::stack(slices, 0);
}

void vmap_boxed_fallback(const OperatorHandle& handle, DispatchKey vmap_key,
                         BoxedStack& stack) {
    auto excluded = DispatchKeySet::vmap_keys();
    impl::ExcludeDispatchKeyGuard guard(excluded);
    const Layer active = current_vmap_layer();
    const DispatchKey backend_key = toBackendKey(vmap_key);

    // 1. Inspect every argument slot for tensors batched at `active.level`.
    std::vector<FallbackArgInfo> arg_infos(stack.size());
    bool any_batched = false;
    std::vector<size_t> unbatched_mutable_slots;

    auto inspect_single = [&](const Tensor& t, FallbackArgInfo& info,
                              FallbackSlotKind kind, Tensor* mut_ptr) {
        info.kind = kind;
        info.orig_mutable = mut_ptr;
        if (participates_at_level(t, active.level)) {
            info.has_batched = true;
            any_batched = true;
        } else if (mut_ptr != nullptr) {
            unbatched_mutable_slots.push_back(static_cast<size_t>(&info - arg_infos.data()));
        }
    };

    for (size_t i = 0; i < stack.size(); ++i) {
        auto& slot = stack[i];
        auto& info = arg_infos[i];
        if (auto* t = slot.get_if<Tensor>()) {
            inspect_single(*t, info, FallbackSlotKind::TensorVal, nullptr);
        } else if (auto* r = slot.get_if<std::reference_wrapper<const Tensor>>()) {
            inspect_single(r->get(), info, FallbackSlotKind::TensorVal, nullptr);
        } else if (auto* mr = slot.get_if<std::reference_wrapper<Tensor>>()) {
            inspect_single(mr->get(), info, FallbackSlotKind::MutableTensorRef, &mr->get());
        } else if (auto* ot = slot.get_if<std::optional<Tensor>>()) {
            if (ot->has_value() && participates_at_level(**ot, active.level)) {
                info.kind = FallbackSlotKind::OptTensorVal;
                info.has_batched = true;
                any_batched = true;
            }
        } else if (auto* or_ = slot.get_if<std::reference_wrapper<const std::optional<Tensor>>>()) {
            if (or_->get().has_value() && participates_at_level(*or_->get(), active.level)) {
                info.kind = FallbackSlotKind::OptTensorVal;
                info.has_batched = true;
                any_batched = true;
            }
        } else if (auto* vt = slot.get_if<std::vector<Tensor>>()) {
            info.kind = FallbackSlotKind::VecTensorVal;
            info.vec_batched.resize(vt->size(), false);
            for (size_t k = 0; k < vt->size(); ++k) {
                if (participates_at_level((*vt)[k], active.level)) {
                    info.vec_batched[k] = true;
                    info.has_batched = true;
                    any_batched = true;
                }
            }
        } else if (auto* vr = slot.get_if<std::reference_wrapper<const std::vector<Tensor>>>()) {
            const auto& v = vr->get();
            info.kind = FallbackSlotKind::VecTensorVal;
            info.vec_batched.resize(v.size(), false);
            for (size_t k = 0; k < v.size(); ++k) {
                if (participates_at_level(v[k], active.level)) {
                    info.vec_batched[k] = true;
                    info.has_batched = true;
                    any_batched = true;
                }
            }
        } else if (auto* vot = slot.get_if<std::vector<std::optional<Tensor>>>()) {
            info.kind = FallbackSlotKind::VecOptTensorVal;
            info.vec_batched.resize(vot->size(), false);
            info.vec_present.resize(vot->size(), false);
            for (size_t k = 0; k < vot->size(); ++k) {
                if ((*vot)[k].has_value()) {
                    info.vec_present[k] = true;
                    if (participates_at_level(*(*vot)[k], active.level)) {
                        info.vec_batched[k] = true;
                        info.has_batched = true;
                        any_batched = true;
                    }
                }
            }
        } else if (auto* vor = slot.get_if<std::reference_wrapper<const std::vector<std::optional<Tensor>>>>()) {
            const auto& v = vor->get();
            info.kind = FallbackSlotKind::VecOptTensorVal;
            info.vec_batched.resize(v.size(), false);
            info.vec_present.resize(v.size(), false);
            for (size_t k = 0; k < v.size(); ++k) {
                if (v[k].has_value()) {
                    info.vec_present[k] = true;
                    if (participates_at_level(*v[k], active.level)) {
                        info.vec_batched[k] = true;
                        info.has_batched = true;
                        any_batched = true;
                    }
                }
            }
        }
    }

    if (!any_batched) {
        // No operand participates at this vmap level: forward beneath this layer.
        transform::DynamicLayerBackGuard below;
        const DispatchKey next_k =
            next_key(handle, dispatch_key_from_boxed_stack(stack, backend_key));
        Dispatcher::singleton().callBoxed(handle, next_k, stack);
        return;
    }

    TP_CHECK(unbatched_mutable_slots.empty(),
             "vmap: in-place or out= operation '", handle.name(),
             "' cannot write into an unbatched tensor when another argument is batched");
    const int64_t batch_size = active.batch_size;

    // Empty batch dimension (batch_size == 0): infer per-sample output shapes
    // and dtypes via Meta dispatch and construct [0, S...] batched outputs.
    if (batch_size == 0) {
        Device target_device(DeviceType::CPU);
        bool have_device = false;
        auto record_device = [&](const Tensor& t) {
            if (!have_device && t.defined()) {
                target_device = t.device();
                have_device = true;
            }
        };
        auto meta_excl =
            DispatchKeySet::vmap_keys() | DispatchKeySet::autograd_keys();
        meta_excl.add(DispatchKey::VmapMode);
        auto to_meta_slice = [&](const Tensor& t, int64_t drop_bdim) -> Tensor {
            if (!t.defined()) return Tensor();
            record_device(t);
            auto sh = static_cast<std::vector<int64_t>>(t.shape());
            if (drop_bdim >= 0 && drop_bdim < static_cast<int64_t>(sh.size())) {
                sh.erase(sh.begin() + drop_bdim);
            }
            transform::DynamicLayerBackGuard below;
            impl::ExcludeDispatchKeyGuard meta_guard(meta_excl);
            return Tensor::empty(sh, t.dtype(), Device(DeviceType::Meta));
        };

        BoxedStack meta_stack;
        meta_stack.reserve(stack.size());
        std::vector<Tensor> meta_mutables(stack.size());

        for (size_t i = 0; i < stack.size(); ++i) {
            const auto& info = arg_infos[i];
            if (info.kind == FallbackSlotKind::MutableTensorRef) {
                const Tensor& t = *info.orig_mutable;
                if (info.has_batched) {
                    Operand op = unwrap_operand(t);
                    meta_mutables[i] = to_meta_slice(op.value, *op.bdim);
                } else {
                    meta_mutables[i] = to_meta_slice(t, -1);
                }
                meta_stack.emplace_back(std::ref(meta_mutables[i]));
            } else if (info.kind == FallbackSlotKind::TensorVal) {
                const Tensor& t = stack[i].get_if<Tensor>()
                    ? *stack[i].get_if<Tensor>()
                    : stack[i].get_if<std::reference_wrapper<const Tensor>>()->get();
                if (info.has_batched) {
                    Operand op = unwrap_operand(t);
                    meta_stack.emplace_back(to_meta_slice(op.value, *op.bdim));
                } else {
                    meta_stack.emplace_back(to_meta_slice(t, -1));
                }
            } else if (info.kind == FallbackSlotKind::OptTensorVal) {
                const auto& opt = stack[i].get_if<std::optional<Tensor>>()
                    ? *stack[i].get_if<std::optional<Tensor>>()
                    : stack[i].get_if<std::reference_wrapper<const std::optional<Tensor>>>()->get();
                if (opt.has_value() && opt->defined()) {
                    if (info.has_batched) {
                        Operand op = unwrap_operand(*opt);
                        meta_stack.emplace_back(
                            std::optional<Tensor>(to_meta_slice(op.value, *op.bdim)));
                    } else {
                        meta_stack.emplace_back(
                            std::optional<Tensor>(to_meta_slice(*opt, -1)));
                    }
                } else {
                    meta_stack.emplace_back(std::optional<Tensor>(std::nullopt));
                }
            } else if (info.kind == FallbackSlotKind::VecTensorVal) {
                const auto& v = stack[i].get_if<std::vector<Tensor>>()
                    ? *stack[i].get_if<std::vector<Tensor>>()
                    : stack[i].get_if<std::reference_wrapper<const std::vector<Tensor>>>()->get();
                std::vector<Tensor> mv;
                mv.reserve(v.size());
                for (size_t k = 0; k < v.size(); ++k) {
                    if (info.vec_batched[k]) {
                        Operand op = unwrap_operand(v[k]);
                        mv.push_back(to_meta_slice(op.value, *op.bdim));
                    } else {
                        mv.push_back(to_meta_slice(v[k], -1));
                    }
                }
                meta_stack.emplace_back(std::move(mv));
            } else if (info.kind == FallbackSlotKind::VecOptTensorVal) {
                const auto& v = stack[i].get_if<std::vector<std::optional<Tensor>>>()
                    ? *stack[i].get_if<std::vector<std::optional<Tensor>>>()
                    : stack[i].get_if<std::reference_wrapper<const std::vector<std::optional<Tensor>>>>()->get();
                std::vector<std::optional<Tensor>> mv;
                mv.reserve(v.size());
                for (size_t k = 0; k < v.size(); ++k) {
                    if (!info.vec_present[k] || !v[k]->defined()) {
                        mv.emplace_back(std::nullopt);
                    } else if (info.vec_batched[k]) {
                        Operand op = unwrap_operand(*v[k]);
                        mv.emplace_back(to_meta_slice(op.value, *op.bdim));
                    } else {
                        mv.emplace_back(to_meta_slice(*v[k], -1));
                    }
                }
                meta_stack.emplace_back(std::move(mv));
            } else {
                // Non-tensor slot (or unbatched optional tensor that wasn't flagged):
                // still convert any unbatched defined optional tensor to Meta.
                if (auto* ot = stack[i].get_if<std::optional<Tensor>>()) {
                    if (ot->has_value() && (*ot)->defined()) {
                        meta_stack.emplace_back(
                            std::optional<Tensor>(to_meta_slice(**ot, -1)));
                    } else {
                        meta_stack.push_back(stack[i]);
                    }
                } else if (auto* or_ = stack[i].get_if<std::reference_wrapper<const std::optional<Tensor>>>()) {
                    if (or_->get().has_value() && or_->get()->defined()) {
                        meta_stack.emplace_back(
                            std::optional<Tensor>(to_meta_slice(*or_->get(), -1)));
                    } else {
                        meta_stack.push_back(stack[i]);
                    }
                } else {
                    meta_stack.push_back(stack[i]);
                }
            }
        }

        {
            transform::DynamicLayerBackGuard below;
            impl::ExcludeDispatchKeyGuard meta_guard(meta_excl);
            Dispatcher::singleton().callBoxed(handle, DispatchKey::Meta, meta_stack);
        }

        auto make_empty_batched = [&](const Tensor& m_out) -> Tensor {
            if (!m_out.defined()) return Tensor();
            auto sh = prepend_batch_size(
                static_cast<std::vector<int64_t>>(m_out.shape()), 0);
            Tensor empty_phys;
            {
                transform::DynamicLayerBackGuard below;
                empty_phys = Tensor::empty(sh, m_out.dtype(), target_device);
            }
            return make_batched(empty_phys, 0, active.level);
        };

        BoxedStack result_stack;
        result_stack.reserve(meta_stack.size());
        for (size_t r = 0; r < meta_stack.size(); ++r) {
            auto& out_slot = meta_stack[r];
            if (auto* mref = out_slot.get_if<std::reference_wrapper<Tensor>>()) {
                bool matched = false;
                for (size_t i = 0; i < stack.size(); ++i) {
                    if (arg_infos[i].kind == FallbackSlotKind::MutableTensorRef &&
                        std::addressof(meta_mutables[i]) == std::addressof(mref->get())) {
                        result_stack.emplace_back(std::ref(*arg_infos[i].orig_mutable));
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    result_stack.emplace_back(make_empty_batched(mref->get()));
                }
            } else if (auto* mt = out_slot.get_if<Tensor>()) {
                result_stack.emplace_back(make_empty_batched(*mt));
            } else if (auto* mvt = out_slot.get_if<std::vector<Tensor>>()) {
                std::vector<Tensor> bvec;
                bvec.reserve(mvt->size());
                for (const auto& mt : *mvt) {
                    bvec.push_back(make_empty_batched(mt));
                }
                result_stack.emplace_back(std::move(bvec));
            } else {
                result_stack.push_back(std::move(out_slot));
            }
        }
        stack = std::move(result_stack);
        return;
    }

    // 2. Unwrap batched operands at `active.level` before stepping below the layer.
    struct RawUnwrapped {
        Tensor val;
        int64_t bdim = 0;
    };
    std::vector<RawUnwrapped> single_unwrapped(stack.size());
    std::vector<std::vector<RawUnwrapped>> vec_unwrapped(stack.size());
    for (size_t i = 0; i < stack.size(); ++i) {
        auto& info = arg_infos[i];
        if (!info.has_batched) continue;
        if (info.kind == FallbackSlotKind::TensorVal ||
            info.kind == FallbackSlotKind::MutableTensorRef) {
            const Tensor& t = info.orig_mutable
                ? *info.orig_mutable
                : (stack[i].get_if<Tensor>()
                    ? *stack[i].get_if<Tensor>()
                    : stack[i].get_if<std::reference_wrapper<const Tensor>>()->get());
            Operand op = unwrap_operand(t);
            single_unwrapped[i] = {op.value, *op.bdim};
        } else if (info.kind == FallbackSlotKind::OptTensorVal) {
            const Tensor& t = stack[i].get_if<std::optional<Tensor>>()
                ? **stack[i].get_if<std::optional<Tensor>>()
                : *stack[i].get_if<std::reference_wrapper<const std::optional<Tensor>>>()->get();
            Operand op = unwrap_operand(t);
            single_unwrapped[i] = {op.value, *op.bdim};
        } else if (info.kind == FallbackSlotKind::VecTensorVal) {
            const auto& v = stack[i].get_if<std::vector<Tensor>>()
                ? *stack[i].get_if<std::vector<Tensor>>()
                : stack[i].get_if<std::reference_wrapper<const std::vector<Tensor>>>()->get();
            vec_unwrapped[i].resize(v.size());
            for (size_t k = 0; k < v.size(); ++k) {
                if (info.vec_batched[k]) {
                    Operand op = unwrap_operand(v[k]);
                    vec_unwrapped[i][k] = {op.value, *op.bdim};
                } else {
                    vec_unwrapped[i][k] = {v[k], -1};
                }
            }
        } else if (info.kind == FallbackSlotKind::VecOptTensorVal) {
            const auto& v = stack[i].get_if<std::vector<std::optional<Tensor>>>()
                ? *stack[i].get_if<std::vector<std::optional<Tensor>>>()
                : stack[i].get_if<std::reference_wrapper<const std::vector<std::optional<Tensor>>>>()->get();
            vec_unwrapped[i].resize(v.size());
            for (size_t k = 0; k < v.size(); ++k) {
                if (info.vec_batched[k]) {
                    Operand op = unwrap_operand(*v[k]);
                    vec_unwrapped[i][k] = {op.value, *op.bdim};
                } else if (info.vec_present[k]) {
                    vec_unwrapped[i][k] = {*v[k], -1};
                }
            }
        }
    }

    enum class OutKind : uint8_t { TensorOut, VecTensorOut, AliasMutable, ScalarOther };
    struct OutRecord {
        OutKind kind = OutKind::ScalarOther;
        size_t alias_input_idx = 0;
        std::vector<Tensor> tensor_slices;
        std::vector<std::vector<Tensor>> vec_slices;
        Tensor stacked_tensor;
        std::vector<Tensor> stacked_vec;
        BoxedValue other_val;
    };
    std::vector<OutRecord> outputs;

    // 3. Execute per-batch slices below the active vmap layer so autograd and
    //    outer vmap layers see every slice and stack operation.
    {
        transform::DynamicLayerBackGuard below;

        for (size_t i = 0; i < stack.size(); ++i) {
            auto& info = arg_infos[i];
            if (!info.has_batched) continue;
            if (info.kind == FallbackSlotKind::TensorVal ||
                info.kind == FallbackSlotKind::MutableTensorRef ||
                info.kind == FallbackSlotKind::OptTensorVal) {
                info.front = single_unwrapped[i].bdim == 0
                    ? single_unwrapped[i].val
                    : tpx::ops::movedim(single_unwrapped[i].val, single_unwrapped[i].bdim, 0);
            } else {
                info.vec_front.resize(vec_unwrapped[i].size());
                for (size_t k = 0; k < vec_unwrapped[i].size(); ++k) {
                    if (info.vec_batched[k]) {
                        info.vec_front[k] = vec_unwrapped[i][k].bdim == 0
                            ? vec_unwrapped[i][k].val
                            : tpx::ops::movedim(vec_unwrapped[i][k].val, vec_unwrapped[i][k].bdim, 0);
                    } else {
                        info.vec_front[k] = vec_unwrapped[i][k].val;
                    }
                }
            }
        }

        for (int64_t b = 0; b < batch_size; ++b) {
            BoxedStack call_stack;
            call_stack.reserve(stack.size());
            std::vector<Tensor> mutable_slices(stack.size());

            for (size_t i = 0; i < stack.size(); ++i) {
                const auto& info = arg_infos[i];
                if (!info.has_batched) {
                    call_stack.push_back(stack[i]);
                    continue;
                }
                if (info.kind == FallbackSlotKind::MutableTensorRef) {
                    mutable_slices[i] = tpx::ops::select(info.front, 0, b);
                    call_stack.emplace_back(std::ref(mutable_slices[i]));
                } else if (info.kind == FallbackSlotKind::TensorVal) {
                    call_stack.emplace_back(tpx::ops::select(info.front, 0, b));
                } else if (info.kind == FallbackSlotKind::OptTensorVal) {
                    call_stack.emplace_back(
                        std::optional<Tensor>(tpx::ops::select(info.front, 0, b)));
                } else if (info.kind == FallbackSlotKind::VecTensorVal) {
                    std::vector<Tensor> vs;
                    vs.reserve(info.vec_front.size());
                    for (size_t k = 0; k < info.vec_front.size(); ++k) {
                        vs.push_back(info.vec_batched[k]
                            ? tpx::ops::select(info.vec_front[k], 0, b)
                            : info.vec_front[k]);
                    }
                    call_stack.emplace_back(std::move(vs));
                } else if (info.kind == FallbackSlotKind::VecOptTensorVal) {
                    std::vector<std::optional<Tensor>> vos;
                    vos.reserve(info.vec_front.size());
                    for (size_t k = 0; k < info.vec_front.size(); ++k) {
                        if (!info.vec_present[k]) {
                            vos.emplace_back(std::nullopt);
                        } else if (info.vec_batched[k]) {
                            vos.emplace_back(tpx::ops::select(info.vec_front[k], 0, b));
                        } else {
                            vos.emplace_back(info.vec_front[k]);
                        }
                    }
                    call_stack.emplace_back(std::move(vos));
                }
            }

            const DispatchKey call_key =
                next_key(handle, dispatch_key_from_boxed_stack(call_stack, backend_key));
            Dispatcher::singleton().callBoxed(handle, call_key, call_stack);

            if (b == 0) {
                outputs.resize(call_stack.size());
                for (size_t r = 0; r < call_stack.size(); ++r) {
                    auto& out_slot = call_stack[r];
                    if (auto* mref = out_slot.get_if<std::reference_wrapper<Tensor>>()) {
                        bool matched = false;
                        for (size_t i = 0; i < stack.size(); ++i) {
                            if (arg_infos[i].kind == FallbackSlotKind::MutableTensorRef &&
                                std::addressof(mutable_slices[i]) == std::addressof(mref->get())) {
                                outputs[r].kind = OutKind::AliasMutable;
                                outputs[r].alias_input_idx = i;
                                matched = true;
                                break;
                            }
                        }
                        if (!matched) {
                            outputs[r].kind = OutKind::TensorOut;
                            outputs[r].tensor_slices.reserve(static_cast<size_t>(batch_size));
                            outputs[r].tensor_slices.push_back(mref->get());
                        }
                    } else if (auto* t = out_slot.get_if<Tensor>()) {
                        outputs[r].kind = OutKind::TensorOut;
                        outputs[r].tensor_slices.reserve(static_cast<size_t>(batch_size));
                        outputs[r].tensor_slices.push_back(std::move(*t));
                    } else if (auto* vt = out_slot.get_if<std::vector<Tensor>>()) {
                        outputs[r].kind = OutKind::VecTensorOut;
                        outputs[r].vec_slices.resize(vt->size());
                        for (size_t k = 0; k < vt->size(); ++k) {
                            outputs[r].vec_slices[k].reserve(static_cast<size_t>(batch_size));
                            outputs[r].vec_slices[k].push_back(std::move((*vt)[k]));
                        }
                    } else {
                        outputs[r].kind = OutKind::ScalarOther;
                        outputs[r].other_val = std::move(out_slot);
                    }
                }
            } else {
                TP_CHECK(call_stack.size() == outputs.size(),
                         "vmap fallback: inconsistent output arity across batch elements");
                for (size_t r = 0; r < call_stack.size(); ++r) {
                    auto& out_slot = call_stack[r];
                    if (outputs[r].kind == OutKind::TensorOut) {
                        if (auto* t = out_slot.get_if<Tensor>()) {
                            outputs[r].tensor_slices.push_back(std::move(*t));
                        } else if (auto* mref = out_slot.get_if<std::reference_wrapper<Tensor>>()) {
                            outputs[r].tensor_slices.push_back(mref->get());
                        }
                    } else if (outputs[r].kind == OutKind::VecTensorOut) {
                        auto* vt = out_slot.get_if<std::vector<Tensor>>();
                        TP_CHECK(vt != nullptr && vt->size() == outputs[r].vec_slices.size(),
                                 "vmap fallback: inconsistent tensor-list length across batch elements");
                        for (size_t k = 0; k < vt->size(); ++k) {
                            outputs[r].vec_slices[k].push_back(std::move((*vt)[k]));
                        }
                    }
                }
            }
        }

        for (auto& rec : outputs) {
            if (rec.kind == OutKind::TensorOut) {
                rec.stacked_tensor = safe_stack_fallback(rec.tensor_slices);
            } else if (rec.kind == OutKind::VecTensorOut) {
                rec.stacked_vec.reserve(rec.vec_slices.size());
                for (const auto& slices : rec.vec_slices) {
                    rec.stacked_vec.push_back(safe_stack_fallback(slices));
                }
            }
        }
    }

    // 4. Repack outputs onto the boxed stack at `active.level`.
    BoxedStack result_stack;
    result_stack.reserve(outputs.size());
    for (auto& rec : outputs) {
        if (rec.kind == OutKind::AliasMutable) {
            result_stack.emplace_back(std::ref(*arg_infos[rec.alias_input_idx].orig_mutable));
        } else if (rec.kind == OutKind::TensorOut) {
            if (rec.stacked_tensor.defined()) {
                result_stack.emplace_back(make_batched(rec.stacked_tensor, 0, active.level));
            } else {
                result_stack.emplace_back(Tensor());
            }
        } else if (rec.kind == OutKind::VecTensorOut) {
            std::vector<Tensor> batched_vec;
            batched_vec.reserve(rec.stacked_vec.size());
            for (const auto& st : rec.stacked_vec) {
                batched_vec.push_back(
                    st.defined() ? make_batched(st, 0, active.level) : Tensor());
            }
            result_stack.emplace_back(std::move(batched_vec));
        } else {
            result_stack.push_back(std::move(rec.other_val));
        }
    }
    stack = std::move(result_stack);
}

void register_batch_rules(tensorplay::Library& library) {
    register_batch_rule<&batch_neg>(library, "neg");
    register_batch_rule<&batch_negative>(library, "negative");
    register_batch_rule<&batch_abs>(library, "abs");
    register_batch_rule<&batch_exp>(library, "exp");
    register_batch_rule<&batch_log>(library, "log");
    register_batch_rule<&batch_sin>(library, "sin");
    register_batch_rule<&batch_conj>(library, "conj");
    register_batch_rule<&batch_resolve_conj>(library, "resolve_conj");
    register_batch_rule<&batch_conj_physical>(library, "conj_physical");
    register_batch_rule<&batch_conj_view>(library, "_conj");
    register_batch_rule<&batch_sgn>(library, "sgn");
    register_batch_rule<&batch_sign>(library, "sign");
    register_batch_rule<&batch_reciprocal>(library, "reciprocal");
    register_batch_rule<&batch_square>(library, "square");
    register_batch_rule<&batch_real>(library, "real");
    register_batch_rule<&batch_imag>(library, "imag");
    register_batch_rule<&batch_angle>(library, "angle");
    register_batch_rule<&batch_alias>(library, "alias");
    register_batch_rule<&batch_detach>(library, "detach");
    register_batch_rule<&batch_view_as_real>(library, "view_as_real");
    register_batch_rule<&batch_view_as_complex>(library, "view_as_complex");
    register_batch_rule<&batch_acos>(library, "acos");
    register_batch_rule<&batch_acosh>(library, "acosh");
    register_batch_rule<&batch_asin>(library, "asin");
    register_batch_rule<&batch_asinh>(library, "asinh");
    register_batch_rule<&batch_atan>(library, "atan");
    register_batch_rule<&batch_atanh>(library, "atanh");
    register_batch_rule<&batch_tan>(library, "tan");
    register_batch_rule<&batch_deg2rad>(library, "deg2rad");
    register_batch_rule<&batch_rad2deg>(library, "rad2deg");
    register_batch_rule<&batch_digamma>(library, "digamma");
    register_batch_rule<&batch_lgamma>(library, "lgamma");
    register_batch_rule<&batch_erfinv>(library, "erfinv");
    register_batch_rule<&batch_exp2>(library, "exp2");
    register_batch_rule<&batch_log2>(library, "log2");
    register_batch_rule<&batch_log10>(library, "log10");
    register_batch_rule<&batch_frac>(library, "frac");
    register_batch_rule<&batch_sinc>(library, "sinc");
    register_batch_rule<&batch_i0>(library, "i0");
    register_batch_rule<&batch_isinf>(library, "isinf");
    register_batch_rule<&batch_isnan>(library, "isnan");
    register_batch_rule<&batch_isneginf>(library, "isneginf");
    register_batch_rule<&batch_isposinf>(library, "isposinf");
    register_batch_rule<&batch_signbit>(library, "signbit");
    register_batch_rule<&batch_hardsigmoid>(library, "hardsigmoid");
    register_batch_rule<&batch_hardswish>(library, "hardswish");
    register_batch_rule<&batch_mish>(library, "mish");
    register_batch_rule<&batch_silu>(library, "silu");
    register_batch_rule<&batch_special_entr>(library, "special_entr");
    register_batch_rule<&batch_special_erfcx>(library, "special_erfcx");
    register_batch_rule<&batch_special_i0e>(library, "special_i0e");
    register_batch_rule<&batch_special_i1>(library, "special_i1");
    register_batch_rule<&batch_special_i1e>(library, "special_i1e");
    register_batch_rule<&batch_special_ndtri>(library, "special_ndtri");
    register_batch_rule<&batch_celu>(library, "celu");
    register_batch_rule<&batch_elu>(library, "elu");
    register_batch_rule<&batch_gelu>(library, "gelu");
    register_batch_rule<&batch_hardshrink>(library, "hardshrink");
    register_batch_rule<&batch_softshrink>(library, "softshrink");
    register_batch_rule<&batch_hardtanh>(library, "hardtanh");
    register_batch_rule<&batch_leaky_relu>(library, "leaky_relu");
    register_batch_rule<&batch_softplus>(library, "softplus");
    register_batch_rule<&batch_threshold>(library, "threshold");
    register_batch_rule<&batch_logit>(library, "logit");
    register_batch_rule<&batch_mvlgamma>(library, "mvlgamma");
    register_batch_rule<&batch_round_decimals>(library, "round.decimals");
    register_batch_rule<&batch_nan_to_num>(library, "nan_to_num");
    register_batch_rule<&batch_zeros_like>(library, "zeros_like");
    register_batch_rule<&batch_ones_like>(library, "ones_like");
    register_batch_rule<&batch_empty_like>(library, "empty_like");
    register_batch_rule<&batch_cos>(library, "cos");
    register_batch_rule<&batch_sinh>(library, "sinh");
    register_batch_rule<&batch_cosh>(library, "cosh");
    register_batch_rule<&batch_tanh>(library, "tanh");
    register_batch_rule<&batch_sqrt>(library, "sqrt");
    register_batch_rule<&batch_rsqrt>(library, "rsqrt");
    register_batch_rule<&batch_sigmoid>(library, "sigmoid");
    register_batch_rule<&batch_relu>(library, "relu");
    register_batch_rule<&batch_floor>(library, "floor");
    register_batch_rule<&batch_ceil>(library, "ceil");
    register_batch_rule<&batch_round>(library, "round");
    register_batch_rule<&batch_trunc>(library, "trunc");
    register_batch_rule<&batch_erf>(library, "erf");
    register_batch_rule<&batch_erfc>(library, "erfc");
    register_batch_rule<&batch_log1p>(library, "log1p");
    register_batch_rule<&batch_expm1>(library, "expm1");
    register_batch_rule<&batch_mul>(library, "mul.Tensor");
    register_batch_rule<&batch_div>(library, "div.Tensor");
    register_batch_rule<&batch_maximum>(library, "maximum");
    register_batch_rule<&batch_minimum>(library, "minimum");
    register_batch_rule<&batch_logical_and>(library, "logical_and");
    register_batch_rule<&batch_logical_or>(library, "logical_or");
    register_batch_rule<&batch_logical_xor>(library, "logical_xor");
    register_batch_rule<&batch_logical_not>(library, "logical_not");
    register_batch_rule<&batch_bitwise_not>(library, "bitwise_not");
    register_batch_rule<&batch_bitwise_and>(library, "bitwise_and.Tensor");
    register_batch_rule<&batch_bitwise_or>(library, "bitwise_or.Tensor");
    register_batch_rule<&batch_bitwise_xor>(library, "bitwise_xor.Tensor");
    register_batch_rule<&batch_bitwise_lshift>(library, "bitwise_left_shift.Tensor");
    register_batch_rule<&batch_bitwise_rshift>(library, "bitwise_right_shift.Tensor");
    register_batch_rule<&batch_bitwise_and_scalar>(library, "bitwise_and.Scalar");
    register_batch_rule<&batch_bitwise_or_scalar>(library, "bitwise_or.Scalar");
    register_batch_rule<&batch_bitwise_xor_scalar>(library, "bitwise_xor.Scalar");
    register_batch_rule<&batch_bitwise_lshift_scalar>(library, "bitwise_left_shift.Tensor_Scalar");
    register_batch_rule<&batch_bitwise_rshift_scalar>(library, "bitwise_right_shift.Tensor_Scalar");
    register_batch_rule<&batch_bitwise_and_stensor>(library, "bitwise_and.Scalar_Tensor");
    register_batch_rule<&batch_bitwise_or_stensor>(library, "bitwise_or.Scalar_Tensor");
    register_batch_rule<&batch_bitwise_xor_stensor>(library, "bitwise_xor.Scalar_Tensor");
    register_batch_rule<&batch_bitwise_lshift_stensor>(library, "bitwise_left_shift.Scalar_Tensor");
    register_batch_rule<&batch_bitwise_rshift_stensor>(library, "bitwise_right_shift.Scalar_Tensor");
    register_batch_rule<&batch_add_scalar>(library, "add.Scalar");
    register_batch_rule<&batch_sub_scalar>(library, "sub.Scalar");
    register_batch_rule<&batch_mul_scalar>(library, "mul.Scalar");
    register_batch_rule<&batch_div_scalar>(library, "div.Scalar");
    register_batch_rule<&batch_floor_divide_scalar>(library, "floor_divide.Scalar");
    register_batch_rule<&batch_remainder_scalar>(library, "remainder.Scalar");
    register_batch_rule<&batch_add>(library, "add.Tensor");
    register_batch_rule<&batch_sub>(library, "sub.Tensor");
    register_batch_rule<&batch_pow_scalar>(library, "pow.Tensor_Scalar");
    register_batch_rule<&batch_pow_tensor>(library, "pow.Tensor_Tensor");
    register_batch_rule<&batch_sum>(library, "sum");
    register_batch_rule<&batch_sum_dim>(library, "sum.dim_IntList");
    register_batch_rule<&batch_view>(library, "view");
    register_batch_rule<&batch_permute>(library, "permute");
    register_batch_rule<&batch_transpose>(library, "transpose");
    register_batch_rule<&batch_movedim>(library, "movedim");
    register_batch_rule<&batch_movedim_int>(library, "movedim.int");
    register_batch_rule<&batch_movedim_intlist>(library, "movedim.intlist");
    register_batch_rule<&split_sizes>(library, "split.sizes");
    register_batch_rule<&batch_split_int>(library, "split.Tensor");
    register_batch_rule<&batch_unflatten_int>(library, "unflatten.int");
    register_batch_rule<&batch_reshape>(library, "reshape");
    register_batch_rule<&batch_expand>(library, "expand");
    register_batch_rule<&batch_squeeze>(library, "squeeze");
    register_batch_rule<&batch_squeeze_dim>(library, "squeeze.dim");
    register_batch_rule<&batch_squeeze_dims>(library, "squeeze.dims");
    register_batch_rule<&batch_unsqueeze>(library, "unsqueeze");
    register_batch_rule<&batch_contiguous>(library, "contiguous");
    register_batch_rule<&batch_select>(library, "select.int");
    register_batch_rule<&batch_slice>(library, "slice.Tensor");
    register_batch_rule<&batch_narrow>(library, "narrow");
    register_batch_rule<&batch_index_select>(library, "index_select");
    register_batch_rule<&batch_cat>(library, "cat");
    register_batch_rule<&batch_stack>(library, "stack");
    register_batch_rule<&batch_mm>(library, "mm");
    register_batch_rule<&batch_matmul>(library, "matmul");
    register_batch_rule<&batch_bmm>(library, "bmm");
    register_batch_rule<&batch_linear>(library, "linear");
    register_batch_rule<&batch_rand, true>(library, "rand");
    register_batch_rule<&batch_randn, true>(library, "randn");
    register_batch_rule<&batch_randint, true>(library, "randint");
    register_batch_rule<&batch_randperm, true>(library, "randperm");
    register_batch_rule<&batch_rand_like, true>(library, "rand_like");
    register_batch_rule<&batch_randint_like, true>(library, "randint_like");
    register_batch_rule<&batch_randn_like, true>(library, "randn_like");
    register_batch_rule<&batch_eq_tensor>(library, "eq.Tensor");
    register_batch_rule<&batch_ne_tensor>(library, "ne.Tensor");
    register_batch_rule<&batch_lt_tensor>(library, "lt.Tensor");
    register_batch_rule<&batch_le_tensor>(library, "le.Tensor");
    register_batch_rule<&batch_gt_tensor>(library, "gt.Tensor");
    register_batch_rule<&batch_ge_tensor>(library, "ge.Tensor");
    register_batch_rule<&batch_eq_scalar>(library, "eq.Scalar");
    register_batch_rule<&batch_ne_scalar>(library, "ne.Scalar");
    register_batch_rule<&batch_lt_scalar>(library, "lt.Scalar");
    register_batch_rule<&batch_le_scalar>(library, "le.Scalar");
    register_batch_rule<&batch_gt_scalar>(library, "gt.Scalar");
    register_batch_rule<&batch_ge_scalar>(library, "ge.Scalar");
    register_batch_rule<&batch_where_self>(library, "where.self");
    register_batch_rule<&batch_where_scalar_self>(library, "where.ScalarSelf");
    register_batch_rule<&batch_where_scalar_other>(library, "where.ScalarOther");
    register_batch_rule<&batch_where_scalar>(library, "where.Scalar");
    register_batch_rule<&batch_clamp>(library, "clamp");
    register_batch_rule<&batch_cumsum>(library, "cumsum");
    register_batch_rule<&batch_fft_fft>(library, "fft_fft");
    register_batch_rule<&batch_fft_ifft>(library, "fft_ifft");
    register_batch_rule<&batch_fft_rfft>(library, "fft_rfft");
    register_batch_rule<&batch_fft_irfft>(library, "fft_irfft");
    register_batch_rule<&batch_fft_hfft>(library, "fft_hfft");
    register_batch_rule<&batch_fft_ihfft>(library, "fft_ihfft");
    register_batch_rule<&batch_fft_fft2>(library, "fft_fft2");
    register_batch_rule<&batch_fft_ifft2>(library, "fft_ifft2");
    register_batch_rule<&batch_fft_rfft2>(library, "fft_rfft2");
    register_batch_rule<&batch_fft_irfft2>(library, "fft_irfft2");
    register_batch_rule<&batch_fft_hfft2>(library, "fft_hfft2");
    register_batch_rule<&batch_fft_ihfft2>(library, "fft_ihfft2");
    register_batch_rule<&batch_fft_fftn>(library, "fft_fftn");
    register_batch_rule<&batch_fft_ifftn>(library, "fft_ifftn");
    register_batch_rule<&batch_fft_rfftn>(library, "fft_rfftn");
    register_batch_rule<&batch_fft_irfftn>(library, "fft_irfftn");
    register_batch_rule<&batch_fft_hfftn>(library, "fft_hfftn");
    register_batch_rule<&batch_fft_ihfftn>(library, "fft_ihfftn");
    register_batch_rule<&batch__fft_c2c>(library, "_fft_c2c");
    register_batch_rule<&batch__fft_r2c>(library, "_fft_r2c");
    register_batch_rule<&batch__fft_c2r>(library, "_fft_c2r");
    register_batch_rule<&batch_fft_fftshift>(library, "fft_fftshift");
    register_batch_rule<&batch_fft_ifftshift>(library, "fft_ifftshift");
    register_batch_rule<&batch_fft_fft_backward>(library, "fft_fft_backward");
    register_batch_rule<&batch_fft_ifft_backward>(library, "fft_ifft_backward");
    register_batch_rule<&batch_fft_rfft_backward>(library, "fft_rfft_backward");
    register_batch_rule<&batch_fft_irfft_backward>(library, "fft_irfft_backward");
    register_batch_rule<&batch_fft_fft2_backward>(library, "fft_fft2_backward");
    register_batch_rule<&batch_fft_ifft2_backward>(library, "fft_ifft2_backward");
    register_batch_rule<&batch_fft_rfft2_backward>(library, "fft_rfft2_backward");
    register_batch_rule<&batch_fft_irfft2_backward>(library, "fft_irfft2_backward");
    register_batch_rule<&batch_constant_pad_nd>(library, "constant_pad_nd");
    register_batch_rule<&batch_constant_pad_nd_backward>(library, "constant_pad_nd_backward");
    register_batch_rule<&batch_slice_backward>(library, "slice_backward");
    register_batch_rule<&batch_roll>(library, "roll");
    register_batch_rule<&batch_logsumexp>(library, "logsumexp");
    register_batch_rule<&batch_all_dim>(library, "all.dim");
    register_batch_rule<&batch_max_dim>(library, "max.dim");
    register_batch_rule<&batch_argsort>(library, "argsort");
    register_batch_rule<&batch_argsort_stable>(library, "argsort.stable");
    register_batch_rule<&batch_gather>(library, "gather");
    register_batch_rule<&batch_repeat_interleave_self_int>(library, "repeat_interleave.self_int");
    register_batch_rule<&batch_to_dtype>(library, "to.dtype");
    register_batch_rule<&batch_to_device>(library, "to.device");
    register_batch_rule<&batch_to_dtype_layout>(library, "to.dtype_layout");
    register_batch_rule<&batch_to_other>(library, "to.other");
    register_batch_rule<&batch_to_copy>(library, "_to_copy");
    register_batch_rule<&batch_tril>(library, "tril");
    register_batch_rule<&batch_new_zeros>(library, "new_zeros");
    register_batch_rule<&batch_new_ones>(library, "new_ones");
    register_batch_rule<&batch_new_full>(library, "new_full");
    register_batch_rule<&batch_new_empty>(library, "new_empty");
    register_batch_rule<&batch_new_empty_strided>(library, "new_empty_strided");
    register_batch_rule<&batch_copy_>(library, "copy_");
    register_batch_rule<&batch_index>(library, "index.Tensor");
    register_batch_rule<&batch_index_put_>(library, "index_put_");
    register_batch_rule<&batch_make_dual>(library, "_make_dual");
    register_batch_rule<&batch_fw_primal>(library, "_fw_primal");
    register_batch_rule<&batch_unpack_dual>(library, "_unpack_dual");
    register_batch_rule<&batch_convolution>(library, "convolution");
    register_batch_rule<&batch_conv1d>(library, "conv1d");
    register_batch_rule<&batch_conv2d>(library, "conv2d");
    register_batch_rule<&batch_conv3d>(library, "conv3d");
    register_batch_rule<&batch_conv_transpose1d>(library, "conv_transpose1d");
    register_batch_rule<&batch_conv_transpose2d>(library, "conv_transpose2d");
    register_batch_rule<&batch_conv_transpose3d>(library, "conv_transpose3d");
    register_batch_rule<&batch_scaled_dot_product_attention, true>(library, "scaled_dot_product_attention");
    register_batch_rule<&batch_layer_norm>(library, "layer_norm");
    register_batch_rule<&batch_native_layer_norm>(library, "native_layer_norm");
    register_batch_rule<&batch_rms_norm>(library, "rms_norm");
    register_batch_rule<&batch_group_norm>(library, "group_norm");
    register_batch_rule<&batch_batch_norm>(library, "batch_norm");
    register_batch_rule<&batch_max_pool1d>(library, "max_pool1d");
    register_batch_rule<&batch_max_pool2d>(library, "max_pool2d");
    register_batch_rule<&batch_max_pool3d>(library, "max_pool3d");
    register_batch_rule<&batch_max_pool2d_with_indices>(library, "max_pool2d_with_indices");
    register_batch_rule<&batch_avg_pool1d>(library, "avg_pool1d");
    register_batch_rule<&batch_avg_pool2d>(library, "avg_pool2d");
    register_batch_rule<&batch_avg_pool3d>(library, "avg_pool3d");
    register_batch_rule<&batch_adaptive_avg_pool1d>(library, "adaptive_avg_pool1d");
    register_batch_rule<&batch_adaptive_avg_pool2d>(library, "adaptive_avg_pool2d");
    register_batch_rule<&batch_adaptive_avg_pool3d>(library, "adaptive_avg_pool3d");
    register_batch_rule<&batch_embedding>(library, "embedding");
    register_batch_rule<&batch_softmax>(library, "softmax");
    register_batch_rule<&batch_log_softmax>(library, "log_softmax");
    register_batch_rule<&batch__softmax>(library, "_softmax");
    register_batch_rule<&batch__log_softmax>(library, "_log_softmax");
    register_batch_rule<&batch_mean>(library, "mean");
    register_batch_rule<&batch_mean_dim>(library, "mean.dim");
    register_batch_rule<&batch_prod>(library, "prod");
    register_batch_rule<&batch_prod_dim>(library, "prod.dim_IntList");
    register_batch_rule<&batch_var>(library, "var");
    register_batch_rule<&batch_var_dim>(library, "var.dim");
    register_batch_rule<&batch_std>(library, "std");
    register_batch_rule<&batch_std_dim>(library, "std.dim");
    register_batch_rule<&batch_amax>(library, "amax");
    register_batch_rule<&batch_amin>(library, "amin");
    register_batch_rule<&batch_argmax>(library, "argmax");
    register_batch_rule<&batch_argmin>(library, "argmin");
    register_batch_rule<&batch_mse_loss>(library, "mse_loss");
    register_batch_rule<&batch_l1_loss>(library, "l1_loss");
    register_batch_rule<&batch_smooth_l1_loss>(library, "smooth_l1_loss");
    register_batch_rule<&batch_huber_loss>(library, "huber_loss");
    register_batch_rule<&batch_binary_cross_entropy>(library, "binary_cross_entropy");
    register_batch_rule<&batch_binary_cross_entropy_with_logits>(library, "binary_cross_entropy_with_logits");
    register_batch_rule<&batch_nll_loss>(library, "nll_loss");
    register_batch_rule<&batch_cross_entropy_loss>(library, "cross_entropy_loss");
    register_batch_rule<&batch_linalg_cholesky>(library, "linalg_cholesky");
    register_batch_rule<&batch_linalg_inv>(library, "linalg_inv");
    register_batch_rule<&batch_linalg_det>(library, "linalg_det");
    register_batch_rule<&batch_linalg_slogdet>(library, "linalg_slogdet");
    register_batch_rule<&batch_linalg_solve>(library, "linalg_solve");
    register_batch_rule<&batch_linalg_qr>(library, "linalg_qr");
    register_batch_rule<&batch_linalg_svd>(library, "linalg_svd");
    register_batch_rule<&batch_linalg_eigh>(library, "linalg_eigh");
    register_batch_rule<&batch_linalg_eigvalsh>(library, "linalg_eigvalsh");
    register_batch_rule<&batch_linalg_vector_norm>(library, "linalg_vector_norm");
    register_batch_rule<&batch_linalg_matrix_norm>(library, "linalg_matrix_norm");
    register_batch_rule<&batch_linalg_norm>(library, "linalg_norm");
    // VmapMode randomness rules
    register_batch_rule<&batch_dropout, true>(library, "dropout");
    register_batch_rule<&batch_native_dropout, true>(library, "native_dropout");
    register_batch_rule<&batch_bernoulli, true>(library, "bernoulli");
    register_batch_rule<&batch_bernoulli_p, true>(library, "bernoulli.p");
    register_batch_rule<&batch_poisson, true>(library, "poisson");
    register_batch_rule<&batch_normal_tensor_float, true>(library, "normal.Tensor_float");
    register_batch_rule<&batch_normal_float_tensor, true>(library, "normal.float_Tensor");
    register_batch_rule<&batch_normal_tensor_tensor, true>(library, "normal.Tensor_Tensor");
    register_batch_rule<&batch_normal_float_float, true>(library, "normal.float_float");
    register_batch_rule<&batch_uniform_, true>(library, "uniform_");
    register_batch_rule<&batch_normal_, true>(library, "normal_");
    register_batch_rule<&batch_multinomial, true>(library, "multinomial");
    // Native batch rules
    register_batch_rule<&batch_addmm>(library, "addmm");
    register_batch_rule<&batch_baddbmm>(library, "baddbmm");
    register_batch_rule<&batch_masked_fill>(library, "masked_fill");
    register_batch_rule<&batch_masked_fill_scalar>(library, "masked_fill.Scalar");
    register_batch_rule<&batch_masked_fill_tensor>(library, "masked_fill.Tensor");
    register_batch_rule<&batch_topk>(library, "topk");
    register_batch_rule<&batch_sort>(library, "sort");
    register_batch_rule<&batch_sort_stable>(library, "sort.stable");
    register_batch_rule<&batch_diagonal>(library, "diagonal");
    register_batch_rule<&batch_triu>(library, "triu");
    register_batch_rule<&batch_einsum>(library, "einsum");
    register_batch_rule<&batch_add__tensor>(library, "add_.Tensor");
    register_batch_rule<&batch_add__scalar>(library, "add_.Scalar");
    register_batch_rule<&batch_mul__tensor>(library, "mul_.Tensor");
    register_batch_rule<&batch_mul__scalar>(library, "mul_.Scalar");
    register_batch_rule<&batch_fill__scalar>(library, "fill_.Scalar");
    register_batch_rule<&batch_fill__tensor>(library, "fill_.Tensor");
    register_batch_rule<&batch_zero_>(library, "zero_");
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(VmapCPU, NativeBatchRulesCPU) {
    register_batch_rules(m);
    Dispatcher::singleton().setBoxedFallback(DispatchKey::VmapCPU, &vmap_boxed_fallback);
}

TENSORPLAY_LIBRARY_IMPL(VmapCUDA, NativeBatchRulesCUDA) {
    register_batch_rules(m);
    Dispatcher::singleton().setBoxedFallback(DispatchKey::VmapCUDA, &vmap_boxed_fallback);
}

// The rules only rearrange batch dimensions and call operators on the
// unwrapped tensors, so they serve the out-of-tree device unchanged.
TENSORPLAY_LIBRARY_IMPL(VmapPrivateUse1, NativeBatchRulesPrivateUse1) {
    register_batch_rules(m);
    Dispatcher::singleton().setBoxedFallback(DispatchKey::VmapPrivateUse1, &vmap_boxed_fallback);
}

TENSORPLAY_LIBRARY_IMPL(VmapMeta, NativeBatchRulesMeta) {
    register_batch_rules(m);
    Dispatcher::singleton().setBoxedFallback(DispatchKey::VmapMeta, &vmap_boxed_fallback);
}

TENSORPLAY_LIBRARY_IMPL(VmapMPS, NativeBatchRulesMPS) {
    register_batch_rules(m);
    Dispatcher::singleton().setBoxedFallback(DispatchKey::VmapMPS, &vmap_boxed_fallback);
}

TENSORPLAY_LIBRARY_IMPL(VmapVulkan, NativeBatchRulesVulkan) {
    register_batch_rules(m);
    Dispatcher::singleton().setBoxedFallback(DispatchKey::VmapVulkan, &vmap_boxed_fallback);
}
