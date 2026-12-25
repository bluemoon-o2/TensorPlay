#include "python_bindings.h"
#include "PythonRuntime.h"
#include "CPythonBridge.h"
#include "Node.h"
#include "AccumulateGrad.h"
#include "Autograd.h"
#include "Engine.h"
#include "AnomalyMode.h"
#include "SavedVariable.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#ifdef USE_CUDA
#include "CUDAGenerator.h"
#include "CUDARuntime.h"
#endif
#include "NodeWrapperCache.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <set>
#include <unordered_map>
#include <sstream>
#include <stdexcept>
#include <typeinfo>
#include <string>
#include <pybind11/functional.h>

namespace {
// Cached tensor PyTypeObject for ns-scale type checks on the custom-function
// hot path (using a cached CPython tensor type).
inline bool fast_is_tensor(PyObject* obj) {
    return tensorplay::python_c::tpx_py_is_tensor(obj);
}

// Extract a Python sequence of Tensor-or-None elements directly via
// CPythonBridge (zero-overhead type check, handles Tensor subclasses and None).
inline tensorplay::tpx::variable_list extract_optional_tensor_sequence(
    py::handle obj, const char* context_msg) {
    py::object sequence = py::reinterpret_steal<py::object>(
        PySequence_Fast(obj.ptr(), context_msg));
    if (!sequence) throw py::error_already_set();
    const Py_ssize_t size = PySequence_Fast_GET_SIZE(sequence.ptr());
    tensorplay::tpx::variable_list out;
    out.reserve(static_cast<size_t>(size));
    for (Py_ssize_t i = 0; i < size; ++i) {
        PyObject* item = PySequence_Fast_GET_ITEM(sequence.ptr(), i);
        if (item == Py_None) {
            out.emplace_back();
        } else {
            out.push_back(tensorplay::python_c::tpx_py_tensor(item));
        }
    }
    return out;
}

// Requires-grad scan over one Python argument.  A direct tensor is
// inspected; a list is descended only when every element is a tensor; any
// other object (tuple, dict, mixed list) contributes nothing.  Stops at the
// first tensor whose requires_grad bit is set.
bool visit_requires_grad(PyObject* object) {
    if (fast_is_tensor(object)) {
        return tensorplay::python_c::tpx_py_tensor_cref(object).requires_grad();
    }
    if (PyList_Check(object)) {
        const Py_ssize_t size = PyList_GET_SIZE(object);
        for (Py_ssize_t i = 0; i < size; ++i) {
            if (!fast_is_tensor(PyList_GET_ITEM(object, i))) {
                return false;
            }
        }
        for (Py_ssize_t i = 0; i < size; ++i) {
            if (visit_requires_grad(PyList_GET_ITEM(object, i))) {
                return true;
            }
        }
    }
    return false;
}

using PyObjectRef = std::shared_ptr<PyObject>;

PyObjectRef retain_pyobject(py::handle object) {
    PyObject* ptr = object.ptr();
    Py_XINCREF(ptr);
    return PyObjectRef(ptr, [](PyObject* value) noexcept {
        if (!value || !tensorplay::python_c::interpreter_active()) return;
        if (PyGILState_Check()) {
            Py_DECREF(value);
            return;
        }
        try {
            py::gil_scoped_acquire gil;
            Py_DECREF(value);
        } catch (...) {
        }
    });
}

py::object borrow_pyobject(const PyObjectRef& object) {
    if (!object) return py::none();
    return py::reinterpret_borrow<py::object>(object.get());
}

inline bool checkpoint_differentiable(const Tensor& tensor) {
    return tensor.defined() &&
           tensorplay::isFloatingOrComplexType(tensor.dtype());
}

void collect_checkpoint_inputs(
    py::handle object,
    std::vector<Tensor>& saved,
    std::vector<Tensor>& original_inputs,
    std::vector<tensorplay::tpx::Edge>& edges,
    bool& any_requires_grad) {
    if (fast_is_tensor(object.ptr())) {
        const Tensor& input = tensorplay::python_c::tpx_py_tensor_cref(object.ptr());
        Tensor detached = input.detach();
        if (input.requires_grad()) {
            any_requires_grad = true;
            tensorplay::tpx::impl::set_requires_grad(detached, true);
            auto input_edges = tensorplay::tpx::collect_next_edges(input);
            edges.insert(edges.end(),
                         std::make_move_iterator(input_edges.begin()),
                         std::make_move_iterator(input_edges.end()));
        } else {
            edges.emplace_back();
        }
        saved.push_back(std::move(detached));
        original_inputs.push_back(input);
        return;
    }

    if (PyTuple_Check(object.ptr())) {
        const Py_ssize_t size = PyTuple_GET_SIZE(object.ptr());
        for (Py_ssize_t i = 0; i < size; ++i) {
            collect_checkpoint_inputs(
                py::handle(PyTuple_GET_ITEM(object.ptr(), i)),
                saved, original_inputs, edges, any_requires_grad);
        }
        return;
    }

    if (PyList_Check(object.ptr())) {
        const Py_ssize_t size = PyList_GET_SIZE(object.ptr());
        for (Py_ssize_t i = 0; i < size; ++i) {
            collect_checkpoint_inputs(
                py::handle(PyList_GET_ITEM(object.ptr(), i)),
                saved, original_inputs, edges, any_requires_grad);
        }
        return;
    }

    if (PyDict_Check(object.ptr())) {
        PyObject* key = nullptr;
        PyObject* value = nullptr;
        Py_ssize_t position = 0;
        while (PyDict_Next(object.ptr(), &position, &key, &value)) {
            collect_checkpoint_inputs(
                py::handle(value), saved, original_inputs, edges,
                any_requires_grad);
        }
    }
}

py::object rebuild_checkpoint_tree(
    py::handle object,
    const std::vector<Tensor>& saved,
    size_t& position) {
    if (fast_is_tensor(object.ptr())) {
        if (position >= saved.size()) {
            throw std::runtime_error("checkpoint input tree changed during replay");
        }
        return py::cast(saved[position++]);
    }

    if (PyTuple_Check(object.ptr())) {
        const Py_ssize_t size = PyTuple_GET_SIZE(object.ptr());
        py::tuple result(size);
        for (Py_ssize_t i = 0; i < size; ++i) {
            result[i] = rebuild_checkpoint_tree(
                py::handle(PyTuple_GET_ITEM(object.ptr(), i)), saved, position);
        }
        return result;
    }

    if (PyList_Check(object.ptr())) {
        const Py_ssize_t size = PyList_GET_SIZE(object.ptr());
        py::list result(size);
        for (Py_ssize_t i = 0; i < size; ++i) {
            result[i] = rebuild_checkpoint_tree(
                py::handle(PyList_GET_ITEM(object.ptr(), i)), saved, position);
        }
        return result;
    }

    if (PyDict_Check(object.ptr())) {
        py::dict result;
        PyObject* key = nullptr;
        PyObject* value = nullptr;
        Py_ssize_t dict_position = 0;
        while (PyDict_Next(object.ptr(), &dict_position, &key, &value)) {
            result[py::handle(key)] = rebuild_checkpoint_tree(
                py::handle(value), saved, position);
        }
        return result;
    }

    return py::reinterpret_borrow<py::object>(object);
}

void collect_checkpoint_outputs(
    py::handle object,
    std::vector<Tensor>& outputs,
    bool include_non_differentiable) {
    if (fast_is_tensor(object.ptr())) {
        const Tensor& output = tensorplay::python_c::tpx_py_tensor_cref(object.ptr());
        if (checkpoint_differentiable(output) &&
            (include_non_differentiable || output.requires_grad())) {
            outputs.push_back(output);
        }
        return;
    }

    if (PyTuple_Check(object.ptr())) {
        const Py_ssize_t size = PyTuple_GET_SIZE(object.ptr());
        for (Py_ssize_t i = 0; i < size; ++i) {
            collect_checkpoint_outputs(
                py::handle(PyTuple_GET_ITEM(object.ptr(), i)), outputs,
                include_non_differentiable);
        }
        return;
    }

    if (PyList_Check(object.ptr())) {
        const Py_ssize_t size = PyList_GET_SIZE(object.ptr());
        for (Py_ssize_t i = 0; i < size; ++i) {
            collect_checkpoint_outputs(
                py::handle(PyList_GET_ITEM(object.ptr(), i)), outputs,
                include_non_differentiable);
        }
        return;
    }

    if (PyDict_Check(object.ptr())) {
        PyObject* key = nullptr;
        PyObject* value = nullptr;
        Py_ssize_t position = 0;
        while (PyDict_Next(object.ptr(), &position, &key, &value)) {
            collect_checkpoint_outputs(
                py::handle(value), outputs, include_non_differentiable);
        }
    }
}

py::object attach_checkpoint_outputs(
    py::handle object,
    const std::shared_ptr<tensorplay::tpx::Node>& node,
    std::vector<tensorplay::tpx::OutputSlotMeta>& metas,
    size_t& output_index,
    bool force_requires_grad) {
    if (fast_is_tensor(object.ptr())) {
        const Tensor& output = tensorplay::python_c::tpx_py_tensor_cref(object.ptr());
        if (!checkpoint_differentiable(output) ||
            (!force_requires_grad && !output.requires_grad())) {
            return py::reinterpret_borrow<py::object>(object);
        }

        tensorplay::tpx::OutputSlotMeta meta;
        meta.shape = static_cast<std::vector<int64_t>>(output.shape());
        meta.dtype = output.dtype();
        meta.device_type = output.device().type();
        meta.device_index = output.device().index();
        meta.valid = true;
        metas.push_back(std::move(meta));
        Tensor wrapped = output.detach();
        tensorplay::tpx::impl::set_requires_grad(wrapped, true);
        tensorplay::tpx::impl::set_grad_fn(
            wrapped, node, static_cast<uint32_t>(output_index));
        ++output_index;
        return py::cast(std::move(wrapped));
    }

    if (PyTuple_Check(object.ptr())) {
        const Py_ssize_t size = PyTuple_GET_SIZE(object.ptr());
        py::tuple result(size);
        for (Py_ssize_t i = 0; i < size; ++i) {
            result[i] = attach_checkpoint_outputs(
                py::handle(PyTuple_GET_ITEM(object.ptr(), i)),
                node, metas, output_index, force_requires_grad);
        }
        return result;
    }

    if (PyList_Check(object.ptr())) {
        const Py_ssize_t size = PyList_GET_SIZE(object.ptr());
        py::list result(size);
        for (Py_ssize_t i = 0; i < size; ++i) {
            result[i] = attach_checkpoint_outputs(
                py::handle(PyList_GET_ITEM(object.ptr(), i)),
                node, metas, output_index, force_requires_grad);
        }
        return result;
    }

    if (PyDict_Check(object.ptr())) {
        py::dict result;
        PyObject* key = nullptr;
        PyObject* value = nullptr;
        Py_ssize_t position = 0;
        while (PyDict_Next(object.ptr(), &position, &key, &value)) {
            result[py::handle(key)] = attach_checkpoint_outputs(
                py::handle(value), node, metas, output_index,
                force_requires_grad);
        }
        return result;
    }

    return py::reinterpret_borrow<py::object>(object);
}

void collect_grad_parameters(
    const py::object& function,
    std::vector<Tensor>& grad_parameters) {
    if (!py::hasattr(function, "parameters")) return;
    py::object parameter_iterable = function.attr("parameters")();
    for (py::handle item :
         py::reinterpret_borrow<py::iterable>(parameter_iterable)) {
        if (fast_is_tensor(item.ptr()) &&
            tensorplay::python_c::tpx_py_tensor_cref(item.ptr()).requires_grad()) {
            grad_parameters.push_back(
                tensorplay::python_c::tpx_py_tensor_cref(item.ptr()));
        }
    }
}

std::pair<py::object, py::object> make_checkpoint_contexts(
    const py::object& context_fn) {
    if (context_fn.is_none()) return {py::none(), py::none()};

    py::object result = context_fn();
    if (!PyTuple_Check(result.ptr()) && !PyList_Check(result.ptr())) {
        throw std::invalid_argument(
            "context_fn must return a pair of context managers");
    }
    if (PySequence_Size(result.ptr()) != 2) {
        throw std::invalid_argument(
            "context_fn must return exactly two context managers");
    }
    py::object forward_context = py::reinterpret_steal<py::object>(
        PySequence_GetItem(result.ptr(), 0));
    py::object replay_context = py::reinterpret_steal<py::object>(
        PySequence_GetItem(result.ptr(), 1));
    return {std::move(forward_context), std::move(replay_context)};
}

class PyContextScope {
public:
    explicit PyContextScope(py::object context)
        : context_(std::move(context)) {
        if (!context_.is_none()) {
            context_.attr("__enter__")();
            active_ = true;
        }
    }

    void close() {
        if (!active_) return;
        active_ = false;
        context_.attr("__exit__")(py::none(), py::none(), py::none());
    }

    ~PyContextScope() {
        if (!tensorplay::python_c::interpreter_active()) {
            context_.release();
            return;
        }
        if (!active_) return;
        try {
            close();
        } catch (...) {
            PyErr_WriteUnraisable(context_.ptr());
        }
    }

private:
    py::object context_;
    bool active_ = false;
};

class CpuRngScope {
public:
    CpuRngScope(const Tensor& target, bool enabled) : active_(enabled) {
        if (!active_) return;
        previous_ = default_generator().get_state();
        default_generator().set_state(target);
    }

    void restore() {
        if (!active_) return;
        default_generator().set_state(previous_);
        active_ = false;
    }

    ~CpuRngScope() {
        if (!active_) return;
        try {
            default_generator().set_state(previous_);
        } catch (...) {
        }
    }

private:
    Tensor previous_;
    bool active_ = false;
};

struct CheckpointCudaRngState {
    int device = -1;
    Tensor state;
};

std::vector<CheckpointCudaRngState> capture_checkpoint_cuda_rng_states(
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& parameters,
    bool enabled) {
    std::vector<CheckpointCudaRngState> states;
#ifdef USE_CUDA
    if (!enabled) return states;
    if (tensorplay::cuda::deviceCount() == 0) return states;
    std::set<int> devices;
    devices.insert(tensorplay::cuda::currentDevice());
    auto collect = [&devices](const Tensor& tensor) {
        if (tensor.defined() && tensor.device().is_cuda() &&
            tensor.device().index() >= 0) {
            devices.insert(static_cast<int>(tensor.device().index()));
        }
    };
    for (const Tensor& tensor : inputs) collect(tensor);
    for (const Tensor& tensor : parameters) collect(tensor);
    states.reserve(devices.size());
    for (int device : devices) {
        tensorplay::cuda::CUDAGuard guard(device);
        states.push_back({device, tensorplay::cuda::get_rng_state()});
    }
#else
    (void)inputs;
    (void)parameters;
    (void)enabled;
#endif
    return states;
}

class CheckpointCudaRngScope {
public:
    CheckpointCudaRngScope(
        const std::vector<CheckpointCudaRngState>& target,
        bool enabled)
        : active_(enabled && !target.empty()), target_(target) {
#ifdef USE_CUDA
        if (!active_) return;
        previous_.reserve(target_.size());
        for (const auto& state : target_) {
            tensorplay::cuda::CUDAGuard guard(state.device);
            previous_.push_back({state.device,
                                 tensorplay::cuda::get_rng_state()});
            tensorplay::cuda::set_rng_state(state.state);
        }
#else
        (void)target;
#endif
    }

    CheckpointCudaRngScope(const CheckpointCudaRngScope&) = delete;
    CheckpointCudaRngScope& operator=(const CheckpointCudaRngScope&) = delete;

    void restore() {
        if (!active_) return;
#ifdef USE_CUDA
        for (const auto& state : previous_) {
            tensorplay::cuda::CUDAGuard guard(state.device);
            tensorplay::cuda::set_rng_state(state.state);
        }
#endif
        active_ = false;
    }

    ~CheckpointCudaRngScope() {
        if (!active_) return;
        try {
            restore();
        } catch (...) {
        }
    }

private:
    bool active_ = false;
    const std::vector<CheckpointCudaRngState>& target_;
    std::vector<CheckpointCudaRngState> previous_;
};

class CheckpointReplayStop final : public std::exception {
public:
    const char* what() const noexcept override {
        return "checkpoint replay reached its required saved values";
    }
};

struct CheckpointSavedToken {
    size_t index = 0;
};

class SavedVariableHooksScope {
public:
    explicit SavedVariableHooksScope(
        std::shared_ptr<tensorplay::tpx::SavedVariableHooks> hooks)
        : active_(true) {
        tensorplay::tpx::push_saved_variable_hooks(std::move(hooks));
    }

    SavedVariableHooksScope(const SavedVariableHooksScope&) = delete;
    SavedVariableHooksScope& operator=(const SavedVariableHooksScope&) = delete;

    ~SavedVariableHooksScope() {
        if (!active_) return;
        try {
            tensorplay::tpx::pop_saved_variable_hooks();
        } catch (...) {
        }
    }

    void close() {
        if (!active_) return;
        tensorplay::tpx::pop_saved_variable_hooks();
        active_ = false;
    }

private:
    bool active_ = false;
};

class PythonSavedVariableHooks final
    : public tensorplay::tpx::SavedVariableHooks {
public:
    PythonSavedVariableHooks(py::object pack, py::object unpack)
        : pack_(retain_pyobject(pack)), unpack_(retain_pyobject(unpack)) {}

    std::shared_ptr<void> pack(const Tensor& tensor) override {
        py::gil_scoped_acquire gil;
        py::object result = borrow_pyobject(pack_)(py::cast(tensor));
        return std::static_pointer_cast<void>(retain_pyobject(result));
    }

    Tensor unpack(const std::shared_ptr<void>& packed) override {
        py::gil_scoped_acquire gil;
        auto object = std::static_pointer_cast<PyObject>(packed);
        py::object result = borrow_pyobject(unpack_)(
            py::reinterpret_borrow<py::object>(object.get()));
        if (!fast_is_tensor(result.ptr())) {
            throw py::type_error("saved tensor unpack hook must return a Tensor");
        }
        return tensorplay::python_c::tpx_py_tensor(result.ptr());
    }

private:
    PyObjectRef pack_;
    PyObjectRef unpack_;
};

class NativeCheckpointFrame final
    : public tensorplay::tpx::SavedVariableHooks,
      public std::enable_shared_from_this<NativeCheckpointFrame> {
private:
    enum class Phase { Forward, Idle, Replay };

    struct Slot {
        std::vector<int64_t> shape;
        DType dtype{DType::Undefined};
        DeviceType device_type{DeviceType::CPU};
        int64_t device_index = -1;
        uint32_t version = 0;
        Tensor forward_value;
        std::shared_ptr<void> outer_packed;
        Tensor value;
        bool recomputed = false;
    };

    struct Operation {
        size_t slot_start = 0;
        size_t slot_end = 0;
        bool cache_forward_values = false;
    };

public:
    NativeCheckpointFrame(
        py::object function,
        py::tuple args,
        py::dict kwargs,
        std::vector<Tensor> saved_inputs,
        std::vector<Tensor> original_inputs,
        Tensor cpu_rng_state,
        std::vector<CheckpointCudaRngState> cuda_rng_states,
        bool preserve_rng_state,
        py::object replay_context,
        std::string determinism_check,
        bool debug,
        bool early_stop,
        std::shared_ptr<tensorplay::tpx::SavedVariableHooks> outer_hooks = nullptr)
        : function_(retain_pyobject(function)),
          args_(retain_pyobject(args)),
          kwargs_(retain_pyobject(kwargs)),
          saved_inputs_(std::move(saved_inputs)),
          original_inputs_(std::move(original_inputs)),
          cpu_rng_state_(std::move(cpu_rng_state)),
          cuda_rng_states_(std::move(cuda_rng_states)),
          replay_context_(retain_pyobject(replay_context)),
          determinism_check_(std::move(determinism_check)),
          debug_(debug),
          early_stop_(early_stop),
          preserve_rng_state_(preserve_rng_state),
          outer_hooks_(std::move(outer_hooks)) {
        saved_input_versions_.reserve(saved_inputs_.size());
        for (const auto& t : saved_inputs_) {
            if (t.defined() && !t.unsafeGetTensorImpl()->is_inference()) {
                saved_input_versions_.push_back(t.unsafeGetTensorImpl()->version());
            } else {
                saved_input_versions_.push_back(0);
            }
        }
    }

    std::shared_ptr<void> pack(const Tensor& tensor) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (phase_ == Phase::Forward) {
            Slot slot;
            slot.shape = static_cast<std::vector<int64_t>>(tensor.shape());
            slot.dtype = tensor.dtype();
            slot.device_type = tensor.device().type();
            slot.device_index = tensor.device().index();
            slot.version = tensor.unsafeGetTensorImpl()->version();
            if (!forward_operation_stack_.empty()) {
                slot.forward_value = tensor;
            }
            slots_.push_back(std::move(slot));
            return make_token(slots_.size() - 1);
        }

        if (phase_ != Phase::Replay) {
            throw std::runtime_error(
                "checkpoint saved-value hook used outside an active replay");
        }

        const size_t index = replay_count_++;
        if (index >= slots_.size()) {
            slots_.resize(index + 1);
            replay_extra_ = true;
        }
        Slot& slot = slots_[index];
        slot.value = replay_create_graph_ ? tensor : tensor.detach();
        slot.recomputed = true;
        if (early_stop_ && replay_count_ == forward_slot_count_) {
            stop_requested_ = true;
            throw CheckpointReplayStop();
        }
        return make_token(index);
    }

    Tensor unpack(const std::shared_ptr<void>& packed) override {
        if (!packed) {
            throw std::runtime_error("checkpoint saved-value token is empty");
        }
        const auto token = std::static_pointer_cast<CheckpointSavedToken>(packed);
        const size_t index = token->index;

        bool owner = false;
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            if (index >= slots_.size()) {
                throw std::runtime_error("checkpoint saved-value index is invalid");
            }
            if (slots_[index].recomputed && slots_[index].value.defined()) {
                return slots_[index].value;
            }
            if (replay_error_) {
                auto error = replay_error_;
                lock.unlock();
                std::rethrow_exception(error);
            }
            if (replaying_) {
                if (active_replay_frame_ == this) {
                    throw std::runtime_error(
                        "checkpoint replay requested a value before it was recomputed");
                }
                replay_cv_.wait(lock, [this] { return !replaying_; });
                continue;
            }
            if (replay_started_) {
                replay_cv_.wait(lock, [this] { return !replaying_; });
                continue;
            }
            replay_started_ = true;
            replaying_ = true;
            phase_ = Phase::Replay;
            replay_operation_count_ = 0;
            owner = true;
            break;
        }

        if (owner) {
            std::exception_ptr error;
            try {
                recompute();
            } catch (...) {
                error = std::current_exception();
            }

            {
                std::lock_guard<std::mutex> lock(mutex_);
                replay_error_ = error;
                replaying_ = false;
                phase_ = Phase::Idle;
                replay_cv_.notify_all();
            }
            if (error) std::rethrow_exception(error);
        }

        std::lock_guard<std::mutex> lock(mutex_);
        if (index >= slots_.size() || !slots_[index].recomputed ||
            !slots_[index].value.defined()) {
            throw std::runtime_error(
                "checkpoint replay did not produce the requested saved value");
        }
        return slots_[index].value;
    }

    void finish_forward() {
        std::vector<std::pair<size_t, Tensor>> to_outer_pack;
        std::shared_ptr<tensorplay::tpx::SavedVariableHooks> outer_hooks;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (phase_ != Phase::Forward) {
                throw std::runtime_error("checkpoint forward phase is not active");
            }
            if (!forward_operation_stack_.empty()) {
                throw std::runtime_error(
                    "checkpoint operation scope was not closed before forward completion");
            }
            outer_hooks = outer_hooks_;
            for (const auto& operation : operations_) {
                if (!operation.cache_forward_values) {
                    for (size_t i = operation.slot_start;
                         i < operation.slot_end && i < slots_.size(); ++i) {
                        slots_[i].forward_value = Tensor();
                    }
                } else if (outer_hooks) {
                    for (size_t i = operation.slot_start;
                         i < operation.slot_end && i < slots_.size(); ++i) {
                        if (slots_[i].forward_value.defined()) {
                            to_outer_pack.emplace_back(
                                i, slots_[i].forward_value.detach());
                            slots_[i].forward_value = Tensor();
                        }
                    }
                }
            }
            forward_slot_count_ = slots_.size();
            phase_ = Phase::Idle;
        }
        if (outer_hooks && !to_outer_pack.empty()) {
            const bool prev_grad = tensorplay::tpx::GradMode::is_enabled();
            if (prev_grad) tensorplay::tpx::GradMode::set_enabled(false);
            std::vector<std::pair<size_t, std::shared_ptr<void>>> packed_items;
            packed_items.reserve(to_outer_pack.size());
            try {
                for (auto& item : to_outer_pack) {
                    packed_items.emplace_back(
                        item.first, outer_hooks->pack(item.second));
                }
            } catch (...) {
                if (prev_grad) tensorplay::tpx::GradMode::set_enabled(true);
                throw;
            }
            if (prev_grad) tensorplay::tpx::GradMode::set_enabled(true);
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto& item : packed_items) {
                if (item.first < slots_.size()) {
                    slots_[item.first].outer_packed = std::move(item.second);
                }
            }
        }
    }

    int64_t begin_operation() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (phase_ == Phase::Forward) {
            const size_t index = operations_.size();
            operations_.push_back(Operation{slots_.size(), slots_.size(), false});
            forward_operation_stack_.push_back(index);
            return static_cast<int64_t>(index);
        }
        if (phase_ != Phase::Replay) {
            return -1;
        }
        return static_cast<int64_t>(replay_operation_count_++);
    }

    void end_operation(int64_t operation_index) {
        if (operation_index < 0) return;
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t index = static_cast<size_t>(operation_index);
        if (phase_ == Phase::Forward) {
            if (forward_operation_stack_.empty() ||
                forward_operation_stack_.back() != index ||
                index >= operations_.size()) {
                throw std::runtime_error(
                    "checkpoint operation scope is not properly nested");
            }
            operations_[index].slot_end = slots_.size();
            forward_operation_stack_.pop_back();
        }
    }

    void cache_operation(int64_t operation_index, bool cache) {
        if (operation_index < 0) return;
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t index = static_cast<size_t>(operation_index);
        if (phase_ != Phase::Forward || index >= operations_.size()) {
            throw std::runtime_error(
                "checkpoint operation index is invalid");
        }
        auto& operation = operations_[index];
        operation.cache_forward_values = cache;
        if (!cache) {
            for (size_t i = operation.slot_start;
                 i < operation.slot_end && i < slots_.size(); ++i) {
                slots_[i].forward_value = Tensor();
            }
        }
    }

    void reuse_operation(int64_t operation_index) {
        if (operation_index < 0) return;
        std::vector<std::pair<size_t, std::shared_ptr<void>>> to_outer_unpack;
        std::shared_ptr<tensorplay::tpx::SavedVariableHooks> outer_hooks;
        size_t slot_start = 0;
        size_t slot_end = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const size_t index = static_cast<size_t>(operation_index);
            if (phase_ != Phase::Replay || index >= operations_.size()) {
                throw std::runtime_error(
                    "checkpoint replay operation index is invalid");
            }
            const auto& operation = operations_[index];
            if (!operation.cache_forward_values) {
                throw std::runtime_error(
                    "checkpoint replay requested an uncached operation");
            }
            slot_start = operation.slot_start;
            slot_end = operation.slot_end;
            outer_hooks = outer_hooks_;
            for (size_t i = slot_start; i < slot_end; ++i) {
                if (i >= slots_.size()) {
                    throw std::runtime_error(
                        "checkpoint cached operation has no saved value");
                }
                if (slots_[i].outer_packed && outer_hooks) {
                    to_outer_unpack.emplace_back(i, slots_[i].outer_packed);
                }
            }
        }
        std::vector<std::pair<size_t, Tensor>> unpacked_items;
        if (outer_hooks && !to_outer_unpack.empty()) {
            const bool prev_grad = tensorplay::tpx::GradMode::is_enabled();
            if (prev_grad) tensorplay::tpx::GradMode::set_enabled(false);
            unpacked_items.reserve(to_outer_unpack.size());
            try {
                for (auto& item : to_outer_unpack) {
                    unpacked_items.emplace_back(
                        item.first, outer_hooks->unpack(item.second));
                }
            } catch (...) {
                if (prev_grad) tensorplay::tpx::GradMode::set_enabled(true);
                throw;
            }
            if (prev_grad) tensorplay::tpx::GradMode::set_enabled(true);
        }
        std::lock_guard<std::mutex> lock(mutex_);
        size_t unpack_pos = 0;
        for (size_t i = slot_start; i < slot_end; ++i) {
            if (unpack_pos < unpacked_items.size() &&
                unpacked_items[unpack_pos].first == i) {
                slots_[i].value = std::move(unpacked_items[unpack_pos].second);
                ++unpack_pos;
                slots_[i].recomputed = true;
                ++replay_count_;
                continue;
            }
            if (!slots_[i].forward_value.defined()) {
                throw std::runtime_error(
                    "checkpoint cached operation has no saved value");
            }
            const Tensor& value = slots_[i].forward_value;
            if (value.unsafeGetTensorImpl()->version() != slots_[i].version) {
                throw std::runtime_error(
                    "checkpoint cached saved value was modified in-place");
            }
            slots_[i].value = value;
            slots_[i].recomputed = true;
            ++replay_count_;
        }
        if (early_stop_ && replay_count_ == forward_slot_count_) {
            stop_requested_ = true;
            throw CheckpointReplayStop();
        }
    }

    py::object forward_call() const {
        py::object function = borrow_pyobject(function_);
        py::tuple args = borrow_pyobject(args_).cast<py::tuple>();
        py::dict kwargs = borrow_pyobject(kwargs_).cast<py::dict>();
        return function(*args, **kwargs);
    }

private:
    static std::shared_ptr<void> make_token(size_t index) {
        return std::make_shared<CheckpointSavedToken>(
            CheckpointSavedToken{index});
    }

    static std::string describe_slot(const Slot& slot) {
        std::ostringstream out;
        out << "shape=[";
        for (size_t i = 0; i < slot.shape.size(); ++i) {
            if (i) out << ',';
            out << slot.shape[i];
        }
        out << "] dtype=" << static_cast<int>(slot.dtype)
            << " device=" << static_cast<int>(slot.device_type)
            << ':' << slot.device_index;
        return out.str();
    }

    std::string mismatch_message(const char* reason) const {
        std::ostringstream out;
        out << "activation checkpoint replay mismatch: " << reason
            << "; forward saved values=" << forward_slot_count_
            << ", replay saved values=" << replay_count_;
        if (debug_) {
            out << "\nforward slots:";
            for (size_t i = 0; i < forward_slot_count_ && i < slots_.size(); ++i) {
                out << "\n  " << i << ": " << describe_slot(slots_[i]);
            }
            out << "\nreplay slots:";
            for (size_t i = 0; i < replay_count_ && i < slots_.size(); ++i) {
                out << "\n  " << i << ": " << describe_slot(slots_[i]);
            }
        }
        return out.str();
    }

    void validate_replay(bool stopped) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (replay_count_ != forward_slot_count_) {
            throw std::runtime_error(mismatch_message(
                stopped ? "early-stop terminated before all values were produced"
                        : "the number of saved values changed"));
        }
        if (determinism_check_ != "default") return;
        for (size_t i = 0; i < forward_slot_count_; ++i) {
            const Slot& slot = slots_[i];
            const Tensor& value = slot.value;
            if (slot.shape != static_cast<std::vector<int64_t>>(value.shape()) ||
                slot.dtype != value.dtype() ||
                slot.device_type != value.device().type() ||
                slot.device_index != value.device().index()) {
                throw std::runtime_error(mismatch_message(
                    "saved value metadata changed"));
            }
        }
    }

    void recompute() {
        py::gil_scoped_acquire gil;
        const bool previous_grad = tensorplay::tpx::GradMode::is_enabled();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            replay_create_graph_ = previous_grad;
        }
        tensorplay::tpx::GradMode::set_enabled(true);
        NativeCheckpointFrame* previous_active = active_replay_frame_;
        active_replay_frame_ = this;
        bool stopped = false;
        try {
            std::vector<Tensor> replay_inputs;
            replay_inputs.reserve(saved_inputs_.size());
            for (size_t i = 0; i < saved_inputs_.size(); ++i) {
                if (saved_inputs_[i].defined() &&
                    !saved_inputs_[i].unsafeGetTensorImpl()->is_inference() &&
                    i < saved_input_versions_.size()) {
                    const uint32_t cur_ver = saved_inputs_[i].unsafeGetTensorImpl()->version();
                    if (cur_ver != saved_input_versions_[i]) {
                        throw std::runtime_error(
                            "one of the checkpoint input tensors needed for gradient "
                            "computation has been modified by an inplace operation: "
                            "[saved version: " + std::to_string(saved_input_versions_[i]) +
                            "; current version: " + std::to_string(cur_ver) + "]");
                    }
                }
                Tensor replay = saved_inputs_[i].detach();
                if (saved_inputs_[i].requires_grad()) {
                    Tensor correction = tensorplay::tpx::ops::sub(
                        original_inputs_[i], original_inputs_[i].detach());
                    replay = tensorplay::tpx::ops::add(replay, correction);
                }
                replay_inputs.push_back(std::move(replay));
            }

            size_t position = 0;
            py::object replay_args = rebuild_checkpoint_tree(
                borrow_pyobject(args_), replay_inputs, position);
            py::object replay_kwargs = rebuild_checkpoint_tree(
                borrow_pyobject(kwargs_), replay_inputs, position);
            if (position != replay_inputs.size()) {
                throw std::runtime_error(
                    "checkpoint input tree changed during replay");
            }

            CpuRngScope rng_scope(cpu_rng_state_, preserve_rng_state_);
            CheckpointCudaRngScope cuda_rng_scope(
                cuda_rng_states_, preserve_rng_state_);
            try {
                PyContextScope context_scope(borrow_pyobject(replay_context_));
                SavedVariableHooksScope hooks_scope(shared_from_this());
                py::object function = borrow_pyobject(function_);
                function(*replay_args.cast<py::tuple>(),
                         **replay_kwargs.cast<py::dict>());
                hooks_scope.close();
                context_scope.close();
            } catch (const CheckpointReplayStop&) {
                stopped = true;
            } catch (const py::error_already_set&) {
                bool requested = false;
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    requested = stop_requested_;
                }
                if (!requested) throw;
                PyErr_Clear();
                stopped = true;
            }
            cuda_rng_scope.restore();
            rng_scope.restore();
            validate_replay(stopped);
        } catch (...) {
            active_replay_frame_ = previous_active;
            tensorplay::tpx::GradMode::set_enabled(previous_grad);
            throw;
        }
        active_replay_frame_ = previous_active;
        tensorplay::tpx::GradMode::set_enabled(previous_grad);
    }

    PyObjectRef function_;
    PyObjectRef args_;
    PyObjectRef kwargs_;
    std::vector<Tensor> saved_inputs_;
    std::vector<Tensor> original_inputs_;
    Tensor cpu_rng_state_;
    std::vector<CheckpointCudaRngState> cuda_rng_states_;
    PyObjectRef replay_context_;
    std::string determinism_check_;
    bool debug_ = false;
    bool early_stop_ = true;
    bool preserve_rng_state_ = true;
    std::shared_ptr<tensorplay::tpx::SavedVariableHooks> outer_hooks_;
    std::vector<uint32_t> saved_input_versions_;

    mutable std::mutex mutex_;
    std::condition_variable replay_cv_;
    Phase phase_ = Phase::Forward;
    std::vector<Slot> slots_;
    size_t forward_slot_count_ = 0;
    size_t replay_count_ = 0;
    bool replay_started_ = false;
    bool replaying_ = false;
    bool replay_extra_ = false;
    bool stop_requested_ = false;
    bool replay_create_graph_ = false;
    std::exception_ptr replay_error_;
    std::vector<Operation> operations_;
    std::vector<size_t> forward_operation_stack_;
    size_t replay_operation_count_ = 0;

    static thread_local NativeCheckpointFrame* active_replay_frame_;
};

thread_local NativeCheckpointFrame* NativeCheckpointFrame::active_replay_frame_ = nullptr;

std::shared_ptr<NativeCheckpointFrame> current_native_checkpoint_frame() {
    auto hooks = tensorplay::tpx::current_saved_variable_hooks();
    if (!hooks) return nullptr;
    return std::dynamic_pointer_cast<NativeCheckpointFrame>(hooks);
}

class ActivationCheckpointNode : public tensorplay::tpx::Node {
public:
    ActivationCheckpointNode(
        py::object function,
        py::tuple args,
        py::dict kwargs,
        std::vector<Tensor> saved_inputs,
        std::vector<Tensor> original_inputs,
        std::vector<Tensor> grad_parameters,
        Tensor cpu_rng_state,
        std::vector<CheckpointCudaRngState> cuda_rng_states,
        bool use_reentrant,
        bool preserve_rng_state,
        py::object replay_context,
        std::string determinism_check,
        bool debug,
        bool early_stop)
        : function_(retain_pyobject(function)),
          args_(retain_pyobject(args)),
          kwargs_(retain_pyobject(kwargs)),
          saved_inputs_(std::move(saved_inputs)),
          original_inputs_(std::move(original_inputs)),
          grad_parameters_(std::move(grad_parameters)),
          cpu_rng_state_(std::move(cpu_rng_state)),
          cuda_rng_states_(std::move(cuda_rng_states)),
          use_reentrant_(use_reentrant),
          preserve_rng_state_(preserve_rng_state),
          replay_context_(retain_pyobject(replay_context)),
          determinism_check_(std::move(determinism_check)),
          debug_(debug),
          early_stop_(early_stop) {}

    size_t num_inputs() const override {
        return output_metas().size();
    }

    std::string name() const override {
        return "ActivationCheckpointBackward";
    }

    py::object forward_call() {
        py::object function = borrow_pyobject(function_);
        py::tuple args = borrow_pyobject(args_).cast<py::tuple>();
        py::dict kwargs = borrow_pyobject(kwargs_).cast<py::dict>();
        return function(*args, **kwargs);
    }

    tensorplay::tpx::variable_list apply(
        tensorplay::tpx::variable_list&& inputs) override {
        py::gil_scoped_acquire gil;
        if (released_) {
            throw std::runtime_error(tensorplay::tpx::backward_twice_message());
        }
        const bool create_graph = tensorplay::tpx::GradMode::is_enabled();

        std::vector<Tensor> replay_inputs;
        replay_inputs.reserve(saved_inputs_.size());
        for (size_t i = 0; i < saved_inputs_.size(); ++i) {
            const Tensor& saved = saved_inputs_[i];
            Tensor replay = saved.detach();
            if (saved.requires_grad()) {
                if (create_graph) {
                    Tensor correction = tensorplay::tpx::ops::sub(
                        original_inputs_[i], original_inputs_[i].detach());
                    replay = tensorplay::tpx::ops::add(replay, correction);
                } else {
                    tensorplay::tpx::impl::set_requires_grad(replay, true);
                }
            }
            replay_inputs.push_back(std::move(replay));
        }

        size_t position = 0;
        py::object saved_args = borrow_pyobject(args_);
        py::object saved_kwargs = borrow_pyobject(kwargs_);
        py::object replay_args = rebuild_checkpoint_tree(
            saved_args, replay_inputs, position);
        py::object replay_kwargs = rebuild_checkpoint_tree(
            saved_kwargs, replay_inputs, position);
        if (position != replay_inputs.size()) {
            throw std::runtime_error(
                "checkpoint input tree changed during replay");
        }

        CpuRngScope rng_scope(cpu_rng_state_, preserve_rng_state_);
        CheckpointCudaRngScope cuda_rng_scope(
            cuda_rng_states_, preserve_rng_state_);
        py::object replay_output;
        const bool previous_grad = tensorplay::tpx::GradMode::is_enabled();
        tensorplay::tpx::GradMode::set_enabled(true);
        try {
            py::object function = borrow_pyobject(function_);
            PyContextScope context_scope(borrow_pyobject(replay_context_));
            replay_output = function(
                *replay_args.cast<py::tuple>(),
                **replay_kwargs.cast<py::dict>());
            context_scope.close();
        } catch (...) {
            tensorplay::tpx::GradMode::set_enabled(previous_grad);
            throw;
        }
        tensorplay::tpx::GradMode::set_enabled(previous_grad);
        cuda_rng_scope.restore();
        rng_scope.restore();

        std::vector<Tensor> replay_outputs;
        collect_checkpoint_outputs(replay_output, replay_outputs, false);
        const auto& metas = output_metas();
        if (replay_outputs.size() != metas.size()) {
            throw std::runtime_error(
                "checkpoint replay returned a different number of tensor outputs");
        }
        if (!use_reentrant_ && determinism_check_ == "default") {
            for (size_t i = 0; i < replay_outputs.size(); ++i) {
                const Tensor& output = replay_outputs[i];
                const auto& meta = metas[i];
                if (static_cast<std::vector<int64_t>>(output.shape()) != meta.shape ||
                    output.dtype() != meta.dtype ||
                    output.device().type() != meta.device_type ||
                    output.device().index() != meta.device_index) {
                    throw std::runtime_error(
                        "checkpoint replay returned different tensor metadata");
                }
            }
        }

        tensorplay::tpx::variable_list backward_outputs;
        tensorplay::tpx::variable_list backward_grads;
        backward_outputs.reserve(replay_outputs.size());
        backward_grads.reserve(replay_outputs.size());
        for (size_t i = 0; i < replay_outputs.size(); ++i) {
            if (!replay_outputs[i].requires_grad()) continue;
            Tensor gradient;
            if (i < inputs.size() && inputs[i].defined()) {
                gradient = inputs[i];
            } else {
                gradient = tensorplay::tpx::ops::zeros(
                    static_cast<std::vector<int64_t>>(replay_outputs[i].shape()),
                    replay_outputs[i].dtype(), replay_outputs[i].device());
            }
            backward_outputs.push_back(replay_outputs[i]);
            backward_grads.push_back(std::move(gradient));
        }

        if (backward_outputs.empty()) {
            if (use_reentrant_) {
                throw std::runtime_error(
                    "checkpoint replay produced no differentiable outputs");
            }
            return tensorplay::tpx::variable_list(saved_inputs_.size());
        }

        std::vector<Tensor> grad_targets;
        std::vector<size_t> replay_target_indices;
        grad_targets.reserve(replay_inputs.size() + grad_parameters_.size());
        replay_target_indices.reserve(replay_inputs.size());
        for (size_t i = 0; i < replay_inputs.size(); ++i) {
            if (!replay_inputs[i].requires_grad()) continue;
            replay_target_indices.push_back(i);
            grad_targets.push_back(replay_inputs[i]);
        }
        for (const Tensor& parameter : grad_parameters_) {
            grad_targets.push_back(parameter);
        }

        tensorplay::tpx::variable_list results(
            saved_inputs_.size() + grad_parameters_.size());
        if (!grad_targets.empty()) {
            std::vector<Tensor> captured;
            {
                py::gil_scoped_release release;
                captured = tensorplay::tpx::grad(
                    backward_outputs, grad_targets, backward_grads,
                    true, create_graph, true);
            }
            for (size_t i = 0; i < replay_target_indices.size(); ++i) {
                if (i < captured.size()) {
                    results[replay_target_indices[i]] = captured[i];
                }
            }
            const size_t parameter_offset = replay_target_indices.size();
            for (size_t i = 0; i < grad_parameters_.size(); ++i) {
                const size_t captured_index = parameter_offset + i;
                if (captured_index >= captured.size() ||
                    !captured[captured_index].defined()) {
                    continue;
                }
                results[saved_inputs_.size() + i] =
                    captured[captured_index];
            }
        }
        return results;
    }

    void release_variables() override {
        released_ = true;
        saved_inputs_.clear();
        original_inputs_.clear();
        grad_parameters_.clear();
        cpu_rng_state_ = Tensor();
        function_.reset();
        args_.reset();
        kwargs_.reset();
        replay_context_.reset();
        tensorplay::tpx::Node::release_variables();
    }

private:
    PyObjectRef function_;
    PyObjectRef args_;
    PyObjectRef kwargs_;
    std::vector<Tensor> saved_inputs_;
    std::vector<Tensor> original_inputs_;
    std::vector<Tensor> grad_parameters_;
    Tensor cpu_rng_state_;
    std::vector<CheckpointCudaRngState> cuda_rng_states_;
    bool released_ = false;
    bool use_reentrant_ = false;
    bool preserve_rng_state_ = true;
    std::vector<uint32_t> saved_input_versions_;
    PyObjectRef replay_context_;
    std::string determinism_check_;
    bool debug_ = false;
    bool early_stop_ = true;
};

// Interned attribute names for the custom-apply hot paths.  Setting a
// context attribute with a freshly built string would allocate (and hash)
// a new unicode object on every forward; interning once turns each setattr
// into a dict hit on a shared key.
struct ApplyAttrNames {
    PyObject* needs_input_grad = nullptr;
    PyObject* backward_fn = nullptr;
    PyObject* node_name = nullptr;
    PyObject* backward = nullptr;
    PyObject* backward_entry = nullptr;
    PyObject* engine_materializes = nullptr;
    PyObject* n_outputs = nullptr;
    PyObject* materialize_grads = nullptr;
    PyObject* to_save = nullptr;
    PyObject* saved_values = nullptr;
    PyObject* saved_for_forward = nullptr;
};
ApplyAttrNames g_apply_names;

void init_apply_attr_names() {
    g_apply_names.needs_input_grad = PyUnicode_InternFromString("needs_input_grad");
    g_apply_names.backward_fn = PyUnicode_InternFromString("backward_fn");
    g_apply_names.node_name = PyUnicode_InternFromString("_node_name");
    g_apply_names.backward = PyUnicode_InternFromString("backward");
    g_apply_names.backward_entry = PyUnicode_InternFromString("_backward_entry");
    g_apply_names.engine_materializes = PyUnicode_InternFromString("_engine_materializes");
    g_apply_names.n_outputs = PyUnicode_InternFromString("_n_outputs");
    g_apply_names.materialize_grads = PyUnicode_InternFromString("materialize_grads");
    g_apply_names.to_save = PyUnicode_InternFromString("_to_save_for_backward");
    g_apply_names.saved_values = PyUnicode_InternFromString("_saved_values");
    g_apply_names.saved_for_forward = PyUnicode_InternFromString("_to_save_for_forward");
}

// Borrowed-value setattr for pre-interned names; errors propagate as
// pybind exceptions so the caller's cleanup paths stay uniform.
inline void set_attr(PyObject* obj, PyObject* name, PyObject* value) {
    if (PyObject_SetAttr(obj, name, value) < 0) {
        throw py::error_already_set();
    }
}

// True only when the attribute exists and is truthy; a missing attribute
// reads as false, which matches the class-level default on the context.
inline bool get_attr_flag(PyObject* obj, PyObject* name) {
    PyObject* value = PyObject_GetAttr(obj, name);
    if (value == nullptr) {
        PyErr_Clear();
        return false;
    }
    int truth = PyObject_IsTrue(value);
    Py_DECREF(value);
    return truth == 1;
}
} // namespace

struct SavedFunctionValues {
    struct Slot {
        tensorplay::tpx::SavedVariable value;
        std::optional<uint32_t> output_nr;
        tensorplay::tpx::Edge input_edge;
        bool is_leaf = false;
    };

    std::weak_ptr<tensorplay::tpx::Node> owner;
    std::vector<Slot> slots;

    py::tuple unpack() const {
        auto node = owner.lock();
        py::tuple values(slots.size());
        for (size_t i = 0; i < slots.size(); ++i) {
            const auto& slot = slots[i];
            Tensor value = slot.value.unpack();
            if (value.defined() && slot.output_nr && node) {
                std::vector<std::pair<uint64_t, Tensor>> tangents;
                if (tensorplay::tpx::ForwardADLevel::has_any_level()) {
                    for (uint64_t lvl : tensorplay::tpx::ForwardADLevel::active_levels()) {
                        const Tensor t = tensorplay::tpx::impl::fw_grad(value, lvl);
                        if (t.defined()) tangents.emplace_back(lvl, t);
                    }
                }
                value = value.detach();
                tensorplay::tpx::impl::set_grad_fn(value, node, *slot.output_nr);
                for (const auto& [lvl, tangent] : tangents) {
                    tensorplay::tpx::impl::set_fw_grad(value, tangent, lvl, false);
                }
            } else if (value.defined() && slot.input_edge.is_valid()) {
                std::vector<std::pair<uint64_t, Tensor>> tangents;
                if (tensorplay::tpx::ForwardADLevel::has_any_level()) {
                    for (uint64_t lvl : tensorplay::tpx::ForwardADLevel::active_levels()) {
                        const Tensor t = tensorplay::tpx::impl::fw_grad(value, lvl);
                        if (t.defined()) tangents.emplace_back(lvl, t);
                    }
                }
                value = value.detach();
                if (slot.is_leaf ||
                    dynamic_cast<tensorplay::tpx::AccumulateGrad*>(
                        slot.input_edge.function.get()) != nullptr) {
                    tensorplay::tpx::impl::set_requires_grad(value, true);
                    tensorplay::tpx::impl::set_grad_accumulator(
                        value, slot.input_edge.function);
                } else {
                    tensorplay::tpx::impl::set_grad_fn(
                        value, slot.input_edge.function, slot.input_edge.input_nr);
                }
                for (const auto& [lvl, tangent] : tangents) {
                    tensorplay::tpx::impl::set_fw_grad(value, tangent, lvl, false);
                }
            }
            if (value.defined()) {
                PyObject* wrapped = tensorplay::python_c::tpx_py_wrap(value);
                if (!wrapped) throw py::error_already_set();
                values[i] = py::reinterpret_steal<py::object>(wrapped);
            } else {
                values[i] = py::none();
            }
        }
        return values;
    }
};

// The graph owns its Python context for as long as it can execute this node.
class PyNode : public tensorplay::tpx::Node {
public:
    explicit PyNode(py::handle ctx) : ctx_(ctx.ptr()) { Py_INCREF(ctx_); }

    ~PyNode() {
        if (!tensorplay::python_c::interpreter_active()) return;
        if (PyGILState_Check()) {
            Py_DECREF(ctx_);
        } else {
            py::gil_scoped_acquire gil;
            Py_DECREF(ctx_);
        }
    }

    PyObject* context_ptr() const { return ctx_; }

    py::object ctx() const { return py::reinterpret_borrow<py::object>(ctx_); }

    void save_tensors() {
        py::object forward_values = py::reinterpret_steal<py::object>(
            PyObject_GetAttr(ctx_, g_apply_names.saved_for_forward));
        if (!forward_values) {
            if (!PyErr_ExceptionMatches(PyExc_AttributeError)) throw py::error_already_set();
            PyErr_Clear();
        } else if (PyTuple_Check(forward_values.ptr()) &&
                   PyTuple_GET_SIZE(forward_values.ptr()) > 0) {
            set_attr(ctx_, g_apply_names.saved_for_forward, py::tuple().ptr());
        }
        py::object pending = py::reinterpret_steal<py::object>(
            PyObject_GetAttr(ctx_, g_apply_names.to_save));
        if (!pending) {
            if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
                PyErr_Clear();
                return;
            }
            throw py::error_already_set();
        }
        auto tensors = pending.cast<py::tuple>();
        if (tensors.empty()) return;

        SavedFunctionValues saved;
        saved.owner = weak_from_this();
        saved.slots.reserve(tensors.size());
        auto hooks = tensorplay::tpx::current_saved_variable_hooks();
        const bool python_hooks = dynamic_cast<PythonSavedVariableHooks*>(hooks.get()) != nullptr;
        for (py::handle item : tensors) {
            auto& slot = saved.slots.emplace_back();
            if (item.is_none()) continue;
            const auto& tensor = tensorplay::python_c::tpx_py_tensor_cref(item.ptr());
            if (!tensor.defined()) continue;
            auto fn = tensorplay::tpx::impl::grad_fn(tensor);
            const bool is_output = fn.get() == this;
            if (is_output) {
                slot.output_nr = tensorplay::tpx::impl::output_nr(tensor);
            } else if (python_hooks && tensor.requires_grad()) {
                slot.is_leaf = tensorplay::tpx::impl::is_leaf(tensor);
                auto edges = tensorplay::tpx::collect_next_edges(tensor);
                if (!edges.empty()) slot.input_edge = std::move(edges.front());
            }
            slot.value.save(tensor, is_output);
        }
        set_attr(ctx_, g_apply_names.saved_values, py::cast(std::move(saved)).ptr());
        set_attr(ctx_, g_apply_names.to_save, py::tuple().ptr());
    }

    // Backward input slots correspond to forward OUTPUTS for custom
    // this node's incoming gradient buffer by the attached output count.
    size_t num_inputs() const override {
        return output_metas().empty() ? Node::num_inputs()
                                      : output_metas().size();
    }

    tensorplay::tpx::variable_list apply(tensorplay::tpx::variable_list&& inputs) override {
        // One static probe instead of a getenv call per backward evaluation.
        static const bool kTrace = [] {
            const char* e = std::getenv("TP_ENGINE_TRACE");
            return e && e[0] != '\0';
        }();
        if (kTrace) fprintf(stderr, "[tp-engine] PyNode: acquiring GIL\n");
        py::gil_scoped_acquire gil;
        if (kTrace) fprintf(stderr, "[tp-engine] PyNode: GIL acquired, calling backward\n");

        py::tuple py_inputs(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            py::object grad = inputs[i].defined()
                ? py::cast(std::move(inputs[i])) : py::none();
            PyTuple_SET_ITEM(py_inputs.ptr(), i, grad.release().ptr());
        }
        inputs.clear();

        // A custom dispatcher is optional; the usual entry is a method on
        // the context class. Resolve it only when the engine calls it.
        py::object entry = py::reinterpret_steal<py::object>(
            PyObject_GetAttr(ctx_, g_apply_names.backward));
        if (!entry && PyErr_ExceptionMatches(PyExc_AttributeError)) {
            PyErr_Clear();
        } else if (!entry) {
            throw py::error_already_set();
        }
        if (!entry || entry.is_none()) {
            entry = py::reinterpret_steal<py::object>(
                PyObject_GetAttr(ctx_, g_apply_names.backward_entry));
            if (!entry) throw py::error_already_set();
        }
        py::object result_obj = py::reinterpret_steal<py::object>(
            PyObject_CallObject(entry.ptr(), py_inputs.ptr()));
        if (!result_obj) throw py::error_already_set();
        if (kTrace) fprintf(stderr, "[tp-engine] PyNode: backward returned\n");

        tensorplay::tpx::variable_list results;
        if (result_obj.is_none()) return results;
        if (fast_is_tensor(result_obj.ptr())) {
            results.push_back(tensorplay::python_c::tpx_py_tensor(result_obj.ptr()));
            return results;
        }
        if (!PySequence_Check(result_obj.ptr())) {
            throw std::runtime_error(
                "backward must return a Tensor, a sequence of Tensors, or None");
        }
        return extract_optional_tensor_sequence(result_obj, "invalid backward result");
    }

    // A custom function's node is named after the function class
    // (``<Function>Backward``), which the apply path records on the context.
    std::string name() const override {
        if (!tensorplay::python_c::interpreter_active()) {
            return "PyNode";
        }
        py::gil_scoped_acquire gil;
        try {
            py::object context = ctx();
            py::object label = py::getattr(context, "_node_name", py::none());
            if (label.is_none()) {
                return "PyNode";
            }
            return label.cast<std::string>();
        } catch (const std::exception&) {
            PyErr_Clear();
            return "PyNode";
        }
    }

    void clear_context() noexcept {
        if (ctx_ != nullptr) {
            PyObject* old = ctx_;
            ctx_ = nullptr;
            Py_DECREF(old);
        }
    }

    void release_variables() override {
        if (ctx_ != nullptr && tensorplay::python_c::interpreter_active()) {
            py::gil_scoped_acquire gil;
            py::object release = py::getattr(ctx(), "release_saved", py::none());
            if (!release.is_none()) release();
        }
        tensorplay::tpx::Node::release_variables();
    }

private:
    PyObject* ctx_;
};

// One live node hook: the flag lets a handle deactivate it while the closure
// itself stays parked on the node, since the engine may be iterating that
// hook list when the handle is dropped.
struct NodeHookState {
    std::atomic<bool> active{true};
};

// Python objects owned by one node's hooks.  Hooks are reached through a
// weakref so the engine closure itself holds no strong Python reference;
// removing one then releases the callable as soon as this state dies with
// the node.
struct NodeHookPyState {
    // Weak references to the callables this node holds.  The strong edge from
    // the node to the callable stays inside the C++ hook closure (see
    // PyHookRef), so the traversal below reports exactly that one reference.
    std::vector<PyObject*> weakrefs;  // strong references to weakrefs, owned

    ~NodeHookPyState() {
        if (!Py_IsInitialized()) return;
        py::gil_scoped_acquire gil;
        for (PyObject* weak : weakrefs) Py_DECREF(weak);
    }
};

// One Python callable kept alive by a C++ hook closure.  Destruction may run
// on any thread, including one without the GIL, so the reference is released
// under an acquired GIL.
struct PyHookRef {
    PyObject* obj;
    explicit PyHookRef(PyObject* o) : obj(o) { Py_INCREF(obj); }
    ~PyHookRef() {
        if (!Py_IsInitialized() || obj == nullptr) return;
        py::gil_scoped_acquire gil;
        Py_DECREF(obj);
    }
    py::object borrowed() const { return py::reinterpret_borrow<py::object>(obj); }
};

inline std::shared_ptr<NodeHookPyState> node_hook_state(tensorplay::tpx::Node& node) {
    if (auto existing = node.py_hook_state()) {
        return std::static_pointer_cast<NodeHookPyState>(existing);
    }
    auto state = std::make_shared<NodeHookPyState>();
    node.set_py_hook_state(state);
    return state;
}

// Register the callable in the node's state and return the weakref the C++
// hook closure will dereference at call time.
inline PyObject* track_py_hook(NodeHookPyState& state, const py::object& hook) {
    PyObject* weak = PyWeakref_NewRef(hook.ptr(), nullptr);
    if (!weak) throw py::error_already_set();
    state.weakrefs.push_back(weak);
    return weak;
}

// Node address of a Python wrapper instance.  The C++ base sits first, so a
// subclass instance (PyNode) resolves to the same address.
inline tensorplay::tpx::Node* node_from_py(PyObject* self) {
    auto* inst = reinterpret_cast<py::detail::instance*>(self);
    return reinterpret_cast<tensorplay::tpx::Node*>(
        inst->get_value_and_holder().value_ptr());
}

namespace {

inline void enable_node_try_incref(PyObject* obj) noexcept {
#if PY_VERSION_HEX >= 0x030D0000 && defined(Py_GIL_DISABLED)
    PyUnstable_EnableTryIncRef(obj);
#else
    (void)obj;
#endif
}

inline bool try_incref_node_pyobj(PyObject* obj) noexcept {
    if (obj == nullptr) return false;
#if PY_VERSION_HEX >= 0x030D0000 && defined(Py_GIL_DISABLED)
    return PyUnstable_TryIncRef(obj) != 0;
#else
    if (Py_REFCNT(obj) == 0) return false;
    Py_INCREF(obj);
    return true;
#endif
}

}  // namespace

PyObject* node_wrapper_cached(const std::shared_ptr<tensorplay::tpx::Node>& node) {
    if (!node) {
        Py_RETURN_NONE;
    }
    if (void* existing = node->load_pyobj()) {
        PyObject* obj = static_cast<PyObject*>(existing);
        if (try_incref_node_pyobj(obj)) {
            return obj;
        }
        node->clear_pyobj_slot_if(existing);
    }
    py::object wrapper = py::cast(node);
    PyObject* raw = wrapper.ptr();
    enable_node_try_incref(raw);
    void* expected = nullptr;
    if (node->cas_pyobj_slot(expected, raw)) {
        return wrapper.release().ptr();
    }
    if (expected != nullptr &&
        try_incref_node_pyobj(static_cast<PyObject*>(expected))) {
        return static_cast<PyObject*>(expected);
    }
    // Concurrent wrapper was tearing down; attempt to claim the cleared slot.
    node->cas_pyobj_slot(expected, raw);
    return wrapper.release().ptr();
}

void node_wrapper_forget(PyObject* self) {
    auto* node = node_from_py(self);
    if (node == nullptr) return;
    node->clear_pyobj_slot_if(self);
}

extern "C" void node_tp_dealloc(PyObject* self) {
    // The entry holds a borrowed pointer, so it must go before the C++ holder
    // releases the node the pointer is keyed by.
    node_wrapper_forget(self);
    py::detail::pybind11_object_dealloc(self);
}

int visit_node_python_references(
    const tensorplay::tpx::Node& node, visitproc visit, void* arg) {
    if (auto* py_node = dynamic_cast<const PyNode*>(&node)) {
        Py_VISIT(py_node->context_ptr());
    }
    if (auto state = std::static_pointer_cast<NodeHookPyState>(node.py_hook_state())) {
        for (PyObject* weak : state->weakrefs) {
            PyObject* target = PyWeakref_GetObject(weak);
            if (target != Py_None) Py_VISIT(target);
        }
    }
    return 0;
}

extern "C" int node_tp_traverse(PyObject* self, visitproc visit, void* arg) {
    if (int result = py::detail::pybind11_traverse(self, visit, arg)) return result;
    auto* node = node_from_py(self);
    // Only the Python wrapper can reach this node when it is the sole owner.
    if (node != nullptr && node->weak_from_this().use_count() == 1) {
        return visit_node_python_references(*node, visit, arg);
    }
    return 0;
}

extern "C" int node_tp_clear(PyObject* self) {
    auto* node = node_from_py(self);
    if (node != nullptr && node->weak_from_this().use_count() == 1) {
        if (auto* py_node = dynamic_cast<PyNode*>(node)) {
            py_node->clear_context();
        }
    }
    return py::detail::pybind11_clear(self);
}

struct NodeHookHandle {
    std::weak_ptr<tensorplay::tpx::Node> node;
    std::shared_ptr<NodeHookState> state;

    void remove() {
        state->active.store(false, std::memory_order_release);
        node.reset();
    }
};

// Handle for hooks a Python node keeps on its context: removing drops the
// callable from the context's list, so the node never calls it again.
struct PyNodeHookHandle {
    py::weakref context;
    py::weakref hook;
    const char* list_name;

    void remove() {
        if (!hook) return;
        py::object registered = hook();
        py::object ctx = context();
        if (!registered.is_none() && !ctx.is_none()) {
            auto hooks = ctx.attr(list_name).cast<py::list>();
            for (Py_ssize_t i = 0; i < PyList_GET_SIZE(hooks.ptr()); ++i) {
                if (PyList_GET_ITEM(hooks.ptr(), i) == registered.ptr()) {
                    if (PySequence_DelItem(hooks.ptr(), i) < 0) {
                        throw py::error_already_set();
                    }
                    break;
                }
            }
        }
        hook = py::weakref();
    }
};

void init_autograd(py::module_& m) {
    init_apply_attr_names();
    py::class_<tensorplay::tpx::Node, std::shared_ptr<tensorplay::tpx::Node>>(
        m, "Node", py::dynamic_attr(),
        py::custom_type_setup([](PyHeapTypeObject* heap) {
            auto* type = &heap->ht_type;
            type->tp_dealloc = node_tp_dealloc;
            type->tp_traverse = node_tp_traverse;
            type->tp_clear = node_tp_clear;
        }))
        .def("name", [](const tensorplay::tpx::Node& self) {
            return self.name();
        })
        .def("_raw_ptr", [](const tensorplay::tpx::Node& self) -> int64_t {
            return reinterpret_cast<int64_t>(&self);
        })
        .def("__eq__", [](const tensorplay::tpx::Node& self, py::object other) -> bool {
            if (!py::isinstance<tensorplay::tpx::Node>(other)) return false;
            return &self == &other.cast<const tensorplay::tpx::Node&>();
        })
        .def("__hash__", [](const tensorplay::tpx::Node& self) -> py::ssize_t {
            return static_cast<py::ssize_t>(reinterpret_cast<uintptr_t>(&self));
        })
        .def("add_pre_hook", [](tensorplay::tpx::Node& self, py::function hook) {
            auto gate = std::make_shared<NodeHookState>();
            // The node owns the callable through its hook closure; the
            // weakref it also records lets the wrapper's traverse report
            // that ownership, so a hook capturing this grad_fn stays
            // collectable.
            track_py_hook(*node_hook_state(self), hook);
            auto keep = std::make_shared<PyHookRef>(hook.ptr());
            // Hooks may fire on engine worker threads; manage the GIL here so
            // the C++ hook invocation is always Python-safe.
            self.add_pre_hook([keep, gate](std::vector<tensorplay::tpx::Tensor>&& grads) {
                if (!gate->active.load(std::memory_order_acquire)) {
                    return std::move(grads);
                }
                py::gil_scoped_acquire gil;
                py::object res = keep->borrowed()(std::move(grads));
                return extract_optional_tensor_sequence(
                    res, "pre-hook must return a sequence of Tensors");
            });
            return std::make_shared<NodeHookHandle>(
                std::static_pointer_cast<tensorplay::tpx::Node>(self.shared_from_this()),
                gate);
        }, py::arg("hook"))
        .def("_add_tensor_pre_hook", [](tensorplay::tpx::Node& self,
                                        std::function<std::vector<tensorplay::tpx::Tensor>(
                                            std::vector<tensorplay::tpx::Tensor>)> hook) {
            // A hook a tensor registers on the gradient its node receives;
            // it runs before the retained-gradient hooks and the node's own.
            self.add_tensor_pre_hook([hook](std::vector<tensorplay::tpx::Tensor>&& grads) {
                py::gil_scoped_acquire gil;
                return hook(std::move(grads));
            });
        }, py::arg("hook"))
        .def("_track_py_hook", [](tensorplay::tpx::Node& self, py::object obj) {
            // Keep a Python object reachable from the node's hook slot so the
            // wrapper's traverse reports it: the C++ side (a std::function,
            // a tensor's hook list) holds this object strongly but is
            // invisible to the collector.
            track_py_hook(*node_hook_state(self), obj);
        }, py::arg("obj"))
        .def("add_post_hook", [](tensorplay::tpx::Node& self, py::function hook) {
            auto gate = std::make_shared<NodeHookState>();
            track_py_hook(*node_hook_state(self), hook);
            auto keep = std::make_shared<PyHookRef>(hook.ptr());
            self.add_post_hook([keep, gate](
                                   const std::vector<tensorplay::tpx::Tensor>& inputs,
                                   std::vector<tensorplay::tpx::Tensor>&& outputs) {
                if (!gate->active.load(std::memory_order_acquire)) {
                    // An inactive hook is a no-op: the gradients it would
                    // have handed on are the ones the node computed.
                    return std::vector<tensorplay::tpx::Tensor>(inputs);
                }
                py::gil_scoped_acquire gil;
                py::object res = keep->borrowed()(inputs, std::move(outputs));
                return extract_optional_tensor_sequence(
                    res, "post-hook must return a sequence of Tensors");
            });
            return std::make_shared<NodeHookHandle>(
                std::static_pointer_cast<tensorplay::tpx::Node>(self.shared_from_this()),
                gate);
        }, py::arg("hook"))
        .def("register_hook", [](tensorplay::tpx::Node& self,
                                 py::function hook) {
            // Run after the node, receiving (grad_inputs, grad_outputs) and
            // returning the gradients to hand on; returned handle removes it.
            auto gate = std::make_shared<NodeHookState>();
            track_py_hook(*node_hook_state(self), hook);
            auto keep = std::make_shared<PyHookRef>(hook.ptr());
            self.add_post_hook([keep, gate](
                                   const std::vector<tensorplay::tpx::Tensor>& inputs,
                                   std::vector<tensorplay::tpx::Tensor>&& outputs) {
                if (!gate->active.load(std::memory_order_acquire)) {
                    return std::vector<tensorplay::tpx::Tensor>(inputs);
                }
                py::gil_scoped_acquire gil;
                auto replaced = keep->borrowed()(inputs, outputs);
                if (replaced.is_none()) {
                    return std::vector<tensorplay::tpx::Tensor>(inputs);
                }
                return extract_optional_tensor_sequence(
                    replaced, "node hook must return a sequence of Tensors or None");
            });
            return std::make_shared<NodeHookHandle>(
                std::static_pointer_cast<tensorplay::tpx::Node>(self.shared_from_this()),
                gate);
        }, py::arg("hook"))
        .def("register_prehook", [](tensorplay::tpx::Node& self,
                                    py::function hook) {
            // Run before the node, receiving the incoming grad_outputs tuple
            // and optionally returning a replacement of the same length.
            auto gate = std::make_shared<NodeHookState>();
            track_py_hook(*node_hook_state(self), hook);
            auto keep = std::make_shared<PyHookRef>(hook.ptr());
            self.add_pre_hook([keep, gate](std::vector<tensorplay::tpx::Tensor>&& grads) {
                if (!gate->active.load(std::memory_order_acquire)) {
                    return std::move(grads);
                }
                py::gil_scoped_acquire gil;
                py::tuple py_grads(grads.size());
                for (size_t i = 0; i < grads.size(); ++i) {
                    if (grads[i].defined()) {
                        py_grads[i] = py::reinterpret_steal<py::object>(
                            tensorplay::python_c::tpx_py_wrap(grads[i]));
                    } else {
                        py_grads[i] = py::none();
                    }
                }
                auto replaced = keep->borrowed()(py_grads);
                if (replaced.is_none()) {
                    return std::move(grads);
                }
                return extract_optional_tensor_sequence(
                    replaced, "node pre-hook must return a sequence of Tensors or None");
            });
            return std::make_shared<NodeHookHandle>(
                std::static_pointer_cast<tensorplay::tpx::Node>(self.shared_from_this()),
                gate);
        }, py::arg("hook"))
        .def_property_readonly("next_functions", [](const tensorplay::tpx::Node& self) {
            std::vector<std::pair<std::shared_ptr<tensorplay::tpx::Node>, int>> result;
            for (const auto& edge : self.next_edges()) {
                result.push_back({edge.function, (int)edge.input_nr});
            }
            return result;
        })
        .def_property_readonly("variable", [](const tensorplay::tpx::Node& self) -> std::optional<tensorplay::tpx::Tensor> {
            // Only a leaf's accumulator owns a value.  A slot that was never
            // filled reports None instead of an empty tensor: the caller asks
            // "which tensor does this node accumulate into", and there is no
            // answer to give.
            auto* acc = dynamic_cast<const tensorplay::tpx::AccumulateGrad*>(&self);
            if (acc == nullptr || !acc->value_.defined()) {
                return std::nullopt;
            }
            return acc->value_;
        })
        .def("collect_saved_tensors", [](const tensorplay::tpx::Node& self) {
            std::vector<tensorplay::tpx::Tensor> out;
            self.collect_saved_tensors(out);
            return out;
        })
        .def("saved_attributes_hash", &tensorplay::tpx::Node::saved_attributes_hash)
        .def("has_hooks", &tensorplay::tpx::Node::has_hooks)
        .def("release_variables", &tensorplay::tpx::Node::release_variables)
        .def("_accumulate_grad", [](tensorplay::tpx::Node& self, const Tensor& grad) {
            auto* acc = dynamic_cast<tensorplay::tpx::AccumulateGrad*>(&self);
            if (acc == nullptr) {
                throw std::runtime_error("_accumulate_grad requires an AccumulateGrad node");
            }
            tensorplay::tpx::variable_list inputs;
            inputs.push_back(grad);
            acc->apply(std::move(inputs));
        }, py::arg("grad"));

    py::module_ autograd = m.def_submodule("_autograd", "Autograd mechanism");

    py::class_<PyNodeHookHandle, std::shared_ptr<PyNodeHookHandle>>(
        autograd, "_PyNodeHookHandle")
        .def("remove", &PyNodeHookHandle::remove)
        .def("__enter__", [](PyNodeHookHandle& self) -> PyNodeHookHandle& {
            return self;
        }, py::return_value_policy::reference_internal)
        .def("__exit__", [](PyNodeHookHandle& self, py::args) {
            self.remove();
        });

    py::class_<NodeHookHandle, std::shared_ptr<NodeHookHandle>>(autograd, "_NodeHookHandle")
        .def("remove", &NodeHookHandle::remove)
        .def("__enter__", [](NodeHookHandle& self) -> NodeHookHandle& {
            return self;
        }, py::return_value_policy::reference_internal)
        .def("__exit__", [](NodeHookHandle& self, py::args) {
            self.remove();
        });

    autograd.def("_current_graph_task_id", []() {
        return tensorplay::tpx::Engine::current_graph_task_id();
    });
    autograd.def("_will_engine_execute_node", [](const tensorplay::tpx::Node& node) {
        if (tensorplay::tpx::Engine::current_graph_task_id() < 0) {
            throw std::runtime_error(
                "_will_engine_execute_node can only be called during the backward pass");
        }
        return tensorplay::tpx::Engine::will_engine_execute(&node);
    }, "node"_a);

    py::class_<SavedFunctionValues>(autograd, "_SavedFunctionValues")
        .def("unpack", &SavedFunctionValues::unpack);

    autograd.def(
        "_push_saved_tensors_hooks",
        [](py::object pack, py::object unpack) {
            if (!PyCallable_Check(pack.ptr()) ||
                !PyCallable_Check(unpack.ptr())) {
                throw py::type_error(
                    "saved tensor hooks must both be callable");
            }
            tensorplay::tpx::push_saved_variable_hooks(
                std::make_shared<PythonSavedVariableHooks>(
                    std::move(pack), std::move(unpack)));
        },
        "pack"_a,
        "unpack"_a);
    autograd.def("_pop_saved_tensors_hooks", []() {
        tensorplay::tpx::pop_saved_variable_hooks();
    });
    autograd.def("_checkpoint_operation_begin", []() -> int64_t {
        auto frame = current_native_checkpoint_frame();
        return frame ? frame->begin_operation() : -1;
    });
    autograd.def("_checkpoint_operation_end", [](int64_t operation_index) {
        auto frame = current_native_checkpoint_frame();
        if (frame) frame->end_operation(operation_index);
    }, "operation_index"_a);
    autograd.def(
        "_checkpoint_operation_cache",
        [](int64_t operation_index, bool cache) {
            auto frame = current_native_checkpoint_frame();
            if (frame) frame->cache_operation(operation_index, cache);
        },
        "operation_index"_a,
        "cache"_a);
    autograd.def("_checkpoint_operation_reuse", [](int64_t operation_index) {
        auto frame = current_native_checkpoint_frame();
        if (frame) frame->reuse_operation(operation_index);
    }, "operation_index"_a);

    py::class_<PyNode, tensorplay::tpx::Node, std::shared_ptr<PyNode>>(
        autograd, "PyNode", py::dynamic_attr(), py::custom_type_setup([](PyHeapTypeObject* heap_type) {
            // Same traversal contract as the C++ node wrappers: report the
            // Python callables this node holds once it is the sole owner.
            PyTypeObject* type = &heap_type->ht_type;
            type->tp_dealloc = node_tp_dealloc;
            type->tp_traverse = node_tp_traverse;
            type->tp_clear = node_tp_clear;
        }))
        .def(py::init<py::object>())
        .def("add_next_edge", [](PyNode& self, std::shared_ptr<tensorplay::tpx::Node> next_node, int input_nr) {
            if (next_node) {
                self.add_next_edge(tensorplay::tpx::Edge(next_node, input_nr));
            } else {
                self.add_next_edge(tensorplay::tpx::Edge());
            }
        }, "next_node"_a.none(), "input_nr"_a = 0)
        .def("set_materialize_grads", &PyNode::set_materialize_grads,
             py::arg("value"))
        .def_property_readonly(
            "_py_ctx", &PyNode::ctx,
            "The Python context object this node wraps.")
        .def("_save_tensors", &PyNode::save_tensors)
        .def(
            "register_hook",
            [](PyNode& self, py::function hook) {
                py::object ctx = self.ctx();
                auto handle = std::make_shared<PyNodeHookHandle>(
                    PyNodeHookHandle{py::weakref(ctx), py::weakref(hook), "_hooks"});
                ctx.attr("_hooks").cast<py::list>().append(hook);
                return handle;
            })
        .def(
            "register_prehook",
            [](PyNode& self, py::function hook) {
                py::object ctx = self.ctx();
                auto handle = std::make_shared<PyNodeHookHandle>(
                    PyNodeHookHandle{py::weakref(ctx), py::weakref(hook), "_prehooks"});
                ctx.attr("_prehooks").cast<py::list>().append(hook);
                return handle;
            })
        .def(
            "attach_outputs",
            [](PyNode& self, py::handle outputs) {
                // Single C++ crossing for graph attachment: marks every
                // tensor output as requiring grad and wires this node as
                // its grad_fn.  Non-tensor slots are skipped so multi-output
                // functions can return Nones mixed with Tensors.  Also
                // engine to zero-fill missing gradients.
                auto node = std::shared_ptr<tensorplay::tpx::Node>(
                    std::static_pointer_cast<tensorplay::tpx::Node>(
                        self.shared_from_this()));
                auto& metas = self.output_metas();
                metas.clear();
                int idx = 0;
                auto record_slot = [&](py::handle item) {
                    tensorplay::tpx::OutputSlotMeta m;
                    if (tensorplay::python_c::tpx_py_is_tensor(item.ptr())) {
                        const Tensor& t = tensorplay::python_c::tpx_py_tensor_cref(item.ptr());
                        m.shape = static_cast<std::vector<int64_t>>(t.shape());
                        m.dtype = t.dtype();
                        m.device_type = t.device().type();
                        m.device_index = t.device().index();
                        m.valid = true;
                    }
                    metas.push_back(std::move(m));
                };
                auto is_marked_non_diff = [](PyObject* ctx_obj, PyObject* item_obj) -> bool {
                    if (ctx_obj == nullptr || item_obj == nullptr) return false;
                    PyObject* non_diff = PyObject_GetAttrString(ctx_obj, "_non_differentiable");
                    if (!non_diff) {
                        PyErr_Clear();
                        return false;
                    }
                    bool found = false;
                    if (PyAnySet_Check(non_diff) || PyDict_Check(non_diff)) {
                        PyObject* item_id = PyLong_FromVoidPtr(item_obj);
                        if (item_id) {
                            int contains = PySequence_Contains(non_diff, item_id);
                            if (contains < 0) PyErr_Clear();
                            found = (contains == 1);
                            Py_DECREF(item_id);
                        }
                    }
                    Py_DECREF(non_diff);
                    return found;
                };
                if (tensorplay::python_c::tpx_py_is_tensor(outputs.ptr())) {
                    record_slot(outputs);
                    Tensor& t = tensorplay::python_c::tpx_py_tensor_mref(outputs.ptr());
                    if (isFloatingOrComplexType(t.dtype()) &&
                        !is_marked_non_diff(self.context_ptr(), outputs.ptr())) {
                        tensorplay::tpx::impl::set_requires_grad(t, true);
                        tensorplay::tpx::impl::set_grad_fn(t, node, 0);
                    }
                    return;
                }
                for (auto item : outputs.cast<py::sequence>()) {
                    record_slot(item);
                    if (tensorplay::python_c::tpx_py_is_tensor(item.ptr())) {
                        Tensor& t = tensorplay::python_c::tpx_py_tensor_mref(item.ptr());
                        if (isFloatingOrComplexType(t.dtype()) &&
                            !is_marked_non_diff(self.context_ptr(), item.ptr())) {
                            tensorplay::tpx::impl::set_requires_grad(t, true);
                            tensorplay::tpx::impl::set_grad_fn(t, node, idx);
                        }
                    }
                    ++idx;
                }
            },
            "outputs"_a);

    autograd.def(
        "_activation_checkpoint",
        [](py::object function,
           py::tuple args,
           py::dict kwargs,
           bool use_reentrant,
           bool preserve_rng_state,
           py::object context_fn,
           std::string determinism_check,
           bool debug,
           bool early_stop,
           bool respect_saved_tensors_hooks) -> py::object {
            if (!PyCallable_Check(function.ptr())) {
                throw py::type_error("checkpoint function must be callable");
            }
            if (use_reentrant && !context_fn.is_none()) {
                throw std::invalid_argument(
                    "context_fn is not supported for reentrant checkpointing");
            }
            if (use_reentrant && debug) {
                throw std::invalid_argument(
                    "debug is not supported for reentrant checkpointing");
            }
            if (!use_reentrant && debug && !context_fn.is_none()) {
                throw std::invalid_argument(
                    "debug is incompatible with a custom context_fn");
            }
            if (!use_reentrant && determinism_check != "default" &&
                determinism_check != "none") {
                throw std::invalid_argument(
                    "determinism_check must be 'default' or 'none'");
            }

            std::vector<Tensor> saved_inputs;
            std::vector<Tensor> original_inputs;
            std::vector<tensorplay::tpx::Edge> edges;
            bool any_requires_grad = false;
            const bool previous_grad =
                tensorplay::tpx::GradMode::is_enabled();
            std::vector<Tensor> grad_parameters;
            collect_checkpoint_inputs(args, saved_inputs, original_inputs,
                                      edges,
                                      any_requires_grad);
            collect_checkpoint_inputs(kwargs, saved_inputs, original_inputs,
                                      edges,
                                      any_requires_grad);
            if (previous_grad) {
                collect_grad_parameters(function, grad_parameters);
            }
            const bool has_grad_parameters =
                previous_grad && !grad_parameters.empty();
            if (!previous_grad ||
                (!any_requires_grad && !has_grad_parameters)) {
                return function(*args, **kwargs);
            }

            for (const Tensor& parameter : grad_parameters) {
                auto parameter_edges =
                    tensorplay::tpx::collect_next_edges(parameter);
                edges.insert(edges.end(),
                             std::make_move_iterator(parameter_edges.begin()),
                             std::make_move_iterator(parameter_edges.end()));
            }

            auto contexts = make_checkpoint_contexts(context_fn);
            Tensor cpu_rng_state;
            if (preserve_rng_state) {
                cpu_rng_state = default_generator().get_state();
            }
            auto cuda_rng_states = capture_checkpoint_cuda_rng_states(
                saved_inputs, grad_parameters, preserve_rng_state);

            if (!use_reentrant) {
                auto outer_hooks = respect_saved_tensors_hooks
                    ? tensorplay::tpx::current_saved_variable_hooks()
                    : nullptr;
                auto frame = std::make_shared<NativeCheckpointFrame>(
                    function, args, kwargs, std::move(saved_inputs),
                    std::move(original_inputs), std::move(cpu_rng_state),
                    std::move(cuda_rng_states), preserve_rng_state,
                    std::move(contexts.second),
                    std::move(determinism_check), debug, early_stop,
                    std::move(outer_hooks));
                py::object output;
                tensorplay::tpx::GradMode::set_enabled(true);
                try {
                    PyContextScope context_scope(std::move(contexts.first));
                    SavedVariableHooksScope hooks_scope(frame);
                    output = frame->forward_call();
                    hooks_scope.close();
                    context_scope.close();
                    frame->finish_forward();
                } catch (...) {
                    tensorplay::tpx::GradMode::set_enabled(previous_grad);
                    throw;
                }
                tensorplay::tpx::GradMode::set_enabled(previous_grad);
                return output;
            }

            auto node = std::make_shared<ActivationCheckpointNode>(
                std::move(function), std::move(args), std::move(kwargs),
                std::move(saved_inputs), std::move(original_inputs),
                std::move(grad_parameters), std::move(cpu_rng_state),
                std::move(cuda_rng_states), use_reentrant, preserve_rng_state,
                std::move(contexts.second), std::move(determinism_check),
                debug, early_stop);
            node->add_next_edge_list(std::move(edges));
            node->set_materialize_grads(true);

            py::object output;
            tensorplay::tpx::GradMode::set_enabled(!use_reentrant);
            try {
                PyContextScope context_scope(std::move(contexts.first));
                output = node->forward_call();
                context_scope.close();
            } catch (...) {
                tensorplay::tpx::GradMode::set_enabled(previous_grad);
                throw;
            }
            tensorplay::tpx::GradMode::set_enabled(previous_grad);

            auto base_node = std::static_pointer_cast<tensorplay::tpx::Node>(
                node);
            auto& metas = node->output_metas();
            metas.clear();
            std::vector<Tensor> forward_outputs;
            collect_checkpoint_outputs(
                output, forward_outputs, use_reentrant);
            if (forward_outputs.empty()) return output;
            size_t output_index = 0;
            return attach_checkpoint_outputs(
                output, base_node, metas, output_index, use_reentrant);
        },
        "function"_a,
        "args"_a,
        "kwargs"_a,
        "use_reentrant"_a,
        "preserve_rng_state"_a,
        "context_fn"_a,
        "determinism_check"_a,
        "debug"_a,
        "early_stop"_a,
        "respect_saved_tensors_hooks"_a = true);
    
    autograd.def("collect_next_edges", [](const Tensor& t) {
        auto edges = tensorplay::tpx::collect_next_edges(t);
        std::vector<std::pair<std::shared_ptr<tensorplay::tpx::Node>, int>> result;
        for (const auto& edge : edges) {
            result.push_back({edge.function, (int)edge.input_nr});
        }
        return result;
    });

    // Single-crossing requires-grad gate for generated autograd classes:
    // without it, a call whose inputs need no gradient builds and discards
    // an empty graph node.  Tensors nested in plain lists count; tensors
    // inside dicts or mixed lists do not.
    autograd.def("_any_requires_grad", [](py::args args, py::kwargs kwargs) {
        for (py::handle item : args) {
            if (visit_requires_grad(item.ptr())) {
                return true;
            }
        }
        if (kwargs) {
            PyObject* key = nullptr;
            PyObject* value = nullptr;
            Py_ssize_t position = 0;
            while (PyDict_Next(kwargs.ptr(), &position, &key, &value)) {
                if (visit_requires_grad(value)) {
                    return true;
                }
            }
        }
        return false;
    });

    // tuple producing needs_input_grad bits AND wiring this node's
    // next_edges.  Returns (needs_list, any_requires_grad) so the Python
    // layer avoids N per-input pybind round-trips.
    autograd.def("setup_custom_function_graph",
        [](py::object node_obj, py::sequence args) {            auto node = node_obj.cast<std::shared_ptr<tensorplay::tpx::Node>>();
            Py_ssize_t n = PyTuple_GET_SIZE(args.ptr());
            py::list needs(n);
            bool any_rg = false;
            std::vector<tensorplay::tpx::Edge> edges;
            edges.reserve((size_t)n);
            for (Py_ssize_t i = 0; i < n; ++i) {
                PyObject* item = PyTuple_GET_ITEM(args.ptr(), i);
                if (tensorplay::python_c::tpx_py_is_tensor(item)) {
                    const Tensor& t = tensorplay::python_c::tpx_py_tensor_cref(item);
                    bool rg = t.requires_grad();
                    any_rg |= rg;
                    needs[i] = py::bool_(rg);
                    if (rg) {
                        for (auto& e : tensorplay::tpx::collect_next_edges(t)) {
                            edges.push_back(std::move(e));
                        }
                    } else {
                        edges.emplace_back();
                    }
                } else {
                    needs[i] = py::bool_(false);
                    edges.emplace_back();
                }
            }
            if (any_rg) {
                node->add_next_edge_list(std::move(edges));
            }
            return py::make_tuple(needs, any_rg);
        },
        "node"_a, "args"_a);

    // Custom-function forward block: toggles grad off, calls
    // the user forward, then setup_context -- all inside ONE crossing so
    // the Python layer pays no per-step pybind/GIL-mode round-trips.
    autograd.def("run_custom_function_forward",
        [](py::object ctx, py::object forward_fn,
           std::optional<py::object> setup_ctx_fn, py::sequence args) {
            const bool prev = tensorplay::tpx::GradMode::is_enabled();
            tensorplay::tpx::GradMode::set_enabled(false);
            py::object output;
            try {
                if (setup_ctx_fn.has_value()) {
                    // new style: forward(*args); setup_context(ctx, args, out)
                    output = (*forward_fn)(*(args.cast<py::tuple>()));
                    if (output) {
                        (*setup_ctx_fn)(
                            ctx, args, py::object(output));
                    }
                } else {
                    // legacy style: forward(ctx, *args)
                    py::tuple full(args.size() + 1);
                    full[0] = ctx;
                    for (Py_ssize_t i = 0; i < args.size(); ++i) {
                        full[i + 1] = args[i];
                    }
                    output = (*forward_fn)(*full);
                }
            } catch (...) {
                tensorplay::tpx::GradMode::set_enabled(prev);
                throw;
            }
            tensorplay::tpx::GradMode::set_enabled(prev);
            return output;
        },
        "ctx"_a, "forward_fn"_a, "setup_ctx_fn"_a.none(), "args"_a);

    // THE single-entry hot path: node creation, unpack_input, the
    // AutoGradMode(false) forward block, setup_context, output marking and
    // the backward-entry wiring all happen inside ONE pybind crossing, on
    // the same Node/Edge machinery native kernels build their graph with.
    // The usual path returns the output directly. Forward AD and custom
    // dispatchers can also request the context and the node wrapper.
    autograd.def("custom_function_apply",
        [](py::object ctx_factory,
           py::object forward_fn, std::optional<py::object> setup_ctx_fn,
           py::sequence args,
           py::object backward_fn, py::object node_name,
           bool defer_saving, bool return_context) -> py::object {
            auto ctx = ctx_factory();

            // ---- unpack_input ----
            Py_ssize_t n_args = PyTuple_GET_SIZE(args.ptr());
            py::tuple needs(n_args);
            bool any_rg = false;
            for (Py_ssize_t i = 0; i < n_args; ++i) {
                PyObject* item = PyTuple_GET_ITEM(args.ptr(), i);
                if (fast_is_tensor(item)) {
                    bool rg = tensorplay::python_c::tpx_py_tensor_cref(item).requires_grad();
                    any_rg |= rg;
                    PyObject* bit = rg ? Py_True : Py_False;
                    Py_INCREF(bit);
                    PyTuple_SET_ITEM(needs.ptr(), i, bit);
                } else if (py::isinstance<py::sequence>(item)) {
                    // Nested containers are rare; mark conservatively and
                    // let the Python fallback re-wire if needed.
                    bool nested_rg = false;
                    for (auto inner : py::reinterpret_borrow<py::sequence>(item)) {
                        if (tensorplay::python_c::tpx_py_is_tensor(inner.ptr())
                            && tensorplay::python_c::tpx_py_tensor_cref(inner.ptr()).requires_grad()) {
                            nested_rg = true;
                            break;
                        }
                    }
                    any_rg |= nested_rg;
                    PyObject* bit = nested_rg ? Py_True : Py_False;
                    Py_INCREF(bit);
                    PyTuple_SET_ITEM(needs.ptr(), i, bit);
                } else {
                    PyObject* bit = Py_False;
                    Py_INCREF(bit);
                    PyTuple_SET_ITEM(needs.ptr(), i, bit);
                }
            }

            const bool prev_grad = tensorplay::tpx::GradMode::is_enabled();
            const bool executable = prev_grad && any_rg;
            std::shared_ptr<PyNode> node;
            if (executable) {
                node = std::make_shared<PyNode>(ctx);
                std::vector<tensorplay::tpx::Edge> edges;
                edges.reserve((size_t)n_args);
                for (Py_ssize_t i = 0; i < n_args; ++i) {
                    PyObject* item = PyTuple_GET_ITEM(args.ptr(), i);
                    if (fast_is_tensor(item)
                        && tensorplay::python_c::tpx_py_tensor_cref(item).requires_grad()) {
                        for (auto& e : tensorplay::tpx::collect_next_edges(
                                 tensorplay::python_c::tpx_py_tensor_cref(item))) {
                            edges.push_back(std::move(e));
                        }
                    } else {
                        edges.emplace_back();
                    }
                }
                node->add_next_edge_list(std::move(edges));
            }

            set_attr(ctx.ptr(), g_apply_names.needs_input_grad, needs.ptr());

            // ---- forward block under AutoGradMode(false) ----
            py::object output;
            tensorplay::tpx::GradMode::set_enabled(false);
            try {
                if (setup_ctx_fn.has_value()) {
                    output = (*forward_fn)(*(args.cast<py::tuple>()));
                    if (!output) throw py::error_already_set();
                    (*setup_ctx_fn)(ctx, args, output);
                } else {
                    py::tuple full(n_args + 1);
                    full[0] = ctx;
                    for (Py_ssize_t i = 0; i < n_args; ++i) {
                        full[i + 1] = PyTuple_GET_ITEM(args.ptr(), i);
                    }
                    output = (*forward_fn)(*full);
                }
            } catch (...) {
                tensorplay::tpx::GradMode::set_enabled(prev_grad);
                throw;
            }
            tensorplay::tpx::GradMode::set_enabled(prev_grad);

            // ---- _wrap_outputs (executable only) ----
            if (executable) {
                std::shared_ptr<tensorplay::tpx::Node> shared = node;
                auto& metas = node->output_metas();
                metas.clear();
                int idx = 0;
                PyObject* non_diff_set = PyObject_GetAttrString(ctx.ptr(), "_non_differentiable");
                if (!non_diff_set) PyErr_Clear();
                auto is_non_diff = [&](PyObject* item_obj) -> bool {
                    if (!non_diff_set || !item_obj) return false;
                    PyObject* item_id = PyLong_FromVoidPtr(item_obj);
                    if (!item_id) return false;
                    int c = PySequence_Contains(non_diff_set, item_id);
                    if (c < 0) PyErr_Clear();
                    Py_DECREF(item_id);
                    return c == 1;
                };
                auto mark = [&](py::handle item) {
                    tensorplay::tpx::OutputSlotMeta m;
                    if (fast_is_tensor(item.ptr())) {
                        Tensor& t = tensorplay::python_c::tpx_py_tensor_mref(item.ptr());
                        if (isFloatingOrComplexType(t.dtype()) && !is_non_diff(item.ptr())) {
                            tensorplay::tpx::impl::set_requires_grad(t, true);
                            tensorplay::tpx::impl::set_grad_fn(t, shared, idx);
                        }
                        m.shape =
                            static_cast<std::vector<int64_t>>(t.shape());
                        m.dtype = t.dtype();
                        m.device_type = t.device().type();
                        m.device_index = t.device().index();
                        m.valid = true;
                    }
                    metas.push_back(std::move(m));
                    ++idx;
                };
                if (tensorplay::python_c::tpx_py_is_tensor(output.ptr())) {
                    mark(output);
                } else if (py::isinstance<py::sequence>(output)) {
                    for (auto item : output.cast<py::sequence>()) mark(item);
                }
                Py_XDECREF(non_diff_set);
                // Metadata is enough to zero-fill missing gradients.
                PyObject* num = PyLong_FromLong(idx);
                set_attr(ctx.ptr(), g_apply_names.n_outputs, num);
                Py_DECREF(num);
                bool materialize = get_attr_flag(
                    ctx.ptr(), g_apply_names.materialize_grads);
                node->set_materialize_grads(materialize);
                set_attr(ctx.ptr(), g_apply_names.engine_materializes,
                         materialize ? Py_True : Py_False);
            }
            if (executable) {
                if (backward_fn.ptr() != nullptr && !backward_fn.is_none()) {
                    set_attr(ctx.ptr(), g_apply_names.backward_fn,
                             backward_fn.ptr());
                }
                if (node_name.ptr() != nullptr && !node_name.is_none()) {
                    set_attr(ctx.ptr(), g_apply_names.node_name,
                             node_name.ptr());
                }
                if (!defer_saving) node->save_tensors();
            }
            if (!defer_saving && !return_context) return output;
            return py::make_tuple(output, ctx, needs, executable,
                                  node ? py::cast(node) : py::none());
        },
        "ctx_factory"_a, "forward_fn"_a,
        "setup_ctx_fn"_a.none(), "args"_a,
        "backward_fn"_a = py::none(), "node_name"_a = py::none(),
        "defer_saving"_a = false, "return_context"_a = true);

    // Full eager custom-operator call in ONE crossing: grad gate,
    // requires-grad scan, graph node, kernel invocation and context wiring.
    // ``kernel_fn`` is the generated legacy forward (ctx, *args, **kwargs)
    // so user setup_context runs inside the same disabled-grad block;
    // ``backward_fn`` is the registered backward formula, stored on the
    // context for the backward entry.  Returns the kernel output, or None
    // when no input requires grad (or gradients are disabled) — the caller
    // then invokes the kernel directly.
    autograd.def("custom_op_autograd_apply",
        [](py::object ctx_factory, py::object kernel_fn, py::object backward_fn,
           py::object node_name, py::sequence args, py::dict kwargs) -> py::object {
            if (!tensorplay::tpx::GradMode::is_enabled()) {
                return py::none();
            }

            // ---- unpack_input: needs bits + any-requires-grad ----
            Py_ssize_t n_args = PyTuple_GET_SIZE(args.ptr());
            py::tuple needs(n_args);
            bool any_rg = false;
            for (Py_ssize_t i = 0; i < n_args; ++i) {
                PyObject* item = PyTuple_GET_ITEM(args.ptr(), i);
                if (fast_is_tensor(item)) {
                    bool rg = tensorplay::python_c::tpx_py_tensor_cref(item).requires_grad();
                    any_rg |= rg;
                    PyObject* bit = rg ? Py_True : Py_False;
                    Py_INCREF(bit);
                    PyTuple_SET_ITEM(needs.ptr(), i, bit);
                } else if (py::isinstance<py::sequence>(item)) {
                    // Nested containers are rare; mark conservatively.
                    bool nested_rg = false;
                    for (auto inner : py::reinterpret_borrow<py::sequence>(item)) {
                        if (tensorplay::python_c::tpx_py_is_tensor(inner.ptr())
                            && tensorplay::python_c::tpx_py_tensor_cref(inner.ptr()).requires_grad()) {
                            nested_rg = true;
                            break;
                        }
                    }
                    any_rg |= nested_rg;
                    PyObject* bit = nested_rg ? Py_True : Py_False;
                    Py_INCREF(bit);
                    PyTuple_SET_ITEM(needs.ptr(), i, bit);
                } else {
                    PyObject* bit = Py_False;
                    Py_INCREF(bit);
                    PyTuple_SET_ITEM(needs.ptr(), i, bit);
                }
            }
            if (!any_rg) {
                for (auto value : kwargs) {
                    if (visit_requires_grad(value.second.ptr())) {
                        any_rg = true;
                        break;
                    }
                }
                if (!any_rg) {
                    return py::none();
                }
            }

            auto ctx = ctx_factory();
            // The node stays a pure C++ object: nothing on this path hands
            // it back to Python, so no Python wrapper is allocated for it.
            auto node = std::make_shared<PyNode>(ctx);
            std::shared_ptr<tensorplay::tpx::Node> shared = node;

            {
                std::vector<tensorplay::tpx::Edge> edges;
                edges.reserve((size_t)n_args);
                for (Py_ssize_t i = 0; i < n_args; ++i) {
                    PyObject* item = PyTuple_GET_ITEM(args.ptr(), i);
                    if (fast_is_tensor(item)
                        && tensorplay::python_c::tpx_py_tensor_cref(item).requires_grad()) {
                        for (auto& e : tensorplay::tpx::collect_next_edges(
                                 tensorplay::python_c::tpx_py_tensor_cref(item))) {
                            edges.push_back(std::move(e));
                        }
                    } else {
                        edges.emplace_back();
                    }
                }
                node->add_next_edge_list(std::move(edges));
            }

            set_attr(ctx.ptr(), g_apply_names.needs_input_grad, needs.ptr());

            // ---- forward block under AutoGradMode(false) ----
            py::object output;
            tensorplay::tpx::GradMode::set_enabled(false);
            try {
                py::tuple full(n_args + 1);
                full[0] = ctx;
                for (Py_ssize_t i = 0; i < n_args; ++i) {
                    full[i + 1] = PyTuple_GET_ITEM(args.ptr(), i);
                }
                output = py::reinterpret_steal<py::object>(
                    PyObject_Call(kernel_fn.ptr(), full.ptr(), kwargs.ptr()));
                if (!output) throw py::error_already_set();
            } catch (...) {
                tensorplay::tpx::GradMode::set_enabled(true);
                throw;
            }
            tensorplay::tpx::GradMode::set_enabled(true);

            // ---- context wiring (everything backward needs), with
            // pre-interned names so no per-call string is built ----
            PyObject* ctx_ptr = ctx.ptr();
            set_attr(ctx_ptr, g_apply_names.backward_fn, backward_fn.ptr());
            set_attr(ctx_ptr, g_apply_names.node_name, node_name.ptr());
            // No stored dispatcher: PyNode::apply resolves ``backward`` (or
            // the class entry) when it runs, so the context never references
            // itself through an attribute.
            bool materialize = get_attr_flag(ctx_ptr, g_apply_names.materialize_grads);
            node->set_materialize_grads(materialize);
            set_attr(ctx_ptr, g_apply_names.engine_materializes,
                     materialize ? Py_True : Py_False);

            // ---- attach outputs ----
            auto& metas = node->output_metas();
            metas.clear();
            int idx = 0;
            PyObject* non_diff_set = PyObject_GetAttrString(ctx_ptr, "_non_differentiable");
            if (!non_diff_set) PyErr_Clear();
            auto is_non_diff = [&](PyObject* item_obj) -> bool {
                if (!non_diff_set || !item_obj) return false;
                PyObject* item_id = PyLong_FromVoidPtr(item_obj);
                if (!item_id) return false;
                int c = PySequence_Contains(non_diff_set, item_id);
                if (c < 0) PyErr_Clear();
                Py_DECREF(item_id);
                return c == 1;
            };
            auto mark = [&](py::handle item) {
                tensorplay::tpx::OutputSlotMeta m;
                if (fast_is_tensor(item.ptr())) {
                    Tensor& t = tensorplay::python_c::tpx_py_tensor_mref(item.ptr());
                    if (isFloatingOrComplexType(t.dtype()) && !is_non_diff(item.ptr())) {
                        tensorplay::tpx::impl::set_requires_grad(t, true);
                        tensorplay::tpx::impl::set_grad_fn(t, shared, idx);
                    }
                    m.shape = static_cast<std::vector<int64_t>>(t.shape());
                    m.dtype = t.dtype();
                    m.device_type = t.device().type();
                    m.device_index = t.device().index();
                    m.valid = true;
                }
                metas.push_back(std::move(m));
                ++idx;
            };
            if (tensorplay::python_c::tpx_py_is_tensor(output.ptr())) {
                mark(output);
            } else if (py::isinstance<py::sequence>(output)) {
                for (auto item : output.cast<py::sequence>()) mark(item);
            }
            Py_XDECREF(non_diff_set);
            PyObject* num = PyLong_FromLong(idx);
            set_attr(ctx_ptr, g_apply_names.n_outputs, num);
            Py_DECREF(num);

            node->save_tensors();
            return output;
        },
        "ctx_factory"_a, "kernel_fn"_a, "backward_fn"_a,
        "node_name"_a, "args"_a, "kwargs"_a);

    autograd.def("_backward_twice_message", &tensorplay::tpx::backward_twice_message);
    autograd.def("_get_current_graph_task_keep_graph",
                 &tensorplay::tpx::Engine::current_graph_task_keep_graph);
    using WeakTensorRef = tensorplay::weak_intrusive_ptr<tensorplay::TensorImpl>;
    py::class_<WeakTensorRef>(m, "_WeakTensorRef")
        .def(py::init([](const Tensor& tensor) {
            return WeakTensorRef(tensor.unsafeGetTensorImpl());
        }))
        .def("expired", &WeakTensorRef::expired);

    autograd.def("backward", [](const std::vector<Tensor>& tensors, std::optional<std::vector<Tensor>> grad_tensors, std::optional<bool> retain_graph, bool create_graph, std::optional<std::vector<Tensor>> inputs) {
        bool keep_graph = retain_graph.value_or(create_graph);
        std::vector<Tensor> grads;
        if (grad_tensors) grads = *grad_tensors;
        std::vector<Tensor> only;
        if (inputs) only = *inputs;
        // The engine may evaluate nodes on worker threads that need the GIL
        // for Python-backed autograd functions; the initiating thread must
        // not hold it while it waits for the graph to drain.
        py::gil_scoped_release release;
        tensorplay::tpx::backward(tensors, grads, keep_graph, create_graph, only);
    }, "tensors"_a, "grad_tensors"_a = py::none(), "retain_graph"_a = py::none(), "create_graph"_a = false, "inputs"_a = py::none());

    autograd.def("queue_callback", [](py::function callback) {
        PyObject* raw_callback = callback.ptr();
        Py_INCREF(raw_callback);
        std::shared_ptr<PyObject> callback_ref(
            raw_callback,
            [](PyObject* object) {
                if (!tensorplay::python_c::interpreter_active()) return;
                py::gil_scoped_acquire gil;
                Py_DECREF(object);
            });
        tensorplay::tpx::Engine::get_default_engine().queue_callback(
            [callback_ref = std::move(callback_ref)]() {
                py::gil_scoped_acquire gil;
                py::reinterpret_borrow<py::object>(callback_ref.get())();
            });
    }, "callback"_a);

    autograd.def("grad", [](const std::vector<Tensor>& outputs, const std::vector<Tensor>& inputs, std::optional<std::vector<Tensor>> grad_outputs, std::optional<bool> retain_graph, bool create_graph, bool allow_unused) {
        bool keep_graph = retain_graph.value_or(create_graph);
        std::vector<Tensor> grads;
        if (grad_outputs) grads = *grad_outputs;
        // Undefined gradients (unused inputs, or grads that arrive as
        // on it.
        std::vector<tensorplay::Tensor> captured;
        {
            py::gil_scoped_release release;
            captured = tensorplay::tpx::grad(outputs, inputs, grads,
                                             keep_graph, create_graph,
                                             allow_unused);
        }
        py::tuple result(captured.size());
        for (size_t i = 0; i < captured.size(); ++i) {
            if (captured[i].defined()) result[i] = py::cast(std::move(captured[i]));
            else result[i] = py::none();
        }
        return result;
    }, "outputs"_a, "inputs"_a, "grad_outputs"_a = py::none(), "retain_graph"_a = py::none(), "create_graph"_a = false, "allow_unused"_a = false);

    autograd.def(
        "_grad_edges",
        [](const std::vector<std::shared_ptr<tensorplay::tpx::Node>>& root_nodes,
           const std::vector<uint32_t>& root_output_nrs,
           const std::vector<std::optional<Tensor>>& grad_outputs,
           const std::vector<std::shared_ptr<tensorplay::tpx::Node>>& target_nodes,
           const std::vector<uint32_t>& target_output_nrs,
           std::optional<bool> retain_graph,
           bool create_graph,
           bool allow_unused) {
            if (root_nodes.size() != root_output_nrs.size() ||
                root_nodes.size() != grad_outputs.size()) {
                throw std::runtime_error(
                    "_grad_edges: root nodes, output indices, and grad_outputs must have the same length");
            }
            if (target_nodes.size() != target_output_nrs.size()) {
                throw std::runtime_error(
                    "_grad_edges: target nodes and output indices must have the same length");
            }
            if (root_nodes.empty()) {
                throw std::runtime_error("grad requires at least one output");
            }
            if (target_nodes.empty()) {
                throw std::runtime_error("grad requires non-empty inputs");
            }
            tensorplay::tpx::edge_list roots;
            roots.reserve(root_nodes.size());
            tensorplay::tpx::variable_list root_grads;
            root_grads.reserve(grad_outputs.size());
            for (size_t i = 0; i < root_nodes.size(); ++i) {
                if (!root_nodes[i]) {
                    throw std::runtime_error("GradientEdge node must not be None");
                }
                roots.emplace_back(root_nodes[i], root_output_nrs[i]);
                root_grads.push_back(grad_outputs[i].has_value() ? *grad_outputs[i] : Tensor());
            }
            tensorplay::tpx::edge_list targets;
            targets.reserve(target_nodes.size());
            for (size_t i = 0; i < target_nodes.size(); ++i) {
                if (!target_nodes[i]) {
                    throw std::runtime_error("GradientEdge target node must not be None");
                }
                targets.emplace_back(target_nodes[i], target_output_nrs[i]);
            }
            const bool keep_graph = retain_graph.value_or(create_graph);
            std::vector<tensorplay::Tensor> captured;
            {
                py::gil_scoped_release release;
                captured = tensorplay::tpx::Engine::get_default_engine().execute(
                    roots, root_grads, keep_graph, create_graph,
                    /*accumulate_grad=*/false, targets);
            }
            py::tuple result(targets.size());
            for (size_t i = 0; i < targets.size(); ++i) {
                if (i < captured.size() && captured[i].defined()) {
                    result[i] = py::cast(std::move(captured[i]));
                } else {
                    if (!allow_unused) {
                        throw std::runtime_error(
                            "One of the differentiated Tensors was not used in the graph");
                    }
                    result[i] = py::none();
                }
            }
            return result;
        },
        "root_nodes"_a, "root_output_nrs"_a, "grad_outputs"_a,
        "target_nodes"_a, "target_output_nrs"_a,
        "retain_graph"_a = py::none(), "create_graph"_a = false,
        "allow_unused"_a = false);

    autograd.def(
        "_backward_edges",
        [](const std::vector<std::shared_ptr<tensorplay::tpx::Node>>& root_nodes,
           const std::vector<uint32_t>& root_output_nrs,
           const std::vector<std::optional<Tensor>>& grad_outputs,
           std::optional<bool> retain_graph,
           bool create_graph,
           const std::vector<std::shared_ptr<tensorplay::tpx::Node>>& target_nodes,
           const std::vector<uint32_t>& target_output_nrs) {
            if (root_nodes.size() != root_output_nrs.size() ||
                root_nodes.size() != grad_outputs.size()) {
                throw std::runtime_error(
                    "_backward_edges: root nodes, output indices, and grad_outputs must have the same length");
            }
            if (target_nodes.size() != target_output_nrs.size()) {
                throw std::runtime_error(
                    "_backward_edges: target nodes and output indices must have the same length");
            }
            tensorplay::tpx::edge_list roots;
            roots.reserve(root_nodes.size());
            tensorplay::tpx::variable_list root_grads;
            root_grads.reserve(grad_outputs.size());
            for (size_t i = 0; i < root_nodes.size(); ++i) {
                if (!root_nodes[i]) {
                    throw std::runtime_error("GradientEdge node must not be None");
                }
                roots.emplace_back(root_nodes[i], root_output_nrs[i]);
                root_grads.push_back(grad_outputs[i].has_value() ? *grad_outputs[i] : Tensor());
            }
            tensorplay::tpx::edge_list targets;
            targets.reserve(target_nodes.size());
            for (size_t i = 0; i < target_nodes.size(); ++i) {
                if (!target_nodes[i]) {
                    throw std::runtime_error("GradientEdge target node must not be None");
                }
                targets.emplace_back(target_nodes[i], target_output_nrs[i]);
            }
            const bool keep_graph = retain_graph.value_or(create_graph);
            py::gil_scoped_release release;
            tensorplay::tpx::Engine::get_default_engine().execute(
                roots, root_grads, keep_graph, create_graph,
                /*accumulate_grad=*/true, targets);
        },
        "root_nodes"_a, "root_output_nrs"_a, "grad_outputs"_a,
        "retain_graph"_a = py::none(), "create_graph"_a = false,
        "target_nodes"_a = std::vector<std::shared_ptr<tensorplay::tpx::Node>>{},
        "target_output_nrs"_a = std::vector<uint32_t>{});

    autograd.def(
        "_set_compiled_autograd_hook",
        [](py::object hook) {
            if (hook.is_none()) {
                tensorplay::tpx::Engine::set_compiled_autograd_hook(nullptr);
                return;
            }
            if (!PyCallable_Check(hook.ptr())) {
                throw py::type_error("compiled autograd hook must be callable or None");
            }
            auto hook_ref = retain_pyobject(hook);
            tensorplay::tpx::Engine::set_compiled_autograd_hook(
                [hook_ref = std::move(hook_ref)](
                    const tensorplay::tpx::edge_list& roots,
                    const tensorplay::tpx::variable_list& inputs,
                    bool keep_graph,
                    bool create_graph,
                    bool accumulate_grad,
                    const tensorplay::tpx::edge_list& outputs)
                    -> tensorplay::tpx::variable_list {
                    py::gil_scoped_acquire gil;
                    py::list root_nodes(roots.size());
                    py::list root_nrs(roots.size());
                    for (size_t i = 0; i < roots.size(); ++i) {
                        root_nodes[i] = roots[i].function
                            ? py::cast(roots[i].function) : py::none();
                        root_nrs[i] = py::int_(roots[i].input_nr);
                    }
                    py::list py_inputs(inputs.size());
                    for (size_t i = 0; i < inputs.size(); ++i) {
                        py_inputs[i] = inputs[i].defined()
                            ? py::reinterpret_steal<py::object>(
                                  tensorplay::python_c::tpx_py_wrap(inputs[i]))
                            : py::none();
                    }
                    py::list out_nodes(outputs.size());
                    py::list out_nrs(outputs.size());
                    for (size_t i = 0; i < outputs.size(); ++i) {
                        out_nodes[i] = outputs[i].function
                            ? py::cast(outputs[i].function) : py::none();
                        out_nrs[i] = py::int_(outputs[i].input_nr);
                    }
                    py::object res = borrow_pyobject(hook_ref)(
                        root_nodes, root_nrs, py_inputs,
                        keep_graph, create_graph, accumulate_grad,
                        out_nodes, out_nrs);
                    if (res.is_none()) {
                        return {};
                    }
                    return extract_optional_tensor_sequence(
                        res, "compiled autograd hook must return a sequence of Tensors or None");
                });
        },
        "hook"_a.none());

    autograd.def("_has_compiled_autograd_hook",
                 &tensorplay::tpx::Engine::has_compiled_autograd_hook);

    autograd.def(
        "_execute_eager_bypass",
        [](const std::vector<std::shared_ptr<tensorplay::tpx::Node>>& root_nodes,
           const std::vector<uint32_t>& root_input_nrs,
           const std::vector<std::optional<Tensor>>& grad_outputs,
           bool keep_graph,
           bool create_graph,
           bool accumulate_grad,
           const std::vector<std::shared_ptr<tensorplay::tpx::Node>>& output_nodes,
           const std::vector<uint32_t>& output_input_nrs) {
            if (root_nodes.size() != root_input_nrs.size() ||
                root_nodes.size() != grad_outputs.size()) {
                throw std::runtime_error(
                    "_execute_eager_bypass: root nodes, output indices, and grad_outputs must have the same length");
            }
            if (output_nodes.size() != output_input_nrs.size()) {
                throw std::runtime_error(
                    "_execute_eager_bypass: output nodes and output indices must have the same length");
            }
            tensorplay::tpx::edge_list roots;
            roots.reserve(root_nodes.size());
            tensorplay::tpx::variable_list root_grads;
            root_grads.reserve(grad_outputs.size());
            for (size_t i = 0; i < root_nodes.size(); ++i) {
                if (!root_nodes[i]) {
                    throw std::runtime_error("root node must not be None");
                }
                roots.emplace_back(root_nodes[i], root_input_nrs[i]);
                root_grads.push_back(
                    grad_outputs[i].has_value() ? *grad_outputs[i] : Tensor());
            }
            tensorplay::tpx::edge_list targets;
            targets.reserve(output_nodes.size());
            for (size_t i = 0; i < output_nodes.size(); ++i) {
                if (!output_nodes[i]) {
                    throw std::runtime_error("output node must not be None");
                }
                targets.emplace_back(output_nodes[i], output_input_nrs[i]);
            }
            tensorplay::tpx::variable_list captured;
            {
                py::gil_scoped_release release;
                captured = tensorplay::tpx::Engine::get_default_engine()
                    .execute_eager_bypass(
                        roots, root_grads, keep_graph, create_graph,
                        accumulate_grad, targets);
            }
            py::list result(captured.size());
            for (size_t i = 0; i < captured.size(); ++i) {
                result[i] = captured[i].defined()
                    ? py::cast(std::move(captured[i])) : py::none();
            }
            return result;
        },
        "root_nodes"_a, "root_input_nrs"_a, "grad_outputs"_a,
        "keep_graph"_a, "create_graph"_a, "accumulate_grad"_a,
        "output_nodes"_a, "output_input_nrs"_a);

    autograd.def("is_grad_enabled", &tensorplay::tpx::GradMode::is_enabled);
    autograd.def("set_grad_enabled", &tensorplay::tpx::GradMode::set_enabled);

    // Restores each tensor's version counter to a previously observed value.
    // Used by the Python context manager of the same purpose so a tensor whose
    // storage is freed and re-populated (sharded-parameter recycling) stays
    // valid for saved-tensor mutation checks.
    autograd.def(
        "_unsafe_set_version_counter",
        [](const std::vector<Tensor>& tensors, const std::vector<int64_t>& versions) {
            if (tensors.size() != versions.size()) {
                throw std::runtime_error(
                    "tensors and versions must have the same length");
            }
            for (size_t i = 0; i < tensors.size(); ++i) {
                tensors[i].unsafeGetTensorImpl()->set_version(versions[i]);
            }
        });

    // Python wrapper drives through __enter__/__exit__. Entering disables
    // autograd recording and freezes version counters; exit restores the
    struct PyInferenceMode {
        bool prev_ = false;
        bool prev_grad_ = true;
        explicit PyInferenceMode(bool mode) {
            prev_ = tensorplay::tpx::InferenceMode::is_enabled();
            prev_grad_ = tensorplay::tpx::GradMode::is_enabled();
            tensorplay::tpx::InferenceMode::set_enabled(mode);
            tensorplay::tpx::GradMode::set_enabled(!mode);
        }
        void enter() {}
        void exit(const std::optional<py::object>&,
                  const std::optional<py::object>&,
                  const std::optional<py::object>&) {
            tensorplay::tpx::InferenceMode::set_enabled(prev_);
            tensorplay::tpx::GradMode::set_enabled(prev_grad_);
        }
    };

    py::class_<PyInferenceMode>(autograd, "_InferenceMode")
        .def(py::init<bool>(), py::arg("mode") = true)
        .def("__enter__", &PyInferenceMode::enter)
        .def("__exit__", &PyInferenceMode::exit);

    autograd.def("is_inference_mode_enabled", &tensorplay::tpx::InferenceMode::is_enabled);

    // creation happens deep inside C++ op wrappers while the calling thread
    // holds the GIL, so capturing the Python traceback at that point records
    // the user-level call site of each forward op.
    autograd.def("is_anomaly_enabled", &tensorplay::tpx::AnomalyMode::is_enabled);
    autograd.def("is_anomaly_check_nan_enabled", &tensorplay::tpx::AnomalyMode::should_check_nan);
    autograd.def("set_anomaly_enabled",
                 [](bool enabled, bool check_nan) { tensorplay::tpx::AnomalyMode::set_enabled(enabled, check_nan); },
                 "enabled"_a, "check_nan"_a = true);

    // Profiler submodule
    py::module_ profiler = m.def_submodule("profiler", "Profiler");

    // Parallel submodule
    py::module_ parallel = m.def_submodule("parallel", "Parallel computing");

    // Install the anomaly-mode stack capturer: records the Python traceback
    // overrides the C++ backtrace default for the Python engine).
    tensorplay::tpx::set_anomaly_stack_capture([]() -> std::string {
        if (!tensorplay::python_c::interpreter_active()) return {};
        try {
            py::gil_scoped_acquire gil;
            if (!tensorplay::python_c::interpreter_active()) return {};
            auto traceback = py::module_::import("traceback");
            auto stack = traceback.attr("format_stack")();
            std::string out = py::str(stack).cast<std::string>();
            return out;
        } catch (const std::exception&) {
            return {};
        }
    });
}
