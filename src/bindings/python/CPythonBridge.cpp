// CPythonBridge.cpp -- implementation of the conversion surface declared in
// CPythonBridge.h.  Lives inside the _C extension target so pybind11's
// registered type casters for Tensor/Scalar/DType are available; the
// generated METH_FASTCALL layer (TensorCPythonGenerated.h) calls these
// helpers and therefore never touches pybind11 dispatch itself.
#include <pybind11/pybind11.h>
// List/optional packers below cast standard containers.
#include <pybind11/stl.h>
#include <structmember.h>

#include "CPythonBridge.h"
#include "TensorTypeCaster.h"
#include "PythonRuntime.h"

#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <array>
#include <atomic>
#include <vector>

namespace py = ::pybind11;

// Shared exception translator (defined at the bottom of this file so it can
// serve both this fastcall bridge and the pybind11 translator in init.cpp).
namespace tensorplay {
class Exception;
PyObject* translate_exception(const Exception& e);
} // namespace tensorplay

namespace tensorplay {
namespace python_c {

namespace {

[[noreturn]] void type_error(PyObject* obj, const char* op, int index,
                             const char* want) {
    const char* got = obj ? Py_TYPE(obj)->tp_name : "None";
    std::string msg = std::string(op) + ": argument " + std::to_string(index)
                      + " must be " + want + ", not " + got;
    throw std::invalid_argument(msg);
}

// Generic conversion failure raised by the shared unpacking helpers.  These
// run after argument-position reporting has already happened (or carry no
// position at all), so the message states the expectation alone instead of a
// fabricated operation name.
[[noreturn]] void cast_error(PyObject* obj, const char* want) {
    std::string msg = std::string("expected ") + want + ", not "
                      + (obj ? Py_TYPE(obj)->tp_name : "NoneType");
    throw std::invalid_argument(msg);
}

}  // namespace
}  // namespace python_c

namespace {
// Borrowed pointer to the registered Python DeviceMismatchError type (set by
// init.cpp during module init). Null until then -> plain RuntimeError.
PyObject* g_device_mismatch_type = nullptr;
}  // namespace

// Central C++ -> Python error mapping (see python_bindings.h).
PyObject* translate_exception(const Exception& e) {
    if (dynamic_cast<const IndexError*>(&e)) return PyExc_IndexError;
    if (dynamic_cast<const ValueError*>(&e)) return PyExc_ValueError;
    if (dynamic_cast<const TypeError*>(&e)) return PyExc_TypeError;
    if (dynamic_cast<const NotImplementedError*>(&e)) {
        return PyExc_NotImplementedError;
    }
    if (dynamic_cast<const DeviceMismatchError*>(&e)) {
        return g_device_mismatch_type ? g_device_mismatch_type : PyExc_RuntimeError;
    }
    return PyExc_RuntimeError;
}

void set_device_mismatch_error_type(PyObject* type) {
    g_device_mismatch_type = type;
}

} // namespace tensorplay

namespace tensorplay {

namespace python_c {

// ---------------------------------------------------------------------------
// Python dispatch state and Tensor subclass dispatch
// ---------------------------------------------------------------------------

namespace {

struct PythonDispatchTLS {
    int function_state = TPX_FUNCTION_ENABLED;
    int dispatch_layer = 0;
    bool function_skip_next = false;
    bool subclass_skip_next = false;
    std::vector<PyObject*> function_modes;
    std::vector<std::pair<std::string, PyTypeObject*>> active_function_hooks;
    std::vector<std::pair<std::string, PyTypeObject*>> active_hooks;

    ~PythonDispatchTLS() {
        // Thread-local state can outlive the interpreter.  Acquiring the GIL
        // from a thread that does not already own it is unsafe once teardown
        // has started, even when the activity probe raced with finalization.
        // The interpreter releases these references during shutdown; a
        // terminating native thread may therefore leave its private entries
        // untouched.
        if (!python_c::interpreter_active() || !PyGILState_Check()) return;
        for (PyObject* mode : function_modes) {
            Py_XDECREF(mode);
        }
    }
};

thread_local PythonDispatchTLS g_python_dispatch_tls;

extern PyTypeObject* g_tensor_type;

struct DispatchLayerGuard {
    explicit DispatchLayerGuard(int layer)
        : previous(g_python_dispatch_tls.dispatch_layer) {
        g_python_dispatch_tls.dispatch_layer = layer;
    }
    ~DispatchLayerGuard() {
        g_python_dispatch_tls.dispatch_layer = previous;
    }
    int previous;
};

constexpr int kDispatchModeLayer = 1;
constexpr int kDispatchFunctionLayer = 2;
constexpr int kDispatchSubclassLayer = 3;

bool has_attribute(PyObject* value, const char* name) {
    const int result = PyObject_HasAttrString(value, name);
    if (result < 0) return false;
    return result != 0;
}

bool is_tensor_object(PyObject* value) {
    if (g_tensor_type == nullptr) {
        PyObject* module = PyImport_ImportModule("tensorplay._C");
        if (module != nullptr) {
            PyObject* type = PyObject_GetAttrString(module, "TensorBase");
            if (type != nullptr && PyType_Check(type)) {
                g_tensor_type = reinterpret_cast<PyTypeObject*>(type);
                Py_DECREF(type);
            } else {
                Py_XDECREF(type);
                PyErr_Clear();
            }
            Py_DECREF(module);
        } else {
            PyErr_Clear();
        }
    }
    return g_tensor_type != nullptr && PyObject_TypeCheck(value, g_tensor_type);
}

// Whether any value has ever been found carrying a hook.  Until one is, a
// call whose values are all tensors and plain builtins has nowhere to be sent
// and skips the layers; a call holding anything else is still looked at, and
// the flag flips the first time that look finds a hook.  From then on every
// call is offered to the layers.
std::atomic<bool> g_saw_any_hook{false};

bool has_subclass_dispatch(PyObject* value) {
    PyObject* type = reinterpret_cast<PyObject*>(Py_TYPE(value));
    return has_attribute(type, "__tensorplay_dispatch__");
}

bool has_function_dispatch(PyObject* value) {
    PyObject* type = reinterpret_cast<PyObject*>(Py_TYPE(value));
    return has_attribute(type, "__tensorplay_function__");
}

bool is_builtin_dispatch_free(PyObject* value) {
    PyTypeObject* type = Py_TYPE(value);
    return type == &PyBool_Type || type == &PyLong_Type ||
           type == &PyFloat_Type || type == &PyComplex_Type ||
           type == &PyUnicode_Type || type == &PyBytes_Type ||
           type == &PySet_Type || type == &PyFrozenSet_Type ||
           type == &PySlice_Type || type == Py_TYPE(Py_None) ||
           type == Py_TYPE(Py_Ellipsis) || type == Py_TYPE(Py_NotImplemented);
}

// Types already looked at and found to carry no hook, each with the version
// its attributes had when it was looked at.  A module parameter is the usual
// case: not the tensor type itself, so it has to be asked once, but asked on
// every operation of every step if the answer is not kept.  Giving a type a
// hook later changes its version, so a stale entry stops matching by itself.
// Only read and written with the interpreter lock held.
//
// The two flags are kept apart on purpose: each probe asks about one
// attribute, and only the scan in may_carry_hook asks about both.  A type
// whose entry says nothing about the subclass attribute must still be asked
// there, or a tensor subclass carrying only a dispatch hook would lose its
// dispatch.
struct HookFreeType {
    PyTypeObject* type = nullptr;
    unsigned int version = 0;
    bool function_free = false;
    bool subclass_free = false;
};
std::array<HookFreeType, 8> g_hook_free_types{};
std::size_t g_hook_free_next = 0;

bool type_version(PyTypeObject* type, unsigned int* version) {
#if PY_VERSION_HEX >= 0x030D0000
    // The interpreter retired the flag gate this check used to read: a type
    // holds a usable version exactly when its tag is nonzero, and whenever
    // the type's attributes change the interpreter clears the tag itself
    // before another one is handed out.  The value read here is therefore
    // either current or absent, never a stale version of an altered type.
    *version = type->tp_version_tag;
    return *version != 0;
#else
    if (!PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)) return false;
    *version = type->tp_version_tag;
    return *version != 0;
#endif
}

HookFreeType* find_hook_free_entry(PyTypeObject* type) {
    unsigned int version = 0;
    if (!type_version(type, &version)) return nullptr;
    for (HookFreeType& entry : g_hook_free_types) {
        if (entry.type == type && entry.version == version) return &entry;
    }
    return nullptr;
}

void remember_hook_free(PyTypeObject* type, bool function_free,
                        bool subclass_free) {
    unsigned int version = 0;
#if PY_VERSION_HEX >= 0x030D0000
    // A type only carries a version once something has asked for one, and a
    // type never probed by a cacheable attribute lookup still reads zero.
    // Asking here keeps the answer below keepable for those types too; once
    // the tag exists, the interpreter owns it: an attribute added later
    // clears the tag, the kept answer stops matching, and the live probes
    // run again.
    if (!type_version(type, &version)) {
        if (PyUnstable_Type_AssignVersionTag(type) == 0) return;
        if (!type_version(type, &version)) return;
    }
#else
    if (!type_version(type, &version)) return;
#endif
    for (HookFreeType& entry : g_hook_free_types) {
        if (entry.type == type && entry.version == version) {
            entry.function_free = entry.function_free || function_free;
            entry.subclass_free = entry.subclass_free || subclass_free;
            return;
        }
    }
    HookFreeType& entry = g_hook_free_types[g_hook_free_next];
    entry.type = type;
    entry.version = version;
    entry.function_free = function_free;
    entry.subclass_free = subclass_free;
    g_hook_free_next = (g_hook_free_next + 1) % g_hook_free_types.size();
}

// Whether a value could carry a hook.  The one tensor type, a plain builtin
// and a plain container of those never do, and are answered from the type
// alone; any other type is asked once and the answer kept while it holds.
bool may_carry_hook(PyObject* value) {
    if (g_tensor_type == nullptr) {
        (void)is_tensor_object(value);
    }
    if (Py_TYPE(value) == g_tensor_type) return false;
    if (is_builtin_dispatch_free(value)) return false;
    if (PyTuple_CheckExact(value) || PyList_CheckExact(value)) {
        const Py_ssize_t size = PySequence_Fast_GET_SIZE(value);
        PyObject** items = PySequence_Fast_ITEMS(value);
        for (Py_ssize_t i = 0; i < size; ++i) {
            if (may_carry_hook(items[i])) return true;
        }
        return false;
    }
    if (PyDict_CheckExact(value)) {
        PyObject* key = nullptr;
        PyObject* item = nullptr;
        Py_ssize_t position = 0;
        while (PyDict_Next(value, &position, &key, &item)) {
            if (may_carry_hook(item)) return true;
        }
        return false;
    }
    PyTypeObject* type = Py_TYPE(value);
    HookFreeType* entry = find_hook_free_entry(type);
    if (entry != nullptr && entry->function_free && entry->subclass_free) {
        return false;
    }
    if (has_function_dispatch(value) || has_subclass_dispatch(value)) {
        return true;
    }
    remember_hook_free(type, true, true);
    return false;
}

// The candidate values a call might have to be handed to a hook, and the types
// they are, held in order from the most derived outward.
//
// A call is asked about its candidates on the way in, and on the great
// majority of calls there is nothing to ask: the values are of the one tensor
// type, and a value of that type is never a candidate.  The list is therefore
// built for a handful and thrown away before the call goes anywhere, which is
// why it is not a container that asks the allocator for room on every call --
// the asking is the whole of the cost when the list stays empty.
template <typename T, std::size_t N>
class SmallVector {
public:
    using iterator = T*;
    using const_iterator = const T*;

    iterator begin() { return data_.data(); }
    iterator end() { return data_.data() + size_; }
    const_iterator begin() const { return data_.data(); }
    const_iterator end() const { return data_.data() + size_; }
    std::size_t size() const { return size_; }
    std::size_t capacity() const { return N; }
    bool empty() const { return size_ == 0; }
    T& operator[](std::size_t i) { return data_[i]; }
    const T& operator[](std::size_t i) const { return data_[i]; }

    void insert(iterator at, const T& value) {
        iterator end_pos = data_.data() + size_;
        for (iterator p = end_pos; p != at; --p) p[0] = p[-1];
        *at = value;
        ++size_;
    }

private:
    std::array<T, N> data_{};
    std::size_t size_ = 0;
};

// A receiver plus its arguments, which is how many candidates a call has
// before anything is filtered out: one, and one per argument.
using CandidateList = SmallVector<PyObject*, 4>;
using CandidateTypeList = SmallVector<PyTypeObject*, 4>;

bool insert_candidate(
    PyObject* value, CandidateList& candidates,
    CandidateTypeList& candidate_types, bool require_subclass) {
    if (value == nullptr) return true;
    if (PyTuple_CheckExact(value) || PyList_CheckExact(value)) {
        const Py_ssize_t size = PySequence_Fast_GET_SIZE(value);
        PyObject** items = PySequence_Fast_ITEMS(value);
        for (Py_ssize_t i = 0; i < size; ++i) {
            if (!insert_candidate(items[i], candidates, candidate_types,
                                  require_subclass)) {
                return false;
            }
        }
        return true;
    }
    if (PyDict_CheckExact(value)) {
        PyObject* key = nullptr;
        PyObject* item = nullptr;
        Py_ssize_t position = 0;
        while (PyDict_Next(value, &position, &key, &item)) {
            if (!insert_candidate(item, candidates, candidate_types,
                                  require_subclass)) {
                return false;
            }
        }
        return true;
    }
    if (g_tensor_type != nullptr && Py_TYPE(value) == g_tensor_type) {
        return true;
    }
    if (is_builtin_dispatch_free(value)) return true;
    if (g_tensor_type == nullptr) {
        (void)is_tensor_object(value);
    }
    if (g_tensor_type != nullptr && Py_TYPE(value) == g_tensor_type) {
        return true;
    }
    if (require_subclass && !is_tensor_object(value)) return true;
    PyTypeObject* type = Py_TYPE(value);
    // Same kept-answer rule as may_carry_hook below: without it, a call
    // holding a hook-registered value (a DType kwarg, say) pays the live
    // attribute probe on every operation for as long as the layers run.
    // Only this probe's own answer may skip it: a type with no function hook
    // can still carry the dispatch hook the subclass probe looks for.
    HookFreeType* entry = find_hook_free_entry(type);
    if (entry != nullptr &&
        (require_subclass ? entry->subclass_free : entry->function_free)) {
        return true;
    }
    const bool has_hook = require_subclass ? has_subclass_dispatch(value)
                                           : has_function_dispatch(value);
    if (PyErr_Occurred()) return false;
    if (!has_hook) {
        remember_hook_free(type, !require_subclass, require_subclass);
        return true;
    }
    g_saw_any_hook.store(true, std::memory_order_relaxed);

    for (PyTypeObject* old_type : candidate_types) {
        if (old_type == type) return true;
    }

    // One entry per distinct type, and the room for them is fixed.  A call
    // with more kinds of hooked value than that is refused rather than written
    // past the end of the list.
    if (candidates.size() == candidates.capacity()) {
        PyErr_SetString(
            PyExc_RuntimeError,
            "a call holds more distinct hooked types than the hook layer "
            "keeps track of");
        return false;
    }

    size_t index = candidates.size();
    for (size_t i = 0; i < candidate_types.size(); ++i) {
        const int derived = PyObject_IsSubclass(
            reinterpret_cast<PyObject*>(type),
            reinterpret_cast<PyObject*>(candidate_types[i]));
        if (derived < 0) return false;
        if (derived != 0) {
            index = i;
            break;
        }
    }
    candidates.insert(candidates.begin() + static_cast<ptrdiff_t>(index), value);
    candidate_types.insert(candidate_types.begin() + static_cast<ptrdiff_t>(index),
                           type);
    return true;
}

PyObject* make_call_args(
    PyObject* receiver, bool is_method, PyObject* const* args,
    Py_ssize_t nargs) {
    const Py_ssize_t size = nargs + (is_method ? 1 : 0);
    PyObject* call_args = PyTuple_New(size);
    if (call_args == nullptr) return nullptr;
    Py_ssize_t out = 0;
    if (is_method) {
        Py_INCREF(receiver);
        PyTuple_SET_ITEM(call_args, out++, receiver);
    }
    for (Py_ssize_t i = 0; i < nargs; ++i) {
        Py_INCREF(args[i]);
        PyTuple_SET_ITEM(call_args, out++, args[i]);
    }
    return call_args;
}

PyObject* make_call_kwargs(
    PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    PyObject* call_kwargs = PyDict_New();
    if (call_kwargs == nullptr) return nullptr;
    const Py_ssize_t nkw = kwnames == nullptr ? 0 : PyTuple_GET_SIZE(kwnames);
    for (Py_ssize_t i = 0; i < nkw; ++i) {
        PyObject* key = PyTuple_GET_ITEM(kwnames, i);
        if (PyDict_SetItem(call_kwargs, key, args[nargs + i]) != 0) {
            Py_DECREF(call_kwargs);
            return nullptr;
        }
    }
    return call_kwargs;
}

PyObject* call_dispatch_hook(
    PyObject* hook, PyObject* func, PyObject* types, PyObject* call_args,
    PyObject* call_kwargs) {
    PyObject* hook_args[] = {func, types, call_args, call_kwargs};
    return PyObject_Vectorcall(hook, hook_args, 4, nullptr);
}

// The public Python name an operation is reached by, kept per (name, method).
//
// Every call asks this: the hook layer is offered the operation under the name
// the program wrote, so the name has to be resolved before the call can go
// anywhere.  Resolving it means importing the module the name lives on and
// reading the name off it, and doing that per call costs more than the
// operation being called -- a query that answers an extent spends more time
// looking up the name of the thing that would answer it than answering.
//
// So the name is resolved once and kept.  A name that was not there when it
// was asked for is kept as absent too, so that a name which is not a public
// one is not looked for again on every call either.
struct PublicApiCacheEntry {
    PyObject* api;   // borrowed-strong: a reference is held, or null if absent
    bool looked;
};

inline PublicApiCacheEntry& public_api_cache_slot(
    const char* op_name, bool is_method) {
    static thread_local std::unordered_map<std::string,
        std::array<PublicApiCacheEntry, 2>> cache;
    std::string key = is_method ? std::string("m:") + op_name
                                : std::string("f:") + op_name;
    return cache[key][is_method ? 1 : 0];
}

PyObject* resolve_public_api(const char* op_name, bool is_method);

// Hands back a reference of the caller's own, or null when the name is absent.
// The one the cache holds stays with the cache: a caller releases what it was
// given when the call is over, and if that were the cache's reference the name
// would be let go a little more on every call until it was freed under the
// module that still points at it.
PyObject* make_public_api(const char* op_name, bool is_method) {
    PublicApiCacheEntry& slot = public_api_cache_slot(op_name, is_method);
    if (!slot.looked) {
        slot.looked = true;
        slot.api = resolve_public_api(op_name, is_method);
    }
    Py_XINCREF(slot.api);
    return slot.api;
}

PyObject* resolve_public_api(const char* op_name, bool is_method) {
    PyObject* module = PyImport_ImportModule("tensorplay");
    if (module == nullptr) return nullptr;

    PyObject* api = nullptr;
    if (is_method) {
        PyObject* tensor_type = PyObject_GetAttrString(module, "Tensor");
        if (tensor_type != nullptr) {
            api = PyObject_GetAttrString(tensor_type, op_name);
            Py_DECREF(tensor_type);
            if (api != nullptr && PyCallable_Check(api)) {
                Py_DECREF(module);
                return api;
            }
            Py_XDECREF(api);
            api = nullptr;
            PyErr_Clear();
        } else {
            PyErr_Clear();
        }
    }

    api = PyObject_GetAttrString(module, op_name);
    Py_DECREF(module);
    if (api == nullptr) {
        // The op has no public Python name (private dispatcher ops, method
        // entry points, ...).  Hook dispatch simply does not apply; swallow
        // the lookup error so it cannot leak into later calls.
        PyErr_Clear();
        return nullptr;
    }
    if (!PyCallable_Check(api)) {
        PyErr_Format(PyExc_TypeError,
                     "tensorplay.%s is not callable", op_name);
        Py_DECREF(api);
        return nullptr;
    }
    return api;
}

PyObject* get_hook(PyObject* value, bool function_hook) {
    const char* name = function_hook ? "__tensorplay_function__"
                                     : "__tensorplay_dispatch__";
    PyObject* hook = PyObject_GetAttrString(value, name);
    if (hook != nullptr) return hook;
    PyErr_Clear();
    return nullptr;
}

bool active_hook(const char* op_name, PyTypeObject* type) {
    for (const auto& entry : g_python_dispatch_tls.active_hooks) {
        if (entry.first == op_name && entry.second == type) return true;
    }
    return false;
}

bool active_function_hook(const char* op_name, PyTypeObject* type) {
    for (const auto& entry : g_python_dispatch_tls.active_function_hooks) {
        if (entry.first == op_name && entry.second == type) return true;
    }
    return false;
}

void push_active_hook(const char* op_name, PyTypeObject* type) {
    g_python_dispatch_tls.active_hooks.emplace_back(op_name, type);
}

void push_active_function_hook(const char* op_name, PyTypeObject* type) {
    g_python_dispatch_tls.active_function_hooks.emplace_back(op_name, type);
}

void pop_active_hook(const char* op_name, PyTypeObject* type) {
    for (auto it = g_python_dispatch_tls.active_hooks.rbegin();
         it != g_python_dispatch_tls.active_hooks.rend(); ++it) {
        if (it->first == op_name && it->second == type) {
            g_python_dispatch_tls.active_hooks.erase(std::next(it).base());
            return;
        }
    }
}

void pop_active_function_hook(const char* op_name, PyTypeObject* type) {
    for (auto it = g_python_dispatch_tls.active_function_hooks.rbegin();
         it != g_python_dispatch_tls.active_function_hooks.rend(); ++it) {
        if (it->first == op_name && it->second == type) {
            g_python_dispatch_tls.active_function_hooks.erase(
                std::next(it).base());
            return;
        }
    }
}

bool collect_tensor_subclass_candidate(
    PyObject* value, CandidateList& candidates,
    CandidateTypeList& candidate_types) {
    return insert_candidate(value, candidates, candidate_types, true);
}

}  // namespace

int tpx_py_try_tensor_function_dispatch(
    const char* op_name, PyObject* receiver, bool is_method,
    PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames,
    PyObject** result) {
    *result = nullptr;

    if (g_python_dispatch_tls.function_skip_next) {
        g_python_dispatch_tls.function_skip_next = false;
        return 0;
    }
    if (g_python_dispatch_tls.function_state == TPX_ALL_DISABLED) {
        return 0;
    }

    const Py_ssize_t nkw = kwnames == nullptr ? 0 : PyTuple_GET_SIZE(kwnames);

    CandidateList candidates;
    CandidateTypeList candidate_types;
    if (is_method && !insert_candidate(receiver, candidates, candidate_types,
                                       false)) {
        return -1;
    }
    for (Py_ssize_t i = 0; i < nargs; ++i) {
        if (!insert_candidate(args[i], candidates, candidate_types, false)) {
            return -1;
        }
    }
    for (Py_ssize_t i = 0; i < nkw; ++i) {
        if (!insert_candidate(args[nargs + i], candidates, candidate_types,
                              false)) {
            return -1;
        }
    }
    if (candidates.empty()) {
        return 0;
    }

    PyObject* call_args = make_call_args(receiver, is_method, args, nargs);
    if (call_args == nullptr) return -1;
    PyObject* call_kwargs = make_call_kwargs(args, nargs, kwnames);
    if (call_kwargs == nullptr) {
        Py_DECREF(call_args);
        return -1;
    }

    PyObject* func = make_public_api(op_name, is_method);
    PyObject* types = PyTuple_New(static_cast<Py_ssize_t>(candidate_types.size()));
    if (func == nullptr || types == nullptr) {
        // No public Python name: the hook layer does not apply for this op.
        // Resume ordinary native dispatch instead of failing the call.
        PyErr_Clear();
        Py_XDECREF(types);
        Py_XDECREF(func);
        Py_DECREF(call_kwargs);
        Py_DECREF(call_args);
        return 0;
    }
    for (size_t i = 0; i < candidate_types.size(); ++i) {
        PyObject* type = reinterpret_cast<PyObject*>(candidate_types[i]);
        Py_INCREF(type);
        PyTuple_SET_ITEM(types, static_cast<Py_ssize_t>(i), type);
    }

    for (PyObject* candidate : candidates) {
        PyTypeObject* type = Py_TYPE(candidate);
        if (active_function_hook(op_name, type)) {
            PyErr_Format(PyExc_RuntimeError,
                         "recursive Tensor function dispatch for %s on %s",
                         op_name, type->tp_name);
            Py_DECREF(types);
            Py_DECREF(func);
            Py_DECREF(call_kwargs);
            Py_DECREF(call_args);
            return -1;
        }
        PyObject* hook = get_hook(candidate, true);
        if (hook == nullptr) continue;
        try {
            push_active_function_hook(op_name, type);
        } catch (...) {
            Py_DECREF(hook);
            Py_DECREF(types);
            Py_DECREF(func);
            Py_DECREF(call_kwargs);
            Py_DECREF(call_args);
            throw;
        }
        DispatchLayerGuard layer_guard(kDispatchFunctionLayer);
        PyObject* dispatched = call_dispatch_hook(
            hook, func, types, call_args, call_kwargs);
        pop_active_function_hook(op_name, type);
        Py_DECREF(hook);
        if (dispatched == nullptr) {
            Py_DECREF(types);
            Py_DECREF(func);
            Py_DECREF(call_kwargs);
            Py_DECREF(call_args);
            return -1;
        }
        if (dispatched != Py_NotImplemented) {
            *result = dispatched;
            Py_DECREF(types);
            Py_DECREF(func);
            Py_DECREF(call_kwargs);
            Py_DECREF(call_args);
            return 1;
        }
        Py_DECREF(dispatched);
    }

    PyErr_Format(PyExc_TypeError,
                 "all function hooks returned NotImplemented for tensorplay.%s",
                 op_name);
    Py_DECREF(types);
    Py_DECREF(func);
    Py_DECREF(call_kwargs);
    Py_DECREF(call_args);
    return -1;
}

int tpx_py_try_tensor_subclass_dispatch(
    const char* op_name, PyObject* receiver, bool is_method,
    PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames,
    PyObject** result) {
    *result = nullptr;

    if (g_python_dispatch_tls.subclass_skip_next) {
        g_python_dispatch_tls.subclass_skip_next = false;
        return 0;
    }
    if (g_python_dispatch_tls.function_state == TPX_ALL_DISABLED ||
        g_python_dispatch_tls.function_state == TPX_SUBCLASSES_DISABLED) {
        return 0;
    }

    const Py_ssize_t nkw = kwnames == nullptr ? 0 : PyTuple_GET_SIZE(kwnames);

    CandidateList candidates;
    CandidateTypeList candidate_types;
    if (is_method && !collect_tensor_subclass_candidate(
                         receiver, candidates, candidate_types)) {
        return -1;
    }
    for (Py_ssize_t i = 0; i < nargs; ++i) {
        if (!collect_tensor_subclass_candidate(
                args[i], candidates, candidate_types)) {
            return -1;
        }
    }
    for (Py_ssize_t i = 0; i < nkw; ++i) {
        if (!collect_tensor_subclass_candidate(
                args[nargs + i], candidates, candidate_types)) {
            return -1;
        }
    }

    if (candidates.empty()) {
        return 0;
    }

    PyObject* call_args = make_call_args(receiver, is_method, args, nargs);
    if (call_args == nullptr) return -1;
    PyObject* call_kwargs = make_call_kwargs(args, nargs, kwnames);
    if (call_kwargs == nullptr) {
        Py_DECREF(call_args);
        return -1;
    }

    PyObject* func = make_public_api(op_name, is_method);
    PyObject* types = PyTuple_New(static_cast<Py_ssize_t>(candidate_types.size()));
    if (func == nullptr || types == nullptr) {
        // No public Python name: the hook layer does not apply for this op.
        // Resume ordinary native dispatch instead of failing the call.
        PyErr_Clear();
        Py_XDECREF(types);
        Py_XDECREF(func);
        Py_DECREF(call_kwargs);
        Py_DECREF(call_args);
        return 0;
    }
    for (size_t i = 0; i < candidate_types.size(); ++i) {
        PyObject* type = reinterpret_cast<PyObject*>(candidate_types[i]);
        Py_INCREF(type);
        PyTuple_SET_ITEM(types, static_cast<Py_ssize_t>(i), type);
    }

    for (PyObject* candidate : candidates) {
        PyTypeObject* type = Py_TYPE(candidate);
        if (active_hook(op_name, type)) {
            PyErr_Format(PyExc_RuntimeError,
                         "recursive Tensor subclass dispatch for %s on %s",
                         op_name, type->tp_name);
            Py_DECREF(types);
            Py_DECREF(func);
            Py_DECREF(call_kwargs);
            Py_DECREF(call_args);
            return -1;
        }
        PyObject* hook = get_hook(candidate, false);
        if (hook == nullptr) {
            continue;
        }
        push_active_hook(op_name, type);
        DispatchLayerGuard layer_guard(kDispatchSubclassLayer);
        PyObject* dispatched = call_dispatch_hook(
            hook, func, types, call_args, call_kwargs);
        pop_active_hook(op_name, type);
        Py_DECREF(hook);
        if (dispatched == nullptr) {
            Py_DECREF(types);
            Py_DECREF(func);
            Py_DECREF(call_kwargs);
            Py_DECREF(call_args);
            return -1;
        }
        if (dispatched != Py_NotImplemented) {
            *result = dispatched;
            Py_DECREF(types);
            Py_DECREF(func);
            Py_DECREF(call_kwargs);
            Py_DECREF(call_args);
            return 1;
        }
        Py_DECREF(dispatched);
    }

    Py_DECREF(types);
    Py_DECREF(func);
    Py_DECREF(call_kwargs);
    Py_DECREF(call_args);
    return 0;
}

int tpx_py_get_function_state() {
    return g_python_dispatch_tls.function_state;
}

bool tpx_py_set_function_state(int state) {
    if (state < TPX_FUNCTION_ENABLED || state > TPX_ALL_DISABLED) {
        PyErr_SetString(PyExc_ValueError, "invalid Tensor function dispatch state");
        return false;
    }
    g_python_dispatch_tls.function_state = state;
    return true;
}

bool tpx_py_exchange_skip_next(bool value) {
    const bool old = g_python_dispatch_tls.function_skip_next;
    g_python_dispatch_tls.function_skip_next = value;
    return old;
}

bool tpx_py_peek_skip_next() {
    return g_python_dispatch_tls.function_skip_next;
}

bool tpx_py_exchange_subclass_skip_next(bool value) {
    const bool old = g_python_dispatch_tls.subclass_skip_next;
    g_python_dispatch_tls.subclass_skip_next = value;
    return old;
}

bool tpx_py_peek_subclass_skip_next() {
    return g_python_dispatch_tls.subclass_skip_next;
}

int tpx_py_get_dispatch_layer() {
    return g_python_dispatch_tls.dispatch_layer;
}

void tpx_py_push_function_mode(PyObject* mode) {
    if (mode == Py_None) return;
    Py_INCREF(mode);
    try {
        g_python_dispatch_tls.function_modes.push_back(mode);
    } catch (...) {
        Py_DECREF(mode);
        throw;
    }
}

PyObject* tpx_py_pop_function_mode() {
    if (g_python_dispatch_tls.function_modes.empty()) {
        PyErr_SetString(PyExc_RuntimeError,
                        "cannot pop an empty Tensor function mode stack");
        return nullptr;
    }
    PyObject* mode = g_python_dispatch_tls.function_modes.back();
    g_python_dispatch_tls.function_modes.pop_back();
    return mode;
}

PyObject* tpx_py_get_function_mode(Py_ssize_t index) {
    if (index < 0 || index >= static_cast<Py_ssize_t>(
                            g_python_dispatch_tls.function_modes.size())) {
        PyErr_SetString(PyExc_IndexError, "Tensor function mode index out of range");
        return nullptr;
    }
    PyObject* mode = g_python_dispatch_tls.function_modes[
        static_cast<size_t>(index)];
    Py_INCREF(mode);
    return mode;
}

Py_ssize_t tpx_py_function_mode_len() {
    return static_cast<Py_ssize_t>(g_python_dispatch_tls.function_modes.size());
}

bool tpx_py_hooks_active(
    PyObject* receiver, PyObject* const* args, Py_ssize_t nargs,
    PyObject* kwnames) {
    if (g_python_dispatch_tls.function_skip_next ||
        g_python_dispatch_tls.subclass_skip_next) {
        return true;
    }
    if (!g_python_dispatch_tls.function_modes.empty()) return true;
    if (g_saw_any_hook.load(std::memory_order_relaxed)) return true;
    // No hook has been found so far, and the only place one can turn up is in
    // the values of a call.  A value of the tensor type or of a plain builtin
    // never carries one, so a call made of those is answered here; any other
    // value sends the call to the layers, which look at it properly and note
    // the hook if it has one.
    if (receiver != nullptr && may_carry_hook(receiver)) return true;
    const Py_ssize_t total =
        nargs + (kwnames == nullptr ? 0 : PyTuple_GET_SIZE(kwnames));
    for (Py_ssize_t i = 0; i < total; ++i) {
        if (args[i] != nullptr && may_carry_hook(args[i])) return true;
    }
    return false;
}

int tpx_py_try_function_mode_dispatch(
    const char* op_name, PyObject* receiver, bool is_method,
    PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames,
    PyObject** result) {
    *result = nullptr;
    if (g_python_dispatch_tls.function_skip_next) {
        return 0;
    }
    if (g_python_dispatch_tls.function_state == TPX_ALL_DISABLED ||
        g_python_dispatch_tls.function_modes.empty()) {
        return 0;
    }

    PyObject* call_args = make_call_args(receiver, is_method, args, nargs);
    if (call_args == nullptr) return -1;
    PyObject* call_kwargs = make_call_kwargs(args, nargs, kwnames);
    if (call_kwargs == nullptr) {
        Py_DECREF(call_args);
        return -1;
    }

    CandidateList candidates;
    CandidateTypeList candidate_types;
    if (is_method && !insert_candidate(receiver, candidates, candidate_types,
                                       false)) {
        Py_DECREF(call_kwargs);
        Py_DECREF(call_args);
        return -1;
    }
    for (Py_ssize_t i = 0; i < nargs; ++i) {
        if (!insert_candidate(args[i], candidates, candidate_types, false)) {
            Py_DECREF(call_kwargs);
            Py_DECREF(call_args);
            return -1;
        }
    }
    const Py_ssize_t nkw = kwnames == nullptr ? 0 : PyTuple_GET_SIZE(kwnames);
    for (Py_ssize_t i = 0; i < nkw; ++i) {
        if (!insert_candidate(args[nargs + i], candidates, candidate_types,
                              false)) {
            Py_DECREF(call_kwargs);
            Py_DECREF(call_args);
            return -1;
        }
    }

    PyObject* types = PyTuple_New(static_cast<Py_ssize_t>(candidate_types.size()));
    PyObject* func = make_public_api(op_name, is_method);
    if (types == nullptr || func == nullptr) {
        // No public Python name: the hook layer does not apply for this op.
        PyErr_Clear();
        Py_XDECREF(types);
        Py_XDECREF(func);
        Py_DECREF(call_kwargs);
        Py_DECREF(call_args);
        return 0;
    }
    for (size_t i = 0; i < candidate_types.size(); ++i) {
        PyObject* type = reinterpret_cast<PyObject*>(candidate_types[i]);
        Py_INCREF(type);
        PyTuple_SET_ITEM(types, static_cast<Py_ssize_t>(i), type);
    }

    PyObject* mode = g_python_dispatch_tls.function_modes.back();
    g_python_dispatch_tls.function_modes.pop_back();
    PyObject* hook = get_hook(mode, true);
    if (hook == nullptr) {
        try {
            g_python_dispatch_tls.function_modes.push_back(mode);
        } catch (...) {
            Py_DECREF(mode);
            Py_DECREF(types);
            Py_DECREF(func);
            Py_DECREF(call_kwargs);
            Py_DECREF(call_args);
            throw;
        }
        Py_DECREF(types);
        Py_DECREF(func);
        Py_DECREF(call_kwargs);
        Py_DECREF(call_args);
        return 0;
    }
    DispatchLayerGuard layer_guard(kDispatchModeLayer);
    PyObject* dispatched = call_dispatch_hook(
        hook, func, types, call_args, call_kwargs);
    Py_DECREF(hook);
    try {
        g_python_dispatch_tls.function_modes.push_back(mode);
    } catch (...) {
        Py_XDECREF(dispatched);
        Py_DECREF(mode);
        Py_DECREF(types);
        Py_DECREF(func);
        Py_DECREF(call_kwargs);
        Py_DECREF(call_args);
        throw;
    }
    if (dispatched == nullptr) {
        Py_DECREF(types);
        Py_DECREF(func);
        Py_DECREF(call_kwargs);
        Py_DECREF(call_args);
        return -1;
    }
    if (dispatched != Py_NotImplemented) {
        *result = dispatched;
        Py_DECREF(types);
        Py_DECREF(func);
        Py_DECREF(call_kwargs);
        Py_DECREF(call_args);
        return 1;
    }
    Py_DECREF(dispatched);
    Py_DECREF(types);
    Py_DECREF(func);
    Py_DECREF(call_kwargs);
    Py_DECREF(call_args);
    return 0;
}

// ---------------------------------------------------------------------------
// tpx_py_parse[_into]: merge positional args and keyword names into kwlist
// order.  parse_into is the allocation-free core; parse wraps it for callers
// that want the ParsedArgs owner.
// ---------------------------------------------------------------------------

// numpy-compatibility keyword spellings: a canonical parameter name followed
// by the alternative names accepted for it.  An unknown keyword that maps to
// one of these canonical names resolves to the canonical parameter's slot.
struct NumpyArgAlias {
    const char* canonical;
    const char* alias;
};

constexpr NumpyArgAlias kNumpyArgAliases[] = {
    {"dim", "axis"},      {"keepdim", "keepdims"}, {"input", "x"},
    {"input", "a"},       {"input", "x1"},         {"other", "x2"},
};

void tpx_py_parse_into(PyObject* const* args, Py_ssize_t nargs,
                       PyObject* kwnames, const char* const* kwlist,
                       Py_ssize_t nkws, const char* op_name,
                       PyObject** out) {
    for (Py_ssize_t i = 0; i < nkws; ++i) out[i] = nullptr;

    if (nargs > nkws) {
        std::string msg = std::string(op_name)
                          + ": too many positional arguments";
        throw std::invalid_argument(msg);
    }
    if (nargs > 0) {
        std::memcpy(out, args, static_cast<size_t>(nargs) * sizeof(PyObject*));
    }

    if (kwnames != nullptr && !PyTuple_CheckExact(kwnames)) {
        throw std::invalid_argument("internal: kwnames is not a tuple");
    }
    Py_ssize_t nkw = kwnames ? PyTuple_GET_SIZE(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; ++i) {
        PyObject* key = PyTuple_GET_ITEM(kwnames, i);
        int slot = -1;
        for (Py_ssize_t k = 0; k < nkws; ++k) {
            // Identity-friendly ASCII compare; unlike PyUnicode_AsUTF8 this
            // never materializes a UTF-8 buffer for the key.
            if (kwlist[k]
                && PyUnicode_CompareWithASCIIString(key, kwlist[k]) == 0) {
                slot = static_cast<int>(k);
                break;
            }
        }
        if (slot < 0) {
            const char* name = PyUnicode_AsUTF8(key);
            // numpy-compatibility alias: resolve the spelling to its
            // canonical parameter when that parameter is part of the schema.
            for (const NumpyArgAlias& alias : kNumpyArgAliases) {
                if (!PyUnicode_CompareWithASCIIString(key, alias.alias)) {
                    for (Py_ssize_t k = 0; k < nkws; ++k) {
                        if (kwlist[k]
                            && std::strcmp(kwlist[k], alias.canonical) == 0) {
                            slot = static_cast<int>(k);
                            break;
                        }
                    }
                    break;
                }
            }
        }
        if (slot < 0) {
            const char* name = PyUnicode_AsUTF8(key);
            std::string msg = std::string(op_name)
                              + ": unexpected keyword argument '"
                              + (name ? name : "?") + "'";
            throw std::invalid_argument(msg);
        }
        size_t u = static_cast<size_t>(slot);
        // METH_FASTCALL convention: keyword values follow the positional
        // ones inside args[], parallel to kwnames.
        if (out[u] != nullptr) {
            const char* name = PyUnicode_AsUTF8(key);
            std::string msg = std::string(op_name)
                              + ": got multiple values for argument '"
                              + (name ? name : "?") + "'";
            throw std::invalid_argument(msg);
        }
        out[u] = args[nargs + i];
    }
}

bool tpx_py_kwnames_has(PyObject* kwnames, const char* name) {
    if (kwnames == nullptr) return false;
    const Py_ssize_t size = PyTuple_GET_SIZE(kwnames);
    for (Py_ssize_t i = 0; i < size; ++i) {
        PyObject* key = PyTuple_GET_ITEM(kwnames, i);
        if (PyUnicode_Check(key) &&
            PyUnicode_CompareWithASCIIString(key, name) == 0) {
            return true;
        }
    }
    return false;
}

int tpx_py_probe_match(PyObject* const* args, Py_ssize_t nargs,
                       PyObject* kwnames, const char* const* kwlist,
                       Py_ssize_t nkws, const unsigned char* kinds,
                       Py_ssize_t arity,
                       unsigned long long required_kw_mask) {
    // Whether a call serves this candidate and, when it does, how many of the
    // candidate's positional parameters it fills.  A return of -1 means the
    // call is not this candidate's to serve (wrong arity, unknown keyword,
    // missing required keyword-only arg, or wrong argument kind); otherwise
    // the return is the count of filled positional slots.
    //
    // Overload resolution picks a candidate on the shape of a call -- how many
    // arguments there are and what kind each is -- and that shape is settled
    // here for positionals and keywords together.  The kind of every supplied
    // positional parameter is checked, whether it was passed by position or by
    // name; a keyword naming a keyword-only parameter is carried by name and
    // does not fill a positional slot, and a keyword that has taken a slot a
    // positional already filled is two values for one parameter.
    //
    // A keyword naming no parameter of this candidate at all is a call this
    // candidate cannot serve, so it is reported as unservable and the candidate
    // is settled by trying it.  Likewise a candidate whose required keyword-only
    // parameter is missing cannot serve the call: the count of filled positional
    // slots says nothing about a name the call did not deliver.
    //
    // A tensor argument asks for a tensor parameter.  Tensor objects also
    // satisfy the integral and floating predicates through their index hook, so
    // a scalar parameter would otherwise claim one, and a call that passes two
    // tensors would be routed into the scalar form and rejected there before
    // the tensor form is reached.
    auto matches_kind = [](PyObject* obj, unsigned char kind) {
        if (is_tensor_object(obj)) return (kind & ~TPK_OPTIONAL) == TPK_TENSOR;
        return tpx_py_obj_matches_kind(obj, kind);
    };
    if (kwnames == nullptr) {
        if (nargs > arity) return -1;
        // A required keyword-only parameter cannot be delivered positionally.
        if (required_kw_mask != 0) return -1;
        for (Py_ssize_t i = 0; i < nargs; ++i) {
            if (!matches_kind(args[i], kinds[i])) return -1;
        }
        return static_cast<int>(nargs);
    }
    const Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
    if (nargs > arity) return -1;
    int supplied = static_cast<int>(nargs);
    unsigned long long delivered_kw_mask = 0;
    for (Py_ssize_t i = 0; i < nkw; ++i) {
        PyObject* key = PyTuple_GET_ITEM(kwnames, i);
        if (!PyUnicode_Check(key)) return -1;
        Py_ssize_t slot = -1;
        for (Py_ssize_t k = 0; k < nkws; ++k) {
            if (kwlist[k] != nullptr &&
                PyUnicode_CompareWithASCIIString(key, kwlist[k]) == 0) {
                slot = k;
                break;
            }
        }
        if (slot < 0 || slot < nargs) return -1;
        if (slot < 64) delivered_kw_mask |= 1ull << slot;
        if (slot < arity) {
            PyObject* value = args[nargs + i];
            if (!matches_kind(value, kinds[slot])) return -1;
            ++supplied;
        }
    }
    if ((delivered_kw_mask & required_kw_mask) != required_kw_mask) return -1;
    for (Py_ssize_t i = 0; i < nargs; ++i) {
        if (!matches_kind(args[i], kinds[i])) return -1;
    }
    return supplied;
}

ParsedArgs tpx_py_parse(PyObject* const* args, Py_ssize_t nargs,
                        PyObject* kwnames, const char* const* kwlist,
                        Py_ssize_t nkws, const char* op_name) {
    ParsedArgs out;
    out.owned.resize(static_cast<size_t>(nkws));
    tpx_py_parse_into(args, nargs, kwnames, kwlist, nkws, op_name,
                      out.owned.data());
    return out;
}

// ---------------------------------------------------------------------------
// unpacking
// ---------------------------------------------------------------------------

namespace {

Tensor as_tensor(PyObject* obj, const char* op, int idx) {
    if (obj != nullptr && g_tensor_type != nullptr &&
        PyObject_TypeCheck(obj, g_tensor_type)) {
        return reinterpret_cast<const TPVariable*>(obj)->cdata;
    }
    cast_error(obj, "a Tensor");
}

// Numpy scalar support for Number-typed slots.  NumPy scalars (np.float32,
// np.int64, np.bool_, ...) are numbers to callers but carry type objects the
// Python number slots do not recognize, so they are identified through the
// module's own scalar class hierarchy, resolved once and cached.  NumPy is an
// optional dependency: when the module is absent every lookup answers "not a
// numpy scalar".
struct NumpyScalarTypes {
    PyObject* generic = nullptr;          // numpy.generic
    PyObject* bool_ = nullptr;            // numpy.bool_
    PyObject* integer = nullptr;          // numpy.integer
    PyObject* floating = nullptr;         // numpy.floating
    PyObject* complexfloating = nullptr;  // numpy.complexfloating
    bool resolved = false;
};

NumpyScalarTypes& numpy_scalar_types() {
    static NumpyScalarTypes t;
    if (!t.resolved) {
        t.resolved = true;
        PyObject* mod = PyImport_ImportModule("numpy");
        if (mod) {
            t.generic = PyObject_GetAttrString(mod, "generic");
            t.bool_ = PyObject_GetAttrString(mod, "bool_");
            t.integer = PyObject_GetAttrString(mod, "integer");
            t.floating = PyObject_GetAttrString(mod, "floating");
            t.complexfloating = PyObject_GetAttrString(mod, "complexfloating");
            Py_DECREF(mod);
        } else {
            PyErr_Clear();
        }
    }
    return t;
}

enum class NumpyScalarKind { None, Bool, Int, Float, Complex };

NumpyScalarKind numpy_scalar_kind(PyObject* obj) {
    NumpyScalarTypes& t = numpy_scalar_types();
    if (!t.generic) return NumpyScalarKind::None;
    int r = PyObject_IsInstance(obj, t.generic);
    if (r <= 0) {
        if (r < 0) PyErr_Clear();
        return NumpyScalarKind::None;
    }
    auto is = [&](PyObject* cls) -> bool {
        if (!cls) return false;
        r = PyObject_IsInstance(obj, cls);
        if (r < 0) PyErr_Clear();
        return r == 1;
    };
    // Flexible scalars (str_, bytes_, void) are instances of generic but not
    // numbers; unmatched kinds fall through to None.
    if (is(t.bool_)) return NumpyScalarKind::Bool;
    if (is(t.integer)) return NumpyScalarKind::Int;
    if (is(t.floating)) return NumpyScalarKind::Float;
    if (is(t.complexfloating)) return NumpyScalarKind::Complex;
    return NumpyScalarKind::None;
}

Scalar as_scalar(PyObject* obj, const char* op, int idx) {
    // A missing argument reaches the unpackers as a null slot; the type
    // probes below would dereference it.
    if (obj == nullptr) {
        throw std::invalid_argument("missing required argument");
    }
    // Fast paths for the overwhelmingly common number cases; complex and
    // exotic inputs fall through to the pybind caster.
    if (PyBool_Check(obj)) return Scalar(obj == Py_True);
    if (PyLong_Check(obj)) {
        long long v = PyLong_AsLongLong(obj);
        if (v != -1 || !PyErr_Occurred()) return Scalar(static_cast<int64_t>(v));
        PyErr_Clear();  // overflow: let the caster decide
        try {
            return py::reinterpret_borrow<py::object>(obj).cast<Scalar>();
        } catch (const py::cast_error&) {
            cast_error(obj, "a Scalar");
        }
    }
    if (PyFloat_Check(obj)) return Scalar(PyFloat_AS_DOUBLE(obj));
    if (PyComplex_Check(obj)) {
        return Scalar(std::complex<double>(PyComplex_RealAsDouble(obj),
                                           PyComplex_ImagAsDouble(obj)));
    }
    // A zero-dimensional tensor is a scalar value in disguise; a tensor with
    // payload is not, and is refused the same way as any other non-number.
    if (is_tensor_object(obj)) {
        const Tensor& value = reinterpret_cast<const TPVariable*>(obj)->cdata;
        if (value.dim() != 0) cast_error(obj, "a Scalar");
        return value.item();
    }
    switch (numpy_scalar_kind(obj)) {
        case NumpyScalarKind::Bool: {
            int t = PyObject_IsTrue(obj);
            if (t < 0) { PyErr_Clear(); break; }
            return Scalar(t == 1);
        }
        case NumpyScalarKind::Int: {
            PyObject* idx = PyNumber_Index(obj);
            if (!idx) { PyErr_Clear(); break; }
            long long v = PyLong_AsLongLong(idx);
            Py_DECREF(idx);
            if (v == -1 && PyErr_Occurred()) { PyErr_Clear(); break; }
            return Scalar(static_cast<int64_t>(v));
        }
        case NumpyScalarKind::Float: {
            double d = PyFloat_AsDouble(obj);
            if (d == -1.0 && PyErr_Occurred()) { PyErr_Clear(); break; }
            return Scalar(d);
        }
        case NumpyScalarKind::Complex: {
            Py_complex c = PyComplex_AsCComplex(obj);
            if (c.real == -1.0 && PyErr_Occurred()) { PyErr_Clear(); break; }
            return Scalar(std::complex<double>(c.real, c.imag));
        }
        case NumpyScalarKind::None:
            break;
    }
    try {
        return py::reinterpret_borrow<py::object>(obj).cast<Scalar>();
    } catch (const py::cast_error&) {
        cast_error(obj, "a Scalar");
    }
}

PyTypeObject* g_dtype_type = nullptr;
constexpr size_t kNumDTypeSingletons = static_cast<size_t>(DType::NumOptions);
std::array<PyObject*, kNumDTypeSingletons> g_dtype_singletons{};

constexpr int64_t kMaxCachedDeviceIndex = 16;
constexpr size_t kCachedDeviceIndexSlots = static_cast<size_t>(kMaxCachedDeviceIndex) + 2;  // -1 plus 0..16
std::array<std::array<PyObject*, kCachedDeviceIndexSlots>, kDeviceTypeCount> g_device_cache{};

DType as_dtype(PyObject* obj, const char* op, int idx) {
    // A missing argument reaches the unpackers as a null slot; the type
    // probes below would dereference it.
    if (obj == nullptr) {
        throw std::invalid_argument("missing required argument");
    }
    // Enum members are plain pybind instances holding the DType behind the
    // first holder slot.  A type match reads it directly instead of sending
    // every factory call that spells dtype=... explicitly through the
    // generic caster's registry lookup.  Anything else (ints, subclasses,
    // foreign objects) still takes the caster, so the accepted argument
    // surface is unchanged.
    PyTypeObject* dtype_tp = g_dtype_type;
    if (dtype_tp == nullptr) {
        dtype_tp = Py_TYPE(py::cast(DType::Float32).ptr());
        g_dtype_type = dtype_tp;
    }
    if (Py_TYPE(obj) == dtype_tp) {
        auto* inst = reinterpret_cast<py::detail::instance*>(obj);
        if (inst->simple_layout && inst->simple_value_holder[0] != nullptr) {
            return *static_cast<const DType*>(inst->simple_value_holder[0]);
        }
    }
    try {
        return py::reinterpret_borrow<py::object>(obj).cast<DType>();
    } catch (const py::cast_error&) {
        cast_error(obj, "a DType");
    }
}

int64_t as_int(PyObject* obj, const char* op, int idx) {
    // A missing argument reaches the unpackers as a null slot; the type
    // probes below would dereference it.
    if (obj == nullptr) {
        throw std::invalid_argument("missing required argument");
    }
    // Integral-valued floats are accepted for integer slots; non-integral
    // floats still raise.
    if (PyFloat_Check(obj)) {
        const double d = PyFloat_AS_DOUBLE(obj);
        if (static_cast<double>(static_cast<int64_t>(d)) == d) {
            return static_cast<int64_t>(d);
        }
        cast_error(obj, "an integer");
    }
    if (!PyIndex_Check(obj)) cast_error(obj, "an integer");
    // AsSsize_t with an error-raising sentinel: without the check an
    // out-of-range value would silently saturate and the kernel would run
    // with garbage before anyone noticed the pending exception.
    int64_t v = PyNumber_AsSsize_t(obj, nullptr);
    if (v == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        std::string msg = std::string("integer out of range");
        throw std::invalid_argument(msg);
    }
    return v;
}

double as_double(PyObject* obj, const char* op, int idx) {
    // A missing argument reaches the unpackers as a null slot; the type
    // probes below would dereference it.
    if (obj == nullptr) {
        throw std::invalid_argument("missing required argument");
    }
    double v = PyFloat_AsDouble(obj);
    if (v == -1.0 && PyErr_Occurred()) {
        PyErr_Clear();
        cast_error(obj, "a float");
    }
    return v;
}

}  // namespace

namespace {

// Pure CPython PyTypeObject of tensorplay._C.TensorBase, populated directly
// when tpx_py_create_tensor_type runs.  Every Tensor instance is a TPVariable
// with Tensor embedded inline right after PyObject_HEAD.
PyTypeObject* g_tensor_type = nullptr;
PyTypeObject* g_storage_type = nullptr;

static_assert(sizeof(Tensor) == sizeof(void*),
              "Tensor must be a single intrusive_ptr handle");
static_assert(sizeof(TPVariable) == sizeof(PyObject) + 3 * sizeof(void*),
              "TPVariable layout must stay compact");
static_assert(sizeof(Storage) == sizeof(void*),
              "Storage must be a single intrusive_ptr handle");
static_assert(sizeof(TPStorage) == sizeof(PyObject) + 2 * sizeof(void*),
              "TPStorage layout must stay compact");

extern "C" Py_hash_t tp_variable_hash(PyObject* self) noexcept {
    Py_hash_t h = reinterpret_cast<Py_hash_t>(self);
    return h == -1 ? -2 : h;
}

inline void enable_try_incref(PyObject* obj) noexcept {
#if PY_VERSION_HEX >= 0x030E00A5
    PyUnstable_EnableTryIncRef(obj);
#elif defined(Py_GIL_DISABLED)
    (void)obj;
#else
    (void)obj;
#endif
}

inline bool try_incref_pyobj(PyObject* obj) noexcept {
#if PY_VERSION_HEX >= 0x030E00A5
    return PyUnstable_TryIncRef(obj) != 0;
#elif defined(Py_GIL_DISABLED)
    return _Py_TryIncref(obj) != 0;
#else
    if (Py_REFCNT(obj) > 0) {
        Py_INCREF(obj);
        return true;
    }
    return false;
#endif
}

void pyobj_hook_incref(void* raw) noexcept {
    if (raw == nullptr || !interpreter_active()) return;
    PyObject* obj = static_cast<PyObject*>(raw);
    if (PyGILState_Check()) {
        Py_INCREF(obj);
        return;
    }
    PyGILState_STATE gstate = PyGILState_Ensure();
    if (interpreter_active()) {
        Py_INCREF(obj);
    }
    PyGILState_Release(gstate);
}

void pyobj_hook_decref(void* raw) noexcept {
    if (raw == nullptr || !interpreter_active()) return;
    PyObject* obj = static_cast<PyObject*>(raw);
    if (PyGILState_Check()) {
        Py_DECREF(obj);
        return;
    }
    PyGILState_STATE gstate = PyGILState_Ensure();
    if (interpreter_active()) {
        Py_DECREF(obj);
    }
    PyGILState_Release(gstate);
}

bool pyobj_hook_try_incref(const std::atomic<void*>* slot) noexcept {
    if (slot == nullptr || !interpreter_active()) return false;
    if (PyGILState_Check()) {
        void* raw = slot->load(std::memory_order_acquire);
        return raw != nullptr && try_incref_pyobj(static_cast<PyObject*>(raw));
    }
    PyGILState_STATE gstate = PyGILState_Ensure();
    bool ok = false;
    if (interpreter_active()) {
        void* raw = slot->load(std::memory_order_acquire);
        if (raw != nullptr) {
            ok = try_incref_pyobj(static_cast<PyObject*>(raw));
        }
    }
    PyGILState_Release(gstate);
    return ok;
}

size_t pyobj_hook_refcnt(void* raw) noexcept {
    if (raw == nullptr || !interpreter_active()) return 0;
    PyObject* obj = static_cast<PyObject*>(raw);
    if (PyGILState_Check()) {
        return static_cast<size_t>(Py_REFCNT(obj));
    }
    PyGILState_STATE gstate = PyGILState_Ensure();
    size_t count = interpreter_active() ? static_cast<size_t>(Py_REFCNT(obj)) : 0;
    PyGILState_Release(gstate);
    return count;
}

}  // namespace

PyObject* tpx_py_create_tensor_type(
    PyObject* module,
    newfunc tp_new,
    initproc tp_init,
    traverseproc tp_traverse,
    inquiry tp_clear,
    destructor tp_dealloc) {
    static PyMemberDef members[] = {
        {const_cast<char*>("__weaklistoffset__"), T_PYSSIZET,
         static_cast<Py_ssize_t>(offsetof(TPVariable, weakreflist)), READONLY,
         nullptr},
        {const_cast<char*>("__dictoffset__"), T_PYSSIZET,
         static_cast<Py_ssize_t>(offsetof(TPVariable, dict)), READONLY,
         nullptr},
        {nullptr, 0, 0, 0, nullptr},
    };
    static PyGetSetDef getset[] = {
        {const_cast<char*>("__dict__"), PyObject_GenericGetDict,
         PyObject_GenericSetDict, nullptr, nullptr},
        {nullptr, nullptr, nullptr, nullptr, nullptr},
    };
    PyType_Slot slots[] = {
        {Py_tp_new, reinterpret_cast<void*>(tp_new)},
        {Py_tp_init, reinterpret_cast<void*>(tp_init)},
        {Py_tp_traverse, reinterpret_cast<void*>(tp_traverse)},
        {Py_tp_clear, reinterpret_cast<void*>(tp_clear)},
        {Py_tp_dealloc, reinterpret_cast<void*>(tp_dealloc)},
        {Py_tp_hash, reinterpret_cast<void*>(tp_variable_hash)},
        {Py_tp_members, members},
        {Py_tp_getset, getset},
        {0, nullptr},
    };
    PyType_Spec spec{};
    spec.name = "tensorplay._C.TensorBase";
    spec.basicsize = static_cast<int>(sizeof(TPVariable));
    spec.itemsize = 0;
    spec.flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_GC;
    spec.slots = slots;

    PyObject* type_obj = PyType_FromSpec(&spec);
    if (type_obj == nullptr) return nullptr;

    g_tensor_type = reinterpret_cast<PyTypeObject*>(type_obj);
    PyObjectHooks hooks{};
    hooks.incref = &pyobj_hook_incref;
    hooks.decref = &pyobj_hook_decref;
    hooks.try_incref = &pyobj_hook_try_incref;
    hooks.refcnt = &pyobj_hook_refcnt;
    register_pyobject_hooks(hooks);

    if (module != nullptr) {
        PyObject* mod_name = PyUnicode_FromString("tensorplay._C");
        if (mod_name == nullptr) {
            Py_DECREF(type_obj);
            return nullptr;
        }
        int set_rc = PyObject_SetAttrString(type_obj, "__module__", mod_name);
        Py_DECREF(mod_name);
        if (set_rc != 0) {
            Py_DECREF(type_obj);
            return nullptr;
        }
        Py_INCREF(type_obj);
        if (PyModule_AddObject(module, "TensorBase", type_obj) != 0) {
            Py_DECREF(type_obj);
            Py_DECREF(type_obj);
            return nullptr;
        }
    }
    return type_obj;
}

PyTypeObject* tpx_py_tensor_type() noexcept {
    return g_tensor_type;
}

bool tpx_py_is_tensor(PyObject* obj) noexcept {
    return obj != nullptr && g_tensor_type != nullptr &&
           PyObject_TypeCheck(obj, g_tensor_type) != 0;
}

Tensor* tpx_py_tensor_ptr(PyObject* obj) noexcept {
    if (obj != nullptr && g_tensor_type != nullptr &&
        PyObject_TypeCheck(obj, g_tensor_type) != 0) {
        return &reinterpret_cast<TPVariable*>(obj)->cdata;
    }
    return nullptr;
}

Tensor tpx_py_tensor(PyObject* obj) { return as_tensor(obj, "op", 0); }

const Tensor& tpx_py_tensor_cref(PyObject* obj) {
    // Generated entry points run the absent-argument checks after the
    // per-slot aliases are taken, so a missing tensor can reach this
    // extractor as a null slot; answer with a python-visible error instead
    // of dereferencing it.
    if (obj == nullptr) {
        throw std::invalid_argument("missing required tensor argument");
    }
    if (g_tensor_type != nullptr && PyObject_TypeCheck(obj, g_tensor_type)) {
        return reinterpret_cast<const TPVariable*>(obj)->cdata;
    }
    cast_error(obj, "a Tensor");
}

Tensor& tpx_py_tensor_mref(PyObject* obj) {
    if (obj == nullptr) {
        throw std::invalid_argument("missing required tensor argument");
    }
    if (g_tensor_type != nullptr && PyObject_TypeCheck(obj, g_tensor_type)) {
        return reinterpret_cast<TPVariable*>(obj)->cdata;
    }
    cast_error(obj, "a Tensor");
}

Scalar tpx_py_scalar(PyObject* obj) { return as_scalar(obj, "op", 0); }
std::optional<Tensor> tpx_py_opt_tensor(PyObject* obj) {
    if (obj == Py_None) return std::nullopt;
    return as_tensor(obj, "op", 0);
}
int64_t tpx_py_int64(PyObject* obj) { return as_int(obj, "op", 0); }
double tpx_py_double(PyObject* obj) { return as_double(obj, "op", 0); }
bool tpx_py_bool(PyObject* obj) {
    // A missing argument reaches the unpackers as a null slot; the type
    // probe below would dereference it.
    if (obj == nullptr) {
        throw std::invalid_argument("missing required argument");
    }
    // Only real bools are accepted by this conversion.  Truthiness of
    // arbitrary objects would silently change the call contract.
    if (PyBool_Check(obj)) return obj == Py_True;
    cast_error(obj, "a bool");
}
std::optional<int64_t> tpx_py_opt_int64(PyObject* obj) {
    if (obj == Py_None) return std::nullopt;
    return as_int(obj, "op", 0);
}
std::optional<double> tpx_py_opt_double(PyObject* obj) {
    if (obj == Py_None) return std::nullopt;
    return as_double(obj, "op", 0);
}
std::optional<bool> tpx_py_opt_bool(PyObject* obj) {
    if (obj == Py_None) return std::nullopt;
    return tpx_py_bool(obj);
}
std::optional<Scalar> tpx_py_opt_scalar(PyObject* obj) {
    if (obj == Py_None) return std::nullopt;
    return as_scalar(obj, "op", 0);
}
Generator tpx_py_generator(PyObject* obj) {
    try {
        return py::cast<Generator>(py::reinterpret_borrow<py::object>(obj));
    } catch (const py::cast_error&) {
        cast_error(obj, "a Generator");
    }
}
std::optional<Generator> tpx_py_opt_generator(PyObject* obj) {
    if (obj == Py_None) return std::nullopt;
    return tpx_py_generator(obj);
}
Storage tpx_py_storage(PyObject* obj) {
    if (obj != nullptr && g_storage_type != nullptr &&
        PyObject_TypeCheck(obj, g_storage_type) != 0) {
        return reinterpret_cast<const TPStorage*>(obj)->cdata;
    }
    cast_error(obj, "a Storage");
}
Device tpx_device_from_string(const std::string& text) {
    Device device(text);
    // The C++ parser names the first slot for an unindexed accelerator; user
    // code instead means "the device this thread is using". Keep the -1
    // marker the bare DeviceType path already produces and let the runtime
    // resolve it where storage is allocated or a transfer targets it.
    if (device.is_cuda() && text.find(':') == std::string::npos) {
        return Device(DeviceType::CUDA, -1);
    }
    return device;
}

Device tpx_py_device(PyObject* obj) {
    // A missing argument reaches the unpackers as a null slot; the type
    // probe below would dereference it.
    if (obj == nullptr) {
        throw std::invalid_argument("missing required argument");
    }
    if (PyUnicode_Check(obj)) {
        const char* text = PyUnicode_AsUTF8(obj);
        if (text == nullptr) {
            PyErr_Clear();
            throw std::invalid_argument("expected a Device or device string");
        }
        return tpx_device_from_string(text);
    }
    try {
        return py::cast<Device>(py::reinterpret_borrow<py::object>(obj));
    } catch (const py::cast_error&) {
        cast_error(obj, "a Device");
    }
}
std::optional<Device> tpx_py_opt_device(PyObject* obj) {
    if (obj == Py_None) return std::nullopt;
    return tpx_py_device(obj);
}
std::vector<int64_t> tpx_py_intlist(PyObject* obj) {
    // A missing argument reaches the unpackers as a null slot; the type
    // probes below would dereference it.
    if (obj == nullptr) {
        throw std::invalid_argument("missing required argument");
    }
    std::vector<int64_t> r;
    if (PyLong_Check(obj)) { r.push_back(as_int(obj, "op", 0)); return r; }
    PyObject* seq = PySequence_Fast(obj, "expected a sequence of integers");
    if (!seq) { PyErr_Clear(); throw std::invalid_argument("expected a sequence of integers"); }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    r.reserve(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        r.push_back(as_int(PySequence_Fast_GET_ITEM(seq, i), "op", static_cast<int>(i)));
    }
    Py_DECREF(seq);
    return r;
}
std::vector<double> tpx_py_doublelist(PyObject* obj) {
    // A missing argument reaches the unpackers as a null slot; the type
    // probes below would dereference it.
    if (obj == nullptr) {
        throw std::invalid_argument("missing required argument");
    }
    std::vector<double> r;
    if (PyFloat_Check(obj)) { r.push_back(as_double(obj, "op", 0)); return r; }
    if (PyLong_Check(obj)) { r.push_back(as_double(obj, "op", 0)); return r; }
    PyObject* seq = PySequence_Fast(obj, "expected a sequence of numbers");
    if (!seq) { PyErr_Clear(); throw std::invalid_argument("expected a sequence of numbers"); }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    r.reserve(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        r.push_back(as_double(PySequence_Fast_GET_ITEM(seq, i), "op", static_cast<int>(i)));
    }
    Py_DECREF(seq);
    return r;
}
std::vector<bool> tpx_py_boollist(PyObject* obj) {
    // A missing argument reaches the unpackers as a null slot; the type
    // probes below would dereference it.
    if (obj == nullptr) {
        throw std::invalid_argument("missing required argument");
    }
    std::vector<bool> r;
    if (PyBool_Check(obj)) { r.push_back(obj == Py_True); return r; }
    PyObject* seq = PySequence_Fast(obj, "expected a sequence of bools");
    if (!seq) { PyErr_Clear(); throw std::invalid_argument("expected a sequence of bools"); }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    r.reserve(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PySequence_Fast_GET_ITEM(seq, i);
        const int truth = PyObject_IsTrue(item);
        if (truth < 0) {
            Py_DECREF(seq);
            PyErr_Clear();
            throw std::invalid_argument("expected a sequence of bools");
        }
        r.push_back(truth != 0);
    }
    Py_DECREF(seq);
    return r;
}
std::string tpx_py_string(PyObject* obj) {
    // A missing argument reaches the unpackers as a null slot; the type
    // probe below would dereference it.
    if (obj == nullptr) {
        throw std::invalid_argument("missing required argument");
    }
    const char* s = PyUnicode_AsUTF8(obj);
    if (!s) { PyErr_Clear(); throw std::invalid_argument("expected a string"); }
    return std::string(s);
}
std::optional<std::string> tpx_py_opt_string(PyObject* obj) {
    if (obj == Py_None) return std::nullopt;
    return tpx_py_string(obj);
}
std::optional<std::vector<int64_t>> tpx_py_opt_intlist(PyObject* obj) {
    if (obj == Py_None) return std::nullopt;
    return tpx_py_intlist(obj);
}
std::optional<std::vector<double>> tpx_py_opt_doublelist(PyObject* obj) {
    if (obj == Py_None) return std::nullopt;
    return tpx_py_doublelist(obj);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

namespace {

[[noreturn]] void arg_type_error(const char* op_name, const char* name,
                                 int index, const char* want, PyObject* obj) {
    std::string msg = std::string(op_name) + "(): argument '" + (name ? name : "?")
                      + "'";
    // Report a position only for arguments that can be passed positionally;
    // keyword-only arguments get the bare form.
    if (index >= 0) {
        msg += " (position " + std::to_string(index + 1) + ")";
    }
    msg += std::string(" must be ") + want + ", not "
           + (obj ? Py_TYPE(obj)->tp_name : "NoneType");
    throw std::invalid_argument(msg);
}

bool obj_is_tensor(PyObject* obj) {
    return is_tensor_object(obj);
}

bool obj_is_storage(PyObject* obj) {
    return obj != nullptr && g_storage_type != nullptr &&
           PyObject_TypeCheck(obj, g_storage_type) != 0;
}

bool seq_item_is_number(PyObject* o) {
    // Python numbers plus the registered tensorplay.Scalar wrapper, which
    // generated wrappers (e.g. addmm's beta/alpha) pass through directly.
    // Complex numbers are part of the Number category, and numpy scalars
    // reach the same slots through the module's scalar hierarchy.
    if (PyIndex_Check(o) || PyFloat_Check(o) || PyComplex_Check(o)) return true;
    switch (numpy_scalar_kind(o)) {
        case NumpyScalarKind::None: break;
        default: return true;
    }
    try {
        return py::isinstance<tensorplay::Scalar>(py::handle(o));
    } catch (...) {
        return false;
    }
}

// For INT_LIST / FLOAT_LIST, a bare scalar folds to a singleton list;
// otherwise tuple/list and tensorplay._C.Size containers are accepted.
bool check_list(PyObject* obj, bool integral) {
    // A tensor is not a list of numbers: it would be walked element by
    // element, and each element read back from the device one round trip at a
    // time.  A schema that wants a tensor spells the parameter as `Tensor`,
    // which the overload above it already covers.
    if (obj_is_tensor(obj)) return false;
    bool single = integral ? PyIndex_Check(obj) != 0 : seq_item_is_number(obj);
    if (single) return true;
    if (!PySequence_Check(obj)) return false;
    PyObject* seq = PySequence_Fast(obj, nullptr);
    if (!seq) { PyErr_Clear(); return false; }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    bool ok = true;
    for (Py_ssize_t i = 0; i < n && ok; ++i) {
        PyObject* it = PySequence_Fast_GET_ITEM(seq, i);
        ok = integral ? PyIndex_Check(it) != 0 : seq_item_is_number(it);
    }
    Py_DECREF(seq);
    return ok;
}

const char* kind_want(unsigned char k) {
    switch (static_cast<tpx_py_type_kind>(k & ~TPK_OPTIONAL)) {
        case TPK_TENSOR:     return "Tensor";
        case TPK_NUMBER:     return "Number";
        case TPK_INT:        return "int";
        case TPK_FLOAT:      return "float";
        case TPK_BOOL:       return "bool";
        case TPK_STR:        return "str";
        case TPK_DTYPE:      return "dtype";
        case TPK_DEVICE:     return "Device";
        case TPK_INTLIST:    return "int[]";
        case TPK_FLOATLIST:  return "float[]";
        case TPK_TENSORLIST: return "Tensor[]";
        case TPK_SCALARLIST: return "Number[]";
        case TPK_BOOLLIST:   return "bool[]";
        case TPK_TENSORLIST_OPTIONAL: return "Tensor?[]";
        case TPK_GENERATOR:  return "Generator";
        case TPK_STORAGE:    return "Storage";
    }
    return "?";
}

}  // namespace

// Non-throwing kind predicate shared by tpx_py_check_types and the generated
// multi-overload fast probe (tools/codegen/gen_python_c.py): picking the
// right overload by kind avoids throwing/catching std::invalid_argument on
// every scalar-argument call (mul_(1.0) etc.).
bool tpx_py_obj_matches_kind(PyObject* obj, unsigned char kind) {
    if (obj == nullptr) return false;
    if (obj == Py_None) return (kind & TPK_OPTIONAL) != 0;
    switch (static_cast<tpx_py_type_kind>(kind & ~TPK_OPTIONAL)) {
        case TPK_TENSOR:     return obj_is_tensor(obj);
        case TPK_NUMBER:     return seq_item_is_number(obj);
        case TPK_INT:
            // Integral-valued floats are accepted for integer arguments.
            if (PyIndex_Check(obj)) return true;
            return PyFloat_Check(obj) &&
                   std::fmod(PyFloat_AS_DOUBLE(obj), 1.0) == 0;
        case TPK_FLOAT:      return PyFloat_Check(obj) || PyIndex_Check(obj);
        case TPK_BOOL:       return PyBool_Check(obj);
        case TPK_STR:        return PyUnicode_Check(obj);
        case TPK_DTYPE:
        case TPK_DEVICE:     return true;  // enum casters own these
        case TPK_INTLIST:    return check_list(obj, true);
        case TPK_FLOATLIST:  return check_list(obj, false);
        case TPK_TENSORLIST:
            if (!PyTuple_Check(obj) && !PyList_Check(obj)) return false;
            {
                Py_ssize_t m = PyTuple_Check(obj) ? PyTuple_GET_SIZE(obj)
                                                  : PyList_GET_SIZE(obj);
                for (Py_ssize_t j = 0; j < m; ++j) {
                    PyObject* el = PyTuple_Check(obj)
                                       ? PyTuple_GET_ITEM(obj, j)
                                       : PyList_GET_ITEM(obj, j);
                    if (!obj_is_tensor(el)) return false;
                }
                return true;
            }
        case TPK_TENSORLIST_OPTIONAL:
            if (!PyTuple_Check(obj) && !PyList_Check(obj)) return false;
            {
                Py_ssize_t m = PyTuple_Check(obj) ? PyTuple_GET_SIZE(obj)
                                                  : PyList_GET_SIZE(obj);
                for (Py_ssize_t j = 0; j < m; ++j) {
                    PyObject* el = PyTuple_Check(obj)
                                       ? PyTuple_GET_ITEM(obj, j)
                                       : PyList_GET_ITEM(obj, j);
                    if (el != Py_None && !obj_is_tensor(el)) return false;
                }
                return true;
            }
        case TPK_SCALARLIST: return check_list(obj, false);
        case TPK_BOOLLIST:
            if (PyBool_Check(obj)) return true;
            return PyTuple_Check(obj) || PyList_Check(obj);
        case TPK_GENERATOR:
            try {
                return py::isinstance<Generator>(py::handle(obj));
            } catch (...) {
                return false;
            }
        case TPK_STORAGE:    return obj_is_storage(obj);
    }
    return false;
}

bool tpx_py_obj_is_number(PyObject* obj) {
    return obj != nullptr && seq_item_is_number(obj);
}

void tpx_py_check_types(PyObject* const* slots, Py_ssize_t n,
                        const char* op_name, const char* const* names,
                        const unsigned char* kinds, int max_pos) {
    auto fail = [&](int i, PyObject* obj) {
        unsigned char k = kinds[i];
        int pos = (i < max_pos) ? i : -1;
        arg_type_error(op_name, names[i], pos, kind_want(k), obj);
    };
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* obj = slots[i];
        if (obj == nullptr || obj == Py_None) continue;  // absent/optional-None
        if (!tpx_py_obj_matches_kind(obj, kinds[i])) fail(static_cast<int>(i), obj);
    }
}


// Only tuple/list containers qualify; each element must be a Tensor wrapper.
// Element errors stay std::invalid_argument so multi-overload dispatch can
// fall through to the next candidate signature.
std::vector<Tensor> tpx_py_tensorlist(PyObject* obj) {
    // A missing argument reaches the unpackers as a null slot; the type
    // probes below would dereference it.
    if (obj == nullptr) {
        throw std::invalid_argument("missing required argument");
    }
    std::vector<Tensor> r;
    if (!PyTuple_Check(obj) && !PyList_Check(obj)) {
        throw std::invalid_argument("expected a sequence of tensors");
    }
    Py_ssize_t n = PyTuple_Check(obj) ? PyTuple_GET_SIZE(obj)
                                      : PyList_GET_SIZE(obj);
    r.reserve(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyTuple_Check(obj) ? PyTuple_GET_ITEM(obj, i)
                                            : PyList_GET_ITEM(obj, i);
        try {
            r.push_back(tpx_py_tensor_cref(item));
        } catch (const std::invalid_argument&) {
            throw std::invalid_argument(std::string("expected Tensor as element ") +
                                        std::to_string(i) + ", but got " +
                                        Py_TYPE(item)->tp_name);
        }
    }
    return r;
}
std::vector<std::optional<Tensor>> tpx_py_opt_tensorlist(PyObject* obj) {
    std::vector<std::optional<Tensor>> r;
    if (!PyTuple_Check(obj) && !PyList_Check(obj)) {
        throw std::invalid_argument("expected a sequence of tensors or None");
    }
    Py_ssize_t n = PyTuple_Check(obj) ? PyTuple_GET_SIZE(obj)
                                      : PyList_GET_SIZE(obj);
    r.reserve(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyTuple_Check(obj) ? PyTuple_GET_ITEM(obj, i)
                                            : PyList_GET_ITEM(obj, i);
        if (item == Py_None) {
            r.emplace_back(std::nullopt);
            continue;
        }
        try {
            r.emplace_back(tpx_py_tensor_cref(item));
        } catch (const std::invalid_argument&) {
            throw std::invalid_argument(
                std::string("expected Tensor or None as element ") +
                std::to_string(i) + ", but got " + Py_TYPE(item)->tp_name);
        }
    }
    return r;
}
std::vector<Scalar> tpx_py_scalarlist(PyObject* obj) {
    std::vector<Scalar> r;
    if (!PyTuple_Check(obj) && !PyList_Check(obj)) {
        throw std::invalid_argument("expected a sequence of scalars");
    }
    Py_ssize_t n = PyTuple_Check(obj) ? PyTuple_GET_SIZE(obj)
                                      : PyList_GET_SIZE(obj);
    r.reserve(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyTuple_Check(obj) ? PyTuple_GET_ITEM(obj, i)
                                            : PyList_GET_ITEM(obj, i);
        r.push_back(tpx_py_scalar(item));
    }
    return r;
}
DType tpx_py_dtype(PyObject* obj) {
    // `dtype=None` spells "keep the input dtype" (the schema's Undefined
    // default), matching the lenient spelling the python API accepts.
    if (obj == Py_None) return DType::Undefined;
    return as_dtype(obj, "op", 0);
}
std::optional<DType> tpx_py_opt_dtype(PyObject* obj) {
    if (obj == Py_None) return std::nullopt;
    return as_dtype(obj, "op", 0);
}

// ---------------------------------------------------------------------------
// packing
// ---------------------------------------------------------------------------

namespace {

// Direct TPVariable allocation: tp_alloc zeroes dict/weakreflist and tracks
// the object with CPython GC, then Tensor is placement-constructed inline.
PyObject* fast_new_tensor_wrapper(Tensor t, PyTypeObject* type) {
    PyTypeObject* target_type = type != nullptr ? type : g_tensor_type;
    if (target_type == nullptr) {
        PyErr_SetString(PyExc_RuntimeError, "TensorBase type is not initialized");
        return nullptr;
    }
    PyObject* obj = target_type->tp_alloc(target_type, 0);
    if (obj == nullptr) return nullptr;
    auto* var = reinterpret_cast<TPVariable*>(obj);
    ::new (&var->cdata) Tensor(std::move(t));
    return obj;
}

void attach_wrapper_to_impl(PyObject* obj, const TensorImpl* impl) noexcept {
    if (obj == nullptr || impl == nullptr) return;
    enable_try_incref(obj);
    if (impl->pyobj_slot() != nullptr) return;

    // Fast path: sole strong and weak owner with no wrapper yet.
    if (!impl->has_pyobject_preserved() &&
        impl->try_mark_pyobject_sole_owner()) {
        // Store the slot before releasing any copy of the impl to other
        // threads (sole owner means no concurrent reader can exist here).
        impl->set_pyobj_slot_relaxed(obj);
        return;
    }

    // Slow path: publish the wrapper pointer atomically before marking
    // kHasPyObj so concurrent readers observing kHasPyObj see a valid pointer.
    void* expected = nullptr;
    if (!impl->cas_pyobj_slot(expected, obj)) {
        return;
    }
    impl->mark_pyobject_preserved(
        [obj]() noexcept { Py_INCREF(obj); },
        [obj]() noexcept { Py_DECREF(obj); });
}

template <typename TensorRef>
PyObject* wrap_tensor_impl(TensorRef&& t, PyTypeObject* desired_type) {
    const TensorImpl* impl = t.unsafeGetTensorImpl().get();
    if (impl == nullptr) {
        return fast_new_tensor_wrapper(Tensor(), desired_type);
    }

    if (PyObject* existing = static_cast<PyObject*>(impl->pyobj_slot())) {
        if (try_incref_pyobj(existing)) {
            if (desired_type != nullptr &&
                !PyObject_TypeCheck(existing, desired_type)) {
                Py_DECREF(existing);
                PyErr_Format(
                    PyExc_RuntimeError,
                    "Creating a Tensor subclass %.200s, but the underlying "
                    "TensorImpl is already associated with an object of type %.200s",
                    desired_type->tp_name, Py_TYPE(existing)->tp_name);
                return nullptr;
            }
            return existing;
        }
        impl->clear_pyobj_slot_if(existing);
    }

    PyObject* obj = fast_new_tensor_wrapper(
        std::forward<TensorRef>(t), desired_type);
    if (obj == nullptr) return nullptr;

    enable_try_incref(obj);

    // Fast path: sole owner (common for rvalue returns and newly created views).
    if (!impl->has_pyobject_preserved() &&
        impl->try_mark_pyobject_sole_owner()) {
        impl->set_pyobj_slot_relaxed(obj);
        return obj;
    }

    // Slow path: atomically publish our wrapper; if another thread won the
    // race, discard ours and return a new reference to the winner.
    void* expected = nullptr;
    if (!impl->cas_pyobj_slot(expected, obj)) {
        PyObject* winner = static_cast<PyObject*>(expected);
        if (winner != nullptr && try_incref_pyobj(winner)) {
            Py_DECREF(obj);
            if (desired_type != nullptr &&
                !PyObject_TypeCheck(winner, desired_type)) {
                Py_DECREF(winner);
                PyErr_Format(
                    PyExc_RuntimeError,
                    "Creating a Tensor subclass %.200s, but the underlying "
                    "TensorImpl is already associated with an object of type %.200s",
                    desired_type->tp_name, Py_TYPE(winner)->tp_name);
                return nullptr;
            }
            return winner;
        }
        // Winner was concurrently deallocated; try claiming once more.
        if (!impl->cas_pyobj_slot(expected, obj)) {
            return obj;
        }
    }

    impl->mark_pyobject_preserved(
        [obj]() noexcept { Py_INCREF(obj); },
        [obj]() noexcept { Py_DECREF(obj); });
    return obj;
}

}  // namespace

PyObject* tpx_py_wrap(const Tensor& t) {
    return wrap_tensor_impl(t, nullptr);
}

PyObject* tpx_py_wrap(Tensor&& t) {
    return wrap_tensor_impl(std::move(t), nullptr);
}

PyObject* tpx_py_wrap_with_type(Tensor t, PyTypeObject* desired_type) {
    return wrap_tensor_impl(std::move(t), desired_type);
}

void tpx_py_attach_preserved(PyObject* self_obj, const Tensor& t) {
    if (self_obj == nullptr || !t.defined()) return;
    attach_wrapper_to_impl(self_obj, t.unsafeGetTensorImpl().get());
}

void tpx_py_dealloc_tensor(PyObject* self) {
    PyTypeObject* tp = Py_TYPE(self);
    if (PyType_HasFeature(tp, Py_TPFLAGS_HAVE_GC) != 0) {
        PyObject_GC_UnTrack(self);
    }
    auto* var = reinterpret_cast<TPVariable*>(self);
    if (var->weakreflist != nullptr) {
        PyObject_ClearWeakRefs(self);
    }
    if (var->cdata.defined()) {
        var->cdata.unsafeGetTensorImpl()->clear_pyobj_slot_if(self);
    }
    {
        Tensor dead = std::move(var->cdata);
        var->cdata.~Tensor();
        dead = Tensor();
    }
    Py_CLEAR(var->dict);
    tp->tp_free(self);
    Py_DECREF(tp);
}

void tpx_py_swap_tensor_impl(PyObject* first_obj, PyObject* second_obj) {
    Tensor& first = tpx_py_tensor_mref(first_obj);
    Tensor& second = tpx_py_tensor_mref(second_obj);
    if (!first.defined() || !second.defined()) {
        if (first.defined()) {
            first.unsafeGetTensorImpl()->clear_pyobj_slot_if(first_obj);
        }
        if (second.defined()) {
            second.unsafeGetTensorImpl()->clear_pyobj_slot_if(second_obj);
        }
        first.swap_impl(second);
        if (first.defined()) tpx_py_attach_preserved(first_obj, first);
        if (second.defined()) tpx_py_attach_preserved(second_obj, second);
        return;
    }
    if (first.unsafeGetTensorImpl().get() == second.unsafeGetTensorImpl().get()) {
        return;
    }

    tpx_py_attach_preserved(first_obj, first);
    tpx_py_attach_preserved(second_obj, second);

    TP_CHECK(first.unsafeGetTensorImpl().weak_use_count() == 1,
             "Expected no C++ weakrefs to first tensor during swap, got ",
             first.unsafeGetTensorImpl().weak_use_count() - 1);
    TP_CHECK(second.unsafeGetTensorImpl().weak_use_count() == 1,
             "Expected no C++ weakrefs to second tensor during swap, got ",
             second.unsafeGetTensorImpl().weak_use_count() - 1);

    // Local copies keep both impls at refcount >= 2 while their wrapper slots
    // are exchanged so wrapper refcounts balance automatically on scope exit.
    Tensor tmp_a = first;
    Tensor tmp_b = second;

    first = tmp_b;
    second = tmp_a;

    if (first.unsafeGetTensorImpl()->pyobj_slot() == second_obj) {
        first.unsafeGetTensorImpl()->set_pyobj_slot(first_obj);
    }
    if (second.unsafeGetTensorImpl()->pyobj_slot() == first_obj) {
        second.unsafeGetTensorImpl()->set_pyobj_slot(second_obj);
    }
}

namespace {

// List/tuple tensor returns share the same O(1) wrapper preservation path.
PyObject* wrap_unregistered(const Tensor& t) {
    return tpx_py_wrap(t);
}

}  // namespace

// Scalar results cross into Python as native numbers (bool/int/float/
// complex, with a UInt64 widening for values outside the int64 range);
// callers never see a boxed Scalar wrapper.
PyObject* tpx_py_wrap_scalar(const Scalar& s) {
    if (s.isBoolean()) return PyBool_FromLong(s.to<bool>());
    if (s.isComplex()) {
        const auto c = s.to<std::complex<double>>();
        return PyComplex_FromDoubles(c.real(), c.imag());
    }
    if (s.dtype() == DType::UInt64) {
        return PyLong_FromUnsignedLongLong(
            static_cast<unsigned long long>(s.to<uint64_t>()));
    }
    if (s.isFloatingPoint()) return PyFloat_FromDouble(s.to<double>());
    return PyLong_FromLongLong(s.to<int64_t>());
}
PyObject* tpx_py_wrap_optional_scalar(const std::optional<Scalar>& s) {
    if (!s.has_value()) {
        Py_RETURN_NONE;
    }
    return tpx_py_wrap_scalar(*s);
}
// A symbolic value that already knows its number goes back as that number:
// only one still waiting on a symbol needs the symbolic wrapper, and handing
// out a wrapper for a known size would make every caller that does
// arithmetic or `isinstance(n, int)` on it see a different type than the one
// `Tensor.size()` gives for the same value.
PyObject* tpx_py_wrap_symint(const SymInt& value) {
    if (const auto concrete = value.maybe_as_int()) {
        return PyLong_FromLongLong(*concrete);
    }
    return py::cast(value).release().ptr();
}
PyObject* tpx_py_wrap_symbool(const SymBool& value) {
    if (const auto concrete = value.maybe_as_bool()) {
        return PyBool_FromLong(*concrete);
    }
    return py::cast(value).release().ptr();
}
PyObject* tpx_py_wrap_symfloat(const SymFloat& value) {
    if (const auto concrete = value.maybe_as_float()) {
        return PyFloat_FromDouble(*concrete);
    }
    return py::cast(value).release().ptr();
}
PyObject* tpx_py_wrap_optional_symint(const std::optional<SymInt>& value) {
    if (!value.has_value()) {
        Py_RETURN_NONE;
    }
    return tpx_py_wrap_symint(*value);
}
PyObject* tpx_py_wrap_optional_symbool(const std::optional<SymBool>& value) {
    if (!value.has_value()) {
        Py_RETURN_NONE;
    }
    return tpx_py_wrap_symbool(*value);
}
PyObject* tpx_py_wrap_optional_symfloat(const std::optional<SymFloat>& value) {
    if (!value.has_value()) {
        Py_RETURN_NONE;
    }
    return tpx_py_wrap_symfloat(*value);
}
namespace {
template <typename T, typename Wrap>
PyObject* wrap_each(const std::vector<T>& values, Wrap wrap) {
    PyObject* list = PyList_New(static_cast<Py_ssize_t>(values.size()));
    if (list == nullptr) return nullptr;
    for (size_t i = 0; i < values.size(); ++i) {
        PyObject* item = wrap(values[i]);
        if (item == nullptr) {
            Py_DECREF(list);
            return nullptr;
        }
        PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
    }
    return list;
}
} // namespace
PyObject* tpx_py_wrap_symintlist(const std::vector<SymInt>& values) {
    return wrap_each(values, tpx_py_wrap_symint);
}
PyObject* tpx_py_wrap_symboollist(const std::vector<SymBool>& values) {
    return wrap_each(values, tpx_py_wrap_symbool);
}
PyObject* tpx_py_wrap_symfloatlist(const std::vector<SymFloat>& values) {
    return wrap_each(values, tpx_py_wrap_symfloat);
}
PyObject* tpx_py_wrap_optional_symintlist(
    const std::optional<std::vector<SymInt>>& values) {
    if (!values.has_value()) {
        Py_RETURN_NONE;
    }
    return tpx_py_wrap_symintlist(*values);
}
PyObject* tpx_py_wrap_optional_symboollist(
    const std::optional<std::vector<SymBool>>& values) {
    if (!values.has_value()) {
        Py_RETURN_NONE;
    }
    return tpx_py_wrap_symboollist(*values);
}
PyObject* tpx_py_wrap_optional_symfloatlist(
    const std::optional<std::vector<SymFloat>>& values) {
    if (!values.has_value()) {
        Py_RETURN_NONE;
    }
    return tpx_py_wrap_symfloatlist(*values);
}
PyObject* tpx_py_wrap_generator(const Generator& g) {
    return py::cast(g).release().ptr();
}

namespace {

PyObject* fast_new_storage_wrapper(Storage s) {
    if (g_storage_type == nullptr) {
        PyErr_SetString(PyExc_RuntimeError, "UntypedStorage type is not initialized");
        return nullptr;
    }
    PyObject* obj = g_storage_type->tp_alloc(g_storage_type, 0);
    if (obj == nullptr) return nullptr;
    auto* st = reinterpret_cast<TPStorage*>(obj);
    ::new (&st->cdata) Storage(std::move(s));
    return obj;
}

void attach_storage_wrapper_to_impl(PyObject* obj, const StorageImpl* impl) noexcept {
    if (obj == nullptr || impl == nullptr) return;
    enable_try_incref(obj);
    if (impl->pyobj_slot() != nullptr) return;

    if (!impl->has_pyobject_preserved() &&
        impl->try_mark_pyobject_sole_owner()) {
        impl->set_pyobj_slot_relaxed(obj);
        return;
    }

    void* expected = nullptr;
    if (!impl->cas_pyobj_slot(expected, obj)) {
        return;
    }
    impl->mark_pyobject_preserved(
        [obj]() noexcept { Py_INCREF(obj); },
        [obj]() noexcept { Py_DECREF(obj); });
}

template <typename StorageRef>
PyObject* wrap_storage_impl(StorageRef&& s) {
    const StorageImpl* impl = s.unsafeGetStorageImpl().get();
    if (impl == nullptr) {
        return fast_new_storage_wrapper(Storage());
    }

    if (PyObject* existing = static_cast<PyObject*>(impl->pyobj_slot())) {
        if (try_incref_pyobj(existing)) {
            return existing;
        }
        impl->clear_pyobj_slot_if(existing);
    }

    PyObject* obj = fast_new_storage_wrapper(std::forward<StorageRef>(s));
    if (obj == nullptr) return nullptr;

    enable_try_incref(obj);

    if (!impl->has_pyobject_preserved() &&
        impl->try_mark_pyobject_sole_owner()) {
        impl->set_pyobj_slot_relaxed(obj);
        return obj;
    }

    void* expected = nullptr;
    if (!impl->cas_pyobj_slot(expected, obj)) {
        PyObject* winner = static_cast<PyObject*>(expected);
        if (winner != nullptr && try_incref_pyobj(winner)) {
            Py_DECREF(obj);
            return winner;
        }
        if (!impl->cas_pyobj_slot(expected, obj)) {
            return obj;
        }
    }

    impl->mark_pyobject_preserved(
        [obj]() noexcept { Py_INCREF(obj); },
        [obj]() noexcept { Py_DECREF(obj); });
    return obj;
}

}  // namespace

PyObject* tpx_py_create_storage_type(
    PyObject* module,
    newfunc tp_new,
    initproc tp_init,
    reprfunc tp_repr,
    lenfunc mp_length,
    inquiry nb_bool,
    PyMethodDef* methods,
    PyGetSetDef* getset) {
    static PyMemberDef members[] = {
        {const_cast<char*>("__weaklistoffset__"), T_PYSSIZET,
         static_cast<Py_ssize_t>(offsetof(TPStorage, weakreflist)), READONLY,
         nullptr},
        {nullptr, 0, 0, 0, nullptr},
    };
    PyType_Slot slots[] = {
        {Py_tp_new, reinterpret_cast<void*>(tp_new)},
        {Py_tp_init, reinterpret_cast<void*>(tp_init)},
        {Py_tp_dealloc, reinterpret_cast<void*>(tpx_py_dealloc_storage)},
        {Py_tp_repr, reinterpret_cast<void*>(tp_repr)},
        {Py_tp_hash, reinterpret_cast<void*>(tp_variable_hash)},
        {Py_mp_length, reinterpret_cast<void*>(mp_length)},
        {Py_nb_bool, reinterpret_cast<void*>(nb_bool)},
        {Py_tp_members, members},
        {Py_tp_methods, methods},
        {Py_tp_getset, getset},
        {0, nullptr},
    };
    PyType_Spec spec{};
    spec.name = "tensorplay._C.UntypedStorage";
    spec.basicsize = static_cast<int>(sizeof(TPStorage));
    spec.itemsize = 0;
    spec.flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
    spec.slots = slots;

    PyObject* type_obj = PyType_FromSpec(&spec);
    if (type_obj == nullptr) return nullptr;

    g_storage_type = reinterpret_cast<PyTypeObject*>(type_obj);

    if (module != nullptr) {
        PyObject* mod_name = PyUnicode_FromString("tensorplay._C");
        if (mod_name == nullptr) {
            Py_DECREF(type_obj);
            return nullptr;
        }
        int set_rc = PyObject_SetAttrString(type_obj, "__module__", mod_name);
        Py_DECREF(mod_name);
        if (set_rc != 0) {
            Py_DECREF(type_obj);
            return nullptr;
        }
        Py_INCREF(type_obj);
        if (PyModule_AddObject(module, "UntypedStorage", type_obj) != 0) {
            Py_DECREF(type_obj);
            Py_DECREF(type_obj);
            return nullptr;
        }
    }
    return type_obj;
}

PyTypeObject* tpx_py_storage_type() noexcept {
    return g_storage_type;
}

bool tpx_py_is_storage(PyObject* obj) noexcept {
    return obj != nullptr && g_storage_type != nullptr &&
           PyObject_TypeCheck(obj, g_storage_type) != 0;
}

Storage* tpx_py_storage_ptr(PyObject* obj) noexcept {
    if (obj != nullptr && g_storage_type != nullptr &&
        PyObject_TypeCheck(obj, g_storage_type) != 0) {
        return &reinterpret_cast<TPStorage*>(obj)->cdata;
    }
    return nullptr;
}

void tpx_py_attach_preserved_storage(PyObject* self_obj, const Storage& storage) {
    if (self_obj == nullptr || !storage.defined()) return;
    attach_storage_wrapper_to_impl(self_obj, storage.unsafeGetStorageImpl().get());
}

void tpx_py_dealloc_storage(PyObject* self) {
    PyTypeObject* tp = Py_TYPE(self);
    auto* st = reinterpret_cast<TPStorage*>(self);
    if (st->weakreflist != nullptr) {
        PyObject_ClearWeakRefs(self);
    }
    if (st->cdata.defined()) {
        st->cdata.unsafeGetStorageImpl()->clear_pyobj_slot_if(self);
    }
    {
        Storage dead = std::move(st->cdata);
        st->cdata.~Storage();
        dead = Storage();
    }
    tp->tp_free(self);
    Py_DECREF(tp);
}

PyObject* tpx_py_wrap_storage(const Storage& storage) {
    return wrap_storage_impl(storage);
}

PyObject* tpx_py_wrap_storage(Storage&& storage) {
    return wrap_storage_impl(std::move(storage));
}
PyObject* tpx_py_wrap_optional_tensor(const std::optional<Tensor>& t) {
    if (!t.has_value()) {
        Py_RETURN_NONE;
    }
    return tpx_py_wrap(*t);
}
PyObject* tpx_py_wrap_optional_generator(const std::optional<Generator>& g) {
    if (!g.has_value()) {
        Py_RETURN_NONE;
    }
    return tpx_py_wrap_generator(*g);
}
PyObject* tpx_py_wrap_optional_int64(const std::optional<int64_t>& v) {
    if (!v.has_value()) {
        Py_RETURN_NONE;
    }
    return PyLong_FromLongLong(*v);
}
PyObject* tpx_py_wrap_optional_double(const std::optional<double>& v) {
    if (!v.has_value()) {
        Py_RETURN_NONE;
    }
    return PyFloat_FromDouble(*v);
}
PyObject* tpx_py_wrap_optional_bool(const std::optional<bool>& v) {
    if (!v.has_value()) {
        Py_RETURN_NONE;
    }
    return PyBool_FromLong(*v);
}
PyObject* tpx_py_wrap_optional_string(const std::optional<std::string>& v) {
    if (!v.has_value()) {
        Py_RETURN_NONE;
    }
    return PyUnicode_FromString(v->c_str());
}
void tpx_py_register_dtype_singletons(
    PyObject* dtype_type,
    const std::pair<DType, PyObject*>* entries,
    size_t count) {
    if (dtype_type != nullptr && PyType_Check(dtype_type)) {
        g_dtype_type = reinterpret_cast<PyTypeObject*>(dtype_type);
    }
    for (size_t i = 0; i < count; ++i) {
        const size_t idx = static_cast<size_t>(entries[i].first);
        PyObject* obj = entries[i].second;
        if (idx < kNumDTypeSingletons && obj != nullptr) {
            Py_INCREF(obj);
            Py_XDECREF(g_dtype_singletons[idx]);
            g_dtype_singletons[idx] = obj;
        }
    }
}

PyObject* tpx_py_wrap_dtype(const DType& dt) {
    const size_t idx = static_cast<size_t>(dt);
    if (idx < kNumDTypeSingletons) {
        PyObject* obj = g_dtype_singletons[idx];
        if (obj != nullptr) {
            Py_INCREF(obj);
            return obj;
        }
    }
    return py::cast(dt).release().ptr();
}

PyObject* tpx_py_wrap_device(const Device& d) {
    const size_t t_idx = static_cast<size_t>(d.type());
    const int64_t dev_idx = d.index();
    if (t_idx < kDeviceTypeCount && dev_idx >= -1 && dev_idx <= kMaxCachedDeviceIndex) {
        PyObject*& slot = g_device_cache[t_idx][static_cast<size_t>(dev_idx + 1)];
        if (slot == nullptr) {
            slot = py::cast(d).release().ptr();
            if (slot == nullptr) return nullptr;
        }
        Py_INCREF(slot);
        return slot;
    }
    return py::cast(d).release().ptr();
}

PyObject* tpx_py_wrap_optional_dtype(const std::optional<DType>& dt) {
    if (!dt.has_value()) {
        Py_RETURN_NONE;
    }
    return tpx_py_wrap_dtype(*dt);
}

PyObject* tpx_py_wrap_optional_device(const std::optional<Device>& d) {
    if (!d.has_value()) {
        Py_RETURN_NONE;
    }
    return tpx_py_wrap_device(*d);
}
PyObject* tpx_py_wrap_tuple(const std::tuple<Tensor, Tensor>& t) {
    PyObject* a = wrap_unregistered(std::get<0>(t));
    PyObject* b = wrap_unregistered(std::get<1>(t));
    PyObject* tup = PyTuple_Pack(2, a, b);
    Py_XDECREF(a); Py_XDECREF(b);
    return tup;
}
PyObject* tpx_py_wrap_tuple3(const std::tuple<Tensor, Tensor, Tensor>& t) {
    PyObject* a = wrap_unregistered(std::get<0>(t));
    PyObject* b = wrap_unregistered(std::get<1>(t));
    PyObject* c = wrap_unregistered(std::get<2>(t));
    PyObject* tup = PyTuple_Pack(3, a, b, c);
    Py_XDECREF(a); Py_XDECREF(b); Py_XDECREF(c);
    return tup;
}
PyObject* tpx_py_wrap_tuple4(
    const std::tuple<Tensor, Tensor, Tensor, Tensor>& t) {
    PyObject* a = wrap_unregistered(std::get<0>(t));
    PyObject* b = wrap_unregistered(std::get<1>(t));
    PyObject* c = wrap_unregistered(std::get<2>(t));
    PyObject* d = wrap_unregistered(std::get<3>(t));
    PyObject* tup = PyTuple_Pack(4, a, b, c, d);
    Py_XDECREF(a); Py_XDECREF(b); Py_XDECREF(c); Py_XDECREF(d);
    return tup;
}
PyObject* tpx_py_wrap_list(const std::vector<Tensor>& v) {
    PyObject* list = PyList_New(static_cast<Py_ssize_t>(v.size()));
    for (size_t i = 0; i < v.size(); ++i) {
        // Steals a reference on success; wrap() gives us a new reference.
        PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), wrap_unregistered(v[i]));
    }
    return list;
}
PyObject* tpx_py_wrap_optional_tensor_list(
    const std::vector<std::optional<Tensor>>& v) {
    PyObject* list = PyList_New(static_cast<Py_ssize_t>(v.size()));
    if (list == nullptr) return nullptr;
    for (size_t i = 0; i < v.size(); ++i) {
        PyObject* item = v[i].has_value() ? tpx_py_wrap(*v[i]) : Py_None;
        if (item == nullptr) {
            Py_DECREF(list);
            return nullptr;
        }
        if (!v[i].has_value()) Py_INCREF(Py_None);
        PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
    }
    return list;
}
PyObject* tpx_py_wrap_intlist(const std::vector<int64_t>& v) {
    return py::cast(v).release().ptr();
}
PyObject* tpx_py_wrap_doublelist(const std::vector<double>& v) {
    return py::cast(v).release().ptr();
}
PyObject* tpx_py_wrap_optional_intlist(
    const std::optional<std::vector<int64_t>>& v) {
    if (!v.has_value()) {
        Py_RETURN_NONE;
    }
    return tpx_py_wrap_intlist(*v);
}
PyObject* tpx_py_wrap_optional_doublelist(
    const std::optional<std::vector<double>>& v) {
    if (!v.has_value()) {
        Py_RETURN_NONE;
    }
    return tpx_py_wrap_doublelist(*v);
}
PyObject* tpx_py_wrap_boollist(const std::vector<bool>& v) {
    return py::cast(v).release().ptr();
}
PyObject* tpx_py_wrap_scalarlist(const std::vector<Scalar>& v) {
    return py::cast(v).release().ptr();
}

void tpx_py_keep_alive(PyObject*) {
    // No-op by construction: p10 views share their base's Storage
    // (shared_ptr) and VariableVersion (shared counter), so the returned
    // alias keeps both alive without an explicit keep-alive edge.  View
    // metadata can be added here when saved-view replay is enabled.
}

long long tpx_tensor_version(PyObject* obj) {
    // Version-counter read straight off the C++ value holder: the steady
    // state guard needs one integer per argument per call, so it must not
    // traverse Python attribute machinery.
    try {
        const Tensor& t = tpx_py_tensor_cref(obj);
        const auto& impl = t.unsafeGetTensorImpl();
        if (!impl) return -1;
        return static_cast<long long>(impl->version());
    } catch (...) {
        PyErr_Clear();
        return -1;
    }
}

int tpx_tensor_requires_grad(PyObject* obj) {
    try {
        const Tensor& t = tpx_py_tensor_cref(obj);
        if (!t.unsafeGetTensorImpl()) return -1;
        return t.requires_grad() ? 1 : 0;
    } catch (...) {
        PyErr_Clear();
        return -1;
    }
}

int tpx_tensor_guard_probe(PyObject* obj, long long* version_out) {
    try {
        const Tensor& t = tpx_py_tensor_cref(obj);
        const auto& impl = t.unsafeGetTensorImpl();
        if (!impl) return -1;
        if (impl->is_inference()) return 1;
        *version_out = static_cast<long long>(impl->version());
        return 0;
    } catch (...) {
        PyErr_Clear();
        return -1;
    }
}

int tpx_tensor_slot_meta(PyObject* obj, TensorSlotMeta* out) {
    // Reads only what a lowering's assumptions are made of: extents, layout,
    // element type, device and the autograd flag.  A fresh tensor carrying the
    // same values runs the same lowering, which is what lets the steady state
    // skip rebuilding a signature in Python for every new batch.
    try {
        const Tensor& t = tpx_py_tensor_cref(obj);
        const auto& impl = t.unsafeGetTensorImpl();
        if (!impl) return 0;
        int64_t rank = impl->dim();
        if (rank < 0 || rank > kTensorSlotMaxRank) return 0;
        out->rank = static_cast<int>(rank);
        auto sizes = impl->sizes();
        auto strides = impl->strides();
        if (static_cast<int64_t>(sizes.size()) != rank ||
            static_cast<int64_t>(strides.size()) != rank) {
            return 0;
        }
        for (int64_t i = 0; i < rank; ++i) {
            out->sizes[i] = static_cast<long long>(sizes[i]);
            out->strides[i] = static_cast<long long>(strides[i]);
        }
        out->dtype = static_cast<int>(t.dtype());
        out->device_type = static_cast<int>(t.device().type());
        out->device_index = static_cast<long long>(t.device().index());
        out->storage_offset = static_cast<long long>(impl->storage_offset());
        out->requires_grad = t.requires_grad() ? 1 : 0;
        return 1;
    } catch (...) {
        PyErr_Clear();
        return 0;
    }
}

PythonError::PythonError() {
#if PY_VERSION_HEX >= 0x030C0000
    value_ = PyErr_GetRaisedException();
#else
    PyErr_Fetch(&type_, &value_, &traceback_);
    PyErr_NormalizeException(&type_, &value_, &traceback_);
    if (value_ != nullptr && traceback_ != nullptr) {
        PyException_SetTraceback(value_, traceback_);
    }
#endif
    if (value_ == nullptr) {
        message_ = "unknown Python error";
        return;
    }
    PyObject* text = PyObject_Str(value_);
    const char* utf8 = text != nullptr ? PyUnicode_AsUTF8(text) : nullptr;
    message_ = std::string(Py_TYPE(value_)->tp_name) + ": " +
               (utf8 != nullptr ? utf8 : "");
    Py_XDECREF(text);
    PyErr_Clear();
}

PythonError::PythonError(const PythonError& other)
    : std::exception(other), message_(other.message_) {
    if (!python_c::interpreter_active()) return;
    PyGILState_STATE gil = PyGILState_Ensure();
    type_ = Py_XNewRef(other.type_);
    value_ = Py_XNewRef(other.value_);
    traceback_ = Py_XNewRef(other.traceback_);
    PyGILState_Release(gil);
}

PythonError::~PythonError() {
    if ((type_ || value_ || traceback_) && python_c::interpreter_active()) {
        PyGILState_STATE gil = PyGILState_Ensure();
        Py_XDECREF(type_);
        Py_XDECREF(value_);
        Py_XDECREF(traceback_);
        PyGILState_Release(gil);
    }
}

void PythonError::restore() const {
    if (value_ == nullptr) {
        PyErr_SetString(PyExc_RuntimeError, message_.c_str());
        return;
    }
#if PY_VERSION_HEX >= 0x030C0000
    PyErr_SetRaisedException(Py_NewRef(value_));
#else
    PyErr_Restore(Py_XNewRef(type_), Py_NewRef(value_), Py_XNewRef(traceback_));
#endif
}

namespace {

// Renders one argument the way error messages quote it: public type names
// only, never internal spellings.
const char* arg_typename(PyObject* obj) {
    if (obj == nullptr || obj == Py_None) return "None";
    if (obj_is_tensor(obj)) return "Tensor";
    if (PyBool_Check(obj)) return "bool";
    if (PyLong_Check(obj)) return "int";
    if (PyFloat_Check(obj)) return "float";
    if (PyComplex_Check(obj)) return "complex";
    if (PyUnicode_Check(obj)) return "str";
    if (PyList_Check(obj)) return "list";
    if (PyTuple_Check(obj)) return "tuple";
    if (PyDict_Check(obj)) return "dict";
    if (py::isinstance<DType>(py::handle(obj))) return "DType";
    if (py::isinstance<Device>(py::handle(obj))) return "Device";
    if (py::isinstance<Scalar>(py::handle(obj))) return "Scalar";
    return Py_TYPE(obj)->tp_name;
}

}  // namespace

std::string tpx_py_args_desc(PyObject* const* args, Py_ssize_t nargs,
                             PyObject* kwnames, PyObject* receiver) {
    // METH_FASTCALL layout: args[0..nargs) are positionals, kwargs values
    // trail behind them keyed by kwnames.
    std::string desc = "(";
    bool first = true;
    auto push = [&](const std::string& text) {
        if (!first) desc += ", ";
        first = false;
        desc += text;
    };
    if (receiver != nullptr) {
        push(arg_typename(receiver));
    }
    for (Py_ssize_t i = 0; i < nargs; ++i) {
        push(arg_typename(args[i]));
    }
    if (kwnames != nullptr && PyTuple_CheckExact(kwnames)) {
        Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
        for (Py_ssize_t i = 0; i < nkw; ++i) {
            PyObject* key = PyTuple_GET_ITEM(kwnames, i);
            const char* text = PyUnicode_AsUTF8(key);
            push(std::string(text ? text : "?") + "="
                 + arg_typename(args[nargs + i]));
        }
    }
    desc += ")";
    return desc;
}

void tpx_py_set_error(const std::exception& e) {
    if (PyErr_Occurred()) return;  // already translated deeper down
    if (const PythonError* python = dynamic_cast<const PythonError*>(&e)) {
        python->restore();
        return;
    }
    // Bridge argument-shape errors read as TypeError, the builtin callers
    // expect for bad arguments.
    if (dynamic_cast<const std::invalid_argument*>(&e)) {
        PyErr_SetString(PyExc_TypeError, e.what());
        return;
    }
    // p10 exception kinds map onto their matching Python types via the same
    // translator the pybind11 path uses (incl. DeviceMismatchError and the
    // TENSORPLAY_SHOW_CPP_STACKTRACES switch) instead of flattening
    // everything to RuntimeError.
    if (const tensorplay::Exception* tp = dynamic_cast<const tensorplay::Exception*>(&e)) {
        std::string msg = tp->msg();
        const char* env_val = std::getenv("TENSORPLAY_SHOW_CPP_STACKTRACES");
        if (env_val && std::string(env_val) == "1" && !tp->stacktrace().empty()) {
            msg += "\n\n" + tp->stacktrace();
        }
        PyErr_SetString(tensorplay::translate_exception(*tp), msg.c_str());
        return;
    }
    PyErr_SetString(PyExc_RuntimeError, e.what());
}

}  // namespace python_c
}  // namespace tensorplay
