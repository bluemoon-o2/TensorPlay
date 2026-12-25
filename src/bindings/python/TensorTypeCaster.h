#pragma once

#include <pybind11/pybind11.h>
#include "CPythonBridge.h"

namespace pybind11 {
namespace detail {

// Zero-copy pybind11 caster bridging the pure CPython TPVariable type and
// pybind11-bound functions/methods.  Inheriting from type_caster_generic with
// a null type_info tells pybind11 that references outlive the caster (no
// temporary value copy) without touching pybind11's global type registry.
template <>
class type_caster<tensorplay::Tensor> : public type_caster_generic {
public:
    static constexpr auto name = const_name("Tensor");

    type_caster() : type_caster_generic(static_cast<const type_info*>(nullptr)) {}

    bool load(handle src, bool /*convert*/) {
        if (!src) return false;
        value = tensorplay::python_c::tpx_py_tensor_ptr(src.ptr());
        return value != nullptr;
    }

    static handle cast(const tensorplay::Tensor& src,
                       return_value_policy /*policy*/,
                       handle /*parent*/) {
        return handle(tensorplay::python_c::tpx_py_wrap(src));
    }

    static handle cast(tensorplay::Tensor&& src,
                       return_value_policy /*policy*/,
                       handle /*parent*/) {
        return handle(tensorplay::python_c::tpx_py_wrap(std::move(src)));
    }

    static handle cast(const tensorplay::Tensor* src,
                       return_value_policy policy,
                       handle /*parent*/) {
        if (src == nullptr) {
            return none().release();
        }
        if (policy == return_value_policy::take_ownership) {
            handle h(tensorplay::python_c::tpx_py_wrap(
                std::move(*const_cast<tensorplay::Tensor*>(src))));
            delete src;
            return h;
        }
        return handle(tensorplay::python_c::tpx_py_wrap(*src));
    }

    operator tensorplay::Tensor*() {
        return static_cast<tensorplay::Tensor*>(value);
    }
    operator tensorplay::Tensor&() {
        if (!value) {
            throw reference_cast_error();
        }
        return *static_cast<tensorplay::Tensor*>(value);
    }

    template <typename T>
    using cast_op_type = detail::cast_op_type<T>;
};

// Zero-copy pybind11 caster bridging the pure CPython TPStorage type and
// pybind11-bound functions (e.g. CUDA IPC helpers).
template <>
class type_caster<tensorplay::Storage> : public type_caster_generic {
public:
    static constexpr auto name = const_name("UntypedStorage");

    type_caster() : type_caster_generic(static_cast<const type_info*>(nullptr)) {}

    bool load(handle src, bool /*convert*/) {
        if (!src) return false;
        value = tensorplay::python_c::tpx_py_storage_ptr(src.ptr());
        return value != nullptr;
    }

    static handle cast(const tensorplay::Storage& src,
                       return_value_policy /*policy*/,
                       handle /*parent*/) {
        return handle(tensorplay::python_c::tpx_py_wrap_storage(src));
    }

    static handle cast(tensorplay::Storage&& src,
                       return_value_policy /*policy*/,
                       handle /*parent*/) {
        return handle(tensorplay::python_c::tpx_py_wrap_storage(std::move(src)));
    }

    static handle cast(const tensorplay::Storage* src,
                       return_value_policy policy,
                       handle /*parent*/) {
        if (src == nullptr) {
            return none().release();
        }
        if (policy == return_value_policy::take_ownership) {
            handle h(tensorplay::python_c::tpx_py_wrap_storage(
                std::move(*const_cast<tensorplay::Storage*>(src))));
            delete src;
            return h;
        }
        return handle(tensorplay::python_c::tpx_py_wrap_storage(*src));
    }

    operator tensorplay::Storage*() {
        return static_cast<tensorplay::Storage*>(value);
    }
    operator tensorplay::Storage&() {
        if (!value) {
            throw reference_cast_error();
        }
        return *static_cast<tensorplay::Storage*>(value);
    }

    template <typename T>
    using cast_op_type = detail::cast_op_type<T>;
};

}  // namespace detail
}  // namespace pybind11
