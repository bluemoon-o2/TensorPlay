#pragma once

#include <pybind11/pybind11.h>
#include "CPythonBridge.h"

namespace pybind11 {
namespace detail {

// Route every C++ -> Python Tensor conversion through tpx_py_wrap so inline
// wrapper allocation and bidirectional PyObject preservation apply uniformly
// across both the METH_FASTCALL bridge and pybind11-bound methods.
template <>
class type_caster<tensorplay::Tensor>
    : public type_caster_base<tensorplay::Tensor> {
public:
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
                       return_value_policy /*policy*/,
                       handle /*parent*/) {
        if (src == nullptr) {
            return none().release();
        }
        return handle(tensorplay::python_c::tpx_py_wrap(*src));
    }
};

}  // namespace detail
}  // namespace pybind11
