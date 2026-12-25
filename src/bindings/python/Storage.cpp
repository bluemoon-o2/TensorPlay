#include "python_bindings.h"
#include "CPythonBridge.h"
#include "Allocator.h"
#include "Storage.h"
#ifdef USE_CUDA
#include "backend/cuda/CUDAIPC.h"
#endif

#include <cstdint>
#include <optional>
#include <string>

namespace {

using tensorplay::python_c::TPStorage;

tensorplay::Storage make_storage(int64_t nbytes,
                                 const std::optional<Device>& device) {
    if (nbytes < 0) {
        TP_THROW(ValueError, "storage size must be non-negative");
    }
    const Device target = device.value_or(Device(DeviceType::CPU));
    return tensorplay::Storage(
        static_cast<size_t>(nbytes),
        tensorplay::getAllocator(target.type()),
        target);
}

extern "C" PyObject* storage_py_new(PyTypeObject* type, PyObject*, PyObject*) {
    PyObject* obj = type->tp_alloc(type, 0);
    if (obj == nullptr) return nullptr;
    auto* st = reinterpret_cast<TPStorage*>(obj);
    ::new (&st->cdata) tensorplay::Storage();
    return obj;
}

extern "C" int storage_py_init(PyObject* self, PyObject* args, PyObject* kwargs) {
    auto* st = reinterpret_cast<TPStorage*>(self);
    const Py_ssize_t nargs = PyTuple_GET_SIZE(args);
    const Py_ssize_t nkw = (kwargs != nullptr) ? PyDict_GET_SIZE(kwargs) : 0;
    if (nargs == 0 && nkw == 0) {
        if (st->cdata.defined()) {
            st->cdata.unsafeGetStorageImpl()->clear_pyobj_slot_if(self);
            st->cdata = tensorplay::Storage();
        }
        return 0;
    }
    static char* kwlist[] = {
        const_cast<char*>("nbytes"),
        const_cast<char*>("device"),
        nullptr,
    };
    long long nbytes = 0;
    PyObject* device_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "|LO:UntypedStorage", kwlist, &nbytes, &device_obj)) {
        return -1;
    }
    try {
        std::optional<Device> device_opt =
            tensorplay::python_c::tpx_py_opt_device(device_obj);
        tensorplay::Storage s = make_storage(static_cast<int64_t>(nbytes), device_opt);
        if (st->cdata.defined()) {
            st->cdata.unsafeGetStorageImpl()->clear_pyobj_slot_if(self);
        }
        st->cdata = std::move(s);
        tensorplay::python_c::tpx_py_attach_preserved_storage(self, st->cdata);
        return 0;
    } catch (py::error_already_set& e) {
        e.restore();
        return -1;
    } catch (const std::exception& e) {
        tensorplay::python_c::tpx_py_set_error(e);
        return -1;
    }
}

extern "C" Py_ssize_t storage_mp_length(PyObject* self) {
    const auto& s = reinterpret_cast<const TPStorage*>(self)->cdata;
    return static_cast<Py_ssize_t>(s.nbytes());
}

extern "C" int storage_nb_bool(PyObject* self) {
    const auto& s = reinterpret_cast<const TPStorage*>(self)->cdata;
    return s.defined() ? 1 : 0;
}

extern "C" PyObject* storage_tp_repr(PyObject* self) {
    try {
        const auto& s = reinterpret_cast<const TPStorage*>(self)->cdata;
        std::string text = "<tensorplay.UntypedStorage device=" +
                           s.device().toString() + " nbytes=" +
                           std::to_string(s.nbytes()) + ">";
        return PyUnicode_FromStringAndSize(
            text.data(), static_cast<Py_ssize_t>(text.size()));
    } catch (const std::exception& e) {
        tensorplay::python_c::tpx_py_set_error(e);
        return nullptr;
    }
}

extern "C" PyObject* storage_nbytes_call(PyObject* self, PyObject*) {
    const auto& s = reinterpret_cast<const TPStorage*>(self)->cdata;
    return PyLong_FromSize_t(s.nbytes());
}

extern "C" PyObject* storage_resizable_call(PyObject* self, PyObject*) {
    const auto& s = reinterpret_cast<const TPStorage*>(self)->cdata;
    if (s.resizable()) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

extern "C" PyObject* storage_data_ptr_call(PyObject* self, PyObject*) {
    const auto& s = reinterpret_cast<const TPStorage*>(self)->cdata;
    return PyLong_FromUnsignedLongLong(reinterpret_cast<uintptr_t>(s.data()));
}

extern "C" PyObject* storage_resize_call(PyObject* self,
                                         PyObject* const* args,
                                         Py_ssize_t nargs,
                                         PyObject* kwnames) {
    try {
        const Py_ssize_t nkw =
            kwnames == nullptr ? 0 : PyTuple_GET_SIZE(kwnames);
        PyObject* nbytes_obj = nullptr;
        if (nargs == 1 && nkw == 0) {
            nbytes_obj = args[0];
        } else if (nargs == 0 && nkw == 1) {
            PyObject* kw = PyTuple_GET_ITEM(kwnames, 0);
            if (PyUnicode_CompareWithASCIIString(kw, "nbytes") != 0) {
                PyErr_Format(PyExc_TypeError,
                             "resize_(): unexpected keyword argument '%U'", kw);
                return nullptr;
            }
            nbytes_obj = args[0];
        } else {
            PyErr_SetString(PyExc_TypeError,
                            "resize_() takes exactly 1 argument (nbytes)");
            return nullptr;
        }
        if (PyIndex_Check(nbytes_obj) == 0) {
            PyErr_SetString(PyExc_TypeError, "resize_(): nbytes must be an integer");
            return nullptr;
        }
        const int64_t nbytes = PyLong_AsLongLong(nbytes_obj);
        if (nbytes == -1 && PyErr_Occurred() != nullptr) return nullptr;
        if (nbytes < 0) {
            TP_THROW(ValueError, "storage size must be non-negative");
        }
        auto& s = reinterpret_cast<TPStorage*>(self)->cdata;
        const bool was_defined = s.defined();
        s.set_nbytes(static_cast<size_t>(nbytes));
        if (!was_defined && s.defined()) {
            tensorplay::python_c::tpx_py_attach_preserved_storage(self, s);
        }
        Py_INCREF(self);
        return self;
    } catch (const std::exception& e) {
        tensorplay::python_c::tpx_py_set_error(e);
        return nullptr;
    }
}

extern "C" PyObject* storage_device_get(PyObject* self, void*) {
    try {
        const auto& s = reinterpret_cast<const TPStorage*>(self)->cdata;
        return tensorplay::python_c::tpx_py_wrap_device(s.device());
    } catch (const std::exception& e) {
        tensorplay::python_c::tpx_py_set_error(e);
        return nullptr;
    }
}

extern "C" PyObject* storage_is_cuda_get(PyObject* self, void*) {
    const auto& s = reinterpret_cast<const TPStorage*>(self)->cdata;
    if (s.device().is_cuda()) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

extern "C" PyObject* storage_cdata_get(PyObject* self, void*) {
    const auto& s = reinterpret_cast<const TPStorage*>(self)->cdata;
    return PyLong_FromUnsignedLongLong(
        reinterpret_cast<uintptr_t>(s.unsafeGetStorageImpl().get()));
}

} // namespace

void init_storage(py::module_& m) {
    m.def("is_storage", [](py::handle obj) {
        return tensorplay::python_c::tpx_py_is_storage(obj.ptr());
    }, "obj"_a);

    static PyMethodDef storage_methods[] = {
        {"size", storage_nbytes_call, METH_NOARGS, "size() -> int"},
        {"nbytes", storage_nbytes_call, METH_NOARGS, "nbytes() -> int"},
        {"resizable", storage_resizable_call, METH_NOARGS, "resizable() -> bool"},
        {"data_ptr", storage_data_ptr_call, METH_NOARGS, "data_ptr() -> int"},
        {"resize_",
         reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(storage_resize_call)),
         METH_FASTCALL | METH_KEYWORDS, "resize_(nbytes) -> UntypedStorage"},
        {nullptr, nullptr, 0, nullptr},
    };
    static PyGetSetDef storage_getset[] = {
        {const_cast<char*>("device"), storage_device_get, nullptr, nullptr, nullptr},
        {const_cast<char*>("is_cuda"), storage_is_cuda_get, nullptr, nullptr, nullptr},
        {const_cast<char*>("_cdata"), storage_cdata_get, nullptr, nullptr, nullptr},
        {nullptr, nullptr, nullptr, nullptr, nullptr},
    };

    PyObject* raw_storage_type = tensorplay::python_c::tpx_py_create_storage_type(
        m.ptr(),
        storage_py_new,
        storage_py_init,
        storage_tp_repr,
        storage_mp_length,
        storage_nb_bool,
        storage_methods,
        storage_getset);
    if (raw_storage_type == nullptr) {
        throw py::error_already_set();
    }
    py::object storage = py::reinterpret_steal<py::object>(raw_storage_type);

#ifdef TP_HAS_CUDA_IPC
    {
        py::cpp_function share_fn(
            &tensorplay::cuda::shareIpcStorage,
            py::name("_share_cuda_"),
            py::is_method(storage),
            "consumers"_a = 1);
        storage.attr("_share_cuda_") = share_fn;

        py::cpp_function open_fn(
            &tensorplay::cuda::openIpcStorage,
            py::name("_new_shared_cuda"),
            py::scope(storage),
            "device"_a, "token"_a,
            py::call_guard<py::gil_scoped_release>());
        storage.attr("_new_shared_cuda") = py::staticmethod(std::move(open_fn));
    }
    auto cuda = m.attr("_cuda").cast<py::module_>();
    cuda.def("ipc_collect", &tensorplay::cuda::collectIpcExports,
             py::call_guard<py::gil_scoped_release>());
    cuda.def("_cancel_ipc_export", &tensorplay::cuda::cancelIpcExport, "token"_a);
    cuda.def("_ipc_signal", &tensorplay::cuda::ipcSignal,
             "pad"_a, "slot"_a, "wait"_a, "timeout_ms"_a);
#endif
}
