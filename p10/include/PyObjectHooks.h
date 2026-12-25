#pragma once

#include <atomic>
#include <cstddef>
#include "Macros.h"

namespace tensorplay {

// Hooks installed by the Python binding layer so p10 objects (TensorImpl,
// StorageImpl) can maintain wrapper reference counts across C++ <-> Python
// boundaries without linking libpython.
struct P10_API PyObjectHooks {
    void (*incref)(void* pyobj) noexcept = nullptr;
    void (*decref)(void* pyobj) noexcept = nullptr;
    bool (*try_incref)(const std::atomic<void*>* slot) noexcept = nullptr;
    size_t (*refcnt)(void* pyobj) noexcept = nullptr;
};

P10_API void register_pyobject_hooks(const PyObjectHooks& hooks) noexcept;
P10_API const PyObjectHooks& get_pyobject_hooks() noexcept;

} // namespace tensorplay
