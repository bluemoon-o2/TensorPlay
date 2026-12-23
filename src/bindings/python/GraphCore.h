// GraphCore.h -- Internal C++ bridge between GraphCore (GuardEvaluator) and FrameEval (PEP 523).
#pragma once

#include <Python.h>

namespace tensorplay {
namespace graph_core {

struct CGuardEvaluatorObject;

extern PyTypeObject CGuardEvaluatorType;

// Sub-microsecond C++ guard evaluation directly on a PyObject* const* fastlocals / vectorcall array.
bool cguard_check_fast(CGuardEvaluatorObject* self, PyObject* const* args, Py_ssize_t nargs) noexcept;

} // namespace graph_core
} // namespace tensorplay
