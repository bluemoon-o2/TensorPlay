// FrameEval.cpp -- Native C++20 PEP 523 Frame Evaluation Engine (tensorplay._C._frame_eval).
//
// Isolated from unity builds so internal CPython frame layout headers stay
// strictly scoped to this translation unit.
//
// Architecture:
//   * Installs a lightweight PEP 523 eval-frame hook via
//     _PyInterpreterState_SetEvalFrameFunc when enabled.
//   * Stores per-PyCodeObject cache entries directly in co_extra
//     (PyUnstable_Code_GetExtra / SetExtra) for O(1) zero-dict lookup.
//   * On cache hit: validates frame->localsplus directly using our 47-ns C++
//     GuardEvaluator (including 1-ns PyDict_Watch global dict version checks),
//     cleanly releases & pops the CPython frame, and invokes the compiled
//     artifact via PyObject_Vectorcall — ZERO Python wrapper frames!
//   * On cache miss: pauses eval_frame via thread-local recursion guard and
//     calls the registered Python compiler callback to capture, split graph
//     breaks, compile, and install a new (GuardEvaluator, artifact) entry.

#include <Python.h>
#if PY_VERSION_HEX >= 0x030B0000
#define Py_BUILD_CORE
#include <internal/pycore_frame.h>
#undef Py_BUILD_CORE
#endif

#include <pybind11/pybind11.h>
#include "Graph.h"
#include "GraphCore.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

namespace py = pybind11;

namespace tensorplay {
namespace frame_eval {

using tensorplay::graph_core::CGuardEvaluatorObject;
using tensorplay::graph_core::CGuardEvaluatorType;
using tensorplay::graph_core::cguard_check_fast;

struct FrameCacheEntry {
    CGuardEvaluatorObject* guard; // strong ref
    PyObject* artifact;           // strong ref
    PyObject* expected_func_ptr;  // non-owning fast identity check (guarded by func_weakref)
    PyObject* func_weakref;       // strong ref to weakref(PyFunctionObject) or nullptr
    uint64_t hits;
};

struct CodeFrameCache {
    std::vector<FrameCacheEntry> entries;
    PyObject* miss_callback = nullptr; // optional per-code miss callback (strong ref)
    int32_t max_entries = 16;
    uint64_t epoch = 0;
    bool skip = false;

    ~CodeFrameCache() {
        clear();
        Py_XDECREF(miss_callback);
    }

    void clear() {
        for (auto& e : entries) {
            Py_XDECREF(e.guard);
            Py_XDECREF(e.artifact);
            Py_XDECREF(e.func_weakref);
        }
        entries.clear();
    }
};

static Py_ssize_t g_code_extra_idx = -1;
static std::atomic<bool> g_hook_installed{false};
static _PyFrameEvalFunction g_prev_eval_frame = nullptr;

// Thread-local state:
//   tl_pause_depth > 0: bypass hook (inside compiler / artifact / capture)
//   tl_active_depth > 0: active eval_frame context on this thread
//   tl_global_cb: optional whole-program capture callback for unmarked user code
static thread_local int tl_pause_depth = 0;
static thread_local int tl_active_depth = 0;
static thread_local PyObject* tl_global_cb = nullptr;

// Telemetry counters
static std::atomic<uint64_t> g_reset_epoch{1};
static std::atomic<uint64_t> g_stat_hits{0};
static std::atomic<uint64_t> g_stat_misses{0};
static std::atomic<uint64_t> g_stat_bypasses{0};

static void code_extra_free(void* ptr) {
    if (!ptr) return;
    // Called while the interpreter holds the GIL during PyCodeObject dealloc.
    delete static_cast<CodeFrameCache*>(ptr);
}

#if PY_VERSION_HEX < 0x030C0000
#define PyUnstable_Eval_RequestCodeExtraIndex _PyEval_RequestCodeExtraIndex
#define PyUnstable_Code_GetExtra _PyCode_GetExtra
#define PyUnstable_Code_SetExtra _PyCode_SetExtra
#endif

static inline void ensure_code_extra_index() {
    if (g_code_extra_idx < 0) {
        g_code_extra_idx = PyUnstable_Eval_RequestCodeExtraIndex(code_extra_free);
    }
}

static CodeFrameCache* get_code_cache(PyCodeObject* code) {
    if (g_code_extra_idx < 0) return nullptr;
    void* extra = nullptr;
    if (PyUnstable_Code_GetExtra(reinterpret_cast<PyObject*>(code), g_code_extra_idx, &extra) != 0) {
        PyErr_Clear();
        return nullptr;
    }
    return static_cast<CodeFrameCache*>(extra);
}

static CodeFrameCache* get_or_create_code_cache(PyCodeObject* code) {
    ensure_code_extra_index();
    CodeFrameCache* existing = get_code_cache(code);
    if (existing) return existing;
    auto* cache = new CodeFrameCache();
    cache->epoch = g_reset_epoch.load(std::memory_order_relaxed);
    if (PyUnstable_Code_SetExtra(reinterpret_cast<PyObject*>(code), g_code_extra_idx, cache) != 0) {
        delete cache;
        PyErr_Clear();
        return nullptr;
    }
    return cache;
}

#if PY_VERSION_HEX >= 0x030D0000
// Cleanly release references owned by a fresh thread-owned CPython 3.13 frame
// and pop it from the thread's data stack before returning a directly-computed result.
// Caller may steal ownership of localsplus[0..steal_count-1] so no redundant INCREF/DECREF occurs.
static inline void clear_and_pop_frame_313(
    PyThreadState* tstate, _PyInterpreterFrame* frame, PyCodeObject* code, int steal_count = 0) noexcept {
    const int nlocals = code->co_nlocalsplus;
    PyObject* stack_extra[16];
    std::vector<PyObject*> heap_extra;
    const int extra_count = (nlocals > steal_count) ? (nlocals - steal_count) : 0;
    PyObject** extra = (extra_count <= 16)
        ? stack_extra
        : (heap_extra.resize(static_cast<size_t>(extra_count)), heap_extra.data());
    for (int i = 0; i < extra_count; ++i) {
        extra[i] = frame->localsplus[steal_count + i];
        frame->localsplus[steal_count + i] = nullptr;
    }
    for (int i = 0; i < steal_count; ++i) {
        frame->localsplus[i] = nullptr;
    }
    PyObject* f_locals = frame->f_locals;
    PyObject* f_funcobj = frame->f_funcobj;
    PyObject* f_executable = frame->f_executable;
    frame->f_locals = nullptr;
    frame->f_funcobj = nullptr;
    frame->f_executable = nullptr;
    frame->stacktop = 0;

    if (tstate->current_frame == frame) {
        tstate->current_frame = frame->previous;
    }
    _PyThreadState_PopFrame(tstate, frame);

    for (int i = 0; i < extra_count; ++i) {
        Py_XDECREF(extra[i]);
    }
    Py_XDECREF(f_locals);
    Py_XDECREF(f_funcobj);
    Py_XDECREF(f_executable);
}

static bool is_skippable_filename(PyCodeObject* code) noexcept {
    if (!code->co_filename || !PyUnicode_Check(code->co_filename)) return true;
    const char* fn = PyUnicode_AsUTF8(code->co_filename);
    if (!fn) {
        PyErr_Clear();
        return true;
    }
    if (fn[0] == '<') {
        // Allow "<string>" (exec-generated sourceless functions!) while skipping frozen stdlib
        return std::strcmp(fn, "<string>") != 0;
    }
    if (std::strstr(fn, "/tensorplay/") != nullptr ||
        std::strstr(fn, "/lib/python3.") != nullptr ||
        std::strstr(fn, "/site-packages/") != nullptr) {
        return true;
    }
    return false;
}

static PyObject* tp_eval_frame(
    PyThreadState* tstate, _PyInterpreterFrame* frame, int throwflag) {
    // Ultra-fast bypass when paused, throwing, generator/C-stack frame, or capture disabled/exporting
    if (tl_pause_depth > 0 || throwflag != 0 ||
        frame->owner != FRAME_OWNED_BY_THREAD ||
        frame->frame_obj != nullptr ||
        !PyCode_Check(frame->f_executable)) {
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }
    auto cap = tensorplay::stax::currentCaptureState();
    if (cap.disabled_depth > 0 || cap.compile_depth > 0 || cap.exporting_depth > 0) {
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }

    auto* code = reinterpret_cast<PyCodeObject*>(frame->f_executable);
    CodeFrameCache* cache = get_code_cache(code);

    const uint64_t cur_epoch = g_reset_epoch.load(std::memory_order_relaxed);
    if (cache != nullptr && cache->epoch != cur_epoch) {
        cache->clear();
        Py_CLEAR(cache->miss_callback);
        cache->skip = false;
        cache->epoch = cur_epoch;
    }

    if (cache == nullptr) {
        if (tl_active_depth == 0 || tl_global_cb == nullptr) {
            return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
        }
        // Whole-program capture mode: skip framework/stdlib code once and mark
        if (is_skippable_filename(code) ||
            (code->co_flags & (CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR | CO_VARARGS | CO_VARKEYWORDS)) != 0 ||
            code->co_kwonlyargcount != 0) {
            CodeFrameCache* skip_c = get_or_create_code_cache(code);
            if (skip_c) skip_c->skip = true;
            g_stat_bypasses.fetch_add(1, std::memory_order_relaxed);
            return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
        }
        cache = get_or_create_code_cache(code);
        if (!cache) {
            return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
        }
    }

    if (cache->skip) {
        g_stat_bypasses.fetch_add(1, std::memory_order_relaxed);
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }

    // Only intercept clean positional frames (no *args/**kwargs/kwonly/generator)
    if ((code->co_flags & (CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR | CO_VARARGS | CO_VARKEYWORDS)) != 0 ||
        code->co_kwonlyargcount != 0) {
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }

    const int argcount = code->co_argcount;
    PyObject* const* fastlocals = frame->localsplus;

    // Fast path: check installed C++ GuardEvaluators directly against frame->localsplus!
    if (!cache->entries.empty()) {
        PyObject* cur_func = frame->f_funcobj;
        for (size_t i = 0, n = cache->entries.size(); i < n; ++i) {
            auto& entry = cache->entries[i];
            if (entry.expected_func_ptr != nullptr) {
                if (cur_func != entry.expected_func_ptr) {
                    continue;
                }
                if (entry.func_weakref != nullptr) {
                    PyObject* alive = nullptr;
                    int status = PyWeakref_GetRef(entry.func_weakref, &alive);
                    if (status <= 0) {
                        if (status < 0) PyErr_Clear();
                        continue;
                    }
                    bool same = (alive == cur_func);
                    Py_DECREF(alive);
                    if (!same) continue;
                }
            }
            if (cguard_check_fast(entry.guard, fastlocals, argcount)) {
                entry.hits++;
                g_stat_hits.fetch_add(1, std::memory_order_relaxed);

                // Steal argument references directly from frame->localsplus (zero extra INCREF/DECREF)
                PyObject* stack_args[16];
                std::vector<PyObject*> heap_args;
                PyObject** call_args = (argcount <= 16)
                    ? stack_args
                    : (heap_args.resize(static_cast<size_t>(argcount)), heap_args.data());
                for (int a = 0; a < argcount; ++a) {
                    call_args[a] = fastlocals[a];
                }
                PyObject* artifact = entry.artifact;
                Py_INCREF(artifact);

                clear_and_pop_frame_313(tstate, frame, code, argcount);

                tl_pause_depth++;
                PyObject* result = PyObject_Vectorcall(
                    artifact, call_args, static_cast<size_t>(argcount), nullptr);
                tl_pause_depth--;

                Py_DECREF(artifact);
                for (int a = 0; a < argcount; ++a) Py_XDECREF(call_args[a]);
                return result;
            }
        }
    }

    // Cache miss: invoke per-code or thread-local capture callback if present
    PyObject* cb = cache->miss_callback ? cache->miss_callback : (tl_active_depth > 0 ? tl_global_cb : nullptr);
    if (cb == nullptr || frame->f_funcobj == nullptr || !PyFunction_Check(frame->f_funcobj)) {
        return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
    }

    g_stat_misses.fetch_add(1, std::memory_order_relaxed);

    PyObject* func_obj = frame->f_funcobj;
    Py_INCREF(func_obj);
    PyObject* args_tuple = PyTuple_New(argcount);
    if (!args_tuple) {
        Py_DECREF(func_obj);
        return nullptr;
    }
    for (int a = 0; a < argcount; ++a) {
        PyObject* v = fastlocals[a] ? fastlocals[a] : Py_None;
        Py_INCREF(v);
        PyTuple_SET_ITEM(args_tuple, a, v);
    }
    Py_INCREF(cb);

    clear_and_pop_frame_313(tstate, frame, code);

    tl_pause_depth++;
    PyObject* cb_args[2] = {func_obj, args_tuple};
    PyObject* result = PyObject_Vectorcall(cb, cb_args, 2, nullptr);
    tl_pause_depth--;

    Py_DECREF(cb);
    Py_DECREF(func_obj);
    Py_DECREF(args_tuple);
    return result;
}
#endif

static void ensure_hook_installed() {
#if PY_VERSION_HEX >= 0x030D0000
    ensure_code_extra_index();
    bool expected = false;
    if (g_hook_installed.compare_exchange_strong(expected, true)) {
        PyInterpreterState* interp = PyInterpreterState_Get();
        g_prev_eval_frame = _PyInterpreterState_GetEvalFrameFunc(interp);
        _PyInterpreterState_SetEvalFrameFunc(interp, tp_eval_frame);
    }
#endif
}

static bool is_supported() {
#if PY_VERSION_HEX >= 0x030D0000
    return true;
#else
    return false;
#endif
}

} // namespace frame_eval
} // namespace tensorplay

void init_frame_eval(py::module_& m) {
    using namespace tensorplay::frame_eval;

    py::module_ fe = m.def_submodule(
        "_frame_eval", "Native C++20 PEP 523 frame evaluation engine.");

    fe.def("is_supported", &is_supported);

    fe.def("install_hook", []() {
        ensure_hook_installed();
    });

    fe.def("register_code_entry", [](py::object code_or_fn, py::object guard_obj, py::object artifact) {
        PyObject* obj = code_or_fn.ptr();
        PyCodeObject* code = nullptr;
        PyObject* fn_obj = nullptr;
        if (PyCode_Check(obj)) {
            code = reinterpret_cast<PyCodeObject*>(obj);
        } else if (PyFunction_Check(obj)) {
            fn_obj = obj;
            code = reinterpret_cast<PyCodeObject*>(PyFunction_GET_CODE(obj));
        } else if (PyMethod_Check(obj)) {
            PyObject* fn = PyMethod_GET_FUNCTION(obj);
            if (PyFunction_Check(fn)) {
                fn_obj = fn;
                code = reinterpret_cast<PyCodeObject*>(PyFunction_GET_CODE(fn));
            }
        }
        if (!code) throw py::type_error("expected a code object, function, or bound method");
        if (Py_TYPE(guard_obj.ptr()) != &CGuardEvaluatorType) {
            throw py::type_error("guard must be a GuardEvaluator");
        }
        ensure_hook_installed();
        CodeFrameCache* cache = get_or_create_code_cache(code);
        if (!cache) throw std::runtime_error("failed to attach co_extra cache to code object");
        cache->skip = false;
        if (static_cast<int32_t>(cache->entries.size()) >= cache->max_entries) {
            auto& first = cache->entries.front();
            Py_XDECREF(first.guard);
            Py_XDECREF(first.artifact);
            Py_XDECREF(first.func_weakref);
            cache->entries.erase(cache->entries.begin());
        }
        PyObject* func_wr = nullptr;
        if (fn_obj != nullptr) {
            func_wr = PyWeakref_NewRef(fn_obj, nullptr);
            if (!func_wr) {
                PyErr_Clear();
            }
        }
        auto* g = reinterpret_cast<CGuardEvaluatorObject*>(guard_obj.ptr());
        Py_INCREF(g);
        Py_INCREF(artifact.ptr());
        cache->entries.push_back(FrameCacheEntry{g, artifact.ptr(), fn_obj, func_wr, 0});
    }, py::arg("code_or_fn"), py::arg("guard"), py::arg("artifact"));

    fe.def("set_code_miss_callback", [](py::object code_or_fn, py::object callback) {
        PyObject* obj = code_or_fn.ptr();
        PyCodeObject* code = nullptr;
        if (PyCode_Check(obj)) {
            code = reinterpret_cast<PyCodeObject*>(obj);
        } else if (PyFunction_Check(obj)) {
            code = reinterpret_cast<PyCodeObject*>(PyFunction_GET_CODE(obj));
        } else if (PyMethod_Check(obj)) {
            PyObject* fn = PyMethod_GET_FUNCTION(obj);
            if (PyFunction_Check(fn)) code = reinterpret_cast<PyCodeObject*>(PyFunction_GET_CODE(fn));
        }
        if (!code) throw py::type_error("expected a code object, function, or bound method");
        ensure_hook_installed();
        CodeFrameCache* cache = get_or_create_code_cache(code);
        if (!cache) throw std::runtime_error("failed to attach co_extra cache to code object");
        cache->skip = false;
        Py_CLEAR(cache->miss_callback);
        if (!callback.is_none()) {
            cache->miss_callback = callback.ptr();
            Py_INCREF(cache->miss_callback);
        }
    }, py::arg("code_or_fn"), py::arg("callback"));

    fe.def("clear_code_entries", [](py::object code_or_fn) {
        PyObject* obj = code_or_fn.ptr();
        PyCodeObject* code = nullptr;
        if (PyCode_Check(obj)) {
            code = reinterpret_cast<PyCodeObject*>(obj);
        } else if (PyFunction_Check(obj)) {
            code = reinterpret_cast<PyCodeObject*>(PyFunction_GET_CODE(obj));
        } else if (PyMethod_Check(obj)) {
            PyObject* fn = PyMethod_GET_FUNCTION(obj);
            if (PyFunction_Check(fn)) code = reinterpret_cast<PyCodeObject*>(PyFunction_GET_CODE(fn));
        }
        if (!code) return;
        CodeFrameCache* cache = get_code_cache(code);
        if (cache) {
            cache->clear();
            Py_CLEAR(cache->miss_callback);
            cache->skip = false;
        }
    }, py::arg("code_or_fn"));

    fe.def("enter_eval_context", [](py::object global_cb) -> py::object {
        ensure_hook_installed();
        PyObject* prev = tl_global_cb;
        if (!global_cb.is_none()) {
            tl_global_cb = global_cb.ptr();
            Py_INCREF(tl_global_cb);
        } else {
            tl_global_cb = nullptr;
        }
        tl_active_depth++;
        if (prev) return py::reinterpret_steal<py::object>(prev);
        return py::none();
    }, py::arg("global_cb") = py::none());

    fe.def("exit_eval_context", [](py::object prev_cb) {
        if (tl_active_depth > 0) tl_active_depth--;
        Py_CLEAR(tl_global_cb);
        if (!prev_cb.is_none()) {
            tl_global_cb = prev_cb.ptr();
            Py_INCREF(tl_global_cb);
        }
    }, py::arg("prev_cb") = py::none());

    fe.def("pause", []() { tl_pause_depth++; });
    fe.def("resume", []() { if (tl_pause_depth > 0) tl_pause_depth--; });

    fe.def("stats", []() {
        py::dict d;
        d["supported"] = is_supported();
        d["hook_installed"] = g_hook_installed.load(std::memory_order_relaxed);
        d["hits"] = g_stat_hits.load(std::memory_order_relaxed);
        d["misses"] = g_stat_misses.load(std::memory_order_relaxed);
        d["bypasses"] = g_stat_bypasses.load(std::memory_order_relaxed);
        return d;
    });

    fe.def("reset_stats", []() {
        g_stat_hits.store(0, std::memory_order_relaxed);
        g_stat_misses.store(0, std::memory_order_relaxed);
        g_stat_bypasses.store(0, std::memory_order_relaxed);
    });

    fe.def("reset_all", []() {
        g_reset_epoch.fetch_add(1, std::memory_order_relaxed);
    });
}
