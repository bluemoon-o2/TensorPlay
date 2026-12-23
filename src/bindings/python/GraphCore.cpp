// GraphCore.cpp -- Native C++20 Graph IR Core for tensorplay.graph.
//
// Provides O(1) intrusive doubly-linked Node/NodeList storage, O(1) unique
// namespace allocation, O(1) op/target lookup table, C-speed use-def updates,
// lint, DCE, subgraph matching, compiled GraphExecutor for Interpreter, and
// sub-microsecond C++ TensorMetaGuard evaluation.

#include "python_bindings.h"
#include "CPythonBridge.h"
#include "Graph.h"
#include "GraphCore.h"
#include "GradMode.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tensorplay {
namespace graph_core {

// ---------------------------------------------------------------------------
// Global cached Python types/helpers registered by tensorplay.graph on import
// ---------------------------------------------------------------------------
static PyTypeObject* g_node_py_type = nullptr;       // tensorplay.graph.node.Node
static PyTypeObject* g_proxy_type = nullptr;         // tensorplay.graph.proxy.Proxy
static PyTypeObject* g_userset_type = nullptr;       // tensorplay.graph.node._UserSet
static PyTypeObject* g_imm_list_type = nullptr;      // immutable_list
static PyTypeObject* g_imm_dict_type = nullptr;      // immutable_dict
static PyObject* g_graph_capture_err = nullptr;      // GraphCaptureError
static PyObject* g_forget_recorded_fn = nullptr;     // _forget_recorded_value
static PyObject* g_str_node_attr = nullptr;          // "node"
static PyObject* g_str_items_attr = nullptr;         // "_items"
static PyObject* g_str_fields_attr = nullptr;        // "_fields"
static PyObject* g_str_rename = nullptr;             // "_rename"
static PyObject* g_str_is_impure = nullptr;          // "is_impure"
static PyObject* g_str_side_effect = nullptr;        // "side_effect"
static PyObject* g_str_out = nullptr;                // "out"
static PyObject* g_str_inplace = nullptr;            // "inplace"
static PyObject* g_str_default = nullptr;            // "default"
static PyObject* g_str_schema = nullptr;             // "_schema"
static PyObject* g_str_is_mutable = nullptr;         // "is_mutable"
static PyObject* g_str_tp_effectful = nullptr;       // "_tensorplay_effectful"
static PyObject* g_str_dunder_name = nullptr;        // "__name__"
static PyObject* g_str_dunder_module = nullptr;      // "__module__"
static PyObject* g_str_nondet_seeded = nullptr;      // "_nondeterministic_seeded"
static PyObject* g_str_live_names = nullptr;         // "_live_names"
static PyObject* g_str_lookup_table = nullptr;       // "_find_nodes_lookup_table"
static PyObject* g_str_stack_trace = nullptr;        // "stack_trace"
static PyObject* g_str_format_node = nullptr;        // "format_node"
static PyObject* g_str_get_attr = nullptr;           // "_get_attr"

// Interned op strings
static PyObject* g_op_placeholder = nullptr;
static PyObject* g_op_get_attr = nullptr;
static PyObject* g_op_call_function = nullptr;
static PyObject* g_op_call_method = nullptr;
static PyObject* g_op_call_module = nullptr;
static PyObject* g_op_output = nullptr;

// Illegal/keyword names for Namespace
static std::unordered_set<std::string> g_illegal_names;

// Monotonic epoch for zero-allocation DCE marking
static uint64_t g_dce_epoch = 0;

enum NodeOpCode : uint8_t {
    OP_PLACEHOLDER = 0,
    OP_GET_ATTR = 1,
    OP_CALL_FUNCTION = 2,
    OP_CALL_METHOD = 3,
    OP_CALL_MODULE = 4,
    OP_OUTPUT = 5,
    OP_OTHER = 6,
};

static inline NodeOpCode classify_op(PyObject* op) noexcept {
    if (op == g_op_call_function) return OP_CALL_FUNCTION;
    if (op == g_op_call_method) return OP_CALL_METHOD;
    if (op == g_op_placeholder) return OP_PLACEHOLDER;
    if (op == g_op_output) return OP_OUTPUT;
    if (op == g_op_get_attr) return OP_GET_ATTR;
    if (op == g_op_call_module) return OP_CALL_MODULE;
    if (op && PyUnicode_Check(op)) {
        Py_ssize_t len = 0;
        const char* s = PyUnicode_AsUTF8AndSize(op, &len);
        if (s) {
            if (len == 13 && std::memcmp(s, "call_function", 13) == 0) return OP_CALL_FUNCTION;
            if (len == 11 && std::memcmp(s, "call_method", 11) == 0) return OP_CALL_METHOD;
            if (len == 11 && std::memcmp(s, "placeholder", 11) == 0) return OP_PLACEHOLDER;
            if (len == 11 && std::memcmp(s, "call_module", 11) == 0) return OP_CALL_MODULE;
            if (len == 8 && std::memcmp(s, "get_attr", 8) == 0) return OP_GET_ATTR;
            if (len == 6 && std::memcmp(s, "output", 6) == 0) return OP_OUTPUT;
        } else {
            PyErr_Clear();
        }
    }
    return OP_OTHER;
}

static inline PyObject* intern_op_str(PyObject* op, NodeOpCode code) noexcept {
    switch (code) {
        case OP_PLACEHOLDER: return g_op_placeholder ? g_op_placeholder : op;
        case OP_GET_ATTR: return g_op_get_attr ? g_op_get_attr : op;
        case OP_CALL_FUNCTION: return g_op_call_function ? g_op_call_function : op;
        case OP_CALL_METHOD: return g_op_call_method ? g_op_call_method : op;
        case OP_CALL_MODULE: return g_op_call_module ? g_op_call_module : op;
        case OP_OUTPUT: return g_op_output ? g_op_output : op;
        default: return op;
    }
}

static inline void set_graph_error(const char* msg) {
    PyErr_SetString(g_graph_capture_err ? g_graph_capture_err : PyExc_RuntimeError, msg);
}

static inline void set_graph_error_str(const std::string& msg) {
    PyErr_SetString(g_graph_capture_err ? g_graph_capture_err : PyExc_RuntimeError, msg.c_str());
}

// Forward declarations
struct CNodeObject;
struct CNodeListObject;
struct CFindNodesTableObject;
struct GraphExecPlan;

extern PyTypeObject CNodeType;
extern PyTypeObject CNodeListType;
extern PyTypeObject CFindNodesTableType;
extern PyTypeObject CNamespaceType;
extern PyTypeObject CGuardEvaluatorType;

static inline bool is_cnode(PyObject* obj) noexcept {
    if (!obj) return false;
    PyTypeObject* tp = Py_TYPE(obj);
    return tp == g_node_py_type || tp == &CNodeType || PyType_IsSubtype(tp, &CNodeType);
}

static inline bool is_proxy(PyObject* obj) noexcept {
    if (!obj || !g_proxy_type) return false;
    PyTypeObject* tp = Py_TYPE(obj);
    return tp == g_proxy_type || PyType_IsSubtype(tp, g_proxy_type);
}

static inline PyObject* get_users_items_dict(PyObject* users_obj) noexcept {
    if (!users_obj) return nullptr;
    if (PyDict_CheckExact(users_obj)) return users_obj;
    // _UserSet has __slots__ = ("_items",)
    PyObject* items = PyObject_GetAttr(users_obj, g_str_items_attr);
    if (!items) {
        PyErr_Clear();
        return nullptr;
    }
    if (!PyDict_Check(items)) {
        Py_DECREF(items);
        return nullptr;
    }
    return items; // returns NEW ref (caller decrefs if != users_obj)
}

static inline bool users_add_node(CNodeObject* target, PyObject* user);
static inline bool users_discard_node(CNodeObject* target, PyObject* user);

static void ctable_insert_node(CFindNodesTableObject* tbl, CNodeObject* node);
static void ctable_remove_node(CFindNodesTableObject* tbl, CNodeObject* node);

// ---------------------------------------------------------------------------
// 1. CNodeObject (_CNodeBase) -- Intrusive doubly-linked CPython Node base
// ---------------------------------------------------------------------------
struct CNodeObject {
    PyObject_HEAD
    // Intrusive doubly-linked list links (non-owning; CNodeListObject owns refs)
    CNodeObject* prev;
    CNodeObject* next;
    CNodeListObject* owner;
    int64_t ord;
    uint64_t ord_gen;
    uint64_t dce_mark;
    uint8_t op_code;
    bool erased;
    bool initialized;

    PyObject* graph;
    PyObject* name;
    PyObject* op;
    PyObject* target;
    PyObject* args;
    PyObject* kwargs;
    PyObject* input_nodes;
    PyObject* users;
    PyObject* users_dict; // cached borrowed/strong ref to users._items dict!
    PyObject* meta;
    PyObject* type;
    PyObject* tag;
    PyObject* size_bytes;
    PyObject* repr_fn;
    PyObject* sort_key;
};

static inline bool users_add_node(CNodeObject* target, PyObject* user) {
    if (target->users_dict && PyDict_CheckExact(target->users_dict)) {
        return PyDict_SetItem(target->users_dict, user, Py_None) == 0;
    }
    PyObject* d = get_users_items_dict(target->users);
    if (d) {
        int rc = PyDict_SetItem(d, user, Py_None);
        if (d != target->users) Py_DECREF(d);
        return rc == 0;
    }
    PyObject* res = PyObject_CallMethod(target->users, "add", "O", user);
    if (!res) return false;
    Py_DECREF(res);
    return true;
}

static inline bool users_discard_node(CNodeObject* target, PyObject* user) {
    if (target->users_dict && PyDict_CheckExact(target->users_dict)) {
        if (PyDict_DelItem(target->users_dict, user) < 0) {
            if (PyErr_ExceptionMatches(PyExc_KeyError)) {
                PyErr_Clear();
                return true;
            }
            return false;
        }
        return true;
    }
    PyObject* d = get_users_items_dict(target->users);
    if (d) {
        int rc = PyDict_DelItem(d, user);
        if (d != target->users) Py_DECREF(d);
        if (rc < 0) {
            if (PyErr_ExceptionMatches(PyExc_KeyError)) {
                PyErr_Clear();
                return true;
            }
            return false;
        }
        return true;
    }
    PyObject* res = PyObject_CallMethod(target->users, "discard", "O", user);
    if (!res) return false;
    Py_DECREF(res);
    return true;
}

// Forward declare unlink helper for cyclic GC safety
static void cnodelist_unlink_raw(CNodeListObject* list, CNodeObject* node, bool dec_ref);

static PyObject* cnode_new(PyTypeObject* type, PyObject* /*args*/, PyObject* /*kwds*/) {
    auto* self = reinterpret_cast<CNodeObject*>(type->tp_alloc(type, 0));
    if (!self) return nullptr;
    self->prev = nullptr;
    self->next = nullptr;
    self->owner = nullptr;
    self->ord = 0;
    self->ord_gen = 0;
    self->dce_mark = 0;
    self->op_code = OP_OTHER;
    self->erased = false;
    self->initialized = false;
    self->graph = nullptr;
    self->name = nullptr;
    self->op = nullptr;
    self->target = nullptr;
    self->args = nullptr;
    self->kwargs = nullptr;
    self->input_nodes = nullptr;
    self->users = nullptr;
    self->users_dict = nullptr;
    self->meta = nullptr;
    self->type = nullptr;
    self->tag = nullptr;
    self->size_bytes = nullptr;
    self->repr_fn = nullptr;
    self->sort_key = nullptr;
    return reinterpret_cast<PyObject*>(self);
}

static int cnode_traverse(CNodeObject* self, visitproc visit, void* arg) {
    Py_VISIT(self->graph);
    Py_VISIT(self->name);
    Py_VISIT(self->op);
    Py_VISIT(self->target);
    Py_VISIT(self->args);
    Py_VISIT(self->kwargs);
    Py_VISIT(self->input_nodes);
    Py_VISIT(self->users);
    Py_VISIT(self->users_dict);
    Py_VISIT(self->meta);
    Py_VISIT(self->type);
    Py_VISIT(self->tag);
    Py_VISIT(self->size_bytes);
    Py_VISIT(self->repr_fn);
    Py_VISIT(self->sort_key);
    return 0;
}

static int cnode_clear(CNodeObject* self) {
    if (self->owner != nullptr) {
        cnodelist_unlink_raw(self->owner, self, false);
    }
    Py_CLEAR(self->graph);
    Py_CLEAR(self->name);
    Py_CLEAR(self->op);
    Py_CLEAR(self->target);
    Py_CLEAR(self->args);
    Py_CLEAR(self->kwargs);
    Py_CLEAR(self->input_nodes);
    Py_CLEAR(self->users);
    Py_CLEAR(self->users_dict);
    Py_CLEAR(self->meta);
    Py_CLEAR(self->type);
    Py_CLEAR(self->tag);
    Py_CLEAR(self->size_bytes);
    Py_CLEAR(self->repr_fn);
    Py_CLEAR(self->sort_key);
    return 0;
}

static void cnode_dealloc(CNodeObject* self) {
    PyObject_GC_UnTrack(self);
    cnode_clear(self);
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static PyObject* cnode_get_prev(CNodeObject* self, void* /*closure*/) {
    if (self->prev) {
        Py_INCREF(self->prev);
        return reinterpret_cast<PyObject*>(self->prev);
    }
    Py_RETURN_NONE;
}

static PyObject* cnode_get_next(CNodeObject* self, void* /*closure*/) {
    if (self->next) {
        Py_INCREF(self->next);
        return reinterpret_cast<PyObject*>(self->next);
    }
    Py_RETURN_NONE;
}

// Helper for getting graph's lookup table if it's a CFindNodesTableObject
static CFindNodesTableObject* get_graph_ctable(PyObject* graph) {
    if (!graph || graph == Py_None) return nullptr;
    PyObject* tbl = PyObject_GetAttr(graph, g_str_lookup_table);
    if (!tbl) {
        PyErr_Clear();
        return nullptr;
    }
    if (Py_TYPE(tbl) == &CFindNodesTableType) {
        return reinterpret_cast<CFindNodesTableObject*>(tbl); // NEW ref
    }
    Py_DECREF(tbl);
    return nullptr;
}

#define DEFINE_CNODE_SIMPLE_GETSET(FIELD, PYNAME)                             \
static PyObject* cnode_get_##FIELD(CNodeObject* self, void*) {                \
    if (!self->FIELD) {                                                       \
        PyErr_SetString(PyExc_AttributeError, PYNAME);                        \
        return nullptr;                                                       \
    }                                                                         \
    Py_INCREF(self->FIELD);                                                   \
    return self->FIELD;                                                       \
}                                                                             \
static int cnode_set_##FIELD(CNodeObject* self, PyObject* val, void*) {       \
    if (!val) {                                                               \
        Py_CLEAR(self->FIELD);                                                \
        return 0;                                                             \
    }                                                                         \
    Py_INCREF(val);                                                           \
    Py_XSETREF(self->FIELD, val);                                             \
    return 0;                                                                 \
}

DEFINE_CNODE_SIMPLE_GETSET(graph, "graph")
DEFINE_CNODE_SIMPLE_GETSET(args, "_args")
DEFINE_CNODE_SIMPLE_GETSET(kwargs, "_kwargs")
DEFINE_CNODE_SIMPLE_GETSET(input_nodes, "_input_nodes")
DEFINE_CNODE_SIMPLE_GETSET(meta, "meta")
DEFINE_CNODE_SIMPLE_GETSET(type, "type")
DEFINE_CNODE_SIMPLE_GETSET(tag, "tag")
DEFINE_CNODE_SIMPLE_GETSET(size_bytes, "size_bytes")
DEFINE_CNODE_SIMPLE_GETSET(repr_fn, "_repr_fn")
DEFINE_CNODE_SIMPLE_GETSET(sort_key, "_sort_key")

static PyObject* cnode_get_users(CNodeObject* self, void*) {
    if (!self->users) {
        PyErr_SetString(PyExc_AttributeError, "users");
        return nullptr;
    }
    Py_INCREF(self->users);
    return self->users;
}

static int cnode_set_users(CNodeObject* self, PyObject* val, void*) {
    if (!val) {
        Py_CLEAR(self->users);
        Py_CLEAR(self->users_dict);
        return 0;
    }
    Py_INCREF(val);
    Py_XSETREF(self->users, val);
    Py_CLEAR(self->users_dict);
    PyObject* d = get_users_items_dict(val);
    if (d) {
        if (d == val) Py_INCREF(d);
        self->users_dict = d;
    }
    return 0;
}

static PyObject* cnode_get_erased(CNodeObject* self, void*) {
    return PyBool_FromLong(self->erased ? 1 : 0);
}

static int cnode_set_erased(CNodeObject* self, PyObject* val, void*) {
    if (!val) {
        self->erased = false;
        return 0;
    }
    int truth = PyObject_IsTrue(val);
    if (truth < 0) return -1;
    self->erased = (truth != 0);
    return 0;
}

static PyObject* cnode_get_name(CNodeObject* self, void*) {
    if (!self->name) {
        PyErr_SetString(PyExc_AttributeError, "name");
        return nullptr;
    }
    Py_INCREF(self->name);
    return self->name;
}

static int cnode_set_name(CNodeObject* self, PyObject* val, void*) {
    if (!val) {
        Py_CLEAR(self->name);
        return 0;
    }
    if (self->initialized && self->name != nullptr) {
        PyObject* s = PyObject_Str(val);
        if (!s) return -1;
        PyObject* res = PyObject_CallMethodOneArg(
            reinterpret_cast<PyObject*>(self), g_str_rename, s);
        Py_DECREF(s);
        if (!res) return -1;
        Py_DECREF(res);
        return 0;
    }
    Py_INCREF(val);
    Py_XSETREF(self->name, val);
    return 0;
}

static PyObject* cnode_get_op(CNodeObject* self, void*) {
    if (!self->op) {
        PyErr_SetString(PyExc_AttributeError, "op");
        return nullptr;
    }
    Py_INCREF(self->op);
    return self->op;
}

static int cnode_set_op(CNodeObject* self, PyObject* val, void*) {
    if (!val) {
        Py_CLEAR(self->op);
        self->op_code = OP_OTHER;
        return 0;
    }
    bool tracked = self->initialized && self->owner != nullptr && !self->erased &&
                   self->graph != nullptr && self->graph != Py_None;
    CFindNodesTableObject* ctbl = tracked ? get_graph_ctable(self->graph) : nullptr;
    PyObject* py_tbl = nullptr;
    if (tracked && !ctbl) {
        py_tbl = PyObject_GetAttr(self->graph, g_str_lookup_table);
        if (!py_tbl) PyErr_Clear();
    }
    if (ctbl) {
        ctable_remove_node(ctbl, self);
    } else if (py_tbl) {
        PyObject* r = PyObject_CallMethod(py_tbl, "remove", "O", self);
        Py_XDECREF(r);
        if (!r) { Py_DECREF(py_tbl); return -1; }
    }
    NodeOpCode code = classify_op(val);
    PyObject* interned = intern_op_str(val, code);
    Py_INCREF(interned);
    Py_XSETREF(self->op, interned);
    self->op_code = code;
    if (ctbl) {
        ctable_insert_node(ctbl, self);
        Py_DECREF(ctbl);
    } else if (py_tbl) {
        PyObject* r = PyObject_CallMethod(py_tbl, "insert", "O", self);
        Py_DECREF(py_tbl);
        if (!r) return -1;
        Py_DECREF(r);
    }
    return 0;
}

static PyObject* cnode_get_target(CNodeObject* self, void*) {
    if (!self->target) {
        PyErr_SetString(PyExc_AttributeError, "target");
        return nullptr;
    }
    Py_INCREF(self->target);
    return self->target;
}

static int cnode_set_target(CNodeObject* self, PyObject* val, void*) {
    if (!val) {
        Py_CLEAR(self->target);
        return 0;
    }
    bool tracked = self->initialized && self->owner != nullptr && !self->erased &&
                   self->graph != nullptr && self->graph != Py_None;
    CFindNodesTableObject* ctbl = tracked ? get_graph_ctable(self->graph) : nullptr;
    PyObject* py_tbl = nullptr;
    if (tracked && !ctbl) {
        py_tbl = PyObject_GetAttr(self->graph, g_str_lookup_table);
        if (!py_tbl) PyErr_Clear();
    }
    if (ctbl) {
        ctable_remove_node(ctbl, self);
    } else if (py_tbl) {
        PyObject* r = PyObject_CallMethod(py_tbl, "remove", "O", self);
        Py_XDECREF(r);
        if (!r) { Py_DECREF(py_tbl); return -1; }
    }
    Py_INCREF(val);
    Py_XSETREF(self->target, val);
    if (ctbl) {
        ctable_insert_node(ctbl, self);
        Py_DECREF(ctbl);
    } else if (py_tbl) {
        PyObject* r = PyObject_CallMethod(py_tbl, "insert", "O", self);
        Py_DECREF(py_tbl);
        if (!r) return -1;
        Py_DECREF(r);
    }
    return 0;
}

static PyObject* cnode_set_raw_name(CNodeObject* self, PyObject* new_name) {
    Py_INCREF(new_name);
    Py_XSETREF(self->name, new_name);
    Py_RETURN_NONE;
}

// Fast single-call initializer for Node.__init__
static PyObject* cnode_init_fields(CNodeObject* self, PyObject* const* args, Py_ssize_t nargs) {
    // (graph, name, op, target, users, return_type)
    if (nargs != 6) {
        PyErr_SetString(PyExc_TypeError, "_init_fields expects 6 positional args");
        return nullptr;
    }
    PyObject* graph = args[0];
    PyObject* name = args[1];
    PyObject* op = args[2];
    PyObject* target = args[3];
    PyObject* users = args[4];
    PyObject* return_type = args[5];

    NodeOpCode code = classify_op(op);
    PyObject* interned_op = intern_op_str(op, code);

    Py_INCREF(graph); Py_XSETREF(self->graph, graph);
    Py_INCREF(name); Py_XSETREF(self->name, name);
    Py_INCREF(interned_op); Py_XSETREF(self->op, interned_op);
    self->op_code = code;
    Py_INCREF(target); Py_XSETREF(self->target, target);
    PyObject* empty_tuple = PyTuple_New(0);
    PyObject* empty_dict = PyDict_New();
    PyObject* inp_dict = PyDict_New();
    PyObject* meta_dict = PyDict_New();
    if (!empty_tuple || !empty_dict || !inp_dict || !meta_dict) {
        Py_XDECREF(empty_tuple); Py_XDECREF(empty_dict);
        Py_XDECREF(inp_dict); Py_XDECREF(meta_dict);
        return nullptr;
    }
    Py_XSETREF(self->args, empty_tuple);
    Py_XSETREF(self->kwargs, empty_dict);
    Py_XSETREF(self->input_nodes, inp_dict);
    Py_XSETREF(self->meta, meta_dict);

    Py_INCREF(users); Py_XSETREF(self->users, users);
    Py_CLEAR(self->users_dict);
    PyObject* d = get_users_items_dict(users);
    if (d) {
        if (d == users) Py_INCREF(d);
        self->users_dict = d;
    }

    Py_INCREF(return_type); Py_XSETREF(self->type, return_type);
    Py_INCREF(Py_None); Py_XSETREF(self->tag, Py_None);
    Py_INCREF(Py_None); Py_XSETREF(self->size_bytes, Py_None);
    Py_INCREF(Py_None); Py_XSETREF(self->repr_fn, Py_None);
    Py_INCREF(Py_None); Py_XSETREF(self->sort_key, Py_None);
    self->erased = false;
    self->initialized = true;
    Py_RETURN_NONE;
}

static PyObject* cnode_mark_initialized(CNodeObject* self, PyObject* /*unused*/) {
    self->initialized = true;
    Py_RETURN_NONE;
}

static PyGetSetDef cnode_getset[] = {
    {"prev", (getter)cnode_get_prev, nullptr, nullptr, nullptr},
    {"next", (getter)cnode_get_next, nullptr, nullptr, nullptr},
    {"graph", (getter)cnode_get_graph, (setter)cnode_set_graph, nullptr, nullptr},
    {"name", (getter)cnode_get_name, (setter)cnode_set_name, nullptr, nullptr},
    {"op", (getter)cnode_get_op, (setter)cnode_set_op, nullptr, nullptr},
    {"target", (getter)cnode_get_target, (setter)cnode_set_target, nullptr, nullptr},
    {"_args", (getter)cnode_get_args, (setter)cnode_set_args, nullptr, nullptr},
    {"_kwargs", (getter)cnode_get_kwargs, (setter)cnode_set_kwargs, nullptr, nullptr},
    {"_input_nodes", (getter)cnode_get_input_nodes, (setter)cnode_set_input_nodes, nullptr, nullptr},
    {"users", (getter)cnode_get_users, (setter)cnode_set_users, nullptr, nullptr},
    {"meta", (getter)cnode_get_meta, (setter)cnode_set_meta, nullptr, nullptr},
    {"type", (getter)cnode_get_type, (setter)cnode_set_type, nullptr, nullptr},
    {"tag", (getter)cnode_get_tag, (setter)cnode_set_tag, nullptr, nullptr},
    {"size_bytes", (getter)cnode_get_size_bytes, (setter)cnode_set_size_bytes, nullptr, nullptr},
    {"_repr_fn", (getter)cnode_get_repr_fn, (setter)cnode_set_repr_fn, nullptr, nullptr},
    {"_sort_key", (getter)cnode_get_sort_key, (setter)cnode_set_sort_key, nullptr, nullptr},
    {"_erased", (getter)cnode_get_erased, (setter)cnode_set_erased, nullptr, nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr}
};

static Py_hash_t cnode_hash(PyObject* self) {
    return _Py_HashPointer(self);
}

static PyMethodDef cnode_methods[] = {
    {"_set_raw_name", (PyCFunction)(void*)cnode_set_raw_name, METH_O, nullptr},
    {"_init_fields", (PyCFunction)(void*)cnode_init_fields, METH_FASTCALL, nullptr},
    {"_mark_initialized", (PyCFunction)(void*)cnode_mark_initialized, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

PyTypeObject CNodeType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "tensorplay._C._graph._CNodeBase",
    sizeof(CNodeObject),
    0,
    (destructor)cnode_dealloc,
    0,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    cnode_hash,
    nullptr,
    nullptr,
    PyObject_GenericGetAttr,
    PyObject_GenericSetAttr,
    nullptr,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_GC,
    "Native C++ intrusive doubly-linked graph node base.",
    (traverseproc)cnode_traverse,
    (inquiry)cnode_clear,
    nullptr,
    0,
    nullptr,
    nullptr,
    cnode_methods,
    nullptr,
    cnode_getset,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    0,
    nullptr,
    nullptr,
    cnode_new,
};

// ---------------------------------------------------------------------------
// 2. CFindNodesTableObject -- O(1) (op, target) lookup table
// ---------------------------------------------------------------------------
struct CFindNodesTableObject {
    PyObject_HEAD
    std::array<PyObject*, 7> by_op; // each is a Python dict {node: None}
    PyObject* call_fn_by_target;    // dict {target: {node: None}}
    PyObject* call_fn_unhashable;   // dict {id(target): {node: None}}
};

static PyObject* ctable_new(PyTypeObject* type, PyObject*, PyObject*) {
    auto* self = reinterpret_cast<CFindNodesTableObject*>(type->tp_alloc(type, 0));
    if (!self) return nullptr;
    for (int i = 0; i < 7; ++i) {
        self->by_op[i] = PyDict_New();
        if (!self->by_op[i]) {
            Py_DECREF(self);
            return nullptr;
        }
    }
    self->call_fn_by_target = PyDict_New();
    self->call_fn_unhashable = PyDict_New();
    if (!self->call_fn_by_target || !self->call_fn_unhashable) {
        Py_DECREF(self);
        return nullptr;
    }
    return reinterpret_cast<PyObject*>(self);
}

static int ctable_traverse(CFindNodesTableObject* self, visitproc visit, void* arg) {
    for (int i = 0; i < 7; ++i) Py_VISIT(self->by_op[i]);
    Py_VISIT(self->call_fn_by_target);
    Py_VISIT(self->call_fn_unhashable);
    return 0;
}

static int ctable_clear(CFindNodesTableObject* self) {
    for (int i = 0; i < 7; ++i) Py_CLEAR(self->by_op[i]);
    Py_CLEAR(self->call_fn_by_target);
    Py_CLEAR(self->call_fn_unhashable);
    return 0;
}

static void ctable_dealloc(CFindNodesTableObject* self) {
    PyObject_GC_UnTrack(self);
    ctable_clear(self);
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static PyObject* ctable_get_target_bucket(CFindNodesTableObject* tbl, PyObject* target, bool create) {
    Py_hash_t h = PyObject_Hash(target);
    PyObject* outer = tbl->call_fn_by_target;
    PyObject* key = target;
    PyObject* owned_key = nullptr;
    if (h == -1) {
        PyErr_Clear();
        outer = tbl->call_fn_unhashable;
        owned_key = PyLong_FromVoidPtr(target);
        if (!owned_key) return nullptr;
        key = owned_key;
    }
    PyObject* bucket = PyDict_GetItem(outer, key); // borrowed
    if (!bucket && create) {
        bucket = PyDict_New();
        if (!bucket) {
            Py_XDECREF(owned_key);
            return nullptr;
        }
        if (PyDict_SetItem(outer, key, bucket) < 0) {
            Py_DECREF(bucket);
            Py_XDECREF(owned_key);
            return nullptr;
        }
        Py_DECREF(bucket); // dict holds ref; return borrowed
    }
    Py_XDECREF(owned_key);
    return bucket;
}

static void ctable_insert_node(CFindNodesTableObject* tbl, CNodeObject* node) {
    if (!tbl || !node) return;
    uint8_t oc = node->op_code < 7 ? node->op_code : OP_OTHER;
    PyDict_SetItem(tbl->by_op[oc], reinterpret_cast<PyObject*>(node), Py_None);
    if (oc == OP_CALL_FUNCTION && node->target) {
        PyObject* bucket = ctable_get_target_bucket(tbl, node->target, true);
        if (bucket) {
            PyDict_SetItem(bucket, reinterpret_cast<PyObject*>(node), Py_None);
        }
    }
}

static void ctable_remove_node(CFindNodesTableObject* tbl, CNodeObject* node) {
    if (!tbl || !node) return;
    uint8_t oc = node->op_code < 7 ? node->op_code : OP_OTHER;
    if (PyDict_DelItem(tbl->by_op[oc], reinterpret_cast<PyObject*>(node)) < 0) {
        PyErr_Clear();
    }
    if (oc == OP_CALL_FUNCTION && node->target) {
        PyObject* bucket = ctable_get_target_bucket(tbl, node->target, false);
        if (bucket) {
            if (PyDict_DelItem(bucket, reinterpret_cast<PyObject*>(node)) < 0) {
                PyErr_Clear();
            }
        }
    }
}

static inline bool same_target_obj(PyObject* a, PyObject* b) {
    if (a == b) return true;
    int eq = PyObject_RichCompareBool(a, b, Py_EQ);
    if (eq < 0) {
        PyErr_Clear();
        return false;
    }
    return eq == 1;
}

static PyObject* ctable_py_insert(CFindNodesTableObject* self, PyObject* node_obj) {
    if (is_cnode(node_obj)) {
        ctable_insert_node(self, reinterpret_cast<CNodeObject*>(node_obj));
    }
    Py_RETURN_NONE;
}

static PyObject* ctable_py_remove(CFindNodesTableObject* self, PyObject* node_obj) {
    if (is_cnode(node_obj)) {
        ctable_remove_node(self, reinterpret_cast<CNodeObject*>(node_obj));
    }
    Py_RETURN_NONE;
}

static PyObject* ctable_py_rebuild(CFindNodesTableObject* self, PyObject* nodes_iter) {
    for (int i = 0; i < 7; ++i) PyDict_Clear(self->by_op[i]);
    PyDict_Clear(self->call_fn_by_target);
    PyDict_Clear(self->call_fn_unhashable);
    PyObject* it = PyObject_GetIter(nodes_iter);
    if (!it) return nullptr;
    PyObject* item = nullptr;
    while ((item = PyIter_Next(it)) != nullptr) {
        if (is_cnode(item)) {
            ctable_insert_node(self, reinterpret_cast<CNodeObject*>(item));
        }
        Py_DECREF(item);
    }
    Py_DECREF(it);
    if (PyErr_Occurred()) return nullptr;
    Py_RETURN_NONE;
}

static PyObject* ctable_py_find_nodes(CFindNodesTableObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 2) {
        PyErr_SetString(PyExc_TypeError, "find_nodes(op, target=None)");
        return nullptr;
    }
    PyObject* op = args[0];
    PyObject* target = (nargs == 2) ? args[1] : Py_None;
    NodeOpCode oc = classify_op(op);
    if (target == Py_None) {
        return PyDict_Keys(self->by_op[oc]);
    }
    if (oc == OP_CALL_FUNCTION) {
        PyObject* bucket = ctable_get_target_bucket(self, target, false);
        if (!bucket) return PyList_New(0);
        PyObject* out = PyList_New(0);
        if (!out) return nullptr;
        PyObject* k = nullptr;
        PyObject* v = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(bucket, &pos, &k, &v)) {
            auto* cn = reinterpret_cast<CNodeObject*>(k);
            if (same_target_obj(cn->target, target)) {
                if (PyList_Append(out, k) < 0) {
                    Py_DECREF(out);
                    return nullptr;
                }
            }
        }
        return out;
    }
    PyObject* out = PyList_New(0);
    if (!out) return nullptr;
    PyObject* k = nullptr;
    PyObject* v = nullptr;
    Py_ssize_t pos = 0;
    while (PyDict_Next(self->by_op[oc], &pos, &k, &v)) {
        auto* cn = reinterpret_cast<CNodeObject*>(k);
        if (same_target_obj(cn->target, target)) {
            if (PyList_Append(out, k) < 0) {
                Py_DECREF(out);
                return nullptr;
            }
        }
    }
    return out;
}

static int ctable_contains(CFindNodesTableObject* self, PyObject* obj) {
    if (!is_cnode(obj)) return 0;
    auto* cn = reinterpret_cast<CNodeObject*>(obj);
    uint8_t oc = cn->op_code < 7 ? cn->op_code : OP_OTHER;
    return PyDict_Contains(self->by_op[oc], obj);
}

static PySequenceMethods ctable_as_sequence = {
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    (objobjproc)ctable_contains,
    nullptr, nullptr,
};

static PyMethodDef ctable_methods[] = {
    {"insert", (PyCFunction)ctable_py_insert, METH_O, nullptr},
    {"remove", (PyCFunction)ctable_py_remove, METH_O, nullptr},
    {"rebuild", (PyCFunction)ctable_py_rebuild, METH_O, nullptr},
    {"find_nodes", (PyCFunction)ctable_py_find_nodes, METH_FASTCALL, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

PyTypeObject CFindNodesTableType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "tensorplay._C._graph._CFindNodesLookupTable",
    sizeof(CFindNodesTableObject),
    0,
    (destructor)ctable_dealloc,
    0, nullptr, nullptr, nullptr, nullptr, nullptr,
    &ctable_as_sequence,
    nullptr, nullptr, nullptr, nullptr,
    PyObject_GenericGetAttr, PyObject_GenericSetAttr, nullptr,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    "O(1) C++ lookup table indexing graph nodes by op and target.",
    (traverseproc)ctable_traverse,
    (inquiry)ctable_clear,
    nullptr, 0, nullptr, nullptr,
    ctable_methods, nullptr, nullptr,
    nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
    ctable_new,
};

// ---------------------------------------------------------------------------
// 3. CNodeListObject -- O(1) Intrusive Doubly-Linked List + ExecPlan Cache
// ---------------------------------------------------------------------------
struct ExecStep {
    NodeOpCode op;
    CNodeObject* node;          // borrowed (plan invalidated on any list mutation)
    int32_t out_slot;
    PyObject* target;           // borrowed from node->target
    bool is_vararg_ph;
    bool has_default;
    PyObject* default_val;      // borrowed from node->args[0]
    bool simple_flat_args;      // args is flat tuple of Nodes/consts AND kwargs is empty
    std::vector<int32_t> arg_slots;   // >= 0: env[slot], -1: arg_consts[i]
    std::vector<PyObject*> arg_consts;
    std::vector<int32_t> release_slots;
    // Cached attribute path parts for get_attr / call_module
    std::vector<std::string> attr_parts;
};

struct GraphExecPlan {
    uint64_t plan_version = 0;
    int32_t num_slots = 0;
    std::vector<ExecStep> steps;
};

struct CNodeListObject {
    PyObject_HEAD
    CNodeObject* head;
    CNodeObject* tail;
    Py_ssize_t size;
    uint64_t gen;           // bumped on non-tail mutations (invalidates ordinals)
    uint64_t plan_version;  // bumped on ANY mutation (invalidates ExecPlan)
    PyObject* graph;        // owning Graph
    GraphExecPlan* exec_plan;
};

static inline void cnodelist_ensure_ordinals(CNodeListObject* list) {
    if (!list->head) return;
    if (list->head->ord_gen == list->gen && list->tail->ord_gen == list->gen) {
        return;
    }
    int64_t idx = 0;
    uint64_t g = list->gen;
    for (CNodeObject* cur = list->head; cur != nullptr; cur = cur->next) {
        cur->ord = idx++;
        cur->ord_gen = g;
    }
}

static void cnodelist_unlink_raw(CNodeListObject* list, CNodeObject* node, bool dec_ref) {
    if (node->owner != list) return;
    if (node->prev) {
        node->prev->next = node->next;
    } else {
        list->head = node->next;
    }
    if (node->next) {
        node->next->prev = node->prev;
    } else {
        list->tail = node->prev;
    }
    node->prev = nullptr;
    node->next = nullptr;
    node->owner = nullptr;
    list->size--;
    list->gen++;
    list->plan_version++;
    if (dec_ref) {
        Py_DECREF(node);
    }
}

static inline void cnodelist_link_tail_raw(CNodeListObject* list, CNodeObject* node) {
    if (node->owner == list) {
        cnodelist_unlink_raw(list, node, true);
    } else if (node->owner != nullptr) {
        cnodelist_unlink_raw(node->owner, node, true);
    }
    Py_INCREF(node);
    node->owner = list;
    node->prev = list->tail;
    node->next = nullptr;
    if (list->tail) {
        list->tail->next = node;
    } else {
        list->head = node;
    }
    list->tail = node;
    // Tail append preserves ordinals if previous tail was stamped!
    if (list->size == 0 || (node->prev && node->prev->ord_gen == list->gen)) {
        node->ord = list->size;
        node->ord_gen = list->gen;
    } else {
        node->ord_gen = 0;
    }
    list->size++;
    list->plan_version++;
}

static inline void cnodelist_link_before_raw(CNodeListObject* list, CNodeObject* anchor, CNodeObject* node) {
    if (anchor == nullptr) {
        // Insert at head
        if (node->owner != nullptr) cnodelist_unlink_raw(node->owner, node, true);
        Py_INCREF(node);
        node->owner = list;
        node->prev = nullptr;
        node->next = list->head;
        if (list->head) {
            list->head->prev = node;
        } else {
            list->tail = node;
        }
        list->head = node;
        list->size++;
        list->gen++;
        list->plan_version++;
        return;
    }
    if (node == anchor) return;
    if (node->owner != nullptr) cnodelist_unlink_raw(node->owner, node, true);
    Py_INCREF(node);
    node->owner = list;
    node->next = anchor;
    node->prev = anchor->prev;
    if (anchor->prev) {
        anchor->prev->next = node;
    } else {
        list->head = node;
    }
    anchor->prev = node;
    list->size++;
    list->gen++;
    list->plan_version++;
}

static inline void cnodelist_link_after_raw(CNodeListObject* list, CNodeObject* anchor, CNodeObject* node) {
    if (anchor == nullptr || anchor == list->tail) {
        cnodelist_link_tail_raw(list, node);
        return;
    }
    if (node == anchor) return;
    if (node->owner != nullptr) cnodelist_unlink_raw(node->owner, node, true);
    Py_INCREF(node);
    node->owner = list;
    node->prev = anchor;
    node->next = anchor->next;
    if (anchor->next) {
        anchor->next->prev = node;
    } else {
        list->tail = node;
    }
    anchor->next = node;
    list->size++;
    list->gen++;
    list->plan_version++;
}

static void attach_node_to_graph_meta(CNodeListObject* list, CNodeObject* node) {
    PyObject* g = list->graph;
    if (!g || g == Py_None) return;
    Py_INCREF(g);
    Py_XSETREF(node->graph, g);
    node->erased = false;
    PyObject* live = PyObject_GetAttr(g, g_str_live_names);
    if (live) {
        if (PySet_Check(live) && node->name) {
            PySet_Add(live, node->name);
        }
        Py_DECREF(live);
    } else {
        PyErr_Clear();
    }
    CFindNodesTableObject* ctbl = get_graph_ctable(g);
    if (ctbl) {
        ctable_insert_node(ctbl, node);
        Py_DECREF(ctbl);
    } else {
        PyObject* ptbl = PyObject_GetAttr(g, g_str_lookup_table);
        if (ptbl) {
            PyObject* r = PyObject_CallMethod(ptbl, "insert", "O", node);
            Py_XDECREF(r);
            if (!r) PyErr_Clear();
            Py_DECREF(ptbl);
        } else {
            PyErr_Clear();
        }
    }
}

static void detach_node_from_graph_meta(CNodeListObject* list, CNodeObject* node) {
    PyObject* g = list->graph;
    if (!g || g == Py_None || node->graph != g) return;
    if (g_forget_recorded_fn) {
        PyObject* r = PyObject_CallOneArg(g_forget_recorded_fn, reinterpret_cast<PyObject*>(node));
        Py_XDECREF(r);
        if (!r) PyErr_Clear();
    }
    PyObject* live = PyObject_GetAttr(g, g_str_live_names);
    if (live) {
        if (PySet_Check(live) && node->name) {
            PySet_Discard(live, node->name);
        }
        Py_DECREF(live);
    } else {
        PyErr_Clear();
    }
    CFindNodesTableObject* ctbl = get_graph_ctable(g);
    if (ctbl) {
        ctable_remove_node(ctbl, node);
        Py_DECREF(ctbl);
    } else {
        PyObject* ptbl = PyObject_GetAttr(g, g_str_lookup_table);
        if (ptbl) {
            PyObject* r = PyObject_CallMethod(ptbl, "remove", "O", node);
            Py_XDECREF(r);
            if (!r) PyErr_Clear();
            Py_DECREF(ptbl);
        } else {
            PyErr_Clear();
        }
    }
    Py_INCREF(Py_None);
    Py_XSETREF(node->graph, Py_None);
    node->erased = true;
}

static CNodeObject* cnodelist_nth(CNodeListObject* list, Py_ssize_t idx) {
    if (idx < 0) idx += list->size;
    if (idx < 0 || idx >= list->size) return nullptr;
    if (idx <= list->size / 2) {
        CNodeObject* cur = list->head;
        for (Py_ssize_t i = 0; i < idx; ++i) cur = cur->next;
        return cur;
    } else {
        CNodeObject* cur = list->tail;
        for (Py_ssize_t i = list->size - 1; i > idx; --i) cur = cur->prev;
        return cur;
    }
}

// Forward & Reverse C Iterators (safe against erasing the yielded node!)
struct CNodeListIterObject {
    PyObject_HEAD
    CNodeListObject* list;
    CNodeObject* next_node;
    bool reverse;
};

extern PyTypeObject CNodeListIterType;

static void cnodelist_iter_dealloc(CNodeListIterObject* it) {
    Py_XDECREF(it->next_node);
    Py_XDECREF(it->list);
    PyObject_Del(it);
}

static PyObject* cnodelist_iter_next(CNodeListIterObject* it) {
    CNodeObject* cur = it->next_node;
    if (!cur) return nullptr;
    // Prefetch next BEFORE yielding cur so user can erase(cur) during loop!
    CNodeObject* nxt = it->reverse ? cur->prev : cur->next;
    Py_XINCREF(nxt);
    it->next_node = nxt;
    return reinterpret_cast<PyObject*>(cur); // transfers ownership of cur's ref
}

PyTypeObject CNodeListIterType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "tensorplay._C._graph._CNodeListIterator",
    sizeof(CNodeListIterObject),
    0,
    (destructor)cnodelist_iter_dealloc,
    0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    Py_TPFLAGS_DEFAULT,
    "Fast C++ intrusive iterator over Graph.nodes.",
    nullptr, nullptr, nullptr, 0,
    PyObject_SelfIter,
    (iternextfunc)cnodelist_iter_next,
};

static PyObject* make_cnodelist_iter(CNodeListObject* list, bool reverse) {
    auto* it = PyObject_New(CNodeListIterObject, &CNodeListIterType);
    if (!it) return nullptr;
    Py_INCREF(list);
    it->list = list;
    it->reverse = reverse;
    CNodeObject* start = reverse ? list->tail : list->head;
    Py_XINCREF(start);
    it->next_node = start;
    return reinterpret_cast<PyObject*>(it);
}

static PyObject* cnodelist_new(PyTypeObject* type, PyObject* args, PyObject* kwds) {
    PyObject* graph = Py_None;
    PyObject* values = nullptr;
    static const char* kwlist[] = {"graph", "values", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|OO", const_cast<char**>(kwlist), &graph, &values)) {
        return nullptr;
    }
    auto* self = reinterpret_cast<CNodeListObject*>(type->tp_alloc(type, 0));
    if (!self) return nullptr;
    self->head = nullptr;
    self->tail = nullptr;
    self->size = 0;
    self->gen = 1;
    self->plan_version = 1;
    Py_INCREF(graph);
    self->graph = graph;
    self->exec_plan = nullptr;

    if (values && values != Py_None) {
        PyObject* it = PyObject_GetIter(values);
        if (!it) {
            Py_DECREF(self);
            return nullptr;
        }
        PyObject* item = nullptr;
        while ((item = PyIter_Next(it)) != nullptr) {
            if (!is_cnode(item)) {
                Py_DECREF(item);
                Py_DECREF(it);
                Py_DECREF(self);
                PyErr_SetString(PyExc_TypeError, "Graph.nodes only accepts Node instances");
                return nullptr;
            }
            auto* cn = reinterpret_cast<CNodeObject*>(item);
            cnodelist_link_tail_raw(self, cn);
            attach_node_to_graph_meta(self, cn);
            Py_DECREF(item);
        }
        Py_DECREF(it);
        if (PyErr_Occurred()) {
            Py_DECREF(self);
            return nullptr;
        }
    }
    return reinterpret_cast<PyObject*>(self);
}

static int cnodelist_traverse(CNodeListObject* self, visitproc visit, void* arg) {
    Py_VISIT(self->graph);
    for (CNodeObject* cur = self->head; cur != nullptr; cur = cur->next) {
        Py_VISIT(cur);
    }
    return 0;
}

static int cnodelist_clear(CNodeListObject* self) {
    CNodeObject* cur = self->head;
    self->head = nullptr;
    self->tail = nullptr;
    self->size = 0;
    self->gen++;
    self->plan_version++;
    while (cur != nullptr) {
        CNodeObject* nxt = cur->next;
        cur->prev = nullptr;
        cur->next = nullptr;
        cur->owner = nullptr;
        Py_DECREF(cur);
        cur = nxt;
    }
    Py_CLEAR(self->graph);
    if (self->exec_plan) {
        delete self->exec_plan;
        self->exec_plan = nullptr;
    }
    return 0;
}

static void cnodelist_dealloc(CNodeListObject* self) {
    PyObject_GC_UnTrack(self);
    cnodelist_clear(self);
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static Py_ssize_t cnodelist_len(CNodeListObject* self) {
    return self->size;
}

static int cnodelist_bool(CNodeListObject* self) {
    return self->size > 0 ? 1 : 0;
}

static int cnodelist_contains(CNodeListObject* self, PyObject* item) {
    if (!is_cnode(item)) return 0;
    return reinterpret_cast<CNodeObject*>(item)->owner == self ? 1 : 0;
}

static PyObject* cnodelist_iter(CNodeListObject* self) {
    return make_cnodelist_iter(self, false);
}

static PyObject* cnodelist_reversed(CNodeListObject* self, PyObject* /*unused*/) {
    return make_cnodelist_iter(self, true);
}

static PyObject* cnodelist_to_pylist(CNodeListObject* self) {
    PyObject* out = PyList_New(self->size);
    if (!out) return nullptr;
    Py_ssize_t i = 0;
    for (CNodeObject* cur = self->head; cur != nullptr; cur = cur->next) {
        Py_INCREF(cur);
        PyList_SET_ITEM(out, i++, reinterpret_cast<PyObject*>(cur));
    }
    return out;
}

static PyObject* cnodelist_subscript(CNodeListObject* self, PyObject* key) {
    if (PyIndex_Check(key)) {
        Py_ssize_t idx = PyNumber_AsSsize_t(key, PyExc_IndexError);
        if (idx == -1 && PyErr_Occurred()) return nullptr;
        CNodeObject* n = cnodelist_nth(self, idx);
        if (!n) {
            PyErr_SetString(PyExc_IndexError, "node list index out of range");
            return nullptr;
        }
        Py_INCREF(n);
        return reinterpret_cast<PyObject*>(n);
    }
    if (PySlice_Check(key)) {
        PyObject* tmp = cnodelist_to_pylist(self);
        if (!tmp) return nullptr;
        PyObject* sliced = PyObject_GetItem(tmp, key);
        Py_DECREF(tmp);
        return sliced;
    }
    PyErr_SetString(PyExc_TypeError, "node list indices must be integers or slices");
    return nullptr;
}

static int cnodelist_replace_all(CNodeListObject* self, PyObject* iterable) {
    PyObject* seq = PySequence_Fast(iterable, "expected an iterable of Node");
    if (!seq) return -1;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    PyObject** items = PySequence_Fast_ITEMS(seq);

    std::unordered_set<CNodeObject*> new_set;
    new_set.reserve(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (!is_cnode(items[i])) {
            Py_DECREF(seq);
            PyErr_SetString(PyExc_TypeError, "Graph.nodes only accepts Node instances");
            return -1;
        }
        new_set.insert(reinterpret_cast<CNodeObject*>(items[i]));
    }

    // Collect old nodes first with strong refs so detaching doesn't drop them prematurely
    std::vector<CNodeObject*> old_nodes;
    old_nodes.reserve(static_cast<size_t>(self->size));
    for (CNodeObject* cur = self->head; cur != nullptr; cur = cur->next) {
        Py_INCREF(cur);
        old_nodes.push_back(cur);
    }

    // Unlink all old nodes
    while (self->head) {
        cnodelist_unlink_raw(self, self->head, true);
    }
    for (CNodeObject* old_n : old_nodes) {
        if (new_set.find(old_n) == new_set.end()) {
            detach_node_from_graph_meta(self, old_n);
        }
        Py_DECREF(old_n);
    }

    // Link all new nodes in order
    for (Py_ssize_t i = 0; i < n; ++i) {
        auto* cn = reinterpret_cast<CNodeObject*>(items[i]);
        cnodelist_link_tail_raw(self, cn);
        attach_node_to_graph_meta(self, cn);
    }
    self->gen++;
    self->plan_version++;
    Py_DECREF(seq);
    return 0;
}

static int cnodelist_ass_subscript(CNodeListObject* self, PyObject* key, PyObject* value) {
    if (PyIndex_Check(key)) {
        Py_ssize_t idx = PyNumber_AsSsize_t(key, PyExc_IndexError);
        if (idx == -1 && PyErr_Occurred()) return -1;
        CNodeObject* target = cnodelist_nth(self, idx);
        if (!target) {
            PyErr_SetString(PyExc_IndexError, "node list index out of range");
            return -1;
        }
        if (value == nullptr) {
            Py_INCREF(target);
            cnodelist_unlink_raw(self, target, true);
            detach_node_from_graph_meta(self, target);
            Py_DECREF(target);
            return 0;
        }
        if (!is_cnode(value)) {
            PyErr_SetString(PyExc_TypeError, "Graph.nodes only accepts Node instances");
            return -1;
        }
        auto* repl = reinterpret_cast<CNodeObject*>(value);
        if (repl == target) return 0;
        Py_INCREF(target);
        cnodelist_link_before_raw(self, target, repl);
        cnodelist_unlink_raw(self, target, true);
        detach_node_from_graph_meta(self, target);
        attach_node_to_graph_meta(self, repl);
        Py_DECREF(target);
        return 0;
    }
    if (PySlice_Check(key)) {
        PyObject* tmp = cnodelist_to_pylist(self);
        if (!tmp) return -1;
        int rc = (value == nullptr) ? PyObject_DelItem(tmp, key) : PyObject_SetItem(tmp, key, value);
        if (rc < 0) {
            Py_DECREF(tmp);
            return -1;
        }
        rc = cnodelist_replace_all(self, tmp);
        Py_DECREF(tmp);
        return rc;
    }
    PyErr_SetString(PyExc_TypeError, "node list indices must be integers or slices");
    return -1;
}

static PyObject* cnodelist_richcompare(PyObject* a, PyObject* b, int op) {
    if (op != Py_EQ && op != Py_NE) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    auto* la = reinterpret_cast<CNodeListObject*>(a);
    PyObject* list_a = cnodelist_to_pylist(la);
    if (!list_a) return nullptr;
    PyObject* rhs = b;
    PyObject* owned_rhs = nullptr;
    if (Py_TYPE(b) == &CNodeListType) {
        owned_rhs = cnodelist_to_pylist(reinterpret_cast<CNodeListObject*>(b));
        if (!owned_rhs) { Py_DECREF(list_a); return nullptr; }
        rhs = owned_rhs;
    }
    PyObject* res = PyObject_RichCompare(list_a, rhs, op);
    Py_DECREF(list_a);
    Py_XDECREF(owned_rhs);
    return res;
}

static PyObject* cnodelist_repr(CNodeListObject* self) {
    PyObject* tmp = cnodelist_to_pylist(self);
    if (!tmp) return nullptr;
    PyObject* r = PyObject_Repr(tmp);
    Py_DECREF(tmp);
    return r;
}

static PyObject* cnodelist_py_append(CNodeListObject* self, PyObject* node_obj) {
    if (!is_cnode(node_obj)) {
        PyErr_SetString(PyExc_TypeError, "Graph.nodes.append expects a Node");
        return nullptr;
    }
    auto* cn = reinterpret_cast<CNodeObject*>(node_obj);
    cnodelist_link_tail_raw(self, cn);
    attach_node_to_graph_meta(self, cn);
    Py_RETURN_NONE;
}

static PyObject* cnodelist_py_extend(CNodeListObject* self, PyObject* iterable) {
    PyObject* it = PyObject_GetIter(iterable);
    if (!it) return nullptr;
    PyObject* item = nullptr;
    while ((item = PyIter_Next(it)) != nullptr) {
        if (!is_cnode(item)) {
            Py_DECREF(item);
            Py_DECREF(it);
            PyErr_SetString(PyExc_TypeError, "Graph.nodes.extend expects Nodes");
            return nullptr;
        }
        auto* cn = reinterpret_cast<CNodeObject*>(item);
        cnodelist_link_tail_raw(self, cn);
        attach_node_to_graph_meta(self, cn);
        Py_DECREF(item);
    }
    Py_DECREF(it);
    if (PyErr_Occurred()) return nullptr;
    Py_RETURN_NONE;
}

static PyObject* cnodelist_py_insert(CNodeListObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "insert(index, node)");
        return nullptr;
    }
    Py_ssize_t idx = PyNumber_AsSsize_t(args[0], PyExc_OverflowError);
    if (idx == -1 && PyErr_Occurred()) return nullptr;
    if (!is_cnode(args[1])) {
        PyErr_SetString(PyExc_TypeError, "Graph.nodes.insert expects a Node");
        return nullptr;
    }
    auto* cn = reinterpret_cast<CNodeObject*>(args[1]);
    if (idx < 0) {
        idx += self->size;
        if (idx < 0) idx = 0;
    }
    if (idx >= self->size) {
        cnodelist_link_tail_raw(self, cn);
    } else if (idx == 0) {
        cnodelist_link_before_raw(self, nullptr, cn);
    } else {
        CNodeObject* anchor = cnodelist_nth(self, idx);
        cnodelist_link_before_raw(self, anchor, cn);
    }
    attach_node_to_graph_meta(self, cn);
    Py_RETURN_NONE;
}

// Fast O(1) anchor-based insertion methods used by Graph.inserting_before / inserting_after
static PyObject* cnodelist_insert_before_node(CNodeListObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "insert_before_node(anchor, node)");
        return nullptr;
    }
    CNodeObject* anchor = nullptr;
    if (args[0] != Py_None) {
        if (!is_cnode(args[0])) {
            PyErr_SetString(PyExc_TypeError, "anchor must be Node or None");
            return nullptr;
        }
        anchor = reinterpret_cast<CNodeObject*>(args[0]);
        if (anchor->owner != self) {
            set_graph_error("insertion anchor was erased or belongs to another graph");
            return nullptr;
        }
    }
    if (!is_cnode(args[1])) {
        PyErr_SetString(PyExc_TypeError, "node must be Node");
        return nullptr;
    }
    auto* cn = reinterpret_cast<CNodeObject*>(args[1]);
    cnodelist_link_before_raw(self, anchor, cn);
    attach_node_to_graph_meta(self, cn);
    Py_RETURN_NONE;
}

static PyObject* cnodelist_insert_after_node(CNodeListObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "insert_after_node(anchor, node)");
        return nullptr;
    }
    CNodeObject* anchor = nullptr;
    if (args[0] != Py_None) {
        if (!is_cnode(args[0])) {
            PyErr_SetString(PyExc_TypeError, "anchor must be Node or None");
            return nullptr;
        }
        anchor = reinterpret_cast<CNodeObject*>(args[0]);
        if (anchor->owner != self) {
            set_graph_error("insertion anchor was erased or belongs to another graph");
            return nullptr;
        }
    }
    if (!is_cnode(args[1])) {
        PyErr_SetString(PyExc_TypeError, "node must be Node");
        return nullptr;
    }
    auto* cn = reinterpret_cast<CNodeObject*>(args[1]);
    cnodelist_link_after_raw(self, anchor, cn);
    attach_node_to_graph_meta(self, cn);
    Py_RETURN_NONE;
}

// Fast O(1) move (used by Node.prepend / Node.append — no graph detach/attach needed!)
static PyObject* cnodelist_move_before_node(CNodeListObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2 || !is_cnode(args[0]) || !is_cnode(args[1])) {
        PyErr_SetString(PyExc_TypeError, "move_before_node(anchor, node)");
        return nullptr;
    }
    auto* anchor = reinterpret_cast<CNodeObject*>(args[0]);
    auto* node = reinterpret_cast<CNodeObject*>(args[1]);
    if (anchor->owner != self || node->owner != self) {
        set_graph_error("nodes must belong to the same graph");
        return nullptr;
    }
    if (anchor != node) {
        cnodelist_link_before_raw(self, anchor, node);
    }
    Py_RETURN_NONE;
}

static PyObject* cnodelist_move_after_node(CNodeListObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2 || !is_cnode(args[0]) || !is_cnode(args[1])) {
        PyErr_SetString(PyExc_TypeError, "move_after_node(anchor, node)");
        return nullptr;
    }
    auto* anchor = reinterpret_cast<CNodeObject*>(args[0]);
    auto* node = reinterpret_cast<CNodeObject*>(args[1]);
    if (anchor->owner != self || node->owner != self) {
        set_graph_error("nodes must belong to the same graph");
        return nullptr;
    }
    if (anchor != node) {
        cnodelist_link_after_raw(self, anchor, node);
    }
    Py_RETURN_NONE;
}

// Fast O(1) unlink (used by Graph._remove_node)
static PyObject* cnodelist_unlink_node(CNodeListObject* self, PyObject* node_obj) {
    if (!is_cnode(node_obj)) {
        PyErr_SetString(PyExc_TypeError, "unlink_node expects a Node");
        return nullptr;
    }
    auto* cn = reinterpret_cast<CNodeObject*>(node_obj);
    if (cn->owner != self) {
        set_graph_error("attempting to remove node from the wrong graph");
        return nullptr;
    }
    Py_INCREF(cn);
    cnodelist_unlink_raw(self, cn, true);
    detach_node_from_graph_meta(self, cn);
    Py_DECREF(cn);
    Py_RETURN_NONE;
}

static PyObject* cnodelist_py_remove(CNodeListObject* self, PyObject* node_obj) {
    if (!is_cnode(node_obj) || reinterpret_cast<CNodeObject*>(node_obj)->owner != self) {
        PyErr_SetString(PyExc_ValueError, "node not in graph.nodes");
        return nullptr;
    }
    auto* cn = reinterpret_cast<CNodeObject*>(node_obj);
    Py_INCREF(cn);
    cnodelist_unlink_raw(self, cn, true);
    detach_node_from_graph_meta(self, cn);
    Py_DECREF(cn);
    Py_RETURN_NONE;
}

static PyObject* cnodelist_py_pop(CNodeListObject* self, PyObject* const* args, Py_ssize_t nargs) {
    Py_ssize_t idx = -1;
    if (nargs == 1) {
        idx = PyNumber_AsSsize_t(args[0], PyExc_IndexError);
        if (idx == -1 && PyErr_Occurred()) return nullptr;
    } else if (nargs > 1) {
        PyErr_SetString(PyExc_TypeError, "pop([index])");
        return nullptr;
    }
    CNodeObject* n = cnodelist_nth(self, idx);
    if (!n) {
        PyErr_SetString(PyExc_IndexError, "pop index out of range");
        return nullptr;
    }
    Py_INCREF(n);
    cnodelist_unlink_raw(self, n, true);
    detach_node_from_graph_meta(self, n);
    return reinterpret_cast<PyObject*>(n);
}

static PyObject* cnodelist_py_clear(CNodeListObject* self, PyObject* /*unused*/) {
    std::vector<CNodeObject*> old;
    old.reserve(static_cast<size_t>(self->size));
    while (self->head) {
        CNodeObject* n = self->head;
        Py_INCREF(n);
        old.push_back(n);
        cnodelist_unlink_raw(self, n, true);
    }
    for (CNodeObject* n : old) {
        detach_node_from_graph_meta(self, n);
        Py_DECREF(n);
    }
    Py_RETURN_NONE;
}

static PyObject* cnodelist_py_index(CNodeListObject* self, PyObject* node_obj) {
    if (!is_cnode(node_obj) || reinterpret_cast<CNodeObject*>(node_obj)->owner != self) {
        PyErr_SetString(PyExc_ValueError, "node is not in list");
        return nullptr;
    }
    cnodelist_ensure_ordinals(self);
    return PyLong_FromLongLong(reinterpret_cast<CNodeObject*>(node_obj)->ord);
}

static PyObject* cnodelist_py_reverse(CNodeListObject* self, PyObject* /*unused*/) {
    CNodeObject* cur = self->head;
    self->head = self->tail;
    self->tail = cur;
    while (cur) {
        CNodeObject* nxt = cur->next;
        cur->next = cur->prev;
        cur->prev = nxt;
        cur = nxt;
    }
    self->gen++;
    self->plan_version++;
    Py_RETURN_NONE;
}

static PyObject* cnodelist_py_sort(CNodeListObject* self, PyObject* args, PyObject* kwds) {
    PyObject* tmp = cnodelist_to_pylist(self);
    if (!tmp) return nullptr;
    PyObject* sort_method = PyObject_GetAttrString(tmp, "sort");
    if (!sort_method) { Py_DECREF(tmp); return nullptr; }
    PyObject* r = PyObject_Call(sort_method, args, kwds);
    Py_DECREF(sort_method);
    if (!r) { Py_DECREF(tmp); return nullptr; }
    Py_DECREF(r);
    int rc = cnodelist_replace_all(self, tmp);
    Py_DECREF(tmp);
    if (rc < 0) return nullptr;
    Py_RETURN_NONE;
}

static PyObject* cnodelist_py_copy(CNodeListObject* self, PyObject* /*unused*/) {
    return cnodelist_to_pylist(self);
}

static PyObject* cnodelist_py_reduce(CNodeListObject* self, PyObject* /*unused*/) {
    PyObject* tup = PyTuple_New(self->size);
    if (!tup) return nullptr;
    Py_ssize_t i = 0;
    for (CNodeObject* cur = self->head; cur != nullptr; cur = cur->next) {
        Py_INCREF(cur);
        PyTuple_SET_ITEM(tup, i++, reinterpret_cast<PyObject*>(cur));
    }
    PyObject* args = PyTuple_Pack(2, self->graph, tup);
    Py_DECREF(tup);
    if (!args) return nullptr;
    PyObject* res = PyTuple_Pack(2, reinterpret_cast<PyObject*>(Py_TYPE(self)), args);
    Py_DECREF(args);
    return res;
}

static PyObject* cnodelist_py_iadd(CNodeListObject* self, PyObject* other) {
    PyObject* r = cnodelist_py_extend(self, other);
    if (!r) return nullptr;
    Py_DECREF(r);
    Py_INCREF(self);
    return reinterpret_cast<PyObject*>(self);
}

static PyObject* cnodelist_py_node_ord(CNodeListObject* self, PyObject* node_obj) {
    if (!is_cnode(node_obj)) Py_RETURN_NONE;
    auto* cn = reinterpret_cast<CNodeObject*>(node_obj);
    if (cn->owner != self) Py_RETURN_NONE;
    cnodelist_ensure_ordinals(self);
    return PyLong_FromLongLong(cn->ord);
}

static PyObject* cnodelist_get_graph(CNodeListObject* self, void*) {
    Py_INCREF(self->graph);
    return self->graph;
}

static int cnodelist_set_graph(CNodeListObject* self, PyObject* val, void*) {
    if (!val) val = Py_None;
    Py_INCREF(val);
    Py_XSETREF(self->graph, val);
    return 0;
}

static PySequenceMethods cnodelist_as_sequence = {
    (lenfunc)cnodelist_len,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    (objobjproc)cnodelist_contains,
    (binaryfunc)cnodelist_py_iadd,
    nullptr,
};

static PyMappingMethods cnodelist_as_mapping = {
    (lenfunc)cnodelist_len,
    (binaryfunc)cnodelist_subscript,
    (objobjargproc)cnodelist_ass_subscript,
};

static PyNumberMethods cnodelist_as_number = {
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    nullptr,
    (inquiry)cnodelist_bool,
};

static PyGetSetDef cnodelist_getset[] = {
    {"graph", (getter)cnodelist_get_graph, (setter)cnodelist_set_graph, nullptr, nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr}
};

static PyMethodDef cnodelist_methods[] = {
    {"append", (PyCFunction)cnodelist_py_append, METH_O, nullptr},
    {"extend", (PyCFunction)cnodelist_py_extend, METH_O, nullptr},
    {"insert", (PyCFunction)cnodelist_py_insert, METH_FASTCALL, nullptr},
    {"insert_before_node", (PyCFunction)cnodelist_insert_before_node, METH_FASTCALL, nullptr},
    {"insert_after_node", (PyCFunction)cnodelist_insert_after_node, METH_FASTCALL, nullptr},
    {"move_before_node", (PyCFunction)cnodelist_move_before_node, METH_FASTCALL, nullptr},
    {"move_after_node", (PyCFunction)cnodelist_move_after_node, METH_FASTCALL, nullptr},
    {"unlink_node", (PyCFunction)cnodelist_unlink_node, METH_O, nullptr},
    {"remove", (PyCFunction)cnodelist_py_remove, METH_O, nullptr},
    {"pop", (PyCFunction)cnodelist_py_pop, METH_FASTCALL, nullptr},
    {"clear", (PyCFunction)cnodelist_py_clear, METH_NOARGS, nullptr},
    {"index", (PyCFunction)cnodelist_py_index, METH_O, nullptr},
    {"reverse", (PyCFunction)cnodelist_py_reverse, METH_NOARGS, nullptr},
    {"sort", (PyCFunction)cnodelist_py_sort, METH_VARARGS | METH_KEYWORDS, nullptr},
    {"copy", (PyCFunction)cnodelist_py_copy, METH_NOARGS, nullptr},
    {"node_ord", (PyCFunction)cnodelist_py_node_ord, METH_O, nullptr},
    {"__reversed__", (PyCFunction)cnodelist_reversed, METH_NOARGS, nullptr},
    {"__reduce__", (PyCFunction)cnodelist_py_reduce, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

PyTypeObject CNodeListType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "tensorplay._C._graph._CNodeList",
    sizeof(CNodeListObject),
    0,
    (destructor)cnodelist_dealloc,
    0, nullptr, nullptr, nullptr,
    (reprfunc)cnodelist_repr,
    &cnodelist_as_number,
    &cnodelist_as_sequence,
    &cnodelist_as_mapping,
    nullptr, nullptr, nullptr,
    PyObject_GenericGetAttr, PyObject_GenericSetAttr, nullptr,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_GC,
    "O(1) C++ intrusive doubly-linked node list for tensorplay.graph.Graph.",
    (traverseproc)cnodelist_traverse,
    (inquiry)cnodelist_clear,
    cnodelist_richcompare,
    0,
    (getiterfunc)cnodelist_iter,
    nullptr,
    cnodelist_methods,
    nullptr,
    cnodelist_getset,
    nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
    cnodelist_new,
};

// ---------------------------------------------------------------------------
// 4. CNamespaceObject -- O(1) Unique Name Allocator (zero Python regex)
// ---------------------------------------------------------------------------
struct CNamespaceState {
    std::unordered_set<std::string> used_names;
    std::unordered_map<std::string, int64_t> next_suffix;
    std::unordered_map<std::string, std::vector<PyObject*>> name_to_objs; // borrowed; kept alive in obj_to_name/id_to_name
    std::unordered_map<uintptr_t, std::string> id_to_name;
    std::unordered_map<std::string, std::vector<uintptr_t>> name_to_ids;
};

struct CNamespaceObject {
    PyObject_HEAD
    PyObject* obj_to_name; // Python dict {obj: PyUnicode}
    CNamespaceState* st;
};

static PyObject* cns_new(PyTypeObject* type, PyObject*, PyObject*) {
    auto* self = reinterpret_cast<CNamespaceObject*>(type->tp_alloc(type, 0));
    if (!self) return nullptr;
    self->obj_to_name = PyDict_New();
    if (!self->obj_to_name) {
        Py_DECREF(self);
        return nullptr;
    }
    self->st = new CNamespaceState();
    return reinterpret_cast<PyObject*>(self);
}

static int cns_traverse(CNamespaceObject* self, visitproc visit, void* arg) {
    Py_VISIT(self->obj_to_name);
    return 0;
}

static int cns_clear(CNamespaceObject* self) {
    Py_CLEAR(self->obj_to_name);
    if (self->st) {
        self->st->used_names.clear();
        self->st->next_suffix.clear();
        self->st->name_to_objs.clear();
        self->st->id_to_name.clear();
        self->st->name_to_ids.clear();
    }
    return 0;
}

static void cns_dealloc(CNamespaceObject* self) {
    PyObject_GC_UnTrack(self);
    cns_clear(self);
    delete self->st;
    self->st = nullptr;
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static inline bool is_ascii_alnum_under(unsigned char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

// Fast ASCII sanitize matching _utils._sanitize_name + Graph._Namespace rules
static std::string sanitize_candidate_cpp(const char* raw, Py_ssize_t len) {
    if (len == 0) return "_unnamed";
    std::string out;
    out.reserve(static_cast<size_t>(len) + 2);
    for (Py_ssize_t i = 0; i < len; ++i) {
        unsigned char c = static_cast<unsigned char>(raw[i]);
        out.push_back(is_ascii_alnum_under(c) ? static_cast<char>(c) : '_');
    }
    if (out.empty()) return "_unnamed";
    if (out[0] >= '0' && out[0] <= '9') {
        out.insert(out.begin(), '_');
    }
    return out;
}

// Split ^([a-zA-Z_][0-9a-zA-Z_]*?)(?:_(\d+))?$
static void split_base_suffix(const std::string& cand, std::string& base, bool& has_suffix, int64_t& suffix_val) {
    has_suffix = false;
    suffix_val = 0;
    size_t n = cand.size();
    // Find last '_' where everything after is digits and len > 0 and at least 1 char before '_'
    size_t pos = n;
    while (pos > 0 && cand[pos - 1] >= '0' && cand[pos - 1] <= '9') {
        --pos;
    }
    if (pos < n && pos >= 2 && cand[pos - 1] == '_') {
        // Parse digits safely (avoid int64 overflow)
        int64_t v = 0;
        bool ok = (n - pos) <= 18;
        if (ok) {
            for (size_t i = pos; i < n; ++i) {
                v = v * 10 + (cand[i] - '0');
            }
            base.assign(cand, 0, pos - 1);
            has_suffix = true;
            suffix_val = v;
            return;
        }
    }
    base = cand;
}

static PyObject* cns_lookup_internal(CNamespaceObject* self, PyObject* obj) {
    Py_hash_t h = PyObject_Hash(obj);
    if (h != -1) {
        PyObject* found = PyDict_GetItem(self->obj_to_name, obj); // borrowed
        if (found) {
            Py_INCREF(found);
            return found;
        }
        return nullptr;
    }
    PyErr_Clear();
    auto it = self->st->id_to_name.find(reinterpret_cast<uintptr_t>(obj));
    if (it != self->st->id_to_name.end()) {
        return PyUnicode_FromStringAndSize(it->second.data(), static_cast<Py_ssize_t>(it->second.size()));
    }
    return nullptr;
}

static void cns_remember_internal(CNamespaceObject* self, PyObject* obj, PyObject* py_name, const std::string& name_str) {
    Py_hash_t h = PyObject_Hash(obj);
    if (h != -1) {
        PyDict_SetItem(self->obj_to_name, obj, py_name);
        self->st->name_to_objs[name_str].push_back(obj);
    } else {
        PyErr_Clear();
        uintptr_t uid = reinterpret_cast<uintptr_t>(obj);
        self->st->id_to_name[uid] = name_str;
        self->st->name_to_ids[name_str].push_back(uid);
    }
}

static PyObject* cns_py_lookup(CNamespaceObject* self, PyObject* obj) {
    PyObject* res = cns_lookup_internal(self, obj);
    if (res) return res;
    Py_RETURN_NONE;
}

static PyObject* cns_py_create_name(CNamespaceObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 2) {
        PyErr_SetString(PyExc_TypeError, "create_name(candidate, obj=None)");
        return nullptr;
    }
    PyObject* cand_obj = args[0];
    PyObject* obj = (nargs == 2) ? args[1] : Py_None;
    if (obj != Py_None) {
        PyObject* existing = cns_lookup_internal(self, obj);
        if (existing) return existing;
    }
    PyObject* cand_str_obj = PyUnicode_Check(cand_obj) ? cand_obj : PyObject_Str(cand_obj);
    if (!cand_str_obj) return nullptr;
    Py_ssize_t raw_len = 0;
    const char* raw_ptr = PyUnicode_AsUTF8AndSize(cand_str_obj, &raw_len);
    if (!raw_ptr) {
        if (cand_str_obj != cand_obj) Py_DECREF(cand_str_obj);
        return nullptr;
    }

    std::string cand = sanitize_candidate_cpp(raw_ptr, raw_len);
    if (cand_str_obj != cand_obj) Py_DECREF(cand_str_obj);

    // Match _sanitize_name keyword check + _Namespace illegal name check
    std::string base;
    bool has_suffix = false;
    int64_t suffix_num = 0;
    split_base_suffix(cand, base, has_suffix, suffix_num);

    bool is_illegal = g_illegal_names.find(cand) != g_illegal_names.end();
    if (is_illegal) {
        suffix_num = has_suffix ? (suffix_num + 1) : 0;
        has_suffix = true;
        cand = base + "_" + std::to_string(suffix_num);
    }

    auto& used = self->st->used_names;
    if (used.find(cand) != used.end()) {
        int64_t num = has_suffix ? (suffix_num + 1) : 0;
        auto hint_it = self->st->next_suffix.find(base);
        if (hint_it != self->st->next_suffix.end() && hint_it->second > num) {
            num = hint_it->second;
        }
        while (true) {
            cand = base + "_" + std::to_string(num);
            if (used.find(cand) == used.end()) {
                self->st->next_suffix[base] = num + 1;
                break;
            }
            ++num;
        }
    }
    used.insert(cand);
    PyObject* py_name = PyUnicode_FromStringAndSize(cand.data(), static_cast<Py_ssize_t>(cand.size()));
    if (!py_name) return nullptr;
    if (obj != Py_None) {
        cns_remember_internal(self, obj, py_name, cand);
    }
    return py_name;
}

static PyObject* cns_py_release_name(CNamespaceObject* self, PyObject* name_obj) {
    Py_ssize_t len = 0;
    const char* s = PyUnicode_AsUTF8AndSize(name_obj, &len);
    if (!s) return nullptr;
    std::string name_str(s, static_cast<size_t>(len));
    self->st->used_names.erase(name_str);

    // Reset next_suffix hint for this base so released names can be reclaimed!
    std::string base;
    bool has_suffix = false;
    int64_t suffix_num = 0;
    split_base_suffix(name_str, base, has_suffix, suffix_num);
    if (has_suffix) {
        auto it = self->st->next_suffix.find(base);
        if (it != self->st->next_suffix.end() && suffix_num < it->second) {
            it->second = suffix_num;
        }
    } else {
        self->st->next_suffix.erase(base);
    }

    // O(1) reverse cleanup!
    auto oit = self->st->name_to_objs.find(name_str);
    if (oit != self->st->name_to_objs.end()) {
        for (PyObject* obj : oit->second) {
            PyObject* cur = PyDict_GetItem(self->obj_to_name, obj);
            if (cur && PyUnicode_Compare(cur, name_obj) == 0) {
                PyDict_DelItem(self->obj_to_name, obj);
            }
        }
        self->st->name_to_objs.erase(oit);
    }
    auto iit = self->st->name_to_ids.find(name_str);
    if (iit != self->st->name_to_ids.end()) {
        for (uintptr_t uid : iit->second) {
            auto f = self->st->id_to_name.find(uid);
            if (f != self->st->id_to_name.end() && f->second == name_str) {
                self->st->id_to_name.erase(f);
            }
        }
        self->st->name_to_ids.erase(iit);
    }
    Py_RETURN_NONE;
}

static PyObject* cns_py_associate(CNamespaceObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "associate_name_with_obj(name, obj)");
        return nullptr;
    }
    PyObject* name_obj = args[0];
    PyObject* obj = args[1];
    PyObject* existing = cns_lookup_internal(self, obj);
    if (existing) {
        int eq = PyObject_RichCompareBool(existing, name_obj, Py_EQ);
        Py_DECREF(existing);
        if (eq != 1) {
            PyErr_SetString(PyExc_AssertionError, "object already has a different name");
            return nullptr;
        }
    }
    Py_ssize_t len = 0;
    const char* s = PyUnicode_AsUTF8AndSize(name_obj, &len);
    if (!s) return nullptr;
    std::string name_str(s, static_cast<size_t>(len));
    self->st->used_names.insert(name_str);
    cns_remember_internal(self, obj, name_obj, name_str);
    Py_RETURN_NONE;
}

static PyObject* cns_py_rename_object(CNamespaceObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "_rename_object(obj, name)");
        return nullptr;
    }
    PyObject* obj = args[0];
    PyObject* name_obj = args[1];
    Py_ssize_t len = 0;
    const char* s = PyUnicode_AsUTF8AndSize(name_obj, &len);
    if (!s) return nullptr;
    std::string name_str(s, static_cast<size_t>(len));
    self->st->used_names.insert(name_str);
    cns_remember_internal(self, obj, name_obj, name_str);
    Py_RETURN_NONE;
}

static PyMethodDef cns_methods[] = {
    {"_lookup", (PyCFunction)cns_py_lookup, METH_O, nullptr},
    {"create_name", (PyCFunction)cns_py_create_name, METH_FASTCALL, nullptr},
    {"release_name", (PyCFunction)cns_py_release_name, METH_O, nullptr},
    {"associate_name_with_obj", (PyCFunction)cns_py_associate, METH_FASTCALL, nullptr},
    {"_rename_object", (PyCFunction)cns_py_rename_object, METH_FASTCALL, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

PyTypeObject CNamespaceType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "tensorplay._C._graph.Namespace",
    sizeof(CNamespaceObject),
    0,
    (destructor)cns_dealloc,
    0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    nullptr, nullptr, nullptr,
    PyObject_GenericGetAttr, PyObject_GenericSetAttr, nullptr,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_GC,
    "O(1) C++ unique identifier namespace for graph nodes and codegen.",
    (traverseproc)cns_traverse,
    (inquiry)cns_clear,
    nullptr, 0, nullptr, nullptr,
    cns_methods, nullptr, nullptr,
    nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
    cns_new,
};

// ---------------------------------------------------------------------------
// 5. Fast C++ Tree/Arg Traversal: map_arg, iter_nodes, update_args_kwargs,
//    replace_input_with, replace_all_uses_with, lint, dce, compute_last_uses
// ---------------------------------------------------------------------------

// Recursively replace Proxy -> proxy.node AND collect input nodes into inp_dict
// Returns a NEW ref to the (possibly normalized) object. If nothing changed,
// returns a new ref to `val` directly (zero container allocation on fast path!).
static PyObject* normalize_and_collect_rec(
    PyObject* val, bool normalize_proxies, PyObject* inp_dict, CNodeObject* user_node) {
    if (is_cnode(val)) {
        if (inp_dict) {
            if (PyDict_SetItem(inp_dict, val, Py_None) < 0) return nullptr;
        }
        if (user_node) {
            if (!users_add_node(reinterpret_cast<CNodeObject*>(val),
                                reinterpret_cast<PyObject*>(user_node))) {
                return nullptr;
            }
        }
        Py_INCREF(val);
        return val;
    }
    if (normalize_proxies && is_proxy(val)) {
        PyObject* node_obj = PyObject_GetAttr(val, g_str_node_attr);
        if (!node_obj) return nullptr;
        if (is_cnode(node_obj)) {
            if (inp_dict && PyDict_SetItem(inp_dict, node_obj, Py_None) < 0) {
                Py_DECREF(node_obj);
                return nullptr;
            }
            if (user_node && !users_add_node(reinterpret_cast<CNodeObject*>(node_obj),
                                             reinterpret_cast<PyObject*>(user_node))) {
                Py_DECREF(node_obj);
                return nullptr;
            }
        }
        return node_obj; // already a new ref
    }
    if (PyTuple_Check(val)) {
        Py_ssize_t n = PyTuple_GET_SIZE(val);
        if (n == 0) {
            Py_INCREF(val);
            return val;
        }
        bool changed = false;
        PyObject* stack_buf[16];
        std::vector<PyObject*> heap_buf;
        PyObject** items = (n <= 16) ? stack_buf : (heap_buf.resize(static_cast<size_t>(n)), heap_buf.data());
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* orig = PyTuple_GET_ITEM(val, i);
            PyObject* mapped = normalize_and_collect_rec(orig, normalize_proxies, inp_dict, user_node);
            if (!mapped) {
                for (Py_ssize_t j = 0; j < i; ++j) Py_DECREF(items[j]);
                return nullptr;
            }
            if (mapped != orig) changed = true;
            items[i] = mapped;
        }
        if (!changed) {
            for (Py_ssize_t i = 0; i < n; ++i) Py_DECREF(items[i]);
            Py_INCREF(val);
            return val;
        }
        PyObject* res = PyTuple_New(n);
        if (!res) {
            for (Py_ssize_t i = 0; i < n; ++i) Py_DECREF(items[i]);
            return nullptr;
        }
        for (Py_ssize_t i = 0; i < n; ++i) PyTuple_SET_ITEM(res, i, items[i]);
        if (!PyTuple_CheckExact(val)) {
            // Preserve NamedTuple or tuple subclass
            PyTypeObject* tp = Py_TYPE(val);
            PyObject* built = nullptr;
            if (PyObject_HasAttr(val, g_str_fields_attr)) {
                built = PyObject_CallObject(reinterpret_cast<PyObject*>(tp), res);
            } else {
                built = PyObject_CallOneArg(reinterpret_cast<PyObject*>(tp), res);
                if (!built) {
                    PyErr_Clear();
                    return res;
                }
            }
            Py_DECREF(res);
            return built;
        }
        return res;
    }
    if (PyList_Check(val)) {
        Py_ssize_t n = PyList_GET_SIZE(val);
        if (n == 0) {
            Py_INCREF(val);
            return val;
        }
        bool changed = false;
        PyObject* stack_buf[16];
        std::vector<PyObject*> heap_buf;
        PyObject** items = (n <= 16) ? stack_buf : (heap_buf.resize(static_cast<size_t>(n)), heap_buf.data());
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* orig = PyList_GET_ITEM(val, i);
            PyObject* mapped = normalize_and_collect_rec(orig, normalize_proxies, inp_dict, user_node);
            if (!mapped) {
                for (Py_ssize_t j = 0; j < i; ++j) Py_DECREF(items[j]);
                return nullptr;
            }
            if (mapped != orig) changed = true;
            items[i] = mapped;
        }
        if (!changed) {
            for (Py_ssize_t i = 0; i < n; ++i) Py_DECREF(items[i]);
            Py_INCREF(val);
            return val;
        }
        PyObject* res = PyList_New(n);
        if (!res) {
            for (Py_ssize_t i = 0; i < n; ++i) Py_DECREF(items[i]);
            return nullptr;
        }
        for (Py_ssize_t i = 0; i < n; ++i) PyList_SET_ITEM(res, i, items[i]);
        if (!PyList_CheckExact(val)) {
            PyObject* built = PyObject_CallOneArg(reinterpret_cast<PyObject*>(Py_TYPE(val)), res);
            if (built) {
                Py_DECREF(res);
                return built;
            }
            PyErr_Clear();
        }
        return res;
    }
    if (PyDict_Check(val)) {
        if (PyDict_GET_SIZE(val) == 0) {
            Py_INCREF(val);
            return val;
        }
        bool changed = false;
        std::vector<std::pair<PyObject*, PyObject*>> pairs;
        pairs.reserve(static_cast<size_t>(PyDict_GET_SIZE(val)));
        PyObject* k = nullptr;
        PyObject* v = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(val, &pos, &k, &v)) {
            PyObject* mv = normalize_and_collect_rec(v, normalize_proxies, inp_dict, user_node);
            if (!mv) {
                for (auto& p : pairs) Py_DECREF(p.second);
                return nullptr;
            }
            if (mv != v) changed = true;
            pairs.emplace_back(k, mv);
        }
        if (!changed) {
            for (auto& p : pairs) Py_DECREF(p.second);
            Py_INCREF(val);
            return val;
        }
        PyObject* res = PyDict_New();
        if (!res) {
            for (auto& p : pairs) Py_DECREF(p.second);
            return nullptr;
        }
        for (auto& p : pairs) {
            int rc = PyDict_SetItem(res, p.first, p.second);
            Py_DECREF(p.second);
            if (rc < 0) {
                Py_DECREF(res);
                return nullptr;
            }
        }
        if (!PyDict_CheckExact(val)) {
            PyObject* built = PyObject_CallOneArg(reinterpret_cast<PyObject*>(Py_TYPE(val)), res);
            if (built) {
                Py_DECREF(res);
                return built;
            }
            PyErr_Clear();
        }
        return res;
    }
    if (PySlice_Check(val)) {
        auto* sl = reinterpret_cast<PySliceObject*>(val);
        PyObject* s = normalize_and_collect_rec(sl->start, normalize_proxies, inp_dict, user_node);
        if (!s) return nullptr;
        PyObject* e = normalize_and_collect_rec(sl->stop, normalize_proxies, inp_dict, user_node);
        if (!e) { Py_DECREF(s); return nullptr; }
        PyObject* st = normalize_and_collect_rec(sl->step, normalize_proxies, inp_dict, user_node);
        if (!st) { Py_DECREF(s); Py_DECREF(e); return nullptr; }
        if (s == sl->start && e == sl->stop && st == sl->step) {
            Py_DECREF(s); Py_DECREF(e); Py_DECREF(st);
            Py_INCREF(val);
            return val;
        }
        PyObject* res = PySlice_New(s, e, st);
        Py_DECREF(s); Py_DECREF(e); Py_DECREF(st);
        return res;
    }
    Py_INCREF(val);
    return val;
}

static PyObject* py_update_args_kwargs(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    // (node, args_tuple, kwargs_dict, normalize_proxies=False)
    if (nargs < 3 || nargs > 4 || !is_cnode(args[0])) {
        PyErr_SetString(PyExc_TypeError, "update_args_kwargs(node, args, kwargs, normalize_proxies=False)");
        return nullptr;
    }
    auto* node = reinterpret_cast<CNodeObject*>(args[0]);
    PyObject* new_args = args[1];
    PyObject* new_kwargs = args[2];
    bool normalize = (nargs == 4) ? (PyObject_IsTrue(args[3]) == 1) : false;

    if (!PyTuple_Check(new_args)) {
        PyErr_SetString(PyExc_AssertionError, "args must be a tuple");
        return nullptr;
    }
    if (!PyDict_Check(new_kwargs)) {
        PyErr_SetString(PyExc_AssertionError, "kwargs must be a dict");
        return nullptr;
    }

    // Remove node from old input_nodes' users
    if (node->input_nodes && PyDict_Check(node->input_nodes) && PyDict_GET_SIZE(node->input_nodes) > 0) {
        PyObject* k = nullptr;
        PyObject* v = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(node->input_nodes, &pos, &k, &v)) {
            if (is_cnode(k)) {
                users_discard_node(reinterpret_cast<CNodeObject*>(k), reinterpret_cast<PyObject*>(node));
            }
        }
    }

    PyObject* inp_dict = PyDict_New();
    if (!inp_dict) return nullptr;

    PyObject* norm_args = normalize_and_collect_rec(new_args, normalize, inp_dict, node);
    if (!norm_args) {
        Py_DECREF(inp_dict);
        return nullptr;
    }
    PyObject* norm_kwargs = normalize_and_collect_rec(new_kwargs, normalize, inp_dict, node);
    if (!norm_kwargs) {
        Py_DECREF(norm_args);
        Py_DECREF(inp_dict);
        return nullptr;
    }

    Py_XSETREF(node->args, norm_args);
    Py_XSETREF(node->kwargs, norm_kwargs);
    Py_XSETREF(node->input_nodes, inp_dict);
    if (node->owner) node->owner->plan_version++;
    Py_RETURN_NONE;
}

// Fast C++ map_arg(value, fn) and map_aggregate(value, fn)
static PyObject* map_arg_rec(PyObject* val, PyObject* fn, bool aggregate) {
    if (is_cnode(val)) {
        return PyObject_CallOneArg(fn, val);
    }
    if (!aggregate && is_proxy(val)) {
        PyObject* node_obj = PyObject_GetAttr(val, g_str_node_attr);
        if (!node_obj) return nullptr;
        PyObject* res = PyObject_CallOneArg(fn, node_obj);
        Py_DECREF(node_obj);
        return res;
    }
    if (PyTuple_Check(val)) {
        Py_ssize_t n = PyTuple_GET_SIZE(val);
        PyObject* res = PyTuple_New(n);
        if (!res) return nullptr;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* m = map_arg_rec(PyTuple_GET_ITEM(val, i), fn, aggregate);
            if (!m) { Py_DECREF(res); return nullptr; }
            PyTuple_SET_ITEM(res, i, m);
        }
        if (!PyTuple_CheckExact(val)) {
            PyTypeObject* tp = Py_TYPE(val);
            PyObject* built = nullptr;
            if (PyObject_HasAttr(val, g_str_fields_attr)) {
                built = PyObject_CallObject(reinterpret_cast<PyObject*>(tp), res);
            } else {
                built = PyObject_CallOneArg(reinterpret_cast<PyObject*>(tp), res);
                if (!built) { PyErr_Clear(); return res; }
            }
            Py_DECREF(res);
            return built;
        }
        return res;
    }
    if (PyList_Check(val)) {
        Py_ssize_t n = PyList_GET_SIZE(val);
        PyObject* res = PyList_New(n);
        if (!res) return nullptr;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* m = map_arg_rec(PyList_GET_ITEM(val, i), fn, aggregate);
            if (!m) { Py_DECREF(res); return nullptr; }
            PyList_SET_ITEM(res, i, m);
        }
        if (!PyList_CheckExact(val)) {
            PyObject* built = PyObject_CallOneArg(reinterpret_cast<PyObject*>(Py_TYPE(val)), res);
            if (built) { Py_DECREF(res); return built; }
            PyErr_Clear();
        }
        return res;
    }
    if (PyDict_Check(val)) {
        PyObject* res = PyDict_New();
        if (!res) return nullptr;
        PyObject* k = nullptr;
        PyObject* v = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(val, &pos, &k, &v)) {
            PyObject* m = map_arg_rec(v, fn, aggregate);
            if (!m) { Py_DECREF(res); return nullptr; }
            int rc = PyDict_SetItem(res, k, m);
            Py_DECREF(m);
            if (rc < 0) { Py_DECREF(res); return nullptr; }
        }
        if (!PyDict_CheckExact(val)) {
            PyObject* built = PyObject_CallOneArg(reinterpret_cast<PyObject*>(Py_TYPE(val)), res);
            if (built) { Py_DECREF(res); return built; }
            PyErr_Clear();
        }
        return res;
    }
    if (PySlice_Check(val)) {
        auto* sl = reinterpret_cast<PySliceObject*>(val);
        PyObject* s = map_arg_rec(sl->start, fn, aggregate);
        if (!s) return nullptr;
        PyObject* e = map_arg_rec(sl->stop, fn, aggregate);
        if (!e) { Py_DECREF(s); return nullptr; }
        PyObject* st = map_arg_rec(sl->step, fn, aggregate);
        if (!st) { Py_DECREF(s); Py_DECREF(e); return nullptr; }
        PyObject* res = PySlice_New(s, e, st);
        Py_DECREF(s); Py_DECREF(e); Py_DECREF(st);
        return res;
    }
    if (aggregate) {
        return PyObject_CallOneArg(fn, val);
    }
    Py_INCREF(val);
    return val;
}

static PyObject* py_map_arg(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "map_arg(value, fn)");
        return nullptr;
    }
    if (!PyCallable_Check(args[1])) {
        PyErr_SetString(PyExc_AssertionError, "map_arg requires a callable");
        return nullptr;
    }
    return map_arg_rec(args[0], args[1], false);
}

static PyObject* py_map_aggregate(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "map_aggregate(value, fn)");
        return nullptr;
    }
    if (!PyCallable_Check(args[1])) {
        PyErr_SetString(PyExc_AssertionError, "map_aggregate requires a callable");
        return nullptr;
    }
    return map_arg_rec(args[0], args[1], true);
}

// Fast C++ iter_nodes(value) -> list[Node]
static int collect_nodes_rec(PyObject* val, PyObject* out_list) {
    if (is_cnode(val)) {
        return PyList_Append(out_list, val);
    }
    if (PyTuple_Check(val)) {
        Py_ssize_t n = PyTuple_GET_SIZE(val);
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (collect_nodes_rec(PyTuple_GET_ITEM(val, i), out_list) < 0) return -1;
        }
        return 0;
    }
    if (PyList_Check(val)) {
        Py_ssize_t n = PyList_GET_SIZE(val);
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (collect_nodes_rec(PyList_GET_ITEM(val, i), out_list) < 0) return -1;
        }
        return 0;
    }
    if (PyDict_Check(val)) {
        PyObject* k = nullptr;
        PyObject* v = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(val, &pos, &k, &v)) {
            if (collect_nodes_rec(v, out_list) < 0) return -1;
        }
        return 0;
    }
    if (PySlice_Check(val)) {
        auto* sl = reinterpret_cast<PySliceObject*>(val);
        if (collect_nodes_rec(sl->start, out_list) < 0) return -1;
        if (collect_nodes_rec(sl->stop, out_list) < 0) return -1;
        if (collect_nodes_rec(sl->step, out_list) < 0) return -1;
        return 0;
    }
    return 0;
}

static PyObject* py_iter_nodes(PyObject* /*self*/, PyObject* val) {
    PyObject* out = PyList_New(0);
    if (!out) return nullptr;
    if (collect_nodes_rec(val, out) < 0) {
        Py_DECREF(out);
        return nullptr;
    }
    return out;
}

// Fast C++ replace_input_with (zero lambda allocation!)
static PyObject* replace_node_rec(
    PyObject* val, PyObject* old_n, PyObject* new_n, PyObject* inp_dict, CNodeObject* user_node) {
    if (val == old_n) {
        if (PyDict_SetItem(inp_dict, new_n, Py_None) < 0) return nullptr;
        if (!users_add_node(reinterpret_cast<CNodeObject*>(new_n),
                            reinterpret_cast<PyObject*>(user_node))) return nullptr;
        Py_INCREF(new_n);
        return new_n;
    }
    if (is_cnode(val)) {
        if (PyDict_SetItem(inp_dict, val, Py_None) < 0) return nullptr;
        if (!users_add_node(reinterpret_cast<CNodeObject*>(val),
                            reinterpret_cast<PyObject*>(user_node))) return nullptr;
        Py_INCREF(val);
        return val;
    }
    if (PyTuple_Check(val)) {
        Py_ssize_t n = PyTuple_GET_SIZE(val);
        if (n == 0) { Py_INCREF(val); return val; }
        bool changed = false;
        PyObject* stack_buf[16];
        std::vector<PyObject*> heap_buf;
        PyObject** items = (n <= 16) ? stack_buf : (heap_buf.resize(static_cast<size_t>(n)), heap_buf.data());
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* orig = PyTuple_GET_ITEM(val, i);
            PyObject* m = replace_node_rec(orig, old_n, new_n, inp_dict, user_node);
            if (!m) {
                for (Py_ssize_t j = 0; j < i; ++j) Py_DECREF(items[j]);
                return nullptr;
            }
            if (m != orig) changed = true;
            items[i] = m;
        }
        if (!changed) {
            for (Py_ssize_t i = 0; i < n; ++i) Py_DECREF(items[i]);
            Py_INCREF(val);
            return val;
        }
        PyObject* res = PyTuple_New(n);
        if (!res) {
            for (Py_ssize_t i = 0; i < n; ++i) Py_DECREF(items[i]);
            return nullptr;
        }
        for (Py_ssize_t i = 0; i < n; ++i) PyTuple_SET_ITEM(res, i, items[i]);
        if (!PyTuple_CheckExact(val)) {
            PyTypeObject* tp = Py_TYPE(val);
            PyObject* built = PyObject_HasAttr(val, g_str_fields_attr)
                ? PyObject_CallObject(reinterpret_cast<PyObject*>(tp), res)
                : PyObject_CallOneArg(reinterpret_cast<PyObject*>(tp), res);
            if (built) { Py_DECREF(res); return built; }
            PyErr_Clear();
        }
        return res;
    }
    if (PyList_Check(val)) {
        Py_ssize_t n = PyList_GET_SIZE(val);
        if (n == 0) { Py_INCREF(val); return val; }
        bool changed = false;
        PyObject* stack_buf[16];
        std::vector<PyObject*> heap_buf;
        PyObject** items = (n <= 16) ? stack_buf : (heap_buf.resize(static_cast<size_t>(n)), heap_buf.data());
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* orig = PyList_GET_ITEM(val, i);
            PyObject* m = replace_node_rec(orig, old_n, new_n, inp_dict, user_node);
            if (!m) {
                for (Py_ssize_t j = 0; j < i; ++j) Py_DECREF(items[j]);
                return nullptr;
            }
            if (m != orig) changed = true;
            items[i] = m;
        }
        if (!changed) {
            for (Py_ssize_t i = 0; i < n; ++i) Py_DECREF(items[i]);
            Py_INCREF(val);
            return val;
        }
        PyObject* res = PyList_New(n);
        if (!res) {
            for (Py_ssize_t i = 0; i < n; ++i) Py_DECREF(items[i]);
            return nullptr;
        }
        for (Py_ssize_t i = 0; i < n; ++i) PyList_SET_ITEM(res, i, items[i]);
        if (!PyList_CheckExact(val)) {
            PyObject* built = PyObject_CallOneArg(reinterpret_cast<PyObject*>(Py_TYPE(val)), res);
            if (built) { Py_DECREF(res); return built; }
            PyErr_Clear();
        }
        return res;
    }
    if (PyDict_Check(val)) {
        if (PyDict_GET_SIZE(val) == 0) { Py_INCREF(val); return val; }
        bool changed = false;
        std::vector<std::pair<PyObject*, PyObject*>> pairs;
        pairs.reserve(static_cast<size_t>(PyDict_GET_SIZE(val)));
        PyObject* k = nullptr;
        PyObject* v = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(val, &pos, &k, &v)) {
            PyObject* mv = replace_node_rec(v, old_n, new_n, inp_dict, user_node);
            if (!mv) {
                for (auto& p : pairs) Py_DECREF(p.second);
                return nullptr;
            }
            if (mv != v) changed = true;
            pairs.emplace_back(k, mv);
        }
        if (!changed) {
            for (auto& p : pairs) Py_DECREF(p.second);
            Py_INCREF(val);
            return val;
        }
        PyObject* res = PyDict_New();
        if (!res) {
            for (auto& p : pairs) Py_DECREF(p.second);
            return nullptr;
        }
        for (auto& p : pairs) {
            int rc = PyDict_SetItem(res, p.first, p.second);
            Py_DECREF(p.second);
            if (rc < 0) { Py_DECREF(res); return nullptr; }
        }
        if (!PyDict_CheckExact(val)) {
            PyObject* built = PyObject_CallOneArg(reinterpret_cast<PyObject*>(Py_TYPE(val)), res);
            if (built) { Py_DECREF(res); return built; }
            PyErr_Clear();
        }
        return res;
    }
    if (PySlice_Check(val)) {
        auto* sl = reinterpret_cast<PySliceObject*>(val);
        PyObject* s = replace_node_rec(sl->start, old_n, new_n, inp_dict, user_node);
        if (!s) return nullptr;
        PyObject* e = replace_node_rec(sl->stop, old_n, new_n, inp_dict, user_node);
        if (!e) { Py_DECREF(s); return nullptr; }
        PyObject* st = replace_node_rec(sl->step, old_n, new_n, inp_dict, user_node);
        if (!st) { Py_DECREF(s); Py_DECREF(e); return nullptr; }
        if (s == sl->start && e == sl->stop && st == sl->step) {
            Py_DECREF(s); Py_DECREF(e); Py_DECREF(st);
            Py_INCREF(val);
            return val;
        }
        PyObject* res = PySlice_New(s, e, st);
        Py_DECREF(s); Py_DECREF(e); Py_DECREF(st);
        return res;
    }
    Py_INCREF(val);
    return val;
}

static int replace_input_internal(CNodeObject* user, CNodeObject* old_n, CNodeObject* new_n) {
    if (user->input_nodes && PyDict_Check(user->input_nodes)) {
        PyObject* k = nullptr;
        PyObject* v = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(user->input_nodes, &pos, &k, &v)) {
            if (is_cnode(k)) {
                users_discard_node(reinterpret_cast<CNodeObject*>(k), reinterpret_cast<PyObject*>(user));
            }
        }
    }
    PyObject* inp_dict = PyDict_New();
    if (!inp_dict) return -1;
    PyObject* new_args = replace_node_rec(
        user->args, reinterpret_cast<PyObject*>(old_n), reinterpret_cast<PyObject*>(new_n), inp_dict, user);
    if (!new_args) { Py_DECREF(inp_dict); return -1; }
    PyObject* new_kwargs = replace_node_rec(
        user->kwargs, reinterpret_cast<PyObject*>(old_n), reinterpret_cast<PyObject*>(new_n), inp_dict, user);
    if (!new_kwargs) { Py_DECREF(new_args); Py_DECREF(inp_dict); return -1; }
    Py_XSETREF(user->args, new_args);
    Py_XSETREF(user->kwargs, new_kwargs);
    Py_XSETREF(user->input_nodes, inp_dict);
    if (user->owner) user->owner->plan_version++;
    return 0;
}

static PyObject* py_replace_input_with(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3 || !is_cnode(args[0]) || !is_cnode(args[1]) || !is_cnode(args[2])) {
        PyErr_SetString(PyExc_TypeError, "replace_input_with(user, old, new)");
        return nullptr;
    }
    if (replace_input_internal(reinterpret_cast<CNodeObject*>(args[0]),
                               reinterpret_cast<CNodeObject*>(args[1]),
                               reinterpret_cast<CNodeObject*>(args[2])) < 0) {
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyObject* py_lint(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2 || Py_TYPE(args[0]) != &CNodeListType) {
        PyErr_SetString(PyExc_TypeError, "lint(node_list, graph)");
        return nullptr;
    }
    auto* list = reinterpret_cast<CNodeListObject*>(args[0]);
    PyObject* graph_obj = args[1];
    cnodelist_ensure_ordinals(list);

    int output_count = 0;
    for (CNodeObject* node = list->head; node != nullptr; node = node->next) {
        if (node->graph != graph_obj) {
            const char* n = node->name ? PyUnicode_AsUTF8(node->name) : "<node>";
            set_graph_error_str(std::string("node ") + (n ? n : "<node>") + " is attached to another graph");
            return nullptr;
        }
        if (node->op_code == OP_OUTPUT) {
            output_count++;
            if (output_count > 1) {
                set_graph_error("graph contains more than one output node");
                return nullptr;
            }
        }
        if (node->input_nodes && PyDict_Check(node->input_nodes)) {
            PyObject* k = nullptr;
            PyObject* v = nullptr;
            Py_ssize_t pos = 0;
            while (PyDict_Next(node->input_nodes, &pos, &k, &v)) {
                if (!is_cnode(k)) continue;
                auto* inp = reinterpret_cast<CNodeObject*>(k);
                if (inp->graph != graph_obj) {
                    const char* nn = node->name ? PyUnicode_AsUTF8(node->name) : "";
                    const char* in = inp->name ? PyUnicode_AsUTF8(inp->name) : "";
                    set_graph_error_str(std::string("node ") + (nn ? nn : "") +
                                        " references " + (in ? in : "") + " from another graph");
                    return nullptr;
                }
                if (inp->owner != list || inp->ord >= node->ord) {
                    const char* nn = node->name ? PyUnicode_AsUTF8(node->name) : "";
                    const char* in = inp->name ? PyUnicode_AsUTF8(inp->name) : "";
                    set_graph_error_str(std::string("graph is not topologically ordered: ") +
                                        (in ? in : "") + " -> " + (nn ? nn : ""));
                    return nullptr;
                }
            }
        }
    }
    Py_RETURN_NONE;
}

static bool fast_node_is_impure(
    CNodeObject* node,
    PyObject* side_effectful_targets,
    PyObject* side_effectful_functions,
    PyObject* random_functions) {
    if (node->op_code == OP_PLACEHOLDER || node->op_code == OP_OUTPUT) return true;
    if (node->meta && PyDict_Check(node->meta) && PyDict_GET_SIZE(node->meta) > 0) {
        PyObject* se = PyDict_GetItem(node->meta, g_str_side_effect);
        if (se && PyObject_IsTrue(se) == 1) return true;
        PyObject* im = PyDict_GetItem(node->meta, g_str_is_impure);
        if (im && PyObject_IsTrue(im) == 1) return true;
    }
    if (node->kwargs && PyDict_Check(node->kwargs) && PyDict_GET_SIZE(node->kwargs) > 0) {
        PyObject* outv = PyDict_GetItem(node->kwargs, g_str_out);
        if (outv && outv != Py_None) return true;
        PyObject* inpv = PyDict_GetItem(node->kwargs, g_str_inplace);
        if (inpv == Py_True) return true;
    }
    if (node->op_code == OP_GET_ATTR) return false;
    if (node->op_code == OP_CALL_METHOD) {
        if (node->target && PyUnicode_Check(node->target)) {
            Py_ssize_t len = 0;
            const char* s = PyUnicode_AsUTF8AndSize(node->target, &len);
            if (s && len > 0 && s[len - 1] == '_') return true;
        }
        return false;
    }
    if (node->op_code == OP_CALL_FUNCTION) {
        PyObject* target = node->target;
        if (!target) return false;
        if (side_effectful_targets && PySet_Contains(side_effectful_targets, target) == 1) return true;
        PyErr_Clear();
        if (side_effectful_functions && PySet_Contains(side_effectful_functions, target) == 1) return true;
        PyErr_Clear();
        if (random_functions && PySet_Contains(random_functions, target) == 1) return true;
        PyErr_Clear();
        // Check _tensorplay_effectful / _nondeterministic_seeded / _schema.is_mutable
        PyObject* eff = PyObject_GetAttr(target, g_str_tp_effectful);
        if (eff) {
            int t = PyObject_IsTrue(eff);
            Py_DECREF(eff);
            if (t == 1) return true;
        } else {
            PyErr_Clear();
        }
        PyObject* nd = PyObject_GetAttr(target, g_str_nondet_seeded);
        if (nd) {
            int t = PyObject_IsTrue(nd);
            Py_DECREF(nd);
            if (t == 1) return true;
        } else {
            PyErr_Clear();
        }
        PyObject* schema = PyObject_GetAttr(target, g_str_schema);
        if (schema) {
            if (schema != Py_None && !PyUnicode_Check(schema)) {
                PyObject* mut = PyObject_GetAttr(schema, g_str_is_mutable);
                if (mut) {
                    int t = PyObject_IsTrue(mut);
                    Py_DECREF(mut);
                    Py_DECREF(schema);
                    if (t == 1) return true;
                } else {
                    PyErr_Clear();
                    Py_DECREF(schema);
                }
            } else {
                Py_DECREF(schema);
            }
        } else {
            PyErr_Clear();
        }
        PyObject* name = PyObject_GetAttr(target, g_str_dunder_name);
        if (name) {
            if (PyUnicode_Check(name)) {
                Py_ssize_t len = 0;
                const char* s = PyUnicode_AsUTF8AndSize(name, &len);
                if (s && len > 0) {
                    if (s[len - 1] == '_') {
                        Py_DECREF(name);
                        return true;
                    }
                    // Check "random" case-insensitively
                    if (len >= 6) {
                        std::string lower(s, static_cast<size_t>(len));
                        for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                        if (lower.find("random") != std::string::npos) {
                            Py_DECREF(name);
                            return true;
                        }
                    }
                }
            }
            Py_DECREF(name);
        } else {
            PyErr_Clear();
        }
        PyObject* mod = PyObject_GetAttr(target, g_str_dunder_module);
        if (mod) {
            if (PyUnicode_Check(mod)) {
                Py_ssize_t len = 0;
                const char* s = PyUnicode_AsUTF8AndSize(mod, &len);
                if (s && len >= 6) {
                    std::string lower(s, static_cast<size_t>(len));
                    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                    if (lower.find("random") != std::string::npos) {
                        Py_DECREF(mod);
                        return true;
                    }
                }
            }
            Py_DECREF(mod);
        } else {
            PyErr_Clear();
        }
        return false;
    }
    // call_module or other: fall back to Python node.is_impure()
    PyObject* r = PyObject_CallMethodNoArgs(reinterpret_cast<PyObject*>(node), g_str_is_impure);
    if (!r) {
        PyErr_Clear();
        return true;
    }
    int t = PyObject_IsTrue(r);
    Py_DECREF(r);
    return t == 1;
}

static PyObject* py_dce(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    // (node_list, is_impure_cb, side_effectful_targets, side_effectful_functions, random_functions)
    if (nargs < 1 || nargs > 5 || Py_TYPE(args[0]) != &CNodeListType) {
        PyErr_SetString(PyExc_TypeError, "dce(node_list, ...)");
        return nullptr;
    }
    auto* list = reinterpret_cast<CNodeListObject*>(args[0]);
    PyObject* is_impure_cb = (nargs >= 2 && args[1] != Py_None) ? args[1] : nullptr;
    PyObject* se_targets = (nargs >= 3 && args[2] != Py_None) ? args[2] : nullptr;
    PyObject* se_funcs = (nargs >= 4 && args[3] != Py_None) ? args[3] : nullptr;
    PyObject* rand_funcs = (nargs >= 5 && args[4] != Py_None) ? args[4] : nullptr;

    uint64_t epoch = ++g_dce_epoch;
    std::vector<CNodeObject*> worklist;
    worklist.reserve(static_cast<size_t>(list->size));

    for (CNodeObject* node = list->head; node != nullptr; node = node->next) {
        bool seed = (node->op_code == OP_OUTPUT) ||
                    fast_node_is_impure(node, se_targets, se_funcs, rand_funcs);
        if (!seed && is_impure_cb) {
            PyObject* r = PyObject_CallOneArg(is_impure_cb, reinterpret_cast<PyObject*>(node));
            if (!r) return nullptr;
            seed = (PyObject_IsTrue(r) == 1);
            Py_DECREF(r);
        }
        if (seed) {
            node->dce_mark = epoch;
            worklist.push_back(node);
        }
    }

    // Mark live closure via _input_nodes (O(N + E), zero hash sets!)
    while (!worklist.empty()) {
        CNodeObject* cur = worklist.back();
        worklist.pop_back();
        if (cur->input_nodes && PyDict_Check(cur->input_nodes)) {
            PyObject* k = nullptr;
            PyObject* v = nullptr;
            Py_ssize_t pos = 0;
            while (PyDict_Next(cur->input_nodes, &pos, &k, &v)) {
                if (is_cnode(k)) {
                    auto* inp = reinterpret_cast<CNodeObject*>(k);
                    if (inp->dce_mark != epoch) {
                        inp->dce_mark = epoch;
                        worklist.push_back(inp);
                    }
                }
            }
        }
    }

    // Sweep dead nodes in reverse order (so each node is erased after its users!)
    Py_ssize_t removed_count = 0;
    CNodeObject* cur = list->tail;
    while (cur != nullptr) {
        CNodeObject* prev = cur->prev;
        if (cur->dce_mark != epoch && cur->op_code != OP_PLACEHOLDER) {
            Py_INCREF(cur);
            // Remove cur from its inputs' users
            if (cur->input_nodes && PyDict_Check(cur->input_nodes)) {
                PyObject* k = nullptr;
                PyObject* v = nullptr;
                Py_ssize_t pos = 0;
                while (PyDict_Next(cur->input_nodes, &pos, &k, &v)) {
                    if (is_cnode(k)) {
                        users_discard_node(reinterpret_cast<CNodeObject*>(k),
                                           reinterpret_cast<PyObject*>(cur));
                    }
                }
                PyDict_Clear(cur->input_nodes);
            }
            if (cur->users_dict && PyDict_Check(cur->users_dict)) {
                PyDict_Clear(cur->users_dict);
            }
            PyObject* empty_t = PyTuple_New(0);
            PyObject* empty_d = PyDict_New();
            if (empty_t) Py_XSETREF(cur->args, empty_t);
            if (empty_d) Py_XSETREF(cur->kwargs, empty_d);
            cnodelist_unlink_raw(list, cur, true);
            detach_node_from_graph_meta(list, cur);
            Py_DECREF(cur);
            removed_count++;
        }
        cur = prev;
    }

    return PyLong_FromSsize_t(removed_count);
}

// Compute user -> [nodes released after user] in a single O(N+E) C pass!
static PyObject* py_compute_last_uses(PyObject* /*self*/, PyObject* node_list_obj) {
    if (Py_TYPE(node_list_obj) != &CNodeListType) {
        PyErr_SetString(PyExc_TypeError, "compute_last_uses expects _CNodeList");
        return nullptr;
    }
    auto* list = reinterpret_cast<CNodeListObject*>(node_list_obj);
    PyObject* result = PyDict_New();
    if (!result) return nullptr;
    uint64_t epoch = ++g_dce_epoch;

    for (CNodeObject* cur = list->tail; cur != nullptr; cur = cur->prev) {
        if (!cur->input_nodes || !PyDict_Check(cur->input_nodes)) continue;
        PyObject* rel_list = nullptr;
        PyObject* k = nullptr;
        PyObject* v = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(cur->input_nodes, &pos, &k, &v)) {
            if (!is_cnode(k)) continue;
            auto* inp = reinterpret_cast<CNodeObject*>(k);
            if (inp->dce_mark != epoch) {
                inp->dce_mark = epoch;
                if (!rel_list) {
                    rel_list = PyList_New(0);
                    if (!rel_list) { Py_DECREF(result); return nullptr; }
                    if (PyDict_SetItem(result, reinterpret_cast<PyObject*>(cur), rel_list) < 0) {
                        Py_DECREF(rel_list);
                        Py_DECREF(result);
                        return nullptr;
                    }
                    Py_DECREF(rel_list); // result dict owns it
                }
                if (PyList_Append(rel_list, k) < 0) {
                    Py_DECREF(result);
                    return nullptr;
                }
            }
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// 6. Fast C++ Graph Executor (for Interpreter.run) + map_nodes_from_env
// ---------------------------------------------------------------------------
static PyObject* map_env_rec(PyObject* val, PyObject* env_dict, CNodeObject* owner) {
    if (is_cnode(val)) {
        PyObject* found = PyDict_GetItemWithError(env_dict, val);
        if (found) {
            Py_INCREF(found);
            return found;
        }
        if (PyErr_Occurred()) return nullptr;
        const char* on = owner && owner->name ? PyUnicode_AsUTF8(owner->name) : "";
        const char* vn = reinterpret_cast<CNodeObject*>(val)->name
            ? PyUnicode_AsUTF8(reinterpret_cast<CNodeObject*>(val)->name) : "";
        PyErr_Format(PyExc_RuntimeError,
                     "node '%s' references an unavailable value '%s'",
                     on ? on : "", vn ? vn : "");
        return nullptr;
    }
    if (PyTuple_Check(val)) {
        Py_ssize_t n = PyTuple_GET_SIZE(val);
        if (n == 0) { Py_INCREF(val); return val; }
        PyObject* res = PyTuple_New(n);
        if (!res) return nullptr;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* m = map_env_rec(PyTuple_GET_ITEM(val, i), env_dict, owner);
            if (!m) { Py_DECREF(res); return nullptr; }
            PyTuple_SET_ITEM(res, i, m);
        }
        if (!PyTuple_CheckExact(val)) {
            PyTypeObject* tp = Py_TYPE(val);
            PyObject* built = PyObject_HasAttr(val, g_str_fields_attr)
                ? PyObject_CallObject(reinterpret_cast<PyObject*>(tp), res)
                : PyObject_CallOneArg(reinterpret_cast<PyObject*>(tp), res);
            if (built) { Py_DECREF(res); return built; }
            PyErr_Clear();
        }
        return res;
    }
    if (PyList_Check(val)) {
        Py_ssize_t n = PyList_GET_SIZE(val);
        PyObject* res = PyList_New(n);
        if (!res) return nullptr;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* m = map_env_rec(PyList_GET_ITEM(val, i), env_dict, owner);
            if (!m) { Py_DECREF(res); return nullptr; }
            PyList_SET_ITEM(res, i, m);
        }
        if (!PyList_CheckExact(val)) {
            PyObject* built = PyObject_CallOneArg(reinterpret_cast<PyObject*>(Py_TYPE(val)), res);
            if (built) { Py_DECREF(res); return built; }
            PyErr_Clear();
        }
        return res;
    }
    if (PyDict_Check(val)) {
        PyObject* res = PyDict_New();
        if (!res) return nullptr;
        PyObject* k = nullptr;
        PyObject* v = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(val, &pos, &k, &v)) {
            PyObject* m = map_env_rec(v, env_dict, owner);
            if (!m) { Py_DECREF(res); return nullptr; }
            int rc = PyDict_SetItem(res, k, m);
            Py_DECREF(m);
            if (rc < 0) { Py_DECREF(res); return nullptr; }
        }
        if (!PyDict_CheckExact(val)) {
            PyObject* built = PyObject_CallOneArg(reinterpret_cast<PyObject*>(Py_TYPE(val)), res);
            if (built) { Py_DECREF(res); return built; }
            PyErr_Clear();
        }
        return res;
    }
    if (PySlice_Check(val)) {
        auto* sl = reinterpret_cast<PySliceObject*>(val);
        PyObject* s = map_env_rec(sl->start, env_dict, owner);
        if (!s) return nullptr;
        PyObject* e = map_env_rec(sl->stop, env_dict, owner);
        if (!e) { Py_DECREF(s); return nullptr; }
        PyObject* st = map_env_rec(sl->step, env_dict, owner);
        if (!st) { Py_DECREF(s); Py_DECREF(e); return nullptr; }
        PyObject* res = PySlice_New(s, e, st);
        Py_DECREF(s); Py_DECREF(e); Py_DECREF(st);
        return res;
    }
    Py_INCREF(val);
    return val;
}

static PyObject* py_map_nodes_from_env(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3 || !PyDict_Check(args[1])) {
        PyErr_SetString(PyExc_TypeError, "map_nodes_from_env(values, env_dict, owner_node)");
        return nullptr;
    }
    CNodeObject* owner = is_cnode(args[2]) ? reinterpret_cast<CNodeObject*>(args[2]) : nullptr;
    return map_env_rec(args[0], args[1], owner);
}

// Slot-based env mapping for non-flat args inside run_graph
static PyObject* map_slot_env_rec(
    PyObject* val, const std::vector<PyObject*>& env, CNodeListObject* list, CNodeObject* owner) {
    if (is_cnode(val)) {
        auto* cn = reinterpret_cast<CNodeObject*>(val);
        if (cn->owner == list && cn->ord >= 0 && static_cast<size_t>(cn->ord) < env.size() && env[static_cast<size_t>(cn->ord)]) {
            PyObject* found = env[static_cast<size_t>(cn->ord)];
            Py_INCREF(found);
            return found;
        }
        const char* on = owner && owner->name ? PyUnicode_AsUTF8(owner->name) : "";
        const char* vn = cn->name ? PyUnicode_AsUTF8(cn->name) : "";
        PyErr_Format(PyExc_RuntimeError, "node '%s' references an unavailable value '%s'",
                     on ? on : "", vn ? vn : "");
        return nullptr;
    }
    if (PyTuple_Check(val)) {
        Py_ssize_t n = PyTuple_GET_SIZE(val);
        if (n == 0) { Py_INCREF(val); return val; }
        PyObject* res = PyTuple_New(n);
        if (!res) return nullptr;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* m = map_slot_env_rec(PyTuple_GET_ITEM(val, i), env, list, owner);
            if (!m) { Py_DECREF(res); return nullptr; }
            PyTuple_SET_ITEM(res, i, m);
        }
        if (!PyTuple_CheckExact(val)) {
            PyTypeObject* tp = Py_TYPE(val);
            PyObject* built = PyObject_HasAttr(val, g_str_fields_attr)
                ? PyObject_CallObject(reinterpret_cast<PyObject*>(tp), res)
                : PyObject_CallOneArg(reinterpret_cast<PyObject*>(tp), res);
            if (built) { Py_DECREF(res); return built; }
            PyErr_Clear();
        }
        return res;
    }
    if (PyList_Check(val)) {
        Py_ssize_t n = PyList_GET_SIZE(val);
        PyObject* res = PyList_New(n);
        if (!res) return nullptr;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* m = map_slot_env_rec(PyList_GET_ITEM(val, i), env, list, owner);
            if (!m) { Py_DECREF(res); return nullptr; }
            PyList_SET_ITEM(res, i, m);
        }
        if (!PyList_CheckExact(val)) {
            PyObject* built = PyObject_CallOneArg(reinterpret_cast<PyObject*>(Py_TYPE(val)), res);
            if (built) { Py_DECREF(res); return built; }
            PyErr_Clear();
        }
        return res;
    }
    if (PyDict_Check(val)) {
        PyObject* res = PyDict_New();
        if (!res) return nullptr;
        PyObject* k = nullptr;
        PyObject* v = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(val, &pos, &k, &v)) {
            PyObject* m = map_slot_env_rec(v, env, list, owner);
            if (!m) { Py_DECREF(res); return nullptr; }
            int rc = PyDict_SetItem(res, k, m);
            Py_DECREF(m);
            if (rc < 0) { Py_DECREF(res); return nullptr; }
        }
        if (!PyDict_CheckExact(val)) {
            PyObject* built = PyObject_CallOneArg(reinterpret_cast<PyObject*>(Py_TYPE(val)), res);
            if (built) { Py_DECREF(res); return built; }
            PyErr_Clear();
        }
        return res;
    }
    if (PySlice_Check(val)) {
        auto* sl = reinterpret_cast<PySliceObject*>(val);
        PyObject* s = map_slot_env_rec(sl->start, env, list, owner);
        if (!s) return nullptr;
        PyObject* e = map_slot_env_rec(sl->stop, env, list, owner);
        if (!e) { Py_DECREF(s); return nullptr; }
        PyObject* st = map_slot_env_rec(sl->step, env, list, owner);
        if (!st) { Py_DECREF(s); Py_DECREF(e); return nullptr; }
        PyObject* res = PySlice_New(s, e, st);
        Py_DECREF(s); Py_DECREF(e); Py_DECREF(st);
        return res;
    }
    Py_INCREF(val);
    return val;
}

static bool has_nested_node(PyObject* v) {
    if (is_cnode(v)) return true;
    if (PyTuple_Check(v)) {
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(v); ++i)
            if (has_nested_node(PyTuple_GET_ITEM(v, i))) return true;
    } else if (PyList_Check(v)) {
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(v); ++i)
            if (has_nested_node(PyList_GET_ITEM(v, i))) return true;
    } else if (PyDict_Check(v)) {
        PyObject *k = nullptr, *val = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(v, &pos, &k, &val))
            if (has_nested_node(val)) return true;
    } else if (PySlice_Check(v)) {
        auto* sl = reinterpret_cast<PySliceObject*>(v);
        return has_nested_node(sl->start) || has_nested_node(sl->stop) || has_nested_node(sl->step);
    }
    return false;
}

static GraphExecPlan* get_or_build_exec_plan(CNodeListObject* list) {
    if (list->exec_plan && list->exec_plan->plan_version == list->plan_version) {
        return list->exec_plan;
    }
    cnodelist_ensure_ordinals(list);
    auto* plan = new GraphExecPlan();
    plan->plan_version = list->plan_version;
    plan->num_slots = static_cast<int32_t>(list->size);
    plan->steps.reserve(static_cast<size_t>(list->size));

    for (CNodeObject* cur = list->head; cur != nullptr; cur = cur->next) {
        ExecStep st;
        st.op = static_cast<NodeOpCode>(cur->op_code);
        st.node = cur;
        st.out_slot = static_cast<int32_t>(cur->ord);
        st.target = cur->target;
        st.is_vararg_ph = false;
        st.has_default = false;
        st.default_val = nullptr;
        st.simple_flat_args = false;

        if (st.op == OP_PLACEHOLDER) {
            if (cur->target && PyUnicode_Check(cur->target)) {
                const char* ts = PyUnicode_AsUTF8(cur->target);
                if (ts && ts[0] == '*') st.is_vararg_ph = true;
            }
            if (cur->meta && PyDict_Check(cur->meta)) {
                PyObject* dv = PyDict_GetItem(cur->meta, g_str_default);
                if (dv) {
                    st.has_default = true;
                    st.default_val = dv;
                }
            }
        } else if (st.op == OP_GET_ATTR || st.op == OP_CALL_MODULE) {
            if (cur->target && PyUnicode_Check(cur->target)) {
                const char* ts = PyUnicode_AsUTF8(cur->target);
                if (ts) {
                    std::string s(ts);
                    size_t start = 0;
                    while (true) {
                        size_t dot = s.find('.', start);
                        if (dot == std::string::npos) {
                            st.attr_parts.push_back(s.substr(start));
                            break;
                        }
                        st.attr_parts.push_back(s.substr(start, dot - start));
                        start = dot + 1;
                    }
                }
            }
        }

        // Check if args is a simple flat tuple and kwargs is empty
        if (st.op != OP_PLACEHOLDER && st.op != OP_GET_ATTR &&
            cur->args && PyTuple_CheckExact(cur->args) &&
            (!cur->kwargs || (PyDict_Check(cur->kwargs) && PyDict_GET_SIZE(cur->kwargs) == 0))) {
            Py_ssize_t nargs = PyTuple_GET_SIZE(cur->args);
            bool flat = true;
            st.arg_slots.reserve(static_cast<size_t>(nargs));
            st.arg_consts.reserve(static_cast<size_t>(nargs));
            for (Py_ssize_t i = 0; i < nargs; ++i) {
                PyObject* item = PyTuple_GET_ITEM(cur->args, i);
                if (is_cnode(item)) {
                    auto* cn = reinterpret_cast<CNodeObject*>(item);
                    if (cn->owner == list) {
                        st.arg_slots.push_back(static_cast<int32_t>(cn->ord));
                        st.arg_consts.push_back(nullptr);
                    } else {
                        flat = false;
                        break;
                    }
                } else if (has_nested_node(item)) {
                    flat = false;
                    break;
                } else {
                    st.arg_slots.push_back(-1);
                    st.arg_consts.push_back(item);
                }
            }
            if (flat) {
                st.simple_flat_args = true;
            } else {
                st.arg_slots.clear();
                st.arg_consts.clear();
            }
        }

        plan->steps.push_back(std::move(st));
    }

    // Compute exact last-use release slots in reverse
    std::vector<uint8_t> seen(static_cast<size_t>(plan->num_slots), 0);
    for (int32_t i = plan->num_slots - 1; i >= 0; --i) {
        CNodeObject* cur = plan->steps[static_cast<size_t>(i)].node;
        if (!cur->input_nodes || !PyDict_Check(cur->input_nodes)) continue;
        PyObject* k = nullptr;
        PyObject* v = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(cur->input_nodes, &pos, &k, &v)) {
            if (!is_cnode(k)) continue;
            auto* inp = reinterpret_cast<CNodeObject*>(k);
            if (inp->owner == list && inp->ord >= 0 && inp->ord < plan->num_slots) {
                if (!seen[static_cast<size_t>(inp->ord)]) {
                    seen[static_cast<size_t>(inp->ord)] = 1;
                    plan->steps[static_cast<size_t>(i)].release_slots.push_back(static_cast<int32_t>(inp->ord));
                }
            }
        }
    }

    delete list->exec_plan;
    list->exec_plan = plan;
    return plan;
}

static PyObject* fetch_module_attr_fast(PyObject* module, PyObject* submodules, const ExecStep& st) {
    if (submodules && PyDict_Check(submodules)) {
        PyObject* found = PyDict_GetItem(submodules, st.target);
        if (found) {
            Py_INCREF(found);
            return found;
        }
    }
    // Check GraphModule._get_attr if available, otherwise walk dotted path
    if (st.attr_parts.size() == 1) {
        PyObject* v = PyObject_GetAttr(module, st.target);
        if (v) return v;
        PyErr_Clear();
    }
    PyObject* cur = module;
    Py_INCREF(cur);
    for (const std::string& part : st.attr_parts) {
        PyObject* next = nullptr;
        if (PyList_Check(cur) || PyTuple_Check(cur)) {
            bool all_digits = !part.empty() && std::all_of(part.begin(), part.end(),
                [](unsigned char c) { return std::isdigit(c); });
            if (all_digits) {
                Py_ssize_t idx = std::stoll(part);
                next = PySequence_GetItem(cur, idx);
            }
        } else if (PyDict_Check(cur)) {
            PyObject* pk = PyUnicode_FromStringAndSize(part.data(), static_cast<Py_ssize_t>(part.size()));
            if (pk) {
                next = PyDict_GetItem(cur, pk);
                Py_XINCREF(next);
                Py_DECREF(pk);
            }
        }
        if (!next) {
            PyErr_Clear();
            next = PyObject_GetAttrString(cur, part.c_str());
        }
        Py_DECREF(cur);
        if (!next) {
            PyErr_Clear();
            const char* ts = PyUnicode_AsUTF8(st.target);
            PyErr_Format(PyExc_RuntimeError, "graph references missing attribute '%s'", ts ? ts : "");
            return nullptr;
        }
        cur = next;
    }
    return cur;
}

static void enrich_exec_exception(CNodeObject* node, bool extra_traceback) {
    if (!extra_traceback) return;
    PyObject *exc_type = nullptr, *exc_val = nullptr, *exc_tb = nullptr;
    PyErr_Fetch(&exc_type, &exc_val, &exc_tb);
    PyErr_NormalizeException(&exc_type, &exc_val, &exc_tb);
    if (!exc_val) {
        PyErr_Restore(exc_type, exc_val, exc_tb);
        return;
    }
    PyObject* fmt = PyObject_CallMethodNoArgs(reinterpret_cast<PyObject*>(node), g_str_format_node);
    if (!fmt) {
        PyErr_Clear();
        PyErr_Restore(exc_type, exc_val, exc_tb);
        return;
    }
    PyObject* args_attr = PyObject_GetAttrString(exc_val, "args");
    PyObject* first_msg = nullptr;
    if (args_attr && PyTuple_Check(args_attr) && PyTuple_GET_SIZE(args_attr) > 0) {
        first_msg = PyObject_Str(PyTuple_GET_ITEM(args_attr, 0));
    } else {
        first_msg = PyObject_Str(exc_val);
    }
    PyObject* trace_obj = node->meta ? PyDict_GetItem(node->meta, g_str_stack_trace) : nullptr;
    std::string msg = first_msg ? PyUnicode_AsUTF8(first_msg) : "";
    msg += "\n\nWhile executing ";
    const char* fmts = PyUnicode_AsUTF8(fmt);
    if (fmts) msg += fmts;
    if (trace_obj && PyUnicode_Check(trace_obj)) {
        const char* ts = PyUnicode_AsUTF8(trace_obj);
        if (ts && ts[0]) {
            msg += "\nOriginal traceback:\n";
            msg += ts;
        }
    }
    Py_XDECREF(first_msg);
    Py_DECREF(fmt);

    PyObject* new_msg = PyUnicode_FromStringAndSize(msg.data(), static_cast<Py_ssize_t>(msg.size()));
    if (new_msg) {
        Py_ssize_t rest = (args_attr && PyTuple_Check(args_attr) && PyTuple_GET_SIZE(args_attr) > 1)
            ? PyTuple_GET_SIZE(args_attr) - 1 : 0;
        PyObject* new_args = PyTuple_New(1 + rest);
        if (new_args) {
            PyTuple_SET_ITEM(new_args, 0, new_msg);
            for (Py_ssize_t i = 0; i < rest; ++i) {
                PyObject* it = PyTuple_GET_ITEM(args_attr, i + 1);
                Py_INCREF(it);
                PyTuple_SET_ITEM(new_args, i + 1, it);
            }
            if (PyErr_GivenExceptionMatches(exc_type, PyExc_KeyError)) {
                PyObject* rt = PyObject_CallObject(PyExc_RuntimeError, new_args);
                Py_DECREF(new_args);
                if (rt) {
                    PyException_SetCause(rt, exc_val); // steals exc_val
                    Py_DECREF(exc_type);
                    Py_XDECREF(args_attr);
                    PyErr_Restore(reinterpret_cast<PyObject*>(Py_TYPE(rt)), rt, exc_tb);
                    return;
                }
            } else {
                PyObject_SetAttrString(exc_val, "args", new_args);
                Py_DECREF(new_args);
            }
        } else {
            Py_DECREF(new_msg);
        }
    }
    Py_XDECREF(args_attr);
    PyErr_Restore(exc_type, exc_val, exc_tb);
}

static PyObject* py_run_graph(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    // (node_list, module, submodules, pos_args_tuple, kwargs_dict, gc_values, extra_tb)
    if (nargs != 7 || Py_TYPE(args[0]) != &CNodeListType) {
        PyErr_SetString(PyExc_TypeError, "run_graph(node_list, module, submodules, args, kwargs, gc, extra_tb)");
        return nullptr;
    }
    auto* list = reinterpret_cast<CNodeListObject*>(args[0]);
    PyObject* module = args[1];
    PyObject* submodules = args[2];
    PyObject* pos_args = args[3];
    PyObject* kw_args = args[4];
    bool gc_values = (PyObject_IsTrue(args[5]) == 1);
    bool extra_tb = (PyObject_IsTrue(args[6]) == 1);

    PyObject* pos_seq = PySequence_Fast(pos_args, "args must be a sequence");
    if (!pos_seq) return nullptr;
    Py_ssize_t n_pos = PySequence_Fast_GET_SIZE(pos_seq);
    PyObject** pos_items = PySequence_Fast_ITEMS(pos_seq);
    Py_ssize_t pos_cursor = 0;

    GraphExecPlan* plan = get_or_build_exec_plan(list);
    std::vector<PyObject*> env(static_cast<size_t>(plan->num_slots), nullptr);

    auto cleanup = [&]() {
        for (PyObject* p : env) Py_XDECREF(p);
        Py_DECREF(pos_seq);
    };

    PyObject* stack_call_args[16];
    std::vector<PyObject*> heap_call_args;

    for (const ExecStep& st : plan->steps) {
        PyObject* val = nullptr;
        switch (st.op) {
            case OP_PLACEHOLDER: {
                if (st.is_vararg_ph) {
                    Py_ssize_t rem = n_pos - pos_cursor;
                    val = PyList_New(rem > 0 ? rem : 0);
                    if (val) {
                        for (Py_ssize_t i = 0; i < rem; ++i) {
                            PyObject* it = pos_items[pos_cursor + i];
                            Py_INCREF(it);
                            PyList_SET_ITEM(val, i, it);
                        }
                        pos_cursor = n_pos;
                    }
                } else if (kw_args && PyDict_Check(kw_args) && PyDict_GET_SIZE(kw_args) > 0 &&
                           PyDict_Contains(kw_args, st.target) == 1) {
                    val = PyDict_GetItem(kw_args, st.target);
                    Py_INCREF(val);
                } else if (pos_cursor < n_pos) {
                    val = pos_items[pos_cursor++];
                    Py_INCREF(val);
                } else if (st.has_default) {
                    val = st.default_val;
                    Py_INCREF(val);
                } else {
                    const char* ts = PyUnicode_AsUTF8(st.target);
                    PyErr_Format(PyExc_RuntimeError,
                                 "missing positional argument for parameter '%s'", ts ? ts : "");
                }
                break;
            }
            case OP_GET_ATTR: {
                val = fetch_module_attr_fast(module, submodules, st);
                break;
            }
            case OP_CALL_FUNCTION: {
                if (st.simple_flat_args) {
                    size_t na = st.arg_slots.size();
                    PyObject** cargs = (na <= 16) ? stack_call_args : (heap_call_args.resize(na), heap_call_args.data());
                    bool ok = true;
                    for (size_t i = 0; i < na; ++i) {
                        int32_t sl = st.arg_slots[i];
                        if (sl >= 0) {
                            cargs[i] = env[static_cast<size_t>(sl)];
                            if (!cargs[i]) {
                                PyErr_SetString(PyExc_RuntimeError, "node references an unavailable value");
                                ok = false;
                                break;
                            }
                        } else {
                            cargs[i] = st.arg_consts[i];
                        }
                    }
                    if (ok) {
                        val = PyObject_Vectorcall(st.target, cargs, na, nullptr);
                    }
                } else {
                    PyObject* margs = map_slot_env_rec(st.node->args, env, list, st.node);
                    if (margs) {
                        PyObject* mkw = map_slot_env_rec(st.node->kwargs, env, list, st.node);
                        if (mkw) {
                            val = PyObject_Call(st.target, margs, mkw);
                            Py_DECREF(mkw);
                        }
                        Py_DECREF(margs);
                    }
                }
                break;
            }
            case OP_CALL_METHOD: {
                if (st.simple_flat_args && !st.arg_slots.empty()) {
                    size_t na = st.arg_slots.size();
                    PyObject** cargs = (na <= 16) ? stack_call_args : (heap_call_args.resize(na), heap_call_args.data());
                    bool ok = true;
                    for (size_t i = 0; i < na; ++i) {
                        int32_t sl = st.arg_slots[i];
                        if (sl >= 0) {
                            cargs[i] = env[static_cast<size_t>(sl)];
                            if (!cargs[i]) {
                                PyErr_SetString(PyExc_RuntimeError, "node references an unavailable value");
                                ok = false;
                                break;
                            }
                        } else {
                            cargs[i] = st.arg_consts[i];
                        }
                    }
                    if (ok) {
                        val = PyObject_VectorcallMethod(st.target, cargs, na | PY_VECTORCALL_ARGUMENTS_OFFSET * 0, nullptr);
                    }
                } else {
                    PyObject* margs = map_slot_env_rec(st.node->args, env, list, st.node);
                    if (margs) {
                        if (!PyTuple_Check(margs) || PyTuple_GET_SIZE(margs) == 0) {
                            PyErr_SetString(PyExc_RuntimeError, "call_method node has no receiver");
                        } else {
                            PyObject* recv = PyTuple_GET_ITEM(margs, 0);
                            PyObject* meth = PyObject_GetAttr(recv, st.target);
                            if (meth) {
                                PyObject* tail = PyTuple_GetSlice(margs, 1, PyTuple_GET_SIZE(margs));
                                PyObject* mkw = map_slot_env_rec(st.node->kwargs, env, list, st.node);
                                if (tail && mkw) {
                                    val = PyObject_Call(meth, tail, mkw);
                                }
                                Py_XDECREF(tail);
                                Py_XDECREF(mkw);
                                Py_DECREF(meth);
                            }
                        }
                        Py_DECREF(margs);
                    }
                }
                break;
            }
            case OP_CALL_MODULE: {
                PyObject* submod = fetch_module_attr_fast(module, submodules, st);
                if (submod) {
                    if (st.simple_flat_args) {
                        size_t na = st.arg_slots.size();
                        PyObject** cargs = (na <= 16) ? stack_call_args : (heap_call_args.resize(na), heap_call_args.data());
                        bool ok = true;
                        for (size_t i = 0; i < na; ++i) {
                            int32_t sl = st.arg_slots[i];
                            if (sl >= 0) {
                                cargs[i] = env[static_cast<size_t>(sl)];
                                if (!cargs[i]) {
                                    PyErr_SetString(PyExc_RuntimeError, "node references an unavailable value");
                                    ok = false;
                                    break;
                                }
                            } else {
                                cargs[i] = st.arg_consts[i];
                            }
                        }
                        if (ok) {
                            val = PyObject_Vectorcall(submod, cargs, na, nullptr);
                        }
                    } else {
                        PyObject* margs = map_slot_env_rec(st.node->args, env, list, st.node);
                        if (margs) {
                            PyObject* mkw = map_slot_env_rec(st.node->kwargs, env, list, st.node);
                            if (mkw) {
                                val = PyObject_Call(submod, margs, mkw);
                                Py_DECREF(mkw);
                            }
                            Py_DECREF(margs);
                        }
                    }
                    Py_DECREF(submod);
                }
                break;
            }
            case OP_OUTPUT: {
                if (st.simple_flat_args && st.arg_slots.size() == 1) {
                    int32_t sl = st.arg_slots[0];
                    val = (sl >= 0) ? env[static_cast<size_t>(sl)] : st.arg_consts[0];
                    if (val) {
                        Py_INCREF(val);
                    } else {
                        PyErr_SetString(PyExc_RuntimeError, "output references unavailable value");
                    }
                } else {
                    PyObject* margs = map_slot_env_rec(st.node->args, env, list, st.node);
                    if (margs) {
                        if (PyTuple_Check(margs) && PyTuple_GET_SIZE(margs) == 1) {
                            val = PyTuple_GET_ITEM(margs, 0);
                            Py_INCREF(val);
                        } else {
                            PyErr_SetString(PyExc_RuntimeError, "output node must contain exactly one value");
                        }
                        Py_DECREF(margs);
                    }
                }
                if (!val) {
                    enrich_exec_exception(st.node, extra_tb);
                    cleanup();
                    return nullptr;
                }
                cleanup();
                return val;
            }
            default:
                PyErr_SetString(PyExc_RuntimeError, "unsupported node op in run_graph");
                break;
        }

        if (!val) {
            enrich_exec_exception(st.node, extra_tb);
            cleanup();
            return nullptr;
        }
        env[static_cast<size_t>(st.out_slot)] = val;
        if (gc_values) {
            for (int32_t rslot : st.release_slots) {
                Py_CLEAR(env[static_cast<size_t>(rslot)]);
            }
        }
    }

    cleanup();
    PyErr_SetString(PyExc_RuntimeError, "graph has no output node");
    return nullptr;
}

// ---------------------------------------------------------------------------
// 7. Fast C++ SubgraphMatcher (trail-based undo backtracking, zero dict copy!)
// ---------------------------------------------------------------------------
struct MatchState {
    std::unordered_map<PyObject*, PyObject*> mapping; // pattern_node -> graph_val
    std::unordered_map<PyObject*, PyObject*> reverse; // graph_node -> pattern_node
    std::vector<std::pair<PyObject*, PyObject*>> trail_map;
    std::vector<std::pair<PyObject*, PyObject*>> trail_rev;
    bool ignore_literals = false;
    const char* node_name_match = nullptr;
    PyObject* attr_match_fn = nullptr;

    void rollback(size_t m_mark, size_t r_mark) {
        while (trail_map.size() > m_mark) {
            auto& p = trail_map.back();
            mapping.erase(p.first);
            trail_map.pop_back();
        }
        while (trail_rev.size() > r_mark) {
            auto& p = trail_rev.back();
            reverse.erase(p.first);
            trail_rev.pop_back();
        }
    }
};

static inline bool same_literal_cpp(PyObject* a, PyObject* b) {
    if (Py_TYPE(a) != Py_TYPE(b)) return false;
    if (a == b) return true;
    int eq = PyObject_RichCompareBool(a, b, Py_EQ);
    if (eq < 0) {
        PyErr_Clear();
        return false;
    }
    return eq == 1;
}

static bool match_value_cpp(PyObject* pat, PyObject* gr, MatchState& st) {
    if (is_cnode(pat)) {
        auto* pnode = reinterpret_cast<CNodeObject*>(pat);
        if (pnode->op_code == OP_PLACEHOLDER) {
            auto it = st.mapping.find(pat);
            if (it != st.mapping.end()) {
                PyObject* existing = it->second;
                if (is_cnode(existing) || is_cnode(gr)) {
                    return existing == gr;
                }
                return same_literal_cpp(existing, gr);
            }
            if (is_cnode(gr)) {
                auto rit = st.reverse.find(gr);
                if (rit != st.reverse.end() && rit->second != pat) {
                    return false;
                }
                if (rit == st.reverse.end()) {
                    st.reverse.emplace(gr, pat);
                    st.trail_rev.emplace_back(gr, pat);
                }
            }
            st.mapping.emplace(pat, gr);
            st.trail_map.emplace_back(pat, gr);
            return true;
        }
        if (!is_cnode(gr)) return false;
        auto* gnode = reinterpret_cast<CNodeObject*>(gr);
        auto it = st.mapping.find(pat);
        if (it != st.mapping.end()) {
            return it->second == gr;
        }
        if (gnode->op_code != pnode->op_code) return false;
        if (pnode->op_code == OP_OTHER && !same_target_obj(pnode->op, gnode->op)) return false;
        if (pnode->op_code == OP_GET_ATTR) {
            if (st.attr_match_fn) {
                PyObject* r = PyObject_CallFunctionObjArgs(st.attr_match_fn, pat, gr, nullptr);
                if (!r) { PyErr_Clear(); return false; }
                bool ok = (PyObject_IsTrue(r) == 1);
                Py_DECREF(r);
                if (!ok) return false;
            } else if (!same_target_obj(pnode->target, gnode->target)) {
                return false;
            }
        } else if (!same_target_obj(pnode->target, gnode->target)) {
            return false;
        }
        if (st.node_name_match && st.node_name_match[0]) {
            const char* gn = gnode->name ? PyUnicode_AsUTF8(gnode->name) : nullptr;
            if (!gn || std::strcmp(gn, st.node_name_match) != 0) return false;
        }
        auto rit = st.reverse.find(gr);
        if (rit != st.reverse.end() && rit->second != pat) {
            return false;
        }
        st.mapping.emplace(pat, gr);
        st.trail_map.emplace_back(pat, gr);
        if (rit == st.reverse.end()) {
            st.reverse.emplace(gr, pat);
            st.trail_rev.emplace_back(gr, pat);
        }
        if (!match_value_cpp(pnode->args, gnode->args, st)) return false;
        return match_value_cpp(pnode->kwargs, gnode->kwargs, st);
    }
    if (PyTuple_Check(pat)) {
        if (!PyTuple_Check(gr) || PyTuple_GET_SIZE(pat) != PyTuple_GET_SIZE(gr)) return false;
        Py_ssize_t n = PyTuple_GET_SIZE(pat);
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (!match_value_cpp(PyTuple_GET_ITEM(pat, i), PyTuple_GET_ITEM(gr, i), st)) return false;
        }
        return true;
    }
    if (PyList_Check(pat)) {
        if (!PyList_Check(gr) || PyList_GET_SIZE(pat) != PyList_GET_SIZE(gr)) return false;
        Py_ssize_t n = PyList_GET_SIZE(pat);
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (!match_value_cpp(PyList_GET_ITEM(pat, i), PyList_GET_ITEM(gr, i), st)) return false;
        }
        return true;
    }
    if (PyDict_Check(pat)) {
        if (!PyDict_Check(gr) || PyDict_GET_SIZE(pat) != PyDict_GET_SIZE(gr)) return false;
        PyObject *k = nullptr, *v = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(pat, &pos, &k, &v)) {
            PyObject* gv = PyDict_GetItem(gr, k);
            if (!gv || !match_value_cpp(v, gv, st)) return false;
        }
        return true;
    }
    if (PySlice_Check(pat)) {
        if (!PySlice_Check(gr)) return false;
        auto* ps = reinterpret_cast<PySliceObject*>(pat);
        auto* gs = reinterpret_cast<PySliceObject*>(gr);
        return match_value_cpp(ps->start, gs->start, st) &&
               match_value_cpp(ps->stop, gs->stop, st) &&
               match_value_cpp(ps->step, gs->step, st);
    }
    if (st.ignore_literals) return true;
    return same_literal_cpp(pat, gr);
}

static bool is_contained_cpp(
    const std::unordered_map<PyObject*, PyObject*>& mapping,
    const std::unordered_set<PyObject*>& returning_set) {
    // Every matched internal node (not placeholder, not output, not returning)
    // must have all its users inside the matched set.
    std::unordered_set<PyObject*> matched_targets;
    matched_targets.reserve(mapping.size());
    for (const auto& kv : mapping) {
        if (is_cnode(kv.second)) matched_targets.insert(kv.second);
    }
    for (const auto& kv : mapping) {
        auto* pnode = reinterpret_cast<CNodeObject*>(kv.first);
        if (pnode->op_code == OP_PLACEHOLDER || pnode->op_code == OP_OUTPUT) continue;
        if (returning_set.find(kv.first) != returning_set.end()) continue;
        if (!is_cnode(kv.second)) continue;
        auto* gnode = reinterpret_cast<CNodeObject*>(kv.second);
        PyObject* ud = gnode->users_dict;
        if (ud && PyDict_Check(ud)) {
            PyObject *uk = nullptr, *uv = nullptr;
            Py_ssize_t pos = 0;
            while (PyDict_Next(ud, &pos, &uk, &uv)) {
                if (matched_targets.find(uk) == matched_targets.end()) {
                    return false;
                }
            }
        }
    }
    return true;
}

static PyObject* py_match_subgraph(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    // (anchors_list, returning_list, placeholder_list, candidates_per_anchor_list,
    //  match_placeholder, ignore_literals, node_name_match, attr_match_fn)
    if (nargs != 8) {
        PyErr_SetString(PyExc_TypeError, "match_subgraph expects 8 args");
        return nullptr;
    }
    PyObject* anchors_seq = PySequence_Fast(args[0], "anchors");
    PyObject* returning_seq = PySequence_Fast(args[1], "returning");
    PyObject* ph_seq = PySequence_Fast(args[2], "placeholders");
    PyObject* cands_seq = PySequence_Fast(args[3], "candidates");
    if (!anchors_seq || !returning_seq || !ph_seq || !cands_seq) {
        Py_XDECREF(anchors_seq); Py_XDECREF(returning_seq);
        Py_XDECREF(ph_seq); Py_XDECREF(cands_seq);
        return nullptr;
    }

    bool match_ph = (PyObject_IsTrue(args[4]) == 1);
    bool ignore_lit = (PyObject_IsTrue(args[5]) == 1);
    const char* name_match = PyUnicode_Check(args[6]) ? PyUnicode_AsUTF8(args[6]) : "";
    PyObject* attr_fn = (args[7] != Py_None) ? args[7] : nullptr;

    Py_ssize_t num_anchors = PySequence_Fast_GET_SIZE(anchors_seq);
    std::vector<PyObject*> anchors(PySequence_Fast_ITEMS(anchors_seq),
                                   PySequence_Fast_ITEMS(anchors_seq) + num_anchors);
    std::unordered_set<PyObject*> returning_set(
        PySequence_Fast_ITEMS(returning_seq),
        PySequence_Fast_ITEMS(returning_seq) + PySequence_Fast_GET_SIZE(returning_seq));
    std::vector<PyObject*> placeholders(
        PySequence_Fast_ITEMS(ph_seq),
        PySequence_Fast_ITEMS(ph_seq) + PySequence_Fast_GET_SIZE(ph_seq));

    std::vector<PyObject*> cand_seqs;
    cand_seqs.reserve(static_cast<size_t>(num_anchors));
    for (Py_ssize_t i = 0; i < num_anchors; ++i) {
        PyObject* cs = PySequence_Fast(PySequence_Fast_GET_ITEM(cands_seq, i), "cand list");
        if (!cs) {
            for (PyObject* s : cand_seqs) Py_DECREF(s);
            Py_DECREF(anchors_seq); Py_DECREF(returning_seq);
            Py_DECREF(ph_seq); Py_DECREF(cands_seq);
            return nullptr;
        }
        cand_seqs.push_back(cs);
    }

    PyObject* out_dicts = PyList_New(0);
    if (!out_dicts) {
        for (PyObject* s : cand_seqs) Py_DECREF(s);
        Py_DECREF(anchors_seq); Py_DECREF(returning_seq);
        Py_DECREF(ph_seq); Py_DECREF(cands_seq);
        return nullptr;
    }

    MatchState st;
    st.ignore_literals = ignore_lit;
    st.node_name_match = name_match;
    st.attr_match_fn = attr_fn;

    std::function<bool(Py_ssize_t)> backtrack = [&](Py_ssize_t idx) -> bool {
        if (idx == num_anchors) {
            if (match_ph) {
                for (PyObject* ph : placeholders) {
                    auto it = st.mapping.find(ph);
                    if (it != st.mapping.end()) {
                        if (!is_cnode(it->second) ||
                            reinterpret_cast<CNodeObject*>(it->second)->op_code != OP_PLACEHOLDER) {
                            return true;
                        }
                    }
                }
            }
            if (!is_contained_cpp(st.mapping, returning_set)) {
                return true;
            }
            PyObject* d = PyDict_New();
            if (!d) return false;
            for (const auto& kv : st.mapping) {
                if (PyDict_SetItem(d, kv.first, kv.second) < 0) {
                    Py_DECREF(d);
                    return false;
                }
            }
            int rc = PyList_Append(out_dicts, d);
            Py_DECREF(d);
            return rc == 0;
        }

        PyObject* anchor = anchors[static_cast<size_t>(idx)];
        PyObject* cs = cand_seqs[static_cast<size_t>(idx)];
        Py_ssize_t nc = PySequence_Fast_GET_SIZE(cs);
        PyObject** citems = PySequence_Fast_ITEMS(cs);

        for (Py_ssize_t i = 0; i < nc; ++i) {
            size_t m_mark = st.trail_map.size();
            size_t r_mark = st.trail_rev.size();
            if (match_value_cpp(anchor, citems[i], st)) {
                if (!backtrack(idx + 1)) return false;
            }
            st.rollback(m_mark, r_mark);
        }
        return true;
    };

    bool ok = backtrack(0);
    for (PyObject* s : cand_seqs) Py_DECREF(s);
    Py_DECREF(anchors_seq); Py_DECREF(returning_seq);
    Py_DECREF(ph_seq); Py_DECREF(cands_seq);
    if (!ok) {
        Py_DECREF(out_dicts);
        return nullptr;
    }
    return out_dicts;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// 8. CGuardEvaluatorObject -- Sub-microsecond C++ Tensor/Global/Scalar Guard
//    Engine (with CPython 3.12+ PyDict_Watch 1-ns global dict invalidation)
// ---------------------------------------------------------------------------

// Process-wide PyDict_Watch version registry (1-ns integer compare at check time)
static int g_dict_watcher_id = -1;
static std::mutex g_dict_watch_mu;
static std::unordered_map<PyObject*, std::shared_ptr<std::atomic<uint64_t>>> g_dict_versions;

#if PY_VERSION_HEX >= 0x030C0000
static int tp_dict_watch_callback(
    PyDict_WatchEvent event, PyObject* dict, PyObject* /*key*/, PyObject* /*new_value*/) {
    std::lock_guard<std::mutex> lock(g_dict_watch_mu);
    auto it = g_dict_versions.find(dict);
    if (it == g_dict_versions.end()) return 0;
    it->second->fetch_add(1, std::memory_order_relaxed);
    if (event == PyDict_EVENT_DEALLOCATED) {
        g_dict_versions.erase(it);
    }
    return 0;
}

static std::shared_ptr<std::atomic<uint64_t>> watch_dict_version(PyObject* dict) {
    if (!dict || !PyDict_CheckExact(dict)) return nullptr;
    std::lock_guard<std::mutex> lock(g_dict_watch_mu);
    if (g_dict_watcher_id < 0) {
        g_dict_watcher_id = PyDict_AddWatcher(tp_dict_watch_callback);
        if (g_dict_watcher_id < 0) {
            PyErr_Clear();
            return nullptr;
        }
    }
    auto it = g_dict_versions.find(dict);
    if (it != g_dict_versions.end()) {
        return it->second;
    }
    if (PyDict_Watch(g_dict_watcher_id, dict) != 0) {
        PyErr_Clear();
        return nullptr;
    }
    auto ver = std::make_shared<std::atomic<uint64_t>>(1);
    g_dict_versions.emplace(dict, ver);
    return ver;
}
#else
static std::shared_ptr<std::atomic<uint64_t>> watch_dict_version(PyObject* /*dict*/) {
    return nullptr;
}
#endif

struct TensorGuardSpec {
    int32_t arg_index = 0;
    PyTypeObject* expected_pytype = nullptr; // strong ref owned by GuardEvaluator
    int32_t rank = 0;
    int32_t dtype = 0;
    int32_t device_type = 0;
    int64_t device_index = 0;
    int8_t requires_grad = -1; // -1 = ignore, 0/1 = match
    bool check_strides = false;
    bool check_contiguous = false;
    int64_t sizes[tensorplay::python_c::kTensorSlotMaxRank] = {};    // -1 = dynamic dim
    int64_t strides[tensorplay::python_c::kTensorSlotMaxRank] = {};  // -1 = ignore stride
    int64_t min_sizes[tensorplay::python_c::kTensorSlotMaxRank] = {};
    int64_t max_sizes[tensorplay::python_c::kTensorSlotMaxRank] = {};
    int64_t div_sizes[tensorplay::python_c::kTensorSlotMaxRank] = {};
};

struct DimEqConstraint {
    int32_t arg_a;
    int32_t dim_a;
    int32_t arg_b;
    int32_t dim_b;
};

struct DictVersionGuard {
    std::shared_ptr<std::atomic<uint64_t>> version_ptr;
    uint64_t expected_version;
};

enum class ScalarKind : uint8_t {
    Identity = 0, // None, bool, exact object identity
    Int64 = 1,
    Float64 = 2,
    PyEqual = 3,  // exact type + PyObject_RichCompareBool == 1
};

struct ScalarGuardSpec {
    int32_t arg_index = 0;
    ScalarKind kind = ScalarKind::Identity;
    PyTypeObject* expected_type = nullptr; // borrowed (owned via expected_obj ref)
    PyObject* expected_obj = nullptr;      // strong ref
    int64_t expected_i64 = 0;
    double expected_f64 = 0.0;
};

struct CellGuardSpec {
    PyObject* cell = nullptr;         // strong ref to PyCellObject
    ScalarKind kind = ScalarKind::Identity;
    PyTypeObject* expected_type = nullptr;
    PyObject* expected_obj = nullptr; // strong ref
    int64_t expected_i64 = 0;
    double expected_f64 = 0.0;
};

struct AttrGuardSpec {
    PyObject* owner = nullptr;        // strong ref (e.g., nn.Module)
    PyObject* attr_name = nullptr;    // interned str
    ScalarKind kind = ScalarKind::Identity;
    PyTypeObject* expected_type = nullptr;
    PyObject* expected_obj = nullptr; // strong ref
    int64_t expected_i64 = 0;
    double expected_f64 = 0.0;
};

static inline void classify_scalar_value(
    PyObject* val, ScalarKind& kind, PyTypeObject*& tp, int64_t& i64, double& f64, bool identity_only) {
    tp = Py_TYPE(val);
    i64 = 0;
    f64 = 0.0;
    if (identity_only || val == Py_None || val == Py_True || val == Py_False) {
        kind = ScalarKind::Identity;
        return;
    }
    if (PyLong_CheckExact(val)) {
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(val, &overflow);
        if (!overflow) {
            kind = ScalarKind::Int64;
            i64 = static_cast<int64_t>(v);
            return;
        }
        PyErr_Clear();
    } else if (PyFloat_CheckExact(val)) {
        kind = ScalarKind::Float64;
        f64 = PyFloat_AS_DOUBLE(val);
        return;
    }
    kind = ScalarKind::PyEqual;
}

static inline bool match_scalar_value(
    PyObject* actual, ScalarKind kind, PyTypeObject* expected_type,
    PyObject* expected_obj, int64_t expected_i64, double expected_f64) noexcept {
    if (actual == expected_obj) return true;
    if (kind == ScalarKind::Identity) return false;
    if (Py_TYPE(actual) != expected_type) return false;
    if (kind == ScalarKind::Int64) {
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(actual, &overflow);
        return !overflow && static_cast<int64_t>(v) == expected_i64;
    }
    if (kind == ScalarKind::Float64) {
        double v = PyFloat_AS_DOUBLE(actual);
        return v == expected_f64;
    }
    int eq = PyObject_RichCompareBool(actual, expected_obj, Py_EQ);
    if (eq < 0) {
        PyErr_Clear();
        return false;
    }
    return eq == 1;
}

struct CGuardEvaluatorObject {
    PyObject_HEAD
    int32_t expected_arity;
    int8_t expected_grad_mode; // -1 = ignore, 0/1 = match GradMode::is_enabled()
    std::vector<TensorGuardSpec>* specs;
    std::vector<DimEqConstraint>* eq_constraints;
    std::vector<DictVersionGuard>* dict_guards;
    std::vector<ScalarGuardSpec>* scalar_guards;
    std::vector<CellGuardSpec>* cell_guards;
    std::vector<AttrGuardSpec>* attr_guards;
};

static PyObject* cguard_new(PyTypeObject* type, PyObject* args, PyObject* kwds) {
    int arity = 0;
    int grad_mode = -1;
    static const char* kwlist[] = {"arity", "grad_mode", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "i|i", const_cast<char**>(kwlist), &arity, &grad_mode)) {
        return nullptr;
    }
    auto* self = reinterpret_cast<CGuardEvaluatorObject*>(type->tp_alloc(type, 0));
    if (!self) return nullptr;
    self->expected_arity = arity;
    self->expected_grad_mode = static_cast<int8_t>(grad_mode);
    self->specs = new std::vector<TensorGuardSpec>();
    self->eq_constraints = new std::vector<DimEqConstraint>();
    self->dict_guards = new std::vector<DictVersionGuard>();
    self->scalar_guards = new std::vector<ScalarGuardSpec>();
    self->cell_guards = new std::vector<CellGuardSpec>();
    self->attr_guards = new std::vector<AttrGuardSpec>();
    return reinterpret_cast<PyObject*>(self);
}

static void cguard_dealloc(CGuardEvaluatorObject* self) {
    if (self->specs) {
        for (auto& sp : *self->specs) Py_XDECREF(sp.expected_pytype);
        delete self->specs;
        self->specs = nullptr;
    }
    delete self->eq_constraints;
    self->eq_constraints = nullptr;
    delete self->dict_guards;
    self->dict_guards = nullptr;
    if (self->scalar_guards) {
        for (auto& sg : *self->scalar_guards) Py_XDECREF(sg.expected_obj);
        delete self->scalar_guards;
        self->scalar_guards = nullptr;
    }
    if (self->cell_guards) {
        for (auto& cg : *self->cell_guards) {
            Py_XDECREF(cg.cell);
            Py_XDECREF(cg.expected_obj);
        }
        delete self->cell_guards;
        self->cell_guards = nullptr;
    }
    if (self->attr_guards) {
        for (auto& ag : *self->attr_guards) {
            Py_XDECREF(ag.owner);
            Py_XDECREF(ag.attr_name);
            Py_XDECREF(ag.expected_obj);
        }
        delete self->attr_guards;
        self->attr_guards = nullptr;
    }
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static PyObject* cguard_add_tensor_guard(CGuardEvaluatorObject* self, PyObject* args, PyObject* kwds) {
    int arg_index = 0;
    PyObject* sample = nullptr;
    int dynamic = 0;
    int check_strides = 1;
    int check_requires_grad = 1;
    PyObject* dynamic_dims = Py_None;
    static const char* kwlist[] = {
        "arg_index", "sample", "dynamic", "check_strides", "check_requires_grad", "dynamic_dims", nullptr
    };
    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, "iO|pppO", const_cast<char**>(kwlist),
            &arg_index, &sample, &dynamic, &check_strides, &check_requires_grad, &dynamic_dims)) {
        return nullptr;
    }
    tensorplay::python_c::TensorSlotMeta meta{};
    if (!tensorplay::python_c::tpx_tensor_slot_meta(sample, &meta)) {
        Py_RETURN_FALSE;
    }
    TensorGuardSpec sp{};
    sp.arg_index = arg_index;
    sp.expected_pytype = Py_TYPE(sample);
    Py_INCREF(sp.expected_pytype);
    sp.rank = meta.rank;
    sp.dtype = meta.dtype;
    sp.device_type = meta.device_type;
    sp.device_index = meta.device_index;
    sp.requires_grad = check_requires_grad ? static_cast<int8_t>(meta.requires_grad ? 1 : 0) : -1;
    sp.check_strides = (!dynamic && check_strides);
    sp.check_contiguous = false;

    std::array<bool, tensorplay::python_c::kTensorSlotMaxRank> is_dyn{};
    if (dynamic) {
        for (int d = 0; d < meta.rank; ++d) is_dyn[static_cast<size_t>(d)] = true;
    } else if (dynamic_dims != Py_None) {
        PyObject* it = PyObject_GetIter(dynamic_dims);
        if (!it) { Py_DECREF(sp.expected_pytype); return nullptr; }
        PyObject* item = nullptr;
        while ((item = PyIter_Next(it)) != nullptr) {
            long d = PyLong_AsLong(item);
            Py_DECREF(item);
            if (d >= 0 && d < meta.rank) is_dyn[static_cast<size_t>(d)] = true;
        }
        Py_DECREF(it);
        if (PyErr_Occurred()) { Py_DECREF(sp.expected_pytype); return nullptr; }
    }

    for (int d = 0; d < meta.rank; ++d) {
        sp.sizes[d] = is_dyn[static_cast<size_t>(d)] ? -1 : meta.sizes[d];
        sp.strides[d] = sp.check_strides ? meta.strides[d] : -1;
        sp.min_sizes[d] = 0;
        sp.max_sizes[d] = -1; // -1 = unbounded
        sp.div_sizes[d] = 0;
    }
    self->specs->push_back(sp);
    Py_RETURN_TRUE;
}

static PyObject* cguard_add_dim_bound(CGuardEvaluatorObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 5) {
        PyErr_SetString(PyExc_TypeError, "add_dim_bound(spec_index, dim, min_val, max_val, div_val)");
        return nullptr;
    }
    long si = PyLong_AsLong(args[0]);
    long dim = PyLong_AsLong(args[1]);
    long long mn = PyLong_AsLongLong(args[2]);
    long long mx = PyLong_AsLongLong(args[3]);
    long long dv = PyLong_AsLongLong(args[4]);
    if (PyErr_Occurred()) return nullptr;
    if (si < 0 || static_cast<size_t>(si) >= self->specs->size() ||
        dim < 0 || dim >= (*self->specs)[static_cast<size_t>(si)].rank) {
        PyErr_SetString(PyExc_IndexError, "guard spec or dim index out of range");
        return nullptr;
    }
    auto& sp = (*self->specs)[static_cast<size_t>(si)];
    sp.sizes[dim] = -1;
    sp.min_sizes[dim] = mn;
    sp.max_sizes[dim] = mx;
    sp.div_sizes[dim] = dv;
    Py_RETURN_NONE;
}

static PyObject* cguard_add_dim_eq(CGuardEvaluatorObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError, "add_dim_eq(arg_a, dim_a, arg_b, dim_b)");
        return nullptr;
    }
    DimEqConstraint c{
        static_cast<int32_t>(PyLong_AsLong(args[0])),
        static_cast<int32_t>(PyLong_AsLong(args[1])),
        static_cast<int32_t>(PyLong_AsLong(args[2])),
        static_cast<int32_t>(PyLong_AsLong(args[3])),
    };
    if (PyErr_Occurred()) return nullptr;
    self->eq_constraints->push_back(c);
    Py_RETURN_NONE;
}

static PyObject* cguard_add_dict_version_guard(CGuardEvaluatorObject* self, PyObject* dict_obj) {
    auto ver = watch_dict_version(dict_obj);
    if (!ver) Py_RETURN_FALSE;
    uint64_t expected = ver->load(std::memory_order_relaxed);
    self->dict_guards->push_back(DictVersionGuard{std::move(ver), expected});
    Py_RETURN_TRUE;
}

static PyObject* cguard_add_scalar_guard(CGuardEvaluatorObject* self, PyObject* args, PyObject* kwds) {
    int arg_index = 0;
    PyObject* expected = nullptr;
    int identity_only = 0;
    static const char* kwlist[] = {"arg_index", "expected", "identity_only", nullptr};
    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, "iO|p", const_cast<char**>(kwlist), &arg_index, &expected, &identity_only)) {
        return nullptr;
    }
    ScalarGuardSpec sg{};
    sg.arg_index = arg_index;
    sg.expected_obj = expected;
    Py_INCREF(expected);
    classify_scalar_value(expected, sg.kind, sg.expected_type, sg.expected_i64, sg.expected_f64, identity_only != 0);
    self->scalar_guards->push_back(sg);
    Py_RETURN_TRUE;
}

static PyObject* cguard_add_cell_guard(CGuardEvaluatorObject* self, PyObject* args, PyObject* kwds) {
    PyObject* cell = nullptr;
    int identity_only = 0;
    static const char* kwlist[] = {"cell", "identity_only", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|p", const_cast<char**>(kwlist), &cell, &identity_only)) {
        return nullptr;
    }
    if (!PyCell_Check(cell)) {
        Py_RETURN_FALSE;
    }
    PyObject* val = PyCell_GET(cell);
    if (!val) {
        Py_RETURN_FALSE;
    }
    CellGuardSpec cg{};
    cg.cell = cell;
    Py_INCREF(cell);
    cg.expected_obj = val;
    Py_INCREF(val);
    classify_scalar_value(val, cg.kind, cg.expected_type, cg.expected_i64, cg.expected_f64, identity_only != 0);
    self->cell_guards->push_back(cg);
    Py_RETURN_TRUE;
}

static PyObject* cguard_add_attr_guard(CGuardEvaluatorObject* self, PyObject* args, PyObject* kwds) {
    PyObject* owner = nullptr;
    PyObject* attr_name = nullptr;
    int identity_only = 0;
    static const char* kwlist[] = {"owner", "attr_name", "identity_only", nullptr};
    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, "OO|p", const_cast<char**>(kwlist), &owner, &attr_name, &identity_only)) {
        return nullptr;
    }
    if (!PyUnicode_Check(attr_name)) {
        PyErr_SetString(PyExc_TypeError, "attr_name must be str");
        return nullptr;
    }
    PyObject* val = PyObject_GetAttr(owner, attr_name);
    if (!val) {
        PyErr_Clear();
        Py_RETURN_FALSE;
    }
    AttrGuardSpec ag{};
    ag.owner = owner;
    Py_INCREF(owner);
    ag.attr_name = attr_name;
    Py_INCREF(attr_name);
    ag.expected_obj = val; // steals val ref
    classify_scalar_value(val, ag.kind, ag.expected_type, ag.expected_i64, ag.expected_f64, identity_only != 0);
    self->attr_guards->push_back(ag);
    Py_RETURN_TRUE;
}

static inline bool cguard_check_impl(
    CGuardEvaluatorObject* self, PyObject* const* args, Py_ssize_t nargs) noexcept {
    if (nargs != self->expected_arity) return false;
    if (self->expected_grad_mode >= 0) {
        bool gm = tensorplay::tpx::GradMode::is_enabled();
        if (static_cast<int8_t>(gm ? 1 : 0) != self->expected_grad_mode) return false;
    }
    // 1-ns global / module dict version checks via PyDict_Watch
    const auto& dguards = *self->dict_guards;
    for (size_t i = 0, n = dguards.size(); i < n; ++i) {
        if (dguards[i].version_ptr->load(std::memory_order_relaxed) != dguards[i].expected_version) {
            return false;
        }
    }
    // Scalar / constant / identity arg checks
    const auto& sguards = *self->scalar_guards;
    for (size_t i = 0, n = sguards.size(); i < n; ++i) {
        const auto& sg = sguards[i];
        if (!match_scalar_value(
                args[sg.arg_index], sg.kind, sg.expected_type,
                sg.expected_obj, sg.expected_i64, sg.expected_f64)) {
            return false;
        }
    }
    // Closure cell checks
    const auto& cguards = *self->cell_guards;
    for (size_t i = 0, n = cguards.size(); i < n; ++i) {
        const auto& cg = cguards[i];
        PyObject* cur = PyCell_GET(cg.cell);
        if (!cur || !match_scalar_value(
                cur, cg.kind, cg.expected_type,
                cg.expected_obj, cg.expected_i64, cg.expected_f64)) {
            return false;
        }
    }
    // Object attribute checks (e.g. module.training)
    const auto& aguards = *self->attr_guards;
    for (size_t i = 0, n = aguards.size(); i < n; ++i) {
        const auto& ag = aguards[i];
        PyObject* cur = PyObject_GetAttr(ag.owner, ag.attr_name);
        if (!cur) {
            PyErr_Clear();
            return false;
        }
        bool ok = match_scalar_value(
            cur, ag.kind, ag.expected_type,
            ag.expected_obj, ag.expected_i64, ag.expected_f64);
        Py_DECREF(cur);
        if (!ok) return false;
    }
    // Tensor metadata checks directly via TensorSlotMeta
    tensorplay::python_c::TensorSlotMeta metas[16];
    const auto& specs = *self->specs;
    const size_t nspecs = specs.size();
    const bool need_eq = !self->eq_constraints->empty();
    for (size_t i = 0; i < nspecs; ++i) {
        const TensorGuardSpec& sp = specs[i];
        PyObject* obj = args[sp.arg_index];
        if (Py_TYPE(obj) != sp.expected_pytype) return false;
        tensorplay::python_c::TensorSlotMeta local_meta;
        auto* mp = (need_eq && sp.arg_index < 16) ? &metas[sp.arg_index] : &local_meta;
        if (!tensorplay::python_c::tpx_tensor_slot_meta(obj, mp)) return false;
        if (mp->rank != sp.rank || mp->dtype != sp.dtype ||
            mp->device_type != sp.device_type || mp->device_index != sp.device_index) {
            return false;
        }
        if (sp.requires_grad >= 0 && (mp->requires_grad ? 1 : 0) != sp.requires_grad) {
            return false;
        }
        for (int d = 0; d < sp.rank; ++d) {
            int64_t sz = mp->sizes[d];
            if (sp.sizes[d] >= 0) {
                if (sz != sp.sizes[d]) return false;
            } else {
                if (sz < sp.min_sizes[d]) return false;
                if (sp.max_sizes[d] >= 0 && sz > sp.max_sizes[d]) return false;
                if (sp.div_sizes[d] > 1 && (sz % sp.div_sizes[d]) != 0) return false;
            }
            if (sp.strides[d] >= 0 && mp->strides[d] != sp.strides[d]) return false;
        }
    }
    if (need_eq) {
        for (const auto& eq : *self->eq_constraints) {
            if (eq.arg_a >= 16 || eq.arg_b >= 16) return false;
            if (metas[eq.arg_a].sizes[eq.dim_a] != metas[eq.arg_b].sizes[eq.dim_b]) {
                return false;
            }
        }
    }
    return true;
}

bool cguard_check_fast(CGuardEvaluatorObject* self, PyObject* const* args, Py_ssize_t nargs) noexcept {
    return cguard_check_impl(self, args, nargs);
}

static PyObject* cguard_check(CGuardEvaluatorObject* self, PyObject* const* args, Py_ssize_t nargs) {
    return PyBool_FromLong(cguard_check_impl(self, args, nargs) ? 1 : 0);
}

static PyObject* cguard_check_tuple(CGuardEvaluatorObject* self, PyObject* tup) {
    if (PyTuple_Check(tup)) {
        return PyBool_FromLong(
            cguard_check_impl(self, &PyTuple_GET_ITEM(tup, 0), PyTuple_GET_SIZE(tup)) ? 1 : 0);
    }
    if (PyList_Check(tup)) {
        return PyBool_FromLong(
            cguard_check_impl(self, &PyList_GET_ITEM(tup, 0), PyList_GET_SIZE(tup)) ? 1 : 0);
    }
    PyErr_SetString(PyExc_TypeError, "check_tuple expects tuple or list");
    return nullptr;
}

static PyObject* cguard_call(CGuardEvaluatorObject* self, PyObject* args, PyObject* kwds) {
    if (kwds && PyDict_GET_SIZE(kwds) > 0) Py_RETURN_FALSE;
    return PyBool_FromLong(
        cguard_check_impl(self, &PyTuple_GET_ITEM(args, 0), PyTuple_GET_SIZE(args)) ? 1 : 0);
}

static PyMethodDef cguard_methods[] = {
    {"add_tensor_guard", (PyCFunction)(void*)cguard_add_tensor_guard, METH_VARARGS | METH_KEYWORDS, nullptr},
    {"add_dim_bound", (PyCFunction)(void*)cguard_add_dim_bound, METH_FASTCALL, nullptr},
    {"add_dim_eq", (PyCFunction)(void*)cguard_add_dim_eq, METH_FASTCALL, nullptr},
    {"add_dict_version_guard", (PyCFunction)(void*)cguard_add_dict_version_guard, METH_O, nullptr},
    {"add_scalar_guard", (PyCFunction)(void*)cguard_add_scalar_guard, METH_VARARGS | METH_KEYWORDS, nullptr},
    {"add_cell_guard", (PyCFunction)(void*)cguard_add_cell_guard, METH_VARARGS | METH_KEYWORDS, nullptr},
    {"add_attr_guard", (PyCFunction)(void*)cguard_add_attr_guard, METH_VARARGS | METH_KEYWORDS, nullptr},
    {"check", (PyCFunction)(void*)cguard_check, METH_FASTCALL, nullptr},
    {"check_tuple", (PyCFunction)(void*)cguard_check_tuple, METH_O, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

PyTypeObject CGuardEvaluatorType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "tensorplay._C._graph.GuardEvaluator",
    sizeof(CGuardEvaluatorObject),
    0,
    (destructor)cguard_dealloc,
    0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    nullptr,
    (ternaryfunc)cguard_call,
    nullptr,
    PyObject_GenericGetAttr, PyObject_GenericSetAttr, nullptr,
    Py_TPFLAGS_DEFAULT,
    "Sub-microsecond C++ tensor/global/scalar/closure guard evaluator.",
    nullptr, nullptr, nullptr, 0, nullptr, nullptr,
    cguard_methods, nullptr, nullptr,
    nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
    cguard_new,
};

// ---------------------------------------------------------------------------
// 9. CompiledFrameDispatcher -- Zero-Python-Frame tp_vectorcall Cache Dispatch
// ---------------------------------------------------------------------------
struct FrameDispatchEntry {
    CGuardEvaluatorObject* guard; // strong ref
    PyObject* artifact;           // strong ref
    uint64_t hits;
};

struct CFrameDispatcherObject {
    PyObject_HEAD
    vectorcallfunc vectorcall;
    PyObject* miss_fn; // strong ref
    std::vector<FrameDispatchEntry>* entries;
    int32_t max_entries;
    uint64_t total_hits;
    uint64_t total_misses;
};

static PyObject* cdisp_vectorcall(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames) {
    auto* self = reinterpret_cast<CFrameDispatcherObject*>(callable);
    Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    if (kwnames == nullptr) {
        auto cap = tensorplay::stax::currentCaptureState();
        if (cap.disabled_depth == 0 && cap.compile_depth == 0 && cap.exporting_depth == 0) {
            auto& entries = *self->entries;
            for (size_t i = 0, n = entries.size(); i < n; ++i) {
                if (cguard_check_impl(entries[i].guard, args, nargs)) {
                    entries[i].hits++;
                    self->total_hits++;
                    return PyObject_Vectorcall(
                        entries[i].artifact, args, static_cast<size_t>(nargs), nullptr);
                }
            }
        }
    }
    self->total_misses++;
    return PyObject_Vectorcall(self->miss_fn, args, nargsf, kwnames);
}

static PyObject* cdisp_new(PyTypeObject* type, PyObject* args, PyObject* kwds) {
    PyObject* miss_fn = nullptr;
    int max_entries = 16;
    static const char* kwlist[] = {"miss_fn", "max_entries", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|i", const_cast<char**>(kwlist), &miss_fn, &max_entries)) {
        return nullptr;
    }
    auto* self = reinterpret_cast<CFrameDispatcherObject*>(type->tp_alloc(type, 0));
    if (!self) return nullptr;
    self->vectorcall = cdisp_vectorcall;
    self->miss_fn = miss_fn;
    Py_INCREF(miss_fn);
    self->entries = new std::vector<FrameDispatchEntry>();
    self->max_entries = max_entries > 0 ? max_entries : 16;
    self->total_hits = 0;
    self->total_misses = 0;
    return reinterpret_cast<PyObject*>(self);
}

static int cdisp_traverse(CFrameDispatcherObject* self, visitproc visit, void* arg) {
    Py_VISIT(self->miss_fn);
    if (self->entries) {
        for (auto& e : *self->entries) {
            Py_VISIT(e.guard);
            Py_VISIT(e.artifact);
        }
    }
    return 0;
}

static int cdisp_clear(CFrameDispatcherObject* self) {
    Py_CLEAR(self->miss_fn);
    if (self->entries) {
        for (auto& e : *self->entries) {
            Py_XDECREF(e.guard);
            Py_XDECREF(e.artifact);
        }
        self->entries->clear();
    }
    return 0;
}

static void cdisp_dealloc(CFrameDispatcherObject* self) {
    PyObject_GC_UnTrack(self);
    cdisp_clear(self);
    delete self->entries;
    self->entries = nullptr;
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static PyObject* cdisp_add_entry(CFrameDispatcherObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2 || Py_TYPE(args[0]) != &CGuardEvaluatorType) {
        PyErr_SetString(PyExc_TypeError, "add_entry(guard_evaluator, artifact)");
        return nullptr;
    }
    if (static_cast<int32_t>(self->entries->size()) >= self->max_entries) {
        // Evict oldest entry to keep lookup bounded
        auto& first = self->entries->front();
        Py_XDECREF(first.guard);
        Py_XDECREF(first.artifact);
        self->entries->erase(self->entries->begin());
    }
    auto* g = reinterpret_cast<CGuardEvaluatorObject*>(args[0]);
    Py_INCREF(g);
    Py_INCREF(args[1]);
    self->entries->push_back(FrameDispatchEntry{g, args[1], 0});
    Py_RETURN_NONE;
}

static PyObject* cdisp_clear_entries(CFrameDispatcherObject* self, PyObject*) {
    if (self->entries) {
        for (auto& e : *self->entries) {
            Py_XDECREF(e.guard);
            Py_XDECREF(e.artifact);
        }
        self->entries->clear();
    }
    self->total_hits = 0;
    self->total_misses = 0;
    Py_RETURN_NONE;
}

static PyObject* cdisp_stats(CFrameDispatcherObject* self, PyObject*) {
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    PyObject* sz = PyLong_FromSize_t(self->entries ? self->entries->size() : 0);
    PyObject* h = PyLong_FromUnsignedLongLong(self->total_hits);
    PyObject* m = PyLong_FromUnsignedLongLong(self->total_misses);
    PyDict_SetItemString(d, "entries", sz);
    PyDict_SetItemString(d, "hits", h);
    PyDict_SetItemString(d, "misses", m);
    Py_DECREF(sz); Py_DECREF(h); Py_DECREF(m);
    return d;
}

static PyMethodDef cdisp_methods[] = {
    {"add_entry", (PyCFunction)(void*)cdisp_add_entry, METH_FASTCALL, nullptr},
    {"clear", (PyCFunction)(void*)cdisp_clear_entries, METH_NOARGS, nullptr},
    {"stats", (PyCFunction)(void*)cdisp_stats, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

PyTypeObject CFrameDispatcherType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "tensorplay._C._graph.CompiledFrameDispatcher",
    sizeof(CFrameDispatcherObject),
    0,
    (destructor)cdisp_dealloc,
    offsetof(CFrameDispatcherObject, vectorcall),
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    nullptr,
    PyVectorcall_Call,
    nullptr,
    PyObject_GenericGetAttr, PyObject_GenericSetAttr, nullptr,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC | Py_TPFLAGS_HAVE_VECTORCALL,
    "Zero-Python-frame tp_vectorcall cache dispatcher backed by C++ GuardEvaluator.",
    (traverseproc)cdisp_traverse,
    (inquiry)cdisp_clear,
    nullptr, 0, nullptr, nullptr,
    cdisp_methods, nullptr, nullptr,
    nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
    cdisp_new,
};

// ---------------------------------------------------------------------------
// Module registration & type setup
// ---------------------------------------------------------------------------
static PyObject* py_register_types(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    // (node_cls, proxy_cls, userset_cls, imm_list_cls, imm_dict_cls, err_cls, forget_fn, illegal_names)
    if (nargs < 7 || nargs > 8) {
        PyErr_SetString(PyExc_TypeError, "register_types expects 7 or 8 args");
        return nullptr;
    }
    if (args[0] != Py_None && PyType_Check(args[0])) g_node_py_type = reinterpret_cast<PyTypeObject*>(args[0]);
    if (args[1] != Py_None && PyType_Check(args[1])) g_proxy_type = reinterpret_cast<PyTypeObject*>(args[1]);
    if (args[2] != Py_None && PyType_Check(args[2])) g_userset_type = reinterpret_cast<PyTypeObject*>(args[2]);
    if (args[3] != Py_None && PyType_Check(args[3])) g_imm_list_type = reinterpret_cast<PyTypeObject*>(args[3]);
    if (args[4] != Py_None && PyType_Check(args[4])) g_imm_dict_type = reinterpret_cast<PyTypeObject*>(args[4]);
    if (args[5] != Py_None) {
        Py_INCREF(args[5]);
        Py_XSETREF(g_graph_capture_err, args[5]);
    }
    if (args[6] != Py_None) {
        Py_INCREF(args[6]);
        Py_XSETREF(g_forget_recorded_fn, args[6]);
    }
    if (nargs == 8 && args[7] != Py_None) {
        PyObject* it = PyObject_GetIter(args[7]);
        if (!it) return nullptr;
        g_illegal_names.clear();
        PyObject* item = nullptr;
        while ((item = PyIter_Next(it)) != nullptr) {
            if (PyUnicode_Check(item)) {
                Py_ssize_t l = 0;
                const char* s = PyUnicode_AsUTF8AndSize(item, &l);
                if (s) g_illegal_names.emplace(s, static_cast<size_t>(l));
            }
            Py_DECREF(item);
        }
        Py_DECREF(it);
        if (PyErr_Occurred()) return nullptr;
    }
    Py_RETURN_NONE;
}

static PyObject* py_add_illegal_name(PyObject* /*self*/, PyObject* name_obj) {
    Py_ssize_t l = 0;
    const char* s = PyUnicode_AsUTF8AndSize(name_obj, &l);
    if (!s) return nullptr;
    g_illegal_names.emplace(s, static_cast<size_t>(l));
    Py_RETURN_NONE;
}

static PyMethodDef graph_module_methods[] = {
    {"register_types", (PyCFunction)py_register_types, METH_FASTCALL, nullptr},
    {"add_illegal_name", (PyCFunction)py_add_illegal_name, METH_O, nullptr},
    {"map_arg", (PyCFunction)py_map_arg, METH_FASTCALL, nullptr},
    {"map_aggregate", (PyCFunction)py_map_aggregate, METH_FASTCALL, nullptr},
    {"iter_nodes", (PyCFunction)py_iter_nodes, METH_O, nullptr},
    {"update_args_kwargs", (PyCFunction)py_update_args_kwargs, METH_FASTCALL, nullptr},
    {"replace_input_with", (PyCFunction)py_replace_input_with, METH_FASTCALL, nullptr},
    {"lint", (PyCFunction)py_lint, METH_FASTCALL, nullptr},
    {"dce", (PyCFunction)py_dce, METH_FASTCALL, nullptr},
    {"compute_last_uses", (PyCFunction)py_compute_last_uses, METH_O, nullptr},
    {"map_nodes_from_env", (PyCFunction)py_map_nodes_from_env, METH_FASTCALL, nullptr},
    {"run_graph", (PyCFunction)py_run_graph, METH_FASTCALL, nullptr},
    {"match_subgraph", (PyCFunction)py_match_subgraph, METH_FASTCALL, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

static PyModuleDef graph_module_def = {
    PyModuleDef_HEAD_INIT,
    "tensorplay._C._graph",
    "Native C++20 Graph IR core for tensorplay.graph.",
    -1,
    graph_module_methods,
};

static void init_interned_strings() {
    auto mk = [](const char* s) { return PyUnicode_InternFromString(s); };
    g_str_node_attr = mk("node");
    g_str_items_attr = mk("_items");
    g_str_fields_attr = mk("_fields");
    g_str_rename = mk("_rename");
    g_str_is_impure = mk("is_impure");
    g_str_side_effect = mk("side_effect");
    g_str_out = mk("out");
    g_str_inplace = mk("inplace");
    g_str_default = mk("default");
    g_str_schema = mk("_schema");
    g_str_is_mutable = mk("is_mutable");
    g_str_tp_effectful = mk("_tensorplay_effectful");
    g_str_dunder_name = mk("__name__");
    g_str_dunder_module = mk("__module__");
    g_str_nondet_seeded = mk("_nondeterministic_seeded");
    g_str_live_names = mk("_live_names");
    g_str_lookup_table = mk("_find_nodes_lookup_table");
    g_str_stack_trace = mk("stack_trace");
    g_str_format_node = mk("format_node");
    g_str_get_attr = mk("_get_attr");

    g_op_placeholder = mk("placeholder");
    g_op_get_attr = mk("get_attr");
    g_op_call_function = mk("call_function");
    g_op_call_method = mk("call_method");
    g_op_call_module = mk("call_module");
    g_op_output = mk("output");
}

} // namespace graph_core
} // namespace tensorplay

void init_graph_core(py::module_& m) {
    using namespace tensorplay::graph_core;
    init_interned_strings();

    if (PyType_Ready(&CNodeType) < 0) throw py::error_already_set();
    if (PyType_Ready(&CFindNodesTableType) < 0) throw py::error_already_set();
    if (PyType_Ready(&CNodeListIterType) < 0) throw py::error_already_set();
    if (PyType_Ready(&CNodeListType) < 0) throw py::error_already_set();
    if (PyType_Ready(&CNamespaceType) < 0) throw py::error_already_set();
    if (PyType_Ready(&CGuardEvaluatorType) < 0) throw py::error_already_set();
    if (PyType_Ready(&CFrameDispatcherType) < 0) throw py::error_already_set();

    PyObject* submod = PyModule_Create(&graph_module_def);
    if (!submod) throw py::error_already_set();

    Py_INCREF(&CNodeType);
    PyModule_AddObject(submod, "_CNodeBase", reinterpret_cast<PyObject*>(&CNodeType));
    Py_INCREF(&CFindNodesTableType);
    PyModule_AddObject(submod, "_CFindNodesLookupTable", reinterpret_cast<PyObject*>(&CFindNodesTableType));
    Py_INCREF(&CNodeListType);
    PyModule_AddObject(submod, "_CNodeList", reinterpret_cast<PyObject*>(&CNodeListType));
    Py_INCREF(&CNamespaceType);
    PyModule_AddObject(submod, "Namespace", reinterpret_cast<PyObject*>(&CNamespaceType));
    Py_INCREF(&CGuardEvaluatorType);
    PyModule_AddObject(submod, "GuardEvaluator", reinterpret_cast<PyObject*>(&CGuardEvaluatorType));
    Py_INCREF(&CFrameDispatcherType);
    PyModule_AddObject(submod, "CompiledFrameDispatcher", reinterpret_cast<PyObject*>(&CFrameDispatcherType));

    m.attr("_graph") = py::reinterpret_steal<py::object>(submod);
}
