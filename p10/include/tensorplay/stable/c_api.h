#ifndef TENSORPLAY_STABLE_C_API_H
#define TENSORPLAY_STABLE_C_API_H

/*
 * TensorPlay Stable C ABI (v1.0)
 *
 * Binary-stable boundary between libp10 and out-of-tree backend / operator
 * plugins.  Every declaration in this header is plain C11 and carries no
 * dependency on internal p10 headers, C++ standard-library layouts, RTTI, or
 * C++ exceptions across shared-library boundaries.
 *
 * Compatibility contract:
 *   - Existing enum discriminants and function signatures are frozen within
 *     a major ABI version.
 *   - Callback vtables carry `struct_size = sizeof(...)` as their first field
 *     so minor revisions may append optional callbacks without breaking older
 *     compiled plugins.
 *   - All functions return TP_Status and never throw across the ABI boundary.
 *     Detailed diagnostics are retrievable via tp_stable_last_error().
 */

#include <stddef.h>
#include <stdint.h>

#define TP_STABLE_ABI_VERSION_MAJOR 1u
#define TP_STABLE_ABI_VERSION_MINOR 0u

#if defined(TP_STATIC_BUILD)
    #define TP_STABLE_API
#elif defined(_WIN32)
    #if defined(p10_EXPORTS) || defined(P10_EXPORTS) || defined(TENSORPLAY_EXPORTS)
        #define TP_STABLE_API __declspec(dllexport)
    #else
        #define TP_STABLE_API __declspec(dllimport)
    #endif
#elif defined(__GNUC__) || defined(__clang__)
    #define TP_STABLE_API __attribute__((visibility("default")))
#else
    #define TP_STABLE_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * Status & thread-local diagnostics
 * ------------------------------------------------------------------------- */

typedef int32_t TP_Status;

enum {
    TP_OK = 0,
    TP_ERR_INVALID_ARGUMENT = 1,
    TP_ERR_RUNTIME = 2,
    TP_ERR_NOT_IMPLEMENTED = 3,
    TP_ERR_OUT_OF_MEMORY = 4,
    TP_ERR_TYPE = 5,
    TP_ERR_VALUE = 6,
    TP_ERR_INDEX = 7,
    TP_ERR_ABI_MISMATCH = 8,
    TP_ERR_BUFFER_TOO_SMALL = 9,
    TP_ERR_UNKNOWN = 10
};

/* Query the runtime's stable ABI version. */
TP_STABLE_API TP_Status tp_stable_abi_version(uint32_t* out_major, uint32_t* out_minor);

/* Thread-local diagnostic message from the most recent failing call, or "". */
TP_STABLE_API const char* tp_stable_last_error(void);
TP_STABLE_API void tp_stable_clear_error(void);

/* Record an error from inside a plugin callback before returning a non-zero
 * TP_Status to the runtime. */
TP_STABLE_API void tp_stable_set_error(TP_Status code, const char* message);

/* -------------------------------------------------------------------------
 * Frozen value types & discriminants
 * ------------------------------------------------------------------------- */

typedef int32_t TP_DeviceType;

enum {
    TP_DEVICE_CPU = 0,
    TP_DEVICE_CUDA = 1,
    TP_DEVICE_HIP = 2,
    TP_DEVICE_MPS = 3,
    TP_DEVICE_MTIA = 4,
    TP_DEVICE_XPU = 5,
    TP_DEVICE_HPU = 6,
    TP_DEVICE_PRIVATEUSE1 = 7,
    TP_DEVICE_VULKAN = 8,
    TP_DEVICE_META = 9,
    TP_DEVICE_UNKNOWN = 10
};

typedef struct TP_Device {
    TP_DeviceType type;
    int64_t index;
} TP_Device;

typedef int32_t TP_DType;

enum {
    TP_DTYPE_UINT8 = 0,
    TP_DTYPE_INT8 = 1,
    TP_DTYPE_INT16 = 2,
    TP_DTYPE_INT32 = 3,
    TP_DTYPE_INT64 = 4,
    TP_DTYPE_UINT16 = 5,
    TP_DTYPE_UINT32 = 6,
    TP_DTYPE_UINT64 = 7,
    TP_DTYPE_FLOAT32 = 8,
    TP_DTYPE_FLOAT64 = 9,
    TP_DTYPE_FLOAT16 = 10,
    TP_DTYPE_BFLOAT16 = 11,
    TP_DTYPE_BOOL = 12,
    TP_DTYPE_COMPLEX_FLOAT = 13,
    TP_DTYPE_COMPLEX_DOUBLE = 14,
    TP_DTYPE_COMPLEX_HALF = 15,
    TP_DTYPE_BCOMPLEX32 = 16,
    TP_DTYPE_FLOAT8_E4M3FN = 17,
    TP_DTYPE_FLOAT8_E5M2 = 18,
    TP_DTYPE_QINT8 = 19,
    TP_DTYPE_QUINT8 = 20,
    TP_DTYPE_QINT32 = 21,
    TP_DTYPE_QUINT2X4 = 22,
    TP_DTYPE_UNDEFINED = 23,
    TP_DTYPE_FLOAT8_E4M3FNUZ = 24,
    TP_DTYPE_FLOAT8_E5M2FNUZ = 25,
    TP_DTYPE_FLOAT8_E8M0FNU = 26,
    TP_DTYPE_QUINT4X2 = 27,
    TP_DTYPE_QUINT1X8 = 28
};

TP_STABLE_API TP_Status tp_stable_dtype_itemsize(TP_DType dtype, size_t* out_size);

typedef int32_t TP_DispatchKey;

enum {
    TP_DISPATCH_CPU = 0,
    TP_DISPATCH_CUDA = 1,
    TP_DISPATCH_VULKAN = 2,
    TP_DISPATCH_SPARSE_CPU = 3,
    TP_DISPATCH_SPARSE_CUDA = 4,
    TP_DISPATCH_SPARSE = 5,
    TP_DISPATCH_META = 6,
    TP_DISPATCH_MPS = 7,
    TP_DISPATCH_PRIVATEUSE1 = 8,
    TP_DISPATCH_COMPOSITE = 100
};

typedef int32_t TP_ScalarTag;

enum {
    TP_SCALAR_UNDEFINED = 0,
    TP_SCALAR_BOOL = 1,
    TP_SCALAR_INT64 = 2,
    TP_SCALAR_UINT64 = 3,
    TP_SCALAR_FLOAT64 = 4,
    TP_SCALAR_COMPLEX128 = 5
};

typedef struct TP_Scalar {
    TP_ScalarTag tag;
    int32_t reserved;
    union {
        int64_t i;
        uint64_t u;
        double f;
        double c[2]; /* [real, imag] */
    } value;
} TP_Scalar;

typedef int32_t TP_ValueKind;

enum {
    TP_VAL_NONE = 0,
    TP_VAL_TENSOR = 1,
    TP_VAL_TENSOR_MUT = 2,
    TP_VAL_INT64 = 3,
    TP_VAL_DOUBLE = 4,
    TP_VAL_BOOL = 5,
    TP_VAL_SCALAR = 6,
    TP_VAL_DTYPE = 7,
    TP_VAL_DEVICE = 8,
    TP_VAL_STRING = 9,
    TP_VAL_INT64_LIST = 10,
    TP_VAL_DOUBLE_LIST = 11,
    TP_VAL_BOOL_LIST = 12,
    TP_VAL_TENSOR_LIST = 13,
    TP_VAL_OPT_TENSOR_LIST = 14,
    TP_VAL_UNKNOWN = 255
};

/* Flags for tp_stable_call_boxed. */
enum {
    TP_CALL_DEFAULT = 0u,
    TP_CALL_EXCLUDE_AUTOGRAD = 1u << 0,
    TP_CALL_EXCLUDE_AUTOCAST = 1u << 1,
    TP_CALL_EXCLUDE_VMAP = 1u << 2,
    TP_CALL_EXCLUDE_ALL_LAYERS = 7u
};

/* -------------------------------------------------------------------------
 * Opaque runtime handles
 * ------------------------------------------------------------------------- */

typedef struct TP_TensorOpaque* TP_Tensor;
typedef struct TP_StorageOpaque* TP_Storage;
typedef struct TP_BoxedStackOpaque* TP_BoxedStack;
typedef struct TP_OpHandleOpaque* TP_OpHandle;

typedef void (*TP_DeleterFn)(void* ctx);

/* -------------------------------------------------------------------------
 * Out-of-tree backend naming, allocators, device hooks, and profiler timers
 * ------------------------------------------------------------------------- */

TP_STABLE_API TP_Status tp_stable_register_privateuse1_backend(const char* name);
TP_STABLE_API TP_Status tp_stable_is_privateuse1_backend_registered(int32_t* out_registered);
TP_STABLE_API TP_Status tp_stable_get_privateuse1_backend(
    char* out_buf, size_t buf_size, size_t* out_len);

/* Versioned allocator vtable.
 * On success, `allocate` sets `*out_ptr`, `*out_ctx`, and `*out_deleter`
 * (the deleter may be NULL for a no-op release; otherwise it is invoked with
 * `*out_ctx` when the allocation's last reference drops). */
typedef struct TP_AllocatorVTable {
    size_t struct_size;
    void* user_data;
    TP_Status (*allocate)(
        void* user_data,
        size_t nbytes,
        TP_Device device,
        void** out_ptr,
        void** out_ctx,
        TP_DeleterFn* out_deleter);
} TP_AllocatorVTable;

TP_STABLE_API TP_Status tp_stable_set_allocator(
    TP_DeviceType device_type,
    const TP_AllocatorVTable* vtable,
    uint8_t priority);

/* Versioned PrivateUse1 device hooks vtable.  Any callback left NULL falls
 * back to the runtime's default behavior for PrivateUse1HooksInterface. */
typedef struct TP_DeviceHooksVTable {
    size_t struct_size;
    void* user_data;
    int32_t (*is_available)(void* user_data);
    int64_t (*device_count)(void* user_data);
    int64_t (*current_device)(void* user_data);
    TP_Status (*set_device)(void* user_data, int64_t index);
    TP_Status (*synchronize)(void* user_data, int64_t index);
    TP_Status (*copy_bytes)(
        void* user_data,
        void* destination,
        TP_Device destination_device,
        const void* source,
        TP_Device source_device,
        size_t nbytes);
    TP_Status (*memory_info)(
        void* user_data,
        int64_t index,
        size_t* out_free_bytes,
        size_t* out_total_bytes);
    int32_t (*is_pinned_ptr)(void* user_data, const void* data);
    const TP_AllocatorVTable* pinned_allocator;
    void (*record_stream)(void* user_data, int64_t device_index, void* data);
} TP_DeviceHooksVTable;

TP_STABLE_API TP_Status tp_stable_register_privateuse1_hooks(
    const TP_DeviceHooksVTable* vtable);
TP_STABLE_API TP_Status tp_stable_is_privateuse1_hooks_registered(
    int32_t* out_registered);

/* Versioned profiler device timer vtable.  Pass NULL to uninstall. */
typedef struct TP_DeviceTimerVTable {
    size_t struct_size;
    void* user_data;
    int32_t (*current_device)(void* user_data);
    void* (*record)(void* user_data, int32_t device);
    int32_t (*elapsed_ms)(
        void* user_data, void* start_event, void* end_event, float* out_ms);
    void (*release)(void* user_data, void* event);
} TP_DeviceTimerVTable;

TP_STABLE_API TP_Status tp_stable_register_privateuse1_timer_hooks(
    const TP_DeviceTimerVTable* vtable);

/* -------------------------------------------------------------------------
 * Storage & Tensor lifecycle and introspection
 * ------------------------------------------------------------------------- */

TP_STABLE_API TP_Status tp_stable_storage_create_allocated(
    size_t nbytes, TP_Device device, TP_Storage* out_storage);

TP_STABLE_API TP_Status tp_stable_storage_create_from_external(
    void* data,
    void* ctx,
    TP_DeleterFn deleter,
    size_t nbytes,
    TP_Device device,
    TP_Storage* out_storage);

TP_STABLE_API void tp_stable_storage_destroy(TP_Storage storage);
TP_STABLE_API TP_Status tp_stable_storage_data(TP_Storage storage, void** out_data);
TP_STABLE_API TP_Status tp_stable_storage_nbytes(TP_Storage storage, size_t* out_nbytes);
TP_STABLE_API TP_Status tp_stable_storage_device(TP_Storage storage, TP_Device* out_device);

TP_STABLE_API TP_Status tp_stable_tensor_create_from_storage(
    TP_Storage storage,
    const int64_t* sizes,
    size_t ndim,
    const int64_t* strides_or_null,
    TP_DType dtype,
    int64_t storage_offset,
    TP_Tensor* out_tensor);

TP_STABLE_API TP_Status tp_stable_tensor_empty(
    const int64_t* sizes,
    size_t ndim,
    TP_DType dtype,
    TP_Device device,
    TP_Tensor* out_tensor);

TP_STABLE_API void tp_stable_tensor_destroy(TP_Tensor tensor);
TP_STABLE_API TP_Status tp_stable_tensor_retain(TP_Tensor tensor, TP_Tensor* out_tensor);

TP_STABLE_API TP_Status tp_stable_tensor_defined(TP_Tensor tensor, int32_t* out_defined);
TP_STABLE_API TP_Status tp_stable_tensor_ndim(TP_Tensor tensor, int64_t* out_ndim);
TP_STABLE_API TP_Status tp_stable_tensor_sizes(
    TP_Tensor tensor, int64_t* out_sizes, size_t max_ndim, size_t* out_ndim);
TP_STABLE_API TP_Status tp_stable_tensor_strides(
    TP_Tensor tensor, int64_t* out_strides, size_t max_ndim, size_t* out_ndim);
TP_STABLE_API TP_Status tp_stable_tensor_numel(TP_Tensor tensor, int64_t* out_numel);
TP_STABLE_API TP_Status tp_stable_tensor_dtype(TP_Tensor tensor, TP_DType* out_dtype);
TP_STABLE_API TP_Status tp_stable_tensor_device(TP_Tensor tensor, TP_Device* out_device);
TP_STABLE_API TP_Status tp_stable_tensor_storage_offset(
    TP_Tensor tensor, int64_t* out_offset);
TP_STABLE_API TP_Status tp_stable_tensor_data_ptr(TP_Tensor tensor, void** out_data);
TP_STABLE_API TP_Status tp_stable_tensor_storage_data_ptr(
    TP_Tensor tensor, void** out_data);
TP_STABLE_API TP_Status tp_stable_tensor_storage_nbytes(
    TP_Tensor tensor, size_t* out_nbytes);
TP_STABLE_API TP_Status tp_stable_tensor_is_contiguous(
    TP_Tensor tensor, int32_t* out_contiguous);
TP_STABLE_API TP_Status tp_stable_tensor_item(TP_Tensor tensor, TP_Scalar* out_scalar);

/* -------------------------------------------------------------------------
 * Boxed argument/result stack
 * ------------------------------------------------------------------------- */

TP_STABLE_API TP_Status tp_stable_stack_create(TP_BoxedStack* out_stack);
TP_STABLE_API void tp_stable_stack_destroy(TP_BoxedStack stack);
TP_STABLE_API TP_Status tp_stable_stack_size(TP_BoxedStack stack, size_t* out_size);
TP_STABLE_API TP_Status tp_stable_stack_clear(TP_BoxedStack stack);
TP_STABLE_API TP_Status tp_stable_stack_arg_kind(
    TP_BoxedStack stack, size_t index, TP_ValueKind* out_kind);
TP_STABLE_API TP_Status tp_stable_stack_is_none(
    TP_BoxedStack stack, size_t index, int32_t* out_is_none);

/* Replace the entire stack with the exact slot currently at `input_index`,
 * preserving mutable-reference borrow identity for in-place / out= ops. */
TP_STABLE_API TP_Status tp_stable_stack_return_input(
    TP_BoxedStack stack, size_t input_index);

/* Stack readers */
TP_STABLE_API TP_Status tp_stable_stack_get_tensor(
    TP_BoxedStack stack, size_t index, TP_Tensor* out_tensor);
TP_STABLE_API TP_Status tp_stable_stack_get_opt_tensor(
    TP_BoxedStack stack, size_t index, int32_t* out_has_value, TP_Tensor* out_tensor);
TP_STABLE_API TP_Status tp_stable_stack_get_int64(
    TP_BoxedStack stack, size_t index, int64_t* out_val);
TP_STABLE_API TP_Status tp_stable_stack_get_opt_int64(
    TP_BoxedStack stack, size_t index, int32_t* out_has_value, int64_t* out_val);
TP_STABLE_API TP_Status tp_stable_stack_get_double(
    TP_BoxedStack stack, size_t index, double* out_val);
TP_STABLE_API TP_Status tp_stable_stack_get_opt_double(
    TP_BoxedStack stack, size_t index, int32_t* out_has_value, double* out_val);
TP_STABLE_API TP_Status tp_stable_stack_get_bool(
    TP_BoxedStack stack, size_t index, int32_t* out_val);
TP_STABLE_API TP_Status tp_stable_stack_get_opt_bool(
    TP_BoxedStack stack, size_t index, int32_t* out_has_value, int32_t* out_val);
TP_STABLE_API TP_Status tp_stable_stack_get_scalar(
    TP_BoxedStack stack, size_t index, TP_Scalar* out_val);
TP_STABLE_API TP_Status tp_stable_stack_get_opt_scalar(
    TP_BoxedStack stack, size_t index, int32_t* out_has_value, TP_Scalar* out_val);
TP_STABLE_API TP_Status tp_stable_stack_get_dtype(
    TP_BoxedStack stack, size_t index, TP_DType* out_val);
TP_STABLE_API TP_Status tp_stable_stack_get_opt_dtype(
    TP_BoxedStack stack, size_t index, int32_t* out_has_value, TP_DType* out_val);
TP_STABLE_API TP_Status tp_stable_stack_get_device(
    TP_BoxedStack stack, size_t index, TP_Device* out_val);
TP_STABLE_API TP_Status tp_stable_stack_get_opt_device(
    TP_BoxedStack stack, size_t index, int32_t* out_has_value, TP_Device* out_val);
TP_STABLE_API TP_Status tp_stable_stack_get_string(
    TP_BoxedStack stack, size_t index, char* out_buf, size_t buf_size, size_t* out_len);
TP_STABLE_API TP_Status tp_stable_stack_get_int64_list(
    TP_BoxedStack stack, size_t index, int64_t* out_vals, size_t max_len, size_t* out_len);
TP_STABLE_API TP_Status tp_stable_stack_get_tensor_list(
    TP_BoxedStack stack, size_t index, TP_Tensor* out_tensors, size_t max_len, size_t* out_len);

/* Stack writers */
TP_STABLE_API TP_Status tp_stable_stack_push_tensor(
    TP_BoxedStack stack, TP_Tensor tensor);
/* Push a mutable borrow (`Tensor&`) pointing to `tensor`.  The caller must
 * keep `tensor` alive for the duration of any dispatch call using `stack`. */
TP_STABLE_API TP_Status tp_stable_stack_push_tensor_mut(
    TP_BoxedStack stack, TP_Tensor tensor);
TP_STABLE_API TP_Status tp_stable_stack_push_opt_tensor(
    TP_BoxedStack stack, int32_t has_value, TP_Tensor tensor_or_null);
TP_STABLE_API TP_Status tp_stable_stack_push_int64(TP_BoxedStack stack, int64_t val);
TP_STABLE_API TP_Status tp_stable_stack_push_opt_int64(
    TP_BoxedStack stack, int32_t has_value, int64_t val);
TP_STABLE_API TP_Status tp_stable_stack_push_double(TP_BoxedStack stack, double val);
TP_STABLE_API TP_Status tp_stable_stack_push_opt_double(
    TP_BoxedStack stack, int32_t has_value, double val);
TP_STABLE_API TP_Status tp_stable_stack_push_bool(TP_BoxedStack stack, int32_t val);
TP_STABLE_API TP_Status tp_stable_stack_push_opt_bool(
    TP_BoxedStack stack, int32_t has_value, int32_t val);
TP_STABLE_API TP_Status tp_stable_stack_push_scalar(TP_BoxedStack stack, TP_Scalar val);
TP_STABLE_API TP_Status tp_stable_stack_push_opt_scalar(
    TP_BoxedStack stack, int32_t has_value, TP_Scalar val);
TP_STABLE_API TP_Status tp_stable_stack_push_dtype(TP_BoxedStack stack, TP_DType val);
TP_STABLE_API TP_Status tp_stable_stack_push_opt_dtype(
    TP_BoxedStack stack, int32_t has_value, TP_DType val);
TP_STABLE_API TP_Status tp_stable_stack_push_device(TP_BoxedStack stack, TP_Device val);
TP_STABLE_API TP_Status tp_stable_stack_push_opt_device(
    TP_BoxedStack stack, int32_t has_value, TP_Device val);
TP_STABLE_API TP_Status tp_stable_stack_push_string(TP_BoxedStack stack, const char* str);
TP_STABLE_API TP_Status tp_stable_stack_push_int64_list(
    TP_BoxedStack stack, const int64_t* vals, size_t len);
TP_STABLE_API TP_Status tp_stable_stack_push_tensor_list(
    TP_BoxedStack stack, const TP_Tensor* tensors, size_t len);

/* -------------------------------------------------------------------------
 * Boxed operator registration, dispatch, and host fallback
 * ------------------------------------------------------------------------- */

typedef TP_Status (*TP_BoxedKernelFn)(
    void* user_data,
    const char* op_name,
    TP_DispatchKey key,
    TP_BoxedStack stack);

TP_STABLE_API TP_Status tp_stable_find_op(const char* op_name, TP_OpHandle* out_handle);
TP_STABLE_API TP_Status tp_stable_op_name(TP_OpHandle handle, const char** out_name);
TP_STABLE_API TP_Status tp_stable_has_kernel(
    const char* op_name, TP_DispatchKey key, int32_t* out_has_kernel);

TP_STABLE_API TP_Status tp_stable_register_boxed_kernel(
    const char* op_name,
    TP_DispatchKey key,
    TP_BoxedKernelFn kernel,
    void* user_data);

TP_STABLE_API TP_Status tp_stable_set_boxed_fallback(
    TP_DispatchKey backend,
    TP_BoxedKernelFn kernel,
    void* user_data);

TP_STABLE_API TP_Status tp_stable_call_boxed(
    TP_OpHandle handle,
    TP_DispatchKey key,
    TP_BoxedStack stack,
    uint32_t flags);

TP_STABLE_API TP_Status tp_stable_register_host_fallbacks(
    TP_DispatchKey backend,
    int32_t* out_count);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TENSORPLAY_STABLE_C_API_H */
