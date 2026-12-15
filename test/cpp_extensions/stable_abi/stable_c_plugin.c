/*
 * Pure C11 out-of-tree TensorPlay device backend ("stablec").
 *
 * Compiled with a plain C11 compiler (`cc -std=c11 -Wall -Wextra -Werror`)
 * and includes ONLY <tensorplay/stable/c_api.h> -- zero internal p10 headers,
 * zero C++ runtime symbols, zero generated headers.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <tensorplay/stable/c_api.h>

#define STABLEC_DEVICE_COUNT 2

static _Thread_local int64_t g_current_device = 0;
static int64_t g_native_add_calls = 0;
static TP_OpHandle g_cpu_copy_op = NULL;

/* -------------------------------------------------------------------------
 * Allocator
 * ------------------------------------------------------------------------- */

static void stablec_free(void* ctx) {
    free(ctx);
}

static TP_Status stablec_allocate(
    void* user_data,
    size_t nbytes,
    TP_Device device,
    void** out_ptr,
    void** out_ctx,
    TP_DeleterFn* out_deleter) {
    (void)user_data;
    int64_t idx = device.index < 0 ? g_current_device : device.index;
    if (idx < 0 || idx >= STABLEC_DEVICE_COUNT) {
        tp_stable_set_error(TP_ERR_INDEX, "stablec: device index out of range");
        return TP_ERR_INDEX;
    }
    if (nbytes == 0) {
        *out_ptr = NULL;
        *out_ctx = NULL;
        *out_deleter = NULL;
        return TP_OK;
    }
    size_t aligned = ((nbytes + 63u) / 64u) * 64u;
    void* ptr = aligned_alloc(64u, aligned);
    if (ptr == NULL) {
        tp_stable_set_error(TP_ERR_OUT_OF_MEMORY, "stablec: out of memory");
        return TP_ERR_OUT_OF_MEMORY;
    }
    *out_ptr = ptr;
    *out_ctx = ptr;
    *out_deleter = stablec_free;
    return TP_OK;
}

/* -------------------------------------------------------------------------
 * Device hooks
 * ------------------------------------------------------------------------- */

static int32_t stablec_is_available(void* user_data) {
    (void)user_data;
    return 1;
}

static int64_t stablec_device_count(void* user_data) {
    (void)user_data;
    return STABLEC_DEVICE_COUNT;
}

static int64_t stablec_current_device(void* user_data) {
    (void)user_data;
    return g_current_device;
}

static TP_Status stablec_set_device(void* user_data, int64_t index) {
    (void)user_data;
    if (index < 0 || index >= STABLEC_DEVICE_COUNT) {
        tp_stable_set_error(TP_ERR_INDEX, "stablec: set_device index out of range");
        return TP_ERR_INDEX;
    }
    g_current_device = index;
    return TP_OK;
}

static TP_Status stablec_copy_bytes(
    void* user_data,
    void* destination,
    TP_Device destination_device,
    const void* source,
    TP_Device source_device,
    size_t nbytes) {
    (void)user_data;
    (void)destination_device;
    (void)source_device;
    if (nbytes > 0) {
        memcpy(destination, source, nbytes);
    }
    return TP_OK;
}

static TP_Status stablec_memory_info(
    void* user_data,
    int64_t index,
    size_t* out_free_bytes,
    size_t* out_total_bytes) {
    (void)user_data;
    if (index < 0 || index >= STABLEC_DEVICE_COUNT) {
        tp_stable_set_error(TP_ERR_INDEX, "stablec: memory_info index out of range");
        return TP_ERR_INDEX;
    }
    *out_free_bytes = (size_t)1u << 30;
    *out_total_bytes = (size_t)1u << 30;
    return TP_OK;
}

/* -------------------------------------------------------------------------
 * Profiler timer hooks
 * ------------------------------------------------------------------------- */

static int32_t stablec_timer_current_device(void* user_data) {
    (void)user_data;
    return (int32_t)g_current_device;
}

static void* stablec_timer_record(void* user_data, int32_t device) {
    (void)user_data;
    (void)device;
    uint64_t* ts = (uint64_t*)malloc(sizeof(uint64_t));
    if (!ts) return NULL;
    struct timespec now;
    timespec_get(&now, TIME_UTC);
    *ts = (uint64_t)now.tv_sec * 1000000000ull + (uint64_t)now.tv_nsec;
    return ts;
}

static int32_t stablec_timer_elapsed_ms(
    void* user_data, void* start_ev, void* end_ev, float* out_ms) {
    (void)user_data;
    if (!start_ev || !end_ev || !out_ms) return 0;
    uint64_t s = *(const uint64_t*)start_ev;
    uint64_t e = *(const uint64_t*)end_ev;
    *out_ms = (float)((double)(e >= s ? (e - s) : 0ull) * 1e-6);
    return 1;
}

static void stablec_timer_release(void* user_data, void* ev) {
    (void)user_data;
    free(ev);
}

/* -------------------------------------------------------------------------
 * Helpers & native boxed kernels
 * ------------------------------------------------------------------------- */

static TP_Status make_host_alias(TP_Tensor t, TP_Tensor* out_host) {
    void* base = NULL;
    size_t nbytes = 0;
    TP_DType dtype = TP_DTYPE_UNDEFINED;
    int64_t offset = 0;
    size_t ndim = 0;
    TP_Status st;

    if ((st = tp_stable_tensor_storage_data_ptr(t, &base)) != TP_OK) return st;
    if ((st = tp_stable_tensor_storage_nbytes(t, &nbytes)) != TP_OK) return st;
    if ((st = tp_stable_tensor_dtype(t, &dtype)) != TP_OK) return st;
    if ((st = tp_stable_tensor_storage_offset(t, &offset)) != TP_OK) return st;
    if ((st = tp_stable_tensor_sizes(t, NULL, 0, &ndim)) != TP_OK) return st;

    int64_t* sizes = ndim > 0 ? (int64_t*)malloc(ndim * sizeof(int64_t)) : NULL;
    int64_t* strides = ndim > 0 ? (int64_t*)malloc(ndim * sizeof(int64_t)) : NULL;
    if (ndim > 0 && (!sizes || !strides)) {
        free(sizes);
        free(strides);
        tp_stable_set_error(TP_ERR_OUT_OF_MEMORY, "stablec: host alias OOM");
        return TP_ERR_OUT_OF_MEMORY;
    }
    if (ndim > 0) {
        st = tp_stable_tensor_sizes(t, sizes, ndim, &ndim);
        if (st == TP_OK) st = tp_stable_tensor_strides(t, strides, ndim, &ndim);
        if (st != TP_OK) {
            free(sizes);
            free(strides);
            return st;
        }
    }

    TP_Device cpu = {TP_DEVICE_CPU, -1};
    TP_Storage view = NULL;
    st = tp_stable_storage_create_from_external(base, NULL, NULL, nbytes, cpu, &view);
    if (st == TP_OK) {
        st = tp_stable_tensor_create_from_storage(
            view, sizes, ndim, strides, dtype, offset, out_host);
        tp_stable_storage_destroy(view);
    }
    free(sizes);
    free(strides);
    return st;
}

static TP_Status create_empty_tensor(
    TP_BoxedStack stack, size_t size_idx, size_t dtype_idx, size_t dev_idx, size_t pin_idx) {
    TP_Status st;
    size_t ndim = 0;
    if ((st = tp_stable_stack_get_int64_list(stack, size_idx, NULL, 0, &ndim)) != TP_OK) return st;

    int64_t* sizes = ndim > 0 ? (int64_t*)malloc(ndim * sizeof(int64_t)) : NULL;
    if (ndim > 0 && !sizes) return TP_ERR_OUT_OF_MEMORY;
    if (ndim > 0) {
        st = tp_stable_stack_get_int64_list(stack, size_idx, sizes, ndim, &ndim);
        if (st != TP_OK) {
            free(sizes);
            return st;
        }
    }

    int32_t has_dtype = 0;
    TP_DType dtype = TP_DTYPE_FLOAT32;
    st = tp_stable_stack_get_opt_dtype(stack, dtype_idx, &has_dtype, &dtype);
    if (st != TP_OK) {
        free(sizes);
        return st;
    }
    if (!has_dtype || dtype == TP_DTYPE_UNDEFINED) dtype = TP_DTYPE_FLOAT32;

    int32_t has_dev = 0;
    TP_Device dev = {TP_DEVICE_PRIVATEUSE1, g_current_device};
    st = tp_stable_stack_get_opt_device(stack, dev_idx, &has_dev, &dev);
    if (st != TP_OK) {
        free(sizes);
        return st;
    }
    int64_t idx = (has_dev && dev.index >= 0) ? dev.index : g_current_device;
    TP_Device placed = {TP_DEVICE_PRIVATEUSE1, idx};

    int32_t has_pin = 0, pin = 0;
    st = tp_stable_stack_get_opt_bool(stack, pin_idx, &has_pin, &pin);
    if (st != TP_OK) {
        free(sizes);
        return st;
    }
    if (has_pin && pin) {
        free(sizes);
        tp_stable_set_error(TP_ERR_RUNTIME, "stablec tensors cannot be pinned");
        return TP_ERR_RUNTIME;
    }

    TP_Tensor out = NULL;
    st = tp_stable_tensor_empty(sizes, ndim, dtype, placed, &out);
    free(sizes);
    if (st != TP_OK) return st;

    st = tp_stable_stack_clear(stack);
    if (st == TP_OK) st = tp_stable_stack_push_tensor(stack, out);
    tp_stable_tensor_destroy(out);
    return st;
}

static TP_Status stablec_empty_kernel(
    void* user_data, const char* op_name, TP_DispatchKey key, TP_BoxedStack stack) {
    (void)user_data;
    (void)op_name;
    (void)key;
    /* empty(size, dtype, device, pin_memory) */
    return create_empty_tensor(stack, 0, 1, 2, 3);
}

static TP_Status stablec_empty_memory_format_kernel(
    void* user_data, const char* op_name, TP_DispatchKey key, TP_BoxedStack stack) {
    (void)user_data;
    (void)op_name;
    (void)key;
    /* empty.memory_format(size, dtype, layout, device, pin_memory, memory_format) */
    return create_empty_tensor(stack, 0, 1, 3, 4);
}

static TP_Status stablec_copy_kernel(
    void* user_data, const char* op_name, TP_DispatchKey key, TP_BoxedStack stack) {
    (void)user_data;
    (void)op_name;
    (void)key;
    TP_Tensor self = NULL, src = NULL;
    TP_Status st;
    if ((st = tp_stable_stack_get_tensor(stack, 0, &self)) != TP_OK) return st;
    if ((st = tp_stable_stack_get_tensor(stack, 1, &src)) != TP_OK) {
        tp_stable_tensor_destroy(self);
        return st;
    }

    int64_t numel = 0;
    tp_stable_tensor_numel(self, &numel);
    if (numel == 0) {
        tp_stable_tensor_destroy(self);
        tp_stable_tensor_destroy(src);
        return tp_stable_stack_return_input(stack, 0);
    }

    TP_Device self_dev, src_dev;
    tp_stable_tensor_device(self, &self_dev);
    tp_stable_tensor_device(src, &src_dev);

    TP_Tensor dst_host = NULL;
    TP_Tensor src_host = NULL;
    int dst_aliased = (self_dev.type == TP_DEVICE_PRIVATEUSE1);
    int src_aliased = (src_dev.type == TP_DEVICE_PRIVATEUSE1);

    st = dst_aliased ? make_host_alias(self, &dst_host) : tp_stable_tensor_retain(self, &dst_host);
    if (st == TP_OK) {
        st = src_aliased ? make_host_alias(src, &src_host) : tp_stable_tensor_retain(src, &src_host);
    }

    if (st == TP_OK) {
        TP_BoxedStack sub = NULL;
        st = tp_stable_stack_create(&sub);
        if (st == TP_OK) {
            st = tp_stable_stack_push_tensor_mut(sub, dst_host);
            if (st == TP_OK) st = tp_stable_stack_push_tensor(sub, src_host);
            if (st == TP_OK) st = tp_stable_stack_push_bool(sub, 0);
            if (st == TP_OK) {
                st = tp_stable_call_boxed(
                    g_cpu_copy_op, TP_DISPATCH_CPU, sub, TP_CALL_EXCLUDE_AUTOGRAD);
            }
            tp_stable_stack_destroy(sub);
        }
    }

    tp_stable_tensor_destroy(dst_host);
    tp_stable_tensor_destroy(src_host);
    tp_stable_tensor_destroy(self);
    tp_stable_tensor_destroy(src);
    if (st != TP_OK) return st;
    return tp_stable_stack_return_input(stack, 0);
}

static TP_Status stablec_item_kernel(
    void* user_data, const char* op_name, TP_DispatchKey key, TP_BoxedStack stack) {
    (void)user_data;
    (void)op_name;
    (void)key;
    TP_Tensor self = NULL, host = NULL;
    TP_Status st;
    if ((st = tp_stable_stack_get_tensor(stack, 0, &self)) != TP_OK) return st;
    st = make_host_alias(self, &host);
    tp_stable_tensor_destroy(self);
    if (st != TP_OK) return st;

    TP_Scalar val;
    st = tp_stable_tensor_item(host, &val);
    tp_stable_tensor_destroy(host);
    if (st != TP_OK) return st;

    st = tp_stable_stack_clear(stack);
    if (st == TP_OK) st = tp_stable_stack_push_scalar(stack, val);
    return st;
}

/* Native contiguous float32 add.Tensor kernel (runs directly on device memory,
 * without touching host fallback). */
static TP_Status stablec_add_tensor_kernel(
    void* user_data, const char* op_name, TP_DispatchKey key, TP_BoxedStack stack) {
    (void)user_data;
    (void)op_name;
    (void)key;
    TP_Tensor a = NULL, b = NULL;
    TP_Scalar alpha;
    TP_Status st;

    if ((st = tp_stable_stack_get_tensor(stack, 0, &a)) != TP_OK) return st;
    if ((st = tp_stable_stack_get_tensor(stack, 1, &b)) != TP_OK) {
        tp_stable_tensor_destroy(a);
        return st;
    }
    if ((st = tp_stable_stack_get_scalar(stack, 2, &alpha)) != TP_OK) {
        tp_stable_tensor_destroy(a);
        tp_stable_tensor_destroy(b);
        return st;
    }

    TP_DType dt_a = TP_DTYPE_UNDEFINED, dt_b = TP_DTYPE_UNDEFINED;
    int32_t ca = 0, cb = 0;
    int64_t na = 0, nb = 0;
    TP_Device dev_a;
    tp_stable_tensor_dtype(a, &dt_a);
    tp_stable_tensor_dtype(b, &dt_b);
    tp_stable_tensor_is_contiguous(a, &ca);
    tp_stable_tensor_is_contiguous(b, &cb);
    tp_stable_tensor_numel(a, &na);
    tp_stable_tensor_numel(b, &nb);
    tp_stable_tensor_device(a, &dev_a);

    size_t ndim_a = 0, ndim_b = 0;
    tp_stable_tensor_sizes(a, NULL, 0, &ndim_a);
    tp_stable_tensor_sizes(b, NULL, 0, &ndim_b);
    int64_t* sa = ndim_a > 0 ? (int64_t*)malloc(ndim_a * sizeof(int64_t)) : NULL;
    int64_t* sb = ndim_b > 0 ? (int64_t*)malloc(ndim_b * sizeof(int64_t)) : NULL;
    if (ndim_a > 0) tp_stable_tensor_sizes(a, sa, ndim_a, &ndim_a);
    if (ndim_b > 0) tp_stable_tensor_sizes(b, sb, ndim_b, &ndim_b);

    int same_shape = (ndim_a == ndim_b);
    for (size_t i = 0; same_shape && i < ndim_a; ++i) {
        if (sa[i] != sb[i]) same_shape = 0;
    }

    if (dt_a == TP_DTYPE_FLOAT32 && dt_b == TP_DTYPE_FLOAT32 && ca && cb && same_shape && na == nb) {
        double alpha_f = 1.0;
        if (alpha.tag == TP_SCALAR_FLOAT64) alpha_f = alpha.value.f;
        else if (alpha.tag == TP_SCALAR_INT64) alpha_f = (double)alpha.value.i;
        else if (alpha.tag == TP_SCALAR_BOOL) alpha_f = alpha.value.i ? 1.0 : 0.0;

        TP_Tensor out = NULL;
        st = tp_stable_tensor_empty(sa, ndim_a, TP_DTYPE_FLOAT32, dev_a, &out);
        if (st == TP_OK) {
            void* pa = NULL;
            void* pb = NULL;
            void* po = NULL;
            tp_stable_tensor_data_ptr(a, &pa);
            tp_stable_tensor_data_ptr(b, &pb);
            tp_stable_tensor_data_ptr(out, &po);
            const float* fa = (const float*)pa;
            const float* fb = (const float*)pb;
            float* fo = (float*)po;
            float af = (float)alpha_f;
            for (int64_t i = 0; i < na; ++i) {
                fo[i] = fa[i] + af * fb[i];
            }
            ++g_native_add_calls;
            st = tp_stable_stack_clear(stack);
            if (st == TP_OK) st = tp_stable_stack_push_tensor(stack, out);
            tp_stable_tensor_destroy(out);
        }
    } else {
        /* Fall back to host CPU add.Tensor via host aliases for non-contiguous/mixed shapes. */
        TP_Tensor ha = NULL, hb = NULL;
        st = make_host_alias(a, &ha);
        if (st == TP_OK) st = make_host_alias(b, &hb);
        if (st == TP_OK) {
            TP_OpHandle add_op = NULL;
            TP_BoxedStack sub = NULL;
            if ((st = tp_stable_find_op("add.Tensor", &add_op)) == TP_OK &&
                (st = tp_stable_stack_create(&sub)) == TP_OK) {
                tp_stable_stack_push_tensor(sub, ha);
                tp_stable_stack_push_tensor(sub, hb);
                tp_stable_stack_push_scalar(sub, alpha);
                st = tp_stable_call_boxed(add_op, TP_DISPATCH_CPU, sub, TP_CALL_EXCLUDE_AUTOGRAD);
                if (st == TP_OK) {
                    TP_Tensor h_out = NULL;
                    st = tp_stable_stack_get_tensor(sub, 0, &h_out);
                    if (st == TP_OK) {
                        size_t ondim = 0;
                        TP_DType odt = TP_DTYPE_FLOAT32;
                        tp_stable_tensor_sizes(h_out, NULL, 0, &ondim);
                        tp_stable_tensor_dtype(h_out, &odt);
                        int64_t* osz = ondim > 0 ? (int64_t*)malloc(ondim * sizeof(int64_t)) : NULL;
                        if (ondim > 0) tp_stable_tensor_sizes(h_out, osz, ondim, &ondim);
                        TP_Tensor d_out = NULL;
                        st = tp_stable_tensor_empty(osz, ondim, odt, dev_a, &d_out);
                        free(osz);
                        if (st == TP_OK) {
                            TP_Tensor d_alias = NULL;
                            st = make_host_alias(d_out, &d_alias);
                            if (st == TP_OK) {
                                TP_BoxedStack cstack = NULL;
                                if ((st = tp_stable_stack_create(&cstack)) == TP_OK) {
                                    tp_stable_stack_push_tensor_mut(cstack, d_alias);
                                    tp_stable_stack_push_tensor(cstack, h_out);
                                    tp_stable_stack_push_bool(cstack, 0);
                                    st = tp_stable_call_boxed(
                                        g_cpu_copy_op, TP_DISPATCH_CPU, cstack, TP_CALL_EXCLUDE_AUTOGRAD);
                                    tp_stable_stack_destroy(cstack);
                                }
                                tp_stable_tensor_destroy(d_alias);
                            }
                            if (st == TP_OK) {
                                st = tp_stable_stack_clear(stack);
                                if (st == TP_OK) st = tp_stable_stack_push_tensor(stack, d_out);
                            }
                            tp_stable_tensor_destroy(d_out);
                        }
                        tp_stable_tensor_destroy(h_out);
                    }
                }
                tp_stable_stack_destroy(sub);
            }
        }
        tp_stable_tensor_destroy(ha);
        tp_stable_tensor_destroy(hb);
    }

    free(sa);
    free(sb);
    tp_stable_tensor_destroy(a);
    tp_stable_tensor_destroy(b);
    return st;
}

/* Queryable from ctypes in Python to verify our native C11 kernel ran. */
TP_STABLE_API int64_t stablec_native_add_calls(void) {
    return g_native_add_calls;
}

__attribute__((constructor))
static void stablec_init(void) {
    TP_AllocatorVTable alloc = {0};
    alloc.struct_size = sizeof(alloc);
    alloc.allocate = stablec_allocate;
    if (tp_stable_set_allocator(TP_DEVICE_PRIVATEUSE1, &alloc, 0) != TP_OK) abort();

    TP_DeviceHooksVTable hooks = {0};
    hooks.struct_size = sizeof(hooks);
    hooks.is_available = stablec_is_available;
    hooks.device_count = stablec_device_count;
    hooks.current_device = stablec_current_device;
    hooks.set_device = stablec_set_device;
    hooks.copy_bytes = stablec_copy_bytes;
    hooks.memory_info = stablec_memory_info;
    if (tp_stable_register_privateuse1_hooks(&hooks) != TP_OK) abort();

    TP_DeviceTimerVTable timer = {0};
    timer.struct_size = sizeof(timer);
    timer.current_device = stablec_timer_current_device;
    timer.record = stablec_timer_record;
    timer.elapsed_ms = stablec_timer_elapsed_ms;
    timer.release = stablec_timer_release;
    if (tp_stable_register_privateuse1_timer_hooks(&timer) != TP_OK) abort();

    if (tp_stable_find_op("copy_", &g_cpu_copy_op) != TP_OK) abort();
    if (tp_stable_register_boxed_kernel("empty", TP_DISPATCH_PRIVATEUSE1, stablec_empty_kernel, NULL) != TP_OK) abort();
    if (tp_stable_register_boxed_kernel("empty.memory_format", TP_DISPATCH_PRIVATEUSE1, stablec_empty_memory_format_kernel, NULL) != TP_OK) abort();
    if (tp_stable_register_boxed_kernel("copy_", TP_DISPATCH_PRIVATEUSE1, stablec_copy_kernel, NULL) != TP_OK) abort();
    if (tp_stable_register_boxed_kernel("item", TP_DISPATCH_PRIVATEUSE1, stablec_item_kernel, NULL) != TP_OK) abort();
    if (tp_stable_register_boxed_kernel("add.Tensor", TP_DISPATCH_PRIVATEUSE1, stablec_add_tensor_kernel, NULL) != TP_OK) abort();

    int32_t fallback_count = 0;
    if (tp_stable_register_host_fallbacks(TP_DISPATCH_PRIVATEUSE1, &fallback_count) != TP_OK) abort();
}
