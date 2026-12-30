#ifndef TENSORPLAY_PLAY_C_API_H
#define TENSORPLAY_PLAY_C_API_H

/*
 * TensorPlay .play Zero-Python Native Runtime C ABI (v1.1)
 *
 * Self-contained C11 interface for loading and executing .play universal
 * executable model binaries directly from C, C++, Rust, Go, or embedded
 * inference servers without a Python interpreter or archive decompressor.
 *
 * Contract:
 *   - Page-aligned binary container (TPPLAY\x00\x01), zero-pickle manifest.
 *   - CPU weights are served via direct zero-copy OS mmap into the .play file.
 *   - CUDA targets automatically load embedded Triton .cubin binaries and
 *     stage weights onto the target device.
 *   - All functions return TP_PlayStatus and never throw across the C boundary.
 */

#include <stddef.h>
#include <stdint.h>

#define TP_PLAY_ABI_VERSION_MAJOR 1u
#define TP_PLAY_ABI_VERSION_MINOR 2u

#if defined(TP_STATIC_BUILD)
    #define TP_PLAY_API
#elif defined(_WIN32)
    #if defined(p10_EXPORTS) || defined(P10_EXPORTS) || defined(TENSORPLAY_EXPORTS)
        #define TP_PLAY_API __declspec(dllexport)
    #else
        #define TP_PLAY_API __declspec(dllimport)
    #endif
#elif defined(__GNUC__) || defined(__clang__)
    #define TP_PLAY_API __attribute__((visibility("default")))
#else
    #define TP_PLAY_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t TP_PlayStatus;

enum {
    TP_PLAY_OK = 0,
    TP_PLAY_ERR_INVALID_ARG = 1,
    TP_PLAY_ERR_IO = 2,
    TP_PLAY_ERR_FORMAT = 3,
    TP_PLAY_ERR_NO_TARGET = 4,
    TP_PLAY_ERR_RUNTIME = 5,
    TP_PLAY_ERR_OOM = 6,
    TP_PLAY_ERR_INDEX = 7
};

typedef enum TP_PlayDevicePreference {
    TP_PLAY_DEVICE_AUTO = 0,
    TP_PLAY_DEVICE_CPU = 1,
    TP_PLAY_DEVICE_CUDA = 2
} TP_PlayDevicePreference;

typedef enum TP_PlaySlotRole {
    TP_PLAY_ROLE_INPUT = 0,
    TP_PLAY_ROLE_OUTPUT = 1,
    TP_PLAY_ROLE_CONSTANT = 2,
    TP_PLAY_ROLE_INTERMEDIATE = 3
} TP_PlaySlotRole;

typedef struct TP_PlayHandle_* TP_PlayHandle;

typedef struct TP_PlayOpenOptions {
    uint32_t struct_size;       /* Must be sizeof(TP_PlayOpenOptions) */
    const char* model_name;     /* NULL -> "model" (or sole model in image) */
    int32_t device_preference;  /* TP_PlayDevicePreference */
    int32_t device_index;       /* < 0 -> default device (0) */
    int32_t verify_crc32;       /* 0 to skip manifest CRC32 check, non-zero to verify */
} TP_PlayOpenOptions;

#define TP_PLAY_MAX_RANK 16

typedef struct TP_PlaySlotInfo {
    char name[64];
    int32_t role;
    int32_t dtype;
    int32_t device;             /* 0=cpu, 1=cuda */
    int32_t dim;
    int32_t itemsize;
    int64_t sizes[TP_PLAY_MAX_RANK];
    int64_t strides[TP_PLAY_MAX_RANK];
    int64_t nbytes;
} TP_PlaySlotInfo;

typedef struct TP_PlayInfo {
    uint32_t format_version;
    uint32_t flags;
    uint32_t page_alignment;
    uint64_t total_file_size;
    int32_t device_type;        /* 0=cpu, 1=cuda */
    int32_t device_index;
    int32_t zero_copy_mmap;     /* 1 when CPU weights point directly into .play mmap */
    int32_t num_inputs;
    int32_t num_outputs;
    int32_t num_constants;
    int32_t num_triton_kernels;
    char target_id[64];         /* e.g. "cuda:sm86", "cpu:x86_64" */
    char model_name[64];
} TP_PlayInfo;

/* Query ABI version. */
TP_PLAY_API TP_PlayStatus tp_play_abi_version(uint32_t* out_major, uint32_t* out_minor);

/* Thread-local diagnostic string from the last failing call, or "". */
TP_PLAY_API const char* tp_play_last_error(void);

/* Open a .play file, select optimal target from fat-binary, and ready native runner. */
TP_PLAY_API TP_PlayStatus tp_play_open(const char* path,
                                       const TP_PlayOpenOptions* opts,
                                       TP_PlayHandle* out_handle);

/* Open a .play image directly from an in-memory buffer. The runtime owns a
 * private copy of the bytes, so the caller may free `data` after return. */
TP_PLAY_API TP_PlayStatus tp_play_open_from_memory(const void* data,
                                                   size_t size,
                                                   const TP_PlayOpenOptions* opts,
                                                   TP_PlayHandle* out_handle);

/* Query loaded model and target metadata. */
TP_PLAY_API TP_PlayStatus tp_play_get_info(TP_PlayHandle handle,
                                           TP_PlayInfo* out_info);

/* Query input/output slot descriptors (0 <= index < num_inputs / num_outputs).
 * Dynamic dimensions are reported as -1 in `sizes`/`strides` and `nbytes`. */
TP_PLAY_API TP_PlayStatus tp_play_get_input_slot(TP_PlayHandle handle,
                                                 int32_t index,
                                                 TP_PlaySlotInfo* out_slot);
TP_PLAY_API TP_PlayStatus tp_play_get_output_slot(TP_PlayHandle handle,
                                                  int32_t index,
                                                  TP_PlaySlotInfo* out_slot);

/* Query symbolic size variable metadata (0 for static-shape models). */
TP_PLAY_API TP_PlayStatus tp_play_get_num_sizevars(TP_PlayHandle handle,
                                                   int32_t* out_num_sizevars);
TP_PLAY_API TP_PlayStatus tp_play_get_sizevar_name(TP_PlayHandle handle,
                                                   int32_t index,
                                                   const char** out_name);

/* Evaluate concrete output slot dimensions, strides, and byte size for a
 * given `sizevars` assignment (length = num_sizevars; may be NULL for static
 * models). */
TP_PLAY_API TP_PlayStatus tp_play_query_output_slot(TP_PlayHandle handle,
                                                    int32_t index,
                                                    const int64_t* sizevars,
                                                    TP_PlaySlotInfo* out_slot);

/* Hot-swap live constant buffer pointers (device pointers for CUDA, host for CPU). */
TP_PLAY_API TP_PlayStatus tp_play_set_constants(TP_PlayHandle handle,
                                                const void* const* constants,
                                                int32_t num_constants);

/* Execute the loaded native model on caller-supplied input/output buffers.
 * `sizevars` may be NULL when the model has no symbolic size variables.
 * `stream` is a CUstream/cudaStream_t pointer for CUDA targets (NULL -> default stream). */
TP_PLAY_API TP_PlayStatus tp_play_run(TP_PlayHandle handle,
                                      const void* const* inputs,
                                      void* const* outputs,
                                      const int64_t* sizevars,
                                      void* stream);

/* Register a pre-linked native kernel entry for W^X-restricted platforms
 * (such as Android API 29+ where dlopen from writable app cache is denied). */
typedef int (*TP_PlayBuiltinSetConstantsFn)(const void* const* constants);
typedef int (*TP_PlayBuiltinEntryFn)(const void* const* inputs,
                                     void* const* outputs,
                                     const long* sizevars);
TP_PLAY_API TP_PlayStatus tp_play_register_builtin_kernel(
    const char* name,
    TP_PlayBuiltinSetConstantsFn set_constants,
    TP_PlayBuiltinEntryFn entry);

/* Release all resources, unload native shared object, unmap .play, and clean temp dir. */
TP_PLAY_API void tp_play_close(TP_PlayHandle handle);

#ifdef __cplusplus
}
#endif

#endif /* TENSORPLAY_PLAY_C_API_H */
