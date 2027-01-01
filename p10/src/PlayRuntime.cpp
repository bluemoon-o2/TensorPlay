#include "tensorplay/play/c_api.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <random>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

struct BuiltinKernelEntry {
    TP_PlayBuiltinSetConstantsFn set_constants = nullptr;
    TP_PlayBuiltinEntryFn entry = nullptr;
};

std::mutex& builtin_kernel_mutex() {
    static std::mutex m;
    return m;
}

std::map<std::string, BuiltinKernelEntry>& builtin_kernel_map() {
    static std::map<std::string, BuiltinKernelEntry> registry;
    return registry;
}

bool lookup_builtin_kernel(const std::string& name, BuiltinKernelEntry& out) {
    if (name.empty()) return false;
    std::lock_guard<std::mutex> lock(builtin_kernel_mutex());
    auto it = builtin_kernel_map().find(name);
    if (it == builtin_kernel_map().end() || !it->second.entry) return false;
    out = it->second;
    return true;
}

// ---------------------------------------------------------------------------
// Thread-local error diagnostics
// ---------------------------------------------------------------------------

thread_local std::string g_last_error;

TP_PlayStatus set_error(TP_PlayStatus status, const std::string& msg) {
    g_last_error = msg;
    return status;
}

void clear_error() {
    g_last_error.clear();
}

// ---------------------------------------------------------------------------
// IEEE CRC32 (polynomial 0xEDB88320, identical to zlib.crc32)
// ---------------------------------------------------------------------------

uint32_t ieee_crc32(const uint8_t* data, size_t len) {
    struct CrcTable {
        uint32_t entries[256];
        CrcTable() {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t c = i;
                for (int k = 0; k < 8; ++k) {
                    c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
                }
                entries[i] = c;
            }
        }
    };
    static const CrcTable table;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = table.entries[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

// ---------------------------------------------------------------------------
// Minimal strict RFC-8259 JSON parser (zero third-party dependencies)
// ---------------------------------------------------------------------------

struct JsonValue {
    using Object = std::map<std::string, JsonValue>;
    using Array = std::vector<JsonValue>;
    using Storage = std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object>;

    Storage data = nullptr;

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }
    bool is_int() const { return std::holds_alternative<int64_t>(data); }
    bool is_double() const { return std::holds_alternative<double>(data); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_array() const { return std::holds_alternative<Array>(data); }
    bool is_object() const { return std::holds_alternative<Object>(data); }

    const std::string& as_string(const std::string& fallback = "") const {
        if (auto* p = std::get_if<std::string>(&data)) return *p;
        return fallback;
    }
    int64_t as_int(int64_t fallback = 0) const {
        if (auto* p = std::get_if<int64_t>(&data)) return *p;
        if (auto* p = std::get_if<double>(&data)) return static_cast<int64_t>(*p);
        return fallback;
    }
    bool as_bool(bool fallback = false) const {
        if (auto* p = std::get_if<bool>(&data)) return *p;
        return fallback;
    }
    const Array* as_array() const { return std::get_if<Array>(&data); }
    const Object* as_object() const { return std::get_if<Object>(&data); }

    const JsonValue* get(const std::string& key) const {
        auto* obj = as_object();
        if (!obj) return nullptr;
        auto it = obj->find(key);
        return it == obj->end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    JsonParser(const char* ptr, size_t len) : cur_(ptr), end_(ptr + len) {}

    bool parse(JsonValue& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, err)) return false;
        skip_ws();
        if (cur_ != end_) {
            err = "trailing characters after JSON document";
            return false;
        }
        return true;
    }

private:
    const char* cur_;
    const char* end_;

    void skip_ws() {
        while (cur_ < end_ && (*cur_ == ' ' || *cur_ == '\t' || *cur_ == '\n' || *cur_ == '\r')) {
            ++cur_;
        }
    }

    bool parse_value(JsonValue& out, std::string& err) {
        skip_ws();
        if (cur_ >= end_) {
            err = "unexpected end of JSON";
            return false;
        }
        char c = *cur_;
        if (c == '{') return parse_object(out, err);
        if (c == '[') return parse_array(out, err);
        if (c == '"') {
            std::string s;
            if (!parse_string(s, err)) return false;
            out.data = std::move(s);
            return true;
        }
        if (c == 't') {
            if (end_ - cur_ >= 4 && std::memcmp(cur_, "true", 4) == 0) {
                cur_ += 4;
                out.data = true;
                return true;
            }
            err = "invalid token";
            return false;
        }
        if (c == 'f') {
            if (end_ - cur_ >= 5 && std::memcmp(cur_, "false", 5) == 0) {
                cur_ += 5;
                out.data = false;
                return true;
            }
            err = "invalid token";
            return false;
        }
        if (c == 'n') {
            if (end_ - cur_ >= 4 && std::memcmp(cur_, "null", 4) == 0) {
                cur_ += 4;
                out.data = nullptr;
                return true;
            }
            err = "invalid token";
            return false;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number(out, err);
        }
        err = std::string("unexpected character in JSON: ") + c;
        return false;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (cur_ >= end_ || *cur_ != '"') {
            err = "expected '\"'";
            return false;
        }
        ++cur_;
        out.clear();
        while (cur_ < end_) {
            char c = *cur_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (cur_ >= end_) {
                    err = "unterminated escape in JSON string";
                    return false;
                }
                char e = *cur_++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (end_ - cur_ < 4) {
                            err = "incomplete \\u escape";
                            return false;
                        }
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = *cur_++;
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(10 + h - 'A');
                            else {
                                err = "invalid hex digit in \\u escape";
                                return false;
                            }
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default:
                        err = "invalid JSON escape";
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    bool parse_number(JsonValue& out, std::string& err) {
        const char* start = cur_;
        if (*cur_ == '-') ++cur_;
        while (cur_ < end_ && std::isdigit(static_cast<unsigned char>(*cur_))) ++cur_;
        bool is_float = false;
        if (cur_ < end_ && *cur_ == '.') {
            is_float = true;
            ++cur_;
            while (cur_ < end_ && std::isdigit(static_cast<unsigned char>(*cur_))) ++cur_;
        }
        if (cur_ < end_ && (*cur_ == 'e' || *cur_ == 'E')) {
            is_float = true;
            ++cur_;
            if (cur_ < end_ && (*cur_ == '+' || *cur_ == '-')) ++cur_;
            while (cur_ < end_ && std::isdigit(static_cast<unsigned char>(*cur_))) ++cur_;
        }
        std::string token(start, static_cast<size_t>(cur_ - start));
        char* endptr = nullptr;
        if (is_float) {
            double val = std::strtod(token.c_str(), &endptr);
            if (endptr != token.c_str() + token.size()) {
                err = "invalid floating-point number in JSON";
                return false;
            }
            out.data = val;
        } else {
            errno = 0;
            long long val = std::strtoll(token.c_str(), &endptr, 10);
            if (errno != 0 || endptr != token.c_str() + token.size()) {
                double dval = std::strtod(token.c_str(), &endptr);
                if (endptr != token.c_str() + token.size()) {
                    err = "invalid integer in JSON";
                    return false;
                }
                out.data = dval;
            } else {
                out.data = static_cast<int64_t>(val);
            }
        }
        return true;
    }

    bool parse_array(JsonValue& out, std::string& err) {
        ++cur_; // '['
        JsonValue::Array arr;
        skip_ws();
        if (cur_ < end_ && *cur_ == ']') {
            ++cur_;
            out.data = std::move(arr);
            return true;
        }
        while (cur_ < end_) {
            JsonValue elem;
            if (!parse_value(elem, err)) return false;
            arr.push_back(std::move(elem));
            skip_ws();
            if (cur_ >= end_) {
                err = "unterminated JSON array";
                return false;
            }
            if (*cur_ == ']') {
                ++cur_;
                out.data = std::move(arr);
                return true;
            }
            if (*cur_ != ',') {
                err = "expected ',' or ']' in JSON array";
                return false;
            }
            ++cur_;
        }
        err = "unterminated JSON array";
        return false;
    }

    bool parse_object(JsonValue& out, std::string& err) {
        ++cur_; // '{'
        JsonValue::Object obj;
        skip_ws();
        if (cur_ < end_ && *cur_ == '}') {
            ++cur_;
            out.data = std::move(obj);
            return true;
        }
        while (cur_ < end_) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (cur_ >= end_ || *cur_ != ':') {
                err = "expected ':' after JSON object key";
                return false;
            }
            ++cur_;
            JsonValue val;
            if (!parse_value(val, err)) return false;
            obj.emplace(std::move(key), std::move(val));
            skip_ws();
            if (cur_ >= end_) {
                err = "unterminated JSON object";
                return false;
            }
            if (*cur_ == '}') {
                ++cur_;
                out.data = std::move(obj);
                return true;
            }
            if (*cur_ != ',') {
                err = "expected ',' or '}' in JSON object";
                return false;
            }
            ++cur_;
        }
        err = "unterminated JSON object";
        return false;
    }
};

// ---------------------------------------------------------------------------
// .play 64-byte binary header layout
// ---------------------------------------------------------------------------

#pragma pack(push, 1)
struct PlayDiskHeader {
    char magic[8];
    uint32_t header_size;
    uint32_t flags;
    uint64_t manifest_offset;
    uint64_t manifest_size;
    uint32_t manifest_crc32;
    uint32_t page_alignment;
    uint64_t total_file_size;
    uint8_t reserved[16];
};
#pragma pack(pop)

static_assert(sizeof(PlayDiskHeader) == 64, "PlayDiskHeader must be exactly 64 bytes");

// ---------------------------------------------------------------------------
// Dynamic CUDA helpers (optional — zero hard link dependency on libcuda/cudart)
// ---------------------------------------------------------------------------

struct CudaDynApi {
    using CuInitFn = int (*)(unsigned);
    using CuDeviceGetCountFn = int (*)(int*);
    using CuDeviceGetFn = int (*)(int*, int);
    using CuDeviceGetAttributeFn = int (*)(int*, int, int);
    using CudaSetDeviceFn = int (*)(int);
    using CudaMallocFn = int (*)(void**, size_t);
    using CudaFreeFn = int (*)(void*);
    using CudaMemcpyFn = int (*)(void*, const void*, size_t, int);

    CuInitFn cuInit = nullptr;
    CuDeviceGetCountFn cuDeviceGetCount = nullptr;
    CuDeviceGetFn cuDeviceGet = nullptr;
    CuDeviceGetAttributeFn cuDeviceGetAttribute = nullptr;
    CudaSetDeviceFn cudaSetDevice = nullptr;
    CudaMallocFn cudaMalloc = nullptr;
    CudaFreeFn cudaFree = nullptr;
    CudaMemcpyFn cudaMemcpy = nullptr;
    std::once_flag init_flag;

    static void* resolve_sym(void* handle, const char* name) {
#ifdef _WIN32
        if (!handle) return nullptr;
        return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name));
#else
        void* sym = dlsym(RTLD_DEFAULT, name);
        if (!sym && handle) sym = dlsym(handle, name);
        return sym;
#endif
    }

    void init() {
        std::call_once(init_flag, [this]() {
#ifdef _WIN32
            void* h_drv = static_cast<void*>(LoadLibraryA("nvcuda.dll"));
            void* h_rt = static_cast<void*>(LoadLibraryA("cudart64_13.dll"));
            if (!h_rt) h_rt = static_cast<void*>(LoadLibraryA("cudart64_12.dll"));
#else
            void* h_drv = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
            void* h_rt = dlopen("libcudart.so", RTLD_LAZY | RTLD_LOCAL);
            if (!h_rt) h_rt = dlopen("libcudart.so.13", RTLD_LAZY | RTLD_LOCAL);
            if (!h_rt) h_rt = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_LOCAL);
#endif
            cuInit = reinterpret_cast<CuInitFn>(resolve_sym(h_drv, "cuInit"));
            cuDeviceGetCount = reinterpret_cast<CuDeviceGetCountFn>(resolve_sym(h_drv, "cuDeviceGetCount"));
            cuDeviceGet = reinterpret_cast<CuDeviceGetFn>(resolve_sym(h_drv, "cuDeviceGet"));
            cuDeviceGetAttribute = reinterpret_cast<CuDeviceGetAttributeFn>(
                resolve_sym(h_drv, "cuDeviceGetAttribute"));
            cudaSetDevice = reinterpret_cast<CudaSetDeviceFn>(resolve_sym(h_rt, "cudaSetDevice"));
            cudaMalloc = reinterpret_cast<CudaMallocFn>(resolve_sym(h_rt, "cudaMalloc"));
            cudaFree = reinterpret_cast<CudaFreeFn>(resolve_sym(h_rt, "cudaFree"));
            cudaMemcpy = reinterpret_cast<CudaMemcpyFn>(resolve_sym(h_rt, "cudaMemcpy"));
        });
    }

    bool query_cuda_arch(int device_index, std::string& out_arch) {
        init();
        if (!cuInit || !cuDeviceGetCount || !cuDeviceGet || !cuDeviceGetAttribute) {
            return false;
        }
        if (cuInit(0) != 0) return false;
        int count = 0;
        if (cuDeviceGetCount(&count) != 0 || count <= 0) return false;
        if (device_index < 0 || device_index >= count) return false;
        int dev = 0;
        if (cuDeviceGet(&dev, device_index) != 0) return false;
        int major = 0;
        int minor = 0;
        constexpr int kAttrMajor = 75;
        constexpr int kAttrMinor = 76;
        if (cuDeviceGetAttribute(&major, kAttrMajor, dev) != 0) return false;
        if (cuDeviceGetAttribute(&minor, kAttrMinor, dev) != 0) return false;
        out_arch = "sm" + std::to_string(major) + std::to_string(minor);
        return true;
    }
};

CudaDynApi& cuda_dyn() {
    static CudaDynApi api;
    return api;
}

// ---------------------------------------------------------------------------
// Dynamic Level Zero + ZE_extension_graph loader for Intel NPU delegate
// (zero compile-time header dependency and zero link-time dependency)
// ---------------------------------------------------------------------------

namespace intel_npu_ze {

using ze_result_t = uint32_t;
using ze_driver_handle_t = void*;
using ze_device_handle_t = void*;
using ze_context_handle_t = void*;
using ze_command_queue_handle_t = void*;
using ze_command_list_handle_t = void*;
using ze_event_handle_t = void*;
using ze_fence_handle_t = void*;
using ze_graph_handle_t = void*;

constexpr ze_result_t kZeSuccess = 0u;
constexpr uint32_t kZeInitFlagVpuOnly = 0x2u;
constexpr uint32_t kZeDeviceTypeVpu = 5u;
constexpr uint32_t kZeStypeDeviceProperties = 0x3u;
constexpr uint32_t kZeStypeContextDesc = 0xDu;
constexpr uint32_t kZeStypeCommandQueueDesc = 0xEu;
constexpr uint32_t kZeStypeCommandListDesc = 0xFu;
constexpr uint32_t kZeStypeHostMemAllocDesc = 0x16u;

constexpr uint32_t kZeGraphFormatNative = 0x1u;
constexpr uint32_t kZeStypeGraphDesc = 0x2u;
constexpr uint32_t kZeStypeGraphProperties = 0x3u;
constexpr uint32_t kZeStypeGraphArgProperties = 0x4u;
constexpr uint32_t kZeGraphArgInput = 0u;
constexpr uint32_t kZeGraphArgOutput = 1u;

struct ZeDeviceProperties {
    uint32_t stype;
    uint32_t pad0;
    void* pNext;
    uint32_t type;
    uint32_t vendorId;
    uint32_t deviceId;
    uint8_t mid[84];
    char name[256];
};
static_assert(sizeof(ZeDeviceProperties) == 368, "ZeDeviceProperties ABI size mismatch");
static_assert(offsetof(ZeDeviceProperties, type) == 16, "ZeDeviceProperties.type offset");
static_assert(offsetof(ZeDeviceProperties, vendorId) == 20, "ZeDeviceProperties.vendorId offset");
static_assert(offsetof(ZeDeviceProperties, deviceId) == 24, "ZeDeviceProperties.deviceId offset");
static_assert(offsetof(ZeDeviceProperties, name) == 112, "ZeDeviceProperties.name offset");

struct ZeContextDesc {
    uint32_t stype;
    const void* pNext;
    uint32_t flags;
};
static_assert(sizeof(ZeContextDesc) == 24, "ZeContextDesc ABI size mismatch");

struct ZeHostMemAllocDesc {
    uint32_t stype;
    const void* pNext;
    uint32_t flags;
};
static_assert(sizeof(ZeHostMemAllocDesc) == 24, "ZeHostMemAllocDesc ABI size mismatch");

struct ZeCommandQueueDesc {
    uint32_t stype;
    const void* pNext;
    uint32_t ordinal;
    uint32_t index;
    uint32_t flags;
    uint32_t mode;
    uint32_t priority;
};
static_assert(sizeof(ZeCommandQueueDesc) == 40, "ZeCommandQueueDesc ABI size mismatch");

struct ZeCommandListDesc {
    uint32_t stype;
    const void* pNext;
    uint32_t commandQueueGroupOrdinal;
    uint32_t flags;
};
static_assert(sizeof(ZeCommandListDesc) == 24, "ZeCommandListDesc ABI size mismatch");

struct ZeGraphDesc {
    uint32_t stype;
    void* pNext;
    uint32_t format;
    size_t inputSize;
    const uint8_t* pInput;
    const char* pBuildFlags;
};

struct ZeGraphProps {
    uint32_t stype;
    void* pNext;
    uint32_t numGraphArgs;
};

struct ZeGraphArgProps {
    uint32_t stype;
    void* pNext;
    char name[256];
    uint32_t type;
    uint32_t dims[5];
    uint32_t networkPrecision;
    uint32_t networkLayout;
    uint32_t devicePrecision;
    uint32_t deviceLayout;
};

struct ZeGraphDdiV1 {
    ze_result_t (*pfnCreate)(ze_context_handle_t, ze_device_handle_t, const ZeGraphDesc*, ze_graph_handle_t*);
    ze_result_t (*pfnDestroy)(ze_graph_handle_t);
    ze_result_t (*pfnGetProperties)(ze_graph_handle_t, ZeGraphProps*);
    ze_result_t (*pfnGetArgumentProperties)(ze_graph_handle_t, uint32_t, ZeGraphArgProps*);
    ze_result_t (*pfnSetArgumentValue)(ze_graph_handle_t, uint32_t, const void*);
    ze_result_t (*pfnAppendGraphInitialize)(ze_command_list_handle_t, ze_graph_handle_t, ze_event_handle_t, uint32_t, ze_event_handle_t*);
    ze_result_t (*pfnAppendGraphExecute)(ze_command_list_handle_t, ze_graph_handle_t, void*, ze_event_handle_t, uint32_t, ze_event_handle_t*);
    ze_result_t (*pfnGetNativeBinary)(ze_graph_handle_t, size_t*, uint8_t*);
    ze_result_t (*pfnDeviceGetGraphProperties)(ze_device_handle_t, void*);
};

struct DiscoveredDevice {
    ze_driver_handle_t driver = nullptr;
    ze_device_handle_t device = nullptr;
    ZeGraphDdiV1* graph_ddi = nullptr;
    uint32_t device_id = 0;
    std::string arch;
    std::string name;
};

std::string npu_arch_from_pci_id(uint32_t device_id) {
    switch (device_id) {
        case 0x7d1du:  // Meteor Lake NPU (3720)
        case 0xad1du:  // Arrow Lake NPU (3720)
            return "npu3720";
        case 0x643eu:  // Lunar Lake NPU (4000)
            return "npu4000";
        case 0xb03eu:  // Panther Lake NPU (5000)
            return "npu5000";
        default:
            return "intel_npu";
    }
}

size_t ze_precision_itemsize(uint32_t prec) {
    switch (prec) {
        case 0x01u:  // FP32
        case 0x0Au:  // U32
        case 0x05u:  // I32
            return 4u;
        case 0x02u:  // FP16
        case 0x09u:  // BF16
        case 0x03u:  // U16
        case 0x06u:  // I16
            return 2u;
        case 0x0Fu:  // FP64
        case 0x10u:  // U64
        case 0x11u:  // I64
            return 8u;
        case 0x04u:  // U8
        case 0x07u:  // I8
        case 0x0Eu:  // BOOL
        case 0x13u:  // FP8_E4M3
        case 0x14u:  // FP8_E5M2
            return 1u;
        default:
            return 0u;
    }
}

struct IntelNpuDynApi {
    using ZeInitFn = ze_result_t (*)(uint32_t);
    using ZeDriverGetFn = ze_result_t (*)(uint32_t*, ze_driver_handle_t*);
    using ZeDeviceGetFn = ze_result_t (*)(ze_driver_handle_t, uint32_t*, ze_device_handle_t*);
    using ZeDeviceGetPropsFn = ze_result_t (*)(ze_device_handle_t, ZeDeviceProperties*);
    using ZeDriverGetExtFn = ze_result_t (*)(ze_driver_handle_t, const char*, void**);
    using ZeCtxCreateFn = ze_result_t (*)(ze_driver_handle_t, const ZeContextDesc*, ze_context_handle_t*);
    using ZeCtxDestroyFn = ze_result_t (*)(ze_context_handle_t);
    using ZeQCreateFn = ze_result_t (*)(ze_context_handle_t, ze_device_handle_t, const ZeCommandQueueDesc*, ze_command_queue_handle_t*);
    using ZeQDestroyFn = ze_result_t (*)(ze_command_queue_handle_t);
    using ZeQExecFn = ze_result_t (*)(ze_command_queue_handle_t, uint32_t, ze_command_list_handle_t*, ze_fence_handle_t);
    using ZeQSyncFn = ze_result_t (*)(ze_command_queue_handle_t, uint64_t);
    using ZeCLCreateFn = ze_result_t (*)(ze_context_handle_t, ze_device_handle_t, const ZeCommandListDesc*, ze_command_list_handle_t*);
    using ZeCLDestroyFn = ze_result_t (*)(ze_command_list_handle_t);
    using ZeCLCloseFn = ze_result_t (*)(ze_command_list_handle_t);
    using ZeCLResetFn = ze_result_t (*)(ze_command_list_handle_t);
    using ZeMemAllocHostFn = ze_result_t (*)(ze_context_handle_t, const ZeHostMemAllocDesc*, size_t, size_t, void**);
    using ZeMemFreeFn = ze_result_t (*)(ze_context_handle_t, void*);

    ZeInitFn zeInit = nullptr;
    ZeDriverGetFn zeDriverGet = nullptr;
    ZeDeviceGetFn zeDeviceGet = nullptr;
    ZeDeviceGetPropsFn zeDeviceGetProperties = nullptr;
    ZeDriverGetExtFn zeDriverGetExtensionFunctionAddress = nullptr;
    ZeCtxCreateFn zeContextCreate = nullptr;
    ZeCtxDestroyFn zeContextDestroy = nullptr;
    ZeQCreateFn zeCommandQueueCreate = nullptr;
    ZeQDestroyFn zeCommandQueueDestroy = nullptr;
    ZeQExecFn zeCommandQueueExecuteCommandLists = nullptr;
    ZeQSyncFn zeCommandQueueSynchronize = nullptr;
    ZeCLCreateFn zeCommandListCreate = nullptr;
    ZeCLDestroyFn zeCommandListDestroy = nullptr;
    ZeCLCloseFn zeCommandListClose = nullptr;
    ZeCLResetFn zeCommandListReset = nullptr;
    ZeMemAllocHostFn zeMemAllocHost = nullptr;
    ZeMemFreeFn zeMemFree = nullptr;

    std::vector<DiscoveredDevice> devices;
    std::once_flag init_flag;

    static void* resolve_sym(void* handle, const char* name) {
#ifdef _WIN32
        if (!handle) return nullptr;
        return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name));
#else
        if (!handle) return nullptr;
        return dlsym(handle, name);
#endif
    }

    void init() {
        std::call_once(init_flag, [this]() {
#ifdef _WIN32
            void* lib = static_cast<void*>(LoadLibraryA("ze_loader.dll"));
#else
            void* lib = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (!lib) lib = dlopen("libze_loader.so", RTLD_LAZY | RTLD_LOCAL);
#endif
            if (!lib) return;

            zeInit = reinterpret_cast<ZeInitFn>(resolve_sym(lib, "zeInit"));
            zeDriverGet = reinterpret_cast<ZeDriverGetFn>(resolve_sym(lib, "zeDriverGet"));
            zeDeviceGet = reinterpret_cast<ZeDeviceGetFn>(resolve_sym(lib, "zeDeviceGet"));
            zeDeviceGetProperties = reinterpret_cast<ZeDeviceGetPropsFn>(resolve_sym(lib, "zeDeviceGetProperties"));
            zeDriverGetExtensionFunctionAddress = reinterpret_cast<ZeDriverGetExtFn>(
                resolve_sym(lib, "zeDriverGetExtensionFunctionAddress"));
            zeContextCreate = reinterpret_cast<ZeCtxCreateFn>(resolve_sym(lib, "zeContextCreate"));
            zeContextDestroy = reinterpret_cast<ZeCtxDestroyFn>(resolve_sym(lib, "zeContextDestroy"));
            zeCommandQueueCreate = reinterpret_cast<ZeQCreateFn>(resolve_sym(lib, "zeCommandQueueCreate"));
            zeCommandQueueDestroy = reinterpret_cast<ZeQDestroyFn>(resolve_sym(lib, "zeCommandQueueDestroy"));
            zeCommandQueueExecuteCommandLists = reinterpret_cast<ZeQExecFn>(
                resolve_sym(lib, "zeCommandQueueExecuteCommandLists"));
            zeCommandQueueSynchronize = reinterpret_cast<ZeQSyncFn>(resolve_sym(lib, "zeCommandQueueSynchronize"));
            zeCommandListCreate = reinterpret_cast<ZeCLCreateFn>(resolve_sym(lib, "zeCommandListCreate"));
            zeCommandListDestroy = reinterpret_cast<ZeCLDestroyFn>(resolve_sym(lib, "zeCommandListDestroy"));
            zeCommandListClose = reinterpret_cast<ZeCLCloseFn>(resolve_sym(lib, "zeCommandListClose"));
            zeCommandListReset = reinterpret_cast<ZeCLResetFn>(resolve_sym(lib, "zeCommandListReset"));
            zeMemAllocHost = reinterpret_cast<ZeMemAllocHostFn>(resolve_sym(lib, "zeMemAllocHost"));
            zeMemFree = reinterpret_cast<ZeMemFreeFn>(resolve_sym(lib, "zeMemFree"));

            if (!zeInit || !zeDriverGet || !zeDeviceGet || !zeDeviceGetProperties ||
                !zeDriverGetExtensionFunctionAddress || !zeContextCreate || !zeContextDestroy ||
                !zeCommandQueueCreate || !zeCommandQueueDestroy || !zeCommandQueueExecuteCommandLists ||
                !zeCommandQueueSynchronize || !zeCommandListCreate || !zeCommandListDestroy ||
                !zeCommandListClose || !zeCommandListReset || !zeMemAllocHost || !zeMemFree) {
                return;
            }

            ze_result_t rc = zeInit(kZeInitFlagVpuOnly);
            if (rc != kZeSuccess) {
                rc = zeInit(0);
            }
            if (rc != kZeSuccess) return;

            uint32_t ndrv = 0;
            if (zeDriverGet(&ndrv, nullptr) != kZeSuccess || ndrv == 0) return;
            std::vector<ze_driver_handle_t> drvs(ndrv, nullptr);
            if (zeDriverGet(&ndrv, drvs.data()) != kZeSuccess) return;

            for (auto drv : drvs) {
                uint32_t ndev = 0;
                if (zeDeviceGet(drv, &ndev, nullptr) != kZeSuccess || ndev == 0) continue;
                std::vector<ze_device_handle_t> devs(ndev, nullptr);
                if (zeDeviceGet(drv, &ndev, devs.data()) != kZeSuccess) continue;

                ZeGraphDdiV1* gddi = nullptr;
                for (const char* ext_name : {"ZE_extension_graph", "ZE_extension_graph_1_5", "ZE_extension_graph_1_2"}) {
                    if (zeDriverGetExtensionFunctionAddress(drv, ext_name, reinterpret_cast<void**>(&gddi)) == kZeSuccess &&
                        gddi && gddi->pfnCreate && gddi->pfnDestroy && gddi->pfnGetProperties &&
                        gddi->pfnGetArgumentProperties && gddi->pfnSetArgumentValue &&
                        gddi->pfnAppendGraphInitialize && gddi->pfnAppendGraphExecute) {
                        break;
                    }
                    gddi = nullptr;
                }
                if (!gddi) continue;

                for (auto dev : devs) {
                    ZeDeviceProperties props{};
                    props.stype = kZeStypeDeviceProperties;
                    if (zeDeviceGetProperties(dev, &props) != kZeSuccess) continue;
                    if (props.type == kZeDeviceTypeVpu) {
                        DiscoveredDevice dd;
                        dd.driver = drv;
                        dd.device = dev;
                        dd.graph_ddi = gddi;
                        dd.device_id = props.deviceId;
                        dd.arch = npu_arch_from_pci_id(props.deviceId);
                        props.name[sizeof(props.name) - 1] = '\0';
                        dd.name = props.name;
                        devices.push_back(std::move(dd));
                    }
                }
            }
        });
    }
};

IntelNpuDynApi& npu_dyn() {
    static IntelNpuDynApi api;
    return api;
}

void write_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    const size_t n = std::min(msg.size(), cap - 1);
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

struct IntelNpuInstance {
    IntelNpuDynApi* api = nullptr;
    ZeGraphDdiV1* gddi = nullptr;
    ze_context_handle_t ctx = nullptr;
    ze_command_queue_handle_t queue = nullptr;
    ze_command_list_handle_t exec_cl = nullptr;
    ze_graph_handle_t graph = nullptr;
    std::vector<void*> in_dma_bufs;
    std::vector<size_t> in_copy_bytes;
    std::vector<void*> out_dma_bufs;
    std::vector<size_t> out_copy_bytes;

    ~IntelNpuInstance() {
        if (!api) return;
        for (void* p : in_dma_bufs) {
            if (p && ctx) api->zeMemFree(ctx, p);
        }
        for (void* p : out_dma_bufs) {
            if (p && ctx) api->zeMemFree(ctx, p);
        }
        if (exec_cl) api->zeCommandListDestroy(exec_cl);
        if (queue) api->zeCommandQueueDestroy(queue);
        if (graph && gddi) gddi->pfnDestroy(graph);
        if (ctx) api->zeContextDestroy(ctx);
    }
};

int intel_npu_probe(int32_t device_index, char* out_arch, size_t out_arch_cap) {
    auto& api = npu_dyn();
    api.init();
    const int32_t idx = device_index >= 0 ? device_index : 0;
    if (static_cast<size_t>(idx) >= api.devices.size()) {
        return 0;
    }
    if (out_arch && out_arch_cap > 0) {
        const std::string& arch = api.devices[static_cast<size_t>(idx)].arch;
        const size_t n = std::min(arch.size(), out_arch_cap - 1);
        std::memcpy(out_arch, arch.data(), n);
        out_arch[n] = '\0';
    }
    return 1;
}

TP_PlayStatus intel_npu_create(
    const TP_PlayDelegateSpec* spec,
    void** out_instance,
    char* err_buf,
    size_t err_buf_cap) {
    if (!spec || !out_instance || !spec->blob_data || spec->blob_size == 0) {
        write_err(err_buf, err_buf_cap, "intel_npu delegate requires non-empty blob_data");
        return TP_PLAY_ERR_INVALID_ARG;
    }
    auto& api = npu_dyn();
    api.init();
    const int32_t idx = spec->device_index >= 0 ? spec->device_index : 0;
    if (static_cast<size_t>(idx) >= api.devices.size()) {
        write_err(err_buf, err_buf_cap, "Intel NPU Level Zero device not available");
        return TP_PLAY_ERR_NO_TARGET;
    }
    const auto& dev = api.devices[static_cast<size_t>(idx)];
    auto inst = std::make_unique<IntelNpuInstance>();
    inst->api = &api;
    inst->gddi = dev.graph_ddi;

    ZeContextDesc cdesc{kZeStypeContextDesc, nullptr, 0};
    ze_result_t rc = api.zeContextCreate(dev.driver, &cdesc, &inst->ctx);
    if (rc != kZeSuccess || !inst->ctx) {
        write_err(err_buf, err_buf_cap, "zeContextCreate failed: " + std::to_string(rc));
        return TP_PLAY_ERR_RUNTIME;
    }

    ZeGraphDesc gdesc{};
    gdesc.stype = kZeStypeGraphDesc;
    gdesc.pNext = nullptr;
    gdesc.format = kZeGraphFormatNative;
    gdesc.inputSize = spec->blob_size;
    gdesc.pInput = static_cast<const uint8_t*>(spec->blob_data);
    gdesc.pBuildFlags = nullptr;

    rc = inst->gddi->pfnCreate(inst->ctx, dev.device, &gdesc, &inst->graph);
    if (rc != kZeSuccess || !inst->graph) {
        write_err(err_buf, err_buf_cap, "zeGraphCreate(NATIVE) failed: " + std::to_string(rc));
        return TP_PLAY_ERR_RUNTIME;
    }

    ZeGraphProps gprops{kZeStypeGraphProperties, nullptr, 0};
    rc = inst->gddi->pfnGetProperties(inst->graph, &gprops);
    if (rc != kZeSuccess) {
        write_err(err_buf, err_buf_cap, "zeGraphGetProperties failed: " + std::to_string(rc));
        return TP_PLAY_ERR_RUNTIME;
    }

    std::vector<uint32_t> in_arg_indices;
    std::vector<size_t> in_arg_nbytes;
    std::vector<uint32_t> out_arg_indices;
    std::vector<size_t> out_arg_nbytes;
    for (uint32_t i = 0; i < gprops.numGraphArgs; ++i) {
        ZeGraphArgProps ap{};
        ap.stype = kZeStypeGraphArgProperties;
        rc = inst->gddi->pfnGetArgumentProperties(inst->graph, i, &ap);
        if (rc != kZeSuccess) {
            write_err(err_buf, err_buf_cap, "zeGraphGetArgumentProperties failed");
            return TP_PLAY_ERR_RUNTIME;
        }
        size_t numel = 1;
        for (int d = 0; d < 5; ++d) {
            if (ap.dims[d] > 0) numel *= static_cast<size_t>(ap.dims[d]);
        }
        const size_t itemsize = ze_precision_itemsize(ap.devicePrecision);
        const size_t arg_bytes = itemsize > 0 ? (numel * itemsize) : 0u;
        if (ap.type == kZeGraphArgInput) {
            in_arg_indices.push_back(i);
            in_arg_nbytes.push_back(arg_bytes);
        } else if (ap.type == kZeGraphArgOutput) {
            out_arg_indices.push_back(i);
            out_arg_nbytes.push_back(arg_bytes);
        }
    }

    if (static_cast<int32_t>(in_arg_indices.size()) != spec->num_inputs ||
        static_cast<int32_t>(out_arg_indices.size()) != spec->num_outputs) {
        write_err(
            err_buf,
            err_buf_cap,
            "Intel NPU graph I/O count mismatch: blob has " +
                std::to_string(in_arg_indices.size()) + " inputs / " +
                std::to_string(out_arg_indices.size()) + " outputs, manifest declares " +
                std::to_string(spec->num_inputs) + " / " + std::to_string(spec->num_outputs));
        return TP_PLAY_ERR_FORMAT;
    }

    ZeHostMemAllocDesc hdesc{kZeStypeHostMemAllocDesc, nullptr, 0};
    inst->in_dma_bufs.reserve(in_arg_indices.size());
    inst->in_copy_bytes.reserve(in_arg_indices.size());
    for (size_t i = 0; i < in_arg_indices.size(); ++i) {
        const size_t slot_nb = (spec->inputs && spec->inputs[i].nbytes > 0)
            ? static_cast<size_t>(spec->inputs[i].nbytes)
            : in_arg_nbytes[i];
        const size_t alloc_nb = std::max<size_t>(64u, std::max(slot_nb, in_arg_nbytes[i]));
        void* ptr = nullptr;
        rc = api.zeMemAllocHost(inst->ctx, &hdesc, alloc_nb, 64u, &ptr);
        if (rc != kZeSuccess || !ptr) {
            write_err(err_buf, err_buf_cap, "zeMemAllocHost failed for NPU input buffer");
            return TP_PLAY_ERR_OOM;
        }
        std::memset(ptr, 0, alloc_nb);
        inst->in_dma_bufs.push_back(ptr);
        inst->in_copy_bytes.push_back(slot_nb);
    }

    inst->out_dma_bufs.reserve(out_arg_indices.size());
    inst->out_copy_bytes.reserve(out_arg_indices.size());
    for (size_t i = 0; i < out_arg_indices.size(); ++i) {
        const size_t slot_nb = (spec->outputs && spec->outputs[i].nbytes > 0)
            ? static_cast<size_t>(spec->outputs[i].nbytes)
            : out_arg_nbytes[i];
        const size_t alloc_nb = std::max<size_t>(64u, std::max(slot_nb, out_arg_nbytes[i]));
        void* ptr = nullptr;
        rc = api.zeMemAllocHost(inst->ctx, &hdesc, alloc_nb, 64u, &ptr);
        if (rc != kZeSuccess || !ptr) {
            write_err(err_buf, err_buf_cap, "zeMemAllocHost failed for NPU output buffer");
            return TP_PLAY_ERR_OOM;
        }
        std::memset(ptr, 0, alloc_nb);
        inst->out_dma_bufs.push_back(ptr);
        inst->out_copy_bytes.push_back(slot_nb);
    }

    ZeCommandQueueDesc qdesc{kZeStypeCommandQueueDesc, nullptr, 0, 0, 0, 0, 0};
    rc = api.zeCommandQueueCreate(inst->ctx, dev.device, &qdesc, &inst->queue);
    if (rc != kZeSuccess || !inst->queue) {
        write_err(err_buf, err_buf_cap, "zeCommandQueueCreate failed");
        return TP_PLAY_ERR_RUNTIME;
    }

    ZeCommandListDesc cldesc{kZeStypeCommandListDesc, nullptr, 0, 0};
    rc = api.zeCommandListCreate(inst->ctx, dev.device, &cldesc, &inst->exec_cl);
    if (rc != kZeSuccess || !inst->exec_cl) {
        write_err(err_buf, err_buf_cap, "zeCommandListCreate failed");
        return TP_PLAY_ERR_RUNTIME;
    }

    // One-time graph initialization on NPU device
    rc = inst->gddi->pfnAppendGraphInitialize(inst->exec_cl, inst->graph, nullptr, 0, nullptr);
    if (rc != kZeSuccess ||
        api.zeCommandListClose(inst->exec_cl) != kZeSuccess ||
        api.zeCommandQueueExecuteCommandLists(inst->queue, 1, &inst->exec_cl, nullptr) != kZeSuccess ||
        api.zeCommandQueueSynchronize(inst->queue, UINT64_MAX) != kZeSuccess) {
        write_err(err_buf, err_buf_cap, "Intel NPU graph initialization failed");
        return TP_PLAY_ERR_RUNTIME;
    }

    // Pre-bind persistent DMA host buffers and record reusable execute command list
    if (api.zeCommandListReset(inst->exec_cl) != kZeSuccess) {
        write_err(err_buf, err_buf_cap, "zeCommandListReset failed");
        return TP_PLAY_ERR_RUNTIME;
    }
    for (size_t i = 0; i < in_arg_indices.size(); ++i) {
        rc = inst->gddi->pfnSetArgumentValue(inst->graph, in_arg_indices[i], inst->in_dma_bufs[i]);
        if (rc != kZeSuccess) {
            write_err(err_buf, err_buf_cap, "zeGraphSetArgumentValue failed for input");
            return TP_PLAY_ERR_RUNTIME;
        }
    }
    for (size_t i = 0; i < out_arg_indices.size(); ++i) {
        rc = inst->gddi->pfnSetArgumentValue(inst->graph, out_arg_indices[i], inst->out_dma_bufs[i]);
        if (rc != kZeSuccess) {
            write_err(err_buf, err_buf_cap, "zeGraphSetArgumentValue failed for output");
            return TP_PLAY_ERR_RUNTIME;
        }
    }
    rc = inst->gddi->pfnAppendGraphExecute(inst->exec_cl, inst->graph, nullptr, nullptr, 0, nullptr);
    if (rc != kZeSuccess || api.zeCommandListClose(inst->exec_cl) != kZeSuccess) {
        write_err(err_buf, err_buf_cap, "zeCommandListAppendGraphExecute failed");
        return TP_PLAY_ERR_RUNTIME;
    }

    *out_instance = inst.release();
    return TP_PLAY_OK;
}

TP_PlayStatus intel_npu_run(
    void* instance,
    const void* const* inputs,
    int32_t num_inputs,
    void* const* outputs,
    int32_t num_outputs,
    void* /*stream*/,
    char* err_buf,
    size_t err_buf_cap) {
    auto* inst = static_cast<IntelNpuInstance*>(instance);
    if (!inst || !inst->api) {
        write_err(err_buf, err_buf_cap, "invalid intel_npu instance");
        return TP_PLAY_ERR_INVALID_ARG;
    }
    if (static_cast<size_t>(num_inputs) != inst->in_dma_bufs.size() ||
        static_cast<size_t>(num_outputs) != inst->out_dma_bufs.size()) {
        write_err(err_buf, err_buf_cap, "intel_npu input/output count mismatch");
        return TP_PLAY_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < inst->in_dma_bufs.size(); ++i) {
        if (inst->in_copy_bytes[i] > 0) {
            if (!inputs || !inputs[i]) {
                write_err(err_buf, err_buf_cap, "null input buffer passed to intel_npu");
                return TP_PLAY_ERR_INVALID_ARG;
            }
            std::memcpy(inst->in_dma_bufs[i], inputs[i], inst->in_copy_bytes[i]);
        }
    }
    ze_result_t rc = inst->api->zeCommandQueueExecuteCommandLists(inst->queue, 1, &inst->exec_cl, nullptr);
    if (rc != kZeSuccess) {
        write_err(err_buf, err_buf_cap, "zeCommandQueueExecuteCommandLists failed: " + std::to_string(rc));
        return TP_PLAY_ERR_RUNTIME;
    }
    rc = inst->api->zeCommandQueueSynchronize(inst->queue, UINT64_MAX);
    if (rc != kZeSuccess) {
        write_err(err_buf, err_buf_cap, "zeCommandQueueSynchronize failed: " + std::to_string(rc));
        return TP_PLAY_ERR_RUNTIME;
    }
    for (size_t i = 0; i < inst->out_dma_bufs.size(); ++i) {
        if (inst->out_copy_bytes[i] > 0) {
            if (!outputs || !outputs[i]) {
                write_err(err_buf, err_buf_cap, "null output buffer passed to intel_npu");
                return TP_PLAY_ERR_INVALID_ARG;
            }
            std::memcpy(outputs[i], inst->out_dma_bufs[i], inst->out_copy_bytes[i]);
        }
    }
    return TP_PLAY_OK;
}

void intel_npu_destroy(void* instance) {
    delete static_cast<IntelNpuInstance*>(instance);
}

TP_PlayDelegateVTable make_intel_npu_vtable() {
    TP_PlayDelegateVTable vt{};
    vt.struct_size = sizeof(TP_PlayDelegateVTable);
    vt.name = "intel_npu";
    vt.probe = &intel_npu_probe;
    vt.create = &intel_npu_create;
    vt.run = &intel_npu_run;
    vt.destroy = &intel_npu_destroy;
    return vt;
}

}  // namespace intel_npu_ze

// ---------------------------------------------------------------------------
// Process-wide C11 hardware delegate registry (built-ins + external plugins)
// ---------------------------------------------------------------------------

struct RegisteredDelegate {
    std::string name_storage;
    TP_PlayDelegateVTable vtable{};
};

std::mutex& delegate_registry_mutex() {
    static std::mutex m;
    return m;
}

std::map<std::string, RegisteredDelegate>& delegate_registry_map() {
    static std::map<std::string, RegisteredDelegate> reg;
    static std::once_flag init_builtins;
    std::call_once(init_builtins, [&]() {
        RegisteredDelegate entry;
        entry.name_storage = "intel_npu";
        entry.vtable = intel_npu_ze::make_intel_npu_vtable();
        entry.vtable.name = entry.name_storage.c_str();
        reg.emplace(entry.name_storage, std::move(entry));
    });
    return reg;
}

bool lookup_delegate(const std::string& name, TP_PlayDelegateVTable& out) {
    if (name.empty()) return false;
    std::lock_guard<std::mutex> lock(delegate_registry_mutex());
    auto& reg = delegate_registry_map();
    auto it = reg.find(name);
    if (it == reg.end()) return false;
    out = it->second.vtable;
    return true;
}

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

std::string host_abi_string() {
#if defined(__ANDROID__)
#if defined(__aarch64__)
    return "android-arm64";
#elif defined(__x86_64__)
    return "android-x86_64";
#elif defined(__arm__)
    return "android-armeabi-v7a";
#else
    return "android-unknown";
#endif
#elif defined(__APPLE__)
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
    return "ios-arm64";
#elif defined(__aarch64__)
    return "darwin-arm64";
#elif defined(__x86_64__)
    return "darwin-x86_64";
#else
    return "darwin-unknown";
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "linux-aarch64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "linux-x86_64";
#else
    return "linux-unknown";
#endif
}

std::string host_cpu_arch() {
#if defined(__aarch64__) || defined(_M_ARM64)
    return "aarch64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__arm__)
    return "armv7";
#else
    return "unknown";
#endif
}

bool write_bytes_to_file(const std::string& path, const uint8_t* data, size_t len) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    if (len > 0) {
        out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
    }
    return out.good();
}

void copy_str_field(char* dst, size_t cap, const std::string& src) {
    if (cap == 0) return;
    const size_t n = std::min(src.size(), cap - 1);
    std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

std::string make_temp_workdir() {
#ifdef _WIN32
    std::error_code ec;
    auto base = std::filesystem::temp_directory_path(ec);
    if (ec) return {};
    std::random_device rd;
    std::mt19937_64 gen(rd());
    std::uniform_int_distribution<uint64_t> dist;
    for (int attempt = 0; attempt < 32; ++attempt) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "tp_play_c_%012llx",
                      static_cast<unsigned long long>(dist(gen) & 0xFFFFFFFFFFFFull));
        auto candidate = base / buf;
        if (std::filesystem::create_directory(candidate, ec) && !ec) {
            return candidate.string();
        }
    }
    return {};
#else
    const char* env_cache = std::getenv("TP_PLAY_CACHE_DIR");
    const char* env_tmp = std::getenv("TMPDIR");
#if defined(__ANDROID__)
    const char* fallback_tmp = "/data/local/tmp";
#else
    const char* fallback_tmp = "/tmp";
#endif
    std::string base_dir =
        (env_cache && env_cache[0] != '\0') ? std::string(env_cache)
        : (env_tmp && env_tmp[0] != '\0')   ? std::string(env_tmp)
                                            : std::string(fallback_tmp);
    while (base_dir.size() > 1 && base_dir.back() == '/') {
        base_dir.pop_back();
    }
    std::string tmpl_str = base_dir + "/tp_play_c_XXXXXX";
    std::vector<char> tmpl(tmpl_str.begin(), tmpl_str.end());
    tmpl.push_back('\0');
    char* dir_cstr = mkdtemp(tmpl.data());
    if (!dir_cstr) return {};
    return std::string(dir_cstr);
#endif
}

inline void* play_dlopen(const char* path) {
#ifdef _WIN32
    return static_cast<void*>(LoadLibraryA(path));
#else
    return dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
}

inline void* play_dlsym(void* handle, const char* sym) {
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), sym));
#else
    return dlsym(handle, sym);
#endif
}

inline void play_dlclose(void* handle) {
#ifdef _WIN32
    FreeLibrary(static_cast<HMODULE>(handle));
#else
    dlclose(handle);
#endif
}

inline std::string play_dlerror() {
#ifdef _WIN32
    return "Win32 error " + std::to_string(GetLastError());
#else
    const char* e = dlerror();
    return e ? std::string(e) : std::string();
#endif
}

}  // namespace

// ---------------------------------------------------------------------------
// Opaque handle definition
// ---------------------------------------------------------------------------

struct TP_PlayHandle_ {
    using EntryFn = int (*)(const void* const*, void* const*, const long*);
    using EntryStreamFn = int (*)(const void* const*, void* const*, const long*, void*);
    using SetConstantsFn = int (*)(const void* const*);
    using SetDeviceFn = int (*)(int);
    using SetKernelsDirFn = int (*)(const char*);
    using QueryOutputShapeFn = int (*)(int, const long*, int64_t*, int64_t*, int64_t*);

#ifndef _WIN32
    int fd = -1;
    void* mmap_base = MAP_FAILED;
    size_t mmap_size = 0;
#endif
    std::vector<uint8_t> owned_buffer;

    std::string workdir;
    void* so_handle = nullptr;
    EntryFn entry_fn = nullptr;
    EntryStreamFn entry_stream_fn = nullptr;
    SetConstantsFn set_constants_fn = nullptr;
    QueryOutputShapeFn query_output_shape_fn = nullptr;

    TP_PlayDelegateVTable delegate_vtable{};
    void* delegate_instance = nullptr;

    TP_PlayInfo info{};
    std::vector<TP_PlaySlotInfo> input_slots;
    std::vector<TP_PlaySlotInfo> output_slots;
    std::vector<std::string> sizevar_names;
    std::vector<void*> cuda_constant_allocs;
    std::vector<const void*> active_constant_ptrs;
    bool constants_bound = false;
    std::mutex run_mutex;

    ~TP_PlayHandle_() {
        if (delegate_instance && delegate_vtable.destroy) {
            delegate_vtable.destroy(delegate_instance);
            delegate_instance = nullptr;
        }
        if (!cuda_constant_allocs.empty()) {
            auto& api = cuda_dyn();
            api.init();
            if (api.cudaFree) {
                for (void* ptr : cuda_constant_allocs) {
                    if (ptr) api.cudaFree(ptr);
                }
            }
            cuda_constant_allocs.clear();
        }
        if (so_handle) {
            play_dlclose(so_handle);
            so_handle = nullptr;
        }
#ifndef _WIN32
        if (mmap_base != MAP_FAILED && mmap_base != nullptr) {
            munmap(mmap_base, mmap_size);
            mmap_base = MAP_FAILED;
        }
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
#endif
        if (!workdir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(workdir, ec);
            workdir.clear();
        }
    }
};

namespace {

bool lookup_blob_span(
    const JsonValue& blobs_obj,
    const std::string& digest,
    size_t file_size,
    size_t& out_offset,
    size_t& out_size,
    std::string& err) {
    const JsonValue* b = blobs_obj.get(digest);
    if (!b || !b->is_object()) {
        err = "blob digest not found in manifest: " + digest;
        return false;
    }
    const JsonValue* off_v = b->get("offset");
    const JsonValue* sz_v = b->get("size");
    if (!off_v || !sz_v) {
        err = "malformed blob entry for digest: " + digest;
        return false;
    }
    const int64_t off = off_v->as_int(-1);
    const int64_t sz = sz_v->as_int(-1);
    if (off < 0 || sz < 0 || static_cast<size_t>(off) + static_cast<size_t>(sz) > file_size) {
        err = "blob out of file bounds: " + digest;
        return false;
    }
    out_offset = static_cast<size_t>(off);
    out_size = static_cast<size_t>(sz);
    return true;
}

TP_PlaySlotInfo parse_slot_info(const JsonValue& entry) {
    TP_PlaySlotInfo slot{};
    if (const auto* n = entry.get("name")) {
        copy_str_field(slot.name, sizeof(slot.name), n->as_string());
    }
    if (const auto* rc = entry.get("role_code")) {
        slot.role = static_cast<int32_t>(rc->as_int(0));
    } else if (const auto* r = entry.get("role")) {
        const std::string& rs = r->as_string();
        if (rs == "input") slot.role = TP_PLAY_ROLE_INPUT;
        else if (rs == "output") slot.role = TP_PLAY_ROLE_OUTPUT;
        else if (rs == "constant") slot.role = TP_PLAY_ROLE_CONSTANT;
        else slot.role = TP_PLAY_ROLE_INTERMEDIATE;
    }
    if (const auto* dt = entry.get("dtype_code")) {
        slot.dtype = static_cast<int32_t>(dt->as_int(0));
    }
    if (const auto* dev = entry.get("device")) {
        const std::string& ds = dev->as_string();
        if (ds.rfind("cuda", 0) == 0) {
            slot.device = 1;
        } else if (ds.rfind("npu", 0) == 0 || ds.rfind("intel_npu", 0) == 0) {
            slot.device = 2;
        } else {
            slot.device = 0;
        }
    }
    if (const auto* it = entry.get("itemsize")) {
        slot.itemsize = static_cast<int32_t>(it->as_int(0));
    }
    int64_t numel = 1;
    bool has_dynamic = false;
    if (const auto* sh = entry.get("shape")) {
        if (const auto* arr = sh->as_array()) {
            slot.dim = static_cast<int32_t>(
                std::min<size_t>(arr->size(), static_cast<size_t>(TP_PLAY_MAX_RANK)));
            for (int32_t i = 0; i < slot.dim; ++i) {
                slot.sizes[i] = (*arr)[static_cast<size_t>(i)].as_int(0);
                if (slot.sizes[i] < 0) {
                    has_dynamic = true;
                } else {
                    numel *= slot.sizes[i];
                }
            }
        }
    }
    if (const auto* st = entry.get("stride")) {
        if (const auto* arr = st->as_array()) {
            const int32_t n = static_cast<int32_t>(
                std::min<size_t>(arr->size(), static_cast<size_t>(TP_PLAY_MAX_RANK)));
            for (int32_t i = 0; i < n; ++i) {
                slot.strides[i] = (*arr)[static_cast<size_t>(i)].as_int(0);
            }
        }
    }
    if (const auto* nb = entry.get("nbytes")) {
        const int64_t explicit_nb = nb->as_int(0);
        slot.nbytes = explicit_nb > 0 ? explicit_nb : (has_dynamic ? -1 : numel * slot.itemsize);
    } else {
        slot.nbytes = has_dynamic ? -1 : (numel * slot.itemsize);
    }
    return slot;
}

TP_PlayStatus open_play_from_buffer(
    std::unique_ptr<TP_PlayHandle_> handle,
    const uint8_t* base,
    size_t total_size,
    bool is_mmap,
    const TP_PlayOpenOptions* opts,
    TP_PlayHandle* out_handle) {
    TP_PlayOpenOptions cfg{};
    cfg.struct_size = sizeof(TP_PlayOpenOptions);
    cfg.model_name = nullptr;
    cfg.device_preference = TP_PLAY_DEVICE_AUTO;
    cfg.device_index = -1;
    cfg.verify_crc32 = 1;
    if (opts) {
        if (opts->struct_size < sizeof(uint32_t)) {
            return set_error(TP_PLAY_ERR_INVALID_ARG, "invalid TP_PlayOpenOptions.struct_size");
        }
        const size_t copy_n = std::min<size_t>(opts->struct_size, sizeof(TP_PlayOpenOptions));
        std::memcpy(&cfg, opts, copy_n);
    }

    if (!base || total_size < sizeof(PlayDiskHeader)) {
        return set_error(TP_PLAY_ERR_FORMAT, ".play image is missing or smaller than 64-byte header");
    }

    PlayDiskHeader hdr{};
    std::memcpy(&hdr, base, sizeof(PlayDiskHeader));
    static constexpr char kMagic[8] = {'T', 'P', 'P', 'L', 'A', 'Y', '\0', '\x01'};
    if (std::memcmp(hdr.magic, kMagic, 8) != 0) {
        return set_error(TP_PLAY_ERR_FORMAT, "invalid .play magic header");
    }
    if (hdr.header_size != sizeof(PlayDiskHeader)) {
        return set_error(TP_PLAY_ERR_FORMAT, "unsupported .play header_size");
    }
    if (hdr.total_file_size != total_size) {
        return set_error(TP_PLAY_ERR_FORMAT, ".play file size mismatch (file truncated or corrupt)");
    }
    if (hdr.manifest_offset + hdr.manifest_size > total_size) {
        return set_error(TP_PLAY_ERR_FORMAT, ".play manifest extends past end of file");
    }

    const uint8_t* manifest_ptr = base + hdr.manifest_offset;
    if (cfg.verify_crc32) {
        const uint32_t actual_crc = ieee_crc32(manifest_ptr, static_cast<size_t>(hdr.manifest_size));
        if (actual_crc != hdr.manifest_crc32) {
            return set_error(TP_PLAY_ERR_FORMAT, ".play manifest CRC32 mismatch");
        }
    }

    JsonValue manifest;
    std::string parse_err;
    JsonParser parser(reinterpret_cast<const char*>(manifest_ptr), static_cast<size_t>(hdr.manifest_size));
    if (!parser.parse(manifest, parse_err)) {
        return set_error(TP_PLAY_ERR_FORMAT, "failed to parse .play manifest JSON: " + parse_err);
    }
    if (const auto* fmt = manifest.get("format"); !fmt || fmt->as_string() != "tensorplay-play") {
        return set_error(TP_PLAY_ERR_FORMAT, "manifest format is not 'tensorplay-play'");
    }
    if (const auto* ver = manifest.get("version"); !ver || ver->as_int(-1) != 1) {
        return set_error(TP_PLAY_ERR_FORMAT, "unsupported .play manifest version");
    }

    const JsonValue* blobs_obj = manifest.get("blobs");
    const JsonValue* models_obj = manifest.get("models");
    if (!blobs_obj || !blobs_obj->is_object() || !models_obj || !models_obj->is_object()) {
        return set_error(TP_PLAY_ERR_FORMAT, "manifest missing 'blobs' or 'models' section");
    }

    std::string chosen_model = cfg.model_name ? std::string(cfg.model_name) : std::string("model");
    const JsonValue* model_entry = models_obj->get(chosen_model);
    if (!model_entry && !cfg.model_name && models_obj->as_object()->size() == 1) {
        const auto& first = *models_obj->as_object()->begin();
        chosen_model = first.first;
        model_entry = &first.second;
    }
    if (!model_entry || !model_entry->is_object()) {
        return set_error(TP_PLAY_ERR_NO_TARGET, "model not found in .play manifest: " + chosen_model);
    }

    const JsonValue* targets_val = model_entry->get("targets");
    const auto* targets_arr = targets_val ? targets_val->as_array() : nullptr;
    if (!targets_arr || targets_arr->empty()) {
        return set_error(TP_PLAY_ERR_NO_TARGET, "no native compiled targets present in .play image");
    }

    const int32_t requested_dev_idx = cfg.device_index >= 0 ? cfg.device_index : 0;
    const std::string abi = host_abi_string();
    const std::string cpu_arch = host_cpu_arch();
    std::string cuda_arch;
    const bool has_cuda = (cfg.device_preference != TP_PLAY_DEVICE_CPU &&
                           cfg.device_preference != TP_PLAY_DEVICE_NPU) &&
                          cuda_dyn().query_cuda_arch(requested_dev_idx, cuda_arch);

    const JsonValue* best_target = nullptr;
    int best_score = -1;
    for (const auto& t : *targets_arr) {
        if (!t.is_object()) continue;
        const auto* t_abi = t.get("abi");
        if (t_abi && !t_abi->as_string().empty() &&
            t_abi->as_string() != abi && t_abi->as_string() != "any") {
            continue;
        }
        const auto* t_dev_v = t.get("device_type");
        const std::string t_dev = t_dev_v ? t_dev_v->as_string("cpu") : "cpu";
        const auto* t_arch_v = t.get("arch");
        const std::string t_arch = t_arch_v ? t_arch_v->as_string() : "";

        if (cfg.device_preference == TP_PLAY_DEVICE_CPU && t_dev != "cpu") continue;
        if (cfg.device_preference == TP_PLAY_DEVICE_CUDA && t_dev != "cuda") continue;
        if (cfg.device_preference == TP_PLAY_DEVICE_NPU && t_dev != "npu") continue;
        if (t_dev == "cuda") {
            if (!has_cuda || t_arch != cuda_arch) continue;
        }
        int score = static_cast<int>(t.get("priority") ? t.get("priority")->as_int(50) : 50);
        if (t_dev == "npu" || (t.get("delegate") && !t.get("delegate")->as_string().empty())) {
            const auto* del_v = t.get("delegate");
            const std::string del_name = del_v ? del_v->as_string() : "";
            TP_PlayDelegateVTable vt{};
            if (!lookup_delegate(del_name, vt) || !vt.probe) continue;
            char probed_arch[64] = {};
            if (!vt.probe(requested_dev_idx, probed_arch, sizeof(probed_arch))) continue;
            const std::string host_npu_arch(probed_arch);
            if (!t_arch.empty() && t_arch != "any" && t_arch != del_name &&
                !host_npu_arch.empty() && t_arch != host_npu_arch) {
                continue;
            }
            score += (!t_arch.empty() && t_arch == host_npu_arch) ? 60 : 40;
        } else if (t_dev == "cuda" && t_arch == cuda_arch) {
            score += 100;
        } else if (t_dev == "cpu" && t_arch == cpu_arch) {
            score += 20;
        }
        if (score > best_score) {
            best_score = score;
            best_target = &t;
        }
    }
    if (!best_target) {
        return set_error(TP_PLAY_ERR_NO_TARGET, "no compatible native target in .play for this host/device");
    }

    const std::string best_dev_type = best_target->get("device_type")
        ? best_target->get("device_type")->as_string("cpu")
        : "cpu";
    const bool is_cuda = (best_dev_type == "cuda");
    const bool is_npu = (best_dev_type == "npu");
    const std::string delegate_name = best_target->get("delegate")
        ? best_target->get("delegate")->as_string()
        : "";
    const bool is_external_weights = best_target->get("external_weights") &&
                                     best_target->get("external_weights")->as_bool(false);

    // Parse target metadata JSON (slot table, sizevars, constants offsets, triton kernel count)
    const auto* meta_digest_v = best_target->get("metadata_blob");
    const auto* so_digest_v = best_target->get("entry_so");
    const auto* delegate_blob_v = best_target->get("delegate_blob");
    const auto* builtin_v = best_target->get("builtin_kernel");
    const std::string builtin_name =
        (builtin_v && builtin_v->is_string()) ? builtin_v->as_string() : std::string();
    if (!meta_digest_v ||
        (delegate_name.empty() && !so_digest_v && builtin_name.empty()) ||
        (!delegate_name.empty() && (!delegate_blob_v || !delegate_blob_v->is_string() || delegate_blob_v->as_string().empty()))) {
        return set_error(
            TP_PLAY_ERR_FORMAT,
            "target missing metadata_blob or entry_so/builtin_kernel/delegate_blob");
    }

    size_t meta_off = 0, meta_sz = 0;
    std::string span_err;
    if (!lookup_blob_span(*blobs_obj, meta_digest_v->as_string(), total_size, meta_off, meta_sz, span_err)) {
        return set_error(TP_PLAY_ERR_FORMAT, span_err);
    }
    JsonValue target_meta;
    JsonParser mparser(reinterpret_cast<const char*>(base + meta_off), meta_sz);
    if (!mparser.parse(target_meta, parse_err)) {
        return set_error(TP_PLAY_ERR_FORMAT, "failed to parse target metadata.json: " + parse_err);
    }

    if (const auto* sv_v = target_meta.get("sizevars")) {
        if (const auto* sv_arr = sv_v->as_array()) {
            handle->sizevar_names.reserve(sv_arr->size());
            for (const auto& item : *sv_arr) {
                handle->sizevar_names.push_back(item.as_string());
            }
        }
    }

    // Hardware delegate target path (zero-copy mmap blob -> C11 delegate vtable)
    if (!delegate_name.empty()) {
        TP_PlayDelegateVTable vt{};
        if (!lookup_delegate(delegate_name, vt) || !vt.create || !vt.run || !vt.destroy) {
            return set_error(TP_PLAY_ERR_NO_TARGET, "delegate not registered: " + delegate_name);
        }
        size_t dblob_off = 0, dblob_sz = 0;
        if (!lookup_blob_span(*blobs_obj, delegate_blob_v->as_string(), total_size, dblob_off, dblob_sz, span_err)) {
            return set_error(TP_PLAY_ERR_FORMAT, span_err);
        }
        if (const auto* slots_v = target_meta.get("slots")) {
            if (const auto* slots_arr = slots_v->as_array()) {
                for (const auto& s : *slots_arr) {
                    TP_PlaySlotInfo slot = parse_slot_info(s);
                    if (slot.role == TP_PLAY_ROLE_INPUT) {
                        handle->input_slots.push_back(slot);
                    } else if (slot.role == TP_PLAY_ROLE_OUTPUT) {
                        handle->output_slots.push_back(slot);
                    }
                }
            }
        }
        const std::string target_id_str = best_target->get("id") ? best_target->get("id")->as_string() : "";
        const std::string arch_str = best_target->get("arch") ? best_target->get("arch")->as_string() : "";
        TP_PlayDelegateSpec dspec{};
        dspec.struct_size = sizeof(TP_PlayDelegateSpec);
        dspec.target_id = target_id_str.c_str();
        dspec.arch = arch_str.c_str();
        dspec.blob_data = base + dblob_off;
        dspec.blob_size = dblob_sz;
        dspec.inputs = handle->input_slots.empty() ? nullptr : handle->input_slots.data();
        dspec.num_inputs = static_cast<int32_t>(handle->input_slots.size());
        dspec.outputs = handle->output_slots.empty() ? nullptr : handle->output_slots.data();
        dspec.num_outputs = static_cast<int32_t>(handle->output_slots.size());
        dspec.device_index = requested_dev_idx;
        dspec.metadata_json = reinterpret_cast<const char*>(base + meta_off);
        dspec.metadata_json_size = meta_sz;

        char err_buf[512] = {};
        void* del_inst = nullptr;
        const TP_PlayStatus rc = vt.create(&dspec, &del_inst, err_buf, sizeof(err_buf));
        if (rc != TP_PLAY_OK || !del_inst) {
            return set_error(
                rc == TP_PLAY_OK ? TP_PLAY_ERR_RUNTIME : rc,
                err_buf[0] != '\0' ? std::string(err_buf) : ("delegate create failed: " + delegate_name));
        }
        handle->delegate_vtable = vt;
        handle->delegate_instance = del_inst;
        handle->constants_bound = true;

        handle->info.format_version = 1;
        handle->info.flags = hdr.flags;
        handle->info.page_alignment = hdr.page_alignment;
        handle->info.total_file_size = hdr.total_file_size;
        handle->info.device_type = is_npu ? 2 : (is_cuda ? 1 : 0);
        handle->info.device_index = requested_dev_idx;
        handle->info.zero_copy_mmap = is_mmap ? 1 : 0;
        handle->info.num_inputs = static_cast<int32_t>(handle->input_slots.size());
        handle->info.num_outputs = static_cast<int32_t>(handle->output_slots.size());
        handle->info.num_constants = 0;
        handle->info.num_triton_kernels = 0;
        copy_str_field(handle->info.target_id, sizeof(handle->info.target_id), target_id_str);
        copy_str_field(handle->info.model_name, sizeof(handle->info.model_name), chosen_model);

        *out_handle = handle.release();
        return TP_PLAY_OK;
    }

    int32_t num_triton = 0;
    BuiltinKernelEntry builtin_entry{};
    bool used_builtin = false;
#if defined(__ANDROID__)
    // Android API 29+ enforces W^X SELinux rules preventing dlopen from app cache;
    // prefer a matching pre-linked built-in kernel whenever available.
    if (!builtin_name.empty() && lookup_builtin_kernel(builtin_name, builtin_entry)) {
        handle->set_constants_fn = builtin_entry.set_constants;
        handle->entry_fn = builtin_entry.entry;
        used_builtin = true;
    }
#endif
    if (!used_builtin && (!so_digest_v || !so_digest_v->is_string() || so_digest_v->as_string().empty())) {
        if (lookup_builtin_kernel(builtin_name, builtin_entry)) {
            handle->set_constants_fn = builtin_entry.set_constants;
            handle->entry_fn = builtin_entry.entry;
            used_builtin = true;
        } else {
            return set_error(TP_PLAY_ERR_NO_TARGET, "builtin_kernel not registered: " + builtin_name);
        }
    }

    if (!used_builtin) {
        // Unpack only model.so and any CUDA .cubin kernels (never weights.bin!)
        handle->workdir = make_temp_workdir();
        if (handle->workdir.empty()) {
            return set_error(TP_PLAY_ERR_IO, "mkdtemp failed for .play runtime staging");
        }

        size_t so_off = 0, so_sz = 0;
        if (!lookup_blob_span(*blobs_obj, so_digest_v->as_string(), total_size, so_off, so_sz, span_err)) {
            return set_error(TP_PLAY_ERR_FORMAT, span_err);
        }
        const std::string so_path = handle->workdir + "/model.so";
        if (!write_bytes_to_file(so_path, base + so_off, so_sz)) {
            return set_error(TP_PLAY_ERR_IO, "failed to stage model.so");
        }

        std::string kernels_dir;
        if (const auto* kernels_v = best_target->get("kernels")) {
            if (const auto* kobj = kernels_v->as_object(); kobj && !kobj->empty()) {
                kernels_dir = handle->workdir + "/kernels";
                std::error_code ec;
                std::filesystem::create_directories(kernels_dir, ec);
                if (ec) {
                    return set_error(TP_PLAY_ERR_IO, "failed to create kernels directory");
                }
                for (const auto& [kname, kdigest_v] : *kobj) {
                    size_t koff = 0, ksz = 0;
                    if (!lookup_blob_span(*blobs_obj, kdigest_v.as_string(), total_size, koff, ksz, span_err)) {
                        return set_error(TP_PLAY_ERR_FORMAT, span_err);
                    }
                    if (!write_bytes_to_file(kernels_dir + "/" + kname, base + koff, ksz)) {
                        return set_error(TP_PLAY_ERR_IO, "failed to stage cubin: " + kname);
                    }
                    ++num_triton;
                }
            }
        }

        handle->so_handle = play_dlopen(so_path.c_str());
        if (!handle->so_handle) {
            if (!builtin_name.empty() && lookup_builtin_kernel(builtin_name, builtin_entry)) {
                handle->set_constants_fn = builtin_entry.set_constants;
                handle->entry_fn = builtin_entry.entry;
                used_builtin = true;
            } else {
                return set_error(TP_PLAY_ERR_RUNTIME, "dlopen(model.so) failed: " + play_dlerror());
            }
        }

        if (!used_builtin) {
            handle->entry_fn = reinterpret_cast<TP_PlayHandle_::EntryFn>(play_dlsym(handle->so_handle, "aoti_entry"));
            handle->entry_stream_fn = reinterpret_cast<TP_PlayHandle_::EntryStreamFn>(
                play_dlsym(handle->so_handle, "aoti_entry_on_stream"));
            handle->set_constants_fn = reinterpret_cast<TP_PlayHandle_::SetConstantsFn>(
                play_dlsym(handle->so_handle, "aoti_set_constants"));
            handle->query_output_shape_fn = reinterpret_cast<TP_PlayHandle_::QueryOutputShapeFn>(
                play_dlsym(handle->so_handle, "aoti_query_output_shape"));
            auto set_device_fn = reinterpret_cast<TP_PlayHandle_::SetDeviceFn>(
                play_dlsym(handle->so_handle, "aoti_set_device"));
            auto set_kernels_dir_fn = reinterpret_cast<TP_PlayHandle_::SetKernelsDirFn>(
                play_dlsym(handle->so_handle, "aoti_set_kernels_dir"));

            if (!handle->entry_fn && !handle->entry_stream_fn) {
                return set_error(TP_PLAY_ERR_RUNTIME, "model.so missing aoti_entry symbol");
            }
            if (is_cuda && set_device_fn) {
                set_device_fn(requested_dev_idx);
            }
            if (!kernels_dir.empty() && set_kernels_dir_fn) {
                set_kernels_dir_fn(kernels_dir.c_str());
            }
        }
    }

    // Collect slot metadata and bind weights directly from .play buffer
    size_t weights_off = 0, weights_sz = 0;
    bool has_weights_blob = false;
    if (const auto* wb = best_target->get("weights_blob"); wb && wb->is_string() && !wb->as_string().empty()) {
        if (!lookup_blob_span(*blobs_obj, wb->as_string(), total_size, weights_off, weights_sz, span_err)) {
            return set_error(TP_PLAY_ERR_FORMAT, span_err);
        }
        has_weights_blob = true;
    }

    int32_t num_constants = 0;
    if (const auto* slots_v = target_meta.get("slots")) {
        if (const auto* slots_arr = slots_v->as_array()) {
            for (const auto& s : *slots_arr) {
                TP_PlaySlotInfo slot = parse_slot_info(s);
                if (slot.role == TP_PLAY_ROLE_INPUT) {
                    handle->input_slots.push_back(slot);
                } else if (slot.role == TP_PLAY_ROLE_OUTPUT) {
                    handle->output_slots.push_back(slot);
                } else if (slot.role == TP_PLAY_ROLE_CONSTANT) {
                    ++num_constants;
                    if (is_external_weights || !has_weights_blob) {
                        continue;
                    }
                    const int64_t rel_off = s.get("offset") ? s.get("offset")->as_int(0) : 0;
                    const int64_t nbytes = s.get("nbytes") ? s.get("nbytes")->as_int(0) : 0;
                    if (nbytes > 0 && static_cast<size_t>(rel_off + nbytes) > weights_sz) {
                        return set_error(TP_PLAY_ERR_FORMAT, "constant offset exceeds weights_blob size");
                    }
                    const uint8_t* src_ptr = base + weights_off + rel_off;
                    if (slot.device == 1) {
                        auto& api = cuda_dyn();
                        api.init();
                        if (!api.cudaMalloc || !api.cudaMemcpy) {
                            return set_error(TP_PLAY_ERR_RUNTIME, "CUDA runtime symbols unavailable for constant upload");
                        }
                        if (api.cudaSetDevice) {
                            api.cudaSetDevice(requested_dev_idx);
                        }
                        void* dev_ptr = nullptr;
                        const size_t req = nbytes > 0 ? static_cast<size_t>(nbytes) : 64u;
                        if (api.cudaMalloc(&dev_ptr, req) != 0) {
                            return set_error(TP_PLAY_ERR_OOM, "cudaMalloc failed for .play constant");
                        }
                        handle->cuda_constant_allocs.push_back(dev_ptr);
                        if (nbytes > 0) {
                            constexpr int kHostToDevice = 1;
                            if (api.cudaMemcpy(dev_ptr, src_ptr, static_cast<size_t>(nbytes), kHostToDevice) != 0) {
                                return set_error(TP_PLAY_ERR_RUNTIME, "cudaMemcpy H2D failed for .play constant");
                            }
                        }
                        handle->active_constant_ptrs.push_back(dev_ptr);
                    } else {
                        // Direct zero-copy pointer into the 4KB-aligned .play image.
                        handle->active_constant_ptrs.push_back(src_ptr);
                    }
                }
            }
        }
    }

    if (num_constants == 0) {
        handle->constants_bound = true;
    } else if (!is_external_weights && has_weights_blob) {
        if (!handle->set_constants_fn) {
            return set_error(TP_PLAY_ERR_RUNTIME, "model.so missing aoti_set_constants symbol");
        }
        if (handle->set_constants_fn(handle->active_constant_ptrs.data()) != 0) {
            return set_error(TP_PLAY_ERR_RUNTIME, "aoti_set_constants failed");
        }
        handle->constants_bound = true;
    }

    handle->info.format_version = 1;
    handle->info.flags = hdr.flags;
    handle->info.page_alignment = hdr.page_alignment;
    handle->info.total_file_size = hdr.total_file_size;
    handle->info.device_type = is_cuda ? 1 : 0;
    handle->info.device_index = is_cuda ? requested_dev_idx : -1;
    handle->info.zero_copy_mmap = (!is_cuda && has_weights_blob && is_mmap) ? 1 : 0;
    handle->info.num_inputs = static_cast<int32_t>(handle->input_slots.size());
    handle->info.num_outputs = static_cast<int32_t>(handle->output_slots.size());
    handle->info.num_constants = num_constants;
    handle->info.num_triton_kernels = num_triton;
    copy_str_field(
        handle->info.target_id,
        sizeof(handle->info.target_id),
        best_target->get("id") ? best_target->get("id")->as_string() : "");
    copy_str_field(handle->info.model_name, sizeof(handle->info.model_name), chosen_model);

    *out_handle = handle.release();
    return TP_PLAY_OK;
}

}  // namespace

// ---------------------------------------------------------------------------
// C11 API implementation
// ---------------------------------------------------------------------------

extern "C" {

TP_PLAY_API TP_PlayStatus tp_play_abi_version(uint32_t* out_major, uint32_t* out_minor) {
    if (!out_major || !out_minor) {
        return set_error(TP_PLAY_ERR_INVALID_ARG, "out_major and out_minor must be non-null");
    }
    *out_major = TP_PLAY_ABI_VERSION_MAJOR;
    *out_minor = TP_PLAY_ABI_VERSION_MINOR;
    clear_error();
    return TP_PLAY_OK;
}

TP_PLAY_API const char* tp_play_last_error(void) {
    return g_last_error.c_str();
}

TP_PLAY_API TP_PlayStatus tp_play_open(
    const char* path,
    const TP_PlayOpenOptions* opts,
    TP_PlayHandle* out_handle) {
    try {
        clear_error();
        if (!path || !out_handle) {
            return set_error(TP_PLAY_ERR_INVALID_ARG, "path and out_handle must be non-null");
        }
        *out_handle = nullptr;

        auto handle = std::make_unique<TP_PlayHandle_>();
#ifdef _WIN32
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in.is_open()) {
            return set_error(TP_PLAY_ERR_IO, std::string("failed to open .play file: ") + path);
        }
        const auto file_size = in.tellg();
        if (file_size < static_cast<std::streampos>(sizeof(PlayDiskHeader))) {
            return set_error(TP_PLAY_ERR_FORMAT, ".play file is missing or smaller than 64-byte header");
        }
        handle->owned_buffer.resize(static_cast<size_t>(file_size));
        in.seekg(0, std::ios::beg);
        if (!in.read(reinterpret_cast<char*>(handle->owned_buffer.data()), file_size)) {
            return set_error(TP_PLAY_ERR_IO, std::string("failed to read .play file: ") + path);
        }
        const uint8_t* base = handle->owned_buffer.data();
        const size_t total_size = handle->owned_buffer.size();
        return open_play_from_buffer(
            std::move(handle), base, total_size, /*is_mmap=*/false, opts, out_handle);
#else
        handle->fd = open(path, O_RDONLY);
        if (handle->fd < 0) {
            return set_error(TP_PLAY_ERR_IO, std::string("failed to open .play file: ") + path);
        }

        struct stat st{};
        if (fstat(handle->fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(PlayDiskHeader))) {
            return set_error(TP_PLAY_ERR_FORMAT, ".play file is missing or smaller than 64-byte header");
        }
        handle->mmap_size = static_cast<size_t>(st.st_size);
        handle->mmap_base = mmap(nullptr, handle->mmap_size, PROT_READ, MAP_PRIVATE, handle->fd, 0);
        if (handle->mmap_base == MAP_FAILED) {
            return set_error(TP_PLAY_ERR_IO, "mmap failed for .play file");
        }

        const auto* base = static_cast<const uint8_t*>(handle->mmap_base);
        const size_t total_size = handle->mmap_size;
        return open_play_from_buffer(
            std::move(handle), base, total_size, /*is_mmap=*/true, opts, out_handle);
#endif
    } catch (const std::exception& ex) {
        return set_error(TP_PLAY_ERR_RUNTIME, ex.what());
    } catch (...) {
        return set_error(TP_PLAY_ERR_RUNTIME, "unknown C++ exception in tp_play_open");
    }
}

TP_PLAY_API TP_PlayStatus tp_play_open_from_memory(
    const void* data,
    size_t size,
    const TP_PlayOpenOptions* opts,
    TP_PlayHandle* out_handle) {
    try {
        clear_error();
        if (!data || !out_handle) {
            return set_error(TP_PLAY_ERR_INVALID_ARG, "data and out_handle must be non-null");
        }
        *out_handle = nullptr;
        if (size < sizeof(PlayDiskHeader)) {
            return set_error(TP_PLAY_ERR_FORMAT, ".play buffer is smaller than 64-byte header");
        }

        auto handle = std::make_unique<TP_PlayHandle_>();
        handle->owned_buffer.resize(size);
        std::memcpy(handle->owned_buffer.data(), data, size);
        const uint8_t* base = handle->owned_buffer.data();
        return open_play_from_buffer(
            std::move(handle), base, size, /*is_mmap=*/false, opts, out_handle);
    } catch (const std::bad_alloc&) {
        return set_error(TP_PLAY_ERR_OOM, "failed to allocate memory copy for .play image");
    } catch (const std::exception& ex) {
        return set_error(TP_PLAY_ERR_RUNTIME, ex.what());
    } catch (...) {
        return set_error(TP_PLAY_ERR_RUNTIME, "unknown C++ exception in tp_play_open_from_memory");
    }
}

TP_PLAY_API TP_PlayStatus tp_play_get_info(TP_PlayHandle handle, TP_PlayInfo* out_info) {
    if (!handle || !out_info) {
        return set_error(TP_PLAY_ERR_INVALID_ARG, "handle and out_info must be non-null");
    }
    *out_info = handle->info;
    clear_error();
    return TP_PLAY_OK;
}

TP_PLAY_API TP_PlayStatus tp_play_get_input_slot(
    TP_PlayHandle handle, int32_t index, TP_PlaySlotInfo* out_slot) {
    if (!handle || !out_slot) {
        return set_error(TP_PLAY_ERR_INVALID_ARG, "handle and out_slot must be non-null");
    }
    if (index < 0 || static_cast<size_t>(index) >= handle->input_slots.size()) {
        return set_error(TP_PLAY_ERR_INDEX, "input slot index out of range");
    }
    *out_slot = handle->input_slots[static_cast<size_t>(index)];
    clear_error();
    return TP_PLAY_OK;
}

TP_PLAY_API TP_PlayStatus tp_play_get_output_slot(
    TP_PlayHandle handle, int32_t index, TP_PlaySlotInfo* out_slot) {
    if (!handle || !out_slot) {
        return set_error(TP_PLAY_ERR_INVALID_ARG, "handle and out_slot must be non-null");
    }
    if (index < 0 || static_cast<size_t>(index) >= handle->output_slots.size()) {
        return set_error(TP_PLAY_ERR_INDEX, "output slot index out of range");
    }
    *out_slot = handle->output_slots[static_cast<size_t>(index)];
    clear_error();
    return TP_PLAY_OK;
}

TP_PLAY_API TP_PlayStatus tp_play_get_num_sizevars(
    TP_PlayHandle handle, int32_t* out_num_sizevars) {
    if (!handle || !out_num_sizevars) {
        return set_error(TP_PLAY_ERR_INVALID_ARG, "handle and out_num_sizevars must be non-null");
    }
    *out_num_sizevars = static_cast<int32_t>(handle->sizevar_names.size());
    clear_error();
    return TP_PLAY_OK;
}

TP_PLAY_API TP_PlayStatus tp_play_get_sizevar_name(
    TP_PlayHandle handle, int32_t index, const char** out_name) {
    if (!handle || !out_name) {
        return set_error(TP_PLAY_ERR_INVALID_ARG, "handle and out_name must be non-null");
    }
    if (index < 0 || static_cast<size_t>(index) >= handle->sizevar_names.size()) {
        return set_error(TP_PLAY_ERR_INDEX, "sizevar index out of range");
    }
    *out_name = handle->sizevar_names[static_cast<size_t>(index)].c_str();
    clear_error();
    return TP_PLAY_OK;
}

TP_PLAY_API TP_PlayStatus tp_play_query_output_slot(
    TP_PlayHandle handle,
    int32_t index,
    const int64_t* sizevars,
    TP_PlaySlotInfo* out_slot) {
    if (!handle || !out_slot) {
        return set_error(TP_PLAY_ERR_INVALID_ARG, "handle and out_slot must be non-null");
    }
    if (index < 0 || static_cast<size_t>(index) >= handle->output_slots.size()) {
        return set_error(TP_PLAY_ERR_INDEX, "output slot index out of range");
    }
    if (!handle->sizevar_names.empty() && !sizevars) {
        return set_error(
            TP_PLAY_ERR_INVALID_ARG,
            "sizevars must be non-null when querying dynamic-shape outputs");
    }
    TP_PlaySlotInfo slot = handle->output_slots[static_cast<size_t>(index)];
    if (handle->query_output_shape_fn) {
        std::vector<int64_t> sizes_buf(
            static_cast<size_t>(std::max<int32_t>(slot.dim, TP_PLAY_MAX_RANK)), 0);
        std::vector<int64_t> strides_buf(
            static_cast<size_t>(std::max<int32_t>(slot.dim, TP_PLAY_MAX_RANK)), 0);
        int64_t nbytes = 0;
        std::vector<long> sv_narrow;
        const long* sv = nullptr;
        if (sizevars) {
            if constexpr (sizeof(long) == sizeof(int64_t)) {
                sv = reinterpret_cast<const long*>(sizevars);
            } else {
                sv_narrow.resize(handle->sizevar_names.size());
                for (size_t i = 0; i < sv_narrow.size(); ++i) {
                    sv_narrow[i] = static_cast<long>(sizevars[i]);
                }
                sv = sv_narrow.data();
            }
        }
        const int rc = handle->query_output_shape_fn(
            index, sv, sizes_buf.data(), strides_buf.data(), &nbytes);
        if (rc != 0) {
            return set_error(
                TP_PLAY_ERR_RUNTIME,
                "aoti_query_output_shape returned status " + std::to_string(rc));
        }
        const int32_t copy_dims = std::min<int32_t>(slot.dim, TP_PLAY_MAX_RANK);
        for (int32_t d = 0; d < copy_dims; ++d) {
            slot.sizes[d] = sizes_buf[static_cast<size_t>(d)];
            slot.strides[d] = strides_buf[static_cast<size_t>(d)];
        }
        slot.nbytes = nbytes;
    } else if (!handle->sizevar_names.empty()) {
        return set_error(
            TP_PLAY_ERR_RUNTIME,
            "loaded model has no aoti_query_output_shape symbol for dynamic shapes");
    }
    *out_slot = slot;
    clear_error();
    return TP_PLAY_OK;
}

TP_PLAY_API TP_PlayStatus tp_play_set_constants(
    TP_PlayHandle handle, const void* const* constants, int32_t num_constants) {
    if (!handle || (num_constants > 0 && !constants)) {
        return set_error(TP_PLAY_ERR_INVALID_ARG, "invalid arguments to tp_play_set_constants");
    }
    if (num_constants != handle->info.num_constants) {
        return set_error(TP_PLAY_ERR_INVALID_ARG, "constant count mismatch in tp_play_set_constants");
    }
    if (num_constants == 0) {
        clear_error();
        return TP_PLAY_OK;
    }
    if (!handle->set_constants_fn) {
        return set_error(TP_PLAY_ERR_RUNTIME, "loaded model has no aoti_set_constants symbol");
    }
    std::lock_guard<std::mutex> lock(handle->run_mutex);
    handle->active_constant_ptrs.assign(constants, constants + num_constants);
    if (handle->set_constants_fn(handle->active_constant_ptrs.data()) != 0) {
        return set_error(TP_PLAY_ERR_RUNTIME, "aoti_set_constants failed");
    }
    handle->constants_bound = true;
    clear_error();
    return TP_PLAY_OK;
}

TP_PLAY_API TP_PlayStatus tp_play_run(
    TP_PlayHandle handle,
    const void* const* inputs,
    void* const* outputs,
    const int64_t* sizevars,
    void* stream) {
    if (!handle) {
        return set_error(TP_PLAY_ERR_INVALID_ARG, "handle must be non-null");
    }
    if (handle->info.num_inputs > 0 && !inputs) {
        return set_error(TP_PLAY_ERR_INVALID_ARG, "inputs must be non-null");
    }
    if (handle->info.num_outputs > 0 && !outputs) {
        return set_error(TP_PLAY_ERR_INVALID_ARG, "outputs must be non-null");
    }
    if (!handle->sizevar_names.empty() && !sizevars) {
        return set_error(
            TP_PLAY_ERR_INVALID_ARG,
            "sizevars must be non-null for dynamic-shape models");
    }
    std::lock_guard<std::mutex> lock(handle->run_mutex);
    if (handle->delegate_instance && handle->delegate_vtable.run) {
        char err_buf[512] = {};
        const TP_PlayStatus drc = handle->delegate_vtable.run(
            handle->delegate_instance,
            inputs,
            handle->info.num_inputs,
            outputs,
            handle->info.num_outputs,
            stream,
            err_buf,
            sizeof(err_buf));
        if (drc != TP_PLAY_OK) {
            return set_error(
                drc,
                err_buf[0] != '\0' ? std::string(err_buf) : "hardware delegate run failed");
        }
        clear_error();
        return TP_PLAY_OK;
    }
    if (handle->info.num_constants > 0 && !handle->constants_bound) {
        return set_error(
            TP_PLAY_ERR_RUNTIME,
            "external_weights model requires tp_play_set_constants before tp_play_run");
    }
    std::vector<long> sv_narrow;
    const long* sv = nullptr;
    if (sizevars) {
        if constexpr (sizeof(long) == sizeof(int64_t)) {
            sv = reinterpret_cast<const long*>(sizevars);
        } else {
            sv_narrow.resize(handle->sizevar_names.size());
            for (size_t i = 0; i < sv_narrow.size(); ++i) {
                sv_narrow[i] = static_cast<long>(sizevars[i]);
            }
            sv = sv_narrow.data();
        }
    }
    int rc = 0;
    if (handle->entry_stream_fn) {
        rc = handle->entry_stream_fn(inputs, outputs, sv, stream);
    } else {
        rc = handle->entry_fn(inputs, outputs, sv);
    }
    if (rc != 0) {
        return set_error(TP_PLAY_ERR_RUNTIME, "native aoti_entry returned status " + std::to_string(rc));
    }
    clear_error();
    return TP_PLAY_OK;
}

TP_PLAY_API TP_PlayStatus tp_play_register_builtin_kernel(
    const char* name,
    TP_PlayBuiltinSetConstantsFn set_constants,
    TP_PlayBuiltinEntryFn entry) {
    if (!name || name[0] == '\0' || !entry) {
        return set_error(TP_PLAY_ERR_INVALID_ARG, "builtin kernel name and entry must be non-null");
    }
    std::lock_guard<std::mutex> lock(builtin_kernel_mutex());
    builtin_kernel_map()[std::string(name)] = BuiltinKernelEntry{set_constants, entry};
    clear_error();
    return TP_PLAY_OK;
}

TP_PLAY_API TP_PlayStatus tp_play_register_delegate(const TP_PlayDelegateVTable* vtable) {
    if (!vtable || vtable->struct_size < sizeof(TP_PlayDelegateVTable) ||
        !vtable->name || vtable->name[0] == '\0' ||
        !vtable->probe || !vtable->create || !vtable->run || !vtable->destroy) {
        return set_error(
            TP_PLAY_ERR_INVALID_ARG,
            "invalid TP_PlayDelegateVTable (struct_size, name, probe, create, run, destroy required)");
    }
    std::lock_guard<std::mutex> lock(delegate_registry_mutex());
    auto& reg = delegate_registry_map();
    RegisteredDelegate entry;
    entry.name_storage = vtable->name;
    entry.vtable = *vtable;
    entry.vtable.name = entry.name_storage.c_str();
    reg[entry.name_storage] = std::move(entry);
    clear_error();
    return TP_PLAY_OK;
}

TP_PLAY_API TP_PlayStatus tp_play_probe_delegate(
    const char* name,
    int32_t device_index,
    int32_t* out_available,
    char* out_arch,
    size_t out_arch_cap) {
    if (!name || name[0] == '\0' || !out_available) {
        return set_error(TP_PLAY_ERR_INVALID_ARG, "name and out_available must be non-null");
    }
    *out_available = 0;
    if (out_arch && out_arch_cap > 0) {
        out_arch[0] = '\0';
    }
    TP_PlayDelegateVTable vt{};
    if (!lookup_delegate(std::string(name), vt) || !vt.probe) {
        clear_error();
        return TP_PLAY_OK;
    }
    const int avail = vt.probe(device_index, out_arch, out_arch_cap);
    *out_available = avail ? 1 : 0;
    clear_error();
    return TP_PLAY_OK;
}

TP_PLAY_API void tp_play_close(TP_PlayHandle handle) {
    delete handle;
}

}  // extern "C"
