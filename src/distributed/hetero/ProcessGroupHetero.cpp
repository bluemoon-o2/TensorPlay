#include "hetero/ProcessGroupHetero.h"

#include "Allocator.h"
#include "DType.h"
#include "DataPtr.h"
#include "Exception.h"
#include "PrivateUse1Hooks.h"
#include "Storage.h"
#include "store/PrefixStore.h"

#ifdef TP_USE_TB
#include "tb/ProcessGroupTB.h"
#elif defined(USE_P10D_GLOO)
#include "gloo/ProcessGroupGloo.h"
#endif

#ifdef USE_MPS
#include "backend/mps/MPSStream.h"
#endif

#ifdef USE_VULKAN
#include "VulkanRuntime.h"
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if !defined(_WIN32)
#include <dlfcn.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace tensorplay {
namespace distributed {
namespace {

constexpr uint32_t kP2PWireMagic = 0x48545031u;        // "HTP1"
constexpr uint32_t kBroadcastWireMagic = 0x48544243u;  // "HTBC"
constexpr uint32_t kKvWireMagic = 0x48544B56u;         // "HTKV"

// Disjoint non-negative internal tag namespaces (bit 31 is always 0 so both
// ProcessGroupTB and ProcessGroupGloo accept every tag cleanly).
constexpr uint32_t kTagMaskUser = 0x0FFFFFFFu;
constexpr uint32_t kTagP2PMetaBase = 0x10000000u;
constexpr uint32_t kTagP2PDataBase = 0x20000000u;
constexpr uint32_t kTagKvMetaBase = 0x30000000u;
constexpr uint32_t kTagKvDataBase = 0x40000000u;
constexpr uint32_t kTagProbe = 0x50000001u;

constexpr size_t kMinChunkBytes = 4 * 1024;
constexpr size_t kMaxChunkBytes = 64 * 1024 * 1024;
constexpr size_t kProbePayloadBytes = 16 * 1024;
constexpr size_t kStagingRingSlots = 3;

// ---------------------------------------------------------------------------
// Endian-independent wire serialization (little-endian on the wire)
// ---------------------------------------------------------------------------

inline void storeLE16(uint8_t* dst, uint16_t v) noexcept {
  dst[0] = static_cast<uint8_t>(v & 0xFFu);
  dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline uint16_t loadLE16(const uint8_t* src) noexcept {
  return static_cast<uint16_t>(
      static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8));
}

inline void storeLE32(uint8_t* dst, uint32_t v) noexcept {
  dst[0] = static_cast<uint8_t>(v & 0xFFu);
  dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline uint32_t loadLE32(const uint8_t* src) noexcept {
  return static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8) |
      (static_cast<uint32_t>(src[2]) << 16) |
      (static_cast<uint32_t>(src[3]) << 24);
}

inline void storeLE64(uint8_t* dst, uint64_t v) noexcept {
  for (int i = 0; i < 8; ++i) {
    dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
  }
}

inline uint64_t loadLE64(const uint8_t* src) noexcept {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(src[i]) << (i * 8);
  }
  return v;
}

inline void storeLEFloat(uint8_t* dst, float f) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  storeLE32(dst, bits);
}

inline float loadLEFloat(const uint8_t* src) noexcept {
  const uint32_t bits = loadLE32(src);
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline void storeLEDouble(uint8_t* dst, double d) noexcept {
  uint64_t bits = 0;
  std::memcpy(&bits, &d, sizeof(bits));
  storeLE64(dst, bits);
}

inline double loadLEDouble(const uint8_t* src) noexcept {
  const uint64_t bits = loadLE64(src);
  double d = 0.0;
  std::memcpy(&d, &bits, sizeof(d));
  return d;
}

struct WireTensorMeta {
  uint32_t magic{0};
  HeteroWireCodec codec{HeteroWireCodec::NONE};
  DType dtype{DType::Float32};
  uint16_t flags{0};
  uint32_t num_chunks{0};
  uint32_t chunk_elems{0};
  uint64_t total_elems{0};
};

constexpr size_t kWireTensorMetaBytes = 24;

inline void encodeWireTensorMeta(
    const WireTensorMeta& m,
    uint8_t out[kWireTensorMetaBytes]) noexcept {
  storeLE32(out + 0, m.magic);
  out[4] = static_cast<uint8_t>(m.codec);
  out[5] = static_cast<uint8_t>(m.dtype);
  storeLE16(out + 6, m.flags);
  storeLE32(out + 8, m.num_chunks);
  storeLE32(out + 12, m.chunk_elems);
  storeLE64(out + 16, m.total_elems);
}

inline WireTensorMeta decodeWireTensorMeta(
    const uint8_t in[kWireTensorMetaBytes]) noexcept {
  WireTensorMeta m;
  m.magic = loadLE32(in + 0);
  m.codec = static_cast<HeteroWireCodec>(in[4]);
  m.dtype = static_cast<DType>(static_cast<int8_t>(in[5]));
  m.flags = loadLE16(in + 6);
  m.num_chunks = loadLE32(in + 8);
  m.chunk_elems = loadLE32(in + 12);
  m.total_elems = loadLE64(in + 16);
  return m;
}

struct WireKvMeta {
  uint32_t magic{kKvWireMagic};
  HeteroWireCodec codec{HeteroWireCodec::NONE};
  DType k_dtype{DType::Float16};
  DType v_dtype{DType::Float16};
  uint8_t reserved{0};
  uint32_t chunk_elems{0};
  uint32_t k_chunks{0};
  uint32_t v_chunks{0};
  uint32_t reserved2{0};
  uint64_t k_numel{0};
  uint64_t v_numel{0};
};

constexpr size_t kWireKvMetaBytes = 40;

inline void encodeWireKvMeta(
    const WireKvMeta& m,
    uint8_t out[kWireKvMetaBytes]) noexcept {
  storeLE32(out + 0, m.magic);
  out[4] = static_cast<uint8_t>(m.codec);
  out[5] = static_cast<uint8_t>(m.k_dtype);
  out[6] = static_cast<uint8_t>(m.v_dtype);
  out[7] = m.reserved;
  storeLE32(out + 8, m.chunk_elems);
  storeLE32(out + 12, m.k_chunks);
  storeLE32(out + 16, m.v_chunks);
  storeLE32(out + 20, m.reserved2);
  storeLE64(out + 24, m.k_numel);
  storeLE64(out + 32, m.v_numel);
}

inline WireKvMeta decodeWireKvMeta(const uint8_t in[kWireKvMetaBytes]) noexcept {
  WireKvMeta m;
  m.magic = loadLE32(in + 0);
  m.codec = static_cast<HeteroWireCodec>(in[4]);
  m.k_dtype = static_cast<DType>(static_cast<int8_t>(in[5]));
  m.v_dtype = static_cast<DType>(static_cast<int8_t>(in[6]));
  m.reserved = in[7];
  m.chunk_elems = loadLE32(in + 8);
  m.k_chunks = loadLE32(in + 12);
  m.v_chunks = loadLE32(in + 16);
  m.reserved2 = loadLE32(in + 20);
  m.k_numel = loadLE64(in + 24);
  m.v_numel = loadLE64(in + 32);
  return m;
}

inline int makeP2PMetaTag(int user_tag) noexcept {
  return static_cast<int>(
      kTagP2PMetaBase | (static_cast<uint32_t>(user_tag) & kTagMaskUser));
}

inline int makeP2PDataTag(int user_tag) noexcept {
  return static_cast<int>(
      kTagP2PDataBase | (static_cast<uint32_t>(user_tag) & kTagMaskUser));
}

inline int makeKvMetaTag(int user_tag) noexcept {
  return static_cast<int>(
      kTagKvMetaBase | (static_cast<uint32_t>(user_tag) & kTagMaskUser));
}

inline int makeKvDataTag(int user_tag) noexcept {
  return static_cast<int>(
      kTagKvDataBase | (static_cast<uint32_t>(user_tag) & kTagMaskUser));
}

inline bool isConcreteWireCodec(HeteroWireCodec codec) noexcept {
  return codec == HeteroWireCodec::NONE ||
      codec == HeteroWireCodec::INT8_BLOCK ||
      codec == HeteroWireCodec::FP8_E4M3;
}

inline void validateWireChunkLayout(
    HeteroWireCodec codec,
    size_t numel,
    uint32_t chunk_elems,
    uint32_t num_chunks,
    const char* op_name) {
  if (!isConcreteWireCodec(codec)) {
    TP_THROW(
        RuntimeError,
        "ProcessGroupHetero::",
        op_name,
        ": invalid wire codec id ",
        static_cast<int>(codec));
  }
  if (numel == 0) {
    if (num_chunks != 0) {
      TP_THROW(
          RuntimeError,
          "ProcessGroupHetero::",
          op_name,
          ": non-zero chunk count for empty tensor");
    }
    return;
  }
  if (chunk_elems == 0) {
    TP_THROW(
        RuntimeError,
        "ProcessGroupHetero::",
        op_name,
        ": wire header has zero chunk_elems for non-empty tensor");
  }
  const uint64_t expected_chunks =
      (static_cast<uint64_t>(numel) + chunk_elems - 1) / chunk_elems;
  if (static_cast<uint64_t>(num_chunks) != expected_chunks) {
    TP_THROW(
        RuntimeError,
        "ProcessGroupHetero::",
        op_name,
        ": wire header chunk count mismatch (expected ",
        expected_chunks,
        ", got ",
        num_chunks,
        ")");
  }
}

// ---------------------------------------------------------------------------
// Zero-copy host tensor wrapping & device classification
// ---------------------------------------------------------------------------

inline bool isDirectHostAccessible(const Device& dev) noexcept {
  if (dev.is_cpu() || dev.is_mps()) {
    return true;
  }
  if (const auto* adapter = getHeteroDeviceAdapterForDevice(dev)) {
    return (adapter->capabilities & kHeteroDevCapUnifiedHostAccessible) != 0;
  }
  return false;
}

inline size_t tensorByteSize(const Tensor& t) {
  if (!t.defined()) {
    return 0;
  }
  return static_cast<size_t>(t.numel()) * elementSize(t.dtype());
}

inline Tensor wrapHostBuffer(void* ptr, int64_t numel, DType dtype) {
  const size_t nbytes = static_cast<size_t>(numel) * elementSize(dtype);
  DataPtr dp(ptr, &deleteNothing, Device(DeviceType::CPU));
  Storage storage(std::move(dp), nbytes, nullptr, false);
  return Tensor(std::move(storage), std::vector<int64_t>{numel}, dtype);
}

inline Tensor wrapHostBytes(void* ptr, size_t nbytes) {
  return wrapHostBuffer(ptr, static_cast<int64_t>(nbytes), DType::UInt8);
}

inline void deleteAlignedHost(void* ptr) {
#if defined(_WIN32)
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

DataPtr allocateAlignedHost(size_t nbytes) {
  const size_t sz = std::max<size_t>(64, (nbytes + 63u) & ~size_t(63));
  void* ptr = nullptr;
#if defined(_WIN32)
  ptr = _aligned_malloc(sz, 64);
  if (!ptr) {
    TP_THROW(RuntimeError, "ProcessGroupHetero: aligned host allocation failed");
  }
#else
  if (::posix_memalign(&ptr, 64, sz) != 0 || !ptr) {
    TP_THROW(RuntimeError, "ProcessGroupHetero: aligned host allocation failed");
  }
#endif
  return DataPtr(ptr, &deleteAlignedHost, Device(DeviceType::CPU));
}

// ---------------------------------------------------------------------------
// MPS timeline fence + calling-thread stream synchronization
// ---------------------------------------------------------------------------

struct MpsStreamFence {
#ifdef USE_MPS
  tensorplay::mps::MPSStream* stream{nullptr};
  uint64_t fence{0};
#endif
};

inline MpsStreamFence captureMpsFence(const Tensor& t) {
  MpsStreamFence sf;
#ifdef USE_MPS
  if (t.defined() && t.device().is_mps()) {
    auto* stream = tensorplay::mps::getCurrentMPSStream();
    if (stream && stream->hasPendingWork()) {
      sf.stream = stream;
      sf.fence = stream->signalFence();
    }
  }
#else
  (void)t;
#endif
  return sf;
}

inline MpsStreamFence captureMpsFenceList(const std::vector<Tensor>& tensors) {
  MpsStreamFence sf;
#ifdef USE_MPS
  for (const auto& t : tensors) {
    if (t.defined() && t.device().is_mps()) {
      auto* stream = tensorplay::mps::getCurrentMPSStream();
      if (stream && stream->hasPendingWork()) {
        sf.stream = stream;
        sf.fence = stream->signalFence();
      }
      break;
    }
  }
#else
  (void)tensors;
#endif
  return sf;
}

inline void waitMpsFence(const MpsStreamFence& sf) {
#ifdef USE_MPS
  if (sf.stream && sf.fence > 0) {
    sf.stream->waitForFenceValue(sf.fence);
  }
#else
  (void)sf;
#endif
}

// Ensures any work previously enqueued on the calling thread's active device
// stream has completed before a background staging worker touches `t`.
inline void syncCallingThreadStream(const Tensor& t) {
  if (!t.defined() || t.numel() == 0) {
    return;
  }
  const Device dev = t.device();
  if (dev.is_cpu() || dev.is_mps()) {
    return;
  }
  if (dev.is_cuda()) {
    // 1-byte read-only D2H via copyAllocationBytes runs on the calling thread's
    // exact current CUDA stream, records stream usage, and synchronizes it
    // without requiring CUDA toolkit headers in tp_distributed.
    uint8_t dummy = 0;
    copyAllocationBytes(&dummy, Device(DeviceType::CPU), t.data_ptr(), dev, 1);
    return;
  }
  if (const auto* adapter = getHeteroDeviceAdapterForDevice(dev);
      adapter && adapter->sync_calling_stream) {
    const int dev_idx = dev.index() >= 0 ? static_cast<int>(dev.index()) : 0;
    if (adapter->sync_calling_stream(dev_idx) == 0) {
      return;
    }
  }
  if (dev.is_privateuse1()) {
    if (is_privateuse1_hooks_registered()) {
      get_privateuse1_hooks().synchronize(dev.index());
    }
    return;
  }
#ifdef USE_VULKAN
  if (dev.is_vulkan()) {
    vulkan::synchronize(static_cast<int>(dev.index()));
    return;
  }
#endif
}

inline void syncCallingThreadStreamList(const std::vector<Tensor>& tensors) {
  for (const auto& t : tensors) {
    syncCallingThreadStream(t);
  }
}

// Ensures a worker-thread device copy (non-contiguous writeback) is complete
// and visible across all device streams before WorkHetero::finish().
inline void syncAfterDeviceCopy(const Tensor& t) {
  if (!t.defined() || t.numel() == 0) {
    return;
  }
  const Device dev = t.device();
  if (dev.is_cpu()) {
    return;
  }
#ifdef USE_MPS
  if (dev.is_mps()) {
    if (auto* stream = tensorplay::mps::getCurrentMPSStream()) {
      stream->synchronize(tensorplay::mps::SyncType::COMMIT_AND_WAIT);
    }
    return;
  }
#endif
  syncCallingThreadStream(t);
}

// Multi-vendor async DMA runtime dispatch is now provided by
// `HeteroDeviceAdapterV1` (`HeteroDeviceAdapter.{h,cpp}`), covering CUDA,
// Apple Silicon MPS, Ascend NPU, Moore Threads MUSA, ROCm/DCU, and any
// external plugin registered via `tp_register_hetero_device_adapter_v1`.

// ---------------------------------------------------------------------------
// Zero-link-dependency runtime dlopen IB/RoCEv2/UCX probe & MR hook
// ---------------------------------------------------------------------------

#if defined(__linux__)
struct IbvDynApi {
  using GetDeviceListFn = void** (*)(int*);
  using FreeDeviceListFn = void (*)(void**);
  using GetDeviceNameFn = const char* (*)(void*);
  using OpenDeviceFn = void* (*)(void*);
  using CloseDeviceFn = int (*)(void*);
  using AllocPdFn = void* (*)(void*);
  using DeallocPdFn = int (*)(void*);
  using RegMrFn = void* (*)(void*, void*, size_t, int);
  using DeregMrFn = int (*)(void*);

  static constexpr int kAccessLocalWrite = 1;
  static constexpr int kAccessRemoteWrite = 2;
  static constexpr int kAccessRemoteRead = 4;

  void* handle{nullptr};
  GetDeviceListFn get_device_list{nullptr};
  FreeDeviceListFn free_device_list{nullptr};
  GetDeviceNameFn get_device_name{nullptr};
  OpenDeviceFn open_device{nullptr};
  CloseDeviceFn close_device{nullptr};
  AllocPdFn alloc_pd{nullptr};
  DeallocPdFn dealloc_pd{nullptr};
  RegMrFn reg_mr{nullptr};
  DeregMrFn dereg_mr{nullptr};

  bool load() {
    handle = ::dlopen("libibverbs.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!handle) {
      handle = ::dlopen("libibverbs.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (!handle) {
      return false;
    }
    get_device_list =
        reinterpret_cast<GetDeviceListFn>(::dlsym(handle, "ibv_get_device_list"));
    free_device_list = reinterpret_cast<FreeDeviceListFn>(
        ::dlsym(handle, "ibv_free_device_list"));
    get_device_name = reinterpret_cast<GetDeviceNameFn>(
        ::dlsym(handle, "ibv_get_device_name"));
    open_device =
        reinterpret_cast<OpenDeviceFn>(::dlsym(handle, "ibv_open_device"));
    close_device =
        reinterpret_cast<CloseDeviceFn>(::dlsym(handle, "ibv_close_device"));
    alloc_pd = reinterpret_cast<AllocPdFn>(::dlsym(handle, "ibv_alloc_pd"));
    dealloc_pd =
        reinterpret_cast<DeallocPdFn>(::dlsym(handle, "ibv_dealloc_pd"));
    reg_mr = reinterpret_cast<RegMrFn>(::dlsym(handle, "ibv_reg_mr"));
    dereg_mr = reinterpret_cast<DeregMrFn>(::dlsym(handle, "ibv_dereg_mr"));
    if (!get_device_list || !free_device_list || !get_device_name) {
      unload();
      return false;
    }
    return true;
  }

  void unload() {
    if (handle) {
      ::dlclose(handle);
      handle = nullptr;
    }
    get_device_list = nullptr;
    free_device_list = nullptr;
    get_device_name = nullptr;
    open_device = nullptr;
    close_device = nullptr;
    alloc_pd = nullptr;
    dealloc_pd = nullptr;
    reg_mr = nullptr;
    dereg_mr = nullptr;
  }

  ~IbvDynApi() {
    unload();
  }
};
#endif

// ---------------------------------------------------------------------------
// Vectorized Wire Compression Codecs: INT8_BLOCK (B=128) & FP8_E4M3
// ---------------------------------------------------------------------------

inline bool isCodecEligible(DType dtype) noexcept {
  return dtype == DType::Float32 || dtype == DType::Float16 ||
      dtype == DType::BFloat16;
}

inline size_t compressedChunkByteSize(
    HeteroWireCodec codec,
    DType dtype,
    size_t numel) noexcept {
  if (numel == 0) {
    return 0;
  }
  if (codec == HeteroWireCodec::NONE || !isCodecEligible(dtype)) {
    return numel * elementSize(dtype);
  }
  if (codec == HeteroWireCodec::INT8_BLOCK) {
    const size_t blocks =
        (numel + kHeteroInt8BlockElems - 1) / kHeteroInt8BlockElems;
    return blocks * sizeof(uint16_t) + numel;
  }
  if (codec == HeteroWireCodec::FP8_E4M3) {
    return sizeof(float) + numel;
  }
  return numel * elementSize(dtype);
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(_MSC_VER)
#define TP_HETERO_RUNTIME_AVX2 1
inline bool cpuHasAvx2() noexcept {
  static const bool supported = []() -> bool {
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return supported;
}

__attribute__((noinline, target("avx2"))) void avx2ScanAbsMaxF32(
    const float* src,
    size_t len,
    float& out_absmax,
    bool& out_nonfinite) noexcept {
  const __m256 sign_mask = _mm256_set1_ps(-0.0f);
  const __m256 inf_vec = _mm256_set1_ps(std::numeric_limits<float>::infinity());
  __m256 vmax = _mm256_setzero_ps();
  __m256 nonfin = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 8 <= len; i += 8) {
    const __m256 v = _mm256_loadu_ps(src + i);
    const __m256 vabs = _mm256_andnot_ps(sign_mask, v);
    const __m256 is_fin = _mm256_cmp_ps(vabs, inf_vec, _CMP_LT_OQ);
    const __m256 fin_abs = _mm256_and_ps(vabs, is_fin);
    vmax = _mm256_max_ps(vmax, fin_abs);
    nonfin = _mm256_or_ps(nonfin, _mm256_xor_ps(is_fin, _mm256_cmp_ps(v, v, _CMP_TRUE_UQ)));
  }
  alignas(32) float max_lanes[8];
  _mm256_store_ps(max_lanes, vmax);
  float absmax = 0.0f;
  for (int k = 0; k < 8; ++k) {
    if (max_lanes[k] > absmax) {
      absmax = max_lanes[k];
    }
  }
  bool has_nf = (_mm256_movemask_ps(nonfin) != 0);
  for (; i < len; ++i) {
    const float v = src[i];
    if (!std::isfinite(v)) {
      has_nf = true;
    } else {
      const float a = std::fabs(v);
      if (a > absmax) {
        absmax = a;
      }
    }
  }
  out_absmax = absmax;
  out_nonfinite = has_nf;
}

__attribute__((noinline, target("avx2"))) void avx2QuantizeBlockF32ToI8(
    const float* src,
    size_t len,
    float inv_scale,
    int8_t* dst) noexcept {
  const __m256 vinv = _mm256_set1_ps(inv_scale);
  const __m256 vlo = _mm256_set1_ps(-127.0f);
  const __m256 vhi = _mm256_set1_ps(127.0f);
  size_t i = 0;
  for (; i + 16 <= len; i += 16) {
    __m256 a = _mm256_mul_ps(_mm256_loadu_ps(src + i), vinv);
    __m256 b = _mm256_mul_ps(_mm256_loadu_ps(src + i + 8), vinv);
    a = _mm256_min_ps(_mm256_max_ps(a, vlo), vhi);
    b = _mm256_min_ps(_mm256_max_ps(b, vlo), vhi);
    const __m256i ia = _mm256_cvtps_epi32(a);
    const __m256i ib = _mm256_cvtps_epi32(b);
    const __m128i ia_lo = _mm256_castsi256_si128(ia);
    const __m128i ia_hi = _mm256_extracti128_si256(ia, 1);
    const __m128i ib_lo = _mm256_castsi256_si128(ib);
    const __m128i ib_hi = _mm256_extracti128_si256(ib, 1);
    const __m128i p16_a = _mm_packs_epi32(ia_lo, ia_hi);
    const __m128i p16_b = _mm_packs_epi32(ib_lo, ib_hi);
    const __m128i p8 = _mm_packs_epi16(p16_a, p16_b);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), p8);
  }
  for (; i < len; ++i) {
    float q = std::nearbyintf(src[i] * inv_scale);
    if (q > 127.0f) q = 127.0f;
    if (q < -127.0f) q = -127.0f;
    dst[i] = static_cast<int8_t>(q);
  }
}

__attribute__((noinline, target("avx2"))) void avx2DequantizeBlockI8ToF32(
    const int8_t* src,
    size_t len,
    float scale,
    float* dst) noexcept {
  const __m256 vscale = _mm256_set1_ps(scale);
  size_t i = 0;
  for (; i + 8 <= len; i += 8) {
    const __m128i v8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
    const __m256i v32 = _mm256_cvtepi8_epi32(v8);
    const __m256 vf = _mm256_mul_ps(_mm256_cvtepi32_ps(v32), vscale);
    _mm256_storeu_ps(dst + i, vf);
  }
  for (; i < len; ++i) {
    dst[i] = static_cast<float>(src[i]) * scale;
  }
}
#else
#define TP_HETERO_RUNTIME_AVX2 0
#endif

#if defined(__aarch64__)
inline void neonScanAbsMaxF32(
    const float* src,
    size_t len,
    float& out_absmax,
    bool& out_nonfinite) noexcept {
  const float32x4_t vinf = vdupq_n_f32(std::numeric_limits<float>::infinity());
  float32x4_t vmax = vdupq_n_f32(0.0f);
  uint32x4_t all_fin = vdupq_n_u32(0xFFFFFFFFu);
  size_t i = 0;
  for (; i + 4 <= len; i += 4) {
    const float32x4_t v = vld1q_f32(src + i);
    const float32x4_t vabs = vabsq_f32(v);
    const uint32x4_t is_fin = vcltq_f32(vabs, vinf);
    all_fin = vandq_u32(all_fin, is_fin);
    const float32x4_t fin_abs =
        vbslq_f32(is_fin, vabs, vdupq_n_f32(0.0f));
    vmax = vmaxq_f32(vmax, fin_abs);
  }
  float absmax = vmaxvq_f32(vmax);
  bool has_nf = (vminvq_u32(all_fin) == 0);
  for (; i < len; ++i) {
    const float v = src[i];
    if (!std::isfinite(v)) {
      has_nf = true;
    } else {
      const float a = std::fabs(v);
      if (a > absmax) {
        absmax = a;
      }
    }
  }
  out_absmax = absmax;
  out_nonfinite = has_nf;
}

inline void neonQuantizeBlockF32ToI8(
    const float* src,
    size_t len,
    float inv_scale,
    int8_t* dst) noexcept {
  const float32x4_t vinv = vdupq_n_f32(inv_scale);
  const float32x4_t vlo = vdupq_n_f32(-127.0f);
  const float32x4_t vhi = vdupq_n_f32(127.0f);
  size_t i = 0;
  for (; i + 16 <= len; i += 16) {
    float32x4_t v0 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src + i), vinv), vlo), vhi);
    float32x4_t v1 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src + i + 4), vinv), vlo), vhi);
    float32x4_t v2 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src + i + 8), vinv), vlo), vhi);
    float32x4_t v3 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src + i + 12), vinv), vlo), vhi);
    int16x8_t s01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(v0)), vqmovn_s32(vcvtnq_s32_f32(v1)));
    int16x8_t s23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(v2)), vqmovn_s32(vcvtnq_s32_f32(v3)));
    vst1q_s8(dst + i, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
  }
  for (; i < len; ++i) {
    float q = std::nearbyintf(src[i] * inv_scale);
    if (q > 127.0f) q = 127.0f;
    if (q < -127.0f) q = -127.0f;
    dst[i] = static_cast<int8_t>(q);
  }
}

inline void neonDequantizeBlockI8ToF32(
    const int8_t* src,
    size_t len,
    float scale,
    float* dst) noexcept {
  const float32x4_t vscale = vdupq_n_f32(scale);
  size_t i = 0;
  for (; i + 16 <= len; i += 16) {
    const int8x16_t v8 = vld1q_s8(src + i);
    const int16x8_t lo16 = vmovl_s8(vget_low_s8(v8));
    const int16x8_t hi16 = vmovl_s8(vget_high_s8(v8));
    vst1q_f32(dst + i + 0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vscale));
    vst1q_f32(dst + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vscale));
    vst1q_f32(dst + i + 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vscale));
    vst1q_f32(dst + i + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vscale));
  }
  for (; i < len; ++i) {
    dst[i] = static_cast<float>(src[i]) * scale;
  }
}
#endif

inline void loadBlockToF32(
    const void* src,
    DType dtype,
    size_t offset,
    size_t len,
    float* fbuf) noexcept {
  if (dtype == DType::Float32) {
    std::memcpy(fbuf, static_cast<const float*>(src) + offset, len * sizeof(float));
    return;
  }
  const auto* u16 = static_cast<const uint16_t*>(src) + offset;
  if (dtype == DType::Float16) {
#if defined(__aarch64__) && \
    (defined(__APPLE__) || defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC))
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
      const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(u16 + i));
      vst1q_f32(fbuf + i, vcvt_f32_f16(vget_low_f16(h)));
      vst1q_f32(fbuf + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
    for (; i < len; ++i) {
      fbuf[i] = detail::half_to_float_bits(u16[i]);
    }
#else
    for (size_t i = 0; i < len; ++i) {
      fbuf[i] = detail::half_to_float_bits(u16[i]);
    }
#endif
    return;
  }
  // BFloat16
#if defined(__aarch64__)
  size_t i = 0;
  for (; i + 8 <= len; i += 8) {
    const uint16x8_t b = vld1q_u16(u16 + i);
    vst1q_f32(fbuf + i, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16)));
    vst1q_f32(fbuf + i + 4, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16)));
  }
  for (; i < len; ++i) {
    fbuf[i] = detail::bfloat16_to_float_bits(u16[i]);
  }
#else
  for (size_t i = 0; i < len; ++i) {
    fbuf[i] = detail::bfloat16_to_float_bits(u16[i]);
  }
#endif
}

inline void storeBlockFromF32(
    const float* fbuf,
    size_t len,
    DType dtype,
    void* dst,
    size_t offset) noexcept {
  if (dtype == DType::Float32) {
    std::memcpy(static_cast<float*>(dst) + offset, fbuf, len * sizeof(float));
    return;
  }
  auto* u16 = static_cast<uint16_t*>(dst) + offset;
  if (dtype == DType::Float16) {
#if defined(__aarch64__) && \
    (defined(__APPLE__) || defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC))
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
      const float16x8_t packed = vcombine_f16(
          vcvt_f16_f32(vld1q_f32(fbuf + i)),
          vcvt_f16_f32(vld1q_f32(fbuf + i + 4)));
      vst1q_u16(u16 + i, vreinterpretq_u16_f16(packed));
    }
    for (; i < len; ++i) {
      u16[i] = detail::float_to_half_bits(fbuf[i]);
    }
#else
    for (size_t i = 0; i < len; ++i) {
      u16[i] = detail::float_to_half_bits(fbuf[i]);
    }
#endif
    return;
  }
  // BFloat16
#if defined(__aarch64__)
  size_t i = 0;
  for (; i + 8 <= len; i += 8) {
    const uint32x4_t b0 = vreinterpretq_u32_f32(vld1q_f32(fbuf + i));
    const uint32x4_t b1 = vreinterpretq_u32_f32(vld1q_f32(fbuf + i + 4));
    const uint32x4_t r0 = vaddq_u32(
        vaddq_u32(b0, vdupq_n_u32(0x7FFFu)),
        vandq_u32(vshrq_n_u32(b0, 16), vdupq_n_u32(1u)));
    const uint32x4_t r1 = vaddq_u32(
        vaddq_u32(b1, vdupq_n_u32(0x7FFFu)),
        vandq_u32(vshrq_n_u32(b1, 16), vdupq_n_u32(1u)));
    const uint32x4_t n0 = vcgtq_u32(
        vandq_u32(b0, vdupq_n_u32(0x7FFFFFFFu)), vdupq_n_u32(0x7F800000u));
    const uint32x4_t n1 = vcgtq_u32(
        vandq_u32(b1, vdupq_n_u32(0x7FFFFFFFu)), vdupq_n_u32(0x7F800000u));
    const uint16x4_t h0 =
        vshrn_n_u32(vbslq_u32(n0, vdupq_n_u32(0x7FC00000u), r0), 16);
    const uint16x4_t h1 =
        vshrn_n_u32(vbslq_u32(n1, vdupq_n_u32(0x7FC00000u), r1), 16);
    vst1q_u16(u16 + i, vcombine_u16(h0, h1));
  }
  for (; i < len; ++i) {
    u16[i] = detail::float_to_bfloat16_bits(fbuf[i]);
  }
#else
  for (size_t i = 0; i < len; ++i) {
    u16[i] = detail::float_to_bfloat16_bits(fbuf[i]);
  }
#endif
}

inline uint16_t encodePositiveFp16Scale(float finite_absmax, float max_q) noexcept {
  if (finite_absmax <= 0.0f) {
    return 0x0000u;
  }
  float raw = finite_absmax / max_q;
  if (raw > 65504.0f) {
    return 0x7BFFu;
  }
  uint16_t bits = detail::float_to_half_bits(raw) & 0x7FFFu;
  if (bits == 0x0000u) {
    bits = 0x0001u;
  } else if ((bits & 0x7C00u) == 0x7C00u) {
    bits = 0x7BFFu;
  }
  // Round scale up by 1 ULP if FP16 rounding truncated slightly below absmax/max_q.
  const float repr = detail::half_to_float_bits(bits);
  if (finite_absmax > repr * max_q && bits < 0x7BFFu) {
    ++bits;
  }
  return bits;
}

void encodeInt8Block(
    const void* src,
    DType dtype,
    size_t numel,
    uint8_t* dst) noexcept {
  const size_t num_blocks =
      (numel + kHeteroInt8BlockElems - 1) / kHeteroInt8BlockElems;
  uint8_t* scales_out = dst;
  int8_t* q_out = reinterpret_cast<int8_t*>(dst + num_blocks * sizeof(uint16_t));
  alignas(32) float fbuf[kHeteroInt8BlockElems];

  for (size_t b = 0; b < num_blocks; ++b) {
    const size_t offset = b * kHeteroInt8BlockElems;
    const size_t len = std::min(kHeteroInt8BlockElems, numel - offset);
    const float* fptr = nullptr;
    if (dtype == DType::Float32) {
      fptr = static_cast<const float*>(src) + offset;
    } else {
      loadBlockToF32(src, dtype, offset, len, fbuf);
      fptr = fbuf;
    }

    float absmax = 0.0f;
    bool has_nonfinite = false;
#if defined(__aarch64__)
    neonScanAbsMaxF32(fptr, len, absmax, has_nonfinite);
#elif TP_HETERO_RUNTIME_AVX2
    if (cpuHasAvx2()) {
      avx2ScanAbsMaxF32(fptr, len, absmax, has_nonfinite);
    } else {
      for (size_t i = 0; i < len; ++i) {
        const float v = fptr[i];
        if (!std::isfinite(v)) {
          has_nonfinite = true;
        } else {
          const float a = std::fabs(v);
          if (a > absmax) absmax = a;
        }
      }
    }
#else
    for (size_t i = 0; i < len; ++i) {
      const float v = fptr[i];
      if (!std::isfinite(v)) {
        has_nonfinite = true;
      } else {
        const float a = std::fabs(v);
        if (a > absmax) absmax = a;
      }
    }
#endif

    int8_t* block_q = q_out + offset;
    if (!has_nonfinite) {
      const uint16_t scale_bits = encodePositiveFp16Scale(absmax, 127.0f);
      storeLE16(scales_out + b * 2, scale_bits);
      if (scale_bits == 0) {
        std::memset(block_q, 0, len);
      } else {
        const float inv_scale = 1.0f / detail::half_to_float_bits(scale_bits);
#if defined(__aarch64__)
        neonQuantizeBlockF32ToI8(fptr, len, inv_scale, block_q);
#elif TP_HETERO_RUNTIME_AVX2
        if (cpuHasAvx2()) {
          avx2QuantizeBlockF32ToI8(fptr, len, inv_scale, block_q);
        } else {
          for (size_t i = 0; i < len; ++i) {
            float q = std::nearbyintf(fptr[i] * inv_scale);
            if (q > 127.0f) q = 127.0f;
            if (q < -127.0f) q = -127.0f;
            block_q[i] = static_cast<int8_t>(q);
          }
        }
#else
        for (size_t i = 0; i < len; ++i) {
          float q = std::nearbyintf(fptr[i] * inv_scale);
          if (q > 127.0f) q = 127.0f;
          if (q < -127.0f) q = -127.0f;
          block_q[i] = static_cast<int8_t>(q);
        }
#endif
      }
    } else {
      // Special-value block: sign bit (0x8000) flags NaN/+Inf/-Inf sentinel
      // codewords (-128 = NaN, +127 = +Inf, -127 = -Inf, [-126..126] = finite).
      const uint16_t mag_bits = encodePositiveFp16Scale(absmax, 126.0f);
      storeLE16(scales_out + b * 2, static_cast<uint16_t>(mag_bits | 0x8000u));
      const float inv_scale =
          (mag_bits == 0) ? 0.0f : (1.0f / detail::half_to_float_bits(mag_bits));
      for (size_t i = 0; i < len; ++i) {
        const float v = fptr[i];
        if (std::isnan(v)) {
          block_q[i] = static_cast<int8_t>(-128);
        } else if (std::isinf(v)) {
          block_q[i] = (v > 0.0f) ? static_cast<int8_t>(127)
                                  : static_cast<int8_t>(-127);
        } else if (mag_bits == 0) {
          block_q[i] = 0;
        } else {
          float q = std::nearbyintf(v * inv_scale);
          if (q > 126.0f) q = 126.0f;
          if (q < -126.0f) q = -126.0f;
          block_q[i] = static_cast<int8_t>(q);
        }
      }
    }
  }
}

void decodeInt8Block(
    const uint8_t* src,
    size_t numel,
    DType dtype,
    void* dst) noexcept {
  const size_t num_blocks =
      (numel + kHeteroInt8BlockElems - 1) / kHeteroInt8BlockElems;
  const uint8_t* scales_in = src;
  const int8_t* q_in =
      reinterpret_cast<const int8_t*>(src + num_blocks * sizeof(uint16_t));
  alignas(32) float fbuf[kHeteroInt8BlockElems];
  const size_t elem_sz = elementSize(dtype);

  for (size_t b = 0; b < num_blocks; ++b) {
    const size_t offset = b * kHeteroInt8BlockElems;
    const size_t len = std::min(kHeteroInt8BlockElems, numel - offset);
    const uint16_t raw_bits = loadLE16(scales_in + b * 2);
    const bool has_special = (raw_bits & 0x8000u) != 0;
    const uint16_t mag_bits = raw_bits & 0x7FFFu;
    const int8_t* block_q = q_in + offset;

    if (!has_special) {
      if (mag_bits == 0) {
        std::memset(
            static_cast<uint8_t*>(dst) + offset * elem_sz, 0, len * elem_sz);
        continue;
      }
      const float scale = detail::half_to_float_bits(mag_bits);
      float* out_f =
          (dtype == DType::Float32) ? (static_cast<float*>(dst) + offset) : fbuf;
#if defined(__aarch64__)
      neonDequantizeBlockI8ToF32(block_q, len, scale, out_f);
#elif TP_HETERO_RUNTIME_AVX2
      if (cpuHasAvx2()) {
        avx2DequantizeBlockI8ToF32(block_q, len, scale, out_f);
      } else {
        for (size_t i = 0; i < len; ++i) {
          out_f[i] = static_cast<float>(block_q[i]) * scale;
        }
      }
#else
      for (size_t i = 0; i < len; ++i) {
        out_f[i] = static_cast<float>(block_q[i]) * scale;
      }
#endif
      if (dtype != DType::Float32) {
        storeBlockFromF32(fbuf, len, dtype, dst, offset);
      }
    } else {
      const float scale =
          (mag_bits == 0) ? 0.0f : detail::half_to_float_bits(mag_bits);
      float* out_f =
          (dtype == DType::Float32) ? (static_cast<float*>(dst) + offset) : fbuf;
      for (size_t i = 0; i < len; ++i) {
        const int8_t q = block_q[i];
        if (q == static_cast<int8_t>(-128)) {
          out_f[i] = std::numeric_limits<float>::quiet_NaN();
        } else if (q == static_cast<int8_t>(127)) {
          out_f[i] = std::numeric_limits<float>::infinity();
        } else if (q == static_cast<int8_t>(-127)) {
          out_f[i] = -std::numeric_limits<float>::infinity();
        } else {
          out_f[i] = static_cast<float>(q) * scale;
        }
      }
      if (dtype != DType::Float32) {
        storeBlockFromF32(fbuf, len, dtype, dst, offset);
      }
    }
  }
}

// Fast LUT tables for FP8 E4M3 encode/decode.
struct Fp8E4M3Tables {
  float fp8_to_f32[256];
  uint16_t fp8_to_fp16[256];
  uint16_t fp8_to_bf16[256];
  std::vector<uint8_t> fp16_to_fp8;
  std::vector<uint8_t> bf16_to_fp8;

  static const Fp8E4M3Tables& instance() {
    static const Fp8E4M3Tables tbl = []() {
      Fp8E4M3Tables t;
      for (int i = 0; i < 256; ++i) {
        const float f = detail::fp8e4m3fn_to_fp32_value(static_cast<uint8_t>(i));
        t.fp8_to_f32[i] = f;
        t.fp8_to_fp16[i] = detail::float_to_half_bits(f);
        t.fp8_to_bf16[i] = detail::float_to_bfloat16_bits(f);
      }
      t.fp16_to_fp8.resize(65536);
      t.bf16_to_fp8.resize(65536);
      for (int i = 0; i < 65536; ++i) {
        const uint16_t bits = static_cast<uint16_t>(i);
        t.fp16_to_fp8[static_cast<size_t>(i)] =
            detail::fp8e4m3fn_from_fp32_value(detail::half_to_float_bits(bits));
        t.bf16_to_fp8[static_cast<size_t>(i)] =
            detail::fp8e4m3fn_from_fp32_value(
                detail::bfloat16_to_float_bits(bits));
      }
      return t;
    }();
    return tbl;
  }
};

void encodeFp8E4M3(
    const void* src,
    DType dtype,
    size_t numel,
    uint8_t* dst) noexcept {
  const auto& tbl = Fp8E4M3Tables::instance();
  // Scan finite absmax to choose dynamic chunk scale (1.0f in the normal
  // activation range [0.0625, 448.0] so LUT fast path runs with zero math).
  float absmax = 0.0f;
  bool has_nan = false;
  if (dtype == DType::Float32) {
    const auto* f = static_cast<const float*>(src);
    bool nf = false;
#if defined(__aarch64__)
    neonScanAbsMaxF32(f, numel, absmax, nf);
#elif TP_HETERO_RUNTIME_AVX2
    if (cpuHasAvx2()) {
      avx2ScanAbsMaxF32(f, numel, absmax, nf);
    } else {
      for (size_t i = 0; i < numel; ++i) {
        if (!std::isfinite(f[i])) {
          nf = true;
        } else {
          const float a = std::fabs(f[i]);
          if (a > absmax) absmax = a;
        }
      }
    }
#else
    for (size_t i = 0; i < numel; ++i) {
      if (!std::isfinite(f[i])) {
        nf = true;
      } else {
        const float a = std::fabs(f[i]);
        if (a > absmax) absmax = a;
      }
    }
#endif
    has_nan = nf;
  } else {
    alignas(32) float fbuf[kHeteroInt8BlockElems];
    for (size_t off = 0; off < numel; off += kHeteroInt8BlockElems) {
      const size_t len = std::min(kHeteroInt8BlockElems, numel - off);
      loadBlockToF32(src, dtype, off, len, fbuf);
      float bmax = 0.0f;
      bool bnf = false;
#if defined(__aarch64__)
      neonScanAbsMaxF32(fbuf, len, bmax, bnf);
#elif TP_HETERO_RUNTIME_AVX2
      if (cpuHasAvx2()) {
        avx2ScanAbsMaxF32(fbuf, len, bmax, bnf);
      } else {
        for (size_t i = 0; i < len; ++i) {
          if (!std::isfinite(fbuf[i])) {
            bnf = true;
          } else {
            const float a = std::fabs(fbuf[i]);
            if (a > bmax) bmax = a;
          }
        }
      }
#else
      for (size_t i = 0; i < len; ++i) {
        if (!std::isfinite(fbuf[i])) {
          bnf = true;
        } else {
          const float a = std::fabs(fbuf[i]);
          if (a > bmax) bmax = a;
        }
      }
#endif
      if (bmax > absmax) absmax = bmax;
      if (bnf) has_nan = true;
    }
  }

  float scale = 1.0f;
  if (absmax == 0.0f && !has_nan) {
    scale = 0.0f;
  } else if (absmax > 0.0f && (absmax > 448.0f || absmax < 0.0625f)) {
    scale = absmax / 448.0f;
    if (scale < 1e-30f || !std::isfinite(1.0f / scale)) {
      scale = 1e-30f;
    }
  }
  storeLEFloat(dst, scale);
  uint8_t* payload = dst + sizeof(float);

  if (scale == 0.0f) {
    std::memset(payload, 0, numel);
    return;
  }
  if (scale == 1.0f) {
    if (dtype == DType::Float16) {
      const auto* u16 = static_cast<const uint16_t*>(src);
      const uint8_t* lut = tbl.fp16_to_fp8.data();
      for (size_t i = 0; i < numel; ++i) {
        payload[i] = lut[u16[i]];
      }
      return;
    }
    if (dtype == DType::BFloat16) {
      const auto* u16 = static_cast<const uint16_t*>(src);
      const uint8_t* lut = tbl.bf16_to_fp8.data();
      for (size_t i = 0; i < numel; ++i) {
        payload[i] = lut[u16[i]];
      }
      return;
    }
    const auto* f = static_cast<const float*>(src);
    for (size_t i = 0; i < numel; ++i) {
      payload[i] = detail::fp8e4m3fn_from_fp32_value(f[i]);
    }
    return;
  }

  const float inv_scale = 1.0f / scale;
  if (dtype == DType::Float32) {
    const auto* f = static_cast<const float*>(src);
    for (size_t i = 0; i < numel; ++i) {
      payload[i] = detail::fp8e4m3fn_from_fp32_value(f[i] * inv_scale);
    }
  } else if (dtype == DType::Float16) {
    const auto* u16 = static_cast<const uint16_t*>(src);
    for (size_t i = 0; i < numel; ++i) {
      payload[i] = detail::fp8e4m3fn_from_fp32_value(
          detail::half_to_float_bits(u16[i]) * inv_scale);
    }
  } else {
    const auto* u16 = static_cast<const uint16_t*>(src);
    for (size_t i = 0; i < numel; ++i) {
      payload[i] = detail::fp8e4m3fn_from_fp32_value(
          detail::bfloat16_to_float_bits(u16[i]) * inv_scale);
    }
  }
}

void decodeFp8E4M3(
    const uint8_t* src,
    size_t numel,
    DType dtype,
    void* dst) noexcept {
  const auto& tbl = Fp8E4M3Tables::instance();
  const float scale = loadLEFloat(src);
  const uint8_t* payload = src + sizeof(float);

  if (scale == 0.0f) {
    std::memset(dst, 0, numel * elementSize(dtype));
    return;
  }
  if (scale == 1.0f) {
    if (dtype == DType::Float32) {
      auto* out = static_cast<float*>(dst);
      for (size_t i = 0; i < numel; ++i) {
        out[i] = tbl.fp8_to_f32[payload[i]];
      }
      return;
    }
    if (dtype == DType::Float16) {
      auto* out = static_cast<uint16_t*>(dst);
      for (size_t i = 0; i < numel; ++i) {
        out[i] = tbl.fp8_to_fp16[payload[i]];
      }
      return;
    }
    auto* out = static_cast<uint16_t*>(dst);
    for (size_t i = 0; i < numel; ++i) {
      out[i] = tbl.fp8_to_bf16[payload[i]];
    }
    return;
  }

  if (dtype == DType::Float32) {
    auto* out = static_cast<float*>(dst);
    for (size_t i = 0; i < numel; ++i) {
      out[i] = tbl.fp8_to_f32[payload[i]] * scale;
    }
  } else if (dtype == DType::Float16) {
    auto* out = static_cast<uint16_t*>(dst);
    for (size_t i = 0; i < numel; ++i) {
      out[i] = detail::float_to_half_bits(tbl.fp8_to_f32[payload[i]] * scale);
    }
  } else {
    auto* out = static_cast<uint16_t*>(dst);
    for (size_t i = 0; i < numel; ++i) {
      out[i] =
          detail::float_to_bfloat16_bits(tbl.fp8_to_f32[payload[i]] * scale);
    }
  }
}

void encodeWireChunk(
    HeteroWireCodec codec,
    const void* src,
    DType dtype,
    size_t numel,
    uint8_t* dst) noexcept {
  if (numel == 0) {
    return;
  }
  if (codec == HeteroWireCodec::INT8_BLOCK && isCodecEligible(dtype)) {
    encodeInt8Block(src, dtype, numel, dst);
    return;
  }
  if (codec == HeteroWireCodec::FP8_E4M3 && isCodecEligible(dtype)) {
    encodeFp8E4M3(src, dtype, numel, dst);
    return;
  }
  std::memcpy(dst, src, numel * elementSize(dtype));
}

void decodeWireChunk(
    HeteroWireCodec codec,
    const uint8_t* src,
    size_t numel,
    DType dtype,
    void* dst) noexcept {
  if (numel == 0) {
    return;
  }
  if (codec == HeteroWireCodec::INT8_BLOCK && isCodecEligible(dtype)) {
    decodeInt8Block(src, numel, dtype, dst);
    return;
  }
  if (codec == HeteroWireCodec::FP8_E4M3 && isCodecEligible(dtype)) {
    decodeFp8E4M3(src, numel, dtype, dst);
    return;
  }
  std::memcpy(dst, src, numel * elementSize(dtype));
}

void decodeWireChunkAccumF32(
    HeteroWireCodec codec,
    const uint8_t* src,
    size_t numel,
    DType dtype,
    float* accum,
    bool overwrite) noexcept {
  if (numel == 0) {
    return;
  }
  alignas(32) float tmp[kHeteroInt8BlockElems];
  if (codec == HeteroWireCodec::INT8_BLOCK && isCodecEligible(dtype)) {
    const size_t num_blocks =
        (numel + kHeteroInt8BlockElems - 1) / kHeteroInt8BlockElems;
    const uint8_t* scales_in = src;
    const int8_t* q_in =
        reinterpret_cast<const int8_t*>(src + num_blocks * sizeof(uint16_t));
    for (size_t b = 0; b < num_blocks; ++b) {
      const size_t offset = b * kHeteroInt8BlockElems;
      const size_t len = std::min(kHeteroInt8BlockElems, numel - offset);
      const uint16_t raw_bits = loadLE16(scales_in + b * 2);
      const bool has_special = (raw_bits & 0x8000u) != 0;
      const uint16_t mag_bits = raw_bits & 0x7FFFu;
      const int8_t* block_q = q_in + offset;
      const float scale =
          (mag_bits == 0) ? 0.0f : detail::half_to_float_bits(mag_bits);
      if (!has_special) {
        if (mag_bits == 0) {
          if (overwrite) {
            std::memset(accum + offset, 0, len * sizeof(float));
          }
          continue;
        }
#if defined(__aarch64__)
        neonDequantizeBlockI8ToF32(block_q, len, scale, tmp);
#elif TP_HETERO_RUNTIME_AVX2
        if (cpuHasAvx2()) {
          avx2DequantizeBlockI8ToF32(block_q, len, scale, tmp);
        } else {
          for (size_t i = 0; i < len; ++i) {
            tmp[i] = static_cast<float>(block_q[i]) * scale;
          }
        }
#else
        for (size_t i = 0; i < len; ++i) {
          tmp[i] = static_cast<float>(block_q[i]) * scale;
        }
#endif
      } else {
        for (size_t i = 0; i < len; ++i) {
          const int8_t q = block_q[i];
          if (q == static_cast<int8_t>(-128)) {
            tmp[i] = std::numeric_limits<float>::quiet_NaN();
          } else if (q == static_cast<int8_t>(127)) {
            tmp[i] = std::numeric_limits<float>::infinity();
          } else if (q == static_cast<int8_t>(-127)) {
            tmp[i] = -std::numeric_limits<float>::infinity();
          } else {
            tmp[i] = static_cast<float>(q) * scale;
          }
        }
      }
      if (overwrite) {
        std::memcpy(accum + offset, tmp, len * sizeof(float));
      } else {
        for (size_t i = 0; i < len; ++i) {
          accum[offset + i] += tmp[i];
        }
      }
    }
    return;
  }
  if (codec == HeteroWireCodec::FP8_E4M3 && isCodecEligible(dtype)) {
    const auto& tbl = Fp8E4M3Tables::instance();
    const float scale = loadLEFloat(src);
    const uint8_t* payload = src + sizeof(float);
    if (scale == 0.0f) {
      if (overwrite) {
        std::memset(accum, 0, numel * sizeof(float));
      }
      return;
    }
    if (overwrite) {
      for (size_t i = 0; i < numel; ++i) {
        accum[i] = tbl.fp8_to_f32[payload[i]] * scale;
      }
    } else {
      for (size_t i = 0; i < numel; ++i) {
        accum[i] += tbl.fp8_to_f32[payload[i]] * scale;
      }
    }
    return;
  }
  for (size_t off = 0; off < numel; off += kHeteroInt8BlockElems) {
    const size_t len = std::min(kHeteroInt8BlockElems, numel - off);
    loadBlockToF32(src, dtype, off, len, tmp);
    if (overwrite) {
      std::memcpy(accum + off, tmp, len * sizeof(float));
    } else {
      for (size_t i = 0; i < len; ++i) {
        accum[off + i] += tmp[i];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Environment & string utilities
// ---------------------------------------------------------------------------

std::string toLowerCopy(std::string s) {
  std::transform(
      s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
      });
  return s;
}

size_t clampChunkBytes(size_t bytes) noexcept {
  if (bytes < kMinChunkBytes) {
    return kMinChunkBytes;
  }
  if (bytes > kMaxChunkBytes) {
    return kMaxChunkBytes;
  }
  return bytes;
}

size_t computeChunkElems(size_t chunk_bytes, DType dtype) noexcept {
  const size_t elem_sz = std::max<size_t>(1, elementSize(dtype));
  size_t elems = std::max<size_t>(1, chunk_bytes / elem_sz);
  // Align multi-block chunks to kHeteroInt8BlockElems so block scales stay
  // flush with chunk boundaries.
  if (elems >= kHeteroInt8BlockElems) {
    elems = (elems / kHeteroInt8BlockElems) * kHeteroInt8BlockElems;
  }
  return elems;
}

int64_t steadyNowMs() noexcept {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

int64_t systemNowMs() noexcept {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

std::string detectDefaultLocalDevice(const std::string& requested) {
  if (!requested.empty()) {
    return toLowerCopy(requested);
  }
  if (const char* env = std::getenv("TP_HETERO_LOCAL_DEVICE"); env && env[0]) {
    return toLowerCopy(std::string(env));
  }
#ifdef USE_MPS
  return "mps";
#elif defined(USE_CUDA)
  return "cuda";
#else
  if (is_privateuse1_backend_registered()) {
    return get_privateuse1_backend(true);
  }
  return "cpu";
#endif
}

} // namespace

// ---------------------------------------------------------------------------
// Public codec & RDMA/UCX capability helpers
// ---------------------------------------------------------------------------

const char* wireCodecName(HeteroWireCodec codec) noexcept {
  switch (codec) {
    case HeteroWireCodec::NONE:
      return "off";
    case HeteroWireCodec::INT8_BLOCK:
      return "int8";
    case HeteroWireCodec::FP8_E4M3:
      return "fp8";
    case HeteroWireCodec::AUTO:
      return "auto";
  }
  return "off";
}

HeteroWireCodec parseWireCodec(const std::string& name) {
  const std::string low = toLowerCopy(name);
  if (low.empty() || low == "off" || low == "none" || low == "0" ||
      low == "false") {
    return HeteroWireCodec::NONE;
  }
  if (low == "int8" || low == "int8_block" || low == "1") {
    return HeteroWireCodec::INT8_BLOCK;
  }
  if (low == "fp8" || low == "fp8_e4m3" || low == "e4m3" || low == "2") {
    return HeteroWireCodec::FP8_E4M3;
  }
  if (low == "auto" || low == "3") {
    return HeteroWireCodec::AUTO;
  }
  TP_THROW(
      ValueError,
      "ProcessGroupHetero: unknown wire codec '",
      name,
      "' (expected off, int8, fp8, or auto)");
}

RdmaUcxCapabilities probeRdmaUcxCapabilities() {
  RdmaUcxCapabilities caps;
#if defined(__linux__)
  {
    IbvDynApi ibv;
    if (ibv.load()) {
      caps.ibverbs_loaded = true;
      int num_devs = 0;
      void** dev_list = ibv.get_device_list(&num_devs);
      if (dev_list) {
        for (int i = 0; i < num_devs; ++i) {
          const char* name = ibv.get_device_name(dev_list[i]);
          if (name && name[0]) {
            caps.devices.emplace_back(name);
          }
        }
        ibv.free_device_list(dev_list);
      }
      if (!caps.devices.empty()) {
        caps.available = true;
        caps.active_provider = "ibverbs";
      }
    }
  }
  {
    void* ucp = ::dlopen("libucp.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!ucp) {
      ucp = ::dlopen("libucp.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (ucp) {
      using UcpGetVersionFn = void (*)(unsigned*, unsigned*, unsigned*);
      auto* get_ver =
          reinterpret_cast<UcpGetVersionFn>(::dlsym(ucp, "ucp_get_version"));
      if (get_ver) {
        unsigned maj = 0, min = 0, rel = 0;
        get_ver(&maj, &min, &rel);
        caps.ucx_loaded = true;
        if (!caps.available) {
          caps.available = true;
          caps.active_provider = "ucx";
        }
      }
      ::dlclose(ucp);
    }
  }
#elif defined(__APPLE__) && defined(TP_USE_TB)
  if (ProcessGroupTB::isRdmaRuntimeAvailable()) {
    caps.devices = ProcessGroupTB::probeRdmaDeviceNames();
    if (!caps.devices.empty()) {
      caps.available = true;
      caps.active_provider = "tb5_rdma";
    }
  }
#endif
  return caps;
}

// ---------------------------------------------------------------------------
// RdmaMrContext: RAII optional Linux IB/RoCEv2 MR hook for pinned buffers
// ---------------------------------------------------------------------------

struct ProcessGroupHetero::RdmaMrContext {
#if defined(__linux__)
  IbvDynApi api;
  void* ctx{nullptr};
  void* pd{nullptr};
  bool ready{false};

  RdmaMrContext() {
    if (!api.load() || !api.open_device || !api.close_device ||
        !api.alloc_pd || !api.dealloc_pd || !api.reg_mr || !api.dereg_mr) {
      return;
    }
    int num_devs = 0;
    void** list = api.get_device_list(&num_devs);
    if (!list || num_devs <= 0) {
      if (list) api.free_device_list(list);
      return;
    }
    ctx = api.open_device(list[0]);
    api.free_device_list(list);
    if (!ctx) {
      return;
    }
    pd = api.alloc_pd(ctx);
    if (!pd) {
      api.close_device(ctx);
      ctx = nullptr;
      return;
    }
    ready = true;
  }

  void* registerMr(void* addr, size_t len) {
    if (!ready || !addr || len == 0) {
      return nullptr;
    }
    constexpr int access = IbvDynApi::kAccessLocalWrite |
        IbvDynApi::kAccessRemoteWrite | IbvDynApi::kAccessRemoteRead;
    return api.reg_mr(pd, addr, len, access);
  }

  void deregisterMr(void* mr) {
    if (ready && mr) {
      api.dereg_mr(mr);
    }
  }

  ~RdmaMrContext() {
    if (pd) {
      api.dealloc_pd(pd);
      pd = nullptr;
    }
    if (ctx) {
      api.close_device(ctx);
      ctx = nullptr;
    }
    ready = false;
  }
#else
  bool ready{false};
  void* registerMr(void*, size_t) {
    return nullptr;
  }
  void deregisterMr(void*) {}
#endif
};

// ---------------------------------------------------------------------------
// StagingLane: Per-worker persistent pinned buffer ring + multi-vendor async DMA
// ---------------------------------------------------------------------------

struct ProcessGroupHetero::StagingLane {
  struct Slot {
    DataPtr data;
    size_t capacity{0};
    bool is_pinned{false};
    void* rdma_mr{nullptr};
  };

  std::array<Slot, kStagingRingSlots> slots{};
  std::array<std::vector<uint8_t>, 2> wire_buf{};
  std::vector<uint8_t> gather_buf;
  std::vector<float> accum_f32;

  const HeteroDeviceAdapterV1* active_adapter{nullptr};
  int active_dev_idx{-1};
  void* d2h_stream{nullptr};
  void* h2d_stream{nullptr};
  std::array<void*, kStagingRingSlots> d2h_events{};
  std::array<void*, kStagingRingSlots> h2d_events{};
  std::array<bool, kStagingRingSlots> d2h_pending{};
  std::array<bool, kStagingRingSlots> h2d_pending{};

  RdmaMrContext* rdma_mr{nullptr};
  bool use_pinned{true};
  std::atomic<uint64_t>* stat_d2h{nullptr};
  std::atomic<uint64_t>* stat_h2d{nullptr};
  std::atomic<uint64_t>* stat_pinned_hits{nullptr};

  static bool adapterSupportsAsyncDma(const HeteroDeviceAdapterV1* a) noexcept {
    return a && (a->capabilities & kHeteroDevCapAsyncDma) != 0 &&
        a->create_stream && a->destroy_stream && a->sync_stream &&
        a->create_event && a->destroy_event && a->record_event &&
        a->sync_event && a->memcpy_d2h_async && a->memcpy_h2d_async;
  }

  void ensureAdapterStreams(const HeteroDeviceAdapterV1* adapter, int dev_idx) {
    if (!adapterSupportsAsyncDma(adapter)) {
      return;
    }
    if (active_adapter == adapter && active_dev_idx == dev_idx && d2h_stream &&
        h2d_stream) {
      if (adapter->set_device) {
        (void)adapter->set_device(dev_idx);
      }
      return;
    }
    destroyAdapterResources();
    if (adapter->set_device && adapter->set_device(dev_idx) != 0) {
      return;
    }
    void* s_d2h = nullptr;
    void* s_h2d = nullptr;
    if (adapter->create_stream(dev_idx, &s_d2h) != 0 ||
        adapter->create_stream(dev_idx, &s_h2d) != 0) {
      if (s_d2h) adapter->destroy_stream(dev_idx, s_d2h);
      if (s_h2d) adapter->destroy_stream(dev_idx, s_h2d);
      return;
    }
    bool ev_ok = true;
    for (size_t i = 0; i < kStagingRingSlots; ++i) {
      if (adapter->create_event(dev_idx, &d2h_events[i]) != 0 ||
          adapter->create_event(dev_idx, &h2d_events[i]) != 0) {
        ev_ok = false;
        break;
      }
      d2h_pending[i] = false;
      h2d_pending[i] = false;
    }
    if (!ev_ok) {
      adapter->destroy_stream(dev_idx, s_d2h);
      adapter->destroy_stream(dev_idx, s_h2d);
      for (size_t i = 0; i < kStagingRingSlots; ++i) {
        if (d2h_events[i]) adapter->destroy_event(dev_idx, d2h_events[i]);
        if (h2d_events[i]) adapter->destroy_event(dev_idx, h2d_events[i]);
        d2h_events[i] = nullptr;
        h2d_events[i] = nullptr;
      }
      return;
    }
    active_adapter = adapter;
    active_dev_idx = dev_idx;
    d2h_stream = s_d2h;
    h2d_stream = s_h2d;
  }

  void destroyAdapterResources() {
    if (active_adapter && active_dev_idx >= 0) {
      if (active_adapter->set_device) {
        (void)active_adapter->set_device(active_dev_idx);
      }
      if (d2h_stream) {
        if (active_adapter->sync_stream) {
          (void)active_adapter->sync_stream(active_dev_idx, d2h_stream);
        }
        (void)active_adapter->destroy_stream(active_dev_idx, d2h_stream);
      }
      if (h2d_stream) {
        if (active_adapter->sync_stream) {
          (void)active_adapter->sync_stream(active_dev_idx, h2d_stream);
        }
        (void)active_adapter->destroy_stream(active_dev_idx, h2d_stream);
      }
      for (size_t i = 0; i < kStagingRingSlots; ++i) {
        if (d2h_events[i]) {
          (void)active_adapter->destroy_event(active_dev_idx, d2h_events[i]);
        }
        if (h2d_events[i]) {
          (void)active_adapter->destroy_event(active_dev_idx, h2d_events[i]);
        }
        d2h_events[i] = nullptr;
        h2d_events[i] = nullptr;
        d2h_pending[i] = false;
        h2d_pending[i] = false;
      }
    }
    d2h_stream = nullptr;
    h2d_stream = nullptr;
    active_adapter = nullptr;
    active_dev_idx = -1;
  }

  Slot& ensureSlot(size_t idx, size_t needed, const Device& dev) {
    Slot& s = slots[idx];
    const auto* adapter = getHeteroDeviceAdapterForDevice(dev);
    const bool want_pinned = use_pinned &&
        (dev.is_cuda() || dev.is_privateuse1() ||
         (adapter && (adapter->capabilities & kHeteroDevCapPinnedHostAlloc) != 0));
    if (s.capacity >= needed && s.data.get() != nullptr &&
        (!want_pinned || s.is_pinned)) {
      return s;
    }
    // Wait for any in-flight async copies on this slot before replacing memory.
    waitD2H(idx);
    waitH2D(idx);
    if (s.rdma_mr && rdma_mr) {
      rdma_mr->deregisterMr(s.rdma_mr);
      s.rdma_mr = nullptr;
    }
    const size_t alloc_sz =
        std::max<size_t>(64 * 1024, (needed + 65535u) & ~size_t(65535));
    s.data.clear();
    s.is_pinned = false;
    s.capacity = 0;

    if (want_pinned) {
#ifdef USE_CUDA
      if (dev.is_cuda()) {
        if (Allocator* pinned = getPinnedMemoryAllocator()) {
          s.data = pinned->allocate(alloc_sz);
          s.is_pinned = (s.data.get() != nullptr);
        }
      }
#endif
      if (!s.is_pinned && dev.is_privateuse1() &&
          is_privateuse1_hooks_registered()) {
        if (Allocator* pinned = get_privateuse1_hooks().pinned_allocator()) {
          s.data = pinned->allocate(alloc_sz);
          s.is_pinned = (s.data.get() != nullptr);
        }
      }
      if (!s.is_pinned && adapter && adapter->alloc_pinned &&
          adapter->free_pinned) {
        if (void* p = adapter->alloc_pinned(alloc_sz)) {
          s.data = DataPtr(p, adapter->free_pinned, Device(DeviceType::CPU));
          s.is_pinned = true;
        }
      }
    }
    if (!s.data.get()) {
      s.data = allocateAlignedHost(alloc_sz);
      s.is_pinned = false;
    }
    s.capacity = alloc_sz;
    if (s.is_pinned && rdma_mr && rdma_mr->ready) {
      s.rdma_mr = rdma_mr->registerMr(s.data.get(), s.capacity);
    }
    return s;
  }

  void launchD2H(
      size_t slot_idx,
      const void* dev_src,
      const Device& dev,
      size_t nbytes) {
    if (nbytes == 0) {
      return;
    }
    waitH2D(slot_idx);
    Slot& s = ensureSlot(slot_idx, nbytes, dev);
    if (s.is_pinned && stat_pinned_hits) {
      stat_pinned_hits->fetch_add(1, std::memory_order_relaxed);
    }
    if (stat_d2h) {
      stat_d2h->fetch_add(nbytes, std::memory_order_relaxed);
    }
    const auto* adapter = getHeteroDeviceAdapterForDevice(dev);
    if (adapterSupportsAsyncDma(adapter)) {
      const int dev_idx = dev.index() >= 0 ? static_cast<int>(dev.index()) : 0;
      ensureAdapterStreams(adapter, dev_idx);
      if (active_adapter == adapter && d2h_stream && d2h_events[slot_idx]) {
        const int rc = adapter->memcpy_d2h_async(
            s.data.get(), dev_src, nbytes, d2h_stream);
        if (rc != 0) {
          TP_THROW(
              RuntimeError,
              "ProcessGroupHetero: async D2H failed on adapter '",
              adapter->device_family,
              "' (code=",
              rc,
              ")");
        }
        adapter->record_event(dev_idx, d2h_events[slot_idx], d2h_stream);
        d2h_pending[slot_idx] = true;
        return;
      }
    }
    copyAllocationBytes(s.data.get(), Device(DeviceType::CPU), dev_src, dev, nbytes);
    d2h_pending[slot_idx] = false;
  }

  void waitD2H(size_t slot_idx) {
    if (!d2h_pending[slot_idx]) {
      return;
    }
    if (active_adapter && d2h_events[slot_idx]) {
      if (active_adapter->set_device && active_dev_idx >= 0) {
        (void)active_adapter->set_device(active_dev_idx);
      }
      const int rc =
          active_adapter->sync_event(active_dev_idx, d2h_events[slot_idx]);
      d2h_pending[slot_idx] = false;
      if (rc != 0) {
        TP_THROW(
            RuntimeError,
            "ProcessGroupHetero: async D2H event sync failed on '",
            active_adapter->device_family,
            "' (code=",
            rc,
            ")");
      }
    } else {
      d2h_pending[slot_idx] = false;
    }
  }

  void launchH2D(
      size_t slot_idx,
      void* dev_dst,
      const Device& dev,
      size_t nbytes) {
    if (nbytes == 0) {
      return;
    }
    Slot& s = slots[slot_idx];
    if (s.is_pinned && stat_pinned_hits) {
      stat_pinned_hits->fetch_add(1, std::memory_order_relaxed);
    }
    if (stat_h2d) {
      stat_h2d->fetch_add(nbytes, std::memory_order_relaxed);
    }
    const auto* adapter = getHeteroDeviceAdapterForDevice(dev);
    if (adapterSupportsAsyncDma(adapter)) {
      const int dev_idx = dev.index() >= 0 ? static_cast<int>(dev.index()) : 0;
      ensureAdapterStreams(adapter, dev_idx);
      if (active_adapter == adapter && h2d_stream && h2d_events[slot_idx]) {
        const int rc = adapter->memcpy_h2d_async(
            dev_dst, s.data.get(), nbytes, h2d_stream);
        if (rc != 0) {
          TP_THROW(
              RuntimeError,
              "ProcessGroupHetero: async H2D failed on adapter '",
              adapter->device_family,
              "' (code=",
              rc,
              ")");
        }
        adapter->record_event(dev_idx, h2d_events[slot_idx], h2d_stream);
        h2d_pending[slot_idx] = true;
        return;
      }
    }
    copyAllocationBytes(dev_dst, dev, s.data.get(), Device(DeviceType::CPU), nbytes);
    h2d_pending[slot_idx] = false;
  }

  void waitH2D(size_t slot_idx) {
    if (!h2d_pending[slot_idx]) {
      return;
    }
    if (active_adapter && h2d_events[slot_idx]) {
      if (active_adapter->set_device && active_dev_idx >= 0) {
        (void)active_adapter->set_device(active_dev_idx);
      }
      const int rc =
          active_adapter->sync_event(active_dev_idx, h2d_events[slot_idx]);
      h2d_pending[slot_idx] = false;
      if (rc != 0) {
        TP_THROW(
            RuntimeError,
            "ProcessGroupHetero: async H2D event sync failed on '",
            active_adapter->device_family,
            "' (code=",
            rc,
            ")");
      }
    } else {
      h2d_pending[slot_idx] = false;
    }
  }

  void syncAllH2D() {
    for (size_t i = 0; i < kStagingRingSlots; ++i) {
      waitH2D(i);
    }
    if (active_adapter && h2d_stream) {
      if (active_adapter->set_device && active_dev_idx >= 0) {
        (void)active_adapter->set_device(active_dev_idx);
      }
      const int rc = active_adapter->sync_stream(active_dev_idx, h2d_stream);
      if (rc != 0) {
        TP_THROW(
            RuntimeError,
            "ProcessGroupHetero: async H2D stream sync failed on '",
            active_adapter->device_family,
            "' (code=",
            rc,
            ")");
      }
    }
  }

  void drainAllNoThrow() noexcept {
    if (active_adapter && active_dev_idx >= 0) {
      if (active_adapter->set_device) {
        (void)active_adapter->set_device(active_dev_idx);
      }
      if (d2h_stream && active_adapter->sync_stream) {
        (void)active_adapter->sync_stream(active_dev_idx, d2h_stream);
      }
      if (h2d_stream && active_adapter->sync_stream) {
        (void)active_adapter->sync_stream(active_dev_idx, h2d_stream);
      }
    }
    for (size_t i = 0; i < kStagingRingSlots; ++i) {
      d2h_pending[i] = false;
      h2d_pending[i] = false;
    }
  }

  struct DmaDrainGuard {
    StagingLane& lane;
    bool active{true};
    explicit DmaDrainGuard(StagingLane& l) noexcept : lane(l) {}
    void dismiss() noexcept {
      active = false;
    }
    ~DmaDrainGuard() noexcept {
      if (active) {
        lane.drainAllNoThrow();
      }
    }
  };

  void reset() {
    destroyAdapterResources();
    for (auto& s : slots) {
      if (s.rdma_mr && rdma_mr) {
        rdma_mr->deregisterMr(s.rdma_mr);
        s.rdma_mr = nullptr;
      }
      s.data.clear();
      s.capacity = 0;
      s.is_pinned = false;
    }
    wire_buf[0].clear();
    wire_buf[1].clear();
    gather_buf.clear();
    accum_f32.clear();
  }

  ~StagingLane() {
    reset();
  }
};

// ---------------------------------------------------------------------------
// PeerTracker: Clock-skew-immune elastic liveness tracking via Store
// ---------------------------------------------------------------------------

struct ProcessGroupHetero::PeerTracker {
  struct Observed {
    uint64_t last_seq{0};
    int64_t last_seen_steady_ms{0};
    std::string device;
    double rtt_ms{0.0};
    bool ever_seen{false};
  };

  std::mutex mutex;
  std::vector<Observed> peers;

  explicit PeerTracker(int world_size) : peers(static_cast<size_t>(world_size)) {}
};

// ---------------------------------------------------------------------------
// WorkHetero
// ---------------------------------------------------------------------------

WorkHetero::WorkHetero(std::string op_name, std::vector<Tensor> outputs)
    : op_name_(std::move(op_name)), outputs_(std::move(outputs)) {}

bool WorkHetero::wait(int64_t timeout_ms) {
  if (completed_fast_.load(std::memory_order_acquire) &&
      !has_error_.load(std::memory_order_relaxed)) {
    return true;
  }
  std::unique_lock<std::mutex> lock(mutex_);
  if (timeout_ms < 0) {
    cv_.wait(lock, [this]() { return completed_; });
  } else {
    if (!cv_.wait_for(
            lock,
            std::chrono::milliseconds(timeout_ms),
            [this]() { return completed_; })) {
      return false;
    }
  }
  if (exception_) {
    std::rethrow_exception(exception_);
  }
  return true;
}

bool WorkHetero::is_completed() const {
  return completed_fast_.load(std::memory_order_acquire);
}

void WorkHetero::abort() {
  finishWithError(std::make_exception_ptr(
      std::runtime_error("ProcessGroupHetero: work aborted")));
}

int WorkHetero::source_rank() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return source_rank_;
}

void WorkHetero::finish(int source_rank) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (completed_) {
      return;
    }
    source_rank_ = source_rank;
    completed_ = true;
    completed_fast_.store(true, std::memory_order_release);
  }
  cv_.notify_all();
}

void WorkHetero::finishWithError(std::exception_ptr eptr) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (completed_) {
      return;
    }
    exception_ = std::move(eptr);
    has_error_.store(true, std::memory_order_relaxed);
    completed_ = true;
    completed_fast_.store(true, std::memory_order_release);
  }
  cv_.notify_all();
}

// ---------------------------------------------------------------------------
// ProcessGroupHetero: construction, probe, teardown
// ---------------------------------------------------------------------------

ProcessGroupHetero::ProcessGroupHetero(
    std::shared_ptr<Store> store,
    int rank,
    int size,
    HeteroOptions options)
    : store_(std::move(store)),
      rank_(rank),
      size_(size),
      options_(std::move(options)),
      peer_tracker_(std::make_unique<PeerTracker>(std::max(1, size))) {
  if (!store_) {
    TP_THROW(ValueError, "ProcessGroupHetero: store must not be null");
  }
  if (size_ < 1 || rank_ < 0 || rank_ >= size_) {
    TP_THROW(
        ValueError,
        "ProcessGroupHetero: invalid rank ",
        rank_,
        " for world size ",
        size_);
  }

  ensureBuiltinHeteroDeviceAdapters();
  local_device_ = detectDefaultLocalDevice(options_.local_device);

  // Environment overrides for chunk size, wire codec, allreduce compression,
  // and pinned staging pool.
  size_t eff_chunk = options_.chunk_bytes;
  if (const char* env = std::getenv("TP_HETERO_CHUNK_BYTES"); env && env[0]) {
    char* end = nullptr;
    const unsigned long long val = std::strtoull(env, &end, 10);
    if (end != env && val > 0) {
      eff_chunk = static_cast<size_t>(val);
    }
  }
  chunk_bytes_.store(clampChunkBytes(eff_chunk), std::memory_order_relaxed);

  HeteroWireCodec req_codec = options_.wire_codec;
  if (const char* env = std::getenv("TP_HETERO_WIRE_COMPRESS"); env && env[0]) {
    req_codec = parseWireCodec(env);
  }

  bool comp_ar = options_.compress_allreduce;
  if (const char* env = std::getenv("TP_HETERO_COMPRESS_ALLREDUCE");
      env && env[0]) {
    const std::string low = toLowerCopy(env);
    comp_ar = (low == "1" || low == "true" || low == "yes" || low == "on");
  }
  compress_allreduce_.store(comp_ar, std::memory_order_relaxed);

  use_pinned_staging_ = options_.use_pinned_staging;
  if (const char* env = std::getenv("TP_HETERO_PINNED"); env && env[0]) {
    if (std::string(env) == "0") {
      use_pinned_staging_ = false;
    }
  }

  if (options_.enable_rdma_probe) {
    rdma_caps_ = ::tensorplay::distributed::probeRdmaUcxCapabilities();
    if (rdma_caps_.ibverbs_loaded && !rdma_caps_.devices.empty()) {
      rdma_mr_ = std::make_unique<RdmaMrContext>();
    }
  }

  auto initLane = [this]() {
    auto lane = std::make_unique<StagingLane>();
    lane->rdma_mr = rdma_mr_.get();
    lane->use_pinned = use_pinned_staging_;
    lane->stat_d2h = &stat_bytes_staged_d2h_;
    lane->stat_h2d = &stat_bytes_staged_h2d_;
    lane->stat_pinned_hits = &stat_pinned_staging_hits_;
    return lane;
  };
  coll_lane_ = initLane();
  p2p_send_lane_ = initLane();
  p2p_recv_lane_ = initLane();

  // Initialize underlying universal wire transport under an isolated store
  // prefix so health/topology keys never collide with mesh rendezvous keys.
  auto wire_store = std::make_shared<PrefixStore>(
      "hetero_wire/" + options_.group_name, store_);
#ifdef TP_USE_TB
  TBOptions tb_opts;
  tb_opts.timeout = options_.timeout;
  tb_opts.group_name = "hetero_tb/" + options_.group_name;
  if (!options_.interface_addr.empty()) {
    tb_opts.interface_addr = options_.interface_addr;
  } else if (const char* env = std::getenv("TP_TB_ADDR"); env && env[0]) {
    tb_opts.interface_addr = env;
  }
  std::string tr = toLowerCopy(options_.transport);
  if (const char* env = std::getenv("TP_TB_TRANSPORT"); env && env[0]) {
    tr = toLowerCopy(env);
  }
  if (tr == "rdma" || tr == "tcp" || tr == "auto") {
    tb_opts.transport = tr;
  } else {
    tb_opts.transport = "auto";
  }
  tb_ = std::make_unique<ProcessGroupTB>(
      std::move(wire_store), rank_, size_, std::move(tb_opts));
#elif defined(USE_P10D_GLOO)
  GlooOptions gloo_opts;
  gloo_opts.timeout = options_.timeout;
  gloo_opts.group_name = "hetero_gloo/" + options_.group_name;
  gloo_opts.devices.push_back(ProcessGroupGloo::createDefaultDevice(false));
  gloo_ = std::make_unique<ProcessGroupGloo>(
      std::move(wire_store), rank_, size_, std::move(gloo_opts));
#else
  TP_THROW(
      RuntimeError,
      "ProcessGroupHetero requires ProcessGroupTB or ProcessGroupGloo");
#endif

  // Discover cross-vendor hierarchical topology AND negotiate RDMA/UCX common
  // capability mask in a single 256-byte wire AllGather over the already-open
  // persistent TCP mesh (zero Store roundtrips!).
  discoverHierarchicalTopology();

  // Publish initial liveness heartbeat before the link probe so every rank's
  // heartbeat record is visible in the store as soon as construction returns.
  publishHeartbeat(true);

  // Run 16 KiB link probe + consensus codec selection before exposing the group.
  if (req_codec == HeteroWireCodec::AUTO) {
    active_codec_.store(HeteroWireCodec::AUTO, std::memory_order_relaxed);
  } else {
    active_codec_.store(req_codec, std::memory_order_relaxed);
  }
  probeLinkAndSelectCodec();
  if (req_codec != HeteroWireCodec::AUTO) {
    active_codec_.store(req_codec, std::memory_order_relaxed);
  }

  coll_worker_ = std::thread(&ProcessGroupHetero::collWorkerLoop, this);
  p2p_send_worker_ = std::thread(&ProcessGroupHetero::p2pSendWorkerLoop, this);
  p2p_recv_worker_ = std::thread(&ProcessGroupHetero::p2pRecvWorkerLoop, this);
}

ProcessGroupHetero::~ProcessGroupHetero() {
  try {
    destroy();
  } catch (const std::exception&) {
    // Destructors must never allow teardown errors to invoke std::terminate.
  }
}

void ProcessGroupHetero::destroy() {
  if (destroyed_.exchange(true)) {
    return;
  }

  // Non-blocking teardown: never perform Store network I/O here because the
  // master TCPStore may already have closed when a non-zero rank exits, and
  // TCPStoreClientHelper::connect() retries for the store's full timeout.
  {
    std::lock_guard<std::mutex> lock(coll_q_mutex_);
    stop_coll_ = true;
  }
  coll_q_cv_.notify_all();
  {
    std::lock_guard<std::mutex> lock(p2p_send_q_mutex_);
    stop_p2p_send_ = true;
  }
  p2p_send_q_cv_.notify_all();
  {
    std::lock_guard<std::mutex> lock(p2p_recv_q_mutex_);
    stop_p2p_recv_ = true;
  }
  p2p_recv_q_cv_.notify_all();

  if (coll_worker_.joinable()) {
    coll_worker_.join();
  }
  if (p2p_send_worker_.joinable()) {
    p2p_send_worker_.join();
  }
  if (p2p_recv_worker_.joinable()) {
    p2p_recv_worker_.join();
  }

  // Release DMA streams and deregister RDMA MRs BEFORE releasing pinned memory
  // and BEFORE destroying the RDMA protection domain / transport.
  if (coll_lane_) {
    coll_lane_->reset();
  }
  if (p2p_send_lane_) {
    p2p_send_lane_->reset();
  }
  if (p2p_recv_lane_) {
    p2p_recv_lane_->reset();
  }
  if (rdma_transport_) {
    rdma_transport_->shutdown();
    rdma_transport_.reset();
  }
  rdma_mr_.reset();

#ifdef TP_USE_TB
  if (c2c_tb_) {
    c2c_tb_->destroy();
    c2c_tb_.reset();
  }
  if (intra_tb_) {
    intra_tb_->destroy();
    intra_tb_.reset();
  }
  if (tb_) {
    tb_->destroy();
    tb_.reset();
  }
#elif defined(USE_P10D_GLOO)
  c2c_gloo_.reset();
  intra_gloo_.reset();
  gloo_.reset();
#endif
}

void ProcessGroupHetero::setTimeout(std::chrono::milliseconds timeout) {
  options_.timeout = timeout;
#ifdef TP_USE_TB
  if (tb_) {
    tb_->setTimeout(timeout);
  }
  if (intra_tb_) {
    intra_tb_->setTimeout(timeout);
  }
  if (c2c_tb_) {
    c2c_tb_->setTimeout(timeout);
  }
#elif defined(USE_P10D_GLOO)
  if (gloo_) {
    gloo_->setTimeout(timeout);
  }
  if (intra_gloo_) {
    intra_gloo_->setTimeout(timeout);
  }
  if (c2c_gloo_) {
    c2c_gloo_->setTimeout(timeout);
  }
#endif
}

std::string ProcessGroupHetero::activeTransport() const {
  if (rdma_transport_ && rdma_transport_->isActive()) {
    return rdma_transport_->providerName();
  }
#ifdef TP_USE_TB
  if (tb_) {
    return tb_->activeTransport();
  }
#elif defined(USE_P10D_GLOO)
  if (gloo_) {
    return "gloo_tcp";
  }
#endif
  return "none";
}

std::string ProcessGroupHetero::activeCodec() const {
  return wireCodecName(active_codec_.load(std::memory_order_relaxed));
}

void ProcessGroupHetero::setWireCodec(HeteroWireCodec codec) {
  if (codec == HeteroWireCodec::AUTO) {
    const HeteroWireCodec resolved =
        (size_ > 1 && link_bw_mbps_ > 0.0 &&
         link_bw_mbps_ < kHeteroAutoCompressBwThresholdMbps)
        ? HeteroWireCodec::INT8_BLOCK
        : HeteroWireCodec::NONE;
    active_codec_.store(resolved, std::memory_order_relaxed);
    return;
  }
  active_codec_.store(codec, std::memory_order_relaxed);
}

void ProcessGroupHetero::setChunkBytes(size_t bytes) {
  chunk_bytes_.store(clampChunkBytes(bytes), std::memory_order_relaxed);
}

HeteroNativeStats ProcessGroupHetero::getStats() const {
  HeteroNativeStats st;
  st.active_transport = activeTransport();
  st.active_codec = activeCodec();
  st.link_rtt_ms = link_rtt_ms_;
  st.link_bw_mbps = link_bw_mbps_;
  st.collectives = stat_collectives_.load(std::memory_order_relaxed);
  st.pipeline_chunks = stat_pipeline_chunks_.load(std::memory_order_relaxed);
  st.bytes_staged_d2h = stat_bytes_staged_d2h_.load(std::memory_order_relaxed);
  st.bytes_staged_h2d = stat_bytes_staged_h2d_.load(std::memory_order_relaxed);
  st.pinned_staging_hits =
      stat_pinned_staging_hits_.load(std::memory_order_relaxed);
  st.bytes_wire_raw = stat_bytes_wire_raw_.load(std::memory_order_relaxed);
  st.bytes_wire_compressed =
      stat_bytes_wire_compressed_.load(std::memory_order_relaxed);
  st.kv_transfers = stat_kv_transfers_.load(std::memory_order_relaxed);
  st.rdma_ucx_available = rdma_caps_.available;
  st.rdma_devices = rdma_caps_.devices;
  st.hierarchical_active = topo_.hierarchical_active;
  st.num_vendor_domains = topo_.num_domains;
  st.domain_device = topo_.domain_device;
  st.domain_size = static_cast<int>(topo_.domain_ranks.size());
  st.is_domain_leader = topo_.is_domain_leader;
  st.intra_collectives = stat_intra_collectives_.load(std::memory_order_relaxed);
  st.c2c_collectives = stat_c2c_collectives_.load(std::memory_order_relaxed);
  if (rdma_transport_) {
    const auto r = rdma_transport_->stats();
    st.rdma_data_plane_provider = r.provider;
    st.gpudirect_rdma_active = r.gpudirect_rdma_enabled && r.active;
    st.onesided_kv_puts = r.onesided_puts;
    st.bytes_onesided_kv = r.bytes_onesided_put;
    st.bytes_gpudirect_rdma = r.bytes_gpudirect_rdma;
  }
  return st;
}

HeteroTopologyInfo ProcessGroupHetero::topology() const {
  return topo_;
}

RdmaUcxCapabilities ProcessGroupHetero::probeRdmaUcxCapabilities() {
  return ::tensorplay::distributed::probeRdmaUcxCapabilities();
}

std::vector<HeteroDeviceAdapterInfo> ProcessGroupHetero::listDeviceAdapters() {
  return ::tensorplay::distributed::listHeteroDeviceAdapters();
}

// ---------------------------------------------------------------------------
// Hierarchical Cross-Vendor Topology Discovery & Sub-Communicators
// ---------------------------------------------------------------------------

void ProcessGroupHetero::discoverHierarchicalTopology() {
  topo_ = HeteroTopologyInfo{};
  topo_.rank = rank_;
  topo_.world_size = size_;
  topo_.local_device = local_device_;
  topo_.domain_device = local_device_;
  topo_.preferred_intra_backend = preferredNativeCclBackend(local_device_);

  if (size_ <= 1) {
    topo_.rank_devices[0] = local_device_;
    topo_.domain_id = 0;
    topo_.num_domains = 1;
    topo_.domain_ranks = {0};
    topo_.domain_local_rank = 0;
    topo_.domain_leader = 0;
    topo_.is_domain_leader = true;
    topo_.leader_ranks = {0};
    topo_.hierarchical_active = false;
    return;
  }

  // Single 1-RTT AllGather over the already-open persistent TCP mesh exchanges
  // (device_family, hostname, rdma_cap_mask) across all ranks with ZERO Store
  // roundtrips — cutting WAN group initialization time by ~10x!
  std::string local_host = "host";
#if !defined(_WIN32)
  {
    char hbuf[256] = {};
    if (::gethostname(hbuf, sizeof(hbuf) - 1) == 0 && hbuf[0]) {
      local_host = hbuf;
    }
  }
#endif
  const uint32_t local_rdma_mask =
      HeteroRdmaTransport::probeLocalMask(options_.rdma_provider);
  constexpr size_t kBootSlotBytes = 256;
  std::vector<uint8_t> send_slot(kBootSlotBytes, 0);
  std::vector<uint8_t> all_slots(kBootSlotBytes * static_cast<size_t>(size_), 0);
  const std::string rec = local_device_ + "|" + local_host + "|" +
      std::to_string(local_rdma_mask);
  const size_t copy_len = std::min(rec.size(), kBootSlotBytes - 1);
  std::memcpy(send_slot.data(), rec.data(), copy_len);

  Tensor in_t = wrapHostBytes(send_slot.data(), kBootSlotBytes);
  Tensor out_t = wrapHostBytes(all_slots.data(), all_slots.size());
  wireAllGatherSingleSync(out_t, in_t, options_.timeout);

  std::unordered_map<std::string, std::vector<int>> by_dev;
  std::unordered_map<int, std::string> rank_hosts;
  uint32_t common_rdma_mask = local_rdma_mask;
  for (int r = 0; r < size_; ++r) {
    const char* slot_c =
        reinterpret_cast<const char*>(all_slots.data() + static_cast<size_t>(r) * kBootSlotBytes);
    const std::string s(slot_c, strnlen(slot_c, kBootSlotBytes));
    const auto p1 = s.find('|');
    const auto p2 = (p1 != std::string::npos) ? s.find('|', p1 + 1) : std::string::npos;
    const std::string dev = toLowerCopy(
        (p1 != std::string::npos) ? s.substr(0, p1) : local_device_);
    const std::string hname = (p1 != std::string::npos && p2 != std::string::npos)
        ? s.substr(p1 + 1, p2 - p1 - 1)
        : std::string("host");
    const uint32_t rmask = (p2 != std::string::npos)
        ? static_cast<uint32_t>(std::strtoul(s.substr(p2 + 1).c_str(), nullptr, 10))
        : 0u;
    topo_.rank_devices[r] = dev;
    rank_hosts[r] = hname;
    by_dev[dev].push_back(r);
    common_rdma_mask &= rmask;
  }

  // Instantiate optional RDMA/UCX data plane with the already-negotiated mask
  // (0 Store calls when common_rdma_mask == 0!).
  {
    auto rdma_store = std::make_shared<PrefixStore>(
        "hetero_rdma_dp/" + options_.group_name, store_);
    rdma_transport_ = std::make_unique<HeteroRdmaTransport>(
        std::move(rdma_store),
        rank_,
        size_,
        options_.group_name,
        options_.rdma_provider,
        options_.timeout,
        static_cast<int64_t>(common_rdma_mask));
  }

  // Deterministic ordering of vendor domains by lowest rank in each domain.
  struct DomainGroup {
    std::string dev;
    std::vector<int> ranks;
  };
  std::vector<DomainGroup> domains;
  domains.reserve(by_dev.size());
  for (auto& kv : by_dev) {
    std::sort(kv.second.begin(), kv.second.end());
    domains.push_back(DomainGroup{kv.first, std::move(kv.second)});
  }
  std::sort(
      domains.begin(),
      domains.end(),
      [](const DomainGroup& a, const DomainGroup& b) {
        return a.ranks.front() < b.ranks.front();
      });

  topo_.num_domains = static_cast<int>(domains.size());
  topo_.leader_ranks.clear();
  for (int d = 0; d < topo_.num_domains; ++d) {
    topo_.leader_ranks.push_back(domains[static_cast<size_t>(d)].ranks.front());
    const auto& rlist = domains[static_cast<size_t>(d)].ranks;
    auto it = std::find(rlist.begin(), rlist.end(), rank_);
    if (it != rlist.end()) {
      topo_.domain_id = d;
      topo_.domain_device = domains[static_cast<size_t>(d)].dev;
      topo_.domain_ranks = rlist;
      topo_.domain_local_rank = static_cast<int>(std::distance(rlist.begin(), it));
      topo_.domain_leader = rlist.front();
      topo_.is_domain_leader = (rank_ == topo_.domain_leader);
      topo_.preferred_intra_backend =
          preferredNativeCclBackend(topo_.domain_device);
    }
  }

  bool enable_hier = options_.enable_hierarchical;
  if (const char* env = std::getenv("TP_HETERO_HIERARCHICAL"); env && env[0]) {
    const std::string v = toLowerCopy(env);
    enable_hier = !(v == "0" || v == "false" || v == "off" || v == "no");
  }

  // Build dedicated intra-domain & cross-vendor leader sub-communicators when
  // there are multiple vendor domains AND at least one domain has >1 rank.
  if (enable_hier && topo_.num_domains > 1 && size_ > topo_.num_domains) {
#ifdef TP_USE_TB
    auto makeSubTb = [&](const std::string& sub_pfx,
                         int sub_rank,
                         int sub_size) {
      auto sub_store = std::make_shared<PrefixStore>(sub_pfx, store_);
      TBOptions sub_opts;
      sub_opts.timeout = options_.timeout;
      sub_opts.group_name = sub_pfx;
      if (!options_.interface_addr.empty()) {
        sub_opts.interface_addr = options_.interface_addr;
      } else if (const char* env = std::getenv("TP_TB_ADDR"); env && env[0]) {
        sub_opts.interface_addr = env;
      }
      std::string tr = toLowerCopy(options_.transport);
      if (const char* env = std::getenv("TP_TB_TRANSPORT"); env && env[0]) {
        tr = toLowerCopy(env);
      }
      sub_opts.transport =
          (tr == "rdma" || tr == "tcp" || tr == "auto") ? tr : "auto";
      return std::make_unique<ProcessGroupTB>(
          std::move(sub_store), sub_rank, sub_size, std::move(sub_opts));
    };

    if (topo_.domain_ranks.size() > 1) {
      bool same_host_domain = true;
      const std::string& ref_host = rank_hosts[topo_.domain_ranks.front()];
      for (int r : topo_.domain_ranks) {
        if (rank_hosts[r] != ref_host) {
          same_host_domain = false;
          break;
        }
      }
      auto intra_store = std::make_shared<PrefixStore>(
          "hetero_intra/" + options_.group_name + "/d" +
              std::to_string(topo_.domain_id),
          store_);
      TBOptions intra_opts;
      intra_opts.timeout = options_.timeout;
      intra_opts.group_name = "hetero_intra/" + options_.group_name + "/d" +
          std::to_string(topo_.domain_id);
      if (same_host_domain) {
        // All domain peers live on the same host: keep intra-domain traffic
        // strictly on local loopback (never bouncing through NAT/SSH tunnels).
        intra_opts.interface_addr = "127.0.0.1";
      } else if (!options_.interface_addr.empty()) {
        intra_opts.interface_addr = options_.interface_addr;
      } else if (const char* env = std::getenv("TP_TB_ADDR"); env && env[0]) {
        intra_opts.interface_addr = env;
      }
      std::string tr = toLowerCopy(options_.transport);
      if (const char* env = std::getenv("TP_TB_TRANSPORT"); env && env[0]) {
        tr = toLowerCopy(env);
      }
      intra_opts.transport =
          (tr == "rdma" || tr == "tcp" || tr == "auto") ? tr : "auto";
      intra_tb_ = std::make_unique<ProcessGroupTB>(
          std::move(intra_store),
          topo_.domain_local_rank,
          static_cast<int>(topo_.domain_ranks.size()),
          std::move(intra_opts));
    }
    if (topo_.is_domain_leader) {
      c2c_tb_ = makeSubTb(
          "hetero_c2c/" + options_.group_name,
          topo_.domain_id,
          topo_.num_domains);
    }
    topo_.hierarchical_active = true;
#elif defined(USE_P10D_GLOO)
    auto makeSubGloo = [&](const std::string& sub_pfx,
                           int sub_rank,
                           int sub_size) {
      auto sub_store = std::make_shared<PrefixStore>(sub_pfx, store_);
      GlooOptions sub_opts;
      sub_opts.timeout = options_.timeout;
      sub_opts.group_name = sub_pfx;
      sub_opts.devices.push_back(ProcessGroupGloo::createDefaultDevice(false));
      return std::make_unique<ProcessGroupGloo>(
          std::move(sub_store), sub_rank, sub_size, std::move(sub_opts));
    };
    if (topo_.domain_ranks.size() > 1) {
      intra_gloo_ = makeSubGloo(
          "hetero_intra/" + options_.group_name + "/d" +
              std::to_string(topo_.domain_id),
          topo_.domain_local_rank,
          static_cast<int>(topo_.domain_ranks.size()));
    }
    if (topo_.is_domain_leader) {
      c2c_gloo_ = makeSubGloo(
          "hetero_c2c/" + options_.group_name,
          topo_.domain_id,
          topo_.num_domains);
    }
    topo_.hierarchical_active = true;
#endif
  }
}

// ---------------------------------------------------------------------------
// Construction-time 16 KiB Link RTT/BW Probe & Consensus Codec Selection
// ---------------------------------------------------------------------------

void ProcessGroupHetero::probeLinkAndSelectCodec() {
  if (size_ <= 1) {
    link_rtt_ms_ = 0.0;
    link_bw_mbps_ = 0.0;
    if (active_codec_.load(std::memory_order_relaxed) == HeteroWireCodec::AUTO) {
      active_codec_.store(HeteroWireCodec::NONE, std::memory_order_relaxed);
    }
    return;
  }

  std::vector<uint8_t> buf(kProbePayloadBytes, 0x5Au);
  Tensor probe_t = wrapHostBytes(buf.data(), buf.size());
  double worst_rtt_ms = 0.0;
  double min_bw_mbps = std::numeric_limits<double>::infinity();

  if (rank_ == 0) {
    for (int peer = 1; peer < size_; ++peer) {
      const auto t0 = std::chrono::steady_clock::now();
      wireSendSync(probe_t, peer, static_cast<int>(kTagProbe));
      wireRecvSync(probe_t, peer, static_cast<int>(kTagProbe));
      const auto t1 = std::chrono::steady_clock::now();
      const double elapsed_s =
          std::chrono::duration<double>(t1 - t0).count();
      const double rtt_ms = elapsed_s * 1000.0;
      const double bw_mbps =
          (elapsed_s > 1e-9)
              ? ((2.0 * static_cast<double>(kProbePayloadBytes) * 8.0 / 1e6) /
                 elapsed_s)
              : 100000.0;
      if (rtt_ms > worst_rtt_ms) {
        worst_rtt_ms = rtt_ms;
      }
      if (bw_mbps < min_bw_mbps) {
        min_bw_mbps = bw_mbps;
      }
      std::lock_guard<std::mutex> lock(peer_tracker_->mutex);
      peer_tracker_->peers[static_cast<size_t>(peer)].rtt_ms = rtt_ms;
    }
  } else {
    wireRecvSync(probe_t, 0, static_cast<int>(kTagProbe));
    wireSendSync(probe_t, 0, static_cast<int>(kTagProbe));
  }

  // Broadcast rank 0's probe summary so every rank deterministically agrees on
  // link metrics and AUTO codec selection.
  uint8_t ctrl[24] = {};
  if (rank_ == 0) {
    if (!std::isfinite(min_bw_mbps)) {
      min_bw_mbps = 0.0;
    }
    const HeteroWireCodec chosen =
        (min_bw_mbps > 0.0 && min_bw_mbps < kHeteroAutoCompressBwThresholdMbps)
        ? HeteroWireCodec::INT8_BLOCK
        : HeteroWireCodec::NONE;
    storeLEDouble(ctrl + 0, worst_rtt_ms);
    storeLEDouble(ctrl + 8, min_bw_mbps);
    ctrl[16] = static_cast<uint8_t>(chosen);
  }
  Tensor ctrl_t = wrapHostBytes(ctrl, sizeof(ctrl));
  wireBroadcastSync(ctrl_t, 0, options_.timeout);

  link_rtt_ms_ = loadLEDouble(ctrl + 0);
  link_bw_mbps_ = loadLEDouble(ctrl + 8);
  const auto decided = static_cast<HeteroWireCodec>(ctrl[16]);
  if (active_codec_.load(std::memory_order_relaxed) == HeteroWireCodec::AUTO) {
    active_codec_.store(decided, std::memory_order_relaxed);
  }
}

// ---------------------------------------------------------------------------
// Elastic Liveness (non-blocking Store heartbeat, clock-skew-immune)
// ---------------------------------------------------------------------------

void ProcessGroupHetero::publishHeartbeat(bool alive) {
  if (!store_) {
    return;
  }
  const uint64_t seq = hb_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
  std::ostringstream oss;
  oss << (alive ? "1" : "0") << '|' << seq << '|' << local_device_ << '|'
      << link_rtt_ms_ << '|' << systemNowMs();
  const std::string payload = oss.str();
  const std::string key =
      "hetero_meta/" + options_.group_name + "/hb/" + std::to_string(rank_);
  try {
    store_->set(
        key, std::vector<uint8_t>(payload.begin(), payload.end()));
  } catch (const std::exception&) {
    // Store may throw tensorplay::Exception or std::runtime_error during
    // remote master shutdown or peer failure; never crash heartbeat/teardown.
  }
}

std::unordered_map<int, PeerHealthInfo> ProcessGroupHetero::peerLiveness(
    int64_t timeout_ms) {
  (void)timeout_ms;
  if (!destroyed_.load(std::memory_order_relaxed)) {
    publishHeartbeat(true);
  }

  const int64_t now_steady = steadyNowMs();
  const int64_t now_sys = systemNowMs();
  std::unordered_map<int, PeerHealthInfo> result;

  for (int r = 0; r < size_; ++r) {
    PeerHealthInfo info;
    info.rank = r;
    if (r == rank_) {
      info.alive = !destroyed_.load(std::memory_order_relaxed);
      info.device = local_device_;
      info.rtt_ms = 0.0;
      info.last_heartbeat_ms = now_sys;
      result[r] = std::move(info);
      continue;
    }

    const std::string key =
        "hetero_meta/" + options_.group_name + "/hb/" + std::to_string(r);
    std::vector<uint8_t> raw;
    bool store_ok = true;
    try {
      raw = store_->get(key);
    } catch (const std::exception&) {
      store_ok = false;
    }

    if (!store_ok || raw.empty()) {
      info.alive = false;
      info.device = "unknown";
      info.rtt_ms = link_rtt_ms_;
      info.last_heartbeat_ms = 0;
      result[r] = std::move(info);
      continue;
    }

    const std::string text(raw.begin(), raw.end());
    // Parse "alive|seq|device|rtt_ms|epoch_ms".
    std::array<std::string, 5> parts;
    size_t start = 0;
    for (size_t idx = 0; idx < 5; ++idx) {
      const size_t sep = text.find('|', start);
      if (sep == std::string::npos) {
        parts[idx] = text.substr(start);
        break;
      }
      parts[idx] = text.substr(start, sep - start);
      start = sep + 1;
    }

    const bool flag_alive = (parts[0] == "1");
    uint64_t peer_seq = 0;
    try {
      if (!parts[1].empty()) {
        peer_seq = std::stoull(parts[1]);
      }
    } catch (const std::exception&) {
      peer_seq = 0;
    }
    const std::string peer_dev = parts[2].empty() ? "unknown" : parts[2];
    double peer_rtt = link_rtt_ms_;
    try {
      if (!parts[3].empty()) {
        const double parsed = std::stod(parts[3]);
        if (parsed > 0.0) {
          peer_rtt = parsed;
        }
      }
    } catch (const std::exception&) {
      peer_rtt = link_rtt_ms_;
    }
    int64_t peer_epoch = 0;
    try {
      if (!parts[4].empty()) {
        peer_epoch = std::stoll(parts[4]);
      }
    } catch (const std::exception&) {
      peer_epoch = 0;
    }

    std::lock_guard<std::mutex> lock(peer_tracker_->mutex);
    auto& obs = peer_tracker_->peers[static_cast<size_t>(r)];
    obs.device = peer_dev;
    if (obs.rtt_ms <= 0.0) {
      obs.rtt_ms = peer_rtt;
    }
    if (!obs.ever_seen || peer_seq > obs.last_seq) {
      obs.ever_seen = true;
      obs.last_seq = peer_seq;
      obs.last_seen_steady_ms = now_steady;
    }
    info.alive = flag_alive;
    info.device = obs.device;
    info.rtt_ms = obs.rtt_ms;
    info.last_heartbeat_ms = peer_epoch;
    result[r] = std::move(info);
  }
  return result;
}

bool ProcessGroupHetero::checkHealth(int64_t timeout_ms) {
  if (destroyed_.load(std::memory_order_relaxed)) {
    return false;
  }
  const auto peers = peerLiveness(timeout_ms);
  for (const auto& kv : peers) {
    if (!kv.second.alive) {
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Worker thread loops & queuing
// ---------------------------------------------------------------------------

void ProcessGroupHetero::collWorkerLoop() {
  for (;;) {
    QueueItem item;
    {
      std::unique_lock<std::mutex> lock(coll_q_mutex_);
      coll_q_cv_.wait(lock, [this]() { return stop_coll_ || !coll_q_.empty(); });
      if (stop_coll_ && coll_q_.empty()) {
        return;
      }
      item = std::move(coll_q_.front());
      coll_q_.pop_front();
    }
    try {
      const int src = item.fn();
      item.work->finish(src);
    } catch (...) {
      item.work->finishWithError(std::current_exception());
    }
  }
}

void ProcessGroupHetero::p2pSendWorkerLoop() {
  for (;;) {
    QueueItem item;
    {
      std::unique_lock<std::mutex> lock(p2p_send_q_mutex_);
      p2p_send_q_cv_.wait(
          lock, [this]() { return stop_p2p_send_ || !p2p_send_q_.empty(); });
      if (stop_p2p_send_ && p2p_send_q_.empty()) {
        return;
      }
      item = std::move(p2p_send_q_.front());
      p2p_send_q_.pop_front();
    }
    try {
      const int src = item.fn();
      item.work->finish(src);
    } catch (...) {
      item.work->finishWithError(std::current_exception());
    }
  }
}

void ProcessGroupHetero::p2pRecvWorkerLoop() {
  for (;;) {
    QueueItem item;
    {
      std::unique_lock<std::mutex> lock(p2p_recv_q_mutex_);
      p2p_recv_q_cv_.wait(
          lock, [this]() { return stop_p2p_recv_ || !p2p_recv_q_.empty(); });
      if (stop_p2p_recv_ && p2p_recv_q_.empty()) {
        return;
      }
      item = std::move(p2p_recv_q_.front());
      p2p_recv_q_.pop_front();
    }
    try {
      const int src = item.fn();
      item.work->finish(src);
    } catch (...) {
      item.work->finishWithError(std::current_exception());
    }
  }
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::enqueueColl(
    std::string op_name,
    std::vector<Tensor> outputs,
    std::function<int()> fn) {
  auto work = std::make_shared<WorkHetero>(std::move(op_name), std::move(outputs));
  {
    std::lock_guard<std::mutex> lock(coll_q_mutex_);
    if (stop_coll_ || destroyed_.load(std::memory_order_relaxed)) {
      TP_THROW(RuntimeError, "ProcessGroupHetero: process group has been destroyed");
    }
    seq_.fetch_add(1, std::memory_order_relaxed);
    stat_collectives_.fetch_add(1, std::memory_order_relaxed);
    coll_q_.push_back(QueueItem{work, std::move(fn)});
  }
  coll_q_cv_.notify_one();
  return work;
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::enqueueP2PSend(
    std::string op_name,
    std::vector<Tensor> outputs,
    std::function<int()> fn) {
  auto work = std::make_shared<WorkHetero>(std::move(op_name), std::move(outputs));
  {
    std::lock_guard<std::mutex> lock(p2p_send_q_mutex_);
    if (stop_p2p_send_ || destroyed_.load(std::memory_order_relaxed)) {
      TP_THROW(RuntimeError, "ProcessGroupHetero: process group has been destroyed");
    }
    seq_.fetch_add(1, std::memory_order_relaxed);
    stat_collectives_.fetch_add(1, std::memory_order_relaxed);
    p2p_send_q_.push_back(QueueItem{work, std::move(fn)});
  }
  p2p_send_q_cv_.notify_one();
  return work;
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::enqueueP2PRecv(
    std::string op_name,
    std::vector<Tensor> outputs,
    std::function<int()> fn) {
  auto work = std::make_shared<WorkHetero>(std::move(op_name), std::move(outputs));
  {
    std::lock_guard<std::mutex> lock(p2p_recv_q_mutex_);
    if (stop_p2p_recv_ || destroyed_.load(std::memory_order_relaxed)) {
      TP_THROW(RuntimeError, "ProcessGroupHetero: process group has been destroyed");
    }
    seq_.fetch_add(1, std::memory_order_relaxed);
    stat_collectives_.fetch_add(1, std::memory_order_relaxed);
    p2p_recv_q_.push_back(QueueItem{work, std::move(fn)});
  }
  p2p_recv_q_cv_.notify_one();
  return work;
}

// ---------------------------------------------------------------------------
// Low-level wire adapters (ProcessGroupTB on Linux/macOS, Gloo on Windows)
// ---------------------------------------------------------------------------

void ProcessGroupHetero::wireSendSync(
    const Tensor& host_tensor,
    int dst,
    int tag) {
  if (rdma_transport_ && rdma_transport_->isActive()) {
    if (rdma_transport_->sendBytes(
            dst,
            static_cast<uint64_t>(static_cast<uint32_t>(tag)),
            host_tensor.data_ptr(),
            tensorByteSize(host_tensor))) {
      return;
    }
  }
#ifdef TP_USE_TB
  tb_->sendSync(host_tensor, dst, tag);
#elif defined(USE_P10D_GLOO)
  gloo_->sendSync(host_tensor, dst, tag);
#endif
}

int ProcessGroupHetero::wireRecvSync(Tensor& host_tensor, int src, int tag) {
  if (rdma_transport_ && rdma_transport_->isActive()) {
    if (rdma_transport_->recvBytes(
            src,
            static_cast<uint64_t>(static_cast<uint32_t>(tag)),
            host_tensor.data_ptr(),
            tensorByteSize(host_tensor))) {
      return src;
    }
  }
#ifdef TP_USE_TB
  return tb_->recvSync(host_tensor, src, tag);
#elif defined(USE_P10D_GLOO)
  return gloo_->recvSync(host_tensor, src, tag);
#endif
}

int ProcessGroupHetero::wireRecvAnysourceSync(Tensor& host_tensor, int tag) {
#ifdef TP_USE_TB
  return tb_->recvAnysourceSync(host_tensor, tag);
#elif defined(USE_P10D_GLOO)
  return gloo_->recvAnysourceSync(host_tensor, tag);
#endif
}

void ProcessGroupHetero::wireBroadcastSync(
    Tensor& host_tensor,
    int root_rank,
    std::chrono::milliseconds timeout) {
  std::vector<Tensor> v{host_tensor};
#ifdef TP_USE_TB
  tb_->broadcast(v, root_rank, 0, timeout)->wait();
#elif defined(USE_P10D_GLOO)
  gloo_->broadcast(v, root_rank, 0, timeout)->wait();
#endif
}

void ProcessGroupHetero::wireAllReduceSync(
    Tensor& host_tensor,
    const ReduceOp& op,
    std::chrono::milliseconds timeout) {
  // Automatic two-level hierarchical reduction when multiple vendor domains
  // exist and at least one domain contains >1 rank:
  //   1) Intra-domain reduce -> domain leader (keeps intra-vendor traffic local)
  //   2) Inter-domain C2C allreduce across domain leaders ONLY
  //   3) Intra-domain broadcast <- domain leader
  // For AVG, reduce with SUM across both levels and divide once by `size_` so
  // domains with unequal rank counts (e.g. 4xCUDA + 2xMPS) stay mathematically exact.
  const bool hier_eligible = topo_.hierarchical_active &&
      (op.op() == ReduceOp::SUM || op.op() == ReduceOp::AVG ||
       op.op() == ReduceOp::PRODUCT || op.op() == ReduceOp::MIN ||
       op.op() == ReduceOp::MAX);
  if (hier_eligible) {
    const bool is_avg = (op.op() == ReduceOp::AVG);
    const ReduceOp wire_op = is_avg ? ReduceOp(ReduceOp::SUM) : op;
    std::vector<Tensor> v{host_tensor};
#ifdef TP_USE_TB
    if (intra_tb_) {
      intra_tb_->reduce(v, 0, 0, wire_op, timeout)->wait();
      stat_intra_collectives_.fetch_add(1, std::memory_order_relaxed);
    }
    if (topo_.is_domain_leader && c2c_tb_) {
      c2c_tb_->allreduce(v, wire_op, timeout)->wait();
      stat_c2c_collectives_.fetch_add(1, std::memory_order_relaxed);
    }
    if (intra_tb_) {
      intra_tb_->broadcast(v, 0, 0, timeout)->wait();
      stat_intra_collectives_.fetch_add(1, std::memory_order_relaxed);
    }
#elif defined(USE_P10D_GLOO)
    if (intra_gloo_) {
      intra_gloo_->reduce(v, 0, 0, wire_op, timeout)->wait();
      stat_intra_collectives_.fetch_add(1, std::memory_order_relaxed);
    }
    if (topo_.is_domain_leader && c2c_gloo_) {
      c2c_gloo_->allreduce(v, wire_op, timeout)->wait();
      stat_c2c_collectives_.fetch_add(1, std::memory_order_relaxed);
    }
    if (intra_gloo_) {
      intra_gloo_->broadcast(v, 0, 0, timeout)->wait();
      stat_intra_collectives_.fetch_add(1, std::memory_order_relaxed);
    }
#endif
    if (is_avg && size_ > 1) {
      const DType dt = host_tensor.dtype();
      const size_t n = static_cast<size_t>(host_tensor.numel());
      const double inv = 1.0 / static_cast<double>(size_);
      if (dt == DType::Float32) {
        auto* p = static_cast<float*>(host_tensor.data_ptr());
        const float inv_f = static_cast<float>(inv);
        for (size_t i = 0; i < n; ++i) p[i] *= inv_f;
      } else if (dt == DType::Float64) {
        auto* p = static_cast<double*>(host_tensor.data_ptr());
        for (size_t i = 0; i < n; ++i) p[i] *= inv;
      } else if (dt == DType::Float16 || dt == DType::BFloat16) {
        std::vector<float> tmp(n);
        loadBlockToF32(host_tensor.data_ptr(), dt, 0, n, tmp.data());
        const float inv_f = static_cast<float>(inv);
        for (size_t i = 0; i < n; ++i) tmp[i] *= inv_f;
        storeBlockFromF32(tmp.data(), n, dt, host_tensor.data_ptr(), 0);
      }
    }
    return;
  }

  std::vector<Tensor> v{host_tensor};
#ifdef TP_USE_TB
  tb_->allreduce(v, op, timeout)->wait();
#elif defined(USE_P10D_GLOO)
  gloo_->allreduce(v, op, timeout)->wait();
#endif
}

void ProcessGroupHetero::wireReduceSync(
    Tensor& host_tensor,
    int root_rank,
    const ReduceOp& op,
    std::chrono::milliseconds timeout) {
  std::vector<Tensor> v{host_tensor};
#ifdef TP_USE_TB
  tb_->reduce(v, root_rank, 0, op, timeout)->wait();
#elif defined(USE_P10D_GLOO)
  gloo_->reduce(v, root_rank, 0, op, timeout)->wait();
#endif
}

void ProcessGroupHetero::wireAllGatherSingleSync(
    Tensor& host_out,
    Tensor& host_in,
    std::chrono::milliseconds timeout) {
#ifdef TP_USE_TB
  tb_->all_gather_single(host_out, host_in, timeout)->wait();
#elif defined(USE_P10D_GLOO)
  gloo_->all_gather_single(host_out, host_in, timeout)->wait();
#endif
}

void ProcessGroupHetero::wireGatherSingleSync(
    Tensor& host_out,
    Tensor& host_in,
    int root_rank,
    std::chrono::milliseconds timeout) {
#ifdef TP_USE_TB
  tb_->gather_single(host_out, host_in, root_rank, timeout)->wait();
#elif defined(USE_P10D_GLOO)
  gloo_->gather_single(host_out, host_in, root_rank, timeout)->wait();
#endif
}

void ProcessGroupHetero::wireScatterSync(
    Tensor& host_out,
    std::vector<Tensor>& host_ins,
    int root_rank,
    std::chrono::milliseconds timeout) {
  std::vector<Tensor> outs{host_out};
  std::vector<std::vector<Tensor>> ins;
  if (rank_ == root_rank) {
    ins.push_back(host_ins);
  }
#ifdef TP_USE_TB
  tb_->scatter(outs, ins, root_rank, timeout)->wait();
#elif defined(USE_P10D_GLOO)
  gloo_->scatter(outs, ins, root_rank, timeout)->wait();
#endif
}

void ProcessGroupHetero::wireReduceScatterSingleSync(
    Tensor& host_out,
    Tensor& host_in,
    const ReduceOp& op,
    std::chrono::milliseconds timeout) {
#ifdef TP_USE_TB
  tb_->reduce_scatter_single(host_out, host_in, op, timeout)->wait();
#elif defined(USE_P10D_GLOO)
  gloo_->reduce_scatter_single(host_out, host_in, op, timeout)->wait();
#endif
}

void ProcessGroupHetero::wireAllToAllSingleSync(
    Tensor& host_out,
    Tensor& host_in,
    const std::vector<int64_t>& output_counts,
    const std::vector<int64_t>& input_counts,
    std::chrono::milliseconds timeout) {
#ifdef TP_USE_TB
  tb_->all_to_all_single(host_out, host_in, output_counts, input_counts, timeout)
      ->wait();
#elif defined(USE_P10D_GLOO)
  gloo_->all_to_all_single(host_out, host_in, output_counts, input_counts, timeout)
      ->wait();
#endif
}

void ProcessGroupHetero::wireAllToAllSync(
    std::vector<Tensor>& host_outs,
    std::vector<Tensor>& host_ins,
    std::chrono::milliseconds timeout) {
#ifdef TP_USE_TB
  tb_->alltoall(host_outs, host_ins, timeout)->wait();
#elif defined(USE_P10D_GLOO)
  gloo_->alltoall(host_outs, host_ins, timeout)->wait();
#endif
}

void ProcessGroupHetero::wireBarrierSync(std::chrono::milliseconds timeout) {
#ifdef TP_USE_TB
  tb_->barrierSync(timeout);
#elif defined(USE_P10D_GLOO)
  gloo_->barrierSync(timeout);
#endif
}

// ---------------------------------------------------------------------------
// Core Pipelined Execution Kernels (worker threads, outside the Python GIL)
// ---------------------------------------------------------------------------

void ProcessGroupHetero::runAllReduceSingle(
    Tensor& tensor,
    const ReduceOp& op,
    std::chrono::milliseconds timeout,
    StagingLane& lane) {
  const size_t numel = static_cast<size_t>(tensor.numel());
  const DType dtype = tensor.dtype();
  const size_t elem_sz = elementSize(dtype);
  const size_t total_bytes = numel * elem_sz;
  if (numel == 0 || total_bytes == 0) {
    return;
  }

  const Device dev = tensor.device();
  const bool direct = isDirectHostAccessible(dev);
  const size_t c_bytes = chunk_bytes_.load(std::memory_order_relaxed);
  const size_t chunk_elems = computeChunkElems(c_bytes, dtype);
  const size_t num_chunks = (numel + chunk_elems - 1) / chunk_elems;

  const HeteroWireCodec codec = active_codec_.load(std::memory_order_relaxed);
  const bool use_compress = compress_allreduce_.load(std::memory_order_relaxed) &&
      codec != HeteroWireCodec::NONE && isCodecEligible(dtype) && size_ > 1 &&
      (op.op() == ReduceOp::SUM || op.op() == ReduceOp::AVG);

  auto* base_ptr = static_cast<uint8_t*>(tensor.data_ptr());

  if (direct) {
    for (size_t k = 0; k < num_chunks; ++k) {
      const size_t elem_off = k * chunk_elems;
      const size_t cur_elems = std::min(chunk_elems, numel - elem_off);
      const size_t cur_bytes = cur_elems * elem_sz;
      uint8_t* chunk_ptr = base_ptr + elem_off * elem_sz;

      if (!use_compress) {
        Tensor view =
            wrapHostBuffer(chunk_ptr, static_cast<int64_t>(cur_elems), dtype);
        wireAllReduceSync(view, op, timeout);
        stat_bytes_wire_raw_.fetch_add(cur_bytes, std::memory_order_relaxed);
        stat_bytes_wire_compressed_.fetch_add(cur_bytes, std::memory_order_relaxed);
      } else {
        const size_t comp_bytes = compressedChunkByteSize(codec, dtype, cur_elems);
        if (lane.wire_buf[0].size() < comp_bytes) {
          lane.wire_buf[0].resize(comp_bytes);
        }
        const size_t all_comp_bytes = comp_bytes * static_cast<size_t>(size_);
        if (lane.gather_buf.size() < all_comp_bytes) {
          lane.gather_buf.resize(all_comp_bytes);
        }
        if (lane.accum_f32.size() < cur_elems) {
          lane.accum_f32.resize(cur_elems);
        }
        encodeWireChunk(codec, chunk_ptr, dtype, cur_elems, lane.wire_buf[0].data());
        Tensor send_v = wrapHostBytes(lane.wire_buf[0].data(), comp_bytes);
        Tensor recv_v = wrapHostBytes(lane.gather_buf.data(), all_comp_bytes);
        wireAllGatherSingleSync(recv_v, send_v, timeout);
        for (int r = 0; r < size_; ++r) {
          decodeWireChunkAccumF32(
              codec,
              lane.gather_buf.data() + static_cast<size_t>(r) * comp_bytes,
              cur_elems,
              dtype,
              lane.accum_f32.data(),
              r == 0);
        }
        if (op.op() == ReduceOp::AVG) {
          const float inv_w = 1.0f / static_cast<float>(size_);
          for (size_t i = 0; i < cur_elems; ++i) {
            lane.accum_f32[i] *= inv_w;
          }
        }
        storeBlockFromF32(lane.accum_f32.data(), cur_elems, dtype, chunk_ptr, 0);
        stat_bytes_wire_raw_.fetch_add(cur_bytes, std::memory_order_relaxed);
        stat_bytes_wire_compressed_.fetch_add(comp_bytes, std::memory_order_relaxed);
      }
      stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
    }
    return;
  }

  // Discrete accelerator: 3-stage overlapped D2H(k+1) || Wire(k) || H2D(k-1)
  // over a 3-slot persistent pinned host ring buffer.
  StagingLane::DmaDrainGuard dma_guard(lane);
  const size_t first_elems = std::min(chunk_elems, numel);
  lane.launchD2H(0, base_ptr, dev, first_elems * elem_sz);

  for (size_t k = 0; k < num_chunks; ++k) {
    const size_t cur_slot = k % kStagingRingSlots;
    const size_t elem_off = k * chunk_elems;
    const size_t cur_elems = std::min(chunk_elems, numel - elem_off);
    const size_t cur_bytes = cur_elems * elem_sz;

    // Prefetch chunk k+1 on the D2H DMA stream while chunk k runs over the wire.
    if (k + 1 < num_chunks) {
      const size_t next_slot = (k + 1) % kStagingRingSlots;
      const size_t next_off = (k + 1) * chunk_elems;
      const size_t next_elems = std::min(chunk_elems, numel - next_off);
      lane.launchD2H(
          next_slot, base_ptr + next_off * elem_sz, dev, next_elems * elem_sz);
    }

    lane.waitD2H(cur_slot);
    void* host_ptr = lane.slots[cur_slot].data.get();

    if (!use_compress) {
      Tensor view =
          wrapHostBuffer(host_ptr, static_cast<int64_t>(cur_elems), dtype);
      wireAllReduceSync(view, op, timeout);
      stat_bytes_wire_raw_.fetch_add(cur_bytes, std::memory_order_relaxed);
      stat_bytes_wire_compressed_.fetch_add(cur_bytes, std::memory_order_relaxed);
    } else {
      const size_t comp_bytes = compressedChunkByteSize(codec, dtype, cur_elems);
      if (lane.wire_buf[0].size() < comp_bytes) {
        lane.wire_buf[0].resize(comp_bytes);
      }
      const size_t all_comp_bytes = comp_bytes * static_cast<size_t>(size_);
      if (lane.gather_buf.size() < all_comp_bytes) {
        lane.gather_buf.resize(all_comp_bytes);
      }
      if (lane.accum_f32.size() < cur_elems) {
        lane.accum_f32.resize(cur_elems);
      }
      encodeWireChunk(codec, host_ptr, dtype, cur_elems, lane.wire_buf[0].data());
      Tensor send_v = wrapHostBytes(lane.wire_buf[0].data(), comp_bytes);
      Tensor recv_v = wrapHostBytes(lane.gather_buf.data(), all_comp_bytes);
      wireAllGatherSingleSync(recv_v, send_v, timeout);
      for (int r = 0; r < size_; ++r) {
        decodeWireChunkAccumF32(
            codec,
            lane.gather_buf.data() + static_cast<size_t>(r) * comp_bytes,
            cur_elems,
            dtype,
            lane.accum_f32.data(),
            r == 0);
      }
      if (op.op() == ReduceOp::AVG) {
        const float inv_w = 1.0f / static_cast<float>(size_);
        for (size_t i = 0; i < cur_elems; ++i) {
          lane.accum_f32[i] *= inv_w;
        }
      }
      storeBlockFromF32(lane.accum_f32.data(), cur_elems, dtype, host_ptr, 0);
      stat_bytes_wire_raw_.fetch_add(cur_bytes, std::memory_order_relaxed);
      stat_bytes_wire_compressed_.fetch_add(comp_bytes, std::memory_order_relaxed);
    }

    lane.launchH2D(cur_slot, base_ptr + elem_off * elem_sz, dev, cur_bytes);
    stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
  }
  lane.syncAllH2D();
  dma_guard.dismiss();
}

void ProcessGroupHetero::runBroadcastSingle(
    Tensor& tensor,
    int root_rank,
    std::chrono::milliseconds timeout,
    StagingLane& lane) {
  const size_t numel = static_cast<size_t>(tensor.numel());
  const DType dtype = tensor.dtype();
  const size_t elem_sz = elementSize(dtype);
  if (size_ <= 1 || numel == 0 || elem_sz == 0) {
    return;
  }

  const Device dev = tensor.device();
  const bool direct = isDirectHostAccessible(dev);
  const bool is_root = (rank_ == root_rank);

  uint8_t hdr_bytes[kWireTensorMetaBytes] = {};
  WireTensorMeta meta;
  if (is_root) {
    HeteroWireCodec codec = active_codec_.load(std::memory_order_relaxed);
    if (!isCodecEligible(dtype)) {
      codec = HeteroWireCodec::NONE;
    }
    const size_t c_bytes = chunk_bytes_.load(std::memory_order_relaxed);
    const size_t chunk_elems = computeChunkElems(c_bytes, dtype);
    const size_t num_chunks = (numel + chunk_elems - 1) / chunk_elems;
    meta.magic = kBroadcastWireMagic;
    meta.codec = codec;
    meta.dtype = dtype;
    meta.flags = 0;
    meta.num_chunks = static_cast<uint32_t>(num_chunks);
    meta.chunk_elems = static_cast<uint32_t>(chunk_elems);
    meta.total_elems = static_cast<uint64_t>(numel);
    encodeWireTensorMeta(meta, hdr_bytes);
  }
  Tensor hdr_t = wrapHostBytes(hdr_bytes, sizeof(hdr_bytes));
  wireBroadcastSync(hdr_t, root_rank, timeout);
  if (!is_root) {
    meta = decodeWireTensorMeta(hdr_bytes);
    if (meta.magic != kBroadcastWireMagic ||
        meta.total_elems != static_cast<uint64_t>(numel) ||
        meta.dtype != dtype) {
      TP_THROW(
          RuntimeError,
          "ProcessGroupHetero::broadcast: wire header mismatch across ranks");
    }
    validateWireChunkLayout(
        meta.codec, numel, meta.chunk_elems, meta.num_chunks, "broadcast");
  }

  const HeteroWireCodec codec = meta.codec;
  const size_t chunk_elems = meta.chunk_elems;
  const size_t num_chunks = meta.num_chunks;
  auto* base_ptr = static_cast<uint8_t*>(tensor.data_ptr());

  StagingLane::DmaDrainGuard dma_guard(lane);
  if (is_root && !direct) {
    const size_t first_elems = std::min(chunk_elems, numel);
    lane.launchD2H(0, base_ptr, dev, first_elems * elem_sz);
  }

  for (size_t k = 0; k < num_chunks; ++k) {
    const size_t cur_slot = k % kStagingRingSlots;
    const size_t elem_off = k * chunk_elems;
    const size_t cur_elems = std::min(chunk_elems, numel - elem_off);
    const size_t cur_raw_bytes = cur_elems * elem_sz;
    const size_t cur_wire_bytes =
        compressedChunkByteSize(codec, dtype, cur_elems);

    if (is_root) {
      if (!direct && k + 1 < num_chunks) {
        const size_t next_slot = (k + 1) % kStagingRingSlots;
        const size_t next_off = (k + 1) * chunk_elems;
        const size_t next_elems = std::min(chunk_elems, numel - next_off);
        lane.launchD2H(
            next_slot, base_ptr + next_off * elem_sz, dev, next_elems * elem_sz);
      }
      const void* src_ptr = nullptr;
      if (direct) {
        src_ptr = base_ptr + elem_off * elem_sz;
      } else {
        lane.waitD2H(cur_slot);
        src_ptr = lane.slots[cur_slot].data.get();
      }
      if (codec == HeteroWireCodec::NONE) {
        Tensor view = wrapHostBytes(const_cast<void*>(src_ptr), cur_raw_bytes);
        wireBroadcastSync(view, root_rank, timeout);
      } else {
        if (lane.wire_buf[0].size() < cur_wire_bytes) {
          lane.wire_buf[0].resize(cur_wire_bytes);
        }
        encodeWireChunk(codec, src_ptr, dtype, cur_elems, lane.wire_buf[0].data());
        Tensor view = wrapHostBytes(lane.wire_buf[0].data(), cur_wire_bytes);
        wireBroadcastSync(view, root_rank, timeout);
      }
    } else {
      if (codec == HeteroWireCodec::NONE) {
        if (direct) {
          Tensor view =
              wrapHostBytes(base_ptr + elem_off * elem_sz, cur_raw_bytes);
          wireBroadcastSync(view, root_rank, timeout);
        } else {
          lane.waitH2D(cur_slot);
          auto& s = lane.ensureSlot(cur_slot, cur_raw_bytes, dev);
          Tensor view = wrapHostBytes(s.data.get(), cur_raw_bytes);
          wireBroadcastSync(view, root_rank, timeout);
          lane.launchH2D(cur_slot, base_ptr + elem_off * elem_sz, dev, cur_raw_bytes);
        }
      } else {
        if (lane.wire_buf[0].size() < cur_wire_bytes) {
          lane.wire_buf[0].resize(cur_wire_bytes);
        }
        Tensor view = wrapHostBytes(lane.wire_buf[0].data(), cur_wire_bytes);
        wireBroadcastSync(view, root_rank, timeout);
        if (direct) {
          decodeWireChunk(
              codec,
              lane.wire_buf[0].data(),
              cur_elems,
              dtype,
              base_ptr + elem_off * elem_sz);
        } else {
          lane.waitH2D(cur_slot);
          auto& s = lane.ensureSlot(cur_slot, cur_raw_bytes, dev);
          decodeWireChunk(
              codec, lane.wire_buf[0].data(), cur_elems, dtype, s.data.get());
          lane.launchH2D(cur_slot, base_ptr + elem_off * elem_sz, dev, cur_raw_bytes);
        }
      }
    }

    stat_bytes_wire_raw_.fetch_add(cur_raw_bytes, std::memory_order_relaxed);
    stat_bytes_wire_compressed_.fetch_add(cur_wire_bytes, std::memory_order_relaxed);
    stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
  }

  if (!is_root && !direct) {
    lane.syncAllH2D();
  }
  dma_guard.dismiss();
}

void ProcessGroupHetero::runP2PSendSingle(
    const Tensor& tensor,
    int dst,
    int tag,
    HeteroWireCodec req_codec,
    StagingLane& lane) {
  const size_t numel = static_cast<size_t>(tensor.numel());
  const DType dtype = tensor.dtype();
  const size_t elem_sz = elementSize(dtype);
  const Device dev = tensor.device();
  const bool direct = isDirectHostAccessible(dev);

  HeteroWireCodec codec = (req_codec == HeteroWireCodec::AUTO)
      ? active_codec_.load(std::memory_order_relaxed)
      : req_codec;
  if (!isCodecEligible(dtype) || numel == 0) {
    codec = HeteroWireCodec::NONE;
  }

  const size_t c_bytes = chunk_bytes_.load(std::memory_order_relaxed);
  const size_t chunk_elems = computeChunkElems(c_bytes, dtype);
  const size_t num_chunks =
      (numel == 0) ? 0 : ((numel + chunk_elems - 1) / chunk_elems);

  WireTensorMeta meta;
  meta.magic = kP2PWireMagic;
  meta.codec = codec;
  meta.dtype = dtype;
  meta.flags = 0;
  meta.num_chunks = static_cast<uint32_t>(num_chunks);
  meta.chunk_elems = static_cast<uint32_t>(chunk_elems);
  meta.total_elems = static_cast<uint64_t>(numel);

  uint8_t hdr_bytes[kWireTensorMetaBytes] = {};
  encodeWireTensorMeta(meta, hdr_bytes);
  const int meta_tag = makeP2PMetaTag(tag);
  const int data_tag = makeP2PDataTag(tag);
  wireSendSync(wrapHostBytes(hdr_bytes, sizeof(hdr_bytes)), dst, meta_tag);

  if (num_chunks == 0) {
    return;
  }

  const auto* base_ptr = static_cast<const uint8_t*>(tensor.data_ptr());
  StagingLane::DmaDrainGuard dma_guard(lane);
  if (!direct) {
    const size_t first_elems = std::min(chunk_elems, numel);
    lane.launchD2H(0, base_ptr, dev, first_elems * elem_sz);
  }

  for (size_t k = 0; k < num_chunks; ++k) {
    const size_t cur_slot = k % kStagingRingSlots;
    const size_t elem_off = k * chunk_elems;
    const size_t cur_elems = std::min(chunk_elems, numel - elem_off);
    const size_t cur_raw_bytes = cur_elems * elem_sz;
    const size_t cur_wire_bytes =
        compressedChunkByteSize(codec, dtype, cur_elems);

    if (!direct && k + 1 < num_chunks) {
      const size_t next_slot = (k + 1) % kStagingRingSlots;
      const size_t next_off = (k + 1) * chunk_elems;
      const size_t next_elems = std::min(chunk_elems, numel - next_off);
      lane.launchD2H(
          next_slot, base_ptr + next_off * elem_sz, dev, next_elems * elem_sz);
    }

    const void* src_ptr = nullptr;
    if (direct) {
      src_ptr = base_ptr + elem_off * elem_sz;
    } else {
      lane.waitD2H(cur_slot);
      src_ptr = lane.slots[cur_slot].data.get();
    }

    if (codec == HeteroWireCodec::NONE) {
      wireSendSync(
          wrapHostBytes(const_cast<void*>(src_ptr), cur_raw_bytes),
          dst,
          data_tag);
    } else {
      if (lane.wire_buf[0].size() < cur_wire_bytes) {
        lane.wire_buf[0].resize(cur_wire_bytes);
      }
      encodeWireChunk(codec, src_ptr, dtype, cur_elems, lane.wire_buf[0].data());
      wireSendSync(
          wrapHostBytes(lane.wire_buf[0].data(), cur_wire_bytes),
          dst,
          data_tag);
    }

    stat_bytes_wire_raw_.fetch_add(cur_raw_bytes, std::memory_order_relaxed);
    stat_bytes_wire_compressed_.fetch_add(cur_wire_bytes, std::memory_order_relaxed);
    stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
  }
  dma_guard.dismiss();
}

int ProcessGroupHetero::runP2PRecvSingle(
    Tensor& tensor,
    int src,
    int tag,
    bool any_source,
    StagingLane& lane) {
  const size_t numel = static_cast<size_t>(tensor.numel());
  const DType dtype = tensor.dtype();
  const size_t elem_sz = elementSize(dtype);
  const Device dev = tensor.device();
  const bool direct = isDirectHostAccessible(dev);

  uint8_t hdr_bytes[kWireTensorMetaBytes] = {};
  Tensor hdr_t = wrapHostBytes(hdr_bytes, sizeof(hdr_bytes));
  const int meta_tag = makeP2PMetaTag(tag);
  const int data_tag = makeP2PDataTag(tag);
  const int actual_src = any_source
      ? wireRecvAnysourceSync(hdr_t, meta_tag)
      : wireRecvSync(hdr_t, src, meta_tag);

  const WireTensorMeta meta = decodeWireTensorMeta(hdr_bytes);
  if (meta.magic != kP2PWireMagic) {
    TP_THROW(RuntimeError, "ProcessGroupHetero::recv: corrupt P2P wire header");
  }
  if (meta.total_elems != static_cast<uint64_t>(numel) || meta.dtype != dtype) {
    TP_THROW(
        RuntimeError,
        "ProcessGroupHetero::recv: tensor metadata mismatch (expected numel=",
        numel,
        ", got ",
        meta.total_elems,
        ")");
  }
  validateWireChunkLayout(
      meta.codec, numel, meta.chunk_elems, meta.num_chunks, "recv");

  if (meta.num_chunks == 0) {
    return actual_src;
  }

  const HeteroWireCodec codec = meta.codec;
  const size_t chunk_elems = meta.chunk_elems;
  const size_t num_chunks = meta.num_chunks;
  auto* base_ptr = static_cast<uint8_t*>(tensor.data_ptr());
  StagingLane::DmaDrainGuard dma_guard(lane);

  for (size_t k = 0; k < num_chunks; ++k) {
    const size_t cur_slot = k % kStagingRingSlots;
    const size_t elem_off = k * chunk_elems;
    const size_t cur_elems = std::min(chunk_elems, numel - elem_off);
    const size_t cur_raw_bytes = cur_elems * elem_sz;
    const size_t cur_wire_bytes =
        compressedChunkByteSize(codec, dtype, cur_elems);

    if (codec == HeteroWireCodec::NONE) {
      if (direct) {
        Tensor view = wrapHostBytes(base_ptr + elem_off * elem_sz, cur_raw_bytes);
        wireRecvSync(view, actual_src, data_tag);
      } else {
        lane.waitH2D(cur_slot);
        auto& s = lane.ensureSlot(cur_slot, cur_raw_bytes, dev);
        Tensor view = wrapHostBytes(s.data.get(), cur_raw_bytes);
        wireRecvSync(view, actual_src, data_tag);
        lane.launchH2D(cur_slot, base_ptr + elem_off * elem_sz, dev, cur_raw_bytes);
      }
    } else {
      if (lane.wire_buf[0].size() < cur_wire_bytes) {
        lane.wire_buf[0].resize(cur_wire_bytes);
      }
      Tensor view = wrapHostBytes(lane.wire_buf[0].data(), cur_wire_bytes);
      wireRecvSync(view, actual_src, data_tag);
      if (direct) {
        decodeWireChunk(
            codec,
            lane.wire_buf[0].data(),
            cur_elems,
            dtype,
            base_ptr + elem_off * elem_sz);
      } else {
        lane.waitH2D(cur_slot);
        auto& s = lane.ensureSlot(cur_slot, cur_raw_bytes, dev);
        decodeWireChunk(
            codec, lane.wire_buf[0].data(), cur_elems, dtype, s.data.get());
        lane.launchH2D(cur_slot, base_ptr + elem_off * elem_sz, dev, cur_raw_bytes);
      }
    }

    stat_bytes_wire_raw_.fetch_add(cur_raw_bytes, std::memory_order_relaxed);
    stat_bytes_wire_compressed_.fetch_add(cur_wire_bytes, std::memory_order_relaxed);
    stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
  }

  if (!direct) {
    lane.syncAllH2D();
  }
  dma_guard.dismiss();
  return actual_src;
}

// ---------------------------------------------------------------------------
// Native Disaggregated KV-Cache Transfer (kvSend / kvRecv)
// ---------------------------------------------------------------------------

void ProcessGroupHetero::runKvSendPair(
    const Tensor& k_cache,
    const Tensor& v_cache,
    int dst,
    int tag,
    HeteroWireCodec req_codec,
    StagingLane& lane) {
  const size_t k_numel = static_cast<size_t>(k_cache.numel());
  const size_t v_numel = static_cast<size_t>(v_cache.numel());
  const DType k_dtype = k_cache.dtype();
  const DType v_dtype = v_cache.dtype();

  HeteroWireCodec codec = (req_codec == HeteroWireCodec::AUTO)
      ? active_codec_.load(std::memory_order_relaxed)
      : req_codec;
  if (!isCodecEligible(k_dtype) || !isCodecEligible(v_dtype)) {
    codec = HeteroWireCodec::NONE;
  }

  const size_t max_elem_sz =
      std::max<size_t>(1, std::max(elementSize(k_dtype), elementSize(v_dtype)));
  const size_t c_bytes = chunk_bytes_.load(std::memory_order_relaxed);
  size_t chunk_elems = std::max<size_t>(1, c_bytes / max_elem_sz);
  if (chunk_elems >= kHeteroInt8BlockElems) {
    chunk_elems = (chunk_elems / kHeteroInt8BlockElems) * kHeteroInt8BlockElems;
  }
  const size_t k_chunks =
      (k_numel == 0) ? 0 : ((k_numel + chunk_elems - 1) / chunk_elems);
  const size_t v_chunks =
      (v_numel == 0) ? 0 : ((v_numel + chunk_elems - 1) / chunk_elems);

  WireKvMeta meta;
  meta.magic = kKvWireMagic;
  meta.codec = codec;
  meta.k_dtype = k_dtype;
  meta.v_dtype = v_dtype;
  meta.chunk_elems = static_cast<uint32_t>(chunk_elems);
  meta.k_chunks = static_cast<uint32_t>(k_chunks);
  meta.v_chunks = static_cast<uint32_t>(v_chunks);
  meta.k_numel = static_cast<uint64_t>(k_numel);
  meta.v_numel = static_cast<uint64_t>(v_numel);

  uint8_t hdr_bytes[kWireKvMetaBytes] = {};
  encodeWireKvMeta(meta, hdr_bytes);
  const int meta_tag = makeKvMetaTag(tag);
  const int data_tag = makeKvDataTag(tag);
  wireSendSync(wrapHostBytes(hdr_bytes, sizeof(hdr_bytes)), dst, meta_tag);

  auto sendOneTensor = [&](const Tensor& t, size_t numel, size_t nchunks) {
    if (nchunks == 0) {
      return;
    }
    const DType dt = t.dtype();
    const size_t esz = elementSize(dt);
    const Device dev = t.device();
    const bool direct = isDirectHostAccessible(dev);
    const auto* base = static_cast<const uint8_t*>(t.data_ptr());
    StagingLane::DmaDrainGuard dma_guard(lane);
    if (!direct) {
      lane.launchD2H(0, base, dev, std::min(chunk_elems, numel) * esz);
    }
    for (size_t k = 0; k < nchunks; ++k) {
      const size_t cur_slot = k % kStagingRingSlots;
      const size_t off = k * chunk_elems;
      const size_t cur_elems = std::min(chunk_elems, numel - off);
      const size_t raw_b = cur_elems * esz;
      const size_t wire_b = compressedChunkByteSize(codec, dt, cur_elems);

      if (!direct && k + 1 < nchunks) {
        const size_t next_slot = (k + 1) % kStagingRingSlots;
        const size_t next_off = (k + 1) * chunk_elems;
        const size_t next_elems = std::min(chunk_elems, numel - next_off);
        lane.launchD2H(next_slot, base + next_off * esz, dev, next_elems * esz);
      }
      const void* src_ptr = nullptr;
      if (direct) {
        src_ptr = base + off * esz;
      } else {
        lane.waitD2H(cur_slot);
        src_ptr = lane.slots[cur_slot].data.get();
      }
      if (codec == HeteroWireCodec::NONE) {
        wireSendSync(wrapHostBytes(const_cast<void*>(src_ptr), raw_b), dst, data_tag);
      } else {
        if (lane.wire_buf[0].size() < wire_b) {
          lane.wire_buf[0].resize(wire_b);
        }
        encodeWireChunk(codec, src_ptr, dt, cur_elems, lane.wire_buf[0].data());
        wireSendSync(wrapHostBytes(lane.wire_buf[0].data(), wire_b), dst, data_tag);
      }
      stat_bytes_wire_raw_.fetch_add(raw_b, std::memory_order_relaxed);
      stat_bytes_wire_compressed_.fetch_add(wire_b, std::memory_order_relaxed);
      stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
    }
    dma_guard.dismiss();
  };

  sendOneTensor(k_cache, k_numel, k_chunks);
  sendOneTensor(v_cache, v_numel, v_chunks);
  stat_kv_transfers_.fetch_add(1, std::memory_order_relaxed);
}

int ProcessGroupHetero::runKvRecvPair(
    Tensor& k_cache,
    Tensor& v_cache,
    int src,
    int tag,
    StagingLane& lane) {
  uint8_t hdr_bytes[kWireKvMetaBytes] = {};
  Tensor hdr_t = wrapHostBytes(hdr_bytes, sizeof(hdr_bytes));
  const int meta_tag = makeKvMetaTag(tag);
  const int data_tag = makeKvDataTag(tag);
  const int actual_src = wireRecvSync(hdr_t, src, meta_tag);

  const WireKvMeta meta = decodeWireKvMeta(hdr_bytes);
  if (meta.magic != kKvWireMagic) {
    TP_THROW(RuntimeError, "ProcessGroupHetero::kvRecv: corrupt KV wire header");
  }
  const size_t k_numel = static_cast<size_t>(k_cache.numel());
  const size_t v_numel = static_cast<size_t>(v_cache.numel());
  if (meta.k_numel != static_cast<uint64_t>(k_numel) ||
      meta.v_numel != static_cast<uint64_t>(v_numel) ||
      meta.k_dtype != k_cache.dtype() || meta.v_dtype != v_cache.dtype()) {
    TP_THROW(
        RuntimeError,
        "ProcessGroupHetero::kvRecv: KV cache shape or dtype mismatch");
  }
  validateWireChunkLayout(
      meta.codec, k_numel, meta.chunk_elems, meta.k_chunks, "kvRecv(K)");
  validateWireChunkLayout(
      meta.codec, v_numel, meta.chunk_elems, meta.v_chunks, "kvRecv(V)");

  const HeteroWireCodec codec = meta.codec;
  const size_t chunk_elems = meta.chunk_elems;

  auto recvOneTensor = [&](Tensor& t, size_t numel, size_t nchunks) {
    if (nchunks == 0) {
      return;
    }
    const DType dt = t.dtype();
    const size_t esz = elementSize(dt);
    const Device dev = t.device();
    const bool direct = isDirectHostAccessible(dev);
    auto* base = static_cast<uint8_t*>(t.data_ptr());
    StagingLane::DmaDrainGuard dma_guard(lane);
    for (size_t k = 0; k < nchunks; ++k) {
      const size_t cur_slot = k % kStagingRingSlots;
      const size_t off = k * chunk_elems;
      const size_t cur_elems = std::min(chunk_elems, numel - off);
      const size_t raw_b = cur_elems * esz;
      const size_t wire_b = compressedChunkByteSize(codec, dt, cur_elems);

      if (codec == HeteroWireCodec::NONE) {
        if (direct) {
          Tensor view = wrapHostBytes(base + off * esz, raw_b);
          wireRecvSync(view, actual_src, data_tag);
        } else {
          lane.waitH2D(cur_slot);
          auto& s = lane.ensureSlot(cur_slot, raw_b, dev);
          Tensor view = wrapHostBytes(s.data.get(), raw_b);
          wireRecvSync(view, actual_src, data_tag);
          lane.launchH2D(cur_slot, base + off * esz, dev, raw_b);
        }
      } else {
        if (lane.wire_buf[0].size() < wire_b) {
          lane.wire_buf[0].resize(wire_b);
        }
        Tensor view = wrapHostBytes(lane.wire_buf[0].data(), wire_b);
        wireRecvSync(view, actual_src, data_tag);
        if (direct) {
          decodeWireChunk(
              codec, lane.wire_buf[0].data(), cur_elems, dt, base + off * esz);
        } else {
          lane.waitH2D(cur_slot);
          auto& s = lane.ensureSlot(cur_slot, raw_b, dev);
          decodeWireChunk(
              codec, lane.wire_buf[0].data(), cur_elems, dt, s.data.get());
          lane.launchH2D(cur_slot, base + off * esz, dev, raw_b);
        }
      }
      stat_bytes_wire_raw_.fetch_add(raw_b, std::memory_order_relaxed);
      stat_bytes_wire_compressed_.fetch_add(wire_b, std::memory_order_relaxed);
      stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
    }
    if (!direct) {
      lane.syncAllH2D();
    }
    dma_guard.dismiss();
  };

  recvOneTensor(k_cache, k_numel, meta.k_chunks);
  recvOneTensor(v_cache, v_numel, meta.v_chunks);
  stat_kv_transfers_.fetch_add(1, std::memory_order_relaxed);
  return actual_src;
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::kvSend(
    Tensor& k_cache,
    Tensor& v_cache,
    int dst,
    int tag,
    HeteroWireCodec codec) {
  if (!k_cache.defined() || !v_cache.defined()) {
    TP_THROW(ValueError, "ProcessGroupHetero::kvSend: tensors must be defined");
  }
  if (dst < 0 || dst >= size_) {
    TP_THROW(ValueError, "ProcessGroupHetero::kvSend: dst rank out of range");
  }
  Tensor k_c = k_cache.is_contiguous() ? k_cache : k_cache.contiguous();
  Tensor v_c = v_cache.is_contiguous() ? v_cache : v_cache.contiguous();
  const MpsStreamFence sf_k = captureMpsFence(k_c);
  const MpsStreamFence sf_v = captureMpsFence(v_c);
  syncCallingThreadStream(k_c);
  syncCallingThreadStream(v_c);

  return enqueueP2PSend(
      "hetero:kv_send",
      {k_c, v_c},
      [this, k_c, v_c, dst, tag, codec, sf_k, sf_v]() mutable -> int {
        waitMpsFence(sf_k);
        waitMpsFence(sf_v);
        runKvSendPair(k_c, v_c, dst, tag, codec, *p2p_send_lane_);
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::kvRecv(
    Tensor& k_cache,
    Tensor& v_cache,
    int src,
    int tag) {
  if (!k_cache.defined() || !v_cache.defined()) {
    TP_THROW(ValueError, "ProcessGroupHetero::kvRecv: tensors must be defined");
  }
  if (src < 0 || src >= size_) {
    TP_THROW(ValueError, "ProcessGroupHetero::kvRecv: src rank out of range");
  }
  const bool k_nc = !k_cache.is_contiguous();
  const bool v_nc = !v_cache.is_contiguous();
  Tensor k_c = k_nc ? Tensor(k_cache.sizes().vec(), k_cache.dtype(), k_cache.device()) : k_cache;
  Tensor v_c = v_nc ? Tensor(v_cache.sizes().vec(), v_cache.dtype(), v_cache.device()) : v_cache;
  const MpsStreamFence sf_k = captureMpsFence(k_c);
  const MpsStreamFence sf_v = captureMpsFence(v_c);
  syncCallingThreadStream(k_c);
  syncCallingThreadStream(v_c);

  return enqueueP2PRecv(
      "hetero:kv_recv",
      {k_cache, v_cache},
      [this, k_orig = k_cache, v_orig = v_cache, k_c, v_c, k_nc, v_nc, src, tag, sf_k, sf_v]() mutable -> int {
        waitMpsFence(sf_k);
        waitMpsFence(sf_v);
        const int actual = runKvRecvPair(k_c, v_c, src, tag, *p2p_recv_lane_);
        if (k_nc) {
          k_orig.copy_(k_c);
          syncAfterDeviceCopy(k_orig);
        }
        if (v_nc) {
          v_orig.copy_(v_c);
          syncAfterDeviceCopy(v_orig);
        }
        return actual;
      });
}

// ---------------------------------------------------------------------------
// One-Sided RDMA/UCX KV Buffer Registration & Batched KV Put/Recv
// ---------------------------------------------------------------------------

uint64_t ProcessGroupHetero::kvRegisterBuffer(
    const Tensor& tensor,
    RemoteBufferDescriptor* out_desc) {
  if (!tensor.defined() || !tensor.is_contiguous()) {
    TP_THROW(
        ValueError,
        "ProcessGroupHetero::kvRegisterBuffer: tensor must be defined and contiguous");
  }
  if (!rdma_transport_) {
    return 0;
  }
  return rdma_transport_->registerBuffer(
      tensor.data_ptr(), tensorByteSize(tensor), tensor.device(), out_desc);
}

void ProcessGroupHetero::kvDeregisterBuffer(uint64_t handle) {
  if (rdma_transport_ && handle != 0) {
    rdma_transport_->deregisterBuffer(handle);
  }
}

void ProcessGroupHetero::runKvPutBatchList(
    const std::vector<Tensor>& src_tensors,
    int dst,
    int tag,
    HeteroWireCodec codec,
    StagingLane& lane) {
  const uint32_t count = static_cast<uint32_t>(src_tensors.size());
  if (count == 0) {
    return;
  }

  // Fast path: when Linux IB/RoCEv2 RC QP or UCX data plane is active, run
  // true one-sided chained RDMA_WRITE / ucp_put_nbx into remote registered KV
  // buffers (using GPUDirect RDMA whenever device MR registration succeeds).
  if (rdma_transport_ && rdma_transport_->isActive()) {
    std::vector<uint64_t> local_handles;
    local_handles.reserve(count);
    std::vector<HeteroRdmaTransport::PutSegment> segs;
    segs.reserve(count);
    bool all_direct_ok = true;

    const int ctrl_tag =
        static_cast<int>(kTagKvMetaBase | (static_cast<uint32_t>(tag) & 0x0FFFEFFFu));
    for (uint32_t i = 0; i < count; ++i) {
      const Tensor& t = src_tensors[i];
      const size_t nbytes = tensorByteSize(t);
      RemoteBufferDescriptor ldesc{};
      const uint64_t lh =
          rdma_transport_->registerBuffer(t.data_ptr(), nbytes, t.device(), &ldesc);
      local_handles.push_back(lh);

      // Receive peer's remote descriptor [addr(8), length(8), rkey(4), flags(4), ucx_len(4)].
      uint8_t desc_hdr[28] = {};
      Tensor dh = wrapHostBytes(desc_hdr, sizeof(desc_hdr));
      wireRecvSync(dh, dst, ctrl_tag + static_cast<int>(i));
      RemoteBufferDescriptor rdesc{};
      std::memcpy(&rdesc.addr, desc_hdr + 0, 8);
      std::memcpy(&rdesc.length, desc_hdr + 8, 8);
      std::memcpy(&rdesc.rkey, desc_hdr + 16, 4);
      std::memcpy(&rdesc.flags, desc_hdr + 20, 4);
      uint32_t ucx_len = 0;
      std::memcpy(&ucx_len, desc_hdr + 24, 4);
      if (ucx_len > 0 && ucx_len <= 4096) {
        rdesc.ucx_rkey_bytes.resize(ucx_len);
        Tensor ub = wrapHostBytes(rdesc.ucx_rkey_bytes.data(), ucx_len);
        wireRecvSync(ub, dst, ctrl_tag + 4096 + static_cast<int>(i));
      }

      const bool local_mr_ok =
          (ldesc.rkey != 0 || !ldesc.ucx_rkey_bytes.empty()) ||
          isDirectHostAccessible(t.device());
      const bool remote_mr_ok =
          (rdesc.rkey != 0 || !rdesc.ucx_rkey_bytes.empty()) &&
          rdesc.length >= nbytes;
      if (lh == 0 || !local_mr_ok || !remote_mr_ok) {
        all_direct_ok = false;
      } else {
        HeteroRdmaTransport::PutSegment seg;
        seg.local_handle = lh;
        seg.local_offset = 0;
        seg.remote_desc = std::move(rdesc);
        seg.remote_offset = 0;
        seg.length = nbytes;
        segs.push_back(std::move(seg));
      }
    }

    uint8_t mode_flag = all_direct_ok ? 1u : 0u;
    Tensor mf = wrapHostBytes(&mode_flag, 1);
    wireSendSync(mf, dst, ctrl_tag + 8192);

    bool put_ok = false;
    if (all_direct_ok) {
      const uint32_t imm =
          0x4B560000u | (static_cast<uint32_t>(tag) & 0xFFFFu);
      put_ok = rdma_transport_->putBatch(dst, segs, imm);
    }
    for (uint64_t lh : local_handles) {
      if (lh != 0) rdma_transport_->deregisterBuffer(lh);
    }
    if (put_ok) {
      stat_kv_transfers_.fetch_add(count, std::memory_order_relaxed);
      return;
    }
  }

  // Portable pipelined + adaptive-compressed streaming fallback (TCP/WAN/TB5/Mac).
  for (uint32_t i = 0; i < count; ++i) {
    runP2PSendSingle(
        src_tensors[i], dst, tag + static_cast<int>(i), codec, lane);
  }
  stat_kv_transfers_.fetch_add(count, std::memory_order_relaxed);
}

int ProcessGroupHetero::runKvRecvBatchList(
    std::vector<Tensor>& dst_tensors,
    int src,
    int tag,
    StagingLane& lane) {
  const uint32_t count = static_cast<uint32_t>(dst_tensors.size());
  if (count == 0) {
    return src;
  }

  if (rdma_transport_ && rdma_transport_->isActive()) {
    std::vector<uint64_t> local_handles;
    local_handles.reserve(count);
    const int ctrl_tag =
        static_cast<int>(kTagKvMetaBase | (static_cast<uint32_t>(tag) & 0x0FFFEFFFu));
    for (uint32_t i = 0; i < count; ++i) {
      Tensor& t = dst_tensors[i];
      RemoteBufferDescriptor rdesc{};
      const uint64_t lh = rdma_transport_->registerBuffer(
          t.data_ptr(), tensorByteSize(t), t.device(), &rdesc);
      local_handles.push_back(lh);

      uint8_t desc_hdr[28] = {};
      std::memcpy(desc_hdr + 0, &rdesc.addr, 8);
      std::memcpy(desc_hdr + 8, &rdesc.length, 8);
      std::memcpy(desc_hdr + 16, &rdesc.rkey, 4);
      std::memcpy(desc_hdr + 20, &rdesc.flags, 4);
      const uint32_t ucx_len =
          static_cast<uint32_t>(rdesc.ucx_rkey_bytes.size());
      std::memcpy(desc_hdr + 24, &ucx_len, 4);
      Tensor dh = wrapHostBytes(desc_hdr, sizeof(desc_hdr));
      wireSendSync(dh, src, ctrl_tag + static_cast<int>(i));
      if (ucx_len > 0) {
        Tensor ub = wrapHostBytes(
            const_cast<uint8_t*>(rdesc.ucx_rkey_bytes.data()), ucx_len);
        wireSendSync(ub, src, ctrl_tag + 4096 + static_cast<int>(i));
      }
    }

    uint8_t mode_flag = 0;
    Tensor mf = wrapHostBytes(&mode_flag, 1);
    wireRecvSync(mf, src, ctrl_tag + 8192);
    bool got_ok = false;
    if (mode_flag == 1u) {
      const uint32_t imm =
          0x4B560000u | (static_cast<uint32_t>(tag) & 0xFFFFu);
      got_ok = rdma_transport_->waitPutImm(src, imm);
    }
    for (uint64_t lh : local_handles) {
      if (lh != 0) rdma_transport_->deregisterBuffer(lh);
    }
    if (got_ok) {
      stat_kv_transfers_.fetch_add(count, std::memory_order_relaxed);
      return src;
    }
  }

  int actual = src;
  for (uint32_t i = 0; i < count; ++i) {
    actual = runP2PRecvSingle(
        dst_tensors[i], src, tag + static_cast<int>(i), false, lane);
  }
  stat_kv_transfers_.fetch_add(count, std::memory_order_relaxed);
  return actual;
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::kvPutBatch(
    std::vector<Tensor>& src_tensors,
    int dst,
    int tag,
    HeteroWireCodec codec) {
  if (dst < 0 || dst >= size_) {
    TP_THROW(ValueError, "ProcessGroupHetero::kvPutBatch: dst rank out of range");
  }
  std::vector<Tensor> cont;
  std::vector<MpsStreamFence> fences;
  cont.reserve(src_tensors.size());
  fences.reserve(src_tensors.size());
  for (auto& t : src_tensors) {
    if (!t.defined()) {
      TP_THROW(ValueError, "ProcessGroupHetero::kvPutBatch: undefined tensor");
    }
    Tensor c = t.is_contiguous() ? t : t.contiguous();
    fences.push_back(captureMpsFence(c));
    syncCallingThreadStream(c);
    cont.push_back(std::move(c));
  }
  return enqueueP2PSend(
      "hetero:kv_put_batch",
      cont,
      [this, cont = std::move(cont), fences = std::move(fences), dst, tag, codec]() mutable -> int {
        for (const auto& f : fences) waitMpsFence(f);
        runKvPutBatchList(cont, dst, tag, codec, *p2p_send_lane_);
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::kvRecvBatch(
    std::vector<Tensor>& dst_tensors,
    int src,
    int tag) {
  if (src < 0 || src >= size_) {
    TP_THROW(ValueError, "ProcessGroupHetero::kvRecvBatch: src rank out of range");
  }
  std::vector<Tensor> origs = dst_tensors;
  std::vector<Tensor> cont;
  std::vector<bool> was_nc;
  std::vector<MpsStreamFence> fences;
  cont.reserve(dst_tensors.size());
  was_nc.reserve(dst_tensors.size());
  fences.reserve(dst_tensors.size());
  for (auto& t : dst_tensors) {
    if (!t.defined()) {
      TP_THROW(ValueError, "ProcessGroupHetero::kvRecvBatch: undefined tensor");
    }
    const bool nc = !t.is_contiguous();
    Tensor c = nc ? Tensor(t.sizes().vec(), t.dtype(), t.device()) : t;
    fences.push_back(captureMpsFence(c));
    syncCallingThreadStream(c);
    was_nc.push_back(nc);
    cont.push_back(std::move(c));
  }
  return enqueueP2PRecv(
      "hetero:kv_recv_batch",
      origs,
      [this, origs = std::move(origs), cont = std::move(cont), was_nc = std::move(was_nc), fences = std::move(fences), src, tag]() mutable -> int {
        for (const auto& f : fences) waitMpsFence(f);
        const int actual = runKvRecvBatchList(cont, src, tag, *p2p_recv_lane_);
        for (size_t i = 0; i < cont.size(); ++i) {
          if (was_nc[i]) {
            origs[i].copy_(cont[i]);
            syncAfterDeviceCopy(origs[i]);
          }
        }
        return actual;
      });
}

// ---------------------------------------------------------------------------
// Cross-Vendor Leader-Only C2C Sub-Communicator Operations
// ---------------------------------------------------------------------------

void ProcessGroupHetero::runC2CAllReduceSingle(
    Tensor& tensor,
    const ReduceOp& op,
    std::chrono::milliseconds timeout,
    StagingLane& lane) {
  if (!topo_.is_domain_leader || topo_.num_domains <= 1) {
    return;
  }
  const size_t numel = static_cast<size_t>(tensor.numel());
  const DType dtype = tensor.dtype();
  const size_t elem_sz = elementSize(dtype);
  if (numel == 0 || elem_sz == 0) return;

  const Device dev = tensor.device();
  const bool direct = isDirectHostAccessible(dev);
  const size_t chunk_elems = computeChunkElems(
      chunk_bytes_.load(std::memory_order_relaxed), dtype);
  const size_t num_chunks = (numel + chunk_elems - 1) / chunk_elems;
  auto* base_ptr = static_cast<uint8_t*>(tensor.data_ptr());

  auto c2cWireAllReduce = [&](Tensor& view) {
    std::vector<Tensor> v{view};
#ifdef TP_USE_TB
    if (c2c_tb_) {
      c2c_tb_->allreduce(v, op, timeout)->wait();
    } else if (tb_) {
      tb_->allreduce(v, op, timeout)->wait();
    }
#elif defined(USE_P10D_GLOO)
    if (c2c_gloo_) {
      c2c_gloo_->allreduce(v, op, timeout)->wait();
    } else if (gloo_) {
      gloo_->allreduce(v, op, timeout)->wait();
    }
#endif
    stat_c2c_collectives_.fetch_add(1, std::memory_order_relaxed);
  };

  if (direct) {
    for (size_t k = 0; k < num_chunks; ++k) {
      const size_t off = k * chunk_elems;
      const size_t cur = std::min(chunk_elems, numel - off);
      Tensor view =
          wrapHostBuffer(base_ptr + off * elem_sz, static_cast<int64_t>(cur), dtype);
      c2cWireAllReduce(view);
      stat_bytes_wire_raw_.fetch_add(cur * elem_sz, std::memory_order_relaxed);
      stat_bytes_wire_compressed_.fetch_add(
          cur * elem_sz, std::memory_order_relaxed);
      stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
    }
    return;
  }

  StagingLane::DmaDrainGuard guard(lane);
  lane.launchD2H(0, base_ptr, dev, std::min(chunk_elems, numel) * elem_sz);
  for (size_t k = 0; k < num_chunks; ++k) {
    const size_t slot = k % kStagingRingSlots;
    const size_t off = k * chunk_elems;
    const size_t cur = std::min(chunk_elems, numel - off);
    const size_t cur_bytes = cur * elem_sz;
    if (k + 1 < num_chunks) {
      const size_t nslot = (k + 1) % kStagingRingSlots;
      const size_t noff = (k + 1) * chunk_elems;
      const size_t ncur = std::min(chunk_elems, numel - noff);
      lane.launchD2H(nslot, base_ptr + noff * elem_sz, dev, ncur * elem_sz);
    }
    lane.waitD2H(slot);
    Tensor view =
        wrapHostBuffer(lane.slots[slot].data.get(), static_cast<int64_t>(cur), dtype);
    c2cWireAllReduce(view);
    lane.launchH2D(slot, base_ptr + off * elem_sz, dev, cur_bytes);
    stat_bytes_wire_raw_.fetch_add(cur_bytes, std::memory_order_relaxed);
    stat_bytes_wire_compressed_.fetch_add(cur_bytes, std::memory_order_relaxed);
    stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
  }
  lane.syncAllH2D();
  guard.dismiss();
}

void ProcessGroupHetero::runC2CBroadcastSingle(
    Tensor& tensor,
    int root_domain_idx,
    std::chrono::milliseconds timeout,
    StagingLane& lane) {
  if (!topo_.is_domain_leader || topo_.num_domains <= 1) {
    return;
  }
  const size_t numel = static_cast<size_t>(tensor.numel());
  const DType dtype = tensor.dtype();
  const size_t elem_sz = elementSize(dtype);
  if (numel == 0 || elem_sz == 0) return;

  const Device dev = tensor.device();
  const bool direct = isDirectHostAccessible(dev);
  const bool is_root = (topo_.domain_id == root_domain_idx);
  const size_t chunk_elems = computeChunkElems(
      chunk_bytes_.load(std::memory_order_relaxed), dtype);
  const size_t num_chunks = (numel + chunk_elems - 1) / chunk_elems;
  auto* base_ptr = static_cast<uint8_t*>(tensor.data_ptr());

  auto c2cWireBcast = [&](Tensor& view) {
    std::vector<Tensor> v{view};
#ifdef TP_USE_TB
    if (c2c_tb_) {
      c2c_tb_->broadcast(v, root_domain_idx, 0, timeout)->wait();
    } else if (tb_) {
      tb_->broadcast(v, topo_.leader_ranks[static_cast<size_t>(root_domain_idx)], 0, timeout)->wait();
    }
#elif defined(USE_P10D_GLOO)
    if (c2c_gloo_) {
      c2c_gloo_->broadcast(v, root_domain_idx, 0, timeout)->wait();
    } else if (gloo_) {
      gloo_->broadcast(v, topo_.leader_ranks[static_cast<size_t>(root_domain_idx)], 0, timeout)->wait();
    }
#endif
    stat_c2c_collectives_.fetch_add(1, std::memory_order_relaxed);
  };

  if (direct) {
    for (size_t k = 0; k < num_chunks; ++k) {
      const size_t off = k * chunk_elems;
      const size_t cur = std::min(chunk_elems, numel - off);
      Tensor view =
          wrapHostBuffer(base_ptr + off * elem_sz, static_cast<int64_t>(cur), dtype);
      c2cWireBcast(view);
      stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
    }
    return;
  }

  StagingLane::DmaDrainGuard guard(lane);
  if (is_root) {
    lane.launchD2H(0, base_ptr, dev, std::min(chunk_elems, numel) * elem_sz);
  }
  for (size_t k = 0; k < num_chunks; ++k) {
    const size_t slot = k % kStagingRingSlots;
    const size_t off = k * chunk_elems;
    const size_t cur = std::min(chunk_elems, numel - off);
    const size_t cur_bytes = cur * elem_sz;
    if (is_root) {
      if (k + 1 < num_chunks) {
        const size_t nslot = (k + 1) % kStagingRingSlots;
        const size_t noff = (k + 1) * chunk_elems;
        const size_t ncur = std::min(chunk_elems, numel - noff);
        lane.launchD2H(nslot, base_ptr + noff * elem_sz, dev, ncur * elem_sz);
      }
      lane.waitD2H(slot);
      Tensor view = wrapHostBuffer(
          lane.slots[slot].data.get(), static_cast<int64_t>(cur), dtype);
      c2cWireBcast(view);
    } else {
      lane.waitH2D(slot);
      auto& s = lane.ensureSlot(slot, cur_bytes, dev);
      Tensor view = wrapHostBuffer(s.data.get(), static_cast<int64_t>(cur), dtype);
      c2cWireBcast(view);
      lane.launchH2D(slot, base_ptr + off * elem_sz, dev, cur_bytes);
    }
    stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
  }
  if (!is_root) {
    lane.syncAllH2D();
  }
  guard.dismiss();
}

void ProcessGroupHetero::runC2CReduceSingle(
    Tensor& tensor,
    int root_domain_idx,
    const ReduceOp& op,
    std::chrono::milliseconds timeout,
    StagingLane& lane) {
  if (!topo_.is_domain_leader || topo_.num_domains <= 1) {
    return;
  }
  const size_t nbytes = tensorByteSize(tensor);
  if (nbytes == 0) return;
  const Device dev = tensor.device();
  const bool direct = isDirectHostAccessible(dev);
  Tensor host_buf;
  if (direct) {
    host_buf = wrapHostBuffer(
        tensor.data_ptr(), tensor.numel(), tensor.dtype());
  } else {
    auto& s = lane.ensureSlot(0, nbytes, dev);
    lane.launchD2H(0, tensor.data_ptr(), dev, nbytes);
    lane.waitD2H(0);
    host_buf = wrapHostBuffer(s.data.get(), tensor.numel(), tensor.dtype());
  }
  std::vector<Tensor> v{host_buf};
#ifdef TP_USE_TB
  if (c2c_tb_) {
    c2c_tb_->reduce(v, root_domain_idx, 0, op, timeout)->wait();
  } else if (tb_) {
    tb_->reduce(v, topo_.leader_ranks[static_cast<size_t>(root_domain_idx)], 0, op, timeout)->wait();
  }
#elif defined(USE_P10D_GLOO)
  if (c2c_gloo_) {
    c2c_gloo_->reduce(v, root_domain_idx, 0, op, timeout)->wait();
  } else if (gloo_) {
    gloo_->reduce(v, topo_.leader_ranks[static_cast<size_t>(root_domain_idx)], 0, op, timeout)->wait();
  }
#endif
  stat_c2c_collectives_.fetch_add(1, std::memory_order_relaxed);
  if (!direct && topo_.domain_id == root_domain_idx) {
    lane.launchH2D(0, tensor.data_ptr(), dev, nbytes);
    lane.syncAllH2D();
  }
}

void ProcessGroupHetero::runC2CAllGatherSingle(
    Tensor& output,
    const Tensor& input,
    std::chrono::milliseconds timeout,
    StagingLane& lane) {
  if (!topo_.is_domain_leader || topo_.num_domains <= 1) {
    return;
  }
  const size_t in_bytes = tensorByteSize(input);
  const size_t out_bytes = tensorByteSize(output);
  if (in_bytes == 0 || out_bytes == 0) return;

  const Device in_dev = input.device();
  const Device out_dev = output.device();
  Tensor host_in;
  if (isDirectHostAccessible(in_dev)) {
    host_in = wrapHostBuffer(input.data_ptr(), input.numel(), input.dtype());
  } else {
    auto& s = lane.ensureSlot(0, in_bytes, in_dev);
    lane.launchD2H(0, input.data_ptr(), in_dev, in_bytes);
    lane.waitD2H(0);
    host_in = wrapHostBuffer(s.data.get(), input.numel(), input.dtype());
  }
  Tensor host_out;
  if (isDirectHostAccessible(out_dev)) {
    host_out = wrapHostBuffer(output.data_ptr(), output.numel(), output.dtype());
  } else {
    auto& s = lane.ensureSlot(1, out_bytes, out_dev);
    host_out = wrapHostBuffer(s.data.get(), output.numel(), output.dtype());
  }
#ifdef TP_USE_TB
  if (c2c_tb_) {
    c2c_tb_->all_gather_single(host_out, host_in, timeout)->wait();
  } else if (tb_) {
    tb_->all_gather_single(host_out, host_in, timeout)->wait();
  }
#elif defined(USE_P10D_GLOO)
  if (c2c_gloo_) {
    c2c_gloo_->all_gather_single(host_out, host_in, timeout)->wait();
  } else if (gloo_) {
    gloo_->all_gather_single(host_out, host_in, timeout)->wait();
  }
#endif
  stat_c2c_collectives_.fetch_add(1, std::memory_order_relaxed);
  if (!isDirectHostAccessible(out_dev)) {
    lane.launchH2D(1, output.data_ptr(), out_dev, out_bytes);
    lane.syncAllH2D();
  }
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::c2cAllReduce(
    std::vector<Tensor>& tensors,
    ReduceOp op,
    std::chrono::milliseconds timeout) {
  if (!topo_.is_domain_leader) {
    TP_THROW(
        RuntimeError,
        "ProcessGroupHetero::c2cAllReduce called on non-leader rank ",
        rank_);
  }
  const auto eff_timeout = (timeout == kUnsetTimeout) ? options_.timeout : timeout;
  std::vector<Tensor> origs = tensors;
  std::vector<Tensor> cont;
  std::vector<bool> was_nc;
  std::vector<MpsStreamFence> fences;
  for (auto& t : tensors) {
    const bool nc = !t.is_contiguous();
    Tensor c = nc ? t.contiguous() : t;
    fences.push_back(captureMpsFence(c));
    syncCallingThreadStream(c);
    was_nc.push_back(nc);
    cont.push_back(std::move(c));
  }
  return enqueueColl(
      "hetero:c2c_allreduce",
      origs,
      [this, origs = std::move(origs), cont = std::move(cont), was_nc = std::move(was_nc), fences = std::move(fences), op, eff_timeout]() mutable -> int {
        for (size_t i = 0; i < cont.size(); ++i) {
          waitMpsFence(fences[i]);
          runC2CAllReduceSingle(cont[i], op, eff_timeout, *coll_lane_);
          if (was_nc[i]) {
            origs[i].copy_(cont[i]);
            syncAfterDeviceCopy(origs[i]);
          }
        }
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::c2cBroadcast(
    std::vector<Tensor>& tensors,
    int root_domain_idx,
    std::chrono::milliseconds timeout) {
  if (!topo_.is_domain_leader) {
    TP_THROW(
        RuntimeError,
        "ProcessGroupHetero::c2cBroadcast called on non-leader rank ",
        rank_);
  }
  const auto eff_timeout = (timeout == kUnsetTimeout) ? options_.timeout : timeout;
  std::vector<Tensor> origs = tensors;
  std::vector<Tensor> cont;
  std::vector<bool> was_nc;
  std::vector<MpsStreamFence> fences;
  for (auto& t : tensors) {
    const bool nc = !t.is_contiguous();
    Tensor c = nc ? t.contiguous() : t;
    fences.push_back(captureMpsFence(c));
    syncCallingThreadStream(c);
    was_nc.push_back(nc);
    cont.push_back(std::move(c));
  }
  return enqueueColl(
      "hetero:c2c_broadcast",
      origs,
      [this, origs = std::move(origs), cont = std::move(cont), was_nc = std::move(was_nc), fences = std::move(fences), root_domain_idx, eff_timeout]() mutable -> int {
        for (size_t i = 0; i < cont.size(); ++i) {
          waitMpsFence(fences[i]);
          runC2CBroadcastSingle(cont[i], root_domain_idx, eff_timeout, *coll_lane_);
          if (was_nc[i]) {
            origs[i].copy_(cont[i]);
            syncAfterDeviceCopy(origs[i]);
          }
        }
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::c2cReduce(
    std::vector<Tensor>& tensors,
    int root_domain_idx,
    ReduceOp op,
    std::chrono::milliseconds timeout) {
  if (!topo_.is_domain_leader) {
    TP_THROW(
        RuntimeError,
        "ProcessGroupHetero::c2cReduce called on non-leader rank ",
        rank_);
  }
  const auto eff_timeout = (timeout == kUnsetTimeout) ? options_.timeout : timeout;
  std::vector<Tensor> origs = tensors;
  std::vector<Tensor> cont;
  std::vector<bool> was_nc;
  std::vector<MpsStreamFence> fences;
  for (auto& t : tensors) {
    const bool nc = !t.is_contiguous();
    Tensor c = nc ? t.contiguous() : t;
    fences.push_back(captureMpsFence(c));
    syncCallingThreadStream(c);
    was_nc.push_back(nc);
    cont.push_back(std::move(c));
  }
  return enqueueColl(
      "hetero:c2c_reduce",
      origs,
      [this, origs = std::move(origs), cont = std::move(cont), was_nc = std::move(was_nc), fences = std::move(fences), root_domain_idx, op, eff_timeout]() mutable -> int {
        for (size_t i = 0; i < cont.size(); ++i) {
          waitMpsFence(fences[i]);
          runC2CReduceSingle(
              cont[i], root_domain_idx, op, eff_timeout, *coll_lane_);
          if (was_nc[i]) {
            origs[i].copy_(cont[i]);
            syncAfterDeviceCopy(origs[i]);
          }
        }
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::c2cAllGatherSingle(
    Tensor& output,
    Tensor& input,
    std::chrono::milliseconds timeout) {
  if (!topo_.is_domain_leader) {
    TP_THROW(
        RuntimeError,
        "ProcessGroupHetero::c2cAllGatherSingle called on non-leader rank ",
        rank_);
  }
  const auto eff_timeout = (timeout == kUnsetTimeout) ? options_.timeout : timeout;
  Tensor in_c = input.is_contiguous() ? input : input.contiguous();
  const bool out_nc = !output.is_contiguous();
  Tensor out_c = out_nc ? Tensor(output.sizes().vec(), output.dtype(), output.device()) : output;
  const MpsStreamFence sf_in = captureMpsFence(in_c);
  const MpsStreamFence sf_out = captureMpsFence(out_c);
  syncCallingThreadStream(in_c);
  syncCallingThreadStream(out_c);
  return enqueueColl(
      "hetero:c2c_all_gather_single",
      {output},
      [this, orig = output, out_c, in_c, out_nc, sf_in, sf_out, eff_timeout]() mutable -> int {
        waitMpsFence(sf_in);
        waitMpsFence(sf_out);
        runC2CAllGatherSingle(out_c, in_c, eff_timeout, *coll_lane_);
        if (out_nc) {
          orig.copy_(out_c);
          syncAfterDeviceCopy(orig);
        }
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::c2cBarrier(
    std::chrono::milliseconds timeout) {
  if (!topo_.is_domain_leader) {
    auto w = std::make_shared<WorkHetero>("hetero:c2c_barrier");
    w->finish();
    return w;
  }
  const auto eff_timeout = (timeout == kUnsetTimeout) ? options_.timeout : timeout;
  return enqueueColl(
      "hetero:c2c_barrier",
      {},
      [this, eff_timeout]() -> int {
#ifdef TP_USE_TB
        if (c2c_tb_) {
          c2c_tb_->barrier(eff_timeout)->wait();
        } else if (tb_) {
          tb_->barrier(eff_timeout)->wait();
        }
#elif defined(USE_P10D_GLOO)
        if (c2c_gloo_) {
          c2c_gloo_->barrier(eff_timeout)->wait();
        } else if (gloo_) {
          gloo_->barrier(eff_timeout)->wait();
        }
#endif
        return -1;
      });
}

// ---------------------------------------------------------------------------
// Public Collectives & Point-to-Point API
// ---------------------------------------------------------------------------

std::shared_ptr<WorkHetero> ProcessGroupHetero::broadcast(
    std::vector<Tensor>& tensors,
    int root_rank,
    int root_tensor,
    std::chrono::milliseconds timeout) {
  (void)root_tensor;
  if (tensors.size() != 1) {
    TP_THROW(ValueError, "ProcessGroupHetero::broadcast: expects single tensor");
  }
  if (root_rank < 0 || root_rank >= size_) {
    TP_THROW(ValueError, "ProcessGroupHetero::broadcast: root_rank out of range");
  }
  Tensor orig = tensors[0];
  const bool nc = !orig.is_contiguous();
  Tensor work_t = nc
      ? (rank_ == root_rank
             ? orig.contiguous()
             : Tensor(orig.sizes().vec(), orig.dtype(), orig.device()))
      : orig;
  const MpsStreamFence sf = captureMpsFence(work_t);
  syncCallingThreadStream(work_t);
  const auto eff_timeout =
      (timeout <= std::chrono::milliseconds(0)) ? options_.timeout : timeout;

  return enqueueColl(
      "hetero:broadcast",
      {orig},
      [this, orig, work_t, nc, root_rank, eff_timeout, sf]() mutable -> int {
        waitMpsFence(sf);
        runBroadcastSingle(work_t, root_rank, eff_timeout, *coll_lane_);
        if (nc && rank_ != root_rank) {
          orig.copy_(work_t);
          syncAfterDeviceCopy(orig);
        }
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::allreduce(
    std::vector<Tensor>& tensors,
    ReduceOp op,
    std::chrono::milliseconds timeout) {
  if (tensors.empty()) {
    TP_THROW(ValueError, "ProcessGroupHetero::allreduce: empty tensor list");
  }
  std::vector<Tensor> origs = tensors;
  std::vector<Tensor> work_ts;
  std::vector<bool> ncs;
  work_ts.reserve(origs.size());
  ncs.reserve(origs.size());
  for (const auto& t : origs) {
    const bool nc = !t.is_contiguous();
    ncs.push_back(nc);
    work_ts.push_back(nc ? t.contiguous() : t);
  }
  const MpsStreamFence sf = captureMpsFenceList(work_ts);
  syncCallingThreadStreamList(work_ts);
  const auto eff_timeout =
      (timeout <= std::chrono::milliseconds(0)) ? options_.timeout : timeout;

  return enqueueColl(
      "hetero:allreduce",
      origs,
      [this, origs, work_ts, ncs, op, eff_timeout, sf]() mutable -> int {
        waitMpsFence(sf);
        for (size_t i = 0; i < work_ts.size(); ++i) {
          runAllReduceSingle(work_ts[i], op, eff_timeout, *coll_lane_);
          if (ncs[i]) {
            origs[i].copy_(work_ts[i]);
            syncAfterDeviceCopy(origs[i]);
          }
        }
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::allreduce_coalesced(
    std::vector<Tensor>& tensors,
    ReduceOp op,
    std::chrono::milliseconds timeout) {
  return allreduce(tensors, op, timeout);
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::reduce(
    std::vector<Tensor>& tensors,
    int root_rank,
    int root_tensor,
    ReduceOp op,
    std::chrono::milliseconds timeout) {
  (void)root_tensor;
  if (tensors.size() != 1) {
    TP_THROW(ValueError, "ProcessGroupHetero::reduce: expects single tensor");
  }
  if (root_rank < 0 || root_rank >= size_) {
    TP_THROW(ValueError, "ProcessGroupHetero::reduce: root_rank out of range");
  }
  Tensor orig = tensors[0];
  const bool nc = !orig.is_contiguous();
  Tensor work_t = nc ? orig.contiguous() : orig;
  const MpsStreamFence sf = captureMpsFence(work_t);
  syncCallingThreadStream(work_t);
  const auto eff_timeout =
      (timeout <= std::chrono::milliseconds(0)) ? options_.timeout : timeout;

  return enqueueColl(
      "hetero:reduce",
      {orig},
      [this, orig, work_t, nc, root_rank, op, eff_timeout, sf]() mutable -> int {
        waitMpsFence(sf);
        const size_t nbytes = tensorByteSize(work_t);
        if (nbytes == 0) return -1;
        const Device dev = work_t.device();
        if (isDirectHostAccessible(dev)) {
          Tensor view = wrapHostBuffer(
              work_t.data_ptr(), work_t.numel(), work_t.dtype());
          wireReduceSync(view, root_rank, op, eff_timeout);
        } else {
          coll_lane_->launchD2H(0, work_t.data_ptr(), dev, nbytes);
          coll_lane_->waitD2H(0);
          Tensor view = wrapHostBuffer(
              coll_lane_->slots[0].data.get(), work_t.numel(), work_t.dtype());
          wireReduceSync(view, root_rank, op, eff_timeout);
          if (rank_ == root_rank) {
            coll_lane_->launchH2D(0, work_t.data_ptr(), dev, nbytes);
            coll_lane_->syncAllH2D();
          }
        }
        if (nc && rank_ == root_rank) {
          orig.copy_(work_t);
          syncAfterDeviceCopy(orig);
        }
        stat_bytes_wire_raw_.fetch_add(nbytes, std::memory_order_relaxed);
        stat_bytes_wire_compressed_.fetch_add(nbytes, std::memory_order_relaxed);
        stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::all_gather_into_tensor(
    Tensor& output,
    Tensor& input,
    std::chrono::milliseconds timeout) {
  const bool in_nc = !input.is_contiguous();
  const bool out_nc = !output.is_contiguous();
  Tensor in_c = in_nc ? input.contiguous() : input;
  Tensor out_c = out_nc
      ? Tensor(output.sizes().vec(), output.dtype(), output.device())
      : output;
  const MpsStreamFence sf_in = captureMpsFence(in_c);
  const MpsStreamFence sf_out = captureMpsFence(out_c);
  syncCallingThreadStream(in_c);
  syncCallingThreadStream(out_c);
  const auto eff_timeout =
      (timeout <= std::chrono::milliseconds(0)) ? options_.timeout : timeout;

  return enqueueColl(
      "hetero:all_gather_single",
      {output},
      [this, out_orig = output, in_c, out_c, out_nc, eff_timeout, sf_in, sf_out]() mutable -> int {
        waitMpsFence(sf_in);
        waitMpsFence(sf_out);
        const size_t in_bytes = tensorByteSize(in_c);
        const size_t out_bytes = tensorByteSize(out_c);
        if (in_bytes == 0 || out_bytes == 0) return -1;
        const Device in_dev = in_c.device();
        const Device out_dev = out_c.device();

        void* in_host = nullptr;
        if (isDirectHostAccessible(in_dev)) {
          in_host = in_c.data_ptr();
        } else {
          coll_lane_->launchD2H(0, in_c.data_ptr(), in_dev, in_bytes);
          coll_lane_->waitD2H(0);
          in_host = coll_lane_->slots[0].data.get();
        }
        void* out_host = nullptr;
        if (isDirectHostAccessible(out_dev)) {
          out_host = out_c.data_ptr();
        } else {
          out_host = coll_lane_->ensureSlot(1, out_bytes, out_dev).data.get();
        }
        Tensor h_in = wrapHostBuffer(in_host, in_c.numel(), in_c.dtype());
        Tensor h_out = wrapHostBuffer(out_host, out_c.numel(), out_c.dtype());
        wireAllGatherSingleSync(h_out, h_in, eff_timeout);
        if (!isDirectHostAccessible(out_dev)) {
          coll_lane_->launchH2D(1, out_c.data_ptr(), out_dev, out_bytes);
          coll_lane_->syncAllH2D();
        }
        if (out_nc) {
          out_orig.copy_(out_c);
          syncAfterDeviceCopy(out_orig);
        }
        stat_bytes_wire_raw_.fetch_add(in_bytes, std::memory_order_relaxed);
        stat_bytes_wire_compressed_.fetch_add(in_bytes, std::memory_order_relaxed);
        stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::allgather(
    std::vector<std::vector<Tensor>>& outputs,
    std::vector<Tensor>& inputs,
    std::chrono::milliseconds timeout) {
  if (inputs.size() != 1 || outputs.size() != 1 ||
      outputs[0].size() != static_cast<size_t>(size_)) {
    TP_THROW(
        ValueError,
        "ProcessGroupHetero::allgather: expected 1 input and world_size outputs");
  }
  Tensor in_c = inputs[0].is_contiguous() ? inputs[0] : inputs[0].contiguous();
  const size_t expected_chunk_bytes = tensorByteSize(in_c);
  std::vector<Tensor> out_origs = outputs[0];
  std::vector<Tensor> out_cs;
  std::vector<bool> out_ncs;
  out_cs.reserve(out_origs.size());
  out_ncs.reserve(out_origs.size());
  for (const auto& t : out_origs) {
    if (tensorByteSize(t) != expected_chunk_bytes) {
      TP_THROW(
          ValueError,
          "ProcessGroupHetero::allgather: output tensor byte size mismatch");
    }
    const bool nc = !t.is_contiguous();
    out_ncs.push_back(nc);
    out_cs.push_back(nc ? Tensor(t.sizes().vec(), t.dtype(), t.device()) : t);
  }
  const MpsStreamFence sf_in = captureMpsFence(in_c);
  const MpsStreamFence sf_out = captureMpsFenceList(out_cs);
  syncCallingThreadStream(in_c);
  syncCallingThreadStreamList(out_cs);
  const auto eff_timeout =
      (timeout <= std::chrono::milliseconds(0)) ? options_.timeout : timeout;

  return enqueueColl(
      "hetero:allgather",
      out_origs,
      [this, in_c, out_origs, out_cs, out_ncs, eff_timeout, sf_in, sf_out]() mutable -> int {
        waitMpsFence(sf_in);
        waitMpsFence(sf_out);
        const size_t chunk_bytes = tensorByteSize(in_c);
        if (chunk_bytes == 0) return -1;
        const size_t total_bytes = chunk_bytes * static_cast<size_t>(size_);
        const Device in_dev = in_c.device();
        void* in_host = nullptr;
        if (isDirectHostAccessible(in_dev)) {
          in_host = in_c.data_ptr();
        } else {
          coll_lane_->launchD2H(0, in_c.data_ptr(), in_dev, chunk_bytes);
          coll_lane_->waitD2H(0);
          in_host = coll_lane_->slots[0].data.get();
        }
        const Device out_dev = out_cs[0].device();
        auto& out_slot = coll_lane_->ensureSlot(1, total_bytes, out_dev);
        Tensor h_in = wrapHostBuffer(in_host, in_c.numel(), in_c.dtype());
        Tensor h_out = wrapHostBuffer(
            out_slot.data.get(), in_c.numel() * size_, in_c.dtype());
        wireAllGatherSingleSync(h_out, h_in, eff_timeout);
        auto* gathered = static_cast<uint8_t*>(out_slot.data.get());
        for (int r = 0; r < size_; ++r) {
          Tensor& dst = out_cs[static_cast<size_t>(r)];
          const Device d = dst.device();
          if (isDirectHostAccessible(d)) {
            std::memcpy(
                dst.data_ptr(),
                gathered + static_cast<size_t>(r) * chunk_bytes,
                chunk_bytes);
          } else {
            // Stage rank slice via H2D.
            auto& slice_slot = coll_lane_->ensureSlot(2, chunk_bytes, d);
            coll_lane_->waitH2D(2);
            std::memcpy(
                slice_slot.data.get(),
                gathered + static_cast<size_t>(r) * chunk_bytes,
                chunk_bytes);
            coll_lane_->launchH2D(2, dst.data_ptr(), d, chunk_bytes);
            coll_lane_->waitH2D(2);
          }
          if (out_ncs[static_cast<size_t>(r)]) {
            out_origs[static_cast<size_t>(r)].copy_(dst);
            syncAfterDeviceCopy(out_origs[static_cast<size_t>(r)]);
          }
        }
        coll_lane_->syncAllH2D();
        stat_bytes_wire_raw_.fetch_add(chunk_bytes, std::memory_order_relaxed);
        stat_bytes_wire_compressed_.fetch_add(chunk_bytes, std::memory_order_relaxed);
        stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::allgather_coalesced(
    std::vector<std::vector<Tensor>>& outputs,
    std::vector<Tensor>& inputs,
    std::chrono::milliseconds timeout) {
  if (outputs.size() != static_cast<size_t>(size_)) {
    TP_THROW(
        ValueError,
        "ProcessGroupHetero::allgather_coalesced: outputs length must match world size");
  }
  const size_t n = inputs.size();
  std::vector<Tensor> flat_outputs;
  for (auto& lst : outputs) {
    if (lst.size() != n) {
      TP_THROW(
          ValueError,
          "ProcessGroupHetero::allgather_coalesced: per-rank output count must match inputs");
    }
    for (size_t idx = 0; idx < n; ++idx) {
      if (tensorByteSize(lst[idx]) != tensorByteSize(inputs[idx])) {
        TP_THROW(
            ValueError,
            "ProcessGroupHetero::allgather_coalesced: output tensor byte size mismatch");
      }
    }
    flat_outputs.insert(flat_outputs.end(), lst.begin(), lst.end());
  }
  std::vector<Tensor> in_cs;
  in_cs.reserve(n);
  for (const auto& t : inputs) {
    in_cs.push_back(t.is_contiguous() ? t : t.contiguous());
  }
  const MpsStreamFence sf_in = captureMpsFenceList(in_cs);
  const MpsStreamFence sf_out = captureMpsFenceList(flat_outputs);
  syncCallingThreadStreamList(in_cs);
  syncCallingThreadStreamList(flat_outputs);
  const auto eff_timeout =
      (timeout <= std::chrono::milliseconds(0)) ? options_.timeout : timeout;

  return enqueueColl(
      "hetero:allgather_coalesced",
      flat_outputs,
      [this, outputs, in_cs, eff_timeout, sf_in, sf_out]() mutable -> int {
        waitMpsFence(sf_in);
        waitMpsFence(sf_out);
        for (size_t idx = 0; idx < in_cs.size(); ++idx) {
          Tensor& in_t = in_cs[idx];
          const size_t cb = tensorByteSize(in_t);
          if (cb == 0) continue;
          const size_t tb = cb * static_cast<size_t>(size_);
          void* in_host = isDirectHostAccessible(in_t.device())
              ? in_t.data_ptr()
              : [&]() {
                  coll_lane_->launchD2H(0, in_t.data_ptr(), in_t.device(), cb);
                  coll_lane_->waitD2H(0);
                  return coll_lane_->slots[0].data.get();
                }();
          auto& out_slot = coll_lane_->ensureSlot(1, tb, in_t.device());
          Tensor h_in = wrapHostBuffer(in_host, in_t.numel(), in_t.dtype());
          Tensor h_out = wrapHostBuffer(
              out_slot.data.get(), in_t.numel() * size_, in_t.dtype());
          wireAllGatherSingleSync(h_out, h_in, eff_timeout);
          auto* gathered = static_cast<uint8_t*>(out_slot.data.get());
          for (int r = 0; r < size_; ++r) {
            Tensor& orig = outputs[static_cast<size_t>(r)][idx];
            Tensor dst = orig.is_contiguous()
                ? orig
                : Tensor(orig.sizes().vec(), orig.dtype(), orig.device());
            if (isDirectHostAccessible(dst.device())) {
              std::memcpy(
                  dst.data_ptr(),
                  gathered + static_cast<size_t>(r) * cb,
                  cb);
            } else {
              auto& sl = coll_lane_->ensureSlot(2, cb, dst.device());
              coll_lane_->waitH2D(2);
              std::memcpy(
                  sl.data.get(), gathered + static_cast<size_t>(r) * cb, cb);
              coll_lane_->launchH2D(2, dst.data_ptr(), dst.device(), cb);
              coll_lane_->waitH2D(2);
            }
            if (!orig.is_contiguous()) {
              orig.copy_(dst);
              syncAfterDeviceCopy(orig);
            }
          }
          stat_bytes_wire_raw_.fetch_add(cb, std::memory_order_relaxed);
          stat_bytes_wire_compressed_.fetch_add(cb, std::memory_order_relaxed);
          stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
        }
        coll_lane_->syncAllH2D();
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::all_gather_single_coalesced(
    std::vector<Tensor>& outputs,
    std::vector<Tensor>& inputs,
    std::chrono::milliseconds timeout) {
  if (outputs.size() != inputs.size()) {
    TP_THROW(
        ValueError,
        "ProcessGroupHetero::all_gather_single_coalesced: mismatched list lengths");
  }
  std::vector<Tensor> in_cs;
  std::vector<Tensor> out_origs = outputs;
  std::vector<Tensor> out_cs;
  std::vector<bool> out_ncs;
  for (size_t i = 0; i < inputs.size(); ++i) {
    in_cs.push_back(inputs[i].is_contiguous() ? inputs[i] : inputs[i].contiguous());
    const bool nc = !outputs[i].is_contiguous();
    out_ncs.push_back(nc);
    out_cs.push_back(
        nc ? Tensor(outputs[i].sizes().vec(), outputs[i].dtype(), outputs[i].device())
           : outputs[i]);
  }
  const MpsStreamFence sf_in = captureMpsFenceList(in_cs);
  const MpsStreamFence sf_out = captureMpsFenceList(out_cs);
  syncCallingThreadStreamList(in_cs);
  syncCallingThreadStreamList(out_cs);
  const auto eff_timeout =
      (timeout <= std::chrono::milliseconds(0)) ? options_.timeout : timeout;

  return enqueueColl(
      "hetero:all_gather_single_coalesced",
      out_origs,
      [this, in_cs, out_origs, out_cs, out_ncs, eff_timeout, sf_in, sf_out]() mutable -> int {
        waitMpsFence(sf_in);
        waitMpsFence(sf_out);
        for (size_t i = 0; i < in_cs.size(); ++i) {
          const size_t in_b = tensorByteSize(in_cs[i]);
          const size_t out_b = tensorByteSize(out_cs[i]);
          if (in_b == 0 || out_b == 0) continue;
          void* in_host = isDirectHostAccessible(in_cs[i].device())
              ? in_cs[i].data_ptr()
              : [&]() {
                  coll_lane_->launchD2H(0, in_cs[i].data_ptr(), in_cs[i].device(), in_b);
                  coll_lane_->waitD2H(0);
                  return coll_lane_->slots[0].data.get();
                }();
          void* out_host = isDirectHostAccessible(out_cs[i].device())
              ? out_cs[i].data_ptr()
              : coll_lane_->ensureSlot(1, out_b, out_cs[i].device()).data.get();
          Tensor h_in = wrapHostBuffer(in_host, in_cs[i].numel(), in_cs[i].dtype());
          Tensor h_out = wrapHostBuffer(out_host, out_cs[i].numel(), out_cs[i].dtype());
          wireAllGatherSingleSync(h_out, h_in, eff_timeout);
          if (!isDirectHostAccessible(out_cs[i].device())) {
            coll_lane_->launchH2D(1, out_cs[i].data_ptr(), out_cs[i].device(), out_b);
            coll_lane_->waitH2D(1);
          }
          if (out_ncs[i]) {
            out_origs[i].copy_(out_cs[i]);
            syncAfterDeviceCopy(out_origs[i]);
          }
          stat_bytes_wire_raw_.fetch_add(in_b, std::memory_order_relaxed);
          stat_bytes_wire_compressed_.fetch_add(in_b, std::memory_order_relaxed);
          stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
        }
        coll_lane_->syncAllH2D();
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::gather_single(
    Tensor& output,
    Tensor& input,
    int root_rank,
    std::chrono::milliseconds timeout) {
  if (root_rank < 0 || root_rank >= size_) {
    TP_THROW(ValueError, "ProcessGroupHetero::gather_single: root_rank out of range");
  }
  Tensor in_c = input.is_contiguous() ? input : input.contiguous();
  const bool is_root = (rank_ == root_rank);
  const bool out_nc = is_root && output.defined() && !output.is_contiguous();
  Tensor out_c = out_nc
      ? Tensor(output.sizes().vec(), output.dtype(), output.device())
      : output;
  const MpsStreamFence sf_in = captureMpsFence(in_c);
  const MpsStreamFence sf_out = is_root ? captureMpsFence(out_c) : MpsStreamFence{};
  syncCallingThreadStream(in_c);
  if (is_root) syncCallingThreadStream(out_c);
  const auto eff_timeout =
      (timeout <= std::chrono::milliseconds(0)) ? options_.timeout : timeout;

  return enqueueColl(
      "hetero:gather_single",
      is_root ? std::vector<Tensor>{output} : std::vector<Tensor>{},
      [this, out_orig = output, in_c, out_c, out_nc, is_root, root_rank, eff_timeout, sf_in, sf_out]() mutable -> int {
        waitMpsFence(sf_in);
        if (is_root) waitMpsFence(sf_out);
        const size_t in_b = tensorByteSize(in_c);
        if (in_b == 0) return -1;
        void* in_host = isDirectHostAccessible(in_c.device())
            ? in_c.data_ptr()
            : [&]() {
                coll_lane_->launchD2H(0, in_c.data_ptr(), in_c.device(), in_b);
                coll_lane_->waitD2H(0);
                return coll_lane_->slots[0].data.get();
              }();
        Tensor h_in = wrapHostBuffer(in_host, in_c.numel(), in_c.dtype());
        Tensor h_out;
        const size_t out_b = is_root ? tensorByteSize(out_c) : 0;
        if (is_root) {
          void* out_host = isDirectHostAccessible(out_c.device())
              ? out_c.data_ptr()
              : coll_lane_->ensureSlot(1, out_b, out_c.device()).data.get();
          h_out = wrapHostBuffer(out_host, out_c.numel(), out_c.dtype());
        } else {
          h_out = wrapHostBuffer(in_host, in_c.numel(), in_c.dtype());
        }
        wireGatherSingleSync(h_out, h_in, root_rank, eff_timeout);
        if (is_root && !isDirectHostAccessible(out_c.device())) {
          coll_lane_->launchH2D(1, out_c.data_ptr(), out_c.device(), out_b);
          coll_lane_->syncAllH2D();
        }
        if (out_nc) {
          out_orig.copy_(out_c);
          syncAfterDeviceCopy(out_orig);
        }
        stat_bytes_wire_raw_.fetch_add(in_b, std::memory_order_relaxed);
        stat_bytes_wire_compressed_.fetch_add(in_b, std::memory_order_relaxed);
        stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::gather(
    std::vector<std::vector<Tensor>>& outputs,
    std::vector<Tensor>& inputs,
    int root_rank,
    std::chrono::milliseconds timeout) {
  if (inputs.size() != 1) {
    TP_THROW(ValueError, "ProcessGroupHetero::gather: expects single input tensor");
  }
  if (root_rank < 0 || root_rank >= size_) {
    TP_THROW(ValueError, "ProcessGroupHetero::gather: root_rank out of range");
  }
  const bool is_root = (rank_ == root_rank);
  if (is_root &&
      (outputs.size() != 1 || outputs[0].size() != static_cast<size_t>(size_))) {
    TP_THROW(
        ValueError,
        "ProcessGroupHetero::gather: root rank expects world_size output tensors");
  }
  Tensor in_c = inputs[0].is_contiguous() ? inputs[0] : inputs[0].contiguous();
  const size_t expected_cb = tensorByteSize(in_c);
  std::vector<Tensor> out_origs;
  std::vector<Tensor> out_cs;
  std::vector<bool> out_ncs;
  if (is_root) {
    out_origs = outputs[0];
    for (const auto& t : out_origs) {
      if (tensorByteSize(t) != expected_cb) {
        TP_THROW(
            ValueError,
            "ProcessGroupHetero::gather: output tensor byte size mismatch");
      }
      const bool nc = !t.is_contiguous();
      out_ncs.push_back(nc);
      out_cs.push_back(nc ? Tensor(t.sizes().vec(), t.dtype(), t.device()) : t);
    }
  }
  const MpsStreamFence sf_in = captureMpsFence(in_c);
  const MpsStreamFence sf_out =
      is_root ? captureMpsFenceList(out_cs) : MpsStreamFence{};
  syncCallingThreadStream(in_c);
  if (is_root) syncCallingThreadStreamList(out_cs);
  const auto eff_timeout =
      (timeout <= std::chrono::milliseconds(0)) ? options_.timeout : timeout;

  return enqueueColl(
      "hetero:gather",
      out_origs,
      [this, in_c, out_origs, out_cs, out_ncs, is_root, root_rank, eff_timeout, sf_in, sf_out]() mutable -> int {
        waitMpsFence(sf_in);
        if (is_root) waitMpsFence(sf_out);
        const size_t cb = tensorByteSize(in_c);
        if (cb == 0) return -1;
        void* in_host = isDirectHostAccessible(in_c.device())
            ? in_c.data_ptr()
            : [&]() {
                coll_lane_->launchD2H(0, in_c.data_ptr(), in_c.device(), cb);
                coll_lane_->waitD2H(0);
                return coll_lane_->slots[0].data.get();
              }();
        Tensor h_in = wrapHostBuffer(in_host, in_c.numel(), in_c.dtype());
        Tensor h_out;
        if (is_root) {
          const size_t tb = cb * static_cast<size_t>(size_);
          auto& sl = coll_lane_->ensureSlot(1, tb, out_cs[0].device());
          h_out = wrapHostBuffer(sl.data.get(), in_c.numel() * size_, in_c.dtype());
        } else {
          h_out = h_in;
        }
        wireGatherSingleSync(h_out, h_in, root_rank, eff_timeout);
        if (is_root) {
          auto* gathered = static_cast<uint8_t*>(coll_lane_->slots[1].data.get());
          for (int r = 0; r < size_; ++r) {
            Tensor& dst = out_cs[static_cast<size_t>(r)];
            if (isDirectHostAccessible(dst.device())) {
              std::memcpy(
                  dst.data_ptr(), gathered + static_cast<size_t>(r) * cb, cb);
            } else {
              auto& sl = coll_lane_->ensureSlot(2, cb, dst.device());
              coll_lane_->waitH2D(2);
              std::memcpy(
                  sl.data.get(), gathered + static_cast<size_t>(r) * cb, cb);
              coll_lane_->launchH2D(2, dst.data_ptr(), dst.device(), cb);
              coll_lane_->waitH2D(2);
            }
            if (out_ncs[static_cast<size_t>(r)]) {
              out_origs[static_cast<size_t>(r)].copy_(dst);
              syncAfterDeviceCopy(out_origs[static_cast<size_t>(r)]);
            }
          }
          coll_lane_->syncAllH2D();
        }
        stat_bytes_wire_raw_.fetch_add(cb, std::memory_order_relaxed);
        stat_bytes_wire_compressed_.fetch_add(cb, std::memory_order_relaxed);
        stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::scatter(
    std::vector<Tensor>& outputs,
    std::vector<std::vector<Tensor>>& inputs,
    int root_rank,
    std::chrono::milliseconds timeout) {
  if (outputs.size() != 1) {
    TP_THROW(ValueError, "ProcessGroupHetero::scatter: expects single output tensor");
  }
  if (root_rank < 0 || root_rank >= size_) {
    TP_THROW(ValueError, "ProcessGroupHetero::scatter: root_rank out of range");
  }
  const bool is_root = (rank_ == root_rank);
  if (is_root &&
      (inputs.size() != 1 || inputs[0].size() != static_cast<size_t>(size_))) {
    TP_THROW(
        ValueError,
        "ProcessGroupHetero::scatter: root rank expects world_size input tensors");
  }
  Tensor out_orig = outputs[0];
  const size_t expected_cb = tensorByteSize(out_orig);
  const bool out_nc = !out_orig.is_contiguous();
  Tensor out_c = out_nc
      ? Tensor(out_orig.sizes().vec(), out_orig.dtype(), out_orig.device())
      : out_orig;
  std::vector<Tensor> in_cs;
  if (is_root) {
    for (const auto& t : inputs[0]) {
      if (tensorByteSize(t) != expected_cb) {
        TP_THROW(
            ValueError,
            "ProcessGroupHetero::scatter: input tensor byte size mismatch");
      }
      in_cs.push_back(t.is_contiguous() ? t : t.contiguous());
    }
  }
  const MpsStreamFence sf_out = captureMpsFence(out_c);
  const MpsStreamFence sf_in =
      is_root ? captureMpsFenceList(in_cs) : MpsStreamFence{};
  syncCallingThreadStream(out_c);
  if (is_root) syncCallingThreadStreamList(in_cs);
  const auto eff_timeout =
      (timeout <= std::chrono::milliseconds(0)) ? options_.timeout : timeout;

  return enqueueColl(
      "hetero:scatter",
      {out_orig},
      [this, out_orig, out_c, out_nc, in_cs, is_root, root_rank, eff_timeout, sf_out, sf_in]() mutable -> int {
        waitMpsFence(sf_out);
        if (is_root) waitMpsFence(sf_in);
        const size_t cb = tensorByteSize(out_c);
        if (cb == 0) return -1;
        std::vector<Tensor> host_ins;
        if (is_root) {
          host_ins.reserve(static_cast<size_t>(size_));
          const size_t total_b = cb * static_cast<size_t>(size_);
          auto& in_slot = coll_lane_->ensureSlot(0, total_b, in_cs[0].device());
          auto* base = static_cast<uint8_t*>(in_slot.data.get());
          for (int r = 0; r < size_; ++r) {
            Tensor& src = in_cs[static_cast<size_t>(r)];
            if (isDirectHostAccessible(src.device())) {
              host_ins.push_back(
                  wrapHostBuffer(src.data_ptr(), src.numel(), src.dtype()));
            } else {
              auto& sl = coll_lane_->ensureSlot(2, cb, src.device());
              coll_lane_->launchD2H(2, src.data_ptr(), src.device(), cb);
              coll_lane_->waitD2H(2);
              std::memcpy(base + static_cast<size_t>(r) * cb, sl.data.get(), cb);
              host_ins.push_back(wrapHostBuffer(
                  base + static_cast<size_t>(r) * cb, src.numel(), src.dtype()));
            }
          }
        }
        void* out_host = isDirectHostAccessible(out_c.device())
            ? out_c.data_ptr()
            : coll_lane_->ensureSlot(1, cb, out_c.device()).data.get();
        Tensor h_out = wrapHostBuffer(out_host, out_c.numel(), out_c.dtype());
        wireScatterSync(h_out, host_ins, root_rank, eff_timeout);
        if (!isDirectHostAccessible(out_c.device())) {
          coll_lane_->launchH2D(1, out_c.data_ptr(), out_c.device(), cb);
          coll_lane_->syncAllH2D();
        }
        if (out_nc) {
          out_orig.copy_(out_c);
          syncAfterDeviceCopy(out_orig);
        }
        stat_bytes_wire_raw_.fetch_add(cb, std::memory_order_relaxed);
        stat_bytes_wire_compressed_.fetch_add(cb, std::memory_order_relaxed);
        stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::reduce_scatter_tensor(
    Tensor& output,
    Tensor& input,
    ReduceOp op,
    std::chrono::milliseconds timeout) {
  Tensor in_c = input.is_contiguous() ? input : input.contiguous();
  const bool out_nc = !output.is_contiguous();
  Tensor out_c = out_nc
      ? Tensor(output.sizes().vec(), output.dtype(), output.device())
      : output;
  const MpsStreamFence sf_in = captureMpsFence(in_c);
  const MpsStreamFence sf_out = captureMpsFence(out_c);
  syncCallingThreadStream(in_c);
  syncCallingThreadStream(out_c);
  const auto eff_timeout =
      (timeout <= std::chrono::milliseconds(0)) ? options_.timeout : timeout;

  return enqueueColl(
      "hetero:reduce_scatter_single",
      {output},
      [this, out_orig = output, in_c, out_c, out_nc, op, eff_timeout, sf_in, sf_out]() mutable -> int {
        waitMpsFence(sf_in);
        waitMpsFence(sf_out);
        const size_t in_b = tensorByteSize(in_c);
        const size_t out_b = tensorByteSize(out_c);
        if (in_b == 0 || out_b == 0) return -1;
        void* in_host = isDirectHostAccessible(in_c.device())
            ? in_c.data_ptr()
            : [&]() {
                coll_lane_->launchD2H(0, in_c.data_ptr(), in_c.device(), in_b);
                coll_lane_->waitD2H(0);
                return coll_lane_->slots[0].data.get();
              }();
        void* out_host = isDirectHostAccessible(out_c.device())
            ? out_c.data_ptr()
            : coll_lane_->ensureSlot(1, out_b, out_c.device()).data.get();
        Tensor h_in = wrapHostBuffer(in_host, in_c.numel(), in_c.dtype());
        Tensor h_out = wrapHostBuffer(out_host, out_c.numel(), out_c.dtype());
        wireReduceScatterSingleSync(h_out, h_in, op, eff_timeout);
        if (!isDirectHostAccessible(out_c.device())) {
          coll_lane_->launchH2D(1, out_c.data_ptr(), out_c.device(), out_b);
          coll_lane_->syncAllH2D();
        }
        if (out_nc) {
          out_orig.copy_(out_c);
          syncAfterDeviceCopy(out_orig);
        }
        stat_bytes_wire_raw_.fetch_add(in_b, std::memory_order_relaxed);
        stat_bytes_wire_compressed_.fetch_add(in_b, std::memory_order_relaxed);
        stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::reduce_scatter(
    std::vector<Tensor>& outputs,
    std::vector<std::vector<Tensor>>& inputs,
    ReduceOp op,
    std::chrono::milliseconds timeout) {
  if (outputs.size() != 1 || inputs.size() != 1 ||
      inputs[0].size() != static_cast<size_t>(size_)) {
    TP_THROW(
        ValueError,
        "ProcessGroupHetero::reduce_scatter: expected 1 output and world_size inputs");
  }
  Tensor out_orig = outputs[0];
  const size_t expected_cb = tensorByteSize(out_orig);
  const bool out_nc = !out_orig.is_contiguous();
  Tensor out_c = out_nc
      ? Tensor(out_orig.sizes().vec(), out_orig.dtype(), out_orig.device())
      : out_orig;
  std::vector<Tensor> in_cs;
  for (const auto& t : inputs[0]) {
    if (tensorByteSize(t) != expected_cb) {
      TP_THROW(
          ValueError,
          "ProcessGroupHetero::reduce_scatter: input tensor byte size mismatch");
    }
    in_cs.push_back(t.is_contiguous() ? t : t.contiguous());
  }
  const MpsStreamFence sf_out = captureMpsFence(out_c);
  const MpsStreamFence sf_in = captureMpsFenceList(in_cs);
  syncCallingThreadStream(out_c);
  syncCallingThreadStreamList(in_cs);
  const auto eff_timeout =
      (timeout <= std::chrono::milliseconds(0)) ? options_.timeout : timeout;

  return enqueueColl(
      "hetero:reduce_scatter",
      {out_orig},
      [this, out_orig, out_c, out_nc, in_cs, op, eff_timeout, sf_out, sf_in]() mutable -> int {
        waitMpsFence(sf_out);
        waitMpsFence(sf_in);
        const size_t cb = tensorByteSize(out_c);
        if (cb == 0) return -1;
        const size_t total_b = cb * static_cast<size_t>(size_);
        auto& in_slot = coll_lane_->ensureSlot(0, total_b, in_cs[0].device());
        auto* base = static_cast<uint8_t*>(in_slot.data.get());
        for (int r = 0; r < size_; ++r) {
          Tensor& src = in_cs[static_cast<size_t>(r)];
          if (isDirectHostAccessible(src.device())) {
            std::memcpy(base + static_cast<size_t>(r) * cb, src.data_ptr(), cb);
          } else {
            auto& sl = coll_lane_->ensureSlot(2, cb, src.device());
            coll_lane_->launchD2H(2, src.data_ptr(), src.device(), cb);
            coll_lane_->waitD2H(2);
            std::memcpy(base + static_cast<size_t>(r) * cb, sl.data.get(), cb);
          }
        }
        void* out_host = isDirectHostAccessible(out_c.device())
            ? out_c.data_ptr()
            : coll_lane_->ensureSlot(1, cb, out_c.device()).data.get();
        Tensor h_in =
            wrapHostBuffer(base, out_c.numel() * size_, out_c.dtype());
        Tensor h_out = wrapHostBuffer(out_host, out_c.numel(), out_c.dtype());
        wireReduceScatterSingleSync(h_out, h_in, op, eff_timeout);
        if (!isDirectHostAccessible(out_c.device())) {
          coll_lane_->launchH2D(1, out_c.data_ptr(), out_c.device(), cb);
          coll_lane_->syncAllH2D();
        }
        if (out_nc) {
          out_orig.copy_(out_c);
          syncAfterDeviceCopy(out_orig);
        }
        stat_bytes_wire_raw_.fetch_add(total_b, std::memory_order_relaxed);
        stat_bytes_wire_compressed_.fetch_add(total_b, std::memory_order_relaxed);
        stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::reduce_scatter_single_coalesced(
    std::vector<Tensor>& outputs,
    std::vector<Tensor>& inputs,
    ReduceOp op,
    std::chrono::milliseconds timeout) {
  if (outputs.size() != inputs.size()) {
    TP_THROW(
        ValueError,
        "ProcessGroupHetero::reduce_scatter_single_coalesced: mismatched lengths");
  }
  std::vector<Tensor> in_cs;
  std::vector<Tensor> out_origs = outputs;
  std::vector<Tensor> out_cs;
  std::vector<bool> out_ncs;
  for (size_t i = 0; i < inputs.size(); ++i) {
    in_cs.push_back(inputs[i].is_contiguous() ? inputs[i] : inputs[i].contiguous());
    const bool nc = !outputs[i].is_contiguous();
    out_ncs.push_back(nc);
    out_cs.push_back(
        nc ? Tensor(outputs[i].sizes().vec(), outputs[i].dtype(), outputs[i].device())
           : outputs[i]);
  }
  const MpsStreamFence sf_in = captureMpsFenceList(in_cs);
  const MpsStreamFence sf_out = captureMpsFenceList(out_cs);
  syncCallingThreadStreamList(in_cs);
  syncCallingThreadStreamList(out_cs);
  const auto eff_timeout =
      (timeout <= std::chrono::milliseconds(0)) ? options_.timeout : timeout;

  return enqueueColl(
      "hetero:reduce_scatter_single_coalesced",
      out_origs,
      [this, in_cs, out_origs, out_cs, out_ncs, op, eff_timeout, sf_in, sf_out]() mutable -> int {
        waitMpsFence(sf_in);
        waitMpsFence(sf_out);
        for (size_t i = 0; i < in_cs.size(); ++i) {
          const size_t in_b = tensorByteSize(in_cs[i]);
          const size_t out_b = tensorByteSize(out_cs[i]);
          if (in_b == 0 || out_b == 0) continue;
          void* in_host = isDirectHostAccessible(in_cs[i].device())
              ? in_cs[i].data_ptr()
              : [&]() {
                  coll_lane_->launchD2H(0, in_cs[i].data_ptr(), in_cs[i].device(), in_b);
                  coll_lane_->waitD2H(0);
                  return coll_lane_->slots[0].data.get();
                }();
          void* out_host = isDirectHostAccessible(out_cs[i].device())
              ? out_cs[i].data_ptr()
              : coll_lane_->ensureSlot(1, out_b, out_cs[i].device()).data.get();
          Tensor h_in = wrapHostBuffer(in_host, in_cs[i].numel(), in_cs[i].dtype());
          Tensor h_out = wrapHostBuffer(out_host, out_cs[i].numel(), out_cs[i].dtype());
          wireReduceScatterSingleSync(h_out, h_in, op, eff_timeout);
          if (!isDirectHostAccessible(out_cs[i].device())) {
            coll_lane_->launchH2D(1, out_cs[i].data_ptr(), out_cs[i].device(), out_b);
            coll_lane_->waitH2D(1);
          }
          if (out_ncs[i]) {
            out_origs[i].copy_(out_cs[i]);
            syncAfterDeviceCopy(out_origs[i]);
          }
          stat_bytes_wire_raw_.fetch_add(in_b, std::memory_order_relaxed);
          stat_bytes_wire_compressed_.fetch_add(in_b, std::memory_order_relaxed);
          stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
        }
        coll_lane_->syncAllH2D();
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::all_to_all_single(
    Tensor& output,
    Tensor& input,
    std::vector<int64_t> output_counts,
    std::vector<int64_t> input_counts,
    std::chrono::milliseconds timeout) {
  Tensor in_c = input.is_contiguous() ? input : input.contiguous();
  const bool out_nc = !output.is_contiguous();
  Tensor out_c = out_nc
      ? Tensor(output.sizes().vec(), output.dtype(), output.device())
      : output;
  const MpsStreamFence sf_in = captureMpsFence(in_c);
  const MpsStreamFence sf_out = captureMpsFence(out_c);
  syncCallingThreadStream(in_c);
  syncCallingThreadStream(out_c);
  const auto eff_timeout =
      (timeout <= std::chrono::milliseconds(0)) ? options_.timeout : timeout;

  return enqueueColl(
      "hetero:all_to_all_single",
      {output},
      [this, out_orig = output, in_c, out_c, out_nc, output_counts = std::move(output_counts), input_counts = std::move(input_counts), eff_timeout, sf_in, sf_out]() mutable -> int {
        waitMpsFence(sf_in);
        waitMpsFence(sf_out);
        const size_t in_b = tensorByteSize(in_c);
        const size_t out_b = tensorByteSize(out_c);
        if (in_b == 0 && out_b == 0) return -1;
        void* in_host = isDirectHostAccessible(in_c.device())
            ? in_c.data_ptr()
            : [&]() {
                coll_lane_->launchD2H(0, in_c.data_ptr(), in_c.device(), in_b);
                coll_lane_->waitD2H(0);
                return coll_lane_->slots[0].data.get();
              }();
        void* out_host = isDirectHostAccessible(out_c.device())
            ? out_c.data_ptr()
            : coll_lane_->ensureSlot(1, std::max<size_t>(1, out_b), out_c.device())
                  .data.get();
        // Preserve full tensor shape so ProcessGroupTB computes row stride accurately.
        Tensor h_in(
            Storage(DataPtr(in_host, &deleteNothing, Device(DeviceType::CPU)), in_b, nullptr, false),
            in_c.sizes().vec(),
            in_c.dtype());
        Tensor h_out(
            Storage(DataPtr(out_host, &deleteNothing, Device(DeviceType::CPU)), out_b, nullptr, false),
            out_c.sizes().vec(),
            out_c.dtype());
        wireAllToAllSingleSync(
            h_out, h_in, output_counts, input_counts, eff_timeout);
        if (!isDirectHostAccessible(out_c.device())) {
          coll_lane_->launchH2D(1, out_c.data_ptr(), out_c.device(), out_b);
          coll_lane_->syncAllH2D();
        }
        if (out_nc) {
          out_orig.copy_(out_c);
          syncAfterDeviceCopy(out_orig);
        }
        stat_bytes_wire_raw_.fetch_add(in_b, std::memory_order_relaxed);
        stat_bytes_wire_compressed_.fetch_add(in_b, std::memory_order_relaxed);
        stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::alltoall(
    std::vector<Tensor>& outputs,
    std::vector<Tensor>& inputs,
    std::chrono::milliseconds timeout) {
  if (outputs.size() != static_cast<size_t>(size_) ||
      inputs.size() != static_cast<size_t>(size_)) {
    TP_THROW(
        ValueError,
        "ProcessGroupHetero::alltoall: input and output lists must match world size");
  }
  std::vector<Tensor> in_cs;
  std::vector<Tensor> out_origs = outputs;
  std::vector<Tensor> out_cs;
  std::vector<bool> out_ncs;
  for (int r = 0; r < size_; ++r) {
    const auto idx = static_cast<size_t>(r);
    in_cs.push_back(inputs[idx].is_contiguous() ? inputs[idx] : inputs[idx].contiguous());
    const bool nc = !outputs[idx].is_contiguous();
    out_ncs.push_back(nc);
    out_cs.push_back(
        nc ? Tensor(outputs[idx].sizes().vec(), outputs[idx].dtype(), outputs[idx].device())
           : outputs[idx]);
  }
  const MpsStreamFence sf_in = captureMpsFenceList(in_cs);
  const MpsStreamFence sf_out = captureMpsFenceList(out_cs);
  syncCallingThreadStreamList(in_cs);
  syncCallingThreadStreamList(out_cs);
  const auto eff_timeout =
      (timeout <= std::chrono::milliseconds(0)) ? options_.timeout : timeout;

  return enqueueColl(
      "hetero:alltoall",
      out_origs,
      [this, in_cs, out_origs, out_cs, out_ncs, eff_timeout, sf_in, sf_out]() mutable -> int {
        waitMpsFence(sf_in);
        waitMpsFence(sf_out);
        size_t total_in_b = 0;
        size_t total_out_b = 0;
        for (int r = 0; r < size_; ++r) {
          total_in_b += tensorByteSize(in_cs[static_cast<size_t>(r)]);
          total_out_b += tensorByteSize(out_cs[static_cast<size_t>(r)]);
        }
        auto& in_slot = coll_lane_->ensureSlot(
            0, std::max<size_t>(1, total_in_b), in_cs[0].device());
        auto& out_slot = coll_lane_->ensureSlot(
            1, std::max<size_t>(1, total_out_b), out_cs[0].device());
        auto* in_base = static_cast<uint8_t*>(in_slot.data.get());
        auto* out_base = static_cast<uint8_t*>(out_slot.data.get());

        std::vector<Tensor> h_ins;
        std::vector<Tensor> h_outs;
        h_ins.reserve(static_cast<size_t>(size_));
        h_outs.reserve(static_cast<size_t>(size_));
        size_t in_off = 0;
        size_t out_off = 0;
        for (int r = 0; r < size_; ++r) {
          const auto idx = static_cast<size_t>(r);
          const size_t ib = tensorByteSize(in_cs[idx]);
          if (isDirectHostAccessible(in_cs[idx].device())) {
            h_ins.push_back(wrapHostBuffer(
                in_cs[idx].data_ptr(), in_cs[idx].numel(), in_cs[idx].dtype()));
          } else {
            if (ib > 0) {
              auto& tmp = coll_lane_->ensureSlot(2, ib, in_cs[idx].device());
              coll_lane_->launchD2H(2, in_cs[idx].data_ptr(), in_cs[idx].device(), ib);
              coll_lane_->waitD2H(2);
              std::memcpy(in_base + in_off, tmp.data.get(), ib);
            }
            h_ins.push_back(wrapHostBuffer(
                in_base + in_off, in_cs[idx].numel(), in_cs[idx].dtype()));
            in_off += ib;
          }
          const size_t ob = tensorByteSize(out_cs[idx]);
          if (isDirectHostAccessible(out_cs[idx].device())) {
            h_outs.push_back(wrapHostBuffer(
                out_cs[idx].data_ptr(), out_cs[idx].numel(), out_cs[idx].dtype()));
          } else {
            h_outs.push_back(wrapHostBuffer(
                out_base + out_off, out_cs[idx].numel(), out_cs[idx].dtype()));
            out_off += ob;
          }
        }
        wireAllToAllSync(h_outs, h_ins, eff_timeout);
        out_off = 0;
        for (int r = 0; r < size_; ++r) {
          const auto idx = static_cast<size_t>(r);
          const size_t ob = tensorByteSize(out_cs[idx]);
          if (!isDirectHostAccessible(out_cs[idx].device())) {
            if (ob > 0) {
              auto& tmp = coll_lane_->ensureSlot(2, ob, out_cs[idx].device());
              coll_lane_->waitH2D(2);
              std::memcpy(tmp.data.get(), out_base + out_off, ob);
              coll_lane_->launchH2D(2, out_cs[idx].data_ptr(), out_cs[idx].device(), ob);
              coll_lane_->waitH2D(2);
            }
            out_off += ob;
          }
          if (out_ncs[idx]) {
            out_origs[idx].copy_(out_cs[idx]);
            syncAfterDeviceCopy(out_origs[idx]);
          }
        }
        coll_lane_->syncAllH2D();
        stat_bytes_wire_raw_.fetch_add(total_in_b, std::memory_order_relaxed);
        stat_bytes_wire_compressed_.fetch_add(total_in_b, std::memory_order_relaxed);
        stat_pipeline_chunks_.fetch_add(1, std::memory_order_relaxed);
        return -1;
      });
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::send(
    std::vector<Tensor>& tensors,
    int dst,
    int tag) {
  if (tensors.size() != 1) {
    TP_THROW(ValueError, "ProcessGroupHetero::send: expects single tensor");
  }
  if (dst < 0 || dst >= size_) {
    TP_THROW(ValueError, "ProcessGroupHetero::send: dst rank out of range");
  }
  Tensor t = tensors[0].is_contiguous() ? tensors[0] : tensors[0].contiguous();
  const MpsStreamFence sf = captureMpsFence(t);
  syncCallingThreadStream(t);
  const HeteroWireCodec codec = active_codec_.load(std::memory_order_relaxed);

  return enqueueP2PSend(
      "hetero:send",
      {t},
      [this, t, dst, tag, codec, sf]() mutable -> int {
        waitMpsFence(sf);
        runP2PSendSingle(t, dst, tag, codec, *p2p_send_lane_);
        return -1;
      });
}

void ProcessGroupHetero::sendSync(const Tensor& tensor, int dst, int tag) {
  std::vector<Tensor> v{tensor};
  send(v, dst, tag)->wait();
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::recv(
    std::vector<Tensor>& tensors,
    int src,
    int tag) {
  if (tensors.size() != 1) {
    TP_THROW(ValueError, "ProcessGroupHetero::recv: expects single tensor");
  }
  if (src < 0 || src >= size_) {
    TP_THROW(ValueError, "ProcessGroupHetero::recv: src rank out of range");
  }
  Tensor orig = tensors[0];
  const bool nc = !orig.is_contiguous();
  Tensor work_t =
      nc ? Tensor(orig.sizes().vec(), orig.dtype(), orig.device()) : orig;
  const MpsStreamFence sf = captureMpsFence(work_t);
  syncCallingThreadStream(work_t);

  return enqueueP2PRecv(
      "hetero:recv",
      {orig},
      [this, orig, work_t, nc, src, tag, sf]() mutable -> int {
        waitMpsFence(sf);
        const int actual =
            runP2PRecvSingle(work_t, src, tag, false, *p2p_recv_lane_);
        if (nc) {
          orig.copy_(work_t);
          syncAfterDeviceCopy(orig);
        }
        return actual;
      });
}

int ProcessGroupHetero::recvSync(Tensor& tensor, int src, int tag) {
  std::vector<Tensor> v{tensor};
  auto w = recv(v, src, tag);
  w->wait();
  return w->source_rank();
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::recvAnysource(
    std::vector<Tensor>& tensors,
    int tag) {
  if (tensors.size() != 1) {
    TP_THROW(
        ValueError, "ProcessGroupHetero::recvAnysource: expects single tensor");
  }
  Tensor orig = tensors[0];
  const bool nc = !orig.is_contiguous();
  Tensor work_t =
      nc ? Tensor(orig.sizes().vec(), orig.dtype(), orig.device()) : orig;
  const MpsStreamFence sf = captureMpsFence(work_t);
  syncCallingThreadStream(work_t);

  return enqueueP2PRecv(
      "hetero:recv_anysource",
      {orig},
      [this, orig, work_t, nc, tag, sf]() mutable -> int {
        waitMpsFence(sf);
        const int actual =
            runP2PRecvSingle(work_t, -1, tag, true, *p2p_recv_lane_);
        if (nc) {
          orig.copy_(work_t);
          syncAfterDeviceCopy(orig);
        }
        return actual;
      });
}

int ProcessGroupHetero::recvAnysourceSync(Tensor& tensor, int tag) {
  std::vector<Tensor> v{tensor};
  auto w = recvAnysource(v, tag);
  w->wait();
  return w->source_rank();
}

std::shared_ptr<WorkHetero> ProcessGroupHetero::barrier(
    std::chrono::milliseconds timeout) {
  const auto eff_timeout =
      (timeout <= std::chrono::milliseconds(0)) ? options_.timeout : timeout;
  return enqueueColl("hetero:barrier", {}, [this, eff_timeout]() -> int {
    wireBarrierSync(eff_timeout);
    return -1;
  });
}

void ProcessGroupHetero::barrierSync(std::chrono::milliseconds timeout) {
  barrier(timeout)->wait();
}

void ProcessGroupHetero::monitoredBarrier(
    std::chrono::milliseconds timeout,
    bool wait_all_ranks) {
  const auto eff_timeout =
      (timeout <= std::chrono::milliseconds(0)) ? options_.timeout : timeout;
  enqueueColl(
      "hetero:monitored_barrier",
      {},
      [this, eff_timeout, wait_all_ranks]() -> int {
#ifdef TP_USE_TB
        tb_->monitoredBarrier(eff_timeout, wait_all_ranks);
#elif defined(USE_P10D_GLOO)
        gloo_->monitoredBarrier(eff_timeout, wait_all_ranks);
#endif
        return -1;
      })
      ->wait();
}

} // namespace distributed
} // namespace tensorplay
