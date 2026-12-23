#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>

namespace tensorplay {

// Backend components, in dispatch-key order.  Every layered key family
// (autograd, autocast, vmap) holds one key per component, laid out in this
// same order, so a backend added here receives all of its layers at once.
//
// PrivateUse1..3 are reserved for out-of-tree backends (NPU/MLU/MUSA/GCU/...)
// that register kernels, allocators, and hooks at load time via Stable ABI.
#define TENSORPLAY_FORALL_BACKEND_COMPONENTS(_) \
    _(CPU)                                      \
    _(CUDA)                                     \
    _(Vulkan)                                   \
    _(SparseCPU)                                \
    _(SparseCUDA)                               \
    _(Sparse)                                   \
    _(Meta)                                     \
    _(MPS)                                      \
    _(PrivateUse1)                              \
    _(SparseCsrCPU)                             \
    _(SparseCsrCUDA)                            \
    _(QuantizedCPU)                             \
    _(QuantizedCUDA)                            \
    _(NestedTensorCPU)                          \
    _(NestedTensorCUDA)                         \
    _(PrivateUse2)                              \
    _(PrivateUse3)

// Orthogonal backend component axis for algebraic decomposition / composition
// of dispatch keys (Device/Backend x Functionality).
enum class BackendComponent : uint8_t {
    Invalid = 0,
    CPU,
    CUDA,
    Vulkan,
    Meta,
    MPS,
    PrivateUse1,
    PrivateUse2,
    PrivateUse3,
    Sparse,
};

// Orthogonal functionality axis (layout / view / autograd / autocast /
// transform / composite).
enum class Functionality : uint8_t {
    Dense = 0,
    Sparse,
    SparseCsr,
    Quantized,
    NestedTensor,
    Conjugate,
    Negative,
    ZeroTensor,
    Python,
    PythonDispatcher,
    ADInplaceOrView,
    DynamicLayerBackMode,
    Autograd,
    Autocast,
    Vmap,
    CompositeExplicitAutograd,
    CompositeExplicitAutogradNonFunctional,
    CompositeImplicitAutograd,
    Composite,
    Functionalize,
    FuncTorchBatched,
    FuncTorchGradWrapper,
    VmapMode,
    PreDispatch,
    DynamicLayerFrontMode,
    Invalid,
};

// Dispatch keys used by the runtime.
//
// Dispatch walks from the numerically largest key down:
//   DynamicLayerFrontMode > PreDispatch > VmapMode > FuncTorchGradWrapper >
//   FuncTorchBatched > Functionalize > Composite* > Vmap* > Autocast* >
//   Autograd* > DynamicLayerBackMode > ADInplaceOrView > PythonDispatcher >
//   Python > ZeroTensor / Negative / Conjugate > Backend keys.
//
// DispatchKeySet stores an exact 128-bit bitset (two 64-bit registers) with
// hardware countl_zero bit-scan, supporting up to 128 non-aliasing keys with
// zero backend/functionality bit-subtraction interference.
enum class DispatchKey : uint8_t {
#define TP_DISPATCH_BACKEND_KEY(name) name,
    TENSORPLAY_FORALL_BACKEND_COMPONENTS(TP_DISPATCH_BACKEND_KEY)
#undef TP_DISPATCH_BACKEND_KEY
    // Algebraic lazy-view keys (zero-copy views that track deferred ops).
    Conjugate,
    Negative,
    ZeroTensor,
    // Python & pre-autograd interception layers.
    Python,
    PythonDispatcher,
    ADInplaceOrView,
    DynamicLayerBackMode,
#define TP_DISPATCH_AUTOGRAD_KEY(name) Autograd##name,
    TENSORPLAY_FORALL_BACKEND_COMPONENTS(TP_DISPATCH_AUTOGRAD_KEY)
#undef TP_DISPATCH_AUTOGRAD_KEY
#define TP_DISPATCH_AUTOCAST_KEY(name) Autocast##name,
    TENSORPLAY_FORALL_BACKEND_COMPONENTS(TP_DISPATCH_AUTOCAST_KEY)
#undef TP_DISPATCH_AUTOCAST_KEY
#define TP_DISPATCH_VMAP_KEY(name) Vmap##name,
    TENSORPLAY_FORALL_BACKEND_COMPONENTS(TP_DISPATCH_VMAP_KEY)
#undef TP_DISPATCH_VMAP_KEY
    // Composite fallthrough hierarchy:
    //   - CompositeExplicitAutograd / NonFunctional: backend fallback AFTER autograd.
    //   - Composite: legacy backend-neutral fallback AFTER autograd.
    //   - CompositeImplicitAutograd: decomposes BEFORE autograd (serves Autograd* & backends).
    CompositeExplicitAutograd,
    CompositeExplicitAutogradNonFunctional,
    CompositeImplicitAutograd,
    Composite,
    // Higher-order functional transform & pre-dispatch layers.
    Functionalize,
    FuncTorchBatched,
    FuncTorchGradWrapper,
    VmapMode,
    PreDispatch,
    DynamicLayerFrontMode,
    EndOfKeys
};

constexpr size_t kBackendKeyCount =
    static_cast<size_t>(DispatchKey::Conjugate);
constexpr size_t kAutogradKeyOffset =
    static_cast<size_t>(DispatchKey::AutogradCPU);
constexpr size_t kAutocastKeyOffset =
    static_cast<size_t>(DispatchKey::AutocastCPU);
constexpr size_t kVmapKeyOffset =
    static_cast<size_t>(DispatchKey::VmapCPU);

static_assert(static_cast<size_t>(DispatchKey::EndOfKeys) <= 128,
              "DispatchKeySet holds one bit per key in a 128-bit mask");
static_assert(kAutocastKeyOffset == kAutogradKeyOffset + kBackendKeyCount &&
                  kVmapKeyOffset == kAutocastKeyOffset + kBackendKeyCount &&
                  static_cast<size_t>(DispatchKey::CompositeExplicitAutograd) ==
                      kVmapKeyOffset + kBackendKeyCount,
              "each layered key family must hold exactly one key per backend");
static_assert(static_cast<size_t>(DispatchKey::Python) >= kBackendKeyCount &&
                  static_cast<size_t>(DispatchKey::Python) <
                      static_cast<size_t>(DispatchKey::DynamicLayerBackMode),
              "the Python key must sit between the backends and every transform/autograd layer");

inline constexpr DispatchKey toAutocastKey(DispatchKey backend) noexcept {
    return static_cast<DispatchKey>(static_cast<uint8_t>(backend) + kAutocastKeyOffset);
}

inline constexpr DispatchKey toAutogradKey(DispatchKey backend) noexcept {
    return static_cast<DispatchKey>(static_cast<uint8_t>(backend) + kAutogradKeyOffset);
}

inline constexpr DispatchKey toVmapKey(DispatchKey backend) noexcept {
    return static_cast<DispatchKey>(static_cast<uint8_t>(backend) + kVmapKeyOffset);
}

inline constexpr bool is_autocast_key(DispatchKey key) noexcept {
    const uint8_t k = static_cast<uint8_t>(key);
    return k >= kAutocastKeyOffset && k < kAutocastKeyOffset + kBackendKeyCount;
}

inline constexpr bool is_autograd_key(DispatchKey key) noexcept {
    const uint8_t k = static_cast<uint8_t>(key);
    return k >= kAutogradKeyOffset && k < kAutogradKeyOffset + kBackendKeyCount;
}

inline constexpr bool is_vmap_key(DispatchKey key) noexcept {
    const uint8_t k = static_cast<uint8_t>(key);
    return k >= kVmapKeyOffset && k < kVmapKeyOffset + kBackendKeyCount;
}

// True for the backend component keys (dense backends, sparse/quantized/nested
// layout families, and out-of-tree PrivateUse slots).
inline constexpr bool is_backend_key(DispatchKey key) noexcept {
    return static_cast<size_t>(key) < kBackendKeyCount;
}

inline constexpr bool is_composite_key(DispatchKey key) noexcept {
    return key == DispatchKey::Composite ||
           key == DispatchKey::CompositeExplicitAutograd ||
           key == DispatchKey::CompositeExplicitAutogradNonFunctional ||
           key == DispatchKey::CompositeImplicitAutograd;
}

inline constexpr bool is_view_key(DispatchKey key) noexcept {
    return key == DispatchKey::Conjugate ||
           key == DispatchKey::Negative ||
           key == DispatchKey::ZeroTensor;
}

// True for optional pass-through / mode keys: if an operator has neither a
// registered kernel nor a per-key boxed fallback for this key, dispatch
// transparently falls through to the next highest-priority key.
inline constexpr bool is_passthrough_mode_key(DispatchKey key) noexcept {
    return key == DispatchKey::Conjugate ||
           key == DispatchKey::Negative ||
           key == DispatchKey::ZeroTensor ||
           key == DispatchKey::Python ||
           key == DispatchKey::PythonDispatcher ||
           key == DispatchKey::ADInplaceOrView ||
           key == DispatchKey::Functionalize ||
           key == DispatchKey::FuncTorchBatched ||
           key == DispatchKey::FuncTorchGradWrapper ||
           key == DispatchKey::VmapMode ||
           key == DispatchKey::PreDispatch;
}

// The backend component key of an autocast, autograd or vmap key (identity for
// backend keys).
inline constexpr DispatchKey toBackendKey(DispatchKey key) noexcept {
    return is_vmap_key(key)
        ? static_cast<DispatchKey>(static_cast<uint8_t>(key) - kVmapKeyOffset)
        : (is_autograd_key(key)
        ? static_cast<DispatchKey>(static_cast<uint8_t>(key) - kAutogradKeyOffset)
        : (is_autocast_key(key)
              ? static_cast<DispatchKey>(static_cast<uint8_t>(key) - kAutocastKeyOffset)
              : key));
}

// Decompose a DispatchKey onto the orthogonal BackendComponent axis.
inline constexpr BackendComponent toBackendComponent(DispatchKey key) noexcept {
    const DispatchKey base = toBackendKey(key);
    switch (base) {
        case DispatchKey::CPU:
        case DispatchKey::SparseCPU:
        case DispatchKey::SparseCsrCPU:
        case DispatchKey::QuantizedCPU:
        case DispatchKey::NestedTensorCPU:
            return BackendComponent::CPU;
        case DispatchKey::CUDA:
        case DispatchKey::SparseCUDA:
        case DispatchKey::SparseCsrCUDA:
        case DispatchKey::QuantizedCUDA:
        case DispatchKey::NestedTensorCUDA:
            return BackendComponent::CUDA;
        case DispatchKey::Vulkan:
            return BackendComponent::Vulkan;
        case DispatchKey::Meta:
            return BackendComponent::Meta;
        case DispatchKey::MPS:
            return BackendComponent::MPS;
        case DispatchKey::PrivateUse1:
            return BackendComponent::PrivateUse1;
        case DispatchKey::PrivateUse2:
            return BackendComponent::PrivateUse2;
        case DispatchKey::PrivateUse3:
            return BackendComponent::PrivateUse3;
        case DispatchKey::Sparse:
            return BackendComponent::Sparse;
        default:
            return BackendComponent::Invalid;
    }
}

// Decompose a DispatchKey onto the orthogonal Functionality axis.
inline constexpr Functionality toFunctionality(DispatchKey key) noexcept {
    if (is_autograd_key(key)) return Functionality::Autograd;
    if (is_autocast_key(key)) return Functionality::Autocast;
    if (is_vmap_key(key)) return Functionality::Vmap;
    switch (key) {
        case DispatchKey::CPU:
        case DispatchKey::CUDA:
        case DispatchKey::Vulkan:
        case DispatchKey::Meta:
        case DispatchKey::MPS:
        case DispatchKey::PrivateUse1:
        case DispatchKey::PrivateUse2:
        case DispatchKey::PrivateUse3:
            return Functionality::Dense;
        case DispatchKey::SparseCPU:
        case DispatchKey::SparseCUDA:
        case DispatchKey::Sparse:
            return Functionality::Sparse;
        case DispatchKey::SparseCsrCPU:
        case DispatchKey::SparseCsrCUDA:
            return Functionality::SparseCsr;
        case DispatchKey::QuantizedCPU:
        case DispatchKey::QuantizedCUDA:
            return Functionality::Quantized;
        case DispatchKey::NestedTensorCPU:
        case DispatchKey::NestedTensorCUDA:
            return Functionality::NestedTensor;
        case DispatchKey::Conjugate: return Functionality::Conjugate;
        case DispatchKey::Negative: return Functionality::Negative;
        case DispatchKey::ZeroTensor: return Functionality::ZeroTensor;
        case DispatchKey::Python: return Functionality::Python;
        case DispatchKey::PythonDispatcher: return Functionality::PythonDispatcher;
        case DispatchKey::ADInplaceOrView: return Functionality::ADInplaceOrView;
        case DispatchKey::DynamicLayerBackMode: return Functionality::DynamicLayerBackMode;
        case DispatchKey::CompositeExplicitAutograd: return Functionality::CompositeExplicitAutograd;
        case DispatchKey::CompositeExplicitAutogradNonFunctional:
            return Functionality::CompositeExplicitAutogradNonFunctional;
        case DispatchKey::CompositeImplicitAutograd: return Functionality::CompositeImplicitAutograd;
        case DispatchKey::Composite: return Functionality::Composite;
        case DispatchKey::Functionalize: return Functionality::Functionalize;
        case DispatchKey::FuncTorchBatched: return Functionality::FuncTorchBatched;
        case DispatchKey::FuncTorchGradWrapper: return Functionality::FuncTorchGradWrapper;
        case DispatchKey::VmapMode: return Functionality::VmapMode;
        case DispatchKey::PreDispatch: return Functionality::PreDispatch;
        case DispatchKey::DynamicLayerFrontMode: return Functionality::DynamicLayerFrontMode;
        default: return Functionality::Invalid;
    }
}

// Compose a concrete DispatchKey from orthogonal (Functionality, BackendComponent).
inline constexpr DispatchKey composeDispatchKey(
    Functionality func, BackendComponent backend = BackendComponent::Invalid) noexcept {
    auto dense_base = [](BackendComponent b) constexpr noexcept -> DispatchKey {
        switch (b) {
            case BackendComponent::CPU: return DispatchKey::CPU;
            case BackendComponent::CUDA: return DispatchKey::CUDA;
            case BackendComponent::Vulkan: return DispatchKey::Vulkan;
            case BackendComponent::Meta: return DispatchKey::Meta;
            case BackendComponent::MPS: return DispatchKey::MPS;
            case BackendComponent::PrivateUse1: return DispatchKey::PrivateUse1;
            case BackendComponent::PrivateUse2: return DispatchKey::PrivateUse2;
            case BackendComponent::PrivateUse3: return DispatchKey::PrivateUse3;
            case BackendComponent::Sparse: return DispatchKey::Sparse;
            default: return DispatchKey::EndOfKeys;
        }
    };
    switch (func) {
        case Functionality::Dense:
            return dense_base(backend);
        case Functionality::Sparse:
            if (backend == BackendComponent::CPU) return DispatchKey::SparseCPU;
            if (backend == BackendComponent::CUDA) return DispatchKey::SparseCUDA;
            if (backend == BackendComponent::Sparse) return DispatchKey::Sparse;
            return DispatchKey::EndOfKeys;
        case Functionality::SparseCsr:
            if (backend == BackendComponent::CPU) return DispatchKey::SparseCsrCPU;
            if (backend == BackendComponent::CUDA) return DispatchKey::SparseCsrCUDA;
            return DispatchKey::EndOfKeys;
        case Functionality::Quantized:
            if (backend == BackendComponent::CPU) return DispatchKey::QuantizedCPU;
            if (backend == BackendComponent::CUDA) return DispatchKey::QuantizedCUDA;
            return DispatchKey::EndOfKeys;
        case Functionality::NestedTensor:
            if (backend == BackendComponent::CPU) return DispatchKey::NestedTensorCPU;
            if (backend == BackendComponent::CUDA) return DispatchKey::NestedTensorCUDA;
            return DispatchKey::EndOfKeys;
        case Functionality::Autograd: {
            const DispatchKey base = dense_base(backend);
            return base == DispatchKey::EndOfKeys ? base : toAutogradKey(base);
        }
        case Functionality::Autocast: {
            const DispatchKey base = dense_base(backend);
            return base == DispatchKey::EndOfKeys ? base : toAutocastKey(base);
        }
        case Functionality::Vmap: {
            const DispatchKey base = dense_base(backend);
            return base == DispatchKey::EndOfKeys ? base : toVmapKey(base);
        }
        case Functionality::Conjugate: return DispatchKey::Conjugate;
        case Functionality::Negative: return DispatchKey::Negative;
        case Functionality::ZeroTensor: return DispatchKey::ZeroTensor;
        case Functionality::Python: return DispatchKey::Python;
        case Functionality::PythonDispatcher: return DispatchKey::PythonDispatcher;
        case Functionality::ADInplaceOrView: return DispatchKey::ADInplaceOrView;
        case Functionality::DynamicLayerBackMode: return DispatchKey::DynamicLayerBackMode;
        case Functionality::CompositeExplicitAutograd: return DispatchKey::CompositeExplicitAutograd;
        case Functionality::CompositeExplicitAutogradNonFunctional:
            return DispatchKey::CompositeExplicitAutogradNonFunctional;
        case Functionality::CompositeImplicitAutograd: return DispatchKey::CompositeImplicitAutograd;
        case Functionality::Composite: return DispatchKey::Composite;
        case Functionality::Functionalize: return DispatchKey::Functionalize;
        case Functionality::FuncTorchBatched: return DispatchKey::FuncTorchBatched;
        case Functionality::FuncTorchGradWrapper: return DispatchKey::FuncTorchGradWrapper;
        case Functionality::VmapMode: return DispatchKey::VmapMode;
        case Functionality::PreDispatch: return DispatchKey::PreDispatch;
        case Functionality::DynamicLayerFrontMode: return DispatchKey::DynamicLayerFrontMode;
        default: return DispatchKey::EndOfKeys;
    }
}

inline std::string toString(BackendComponent c) {
    switch (c) {
        case BackendComponent::CPU: return "CPU";
        case BackendComponent::CUDA: return "CUDA";
        case BackendComponent::Vulkan: return "Vulkan";
        case BackendComponent::Meta: return "Meta";
        case BackendComponent::MPS: return "MPS";
        case BackendComponent::PrivateUse1: return "PrivateUse1";
        case BackendComponent::PrivateUse2: return "PrivateUse2";
        case BackendComponent::PrivateUse3: return "PrivateUse3";
        case BackendComponent::Sparse: return "Sparse";
        default: return "Invalid";
    }
}

inline std::string toString(Functionality f) {
    switch (f) {
        case Functionality::Dense: return "Dense";
        case Functionality::Sparse: return "Sparse";
        case Functionality::SparseCsr: return "SparseCsr";
        case Functionality::Quantized: return "Quantized";
        case Functionality::NestedTensor: return "NestedTensor";
        case Functionality::Conjugate: return "Conjugate";
        case Functionality::Negative: return "Negative";
        case Functionality::ZeroTensor: return "ZeroTensor";
        case Functionality::Python: return "Python";
        case Functionality::PythonDispatcher: return "PythonDispatcher";
        case Functionality::ADInplaceOrView: return "ADInplaceOrView";
        case Functionality::DynamicLayerBackMode: return "DynamicLayerBackMode";
        case Functionality::Autograd: return "Autograd";
        case Functionality::Autocast: return "Autocast";
        case Functionality::Vmap: return "Vmap";
        case Functionality::CompositeExplicitAutograd: return "CompositeExplicitAutograd";
        case Functionality::CompositeExplicitAutogradNonFunctional:
            return "CompositeExplicitAutogradNonFunctional";
        case Functionality::CompositeImplicitAutograd: return "CompositeImplicitAutograd";
        case Functionality::Composite: return "Composite";
        case Functionality::Functionalize: return "Functionalize";
        case Functionality::FuncTorchBatched: return "FuncTorchBatched";
        case Functionality::FuncTorchGradWrapper: return "FuncTorchGradWrapper";
        case Functionality::VmapMode: return "VmapMode";
        case Functionality::PreDispatch: return "PreDispatch";
        case Functionality::DynamicLayerFrontMode: return "DynamicLayerFrontMode";
        default: return "Invalid";
    }
}

inline std::string toString(DispatchKey key) {
    switch (key) {
#define TP_DISPATCH_KEY_NAMES(name)                                   \
        case DispatchKey::name: return #name;                         \
        case DispatchKey::Autograd##name: return "Autograd" #name;    \
        case DispatchKey::Autocast##name: return "Autocast" #name;    \
        case DispatchKey::Vmap##name: return "Vmap" #name;
        TENSORPLAY_FORALL_BACKEND_COMPONENTS(TP_DISPATCH_KEY_NAMES)
#undef TP_DISPATCH_KEY_NAMES
        case DispatchKey::Conjugate: return "Conjugate";
        case DispatchKey::Negative: return "Negative";
        case DispatchKey::ZeroTensor: return "ZeroTensor";
        case DispatchKey::Python: return "Python";
        case DispatchKey::PythonDispatcher: return "PythonDispatcher";
        case DispatchKey::ADInplaceOrView: return "ADInplaceOrView";
        case DispatchKey::DynamicLayerBackMode: return "DynamicLayerBackMode";
        case DispatchKey::CompositeExplicitAutograd: return "CompositeExplicitAutograd";
        case DispatchKey::CompositeExplicitAutogradNonFunctional:
            return "CompositeExplicitAutogradNonFunctional";
        case DispatchKey::CompositeImplicitAutograd: return "CompositeImplicitAutograd";
        case DispatchKey::Composite: return "Composite";
        case DispatchKey::Functionalize: return "Functionalize";
        case DispatchKey::FuncTorchBatched: return "FuncTorchBatched";
        case DispatchKey::FuncTorchGradWrapper: return "FuncTorchGradWrapper";
        case DispatchKey::VmapMode: return "VmapMode";
        case DispatchKey::PreDispatch: return "PreDispatch";
        case DispatchKey::DynamicLayerFrontMode: return "DynamicLayerFrontMode";
        default: return "Unknown";
    }
}

// Register-resident 128-bit exact bitset over DispatchKey.
// Two 64-bit words fit cleanly in two GP registers (System V AMD64 ABI),
// eliminate backend/functionality subtraction aliasing, and resolve
// highest_priority_key() via a single hardware countl_zero (lzcnt/bsr).
class DispatchKeySet {
public:
    using word_t = uint64_t;

    constexpr DispatchKeySet() noexcept : lo_(0), hi_(0) {}
    constexpr DispatchKeySet(word_t lo, word_t hi) noexcept : lo_(lo), hi_(hi) {}

    static constexpr DispatchKeySet make(DispatchKey key) noexcept {
        const uint8_t bit = static_cast<uint8_t>(key);
        if (bit < 64) return DispatchKeySet(word_t(1) << bit, 0);
        if (bit < 128) return DispatchKeySet(0, word_t(1) << (bit - 64));
        return DispatchKeySet();
    }

    constexpr void add(DispatchKey key) noexcept {
        const uint8_t bit = static_cast<uint8_t>(key);
        if (bit < 64) lo_ |= (word_t(1) << bit);
        else if (bit < 128) hi_ |= (word_t(1) << (bit - 64));
    }

    constexpr void remove(DispatchKey key) noexcept {
        const uint8_t bit = static_cast<uint8_t>(key);
        if (bit < 64) lo_ &= ~(word_t(1) << bit);
        else if (bit < 128) hi_ &= ~(word_t(1) << (bit - 64));
    }

    constexpr bool has(DispatchKey key) const noexcept {
        const uint8_t bit = static_cast<uint8_t>(key);
        if (bit < 64) return (lo_ & (word_t(1) << bit)) != 0;
        if (bit < 128) return (hi_ & (word_t(1) << (bit - 64))) != 0;
        return false;
    }

    constexpr bool empty() const noexcept { return (lo_ | hi_) == 0; }
    constexpr word_t raw_lo() const noexcept { return lo_; }
    constexpr word_t raw_hi() const noexcept { return hi_; }

    constexpr bool operator==(DispatchKeySet other) const noexcept {
        return lo_ == other.lo_ && hi_ == other.hi_;
    }
    constexpr bool operator!=(DispatchKeySet other) const noexcept {
        return !(*this == other);
    }

    constexpr DispatchKeySet operator|(DispatchKeySet other) const noexcept {
        return DispatchKeySet(lo_ | other.lo_, hi_ | other.hi_);
    }
    constexpr DispatchKeySet operator&(DispatchKeySet other) const noexcept {
        return DispatchKeySet(lo_ & other.lo_, hi_ & other.hi_);
    }
    constexpr DispatchKeySet operator-(DispatchKeySet other) const noexcept {
        return DispatchKeySet(lo_ & ~other.lo_, hi_ & ~other.hi_);
    }
    constexpr DispatchKeySet& operator|=(DispatchKeySet other) noexcept {
        lo_ |= other.lo_;
        hi_ |= other.hi_;
        return *this;
    }
    constexpr DispatchKeySet& operator&=(DispatchKeySet other) noexcept {
        lo_ &= other.lo_;
        hi_ &= other.hi_;
        return *this;
    }

    // Highest-priority (numerically largest) key in the set; EndOfKeys if empty.
    // Compiles to a single branch + hardware lzcnt/bsr instruction.
    constexpr DispatchKey highest_priority_key() const noexcept {
        if (hi_ != 0) {
            return static_cast<DispatchKey>(127 - std::countl_zero(hi_));
        }
        if (lo_ != 0) {
            return static_cast<DispatchKey>(63 - std::countl_zero(lo_));
        }
        return DispatchKey::EndOfKeys;
    }

    // Every valid key numerically above ``key`` -- the layers that have already
    // run by the time dispatch reaches ``key``.
    static constexpr DispatchKeySet above(DispatchKey key) noexcept {
        const size_t k = static_cast<size_t>(key);
        const size_t end = static_cast<size_t>(DispatchKey::EndOfKeys);
        if (k + 1 >= end) return DispatchKeySet();
        return range_mask(k + 1, end);
    }

    constexpr DispatchKeySet remove_autograd() const noexcept {
        return *this - autograd_keys();
    }

    constexpr DispatchKeySet remove_autocast() const noexcept {
        return *this - autocast_keys();
    }

    constexpr DispatchKeySet remove_vmap() const noexcept {
        return *this - vmap_keys();
    }

    // Precomputed constexpr family masks (zero runtime loops).
    static constexpr DispatchKeySet backend_keys() noexcept {
        return range_mask(0, kBackendKeyCount);
    }
    static constexpr DispatchKeySet autograd_keys() noexcept {
        return range_mask(kAutogradKeyOffset, kAutogradKeyOffset + kBackendKeyCount);
    }
    static constexpr DispatchKeySet autocast_keys() noexcept {
        return range_mask(kAutocastKeyOffset, kAutocastKeyOffset + kBackendKeyCount);
    }
    static constexpr DispatchKeySet vmap_keys() noexcept {
        return range_mask(kVmapKeyOffset, kVmapKeyOffset + kBackendKeyCount);
    }
    static constexpr DispatchKeySet view_keys() noexcept {
        return make(DispatchKey::Conjugate) |
               make(DispatchKey::Negative) |
               make(DispatchKey::ZeroTensor);
    }

private:
    static constexpr word_t word_range(size_t lo_bit, size_t hi_bit) noexcept {
        if (lo_bit >= hi_bit) return 0;
        const size_t width = hi_bit - lo_bit;
        const word_t ones = width >= 64 ? ~word_t(0) : ((word_t(1) << width) - 1);
        return ones << lo_bit;
    }

    static constexpr DispatchKeySet range_mask(size_t begin, size_t end) noexcept {
        if (begin >= end) return DispatchKeySet();
        const word_t lo = begin < 64 ? word_range(begin, end < 64 ? end : 64) : 0;
        const word_t hi = end > 64 ? word_range(begin > 64 ? begin - 64 : 0, end - 64) : 0;
        return DispatchKeySet(lo, hi);
    }

    word_t lo_ = 0;
    word_t hi_ = 0;
};

} // namespace tensorplay
