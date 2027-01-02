// Bitwise operator family - CPU kernels.
//
// The family covers bitwise_not, bitwise_and/or/xor, bitwise_left_shift and
// bitwise_right_shift. All of them are defined on integral and boolean data
// only; boolean operands apply the corresponding logical operation.
//
// Variants:
//   .Tensor          elementwise with broadcasting
//   .Scalar          constant operand folded into the tensor's dtype
//   .Scalar_Tensor   scalar on the left, tensor on the right; the scalar is
//                    materialized as a 0-dim tensor in the tensor's dtype
//                    (wrapped-number semantics: the tensor dtype wins)
//   *_out            write the broadcasted result into a caller-owned tensor
//
// Tensors carrying an active transform level (vmap) hold their payload in the
// transform wrapper, so every entry point rejects them instead of touching
// storage directly; batch rules live in the transform layer.
//
// The vectorized integral cores are tier-compiled (BitwiseKernelsImpl.cpp)
// and reached through the stubs declared in cpu/BitwiseKernels.h; this TU
// keeps the base-tier plumbing: checks, broadcasting, dtype promotion, the
// boolean special cases and the dispatcher registrations.

#include "Tensor.h"
#include "TensorImpl.h"
#include "Allocator.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "DType.h"
#include "Utils.h"
#include "Exception.h"
#include "OutWrite.h"
#include "Parallel.h"
#include "TypePromotion.h"
#include "TypeProperties.h"
#include "cpu/BitwiseKernels.h"
#include <cstring>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <cstdint>
#include <vector>

namespace tensorplay {
namespace cpu {

using namespace tensorplay::parallel;

namespace {

static inline Tensor alloc_contiguous_cpu_bw(const Tensor& like, DType dt) {
    const IntArrayRef sz = like.sizes();
    const size_t nbytes = static_cast<size_t>(like.numel()) * elementSize(dt);
    Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
    auto out_impl = make_intrusive<TensorImpl>(
        std::move(storage),
        std::vector<int64_t>(sz.begin(), sz.end()),
        dt);
    return Tensor(std::move(out_impl));
}

inline void bitwise_check_cpu(const Tensor& t, const char* name) {
    if (t.unsafeGetTensorImpl() && t.unsafeGetTensorImpl()->is_batched()) {
        TP_THROW(NotImplementedError, name,
                 " is not supported for tensors inside an active transform "
                 "(vmap/grad) layer");
    }
    DType d = t.dtype();
    if (d == DType::Bool || isIntegralType(d)) return;
    TP_THROW(TypeError, name, ": only integral and boolean types are supported");
}

// Boolean operands carry 0/1 in each byte and apply the matching logical
// operation; only and/or/xor reach a boolean tensor (shifts refuse them).
inline bool bitwise_bool_apply(int op, uint8_t a, uint8_t b) {
    switch (op) {
        case static_cast<int>(BitwiseOp::kAnd): return a & b;
        case static_cast<int>(BitwiseOp::kOr): return a | b;
        case static_cast<int>(BitwiseOp::kXor): return a ^ b;
        default:
            TP_THROW(TypeError, "bitwise: unsupported operation on bool");
    }
}

Tensor bitwise_binary_cpu(const Tensor& a_in, const Tensor& b_in,
                          BitwiseOp op, const char* name) {
    bitwise_check_cpu(a_in, name);
    bitwise_check_cpu(b_in, name);
    const bool fast_same =
        (a_in.dtype() == b_in.dtype() && a_in.shape() == b_in.shape() &&
         a_in.is_contiguous() && b_in.is_contiguous());
    DType dt = fast_same ? a_in.dtype() : native::result_type(a_in, b_in);
    if (dt != DType::Bool && !isIntegralType(dt)) {
        TP_THROW(TypeError, name, ": only integral and boolean types are supported");
    }
    Tensor ac, bc, out;
    if (fast_same) {
        ac = a_in;
        bc = b_in;
        out = Tensor::empty(static_cast<std::vector<int64_t>>(a_in.shape()), dt, a_in.device());
    } else {
        std::vector<int64_t> out_shape = broadcast_shapes(
            static_cast<std::vector<int64_t>>(a_in.shape()),
            static_cast<std::vector<int64_t>>(b_in.shape()));
        ac = (a_in.dtype() == dt ? a_in : a_in.to(dt)).expand(out_shape).contiguous();
        bc = (b_in.dtype() == dt ? b_in : b_in.to(dt)).expand(out_shape).contiguous();
        out = Tensor::empty(out_shape, dt, a_in.device());
    }
    int64_t n = out.numel();
    if (dt == DType::Bool) {
        const bool* ap = ac.data_ptr<bool>();
        const bool* bp = bc.data_ptr<bool>();
        bool* dp = out.data_ptr<bool>();
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i)
                dp[i] = bitwise_bool_apply(static_cast<int>(op),
                                           static_cast<uint8_t>(ap[i]),
                                           static_cast<uint8_t>(bp[i]));
        });
        return out;
    }
    bitwise_binary_stub(DeviceType::CPU, ac.data_ptr(), bc.data_ptr(),
                        out.data_ptr(), n, static_cast<int>(dt),
                        static_cast<int>(op));
    return out;
}

Tensor bitwise_scalar_cpu(const Tensor& self_in, Scalar other, BitwiseOp op,
                          const char* name) {
    // An integer scalar moves a boolean tensor to int64; a scalar of the
    // tensor's own category leaves its type alone.
    const DType dt = result_type(other, self_in.dtype());
    if (dt != self_in.dtype()) return bitwise_scalar_cpu(self_in.to(dt), other, op, name);
    bitwise_check_cpu(self_in, name);
    Tensor sc = self_in.contiguous();
    Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(self_in.shape()),
                               self_in.dtype(), self_in.device());
    int64_t n = out.numel();
    if (self_in.dtype() == DType::Bool) {
        const bool* sp = sc.data_ptr<bool>();
        uint8_t o = other.to<bool>() ? 1 : 0;
        bool* dp = out.data_ptr<bool>();
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i)
                dp[i] = bitwise_bool_apply(static_cast<int>(op),
                                           static_cast<uint8_t>(sp[i]), o);
        });
        return out;
    }
    bitwise_scalar_stub(DeviceType::CPU, sc.data_ptr(), other.to<int64_t>(),
                        out.data_ptr(), n, static_cast<int>(self_in.dtype()),
                        static_cast<int>(op));
    return out;
}

template <bool kLeft>
Tensor bitwise_shift_scalar_cpu(const Tensor& self_in, Scalar other, const char* name) {
    const DType dt = result_type(other, self_in.dtype());
    if (dt != self_in.dtype()) return bitwise_shift_scalar_cpu<kLeft>(self_in.to(dt), other, name);
    bitwise_check_cpu(self_in, name);
    if (self_in.dtype() == DType::Bool) {
        TP_THROW(TypeError, name, ": unsupported dtype");
    }
    const int64_t shift = other.to<int64_t>();
    Tensor sc = self_in.contiguous();
    Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(self_in.shape()),
                               self_in.dtype(), self_in.device());
    bitwise_scalar_stub(DeviceType::CPU, sc.data_ptr(), shift, out.data_ptr(),
                        out.numel(), static_cast<int>(self_in.dtype()),
                        static_cast<int>(kLeft ? BitwiseOp::kLshift
                                               : BitwiseOp::kRshift));
    return out;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"), noinline))
static void bitwise_not_bytes_avx512(const uint8_t* s, uint8_t* d, int64_t n) {
    // Keep `ones` opaque to GCC's constant folder so GCC emits 4 independent
    // `vpxorq` registers instead of folding `~mem` into `vpternlogd $0x55`
    // reusing a single ZMM register with a false dependency chain on Xeon.
    __m512i ones = _mm512_set1_epi32(-1);
    asm("" : "+v"(ones));
    int64_t i = 0;
    for (; i + 256 <= n; i += 256) {
        const __m512i v0 = _mm512_loadu_si512(s + i);
        const __m512i v1 = _mm512_loadu_si512(s + i + 64);
        const __m512i v2 = _mm512_loadu_si512(s + i + 128);
        const __m512i v3 = _mm512_loadu_si512(s + i + 192);
        const __m512i r0 = _mm512_xor_si512(v0, ones);
        const __m512i r1 = _mm512_xor_si512(v1, ones);
        const __m512i r2 = _mm512_xor_si512(v2, ones);
        const __m512i r3 = _mm512_xor_si512(v3, ones);
        _mm512_storeu_si512(d + i,       r0);
        _mm512_storeu_si512(d + i + 64,  r1);
        _mm512_storeu_si512(d + i + 128, r2);
        _mm512_storeu_si512(d + i + 192, r3);
    }
    for (; i + 64 <= n; i += 64) {
        _mm512_storeu_si512(d + i, _mm512_xor_si512(_mm512_loadu_si512(s + i), ones));
    }
    for (; i < n; ++i) d[i] = static_cast<uint8_t>(~s[i]);
}

__attribute__((target("avx512f,avx512bw"), noinline))
static void bool_not_bytes_avx512(const uint8_t* s, uint8_t* d, int64_t n) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i one = _mm512_set1_epi8(1);
    int64_t i = 0;
    for (; i + 256 <= n; i += 256) {
        const __m512i v0 = _mm512_loadu_si512(s + i);
        const __m512i v1 = _mm512_loadu_si512(s + i + 64);
        const __m512i v2 = _mm512_loadu_si512(s + i + 128);
        const __m512i v3 = _mm512_loadu_si512(s + i + 192);
        const __m512i r0 = _mm512_maskz_mov_epi8(_mm512_cmpeq_epi8_mask(v0, zero), one);
        const __m512i r1 = _mm512_maskz_mov_epi8(_mm512_cmpeq_epi8_mask(v1, zero), one);
        const __m512i r2 = _mm512_maskz_mov_epi8(_mm512_cmpeq_epi8_mask(v2, zero), one);
        const __m512i r3 = _mm512_maskz_mov_epi8(_mm512_cmpeq_epi8_mask(v3, zero), one);
        _mm512_storeu_si512(d + i,       r0);
        _mm512_storeu_si512(d + i + 64,  r1);
        _mm512_storeu_si512(d + i + 128, r2);
        _mm512_storeu_si512(d + i + 192, r3);
    }
    for (; i + 64 <= n; i += 64) {
        const __m512i v = _mm512_loadu_si512(s + i);
        _mm512_storeu_si512(d + i, _mm512_maskz_mov_epi8(_mm512_cmpeq_epi8_mask(v, zero), one));
    }
    for (; i < n; ++i) d[i] = static_cast<uint8_t>(s[i] == 0);
}

__attribute__((target("avx2"), noinline))
static void bitwise_not_bytes_avx2(const uint8_t* s, uint8_t* d, int64_t n) {
    const __m256i ones = _mm256_set1_epi32(-1);
    int64_t i = 0;
    for (; i + 128 <= n; i += 128) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 96));
        const __m256i r0 = _mm256_xor_si256(v0, ones);
        const __m256i r1 = _mm256_xor_si256(v1, ones);
        const __m256i r2 = _mm256_xor_si256(v2, ones);
        const __m256i r3 = _mm256_xor_si256(v3, ones);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i),      r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 32), r1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 64), r2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 96), r3);
    }
    for (; i + 32 <= n; i += 32) {
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(d + i),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i)), ones));
    }
    for (; i < n; ++i) d[i] = static_cast<uint8_t>(~s[i]);
}

__attribute__((target("avx2"), noinline))
static void bool_not_bytes_avx2(const uint8_t* s, uint8_t* d, int64_t n) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi8(1);
    int64_t i = 0;
    for (; i + 128 <= n; i += 128) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 96));
        const __m256i r0 = _mm256_and_si256(_mm256_cmpeq_epi8(v0, zero), one);
        const __m256i r1 = _mm256_and_si256(_mm256_cmpeq_epi8(v1, zero), one);
        const __m256i r2 = _mm256_and_si256(_mm256_cmpeq_epi8(v2, zero), one);
        const __m256i r3 = _mm256_and_si256(_mm256_cmpeq_epi8(v3, zero), one);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i),      r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 32), r1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 64), r2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 96), r3);
    }
    for (; i + 32 <= n; i += 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i), _mm256_and_si256(_mm256_cmpeq_epi8(v, zero), one));
    }
    for (; i < n; ++i) d[i] = static_cast<uint8_t>(s[i] == 0);
}

// Native AVX-512F variable shifts for Int64/Int32.
// Hardware interprets counts as unsigned (64-bit / 32-bit): any count >= width
// (including negative signed counts) yields 0 for sllv and sign-fill for srav.
template <bool kLeft>
__attribute__((target("avx512f"), noinline))
static void bitwise_shift_i64_avx512(const int64_t* __restrict a,
                                     const int64_t* __restrict b,
                                     int64_t* __restrict d, int64_t n) {
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512i a0 = _mm512_loadu_si512(a + i);
        const __m512i a1 = _mm512_loadu_si512(a + i + 8);
        const __m512i a2 = _mm512_loadu_si512(a + i + 16);
        const __m512i a3 = _mm512_loadu_si512(a + i + 24);
        const __m512i b0 = _mm512_loadu_si512(b + i);
        const __m512i b1 = _mm512_loadu_si512(b + i + 8);
        const __m512i b2 = _mm512_loadu_si512(b + i + 16);
        const __m512i b3 = _mm512_loadu_si512(b + i + 24);
        __m512i r0, r1, r2, r3;
        if constexpr (kLeft) {
            r0 = _mm512_sllv_epi64(a0, b0);
            r1 = _mm512_sllv_epi64(a1, b1);
            r2 = _mm512_sllv_epi64(a2, b2);
            r3 = _mm512_sllv_epi64(a3, b3);
        } else {
            r0 = _mm512_srav_epi64(a0, b0);
            r1 = _mm512_srav_epi64(a1, b1);
            r2 = _mm512_srav_epi64(a2, b2);
            r3 = _mm512_srav_epi64(a3, b3);
        }
        _mm512_storeu_si512(d + i,      r0);
        _mm512_storeu_si512(d + i + 8,  r1);
        _mm512_storeu_si512(d + i + 16, r2);
        _mm512_storeu_si512(d + i + 24, r3);
    }
    for (; i + 8 <= n; i += 8) {
        const __m512i av = _mm512_loadu_si512(a + i);
        const __m512i bv = _mm512_loadu_si512(b + i);
        _mm512_storeu_si512(d + i, kLeft ? _mm512_sllv_epi64(av, bv) : _mm512_srav_epi64(av, bv));
    }
    for (; i < n; ++i) {
        if constexpr (kLeft) {
            const uint64_t s = static_cast<uint64_t>(b[i]);
            d[i] = (s >= 64) ? 0 : static_cast<int64_t>(static_cast<uint64_t>(a[i]) << s);
        } else {
            const int64_t s = b[i];
            d[i] = (static_cast<uint64_t>(s) >= 64) ? (a[i] < 0 ? int64_t(-1) : int64_t(0)) : (a[i] >> s);
        }
    }
}

template <bool kLeft>
__attribute__((target("avx512f"), noinline))
static void bitwise_shift_i32_avx512(const int32_t* __restrict a,
                                     const int32_t* __restrict b,
                                     int32_t* __restrict d, int64_t n) {
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512i a0 = _mm512_loadu_si512(a + i);
        const __m512i a1 = _mm512_loadu_si512(a + i + 16);
        const __m512i a2 = _mm512_loadu_si512(a + i + 32);
        const __m512i a3 = _mm512_loadu_si512(a + i + 48);
        const __m512i b0 = _mm512_loadu_si512(b + i);
        const __m512i b1 = _mm512_loadu_si512(b + i + 16);
        const __m512i b2 = _mm512_loadu_si512(b + i + 32);
        const __m512i b3 = _mm512_loadu_si512(b + i + 48);
        __m512i r0, r1, r2, r3;
        if constexpr (kLeft) {
            r0 = _mm512_sllv_epi32(a0, b0);
            r1 = _mm512_sllv_epi32(a1, b1);
            r2 = _mm512_sllv_epi32(a2, b2);
            r3 = _mm512_sllv_epi32(a3, b3);
        } else {
            r0 = _mm512_srav_epi32(a0, b0);
            r1 = _mm512_srav_epi32(a1, b1);
            r2 = _mm512_srav_epi32(a2, b2);
            r3 = _mm512_srav_epi32(a3, b3);
        }
        _mm512_storeu_si512(d + i,      r0);
        _mm512_storeu_si512(d + i + 16, r1);
        _mm512_storeu_si512(d + i + 32, r2);
        _mm512_storeu_si512(d + i + 48, r3);
    }
    for (; i + 16 <= n; i += 16) {
        const __m512i av = _mm512_loadu_si512(a + i);
        const __m512i bv = _mm512_loadu_si512(b + i);
        _mm512_storeu_si512(d + i, kLeft ? _mm512_sllv_epi32(av, bv) : _mm512_srav_epi32(av, bv));
    }
    for (; i < n; ++i) {
        if constexpr (kLeft) {
            const uint32_t s = static_cast<uint32_t>(b[i]);
            d[i] = (s >= 32) ? 0 : static_cast<int32_t>(static_cast<uint32_t>(a[i]) << s);
        } else {
            const int32_t s = b[i];
            d[i] = (static_cast<uint32_t>(s) >= 32) ? (a[i] < 0 ? int32_t(-1) : int32_t(0)) : (a[i] >> s);
        }
    }
}

// Native AVX2 variable shifts for Int64/Int32.
// For Int64 arithmetic right shift, ((a ^ sign) >>_u b) ^ sign is exact for all
// (a, b) including INT64_MIN and out-of-range/negative counts (vpsrlvq yields 0).
template <bool kLeft>
__attribute__((target("avx2"), noinline))
static void bitwise_shift_i64_avx2(const int64_t* __restrict a,
                                   const int64_t* __restrict b,
                                   int64_t* __restrict d, int64_t n) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 4));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 8));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 12));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 4));
        const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 8));
        const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 12));
        __m256i r0, r1, r2, r3;
        if constexpr (kLeft) {
            r0 = _mm256_sllv_epi64(a0, b0);
            r1 = _mm256_sllv_epi64(a1, b1);
            r2 = _mm256_sllv_epi64(a2, b2);
            r3 = _mm256_sllv_epi64(a3, b3);
        } else {
            const __m256i s0 = _mm256_srai_epi32(_mm256_shuffle_epi32(a0, 0xF5), 31);
            const __m256i s1 = _mm256_srai_epi32(_mm256_shuffle_epi32(a1, 0xF5), 31);
            const __m256i s2 = _mm256_srai_epi32(_mm256_shuffle_epi32(a2, 0xF5), 31);
            const __m256i s3 = _mm256_srai_epi32(_mm256_shuffle_epi32(a3, 0xF5), 31);
            r0 = _mm256_xor_si256(_mm256_srlv_epi64(_mm256_xor_si256(a0, s0), b0), s0);
            r1 = _mm256_xor_si256(_mm256_srlv_epi64(_mm256_xor_si256(a1, s1), b1), s1);
            r2 = _mm256_xor_si256(_mm256_srlv_epi64(_mm256_xor_si256(a2, s2), b2), s2);
            r3 = _mm256_xor_si256(_mm256_srlv_epi64(_mm256_xor_si256(a3, s3), b3), s3);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i),      r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 4),  r1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 8),  r2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 12), r3);
    }
    for (; i + 4 <= n; i += 4) {
        const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        __m256i rv;
        if constexpr (kLeft) {
            rv = _mm256_sllv_epi64(av, bv);
        } else {
            const __m256i sv = _mm256_srai_epi32(_mm256_shuffle_epi32(av, 0xF5), 31);
            rv = _mm256_xor_si256(_mm256_srlv_epi64(_mm256_xor_si256(av, sv), bv), sv);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i), rv);
    }
    for (; i < n; ++i) {
        if constexpr (kLeft) {
            const uint64_t s = static_cast<uint64_t>(b[i]);
            d[i] = (s >= 64) ? 0 : static_cast<int64_t>(static_cast<uint64_t>(a[i]) << s);
        } else {
            const int64_t s = b[i];
            d[i] = (static_cast<uint64_t>(s) >= 64) ? (a[i] < 0 ? int64_t(-1) : int64_t(0)) : (a[i] >> s);
        }
    }
}

template <bool kLeft>
__attribute__((target("avx2"), noinline))
static void bitwise_shift_i32_avx2(const int32_t* __restrict a,
                                   const int32_t* __restrict b,
                                   int32_t* __restrict d, int64_t n) {
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 8));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 16));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 24));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 8));
        const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 16));
        const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 24));
        __m256i r0, r1, r2, r3;
        if constexpr (kLeft) {
            r0 = _mm256_sllv_epi32(a0, b0);
            r1 = _mm256_sllv_epi32(a1, b1);
            r2 = _mm256_sllv_epi32(a2, b2);
            r3 = _mm256_sllv_epi32(a3, b3);
        } else {
            r0 = _mm256_srav_epi32(a0, b0);
            r1 = _mm256_srav_epi32(a1, b1);
            r2 = _mm256_srav_epi32(a2, b2);
            r3 = _mm256_srav_epi32(a3, b3);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i),      r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 8),  r1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 16), r2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 24), r3);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i),
                            kLeft ? _mm256_sllv_epi32(av, bv) : _mm256_srav_epi32(av, bv));
    }
    for (; i < n; ++i) {
        if constexpr (kLeft) {
            const uint32_t s = static_cast<uint32_t>(b[i]);
            d[i] = (s >= 32) ? 0 : static_cast<int32_t>(static_cast<uint32_t>(a[i]) << s);
        } else {
            const int32_t s = b[i];
            d[i] = (static_cast<uint32_t>(s) >= 32) ? (a[i] < 0 ? int32_t(-1) : int32_t(0)) : (a[i] >> s);
        }
    }
}
#elif defined(__aarch64__)
__attribute__((noinline))
static void bitwise_not_bytes_neon(const uint8_t* s, uint8_t* d, int64_t n) {
    const uint8_t* sp = s;
    uint8_t* dp = d;
    const uint8_t* const end = s + (n & ~int64_t(63));
    for (; sp < end; sp += 64, dp += 64) {
        const uint8x16_t v0 = vld1q_u8(sp);
        const uint8x16_t v1 = vld1q_u8(sp + 16);
        const uint8x16_t v2 = vld1q_u8(sp + 32);
        const uint8x16_t v3 = vld1q_u8(sp + 48);
        vst1q_u8(dp,      vmvnq_u8(v0));
        vst1q_u8(dp + 16, vmvnq_u8(v1));
        vst1q_u8(dp + 32, vmvnq_u8(v2));
        vst1q_u8(dp + 48, vmvnq_u8(v3));
    }
    int64_t i = static_cast<int64_t>(end - s);
    for (; i + 16 <= n; i += 16) vst1q_u8(d + i, vmvnq_u8(vld1q_u8(s + i)));
    for (; i < n; ++i) d[i] = static_cast<uint8_t>(~s[i]);
}

__attribute__((noinline))
static void bitwise_not_bytes_neon_restrict(const uint8_t* __restrict s,
                                            uint8_t* __restrict d, int64_t n) {
    int64_t i = 0;
    if (n >= 128) {
        const uint8_t* sp = s;
        uint8_t* dp = d;
        const uint8_t* const end = s + (n & ~int64_t(63));
        uint8x16_t v0 = vld1q_u8(sp);
        uint8x16_t v1 = vld1q_u8(sp + 16);
        uint8x16_t v2 = vld1q_u8(sp + 32);
        uint8x16_t v3 = vld1q_u8(sp + 48);
        sp += 64;
        if (n > 524288) {
            for (; sp < end; sp += 64, dp += 64) {
                __builtin_prefetch(sp + 512, 0, 1);
                const uint8x16_t r0 = vmvnq_u8(v0);
                const uint8x16_t r1 = vmvnq_u8(v1);
                const uint8x16_t r2 = vmvnq_u8(v2);
                const uint8x16_t r3 = vmvnq_u8(v3);
                v0 = vld1q_u8(sp);
                v1 = vld1q_u8(sp + 16);
                v2 = vld1q_u8(sp + 32);
                v3 = vld1q_u8(sp + 48);
                vst1q_u8(dp,      r0);
                vst1q_u8(dp + 16, r1);
                vst1q_u8(dp + 32, r2);
                vst1q_u8(dp + 48, r3);
            }
        } else {
            for (; sp < end; sp += 64, dp += 64) {
                const uint8x16_t r0 = vmvnq_u8(v0);
                const uint8x16_t r1 = vmvnq_u8(v1);
                const uint8x16_t r2 = vmvnq_u8(v2);
                const uint8x16_t r3 = vmvnq_u8(v3);
                v0 = vld1q_u8(sp);
                v1 = vld1q_u8(sp + 16);
                v2 = vld1q_u8(sp + 32);
                v3 = vld1q_u8(sp + 48);
                vst1q_u8(dp,      r0);
                vst1q_u8(dp + 16, r1);
                vst1q_u8(dp + 32, r2);
                vst1q_u8(dp + 48, r3);
            }
        }
        vst1q_u8(dp,      vmvnq_u8(v0));
        vst1q_u8(dp + 16, vmvnq_u8(v1));
        vst1q_u8(dp + 32, vmvnq_u8(v2));
        vst1q_u8(dp + 48, vmvnq_u8(v3));
        i = static_cast<int64_t>(end - s);
    }
    for (; i + 16 <= n; i += 16) vst1q_u8(d + i, vmvnq_u8(vld1q_u8(s + i)));
    for (; i < n; ++i) d[i] = static_cast<uint8_t>(~s[i]);
}

static void bool_not_bytes_neon(const uint8_t* s, uint8_t* d, int64_t n) {
    const uint8x16_t one = vdupq_n_u8(1);
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const uint8x16_t v0 = vld1q_u8(s + i);
        const uint8x16_t v1 = vld1q_u8(s + i + 16);
        const uint8x16_t v2 = vld1q_u8(s + i + 32);
        const uint8x16_t v3 = vld1q_u8(s + i + 48);
        const uint8x16_t r0 = vandq_u8(vceqzq_u8(v0), one);
        const uint8x16_t r1 = vandq_u8(vceqzq_u8(v1), one);
        const uint8x16_t r2 = vandq_u8(vceqzq_u8(v2), one);
        const uint8x16_t r3 = vandq_u8(vceqzq_u8(v3), one);
        vst1q_u8(d + i,      r0);
        vst1q_u8(d + i + 16, r1);
        vst1q_u8(d + i + 32, r2);
        vst1q_u8(d + i + 48, r3);
    }
    for (; i + 16 <= n; i += 16) vst1q_u8(d + i, vandq_u8(vceqzq_u8(vld1q_u8(s + i)), one));
    for (; i < n; ++i) d[i] = static_cast<uint8_t>(s[i] == 0);
}

// Native NEON 4x-unrolled variable shifts (zero scalar lane extractions).
template <bool kLeft>
static void bitwise_shift_i64_neon(const int64_t* __restrict a,
                                   const int64_t* __restrict b,
                                   int64_t* __restrict d, int64_t n) {
    const uint64x2_t lim = vdupq_n_u64(64);
    const int64x2_t mask63 = vdupq_n_s64(63);
    const int64x2_t neg64 = vdupq_n_s64(-64);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const int64x2_t a0 = vld1q_s64(a + i);
        const int64x2_t a1 = vld1q_s64(a + i + 2);
        const int64x2_t a2 = vld1q_s64(a + i + 4);
        const int64x2_t a3 = vld1q_s64(a + i + 6);
        const int64x2_t b0 = vld1q_s64(b + i);
        const int64x2_t b1 = vld1q_s64(b + i + 2);
        const int64x2_t b2 = vld1q_s64(b + i + 4);
        const int64x2_t b3 = vld1q_s64(b + i + 6);
        const uint64x2_t v0 = vcltq_u64(vreinterpretq_u64_s64(b0), lim);
        const uint64x2_t v1 = vcltq_u64(vreinterpretq_u64_s64(b1), lim);
        const uint64x2_t v2 = vcltq_u64(vreinterpretq_u64_s64(b2), lim);
        const uint64x2_t v3 = vcltq_u64(vreinterpretq_u64_s64(b3), lim);
        int64x2_t r0, r1, r2, r3;
        if constexpr (kLeft) {
            r0 = vandq_s64(vshlq_s64(a0, vandq_s64(b0, mask63)), vreinterpretq_s64_u64(v0));
            r1 = vandq_s64(vshlq_s64(a1, vandq_s64(b1, mask63)), vreinterpretq_s64_u64(v1));
            r2 = vandq_s64(vshlq_s64(a2, vandq_s64(b2, mask63)), vreinterpretq_s64_u64(v2));
            r3 = vandq_s64(vshlq_s64(a3, vandq_s64(b3, mask63)), vreinterpretq_s64_u64(v3));
        } else {
            r0 = vshlq_s64(a0, vbslq_s64(v0, vnegq_s64(b0), neg64));
            r1 = vshlq_s64(a1, vbslq_s64(v1, vnegq_s64(b1), neg64));
            r2 = vshlq_s64(a2, vbslq_s64(v2, vnegq_s64(b2), neg64));
            r3 = vshlq_s64(a3, vbslq_s64(v3, vnegq_s64(b3), neg64));
        }
        vst1q_s64(d + i,     r0);
        vst1q_s64(d + i + 2, r1);
        vst1q_s64(d + i + 4, r2);
        vst1q_s64(d + i + 6, r3);
    }
    for (; i + 2 <= n; i += 2) {
        const int64x2_t av = vld1q_s64(a + i);
        const int64x2_t bv = vld1q_s64(b + i);
        const uint64x2_t ok = vcltq_u64(vreinterpretq_u64_s64(bv), lim);
        int64x2_t rv;
        if constexpr (kLeft) {
            rv = vandq_s64(vshlq_s64(av, vandq_s64(bv, mask63)), vreinterpretq_s64_u64(ok));
        } else {
            rv = vshlq_s64(av, vbslq_s64(ok, vnegq_s64(bv), neg64));
        }
        vst1q_s64(d + i, rv);
    }
    for (; i < n; ++i) {
        if constexpr (kLeft) {
            const uint64_t s = static_cast<uint64_t>(b[i]);
            d[i] = (s >= 64) ? 0 : static_cast<int64_t>(static_cast<uint64_t>(a[i]) << s);
        } else {
            const int64_t s = b[i];
            d[i] = (static_cast<uint64_t>(s) >= 64) ? (a[i] < 0 ? int64_t(-1) : int64_t(0)) : (a[i] >> s);
        }
    }
}

template <bool kLeft>
static void bitwise_shift_i32_neon(const int32_t* __restrict a,
                                   const int32_t* __restrict b,
                                   int32_t* __restrict d, int64_t n) {
    const uint32x4_t lim = vdupq_n_u32(32);
    const int32x4_t mask31 = vdupq_n_s32(31);
    const int32x4_t neg32 = vdupq_n_s32(-32);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const int32x4_t a0 = vld1q_s32(a + i);
        const int32x4_t a1 = vld1q_s32(a + i + 4);
        const int32x4_t a2 = vld1q_s32(a + i + 8);
        const int32x4_t a3 = vld1q_s32(a + i + 12);
        const int32x4_t b0 = vld1q_s32(b + i);
        const int32x4_t b1 = vld1q_s32(b + i + 4);
        const int32x4_t b2 = vld1q_s32(b + i + 8);
        const int32x4_t b3 = vld1q_s32(b + i + 12);
        const uint32x4_t v0 = vcltq_u32(vreinterpretq_u32_s32(b0), lim);
        const uint32x4_t v1 = vcltq_u32(vreinterpretq_u32_s32(b1), lim);
        const uint32x4_t v2 = vcltq_u32(vreinterpretq_u32_s32(b2), lim);
        const uint32x4_t v3 = vcltq_u32(vreinterpretq_u32_s32(b3), lim);
        int32x4_t r0, r1, r2, r3;
        if constexpr (kLeft) {
            r0 = vandq_s32(vshlq_s32(a0, vandq_s32(b0, mask31)), vreinterpretq_s32_u32(v0));
            r1 = vandq_s32(vshlq_s32(a1, vandq_s32(b1, mask31)), vreinterpretq_s32_u32(v1));
            r2 = vandq_s32(vshlq_s32(a2, vandq_s32(b2, mask31)), vreinterpretq_s32_u32(v2));
            r3 = vandq_s32(vshlq_s32(a3, vandq_s32(b3, mask31)), vreinterpretq_s32_u32(v3));
        } else {
            r0 = vshlq_s32(a0, vbslq_s32(v0, vnegq_s32(b0), neg32));
            r1 = vshlq_s32(a1, vbslq_s32(v1, vnegq_s32(b1), neg32));
            r2 = vshlq_s32(a2, vbslq_s32(v2, vnegq_s32(b2), neg32));
            r3 = vshlq_s32(a3, vbslq_s32(v3, vnegq_s32(b3), neg32));
        }
        vst1q_s32(d + i,      r0);
        vst1q_s32(d + i + 4,  r1);
        vst1q_s32(d + i + 8,  r2);
        vst1q_s32(d + i + 12, r3);
    }
    for (; i + 4 <= n; i += 4) {
        const int32x4_t av = vld1q_s32(a + i);
        const int32x4_t bv = vld1q_s32(b + i);
        const uint32x4_t ok = vcltq_u32(vreinterpretq_u32_s32(bv), lim);
        int32x4_t rv;
        if constexpr (kLeft) {
            rv = vandq_s32(vshlq_s32(av, vandq_s32(bv, mask31)), vreinterpretq_s32_u32(ok));
        } else {
            rv = vshlq_s32(av, vbslq_s32(ok, vnegq_s32(bv), neg32));
        }
        vst1q_s32(d + i, rv);
    }
    for (; i < n; ++i) {
        if constexpr (kLeft) {
            const uint32_t s = static_cast<uint32_t>(b[i]);
            d[i] = (s >= 32) ? 0 : static_cast<int32_t>(static_cast<uint32_t>(a[i]) << s);
        } else {
            const int32_t s = b[i];
            d[i] = (static_cast<uint32_t>(s) >= 32) ? (a[i] < 0 ? int32_t(-1) : int32_t(0)) : (a[i] >> s);
        }
    }
}
#endif

static void run_bitwise_not_flat(const void* src_ptr, void* dst_ptr,
                                 int64_t n, DType dt, size_t itemsize) {
    if (n == 0) return;
    if (dt == DType::Bool) {
        const uint8_t* sp = static_cast<const uint8_t*>(src_ptr);
        uint8_t* dp = static_cast<uint8_t*>(dst_ptr);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        static const bool has_avx512bw =
            __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
        static const bool has_avx2 = __builtin_cpu_supports("avx2");
        if (has_avx512bw) {
            if (n <= 32768) {
                bool_not_bytes_avx512(sp, dp, n);
            } else {
                const int64_t blocks = n >> 6;
                parallel_for(0, blocks, 512, [&](int64_t b, int64_t e) {
                    bool_not_bytes_avx512(sp + (b << 6), dp + (b << 6), (e - b) << 6);
                });
                const int64_t rem = n & 63;
                if (rem) bool_not_bytes_avx512(sp + (blocks << 6), dp + (blocks << 6), rem);
            }
            return;
        }
        if (has_avx2) {
            if (n <= 32768) {
                bool_not_bytes_avx2(sp, dp, n);
            } else {
                const int64_t blocks = n >> 6;
                parallel_for(0, blocks, 512, [&](int64_t b, int64_t e) {
                    bool_not_bytes_avx2(sp + (b << 6), dp + (b << 6), (e - b) << 6);
                });
                const int64_t rem = n & 63;
                if (rem) bool_not_bytes_avx2(sp + (blocks << 6), dp + (blocks << 6), rem);
            }
            return;
        }
#elif defined(__aarch64__)
        if (n <= 32768) {
            bool_not_bytes_neon(sp, dp, n);
        } else {
            const int64_t blocks = n >> 6;
            parallel_for(0, blocks, 512, [&](int64_t b, int64_t e) {
                bool_not_bytes_neon(sp + (b << 6), dp + (b << 6), (e - b) << 6);
            });
            const int64_t rem = n & 63;
            if (rem) bool_not_bytes_neon(sp + (blocks << 6), dp + (blocks << 6), rem);
        }
        return;
#endif
        const bool* sb = static_cast<const bool*>(src_ptr);
        bool* db = static_cast<bool*>(dst_ptr);
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) db[i] = !sb[i];
        });
        return;
    }

    const int64_t nbytes = n * static_cast<int64_t>(itemsize);
    const uint8_t* sp = static_cast<const uint8_t*>(src_ptr);
    uint8_t* dp = static_cast<uint8_t*>(dst_ptr);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx512f = __builtin_cpu_supports("avx512f");
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx512f) {
        if (nbytes <= 65536) {
            bitwise_not_bytes_avx512(sp, dp, nbytes);
        } else {
            const int64_t blocks = nbytes >> 6;
            parallel_for(0, blocks, 512, [&](int64_t b, int64_t e) {
                bitwise_not_bytes_avx512(sp + (b << 6), dp + (b << 6), (e - b) << 6);
            });
            const int64_t rem = nbytes & 63;
            if (rem) bitwise_not_bytes_avx512(sp + (blocks << 6), dp + (blocks << 6), rem);
        }
        return;
    }
    if (has_avx2) {
        if (nbytes <= 65536) {
            bitwise_not_bytes_avx2(sp, dp, nbytes);
        } else {
            const int64_t blocks = nbytes >> 6;
            parallel_for(0, blocks, 512, [&](int64_t b, int64_t e) {
                bitwise_not_bytes_avx2(sp + (b << 6), dp + (b << 6), (e - b) << 6);
            });
            const int64_t rem = nbytes & 63;
            if (rem) bitwise_not_bytes_avx2(sp + (blocks << 6), dp + (blocks << 6), rem);
        }
        return;
    }
#elif defined(__aarch64__)
    const bool disjoint = (dp + nbytes <= sp) || (sp + nbytes <= dp);
    if (nbytes <= 65536) {
        if (disjoint) bitwise_not_bytes_neon_restrict(sp, dp, nbytes);
        else bitwise_not_bytes_neon(sp, dp, nbytes);
    } else {
        const int64_t blocks = nbytes >> 6;
        parallel_for(0, blocks, 512, [&](int64_t b, int64_t e) {
            if (disjoint) bitwise_not_bytes_neon_restrict(sp + (b << 6), dp + (b << 6), (e - b) << 6);
            else bitwise_not_bytes_neon(sp + (b << 6), dp + (b << 6), (e - b) << 6);
        });
        const int64_t rem = nbytes & 63;
        if (rem) {
            if (disjoint) bitwise_not_bytes_neon_restrict(sp + (blocks << 6), dp + (blocks << 6), rem);
            else bitwise_not_bytes_neon(sp + (blocks << 6), dp + (blocks << 6), rem);
        }
    }
    return;
#endif
    bitwise_not_stub(DeviceType::CPU, src_ptr, dst_ptr, n, static_cast<int>(dt));
}

Tensor bitwise_not_cpu(const Tensor& self) {
    bitwise_check_cpu(self, "bitwise_not");
    Tensor out = self.device().is_cpu()
        ? alloc_contiguous_cpu_bw(self, self.dtype())
        : Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                        self.dtype(), self.device());
    const int64_t n = out.numel();
    if (n == 0) return out;
    if (self.is_contiguous()) {
        run_bitwise_not_flat(self.data_ptr(), out.data_ptr(), n, self.dtype(), self.itemsize());
    } else {
        Tensor sc = self.contiguous();
        run_bitwise_not_flat(sc.data_ptr(), out.data_ptr(), n, self.dtype(), self.itemsize());
    }
    return out;
}

template <bool kLeft>
Tensor bitwise_shift_tensor_cpu(const Tensor& a_in, const Tensor& b_in, const char* name) {
    bitwise_check_cpu(a_in, name);
    bitwise_check_cpu(b_in, name);
    const bool fast_same =
        (a_in.dtype() == b_in.dtype() && a_in.shape() == b_in.shape() &&
         a_in.is_contiguous() && b_in.is_contiguous());
    DType dt = fast_same ? a_in.dtype() : native::result_type(a_in, b_in);
    if (dt != DType::Bool && !isIntegralType(dt)) {
        TP_THROW(TypeError, name, ": only integral and boolean types are supported");
    }
    if (dt == DType::Bool) {
        TP_THROW(TypeError, name, ": unsupported dtype");
    }
    Tensor ac_buf, bc_buf, out;
    const void* ap_raw = nullptr;
    const void* bp_raw = nullptr;
    if (fast_same) {
        ap_raw = a_in.data_ptr();
        bp_raw = b_in.data_ptr();
        out = a_in.device().is_cpu()
            ? alloc_contiguous_cpu_bw(a_in, dt)
            : Tensor::empty(static_cast<std::vector<int64_t>>(a_in.shape()), dt, a_in.device());
    } else {
        std::vector<int64_t> out_shape = broadcast_shapes(
            static_cast<std::vector<int64_t>>(a_in.shape()),
            static_cast<std::vector<int64_t>>(b_in.shape()));
        ac_buf = (a_in.dtype() == dt ? a_in : a_in.to(dt)).expand(out_shape).contiguous();
        bc_buf = (b_in.dtype() == dt ? b_in : b_in.to(dt)).expand(out_shape).contiguous();
        ap_raw = ac_buf.data_ptr();
        bp_raw = bc_buf.data_ptr();
        out = Tensor::empty(out_shape, dt, a_in.device());
    }
    const int64_t n = out.numel();
    if (n == 0) return out;
    if (dt == DType::Int64) {
        const int64_t* ap = static_cast<const int64_t*>(ap_raw);
        const int64_t* bp = static_cast<const int64_t*>(bp_raw);
        int64_t* dp = out.data_ptr<int64_t>();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        static const bool has_avx512f = __builtin_cpu_supports("avx512f");
        static const bool has_avx2 = __builtin_cpu_supports("avx2");
        if (has_avx512f) {
            if (n <= GRAIN_SIZE) {
                bitwise_shift_i64_avx512<kLeft>(ap, bp, dp, n);
            } else {
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                    bitwise_shift_i64_avx512<kLeft>(ap + b, bp + b, dp + b, e - b);
                });
            }
            return out;
        }
        if (has_avx2) {
            if (n <= GRAIN_SIZE) {
                bitwise_shift_i64_avx2<kLeft>(ap, bp, dp, n);
            } else {
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                    bitwise_shift_i64_avx2<kLeft>(ap + b, bp + b, dp + b, e - b);
                });
            }
            return out;
        }
#elif defined(__aarch64__)
        if (n <= GRAIN_SIZE) {
            bitwise_shift_i64_neon<kLeft>(ap, bp, dp, n);
        } else {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                bitwise_shift_i64_neon<kLeft>(ap + b, bp + b, dp + b, e - b);
            });
        }
        return out;
#endif
    } else if (dt == DType::Int32) {
        const int32_t* ap = static_cast<const int32_t*>(ap_raw);
        const int32_t* bp = static_cast<const int32_t*>(bp_raw);
        int32_t* dp = out.data_ptr<int32_t>();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        static const bool has_avx512f = __builtin_cpu_supports("avx512f");
        static const bool has_avx2 = __builtin_cpu_supports("avx2");
        if (has_avx512f) {
            if (n <= GRAIN_SIZE) {
                bitwise_shift_i32_avx512<kLeft>(ap, bp, dp, n);
            } else {
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                    bitwise_shift_i32_avx512<kLeft>(ap + b, bp + b, dp + b, e - b);
                });
            }
            return out;
        }
        if (has_avx2) {
            if (n <= GRAIN_SIZE) {
                bitwise_shift_i32_avx2<kLeft>(ap, bp, dp, n);
            } else {
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                    bitwise_shift_i32_avx2<kLeft>(ap + b, bp + b, dp + b, e - b);
                });
            }
            return out;
        }
#elif defined(__aarch64__)
        if (n <= GRAIN_SIZE) {
            bitwise_shift_i32_neon<kLeft>(ap, bp, dp, n);
        } else {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                bitwise_shift_i32_neon<kLeft>(ap + b, bp + b, dp + b, e - b);
            });
        }
        return out;
#endif
    }
    bitwise_binary_stub(DeviceType::CPU, ap_raw, bp_raw,
                        out.data_ptr(), n, static_cast<int>(dt),
                        static_cast<int>(kLeft ? BitwiseOp::kLshift
                                               : BitwiseOp::kRshift));
    return out;
}

// --- Named entry points registered with the dispatcher ----------------------

Tensor bitwise_and_tensor_cpu(const Tensor& a, const Tensor& b) {
    return bitwise_binary_cpu(a, b, BitwiseOp::kAnd, "bitwise_and");
}
Tensor bitwise_or_tensor_cpu(const Tensor& a, const Tensor& b) {
    return bitwise_binary_cpu(a, b, BitwiseOp::kOr, "bitwise_or");
}
Tensor bitwise_xor_tensor_cpu(const Tensor& a, const Tensor& b) {
    return bitwise_binary_cpu(a, b, BitwiseOp::kXor, "bitwise_xor");
}
Tensor bitwise_and_scalar_cpu(const Tensor& a, const Scalar& b) {
    return bitwise_scalar_cpu(a, b, BitwiseOp::kAnd, "bitwise_and");
}
Tensor bitwise_or_scalar_cpu(const Tensor& a, const Scalar& b) {
    return bitwise_scalar_cpu(a, b, BitwiseOp::kOr, "bitwise_or");
}
Tensor bitwise_xor_scalar_cpu(const Tensor& a, const Scalar& b) {
    return bitwise_scalar_cpu(a, b, BitwiseOp::kXor, "bitwise_xor");
}
Tensor bitwise_lshift_tensor_cpu(const Tensor& a, const Tensor& b) {
    return bitwise_shift_tensor_cpu<true>(a, b, "bitwise_left_shift");
}
Tensor bitwise_rshift_tensor_cpu(const Tensor& a, const Tensor& b) {
    return bitwise_shift_tensor_cpu<false>(a, b, "bitwise_right_shift");
}
Tensor bitwise_lshift_scalar_cpu(const Tensor& a, const Scalar& b) {
    return bitwise_shift_scalar_cpu<true>(a, b, "bitwise_left_shift");
}
Tensor bitwise_rshift_scalar_cpu(const Tensor& a, const Scalar& b) {
    return bitwise_shift_scalar_cpu<false>(a, b, "bitwise_right_shift");
}

// Scalar-first variants: materialize the scalar as a 0-dim tensor in the
// type the pair answers in, then run the plain tensor-tensor kernel.  A
// floating or complex scalar would move the result out of the integral
// domain, so it is refused up front.

inline void bitwise_scalar_check_cpu(Scalar self, const char* name) {
    if (self.isBoolean() || self.isIntegral()) return;
    TP_THROW(TypeError, name,
             ": only integral and boolean scalar operands are supported");
}

Tensor bitwise_and_scalar_tensor_cpu(const Scalar& self, const Tensor& other) {
    bitwise_check_cpu(other, "bitwise_and");
    bitwise_scalar_check_cpu(self, "bitwise_and");
    Tensor wrapped = Tensor::full({}, self, result_type(self, other.dtype()), other.device());
    return bitwise_binary_cpu(wrapped, other, BitwiseOp::kAnd, "bitwise_and");
}
Tensor bitwise_or_scalar_tensor_cpu(const Scalar& self, const Tensor& other) {
    bitwise_check_cpu(other, "bitwise_or");
    bitwise_scalar_check_cpu(self, "bitwise_or");
    Tensor wrapped = Tensor::full({}, self, result_type(self, other.dtype()), other.device());
    return bitwise_binary_cpu(wrapped, other, BitwiseOp::kOr, "bitwise_or");
}
Tensor bitwise_xor_scalar_tensor_cpu(const Scalar& self, const Tensor& other) {
    bitwise_check_cpu(other, "bitwise_xor");
    bitwise_scalar_check_cpu(self, "bitwise_xor");
    Tensor wrapped = Tensor::full({}, self, result_type(self, other.dtype()), other.device());
    return bitwise_binary_cpu(wrapped, other, BitwiseOp::kXor, "bitwise_xor");
}
Tensor bitwise_lshift_scalar_tensor_cpu(const Scalar& self, const Tensor& other) {
    bitwise_check_cpu(other, "bitwise_left_shift");
    bitwise_scalar_check_cpu(self, "bitwise_left_shift");
    Tensor wrapped = Tensor::full({}, self, result_type(self, other.dtype()), other.device());
    return bitwise_shift_tensor_cpu<true>(wrapped, other, "bitwise_left_shift");
}
Tensor bitwise_rshift_scalar_tensor_cpu(const Scalar& self, const Tensor& other) {
    bitwise_check_cpu(other, "bitwise_right_shift");
    bitwise_scalar_check_cpu(self, "bitwise_right_shift");
    Tensor wrapped = Tensor::full({}, self, result_type(self, other.dtype()), other.device());
    return bitwise_shift_tensor_cpu<false>(wrapped, other, "bitwise_right_shift");
}

// Out variants: compute into a fresh buffer, then transfer into the
// caller-owned tensor.  Matching shapes copy in place; otherwise the output
// adopts the result's metadata.

Tensor& bitwise_assign_out_cpu(Tensor& out, const Tensor& result) {
    if (static_cast<std::vector<int64_t>>(out.shape()) ==
        static_cast<std::vector<int64_t>>(result.shape())) {
        out.copy_(result);
    } else {
        out.unsafeGetTensorImpl()->copy_metadata_from(*result.unsafeGetTensorImpl());
    }
    return out;
}

Tensor& bitwise_and_tensor_out_cpu(const Tensor& a, const Tensor& b, Tensor& out) {
    return bitwise_assign_out_cpu(out, bitwise_and_tensor_cpu(a, b));
}
Tensor& bitwise_or_tensor_out_cpu(const Tensor& a, const Tensor& b, Tensor& out) {
    return bitwise_assign_out_cpu(out, bitwise_or_tensor_cpu(a, b));
}
Tensor& bitwise_xor_tensor_out_cpu(const Tensor& a, const Tensor& b, Tensor& out) {
    return bitwise_assign_out_cpu(out, bitwise_xor_tensor_cpu(a, b));
}
Tensor& bitwise_and_scalar_out_cpu(const Tensor& a, const Scalar& b, Tensor& out) {
    return bitwise_assign_out_cpu(out, bitwise_and_scalar_cpu(a, b));
}
Tensor& bitwise_or_scalar_out_cpu(const Tensor& a, const Scalar& b, Tensor& out) {
    return bitwise_assign_out_cpu(out, bitwise_or_scalar_cpu(a, b));
}
Tensor& bitwise_xor_scalar_out_cpu(const Tensor& a, const Scalar& b, Tensor& out) {
    return bitwise_assign_out_cpu(out, bitwise_xor_scalar_cpu(a, b));
}
Tensor& bitwise_lshift_tensor_out_cpu(const Tensor& a, const Tensor& b, Tensor& out) {
    return bitwise_assign_out_cpu(out, bitwise_lshift_tensor_cpu(a, b));
}
Tensor& bitwise_rshift_tensor_out_cpu(const Tensor& a, const Tensor& b, Tensor& out) {
    return bitwise_assign_out_cpu(out, bitwise_rshift_tensor_cpu(a, b));
}
Tensor& bitwise_lshift_scalar_out_cpu(const Tensor& a, const Scalar& b, Tensor& out) {
    return bitwise_assign_out_cpu(out, bitwise_lshift_scalar_cpu(a, b));
}
Tensor& bitwise_rshift_scalar_out_cpu(const Tensor& a, const Scalar& b, Tensor& out) {
    return bitwise_assign_out_cpu(out, bitwise_rshift_scalar_cpu(a, b));
}

// The complement keeps its operand's width and shape, so a packed destination of
// that width takes the pass itself.  Anything else -- a cast, a resize, a
// destination with holes, a second window over the bytes the loop reads -- is
// served the way the other out forms here are: compute, then hand over.
Tensor& bitwise_not_out_cpu(const Tensor& self, Tensor& out) {
    bitwise_check_cpu(self, "bitwise_not");
    const std::vector<int64_t> sizes =
        static_cast<std::vector<int64_t>>(self.shape());
    if (destination_takes_flat(out, self.device(), self.dtype(), sizes, self)) {
        const int64_t n = out.numel();
        if (self.is_contiguous()) {
            run_bitwise_not_flat(self.data_ptr(), out.data_ptr(), n, self.dtype(), self.itemsize());
        } else {
            Tensor sc = self.contiguous();
            run_bitwise_not_flat(sc.data_ptr(), out.data_ptr(), n, self.dtype(), self.itemsize());
        }
        return out;
    }
    return bitwise_assign_out_cpu(out, bitwise_not_cpu(self));
}

} // anonymous namespace

DEFINE_DISPATCH(bitwise_binary_stub);
DEFINE_DISPATCH(bitwise_scalar_stub);
DEFINE_DISPATCH(bitwise_not_stub);

TENSORPLAY_LIBRARY_IMPL(CPU, BitwiseKernels) {
    m.impl("bitwise_not", bitwise_not_cpu);
    m.impl("bitwise_not.out", bitwise_not_out_cpu);
    m.impl("bitwise_and.Tensor", bitwise_and_tensor_cpu);
    m.impl("bitwise_or.Tensor", bitwise_or_tensor_cpu);
    m.impl("bitwise_xor.Tensor", bitwise_xor_tensor_cpu);
    m.impl("bitwise_and.Scalar", bitwise_and_scalar_cpu);
    m.impl("bitwise_or.Scalar", bitwise_or_scalar_cpu);
    m.impl("bitwise_xor.Scalar", bitwise_xor_scalar_cpu);
    m.impl("bitwise_left_shift.Tensor", bitwise_lshift_tensor_cpu);
    m.impl("bitwise_right_shift.Tensor", bitwise_rshift_tensor_cpu);
    m.impl("bitwise_left_shift.Tensor_Scalar", bitwise_lshift_scalar_cpu);
    m.impl("bitwise_right_shift.Tensor_Scalar", bitwise_rshift_scalar_cpu);
    // Scalar-first variants
    m.impl("bitwise_and.Scalar_Tensor", bitwise_and_scalar_tensor_cpu);
    m.impl("bitwise_or.Scalar_Tensor", bitwise_or_scalar_tensor_cpu);
    m.impl("bitwise_xor.Scalar_Tensor", bitwise_xor_scalar_tensor_cpu);
    m.impl("bitwise_left_shift.Scalar_Tensor", bitwise_lshift_scalar_tensor_cpu);
    m.impl("bitwise_right_shift.Scalar_Tensor", bitwise_rshift_scalar_tensor_cpu);
    // Out variants
    m.impl("bitwise_and.Tensor_out", bitwise_and_tensor_out_cpu);
    m.impl("bitwise_or.Tensor_out", bitwise_or_tensor_out_cpu);
    m.impl("bitwise_xor.Tensor_out", bitwise_xor_tensor_out_cpu);
    m.impl("bitwise_left_shift.Tensor_out", bitwise_lshift_tensor_out_cpu);
    m.impl("bitwise_right_shift.Tensor_out", bitwise_rshift_tensor_out_cpu);
    m.impl("bitwise_and.Scalar_out", bitwise_and_scalar_out_cpu);
    m.impl("bitwise_or.Scalar_out", bitwise_or_scalar_out_cpu);
    m.impl("bitwise_xor.Scalar_out", bitwise_xor_scalar_out_cpu);
    m.impl("bitwise_left_shift.Tensor_Scalar_out", bitwise_lshift_scalar_out_cpu);
    m.impl("bitwise_right_shift.Tensor_Scalar_out", bitwise_rshift_scalar_out_cpu);
}

} // namespace cpu
} // namespace tensorplay
