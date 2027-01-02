#include "QuantTensorOperators.h"
#include "DTypeNames.h"
// Elementwise arithmetic, comparison, math, clamp, and activation CPU kernels.
#include "Tensor.h"
#include "Allocator.h"
#include "Dispatcher.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#include "Scalar.h"
#include "Utils.h"
#include "TensorIteratorOps.h"
#include "OutWrite.h"
#include "Exception.h"
#include "Parallel.h"
#include "TypePromotion.h"
#include "SpecialMath.h"
#include "Complex.h"
#include "cpu/ComplexUnary.h"
#include "cpu/FloatMathLoops.h"
#include "cpu/VecUnary.h"
#include "cpu/PairMath.h"
#include "cpu/VecBinaryMath.h"

#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <cstring>
#include <utility>
#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <type_traits>
#include <optional>
#include <string>

namespace tensorplay {
namespace cpu {
using namespace tensorplay::parallel;

namespace {

// A half or bfloat16 lane is a class type of its own, so the builtin
// floating-point trait does not recognize it even though the lane holds a
// floating value.  Probes that distinguish finite lanes from infinite or
// not-a-number ones must recognize both spellings.
template <typename T>
inline constexpr bool is_float_lane_v =
    std::is_floating_point_v<T> || std::is_same_v<T, tensorplay::Half> ||
    std::is_same_v<T, tensorplay::BFloat16>;

inline DType scalar_promote(DType t, const Scalar& s) {
    // Weak scalar participation: scalars only promote the tensor dtype when
    // they carry a floating type of their own.
    if (!isFloatingType(s.dtype())) return t;
    if (isFloatingType(t)) return t;
    return DType::Float32;
}

// ---------------------------------------------------------------------------
// Elementwise helpers
// ---------------------------------------------------------------------------

// Broadcast both inputs to a common promoted dtype; op returns that dtype.
// kArith selects the complex-capable TensorIterator applier for pure
// arithmetic functors (rsub/subtract/multiply); ordering/fmod-style callers
// must keep the default because those operations have no complex ordering
// semantics.
template <bool kArith = false, typename Op>
Tensor binary_same_kernel(const Tensor& a_in, const Tensor& b_in, Op op, const char* name) {
    TP_CHECK(a_in.device() == b_in.device(),
             "Expected all tensors to be on the same device, but found ",
             a_in.device().toString(), " and ", b_in.device().toString(),
             "!");
    DType dt = promoteTypes(a_in.dtype(), b_in.dtype());
    // Cast to the promoted dtype but do NOT materialize broadcasts:
    // TensorIterator handles expansion + strided access natively.
    Tensor ac = (a_in.dtype() == dt ? a_in : a_in.to(dt));
    Tensor bc = (b_in.dtype() == dt ? b_in : b_in.to(dt));
    std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(a_in.shape()),
        static_cast<std::vector<int64_t>>(b_in.shape()));
    Tensor out = Tensor::empty(out_shape, dt, a_in.device());
    if constexpr (kArith) {
        ti_apply_arith(out, ac, bc, op);
    } else {
        ti_apply_binary(out, ac, bc, op);
    }
    (void)name;
    return out;
}

// The same map with the destination the caller already holds.  The iterator
// walks the broadcast the allocating form would walk, at the promoted width,
// and stores into that buffer instead of a fresh one; overlap with an operand
// is the iterator's own judgement, so an in-place call stays a single pass.
// A destination that needs a cast or a resize -- or a pair whose answer the
// iterator cannot address at all -- takes the value from the allocating kernel.
template <typename Op, typename Alloc>
Tensor& binary_same_out_kernel(const Tensor& a_in, const Tensor& b_in, Tensor& out,
                               Alloc allocating,
                               Op op) {
    TP_CHECK(a_in.device() == b_in.device(),
             "Expected all tensors to be on the same device, but found ",
             a_in.device().toString(), " and ", b_in.device().toString(),
             "!");
    DType dt = promoteTypes(a_in.dtype(), b_in.dtype());
    const std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(a_in.shape()),
        static_cast<std::vector<int64_t>>(b_in.shape()));
    if (!isComplexType(dt) && !isQuantizedType(dt) &&
        destination_takes(out, a_in.device(), dt, out_shape)) {
        Tensor ac = (a_in.dtype() == dt ? a_in : a_in.to(dt));
        Tensor bc = (b_in.dtype() == dt ? b_in : b_in.to(dt));
        ti_apply_binary(out, ac, bc, op);
        return out;
    }
    return write_out(out, allocating(a_in, b_in));
}

template <typename Pred>
Tensor binary_bool_kernel(const Tensor& a_in, const Tensor& b_in, Pred pred, const char* name) {
    std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(a_in.shape()),
        static_cast<std::vector<int64_t>>(b_in.shape()));
    DType dt = promoteTypes(a_in.dtype(), b_in.dtype());
    Tensor ac = (a_in.dtype() == dt ? a_in : a_in.to(dt)).expand(out_shape).contiguous();
    Tensor bc = (b_in.dtype() == dt ? b_in : b_in.to(dt)).expand(out_shape).contiguous();
    Tensor out = Tensor::empty(out_shape, DType::Bool, a_in.device());
    int64_t n = out.numel();
#define TP_BBIN_CASE(ctype, name_) \
    case DType::name_: { \
        const ctype* ap = ac.data_ptr<ctype>(); \
        const ctype* bp = bc.data_ptr<ctype>(); \
        bool* dp = out.data_ptr<bool>(); \
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) { \
            for (int64_t i = begin; i < end; ++i) dp[i] = pred(ap[i], bp[i]); \
        }); \
        break; \
    }
    switch (dt) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_BBIN_CASE)
        default: TP_THROW(TypeError, name, ": unsupported dtype");
    }
#undef TP_BBIN_CASE
    return out;
}

template <typename Pred>
Tensor bool_unary_kernel(const Tensor& self, Pred pred, const char* name,
                         const Tensor* destination = nullptr) {
    Tensor out = destination != nullptr
                     ? *destination
                     : Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                                     DType::Bool, self.device());
    Tensor sc = self.contiguous();
    int64_t n = self.numel();
#define TP_BU_CASE(ctype, name_) \
    case DType::name_: { \
        const ctype* sp = sc.data_ptr<ctype>(); \
        bool* dp = out.data_ptr<bool>(); \
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) { \
            for (int64_t i = begin; i < end; ++i) dp[i] = pred(sp[i]); \
        }); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_BU_CASE)
        default: TP_THROW(TypeError, name, ": unsupported dtype");
    }
#undef TP_BU_CASE
    return out;
}

// Predicates on complex values inspect both components.  Each component is
// checked by the scalar predicate the real-input path uses, and the two
// answers are folded with the requested rule.
template <typename Pred>
Tensor complex_bool_unary_kernel(const Tensor& self, Pred pred, const char* name) {
    Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                               DType::Bool, self.device());
    Tensor sc = self.contiguous();
    const int64_t n = sc.numel();
#define TP_COMPLEX_BU_CASE(ctype, name_) \
    case DType::name_: { \
        const ctype* sp = reinterpret_cast<const ctype*>(sc.data_ptr()); \
        bool* dp = out.data_ptr<bool>(); \
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) { \
            for (int64_t i = begin; i < end; ++i) dp[i] = pred(sp[i]); \
        }); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_COMPLEX_TYPES(TP_COMPLEX_BU_CASE)
        default: TP_THROW(TypeError, name, ": unsupported dtype");
    }
#undef TP_COMPLEX_BU_CASE
    return out;
}

template <typename T>
inline bool logical_truth_cpu(const T& value) {
    return static_cast<bool>(value);
}

template <typename T>
inline bool logical_truth_cpu(const complex<T>& value) {
    return static_cast<bool>(value.real()) || static_cast<bool>(value.imag());
}

static inline Tensor alloc_contiguous_cpu_ops(const Tensor& like, DType dt) {
    const IntArrayRef sz = like.sizes();
    const size_t nbytes = static_cast<size_t>(like.numel()) * elementSize(dt);
    Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
    auto out_impl = make_intrusive<TensorImpl>(
        std::move(storage),
        std::vector<int64_t>(sz.begin(), sz.end()),
        dt);
    return Tensor(std::move(out_impl));
}

enum class LogicalBinOp { And, Or, Xor };

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
template <LogicalBinOp Op>
static inline __mmask16 combine_mask16(__mmask16 a, __mmask16 b) {
    if constexpr (Op == LogicalBinOp::And) return static_cast<__mmask16>(a & b);
    else if constexpr (Op == LogicalBinOp::Or) return static_cast<__mmask16>(a | b);
    else return static_cast<__mmask16>(a ^ b);
}

template <LogicalBinOp Op>
__attribute__((target("avx512f,avx512bw,avx512vl"), noinline))
static void logical_bin_f32_avx512(const float* __restrict ap,
                                   const float* __restrict bp,
                                   bool* __restrict dp, int64_t n) {
    const __m512 z = _mm512_setzero_ps();
    const __m512i ones64 = _mm512_set1_epi8(1);
    const __m128i ones16 = _mm_set1_epi8(1);
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __mmask16 m0 = combine_mask16<Op>(_mm512_cmp_ps_mask(_mm512_loadu_ps(ap + i),      z, _CMP_NEQ_UQ),
                                                _mm512_cmp_ps_mask(_mm512_loadu_ps(bp + i),      z, _CMP_NEQ_UQ));
        const __mmask16 m1 = combine_mask16<Op>(_mm512_cmp_ps_mask(_mm512_loadu_ps(ap + i + 16), z, _CMP_NEQ_UQ),
                                                _mm512_cmp_ps_mask(_mm512_loadu_ps(bp + i + 16), z, _CMP_NEQ_UQ));
        const __mmask16 m2 = combine_mask16<Op>(_mm512_cmp_ps_mask(_mm512_loadu_ps(ap + i + 32), z, _CMP_NEQ_UQ),
                                                _mm512_cmp_ps_mask(_mm512_loadu_ps(bp + i + 32), z, _CMP_NEQ_UQ));
        const __mmask16 m3 = combine_mask16<Op>(_mm512_cmp_ps_mask(_mm512_loadu_ps(ap + i + 48), z, _CMP_NEQ_UQ),
                                                _mm512_cmp_ps_mask(_mm512_loadu_ps(bp + i + 48), z, _CMP_NEQ_UQ));
        const __mmask64 m64 = static_cast<__mmask64>(m0) |
                              (static_cast<__mmask64>(m1) << 16) |
                              (static_cast<__mmask64>(m2) << 32) |
                              (static_cast<__mmask64>(m3) << 48);
        _mm512_storeu_si512(dp + i, _mm512_maskz_mov_epi8(m64, ones64));
    }
    for (; i + 16 <= n; i += 16) {
        const __mmask16 m = combine_mask16<Op>(_mm512_cmp_ps_mask(_mm512_loadu_ps(ap + i), z, _CMP_NEQ_UQ),
                                               _mm512_cmp_ps_mask(_mm512_loadu_ps(bp + i), z, _CMP_NEQ_UQ));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + i), _mm_maskz_mov_epi8(m, ones16));
    }
    for (; i < n; ++i) {
        const bool ta = (ap[i] != 0.0f);
        const bool tb = (bp[i] != 0.0f);
        if constexpr (Op == LogicalBinOp::And) dp[i] = ta && tb;
        else if constexpr (Op == LogicalBinOp::Or) dp[i] = ta || tb;
        else dp[i] = ta != tb;
    }
}

template <LogicalBinOp Op>
__attribute__((target("avx512f,avx512bw"), noinline))
static void logical_bin_bool_avx512(const uint8_t* ap, const uint8_t* bp,
                                    uint8_t* dp, int64_t n) {
    const __m512i z = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi8(1);
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __mmask64 ma = _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(ap + i), z);
        const __mmask64 mb = _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(bp + i), z);
        __mmask64 mr;
        if constexpr (Op == LogicalBinOp::And) mr = ma & mb;
        else if constexpr (Op == LogicalBinOp::Or) mr = ma | mb;
        else mr = ma ^ mb;
        _mm512_storeu_si512(dp + i, _mm512_maskz_mov_epi8(mr, ones));
    }
    for (; i < n; ++i) {
        const bool ta = ap[i] != 0;
        const bool tb = bp[i] != 0;
        if constexpr (Op == LogicalBinOp::And) dp[i] = static_cast<uint8_t>(ta && tb);
        else if constexpr (Op == LogicalBinOp::Or) dp[i] = static_cast<uint8_t>(ta || tb);
        else dp[i] = static_cast<uint8_t>(ta != tb);
    }
}

template <LogicalBinOp Op>
__attribute__((target("avx2"), noinline))
static void logical_bin_f32_avx2(const float* __restrict ap,
                                 const float* __restrict bp,
                                 bool* __restrict dp, int64_t n) {
    const __m256 z = _mm256_setzero_ps();
    const __m256i one32 = _mm256_set1_epi32(1);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i a0 = _mm256_and_si256(
            _mm256_castps_si256(_mm256_cmp_ps(_mm256_loadu_ps(ap + i), z, _CMP_NEQ_UQ)), one32);
        __m256i b0 = _mm256_and_si256(
            _mm256_castps_si256(_mm256_cmp_ps(_mm256_loadu_ps(bp + i), z, _CMP_NEQ_UQ)), one32);
        __m256i a1 = _mm256_and_si256(
            _mm256_castps_si256(_mm256_cmp_ps(_mm256_loadu_ps(ap + i + 8), z, _CMP_NEQ_UQ)), one32);
        __m256i b1 = _mm256_and_si256(
            _mm256_castps_si256(_mm256_cmp_ps(_mm256_loadu_ps(bp + i + 8), z, _CMP_NEQ_UQ)), one32);
        __m256i r0, r1;
        if constexpr (Op == LogicalBinOp::And) {
            r0 = _mm256_and_si256(a0, b0);
            r1 = _mm256_and_si256(a1, b1);
        } else if constexpr (Op == LogicalBinOp::Or) {
            r0 = _mm256_or_si256(a0, b0);
            r1 = _mm256_or_si256(a1, b1);
        } else {
            r0 = _mm256_xor_si256(a0, b0);
            r1 = _mm256_xor_si256(a1, b1);
        }
        // Pack 16x i32 (0/1) -> 16x u8 preserving lane order across 128-bit lanes.
        __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(r0),
                                     _mm256_extracti128_si256(r0, 1));
        __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(r1),
                                     _mm256_extracti128_si256(r1, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + i), _mm_packus_epi16(p0, p1));
    }
    for (; i < n; ++i) {
        const bool ta = (ap[i] != 0.0f);
        const bool tb = (bp[i] != 0.0f);
        if constexpr (Op == LogicalBinOp::And) dp[i] = ta && tb;
        else if constexpr (Op == LogicalBinOp::Or) dp[i] = ta || tb;
        else dp[i] = ta != tb;
    }
}

template <LogicalBinOp Op>
__attribute__((target("avx2"), noinline))
static void logical_bin_bool_avx2(const uint8_t* ap,
                                  const uint8_t* bp,
                                  uint8_t* dp, int64_t n) {
    const __m256i z = _mm256_setzero_si256();
    const __m256i ones = _mm256_set1_epi8(1);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i a = _mm256_andnot_si256(
            _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap + i)), z), ones);
        __m256i b = _mm256_andnot_si256(
            _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + i)), z), ones);
        __m256i r;
        if constexpr (Op == LogicalBinOp::And) r = _mm256_and_si256(a, b);
        else if constexpr (Op == LogicalBinOp::Or) r = _mm256_or_si256(a, b);
        else r = _mm256_xor_si256(a, b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + i), r);
    }
    for (; i < n; ++i) {
        const bool ta = ap[i] != 0;
        const bool tb = bp[i] != 0;
        if constexpr (Op == LogicalBinOp::And) dp[i] = static_cast<uint8_t>(ta && tb);
        else if constexpr (Op == LogicalBinOp::Or) dp[i] = static_cast<uint8_t>(ta || tb);
        else dp[i] = static_cast<uint8_t>(ta != tb);
    }
}
#elif defined(__aarch64__)
template <LogicalBinOp Op>
__attribute__((noinline))
static void logical_bin_f32_neon(const float* __restrict ap,
                                 const float* __restrict bp,
                                 bool* __restrict dp, int64_t n) {
    const float32x4_t z = vdupq_n_f32(0.0f);
    const uint8x16_t ones = vdupq_n_u8(1);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        // vceqq_f32(v, 0) is all-1s iff v == +-0.0f (NaN gives 0 -> truthy).
        // De Morgan eliminates 4-8 vmvnq_u32 instructions per 16 floats.
        const uint32x4_t za0 = vceqq_f32(vld1q_f32(ap + i),      z);
        const uint32x4_t za1 = vceqq_f32(vld1q_f32(ap + i + 4),  z);
        const uint32x4_t za2 = vceqq_f32(vld1q_f32(ap + i + 8),  z);
        const uint32x4_t za3 = vceqq_f32(vld1q_f32(ap + i + 12), z);
        const uint32x4_t zb0 = vceqq_f32(vld1q_f32(bp + i),      z);
        const uint32x4_t zb1 = vceqq_f32(vld1q_f32(bp + i + 4),  z);
        const uint32x4_t zb2 = vceqq_f32(vld1q_f32(bp + i + 8),  z);
        const uint32x4_t zb3 = vceqq_f32(vld1q_f32(bp + i + 12), z);
        uint32x4_t r0, r1, r2, r3;
        if constexpr (Op == LogicalBinOp::And) {
            r0 = vorrq_u32(za0, zb0); r1 = vorrq_u32(za1, zb1);
            r2 = vorrq_u32(za2, zb2); r3 = vorrq_u32(za3, zb3);
        } else if constexpr (Op == LogicalBinOp::Or) {
            r0 = vandq_u32(za0, zb0); r1 = vandq_u32(za1, zb1);
            r2 = vandq_u32(za2, zb2); r3 = vandq_u32(za3, zb3);
        } else {
            r0 = veorq_u32(za0, zb0); r1 = veorq_u32(za1, zb1);
            r2 = veorq_u32(za2, zb2); r3 = veorq_u32(za3, zb3);
        }
        uint16x8_t p0 = vcombine_u16(vmovn_u32(r0), vmovn_u32(r1));
        uint16x8_t p1 = vcombine_u16(vmovn_u32(r2), vmovn_u32(r3));
        uint8x16_t packed = vcombine_u8(vmovn_u16(p0), vmovn_u16(p1));
        if constexpr (Op != LogicalBinOp::Xor) packed = vmvnq_u8(packed);
        vst1q_u8(reinterpret_cast<uint8_t*>(dp + i), vandq_u8(packed, ones));
    }
    for (; i < n; ++i) {
        const bool ta = (ap[i] != 0.0f);
        const bool tb = (bp[i] != 0.0f);
        if constexpr (Op == LogicalBinOp::And) dp[i] = ta && tb;
        else if constexpr (Op == LogicalBinOp::Or) dp[i] = ta || tb;
        else dp[i] = ta != tb;
    }
}

template <LogicalBinOp Op>
__attribute__((noinline))
static void logical_bin_bool_neon(const uint8_t* ap,
                                  const uint8_t* bp,
                                  uint8_t* dp, int64_t n) {
    const uint8x16_t ones = vdupq_n_u8(1);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const uint8x16_t za0 = vceqzq_u8(vld1q_u8(ap + i));
        const uint8x16_t zb0 = vceqzq_u8(vld1q_u8(bp + i));
        const uint8x16_t za1 = vceqzq_u8(vld1q_u8(ap + i + 16));
        const uint8x16_t zb1 = vceqzq_u8(vld1q_u8(bp + i + 16));
        uint8x16_t r0, r1;
        if constexpr (Op == LogicalBinOp::And) {
            r0 = vandq_u8(vmvnq_u8(vorrq_u8(za0, zb0)), ones);
            r1 = vandq_u8(vmvnq_u8(vorrq_u8(za1, zb1)), ones);
        } else if constexpr (Op == LogicalBinOp::Or) {
            r0 = vandq_u8(vmvnq_u8(vandq_u8(za0, zb0)), ones);
            r1 = vandq_u8(vmvnq_u8(vandq_u8(za1, zb1)), ones);
        } else {
            r0 = vandq_u8(veorq_u8(za0, zb0), ones);
            r1 = vandq_u8(veorq_u8(za1, zb1), ones);
        }
        vst1q_u8(dp + i, r0);
        vst1q_u8(dp + i + 16, r1);
    }
    for (; i < n; ++i) {
        const bool ta = ap[i] != 0;
        const bool tb = bp[i] != 0;
        if constexpr (Op == LogicalBinOp::And) dp[i] = static_cast<uint8_t>(ta && tb);
        else if constexpr (Op == LogicalBinOp::Or) dp[i] = static_cast<uint8_t>(ta || tb);
        else dp[i] = static_cast<uint8_t>(ta != tb);
    }
}
#endif

template <LogicalBinOp Op>
static inline void run_logical_f32_flat(const float* ap, const float* bp, bool* dp, int64_t n) {
    if (n == 0) return;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (vecunary::avx512_available()) {
        if (n <= GRAIN_SIZE) {
            logical_bin_f32_avx512<Op>(ap, bp, dp, n);
        } else {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                logical_bin_f32_avx512<Op>(ap + begin, bp + begin, dp + begin, end - begin);
            });
        }
        return;
    }
    if (vecunary::avx2_available()) {
        if (n <= GRAIN_SIZE) {
            logical_bin_f32_avx2<Op>(ap, bp, dp, n);
        } else {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                logical_bin_f32_avx2<Op>(ap + begin, bp + begin, dp + begin, end - begin);
            });
        }
        return;
    }
#elif defined(__aarch64__)
    if (n <= GRAIN_SIZE) {
        logical_bin_f32_neon<Op>(ap, bp, dp, n);
    } else {
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            logical_bin_f32_neon<Op>(ap + begin, bp + begin, dp + begin, end - begin);
        });
    }
    return;
#endif
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const bool ta = (ap[i] != 0.0f);
            const bool tb = (bp[i] != 0.0f);
            if constexpr (Op == LogicalBinOp::And) dp[i] = ta && tb;
            else if constexpr (Op == LogicalBinOp::Or) dp[i] = ta || tb;
            else dp[i] = ta != tb;
        }
    });
}

template <LogicalBinOp Op>
static inline void run_logical_bool_flat(const uint8_t* ap, const uint8_t* bp, uint8_t* dp, int64_t n) {
    if (n == 0) return;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (vecunary::avx512_available()) {
        if (n <= GRAIN_SIZE) {
            logical_bin_bool_avx512<Op>(ap, bp, dp, n);
        } else {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                logical_bin_bool_avx512<Op>(ap + begin, bp + begin, dp + begin, end - begin);
            });
        }
        return;
    }
    if (vecunary::avx2_available()) {
        if (n <= GRAIN_SIZE) {
            logical_bin_bool_avx2<Op>(ap, bp, dp, n);
        } else {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                logical_bin_bool_avx2<Op>(ap + begin, bp + begin, dp + begin, end - begin);
            });
        }
        return;
    }
#elif defined(__aarch64__)
    if (n <= GRAIN_SIZE) {
        logical_bin_bool_neon<Op>(ap, bp, dp, n);
    } else {
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            logical_bin_bool_neon<Op>(ap + begin, bp + begin, dp + begin, end - begin);
        });
    }
    return;
#endif
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const bool ta = ap[i] != 0;
            const bool tb = bp[i] != 0;
            if constexpr (Op == LogicalBinOp::And) dp[i] = static_cast<uint8_t>(ta && tb);
            else if constexpr (Op == LogicalBinOp::Or) dp[i] = static_cast<uint8_t>(ta || tb);
            else dp[i] = static_cast<uint8_t>(ta != tb);
        }
    });
}

template <LogicalBinOp Op, typename Pred>
Tensor logical_binary_kernel(const Tensor& a_in, const Tensor& b_in, Pred pred,
                             const char* name, const Tensor* destination = nullptr) {
    // Zero-overhead fast path for contiguous same-shape CPU Float32/Bool pairs:
    // skips Tensor refcount copies, Shape allocation, and Tensor::empty dispatch.
    if (destination == nullptr && a_in.device().is_cpu() &&
        a_in.dtype() == b_in.dtype() &&
        (a_in.dtype() == DType::Float32 || a_in.dtype() == DType::Bool) &&
        a_in.is_contiguous() && b_in.is_contiguous() &&
        a_in.sizes() == b_in.sizes()) {
        Tensor out = alloc_contiguous_cpu_ops(a_in, DType::Bool);
        const int64_t n = out.numel();
        if (a_in.dtype() == DType::Float32) {
            run_logical_f32_flat<Op>(a_in.data_ptr<float>(), b_in.data_ptr<float>(),
                                     out.data_ptr<bool>(), n);
        } else {
            run_logical_bool_flat<Op>(
                reinterpret_cast<const uint8_t*>(a_in.data_ptr<bool>()),
                reinterpret_cast<const uint8_t*>(b_in.data_ptr<bool>()),
                reinterpret_cast<uint8_t*>(out.data_ptr<bool>()), n);
        }
        return out;
    }

    const bool same_shape = (a_in.sizes() == b_in.sizes());
    DType dt = (a_in.dtype() == b_in.dtype()) ? a_in.dtype()
                                              : promoteTypes(a_in.dtype(), b_in.dtype());
    Tensor ac, bc, out;
    if (same_shape && a_in.is_contiguous() && b_in.is_contiguous() &&
        a_in.dtype() == dt && b_in.dtype() == dt) {
        ac = a_in;
        bc = b_in;
        out = destination != nullptr
                  ? *destination
                  : (a_in.device().is_cpu()
                         ? alloc_contiguous_cpu_ops(a_in, DType::Bool)
                         : Tensor::empty(static_cast<std::vector<int64_t>>(a_in.shape()),
                                         DType::Bool, a_in.device()));
    } else {
        std::vector<int64_t> out_shape = broadcast_shapes(
            static_cast<std::vector<int64_t>>(a_in.shape()),
            static_cast<std::vector<int64_t>>(b_in.shape()));
        ac = (a_in.dtype() == dt ? a_in : a_in.to(dt)).expand(out_shape).contiguous();
        bc = (b_in.dtype() == dt ? b_in : b_in.to(dt)).expand(out_shape).contiguous();
        out = destination != nullptr
                  ? *destination
                  : Tensor::empty(out_shape, DType::Bool, a_in.device());
    }
    const int64_t n = out.numel();
    if (dt == DType::Float32) {
        run_logical_f32_flat<Op>(ac.data_ptr<float>(), bc.data_ptr<float>(),
                                 out.data_ptr<bool>(), n);
        return out;
    } else if (dt == DType::Bool) {
        run_logical_bool_flat<Op>(
            reinterpret_cast<const uint8_t*>(ac.data_ptr<bool>()),
            reinterpret_cast<const uint8_t*>(bc.data_ptr<bool>()),
            reinterpret_cast<uint8_t*>(out.data_ptr<bool>()), n);
        return out;
    }
#define TP_LOGICAL_BIN_CASE(ctype, name_) \
    case DType::name_: { \
        const ctype* ap = ac.data_ptr<ctype>(); \
        const ctype* bp = bc.data_ptr<ctype>(); \
        bool* dp = out.data_ptr<bool>(); \
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) { \
            for (int64_t i = begin; i < end; ++i) \
                dp[i] = pred(logical_truth_cpu(ap[i]), logical_truth_cpu(bp[i])); \
        }); \
        break; \
    }
    switch (dt) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_LOGICAL_BIN_CASE)
#define TP_LOGICAL_BIN_COMPLEX_CASE(ctype, name_) \
    case DType::name_: { \
        const ctype* ap = reinterpret_cast<const ctype*>(ac.data_ptr()); \
        const ctype* bp = reinterpret_cast<const ctype*>(bc.data_ptr()); \
        bool* dp = out.data_ptr<bool>(); \
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) { \
            for (int64_t i = begin; i < end; ++i) \
                dp[i] = pred(logical_truth_cpu(ap[i]), logical_truth_cpu(bp[i])); \
        }); \
        break; \
    }
        TP_LOGICAL_BIN_COMPLEX_CASE(complex<Half>, ComplexHalf)
        TP_LOGICAL_BIN_COMPLEX_CASE(complex<float>, ComplexFloat)
        TP_LOGICAL_BIN_COMPLEX_CASE(complex<double>, ComplexDouble)
        TP_LOGICAL_BIN_COMPLEX_CASE(complex<BFloat16>, BComplex32)
        default: TP_THROW(TypeError, name, ": unsupported dtype");
    }
#undef TP_LOGICAL_BIN_COMPLEX_CASE
#undef TP_LOGICAL_BIN_CASE
    return out;
}

template <typename Pred>
Tensor logical_unary_kernel(const Tensor& self, Pred pred, const char* name,
                            const Tensor* destination = nullptr) {
    Tensor out = destination != nullptr
                     ? *destination
                     : Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                                     DType::Bool, self.device());
    Tensor sc = self.contiguous();
    const int64_t n = self.numel();
#define TP_LOGICAL_UNARY_CASE(ctype, name_) \
    case DType::name_: { \
        const ctype* sp = sc.data_ptr<ctype>(); \
        bool* dp = out.data_ptr<bool>(); \
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) { \
            for (int64_t i = begin; i < end; ++i) \
                dp[i] = pred(logical_truth_cpu(sp[i])); \
        }); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_LOGICAL_UNARY_CASE)
#define TP_LOGICAL_UNARY_COMPLEX_CASE(ctype, name_) \
    case DType::name_: { \
        const ctype* sp = reinterpret_cast<const ctype*>(sc.data_ptr()); \
        bool* dp = out.data_ptr<bool>(); \
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) { \
            for (int64_t i = begin; i < end; ++i) \
                dp[i] = pred(logical_truth_cpu(sp[i])); \
        }); \
        break; \
    }
        TP_LOGICAL_UNARY_COMPLEX_CASE(complex<Half>, ComplexHalf)
        TP_LOGICAL_UNARY_COMPLEX_CASE(complex<float>, ComplexFloat)
        TP_LOGICAL_UNARY_COMPLEX_CASE(complex<double>, ComplexDouble)
        TP_LOGICAL_UNARY_COMPLEX_CASE(complex<BFloat16>, BComplex32)
        default: TP_THROW(TypeError, name, ": unsupported dtype");
    }
#undef TP_LOGICAL_UNARY_COMPLEX_CASE
#undef TP_LOGICAL_UNARY_CASE
    return out;
}

// Dtype-preserving unary (used by sgn, fix, negative, ...).
template <typename F>
Tensor dtype_unary_kernel(const Tensor& self, F f, const char* name,
                          const Tensor* destination = nullptr) {
    Tensor out = destination != nullptr
                     ? *destination
                     : Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                                     self.dtype(), self.device());
    Tensor sc = self.contiguous();
    int64_t n = self.numel();
#define TP_DU_CASE(ctype, name_) \
    case DType::name_: { \
        const ctype* sp = sc.data_ptr<ctype>(); \
        ctype* dp = out.data_ptr<ctype>(); \
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) { \
            for (int64_t i = begin; i < end; ++i) dp[i] = static_cast<ctype>(f(sp[i])); \
        }); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_DU_CASE)
        default: TP_THROW(TypeError, name, ": unsupported dtype");
    }
#undef TP_DU_CASE
    return out;
}

// The same handoff for the loops that answer with one byte per element, and for
// the one that answers in the operand's own width.  A destination takes the pass
// when it is packed, holds the broadcast shape the flags come at in the width the
// loop writes, and is not a second window over the bytes the loop reads.
template <typename Pred>
Tensor& bool_unary_out_kernel(const Tensor& self, Tensor& out,
                              Tensor (*allocating)(const Tensor&), Pred pred,
                              const char* name) {
    if (destination_takes_flat(out, self.device(), DType::Bool,
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self)) {
        bool_unary_kernel(self, pred, name, &out);
        return out;
    }
    return write_out(out, allocating(self));
}

template <typename Pred>
Tensor& logical_unary_out_kernel(const Tensor& self, Tensor& out,
                                 Tensor (*allocating)(const Tensor&), Pred pred,
                                 const char* name) {
    if (destination_takes_flat(out, self.device(), DType::Bool,
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self)) {
        logical_unary_kernel(self, pred, name, &out);
        return out;
    }
    return write_out(out, allocating(self));
}

template <LogicalBinOp Op, typename Pred>
Tensor& logical_binary_out_kernel(const Tensor& self, const Tensor& other, Tensor& out,
                                 Tensor (*allocating)(const Tensor&, const Tensor&),
                                 Pred pred, const char* name) {
    const std::vector<int64_t> shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(other.shape()));
    if (destination_takes_flat(out, self.device(), DType::Bool, shape, self, other)) {
        logical_binary_kernel<Op>(self, other, pred, name, &out);
        return out;
    }
    return write_out(out, allocating(self, other));
}

// A map that keeps the operand's width: the destination has to be packed, that
// width, and not a second window over the bytes the loop reads.  `allocating` is
// whatever spells the same map in the form that fills a fresh tensor, so a map
// carrying a parameter can hand its own bound value to both spellings.
template <typename F, typename Alloc>
Tensor& dtype_unary_out_kernel(const Tensor& self, Tensor& out,
                               Alloc allocating, F f,
                               const char* name) {
    const DType in = self.dtype();
    if (!isComplexType(in) && !isQuantizedType(in) &&
        destination_takes_flat(out, self.device(), in,
                               static_cast<std::vector<int64_t>>(self.shape()), self)) {
        dtype_unary_kernel(self, f, name, &out);
        return out;
    }
    return write_out(out, allocating(self));
}

struct SgnScalar {
    // Real inputs use the sign convention: a value is +1 when positive, -1
    // when negative and 0 otherwise.  NaN is neither, so it maps to 0.
    template <typename T>
    T operator()(T x) const {
        double d = static_cast<double>(x);
        if (d != d) return static_cast<T>(0);
        if (d > 0) return static_cast<T>(1);
        if (d < 0) return static_cast<T>(-1);
        return static_cast<T>(0);
    }
};

struct SignbitPredicate {
    template <typename T>
    bool operator()(T x) const { return static_cast<double>(x) < 0.0; }
};
struct IsNeginfPredicate {
    template <typename T>
    bool operator()(T x) const {
        return static_cast<double>(x) == -std::numeric_limits<double>::infinity();
    }
};
struct IsPosinfPredicate {
    template <typename T>
    bool operator()(T x) const {
        return static_cast<double>(x) == std::numeric_limits<double>::infinity();
    }
};
struct LogicalNotPredicate {
    bool operator()(bool x) const { return !x; }
};
struct LogicalAndPredicate {
    bool operator()(bool x, bool y) const { return x && y; }
};
struct LogicalOrPredicate {
    bool operator()(bool x, bool y) const { return x || y; }
};
struct LogicalXorPredicate {
    bool operator()(bool x, bool y) const { return x != y; }
};

struct ReciprocalScalar {
    double operator()(double x) const { return 1.0 / x; }
};
struct Exp2Scalar {
    double operator()(double x) const { return std::exp2(x); }
};
struct SincScalar {
    double operator()(double x) const {
        double px = M_PI * x;
        return std::fabs(px) < 1e-30 ? 1.0 : std::sin(px) / px;
    }
};
struct Deg2RadScalar {
    double operator()(double x) const { return x * (M_PI / 180.0); }
};
struct Rad2DegScalar {
    double operator()(double x) const { return x * (180.0 / M_PI); }
};
struct ErfinvScalar {
    double operator()(double x) const { return special_math::calc_erfinv(x); }
};
struct I0Scalar {
    double operator()(double x) const {
        return tensorplay::special_math::modified_bessel_i0_forward(x);
    }
};
struct DigammaScalar {
    double operator()(double v) const {
        // At the pole the one-sided limit keeps its sign: +0 answers -inf and
        // -0 answers +inf, while any other non-positive integer has no finite
        // value.  Negative arguments reflect through the tangent identity
        // psi(v) = psi(1 - v) - pi / tan(pi * frac(v)); taking the fractional
        // part first keeps the tangent's argument small.  Positive arguments
        // shift to ten, where the asymptotic series in 1/v^2 carries the
        // remaining digits.
        if (v == 0.0) {
            return std::copysign(std::numeric_limits<double>::infinity(), -v);
        }
        if (v < 0.0) {
            if (v == std::trunc(v)) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            double whole = 0.0;
            const double frac = std::modf(v, &whole);
            constexpr double kPi = 3.14159265358979323846;
            return (*this)(1.0 - v) - kPi / std::tan(kPi * frac);
        }
        double r = 0.0;
        while (v < 10.0) { r -= 1.0 / v; v += 1.0; }
        if (v == 10.0) return r + 2.25175258906672110764;
        const double z = 1.0 / (v * v);
        static const double kA[7] = {
            8.33333333333333333333e-2, -2.10927960927960927961e-2,
            7.57575757575757575758e-3, -4.16666666666666666667e-3,
            3.96825396825396825397e-3, -8.33333333333333333333e-3,
            8.33333333333333333333e-2};
        double y = kA[0];
        for (int i = 1; i < 7; ++i) y = y * z + kA[i];
        y *= z;
        return r + std::log(v) - 0.5 / v - y;
    }
};
struct LogitScalar {
    double e;
    double operator()(double p) const {
        if (e >= 0) p = std::min(std::max(p, e), 1.0 - e);
        return std::log(p / (1.0 - p));
    }
};

} // anonymous namespace

// ===========================================================================
// Arithmetic
// ===========================================================================

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static inline bool ops_cpu_has_avx2f() {
    static const bool ok = __builtin_cpu_supports("avx2") != 0 &&
                           __builtin_cpu_supports("fma") != 0;
    return ok;
}

__attribute__((target("avx2,fma")))
static void rsub_scalar_f32_avx2(const float* src, float* dst, int64_t n,
                                 float other, float alpha) {
    const __m256 vo = _mm256_set1_ps(other);
    int64_t i = 0;
    if (alpha == 1.0f) {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(dst + i, _mm256_sub_ps(vo, _mm256_loadu_ps(src + i)));
            _mm256_storeu_ps(dst + i + 8, _mm256_sub_ps(vo, _mm256_loadu_ps(src + i + 8)));
            _mm256_storeu_ps(dst + i + 16, _mm256_sub_ps(vo, _mm256_loadu_ps(src + i + 16)));
            _mm256_storeu_ps(dst + i + 24, _mm256_sub_ps(vo, _mm256_loadu_ps(src + i + 24)));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(dst + i, _mm256_sub_ps(vo, _mm256_loadu_ps(src + i)));
        for (; i < n; ++i) dst[i] = other - src[i];
    } else {
        const __m256 va = _mm256_set1_ps(alpha);
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(dst + i, _mm256_fnmadd_ps(va, _mm256_loadu_ps(src + i), vo));
            _mm256_storeu_ps(dst + i + 8, _mm256_fnmadd_ps(va, _mm256_loadu_ps(src + i + 8), vo));
            _mm256_storeu_ps(dst + i + 16, _mm256_fnmadd_ps(va, _mm256_loadu_ps(src + i + 16), vo));
            _mm256_storeu_ps(dst + i + 24, _mm256_fnmadd_ps(va, _mm256_loadu_ps(src + i + 24), vo));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(dst + i, _mm256_fnmadd_ps(va, _mm256_loadu_ps(src + i), vo));
        for (; i < n; ++i) dst[i] = other - alpha * src[i];
    }
}

__attribute__((target("avx2,fma")))
static void rsub_scalar_f32_avx2_2d(const char* a_ptr, char* r_ptr,
                                    int64_t size0, int64_t size1,
                                    int64_t os0, int64_t os1,
                                    float other, float alpha) {
    const __m256 vo = _mm256_set1_ps(other);
    if (alpha == 1.0f) {
        for (int64_t j = 0; j < size1; ++j) {
            const float* src = reinterpret_cast<const float*>(a_ptr);
            float* dst = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(dst + i, _mm256_sub_ps(vo, _mm256_loadu_ps(src + i)));
                _mm256_storeu_ps(dst + i + 8, _mm256_sub_ps(vo, _mm256_loadu_ps(src + i + 8)));
                _mm256_storeu_ps(dst + i + 16, _mm256_sub_ps(vo, _mm256_loadu_ps(src + i + 16)));
                _mm256_storeu_ps(dst + i + 24, _mm256_sub_ps(vo, _mm256_loadu_ps(src + i + 24)));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(dst + i, _mm256_sub_ps(vo, _mm256_loadu_ps(src + i)));
            for (; i < size0; ++i) dst[i] = other - src[i];
            r_ptr += os0; a_ptr += os1;
        }
    } else {
        const __m256 va = _mm256_set1_ps(alpha);
        for (int64_t j = 0; j < size1; ++j) {
            const float* src = reinterpret_cast<const float*>(a_ptr);
            float* dst = reinterpret_cast<float*>(r_ptr);
            int64_t i = 0;
            for (; i + 32 <= size0; i += 32) {
                _mm256_storeu_ps(dst + i, _mm256_fnmadd_ps(va, _mm256_loadu_ps(src + i), vo));
                _mm256_storeu_ps(dst + i + 8, _mm256_fnmadd_ps(va, _mm256_loadu_ps(src + i + 8), vo));
                _mm256_storeu_ps(dst + i + 16, _mm256_fnmadd_ps(va, _mm256_loadu_ps(src + i + 16), vo));
                _mm256_storeu_ps(dst + i + 24, _mm256_fnmadd_ps(va, _mm256_loadu_ps(src + i + 24), vo));
            }
            for (; i + 8 <= size0; i += 8)
                _mm256_storeu_ps(dst + i, _mm256_fnmadd_ps(va, _mm256_loadu_ps(src + i), vo));
            for (; i < size0; ++i) dst[i] = other - alpha * src[i];
            r_ptr += os0; a_ptr += os1;
        }
    }
}

__attribute__((target("avx2,fma")))
static void rsub_scalar_f64_avx2(const double* src, double* dst, int64_t n,
                                 double other, double alpha) {
    const __m256d vo = _mm256_set1_pd(other);
    int64_t i = 0;
    if (alpha == 1.0) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(dst + i, _mm256_sub_pd(vo, _mm256_loadu_pd(src + i)));
            _mm256_storeu_pd(dst + i + 4, _mm256_sub_pd(vo, _mm256_loadu_pd(src + i + 4)));
            _mm256_storeu_pd(dst + i + 8, _mm256_sub_pd(vo, _mm256_loadu_pd(src + i + 8)));
            _mm256_storeu_pd(dst + i + 12, _mm256_sub_pd(vo, _mm256_loadu_pd(src + i + 12)));
        }
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(dst + i, _mm256_sub_pd(vo, _mm256_loadu_pd(src + i)));
        for (; i < n; ++i) dst[i] = other - src[i];
    } else {
        const __m256d va = _mm256_set1_pd(alpha);
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(dst + i, _mm256_fnmadd_pd(va, _mm256_loadu_pd(src + i), vo));
            _mm256_storeu_pd(dst + i + 4, _mm256_fnmadd_pd(va, _mm256_loadu_pd(src + i + 4), vo));
            _mm256_storeu_pd(dst + i + 8, _mm256_fnmadd_pd(va, _mm256_loadu_pd(src + i + 8), vo));
            _mm256_storeu_pd(dst + i + 12, _mm256_fnmadd_pd(va, _mm256_loadu_pd(src + i + 12), vo));
        }
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(dst + i, _mm256_fnmadd_pd(va, _mm256_loadu_pd(src + i), vo));
        for (; i < n; ++i) dst[i] = other - alpha * src[i];
    }
}

__attribute__((target("avx2,fma")))
static void sigmoid_bwd_f32_avx2(const float* gp, const float* op, float* dp,
                                 int64_t n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256 o0 = _mm256_loadu_ps(op + i);
        const __m256 o1 = _mm256_loadu_ps(op + i + 8);
        const __m256 o2 = _mm256_loadu_ps(op + i + 16);
        const __m256 o3 = _mm256_loadu_ps(op + i + 24);
        _mm256_storeu_ps(dp + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(gp + i), o0), _mm256_sub_ps(one, o0)));
        _mm256_storeu_ps(dp + i + 8, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(gp + i + 8), o1), _mm256_sub_ps(one, o1)));
        _mm256_storeu_ps(dp + i + 16, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(gp + i + 16), o2), _mm256_sub_ps(one, o2)));
        _mm256_storeu_ps(dp + i + 24, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(gp + i + 24), o3), _mm256_sub_ps(one, o3)));
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 o0 = _mm256_loadu_ps(op + i);
        _mm256_storeu_ps(dp + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(gp + i), o0), _mm256_sub_ps(one, o0)));
    }
    for (; i < n; ++i) dp[i] = gp[i] * op[i] * (1.0f - op[i]);
}

__attribute__((target("avx2,fma")))
static void sigmoid_bwd_f64_avx2(const double* gp, const double* op, double* dp,
                                 int64_t n) {
    const __m256d one = _mm256_set1_pd(1.0);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256d o0 = _mm256_loadu_pd(op + i);
        const __m256d o1 = _mm256_loadu_pd(op + i + 4);
        const __m256d o2 = _mm256_loadu_pd(op + i + 8);
        const __m256d o3 = _mm256_loadu_pd(op + i + 12);
        _mm256_storeu_pd(dp + i, _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(gp + i), o0), _mm256_sub_pd(one, o0)));
        _mm256_storeu_pd(dp + i + 4, _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(gp + i + 4), o1), _mm256_sub_pd(one, o1)));
        _mm256_storeu_pd(dp + i + 8, _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(gp + i + 8), o2), _mm256_sub_pd(one, o2)));
        _mm256_storeu_pd(dp + i + 12, _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(gp + i + 12), o3), _mm256_sub_pd(one, o3)));
    }
    for (; i + 4 <= n; i += 4) {
        const __m256d o0 = _mm256_loadu_pd(op + i);
        _mm256_storeu_pd(dp + i, _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(gp + i), o0), _mm256_sub_pd(one, o0)));
    }
    for (; i < n; ++i) dp[i] = gp[i] * op[i] * (1.0 - op[i]);
}

__attribute__((target("avx2,fma")))
static void tanh_bwd_f32_avx2(const float* gp, const float* op, float* dp,
                              int64_t n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256 o0 = _mm256_loadu_ps(op + i);
        const __m256 o1 = _mm256_loadu_ps(op + i + 8);
        const __m256 o2 = _mm256_loadu_ps(op + i + 16);
        const __m256 o3 = _mm256_loadu_ps(op + i + 24);
        _mm256_storeu_ps(dp + i, _mm256_mul_ps(_mm256_loadu_ps(gp + i), _mm256_fnmadd_ps(o0, o0, one)));
        _mm256_storeu_ps(dp + i + 8, _mm256_mul_ps(_mm256_loadu_ps(gp + i + 8), _mm256_fnmadd_ps(o1, o1, one)));
        _mm256_storeu_ps(dp + i + 16, _mm256_mul_ps(_mm256_loadu_ps(gp + i + 16), _mm256_fnmadd_ps(o2, o2, one)));
        _mm256_storeu_ps(dp + i + 24, _mm256_mul_ps(_mm256_loadu_ps(gp + i + 24), _mm256_fnmadd_ps(o3, o3, one)));
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 o0 = _mm256_loadu_ps(op + i);
        _mm256_storeu_ps(dp + i, _mm256_mul_ps(_mm256_loadu_ps(gp + i), _mm256_fnmadd_ps(o0, o0, one)));
    }
    for (; i < n; ++i) dp[i] = gp[i] * (1.0f - op[i] * op[i]);
}
#endif

constexpr int64_t kOpsArithGrain = 8192;

Tensor rsub_scalar_cpu(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    // Reversed subtraction: other - alpha * self, under weak scalar promotion.
    // alpha scales the subtrahend, which is self here, not other.
    DType dt = scalar_promote(self.dtype(), other);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (ops_cpu_has_avx2f() && self.dtype() == dt &&
        !other.isComplex() && !alpha.isComplex() &&
        (dt == DType::Float32 || dt == DType::Float64)) {
        Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), dt, self.device());
        const int64_t n = self.numel();
        if (n == 0) return out;
        if (dt == DType::Float32) {
            const float ov = other.to<float>();
            const float av = alpha.to<float>();
            if (self.is_contiguous()) {
                const float* sp = self.data_ptr<float>();
                float* dp = out.data_ptr<float>();
                parallel_for(0, n, kOpsArithGrain, [&](int64_t b, int64_t e) {
                    rsub_scalar_f32_avx2(sp + b, dp + b, e - b, ov, av);
                });
            } else {
                TensorIterator iter = TensorIteratorConfig()
                    .add_borrowed_output(out)
                    .add_borrowed_const_input(self)
                    .resize_outputs(false)
                    .set_check_mem_overlap(false)
                    .build();
                iter.for_each([ov, av](char** data, const int64_t* strides,
                                       int64_t size0, int64_t size1) {
                    char* r_ptr = data[0];
                    const char* a_ptr = data[1];
                    const int64_t is0 = strides[0], is1 = strides[1];
                    const int64_t os0 = strides[2], os1 = strides[3];
                    if (is0 == 4 && is1 == 4) {
                        rsub_scalar_f32_avx2_2d(a_ptr, r_ptr, size0, size1, os0, os1, ov, av);
                    } else if (is0 == 4 && is1 == 0) {
                        for (int64_t j = 0; j < size1; ++j) {
                            const float val = ov - av * (*reinterpret_cast<const float*>(a_ptr));
                            std::fill_n(reinterpret_cast<float*>(r_ptr), size0, val);
                            r_ptr += os0; a_ptr += os1;
                        }
                    } else {
                        for (int64_t j = 0; j < size1; ++j) {
                            for (int64_t i = 0; i < size0; ++i) {
                                *reinterpret_cast<float*>(r_ptr + i * is0) =
                                    ov - av * (*reinterpret_cast<const float*>(a_ptr + i * is1));
                            }
                            r_ptr += os0; a_ptr += os1;
                        }
                    }
                }, kOpsArithGrain);
            }
            return out;
        } else {
            const double ov = other.toDouble();
            const double av = alpha.toDouble();
            if (self.is_contiguous()) {
                const double* sp = self.data_ptr<double>();
                double* dp = out.data_ptr<double>();
                parallel_for(0, n, kOpsArithGrain, [&](int64_t b, int64_t e) {
                    rsub_scalar_f64_avx2(sp + b, dp + b, e - b, ov, av);
                });
                return out;
            }
        }
    }
#endif
    Tensor sc = (self.dtype() == dt ? self : self.to(dt)).contiguous();
    Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(sc.shape()), dt, self.device());
    double o = other.toDouble(), al = alpha.toDouble();
    int64_t n = sc.numel();
#define TP_RS_CASE(ctype, name_) \
    case DType::name_: { \
        const ctype* sp = sc.data_ptr<ctype>(); \
        ctype* dp = out.data_ptr<ctype>(); \
        ctype ov = static_cast<ctype>(o), av = static_cast<ctype>(al); \
        parallel_for(0, n, kOpsArithGrain, [&](int64_t b, int64_t e) { \
            for (int64_t i = b; i < e; ++i) dp[i] = static_cast<ctype>(ov - av * sp[i]); \
        }); \
        break; \
    }
    switch (dt) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_RS_CASE)
        default: TP_THROW(TypeError, "rsub: unsupported dtype");
    }
#undef TP_RS_CASE
    return out;
}

Tensor rsub_tensor_cpu(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    // other - alpha * self: the same arithmetic as sub with the operands
    // exchanged, so alpha still scales the subtrahend.
    return binary_same_kernel<true>(self, other,
        [alpha](auto s, auto o) {
            using T = decltype(o);
            if constexpr (is_complex_type_v<T> || std::is_floating_point_v<T>) {
                return o - s * alpha.to<T>();
            } else {
                return static_cast<T>(o - s * alpha.to<double>());
            }
        }, "rsub");
}

static Tensor true_divide_core(const Tensor& a, const Tensor& b) {
    // Integral inputs promote to the default float type.
    // A complex operand keeps its own width instead -- the float loop only
    // addresses real buffers, so it would drop the imaginary halves.
    if (isComplexType(a.dtype()) || isComplexType(b.dtype())) {
        return binary_same_kernel<true>(a, b,
            [](auto x, auto y) { return x / y; }, "true_divide");
    }
    return binary_float_kernel(a, b, [](double x, double y) { return x / y; }, "true_divide");
}
Tensor true_divide_tensor_cpu(const Tensor& self, const Tensor& other) { return true_divide_core(self, other); }
Tensor true_divide_scalar_cpu(const Tensor& self, const Scalar& other) {
    // A Float32 stand-in would widen Half/BFloat16 inputs; the weak-scalar
    // rule keeps the tensor dtype unless the scalar itself is floating.
    return true_divide_core(
        self, Tensor::full({}, other, scalar_promote(self.dtype(), other), self.device()));
}
Tensor divide_tensor_cpu(const Tensor& self, const Tensor& other) { return true_divide_core(self, other); }
Tensor divide_scalar_cpu(const Tensor& self, const Scalar& other) { return true_divide_scalar_cpu(self, other); }

template <vecbinary::BOp op, typename F>
static Tensor fmod_like_pair_kernel(const Tensor& a, const Tensor& b, F f,
                                    const char* name);

Tensor remainder_tensor_cpu(const Tensor& self, const Tensor& other) {
    // Python modulo: sign follows the divisor
    // A one-element divisor keeps it in a register and answers in one sweep;
    // the vector lane loop would otherwise call libm fmod per element.  The
    // scalar arrives as a 0-dim float64 tensor even for a float32 self, so
    // the divisor is read as double and applied in self's arithmetic.
    // The one-element divisor is read directly, so it has to be a float of a
    // width the answer keeps: a wider divisor would promote the result, and a
    // narrower one would be read through the wrong pointer.
    if (other.numel() == 1 && self.is_contiguous() && self.device().is_cpu() &&
        (self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        (other.dtype() == DType::Float32 || other.dtype() == DType::Float64) &&
        promoteTypes(self.dtype(), other.dtype()) == self.dtype()) {
        const int64_t n = self.numel();
        const double yd = other.dtype() == DType::Float64
                              ? other.data_ptr<double>()[0]
                              : static_cast<double>(other.data_ptr<float>()[0]);
        Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                                   self.dtype(), self.device());
        if (self.dtype() == DType::Float32) {
            const float* sp = self.data_ptr<float>();
            float* dp = out.data_ptr<float>();
            const float y = static_cast<float>(yd);
            for (int64_t i = 0; i < n; ++i) {
                const float x = sp[i];
                const float q = std::trunc(x / y);
                float r = x - q * y;
                const bool fix = r != 0.0f && ((r < 0.0f) != (y < 0.0f));
                dp[i] = fix ? r + y : r;
            }
        } else {
            const double* sp = self.data_ptr<double>();
            double* dp = out.data_ptr<double>();
            const double y = yd;
            for (int64_t i = 0; i < n; ++i) {
                const double x = sp[i];
                const double q = std::trunc(x / y);
                double r = x - q * y;
                const bool fix = r != 0.0 && ((r < 0.0) != (y < 0.0));
                dp[i] = fix ? r + y : r;
            }
        }
        return out;
    }
    return fmod_like_pair_kernel<vecbinary::BOp::Remainder>(self, other,
        [](auto x, auto y) {
            using T = decltype(x);
            if constexpr (std::is_integral_v<T>) {
                // The hardware modulo traps on a zero divisor; refuse the
                // lane instead of letting the process die on the signal.
                if (y == T(0)) TP_THROW(RuntimeError, "ZeroDivisionError");
                auto r = x % y;
                if (r != T(0) && ((r < 0) != (y < 0))) r = static_cast<T>(r + y);
                return static_cast<T>(r);
            } else {
                // Float/Half/BFloat16 route through fmod on double opmath.
                double xf = static_cast<double>(x), yf = static_cast<double>(y);
                double r = std::fmod(xf, yf);
                if (r != 0.0 && ((r < 0.0) != (yf < 0.0))) r += yf;
                return static_cast<T>(r);
            }
        }, "remainder");
}
// One sweep of the Python-modulo form against a single divisor held in a
// register.  The quotient comes from a lane division, the sign fix from a
// lane select; the target attribute is what makes the compiler keep the
// lane loop, since the translation unit compiles without the ISA.  Both
// the attribute and the lane names belong to the x86 GNU toolchains, so
// every other toolchain takes the generic walk below.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma"), noinline))
static void remainder_f32_sweep(const float* sp, float* dp, float y,
                                int64_t n) {
    int64_t i = 0;
    const __m256 vy = _mm256_set1_ps(y);
    const __m256 vzero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(sp + i);
        const __m256 q = _mm256_round_ps(_mm256_div_ps(x, vy),
                                         _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        const __m256 r = _mm256_fnmadd_ps(q, vy, x);
        // Python modulo fixes the sign toward the divisor, but only where
        // the remainder is nonzero; a zero lane keeps itself.  Both compare
        // masks are all-ones patterns, so XOR is a logical difference.
        const __m256 fixed = _mm256_add_ps(r, vy);
        const __m256 mask_zero = _mm256_cmp_ps(r, vzero, _CMP_EQ_OQ);
        const __m256 mask_neg_r = _mm256_cmp_ps(r, vzero, _CMP_LT_OQ);
        const __m256 mask_neg_y = _mm256_cmp_ps(vy, vzero, _CMP_LT_OQ);
        const __m256 mask_sign_differ =
            _mm256_xor_ps(mask_neg_r, mask_neg_y);
        const __m256 mask_apply =
            _mm256_andnot_ps(mask_zero, mask_sign_differ);
        _mm256_storeu_ps(dp + i, _mm256_blendv_ps(r, fixed, mask_apply));
    }
    for (; i < n; ++i) {
        const float x = sp[i];
        float r = x - std::trunc(x / y) * y;
        if (r != 0.0f && ((r < 0.0f) != (y < 0.0f))) r += y;
        dp[i] = r;
    }
}
#endif  // __x86_64__ && (__GNUC__ || __clang__)

Tensor remainder_scalar_cpu(const Tensor& self, const Scalar& other) {
    // Python scalars keep the tensor's dtype on floating-point tensors, so a
    // contiguous CPU float buffer answers in one sweep with the divisor in a
    // register — no promotion, no materialized broadcast tensor.
    const bool float_tensor =
        self.is_contiguous() && self.device().is_cpu() &&
        (self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        (other.isFloatingPoint() || other.isIntegral());
    const DType dt = float_tensor ? self.dtype() : scalar_promote(self.dtype(), other);
    // Scalar fast path: the divisor sits in a register, so one sweep answers
    // without materializing a full broadcast tensor and re-reading it.
    if (self.device().is_cpu() && dt == self.dtype() && self.is_contiguous()) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (self.dtype() == DType::Float32) {
            Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                                       self.dtype(), self.device());
            remainder_f32_sweep(self.data_ptr<float>(), out.data_ptr<float>(),
                                other.to<float>(), self.numel());
            return out;
        }
#endif
        if (self.dtype() == DType::Float64) {
            Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                                       self.dtype(), self.device());
            const double* sp = self.data_ptr<double>();
            double* dp = out.data_ptr<double>();
            const double y = other.to<double>();
            for (int64_t i = 0; i < self.numel(); ++i) {
                double r = sp[i] - std::trunc(sp[i] / y) * y;
                if (r != 0.0 && ((r < 0.0) != (y < 0.0))) r += y;
                dp[i] = r;
            }
            return out;
        }
    }
    return remainder_tensor_cpu(self.to(dt), Tensor::full({}, other, dt, self.device()));
}

Tensor remainder_scalar_tensor_cpu(const Scalar& self, const Tensor& other) {
    const DType dt = scalar_promote(other.dtype(), self);
    return remainder_tensor_cpu(Tensor::full({}, self, dt, other.device()), other.to(dt));
}

// One sweep of the C-fmod form against a per-lane divisor: the sign follows
// the dividend, so the trunc quotient alone answers every lane.  The target
// attribute is what keeps the lane loop; the translation unit compiles
// without the ISA.
// One sweep of the C-fmod form against a per-lane divisor: the sign follows
// the dividend, so the trunc quotient alone answers every lane.  A tiny
// divisor makes the quotient huge and the f32 subtraction x - q*y
// catastrophically cancels, so the arithmetic runs in f64 lanes -- f32
// inputs are exact there and the remainder survives to f32 rounding.  The
// target attribute is what keeps the lane loop; the translation unit
// compiles without the ISA.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma"), noinline))
static void fmod_f32_sweep(const float* sp, const float* yp, float* dp,
                           int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        // The f32 quotient feeds an exact fused fix-up in the same width:
        // a double-precision detour here doubles the divisions and adds
        // two conversions for nothing.
        const __m256 x = _mm256_loadu_ps(sp + i);
        const __m256 y = _mm256_loadu_ps(yp + i);
        const __m256 q = _mm256_round_ps(_mm256_div_ps(x, y),
                                         _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        _mm256_storeu_ps(dp + i, _mm256_fnmadd_ps(q, y, x));
    }
    for (; i < n; ++i) {
        dp[i] = sp[i] - __builtin_truncf(sp[i] / yp[i]) * yp[i];
    }
}
#endif  // __x86_64__ && (__GNUC__ || __clang__)

// The scalar-divisor form of the sweep: a size-1 divisor tensor falls out of
// the pair requirement above into a per-element libm fmod, so the constant
// divisor rides in a register and the lane walk answers directly.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma"), noinline))
static void fmod_f32_sweep_scalar(const float* sp, float y, float* dp,
                                  int64_t n) {
    int64_t i = 0;
    const __m256 vy = _mm256_set1_ps(y);
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(sp + i);
        const __m256 q = _mm256_round_ps(_mm256_div_ps(x, vy),
                                         _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        _mm256_storeu_ps(dp + i, _mm256_fnmadd_ps(q, vy, x));
    }
    for (; i < n; ++i) {
        dp[i] = sp[i] - __builtin_truncf(sp[i] / y) * y;
    }
}
#endif  // __x86_64__ && (__GNUC__ || __clang__)

Tensor fmod_tensor_cpu(const Tensor& self, const Tensor& other) {
    // Contiguous float pairs answer in one lane-division sweep; the pair
    // kernel falls back to libm fmod per element.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    // The divisor lanes are read as float below, so only a float32 divisor
    // may take the lane walk; a wider or narrower one would be reinterpreted.
    if (self.dtype() == DType::Float32 && self.is_contiguous() &&
        other.dtype() == DType::Float32 && other.is_contiguous()) {
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                                      self.dtype(), self.device());
        if (other.numel() == 1) {
            // The scalar-divisor form: a size-1 divisor otherwise drops into
            // the per-element libm fallback.
            fmod_f32_sweep_scalar(self.data_ptr<float>(), other.data_ptr<float>()[0],
                                  result.data_ptr<float>(), self.numel());
            return result;
        }
        if (self.numel() == other.numel()) {
            Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                                          self.dtype(), self.device());
            fmod_f32_sweep(self.data_ptr<float>(), other.data_ptr<float>(),
                           result.data_ptr<float>(), self.numel());
            return result;
        }
    }
#endif  // __x86_64__ && (__GNUC__ || __clang__)
    // C fmod: sign follows the dividend
    return fmod_like_pair_kernel<vecbinary::BOp::Fmod>(self, other,
        [](auto x, auto y) -> decltype(x) {
            if constexpr (std::is_integral_v<decltype(x)>) {
                // Same hard trap as the modulo above: a zero divisor has to
                // surface as an error rather than as a process signal.
                if (y == decltype(x)(0))
                    TP_THROW(RuntimeError, "ZeroDivisionError");
                return static_cast<decltype(x)>(x % y);
            }
            else
                // Covers float/double/Half/BFloat16 via double opmath.
                return static_cast<decltype(x)>(std::fmod(static_cast<double>(x),
                                                          static_cast<double>(y)));
        }, "fmod");
}
Tensor fmod_scalar_cpu(const Tensor& self, const Scalar& other) {
    const DType dt = scalar_promote(self.dtype(), other);
    return fmod_tensor_cpu(self.to(dt), Tensor::full({}, other, dt, self.device()));
}

Tensor subtract_tensor_cpu(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    // alpha == 1 is by far the common call, and the scaled form costs a
    // Scalar conversion per element, so it keeps its own loop.
    if (!alpha.isComplex() && alpha.toDouble() == 1.0) {
        return binary_same_kernel<true>(self, other,
            [](auto x, auto y) { return x - y; }, "subtract");
    }
    return binary_same_kernel<true>(self, other,
        [alpha](auto x, auto y) {
            using T = decltype(x);
            if constexpr (is_complex_type_v<T> || std::is_floating_point_v<T>) {
                return x - y * alpha.to<T>();
            } else {
                return static_cast<T>(x - y * alpha.to<double>());
            }
        }, "subtract");
}
Tensor subtract_scalar_cpu(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    DType dt = scalar_promote(self.dtype(), other);
    return subtract_tensor_cpu(self.to(dt),
                               Tensor::full({}, other, dt, self.device()), alpha);
}
Tensor multiply_tensor_cpu(const Tensor& self, const Tensor& other) {
    return binary_same_kernel<true>(self, other, [](auto x, auto y) { return x * y; }, "multiply");
}
Tensor multiply_scalar_cpu(const Tensor& self, const Scalar& other) {
    if (isComplexType(self.dtype()) || other.isComplex()) {
        DType dt;
        if (isComplexType(self.dtype())) {
            dt = other.isComplex() ? promoteTypes(self.dtype(), other.dtype())
                                   : self.dtype();
        } else {
            // weak-scalar rule: int tensors go to complex64; float tensors
            // widen through their own complex width
            const DType complex_dtype = isFloatingType(self.dtype())
                ? toComplexType(self.dtype())
                : DType::ComplexFloat;
            if (complex_dtype == DType::Undefined) {
                TP_THROW(TypeError, "Cannot promote ", toString(self.dtype()),
                         " with a complex dtype");
            }
            dt = promoteTypes(complex_dtype, other.dtype());
        }
        return complex_unary_op_kernel(self.to(dt), [other](auto x) {
            return x * other.to<std::decay_t<decltype(x)>>();
        });
    }
    return dtype_unary_kernel(self, [other](auto x) {
        return static_cast<decltype(x)>(x * other.to<double>());
    }, "multiply");
}
// ---------------------------------------------------------------------------
// Division with an explicit rounding mode
// ---------------------------------------------------------------------------
namespace {

enum class DivRounding { kTrue, kTrunc, kFloor };

DivRounding parse_div_rounding(const std::optional<std::string>& mode) {
    if (!mode.has_value()) return DivRounding::kTrue;
    if (*mode == "trunc") return DivRounding::kTrunc;
    if (*mode == "floor") return DivRounding::kFloor;
    TP_THROW(RuntimeError,
             std::string("div expected rounding_mode to be one of None, 'trunc' "
                         "or 'floor' but found '") + *mode + "'");
}

// The hardware quotient truncates toward zero, so a remainder whose sign
// disagrees with the divisor sits one step above the floor.
template <typename T>
inline T int_floor_div(T x, T y) {
    T q = static_cast<T>(x / y);
    T r = static_cast<T>(x - q * y);
    if (r != T(0) && ((r < T(0)) != (y < T(0)))) q = static_cast<T>(q - T(1));
    return q;
}

// The quotient rounded once per element, held by both the form that allocates
// its answer and the form that is handed one.
struct DivRoundedPair {
    bool floor_mode;

    template <typename T>
    inline T operator()(T x, T y) const {
        if constexpr (std::is_integral_v<T>) {
            if (y == T(0)) TP_THROW(RuntimeError, "ZeroDivisionError");
            return floor_mode ? int_floor_div<T>(x, y) : static_cast<T>(x / y);
        } else {
            // Half/BFloat16 round through Float32, the width their arithmetic
            // is defined at; float and double keep their own.
            using C = std::conditional_t<std::is_same_v<T, double>, double, float>;
            const C xc = static_cast<C>(x);
            const C yc = static_cast<C>(y);
            return static_cast<T>(floor_mode
                                      ? vecbinary::floor_div_value(xc, yc)
                                      : std::trunc(xc / yc));
        }
    }
};

// One sweep of the rounded division for float32 pairs.  The lane formula
// replicates floor_div_value exactly -- fmod correction toward the divisor's
// sign, then a floor with a round-half-up nudge -- running in f64 lanes so
// f32 inputs stay exact and the per-lane branches become lane selects.  The
// target attribute is what keeps the lane loop; the translation unit
// compiles without the ISA.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma"), noinline))
static void floor_div_f32_sweep(const float* ap, const float* bp,
                                float* dp, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256d a0 = _mm256_cvtps_pd(_mm_loadu_ps(ap + i));
        const __m256d a1 = _mm256_cvtps_pd(_mm_loadu_ps(ap + i + 4));
        const __m256d b0 = _mm256_cvtps_pd(_mm_loadu_ps(bp + i));
        const __m256d b1 = _mm256_cvtps_pd(_mm_loadu_ps(bp + i + 4));
        // mod = a - trunc(a/b) * b, the f64-safe C fmod for exact f32 input.
        const __m256d q0 = _mm256_round_pd(_mm256_div_pd(a0, b0),
                                           _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        const __m256d q1 = _mm256_round_pd(_mm256_div_pd(a1, b1),
                                           _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        const __m256d mod0 = _mm256_fnmadd_pd(q0, b0, a0);
        const __m256d mod1 = _mm256_fnmadd_pd(q1, b1, a1);
        // div = (a - mod) / b, nudged toward the divisor's sign.
        __m256d div0 = _mm256_div_pd(_mm256_sub_pd(a0, mod0), b0);
        __m256d div1 = _mm256_div_pd(_mm256_sub_pd(a1, mod1), b1);
        const __m256d zero = _mm256_setzero_pd();
        const __m256d one = _mm256_set1_pd(1.0);
        const __m256d half = _mm256_set1_pd(0.5);
        // mod != 0 and sign(mod) != sign(b): div -= 1.  The product mod*b
        // is negative exactly when the signs differ.
        const __m256d mod_nz = _mm256_cmp_pd(mod0, zero, _CMP_NEQ_OQ);
        const __m256d sign_fix0 = _mm256_and_pd(
            mod_nz, _mm256_cmp_pd(_mm256_mul_pd(mod0, b0), zero, _CMP_LT_OQ));
        div0 = _mm256_blendv_pd(div0, _mm256_sub_pd(div0, one), sign_fix0);
        const __m256d mod_nz1 = _mm256_cmp_pd(mod1, zero, _CMP_NEQ_OQ);
        const __m256d sign_fix1 = _mm256_and_pd(
            mod_nz1, _mm256_cmp_pd(_mm256_mul_pd(mod1, b1), zero, _CMP_LT_OQ));
        div1 = _mm256_blendv_pd(div1, _mm256_sub_pd(div1, one), sign_fix1);
        // fd = floor(div); if div - fd > 0.5, fd += 1 (round half up).
        __m256d fd0 = _mm256_round_pd(div0, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        __m256d fd1 = _mm256_round_pd(div1, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        fd0 = _mm256_blendv_pd(fd0, _mm256_add_pd(fd0, one),
                               _mm256_cmp_pd(_mm256_sub_pd(div0, fd0), half,
                                             _CMP_GT_OQ));
        fd1 = _mm256_blendv_pd(fd1, _mm256_add_pd(fd1, one),
                               _mm256_cmp_pd(_mm256_sub_pd(div1, fd1), half,
                                             _CMP_GT_OQ));
        // div == 0 keeps the sign of a / b: the zero already carries it.
        fd0 = _mm256_blendv_pd(fd0, _mm256_and_pd(fd0, _mm256_set1_pd(-0.0)),
                               _mm256_cmp_pd(div0, zero, _CMP_EQ_OQ));
        fd1 = _mm256_blendv_pd(fd1, _mm256_and_pd(fd1, _mm256_set1_pd(-0.0)),
                               _mm256_cmp_pd(div1, zero, _CMP_EQ_OQ));
        _mm_storeu_ps(dp + i, _mm256_cvtpd_ps(fd0));
        _mm_storeu_ps(dp + i + 4, _mm256_cvtpd_ps(fd1));
    }
    for (; i < n; ++i) {
        const float a = ap[i], b = bp[i];
        if (b == 0.0f) { dp[i] = a / b; continue; }
        const float mod = a - __builtin_truncf(a / b) * b;
        float div = (a - mod) / b;
        if (mod != 0.0f && ((b < 0.0f) != (mod < 0.0f))) div -= 1.0f;
        float fd = std::floor(div);
        if (div - fd > 0.5f) fd += 1.0f;
        dp[i] = div != 0.0f ? fd : std::copysign(0.0f, a / b);
    }
}
#endif  // __x86_64__ && (__GNUC__ || __clang__)

Tensor div_rounded_core(const Tensor& a, const Tensor& b, DivRounding rounding) {
    if (rounding == DivRounding::kTrue) return true_divide_core(a, b);
    // Contiguous float32 pairs answer in one AVX2 pass.  The lane formula
    // replicates floor_div_value exactly: the fmod correction, the floor and
    // the round-half-up nudge, all in f64 lanes -- f32 inputs are exact there
    // and the divisor's sign rules flow through the compares.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (rounding == DivRounding::kFloor && a.dtype() == DType::Float32 &&
        b.dtype() == DType::Float32 && a.is_contiguous() && b.is_contiguous() &&
        a.numel() == b.numel()) {
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(a.shape()),
                                      a.dtype(), a.device());
        floor_div_f32_sweep(a.data_ptr<float>(), b.data_ptr<float>(),
                            result.data_ptr<float>(), a.numel());
        return result;
    }
#endif  // __x86_64__ && (__GNUC__ || __clang__)
    // A floating pair of one width, in one shape and packed, is answered a
    // vector at a time; an integral pair keeps the flat map.
    if (pair_vector_takes(a, b)) {
        if (rounding == DivRounding::kFloor) {
            return pair_math_alloc<vecbinary::BOp::FloorDiv>(a, b);
        }
        return pair_math_alloc<vecbinary::BOp::TruncDiv>(a, b);
    }
    // Rounded division stays in the input dtype: an integral pair must come
    // back integral, which the float promotion of true division loses.
    return binary_same_kernel(a, b,
                              DivRoundedPair{rounding == DivRounding::kFloor}, "div");
}

Tensor div_rounded_scalar(const Tensor& self, Scalar other, DivRounding rounding) {
    if (rounding == DivRounding::kTrue) return true_divide_scalar_cpu(self, other);
    const DType dt = scalar_promote(self.dtype(), other);
    return div_rounded_core(self.to(dt), Tensor::full({}, other, dt, self.device()),
                            rounding);
}

}  // namespace

Tensor div_mode_tensor_cpu(const Tensor& self, const Tensor& other,
                           const std::optional<std::string>& rounding_mode) {
    return div_rounded_core(self, other, parse_div_rounding(rounding_mode));
}
Tensor div_mode_scalar_cpu(const Tensor& self, const Scalar& other,
                           const std::optional<std::string>& rounding_mode) {
    return div_rounded_scalar(self, other, parse_div_rounding(rounding_mode));
}
Tensor floor_divide_cpu(const Tensor& self, const Tensor& other) {
    return div_rounded_core(self, other, DivRounding::kFloor);
}
Tensor& floor_divide_out_cpu(const Tensor& self, const Tensor& other, Tensor& out) {
    return binary_same_out_kernel(self, other, out, floor_divide_cpu,
                                  DivRoundedPair{/*floor_mode=*/true});
}
Tensor floor_divide_scalar_cpu(const Tensor& self, const Scalar& other) {
    return div_rounded_scalar(self, other, DivRounding::kFloor);
}

Tensor negative_cpu(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        return complex_unary_op_kernel(self, [](auto x) { return -x; });
    }
    return dtype_unary_kernel(self, [](auto x) { return static_cast<decltype(x)>(-x); }, "negative");
}
// Negation keeps the operand's width, so the loop can write straight into a
// destination held in that width.  Where it cannot -- a complex or quantized
// operand, a cast, a stride the loop would have to follow -- the value comes
// from the allocating kernel and is handed over.
Tensor& negative_out_cpu(const Tensor& self, Tensor& out) {
    return dtype_unary_out_kernel(
        self, out, negative_cpu,
        [](auto x) { return static_cast<decltype(x)>(-x); }, "negative");
}
Tensor positive_cpu(const Tensor& self) {
    // Unary plus is the identity.  A bool operand has no arithmetic sign, so
    // the operator is refused for it; otherwise a view of the same storage is
    // the whole answer and no element move happens.
    if (self.dtype() == DType::Bool) {
        TP_THROW(NotImplementedError,
                 "positive(): the unary plus operator is not defined for bool");
    }
    // Nothing changes, so the operand answers itself.  A tensor that carries
    // a gradient gets its own handle instead: the autograd layer above tags
    // the result with this operation's history, and writing that onto the
    // operand would rewrite its graph in place.
    if (self.requires_grad()) {
        return Tensor(make_intrusive<TensorImpl>(*self.unsafeGetTensorImpl()));
    }
    return self;
}

// ===========================================================================
// Comparisons / logic
// ===========================================================================

Tensor greater_cpu(const Tensor& a, const Tensor& b) {
    return binary_bool_kernel(a, b, [](auto x, auto y) { return x > y; }, "greater");
}
Tensor greater_equal_cpu(const Tensor& a, const Tensor& b) {
    return binary_bool_kernel(a, b, [](auto x, auto y) { return x >= y; }, "greater_equal");
}
Tensor less_cpu(const Tensor& a, const Tensor& b) {
    return binary_bool_kernel(a, b, [](auto x, auto y) { return x < y; }, "less");
}
Tensor less_equal_cpu(const Tensor& a, const Tensor& b) {
    return binary_bool_kernel(a, b, [](auto x, auto y) { return x <= y; }, "less_equal");
}
Tensor not_equal_cpu(const Tensor& a, const Tensor& b) {
    return binary_bool_kernel(a, b, [](auto x, auto y) { return x != y; }, "not_equal");
}
Tensor signbit_cpu(const Tensor& self) {
    return bool_unary_kernel(self, SignbitPredicate{}, "signbit");
}
Tensor& signbit_out_cpu(const Tensor& self, Tensor& out) {
    return bool_unary_out_kernel(self, out, signbit_cpu, SignbitPredicate{}, "signbit");
}
Tensor logical_not_cpu(const Tensor& self) {
    return logical_unary_kernel(self, LogicalNotPredicate{}, "logical_not");
}
Tensor& logical_not_out_cpu(const Tensor& self, Tensor& out) {
    return logical_unary_out_kernel(self, out, logical_not_cpu,
                                    LogicalNotPredicate{}, "logical_not");
}
Tensor logical_and_cpu(const Tensor& a, const Tensor& b) {
    return logical_binary_kernel<LogicalBinOp::And>(a, b, LogicalAndPredicate{}, "logical_and");
}
Tensor& logical_and_out_cpu(const Tensor& a, const Tensor& b, Tensor& out) {
    return logical_binary_out_kernel<LogicalBinOp::And>(a, b, out, logical_and_cpu,
                                     LogicalAndPredicate{}, "logical_and");
}
Tensor logical_or_cpu(const Tensor& a, const Tensor& b) {
    return logical_binary_kernel<LogicalBinOp::Or>(a, b, LogicalOrPredicate{}, "logical_or");
}
Tensor& logical_or_out_cpu(const Tensor& a, const Tensor& b, Tensor& out) {
    return logical_binary_out_kernel<LogicalBinOp::Or>(a, b, out, logical_or_cpu,
                                     LogicalOrPredicate{}, "logical_or");
}
Tensor logical_xor_cpu(const Tensor& a, const Tensor& b) {
    return logical_binary_kernel<LogicalBinOp::Xor>(a, b, LogicalXorPredicate{}, "logical_xor");
}
Tensor& logical_xor_out_cpu(const Tensor& a, const Tensor& b, Tensor& out) {
    return logical_binary_out_kernel<LogicalBinOp::Xor>(a, b, out, logical_xor_cpu,
                                     LogicalXorPredicate{}, "logical_xor");
}
enum class FloatPred { IsInf, IsNan, IsFinite };

static inline Tensor run_unary_f32_direct_ops(const Tensor& self, vecunary::VOp op,
                                              vecunary::VParams prm = {}) {
    Tensor out = alloc_contiguous_cpu_ops(self, DType::Float32);
    const int64_t n = self.numel();
    if (n == 0) return out;
    const float* s = self.data_ptr<float>();
    float* d = out.data_ptr<float>();
    if (n <= GRAIN_SIZE) {
        vecunary::run_f32(op, prm, s, d, 0, n);
    } else {
        parallel_for(0, n, 2048, [&](int64_t beg, int64_t end) {
            vecunary::run_f32(op, prm, s, d, beg, end);
        });
    }
    return out;
}

template <FloatPred P>
static inline uint8_t float_pred_scalar_f32(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    u &= 0x7fffffffu;
    if constexpr (P == FloatPred::IsInf) return static_cast<uint8_t>(u == 0x7f800000u);
    else if constexpr (P == FloatPred::IsNan) return static_cast<uint8_t>(u > 0x7f800000u);
    else return static_cast<uint8_t>(u < 0x7f800000u);
}

template <FloatPred P>
static inline uint8_t float_pred_scalar_f64(double x) {
    uint64_t u;
    std::memcpy(&u, &x, sizeof(u));
    u &= 0x7fffffffffffffffULL;
    if constexpr (P == FloatPred::IsInf) return static_cast<uint8_t>(u == 0x7ff0000000000000ULL);
    else if constexpr (P == FloatPred::IsNan) return static_cast<uint8_t>(u > 0x7ff0000000000000ULL);
    else return static_cast<uint8_t>(u < 0x7ff0000000000000ULL);
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
template <FloatPred P>
__attribute__((target("avx512f,avx512bw,avx512vl"), noinline))
static void float_pred_f32_avx512(const float* __restrict s, uint8_t* __restrict d, int64_t n) {
    const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
    const __m512i exp_mask = _mm512_set1_epi32(0x7f800000);
    const __m512i ones64 = _mm512_set1_epi8(1);
    const __m128i ones16 = _mm_set1_epi8(1);
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512i a0 = _mm512_and_epi32(_mm512_loadu_si512(s + i),      abs_mask);
        const __m512i a1 = _mm512_and_epi32(_mm512_loadu_si512(s + i + 16), abs_mask);
        const __m512i a2 = _mm512_and_epi32(_mm512_loadu_si512(s + i + 32), abs_mask);
        const __m512i a3 = _mm512_and_epi32(_mm512_loadu_si512(s + i + 48), abs_mask);
        __mmask16 m0, m1, m2, m3;
        if constexpr (P == FloatPred::IsInf) {
            m0 = _mm512_cmpeq_epi32_mask(a0, exp_mask);
            m1 = _mm512_cmpeq_epi32_mask(a1, exp_mask);
            m2 = _mm512_cmpeq_epi32_mask(a2, exp_mask);
            m3 = _mm512_cmpeq_epi32_mask(a3, exp_mask);
        } else if constexpr (P == FloatPred::IsNan) {
            m0 = _mm512_cmpgt_epi32_mask(a0, exp_mask);
            m1 = _mm512_cmpgt_epi32_mask(a1, exp_mask);
            m2 = _mm512_cmpgt_epi32_mask(a2, exp_mask);
            m3 = _mm512_cmpgt_epi32_mask(a3, exp_mask);
        } else {
            m0 = _mm512_cmplt_epi32_mask(a0, exp_mask);
            m1 = _mm512_cmplt_epi32_mask(a1, exp_mask);
            m2 = _mm512_cmplt_epi32_mask(a2, exp_mask);
            m3 = _mm512_cmplt_epi32_mask(a3, exp_mask);
        }
        const __mmask64 m64 =
            static_cast<uint64_t>(m0) |
            (static_cast<uint64_t>(m1) << 16) |
            (static_cast<uint64_t>(m2) << 32) |
            (static_cast<uint64_t>(m3) << 48);
        _mm512_storeu_si512(d + i, _mm512_maskz_mov_epi8(m64, ones64));
    }
    for (; i + 16 <= n; i += 16) {
        const __m512i a = _mm512_and_epi32(_mm512_loadu_si512(s + i), abs_mask);
        __mmask16 m;
        if constexpr (P == FloatPred::IsInf) m = _mm512_cmpeq_epi32_mask(a, exp_mask);
        else if constexpr (P == FloatPred::IsNan) m = _mm512_cmpgt_epi32_mask(a, exp_mask);
        else m = _mm512_cmplt_epi32_mask(a, exp_mask);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i), _mm_maskz_mov_epi8(m, ones16));
    }
    for (; i < n; ++i) d[i] = float_pred_scalar_f32<P>(s[i]);
}

template <FloatPred P>
__attribute__((target("avx2"), noinline))
static void float_pred_f32_avx2(const float* __restrict s, uint8_t* __restrict d, int64_t n) {
    const __m256i abs_mask = _mm256_set1_epi32(0x7fffffff);
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    const __m256i ones = _mm256_set1_epi8(1);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i a0 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i)),      abs_mask);
        const __m256i a1 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 8)),  abs_mask);
        const __m256i a2 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 16)), abs_mask);
        const __m256i a3 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 24)), abs_mask);
        __m256i c0, c1, c2, c3;
        if constexpr (P == FloatPred::IsInf) {
            c0 = _mm256_cmpeq_epi32(a0, exp_mask);
            c1 = _mm256_cmpeq_epi32(a1, exp_mask);
            c2 = _mm256_cmpeq_epi32(a2, exp_mask);
            c3 = _mm256_cmpeq_epi32(a3, exp_mask);
        } else if constexpr (P == FloatPred::IsNan) {
            c0 = _mm256_cmpgt_epi32(a0, exp_mask);
            c1 = _mm256_cmpgt_epi32(a1, exp_mask);
            c2 = _mm256_cmpgt_epi32(a2, exp_mask);
            c3 = _mm256_cmpgt_epi32(a3, exp_mask);
        } else {
            c0 = _mm256_cmpgt_epi32(exp_mask, a0);
            c1 = _mm256_cmpgt_epi32(exp_mask, a1);
            c2 = _mm256_cmpgt_epi32(exp_mask, a2);
            c3 = _mm256_cmpgt_epi32(exp_mask, a3);
        }
        const __m256i p01 = _mm256_packs_epi32(c0, c1);
        const __m256i p23 = _mm256_packs_epi32(c2, c3);
        const __m256i packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i), _mm256_and_si256(packed, ones));
    }
    for (; i < n; ++i) d[i] = float_pred_scalar_f32<P>(s[i]);
}

template <FloatPred P>
__attribute__((target("avx512f,avx512bw,avx512vl"), noinline))
static void float_pred_f64_avx512(const double* __restrict s, uint8_t* __restrict d, int64_t n) {
    const __m512i abs_mask = _mm512_set1_epi64(0x7fffffffffffffffLL);
    const __m512i exp_mask = _mm512_set1_epi64(0x7ff0000000000000LL);
    const __m128i ones16 = _mm_set1_epi8(1);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512i a0 = _mm512_and_epi64(_mm512_loadu_si512(s + i),     abs_mask);
        const __m512i a1 = _mm512_and_epi64(_mm512_loadu_si512(s + i + 8), abs_mask);
        __mmask8 m0, m1;
        if constexpr (P == FloatPred::IsInf) {
            m0 = _mm512_cmpeq_epi64_mask(a0, exp_mask);
            m1 = _mm512_cmpeq_epi64_mask(a1, exp_mask);
        } else if constexpr (P == FloatPred::IsNan) {
            m0 = _mm512_cmpgt_epi64_mask(a0, exp_mask);
            m1 = _mm512_cmpgt_epi64_mask(a1, exp_mask);
        } else {
            m0 = _mm512_cmplt_epi64_mask(a0, exp_mask);
            m1 = _mm512_cmplt_epi64_mask(a1, exp_mask);
        }
        const __mmask16 m16 = static_cast<__mmask16>(static_cast<uint16_t>(m0) | (static_cast<uint16_t>(m1) << 8));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i), _mm_maskz_mov_epi8(m16, ones16));
    }
    for (; i < n; ++i) d[i] = float_pred_scalar_f64<P>(s[i]);
}

template <FloatPred P>
__attribute__((target("avx2"), noinline))
static void float_pred_f64_avx2(const double* __restrict s, uint8_t* __restrict d, int64_t n) {
    const __m256i abs_mask = _mm256_set1_epi64x(0x7fffffffffffffffLL);
    const __m256i exp_mask = _mm256_set1_epi64x(0x7ff0000000000000LL);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256i a0 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i)),     abs_mask);
        const __m256i a1 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 4)), abs_mask);
        __m256i c0, c1;
        if constexpr (P == FloatPred::IsInf) {
            c0 = _mm256_cmpeq_epi64(a0, exp_mask);
            c1 = _mm256_cmpeq_epi64(a1, exp_mask);
        } else if constexpr (P == FloatPred::IsNan) {
            c0 = _mm256_cmpgt_epi64(a0, exp_mask);
            c1 = _mm256_cmpgt_epi64(a1, exp_mask);
        } else {
            c0 = _mm256_cmpgt_epi64(exp_mask, a0);
            c1 = _mm256_cmpgt_epi64(exp_mask, a1);
        }
        const uint32_t m = static_cast<uint32_t>(_mm256_movemask_pd(_mm256_castsi256_pd(c0))) |
                           (static_cast<uint32_t>(_mm256_movemask_pd(_mm256_castsi256_pd(c1))) << 4);
        uint64_t bytes = 0;
        for (int k = 0; k < 8; ++k) {
            bytes |= static_cast<uint64_t>((m >> k) & 1u) << (k * 8);
        }
        std::memcpy(d + i, &bytes, sizeof(bytes));
    }
    for (; i < n; ++i) d[i] = float_pred_scalar_f64<P>(s[i]);
}
#elif defined(__aarch64__)
template <FloatPred P>
__attribute__((noinline))
static void float_pred_f32_neon(const float* __restrict s, uint8_t* __restrict d, int64_t n) {
    const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    const uint32x4_t exp_mask = vdupq_n_u32(0x7f800000u);
    const uint8x16_t ones16 = vdupq_n_u8(1);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const uint32x4_t a0 = vbicq_u32(vreinterpretq_u32_f32(vld1q_f32(s + i)),      sign_mask);
        const uint32x4_t a1 = vbicq_u32(vreinterpretq_u32_f32(vld1q_f32(s + i + 4)),  sign_mask);
        const uint32x4_t a2 = vbicq_u32(vreinterpretq_u32_f32(vld1q_f32(s + i + 8)),  sign_mask);
        const uint32x4_t a3 = vbicq_u32(vreinterpretq_u32_f32(vld1q_f32(s + i + 12)), sign_mask);
        uint32x4_t c0, c1, c2, c3;
        if constexpr (P == FloatPred::IsInf) {
            c0 = vceqq_u32(a0, exp_mask);
            c1 = vceqq_u32(a1, exp_mask);
            c2 = vceqq_u32(a2, exp_mask);
            c3 = vceqq_u32(a3, exp_mask);
        } else if constexpr (P == FloatPred::IsNan) {
            c0 = vcgtq_u32(a0, exp_mask);
            c1 = vcgtq_u32(a1, exp_mask);
            c2 = vcgtq_u32(a2, exp_mask);
            c3 = vcgtq_u32(a3, exp_mask);
        } else {
            c0 = vcltq_u32(a0, exp_mask);
            c1 = vcltq_u32(a1, exp_mask);
            c2 = vcltq_u32(a2, exp_mask);
            c3 = vcltq_u32(a3, exp_mask);
        }
        const uint16x8_t p01 = vcombine_u16(vmovn_u32(c0), vmovn_u32(c1));
        const uint16x8_t p23 = vcombine_u16(vmovn_u32(c2), vmovn_u32(c3));
        const uint8x16_t b = vandq_u8(vcombine_u8(vmovn_u16(p01), vmovn_u16(p23)), ones16);
        vst1q_u8(d + i, b);
    }
    for (; i < n; ++i) d[i] = float_pred_scalar_f32<P>(s[i]);
}

template <FloatPred P>
__attribute__((noinline))
static void float_pred_f64_neon(const double* __restrict s, uint8_t* __restrict d, int64_t n) {
    const uint64x2_t sign_mask = vdupq_n_u64(0x8000000000000000ULL);
    const uint64x2_t exp_mask = vdupq_n_u64(0x7ff0000000000000ULL);
    const uint8x8_t ones8 = vdup_n_u8(1);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint64x2_t a0 = vbicq_u64(vreinterpretq_u64_f64(vld1q_f64(s + i)),     sign_mask);
        const uint64x2_t a1 = vbicq_u64(vreinterpretq_u64_f64(vld1q_f64(s + i + 2)), sign_mask);
        const uint64x2_t a2 = vbicq_u64(vreinterpretq_u64_f64(vld1q_f64(s + i + 4)), sign_mask);
        const uint64x2_t a3 = vbicq_u64(vreinterpretq_u64_f64(vld1q_f64(s + i + 6)), sign_mask);
        uint64x2_t c0, c1, c2, c3;
        if constexpr (P == FloatPred::IsInf) {
            c0 = vceqq_u64(a0, exp_mask);
            c1 = vceqq_u64(a1, exp_mask);
            c2 = vceqq_u64(a2, exp_mask);
            c3 = vceqq_u64(a3, exp_mask);
        } else if constexpr (P == FloatPred::IsNan) {
            c0 = vcgtq_u64(a0, exp_mask);
            c1 = vcgtq_u64(a1, exp_mask);
            c2 = vcgtq_u64(a2, exp_mask);
            c3 = vcgtq_u64(a3, exp_mask);
        } else {
            c0 = vcltq_u64(a0, exp_mask);
            c1 = vcltq_u64(a1, exp_mask);
            c2 = vcltq_u64(a2, exp_mask);
            c3 = vcltq_u64(a3, exp_mask);
        }
        const uint32x4_t p01 = vcombine_u32(vmovn_u64(c0), vmovn_u64(c1));
        const uint32x4_t p23 = vcombine_u32(vmovn_u64(c2), vmovn_u64(c3));
        const uint16x8_t q0123 = vcombine_u16(vmovn_u32(p01), vmovn_u32(p23));
        vst1_u8(d + i, vand_u8(vmovn_u16(q0123), ones8));
    }
    for (; i < n; ++i) d[i] = float_pred_scalar_f64<P>(s[i]);
}
#endif

template <FloatPred P>
static inline Tensor float_pred_fast_cpu(const Tensor& self) {
    Tensor out = alloc_contiguous_cpu_ops(self, DType::Bool);
    const int64_t n = self.numel();
    if (n == 0) return out;
    uint8_t* dp = reinterpret_cast<uint8_t*>(out.data_ptr<bool>());
    if (self.dtype() == DType::Float32) {
        const float* sp = self.data_ptr<float>();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        const bool use_512 = vecunary::avx512_available();
        const bool use_256 = !use_512 && vecunary::avx2_available();
        if (use_512 || use_256) {
            if (n <= GRAIN_SIZE) {
                if (use_512) float_pred_f32_avx512<P>(sp, dp, n);
                else float_pred_f32_avx2<P>(sp, dp, n);
            } else {
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                    if (use_512) float_pred_f32_avx512<P>(sp + b, dp + b, e - b);
                    else float_pred_f32_avx2<P>(sp + b, dp + b, e - b);
                });
            }
            return out;
        }
#elif defined(__aarch64__)
        if (n <= GRAIN_SIZE) {
            float_pred_f32_neon<P>(sp, dp, n);
        } else {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                float_pred_f32_neon<P>(sp + b, dp + b, e - b);
            });
        }
        return out;
#endif
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) dp[i] = float_pred_scalar_f32<P>(sp[i]);
        });
        return out;
    }
    const double* sp = self.data_ptr<double>();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool use_512 = vecunary::avx512_available();
    const bool use_256 = !use_512 && vecunary::avx2_available();
    if (use_512 || use_256) {
        if (n <= GRAIN_SIZE) {
            if (use_512) float_pred_f64_avx512<P>(sp, dp, n);
            else float_pred_f64_avx2<P>(sp, dp, n);
        } else {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                if (use_512) float_pred_f64_avx512<P>(sp + b, dp + b, e - b);
                else float_pred_f64_avx2<P>(sp + b, dp + b, e - b);
            });
        }
        return out;
    }
#elif defined(__aarch64__)
    if (n <= GRAIN_SIZE) {
        float_pred_f64_neon<P>(sp, dp, n);
    } else {
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
            float_pred_f64_neon<P>(sp + b, dp + b, e - b);
        });
    }
    return out;
#endif
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) dp[i] = float_pred_scalar_f64<P>(sp[i]);
    });
    return out;
}

Tensor isfinite_cpu(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        return complex_bool_unary_kernel(self, [](auto z) {
            const double re = static_cast<double>(z.real());
            const double im = static_cast<double>(z.imag());
            return std::isfinite(re) && std::isfinite(im);
        }, "isfinite");
    }
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        self.is_contiguous() && self.device().is_cpu()) {
        return float_pred_fast_cpu<FloatPred::IsFinite>(self);
    }
    return bool_unary_kernel(self, [](auto x) {
        using T = decltype(x);
        if constexpr (is_float_lane_v<T>)
            return std::isfinite(static_cast<double>(x));
        else return true;
    }, "isfinite");
}
Tensor isinf_cpu(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        return complex_bool_unary_kernel(self, [](auto z) {
            const double re = static_cast<double>(z.real());
            const double im = static_cast<double>(z.imag());
            return std::isinf(re) || std::isinf(im);
        }, "isinf");
    }
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        self.is_contiguous() && self.device().is_cpu()) {
        return float_pred_fast_cpu<FloatPred::IsInf>(self);
    }
    // Integral tensors never take infinite values
    return bool_unary_kernel(self, [](auto x) {
        using T = decltype(x);
        if constexpr (is_float_lane_v<T>)
            return std::isinf(static_cast<double>(x));
        else return false;
    }, "isinf");
}
Tensor isnan_cpu(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        return complex_bool_unary_kernel(self, [](auto z) {
            const double re = static_cast<double>(z.real());
            const double im = static_cast<double>(z.imag());
            return re != re || im != im;
        }, "isnan");
    }
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        self.is_contiguous() && self.device().is_cpu()) {
        return float_pred_fast_cpu<FloatPred::IsNan>(self);
    }
    // A value is not equal to itself only when it is not a number
    return bool_unary_kernel(self, [](auto x) {
        return static_cast<double>(x) != static_cast<double>(x);
    }, "isnan");
}
Tensor isneginf_cpu(const Tensor& self) {
    return bool_unary_kernel(self, IsNeginfPredicate{}, "isneginf");
}
Tensor& isneginf_out_cpu(const Tensor& self, Tensor& out) {
    return bool_unary_out_kernel(self, out, isneginf_cpu, IsNeginfPredicate{}, "isneginf");
}
Tensor isposinf_cpu(const Tensor& self) {
    return bool_unary_kernel(self, IsPosinfPredicate{}, "isposinf");
}
Tensor& isposinf_out_cpu(const Tensor& self, Tensor& out) {
    return bool_unary_out_kernel(self, out, isposinf_cpu, IsPosinfPredicate{}, "isposinf");
}

// ===========================================================================
// Math functions
// ===========================================================================

Tensor reciprocal_cpu(const Tensor& self) {
    // the old float_math_kernel path silently dropped the imaginary part.
    if (isComplexType(self.dtype())) {
        return complex_unary_op_kernel(self, [](auto z) {
            using T = decltype(z);
            return static_cast<T>(1) / z;
        });
    }
    if (self.dtype() == DType::Float32 && self.is_contiguous() &&
        self.device().is_cpu() && vecunary::vec_ready()) {
        return run_unary_f32_direct_ops(self, vecunary::VOp::Reciprocal);
    }
    return float_math_vec_kernel(self, ReciprocalScalar{}, "reciprocal",
                                 vecunary::VOp::Reciprocal);
}
Tensor& reciprocal_out_cpu(const Tensor& self, Tensor& out) {
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64 ||
         self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16) &&
        destination_takes_flat(out, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self)) {
        float_math_vec_kernel(self, ReciprocalScalar{}, "reciprocal",
                              vecunary::VOp::Reciprocal, {}, &out);
        return out;
    }
    return float_math_out_kernel(self, out, reciprocal_cpu, ReciprocalScalar{},
                                 "reciprocal");
}
Tensor sgn_cpu(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        // z/|z| for nonzero z, zero at the origin; NaN flows through the
        // division untouched.
        return complex_unary_op_kernel(self, [](auto z) -> decltype(z) {
            using T = decltype(z);
            if (z == T(0, 0)) return T(0, 0);
            return z / std::hypot(z.real(), z.imag());
        });
    }
    const DType dt = self.dtype();
    if (dt == DType::Float32 && self.is_contiguous() &&
        self.device().is_cpu() && vecunary::vec_ready()) {
        return run_unary_f32_direct_ops(self, vecunary::VOp::Sign);
    }
    if (dt == DType::Float32 || dt == DType::Float64 ||
        dt == DType::Float16 || dt == DType::BFloat16) {
        return float_math_vec_kernel(self, SgnScalar{}, "sgn", vecunary::VOp::Sign);
    }
    return dtype_unary_kernel(self, SgnScalar{}, "sgn");
}
Tensor& sgn_out_cpu(const Tensor& self, Tensor& out) {
    const DType dt = self.dtype();
    if ((dt == DType::Float32 || dt == DType::Float64 ||
         dt == DType::Float16 || dt == DType::BFloat16) &&
        destination_takes_flat(out, self.device(), dt,
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self)) {
        float_math_vec_kernel(self, SgnScalar{}, "sgn", vecunary::VOp::Sign,
                              {}, &out);
        return out;
    }
    return dtype_unary_out_kernel(self, out, sgn_cpu, SgnScalar{}, "sgn");
}
Tensor exp2_cpu(const Tensor& self) {
    return float_math_vec_kernel(self, Exp2Scalar{}, "exp2", vecunary::VOp::Exp2);
}
Tensor& exp2_out_cpu(const Tensor& self, Tensor& out) {
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64 ||
         self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16) &&
        destination_takes_flat(out, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self)) {
        float_math_vec_kernel(self, Exp2Scalar{}, "exp2", vecunary::VOp::Exp2,
                              {}, &out);
        return out;
    }
    return float_math_out_kernel(self, out, exp2_cpu, Exp2Scalar{}, "exp2");
}
Tensor sinc_cpu(const Tensor& self) {
    return float_math_vec_kernel(self, SincScalar{}, "sinc", vecunary::VOp::Sinc);
}
Tensor& sinc_out_cpu(const Tensor& self, Tensor& out) {
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64 ||
         self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16) &&
        destination_takes_flat(out, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self)) {
        float_math_vec_kernel(self, SincScalar{}, "sinc", vecunary::VOp::Sinc,
                              {}, &out);
        return out;
    }
    return float_math_out_kernel(self, out, sinc_cpu, SincScalar{}, "sinc");
}
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"), noinline))
static void scale_f32_avx512(float* dp, const float* sp, int64_t n, float k) {
    const __m512 vk = _mm512_set1_ps(k);
    const uintptr_t s0 = reinterpret_cast<uintptr_t>(sp);
    const uintptr_t d0 = reinterpret_cast<uintptr_t>(dp);
    const bool disjoint = n <= 0 || ((d0 >= s0) ? (d0 - s0) : (s0 - d0)) >=
                                    static_cast<uintptr_t>(n) * sizeof(float);
    const uintptr_t delta4k = (d0 - s0) & 4095u;
    const bool backward = disjoint && (delta4k > 0u && delta4k < 2048u);
    const int64_t n64 = n & ~int64_t(63);
    const int64_t step = backward ? -64 : 64;
    int64_t idx = backward ? (n64 - 64) : 0;
    for (int64_t rem = n64; rem > 0; rem -= 64, idx += step) {
        __m512 x0 = _mm512_loadu_ps(sp + idx);
        __m512 x1 = _mm512_loadu_ps(sp + idx + 16);
        __m512 x2 = _mm512_loadu_ps(sp + idx + 32);
        __m512 x3 = _mm512_loadu_ps(sp + idx + 48);
        asm("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3));
        _mm512_storeu_ps(dp + idx,      _mm512_mul_ps(x0, vk));
        _mm512_storeu_ps(dp + idx + 16, _mm512_mul_ps(x1, vk));
        _mm512_storeu_ps(dp + idx + 32, _mm512_mul_ps(x2, vk));
        _mm512_storeu_ps(dp + idx + 48, _mm512_mul_ps(x3, vk));
    }
    int64_t i = n64;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dp + i, _mm512_mul_ps(_mm512_loadu_ps(sp + i), vk));
    }
    for (; i < n; ++i) dp[i] = sp[i] * k;
}

__attribute__((target("avx2"), noinline))
static void scale_f32_avx2(float* dp, const float* sp, int64_t n, float k) {
    const __m256 vk = _mm256_set1_ps(k);
    const uintptr_t s0 = reinterpret_cast<uintptr_t>(sp);
    const uintptr_t d0 = reinterpret_cast<uintptr_t>(dp);
    const bool disjoint = n <= 0 || ((d0 >= s0) ? (d0 - s0) : (s0 - d0)) >=
                                    static_cast<uintptr_t>(n) * sizeof(float);
    const uintptr_t delta4k = (d0 - s0) & 4095u;
    const bool backward = disjoint && (delta4k > 0u && delta4k < 2048u);
    const int64_t n32 = n & ~int64_t(31);
    const int64_t step = backward ? -32 : 32;
    int64_t idx = backward ? (n32 - 32) : 0;
    for (int64_t rem = n32; rem > 0; rem -= 32, idx += step) {
        __m256 x0 = _mm256_loadu_ps(sp + idx);
        __m256 x1 = _mm256_loadu_ps(sp + idx + 8);
        __m256 x2 = _mm256_loadu_ps(sp + idx + 16);
        __m256 x3 = _mm256_loadu_ps(sp + idx + 24);
        asm("" : "+x"(x0), "+x"(x1), "+x"(x2), "+x"(x3));
        _mm256_storeu_ps(dp + idx,      _mm256_mul_ps(x0, vk));
        _mm256_storeu_ps(dp + idx + 8,  _mm256_mul_ps(x1, vk));
        _mm256_storeu_ps(dp + idx + 16, _mm256_mul_ps(x2, vk));
        _mm256_storeu_ps(dp + idx + 24, _mm256_mul_ps(x3, vk));
    }
    int64_t i = n32;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dp + i, _mm256_mul_ps(_mm256_loadu_ps(sp + i), vk));
    }
    for (; i < n; ++i) dp[i] = sp[i] * k;
}
#elif defined(__aarch64__)
__attribute__((noinline))
static void scale_f32_neon(float* dp, const float* sp, int64_t n, float k) {
    const float32x4_t vk = vdupq_n_f32(k);
    const float* s = sp;
    float* d = dp;
    const float* const end = sp + (n & ~int64_t(15));
    for (; s < end; s += 16, d += 16) {
        const float32x4_t x0 = vld1q_f32(s);
        const float32x4_t x1 = vld1q_f32(s + 4);
        const float32x4_t x2 = vld1q_f32(s + 8);
        const float32x4_t x3 = vld1q_f32(s + 12);
        vst1q_f32(d,      vmulq_f32(x0, vk));
        vst1q_f32(d + 4,  vmulq_f32(x1, vk));
        vst1q_f32(d + 8,  vmulq_f32(x2, vk));
        vst1q_f32(d + 12, vmulq_f32(x3, vk));
    }
    int64_t i = static_cast<int64_t>(end - sp);
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dp + i, vmulq_f32(vld1q_f32(sp + i), vk));
    }
    for (; i < n; ++i) dp[i] = sp[i] * k;
}

__attribute__((noinline))
static void scale_f32_neon_restrict(float* __restrict dp, const float* __restrict sp,
                                    int64_t n, float k) {
    const float32x4_t vk = vdupq_n_f32(k);
    int64_t i = 0;
    if (n >= 32) {
        const float* s = sp;
        float* d = dp;
        const float* const end = sp + (n & ~int64_t(15));
        float32x4_t x0 = vld1q_f32(s);
        float32x4_t x1 = vld1q_f32(s + 4);
        float32x4_t x2 = vld1q_f32(s + 8);
        float32x4_t x3 = vld1q_f32(s + 12);
        s += 16;
        if (n > 131072) {
            for (; s < end; s += 16, d += 16) {
                __builtin_prefetch(s + 128, 0, 1);
                const float32x4_t y0 = vmulq_f32(x0, vk);
                const float32x4_t y1 = vmulq_f32(x1, vk);
                const float32x4_t y2 = vmulq_f32(x2, vk);
                const float32x4_t y3 = vmulq_f32(x3, vk);
                x0 = vld1q_f32(s);
                x1 = vld1q_f32(s + 4);
                x2 = vld1q_f32(s + 8);
                x3 = vld1q_f32(s + 12);
                vst1q_f32(d,      y0);
                vst1q_f32(d + 4,  y1);
                vst1q_f32(d + 8,  y2);
                vst1q_f32(d + 12, y3);
            }
        } else {
            for (; s < end; s += 16, d += 16) {
                const float32x4_t y0 = vmulq_f32(x0, vk);
                const float32x4_t y1 = vmulq_f32(x1, vk);
                const float32x4_t y2 = vmulq_f32(x2, vk);
                const float32x4_t y3 = vmulq_f32(x3, vk);
                x0 = vld1q_f32(s);
                x1 = vld1q_f32(s + 4);
                x2 = vld1q_f32(s + 8);
                x3 = vld1q_f32(s + 12);
                vst1q_f32(d,      y0);
                vst1q_f32(d + 4,  y1);
                vst1q_f32(d + 8,  y2);
                vst1q_f32(d + 12, y3);
            }
        }
        vst1q_f32(d,      vmulq_f32(x0, vk));
        vst1q_f32(d + 4,  vmulq_f32(x1, vk));
        vst1q_f32(d + 8,  vmulq_f32(x2, vk));
        vst1q_f32(d + 12, vmulq_f32(x3, vk));
        i = static_cast<int64_t>(end - sp);
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dp + i, vmulq_f32(vld1q_f32(sp + i), vk));
    }
    for (; i < n; ++i) dp[i] = sp[i] * k;
}
#endif

static bool run_scale_f32_flat(const float* sp, float* dp, int64_t n, float k, bool disjoint) {
    if (n == 0) return true;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool use512 = vecunary::avx512_available();
    const bool use256 = !use512 && vecunary::avx2_available();
    if (!use512 && !use256) return false;
    (void)disjoint;
    if (n <= GRAIN_SIZE) {
        if (use512) scale_f32_avx512(dp, sp, n, k);
        else scale_f32_avx2(dp, sp, n, k);
    } else {
        parallel_for(0, n, 2048, [&](int64_t b, int64_t e) {
            if (use512) scale_f32_avx512(dp + b, sp + b, e - b, k);
            else scale_f32_avx2(dp + b, sp + b, e - b, k);
        });
    }
    return true;
#elif defined(__aarch64__)
    if (n <= GRAIN_SIZE) {
        if (disjoint) scale_f32_neon_restrict(dp, sp, n, k);
        else scale_f32_neon(dp, sp, n, k);
    } else {
        parallel_for(0, n, 2048, [&](int64_t b, int64_t e) {
            if (disjoint) scale_f32_neon_restrict(dp + b, sp + b, e - b, k);
            else scale_f32_neon(dp + b, sp + b, e - b, k);
        });
    }
    return true;
#else
    (void)sp; (void)dp; (void)n; (void)k; (void)disjoint;
    return false;
#endif
}

static bool try_scale_f32_into(const Tensor& self, float k, Tensor& out) {
    if (self.dtype() != DType::Float32 || out.dtype() != DType::Float32 ||
        !self.is_contiguous() || !out.is_contiguous() ||
        self.sizes() != out.sizes() || self.device() != out.device()) {
        return false;
    }
    const auto& self_impl = self.unsafeGetTensorImpl();
    const auto& out_impl = out.unsafeGetTensorImpl();
    const bool same_storage = self_impl && out_impl &&
        self_impl->storage().defined() && out_impl->storage().defined() &&
        self_impl->storage().data() == out_impl->storage().data();
    if (same_storage && self.data_ptr() != out.data_ptr()) {
        return false;
    }
    return run_scale_f32_flat(self.data_ptr<float>(), out.data_ptr<float>(),
                              self.numel(), k, !same_storage);
}

static bool try_scale_f32_fast(const Tensor& self, float k, Tensor& out) {
    if (self.dtype() != DType::Float32 || !self.device().is_cpu()) return false;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!vecunary::avx512_available() && !vecunary::avx2_available()) return false;
#elif !defined(__aarch64__)
    return false;
#endif
    Tensor contig_buf;
    const Tensor& sc = self.is_contiguous() ? self : (contig_buf = self.contiguous());
    out = alloc_contiguous_cpu_ops(sc, DType::Float32);
    return run_scale_f32_flat(sc.data_ptr<float>(), out.data_ptr<float>(),
                              sc.numel(), k, /*disjoint=*/true);
}

Tensor deg2rad_cpu(const Tensor& self) {
    Tensor out;
    if (try_scale_f32_fast(self, static_cast<float>(M_PI / 180.0), out)) return out;
    return float_math_kernel(self, Deg2RadScalar{}, "deg2rad");
}
Tensor& deg2rad_out_cpu(const Tensor& self, Tensor& out) {
    if (out.defined() && try_scale_f32_into(self, static_cast<float>(M_PI / 180.0), out)) return out;
    return float_math_out_kernel(self, out, deg2rad_cpu, Deg2RadScalar{}, "deg2rad");
}
Tensor rad2deg_cpu(const Tensor& self) {
    Tensor out;
    if (try_scale_f32_fast(self, static_cast<float>(180.0 / M_PI), out)) return out;
    return float_math_kernel(self, Rad2DegScalar{}, "rad2deg");
}
Tensor& rad2deg_out_cpu(const Tensor& self, Tensor& out) {
    if (out.defined() && try_scale_f32_into(self, static_cast<float>(180.0 / M_PI), out)) return out;
    return float_math_out_kernel(self, out, rad2deg_cpu, Rad2DegScalar{}, "rad2deg");
}
Tensor erfinv_cpu(const Tensor& self) {
    if (self.dtype() == DType::Float32 && self.is_contiguous() &&
        self.device().is_cpu() && vecunary::vec_ready()) {
        return run_unary_f32_direct_ops(self, vecunary::VOp::ErfInv);
    }
    return float_math_vec_kernel(self, ErfinvScalar{}, "erfinv",
                                 vecunary::VOp::ErfInv);
}
Tensor& erfinv_out_cpu(const Tensor& self, Tensor& out) {
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        destination_takes_flat(out, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self)) {
        float_math_vec_kernel(self, ErfinvScalar{}, "erfinv",
                              vecunary::VOp::ErfInv, {}, &out);
        return out;
    }
    return float_math_out_kernel(self, out, erfinv_cpu, ErfinvScalar{}, "erfinv");
}
Tensor logit_cpu(const Tensor& self, const std::optional<Scalar>& eps) {
    double e = eps.has_value() ? eps->toDouble() : -1.0;
    if (self.dtype() == DType::Float32 && self.is_contiguous() &&
        self.device().is_cpu() && vecunary::vec_ready()) {
        return run_unary_f32_direct_ops(self, vecunary::VOp::Logit,
                                        vecunary::VParams{e, 0.0, 0.0});
    }
    return float_math_vec_kernel(self, LogitScalar{e}, "logit", vecunary::VOp::Logit,
                                 vecunary::VParams{e, 0.0, 0.0});
}
// The destination form spells eps as the schema does, a width the caller chose;
// the value it holds is what the allocating form would have clamped to.
Tensor& logit_out_cpu(const Tensor& self, std::optional<double> eps, Tensor& out) {
    const double e = eps.has_value() ? *eps : -1.0;
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        destination_takes_flat(out, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self)) {
        float_math_vec_kernel(self, LogitScalar{e}, "logit", vecunary::VOp::Logit,
                              vecunary::VParams{e, 0.0, 0.0}, &out);
        return out;
    }
    if (float_math_takes(self, out)) {
        float_math_kernel(self, LogitScalar{e}, "logit", &out);
        return out;
    }
    std::optional<Scalar> width;
    if (eps.has_value()) width = Scalar(*eps);
    return write_out(out, logit_cpu(self, width));
}
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,avx512dq"), always_inline))
static inline __m512 digamma_log_f32_512(__m512 x) {
    const __m512i ix = _mm512_castps_si512(x);
    const __m512i biased = _mm512_srli_epi32(_mm512_add_epi32(ix, _mm512_set1_epi32(0x00400000)), 23);
    const __m512i ei = _mm512_sub_epi32(biased, _mm512_set1_epi32(127));
    const __m512 m = _mm512_castsi512_ps(_mm512_sub_epi32(ix, _mm512_slli_epi32(ei, 23)));
    const __m512 u = _mm512_sub_ps(m, _mm512_set1_ps(1.0f));
    __m512 p = _mm512_set1_ps(-4.413553457e-2f);
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(1.032194468e-1f));
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(-1.310681637e-1f));
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(1.448485294e-1f));
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(-1.665304757e-1f));
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(1.999078531e-1f));
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(-2.499990939e-1f));
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(3.333346255e-1f));
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(-5.000000213e-1f));
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(9.999999972e-1f));
    return _mm512_fmadd_ps(_mm512_cvtepi32_ps(ei), _mm512_set1_ps(0.693147182464599609375f),
                           _mm512_mul_ps(u, p));
}

__attribute__((target("avx512f,avx512dq"), always_inline))
static inline __m512 digamma_tan_poly_512(__m512 r) {
    const __m512 y = _mm512_mul_ps(r, r);
    __m512 p = _mm512_set1_ps(3.863042453e-03f);
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(1.148713054e-03f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(9.987365454e-03f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(2.161313407e-02f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(5.399560556e-02f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(1.333322525e-01f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(3.333333433e-01f));
    return _mm512_fmadd_ps(_mm512_mul_ps(r, y), p, r);
}

__attribute__((target("avx512f,avx512dq"), always_inline))
static inline __m512 digamma_vec_f32_512(__m512 x0) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 ten = _mm512_set1_ps(10.0f);
    const __mmask16 is_neg = _mm512_cmp_ps_mask(x0, zero, _CMP_LT_OQ);
    __m512 x = _mm512_mask_sub_ps(x0, is_neg, one, x0);
    __m512 res = zero;
    for (;;) {
        const __mmask16 lt10 = _mm512_cmp_ps_mask(x, ten, _CMP_LT_OQ);
        if (!lt10) break;
        res = _mm512_mask_sub_ps(res, lt10, res, _mm512_div_ps(one, x));
        x = _mm512_mask_add_ps(x, lt10, x, one);
    }
    const __m512 inv = _mm512_div_ps(one, x);
    const __m512 z = _mm512_mul_ps(inv, inv);
    __m512 p = _mm512_set1_ps(8.33333333333333333333E-2f);
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(-2.10927960927960927961E-2f));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(7.57575757575757575758E-3f));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(-4.16666666666666666667E-3f));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(3.96825396825396825397E-3f));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(-8.33333333333333333333E-3f));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(8.33333333333333333333E-2f));
    __m512 psi = _mm512_sub_ps(_mm512_fnmadd_ps(_mm512_set1_ps(0.5f), inv, _mm512_add_ps(res, digamma_log_f32_512(x))),
                               _mm512_mul_ps(z, p));
    if (is_neg) {
        const __m512 signbit = _mm512_set1_ps(-0.0f);
        const __m512 pi = _mm512_set1_ps(3.14159265358979323846f);
        const __m512 r = _mm512_sub_ps(x0, _mm512_roundscale_ps(x0, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
        const __mmask16 neg_int = is_neg & _mm512_cmp_ps_mask(r, zero, _CMP_EQ_OQ);
        const __m512 u = _mm512_mask_add_ps(r, _mm512_cmp_ps_mask(r, _mm512_set1_ps(-0.5f), _CMP_LT_OQ), r, one);
        const __mmask16 large = _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, u), _mm512_set1_ps(0.25f), _CMP_GT_OQ);
        const __m512 half_s = _mm512_or_ps(_mm512_set1_ps(0.5f), _mm512_and_ps(u, signbit));
        const __m512 w = _mm512_mask_sub_ps(u, large, half_s, u);
        const __m512 t = digamma_tan_poly_512(_mm512_mul_ps(pi, w));
        const __m512 cot = _mm512_mask_blend_ps(large, _mm512_div_ps(pi, t), _mm512_mul_ps(pi, t));
        psi = _mm512_mask_sub_ps(psi, is_neg, psi, cot);
        psi = _mm512_mask_blend_ps(neg_int, psi, _mm512_set1_ps(std::numeric_limits<float>::quiet_NaN()));
    }
    return psi;
}

__attribute__((target("avx512f,avx512dq"), noinline))
static void digamma_f32_avx512(const float* s, float* d, int64_t n) {
    const __m512 signbit = _mm512_set1_ps(-0.0f);
    const __m512 eps = _mm512_set1_ps(1.0e-4f);
    const __m512 hi = _mm512_set1_ps(1.0e17f);
    const __m512 neg_lim = _mm512_set1_ps(-8388608.0f);
    const __m512 ten = _mm512_set1_ps(10.0f);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 x = _mm512_loadu_ps(s + i);
        const __mmask16 good =
            _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x), eps, _CMP_GE_OQ) &
            _mm512_cmp_ps_mask(x, hi, _CMP_LT_OQ) &
            _mm512_cmp_ps_mask(x, neg_lim, _CMP_GT_OQ);
        if (__builtin_expect(good == static_cast<__mmask16>(0xffff), 1)) {
            _mm512_storeu_ps(d + i, digamma_vec_f32_512(x));
        } else if (_mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q) == static_cast<__mmask16>(0xffff)) {
            _mm512_storeu_ps(d + i, _mm512_set1_ps(std::numeric_limits<float>::quiet_NaN()));
        } else {
            alignas(64) float xs[16];
            _mm512_store_ps(xs, x);
            const __mmask16 bad = static_cast<__mmask16>(~good);
            if (good == 0) {
                for (int k = 0; k < 16; ++k) d[i + k] = special_math::calc_digamma(xs[k]);
            } else {
                _mm512_storeu_ps(d + i, digamma_vec_f32_512(_mm512_mask_blend_ps(bad, x, ten)));
                for (unsigned m = bad; m; m &= m - 1) {
                    const int k = __builtin_ctz(m);
                    d[i + k] = special_math::calc_digamma(xs[k]);
                }
            }
        }
    }
    for (; i < n; ++i) d[i] = special_math::calc_digamma(s[i]);
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256 digamma_log_f32_256(__m256 x) {
    const __m256i ix = _mm256_castps_si256(x);
    const __m256i biased = _mm256_srli_epi32(_mm256_add_epi32(ix, _mm256_set1_epi32(0x00400000)), 23);
    const __m256i ei = _mm256_sub_epi32(biased, _mm256_set1_epi32(127));
    const __m256 m = _mm256_castsi256_ps(_mm256_sub_epi32(ix, _mm256_slli_epi32(ei, 23)));
    const __m256 u = _mm256_sub_ps(m, _mm256_set1_ps(1.0f));
    __m256 p = _mm256_set1_ps(-4.413553457e-2f);
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(1.032194468e-1f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(-1.310681637e-1f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(1.448485294e-1f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(-1.665304757e-1f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(1.999078531e-1f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(-2.499990939e-1f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(3.333346255e-1f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(-5.000000213e-1f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(9.999999972e-1f));
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(ei), _mm256_set1_ps(0.693147182464599609375f),
                           _mm256_mul_ps(u, p));
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256 digamma_tan_poly_256(__m256 r) {
    const __m256 y = _mm256_mul_ps(r, r);
    __m256 p = _mm256_set1_ps(3.863042453e-03f);
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.148713054e-03f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(9.987365454e-03f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(2.161313407e-02f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(5.399560556e-02f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.333322525e-01f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(3.333333433e-01f));
    return _mm256_fmadd_ps(_mm256_mul_ps(r, y), p, r);
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256 digamma_vec_f32_256(__m256 x0) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 ten = _mm256_set1_ps(10.0f);
    const __m256 is_neg = _mm256_cmp_ps(x0, zero, _CMP_LT_OQ);
    const int neg_mask = _mm256_movemask_ps(is_neg);
    __m256 x = neg_mask ? _mm256_blendv_ps(x0, _mm256_sub_ps(one, x0), is_neg) : x0;
    __m256 res = zero;
    for (;;) {
        const __m256 lt10 = _mm256_cmp_ps(x, ten, _CMP_LT_OQ);
        if (_mm256_movemask_ps(lt10) == 0) break;
        res = _mm256_sub_ps(res, _mm256_and_ps(lt10, _mm256_div_ps(one, x)));
        x = _mm256_add_ps(x, _mm256_and_ps(lt10, one));
    }
    const __m256 inv = _mm256_div_ps(one, x);
    const __m256 z = _mm256_mul_ps(inv, inv);
    __m256 p = _mm256_set1_ps(8.33333333333333333333E-2f);
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-2.10927960927960927961E-2f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(7.57575757575757575758E-3f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-4.16666666666666666667E-3f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(3.96825396825396825397E-3f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-8.33333333333333333333E-3f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(8.33333333333333333333E-2f));
    __m256 psi = _mm256_sub_ps(_mm256_fnmadd_ps(_mm256_set1_ps(0.5f), inv, _mm256_add_ps(res, digamma_log_f32_256(x))),
                               _mm256_mul_ps(z, p));
    if (neg_mask) {
        const __m256 signbit = _mm256_set1_ps(-0.0f);
        const __m256 pi = _mm256_set1_ps(3.14159265358979323846f);
        const __m256 r = _mm256_sub_ps(x0, _mm256_round_ps(x0, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
        const __m256 neg_int = _mm256_and_ps(is_neg, _mm256_cmp_ps(r, zero, _CMP_EQ_OQ));
        const __m256 u = _mm256_blendv_ps(r, _mm256_add_ps(r, one), _mm256_cmp_ps(r, _mm256_set1_ps(-0.5f), _CMP_LT_OQ));
        const __m256 large = _mm256_cmp_ps(_mm256_andnot_ps(signbit, u), _mm256_set1_ps(0.25f), _CMP_GT_OQ);
        const __m256 half_s = _mm256_or_ps(_mm256_set1_ps(0.5f), _mm256_and_ps(u, signbit));
        const __m256 w = _mm256_blendv_ps(u, _mm256_sub_ps(half_s, u), large);
        const __m256 t = digamma_tan_poly_256(_mm256_mul_ps(pi, w));
        const __m256 cot = _mm256_blendv_ps(_mm256_div_ps(pi, t), _mm256_mul_ps(pi, t), large);
        psi = _mm256_blendv_ps(psi, _mm256_sub_ps(psi, cot), is_neg);
        psi = _mm256_blendv_ps(psi, _mm256_set1_ps(std::numeric_limits<float>::quiet_NaN()), neg_int);
    }
    return psi;
}

__attribute__((target("avx2,fma"), noinline))
static void digamma_f32_avx2(const float* s, float* d, int64_t n) {
    const __m256 signbit = _mm256_set1_ps(-0.0f);
    const __m256 eps = _mm256_set1_ps(1.0e-4f);
    const __m256 hi = _mm256_set1_ps(1.0e17f);
    const __m256 neg_lim = _mm256_set1_ps(-8388608.0f);
    const __m256 ten = _mm256_set1_ps(10.0f);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(s + i);
        const __m256 good_v = _mm256_and_ps(
            _mm256_cmp_ps(_mm256_andnot_ps(signbit, x), eps, _CMP_GE_OQ),
            _mm256_and_ps(_mm256_cmp_ps(x, hi, _CMP_LT_OQ),
                          _mm256_cmp_ps(x, neg_lim, _CMP_GT_OQ)));
        const int good_m = _mm256_movemask_ps(good_v);
        if (__builtin_expect(good_m == 0xff, 1)) {
            _mm256_storeu_ps(d + i, digamma_vec_f32_256(x));
        } else if (_mm256_movemask_ps(_mm256_cmp_ps(x, x, _CMP_UNORD_Q)) == 0xff) {
            _mm256_storeu_ps(d + i, _mm256_set1_ps(std::numeric_limits<float>::quiet_NaN()));
        } else {
            alignas(32) float xs[8];
            _mm256_store_ps(xs, x);
            if (good_m == 0) {
                for (int k = 0; k < 8; ++k) d[i + k] = special_math::calc_digamma(xs[k]);
            } else {
                _mm256_storeu_ps(d + i, digamma_vec_f32_256(_mm256_blendv_ps(ten, x, good_v)));
                for (unsigned m = static_cast<unsigned>(~good_m) & 0xffu; m; m &= m - 1) {
                    const int k = __builtin_ctz(m);
                    d[i + k] = special_math::calc_digamma(xs[k]);
                }
            }
        }
    }
    for (; i < n; ++i) d[i] = special_math::calc_digamma(s[i]);
}
#elif defined(__aarch64__)
static inline float32x4_t digamma_log_f32_neon(float32x4_t x) {
    const uint32x4_t ux = vreinterpretq_u32_f32(x);
    const uint32x4_t biased = vshrq_n_u32(vaddq_u32(ux, vdupq_n_u32(0x00400000u)), 23);
    const int32x4_t ei = vsubq_s32(vreinterpretq_s32_u32(biased), vdupq_n_s32(127));
    const float32x4_t m = vreinterpretq_f32_u32(vsubq_u32(ux, vshlq_n_u32(vreinterpretq_u32_s32(ei), 23)));
    const float32x4_t u = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t p = vdupq_n_f32(-4.413553457e-2f);
    p = vfmaq_f32(vdupq_n_f32(1.032194468e-1f), p, u);
    p = vfmaq_f32(vdupq_n_f32(-1.310681637e-1f), p, u);
    p = vfmaq_f32(vdupq_n_f32(1.448485294e-1f), p, u);
    p = vfmaq_f32(vdupq_n_f32(-1.665304757e-1f), p, u);
    p = vfmaq_f32(vdupq_n_f32(1.999078531e-1f), p, u);
    p = vfmaq_f32(vdupq_n_f32(-2.499990939e-1f), p, u);
    p = vfmaq_f32(vdupq_n_f32(3.333346255e-1f), p, u);
    p = vfmaq_f32(vdupq_n_f32(-5.000000213e-1f), p, u);
    p = vfmaq_f32(vdupq_n_f32(9.999999972e-1f), p, u);
    return vfmaq_f32(vmulq_f32(u, p), vcvtq_f32_s32(ei), vdupq_n_f32(0.693147182464599609375f));
}

static inline float32x4_t digamma_tan_poly_neon(float32x4_t r) {
    const float32x4_t y = vmulq_f32(r, r);
    float32x4_t p = vdupq_n_f32(3.863042453e-03f);
    p = vfmaq_f32(vdupq_n_f32(1.148713054e-03f), p, y);
    p = vfmaq_f32(vdupq_n_f32(9.987365454e-03f), p, y);
    p = vfmaq_f32(vdupq_n_f32(2.161313407e-02f), p, y);
    p = vfmaq_f32(vdupq_n_f32(5.399560556e-02f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.333322525e-01f), p, y);
    p = vfmaq_f32(vdupq_n_f32(3.333333433e-01f), p, y);
    return vfmaq_f32(r, vmulq_f32(r, y), p);
}

static inline float32x4_t digamma_vec_f32_neon(float32x4_t x0) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t ten = vdupq_n_f32(10.0f);
    const uint32x4_t is_neg = vcltq_f32(x0, zero);
    const bool has_neg = (vmaxvq_u32(is_neg) != 0);
    float32x4_t x = has_neg ? vbslq_f32(is_neg, vsubq_f32(one, x0), x0) : x0;
    float32x4_t res = zero;
    for (;;) {
        const uint32x4_t lt10 = vcltq_f32(x, ten);
        if (vmaxvq_u32(lt10) == 0) break;
        res = vsubq_f32(res, vreinterpretq_f32_u32(vandq_u32(lt10, vreinterpretq_u32_f32(vdivq_f32(one, x)))));
        x = vaddq_f32(x, vreinterpretq_f32_u32(vandq_u32(lt10, vreinterpretq_u32_f32(one))));
    }
    const float32x4_t inv = vdivq_f32(one, x);
    const float32x4_t z = vmulq_f32(inv, inv);
    float32x4_t p = vdupq_n_f32(8.33333333333333333333E-2f);
    p = vfmaq_f32(vdupq_n_f32(-2.10927960927960927961E-2f), p, z);
    p = vfmaq_f32(vdupq_n_f32(7.57575757575757575758E-3f), p, z);
    p = vfmaq_f32(vdupq_n_f32(-4.16666666666666666667E-3f), p, z);
    p = vfmaq_f32(vdupq_n_f32(3.96825396825396825397E-3f), p, z);
    p = vfmaq_f32(vdupq_n_f32(-8.33333333333333333333E-3f), p, z);
    p = vfmaq_f32(vdupq_n_f32(8.33333333333333333333E-2f), p, z);
    float32x4_t psi = vsubq_f32(vfmsq_f32(vaddq_f32(res, digamma_log_f32_neon(x)), vdupq_n_f32(0.5f), inv),
                                vmulq_f32(z, p));
    if (has_neg) {
        const float32x4_t pi = vdupq_n_f32(3.14159265358979323846f);
        const float32x4_t r = vsubq_f32(x0, vrndq_f32(x0));
        const uint32x4_t neg_int = vandq_u32(is_neg, vceqq_f32(r, zero));
        const float32x4_t u = vbslq_f32(vcltq_f32(r, vdupq_n_f32(-0.5f)), vaddq_f32(r, one), r);
        const uint32x4_t large = vcgtq_f32(vabsq_f32(u), vdupq_n_f32(0.25f));
        const float32x4_t half_s = vreinterpretq_f32_u32(
            vorrq_u32(vreinterpretq_u32_f32(vdupq_n_f32(0.5f)),
                      vandq_u32(vreinterpretq_u32_f32(u), vdupq_n_u32(0x80000000u))));
        const float32x4_t w = vbslq_f32(large, vsubq_f32(half_s, u), u);
        const float32x4_t t = digamma_tan_poly_neon(vmulq_f32(pi, w));
        const float32x4_t cot = vbslq_f32(large, vmulq_f32(pi, t), vdivq_f32(pi, t));
        psi = vbslq_f32(is_neg, vsubq_f32(psi, cot), psi);
        psi = vbslq_f32(neg_int, vdupq_n_f32(std::numeric_limits<float>::quiet_NaN()), psi);
    }
    return psi;
}

__attribute__((noinline))
static void digamma_f32_neon(const float* s, float* d, int64_t n) {
    const float32x4_t eps = vdupq_n_f32(1.0e-4f);
    const float32x4_t hi = vdupq_n_f32(1.0e17f);
    const float32x4_t neg_lim = vdupq_n_f32(-8388608.0f);
    const float32x4_t ten = vdupq_n_f32(10.0f);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vld1q_f32(s + i);
        const uint32x4_t good = vandq_u32(
            vcgeq_f32(vabsq_f32(x), eps),
            vandq_u32(vcltq_f32(x, hi), vcgtq_f32(x, neg_lim)));
        if (__builtin_expect(vminvq_u32(good) != 0, 1)) {
            vst1q_f32(d + i, digamma_vec_f32_neon(x));
        } else if (vmaxvq_u32(vceqq_f32(x, x)) == 0) {
            vst1q_f32(d + i, vdupq_n_f32(std::numeric_limits<float>::quiet_NaN()));
        } else {
            alignas(16) float xs[4];
            alignas(16) uint32_t good_arr[4];
            vst1q_f32(xs, x);
            vst1q_u32(good_arr, good);
            if (vmaxvq_u32(good) == 0) {
                for (int k = 0; k < 4; ++k) d[i + k] = special_math::calc_digamma(xs[k]);
            } else {
                vst1q_f32(d + i, digamma_vec_f32_neon(vbslq_f32(good, x, ten)));
                for (int k = 0; k < 4; ++k) if (!good_arr[k]) d[i + k] = special_math::calc_digamma(xs[k]);
            }
        }
    }
    for (; i < n; ++i) d[i] = special_math::calc_digamma(s[i]);
}
#endif

static inline void run_digamma_f32_flat(const float* s, float* d, int64_t n) {
    if (n == 0) return;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool use_512 = vecunary::avx512_available();
    const bool use_256 = !use_512 && ::tp_cpu_supports_avx2() && ::tp_cpu_supports_fma();
    if (use_512 || use_256) {
        if (n <= GRAIN_SIZE) {
            if (use_512) digamma_f32_avx512(s, d, n);
            else digamma_f32_avx2(s, d, n);
        } else {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                if (use_512) digamma_f32_avx512(s + b, d + b, e - b);
                else digamma_f32_avx2(s + b, d + b, e - b);
            });
        }
        return;
    }
#elif defined(__aarch64__)
    if (n <= GRAIN_SIZE) {
        digamma_f32_neon(s, d, n);
    } else {
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
            digamma_f32_neon(s + b, d + b, e - b);
        });
    }
    return;
#endif
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) d[i] = special_math::calc_digamma(s[i]);
    });
}

Tensor digamma_cpu(const Tensor& self) {
    if (self.dtype() == DType::Float32 && self.is_contiguous() && self.device().is_cpu()) {
        Tensor out = alloc_contiguous_cpu_ops(self, DType::Float32);
        run_digamma_f32_flat(self.data_ptr<float>(), out.data_ptr<float>(), self.numel());
        return out;
    }
    return float_math_kernel(self, DigammaScalar{}, "digamma");
}
Tensor& digamma_out_cpu(const Tensor& self, Tensor& out) {
    if (self.dtype() == DType::Float32 && out.dtype() == DType::Float32 &&
        self.is_contiguous() && out.is_contiguous() &&
        self.device().is_cpu() && out.device().is_cpu() && self.sizes() == out.sizes()) {
        const int64_t n = self.numel();
        const float* s = self.data_ptr<float>();
        float* d = out.data_ptr<float>();
        const auto ps = reinterpret_cast<uintptr_t>(s);
        const auto pd = reinterpret_cast<uintptr_t>(d);
        const size_t nbytes = static_cast<size_t>(n) * sizeof(float);
        if (pd == ps || pd + nbytes <= ps || ps + nbytes <= pd) {
            run_digamma_f32_flat(s, d, n);
            return out;
        }
    }
    return float_math_out_kernel(self, out, digamma_cpu, DigammaScalar{}, "digamma");
}
Tensor i0_cpu(const Tensor& self) {
    // Modified Bessel I0.  The Chebyshev expansion holds across the whole
    // range; the ((|x|/2)^k / k!)^2 series it replaces needs more terms than
    // any fixed cap allows once |x| passes ~50.
    return float_math_vec_kernel(self, I0Scalar{}, "i0", vecunary::VOp::I0);
}
Tensor& i0_out_cpu(const Tensor& self, Tensor& out) {
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
        destination_takes_flat(out, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self)) {
        float_math_vec_kernel(self, I0Scalar{}, "i0", vecunary::VOp::I0, {}, &out);
        return out;
    }
    return float_math_out_kernel(self, out, i0_cpu, I0Scalar{}, "i0");
}
// One sweep of the NaN/±inf replacement for float lanes, reading from a
// contiguous source and writing the sanitized values out.  Three lane
// selects: unordered comparison catches NaN, equality against the two
// infinities catches the saturation values.  The target attribute is what
// makes the compiler keep the lane loop; the guard below is about the
// toolchain that offers the attribute and the lane names, not about the
// ISA the translation unit is compiled with.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"), noinline))
static void nan_to_num_f32_sweep_avx512(float* __restrict dp, const float* __restrict sp,
                                        int64_t n, float nan_c, float pv, float nv) {
    int64_t i = 0;
    const __m512 vnan = _mm512_set1_ps(nan_c);
    const __m512 vpos = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    const __m512 vneg = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    const __m512 vpv = _mm512_set1_ps(pv);
    const __m512 vnv = _mm512_set1_ps(nv);
#define TP_NTN512_FIX(dst_, src_)                                                       \
    do {                                                                                \
        __m512 _r = _mm512_mask_blend_ps(_mm512_cmp_ps_mask((src_), (src_), _CMP_UNORD_Q), \
                                         (src_), vnan);                                 \
        _r = _mm512_mask_blend_ps(_mm512_cmp_ps_mask((src_), vpos, _CMP_EQ_OQ), _r, vpv); \
        (dst_) = _mm512_mask_blend_ps(_mm512_cmp_ps_mask((src_), vneg, _CMP_EQ_OQ), _r, vnv); \
    } while (0)
    // Pure FP-domain finite-block check: sum = (v0+v1)+(v2+v3); if any lane
    // of v0..v3 is NaN or +-Inf, sum is NaN or +-Inf so (sum - sum) is NaN
    // (unordered).  Finite overflow only triggers the exact slow path.
    for (; i + 64 <= n; i += 64) {
        const __m512 v0 = _mm512_loadu_ps(sp + i);
        const __m512 v1 = _mm512_loadu_ps(sp + i + 16);
        const __m512 v2 = _mm512_loadu_ps(sp + i + 32);
        const __m512 v3 = _mm512_loadu_ps(sp + i + 48);
        const __m512 sum = _mm512_add_ps(_mm512_add_ps(v0, v1), _mm512_add_ps(v2, v3));
        const __m512 diff = _mm512_sub_ps(sum, sum);
        if (__builtin_expect(_mm512_cmp_ps_mask(diff, diff, _CMP_UNORD_Q) == 0, 1)) {
            _mm512_storeu_ps(dp + i,      v0);
            _mm512_storeu_ps(dp + i + 16, v1);
            _mm512_storeu_ps(dp + i + 32, v2);
            _mm512_storeu_ps(dp + i + 48, v3);
        } else {
            __m512 r0, r1, r2, r3;
            TP_NTN512_FIX(r0, v0);
            TP_NTN512_FIX(r1, v1);
            TP_NTN512_FIX(r2, v2);
            TP_NTN512_FIX(r3, v3);
            _mm512_storeu_ps(dp + i,      r0);
            _mm512_storeu_ps(dp + i + 16, r1);
            _mm512_storeu_ps(dp + i + 32, r2);
            _mm512_storeu_ps(dp + i + 48, r3);
        }
    }
    for (; i + 16 <= n; i += 16) {
        const __m512 v = _mm512_loadu_ps(sp + i);
        __m512 r;
        TP_NTN512_FIX(r, v);
        _mm512_storeu_ps(dp + i, r);
    }
#undef TP_NTN512_FIX
    for (; i < n; ++i) {
        float v = sp[i];
        if (v != v) dp[i] = nan_c;
        else if (v == std::numeric_limits<float>::infinity()) dp[i] = pv;
        else if (v == -std::numeric_limits<float>::infinity()) dp[i] = nv;
        else dp[i] = v;
    }
}

__attribute__((target("avx2"), noinline))
static void nan_to_num_f32_sweep(float* __restrict dp, const float* __restrict sp, int64_t n,
                                 float nan_c, float pv, float nv) {
    int64_t i = 0;
    const __m256 vnan = _mm256_set1_ps(nan_c);
    const __m256 vpos = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    const __m256 vneg = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    const __m256 vpv = _mm256_set1_ps(pv);
    const __m256 vnv = _mm256_set1_ps(nv);
#define TP_NTN_FIX(dst_, src_)                                                    \
    do {                                                                          \
        __m256 _r = _mm256_blendv_ps((src_), vnan,                                \
                                     _mm256_cmp_ps((src_), (src_), _CMP_UNORD_Q)); \
        _r = _mm256_blendv_ps(_r, vpv, _mm256_cmp_ps((src_), vpos, _CMP_EQ_OQ));  \
        (dst_) = _mm256_blendv_ps(_r, vnv, _mm256_cmp_ps((src_), vneg, _CMP_EQ_OQ)); \
    } while (0)
    // Pure FP-domain finite-block check (5 FP ops, zero INT<->FP domain crossings).
    for (; i + 32 <= n; i += 32) {
        const __m256 v0 = _mm256_loadu_ps(sp + i);
        const __m256 v1 = _mm256_loadu_ps(sp + i + 8);
        const __m256 v2 = _mm256_loadu_ps(sp + i + 16);
        const __m256 v3 = _mm256_loadu_ps(sp + i + 24);
        const __m256 sum = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
        const __m256 diff = _mm256_sub_ps(sum, sum);
        if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(diff, diff, _CMP_UNORD_Q)) == 0, 1)) {
            _mm256_storeu_ps(dp + i,      v0);
            _mm256_storeu_ps(dp + i + 8,  v1);
            _mm256_storeu_ps(dp + i + 16, v2);
            _mm256_storeu_ps(dp + i + 24, v3);
        } else {
            __m256 r0, r1, r2, r3;
            TP_NTN_FIX(r0, v0);
            TP_NTN_FIX(r1, v1);
            TP_NTN_FIX(r2, v2);
            TP_NTN_FIX(r3, v3);
            _mm256_storeu_ps(dp + i,      r0);
            _mm256_storeu_ps(dp + i + 8,  r1);
            _mm256_storeu_ps(dp + i + 16, r2);
            _mm256_storeu_ps(dp + i + 24, r3);
        }
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(sp + i);
        __m256 r;
        TP_NTN_FIX(r, v);
        _mm256_storeu_ps(dp + i, r);
    }
#undef TP_NTN_FIX
    for (; i < n; ++i) {
        float v = sp[i];
        if (v != v) dp[i] = nan_c;
        else if (v == std::numeric_limits<float>::infinity()) dp[i] = pv;
        else if (v == -std::numeric_limits<float>::infinity()) dp[i] = nv;
        else dp[i] = v;
    }
}
#elif defined(__aarch64__)
static inline float32x4_t nan_to_num_fix_neon(float32x4_t v, float32x4_t vnan,
                                              float32x4_t vpos, float32x4_t vneg,
                                              float32x4_t vpv, float32x4_t vnv) {
    const uint32x4_t is_nan = vmvnq_u32(vceqq_f32(v, v));
    float32x4_t r = vbslq_f32(is_nan, vnan, v);
    r = vbslq_f32(vceqq_f32(v, vpos), vpv, r);
    r = vbslq_f32(vceqq_f32(v, vneg), vnv, r);
    return r;
}

__attribute__((noinline))
static void nan_to_num_f32_sweep_neon(float* __restrict dp, const float* __restrict sp, int64_t n,
                                      float nan_c, float pv, float nv) {
    const float32x4_t vnan = vdupq_n_f32(nan_c);
    const float32x4_t vpos = vdupq_n_f32(std::numeric_limits<float>::infinity());
    const float32x4_t vneg = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    const float32x4_t vpv = vdupq_n_f32(pv);
    const float32x4_t vnv = vdupq_n_f32(nv);
    const float* s = sp;
    float* d = dp;
    const float* const end = sp + (n & ~int64_t(15));
    const bool do_pf = (n > 131072);
    for (; s < end; s += 16, d += 16) {
        if (do_pf) __builtin_prefetch(s + 128, 0, 1);
        const float32x4_t v0 = vld1q_f32(s);
        const float32x4_t v1 = vld1q_f32(s + 4);
        const float32x4_t v2 = vld1q_f32(s + 8);
        const float32x4_t v3 = vld1q_f32(s + 12);
        const float32x4_t sum = vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3));
        const float32x4_t diff = vsubq_f32(sum, sum);
        if (__builtin_expect(vminvq_u32(vceqq_f32(diff, diff)) != 0, 1)) {
            vst1q_f32(d,      v0);
            vst1q_f32(d + 4,  v1);
            vst1q_f32(d + 8,  v2);
            vst1q_f32(d + 12, v3);
        } else {
            const float32x4_t r0 = nan_to_num_fix_neon(v0, vnan, vpos, vneg, vpv, vnv);
            const float32x4_t r1 = nan_to_num_fix_neon(v1, vnan, vpos, vneg, vpv, vnv);
            const float32x4_t r2 = nan_to_num_fix_neon(v2, vnan, vpos, vneg, vpv, vnv);
            const float32x4_t r3 = nan_to_num_fix_neon(v3, vnan, vpos, vneg, vpv, vnv);
            vst1q_f32(d,      r0);
            vst1q_f32(d + 4,  r1);
            vst1q_f32(d + 8,  r2);
            vst1q_f32(d + 12, r3);
        }
    }
    int64_t i = static_cast<int64_t>(end - sp);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(sp + i);
        vst1q_f32(dp + i, nan_to_num_fix_neon(v, vnan, vpos, vneg, vpv, vnv));
    }
    for (; i < n; ++i) {
        float v = sp[i];
        if (v != v) dp[i] = nan_c;
        else if (v == std::numeric_limits<float>::infinity()) dp[i] = pv;
        else if (v == -std::numeric_limits<float>::infinity()) dp[i] = nv;
        else dp[i] = v;
    }
}
#endif  // __x86_64__ / __aarch64__

Tensor nan_to_num_cpu(const Tensor& self, const Scalar& nan,
                      const std::optional<Scalar>& posinf, const std::optional<Scalar>& neginf) {
    Tensor contig_buf;
    const Tensor& sc = self.is_contiguous() ? self : (contig_buf = self.contiguous());
    Tensor out = self.device().is_cpu()
        ? alloc_contiguous_cpu_ops(self, self.dtype())
        : Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
    int64_t n = self.numel();
    if (n == 0) return out;
    double nan_v = nan.toDouble();
    bool has_pos = posinf.has_value(), has_neg = neginf.has_value();
    double pos_v = has_pos ? posinf->toDouble() : std::numeric_limits<double>::infinity();
    double neg_v = has_neg ? neginf->toDouble() : -std::numeric_limits<double>::infinity();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (self.dtype() == DType::Float32) {
        const bool use_avx512 = vecunary::avx512_available();
        const bool use_avx2 = !use_avx512 && vecunary::avx2_available();
        if (use_avx512 || use_avx2) {
            float* dp = out.data_ptr<float>();
            const float* sp = sc.data_ptr<float>();
            const float nan_c = static_cast<float>(nan_v);
            const float pv = has_pos ? static_cast<float>(pos_v)
                                     : std::numeric_limits<float>::max();
            const float nv = has_neg ? static_cast<float>(neg_v)
                                     : std::numeric_limits<float>::lowest();
            if (n <= GRAIN_SIZE) {
                if (use_avx512) nan_to_num_f32_sweep_avx512(dp, sp, n, nan_c, pv, nv);
                else nan_to_num_f32_sweep(dp, sp, n, nan_c, pv, nv);
            } else {
                parallel_for(0, n, 2048, [&](int64_t b, int64_t e) {
                    if (use_avx512) nan_to_num_f32_sweep_avx512(dp + b, sp + b, e - b, nan_c, pv, nv);
                    else nan_to_num_f32_sweep(dp + b, sp + b, e - b, nan_c, pv, nv);
                });
            }
            return out;
        }
    }
#elif defined(__aarch64__)
    if (self.dtype() == DType::Float32) {
        float* dp = out.data_ptr<float>();
        const float* sp = sc.data_ptr<float>();
        const float nan_c = static_cast<float>(nan_v);
        const float pv = has_pos ? static_cast<float>(pos_v)
                                 : std::numeric_limits<float>::max();
        const float nv = has_neg ? static_cast<float>(neg_v)
                                 : std::numeric_limits<float>::lowest();
        if (n <= GRAIN_SIZE) {
            nan_to_num_f32_sweep_neon(dp, sp, n, nan_c, pv, nv);
        } else {
            parallel_for(0, n, 2048, [&](int64_t b, int64_t e) {
                nan_to_num_f32_sweep_neon(dp + b, sp + b, e - b, nan_c, pv, nv);
            });
        }
        return out;
    }
#endif
#define TP_NTN_CASE(ctype, name_) \
    case DType::name_: { \
        const ctype* sp = sc.data_ptr<ctype>(); \
        ctype* dp = out.data_ptr<ctype>(); \
        ctype pv, nv; \
        if (has_pos) pv = static_cast<ctype>(pos_v); \
        else pv = std::numeric_limits<ctype>::max(); \
        if (has_neg) nv = static_cast<ctype>(neg_v); \
        else nv = std::numeric_limits<ctype>::lowest(); \
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) { \
            for (int64_t i = b; i < e; ++i) { \
                ctype v = sp[i]; \
                if constexpr (is_float_lane_v<ctype>) { \
                    double dv = static_cast<double>(v); \
                    if (dv != dv) v = static_cast<ctype>(nan_v); \
                    else if (v == std::numeric_limits<ctype>::infinity()) v = pv; \
                    else if (v == -std::numeric_limits<ctype>::infinity()) v = nv; \
                } \
                dp[i] = v; \
            } \
        }); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_NTN_CASE)
        default: TP_THROW(TypeError, "nan_to_num: unsupported dtype");
    }
#undef TP_NTN_CASE
    return out;
}

// One arithmetic per map, held by both the form that allocates its answer and
// the form that is handed one, so the two can never answer differently.
struct XlogyPair {
    template <typename T>
    T operator()(T x, T y) const {
        return tensorplay::special_math::calc_xlogy(x, y);
    }
};
// The pairwise maps below answer at the width of the operands they are
// handed: the flat loop over a Float32 pair reads single-precision values,
// so the answer has to be computed at that width too.  A map that always
// computed in double precision would pay for a double-precision call per
// element and then narrow the answer, which is the whole cost of the map.
struct LogAddExpPair {
    template <typename T>
    T operator()(T x, T y) const {
        T m = std::max(x, y);
        if (m == -std::numeric_limits<T>::infinity()) return m;
        if (m != m) return m;  // NaN propagates
        return m + std::log1p(std::exp(-std::fabs(x - y)));
    }
};
struct LogAddExp2Pair {
    template <typename T>
    T operator()(T x, T y) const {
        T m = std::max(x, y);
        if (m == -std::numeric_limits<T>::infinity()) return m;
        if (m != m) return m;
        // Scaling by one over the natural logarithm, not dividing by it: the
        // vector fold carries the same constant, so both widths of the map
        // answer with the same operations.
        return m + std::log1p(std::exp2(-std::fabs(x - y))) *
                       static_cast<T>(1.4426950408889634073599246810018921L);
    }
};
struct CopysignPair {
    double operator()(double x, double y) const { return std::copysign(x, y); }
};
struct HypotPair {
    template <typename T>
    T operator()(T x, T y) const { return std::hypot(x, y); }
};
struct Atan2Pair {
    template <typename T>
    T operator()(T x, T y) const { return std::atan2(x, y); }
};

Tensor xlogy_cpu(const Tensor& a, const Tensor& b) {
    return pair_math_kernel<vecbinary::BOp::Xlogy>(a, b, XlogyPair{}, "xlogy");
}
Tensor& xlogy_out_cpu(const Tensor& a, const Tensor& b, Tensor& out) {
    return pair_math_out_kernel<vecbinary::BOp::Xlogy>(a, b, out, XlogyPair{}, "xlogy");
}
// The same pairing for fmod and the modulo built on it.  Integral operands
// keep their own semantics and stay on the flat map, as do pairs that are
// broadcast, mixed-width, or not packed; the floating pairs that do fit are
// answered a vector at a time.
template <vecbinary::BOp op, typename F>
static Tensor fmod_like_pair_kernel(const Tensor& a, const Tensor& b, F f,
                                    const char* name) {
    if (pair_vector_takes(a, b)) return pair_math_alloc<op>(a, b);
    return binary_same_kernel(a, b, f, name);
}

Tensor logaddexp_cpu(const Tensor& a, const Tensor& b) {
    return pair_math_kernel<vecbinary::BOp::LogAddExp>(
        a, b, LogAddExpPair{}, "logaddexp");
}
Tensor& logaddexp_out_cpu(const Tensor& a, const Tensor& b, Tensor& out) {
    return pair_math_out_kernel<vecbinary::BOp::LogAddExp>(
        a, b, out, LogAddExpPair{}, "logaddexp");
}
Tensor logaddexp2_cpu(const Tensor& a, const Tensor& b) {
    return pair_math_kernel<vecbinary::BOp::LogAddExp2>(
        a, b, LogAddExp2Pair{}, "logaddexp2");
}
Tensor& logaddexp2_out_cpu(const Tensor& a, const Tensor& b, Tensor& out) {
    return pair_math_out_kernel<vecbinary::BOp::LogAddExp2>(
        a, b, out, LogAddExp2Pair{}, "logaddexp2");
}
Tensor copysign_cpu(const Tensor& a, const Tensor& b) {
    return pair_math_kernel<vecbinary::BOp::CopySign>(a, b, CopysignPair{},
                                                      "copysign");
}
Tensor& copysign_out_cpu(const Tensor& a, const Tensor& b, Tensor& out) {
    return pair_math_out_kernel<vecbinary::BOp::CopySign>(
        a, b, out, CopysignPair{}, "copysign");
}
Tensor copysign_scalar_cpu(const Tensor& self, const Scalar& other) {
    // The sign comes from the scalar alone, so the divisor width never
    // participates in promotion -- Float32 carries every sign bit exactly.
    return copysign_cpu(self, Tensor::full({}, other, DType::Float32, self.device()));
}
Tensor hypot_cpu(const Tensor& a, const Tensor& b) {
    return pair_math_kernel<vecbinary::BOp::Hypot>(a, b, HypotPair{}, "hypot");
}
Tensor& hypot_out_cpu(const Tensor& a, const Tensor& b, Tensor& out) {
    return pair_math_out_kernel<vecbinary::BOp::Hypot>(a, b, out, HypotPair{},
                                                        "hypot");
}

Tensor atan2_cpu(const Tensor& a, const Tensor& b) {
    return pair_math_kernel<vecbinary::BOp::Atan2>(a, b, Atan2Pair{}, "atan2");
}
Tensor& atan2_out_cpu(const Tensor& a, const Tensor& b, Tensor& out) {
    return pair_math_out_kernel<vecbinary::BOp::Atan2>(a, b, out, Atan2Pair{},
                                                        "atan2");
}
// One representable step from `from` toward `to`, taken in the 16-bit layout the
// reduced widths share.  Clearing the sign bit leaves a pattern that grows with
// the magnitude, so a step away from zero is one increment of that pattern and a
// step toward zero one decrement, with the sign carried through.  Stepping such
// a value at Float32 instead moves it by a float ulp -- a distance no half or
// bfloat16 value is even that far away from where it started.
template <typename T>
inline T step_toward16(T from, T to) {
    using Bits = uint16_t;
    static constexpr Bits kSign = static_cast<Bits>(1) << 15;
    if (std::isnan(static_cast<float>(from)) || std::isnan(static_cast<float>(to))) {
        return std::numeric_limits<T>::quiet_NaN();
    }
    Bits f = from.x;
    const Bits t = to.x;
    if (f == t) return from;
    const Bits abs_f = static_cast<Bits>(f & ~kSign);
    const Bits abs_t = static_cast<Bits>(t & ~kSign);
    if (abs_f == 0) {
        // Two zeros differ only in sign, so the answer is the one the step heads
        // for; a zero stepping toward a value of either sign leaves by the
        // smallest subnormal carrying that sign.
        if (abs_t == 0) return to;
        return T(static_cast<unsigned short>((t & kSign) | static_cast<Bits>(1)),
                 T::from_bits());
    }
    f = (abs_f > abs_t || ((f ^ t) & kSign)) ? static_cast<Bits>(f - 1)
                                             : static_cast<Bits>(f + 1);
    return T(static_cast<unsigned short>(f), T::from_bits());
}

// The step in whatever width the buffers hold: Float32 and Float64 have one in
// the library, the reduced widths are stepped bit by bit above.
template <typename T>
inline T step_toward(T from, T to) {
    if constexpr (std::is_same_v<T, Half> || std::is_same_v<T, BFloat16>) {
        return step_toward16(from, to);
    } else {
        return std::nextafter(from, to);
    }
}

// The step at the widths that have a vector form: the library answers eight
// (or four) lanes at a time, and the tail takes the element-wise step.  The
// reduced widths have no such form -- a step there is an increment of the
// 16-bit layout, which the walk above takes lane by lane.
#if defined(TP_VECBINARY_SLEEF)
__attribute__((target("avx2,fma")))
void nextafter_f32_avx2(const float* a, const float* b, float* d, int64_t n) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(d + i,
                         Sleef_nextafterf8(_mm256_loadu_ps(a + i),
                                           _mm256_loadu_ps(b + i)));
        _mm256_storeu_ps(d + i + 8,
                         Sleef_nextafterf8(_mm256_loadu_ps(a + i + 8),
                                           _mm256_loadu_ps(b + i + 8)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(d + i,
                         Sleef_nextafterf8(_mm256_loadu_ps(a + i),
                                           _mm256_loadu_ps(b + i)));
    }
    for (; i < n; ++i) d[i] = std::nextafter(a[i], b[i]);
}

__attribute__((target("avx2,fma")))
void nextafter_f64_avx2(const double* a, const double* b, double* d,
                        int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_pd(d + i,
                         Sleef_nextafterd4(_mm256_loadu_pd(a + i),
                                           _mm256_loadu_pd(b + i)));
        _mm256_storeu_pd(d + i + 4,
                         Sleef_nextafterd4(_mm256_loadu_pd(a + i + 4),
                                           _mm256_loadu_pd(b + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(d + i,
                         Sleef_nextafterd4(_mm256_loadu_pd(a + i),
                                           _mm256_loadu_pd(b + i)));
    }
    for (; i < n; ++i) d[i] = std::nextafter(a[i], b[i]);
}
#endif

template <typename T>
void nextafter_fill(const Tensor& ac, const Tensor& bc, Tensor& out) {
    const T* ap = ac.data_ptr<T>();
    const T* bp = bc.data_ptr<T>();
    T* dp = out.data_ptr<T>();
    const int64_t n = out.numel();
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) dp[i] = step_toward<T>(ap[i], bp[i]);
    });
}

Tensor nextafter_kernel(const Tensor& a, const Tensor& b,
                        const Tensor* destination = nullptr) {
    if (a.device() != b.device()) {
        TP_THROW(DeviceMismatchError, "nextafter", ": inputs must be on the same device");
    }
    // The step happens in the element dtype: one taken at Double rounds a
    // Float32 value straight back to where it started once the answer narrows.
    std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(a.shape()),
        static_cast<std::vector<int64_t>>(b.shape()));
    DType dt = promoteTypes(a.dtype(), b.dtype());
    if (!isFloatingType(dt)) dt = DType::Float32;
#if defined(TP_VECBINARY_SLEEF)
    // The packed same-width pair answers several lanes at a time; a broadcast,
    // a mixed width, a reduced width and a caller-supplied destination all
    // keep the element-wise form below.
    if (destination == nullptr && vecbinary::avx2_available() &&
        a.dtype() == dt && b.dtype() == dt && a.shape() == b.shape() &&
        (dt == DType::Float32 || dt == DType::Float64) &&
        a.is_contiguous() && b.is_contiguous()) {
        Tensor out = Tensor::empty(out_shape, dt, a.device());
        const int64_t n = out.numel();
        if (n > 0) {
            if (dt == DType::Float32) {
                nextafter_f32_avx2(a.data_ptr<float>(), b.data_ptr<float>(),
                                   out.data_ptr<float>(), n);
            } else {
                nextafter_f64_avx2(a.data_ptr<double>(), b.data_ptr<double>(),
                                   out.data_ptr<double>(), n);
            }
        }
        return out;
    }
#endif
    Tensor ac = a.to(dt).expand(out_shape).contiguous();
    Tensor bc = b.to(dt).expand(out_shape).contiguous();
    Tensor out = destination != nullptr
                     ? *destination
                     : Tensor::empty(out_shape, dt, a.device());
    switch (dt) {
        case DType::Float64: nextafter_fill<double>(ac, bc, out); break;
        case DType::Float32: nextafter_fill<float>(ac, bc, out); break;
        case DType::Float16: nextafter_fill<Half>(ac, bc, out); break;
        case DType::BFloat16: nextafter_fill<BFloat16>(ac, bc, out); break;
        default: TP_THROW(TypeError, "nextafter: unsupported dtype");
    }
    return out;
}

// Whether the stepping loop can fill the caller's tensor itself instead of
// making one that is copied over afterwards.  Every float width is addressable
// here -- the reduced ones step in their own layout -- so the destination only
// has to be packed, carry the promoted width, hold the broadcast shape, and not
// be a second window over the bytes the loop reads.
static bool nextafter_takes(const Tensor& a, const Tensor& b, const Tensor& out) {
    const DType lhs = a.dtype(), rhs = b.dtype();
    if (isComplexType(lhs) || isComplexType(rhs) ||
        isQuantizedType(lhs) || isQuantizedType(rhs)) {
        return false;
    }
    DType dt = promoteTypes(lhs, rhs);
    if (isComplexType(dt) || isQuantizedType(dt)) {
        return false;
    }
    if (!isFloatingType(dt)) dt = DType::Float32;
    const std::vector<int64_t> shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(a.shape()),
        static_cast<std::vector<int64_t>>(b.shape()));
    return destination_takes_flat(out, a.device(), dt, shape, a, b);
}

Tensor nextafter_cpu(const Tensor& a, const Tensor& b) {
    return nextafter_kernel(a, b);
}
Tensor& nextafter_out_cpu(const Tensor& a, const Tensor& b, Tensor& out) {
    if (nextafter_takes(a, b, out)) {
        nextafter_kernel(a, b, &out);
        return out;
    }
    return write_out(out, nextafter_cpu(a, b));
}
// The three integer-pair maps are held once, by both the form that allocates
// its answer and the form that is handed one.
struct GcdPair {
    template <typename T>
    inline T operator()(T x, T y) const {
        long long ux = static_cast<long long>(x < T(0) ? -x : x);
        long long uy = static_cast<long long>(y < T(0) ? -y : y);
        while (uy) { long long t = ux % uy; ux = uy; uy = t; }
        return static_cast<T>(ux);
    }
};
struct LcmPair {
    template <typename T>
    inline T operator()(T x, T y) const {
        long long ux = static_cast<long long>(static_cast<float>(x) < 0.0f ? -x : x);
        long long uy = static_cast<long long>(static_cast<float>(y) < 0.0f ? -y : y);
        long long g = ux, t2 = uy;
        while (t2) { long long t3 = g % t2; g = t2; t2 = t3; }
        if (g == 0) return static_cast<T>(0);
        return static_cast<T>(ux / g * uy);
    }
};
struct HeavisidePair {
    template <typename T>
    inline T operator()(T x, T v) const {
        // A value that compares with neither zero nor a positive number --
        // a NaN -- answers zero, the same as a negative operand.
        double xd = static_cast<double>(x);
        if (xd > 0.0) return static_cast<T>(1);
        if (xd == 0.0) return static_cast<T>(v);
        return static_cast<T>(0);
    }
};

// gcd and lcm are defined on whole numbers only; the check is shared so both
// spellings of the answer reject the same operand pairs.
static void require_integral_pair(const Tensor& a, const Tensor& b, const char* name) {
    if (isFloatingType(promoteTypes(a.dtype(), b.dtype()))) {
        TP_THROW(TypeError, name, " only supports integral tensors");
    }
}

Tensor gcd_cpu(const Tensor& a, const Tensor& b) {
    require_integral_pair(a, b, "gcd");
    return binary_same_kernel(a, b, GcdPair{}, "gcd");
}
Tensor& gcd_out_cpu(const Tensor& a, const Tensor& b, Tensor& out) {
    require_integral_pair(a, b, "gcd");
    return binary_same_out_kernel(a, b, out, gcd_cpu, GcdPair{});
}
Tensor lcm_cpu(const Tensor& a, const Tensor& b) {
    require_integral_pair(a, b, "lcm");
    return binary_same_kernel(a, b, LcmPair{}, "lcm");
}
Tensor& lcm_out_cpu(const Tensor& a, const Tensor& b, Tensor& out) {
    require_integral_pair(a, b, "lcm");
    return binary_same_out_kernel(a, b, out, lcm_cpu, LcmPair{});
}
Tensor heaviside_cpu(const Tensor& a, const Tensor& values) {
    return binary_same_kernel(a, values, HeavisidePair{}, "heaviside");
}
Tensor& heaviside_out_cpu(const Tensor& a, const Tensor& values, Tensor& out) {
    return binary_same_out_kernel(a, values, out, heaviside_cpu, HeavisidePair{});
}

// ===========================================================================
// Clamp family
// ===========================================================================

namespace clamp_row {
#if defined(__x86_64__)
inline bool avx512_ok() {
    static const bool ok = __builtin_cpu_supports("avx512f") != 0 &&
                           __builtin_cpu_supports("avx512vl") != 0 &&
                           __builtin_cpu_supports("avx512dq") != 0;
    return ok;
}

// NaN propagation: the finite bound is the first source of max/min so a NaN
// lane (second source) flows through untouched, matching the scalar ternary.
__attribute__((target("avx512f")))
inline void f32_512(const float* in, float* out, int64_t n, float lo, float hi) {
    const __m512 vlo = _mm512_set1_ps(lo), vhi = _mm512_set1_ps(hi);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(in + i);
        v = _mm512_min_ps(vhi, _mm512_max_ps(vlo, v));
        _mm512_storeu_ps(out + i, v);
    }
    for (; i < n; ++i) {
        float v = in[i];
        v = v < lo ? lo : v;
        v = v > hi ? hi : v;
        out[i] = v;
    }
}

__attribute__((target("avx512f")))
inline void f64_512(const double* in, double* out, int64_t n, double lo, double hi) {
    const __m512d vlo = _mm512_set1_pd(lo), vhi = _mm512_set1_pd(hi);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512d v = _mm512_loadu_pd(in + i);
        v = _mm512_min_pd(vhi, _mm512_max_pd(vlo, v));
        _mm512_storeu_pd(out + i, v);
    }
    for (; i < n; ++i) {
        double v = in[i];
        v = v < lo ? lo : v;
        v = v > hi ? hi : v;
        out[i] = v;
    }
}

inline bool avx2_ok() {
    static const bool ok = __builtin_cpu_supports("avx2") != 0;
    return ok;
}

// AVX2 twins of the helpers above, selected when the 512-bit path is
// unavailable. The bound order matches so NaN lanes flow through the same
// way.
__attribute__((target("avx2")))
inline void f32_256(const float* in, float* out, int64_t n, float lo, float hi) {
    const __m256 vlo = _mm256_set1_ps(lo), vhi = _mm256_set1_ps(hi);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(in + i);
        v = _mm256_min_ps(vhi, _mm256_max_ps(vlo, v));
        _mm256_storeu_ps(out + i, v);
    }
    for (; i < n; ++i) {
        float v = in[i];
        v = v < lo ? lo : v;
        v = v > hi ? hi : v;
        out[i] = v;
    }
}

__attribute__((target("avx2")))
inline void f64_256(const double* in, double* out, int64_t n, double lo, double hi) {
    const __m256d vlo = _mm256_set1_pd(lo), vhi = _mm256_set1_pd(hi);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(in + i);
        v = _mm256_min_pd(vhi, _mm256_max_pd(vlo, v));
        _mm256_storeu_pd(out + i, v);
    }
    for (; i < n; ++i) {
        double v = in[i];
        v = v < lo ? lo : v;
        v = v > hi ? hi : v;
        out[i] = v;
    }
}
// Elementwise bound clamps for the .Tensor overloads: each lane compares
// against its own bound.  The target attribute is what keeps the lane loop;
// the translation unit compiles without the ISA.
__attribute__((target("avx2,fma"), noinline))
static void f32_256_elementwise(const float* in, const float* b, float* out,
                                int64_t n, bool is_min) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(in + i);
        const __m256 m = _mm256_loadu_ps(b + i);
        // The lane select repeats the scalar form exactly -- a NaN bound or
        // a NaN input compares false and keeps the input lane.
        const __m256 mask = is_min ? _mm256_cmp_ps(m, x, _CMP_GT_OQ)
                                   : _mm256_cmp_ps(m, x, _CMP_LT_OQ);
        _mm256_storeu_ps(out + i, _mm256_blendv_ps(x, m, mask));
    }
    for (; i < n; ++i) {
        out[i] = is_min ? (in[i] > b[i] ? in[i] : b[i])
                        : (in[i] < b[i] ? in[i] : b[i]);
    }
}
#endif  // __x86_64__

}  // namespace clamp_row

namespace {
// Shared contiguous implementation: one streaming pass, no intermediate
// tensor, bounds applied together.  NaN input stays NaN (comparisons are
// false), matching the per-bound ternary kernels below.
template <typename T>
Tensor clamp_range_contig(const Tensor& self, T lo, T hi, bool has_lo, bool has_hi) {
    Tensor self_c = self.contiguous();
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
    const T* in = self_c.data_ptr<T>();
    T* out = result.data_ptr<T>();
    const int64_t n = self_c.numel();
    tensorplay::parallel::parallel_for(0, n, 8192, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) {
            T v = in[i];
            if (has_lo && v < lo) v = lo;
            if (has_hi && v > hi) v = hi;
            out[i] = v;
        }
    });
    return result;
}
}  // namespace

Tensor clamp_min_scalar_cpu(const Tensor& self, Scalar min) {
    if (self.dtype() == DType::Float32 && self.is_contiguous()) {
        Tensor self_c = self.contiguous();
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
        float lo = static_cast<float>(min.toDouble());
        const float* in = self_c.data_ptr<float>();
        float* out = result.data_ptr<float>();
        const int64_t n = self_c.numel();
#if defined(__x86_64__)
        if (clamp_row::avx512_ok()) {
            tensorplay::parallel::parallel_for(0, n, 8192, [&](int64_t b, int64_t e) {
                clamp_row::f32_512(in + b, out + b, e - b, lo,
                                   std::numeric_limits<float>::infinity());
            });
            return result;
        }
        if (clamp_row::avx2_ok()) {
            tensorplay::parallel::parallel_for(0, n, 8192, [&](int64_t b, int64_t e) {
                clamp_row::f32_256(in + b, out + b, e - b, lo,
                                   std::numeric_limits<float>::infinity());
            });
            return result;
        }
#endif
        tensorplay::parallel::parallel_for(0, n, 8192, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) out[i] = in[i] < lo ? lo : in[i];
        });
        return result;
    }
    double lo = min.toDouble();
    return dtype_unary_kernel(self, [lo](auto x) -> decltype(x) {
        using T = decltype(x);
        return static_cast<double>(x) < lo ? static_cast<T>(lo) : static_cast<T>(x);
    }, "clamp_min");
}
Tensor clamp_max_scalar_cpu(const Tensor& self, Scalar max) {
    if (self.dtype() == DType::Float32 && self.is_contiguous()) {
        Tensor self_c = self.contiguous();
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
        float hi = static_cast<float>(max.toDouble());
        const float* in = self_c.data_ptr<float>();
        float* out = result.data_ptr<float>();
        const int64_t n = self_c.numel();
#if defined(__x86_64__)
        if (clamp_row::avx512_ok()) {
            tensorplay::parallel::parallel_for(0, n, 8192, [&](int64_t b, int64_t e) {
                clamp_row::f32_512(in + b, out + b, e - b,
                                   -std::numeric_limits<float>::infinity(), hi);
            });
            return result;
        }
        if (clamp_row::avx2_ok()) {
            tensorplay::parallel::parallel_for(0, n, 8192, [&](int64_t b, int64_t e) {
                clamp_row::f32_256(in + b, out + b, e - b,
                                   -std::numeric_limits<float>::infinity(), hi);
            });
            return result;
        }
#endif
        tensorplay::parallel::parallel_for(0, n, 8192, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) out[i] = in[i] > hi ? hi : in[i];
        });
        return result;
    }
    double hi = max.toDouble();
    return dtype_unary_kernel(self, [hi](auto x) -> decltype(x) {
        using T = decltype(x);
        return static_cast<double>(x) > hi ? static_cast<T>(hi) : static_cast<T>(x);
    }, "clamp_max");
}
Tensor clamp_min_tensor_cpu(const Tensor& self, const Tensor& min) {
    // Contiguous float pairs clamp in one vector pass with per-lane bounds;
    // the scalar lambda fallback pays a libm-double round trip per element.
#if defined(__x86_64__)
    if (self.dtype() == DType::Float32 && self.is_contiguous() &&
        min.is_contiguous() && self.numel() == min.numel()) {
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                                      self.dtype(), self.device());
        clamp_row::f32_256_elementwise(self.data_ptr<float>(), min.data_ptr<float>(),
                                       result.data_ptr<float>(), self.numel(), true);
        return result;
    }
#endif
    return binary_same_kernel(self, min, [](auto x, auto m) -> decltype(x) {
        using T = decltype(x);
        return static_cast<double>(m) > static_cast<double>(x) ? static_cast<T>(m) : static_cast<T>(x);
    }, "clamp_min");
}
Tensor clamp_max_tensor_cpu(const Tensor& self, const Tensor& max) {
#if defined(__x86_64__)
    if (self.dtype() == DType::Float32 && self.is_contiguous() &&
        max.is_contiguous() && self.numel() == max.numel()) {
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                                      self.dtype(), self.device());
        clamp_row::f32_256_elementwise(self.data_ptr<float>(), max.data_ptr<float>(),
                                       result.data_ptr<float>(), self.numel(), false);
        return result;
    }
#endif
    return binary_same_kernel(self, max, [](auto x, auto m) -> decltype(x) {
        using T = decltype(x);
        return static_cast<double>(m) < static_cast<double>(x) ? static_cast<T>(m) : static_cast<T>(x);
    }, "clamp_max");
}
Tensor clip_cpu(const Tensor& self, const std::optional<Scalar>& min, const std::optional<Scalar>& max) {
    if (min.has_value() && max.has_value()) {
        const double lo = min->toDouble();
        const double hi = max->toDouble();
        if (self.dtype() == DType::Float32 && self.is_contiguous()) {
            Tensor self_c = self.contiguous();
            Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
            const float lo32 = static_cast<float>(lo), hi32 = static_cast<float>(hi);
            const float* in = self_c.data_ptr<float>();
            float* out = result.data_ptr<float>();
            const int64_t n = self_c.numel();
#if defined(__x86_64__)
            if (clamp_row::avx512_ok()) {
                tensorplay::parallel::parallel_for(0, n, 8192, [&](int64_t b, int64_t e) {
                    clamp_row::f32_512(in + b, out + b, e - b, lo32, hi32);
                });
                return result;
            }
            if (clamp_row::avx2_ok()) {
                tensorplay::parallel::parallel_for(0, n, 8192, [&](int64_t b, int64_t e) {
                    clamp_row::f32_256(in + b, out + b, e - b, lo32, hi32);
                });
                return result;
            }
#endif
            tensorplay::parallel::parallel_for(0, n, 8192, [&](int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) {
                    float v = in[i];
                    v = v < lo32 ? lo32 : v;
                    v = v > hi32 ? hi32 : v;
                    out[i] = v;
                }
            });
            return result;
        }
        if (self.dtype() == DType::Float64 && self.is_contiguous()) {
            Tensor self_c = self.contiguous();
            Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
            const double* in = self_c.data_ptr<double>();
            double* out = result.data_ptr<double>();
            const int64_t n = self_c.numel();
#if defined(__x86_64__)
            if (clamp_row::avx512_ok()) {
                tensorplay::parallel::parallel_for(0, n, 8192, [&](int64_t b, int64_t e) {
                    clamp_row::f64_512(in + b, out + b, e - b, lo, hi);
                });
                return result;
            }
            if (clamp_row::avx2_ok()) {
                tensorplay::parallel::parallel_for(0, n, 8192, [&](int64_t b, int64_t e) {
                    clamp_row::f64_256(in + b, out + b, e - b, lo, hi);
                });
                return result;
            }
#endif
            tensorplay::parallel::parallel_for(0, n, 8192, [&](int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) {
                    double v = in[i];
                    v = v < lo ? lo : v;
                    v = v > hi ? hi : v;
                    out[i] = v;
                }
            });
            return result;
        }
        Tensor r = clamp_min_scalar_cpu(self, *min);
        return clamp_max_scalar_cpu(r, *max);
    }
    if (min.has_value()) return clamp_min_scalar_cpu(self, *min);
    if (max.has_value()) return clamp_max_scalar_cpu(self, *max);
    return self.clone();
}
Tensor& clamp__cpu(Tensor& self, const std::optional<Scalar>& min, const std::optional<Scalar>& max) {
    // The destination variant writes into the tensor itself, so the values
    // are computed where they belong instead of in a copy that is moved
    // over afterwards.
    tensorplay::detail::redispatch_clip_out_function(self, min, max, self);
    return self;
}

// ===========================================================================
// Activations
// ===========================================================================

// Inside the inclusive [-lambd, lambd] band the answer is zero, outside it the
// operand passes through.  The limit is read back through the element's own
// width, so a boundary value that only rounds there still compares exactly.
struct HardshrinkBand {
    double l;

    template <typename T>
    inline T operator()(T x) const {
        const double lt = static_cast<double>(static_cast<T>(l));
        double v = static_cast<double>(x);
        return (v >= -lt && v <= lt) ? static_cast<T>(0) : x;
    }
};

// One limit's distance outside the band, and zero inside it -- where zero keeps
// the sign the operand carried.
struct SoftshrinkBand {
    double l;

    template <typename T>
    inline T operator()(T x) const {
        const double lt = static_cast<double>(static_cast<T>(l));
        double v = static_cast<double>(x);
        if (v > lt) return static_cast<T>(v - lt);
        if (v < -lt) return static_cast<T>(v + lt);
        return static_cast<T>(v * 0.0);
    }
};

// Either shrink passes the incoming gradient through wherever the operand lies
// outside its band, and drops it inside.
struct ShrinkBandGrad {
    double l;

    template <typename T>
    inline T operator()(T g, T s) const {
        const double lt = static_cast<double>(static_cast<T>(l));
        double v = static_cast<double>(s);
        return (v >= -lt && v <= lt) ? static_cast<T>(0) : g;
    }
};

// The shrink maps are defined on the half, bfloat16, float and double
// elements.  A reduced-precision float has no band to compare against, and an
// integral, boolean or complex element has none either, so every other element
// is refused rather than answered in kind.
inline void check_shrink_dtype(const Tensor& self, const char* name) {
    const DType dtype = self.dtype();
    if (!isFloatingType(dtype) || isFloat8Type(dtype)) {
        TP_THROW(NotImplementedError, name, " not implemented for '",
                 scalarTypeName(dtype), "'");
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2"), noinline))
static void hardshrink_bf16_chunk(const uint16_t* src, uint16_t* dst,
                                   int64_t begin, int64_t end, uint16_t limit) {
    const __m256i magnitude_mask = _mm256_set1_epi16(0x7fff);
    const __m256i bound = _mm256_set1_epi16(static_cast<int16_t>(limit));
    int64_t i = begin;
    for (; i + 16 <= end; i += 16) {
        const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i magnitude = _mm256_and_si256(x, magnitude_mask);
        const __m256i outside = _mm256_cmpgt_epi16(magnitude, bound);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                            _mm256_and_si256(x, outside));
    }
    for (; i < end; ++i) {
        const uint16_t x = src[i];
        dst[i] = (x & 0x7fff) <= limit ? 0 : x;
    }
}
#endif

Tensor hardshrink_cpu(const Tensor& self, const Scalar& lambd, const Tensor* destination = nullptr) {
    check_shrink_dtype(self, "hardshrink");
    const double l = lambd.toDouble();
    if (!destination && self.dtype() == DType::Float32 && self.is_contiguous() &&
        self.device().is_cpu() && vecunary::vec_ready()) {
        return run_unary_f32_direct_ops(self, vecunary::VOp::Hardshrink,
                                        vecunary::VParams{l, 0.0, 0.0});
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (self.dtype() == DType::BFloat16 && l >= 0 && vecunary::avx2_available()) {
        Tensor input = self.contiguous();
        Tensor output = destination ? *destination : Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
        const uint16_t bound = detail::float_to_bfloat16_bits(static_cast<float>(l)) & 0x7fff;
        const auto* src = reinterpret_cast<const uint16_t*>(input.data_ptr<BFloat16>());
        auto* dst = reinterpret_cast<uint16_t*>(output.data_ptr<BFloat16>());
        parallel_for(0, input.numel(), GRAIN_SIZE, [&](int64_t b, int64_t e) {
            hardshrink_bf16_chunk(src, dst, b, e, bound);
        });
        return output;
    }
#endif
    return float_math_vec_kernel(self, HardshrinkBand{l}, "hardshrink",
                                 vecunary::VOp::Hardshrink,
                                 vecunary::VParams{l, 0.0, 0.0}, destination);
}
Tensor& hardshrink_out_cpu(const Tensor& self, const Scalar& lambd, Tensor& out) {
    check_shrink_dtype(self, "hardshrink");
    double l = lambd.toDouble();
    if (destination_takes_flat(out, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()), self)) {
        hardshrink_cpu(self, lambd, &out);
        return out;
    }
    return dtype_unary_out_kernel(
        self, out, [l](const Tensor& v) { return hardshrink_cpu(v, Scalar(l)); },
        HardshrinkBand{l}, "hardshrink");
}
Tensor softshrink_cpu(const Tensor& self, const Scalar& lambd) {
    check_shrink_dtype(self, "softshrink");
    return float_math_vec_kernel(self, SoftshrinkBand{lambd.toDouble()}, "softshrink",
                                 vecunary::VOp::Softshrink,
                                 vecunary::VParams{lambd.toDouble(), 0.0, 0.0});
}
Tensor& softshrink_out_cpu(const Tensor& self, const Scalar& lambd, Tensor& out) {
    check_shrink_dtype(self, "softshrink");
    double l = lambd.toDouble();
    if (destination_takes_flat(out, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()), self)) {
        float_math_vec_kernel(self, SoftshrinkBand{l}, "softshrink",
                              vecunary::VOp::Softshrink,
                              vecunary::VParams{l, 0.0, 0.0}, &out);
        return out;
    }
    return dtype_unary_out_kernel(
        self, out, [l](const Tensor& v) { return softshrink_cpu(v, Scalar(l)); },
        SoftshrinkBand{l}, "softshrink");
}
Tensor hardshrink_backward_cpu(const Tensor& grad_out, const Tensor& self, const Scalar& lambd) {
    check_shrink_dtype(self, "hardshrink_backward");
    return binary_same_kernel(grad_out, self,
                              ShrinkBandGrad{lambd.toDouble()}, "hardshrink_backward");
}
Tensor& hardshrink_backward_out_cpu(const Tensor& grad_out, const Tensor& self,
                                   const Scalar& lambd, Tensor& grad_input) {
    check_shrink_dtype(self, "hardshrink_backward");
    double l = lambd.toDouble();
    return binary_same_out_kernel(
        grad_out, self, grad_input,
        [l](const Tensor& g, const Tensor& s) {
            return hardshrink_backward_cpu(g, s, Scalar(l));
        },
        ShrinkBandGrad{l});
}
Tensor softshrink_backward_cpu(const Tensor& grad_output, const Tensor& self, const Scalar& lambd) {
    check_shrink_dtype(self, "softshrink_backward");
    return binary_same_kernel(grad_output, self,
                              ShrinkBandGrad{lambd.toDouble()}, "softshrink_backward");
}
Tensor& softshrink_backward_out_cpu(const Tensor& grad_output, const Tensor& self,
                                    const Scalar& lambd, Tensor& grad_input) {
    check_shrink_dtype(self, "softshrink_backward");
    double l = lambd.toDouble();
    return binary_same_out_kernel(
        grad_output, self, grad_input,
        [l](const Tensor& g, const Tensor& s) {
            return softshrink_backward_cpu(g, s, Scalar(l));
        },
        ShrinkBandGrad{l});
}
// The saved forward answer of sigmoid is itself the derivative's input:
// grad * output * (1 - output).
struct SigmoidGradPair {
    template <typename T>
    inline T operator()(T g, T o) const {
        return g * o * (static_cast<T>(1) - o);
    }
};
// The saved forward answer of tanh: grad * (1 - output^2).
struct TanhGradPair {
    template <typename T>
    inline T operator()(T g, T o) const {
        return g * (static_cast<T>(1) - o * o);
    }
};
// grad / (x (1-x)) inside [0,1], NaN outside, and grad*inf at exact 0/1; with
// eps >= 0 the values outside [eps, 1-eps] -- compared at the element's own
// width, because the bound is read back through it -- are masked to zero.
struct LogitGradPair {
    double e;

    template <typename T>
    inline T operator()(T g, T s) const {
        const T zero = static_cast<T>(0);
        const T one = static_cast<T>(1);
        if (e < 0) {
            if (s < zero || s > one) return std::numeric_limits<T>::quiet_NaN();
            if (s == zero || s == one) return g * std::numeric_limits<T>::infinity();
            return g / (s * (one - s));
        }
        const T lo = static_cast<T>(e);
        const T hi = one - lo;
        if (s < lo || s > hi) return zero;
        if (s == zero || s == one) return g * std::numeric_limits<T>::infinity();
        return g / (s * (one - s));
    }
};

Tensor sigmoid_backward_cpu(const Tensor& grad_output, const Tensor& output) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (ops_cpu_has_avx2f() && grad_output.device() == output.device() &&
        grad_output.dtype() == output.dtype() &&
        (grad_output.dtype() == DType::Float32 || grad_output.dtype() == DType::Float64) &&
        grad_output.is_contiguous() && output.is_contiguous() &&
        grad_output.shape() == output.shape()) {
        Tensor out = Tensor::empty(
            static_cast<std::vector<int64_t>>(grad_output.shape()),
            grad_output.dtype(), grad_output.device());
        const int64_t n = out.numel();
        if (n == 0) return out;
        if (grad_output.dtype() == DType::Float32) {
            const float* gp = grad_output.data_ptr<float>();
            const float* op = output.data_ptr<float>();
            float* dp = out.data_ptr<float>();
            parallel_for(0, n, kOpsArithGrain, [&](int64_t b, int64_t e) {
                sigmoid_bwd_f32_avx2(gp + b, op + b, dp + b, e - b);
            });
        } else {
            const double* gp = grad_output.data_ptr<double>();
            const double* op = output.data_ptr<double>();
            double* dp = out.data_ptr<double>();
            parallel_for(0, n, kOpsArithGrain, [&](int64_t b, int64_t e) {
                sigmoid_bwd_f64_avx2(gp + b, op + b, dp + b, e - b);
            });
        }
        return out;
    }
#endif
    return binary_same_kernel(grad_output, output, SigmoidGradPair{}, "sigmoid_backward");
}
Tensor& sigmoid_backward_out_cpu(const Tensor& grad_output, const Tensor& output,
                                Tensor& grad_input) {
    return binary_same_out_kernel(grad_output, output, grad_input, sigmoid_backward_cpu,
                                  SigmoidGradPair{});
}
Tensor tanh_backward_cpu(const Tensor& grad_output, const Tensor& output) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (ops_cpu_has_avx2f() && grad_output.device() == output.device() &&
        grad_output.dtype() == DType::Float32 && output.dtype() == DType::Float32 &&
        grad_output.is_contiguous() && output.is_contiguous() &&
        grad_output.shape() == output.shape()) {
        Tensor out = Tensor::empty(
            static_cast<std::vector<int64_t>>(grad_output.shape()),
            DType::Float32, grad_output.device());
        const int64_t n = out.numel();
        if (n == 0) return out;
        const float* gp = grad_output.data_ptr<float>();
        const float* op = output.data_ptr<float>();
        float* dp = out.data_ptr<float>();
        parallel_for(0, n, kOpsArithGrain, [&](int64_t b, int64_t e) {
            tanh_bwd_f32_avx2(gp + b, op + b, dp + b, e - b);
        });
        return out;
    }
#endif
    return binary_same_kernel(grad_output, output, TanhGradPair{}, "tanh_backward");
}
Tensor& tanh_backward_out_cpu(const Tensor& grad_output, const Tensor& output,
                              Tensor& grad_input) {
    return binary_same_out_kernel(grad_output, output, grad_input, tanh_backward_cpu,
                                  TanhGradPair{});
}
// One sweep of the logit gradient for contiguous float32 pairs.  The lane
// formula repeats the pair kernel: domain NaN outside [0, 1], the signed
// infinity at the closed ends, the reciprocal form in between.  The target
// attribute is what keeps the lane loop; the translation unit compiles
// without the ISA.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma"), noinline))
static void logit_backward_f32_sweep(const float* gp, const float* sp,
                                     float* dp, int64_t n) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(sp + i);
        const __m256 g = _mm256_loadu_ps(gp + i);
        // Domain: only s < 0 or s > 1 turn NaN; the closed ends answer
        // g * infinity with the gradient's sign.
        const __m256 outside = _mm256_or_ps(
            _mm256_cmp_ps(x, zero, _CMP_LT_OQ),
            _mm256_cmp_ps(x, one, _CMP_GT_OQ));
        const __m256 at_end = _mm256_or_ps(
            _mm256_cmp_ps(x, zero, _CMP_EQ_OQ),
            _mm256_cmp_ps(x, one, _CMP_EQ_OQ));
        const __m256 recip = _mm256_div_ps(g, _mm256_mul_ps(x, _mm256_sub_ps(one, x)));
        const __m256 inf = _mm256_mul_ps(g, _mm256_set1_ps(
            std::numeric_limits<float>::infinity()));
        __m256 r = _mm256_blendv_ps(recip, inf, at_end);
        // Where the domain fails the answer is NaN: blendv keeps the second
        // operand on set lanes, so the NaN is the one to pick.
        r = _mm256_blendv_ps(
            r, _mm256_set1_ps(std::numeric_limits<float>::quiet_NaN()), outside);
        _mm256_storeu_ps(dp + i, r);
    }
    for (; i < n; ++i) {
        const float s = sp[i];
        if (s < 0.0f || s > 1.0f) { dp[i] = std::numeric_limits<float>::quiet_NaN(); continue; }
        if (s == 0.0f || s == 1.0f) { dp[i] = gp[i] * std::numeric_limits<float>::infinity(); continue; }
        dp[i] = gp[i] / (s * (1.0f - s));
    }
}
#endif  // __x86_64__ && (__GNUC__ || __clang__)

Tensor logit_backward_cpu(const Tensor& grad_output, const Tensor& self, const std::optional<Scalar>& eps) {
    double e = eps.has_value() ? eps->toDouble() : -1.0;
    // Contiguous float32 pairs answer in one lane sweep; the lane formula
    // repeats the pair kernel exactly -- domain NaN outside [0,1], the
    // infinity at the closed ends, the reciprocal form in between.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (e < 0 && grad_output.dtype() == DType::Float32 &&
        grad_output.is_contiguous() && self.is_contiguous() &&
        grad_output.numel() == self.numel()) {
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(grad_output.shape()),
                                      grad_output.dtype(), grad_output.device());
        logit_backward_f32_sweep(grad_output.data_ptr<float>(), self.data_ptr<float>(),
                                 result.data_ptr<float>(), grad_output.numel());
        return result;
    }
#endif  // __x86_64__ && (__GNUC__ || __clang__)
    return binary_same_kernel(grad_output, self, LogitGradPair{e}, "logit_backward");
}
Tensor& logit_backward_out_cpu(const Tensor& grad_output, const Tensor& self,
                               std::optional<double> eps, Tensor& grad_input) {
    const double e = eps.has_value() ? *eps : -1.0;
    const std::optional<Scalar> as_scalar =
        eps.has_value() ? std::optional<Scalar>(Scalar(*eps)) : std::nullopt;
    return binary_same_out_kernel(
        grad_output, self, grad_input,
        [as_scalar](const Tensor& g, const Tensor& s) {
            return logit_backward_cpu(g, s, as_scalar);
        },
        LogitGradPair{e});
}
// Every element at or below the limit takes the replacement value; above it the
// operand passes through unchanged.
struct ThresholdAt {
    double t;
    double val;

    template <typename T>
    inline T operator()(T x) const {
        return static_cast<double>(x) <= t ? static_cast<T>(val) : static_cast<T>(x);
    }
};

Tensor threshold_cpu(const Tensor& self, const Scalar& threshold, const Scalar& value) {
    if (isQuantizedType(self.dtype())) return quantized::activation(self, 6, threshold.toDouble(), value.toDouble());

    if (self.dtype() == DType::Float32 && self.is_contiguous() &&
        self.device().is_cpu() && vecunary::vec_ready()) {
        return run_unary_f32_direct_ops(
            self, vecunary::VOp::Threshold,
            vecunary::VParams{threshold.toDouble(), value.toDouble(), 0.0});
    }
    if (self.dtype() == DType::Float32 || self.dtype() == DType::Float64 ||
        self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16) {
        return float_math_vec_kernel(self, ThresholdAt{threshold.toDouble(), value.toDouble()},
                                     "threshold", vecunary::VOp::Threshold,
                                     vecunary::VParams{threshold.toDouble(), value.toDouble(), 0.0});
    }
    return dtype_unary_kernel(self, ThresholdAt{threshold.toDouble(), value.toDouble()},
                              "threshold");
}
Tensor& threshold_out_cpu(const Tensor& self, const Scalar& threshold, const Scalar& value,
                          Tensor& out) {
    if (isQuantizedType(self.dtype())) return write_out(out, threshold_cpu(self, threshold, value));

    double t = threshold.toDouble(), val = value.toDouble();
    const DType in = self.dtype();
    // A destination that fits the flat map takes the vector walk itself, which
    // also covers the in-place call where the destination is the operand.
    if ((in == DType::Float32 || in == DType::Float64 ||
         in == DType::Float16 || in == DType::BFloat16) &&
        destination_takes_flat(out, self.device(), in,
                               static_cast<std::vector<int64_t>>(self.shape()), self)) {
        float_math_vec_kernel(self, ThresholdAt{t, val}, "threshold", vecunary::VOp::Threshold,
                              vecunary::VParams{t, val, 0.0}, &out);
        return out;
    }
    return dtype_unary_out_kernel(
        self, out, [t, val](const Tensor& v) { return threshold_cpu(v, Scalar(t), Scalar(val)); },
        ThresholdAt{t, val}, "threshold");
}
Tensor prelu_cpu(const Tensor& self, const Tensor& weight) {
    // PReLU: weight shared when numel==1, otherwise per-channel
    // (channel = dim 0 for 1-D input, dim 1 for >=2-D input).
    if (weight.numel() == 1 && weight.dtype() == DType::Float32 &&
        weight.device().is_cpu() && !weight.is_sparse() && weight.is_contiguous() &&
        self.dtype() == DType::Float32 && self.is_contiguous() &&
        self.device().is_cpu() && vecunary::vec_ready()) {
        const double w = static_cast<double>(weight.data_ptr<float>()[0]);
        return run_unary_f32_direct_ops(self, vecunary::VOp::LeakyRelu,
                                        vecunary::VParams{w, 0.0, 0.0});
    }
    Tensor wc = weight.is_contiguous() ? weight : weight.contiguous();
    if (wc.numel() == 1) {
        const double w = (wc.dtype() == DType::Float32)
            ? static_cast<double>(wc.data_ptr<float>()[0])
            : wc.item().toDouble();
        const DType dt = self.dtype();
        if (dt == DType::Float32 && self.is_contiguous() &&
            self.device().is_cpu() && vecunary::vec_ready()) {
            return run_unary_f32_direct_ops(self, vecunary::VOp::LeakyRelu,
                                            vecunary::VParams{w, 0.0, 0.0});
        }
        if (dt == DType::Float32 || dt == DType::Float64 ||
            dt == DType::Float16 || dt == DType::BFloat16) {
            return float_math_vec_kernel(
                self,
                [w](auto x) -> decltype(x) {
                    using T = decltype(x);
                    return x > T(0) ? x : static_cast<T>(w) * x;
                },
                "prelu", vecunary::VOp::LeakyRelu,
                vecunary::VParams{w, 0.0, 0.0});
        }
        return dtype_unary_kernel(self, [w](auto x) -> decltype(x) {
            using T = decltype(x);
            double v = static_cast<double>(x);
            return static_cast<T>(v > 0 ? v : w * v);
        }, "prelu");
    }
    int64_t channels = self.dim() >= 1 ? self.size(0) : 1;
    int64_t per_ch = self.numel() / std::max<int64_t>(channels, 1);
    int64_t outer = 1;
    if (self.dim() >= 2) {
        // channel dim is dim 1; outer = dim 0
        int64_t N = self.size(0), C = self.size(1);
        per_ch = self.numel() / std::max<int64_t>(N * C, 1);
        channels = C;
        outer = N;
    }
    Tensor sc = self.is_contiguous() ? self : self.contiguous();
    Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
    int64_t n = self.numel();
    if (n == 0) return out;
    if (self.dtype() == DType::Float32 && per_ch >= 8 && channels > 0 &&
        wc.numel() >= channels && vecunary::vec_ready()) {
        Tensor wf = (wc.dtype() == DType::Float32) ? wc : wc.to(DType::Float32).contiguous();
        const float* sp = sc.data_ptr<float>();
        float* dp = out.data_ptr<float>();
        const float* wp = wf.data_ptr<float>();
        const int64_t total_slices = outer * channels;
        if (total_slices == 1) {
            const vecunary::VParams prm{static_cast<double>(wp[0]), 0.0, 0.0};
            if (n <= GRAIN_SIZE) {
                vecunary::run_f32(vecunary::VOp::LeakyRelu, prm, sp, dp, 0, n);
            } else {
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                    vecunary::run_f32(vecunary::VOp::LeakyRelu, prm, sp, dp, b, e);
                });
            }
        } else {
            const int64_t slice_grain = std::max<int64_t>(1, GRAIN_SIZE / per_ch);
            parallel_for(0, total_slices, slice_grain, [&](int64_t sb, int64_t se) {
                for (int64_t s_idx = sb; s_idx < se; ++s_idx) {
                    const int64_t ch = s_idx % channels;
                    const int64_t off = s_idx * per_ch;
                    vecunary::run_f32(vecunary::VOp::LeakyRelu,
                                      vecunary::VParams{static_cast<double>(wp[ch]), 0.0, 0.0},
                                      sp + off, dp + off, 0, per_ch);
                }
            });
        }
        return out;
    }
#define TP_PRELU_CASE(ctype, name_) \
    case DType::name_: { \
        const ctype* sp = sc.data_ptr<ctype>(); \
        ctype* dp = out.data_ptr<ctype>(); \
        const ctype* wp = wc.to(self.dtype()).contiguous().data_ptr<ctype>(); \
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) { \
            for (int64_t i = b; i < e; ++i) { \
                int64_t ch = 0; \
                if (self.dim() >= 2) ch = (i / per_ch) % channels; \
                else ch = (per_ch > 0) ? (i / per_ch) % channels : 0; \
                double v = static_cast<double>(sp[i]); \
                double w = static_cast<double>(wp[ch]); \
                dp[i] = static_cast<ctype>(v > 0 ? v : w * v); \
            } \
        }); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_PRELU_CASE)
        default: TP_THROW(TypeError, "prelu: unsupported dtype");
    }
#undef TP_PRELU_CASE
    return out;
}

// The bitwise family lives in BitwiseKernels.cpp.

TENSORPLAY_LIBRARY_IMPL(CPU, OpsKernels) {
    // Arithmetic
    m.impl("rsub.Scalar", rsub_scalar_cpu);
    m.impl("rsub.Tensor", rsub_tensor_cpu);
    m.impl("true_divide.Tensor", true_divide_tensor_cpu);
    m.impl("true_divide.Scalar", true_divide_scalar_cpu);
    m.impl("divide.Tensor", divide_tensor_cpu);
    m.impl("divide.Scalar", divide_scalar_cpu);
    m.impl("remainder.Tensor", remainder_tensor_cpu);
    m.impl("remainder.Scalar", remainder_scalar_cpu);
    m.impl("fmod.Tensor", fmod_tensor_cpu);
    m.impl("fmod.Scalar", fmod_scalar_cpu);
    m.impl("subtract.Tensor", subtract_tensor_cpu);
    m.impl("subtract.Scalar", subtract_scalar_cpu);
    m.impl("multiply.Tensor", multiply_tensor_cpu);
    m.impl("multiply.Scalar", multiply_scalar_cpu);
    m.impl("remainder.Scalar_Tensor", remainder_scalar_tensor_cpu);
    m.impl("div.Tensor_mode", div_mode_tensor_cpu);
    m.impl("div.Scalar_mode", div_mode_scalar_cpu);
    m.impl("divide.Tensor_mode", div_mode_tensor_cpu);
    m.impl("divide.Scalar_mode", div_mode_scalar_cpu);
    m.impl("floor_divide", floor_divide_cpu);
    m.impl("floor_divide.Scalar", floor_divide_scalar_cpu);
    m.impl("negative", negative_cpu);
    m.impl("negative.out", negative_out_cpu);
    m.impl("positive", positive_cpu);
    // Comparisons / logic
    m.impl("greater", greater_cpu);
    m.impl("greater_equal", greater_equal_cpu);
    m.impl("less", less_cpu);
    m.impl("less_equal", less_equal_cpu);
    m.impl("not_equal", not_equal_cpu);
    m.impl("signbit", signbit_cpu);
    m.impl("logical_not", logical_not_cpu);
    m.impl("logical_and", logical_and_cpu);
    m.impl("logical_or", logical_or_cpu);
    m.impl("logical_xor", logical_xor_cpu);
    m.impl("signbit.out", signbit_out_cpu);
    m.impl("logical_not.out", logical_not_out_cpu);
    m.impl("logical_and.out", logical_and_out_cpu);
    m.impl("logical_or.out", logical_or_out_cpu);
    m.impl("logical_xor.out", logical_xor_out_cpu);
    m.impl("isfinite", isfinite_cpu);
    m.impl("isinf", isinf_cpu);
    m.impl("isnan", isnan_cpu);
    m.impl("isneginf", isneginf_cpu);
    m.impl("isposinf", isposinf_cpu);
    m.impl("isneginf.out", isneginf_out_cpu);
    m.impl("isposinf.out", isposinf_out_cpu);
    // Math
    m.impl("reciprocal", reciprocal_cpu);
    m.impl("sgn", sgn_cpu);
    m.impl("sgn.out", sgn_out_cpu);
    m.impl("exp2", exp2_cpu);
    m.impl("sinc", sinc_cpu);
    m.impl("deg2rad", deg2rad_cpu);
    m.impl("rad2deg", rad2deg_cpu);
    m.impl("erfinv", erfinv_cpu);
    m.impl("logit", logit_cpu);
    m.impl("digamma", digamma_cpu);
    m.impl("i0", i0_cpu);
    m.impl("reciprocal.out", reciprocal_out_cpu);
    m.impl("exp2.out", exp2_out_cpu);
    m.impl("sinc.out", sinc_out_cpu);
    m.impl("deg2rad.out", deg2rad_out_cpu);
    m.impl("rad2deg.out", rad2deg_out_cpu);
    m.impl("erfinv.out", erfinv_out_cpu);
    m.impl("logit.out", logit_out_cpu);
    m.impl("digamma.out", digamma_out_cpu);
    m.impl("i0.out", i0_out_cpu);
    m.impl("nan_to_num", nan_to_num_cpu);
    m.impl("xlogy", xlogy_cpu);
    m.impl("logaddexp", logaddexp_cpu);
    m.impl("logaddexp2", logaddexp2_cpu);
    m.impl("copysign.Tensor", copysign_cpu);
    m.impl("copysign.Scalar", copysign_scalar_cpu);
    m.impl("hypot", hypot_cpu);
    m.impl("atan2", atan2_cpu);
    m.impl("nextafter", nextafter_cpu);
    m.impl("nextafter.out", nextafter_out_cpu);
    m.impl("gcd", gcd_cpu);
    m.impl("lcm", lcm_cpu);
    m.impl("heaviside", heaviside_cpu);
    m.impl("xlogy.OutTensor", xlogy_out_cpu);
    m.impl("logaddexp.out", logaddexp_out_cpu);
    m.impl("logaddexp2.out", logaddexp2_out_cpu);
    m.impl("copysign.out", copysign_out_cpu);
    m.impl("hypot.out", hypot_out_cpu);
    // The two spellings of the same angle map take the destination the same way.
    m.impl("atan2.out", atan2_out_cpu);
    m.impl("arctan2.out", atan2_out_cpu);
    m.impl("gcd.out", gcd_out_cpu);
    m.impl("lcm.out", lcm_out_cpu);
    m.impl("heaviside.out", heaviside_out_cpu);
    m.impl("floor_divide.out", floor_divide_out_cpu);
    // Clamp family
    m.impl("clamp_", clamp__cpu);
    m.impl("clamp_min.Scalar", clamp_min_scalar_cpu);
    m.impl("clamp_max.Scalar", clamp_max_scalar_cpu);
    m.impl("clamp_min.Tensor", clamp_min_tensor_cpu);
    m.impl("clamp_max.Tensor", clamp_max_tensor_cpu);
    // Activations
    m.impl("hardshrink", [](const Tensor& self, const Scalar& lambd) {
        return hardshrink_cpu(self, lambd);
    });
    m.impl("hardshrink.out", hardshrink_out_cpu);
    m.impl("hardshrink_backward", hardshrink_backward_cpu);
    m.impl("hardshrink_backward.grad_input", hardshrink_backward_out_cpu);
    m.impl("softshrink", softshrink_cpu);
    m.impl("softshrink.out", softshrink_out_cpu);
    m.impl("softshrink_backward", softshrink_backward_cpu);
    m.impl("softshrink_backward.grad_input", softshrink_backward_out_cpu);
    m.impl("sigmoid_backward", sigmoid_backward_cpu);
    m.impl("sigmoid_backward.grad_input", sigmoid_backward_out_cpu);
    m.impl("tanh_backward", tanh_backward_cpu);
    m.impl("tanh_backward.grad_input", tanh_backward_out_cpu);
    m.impl("logit_backward", logit_backward_cpu);
    m.impl("logit_backward.grad_input", logit_backward_out_cpu);
    m.impl("threshold", threshold_cpu);
    m.impl("threshold.out", threshold_out_cpu);
    m.impl("prelu", prelu_cpu);
}

// positive is a clone through the dispatcher, valid on any device.
TENSORPLAY_LIBRARY_IMPL(PrivateUse1, OpsKernelsPrivateUse1) {
    m.impl("positive", positive_cpu);
}

} // namespace cpu
} // namespace tensorplay
