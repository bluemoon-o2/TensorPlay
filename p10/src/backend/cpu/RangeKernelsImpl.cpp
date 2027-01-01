// Vectorized arange fill, compiled once per CPU capability tier (see
// TP_CPU_KERNEL_SRCS in p10/CMakeLists.txt).  Each copy lands in the
// CPU_CAPABILITY inline namespace and registers its own slot on the stub
// declared in cpu/RangeKernels.h; DispatchStub picks the best tier at
// runtime.  Length computation, dtype resolution and dispatcher registration
// stay in the base tier (FactoryKernels.cpp).

#include "cpu/RangeKernels.h"
#include "DType.h"
#include "Exception.h"
#include "Parallel.h"

#include "cpu/vec/vec.h"

#include "Half.h"
#include "BFloat16.h"

#include <cstdint>

namespace tensorplay {
namespace cpu {

using namespace tensorplay::parallel;

namespace {

template <typename T>
void arange_fill_typed(T* data, int64_t steps, double start, double step) {
    using Vec = tensorplay::vec::Vectorized<T>;
    constexpr int64_t width = Vec::size();
    parallel_for(0, steps, GRAIN_SIZE,
        [&](int64_t begin, int64_t last) {
            int64_t index = begin;
            if constexpr (std::is_same_v<T, int64_t> ||
                          std::is_same_v<T, int32_t>) {
                const T tstep = static_cast<T>(step);
                if (static_cast<double>(tstep) == step &&
                    static_cast<double>(static_cast<T>(start)) == start) {
                    const int64_t vector_end = begin +
                        ((last - begin) / width) * width;
                    if (index < vector_end) {
                        Vec v0 = Vec::arange(static_cast<T>(start) + static_cast<T>(index) * tstep, tstep);
                        const Vec v_inc1 = Vec(static_cast<T>(width) * tstep);
                        const Vec v_inc4 = Vec(static_cast<T>(width * 4) * tstep);
                        Vec v1 = v0 + v_inc1;
                        Vec v2 = v1 + v_inc1;
                        Vec v3 = v2 + v_inc1;
                        for (; index + 4 * width <= vector_end; index += 4 * width) {
                            v0.store(data + index);
                            v1.store(data + index + width);
                            v2.store(data + index + 2 * width);
                            v3.store(data + index + 3 * width);
                            v0 = v0 + v_inc4;
                            v1 = v1 + v_inc4;
                            v2 = v2 + v_inc4;
                            v3 = v3 + v_inc4;
                        }
                        for (; index < vector_end; index += width) {
                            v0.store(data + index);
                            v0 = v0 + v_inc1;
                        }
                    }
                    for (; index < last; ++index) {
                        data[index] = static_cast<T>(
                            start + static_cast<double>(index) * step);
                    }
                    return;
                }
            } else if constexpr (std::is_same_v<T, float> ||
                                 std::is_same_v<T, double>) {
                const T fstart = static_cast<T>(start);
                const T fstep = static_cast<T>(step);
                // Re-anchor every 256 elements (or compute start + idx * step
                // via vectorized FMA when indices stay exact in T) so there is
                // zero cumulative rounding drift while avoiding per-vector
                // Vec::arange setup.
                const bool exact_idx = std::is_same_v<T, double> ||
                    (last <= 16777216 &&
                     static_cast<double>(fstart) == start &&
                     static_cast<double>(fstep) == step);
                if (exact_idx) {
                    const int64_t vector_end = begin +
                        ((last - begin) / width) * width;
                    if (index < vector_end) {
                        const Vec vstart(fstart);
                        const Vec vstep(fstep);
                        const Vec vinc1(static_cast<T>(width));
                        const Vec vinc4(static_cast<T>(width * 4));
                        Vec i0 = Vec::arange(static_cast<T>(index), static_cast<T>(1));
                        Vec i1 = i0 + vinc1;
                        Vec i2 = i1 + vinc1;
                        Vec i3 = i2 + vinc1;
                        for (; index + 4 * width <= vector_end; index += 4 * width) {
                            (vstart + i0 * vstep).store(data + index);
                            (vstart + i1 * vstep).store(data + index + width);
                            (vstart + i2 * vstep).store(data + index + 2 * width);
                            (vstart + i3 * vstep).store(data + index + 3 * width);
                            i0 = i0 + vinc4;
                            i1 = i1 + vinc4;
                            i2 = i2 + vinc4;
                            i3 = i3 + vinc4;
                        }
                        for (; index < vector_end; index += width) {
                            (vstart + i0 * vstep).store(data + index);
                            i0 = i0 + vinc1;
                        }
                    }
                    for (; index < last; ++index) {
                        data[index] = static_cast<T>(
                            start + static_cast<double>(index) * step);
                    }
                    return;
                }
            }
            const int64_t vector_end = begin +
                ((last - begin) / width) * width;
            for (; index < vector_end; index += width) {
                const T base = static_cast<T>(
                    start + static_cast<double>(index) * step);
                Vec::arange(base, step).store(data + index);
            }
            for (; index < last; ++index) {
                data[index] = static_cast<T>(
                    start + static_cast<double>(index) * step);
            }
        });
}

void arange_fill_impl(void* data, int64_t steps, double start, double step,
                      int dtype) {
#define TP_ARANGE_FILL_CASE(ctype, name_)                        \
    case DType::name_:                                           \
        arange_fill_typed<ctype>(                                \
            static_cast<ctype*>(data), steps, start, step);      \
        break;
    switch (static_cast<DType>(dtype)) {
        TP_ARANGE_FILL_CASE(uint8_t, UInt8)
        TP_ARANGE_FILL_CASE(int8_t, Int8)
        TP_ARANGE_FILL_CASE(int16_t, Int16)
        TP_ARANGE_FILL_CASE(int32_t, Int32)
        TP_ARANGE_FILL_CASE(int64_t, Int64)
        TP_ARANGE_FILL_CASE(float, Float32)
        TP_ARANGE_FILL_CASE(double, Float64)
        TP_ARANGE_FILL_CASE(tensorplay::Half, Float16)
        TP_ARANGE_FILL_CASE(tensorplay::BFloat16, BFloat16)
        default:
            TP_THROW(NotImplementedError,
                     "\"arange\" not implemented for this dtype");
    }
#undef TP_ARANGE_FILL_CASE
}

} // namespace

// One slot per tier TU (the specializations live outside the capability
// namespace, so cross-tier duplicates collide at link time): DEFAULT/AVX2
// copies register their own slot; the AVX512 copy uses ALSO_ instead of
// REGISTER_DISPATCH, which would otherwise null its slot (opt-in design).
#ifndef CPU_CAPABILITY_AVX512
REGISTER_DISPATCH(arange_fill_stub, &arange_fill_impl);
#else
ALSO_REGISTER_AVX512_DISPATCH(arange_fill_stub, &arange_fill_impl);
#endif

} // namespace cpu
} // namespace tensorplay
