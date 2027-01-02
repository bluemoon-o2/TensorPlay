// fractional_max_pool2d / fractional_max_pool3d CPU kernels.
//
// (shared interval logic from FractionalMaxPooling.h): pooling window starts
// follow generate_intervals(sample, ...) driven by the caller-provided
// random_samples tensor, so the kernel itself is RNG-free and deterministic.
// indices are flat in-plane int64 offsets.
#include "Tensor.h"
#include "Allocator.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "Parallel.h"
#include "Half.h"
#include "BFloat16.h"
#include <vector>
#include <tuple>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tensorplay {
namespace cpu {

using namespace tensorplay::parallel;

namespace {

static inline Tensor alloc_contiguous_cpu_fmp(
        const std::vector<int64_t>& shape, int64_t numel, DType dt) {
    const size_t nbytes = static_cast<size_t>(numel) * elementSize(dt);
    Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
    auto impl = make_intrusive<TensorImpl>(std::move(storage), shape, dt);
    return Tensor(std::move(impl));
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static inline bool fmp_has_sse41() {
    static const bool ok = __builtin_cpu_supports("sse4.1") != 0;
    return ok;
}

__attribute__((target("sse4.1"), always_inline))
static inline void fmp_load_pairs_sse41(
        const float* row, int64_t w0, int64_t w1, int64_t w2, int64_t w3,
        __m128& ve, __m128& vo) {
    uint64_t u0, u1, u2, u3;
    std::memcpy(&u0, row + w0, 8);
    std::memcpy(&u1, row + w1, 8);
    std::memcpy(&u2, row + w2, 8);
    std::memcpy(&u3, row + w3, 8);
    const __m128 p01 = _mm_castsi128_ps(_mm_set_epi64x(static_cast<long long>(u1), static_cast<long long>(u0)));
    const __m128 p23 = _mm_castsi128_ps(_mm_set_epi64x(static_cast<long long>(u3), static_cast<long long>(u2)));
    ve = _mm_shuffle_ps(p01, p23, _MM_SHUFFLE(2, 0, 2, 0));
    vo = _mm_shuffle_ps(p01, p23, _MM_SHUFFLE(3, 1, 3, 1));
}

__attribute__((target("sse4.1"), always_inline))
static inline void fmp_step_max_sse41(
        __m128& max_v, __m128i& max_i, __m128 v, __m128i idx_base, __m128i wv) {
    const __m128 m = _mm_or_ps(_mm_cmpgt_ps(v, max_v), _mm_cmpneq_ps(v, v));
    max_v = _mm_blendv_ps(max_v, v, m);
    max_i = _mm_blendv_epi8(max_i, _mm_add_epi32(idx_base, wv), _mm_castps_si128(m));
}

__attribute__((target("sse4.1"), noinline))
static void fractional_max_pool3d_k2x2x2_f32_row_sse41(
        const float* __restrict r00, const float* __restrict r01,
        const float* __restrict r10, const float* __restrict r11,
        int32_t off00, int32_t off01, int32_t off10, int32_t off11,
        const int64_t* __restrict seqW, int64_t outputW,
        float* __restrict outRow, int64_t* __restrict idxRow) {
    const __m128i v_off00 = _mm_set1_epi32(off00);
    const __m128i v_off00p1 = _mm_set1_epi32(off00 + 1);
    const __m128i v_off01 = _mm_set1_epi32(off01);
    const __m128i v_off01p1 = _mm_set1_epi32(off01 + 1);
    const __m128i v_off10 = _mm_set1_epi32(off10);
    const __m128i v_off10p1 = _mm_set1_epi32(off10 + 1);
    const __m128i v_off11 = _mm_set1_epi32(off11);
    const __m128i v_off11p1 = _mm_set1_epi32(off11 + 1);

    int64_t w = 0;
    for (; w + 4 <= outputW; w += 4) {
        const int64_t w0 = seqW[w], w1 = seqW[w + 1], w2 = seqW[w + 2], w3 = seqW[w + 3];
        const __m128i wv = _mm_setr_epi32(
            static_cast<int32_t>(w0), static_cast<int32_t>(w1),
            static_cast<int32_t>(w2), static_cast<int32_t>(w3));
        __m128 a0, a1, b0, b1, c0, c1, d0, d1;
        fmp_load_pairs_sse41(r00, w0, w1, w2, w3, a0, a1);
        fmp_load_pairs_sse41(r01, w0, w1, w2, w3, b0, b1);
        fmp_load_pairs_sse41(r10, w0, w1, w2, w3, c0, c1);
        fmp_load_pairs_sse41(r11, w0, w1, w2, w3, d0, d1);

        __m128 max_v = a0;
        __m128i max_i = _mm_add_epi32(v_off00, wv);
        fmp_step_max_sse41(max_v, max_i, a1, v_off00p1, wv);
        fmp_step_max_sse41(max_v, max_i, b0, v_off01,   wv);
        fmp_step_max_sse41(max_v, max_i, b1, v_off01p1, wv);
        fmp_step_max_sse41(max_v, max_i, c0, v_off10,   wv);
        fmp_step_max_sse41(max_v, max_i, c1, v_off10p1, wv);
        fmp_step_max_sse41(max_v, max_i, d0, v_off11,   wv);
        fmp_step_max_sse41(max_v, max_i, d1, v_off11p1, wv);

        _mm_storeu_ps(outRow + w, max_v);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(idxRow + w), _mm_cvtepi32_epi64(max_i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(idxRow + w + 2),
                         _mm_cvtepi32_epi64(_mm_srli_si128(max_i, 8)));
    }
    for (; w < outputW; ++w) {
        const int64_t w0 = seqW[w];
        float maxVal = r00[w0];
        int64_t maxIndex = static_cast<int64_t>(off00) + w0;
        const float vals[7] = {
            r00[w0 + 1], r01[w0], r01[w0 + 1],
            r10[w0], r10[w0 + 1], r11[w0], r11[w0 + 1]
        };
        const int64_t idxs[7] = {
            static_cast<int64_t>(off00) + w0 + 1,
            static_cast<int64_t>(off01) + w0,
            static_cast<int64_t>(off01) + w0 + 1,
            static_cast<int64_t>(off10) + w0,
            static_cast<int64_t>(off10) + w0 + 1,
            static_cast<int64_t>(off11) + w0,
            static_cast<int64_t>(off11) + w0 + 1
        };
        for (int k = 0; k < 7; ++k) {
            const bool take = (vals[k] > maxVal) || (vals[k] != vals[k]);
            maxVal = take ? vals[k] : maxVal;
            maxIndex = take ? idxs[k] : maxIndex;
        }
        outRow[w] = maxVal;
        idxRow[w] = maxIndex;
    }
}
#elif defined(__aarch64__)
static inline void fractional_max_pool3d_k2x2x2_f32_row_neon(
        const float* __restrict r00, const float* __restrict r01,
        const float* __restrict r10, const float* __restrict r11,
        int32_t off00, int32_t off01, int32_t off10, int32_t off11,
        const int64_t* __restrict seqW, int64_t outputW,
        float* __restrict outRow, int64_t* __restrict idxRow) {
    auto load_pairs = [](const float* row, int64_t w0, int64_t w1, int64_t w2, int64_t w3,
                         float32x4_t& ve, float32x4_t& vo) {
        const float32x4_t p01 = vcombine_f32(vld1_f32(row + w0), vld1_f32(row + w1));
        const float32x4_t p23 = vcombine_f32(vld1_f32(row + w2), vld1_f32(row + w3));
        ve = vuzp1q_f32(p01, p23);
        vo = vuzp2q_f32(p01, p23);
    };
    const int32x4_t v_off00 = vdupq_n_s32(off00);
    const int32x4_t v_off00p1 = vdupq_n_s32(off00 + 1);
    const int32x4_t v_off01 = vdupq_n_s32(off01);
    const int32x4_t v_off01p1 = vdupq_n_s32(off01 + 1);
    const int32x4_t v_off10 = vdupq_n_s32(off10);
    const int32x4_t v_off10p1 = vdupq_n_s32(off10 + 1);
    const int32x4_t v_off11 = vdupq_n_s32(off11);
    const int32x4_t v_off11p1 = vdupq_n_s32(off11 + 1);

    int64_t w = 0;
    for (; w + 4 <= outputW; w += 4) {
        const int64_t w0 = seqW[w], w1 = seqW[w + 1], w2 = seqW[w + 2], w3 = seqW[w + 3];
        const int32_t warr[4] = {
            static_cast<int32_t>(w0), static_cast<int32_t>(w1),
            static_cast<int32_t>(w2), static_cast<int32_t>(w3)};
        const int32x4_t wv = vld1q_s32(warr);
        float32x4_t a0, a1, b0, b1, c0, c1, d0, d1;
        load_pairs(r00, w0, w1, w2, w3, a0, a1);
        load_pairs(r01, w0, w1, w2, w3, b0, b1);
        load_pairs(r10, w0, w1, w2, w3, c0, c1);
        load_pairs(r11, w0, w1, w2, w3, d0, d1);

        float32x4_t max_v = a0;
        int32x4_t max_i = vaddq_s32(v_off00, wv);
        auto step = [&](float32x4_t v, int32x4_t idx_base) {
            const uint32x4_t m = vorrq_u32(vcgtq_f32(v, max_v), vmvnq_u32(vceqq_f32(v, v)));
            max_v = vbslq_f32(m, v, max_v);
            max_i = vbslq_s32(m, vaddq_s32(idx_base, wv), max_i);
        };
        step(a1, v_off00p1);
        step(b0, v_off01);
        step(b1, v_off01p1);
        step(c0, v_off10);
        step(c1, v_off10p1);
        step(d0, v_off11);
        step(d1, v_off11p1);

        vst1q_f32(outRow + w, max_v);
        vst1q_s64(idxRow + w,     vmovl_s32(vget_low_s32(max_i)));
        vst1q_s64(idxRow + w + 2, vmovl_high_s32(max_i));
    }
    for (; w < outputW; ++w) {
        const int64_t w0 = seqW[w];
        float maxVal = r00[w0];
        int64_t maxIndex = static_cast<int64_t>(off00) + w0;
        auto chk = [&](float v, int64_t idx) {
            const bool take = (v > maxVal) || (v != v);
            maxVal = take ? v : maxVal;
            maxIndex = take ? idx : maxIndex;
        };
        chk(r00[w0 + 1], static_cast<int64_t>(off00) + w0 + 1);
        chk(r01[w0],     static_cast<int64_t>(off01) + w0);
        chk(r01[w0 + 1], static_cast<int64_t>(off01) + w0 + 1);
        chk(r10[w0],     static_cast<int64_t>(off10) + w0);
        chk(r10[w0 + 1], static_cast<int64_t>(off10) + w0 + 1);
        chk(r11[w0],     static_cast<int64_t>(off11) + w0);
        chk(r11[w0 + 1], static_cast<int64_t>(off11) + w0 + 1);
        outRow[w] = maxVal;
        idxRow[w] = maxIndex;
    }
}
#endif

template <typename compute_t>
static inline void fill_intervals(compute_t sample, int64_t inputSize,
                                  int64_t outputSize, int64_t poolSize,
                                  int64_t* out) {
    if (outputSize > 1) {
        const compute_t alpha = static_cast<compute_t>(inputSize - poolSize) /
                                static_cast<compute_t>(outputSize - 1);
        const int base = static_cast<int>(sample * alpha);
        for (int64_t i = 0; i < outputSize - 1; ++i) {
            out[i] = static_cast<int64_t>(
                static_cast<int>((i + sample) * alpha) - base);
        }
    }
    if (outputSize > 0) {
        out[outputSize - 1] = inputSize - poolSize;
    }
}

template <typename storage_t, typename compute_t>
static void fractional_max_pool2d_planes(
        const storage_t* input, storage_t* output, int64_t* indices,
        const storage_t* randomSamples,
        int64_t totalPlanes, int64_t inputW, int64_t inputH,
        int64_t outputW, int64_t outputH, int64_t poolSizeW, int64_t poolSizeH) {
    const int64_t inPlane = inputH * inputW;
    const int64_t outPlane = outputH * outputW;
    auto run_range = [&](int64_t begin, int64_t end) {
        int64_t stackW[64], stackH[64];
        std::vector<int64_t> heapW, heapH;
        int64_t* seqW = outputW <= 64 ? stackW : (heapW.resize(static_cast<size_t>(outputW)), heapW.data());
        int64_t* seqH = outputH <= 64 ? stackH : (heapH.resize(static_cast<size_t>(outputH)), heapH.data());
        const compute_t neg_inf = -std::numeric_limits<compute_t>::infinity();
        const bool k2x2 = (poolSizeH == 2 && poolSizeW == 2);
        for (int64_t plane = begin; plane < end; ++plane) {
            const storage_t* samplesForPlane = randomSamples + plane * 2;
            fill_intervals<compute_t>(
                static_cast<compute_t>(samplesForPlane[0]), inputW, outputW, poolSizeW, seqW);
            fill_intervals<compute_t>(
                static_cast<compute_t>(samplesForPlane[1]), inputH, outputH, poolSizeH, seqH);

            const storage_t* inputForPlane = input + plane * inPlane;
            storage_t* outputForPlane = output + plane * outPlane;
            int64_t* indicesForPlane = indices + plane * outPlane;

            if (k2x2) {
                for (int64_t h = 0; h < outputH; ++h) {
                    const int64_t h0 = seqH[h];
                    const int64_t off0 = h0 * inputW;
                    const int64_t off1 = off0 + inputW;
                    const storage_t* row0 = inputForPlane + off0;
                    const storage_t* row1 = inputForPlane + off1;
                    storage_t* outRow = outputForPlane + h * outputW;
                    int64_t* idxRow = indicesForPlane + h * outputW;
                    for (int64_t w = 0; w < outputW; ++w) {
                        const int64_t w0 = seqW[w];
                        compute_t maxVal = static_cast<compute_t>(row0[w0]);
                        int64_t maxIndex = off0 + w0;
                        const compute_t v01 = static_cast<compute_t>(row0[w0 + 1]);
                        if (v01 > maxVal || std::isnan(v01)) { maxVal = v01; maxIndex = off0 + w0 + 1; }
                        const compute_t v10 = static_cast<compute_t>(row1[w0]);
                        if (v10 > maxVal || std::isnan(v10)) { maxVal = v10; maxIndex = off1 + w0; }
                        const compute_t v11 = static_cast<compute_t>(row1[w0 + 1]);
                        if (v11 > maxVal || std::isnan(v11)) { maxVal = v11; maxIndex = off1 + w0 + 1; }
                        outRow[w] = static_cast<storage_t>(maxVal);
                        idxRow[w] = maxIndex;
                    }
                }
            } else {
                for (int64_t h = 0; h < outputH; ++h) {
                    const int64_t inputHStart = seqH[h];
                    storage_t* outRow = outputForPlane + h * outputW;
                    int64_t* idxRow = indicesForPlane + h * outputW;
                    for (int64_t w = 0; w < outputW; ++w) {
                        const int64_t inputWStart = seqW[w];
                        compute_t maxVal = neg_inf;
                        int64_t maxIndex = inputHStart * inputW + inputWStart;
                        for (int64_t h2 = inputHStart; h2 < inputHStart + poolSizeH; ++h2) {
                            const int64_t rowOff = h2 * inputW;
                            const storage_t* row = inputForPlane + rowOff;
                            for (int64_t w2 = inputWStart; w2 < inputWStart + poolSizeW; ++w2) {
                                const compute_t val = static_cast<compute_t>(row[w2]);
                                if (val > maxVal || std::isnan(val)) {
                                    maxVal = val;
                                    maxIndex = rowOff + w2;
                                }
                            }
                        }
                        outRow[w] = static_cast<storage_t>(maxVal);
                        idxRow[w] = maxIndex;
                    }
                }
            }
        }
    };
    const int64_t workPerPlane = std::max<int64_t>(1, outPlane * poolSizeH * poolSizeW);
    if (totalPlanes * workPerPlane <= 65536) {
        run_range(0, totalPlanes);
    } else {
        const int64_t grain = std::max<int64_t>(1, 32768 / workPerPlane);
        parallel_for(0, totalPlanes, grain, run_range);
    }
}

template <typename storage_t, typename compute_t>
static std::tuple<Tensor, Tensor> fractional_max_pool2d_cpu_impl(
        const Tensor& input, const std::vector<int64_t>& kernel_size,
        const std::vector<int64_t>& output_size, const Tensor& random_samples) {
    const bool batched = input.dim() == 4;
    const int64_t numBatch = batched ? input.size(0) : 1;
    const int64_t numPlanes = input.size(batched ? 1 : 0);
    const int64_t inputH = input.size(batched ? 2 : 1);
    const int64_t inputW = input.size(batched ? 3 : 2);
    const int64_t outputH = output_size[0];
    const int64_t outputW = output_size[1];
    const int64_t poolSizeH = kernel_size[0];
    const int64_t poolSizeW = kernel_size[1];

    std::vector<int64_t> out_shape = batched
        ? std::vector<int64_t>{numBatch, numPlanes, outputH, outputW}
        : std::vector<int64_t>{numPlanes, outputH, outputW};
    const int64_t out_numel = numBatch * numPlanes * outputH * outputW;
    Tensor output = alloc_contiguous_cpu_fmp(out_shape, out_numel, input.dtype());
    Tensor indices = alloc_contiguous_cpu_fmp(out_shape, out_numel, DType::Int64);
    if (out_numel == 0) return {output, indices};

    Tensor ic_buf, sc_buf;
    const Tensor& ic = input.is_contiguous() ? input : (ic_buf = input.contiguous());
    const Tensor& sc = random_samples.is_contiguous() ? random_samples : (sc_buf = random_samples.contiguous());
    fractional_max_pool2d_planes<storage_t, compute_t>(
        ic.data_ptr<storage_t>(),
        output.data_ptr<storage_t>(),
        indices.data_ptr<int64_t>(),
        sc.data_ptr<storage_t>(),
        numBatch * numPlanes, inputW, inputH, outputW, outputH, poolSizeW, poolSizeH);
    return {output, indices};
}

template <typename storage_t>
static void fractional_max_pool2d_backward_single_batch(
        storage_t* gradInput, const storage_t* gradOutput, const int64_t* indices,
        int64_t numPlanes, int64_t inputW, int64_t inputH,
        int64_t outputW, int64_t outputH) {
    parallel_for(0, numPlanes, 1, [&](int64_t begin, int64_t end) {
        for (int64_t plane = begin; plane < end; ++plane) {
            storage_t* gradInputForPlane = gradInput + plane * inputW * inputH;
            const storage_t* gradOutputForPlane = gradOutput + plane * outputW * outputH;
            const int64_t* indicesForPlane = indices + plane * outputW * outputH;
            for (int64_t h = 0; h < outputH; ++h) {
                for (int64_t w = 0; w < outputW; ++w) {
                    const int64_t outputIndex = h * outputW + w;
                    const int64_t index = indicesForPlane[outputIndex];
                    if (index < 0 || index >= inputW * inputH)
                        continue;
                    gradInputForPlane[index] += gradOutputForPlane[outputIndex];
                }
            }
        }
    });
}

template <typename storage_t>
static Tensor fractional_max_pool2d_backward_cpu_impl(
        const Tensor& grad_output, const Tensor& input,
        const std::vector<int64_t>& output_size, const Tensor& indices) {
    const bool batched = input.dim() == 4;
    const int64_t numBatch = batched ? input.size(0) : 1;
    const int64_t numPlanes = input.size(batched ? 1 : 0);
    const int64_t inputH = input.size(batched ? 2 : 1);
    const int64_t inputW = input.size(batched ? 3 : 2);
    const int64_t outputH = output_size[0];
    const int64_t outputW = output_size[1];

    std::vector<int64_t> in_shape = batched
        ? std::vector<int64_t>{numBatch, numPlanes, inputH, inputW}
        : std::vector<int64_t>{numPlanes, inputH, inputW};
    Tensor grad_input = Tensor::zeros(in_shape, input.dtype(), input.device());
    if (grad_output.numel() == 0) return grad_input;

    const Tensor goc = grad_output.contiguous();
    const Tensor ic = indices.contiguous();
    for (int64_t batch = 0; batch < numBatch; ++batch) {
        fractional_max_pool2d_backward_single_batch<storage_t>(
            grad_input.data_ptr<storage_t>() + batch * numPlanes * inputH * inputW,
            goc.data_ptr<storage_t>() + batch * numPlanes * outputH * outputW,
            ic.data_ptr<int64_t>() + batch * numPlanes * outputH * outputW,
            numPlanes, inputW, inputH, outputW, outputH);
    }
    return grad_input;
}

template <typename storage_t, typename compute_t>
static void fractional_max_pool3d_planes(
        const storage_t* input, storage_t* output, int64_t* indices,
        const storage_t* randomSamples,
        int64_t totalPlanes, int64_t inputW, int64_t inputH, int64_t inputT,
        int64_t outputW, int64_t outputH, int64_t outputT,
        int64_t poolSizeW, int64_t poolSizeH, int64_t poolSizeT) {
    const int64_t inSlice = inputH * inputW;
    const int64_t inVol = inputT * inSlice;
    const int64_t outVol = outputT * outputH * outputW;
    auto run_range = [&](int64_t begin, int64_t end) {
        int64_t stackT[64], stackH[64], stackW[64];
        std::vector<int64_t> heapT, heapH, heapW;
        int64_t* seqT = outputT <= 64 ? stackT : (heapT.resize(static_cast<size_t>(outputT)), heapT.data());
        int64_t* seqH = outputH <= 64 ? stackH : (heapH.resize(static_cast<size_t>(outputH)), heapH.data());
        int64_t* seqW = outputW <= 64 ? stackW : (heapW.resize(static_cast<size_t>(outputW)), heapW.data());
        const compute_t neg_inf = -std::numeric_limits<compute_t>::infinity();
        const bool k2x2x2 = (poolSizeT == 2 && poolSizeH == 2 && poolSizeW == 2);
        for (int64_t plane = begin; plane < end; ++plane) {
            const storage_t* samplesForPlane = randomSamples + plane * 3;
            fill_intervals<compute_t>(
                static_cast<compute_t>(samplesForPlane[0]), inputT, outputT, poolSizeT, seqT);
            fill_intervals<compute_t>(
                static_cast<compute_t>(samplesForPlane[1]), inputH, outputH, poolSizeH, seqH);
            fill_intervals<compute_t>(
                static_cast<compute_t>(samplesForPlane[2]), inputW, outputW, poolSizeW, seqW);

            const storage_t* inputForPlane = input + plane * inVol;
            storage_t* outputForPlane = output + plane * outVol;
            int64_t* indicesForPlane = indices + plane * outVol;

            if (k2x2x2) {
                for (int64_t t = 0; t < outputT; ++t) {
                    const int64_t t0Off = seqT[t] * inSlice;
                    const int64_t t1Off = t0Off + inSlice;
                    for (int64_t h = 0; h < outputH; ++h) {
                        const int64_t h0Off = seqH[h] * inputW;
                        const int64_t off00 = t0Off + h0Off;
                        const int64_t off01 = off00 + inputW;
                        const int64_t off10 = t1Off + h0Off;
                        const int64_t off11 = off10 + inputW;
                        const storage_t* r00 = inputForPlane + off00;
                        const storage_t* r01 = inputForPlane + off01;
                        const storage_t* r10 = inputForPlane + off10;
                        const storage_t* r11 = inputForPlane + off11;
                        storage_t* outRow = outputForPlane + (t * outputH + h) * outputW;
                        int64_t* idxRow = indicesForPlane + (t * outputH + h) * outputW;
                        if constexpr (std::is_same_v<storage_t, float>) {
                            if (outputW >= 4 && inVol <= std::numeric_limits<int32_t>::max()) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                                if (fmp_has_sse41()) {
                                    fractional_max_pool3d_k2x2x2_f32_row_sse41(
                                        r00, r01, r10, r11,
                                        static_cast<int32_t>(off00), static_cast<int32_t>(off01),
                                        static_cast<int32_t>(off10), static_cast<int32_t>(off11),
                                        seqW, outputW, outRow, idxRow);
                                    continue;
                                }
#elif defined(__aarch64__)
                                fractional_max_pool3d_k2x2x2_f32_row_neon(
                                    r00, r01, r10, r11,
                                    static_cast<int32_t>(off00), static_cast<int32_t>(off01),
                                    static_cast<int32_t>(off10), static_cast<int32_t>(off11),
                                    seqW, outputW, outRow, idxRow);
                                continue;
#endif
                            }
                        }
                        for (int64_t w = 0; w < outputW; ++w) {
                            const int64_t w0 = seqW[w];
                            compute_t maxVal = static_cast<compute_t>(r00[w0]);
                            int64_t maxIndex = off00 + w0;
                            auto chk = [&](compute_t v, int64_t idx) {
                                const bool take = (v > maxVal) || (v != v);
                                maxVal = take ? v : maxVal;
                                maxIndex = take ? idx : maxIndex;
                            };
                            chk(static_cast<compute_t>(r00[w0 + 1]), off00 + w0 + 1);
                            chk(static_cast<compute_t>(r01[w0]),     off01 + w0);
                            chk(static_cast<compute_t>(r01[w0 + 1]), off01 + w0 + 1);
                            chk(static_cast<compute_t>(r10[w0]),     off10 + w0);
                            chk(static_cast<compute_t>(r10[w0 + 1]), off10 + w0 + 1);
                            chk(static_cast<compute_t>(r11[w0]),     off11 + w0);
                            chk(static_cast<compute_t>(r11[w0 + 1]), off11 + w0 + 1);
                            outRow[w] = static_cast<storage_t>(maxVal);
                            idxRow[w] = maxIndex;
                        }
                    }
                }
            } else {
                for (int64_t t = 0; t < outputT; ++t) {
                    const int64_t inputTStart = seqT[t];
                    for (int64_t h = 0; h < outputH; ++h) {
                        const int64_t inputHStart = seqH[h];
                        storage_t* outRow = outputForPlane + (t * outputH + h) * outputW;
                        int64_t* idxRow = indicesForPlane + (t * outputH + h) * outputW;
                        for (int64_t w = 0; w < outputW; ++w) {
                            const int64_t inputWStart = seqW[w];
                            compute_t maxVal = neg_inf;
                            int64_t maxIndex = (inputTStart * inputH + inputHStart) * inputW + inputWStart;
                            for (int64_t t2 = inputTStart; t2 < inputTStart + poolSizeT; ++t2) {
                                const int64_t sliceOff = t2 * inSlice;
                                for (int64_t h2 = inputHStart; h2 < inputHStart + poolSizeH; ++h2) {
                                    const int64_t rowOff = sliceOff + h2 * inputW;
                                    const storage_t* row = inputForPlane + rowOff;
                                    for (int64_t w2 = inputWStart; w2 < inputWStart + poolSizeW; ++w2) {
                                        const compute_t val = static_cast<compute_t>(row[w2]);
                                        if (val > maxVal || std::isnan(val)) {
                                            maxVal = val;
                                            maxIndex = rowOff + w2;
                                        }
                                    }
                                }
                            }
                            outRow[w] = static_cast<storage_t>(maxVal);
                            idxRow[w] = maxIndex;
                        }
                    }
                }
            }
        }
    };
    const int64_t workPerPlane = std::max<int64_t>(1, outVol * poolSizeT * poolSizeH * poolSizeW);
    if (totalPlanes * workPerPlane <= 65536) {
        run_range(0, totalPlanes);
    } else {
        const int64_t grain = std::max<int64_t>(1, 32768 / workPerPlane);
        parallel_for(0, totalPlanes, grain, run_range);
    }
}

template <typename storage_t, typename compute_t>
static std::tuple<Tensor, Tensor> fractional_max_pool3d_cpu_impl(
        const Tensor& input, const std::vector<int64_t>& kernel_size,
        const std::vector<int64_t>& output_size, const Tensor& random_samples) {
    const bool batched = input.dim() == 5;
    const int64_t numBatch = batched ? input.size(0) : 1;
    const int64_t numPlanes = input.size(batched ? 1 : 0);
    const int64_t inputT = input.size(batched ? 2 : 1);
    const int64_t inputH = input.size(batched ? 3 : 2);
    const int64_t inputW = input.size(batched ? 4 : 3);
    const int64_t outputT = output_size[0];
    const int64_t outputH = output_size[1];
    const int64_t outputW = output_size[2];
    const int64_t poolSizeT = kernel_size[0];
    const int64_t poolSizeH = kernel_size[1];
    const int64_t poolSizeW = kernel_size[2];

    std::vector<int64_t> out_shape = batched
        ? std::vector<int64_t>{numBatch, numPlanes, outputT, outputH, outputW}
        : std::vector<int64_t>{numPlanes, outputT, outputH, outputW};
    const int64_t out_numel = numBatch * numPlanes * outputT * outputH * outputW;
    Tensor output = alloc_contiguous_cpu_fmp(out_shape, out_numel, input.dtype());
    Tensor indices = alloc_contiguous_cpu_fmp(out_shape, out_numel, DType::Int64);
    if (out_numel == 0) return {output, indices};

    Tensor ic_buf, sc_buf;
    const Tensor& ic = input.is_contiguous() ? input : (ic_buf = input.contiguous());
    const Tensor& sc = random_samples.is_contiguous() ? random_samples : (sc_buf = random_samples.contiguous());
    fractional_max_pool3d_planes<storage_t, compute_t>(
        ic.data_ptr<storage_t>(),
        output.data_ptr<storage_t>(),
        indices.data_ptr<int64_t>(),
        sc.data_ptr<storage_t>(),
        numBatch * numPlanes, inputW, inputH, inputT, outputW, outputH, outputT,
        poolSizeW, poolSizeH, poolSizeT);
    return {output, indices};
}

template <typename storage_t>
static void fractional_max_pool3d_backward_single_batch(
        storage_t* gradInput, const storage_t* gradOutput, const int64_t* indices,
        int64_t numPlanes, int64_t inputW, int64_t inputH, int64_t inputT,
        int64_t outputW, int64_t outputH, int64_t outputT) {
    const int64_t inputVol = inputT * inputH * inputW;
    parallel_for(0, numPlanes, 1, [&](int64_t begin, int64_t end) {
        for (int64_t plane = begin; plane < end; ++plane) {
            storage_t* gradInputForPlane = gradInput + plane * inputVol;
            const storage_t* gradOutputForPlane = gradOutput + plane * outputT * outputH * outputW;
            const int64_t* indicesForPlane = indices + plane * outputT * outputH * outputW;
            const int64_t out_vol = outputT * outputH * outputW;
            for (int64_t i = 0; i < out_vol; ++i) {
                const int64_t index = indicesForPlane[i];
                if (index < 0 || index >= inputVol)
                    continue;
                gradInputForPlane[index] += gradOutputForPlane[i];
            }
        }
    });
}

template <typename storage_t>
static Tensor fractional_max_pool3d_backward_cpu_impl(
        const Tensor& grad_output, const Tensor& input,
        const std::vector<int64_t>& output_size, const Tensor& indices) {
    const bool batched = input.dim() == 5;
    const int64_t numBatch = batched ? input.size(0) : 1;
    const int64_t numPlanes = input.size(batched ? 1 : 0);
    const int64_t inputT = input.size(batched ? 2 : 1);
    const int64_t inputH = input.size(batched ? 3 : 2);
    const int64_t inputW = input.size(batched ? 4 : 3);
    const int64_t outputT = output_size[0];
    const int64_t outputH = output_size[1];
    const int64_t outputW = output_size[2];

    std::vector<int64_t> in_shape = batched
        ? std::vector<int64_t>{numBatch, numPlanes, inputT, inputH, inputW}
        : std::vector<int64_t>{numPlanes, inputT, inputH, inputW};
    Tensor grad_input = Tensor::zeros(in_shape, input.dtype(), input.device());
    if (grad_output.numel() == 0) return grad_input;

    const Tensor goc = grad_output.contiguous();
    const Tensor ic = indices.contiguous();
    const int64_t in_vol = inputT * inputH * inputW;
    const int64_t out_vol = outputT * outputH * outputW;
    for (int64_t batch = 0; batch < numBatch; ++batch) {
        fractional_max_pool3d_backward_single_batch<storage_t>(
            grad_input.data_ptr<storage_t>() + batch * numPlanes * in_vol,
            goc.data_ptr<storage_t>() + batch * numPlanes * out_vol,
            ic.data_ptr<int64_t>() + batch * numPlanes * out_vol,
            numPlanes, inputW, inputH, inputT, outputW, outputH, outputT);
    }
    return grad_input;
}

void fractional_pool_check(const Tensor& input, const Tensor& random_samples,
                           int64_t ndim_spatial, const char* name) {
    if (input.dtype() != random_samples.dtype())
        TP_THROW(RuntimeError, std::string(name) + ": expect random_samples to have the same dtype as input");
    if (random_samples.dim() != 3)
        TP_THROW(RuntimeError, std::string(name) + ": expect random_samples to have 3 dimensions");
    const int64_t input_batch = input.dim() == ndim_spatial + 2 ? input.size(0) : 1;
    const int64_t input_channel = input.dim() == ndim_spatial + 2 ? input.size(1) : input.size(0);
    if (random_samples.size(0) < input_batch)
        TP_THROW(RuntimeError, std::string(name) + ": random_samples.size(0) must be >= input batch size");
    if (random_samples.size(1) != input_channel)
        TP_THROW(RuntimeError, std::string(name) + ": random_samples.size(1) must equal input channels");
    if (random_samples.size(2) != ndim_spatial)
        TP_THROW(RuntimeError, std::string(name) + ": random_samples.size(2) must equal the number of spatial dims");
}

}  // namespace

std::tuple<Tensor, Tensor> fractional_max_pool2d_cpu(
        const Tensor& self, const std::vector<int64_t>& kernel_size,
        const std::vector<int64_t>& output_size, const Tensor& random_samples) {
    if (kernel_size.size() != 2 || output_size.size() != 2)
        TP_THROW(RuntimeError, "fractional_max_pool2d: kernel_size and output_size must have 2 elements");
    if (self.dim() != 3 && self.dim() != 4)
        TP_THROW(RuntimeError, "fractional_max_pool2d: expected 3D or 4D input");
    if (kernel_size[0] <= 0 || kernel_size[1] <= 0)
        TP_THROW(RuntimeError, "fractional_max_pool2d: kernel_size must be positive");
    const int64_t inputH = self.size(self.dim() - 2);
    const int64_t inputW = self.size(self.dim() - 1);
    if (output_size[0] + kernel_size[0] - 1 > inputH || output_size[1] + kernel_size[1] - 1 > inputW)
        TP_THROW(RuntimeError, "fractional_max_pool2d: kernel too large relative to input");
    fractional_pool_check(self, random_samples, 2, "fractional_max_pool2d");
    switch (self.dtype()) {
        case DType::Float32: return fractional_max_pool2d_cpu_impl<float, float>(self, kernel_size, output_size, random_samples);
        case DType::Float64: return fractional_max_pool2d_cpu_impl<double, double>(self, kernel_size, output_size, random_samples);
        case DType::Float16: return fractional_max_pool2d_cpu_impl<Half, float>(self, kernel_size, output_size, random_samples);
        case DType::BFloat16: return fractional_max_pool2d_cpu_impl<BFloat16, float>(self, kernel_size, output_size, random_samples);
        default: TP_THROW(TypeError, "fractional_max_pool2d: unsupported dtype");
    }
}

Tensor fractional_max_pool2d_backward_cpu(
        const Tensor& grad_output, const Tensor& self,
        const std::vector<int64_t>& kernel_size,
        const std::vector<int64_t>& output_size, const Tensor& indices) {
    if (output_size.size() != 2)
        TP_THROW(RuntimeError, "fractional_max_pool2d_backward: output_size must have 2 elements");
    if (self.dim() != 3 && self.dim() != 4)
        TP_THROW(RuntimeError, "fractional_max_pool2d_backward: expected 3D or 4D input");
    switch (self.dtype()) {
        case DType::Float32: return fractional_max_pool2d_backward_cpu_impl<float>(grad_output, self, output_size, indices);
        case DType::Float64: return fractional_max_pool2d_backward_cpu_impl<double>(grad_output, self, output_size, indices);
        case DType::Float16: return fractional_max_pool2d_backward_cpu_impl<Half>(grad_output, self, output_size, indices);
        case DType::BFloat16: return fractional_max_pool2d_backward_cpu_impl<BFloat16>(grad_output, self, output_size, indices);
        default: TP_THROW(TypeError, "fractional_max_pool2d_backward: unsupported dtype");
    }
}

std::tuple<Tensor, Tensor> fractional_max_pool3d_cpu(
        const Tensor& self, const std::vector<int64_t>& kernel_size,
        const std::vector<int64_t>& output_size, const Tensor& random_samples) {
    if (kernel_size.size() != 3 || output_size.size() != 3)
        TP_THROW(RuntimeError, "fractional_max_pool3d: kernel_size and output_size must have 3 elements");
    if (self.dim() != 4 && self.dim() != 5)
        TP_THROW(RuntimeError, "fractional_max_pool3d: expected 4D or 5D input");
    if (kernel_size[0] <= 0 || kernel_size[1] <= 0 || kernel_size[2] <= 0)
        TP_THROW(RuntimeError, "fractional_max_pool3d: kernel_size must be positive");
    const int64_t inputT = self.size(self.dim() - 3);
    const int64_t inputH = self.size(self.dim() - 2);
    const int64_t inputW = self.size(self.dim() - 1);
    // (strict, unlike the 2D variant which allows equality).
    if (output_size[0] + kernel_size[0] - 1 >= inputT ||
        output_size[1] + kernel_size[1] - 1 >= inputH ||
        output_size[2] + kernel_size[2] - 1 >= inputW)
        TP_THROW(RuntimeError, "fractional_max_pool3d: kernel too large relative to input");
    fractional_pool_check(self, random_samples, 3, "fractional_max_pool3d");
    switch (self.dtype()) {
        case DType::Float32: return fractional_max_pool3d_cpu_impl<float, float>(self, kernel_size, output_size, random_samples);
        case DType::Float64: return fractional_max_pool3d_cpu_impl<double, double>(self, kernel_size, output_size, random_samples);
        case DType::Float16: return fractional_max_pool3d_cpu_impl<Half, float>(self, kernel_size, output_size, random_samples);
        case DType::BFloat16: return fractional_max_pool3d_cpu_impl<BFloat16, float>(self, kernel_size, output_size, random_samples);
        default: TP_THROW(TypeError, "fractional_max_pool3d: unsupported dtype");
    }
}

Tensor fractional_max_pool3d_backward_cpu(
        const Tensor& grad_output, const Tensor& self,
        const std::vector<int64_t>& kernel_size,
        const std::vector<int64_t>& output_size, const Tensor& indices) {
    if (output_size.size() != 3)
        TP_THROW(RuntimeError, "fractional_max_pool3d_backward: output_size must have 3 elements");
    if (self.dim() != 4 && self.dim() != 5)
        TP_THROW(RuntimeError, "fractional_max_pool3d_backward: expected 4D or 5D input");
    switch (self.dtype()) {
        case DType::Float32: return fractional_max_pool3d_backward_cpu_impl<float>(grad_output, self, output_size, indices);
        case DType::Float64: return fractional_max_pool3d_backward_cpu_impl<double>(grad_output, self, output_size, indices);
        case DType::Float16: return fractional_max_pool3d_backward_cpu_impl<Half>(grad_output, self, output_size, indices);
        case DType::BFloat16: return fractional_max_pool3d_backward_cpu_impl<BFloat16>(grad_output, self, output_size, indices);
        default: TP_THROW(TypeError, "fractional_max_pool3d_backward: unsupported dtype");
    }
}

TENSORPLAY_LIBRARY_IMPL(CPU, FractionalMaxPoolKernels) {
    m.impl("fractional_max_pool2d", fractional_max_pool2d_cpu);
    m.impl("fractional_max_pool2d_backward", fractional_max_pool2d_backward_cpu);
    m.impl("fractional_max_pool3d", fractional_max_pool3d_cpu);
    m.impl("fractional_max_pool3d_backward", fractional_max_pool3d_backward_cpu);
}

}  // namespace cpu
}  // namespace tensorplay
