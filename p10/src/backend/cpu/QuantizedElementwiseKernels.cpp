#include "Macros.h"
#include "cpu/QuantizedElementwiseKernels.h"
#include "cpu/vec/functional.h"
#include "cpu/vec/vec.h"
#include "cpu/vec/vec_convert.h"
#include "QuantElementwise.h"
#include "QuantRowwise.h"
#include "QuantPacked.h"
#include "QuantNative.h"
#include "Parallel.h"
#include <cfenv>
#include <cmath>
#if defined(__aarch64__)
#include <arm_neon.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#if defined(__has_include) && __has_include(<arm_sme.h>)
#include <arm_sme.h>
#define TP_ARM64_HAS_SME_HEADER 1
#endif
#if defined(USE_BLAS)
#include <Accelerate/Accelerate.h>
#endif
#endif
#endif
#ifndef CPU_CAPABILITY_AVX512
#include "cpu/vec/vec256/vec256_qint.h"
#endif

namespace tensorplay::cpu {
inline namespace CPU_CAPABILITY {
namespace {
constexpr int int4_columns = vec::Vectorized<float>::size() * 4;

void unsigned_pack_impl(const float* input, uint8_t* output, int64_t size, float scale, int64_t zp) {
    using V = vec::Vectorized<float>;
    using QV = vec::Vectorized<quint8>;
    const float inverse = 1.f / scale;
    int64_t i = 0;
#if defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512)
    for (; i + QV::size() <= size; i += QV::size()) {
        typename QV::float_vec_return_type values;
        for (size_t j = 0; j < values.size(); ++j) values[j] = V::loadu(input + i + j * V::size());
        QV::quantize(values, scale, static_cast<int32_t>(zp), inverse).store(output + i);
    }
#else
    for (; i + V::size() <= size; i += V::size()) {
        alignas(64) float values[V::size()];
        (V::loadu(input + i) * V(inverse)).round().store(values);
        for (int lane = 0; lane < V::size(); ++lane)
            output[i + lane] = static_cast<uint8_t>(std::clamp<int64_t>(static_cast<int64_t>(values[lane]) + zp, 0, 255));
    }
#endif
    for (; i < size; ++i) output[i] = quant::encode<uint8_t>(input[i], inverse, zp);
}

#if defined(CPU_CAPABILITY_AVX2)
// A code no wider than its slot needs no decision per lane: the two neighbours
// sharing a byte merge inside their own 128-bit half by shifting one byte of each
// pair over the other, and a byte gather keeps the positions that are now whole.
// Running the same merge again folds four codes into a byte, so the halves only
// have to be brought together once per level.
template <int Bits>
TP_ALWAYS_INLINE __m256i codes_to_items(__m256i lower, __m256i upper) {
    // Each narrow below discards a code once it no longer fits: a negative one
    // becomes zero, so only the top of the grid has to be stated, and once per
    // sixteen codes instead of twice per eight.
    __m256i wide = _mm256_min_epi16(_mm256_packs_epi32(lower, upper),
                                    _mm256_set1_epi16((1 << Bits) - 1));
    wide = _mm256_permute4x64_epi64(wide, 0xD8);
    return _mm256_packus_epi16(wide, wide);
}

template <int Shift>
TP_ALWAYS_INLINE __m256i merge_pairs(__m256i items) {
    const __m256i whole = _mm256_or_si256(items,
        _mm256_slli_epi16(_mm256_srli_si256(items, 1), Shift));
    // Bytes 0, 2, 4 and 6 of each half hold a finished byte of codes.
    return _mm256_shuffle_epi8(whole,
        _mm256_set1_epi64x(static_cast<long long>(0xFFFFFFFF06040200ULL)));
}

inline __m256i join_halves(__m256i packed) {
    return _mm256_permutevar8x32_epi32(packed, _mm256_setr_epi32(0, 4, 0, 0, 0, 0, 0, 0));
}

// Sixteen codes leave as the bytes that hold them: eight for a nibble, four for a
// pair of bits.
template <int Bits>
TP_ALWAYS_INLINE void pack_sixteen(__m256 lower, __m256 upper,
                                                        uint8_t* output) {
    const __m256i items =
        codes_to_items<Bits>(_mm256_cvtps_epi32(lower), _mm256_cvtps_epi32(upper));
    if constexpr (Bits == 4) {
        _mm_storel_epi64(reinterpret_cast<__m128i*>(output),
                         _mm256_castsi256_si128(join_halves(merge_pairs<4>(items))));
    } else {
        const __m256i halves = join_halves(merge_pairs<2>(items));
        _mm_storeu_si32(output, _mm256_castsi256_si128(merge_pairs<4>(halves)));
    }
}

// The codes of a packed row are its values scaled onto the grid. Widening the
// product to an integer rounds it the same way the tail of the row does, so the
// two vectors of a chunk are all the packer needs.
template <int Bits>
void pack_row_chunk(const float* source, int64_t first, float lo, float inverse,
                    uint8_t* output) {
    using V = vec::Vectorized<float>;
    constexpr int lanes = V::size();
    const V base(lo), step(inverse);
    pack_sixteen<Bits>((V::loadu(source + first) - base) * step,
                       (V::loadu(source + first + lanes) - base) * step, output);
}
#endif

template<int Bits>
void subbyte_pack(const float* input,uint8_t* output,int64_t size,float inverse,float zp) {
    using V=vec::Vectorized<float>;
    constexpr int lanes=V::size(),pack=8/Bits,maximum=(1<<Bits)-1;
    const V inv(inverse),zero_point(zp),lo(0.f),hi(static_cast<float>(maximum)),limit(0x1p63f);
    int64_t i=0;
    const int64_t vector_end=std::fegetround()==FE_TONEAREST ? size : 0;
    for (;i+lanes<=vector_end;i+=lanes) {
        alignas(64) float codes[lanes];
        const V code=(V::loadu(input+i)*inv).round()+zero_point;
        const V valid=(code>=limit.neg())&(code<limit);
        V::blendv(lo,vec::clamp_max(vec::clamp_min(code,lo),hi),valid).store(codes);
        for (int c=0;c<lanes;c+=pack) {
            uint8_t value=0;
            for (int j=0;j<pack;++j) value|=static_cast<uint8_t>(codes[c+j])<<(j*Bits);
            output[(i+c)/pack]=value;
        }
    }
    for (;i<size;i+=pack) {
        uint8_t value=0;
        for (int c=0;c<pack && i+c<size;++c) {
            const float position=std::nearbyint(input[i+c]*inverse)+zp;
            const float code=position>=-0x1p63f && position<0x1p63f
                ? std::clamp(position,0.f,static_cast<float>(maximum)) : 0.f;
            value|=static_cast<uint8_t>(code)<<(c*Bits);
        }
        output[i/pack]=value;
    }
}

void subbyte_pack_impl(const float* input,uint8_t* output,int64_t size,float inverse,float zp,int bits) {
    if (bits==4) subbyte_pack<4>(input,output,size,inverse,zp);
    else if (bits==2) subbyte_pack<2>(input,output,size,inverse,zp);
    else subbyte_pack<1>(input,output,size,inverse,zp);
}

template<int Bits>
void subbyte_unpack(const uint8_t* input,float* output,int64_t size,float scale,float zp) {
    using V=vec::Vectorized<float>;
    constexpr int lanes=V::size(),pack=8/Bits,mask=(1<<Bits)-1;
    const V multiplier(scale),zero_point(zp);
    int64_t i=0;
    for (;i+lanes<=size;i+=lanes) {
        alignas(64) float codes[lanes];
        for (int c=0;c<lanes;++c) codes[c]=(input[(i+c)/pack]>>((c%pack)*Bits))&mask;
        ((V::loadu(codes)-zero_point)*multiplier).store(output+i);
    }
    for (;i<size;++i) output[i]=(static_cast<float>((input[i/pack]>>((i%pack)*Bits))&mask)-zp)*scale;
}

void subbyte_unpack_impl(const uint8_t* input,float* output,int64_t size,float scale,float zp,int bits) {
    if (bits==4) subbyte_unpack<4>(input,output,size,scale,zp);
    else if (bits==2) subbyte_unpack<2>(input,output,size,scale,zp);
    else subbyte_unpack<1>(input,output,size,scale,zp);
}

int64_t dynamic_dot_impl(const uint8_t* x,const int8_t* w,int64_t size) {
    int64_t total=0,k=0;
#if defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512)
    using V=vec::Vectorized<int32_t>;
    constexpr int bytes=V::size()*4;
    while (k+bytes<=size) {
        const int64_t stop=std::min<int64_t>(k+8192,size-size%bytes);
        V accum(0);
        for (;k<stop;k+=bytes) {
#ifdef CPU_CAPABILITY_AVX512
            const auto a=_mm512_loadu_si512(x+k),b=_mm512_loadu_si512(w+k);
            accum=accum+V(_mm512_madd_epi16(_mm512_maddubs_epi16(a,b),_mm512_set1_epi16(1)));
#else
            const auto a=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+k));
            const auto b=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+k));
            accum=accum+V(_mm256_madd_epi16(_mm256_maddubs_epi16(a,b),_mm256_set1_epi16(1)));
#endif
        }
        alignas(64) int32_t lanes[V::size()];
        accum.store(lanes);
        for (const auto value:lanes) total+=value;
    }
#endif
    for (;k<size;k+=2) {
        int value=static_cast<int>(x[k])*w[k];
        if (k+1<size) value+=static_cast<int>(x[k+1])*w[k+1];
        total+=std::clamp(value,-32768,32767);
    }
    return total;
}

template<int Rows,int Columns>
void dynamic_block_codes(const uint8_t* x,const int8_t* w,int64_t* totals,
        int64_t size,int64_t weight_stride) {
    constexpr int rows=Rows,columns=Columns;
    std::fill(totals,totals+8,0);
    int64_t k=0;
#if defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512)
    using V=vec::Vectorized<int32_t>;
    constexpr int bytes=V::size()*4;
    while (k+bytes<=size) {
        const int64_t stop=std::min<int64_t>(k+8192,size-size%bytes);
        V accum[2][4];
        for (int r=0;r<2;++r) for (int c=0;c<4;++c) accum[r][c]=V(0);
        for (;k<stop;k+=bytes) {
#ifdef CPU_CAPABILITY_AVX512
            __m512i weights[4];
            for (int c=0;c<columns;++c) weights[c]=_mm512_loadu_si512(w+c*weight_stride+k);
            #pragma GCC unroll 2
            for (int r=0;r<rows;++r) {
                const auto values=_mm512_loadu_si512(x+r*size+k);
                #pragma GCC unroll 4
                for (int c=0;c<columns;++c)
                    accum[r][c]=accum[r][c]+V(_mm512_madd_epi16(_mm512_maddubs_epi16(values,weights[c]),_mm512_set1_epi16(1)));
            }
#else
            __m256i weights[4];
            for (int c=0;c<columns;++c) weights[c]=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+c*weight_stride+k));
            #pragma GCC unroll 2
            for (int r=0;r<rows;++r) {
                const auto values=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+r*size+k));
                #pragma GCC unroll 4
                for (int c=0;c<columns;++c)
                    accum[r][c]=accum[r][c]+V(_mm256_madd_epi16(_mm256_maddubs_epi16(values,weights[c]),_mm256_set1_epi16(1)));
            }
#endif
        }
        alignas(64) int32_t lanes[V::size()];
        for (int r=0;r<rows;++r) for (int c=0;c<columns;++c) {
            accum[r][c].store(lanes);
            for (const auto value:lanes) totals[r*4+c]+=value;
        }
    }
#endif
    for (;k<size;k+=2) for (int r=0;r<rows;++r) for (int c=0;c<columns;++c) {
        int value=static_cast<int>(x[r*size+k])*w[c*weight_stride+k];
        if (k+1<size) value+=static_cast<int>(x[r*size+k+1])*w[c*weight_stride+k+1];
        totals[r*4+c]+=std::clamp(value,-32768,32767);
    }
}

void dynamic_block_impl(const uint8_t* x,const int8_t* w,int64_t* totals,
        int64_t size,int64_t weight_stride,int64_t rows,int64_t columns) {
    auto run=[&]<int Rows>() {
        switch (columns) {
            case 1: dynamic_block_codes<Rows,1>(x,w,totals,size,weight_stride); break;
            case 2: dynamic_block_codes<Rows,2>(x,w,totals,size,weight_stride); break;
            case 3: dynamic_block_codes<Rows,3>(x,w,totals,size,weight_stride); break;
            default: dynamic_block_codes<Rows,4>(x,w,totals,size,weight_stride); break;
        }
    };
    if (rows==1) run.template operator()<1>();
    else run.template operator()<2>();
}

template<class X>
void linear_epilogue_codes(const int32_t* raw, const int64_t* offsets,
        const float* scales, const int64_t* zps, const float* bias, void* output,
        int64_t count, int64_t sum, int64_t k, int64_t xz, double xs, double ys,
        int64_t yz, bool relu, bool output_float, int64_t activation, double slope) {
    using IV = vec::Vectorized<int64_t>;
    using DV = vec::Vectorized<double>;
    using FV = vec::Vectorized<float>;
    constexpr int lanes = DV::size();
    constexpr double lo = std::is_same_v<X, uint8_t> ? 0. : -128.;
    auto* real_output = output_float ? static_cast<float*>(output) : nullptr;
    auto* code_output = output_float ? nullptr : static_cast<X*>(output);
    int64_t n = 0;
    if (!output_float && activation != 2 && std::fegetround() == FE_TONEAREST) {
        const IV zero_point(xz), channel_sum(k * xz - sum);
        const DV input_scale(xs), output_scale(ys), output_zero(yz), zero(0.);
        const DV minimum(lo), maximum(lo + 255.), negative_slope(slope);
        for (; n + lanes <= count; n += lanes) {
            const IV accumulator = vec::convert<int64_t>(vec::Vectorized<int32_t>::loadu(raw + n, lanes))
                - zero_point * IV::loadu(offsets + n) + channel_sum * IV::loadu(zps + n);
            DV value = vec::convert<double>(accumulator) * input_scale
                * vec::convert<double>(FV::loadu(scales + n, lanes));
            if (bias) value = value + vec::convert<double>(FV::loadu(bias + n, lanes));
            if (activation == 1) value = DV::blendv(value * negative_slope, value, value >= zero);
            if (relu) value = vec::clamp_min(value, zero);
            const DV rounded = (value / output_scale).round() + output_zero;
            const DV codes = vec::clamp_min(vec::clamp_max(rounded, maximum), minimum);
            alignas(64) double values[lanes];
            codes.store(values);
            for (int lane = 0; lane < lanes; ++lane) code_output[n + lane] = static_cast<X>(values[lane]);
        }
    }
    for (; n < count; ++n) {
        const int64_t accumulator = static_cast<int64_t>(raw[n]) - xz * offsets[n]
            - zps[n] * sum + k * xz * zps[n];
        double value = quant::packed_real_value(accumulator, xs, scales[n], bias ? bias[n] : 0.f, output_float);
        if (activation == 1) value = value >= 0. ? value : value * slope;
        else if (activation == 2) value = ::tanh(value);
        if (relu) value = std::max(value, 0.);
        if (output_float) real_output[n] = static_cast<float>(value);
        else code_output[n] = static_cast<X>(std::clamp(std::nearbyint(value / ys) + yz, lo, lo + 255.));
    }
}

void linear_epilogue_impl(const int32_t* raw, const int64_t* offsets,
        const float* scales, const int64_t* zps, const float* bias, void* output,
        DType dtype, int64_t count, int64_t sum, int64_t k, int64_t xz, double xs,
        double ys, int64_t yz, bool relu, bool output_float, int64_t activation, double slope) {
    if (dtype == DType::QUInt8) linear_epilogue_codes<uint8_t>(raw, offsets, scales, zps, bias,
        output, count, sum, k, xz, xs, ys, yz, relu, output_float, activation, slope);
    else linear_epilogue_codes<int8_t>(raw, offsets, scales, zps, bias,
        output, count, sum, k, xz, xs, ys, yz, relu, output_float, activation, slope);
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
void recurrent_step_impl(const float* input,const float* recurrent,const float* hidden,
        const float* cell,float* hy,float* cy,int64_t rows,int64_t width,int mode) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    using V=vec::Vectorized<float>;
    const V one(1.f),zero(0.f);
    const int gates=mode==2 ? 4 : mode==3 ? 3 : 1;
    auto sigmoid=[&](V value) { return (one+(-value).exp()).reciprocal(); };
    for (int64_t row=0;row<rows;++row) {
        const int64_t start=row*gates*width,state=row*width;
        int64_t col=0;
        for (;col+V::size()<=width;col+=V::size()) {
            const int64_t count=V::size(),base=start+col;
            auto a=[&](int gate) { return V::loadu(input+base+gate*width,count); };
            auto b=[&](int gate) { return V::loadu(recurrent+base+gate*width,count); };
            V value;
            if (mode==2) {
                const V ingate=sigmoid(a(0)+b(0)),forgetgate=sigmoid(a(1)+b(1));
                const V candidate=(a(2)+b(2)).tanh(),outgate=sigmoid(a(3)+b(3));
                const V next=forgetgate*V::loadu(cell+state+col,count)+ingate*candidate;
                next.store(cy+state+col,count);
                value=outgate*next.tanh();
            } else if (mode==3) {
                const V reset=sigmoid(b(0)+a(0)),update=sigmoid(b(1)+a(1));
                const V candidate=(a(2)+b(2)*reset).tanh();
                value=(V::loadu(hidden+state+col,count)-candidate)*update+candidate;
            } else {
                value=a(0)+b(0);
                value=mode==0 ? vec::clamp_min(value,zero) : value.tanh();
            }
            value.store(hy+state+col,count);
        }
        for (;col<width;++col) {
            const int64_t base=start+col,index=state+col;
            auto a=[&](int gate) { return input[base+gate*width]; };
            auto b=[&](int gate) { return recurrent[base+gate*width]; };
            auto sigmoid_scalar=[](float value) { return 1.f/(1.f+::expf(-value)); };
            if (mode==2) {
                const float i=sigmoid_scalar(a(0)+b(0)),f=sigmoid_scalar(a(1)+b(1));
                const float g=::tanhf(a(2)+b(2)),o=sigmoid_scalar(a(3)+b(3));
                cy[index]=f*cell[index]+i*g;
                hy[index]=o*::tanhf(cy[index]);
            } else if (mode==3) {
                const float reset=sigmoid_scalar(b(0)+a(0)),update=sigmoid_scalar(b(1)+a(1));
                const float candidate=::tanhf(a(2)+b(2)*reset);
                hy[index]=(hidden[index]-candidate)*update+candidate;
            } else {
                const float value=a(0)+b(0);
                hy[index]=mode==0 ? std::max(value,0.f) : ::tanhf(value);
            }
        }
    }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

void int4_pack_impl(const int32_t* src, uint8_t* dst, int64_t n, int64_t k) {
    const int64_t blocks = (n + int4_columns - 1) / int4_columns;
    parallel::parallel_for(0, blocks, 1, [&](int64_t begin, int64_t end) {
        for (int64_t block = begin; block < end; ++block) {
            const int64_t first = block * int4_columns;
            const int64_t width = std::min<int64_t>(int4_columns, n-first);
#if defined(__aarch64__) && !defined(CPU_CAPABILITY_AVX2) && !defined(CPU_CAPABILITY_AVX512)
            // ARM64 zero-transpose SDOT/SME2 layout [N/16, K/8, 16, 4]:
            // each column stores 8 consecutive K nibbles in 4 bytes:
            //   byte[j] = q[col, kb+j] | (q[col, kb+4+j] << 4) for j in 0..3
            // so 16 bytes = 4 cols x 8 K-features, feeding vdotq_s32 and
            // SME2 SMOPA with ZERO in-register transpose!
            if (width == int4_columns && (k % 8 == 0)) {
                for (int64_t kb = 0; kb < k; kb += 8) {
                    uint8_t* d = dst + first * k / 2 + (kb / 8) * 64;
                    for (int64_t col = 0; col < 16; ++col) {
                        const int32_t* s = src + (first + col) * k + kb;
                        d[col * 4 + 0] = static_cast<uint8_t>(s[0] & 0xF) | (static_cast<uint8_t>(s[4] & 0xF) << 4);
                        d[col * 4 + 1] = static_cast<uint8_t>(s[1] & 0xF) | (static_cast<uint8_t>(s[5] & 0xF) << 4);
                        d[col * 4 + 2] = static_cast<uint8_t>(s[2] & 0xF) | (static_cast<uint8_t>(s[6] & 0xF) << 4);
                        d[col * 4 + 3] = static_cast<uint8_t>(s[3] & 0xF) | (static_cast<uint8_t>(s[7] & 0xF) << 4);
                    }
                }
                continue;
            }
#endif
            for (int64_t feature = 0; feature < k; ++feature)
                for (int64_t lane = 0; lane < width/2; ++lane) {
#if defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512)
                    const int64_t low = width == int4_columns ? lane : lane*2;
                    const int64_t high = width == int4_columns ? lane+width/2 : lane*2+1;
#else
                    const int64_t low = lane*2, high = lane*2+1;
#endif
                    dst[first*k/2 + feature*width/2 + lane] =
                        static_cast<uint8_t>(src[(first+low)*k+feature]) |
                        (static_cast<uint8_t>(src[(first+high)*k+feature]) << 4);
                }
        }
    });
}

template<class T, class X = T, class P = T>
void int4_mm_codes(const X* TP_RESTRICT x, const uint8_t* TP_RESTRICT packed,
        const P* TP_RESTRICT params, T* TP_RESTRICT output,
        int64_t m, int64_t n, int64_t k, int64_t group) {
    using FV = vec::Vectorized<float>;
    constexpr int lanes = FV::size(), columns = int4_columns;
#ifdef CPU_CAPABILITY_AVX512
    const __m512 lookup = _mm512_setr_ps(-8.f, -7.f, -6.f, -5.f, -4.f, -3.f, -2.f, -1.f,
                                        0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f);
#endif
    const int64_t nb = (n+columns-1)/columns, mb = (m+3)/4;
    parallel::parallel_for(0, mb*nb, 1, [&](int64_t begin, int64_t end) {
        for (int64_t task = begin; task < end; ++task) {
            const int64_t row = task/nb*4, first = task%nb*columns;
            const int active_width = std::min<int64_t>(columns,n-first), active_rows = std::min<int64_t>(4,m-row);
            auto compute=[&]<int Rows,bool Full>() {
            const int width=Full ? columns : active_width,rows=Full ? Rows : active_rows;
            const int vectors = Full ? 4 : (width+lanes-1)/lanes;
            FV acc[4][4];
            for (int r=0;r<rows;++r) for (int c=0;c<vectors;++c) acc[r][c]=FV(0.f);
            FV scales[4], zeros[4];
            int64_t next_scale=0,group_index=0;
            for (int64_t feature=0;feature<k;++feature) {
                if (feature==next_scale) {
                    #pragma GCC unroll 4
                    for (int c=0;c<vectors;++c) {
                        if (c*lanes+lanes<=width) {
                            const int64_t index=(group_index*n+first+c*lanes)*2;
                            FV a,b;
                            if constexpr (std::is_same_v<P,float>) {
                                a=FV::loadu(params+index); b=FV::loadu(params+index+lanes);
                            } else {
                                using TV=vec::Vectorized<P>;
                                const auto values=vec::convert<float,2>(vec::VectorizedN<P,1>(TV::loadu(params+index)));
                                a=values[0]; b=values[1];
                            }
                            std::tie(scales[c],zeros[c])=vec::deinterleave2(a,b);
                            continue;
                        }
                        alignas(64) float s[lanes]{}, z[lanes]{};
                        for (int lane=0;lane<lanes && c*lanes+lane<width;++lane) {
                            const int64_t index=(group_index*n+first+c*lanes+lane)*2;
                            s[lane]=static_cast<float>(params[index]); z[lane]=static_cast<float>(params[index+1]);
                        }
                        scales[c]=FV::loadu(s); zeros[c]=FV::loadu(z);
                    }
                    next_scale+=group;
                    ++group_index;
                }
                FV activation[4];
                for (int r=0;r<rows;++r) activation[r]=FV(static_cast<float>(x[(row+r)*k+feature]));
                #pragma GCC unroll 4
                for (int c=0;c<vectors;++c) {
                    FV code_vector;
#if defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512)
                    if constexpr (Full) {
                        const int offset=c%(vectors/2)*lanes,shift=(c>=vectors/2)*4;
                        const auto* src=packed+first*k/2+feature*width/2+offset;
#ifdef CPU_CAPABILITY_AVX512
                        auto values=_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
                        code_vector=FV(_mm512_permutexvar_ps(_mm512_srli_epi32(values,shift),lookup));
#else
                        auto values=_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src)));
                        values=_mm256_and_si256(_mm256_srli_epi32(values,shift),_mm256_set1_epi32(15));
                        code_vector=FV(_mm256_cvtepi32_ps(_mm256_sub_epi32(values,_mm256_set1_epi32(8))));
#endif
                    } else
#endif
                    {
                    alignas(64) float codes[lanes]{};
                    for (int lane=0;lane<lanes && c*lanes+lane<width;++lane) {
                        const int col=c*lanes+lane;
#if defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512)
                        const int byte=width==columns ? col%(width/2) : col/2;
                        const int shift=width==columns ? (col>=width/2)*4 : (col%2)*4;
                        codes[lane]=static_cast<float>(((packed[first*k/2+feature*width/2+byte]>>shift)&15)-8);
#elif defined(__aarch64__)
                        if (width == columns && (k % 8 == 0)) {
                            const int64_t kb = feature / 8;
                            const int64_t kf = feature & 7;
                            const uint8_t b = packed[first * k / 2 + kb * 64 + col * 4 + (kf & 3)];
                            const int shift = (kf >= 4) ? 4 : 0;
                            codes[lane] = static_cast<float>(((b >> shift) & 15) - 8);
                        } else {
                            const int byte=col/2, shift=(col%2)*4;
                            codes[lane]=static_cast<float>(((packed[first*k/2+feature*width/2+byte]>>shift)&15)-8);
                        }
#else
                        const int byte=col/2, shift=(col%2)*4;
                        codes[lane]=static_cast<float>(((packed[first*k/2+feature*width/2+byte]>>shift)&15)-8);
#endif
                    }
                    code_vector=FV::loadu(codes);
                    }
                    const FV weight=vec::fmadd(code_vector,scales[c],zeros[c]);
                    #pragma GCC unroll 4
                    for (int r=0;r<rows;++r)
                        acc[r][c]=vec::fmadd(activation[r],weight,acc[r][c]);
                }
            }
            for (int r=0;r<rows;++r) {
                if constexpr (Full) {
                    if constexpr (std::is_same_v<T,float>) {
                        for (int c=0;c<vectors;++c) acc[r][c].store(output+(row+r)*n+first+c*lanes);
                    } else {
                        for (int c=0;c<vectors;c+=2) {
                            const auto values=vec::convert<T,1>(vec::VectorizedN<float,2>(acc[r][c],acc[r][c+1]));
                            values.store(output+(row+r)*n+first+c*lanes);
                        }
                    }
                } else for (int c=0;c<vectors;++c) {
                    alignas(64) float values[lanes]; acc[r][c].store(values);
                    for (int lane=0;lane<lanes && c*lanes+lane<width;++lane)
                        output[(row+r)*n+first+c*lanes+lane]=static_cast<T>(values[lane]);
                }
            }
            };
            if (active_width==columns) {
                switch (active_rows) {
                    case 1: compute.template operator()<1,true>(); break;
                    case 2: compute.template operator()<2,true>(); break;
                    case 3: compute.template operator()<3,true>(); break;
                    default: compute.template operator()<4,true>(); break;
                }
            } else compute.template operator()<4,false>();
        }
    });
}

#ifdef CPU_CAPABILITY_AVX512
template<int Rows, int Columns>
void int4_bfloat16_rows(const BFloat16* TP_RESTRICT x, const uint8_t* TP_RESTRICT packed,
        const BFloat16* TP_RESTRICT params, BFloat16* TP_RESTRICT output,
        int64_t m, int64_t n, int64_t k, int64_t group) {
    using V = vec::Vectorized<float>;
    using B = vec::Vectorized<BFloat16>;
    constexpr int vectors = Columns / 16;
    const __m512 lookup = _mm512_setr_ps(-8.f, -7.f, -6.f, -5.f, -4.f, -3.f, -2.f, -1.f,
                                        0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f);
    parallel::parallel_for(0, m / Rows * (n / Columns), 1, [&](int64_t begin, int64_t end) {
        for (int64_t task = begin; task < end; ++task) {
            const int64_t row = task / (n / Columns) * Rows, col = task % (n / Columns) * Columns;
            const int shift = col % 64 < 32 ? 0 : 4;
            const uint8_t* weight = packed + col / 64 * 32 * k + col % 32;
            V totals[Rows][vectors];
            #pragma GCC unroll 16
            for (int r = 0; r < Rows; ++r) {
                #pragma GCC unroll 2
                for (int c = 0; c < vectors; ++c) totals[r][c] = V(0.f);
            }
            V scales[vectors], zeros[vectors];
            int64_t next_group = 0;
            for (int64_t feature = 0; feature < k; ++feature) {
                if (feature == next_group) {
                    #pragma GCC unroll 2
                    for (int c = 0; c < vectors; ++c) {
                        const auto values = vec::convert<float, 2>(vec::VectorizedN<BFloat16, 1>(
                            B::loadu(params + (feature / group * n + col + c * 16) * 2)));
                        std::tie(scales[c], zeros[c]) = vec::deinterleave2(values[0], values[1]);
                    }
                    next_group += group;
                }
                V decoded[vectors];
                #pragma GCC unroll 2
                for (int c = 0; c < vectors; ++c) {
                    const auto raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(weight + feature * 32 + c * 16)));
                    decoded[c] = vec::fmadd(V(_mm512_permutexvar_ps(_mm512_srli_epi32(raw, shift), lookup)), scales[c], zeros[c]);
                }
                #pragma GCC unroll 16
                for (int r = 0; r < Rows; ++r) {
                    const V activation(static_cast<float>(x[(row + r) * k + feature]));
                    #pragma GCC unroll 2
                    for (int c = 0; c < vectors; ++c) totals[r][c] = vec::fmadd(activation, decoded[c], totals[r][c]);
                }
            }
            #pragma GCC unroll 16
            for (int r = 0; r < Rows; ++r) {
                if constexpr (vectors == 2)
                    vec::convert<BFloat16, 1>(vec::VectorizedN<float, 2>(totals[r][0], totals[r][1])).store(output + (row + r) * n + col);
                else vec::convert<BFloat16>(totals[r][0]).store(output + (row + r) * n + col, Columns);
            }
        }
    });
}
#endif

#if defined(CPU_CAPABILITY_AVX2) && !defined(CPU_CAPABILITY_AVX512)
// Exact group-factored AVX2+FMA INT4 matmul over the canonical [N/32, K, 16] layout.
// Uses exact identity: sum_f a_f * (s * (q_f - 8) + z) = s * sum_f (a_f * q_f) + (z - 8*s) * sum_f a_f
// - Eliminates per-feature modulo/division and cuts inner-loop FMAs in half.
// - Zero YMM register spills: Decode (M=1) uses 15/16 YMMs for 32 cols;
//   Prefill (MR=1..6) processes 16 cols/pass with 12 gacc + 2 w + 1 act + 1 mask = 16/16 YMMs.
// - Supports Float32, BFloat16, and Float16 natively with L1-pinned weight strips
//   and hybrid-core dynamic load balancing via parallel_for_balanced.

template<class T>
inline void load_scale_zero_8(const T* TP_RESTRICT src, __m256& scale, __m256& z_minus_8s) {
    const __m256i lane_order = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    const __m256 neg8 = _mm256_set1_ps(-8.f);
    __m256 a, b;
    if constexpr (std::is_same_v<T, float>) {
        a = _mm256_loadu_ps(src);
        b = _mm256_loadu_ps(src + 8);
    } else if constexpr (std::is_same_v<T, BFloat16>) {
        const auto raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
        vec::cvtbf16_fp32(raw, a, b);
    } else {
        // Float16 via hardware F16C
        a = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
        b = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 8)));
    }
    a = _mm256_permutevar8x32_ps(a, lane_order);
    b = _mm256_permutevar8x32_ps(b, lane_order);
    scale = _mm256_permute2f128_ps(a, b, 0b00100000);
    const __m256 zero = _mm256_permute2f128_ps(a, b, 0b00110001);
    z_minus_8s = _mm256_fmadd_ps(scale, neg8, zero);
}

template<class T>
inline void store_fp32_16(T* TP_RESTRICT dst, __m256 v0, __m256 v1) {
    if constexpr (std::is_same_v<T, float>) {
        _mm256_storeu_ps(dst, v0);
        _mm256_storeu_ps(dst + 8, v1);
    } else if constexpr (std::is_same_v<T, BFloat16>) {
        const __m256i out = vec::cvtfp32_bf16(v0, v1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), out);
    } else {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm256_cvtps_ph(v0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 8), _mm256_cvtps_ph(v1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
}

// Decode M=1 fast path: 32 output columns simultaneously, 15/16 YMM registers, zero spills!
template<class T>
void int4_avx2_gemv_col32(const float* TP_RESTRICT act_f32, const float* TP_RESTRICT act_gsums,
        const uint8_t* TP_RESTRICT packed_col, const T* TP_RESTRICT params_col,
        T* TP_RESTRICT output_col, int64_t n, int64_t k, int64_t group) {
    const int64_t groups = k / group;
    const __m256i mask = _mm256_set1_epi32(0x0F);
    __m256 tot0 = _mm256_setzero_ps();
    __m256 tot1 = _mm256_setzero_ps();
    __m256 tot2 = _mm256_setzero_ps();
    __m256 tot3 = _mm256_setzero_ps();

    for (int64_t g = 0; g < groups; ++g) {
        __m256 g0 = _mm256_setzero_ps();
        __m256 g1 = _mm256_setzero_ps();
        __m256 g2 = _mm256_setzero_ps();
        __m256 g3 = _mm256_setzero_ps();
        const uint8_t* p = packed_col + g * group * 16;
        const float* a = act_f32 + g * group;

        for (int64_t f = 0; f < group; ++f) {
            if (f + 8 < group) {
                _mm_prefetch(reinterpret_cast<const char*>(p + (f + 8) * 16), _MM_HINT_T0);
            }
            const __m256 va = _mm256_set1_ps(a[f]);
            const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + f * 16));
            const __m256i lo_u32 = _mm256_cvtepu8_epi32(bytes);
            const __m256i hi_u32 = _mm256_cvtepu8_epi32(_mm_srli_si128(bytes, 8));
            g0 = _mm256_fmadd_ps(va, _mm256_cvtepi32_ps(_mm256_and_si256(lo_u32, mask)), g0);
            g1 = _mm256_fmadd_ps(va, _mm256_cvtepi32_ps(_mm256_and_si256(hi_u32, mask)), g1);
            g2 = _mm256_fmadd_ps(va, _mm256_cvtepi32_ps(_mm256_srli_epi32(lo_u32, 4)), g2);
            g3 = _mm256_fmadd_ps(va, _mm256_cvtepi32_ps(_mm256_srli_epi32(hi_u32, 4)), g3);
        }

        const __m256 vasum = _mm256_set1_ps(act_gsums[g]);
        const T* pg = params_col + g * n * 2;
        __m256 sc, zm;
        load_scale_zero_8(pg + 0, sc, zm);
        tot0 = _mm256_fmadd_ps(g0, sc, _mm256_fmadd_ps(vasum, zm, tot0));
        load_scale_zero_8(pg + 16, sc, zm);
        tot1 = _mm256_fmadd_ps(g1, sc, _mm256_fmadd_ps(vasum, zm, tot1));
        load_scale_zero_8(pg + 32, sc, zm);
        tot2 = _mm256_fmadd_ps(g2, sc, _mm256_fmadd_ps(vasum, zm, tot2));
        load_scale_zero_8(pg + 48, sc, zm);
        tot3 = _mm256_fmadd_ps(g3, sc, _mm256_fmadd_ps(vasum, zm, tot3));
    }
    store_fp32_16(output_col + 0, tot0, tot1);
    store_fp32_16(output_col + 16, tot2, tot3);
}

// Prefill MR x 32 micro-kernel: splits 32 cols into 2 x 16-col L1-hot passes so
// MR=6 uses 12 gacc + 2 w + 1 act + 1 mask = 16/16 YMM registers (ZERO spills)!
template<class T, int MR>
void int4_avx2_gemm_col32(const float* TP_RESTRICT act_f32, const float* TP_RESTRICT act_gsums,
        const uint8_t* TP_RESTRICT packed_col, const T* TP_RESTRICT params_col,
        T* TP_RESTRICT output_col, int64_t n, int64_t k, int64_t act_stride, int64_t group) {
    const int64_t groups = k / group;
    const __m256i mask = _mm256_set1_epi32(0x0F);
    alignas(32) float tot_lo[MR][16]{};
    alignas(32) float tot_hi[MR][16]{};

    for (int64_t g = 0; g < groups; ++g) {
        const uint8_t* p = packed_col + g * group * 16;
        const T* pg = params_col + g * n * 2;
        if (g + 1 < groups) {
            _mm_prefetch(reinterpret_cast<const char*>(packed_col + (g + 1) * group * 16), _MM_HINT_T0);
        }

        // Pass 0: columns 0..15 (low nibbles)
        {
            __m256 g0[MR], g1[MR];
            #pragma GCC unroll 6
            for (int r = 0; r < MR; ++r) {
                g0[r] = _mm256_setzero_ps();
                g1[r] = _mm256_setzero_ps();
            }
            for (int64_t f = 0; f < group; ++f) {
                const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + f * 16));
                const __m256 w0 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_cvtepu8_epi32(bytes), mask));
                const __m256 w1 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(bytes, 8)), mask));
                #pragma GCC unroll 6
                for (int r = 0; r < MR; ++r) {
                    const __m256 va = _mm256_set1_ps(act_f32[r * act_stride + g * group + f]);
                    g0[r] = _mm256_fmadd_ps(va, w0, g0[r]);
                    g1[r] = _mm256_fmadd_ps(va, w1, g1[r]);
                }
            }
            __m256 sc0, zm0, sc1, zm1;
            load_scale_zero_8(pg + 0, sc0, zm0);
            load_scale_zero_8(pg + 16, sc1, zm1);
            #pragma GCC unroll 6
            for (int r = 0; r < MR; ++r) {
                const __m256 vasum = _mm256_set1_ps(act_gsums[r * groups + g]);
                __m256 t0 = _mm256_load_ps(tot_lo[r]);
                __m256 t1 = _mm256_load_ps(tot_lo[r] + 8);
                t0 = _mm256_fmadd_ps(g0[r], sc0, _mm256_fmadd_ps(vasum, zm0, t0));
                t1 = _mm256_fmadd_ps(g1[r], sc1, _mm256_fmadd_ps(vasum, zm1, t1));
                _mm256_store_ps(tot_lo[r], t0);
                _mm256_store_ps(tot_lo[r] + 8, t1);
            }
        }

        // Pass 1: columns 16..31 (high nibbles; p[0..group*16) is already hot in L1d!)
        {
            __m256 g2[MR], g3[MR];
            #pragma GCC unroll 6
            for (int r = 0; r < MR; ++r) {
                g2[r] = _mm256_setzero_ps();
                g3[r] = _mm256_setzero_ps();
            }
            for (int64_t f = 0; f < group; ++f) {
                const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + f * 16));
                const __m256 w2 = _mm256_cvtepi32_ps(_mm256_srli_epi32(_mm256_cvtepu8_epi32(bytes), 4));
                const __m256 w3 = _mm256_cvtepi32_ps(_mm256_srli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(bytes, 8)), 4));
                #pragma GCC unroll 6
                for (int r = 0; r < MR; ++r) {
                    const __m256 va = _mm256_set1_ps(act_f32[r * act_stride + g * group + f]);
                    g2[r] = _mm256_fmadd_ps(va, w2, g2[r]);
                    g3[r] = _mm256_fmadd_ps(va, w3, g3[r]);
                }
            }
            __m256 sc2, zm2, sc3, zm3;
            load_scale_zero_8(pg + 32, sc2, zm2);
            load_scale_zero_8(pg + 48, sc3, zm3);
            #pragma GCC unroll 6
            for (int r = 0; r < MR; ++r) {
                const __m256 vasum = _mm256_set1_ps(act_gsums[r * groups + g]);
                __m256 t2 = _mm256_load_ps(tot_hi[r]);
                __m256 t3 = _mm256_load_ps(tot_hi[r] + 8);
                t2 = _mm256_fmadd_ps(g2[r], sc2, _mm256_fmadd_ps(vasum, zm2, t2));
                t3 = _mm256_fmadd_ps(g3[r], sc3, _mm256_fmadd_ps(vasum, zm3, t3));
                _mm256_store_ps(tot_hi[r], t2);
                _mm256_store_ps(tot_hi[r] + 8, t3);
            }
        }
    }

    #pragma GCC unroll 6
    for (int r = 0; r < MR; ++r) {
        store_fp32_16(output_col + r * n + 0, _mm256_load_ps(tot_lo[r]), _mm256_load_ps(tot_lo[r] + 8));
        store_fp32_16(output_col + r * n + 16, _mm256_load_ps(tot_hi[r]), _mm256_load_ps(tot_hi[r] + 8));
    }
}

template<class T>
void int4_avx2_dispatch(const T* input, const uint8_t* packed,
        const T* params, T* output, int64_t m, int64_t n,
        int64_t k, int64_t group) {
    const int64_t groups = k / group;
    const int64_t column_blocks = n / 32;
    // Pad activation row stride by 16 floats (64B = 1 cache line) when K is a
    // multiple of 256 (1 KB+) and M > 1 to eliminate 6-way L1d cache-set aliasing.
    const int64_t act_stride = (m > 1 && (k % 256 == 0)) ? (k + 16) : k;

    // Preconvert activations to FP32 once and precompute per-group float sums.
    thread_local std::vector<float> act_f32_buf;
    thread_local std::vector<float> act_gsums_buf;
    const float* act_f32 = nullptr;
    float* act_f32_mut = nullptr;
    if constexpr (std::is_same_v<T, float>) {
        if (act_stride == k) {
            act_f32 = input;
        } else {
            act_f32_buf.resize(static_cast<size_t>(m * act_stride));
            act_f32_mut = act_f32_buf.data();
            act_f32 = act_f32_mut;
        }
    } else {
        act_f32_buf.resize(static_cast<size_t>(m * act_stride));
        act_f32_mut = act_f32_buf.data();
        act_f32 = act_f32_mut;
    }
    act_gsums_buf.resize(static_cast<size_t>(m * groups));
    float* act_gsums = act_gsums_buf.data();

    auto prep_rows = [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const T* src_r = input + r * k;
            float* dst_r = act_f32_mut ? (act_f32_mut + r * act_stride) : nullptr;
            for (int64_t g = 0; g < groups; ++g) {
                __m256 vsum = _mm256_setzero_ps();
                const int64_t base = g * group;
                if constexpr (std::is_same_v<T, float>) {
                    for (int64_t f = 0; f < group; f += 8) {
                        __m256 v0 = _mm256_loadu_ps(src_r + base + f);
                        if (dst_r != nullptr) {
                            _mm256_storeu_ps(dst_r + base + f, v0);
                        }
                        vsum = _mm256_add_ps(vsum, v0);
                    }
                } else if constexpr (std::is_same_v<T, BFloat16>) {
                    for (int64_t f = 0; f < group; f += 16) {
                        __m256 v0, v1;
                        vec::cvtbf16_fp32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_r + base + f)), v0, v1);
                        _mm256_storeu_ps(dst_r + base + f, v0);
                        _mm256_storeu_ps(dst_r + base + f + 8, v1);
                        vsum = _mm256_add_ps(vsum, _mm256_add_ps(v0, v1));
                    }
                } else {
                    for (int64_t f = 0; f < group; f += 8) {
                        __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_r + base + f)));
                        _mm256_storeu_ps(dst_r + base + f, v0);
                        vsum = _mm256_add_ps(vsum, v0);
                    }
                }
                __m128 lo = _mm256_castps256_ps128(vsum);
                __m128 hi = _mm256_extractf128_ps(vsum, 1);
                lo = _mm_add_ps(lo, hi);
                lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
                lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
                act_gsums[r * groups + g] = _mm_cvtss_f32(lo);
            }
        }
    };

    if (m >= 8) {
        parallel::parallel_for_balanced(0, m, 2, prep_rows);
    } else {
        prep_rows(0, m);
    }

    if (m == 1) {
        // Bandwidth-bound decode: dynamically steal 32-column weight blocks across hybrid cores.
        parallel::parallel_for_balanced(0, column_blocks, 2, [&](int64_t cb0, int64_t cb1) {
            for (int64_t cb = cb0; cb < cb1; ++cb) {
                const int64_t col = cb * 32;
                int4_avx2_gemv_col32<T>(
                    act_f32, act_gsums,
                    packed + col * k / 2, params + col * 2, output + col,
                    n, k, group);
            }
        });
        return;
    }

    // Compute-bound prefill: keep each 32-col weight block hot in L1d while sweeping all M rows!
    parallel::parallel_for_balanced(0, column_blocks, 1, [&](int64_t cb0, int64_t cb1) {
        for (int64_t cb = cb0; cb < cb1; ++cb) {
            const int64_t col = cb * 32;
            const uint8_t* w_col = packed + col * k / 2;
            const T* p_col = params + col * 2;
            int64_t row = 0;
            for (; row + 6 <= m; row += 6) {
                int4_avx2_gemm_col32<T, 6>(
                    act_f32 + row * act_stride, act_gsums + row * groups,
                    w_col, p_col, output + row * n + col, n, k, act_stride, group);
            }
            const int64_t rem = m - row;
            if (rem == 5) {
                int4_avx2_gemm_col32<T, 5>(act_f32 + row * act_stride, act_gsums + row * groups, w_col, p_col, output + row * n + col, n, k, act_stride, group);
            } else if (rem == 4) {
                int4_avx2_gemm_col32<T, 4>(act_f32 + row * act_stride, act_gsums + row * groups, w_col, p_col, output + row * n + col, n, k, act_stride, group);
            } else if (rem == 3) {
                int4_avx2_gemm_col32<T, 3>(act_f32 + row * act_stride, act_gsums + row * groups, w_col, p_col, output + row * n + col, n, k, act_stride, group);
            } else if (rem == 2) {
                int4_avx2_gemm_col32<T, 2>(act_f32 + row * act_stride, act_gsums + row * groups, w_col, p_col, output + row * n + col, n, k, act_stride, group);
            } else if (rem == 1) {
                int4_avx2_gemv_col32<T>(act_f32 + row * act_stride, act_gsums + row * groups, w_col, p_col, output + row * n + col, n, k, group);
            }
        }
    });
}
#endif

#if defined(__aarch64__)
// Exact group-factored ARM64 NEON + Apple Accelerate AMX/SME2 INT4 matmul
// over the canonical [N/32, K, 16] packed layout.
// - Decode (M=1) and small batch (M<16): zero-unpacking 32-col NEON FMA kernel
//   (22/32 NEON registers, zero spills) with hybrid-core dynamic load balancing.
// - Prefill (M>=16 on Apple Silicon): L2-tiled NEON dequantize into K-major
//   [K, NC] strips + single-shot Accelerate cblas_sgemm (AMX/SME2 hardware matrix
//   engine at multi-TFLOP/s, zero nested thread oversubscription).

static inline float32x4_t neon_bf16_load4_f32(const uint16_t* p) {
    return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(p)), 16));
}

static inline void neon_f32_store4_bf16(uint16_t* dst, float32x4_t v) {
    const uint32x4_t u = vreinterpretq_u32_f32(v);
    const uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1));
    const uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7FFF), lsb);
    const uint32x4_t abs_u = vandq_u32(u, vdupq_n_u32(0x7FFFFFFF));
    const uint32x4_t is_nan = vcgtq_u32(abs_u, vdupq_n_u32(0x7F800000));
    const uint32x4_t rounded = vshrq_n_u32(vaddq_u32(u, bias), 16);
    const uint32x4_t nan_val = vorrq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(0x0040));
    vst1_u16(dst, vmovn_u32(vbslq_u32(is_nan, nan_val, rounded)));
}

template<class T>
static inline void neon_load_scale_zero_4(const T* TP_RESTRICT src,
        float32x4_t& scale, float32x4_t& z_minus_8s) {
    if constexpr (std::is_same_v<T, float>) {
        const float32x4x2_t sz = vld2q_f32(src);
        scale = sz.val[0];
        z_minus_8s = vfmsq_n_f32(sz.val[1], scale, 8.0f);
    } else if constexpr (std::is_same_v<T, BFloat16>) {
        const uint16x4x2_t raw = vld2_u16(reinterpret_cast<const uint16_t*>(src));
        scale = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(raw.val[0]), 16));
        const float32x4_t zero = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(raw.val[1]), 16));
        z_minus_8s = vfmsq_n_f32(zero, scale, 8.0f);
    } else {
        const uint16x4x2_t raw = vld2_u16(reinterpret_cast<const uint16_t*>(src));
        scale = vcvt_f32_f16(vreinterpret_f16_u16(raw.val[0]));
        const float32x4_t zero = vcvt_f32_f16(vreinterpret_f16_u16(raw.val[1]));
        z_minus_8s = vfmsq_n_f32(zero, scale, 8.0f);
    }
}

template<class T>
static inline void neon_store_fp32_4(T* TP_RESTRICT dst, float32x4_t v) {
    if constexpr (std::is_same_v<T, float>) {
        vst1q_f32(dst, v);
    } else if constexpr (std::is_same_v<T, BFloat16>) {
        neon_f32_store4_bf16(reinterpret_cast<uint16_t*>(dst), v);
    } else {
        vst1_u16(reinterpret_cast<uint16_t*>(dst), vreinterpret_u16_f16(vcvt_f16_f32(v)));
    }
}

#if defined(__APPLE__)
static inline bool arm64_has_dotprod() {
    static const bool ok = [] {
        int v = 0; size_t l = sizeof(v);
        return sysctlbyname("hw.optional.arm.FEAT_DotProd", &v, &l, nullptr, 0) == 0 && v == 1;
    }();
    return ok;
}

static inline bool arm64_has_sme() {
    static const bool ok = [] {
        int v = 0; size_t l = sizeof(v);
        return sysctlbyname("hw.optional.arm.FEAT_SME", &v, &l, nullptr, 0) == 0 && v == 1;
    }();
    return ok;
}
#else
static inline bool arm64_has_dotprod() {
#if defined(__ARM_FEATURE_DOTPROD)
    return true;
#else
    return false;
#endif
}
static inline bool arm64_has_sme() { return false; }
#endif

// Load 4 raw (scale, zero) pairs from [K/group, N, 2] without subtracting 8*s
// (used when weights are centered to signed int8 q - 8 in [-8, +7]).
template<class T>
static inline void neon_load_raw_sz_4(const T* TP_RESTRICT src,
        float32x4_t& scale, float32x4_t& zero) {
    if constexpr (std::is_same_v<T, float>) {
        const float32x4x2_t sz = vld2q_f32(src);
        scale = sz.val[0];
        zero = sz.val[1];
    } else if constexpr (std::is_same_v<T, BFloat16>) {
        const uint16x4x2_t raw = vld2_u16(reinterpret_cast<const uint16_t*>(src));
        scale = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(raw.val[0]), 16));
        zero = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(raw.val[1]), 16));
    } else {
        const uint16x4x2_t raw = vld2_u16(reinterpret_cast<const uint16_t*>(src));
        scale = vcvt_f32_f16(vreinterpret_f16_u16(raw.val[0]));
        zero = vcvt_f32_f16(vreinterpret_f16_u16(raw.val[1]));
    }
}

// ZERO-TRANSPOSE ARMv8.2 SDOT (vdotq_s32) Decode GEMV on [N/16, K/8, 16, 4]!
// Single sequential hardware-prefetched weight stream per core.
// When ContigParams=true, params_col is [N/16, K/g, 16, 2] (sequential per col16),
// eliminating 64KB+ strided TLB misses and hitting ~140 GB/s cold DRAM on Apple M6!
template<class T, bool ContigParams>
#if defined(__clang__)
__attribute__((target("dotprod"), noinline))
#else
__attribute__((target("arch=armv8.2-a+dotprod"), noinline))
#endif
static void int4_neon_sdot_gemv_col16(
        const int8_t* TP_RESTRICT act_i8,
        const float* TP_RESTRICT act_scales,
        const float* TP_RESTRICT act_gsums,
        const int32_t* TP_RESTRICT act_i8_gsums,
        const uint8_t* TP_RESTRICT packed_col,
        const T* TP_RESTRICT params_col,
        T* TP_RESTRICT output_col, int64_t n, int64_t k, int64_t group) {
    const int64_t groups = k / group;
    const int64_t g8 = group / 8;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t tot0 = vdupq_n_f32(0.f), tot1 = vdupq_n_f32(0.f);
    float32x4_t tot2 = vdupq_n_f32(0.f), tot3 = vdupq_n_f32(0.f);

    for (int64_t g = 0; g < groups; ++g) {
        int32x4_t c0 = vdupq_n_s32(0), c1 = vdupq_n_s32(0);
        int32x4_t c2 = vdupq_n_s32(0), c3 = vdupq_n_s32(0);
        const uint8_t* p = packed_col + g * g8 * 64;
        const int8_t* a = act_i8 + g * group;

        for (int64_t b = 0; b < g8; ++b) {
            const uint8_t* pb = p + b * 64;
            if constexpr (!ContigParams) {
                if (b + 2 < g8) __builtin_prefetch(pb + 128, 0, 1);
            }
            const int32x2_t a32 = vreinterpret_s32_s8(vld1_s8(a + b * 8));
            const int8x16_t va0 = vreinterpretq_s8_s32(vdupq_lane_s32(a32, 0));
            const int8x16_t va1 = vreinterpretq_s8_s32(vdupq_lane_s32(a32, 1));

            const uint8x16_t r0 = vld1q_u8(pb + 0);
            const uint8x16_t r1 = vld1q_u8(pb + 16);
            const uint8x16_t r2 = vld1q_u8(pb + 32);
            const uint8x16_t r3 = vld1q_u8(pb + 48);

            c0 = vdotq_s32(c0, vreinterpretq_s8_u8(vandq_u8(r0, mask)), va0);
            c0 = vdotq_s32(c0, vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)),  va1);
            c1 = vdotq_s32(c1, vreinterpretq_s8_u8(vandq_u8(r1, mask)), va0);
            c1 = vdotq_s32(c1, vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)),  va1);
            c2 = vdotq_s32(c2, vreinterpretq_s8_u8(vandq_u8(r2, mask)), va0);
            c2 = vdotq_s32(c2, vreinterpretq_s8_u8(vshrq_n_u8(r2, 4)),  va1);
            c3 = vdotq_s32(c3, vreinterpretq_s8_u8(vandq_u8(r3, mask)), va0);
            c3 = vdotq_s32(c3, vreinterpretq_s8_u8(vshrq_n_u8(r3, 4)),  va1);
        }

        const int32x4_t vbias = vdupq_n_s32(8 * act_i8_gsums[g]);
        const float asc = act_scales[g];
        const float asum = act_gsums[g];
        const T* pg = ContigParams ? (params_col + g * 32) : (params_col + g * n * 2);
        float32x4_t sc, zr;
        neon_load_raw_sz_4(pg + 0,  sc, zr); tot0 = vfmaq_f32(vfmaq_n_f32(tot0, zr, asum), vcvtq_f32_s32(vsubq_s32(c0, vbias)), vmulq_n_f32(sc, asc));
        neon_load_raw_sz_4(pg + 8,  sc, zr); tot1 = vfmaq_f32(vfmaq_n_f32(tot1, zr, asum), vcvtq_f32_s32(vsubq_s32(c1, vbias)), vmulq_n_f32(sc, asc));
        neon_load_raw_sz_4(pg + 16, sc, zr); tot2 = vfmaq_f32(vfmaq_n_f32(tot2, zr, asum), vcvtq_f32_s32(vsubq_s32(c2, vbias)), vmulq_n_f32(sc, asc));
        neon_load_raw_sz_4(pg + 24, sc, zr); tot3 = vfmaq_f32(vfmaq_n_f32(tot3, zr, asum), vcvtq_f32_s32(vsubq_s32(c3, vbias)), vmulq_n_f32(sc, asc));
    }

    neon_store_fp32_4(output_col + 0, tot0);
    neon_store_fp32_4(output_col + 4, tot1);
    neon_store_fp32_4(output_col + 8, tot2);
    neon_store_fp32_4(output_col + 12, tot3);
}

#if defined(TP_ARM64_HAS_SME_HEADER)
// Pure matrix-multiply SME2 SMOPA across all mblocks for one (nb, group).
// Keeps vector FP32 epilogue on NEON CPU cores (avoids contending on the
// shared Apple Silicon SME unit!). Hits 1,665+ t/s on g=128 pp512!
__arm_new("za")
__attribute__((target("sme")))
static void int4_sme_smopa_group_all_mblocks(
        const int8_t* TP_RESTRICT Ap_g,  // [mblocks, group/4, 32, 4]
        const int8_t* TP_RESTRICT Bp,    // [group/4, 32, 4]
        int32_t* TP_RESTRICT C32_all,    // [mblocks, 32, 32]
        int64_t mblocks, int64_t group) __arm_streaming {
    const svbool_t pg = svptrue_b8();
    const svbool_t pg32 = svptrue_b32();
    const int64_t g4 = group / 4;
    const int64_t g_bytes = g4 * 128;
    for (int64_t mb = 0; mb < mblocks; ++mb) {
        svzero_za();
        const int8_t* Ap = Ap_g + mb * g_bytes;
        for (int64_t k = 0; k < g4; ++k) {
            const svint8_t a0 = svld1_s8(pg, Ap + k * 128);
            const svint8_t a1 = svld1_s8(pg, Ap + k * 128 + 64);
            const svint8_t b0 = svld1_s8(pg, Bp + k * 128);
            const svint8_t b1 = svld1_s8(pg, Bp + k * 128 + 64);
            svmopa_za32_s8_m(0, pg, pg, a0, b0);
            svmopa_za32_s8_m(1, pg, pg, a0, b1);
            svmopa_za32_s8_m(2, pg, pg, a1, b0);
            svmopa_za32_s8_m(3, pg, pg, a1, b1);
        }
        int32_t* C32 = C32_all + mb * 1024;
        for (int r = 0; r < 16; ++r) {
            svst1_hor_za32(0, r, pg32, C32 + r * 32);
            svst1_hor_za32(1, r, pg32, C32 + r * 32 + 16);
            svst1_hor_za32(2, r, pg32, C32 + (r + 16) * 32);
            svst1_hor_za32(3, r, pg32, C32 + (r + 16) * 32 + 16);
        }
    }
}

// SME2 BFMOPA (BF16 x BF16 -> FP32 ZA) over the ENTIRE K in a single ZA pass!
// Used for small groups (g=32) where SMOPA's 64-256 per-group ZA drains hurt:
// zero per-group epilogue, zero activation quantization, 2.48 TFLOP/s on Apple M6!
__arm_new("za")
__attribute__((target("sme,bf16")))
static void int4_sme_bfmopa_tile_all_mblocks(
        const bfloat16_t* TP_RESTRICT Ap,  // [mblocks, K/2, 32, 2]
        const bfloat16_t* TP_RESTRICT Bp,  // [K/2, 32, 2]
        float* TP_RESTRICT C_all,          // [mblocks, 32, 32]
        int64_t mblocks, int64_t k) __arm_streaming {
    const svbool_t pg16 = svptrue_b16();
    const svbool_t pg32 = svptrue_b32();
    const int64_t k2 = k / 2;
    for (int64_t mb = 0; mb < mblocks; ++mb) {
        svzero_za();
        const bfloat16_t* Am = Ap + mb * k2 * 64;
        for (int64_t j = 0; j < k2; ++j) {
            const svbfloat16_t a0 = svld1_bf16(pg16, Am + j * 64);
            const svbfloat16_t a1 = svld1_bf16(pg16, Am + j * 64 + 32);
            const svbfloat16_t b0 = svld1_bf16(pg16, Bp + j * 64);
            const svbfloat16_t b1 = svld1_bf16(pg16, Bp + j * 64 + 32);
            svmopa_za32_bf16_m(0, pg16, pg16, a0, b0);
            svmopa_za32_bf16_m(1, pg16, pg16, a0, b1);
            svmopa_za32_bf16_m(2, pg16, pg16, a1, b0);
            svmopa_za32_bf16_m(3, pg16, pg16, a1, b1);
        }
        float* Cm = C_all + mb * 1024;
        for (int r = 0; r < 16; ++r) {
            svst1_hor_za32(0, r, pg32, Cm + r * 32);
            svst1_hor_za32(1, r, pg32, Cm + r * 32 + 16);
            svst1_hor_za32(2, r, pg32, Cm + (r + 16) * 32);
            svst1_hor_za32(3, r, pg32, Cm + (r + 16) * 32 + 16);
        }
    }
}

// NEON dequantize one 16-col block [K/8, 16, 4] -> SME BFMOPA [K/2, 32, 2] half (offset 0 or 32 bytes).
template<class T>
static inline void unpack_col16_to_sme_bf16(
        const uint8_t* TP_RESTRICT p_col,
        const T* TP_RESTRICT params_col,
        uint32_t* TP_RESTRICT B_pairs, // [K/2, 32] uint32_t (each = 2 bf16s)
        int64_t col_half_off,          // 0 or 16
        int64_t n, int64_t k, int64_t group, bool contig_params) {
    const int64_t groups = k / group;
    const int64_t g8 = group / 8;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const uint32x4_t round_bias = vdupq_n_u32(0x7FFFu);
    for (int64_t g = 0; g < groups; ++g) {
        const T* pg = contig_params ? (params_col + g * 32) : (params_col + g * n * 2);
        float sc_arr[16], zm_arr[16];
        for (int q = 0; q < 4; ++q) {
            float32x4_t sc, zm;
            neon_load_scale_zero_4(pg + q * 8, sc, zm);
            vst1q_f32(sc_arr + q * 4, sc);
            vst1q_f32(zm_arr + q * 4, zm);
        }
        const uint8_t* p = p_col + g * g8 * 64;
        const int64_t k2_base = (g * group) / 2;
        for (int64_t b = 0; b < g8; ++b) {
            const uint8_t* pb = p + b * 64;
            uint32_t* d0 = B_pairs + (k2_base + b * 4 + 0) * 32 + col_half_off;
            uint32_t* d1 = B_pairs + (k2_base + b * 4 + 1) * 32 + col_half_off;
            uint32_t* d2 = B_pairs + (k2_base + b * 4 + 2) * 32 + col_half_off;
            uint32_t* d3 = B_pairs + (k2_base + b * 4 + 3) * 32 + col_half_off;
            for (int q = 0; q < 4; ++q) {
                const uint8x16_t raw = vld1q_u8(pb + q * 16);
                const uint8x16_t lo8 = vandq_u8(raw, mask);
                const uint8x16_t hi8 = vshrq_n_u8(raw, 4);
                const uint16x8_t l0 = vmovl_u8(vget_low_u8(lo8));
                const uint16x8_t l1 = vmovl_u8(vget_high_u8(lo8));
                const uint16x8_t h0 = vmovl_u8(vget_low_u8(hi8));
                const uint16x8_t h1 = vmovl_u8(vget_high_u8(hi8));
                const uint32x4_t ql[4] = {
                    vmovl_u16(vget_low_u16(l0)), vmovl_u16(vget_high_u16(l0)),
                    vmovl_u16(vget_low_u16(l1)), vmovl_u16(vget_high_u16(l1))
                };
                const uint32x4_t qh[4] = {
                    vmovl_u16(vget_low_u16(h0)), vmovl_u16(vget_high_u16(h0)),
                    vmovl_u16(vget_low_u16(h1)), vmovl_u16(vget_high_u16(h1))
                };
                for (int c = 0; c < 4; ++c) {
                    const int col_c = q * 4 + c;
                    const float32x4_t vsc = vdupq_n_f32(sc_arr[col_c]);
                    const float32x4_t vzm = vdupq_n_f32(zm_arr[col_c]);
                    const uint32x4_t fl = vreinterpretq_u32_f32(vfmaq_f32(vzm, vcvtq_f32_u32(ql[c]), vsc));
                    const uint32x4_t fh = vreinterpretq_u32_f32(vfmaq_f32(vzm, vcvtq_f32_u32(qh[c]), vsc));
                    const uint32x2_t pl = vreinterpret_u32_u16(vshrn_n_u32(vaddq_u32(fl, round_bias), 16));
                    const uint32x2_t ph = vreinterpret_u32_u16(vshrn_n_u32(vaddq_u32(fh, round_bias), 16));
                    d0[col_c] = vget_lane_u32(pl, 0);
                    d1[col_c] = vget_lane_u32(pl, 1);
                    d2[col_c] = vget_lane_u32(ph, 0);
                    d3[col_c] = vget_lane_u32(ph, 1);
                }
            }
        }
    }
}

// ZERO-TRANSPOSE unpack from [N/16, K/8, 16, 4] directly to SME2 [group/4, 32, 4]!
static inline void unpack_col32_group_to_sme_i8(
        const uint8_t* TP_RESTRICT p0,
        const uint8_t* TP_RESTRICT p1,
        int8_t* TP_RESTRICT B_pack, int64_t group) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int64_t g8 = group / 8;
    for (int64_t b = 0; b < g8; ++b) {
        const uint8_t* s0 = p0 + b * 64;
        const uint8_t* s1 = p1 + b * 64;
        uint8_t* d_lo = reinterpret_cast<uint8_t*>(B_pack) + (b * 2) * 128;
        uint8_t* d_hi = d_lo + 128;
        for (int q = 0; q < 4; ++q) {
            const uint8x16_t v0 = vld1q_u8(s0 + q * 16);
            const uint8x16_t v1 = vld1q_u8(s1 + q * 16);
            vst1q_u8(d_lo + q * 16,      vandq_u8(v0, mask));
            vst1q_u8(d_hi + q * 16,      vshrq_n_u8(v0, 4));
            vst1q_u8(d_lo + 64 + q * 16, vandq_u8(v1, mask));
            vst1q_u8(d_hi + 64 + q * 16, vshrq_n_u8(v1, 4));
        }
    }
}

template<class T>
__attribute__((target("sme"), noinline))
static void int4_sme_smopa_worker(
        const int8_t* TP_RESTRICT Ap, const float* TP_RESTRICT asc,
        const float* TP_RESTRICT agsum, const int32_t* TP_RESTRICT ai8sum,
        const uint8_t* TP_RESTRICT packed,
        const T* TP_RESTRICT params, T* TP_RESTRICT output,
        int64_t nb0, int64_t nb1, int64_t m, int64_t n, int64_t k,
        int64_t group, bool contig_params) {
    const int64_t groups = k / group;
    const int64_t mblocks = (m + 31) / 32;
    const int64_t g_bytes = (group / 4) * 128;
    thread_local std::vector<int8_t> tl_bp;
    thread_local std::vector<int32_t> tl_c32;
    thread_local std::vector<float> tl_f32;
    if (static_cast<int64_t>(tl_bp.size()) < g_bytes) tl_bp.resize(static_cast<size_t>(g_bytes));
    if (static_cast<int64_t>(tl_c32.size()) < mblocks * 1024) tl_c32.resize(static_cast<size_t>(mblocks * 1024));
    if (static_cast<int64_t>(tl_f32.size()) < m * 32) tl_f32.resize(static_cast<size_t>(m * 32));

    for (int64_t nb = nb0; nb < nb1; ++nb) {
        std::memset(tl_f32.data(), 0, static_cast<size_t>(m * 32) * sizeof(float));
        const int64_t col = nb * 32;
        const uint8_t* p0 = packed + static_cast<size_t>(nb * 2) * k * 8;
        const uint8_t* p1 = packed + static_cast<size_t>(nb * 2 + 1) * k * 8;
        const T* par0 = contig_params ? (params + static_cast<size_t>(nb * 2) * groups * 32) : (params + col * 2);
        const T* par1 = contig_params ? (params + static_cast<size_t>(nb * 2 + 1) * groups * 32) : (params + (col + 16) * 2);

        for (int64_t g = 0; g < groups; ++g) {
            unpack_col32_group_to_sme_i8(p0 + g * group * 8, p1 + g * group * 8, tl_bp.data(), group);
            int4_sme_smopa_group_all_mblocks(
                Ap + (g * mblocks) * g_bytes, tl_bp.data(), tl_c32.data(), mblocks, group);

            const T* pg0 = contig_params ? (par0 + g * 32) : (par0 + g * n * 2);
            const T* pg1 = contig_params ? (par1 + g * 32) : (par1 + g * n * 2);
            float32x4_t sc[8], zr[8];
            for (int c = 0; c < 4; ++c) neon_load_raw_sz_4(pg0 + c * 8, sc[c], zr[c]);
            for (int c = 0; c < 4; ++c) neon_load_raw_sz_4(pg1 + c * 8, sc[4 + c], zr[4 + c]);

            for (int64_t row = 0; row < m; ++row) {
                const float as = asc[row * groups + g];
                const float asum = agsum[row * groups + g];
                const int32x4_t vbias = vdupq_n_s32(8 * ai8sum[row * groups + g]);
                float* frow = tl_f32.data() + row * 32;
                const int32_t* crow = tl_c32.data() + row * 32;
                for (int c = 0; c < 8; ++c) {
                    float32x4_t acc = vld1q_f32(frow + c * 4);
                    acc = vfmaq_n_f32(acc, zr[c], asum);
                    acc = vfmaq_f32(acc, vcvtq_f32_s32(vsubq_s32(vld1q_s32(crow + c * 4), vbias)), vmulq_n_f32(sc[c], as));
                    vst1q_f32(frow + c * 4, acc);
                }
            }
        }
        for (int64_t row = 0; row < m; ++row) {
            const float* sr = tl_f32.data() + row * 32;
            T* dr = output + row * n + col;
            for (int c = 0; c < 8; ++c) neon_store_fp32_4(dr + c * 4, vld1q_f32(sr + c * 4));
        }
    }
}

template<class T>
__attribute__((target("sme,bf16"), noinline))
static void int4_sme_bfmopa_worker(
        const bfloat16_t* TP_RESTRICT Ap,
        const uint8_t* TP_RESTRICT packed,
        const T* TP_RESTRICT params, T* TP_RESTRICT output,
        int64_t nb0, int64_t nb1, int64_t m, int64_t n, int64_t k,
        int64_t group, bool contig_params) {
    const int64_t groups = k / group;
    const int64_t mblocks = (m + 31) / 32;
    thread_local std::vector<uint32_t> tl_bp;
    thread_local std::vector<float> tl_c32;
    if (static_cast<int64_t>(tl_bp.size()) < (k / 2) * 32) tl_bp.resize(static_cast<size_t>((k / 2) * 32));
    if (static_cast<int64_t>(tl_c32.size()) < mblocks * 1024) tl_c32.resize(static_cast<size_t>(mblocks * 1024));

    for (int64_t nb = nb0; nb < nb1; ++nb) {
        const int64_t col = nb * 32;
        const uint8_t* p0 = packed + static_cast<size_t>(nb * 2) * k * 8;
        const uint8_t* p1 = packed + static_cast<size_t>(nb * 2 + 1) * k * 8;
        const T* par0 = contig_params ? (params + static_cast<size_t>(nb * 2) * groups * 32) : (params + col * 2);
        const T* par1 = contig_params ? (params + static_cast<size_t>(nb * 2 + 1) * groups * 32) : (params + (col + 16) * 2);

        unpack_col16_to_sme_bf16<T>(p0, par0, tl_bp.data(), 0,  n, k, group, contig_params);
        unpack_col16_to_sme_bf16<T>(p1, par1, tl_bp.data(), 16, n, k, group, contig_params);

        int4_sme_bfmopa_tile_all_mblocks(
            Ap, reinterpret_cast<const bfloat16_t*>(tl_bp.data()), tl_c32.data(), mblocks, k);

        for (int64_t row = 0; row < m; ++row) {
            const float* sr = tl_c32.data() + row * 32;
            T* dr = output + row * n + col;
            for (int c = 0; c < 8; ++c) neon_store_fp32_4(dr + c * 4, vld1q_f32(sr + c * 4));
        }
    }
}
#endif

// Exact FP32 Decode M=1 on ARM64 [N/16, K/8, 16, 4] layout.
template<class T>
static void int4_neon_gemv_col16(const float* TP_RESTRICT act_f32, const float* TP_RESTRICT act_gsums,
        const uint8_t* TP_RESTRICT packed_col, const T* TP_RESTRICT params_col,
        T* TP_RESTRICT output_col, int64_t n, int64_t k, int64_t group, bool contig_params = false) {
    const int64_t groups = k / group;
    const int64_t g8 = group / 8;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t tot[4] = {vdupq_n_f32(0.f), vdupq_n_f32(0.f), vdupq_n_f32(0.f), vdupq_n_f32(0.f)};

    for (int64_t g = 0; g < groups; ++g) {
        float32x4_t acc[16];
        for (int c = 0; c < 16; ++c) acc[c] = vdupq_n_f32(0.f);
        const uint8_t* p = packed_col + g * g8 * 64;
        const float* a = act_f32 + g * group;

        for (int64_t b = 0; b < g8; ++b) {
            const uint8_t* pb = p + b * 64;
            const float32x4_t a_lo = vld1q_f32(a + b * 8);
            const float32x4_t a_hi = vld1q_f32(a + b * 8 + 4);
            for (int q = 0; q < 4; ++q) {
                const uint8x16_t raw = vld1q_u8(pb + q * 16);
                const uint8x16_t lo8 = vandq_u8(raw, mask);
                const uint8x16_t hi8 = vshrq_n_u8(raw, 4);
                const uint16x8_t l0 = vmovl_u8(vget_low_u8(lo8));
                const uint16x8_t l1 = vmovl_u8(vget_high_u8(lo8));
                const uint16x8_t h0 = vmovl_u8(vget_low_u8(hi8));
                const uint16x8_t h1 = vmovl_u8(vget_high_u8(hi8));
                acc[q * 4 + 0] = vfmaq_f32(acc[q * 4 + 0], vcvtq_f32_u32(vmovl_u16(vget_low_u16(l0))), a_lo);
                acc[q * 4 + 1] = vfmaq_f32(acc[q * 4 + 1], vcvtq_f32_u32(vmovl_u16(vget_high_u16(l0))), a_lo);
                acc[q * 4 + 2] = vfmaq_f32(acc[q * 4 + 2], vcvtq_f32_u32(vmovl_u16(vget_low_u16(l1))), a_lo);
                acc[q * 4 + 3] = vfmaq_f32(acc[q * 4 + 3], vcvtq_f32_u32(vmovl_u16(vget_high_u16(l1))), a_lo);
                acc[q * 4 + 0] = vfmaq_f32(acc[q * 4 + 0], vcvtq_f32_u32(vmovl_u16(vget_low_u16(h0))), a_hi);
                acc[q * 4 + 1] = vfmaq_f32(acc[q * 4 + 1], vcvtq_f32_u32(vmovl_u16(vget_high_u16(h0))), a_hi);
                acc[q * 4 + 2] = vfmaq_f32(acc[q * 4 + 2], vcvtq_f32_u32(vmovl_u16(vget_low_u16(h1))), a_hi);
                acc[q * 4 + 3] = vfmaq_f32(acc[q * 4 + 3], vcvtq_f32_u32(vmovl_u16(vget_high_u16(h1))), a_hi);
            }
        }
        const float asum = act_gsums[g];
        const T* pg = contig_params ? (params_col + g * 32) : (params_col + g * n * 2);
        for (int q = 0; q < 4; ++q) {
            const float32x4_t p01 = vpaddq_f32(acc[q * 4 + 0], acc[q * 4 + 1]);
            const float32x4_t p23 = vpaddq_f32(acc[q * 4 + 2], acc[q * 4 + 3]);
            const float32x4_t gsum4 = vpaddq_f32(p01, p23);
            float32x4_t sc, zm;
            neon_load_scale_zero_4(pg + q * 8, sc, zm);
            tot[q] = vfmaq_f32(vfmaq_n_f32(tot[q], zm, asum), gsum4, sc);
        }
    }
    for (int q = 0; q < 4; ++q) neon_store_fp32_4(output_col + q * 4, tot[q]);
}

// Small/medium batch exact FP32 NEON MR x 16 micro-kernel on [N/16, K/8, 16, 4].
template<class T, int MR>
static void int4_neon_gemm_col16(const float* TP_RESTRICT act_f32, const float* TP_RESTRICT act_gsums,
        const uint8_t* TP_RESTRICT packed_col, const T* TP_RESTRICT params_col,
        T* TP_RESTRICT output_col, int64_t n, int64_t k, int64_t group, bool contig_params = false) {
    for (int r = 0; r < MR; ++r) {
        int4_neon_gemv_col16<T>(
            act_f32 + r * k, act_gsums + r * (k / group),
            packed_col, params_col, output_col + r * n, n, k, group, contig_params);
    }
}

template<class T>
static void int4_arm64_dispatch(const T* input, const uint8_t* packed,
        const T* params, T* output, int64_t m, int64_t n,
        int64_t k, int64_t group, bool contig_params) {
    const int64_t groups = k / group;
    const int64_t column_blocks = n / 16;

    // For BF16/FP16 serving activations (7-10 bit mantissa):
    //   - Prefill (M >= 16) on Apple SME2:
    //       group >= 64 (g=128): SMOPA INT8 (~3.9 TFLOP/s, 1,665+ t/s)
    //       group <  64 (g=32) & BF16: BFMOPA BF16 (2.48 TFLOP/s, 1 ZA drain!)
    //   - Decode (M == 1): zero-transpose ARMv8.2 SDOT (~140 GB/s cold DRAM)
    if constexpr (!std::is_same_v<T, float>) {
#if defined(TP_ARM64_HAS_SME_HEADER)
        if (m >= 16 && (n % 32 == 0) && (group % 4 == 0) && arm64_has_sme()) {
            const int64_t mblocks = (m + 31) / 32;
            const int64_t ntiles = n / 32;
            if constexpr (std::is_same_v<T, BFloat16>) {
                if (group < 64) {
                    const int64_t k2 = k / 2;
                    thread_local std::vector<uint32_t> ap_bf_buf;
                    ap_bf_buf.resize(static_cast<size_t>(mblocks * k2 * 32));
                    uint32_t* Ap_pairs = ap_bf_buf.data();
                    parallel::parallel_for_balanced(0, mblocks, 1, [&](int64_t mb0, int64_t mb1) {
                        for (int64_t mb = mb0; mb < mb1; ++mb) {
                            const int64_t r0 = mb * 32;
                            const int64_t r_end = std::min<int64_t>(32, m - r0);
                            uint32_t* dst_mb = Ap_pairs + mb * k2 * 32;
                            if (r_end < 32) std::memset(dst_mb, 0, static_cast<size_t>(k2 * 32) * sizeof(uint32_t));
                            for (int64_t r = 0; r < r_end; ++r) {
                                const auto* src32 = reinterpret_cast<const uint32_t*>(input + (r0 + r) * k);
                                for (int64_t j = 0; j < k2; ++j) {
                                    dst_mb[j * 32 + r] = src32[j];
                                }
                            }
                        }
                    });
                    parallel::parallel_for_balanced(0, ntiles, 1, [&](int64_t nb0, int64_t nb1) {
                        int4_sme_bfmopa_worker<T>(
                            reinterpret_cast<const bfloat16_t*>(Ap_pairs),
                            packed, params, output, nb0, nb1, m, n, k, group, contig_params);
                    });
                    return;
                }
            }

            const int64_t g_bytes = (group / 4) * 128;
            thread_local std::vector<int8_t> ap_buf;
            thread_local std::vector<float> asc_buf, agsum_buf;
            thread_local std::vector<int32_t> ai8sum_buf;
            ap_buf.resize(static_cast<size_t>(groups * mblocks * g_bytes));
            asc_buf.resize(static_cast<size_t>(m * groups));
            agsum_buf.resize(static_cast<size_t>(m * groups));
            ai8sum_buf.resize(static_cast<size_t>(m * groups));
            int8_t* Ap = ap_buf.data();
            float* asc = asc_buf.data();
            float* agsum = agsum_buf.data();
            int32_t* ai8sum = ai8sum_buf.data();

            // Parallel quantize + pack A into [groups, mblocks, group/4, 32, 4]
            parallel::parallel_for_balanced(0, mblocks, 1, [&](int64_t mb0, int64_t mb1) {
                thread_local std::vector<float> tl_row;
                if (static_cast<int64_t>(tl_row.size()) < group) tl_row.resize(static_cast<size_t>(group));
                for (int64_t mb = mb0; mb < mb1; ++mb) {
                    const int64_t r0 = mb * 32;
                    const int64_t r_end = std::min<int64_t>(32, m - r0);
                    for (int64_t g = 0; g < groups; ++g) {
                        int8_t* dst_blk = Ap + (g * mblocks + mb) * g_bytes;
                        if (r_end < 32) std::memset(dst_blk, 0, static_cast<size_t>(g_bytes));
                        const int64_t f_base = g * group;
                        for (int64_t r = 0; r < r_end; ++r) {
                            const int64_t row = r0 + r;
                            const T* src = input + row * k + f_base;
                            float32x4_t vmax = vdupq_n_f32(0.f);
                            float32x4_t vsum = vdupq_n_f32(0.f);
                            for (int64_t f = 0; f < group; f += 4) {
                                float32x4_t v;
                                if constexpr (std::is_same_v<T, BFloat16>) {
                                    v = neon_bf16_load4_f32(reinterpret_cast<const uint16_t*>(src + f));
                                } else {
                                    v = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(src + f))));
                                }
                                vst1q_f32(tl_row.data() + f, v);
                                vmax = vmaxq_f32(vmax, vabsq_f32(v));
                                vsum = vaddq_f32(vsum, v);
                            }
                            const float amax = vmaxvq_f32(vmax);
                            const float scale = amax > 0.f ? (amax / 127.0f) : 0.f;
                            const float inv_scale = amax > 0.f ? (127.0f / amax) : 0.f;
                            asc[row * groups + g] = scale;
                            agsum[row * groups + g] = vaddvq_f32(vsum);
                            const float32x4_t vinv = vdupq_n_f32(inv_scale);
                            int32x4_t qsum = vdupq_n_s32(0);
                            for (int64_t f = 0; f < group; f += 4) {
                                const int32x4_t qi = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tl_row.data() + f), vinv));
                                qsum = vaddq_s32(qsum, qi);
                                int8_t* dst4 = dst_blk + (f / 4) * 128 + r * 4;
                                dst4[0] = static_cast<int8_t>(vgetq_lane_s32(qi, 0));
                                dst4[1] = static_cast<int8_t>(vgetq_lane_s32(qi, 1));
                                dst4[2] = static_cast<int8_t>(vgetq_lane_s32(qi, 2));
                                dst4[3] = static_cast<int8_t>(vgetq_lane_s32(qi, 3));
                            }
                            ai8sum[row * groups + g] = vaddvq_s32(qsum);
                        }
                    }
                }
            });

            parallel::parallel_for_balanced(0, ntiles, 1, [&](int64_t nb0, int64_t nb1) {
                int4_sme_smopa_worker<T>(Ap, asc, agsum, ai8sum, packed, params, output, nb0, nb1, m, n, k, group, contig_params);
            });
            return;
        }
#endif
        if (m == 1 && (group % 4 == 0) && arm64_has_dotprod()) {
            thread_local std::vector<int8_t> act_i8_buf;
            thread_local std::vector<float> act_sc_buf, act_gs_buf, tmp_f32;
            thread_local std::vector<int32_t> act_i8gs_buf;
            act_i8_buf.resize(static_cast<size_t>(k));
            act_sc_buf.resize(static_cast<size_t>(groups));
            act_gs_buf.resize(static_cast<size_t>(groups));
            act_i8gs_buf.resize(static_cast<size_t>(groups));
            tmp_f32.resize(static_cast<size_t>(group));
            int8_t* act_i8 = act_i8_buf.data();
            float* act_sc = act_sc_buf.data();
            float* act_gs = act_gs_buf.data();
            int32_t* act_i8gs = act_i8gs_buf.data();
            for (int64_t g = 0; g < groups; ++g) {
                const int64_t base = g * group;
                float32x4_t vmax0 = vdupq_n_f32(0.f), vmax1 = vdupq_n_f32(0.f);
                float32x4_t vsum0 = vdupq_n_f32(0.f), vsum1 = vdupq_n_f32(0.f);
                for (int64_t f = 0; f < group; f += 8) {
                    float32x4_t v0, v1;
                    if constexpr (std::is_same_v<T, BFloat16>) {
                        const uint16x8_t raw = vld1q_u16(reinterpret_cast<const uint16_t*>(input + base + f));
                        v0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(raw)), 16));
                        v1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(raw)), 16));
                    } else {
                        const uint16x8_t raw = vld1q_u16(reinterpret_cast<const uint16_t*>(input + base + f));
                        v0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(raw)));
                        v1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(raw)));
                    }
                    vst1q_f32(tmp_f32.data() + f, v0);
                    vst1q_f32(tmp_f32.data() + f + 4, v1);
                    vmax0 = vmaxq_f32(vmax0, vabsq_f32(v0));
                    vmax1 = vmaxq_f32(vmax1, vabsq_f32(v1));
                    vsum0 = vaddq_f32(vsum0, v0);
                    vsum1 = vaddq_f32(vsum1, v1);
                }
                const float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
                act_sc[g] = amax > 0.f ? (amax / 127.0f) : 0.f;
                const float inv_s = amax > 0.f ? (127.0f / amax) : 0.f;
                act_gs[g] = vaddvq_f32(vaddq_f32(vsum0, vsum1));
                const float32x4_t vinv = vdupq_n_f32(inv_s);
                int32x4_t qsum0 = vdupq_n_s32(0), qsum1 = vdupq_n_s32(0);
                for (int64_t f = 0; f < group; f += 8) {
                    const int32x4_t qi0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp_f32.data() + f), vinv));
                    const int32x4_t qi1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp_f32.data() + f + 4), vinv));
                    qsum0 = vaddq_s32(qsum0, qi0);
                    qsum1 = vaddq_s32(qsum1, qi1);
                    const int16x8_t q16 = vcombine_s16(vqmovn_s32(qi0), vqmovn_s32(qi1));
                    vst1_s8(act_i8 + base + f, vqmovn_s16(q16));
                }
                act_i8gs[g] = vaddvq_s32(vaddq_s32(qsum0, qsum1));
            }
            const int64_t nt = std::max<int64_t>(1, parallel::get_num_threads());
            const int64_t grain = std::max<int64_t>(1, column_blocks / (nt * 8));
            if (contig_params) {
                parallel::parallel_for_balanced(0, column_blocks, grain, [&](int64_t cb0, int64_t cb1) {
                    for (int64_t cb = cb0; cb < cb1; ++cb) {
                        const int64_t col = cb * 16;
                        int4_neon_sdot_gemv_col16<T, true>(
                            act_i8, act_sc, act_gs, act_i8gs,
                            packed + static_cast<size_t>(cb) * k * 8,
                            params + static_cast<size_t>(cb) * groups * 32,
                            output + col, n, k, group);
                    }
                });
            } else {
                parallel::parallel_for_balanced(0, column_blocks, grain, [&](int64_t cb0, int64_t cb1) {
                    for (int64_t cb = cb0; cb < cb1; ++cb) {
                        const int64_t col = cb * 16;
                        int4_neon_sdot_gemv_col16<T, false>(
                            act_i8, act_sc, act_gs, act_i8gs,
                            packed + static_cast<size_t>(cb) * k * 8,
                            params + col * 2,
                            output + col, n, k, group);
                    }
                });
            }
            return;
        }
    }

    thread_local std::vector<float> act_f32_buf;
    thread_local std::vector<float> act_gsums_buf;
    const float* act_f32 = nullptr;
    float* act_f32_mut = nullptr;
    if constexpr (std::is_same_v<T, float>) {
        act_f32 = input;
    } else {
        act_f32_buf.resize(static_cast<size_t>(m * k));
        act_f32_mut = act_f32_buf.data();
        act_f32 = act_f32_mut;
    }

#if defined(__APPLE__) && defined(USE_BLAS)
    if (m >= 16) {
        // Convert activations to FP32 once (parallel NEON).
        if (act_f32_mut != nullptr) {
            auto conv_act = [&](int64_t r0, int64_t r1) {
                for (int64_t r = r0; r < r1; ++r) {
                    const T* src_r = input + r * k;
                    float* dst_r = act_f32_mut + r * k;
                    if constexpr (std::is_same_v<T, BFloat16>) {
                        for (int64_t f = 0; f < k; f += 4) {
                            vst1q_f32(dst_r + f, neon_bf16_load4_f32(reinterpret_cast<const uint16_t*>(src_r + f)));
                        }
                    } else {
                        for (int64_t f = 0; f < k; f += 4) {
                            vst1q_f32(dst_r + f, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(src_r + f)))));
                        }
                    }
                }
            };
            parallel::parallel_for_balanced(0, m, 4, conv_act);
        }

        // L2-tiled K-major NEON unpack [K, NC] + Apple Accelerate AMX/SME2 cblas_sgemm!
        int64_t tile_n = std::min<int64_t>(n, std::max<int64_t>(128, ((2 * 1024 * 1024) / std::max<int64_t>(k, 1)) & ~15LL));
        if (tile_n < 16) tile_n = 16;
        thread_local std::vector<float> w_tile_buf;
        thread_local std::vector<float> out_tile_buf;
        w_tile_buf.resize(static_cast<size_t>(k * tile_n));
        float* w_tile = w_tile_buf.data();
        float* out_tile = nullptr;
        if constexpr (!std::is_same_v<T, float>) {
            out_tile_buf.resize(static_cast<size_t>(m * tile_n));
            out_tile = out_tile_buf.data();
        }

        for (int64_t col0 = 0; col0 < n; col0 += tile_n) {
            const int64_t nc = std::min<int64_t>(tile_n, n - col0);
            const int64_t nc_blocks = nc / 16;
            // 1. Parallel NEON dequantize [N/16, K/8, 16, 4] -> contiguous K-major [K, nc] strip
            parallel::parallel_for_balanced(0, nc_blocks, 2, [&](int64_t b0, int64_t b1) {
                for (int64_t lb = b0; lb < b1; ++lb) {
                    const int64_t col = col0 + lb * 16;
                    const int64_t cb = col / 16;
                    const uint8_t* p_col = packed + static_cast<size_t>(cb) * k * 8;
                    const T* par_col = contig_params ? (params + static_cast<size_t>(cb) * groups * 32) : (params + col * 2);
                    for (int64_t g = 0; g < groups; ++g) {
                        const T* pg = contig_params ? (par_col + g * 32) : (par_col + g * n * 2);
                        float sc_arr[16], zm_arr[16];
                        for (int c = 0; c < 4; ++c) {
                            float32x4_t sc, zm;
                            neon_load_scale_zero_4(pg + c * 8, sc, zm);
                            vst1q_f32(sc_arr + c * 4, sc);
                            vst1q_f32(zm_arr + c * 4, zm);
                        }
                        const int64_t g8 = group / 8;
                        const uint8_t* p = p_col + g * g8 * 64;
                        const int64_t f_base = g * group;
                        for (int64_t b = 0; b < g8; ++b) {
                            const uint8_t* pb = p + b * 64;
                            for (int64_t c = 0; c < 16; ++c) {
                                const float s = sc_arr[c], z = zm_arr[c];
                                const int64_t col_off = lb * 16 + c;
                                for (int j = 0; j < 4; ++j) {
                                    const uint8_t byte = pb[c * 4 + j];
                                    w_tile[(f_base + b * 8 + j) * nc + col_off]     = static_cast<float>(byte & 0xF) * s + z;
                                    w_tile[(f_base + b * 8 + 4 + j) * nc + col_off] = static_cast<float>(byte >> 4) * s + z;
                                }
                            }
                        }
                    }
                }
            });

            // 2. Accelerate AMX/SME2 SGEMM on main thread (zero thread contention!)
            if constexpr (std::is_same_v<T, float>) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            static_cast<int>(m), static_cast<int>(nc), static_cast<int>(k),
                            1.0f, act_f32, static_cast<int>(k),
                            w_tile, static_cast<int>(nc),
                            0.0f, output + col0, static_cast<int>(n));
            } else {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            static_cast<int>(m), static_cast<int>(nc), static_cast<int>(k),
                            1.0f, act_f32, static_cast<int>(k),
                            w_tile, static_cast<int>(nc),
                            0.0f, out_tile, static_cast<int>(nc));
                // 3. Parallel NEON store to BF16/FP16 output
                parallel::parallel_for_balanced(0, m, 4, [&](int64_t r0, int64_t r1) {
                    for (int64_t r = r0; r < r1; ++r) {
                        const float* sr = out_tile + r * nc;
                        T* dr = output + r * n + col0;
                        for (int64_t c = 0; c < nc; c += 4) {
                            neon_store_fp32_4(dr + c, vld1q_f32(sr + c));
                        }
                    }
                });
            }
        }
        return;
    }
#endif

    // Decode (M=1) and small batch (M<16, or non-Apple ARM64): group-factored NEON!
    act_gsums_buf.resize(static_cast<size_t>(m * groups));
    float* act_gsums = act_gsums_buf.data();

    auto prep_rows = [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const T* src_r = input + r * k;
            float* dst_r = act_f32_mut ? (act_f32_mut + r * k) : nullptr;
            for (int64_t g = 0; g < groups; ++g) {
                float32x4_t vsum0 = vdupq_n_f32(0.f);
                float32x4_t vsum1 = vdupq_n_f32(0.f);
                const int64_t base = g * group;
                if constexpr (std::is_same_v<T, float>) {
                    for (int64_t f = 0; f < group; f += 8) {
                        vsum0 = vaddq_f32(vsum0, vld1q_f32(src_r + base + f));
                        vsum1 = vaddq_f32(vsum1, vld1q_f32(src_r + base + f + 4));
                    }
                } else if constexpr (std::is_same_v<T, BFloat16>) {
                    for (int64_t f = 0; f < group; f += 8) {
                        const float32x4_t v0 = neon_bf16_load4_f32(reinterpret_cast<const uint16_t*>(src_r + base + f));
                        const float32x4_t v1 = neon_bf16_load4_f32(reinterpret_cast<const uint16_t*>(src_r + base + f + 4));
                        vst1q_f32(dst_r + base + f, v0);
                        vst1q_f32(dst_r + base + f + 4, v1);
                        vsum0 = vaddq_f32(vsum0, v0);
                        vsum1 = vaddq_f32(vsum1, v1);
                    }
                } else {
                    for (int64_t f = 0; f < group; f += 8) {
                        const float32x4_t v0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(src_r + base + f))));
                        const float32x4_t v1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(src_r + base + f + 4))));
                        vst1q_f32(dst_r + base + f, v0);
                        vst1q_f32(dst_r + base + f + 4, v1);
                        vsum0 = vaddq_f32(vsum0, v0);
                        vsum1 = vaddq_f32(vsum1, v1);
                    }
                }
                act_gsums[r * groups + g] = vaddvq_f32(vaddq_f32(vsum0, vsum1));
            }
        }
    };
    if (m >= 8) {
        parallel::parallel_for_balanced(0, m, 2, prep_rows);
    } else {
        prep_rows(0, m);
    }

    if (m == 1) {
        parallel::parallel_for_balanced(0, column_blocks, 4, [&](int64_t cb0, int64_t cb1) {
            for (int64_t cb = cb0; cb < cb1; ++cb) {
                const int64_t col = cb * 16;
                const T* par_col = contig_params ? (params + static_cast<size_t>(cb) * groups * 32) : (params + col * 2);
                int4_neon_gemv_col16<T>(
                    act_f32, act_gsums,
                    packed + static_cast<size_t>(cb) * k * 8, par_col, output + col,
                    n, k, group, contig_params);
            }
        });
        return;
    }

    parallel::parallel_for_balanced(0, column_blocks, 2, [&](int64_t cb0, int64_t cb1) {
        for (int64_t cb = cb0; cb < cb1; ++cb) {
            const int64_t col = cb * 16;
            const uint8_t* w_col = packed + static_cast<size_t>(cb) * k * 8;
            const T* p_col = contig_params ? (params + static_cast<size_t>(cb) * groups * 32) : (params + col * 2);
            int64_t row = 0;
            for (; row + 4 <= m; row += 4) {
                int4_neon_gemm_col16<T, 4>(
                    act_f32 + row * k, act_gsums + row * groups,
                    w_col, p_col, output + row * n + col, n, k, group, contig_params);
            }
            const int64_t rem = m - row;
            if (rem == 3) {
                int4_neon_gemm_col16<T, 3>(act_f32 + row * k, act_gsums + row * groups, w_col, p_col, output + row * n + col, n, k, group, contig_params);
            } else if (rem == 2) {
                int4_neon_gemm_col16<T, 2>(act_f32 + row * k, act_gsums + row * groups, w_col, p_col, output + row * n + col, n, k, group, contig_params);
            } else if (rem == 1) {
                int4_neon_gemv_col16<T>(act_f32 + row * k, act_gsums + row * groups, w_col, p_col, output + row * n + col, n, k, group, contig_params);
            }
        }
    });
}
#endif

void int4_mm_impl(const void* x, const uint8_t* packed, const void* params, void* output,
        DType dtype, int64_t m, int64_t n, int64_t k, int64_t group) {
    const bool contig_params = (group < 0);
    if (contig_params) group = -group;
    switch (dtype) {
        case DType::Float32: {
#if defined(CPU_CAPABILITY_AVX2) && !defined(CPU_CAPABILITY_AVX512)
            if (n % 32 == 0 && group % 16 == 0) {
                int4_avx2_dispatch<float>(
                    static_cast<const float*>(x), packed,
                    static_cast<const float*>(params), static_cast<float*>(output), m, n, k, group);
                break;
            }
#elif defined(__aarch64__)
            if (n % 16 == 0 && group % 8 == 0) {
                int4_arm64_dispatch<float>(
                    static_cast<const float*>(x), packed,
                    static_cast<const float*>(params), static_cast<float*>(output), m, n, k, group, contig_params);
                break;
            }
#endif
            int4_mm_codes(static_cast<const float*>(x),packed,static_cast<const float*>(params),static_cast<float*>(output),m,n,k,group);
            break;
        }
        case DType::Float16: {
#if defined(CPU_CAPABILITY_AVX2) && !defined(CPU_CAPABILITY_AVX512)
            if (n % 32 == 0 && group % 16 == 0) {
                int4_avx2_dispatch<Half>(
                    static_cast<const Half*>(x), packed,
                    static_cast<const Half*>(params), static_cast<Half*>(output), m, n, k, group);
                break;
            }
#elif defined(__aarch64__)
            if (n % 16 == 0 && group % 8 == 0) {
                int4_arm64_dispatch<Half>(
                    static_cast<const Half*>(x), packed,
                    static_cast<const Half*>(params), static_cast<Half*>(output), m, n, k, group, contig_params);
                break;
            }
#endif
            int4_mm_codes(static_cast<const Half*>(x),packed,static_cast<const Half*>(params),static_cast<Half*>(output),m,n,k,group);
            break;
        }
        case DType::BFloat16: {
            const auto* input = static_cast<const BFloat16*>(x);
#ifdef CPU_CAPABILITY_AVX512
            if (m >= 8 && m % 8 == 0 && n % 64 == 0) {
                if (m % 16 == 0)
                    int4_bfloat16_rows<16, 16>(input, packed, static_cast<const BFloat16*>(params), static_cast<BFloat16*>(output), m, n, k, group);
                else int4_bfloat16_rows<8, 32>(input, packed, static_cast<const BFloat16*>(params), static_cast<BFloat16*>(output), m, n, k, group);
                break;
            }
#endif
#if defined(CPU_CAPABILITY_AVX2) && !defined(CPU_CAPABILITY_AVX512)
            if (n % 32 == 0 && group % 16 == 0) {
                int4_avx2_dispatch<BFloat16>(input, packed, static_cast<const BFloat16*>(params),
                    static_cast<BFloat16*>(output), m, n, k, group);
                break;
            }
#elif defined(__aarch64__)
            if (n % 16 == 0 && group % 8 == 0) {
                int4_arm64_dispatch<BFloat16>(input, packed, static_cast<const BFloat16*>(params),
                    static_cast<BFloat16*>(output), m, n, k, group, contig_params);
                break;
            }
#endif
            if (m < 8) {
                int4_mm_codes(input,packed,static_cast<const BFloat16*>(params),static_cast<BFloat16*>(output),m,n,k,group);
                break;
            }
            // Convert each activation once, then reuse the full-precision
            // values across output tiles without changing accumulation order.
            thread_local std::vector<float> real, coefficients;
            real.resize(m * k);
            using V = vec::Vectorized<BFloat16>;
            int64_t i = 0;
            for (; i + V::size() <= m * k; i += V::size()) {
                const auto values = vec::convert<float,2>(vec::VectorizedN<BFloat16,1>(V::loadu(input + i)));
                values[0].store(real.data() + i);
                values[1].store(real.data() + i + vec::Vectorized<float>::size());
            }
            for (; i < m * k; ++i) real[i] = static_cast<float>(input[i]);
            const auto* source=static_cast<const BFloat16*>(params);
            const int64_t coefficient_count=k/group*n*2;
            coefficients.resize(coefficient_count);
            i=0;
            for (;i+V::size()<=coefficient_count;i+=V::size()) {
                const auto values=vec::convert<float,2>(vec::VectorizedN<BFloat16,1>(V::loadu(source+i)));
                values[0].store(coefficients.data()+i);
                values[1].store(coefficients.data()+i+vec::Vectorized<float>::size());
            }
            for (;i<coefficient_count;++i) coefficients[i]=static_cast<float>(source[i]);
            int4_mm_codes<BFloat16,float,float>(real.data(),packed,coefficients.data(),
                static_cast<BFloat16*>(output),m,n,k,group);
            break;
        }
        default: break;
    }
}

template<class Q>
void batch_norm_codes(const void* xx, void* yy, int64_t channels,
        const float* alpha, const float* beta, int64_t xz, int64_t yz, bool relu,int64_t rows) {
    using T = typename Q::underlying;
    using QV = vec::Vectorized<Q>;
    using FV = vec::Vectorized<float>;
    constexpr bool is_byte = std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>;
    constexpr bool is_u8 = std::is_same_v<T, uint8_t>;
#if defined(CPU_CAPABILITY_AVX512) || defined(CPU_CAPABILITY_AVX2) || defined(__aarch64__)
    if constexpr (is_byte) {
        if (std::fegetround() == FE_TONEAREST &&
            xz >= -1000000 && xz <= 1000000 &&
            yz >= -1000000 && yz <= 1000000) {
            constexpr int32_t qmin = is_u8 ? 0 : -128;
            constexpr int32_t qmax = is_u8 ? 255 : 127;
            const int32_t xz32 = static_cast<int32_t>(xz);
            const int32_t yz32 = static_cast<int32_t>(yz);
            const float lo_f = static_cast<float>(qmin - yz32);
            const float hi_f = static_cast<float>(qmax - yz32);
#if defined(CPU_CAPABILITY_AVX512)
            const __m512i vxz = _mm512_set1_epi32(xz32);
            const __m512i vyz = _mm512_set1_epi32(yz32);
            const __m512 vlo = _mm512_set1_ps(lo_f);
            const __m512 vhi = _mm512_set1_ps(hi_f);
            const __m512 vzero = _mm512_setzero_ps();
            if (channels == 16) {
                const __m512 va = _mm512_loadu_ps(alpha);
                const __m512 vb = _mm512_loadu_ps(beta);
                const auto* sx = static_cast<const T*>(xx);
                auto* sy = static_cast<T*>(yy);
                int64_t r = 0;
                for (; r + 4 <= rows; r += 4) {
                    const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx + r * 16));
                    const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx + (r + 1) * 16));
                    const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx + (r + 2) * 16));
                    const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx + (r + 3) * 16));
                    __m512i q0 = is_u8 ? _mm512_cvtepu8_epi32(r0) : _mm512_cvtepi8_epi32(r0);
                    __m512i q1 = is_u8 ? _mm512_cvtepu8_epi32(r1) : _mm512_cvtepi8_epi32(r1);
                    __m512i q2 = is_u8 ? _mm512_cvtepu8_epi32(r2) : _mm512_cvtepi8_epi32(r2);
                    __m512i q3 = is_u8 ? _mm512_cvtepu8_epi32(r3) : _mm512_cvtepi8_epi32(r3);
                    if (xz32 != 0) {
                        q0 = _mm512_sub_epi32(q0, vxz); q1 = _mm512_sub_epi32(q1, vxz);
                        q2 = _mm512_sub_epi32(q2, vxz); q3 = _mm512_sub_epi32(q3, vxz);
                    }
                    __m512 v0 = _mm512_fmadd_ps(va, _mm512_cvtepi32_ps(q0), vb);
                    __m512 v1 = _mm512_fmadd_ps(va, _mm512_cvtepi32_ps(q1), vb);
                    __m512 v2 = _mm512_fmadd_ps(va, _mm512_cvtepi32_ps(q2), vb);
                    __m512 v3 = _mm512_fmadd_ps(va, _mm512_cvtepi32_ps(q3), vb);
                    if (relu) {
                        v0 = _mm512_max_ps(v0, vzero); v1 = _mm512_max_ps(v1, vzero);
                        v2 = _mm512_max_ps(v2, vzero); v3 = _mm512_max_ps(v3, vzero);
                    }
                    v0 = _mm512_min_ps(_mm512_max_ps(v0, vlo), vhi);
                    v1 = _mm512_min_ps(_mm512_max_ps(v1, vlo), vhi);
                    v2 = _mm512_min_ps(_mm512_max_ps(v2, vlo), vhi);
                    v3 = _mm512_min_ps(_mm512_max_ps(v3, vlo), vhi);
                    __m512i i0 = _mm512_cvtps_epi32(v0), i1 = _mm512_cvtps_epi32(v1);
                    __m512i i2 = _mm512_cvtps_epi32(v2), i3 = _mm512_cvtps_epi32(v3);
                    if (yz32 != 0) {
                        i0 = _mm512_add_epi32(i0, vyz); i1 = _mm512_add_epi32(i1, vyz);
                        i2 = _mm512_add_epi32(i2, vyz); i3 = _mm512_add_epi32(i3, vyz);
                    }
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(sy + r * 16),       _mm512_cvtepi32_epi8(i0));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(sy + (r + 1) * 16), _mm512_cvtepi32_epi8(i1));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(sy + (r + 2) * 16), _mm512_cvtepi32_epi8(i2));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(sy + (r + 3) * 16), _mm512_cvtepi32_epi8(i3));
                }
                for (; r < rows; ++r) {
                    const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx + r * 16));
                    __m512i q0 = is_u8 ? _mm512_cvtepu8_epi32(r0) : _mm512_cvtepi8_epi32(r0);
                    if (xz32 != 0) q0 = _mm512_sub_epi32(q0, vxz);
                    __m512 v0 = _mm512_fmadd_ps(va, _mm512_cvtepi32_ps(q0), vb);
                    if (relu) v0 = _mm512_max_ps(v0, vzero);
                    v0 = _mm512_min_ps(_mm512_max_ps(v0, vlo), vhi);
                    __m512i i0 = _mm512_cvtps_epi32(v0);
                    if (yz32 != 0) i0 = _mm512_add_epi32(i0, vyz);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(sy + r * 16), _mm512_cvtepi32_epi8(i0));
                }
                return;
            }
            for (int64_t row = 0; row < rows; ++row) {
                const auto* x = static_cast<const T*>(xx) + row * channels;
                auto* y = static_cast<T*>(yy) + row * channels;
                int64_t c = 0;
                for (; c + 16 <= channels; c += 16) {
                    const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + c));
                    __m512i q0 = is_u8 ? _mm512_cvtepu8_epi32(r0) : _mm512_cvtepi8_epi32(r0);
                    if (xz32 != 0) q0 = _mm512_sub_epi32(q0, vxz);
                    __m512 v0 = _mm512_fmadd_ps(_mm512_loadu_ps(alpha + c), _mm512_cvtepi32_ps(q0), _mm512_loadu_ps(beta + c));
                    if (relu) v0 = _mm512_max_ps(v0, vzero);
                    v0 = _mm512_min_ps(_mm512_max_ps(v0, vlo), vhi);
                    __m512i i0 = _mm512_cvtps_epi32(v0);
                    if (yz32 != 0) i0 = _mm512_add_epi32(i0, vyz);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(y + c), _mm512_cvtepi32_epi8(i0));
                }
                for (; c < channels; ++c) {
                    float value = alpha[c] * static_cast<float>(static_cast<int64_t>(x[c]) - xz) + beta[c];
                    if (relu) value = std::fmax(value, 0.f);
                    y[c] = quant::encode<T>(value, 1.f, yz);
                }
            }
            return;
#elif defined(CPU_CAPABILITY_AVX2)
            const __m256i vxz = _mm256_set1_epi32(xz32);
            const __m256i vyz = _mm256_set1_epi32(yz32);
            const __m256 vlo = _mm256_set1_ps(lo_f);
            const __m256 vhi = _mm256_set1_ps(hi_f);
            const __m256 vzero = _mm256_setzero_ps();
            if (channels == 16) {
                const __m256 va0 = _mm256_loadu_ps(alpha), va1 = _mm256_loadu_ps(alpha + 8);
                const __m256 vb0 = _mm256_loadu_ps(beta),  vb1 = _mm256_loadu_ps(beta + 8);
                const auto* sx = static_cast<const T*>(xx);
                auto* sy = static_cast<T*>(yy);
                for (int64_t r = 0; r < rows; ++r) {
                    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx + r * 16));
                    __m256i q0 = is_u8 ? _mm256_cvtepu8_epi32(raw) : _mm256_cvtepi8_epi32(raw);
                    __m256i q1 = is_u8 ? _mm256_cvtepu8_epi32(_mm_srli_si128(raw, 8)) : _mm256_cvtepi8_epi32(_mm_srli_si128(raw, 8));
                    if (xz32 != 0) { q0 = _mm256_sub_epi32(q0, vxz); q1 = _mm256_sub_epi32(q1, vxz); }
                    __m256 v0 = _mm256_fmadd_ps(va0, _mm256_cvtepi32_ps(q0), vb0);
                    __m256 v1 = _mm256_fmadd_ps(va1, _mm256_cvtepi32_ps(q1), vb1);
                    if (relu) { v0 = _mm256_max_ps(v0, vzero); v1 = _mm256_max_ps(v1, vzero); }
                    v0 = _mm256_min_ps(_mm256_max_ps(v0, vlo), vhi);
                    v1 = _mm256_min_ps(_mm256_max_ps(v1, vlo), vhi);
                    __m256i i0 = _mm256_cvtps_epi32(v0), i1 = _mm256_cvtps_epi32(v1);
                    if (yz32 != 0) { i0 = _mm256_add_epi32(i0, vyz); i1 = _mm256_add_epi32(i1, vyz); }
                    __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                    __m128i lo16 = _mm256_castsi256_si128(p16);
                    __m128i hi16 = _mm256_extracti128_si256(p16, 1);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(sy + r * 16),
                        is_u8 ? _mm_packus_epi16(lo16, hi16) : _mm_packs_epi16(lo16, hi16));
                }
                return;
            }
            for (int64_t row = 0; row < rows; ++row) {
                const auto* x = static_cast<const T*>(xx) + row * channels;
                auto* y = static_cast<T*>(yy) + row * channels;
                int64_t c = 0;
                for (; c + 16 <= channels; c += 16) {
                    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + c));
                    __m256i q0 = is_u8 ? _mm256_cvtepu8_epi32(raw) : _mm256_cvtepi8_epi32(raw);
                    __m256i q1 = is_u8 ? _mm256_cvtepu8_epi32(_mm_srli_si128(raw, 8)) : _mm256_cvtepi8_epi32(_mm_srli_si128(raw, 8));
                    if (xz32 != 0) { q0 = _mm256_sub_epi32(q0, vxz); q1 = _mm256_sub_epi32(q1, vxz); }
                    __m256 v0 = _mm256_fmadd_ps(_mm256_loadu_ps(alpha + c), _mm256_cvtepi32_ps(q0), _mm256_loadu_ps(beta + c));
                    __m256 v1 = _mm256_fmadd_ps(_mm256_loadu_ps(alpha + c + 8), _mm256_cvtepi32_ps(q1), _mm256_loadu_ps(beta + c + 8));
                    if (relu) { v0 = _mm256_max_ps(v0, vzero); v1 = _mm256_max_ps(v1, vzero); }
                    v0 = _mm256_min_ps(_mm256_max_ps(v0, vlo), vhi);
                    v1 = _mm256_min_ps(_mm256_max_ps(v1, vlo), vhi);
                    __m256i i0 = _mm256_cvtps_epi32(v0), i1 = _mm256_cvtps_epi32(v1);
                    if (yz32 != 0) { i0 = _mm256_add_epi32(i0, vyz); i1 = _mm256_add_epi32(i1, vyz); }
                    __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                    __m128i lo16 = _mm256_castsi256_si128(p16);
                    __m128i hi16 = _mm256_extracti128_si256(p16, 1);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(y + c),
                        is_u8 ? _mm_packus_epi16(lo16, hi16) : _mm_packs_epi16(lo16, hi16));
                }
                for (; c < channels; ++c) {
                    float value = alpha[c] * static_cast<float>(static_cast<int64_t>(x[c]) - xz) + beta[c];
                    if (relu) value = std::fmax(value, 0.f);
                    y[c] = quant::encode<T>(value, 1.f, yz);
                }
            }
            return;
#elif defined(__aarch64__)
            const int32x4_t vxz = vdupq_n_s32(xz32);
            const int32x4_t vyz = vdupq_n_s32(yz32);
            const float32x4_t vlo = vdupq_n_f32(lo_f);
            const float32x4_t vhi = vdupq_n_f32(hi_f);
            const float32x4_t vzero = vdupq_n_f32(0.f);
            if (channels == 16) {
                const float32x4_t va0 = vld1q_f32(alpha), va1 = vld1q_f32(alpha + 4);
                const float32x4_t va2 = vld1q_f32(alpha + 8), va3 = vld1q_f32(alpha + 12);
                const float32x4_t vb0 = vld1q_f32(beta), vb1 = vld1q_f32(beta + 4);
                const float32x4_t vb2 = vld1q_f32(beta + 8), vb3 = vld1q_f32(beta + 12);
                const auto* sx = static_cast<const T*>(xx);
                auto* sy = static_cast<T*>(yy);
                for (int64_t r = 0; r < rows; ++r) {
                    int32x4_t q0, q1, q2, q3;
                    if constexpr (is_u8) {
                        const uint8x16_t raw = vld1q_u8(sx + r * 16);
                        const uint16x8_t lo16 = vmovl_u8(vget_low_u8(raw));
                        const uint16x8_t hi16 = vmovl_u8(vget_high_u8(raw));
                        q0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo16)));
                        q1 = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(lo16)));
                        q2 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi16)));
                        q3 = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(hi16)));
                    } else {
                        const int8x16_t raw = vld1q_s8(sx + r * 16);
                        const int16x8_t lo16 = vmovl_s8(vget_low_s8(raw));
                        const int16x8_t hi16 = vmovl_s8(vget_high_s8(raw));
                        q0 = vmovl_s16(vget_low_s16(lo16));
                        q1 = vmovl_s16(vget_high_s16(lo16));
                        q2 = vmovl_s16(vget_low_s16(hi16));
                        q3 = vmovl_s16(vget_high_s16(hi16));
                    }
                    if (xz32 != 0) {
                        q0 = vsubq_s32(q0, vxz); q1 = vsubq_s32(q1, vxz);
                        q2 = vsubq_s32(q2, vxz); q3 = vsubq_s32(q3, vxz);
                    }
                    float32x4_t v0 = vfmaq_f32(vb0, va0, vcvtq_f32_s32(q0));
                    float32x4_t v1 = vfmaq_f32(vb1, va1, vcvtq_f32_s32(q1));
                    float32x4_t v2 = vfmaq_f32(vb2, va2, vcvtq_f32_s32(q2));
                    float32x4_t v3 = vfmaq_f32(vb3, va3, vcvtq_f32_s32(q3));
                    if (relu) {
                        v0 = vmaxnmq_f32(v0, vzero); v1 = vmaxnmq_f32(v1, vzero);
                        v2 = vmaxnmq_f32(v2, vzero); v3 = vmaxnmq_f32(v3, vzero);
                    }
                    v0 = vminnmq_f32(vmaxnmq_f32(v0, vlo), vhi);
                    v1 = vminnmq_f32(vmaxnmq_f32(v1, vlo), vhi);
                    v2 = vminnmq_f32(vmaxnmq_f32(v2, vlo), vhi);
                    v3 = vminnmq_f32(vmaxnmq_f32(v3, vlo), vhi);
                    int32x4_t i0 = vcvtnq_s32_f32(v0), i1 = vcvtnq_s32_f32(v1);
                    int32x4_t i2 = vcvtnq_s32_f32(v2), i3 = vcvtnq_s32_f32(v3);
                    if (yz32 != 0) {
                        i0 = vaddq_s32(i0, vyz); i1 = vaddq_s32(i1, vyz);
                        i2 = vaddq_s32(i2, vyz); i3 = vaddq_s32(i3, vyz);
                    }
                    const int16x8_t s01 = vcombine_s16(vmovn_s32(i0), vmovn_s32(i1));
                    const int16x8_t s23 = vcombine_s16(vmovn_s32(i2), vmovn_s32(i3));
                    if constexpr (is_u8) {
                        vst1q_u8(sy + r * 16, vcombine_u8(vmovn_u16(vreinterpretq_u16_s16(s01)), vmovn_u16(vreinterpretq_u16_s16(s23))));
                    } else {
                        vst1q_s8(sy + r * 16, vcombine_s8(vmovn_s16(s01), vmovn_s16(s23)));
                    }
                }
                return;
            }
#endif
        }
    }
#else
    (void)is_byte;
    (void)is_u8;
#endif
    const FV one(1.f), zero(0.f), zp(static_cast<float>(xz));
    for (int64_t row=0;row<rows;++row) {
    const auto* x = static_cast<const T*>(xx)+row*channels;
    auto* y = static_cast<T*>(yy)+row*channels;
    int64_t c = 0;
    for (; c + QV::size() <= channels; c += QV::size()) {
        auto values = QV::loadu(x+c).dequantize(one, zp);
        for (size_t j = 0; j < values.size(); ++j) {
            const int64_t offset = c + j * FV::size();
            values[j] = vec::fmadd(FV::loadu(alpha+offset), values[j], FV::loadu(beta+offset));
            if (relu) values[j] = vec::clamp_min(values[j], zero);
        }
        QV::quantize(values, 1.f, yz, 1.f).store(y+c);
    }
    for (; c < channels; ++c) {
        float value = alpha[c] * static_cast<float>(static_cast<int64_t>(x[c])-xz) + beta[c];
        if (relu) value = std::max(value, 0.f);
        y[c] = quant::encode<T>(value, 1.f, yz);
    }
    }
}

void batch_norm_impl(const void* x, void* y, int64_t channels, DType dtype,
        const float* alpha, const float* beta, int64_t xz, int64_t yz, bool relu,int64_t rows) {
    switch (dtype) {
        case DType::QInt8: batch_norm_codes<qint8>(x,y,channels,alpha,beta,xz,yz,relu,rows); break;
        case DType::QUInt8: batch_norm_codes<quint8>(x,y,channels,alpha,beta,xz,yz,relu,rows); break;
        case DType::QInt32: batch_norm_codes<qint32>(x,y,channels,alpha,beta,xz,yz,relu,rows); break;
        default: break;
    }
}

template<class Q>
void bilinear_codes(const void* aa, const void* bb, const void* cc, const void* dd,
        void* yy, int64_t size, float h, float w, int64_t zp) {
    using T = typename Q::underlying;
    using QV = vec::Vectorized<Q>;
    using FV = vec::Vectorized<float>;
    const auto *a = static_cast<const T*>(aa), *b = static_cast<const T*>(bb),
        *c = static_cast<const T*>(cc), *d = static_cast<const T*>(dd);
    auto* y = static_cast<T*>(yy);
    const FV one(1.f), zero(0.f), hv(h), h0(1.f-h), wv(w), w0(1.f-w), z(zp);
    int64_t i = 0;
    for (; i + QV::size() <= size; i += QV::size()) {
        auto av = QV::loadu(a+i).dequantize(one, zero);
        const auto bv = QV::loadu(b+i).dequantize(one, zero);
        const auto cv = QV::loadu(c+i).dequantize(one, zero);
        const auto dv = QV::loadu(d+i).dequantize(one, zero);
        for (size_t j = 0; j < av.size(); ++j)
            av[j] = h0 * (w0 * av[j] + wv * bv[j]) + hv * (w0 * cv[j] + wv * dv[j]) - z;
        QV::quantize(av, 1.f, zp, 1.f).store(y+i);
    }
    for (; i < size; ++i) {
        const float value = (1.f-h) * ((1.f-w) * a[i] + w * b[i])
            + h * ((1.f-w) * c[i] + w * d[i]);
        y[i] = quant::encode<T>(value-static_cast<float>(zp), 1.f, zp);
    }
}

void bilinear_impl(const void* a, const void* b, const void* c, const void* d,
        void* y, int64_t size, DType dtype, float h, float w, int64_t zp) {
    switch (dtype) {
        case DType::QInt8: bilinear_codes<qint8>(a,b,c,d,y,size,h,w,zp); break;
        case DType::QUInt8: bilinear_codes<quint8>(a,b,c,d,y,size,h,w,zp); break;
        case DType::QInt32: bilinear_codes<qint32>(a,b,c,d,y,size,h,w,zp); break;
        default: break;
    }
}

template<class Q>
void clip(const void* input, void* output, int64_t size, int64_t lo, int64_t hi) {
    using V = vec::Vectorized<Q>;
    using T = typename Q::underlying;
    const V lower(Q(static_cast<T>(lo))), upper(Q(static_cast<T>(hi)));
    const auto* x = static_cast<const T*>(input);
    auto* y = static_cast<T*>(output);
    int64_t i = 0;
    if (hi == std::numeric_limits<T>::max()) {
        for (; i + 2 * V::size() <= size; i += 2 * V::size()) {
            V first = V::loadu(x + i), second = V::loadu(x + i + V::size());
            first.relu(lower).store(y + i);
            second.relu(lower).store(y + i + V::size());
        }
        for (; i + V::size() <= size; i += V::size()) V::loadu(x + i).relu(lower).store(y + i);
        if (i < size) V::loadu(x + i, size - i).relu(lower).store(y + i, size - i);
    } else {
        for (; i + 2 * V::size() <= size; i += 2 * V::size()) {
            V first = V::loadu(x + i), second = V::loadu(x + i + V::size());
            first.relu6(lower, upper).store(y + i);
            second.relu6(lower, upper).store(y + i + V::size());
        }
        for (; i + V::size() <= size; i += V::size()) V::loadu(x + i).relu6(lower, upper).store(y + i);
        if (i < size) V::loadu(x + i, size - i).relu6(lower, upper).store(y + i, size - i);
    }
}

template<class T>
int64_t byte_sum(const T* values, int64_t count) {
    int64_t sum = 0, i = 0;
#if defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512)
    using V = vec::Vectorized<int64_t>;
    constexpr int bytes = V::size() * 8;
    V total(0);
    for (; i + bytes <= count; i += bytes) {
#ifdef CPU_CAPABILITY_AVX512
        auto raw = _mm512_loadu_si512(values + i);
        if constexpr (std::is_signed_v<T>) raw = _mm512_xor_si512(raw, _mm512_set1_epi8(-128));
        total = total + V(_mm512_sad_epu8(raw, _mm512_setzero_si512()));
#else
        auto raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values + i));
        if constexpr (std::is_signed_v<T>) raw = _mm256_xor_si256(raw, _mm256_set1_epi8(-128));
        total = total + V(_mm256_sad_epu8(raw, _mm256_setzero_si256()));
#endif
    }
    alignas(64) int64_t lanes[V::size()];
    total.store(lanes);
    for (auto value : lanes) sum += value;
    if constexpr (std::is_signed_v<T>) sum -= i * 128;
#endif
    for (; i < count; ++i) sum += values[i];
    return sum;
}

template<class T>
int64_t byte_square_sum(const T* values, int64_t count) {
    int64_t sum = 0, i = 0;
#if defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512)
    using V = vec::Vectorized<int32_t>;
    constexpr int bytes = V::size() * 2;
    while (i + bytes <= count) {
        const int64_t end = std::min<int64_t>(i + 65536, count - count % bytes);
        V total(0);
        for (; i < end; i += bytes) {
#ifdef CPU_CAPABILITY_AVX512
            const auto raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values + i));
            const auto wide = std::is_signed_v<T> ? _mm512_cvtepi8_epi16(raw) : _mm512_cvtepu8_epi16(raw);
            total = total + V(_mm512_madd_epi16(wide, wide));
#else
            const auto raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(values + i));
            const auto wide = std::is_signed_v<T> ? _mm256_cvtepi8_epi16(raw) : _mm256_cvtepu8_epi16(raw);
            total = total + V(_mm256_madd_epi16(wide, wide));
#endif
        }
        alignas(64) int32_t lanes[V::size()];
        total.store(lanes);
        for (auto value : lanes) sum += value;
    }
#endif
    for (; i < count; ++i) sum += static_cast<int64_t>(values[i]) * values[i];
    return sum;
}

template<class Q>
void moment_codes(const void* input, void* output, int64_t count, int64_t rows,
                  double scale, int64_t zp, bool deviation, double correction) {
    using T = typename Q::underlying;
    using FV = vec::Vectorized<float>;
    const auto* x = static_cast<const T*>(input);
    auto* y = static_cast<T*>(output);
    for (int64_t row = 0; row < rows; ++row) {
        const auto* values = x + row * count;
        if constexpr (sizeof(T) == 1) {
            if (!deviation) {
                y[row] = static_cast<T>(std::nearbyint(static_cast<float>(byte_sum(values, count)) / count));
                continue;
            }
        }
        int64_t sum = 0, integer_square_sum = 0;
        double square_sum = 0.;
        int64_t i = 0;
        if constexpr (sizeof(T) == 1) {
            sum = byte_sum(values, count);
            integer_square_sum = byte_square_sum(values, count);
            square_sum = static_cast<double>(integer_square_sum);
        } else {
            for (int64_t j = 0; j < count; ++j) sum += values[j];
            if (deviation) {
                float total = 0.f;
#if defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512)
                FV squares(0.f);
                for (; i + FV::size() <= count; i += FV::size()) {
                    const FV v = vec::convert<float>(vec::Vectorized<int32_t>::loadu(values + i));
                    squares = squares + v * v;
                }
                alignas(64) float lanes[FV::size()];
                squares.store(lanes);
                for (const auto value : lanes) total += value;
#endif
                for (; i < count; ++i) { const float v = static_cast<float>(values[i]); total += v * v; }
                square_sum = total;
            }
        }
        if (!deviation) { y[row] = static_cast<T>(std::nearbyint(static_cast<float>(sum) / count)); continue; }
        const double denominator = std::max(static_cast<double>(count) - correction, 0.);
        const double mean = static_cast<double>(sum) / count, unbiased = static_cast<double>(sum) / denominator;
        const double variance = std::max(square_sum / denominator - 2. * mean * unbiased + mean * mean * count / denominator, 0.);
        const float value = static_cast<float>(std::sqrt(variance) * scale);
        y[row] = std::isnan(value) ? (sizeof(T) == 4 ? std::numeric_limits<T>::lowest() : T(0)) :
            quant::encode<T>(value, 1.f / static_cast<float>(scale), zp);
    }
}

void moment_impl(const void* x, void* y, int64_t count, int64_t rows, DType dtype,
                 double scale, int64_t zp, bool deviation, double correction) {
    switch (dtype) {
        case DType::QInt8: moment_codes<qint8>(x,y,count,rows,scale,zp,deviation,correction); break;
        case DType::QUInt8: moment_codes<quint8>(x,y,count,rows,scale,zp,deviation,correction); break;
        case DType::QInt32: moment_codes<qint32>(x,y,count,rows,scale,zp,deviation,correction); break;
        default: break;
    }
}

// A run whose affine coefficients are fixed for every element needs neither an
// index walk nor a per-element decision: one slope and one shift ride through
// the vector lanes next to the codes.
template<class Q>
void normalize_run(const typename Q::underlying* source, typename Q::underlying* destination,
                   int64_t length, float x_zp, float mean_div_scale, float slope, float bias,
                   float y_scale, float inverse, int64_t y_zp) {
    using T = typename Q::underlying;
    using QV = vec::Vectorized<Q>;
    using FV = vec::Vectorized<float>;
    const FV one(1.f), shift(x_zp), mean(mean_div_scale), gradient(slope), offset(bias);
    int64_t i = 0;
    for (; i + QV::size() <= length; i += QV::size()) {
        auto values = QV::loadu(source + i).dequantize(one, shift);
        for (size_t lane = 0; lane < values.size(); ++lane)
            values[lane] = (values[lane] - mean) * gradient + offset;
        QV::quantize(values, y_scale, static_cast<int32_t>(y_zp), inverse).store(destination + i);
    }
    for (; i < length; ++i) {
        const float code = static_cast<float>(source[i]) - x_zp;
        destination[i] = quant::encode<T>((code - mean_div_scale) * slope + bias, inverse, y_zp);
    }
}

// Each row is normalized by its own moments, so the pair of sums runs over a
// dense byte run, and the second pass feeds the shifted codes straight through
// the vector round. A wide row is one run; a group whose affine coefficients
// repeat per channel splits into one run per channel instead. A group held
// channel innermost occupies one short run per spatial position, so both walks
// step by the channel count rather than decode an element's location again.
template<class Q>
void normalize_codes(const void* input, const float* gamma, const float* beta, void* output,
                     int64_t count, int64_t rows, bool affine_per_channel, bool channels_last,
                     int64_t channels, int64_t channel_groups, float x_scale, int64_t x_zp,
                     float y_scale, int64_t y_zp, double eps) {
    using T = typename Q::underlying;
    using QV = vec::Vectorized<Q>;
    using FV = vec::Vectorized<float>;
    const auto* x = static_cast<const T*>(input);
    auto* y = static_cast<T*>(output);
    const float inverse = 1.f / y_scale, shift = static_cast<float>(x_zp);
    const int64_t spans = channels_last ? channels / channel_groups
        : (affine_per_channel ? channels / channel_groups : 1);
    const int64_t span = count / spans;
    parallel::parallel_for(0, rows, 1, [&](int64_t first, int64_t last) {
        for (int64_t row = first; row < last; ++row) {
            const int64_t slice = channels_last ? (row % channel_groups) * spans : 0;
            const int64_t base = channels_last
                ? (row / channel_groups) * count * channel_groups + slice : row * count;
            const T* values = x + base;
            T* codes = y + base;
            int64_t sum = 0;
            double square_sum = 0.;
            if (channels_last) {
                for (int64_t plane = 0; plane < span; ++plane) {
                    const T* run = values + plane * channels;
                    for (int64_t c = 0; c < spans; ++c) {
                        sum += run[c];
                        square_sum += static_cast<double>(run[c]) * run[c];
                    }
                }
            } else if constexpr (sizeof(T) == 1) {
                sum = byte_sum(values, count);
                square_sum = static_cast<double>(byte_square_sum(values, count));
            } else {
                for (int64_t k = 0; k < count; ++k) {
                    sum += values[k];
                    square_sum += static_cast<double>(values[k]) * values[k];
                }
            }
            const float mean_code = static_cast<float>(sum) / count;
            const float mean_div_scale = mean_code - shift;
            const float variance = std::max(static_cast<float>(square_sum) / count
                                            - mean_code * mean_code, 0.f);
            // Variance scaled into output units; the product runs wide so the
            // epsilon addition below never sees a rounded float.
            const double scaled_variance =
                static_cast<double>(variance) * x_scale * x_scale;
            const float scale_div_std =
                static_cast<float>(x_scale / std::sqrt(scaled_variance + eps));
            if (channels_last) {
                for (int64_t plane = 0; plane < span; ++plane) {
                    const T* run = values + plane * channels;
                    T* write = codes + plane * channels;
                    for (int64_t c = 0; c < spans; ++c) {
                        const int64_t channel = affine_per_channel ? slice + c
                                                                   : plane * spans + c;
                        const float code = static_cast<float>(run[c]) - shift;
                        const float value = (code - mean_div_scale)
                            * (scale_div_std * (gamma ? gamma[channel] : 1.f))
                            + (beta ? beta[channel] : 0.f);
                        write[c] = quant::encode<T>(value, inverse, y_zp);
                    }
                }
                continue;
            }
            if (affine_per_channel) {
                for (int64_t part = 0; part < spans; ++part) {
                    const int64_t channel = (row % channel_groups) * spans + part;
                    normalize_run<Q>(values + part * span, codes + part * span, span, shift,
                        mean_div_scale, scale_div_std * (gamma ? gamma[channel] : 1.f),
                        beta ? beta[channel] : 0.f, y_scale, inverse, y_zp);
                }
                continue;
            }
            const FV one(1.f), zp(shift), mean(mean_div_scale), gradient(scale_div_std), zero(0.f);
            int64_t k = 0;
            for (; k + QV::size() <= count; k += QV::size()) {
                auto normalized = QV::loadu(values + k).dequantize(one, zp);
                for (size_t lane = 0; lane < normalized.size(); ++lane) {
                    const int64_t at = k + static_cast<int64_t>(lane) * FV::size();
                    const FV weight = gamma ? FV::loadu(gamma + at) : one;
                    const FV offset = beta ? FV::loadu(beta + at) : zero;
                    normalized[lane] = ((normalized[lane] - mean) * gradient) * weight + offset;
                }
                QV::quantize(normalized, y_scale, static_cast<int32_t>(y_zp), inverse)
                    .store(codes + k);
            }
            for (; k < count; ++k) {
                const float code = static_cast<float>(values[k]) - shift;
                const float value = ((code - mean_div_scale) * scale_div_std) *
                    (gamma ? gamma[k] : 1.f) + (beta ? beta[k] : 0.f);
                codes[k] = quant::encode<T>(value, inverse, y_zp);
            }
        }
    });
}

void normalize_impl(const void* x, const float* gamma, const float* beta, void* y, DType dtype,
                    int64_t count, int64_t rows, bool affine_per_channel, bool channels_last,
                    int64_t channels, int64_t channel_groups, float x_scale, int64_t x_zp,
                    float y_scale, int64_t y_zp, double eps) {
    switch (dtype) {
        case DType::QInt8: normalize_codes<qint8>(x,gamma,beta,y,count,rows,affine_per_channel,
            channels_last,channels,channel_groups,x_scale,x_zp,y_scale,y_zp,eps); break;
        case DType::QUInt8: normalize_codes<quint8>(x,gamma,beta,y,count,rows,affine_per_channel,
            channels_last,channels,channel_groups,x_scale,x_zp,y_scale,y_zp,eps); break;
        case DType::QInt32: normalize_codes<qint32>(x,gamma,beta,y,count,rows,affine_per_channel,
            channels_last,channels,channel_groups,x_scale,x_zp,y_scale,y_zp,eps); break;
        default: break;
    }
}

template<class T>
void pool_channels_last_codes(const void* input, void* output, int64_t first, int64_t last,
                             const quant::PoolGeometry& g) {
    using IV = vec::Vectorized<int32_t>;
    using FV = vec::Vectorized<float>;
    constexpr int lanes = IV::size(), block = 4 * lanes;
    const auto* x = static_cast<const T*>(input);
    auto* y = static_cast<T*>(output);
    const FV zero(static_cast<float>(g.zp)), lo(static_cast<float>(std::numeric_limits<T>::lowest())),
             hi(static_cast<float>(std::numeric_limits<T>::max()));
    for (int64_t location = first; location < last; ++location) {
        int64_t p = location % g.out_size, count = 1, valid = 1;
        int64_t start[3]{}, end[3]{};
        for (int d = 2; d >= 0; --d) {
            const int64_t o = p % g.out[d]; p /= g.out[d];
            if (g.mode == 1) {
                start[d] = o * g.in[d] / g.out[d];
                end[d] = ((o + 1) * g.in[d] + g.out[d] - 1) / g.out[d];
            } else {
                start[d] = o * g.stride[d] - g.pad[d];
                end[d] = start[d] + g.kernel[d];
                count *= std::min(end[d], g.in[d] + g.pad[d]) - start[d];
            }
            start[d] = std::max<int64_t>(start[d], 0);
            end[d] = std::min(end[d], g.in[d]);
            valid *= end[d] - start[d];
        }
        const int64_t divisor = g.divisor ? g.divisor : (g.mode == 1 || !g.include_pad ? valid : count);
        const FV inverse(divisor ? 1.f / divisor : 0.f);
        const int32_t initial = static_cast<int32_t>(-g.zp * valid);
        const auto* row = x + location / g.out_size * g.batch_stride;
        auto* dst = y + location * g.channels;
        int64_t channel = 0;
        for (; channel + lanes <= g.channels;) {
            const int vectors = static_cast<int>(std::min<int64_t>(4, (g.channels - channel) / lanes));
            IV sums[4]{IV(initial), IV(initial), IV(initial), IV(initial)};
            for (int64_t d = start[0]; d < end[0]; ++d)
                for (int64_t h = start[1]; h < end[1]; ++h)
                    for (int64_t w = start[2]; w < end[2]; ++w) {
                        const auto* src = row + d * g.spatial_strides[0] + h * g.spatial_strides[1] +
                                          w * g.spatial_strides[2] + channel;
                        for (int v = 0; v < vectors; ++v) {
#if defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512)
                            sums[v] = sums[v] + vec::convert_to_int32<T>(src + v * lanes);
#else
                            alignas(64) int32_t values[lanes];
                            for (int lane = 0; lane < lanes; ++lane) values[lane] = src[v * lanes + lane];
                            sums[v] = sums[v] + IV::loadu(values);
#endif
                        }
                    }
            alignas(64) float codes[block];
            for (int v = 0; v < vectors; ++v)
                vec::clamp_max(vec::clamp_min((vec::convert<float>(sums[v]) * inverse + zero).round(), lo), hi).store(codes + v * lanes);
            for (int c = 0; c < vectors * lanes; ++c) dst[channel + c] = static_cast<T>(codes[c]);
            channel += vectors * lanes;
        }
        for (; channel < g.channels; ++channel) {
            int32_t sum = initial;
            for (int64_t d = start[0]; d < end[0]; ++d)
                for (int64_t h = start[1]; h < end[1]; ++h)
                    for (int64_t w = start[2]; w < end[2]; ++w)
                        sum += row[d * g.spatial_strides[0] + h * g.spatial_strides[1] + w * g.spatial_strides[2] + channel];
            const float code = divisor ? std::nearbyint(static_cast<float>(sum) * (1.f / divisor) + static_cast<float>(g.zp)) : g.zp;
            dst[channel] = static_cast<T>(std::clamp(code, static_cast<float>(std::numeric_limits<T>::lowest()),
                                                   static_cast<float>(std::numeric_limits<T>::max())));
        }
    }
}

// The largest code of a window is the largest value it stands for, so a maximum
// window never leaves integer space: no scale, no rounding, no clamp beyond the
// storage type. Channels sit next to each other in a channel-innermost tensor, so
// a window's taps are strided vectors and the running maximum is one instruction
// per tap; a pixel covered only by padding keeps the lowest code.
template<class T>
void pool_max_channels_last_codes(const void* input, void* output, int64_t first, int64_t last,
                                  const quant::PoolGeometry& g) {
    using QV = vec::Vectorized<T>;
    constexpr int lanes = QV::size();
    const auto* x = static_cast<const T*>(input);
    auto* y = static_cast<T*>(output);
    const QV lowest(std::numeric_limits<T>::lowest());
    for (int64_t location = first; location < last; ++location) {
        int64_t start[3]{}, end[3]{1,1,1};
        int64_t p = location % g.out_size;
        for (int d = 2; d >= 0; --d) {
            const int64_t o = p % g.out[d]; p /= g.out[d];
            start[d] = o * g.stride[d] - g.pad[d];
            end[d] = start[d] + (g.kernel[d] - 1) * g.dilation[d] + 1;
            while (start[d] < 0) start[d] += g.dilation[d];
            end[d] = std::min(end[d], g.in[d]);
        }
        const T* row = x + location / g.out_size * g.batch_stride;
        T* dst = y + location * g.channels;
        int64_t channel = 0;
        for (; channel + lanes <= g.channels; channel += lanes) {
            QV largest = lowest;
            for (int64_t d = start[0]; d < end[0]; d += g.dilation[0])
                for (int64_t h = start[1]; h < end[1]; h += g.dilation[1])
                    for (int64_t w = start[2]; w < end[2]; w += g.dilation[2])
                        largest = vec::maximum(largest, QV::loadu(row +
                            d * g.spatial_strides[0] + h * g.spatial_strides[1] +
                            w * g.spatial_strides[2] + channel));
            largest.store(dst + channel);
        }
        for (; channel < g.channels; ++channel) {
            T largest = std::numeric_limits<T>::lowest();
            for (int64_t d = start[0]; d < end[0]; d += g.dilation[0])
                for (int64_t h = start[1]; h < end[1]; h += g.dilation[1])
                    for (int64_t w = start[2]; w < end[2]; w += g.dilation[2]) {
                        const T code = row[d * g.spatial_strides[0] + h * g.spatial_strides[1] +
                                           w * g.spatial_strides[2] + channel];
                        if (code > largest) largest = code;
                    }
            dst[channel] = largest;
        }
    }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
template<class A, class Load>
std::array<A, 4> spatial_cascade(int64_t count, Load load) {
    int power = 0;
    for (uint64_t n = count > 1 ? static_cast<uint64_t>(count - 1) : 0; n; n >>= 1) ++power;
    power = std::max(4, power / 4);
    const int64_t step = int64_t{1} << power;
    std::array<std::array<A, 4>, 4> sums;
    for (auto& level : sums) level.fill(A(0.f));
    int64_t i = 0;
    for (; i + step <= count;) {
        for (int64_t j = 0; j < step; ++j, ++i) {
            #pragma GCC unroll 4
            for (int row = 0; row < 4; ++row) sums[0][row] = sums[0][row] + load(i, row);
        }
        for (int level = 1; level < 4; ++level) {
            #pragma GCC unroll 4
            for (int row = 0; row < 4; ++row) {
                sums[level][row] = sums[level][row] + sums[level - 1][row];
                sums[level - 1][row] = A(0.f);
            }
            if (static_cast<uint64_t>(i) & (static_cast<uint64_t>(step - 1) << (level * power))) break;
        }
    }
    for (; i < count; ++i) {
        #pragma GCC unroll 4
        for (int row = 0; row < 4; ++row) sums[0][row] = sums[0][row] + load(i, row);
    }
    for (int level = 1; level < 4; ++level) {
        #pragma GCC unroll 4
        for (int row = 0; row < 4; ++row) sums[0][row] = sums[0][row] + sums[level][row];
    }
    return sums[0];
}

template<class T>
void spatial_mean_codes(const void* input, void* output, int64_t count, int64_t channels,
                        int64_t begin, int64_t end, float scale, int64_t zp) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    using V = vec::Vectorized<float>;
    using IV = vec::Vectorized<int32_t>;
    constexpr int lanes = V::size();
    const auto* x = static_cast<const T*>(input);
    auto* y = static_cast<T*>(output);
    const V grid_scale(scale), zero(static_cast<float>(zp)), divisor(static_cast<float>(count)), inverse(1.f / scale);
    const V lower(static_cast<float>(std::numeric_limits<T>::lowest())), upper(static_cast<float>(std::numeric_limits<T>::max()));
    auto load = [&](int64_t spatial, int64_t channel) {
        const T* src = x + spatial * channels + channel;
#if defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512)
        const IV codes = vec::convert_to_int32<T>(src);
#else
        alignas(64) int32_t values[IV::size()];
        for (int lane = 0; lane < lanes; ++lane) values[lane] = src[lane];
        const IV codes = IV::loadu(values);
#endif
        return (vec::convert<float>(codes) - zero) * grid_scale;
    };
    auto store = [&](int64_t channel, V total) {
        alignas(64) float values[lanes];
        vec::clamp_min(vec::clamp_max(((total / divisor) * inverse + zero).round(), upper), lower).store(values);
        for (int lane = 0; lane < lanes; ++lane) y[channel + lane] = static_cast<T>(values[lane]);
    };
    auto scalar_load = [&](int64_t spatial, int64_t channel) {
        return (static_cast<float>(x[spatial * channels + channel]) - static_cast<float>(zp)) * scale;
    };
    auto scalar_store = [&](int64_t channel, float total) {
        const float code = std::nearbyint((total / static_cast<float>(count)) * (1.f / scale) + static_cast<float>(zp));
        y[channel] = static_cast<T>(std::fmax(static_cast<float>(std::numeric_limits<T>::lowest()),
            std::fmin(static_cast<float>(std::numeric_limits<T>::max()), code)));
    };
    int64_t channel = begin;
    if (end - begin < lanes) {
        for (; channel + 4 <= end; channel += 4) {
            const auto totals = spatial_cascade<float>(count, [&](int64_t i, int row) { return scalar_load(i, channel + row); });
            for (int row = 0; row < 4; ++row) scalar_store(channel + row, totals[row]);
        }
    }
    for (; channel + 4 * lanes <= end; channel += 4 * lanes) {
        const auto totals = spatial_cascade<V>(count, [&](int64_t i, int row) { return load(i, channel + row * lanes); });
        for (int row = 0; row < 4; ++row) store(channel + row * lanes, totals[row]);
    }
    for (; channel + lanes <= end; channel += lanes) {
        auto totals = spatial_cascade<V>(count / 4, [&](int64_t i, int row) { return load(i * 4 + row, channel); });
        for (int64_t i = count / 4 * 4; i < count; ++i) totals[0] = totals[0] + load(i, channel);
        for (int row = 1; row < 4; ++row) totals[0] = totals[0] + totals[row];
        store(channel, totals[0]);
    }
    for (; channel < end; ++channel) {
        auto totals = spatial_cascade<float>(count / 4, [&](int64_t i, int row) { return scalar_load(i * 4 + row, channel); });
        for (int64_t i = count / 4 * 4; i < count; ++i) totals[0] += scalar_load(i, channel);
        for (int row = 1; row < 4; ++row) totals[0] += totals[row];
        scalar_store(channel, totals[0]);
    }
}

void spatial_mean_impl(const void* input, void* output, int64_t count, int64_t channels,
                       int64_t begin, int64_t end, DType dtype, float scale, int64_t zp) {
    if (dtype == DType::QInt8) spatial_mean_codes<int8_t>(input, output, count, channels, begin, end, scale, zp);
    else spatial_mean_codes<uint8_t>(input, output, count, channels, begin, end, scale, zp);
}

template<class T>
void pool_spatial_codes(const void* input, void* output, int64_t first, int64_t last,
                        const quant::PoolGeometry& g, const quant::PoolWindow* windows) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    using V = vec::Vectorized<float>;
    const auto* x = static_cast<const T*>(input);
    auto* y = static_cast<T*>(output);
    const bool raw_adaptive = g.mode == 1 && !g.channels_last;
    const V zero(raw_adaptive ? 0.f : static_cast<float>(g.zp));
    for (int64_t outer = first; outer < last; ++outer) {
        const int64_t batch = outer / g.channels, channel = outer % g.channels;
        const T* row = x + batch * g.batch_stride + channel * g.channel_stride;
        for (int64_t location = 0; location < g.out_size; location += V::size()) {
            const int lanes = static_cast<int>(std::min<int64_t>(V::size(), g.out_size - location));
            alignas(64) float sums[V::size()]{}, inverses[V::size()]{}, result[V::size()];
            for (int lane = 0; lane < lanes; ++lane) {
                const auto& window = windows[location + lane];
                int64_t raw_sum = 0;
                uint32_t wrapped_sum = window.initial;
                for (int64_t d = window.start[0]; d < window.end[0]; ++d)
                    for (int64_t h = window.start[1]; h < window.end[1]; ++h) {
                        const T* src = row + d * g.spatial_strides[0] + h * g.spatial_strides[1];
                        for (int64_t w = window.start[2]; w < window.end[2]; ++w) {
                            const T code = src[w * g.spatial_strides[2]];
                            if (raw_adaptive) raw_sum += code;
                            else wrapped_sum += static_cast<uint32_t>(code);
                        }
                    }
                sums[lane] = raw_adaptive ? static_cast<float>(raw_sum)
                                         : static_cast<float>(static_cast<int32_t>(wrapped_sum));
                inverses[lane] = window.inverse;
            }
            (V::loadu(sums) * V::loadu(inverses) + zero).round().store(result);
            for (int lane = 0; lane < lanes; ++lane) {
                const int64_t index = g.channels_last ? (batch * g.out_size + location + lane) * g.channels + channel
                                                     : outer * g.out_size + location + lane;
                if (raw_adaptive) {
                    if constexpr (sizeof(T) == 4)
                        y[index] = result[lane] >= 0x1p31f || result[lane] < -0x1p31f
                            ? std::numeric_limits<T>::lowest() : static_cast<T>(result[lane]);
                    else y[index] = static_cast<T>(result[lane]);
                } else y[index] = static_cast<T>(std::clamp(static_cast<double>(result[lane]),
                    static_cast<double>(std::numeric_limits<T>::lowest()), static_cast<double>(std::numeric_limits<T>::max())));
            }
        }
    }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

void pool_impl(const void* input, void* output, int64_t first, int64_t last, DType dtype,
               const quant::PoolGeometry& g, const quant::PoolWindow* windows) {
    if (windows) {
        switch (dtype) {
            case DType::QInt8: pool_spatial_codes<int8_t>(input,output,first,last,g,windows); break;
            case DType::QUInt8: pool_spatial_codes<uint8_t>(input,output,first,last,g,windows); break;
            case DType::QInt32: pool_spatial_codes<int32_t>(input,output,first,last,g,windows); break;
            default: break;
        }
        return;
    }
    if (g.mode == 2) {
        if (dtype == DType::QInt8)
            pool_max_channels_last_codes<int8_t>(input, output, first, last, g);
        else
            pool_max_channels_last_codes<uint8_t>(input, output, first, last, g);
        return;
    }
    if (dtype == DType::QInt8) pool_channels_last_codes<int8_t>(input, output, first, last, g);
    else pool_channels_last_codes<uint8_t>(input, output, first, last, g);
}

template<bool Hyperbolic>
void word_activation_codes(const int32_t* x, int32_t* y, int64_t size, float scale, int64_t zp,
                   double output_scale, int64_t output_zp, bool vectorize) {
    using QV = vec::Vectorized<qint32>;
    using FV = vec::Vectorized<float>;
    const FV input_scale(scale), input_zero(static_cast<float>(zp)), one(1.f);
    const FV scaled_zero = input_scale * input_zero.neg();
    const float inverse = 1.f / static_cast<float>(output_scale);
    const int64_t vector_end = vectorize ? size / (2 * QV::size()) * (2 * QV::size()) : 0;
    int64_t i = 0;
    for (; i < vector_end; i += QV::size()) {
        auto values = Hyperbolic ? QV::loadu(x + i).dequantize(input_scale, input_zero, scaled_zero)
                                 : QV::loadu(x + i).dequantize(input_scale, input_zero);
        for (auto& value : values) {
            if constexpr (Hyperbolic) value = value.tanh();
            else value = (one + value.neg().exp()).reciprocal();
        }
        alignas(64) float real[QV::size()];
        values[0].store(real);
        for (int lane = 0; lane < QV::size(); ++lane)
            y[i + lane] = quant::encode<int32_t>(real[lane], inverse, output_zp);
    }
    for (; i < size; ++i) {
        const float real = static_cast<float>((static_cast<double>(x[i]) - zp) * scale);
        const float value = Hyperbolic ? std::tanh(real) : static_cast<float>(1.0f / (1.0 + std::exp(-real)));
        y[i] = quant::encode<int32_t>(value, inverse, output_zp);
    }
}

template<class Q>
void prelu_codes(const void* input, const void* weight, void* output, int64_t size,
                 bool scalar_weight, int64_t xz, int64_t wz, int64_t yz, int64_t one, float multiplier) {
    using T = typename Q::underlying;
    using V = vec::Vectorized<Q>;
    using IV = vec::Vectorized<qint32>;
    const auto* x = static_cast<const T*>(input);
    const auto* w = static_cast<const T*>(weight);
    auto* y = static_cast<T*>(output);
    const V input_zero(Q(static_cast<T>(xz))), weight_zero(Q(static_cast<T>(wz)));
    const IV unit(qint32(static_cast<int32_t>(one)));
    const IV scalar_slope(qint32(scalar_weight ? static_cast<int32_t>(static_cast<int64_t>(w[0]) - wz) : 0));
    int64_t i = 0;
    for (; i + V::size() <= size; i += V::size()) {
        const V a = V::loadu(x + i);
        auto positive = a.maximum(input_zero).widening_subtract(input_zero);
        const auto negative = a.minimum(input_zero).widening_subtract(input_zero);
        if (scalar_weight) {
            for (size_t j = 0; j < positive.size(); ++j)
                positive[j] = positive[j] * unit + negative[j] * scalar_slope;
        } else {
            const auto slope = V::loadu(w + i).widening_subtract(weight_zero);
            for (size_t j = 0; j < positive.size(); ++j)
                positive[j] = positive[j] * unit + negative[j] * slope[j];
        }
        V::requantize_from_int(positive, multiplier, yz).store(y + i);
    }
    for (; i < size; ++i) {
        const int64_t a = static_cast<int64_t>(x[i]) - xz;
        const int64_t b = static_cast<int64_t>(w[scalar_weight ? 0 : i]) - wz;
        const int32_t value = static_cast<int32_t>(std::max<int64_t>(a, 0) * one + std::min<int64_t>(a, 0) * b);
        y[i] = quant::encode<T>(static_cast<float>(value), multiplier, yz);
    }
}

void prelu_impl(const void* x, const void* w, void* y, int64_t size, bool scalar_weight,
                DType dtype, int64_t xz, int64_t wz, int64_t yz, int64_t one, float multiplier) {
    switch (dtype) {
        case DType::QInt8: prelu_codes<qint8>(x,w,y,size,scalar_weight,xz,wz,yz,one,multiplier); break;
        case DType::QUInt8: prelu_codes<quint8>(x,w,y,size,scalar_weight,xz,wz,yz,one,multiplier); break;
        case DType::QInt32: prelu_codes<qint32>(x,w,y,size,scalar_weight,xz,wz,yz,one,multiplier); break;
        default: break;
    }
}

template<class T>
void float_prelu_codes(const void* input, const float* weight, uint8_t* y, int64_t size,
                      bool scalar_weight, int64_t zp, float scale, float inverse, int64_t output_zp) {
    using V = vec::Vectorized<float>;
    const auto* x = static_cast<const T*>(input);
    const V multiplier(scale), inv(inverse), zero(0.f), offset(static_cast<float>(output_zp));
    int64_t i = 0;
    for (; i + V::size() <= size; i += V::size()) {
        alignas(64) float values[V::size()], result[V::size()];
        for (int lane = 0; lane < V::size(); ++lane)
            values[lane] = static_cast<float>(static_cast<int64_t>(x[i + lane]) - zp);
        const V input_value = V::loadu(values) * multiplier;
        const V slope = scalar_weight ? V(weight[0]) : V::loadu(weight + i);
        const V value = V::blendv(input_value * slope, input_value, input_value > zero);
        const V rounded = (value * inv + offset).round();
        V::blendv(vec::clamp_max(vec::clamp_min(rounded, zero), V(255.f)), V(255.f),
                  rounded != rounded).store(result);
        for (int lane = 0; lane < V::size(); ++lane) y[i + lane] = static_cast<uint8_t>(result[lane]);
    }
    for (; i < size; ++i) {
        const float real = static_cast<float>(static_cast<int64_t>(x[i]) - zp) * scale;
        const float value = real > 0.f ? real : real * weight[scalar_weight ? 0 : i];
        y[i] = static_cast<uint8_t>(std::fmax(0.f, std::fmin(255.f,
            std::nearbyint(value * inverse + static_cast<float>(output_zp)))));
    }
}

void float_prelu_impl(const void* x, const float* w, uint8_t* y, int64_t size,
                      bool scalar_weight, DType dtype, int64_t zp, float scale, float inverse, int64_t output_zp) {
    switch (dtype) {
        case DType::QInt8: float_prelu_codes<int8_t>(x,w,y,size,scalar_weight,zp,scale,inverse,output_zp); break;
        case DType::QUInt8: float_prelu_codes<uint8_t>(x,w,y,size,scalar_weight,zp,scale,inverse,output_zp); break;
        case DType::QInt32: float_prelu_codes<int32_t>(x,w,y,size,scalar_weight,zp,scale,inverse,output_zp); break;
        default: break;
    }
}

void clip_impl(const void* x, void* y, int64_t size, DType dtype, int64_t lo, int64_t hi) {
    switch (dtype) {
        case DType::QInt8: clip<qint8>(x, y, size, lo, hi); break;
        case DType::QUInt8: clip<quint8>(x, y, size, lo, hi); break;
        case DType::QInt32: clip<qint32>(x, y, size, lo, hi); break;
        default: break;
    }
}

// The register gather and the buffer gather deduce to the same signature over a
// float table, and MSVC cannot order that pair. Spelling the element type at the
// call resolves it, but selects the buffer form on every compiler; naming the
// scale alone keeps the register form wherever the instruction exists.
inline vec::Vectorized<float> table_gather(const float* table,
        const vec::Vectorized<int32_t>& index) {
#ifdef _MSC_VER
    return vec::gather<4, float>(table, index);
#else
    return vec::gather<4>(table, index);
#endif
}

void lookup_impl(const uint8_t* x, uint8_t* y, int64_t size, const float* table) {
    using QV = vec::Vectorized<quint8>;
    using FV = vec::Vectorized<float>;
    const FV one(1.f), zero(0.f);
    int64_t i = 0;
    for (; i + QV::size() <= size; i += QV::size()) {
        auto values = QV::loadu(x + i).dequantize(one, zero);
        for (auto& v : values)
            v = table_gather(table, vec::convert_to_int_of_same_size<float>(v));
        QV::quantize(values, 1.f, 0, 1.f).store(y + i);
    }
    for (; i < size; ++i) y[i] = static_cast<uint8_t>(table[x[i]]);
}
// The operation and whether to clamp at zero are chosen once per call, so they
// enter as template parameters and the element loop holds no branch at all.
template<class Q, int Op, bool Relu>
void binary_codes(const void* aa, const void* bb, void* yy, int64_t size,
        double as, int64_t az, double bs, int64_t bz, double ys, int64_t yz) {
    using T = typename Q::underlying;
    using QV = vec::Vectorized<Q>;
    using FV = vec::Vectorized<float>;
    const T* a = static_cast<const T*>(aa); const T* b = static_cast<const T*>(bb); T* y = static_cast<T*>(yy);
    const FV asc(as), bsc(bs);
    const FV azf(static_cast<float>(az)), bzf(static_cast<float>(bz));
    // A code stands for scale*(code - zero_point), whose two terms share the
    // scale factor; folding it leaves one multiply-add per lane instead of a
    // subtraction and a multiply.
    const FV ashift(-static_cast<float>(as) * static_cast<float>(az));
    const FV bshift(-static_cast<float>(bs) * static_cast<float>(bz));
    const float inv_ys = 1.f / static_cast<float>(ys);
    const FV lower((std::numeric_limits<T>::lowest() - yz) * static_cast<float>(ys));
    const FV upper((std::numeric_limits<T>::max() - yz) * static_cast<float>(ys));
    // The grid's lowest code sits at or below zero, so a relu floor already
    // implies that bound and the two clamps collapse into one.
    const FV at_least = Relu ? FV(0.f) : lower;
    int64_t i = 0;
    for (; i + QV::size() <= size; i += QV::size()) {
        auto av = QV::loadu(a + i).dequantize(asc, azf, ashift);
        auto bv = QV::loadu(b + i).dequantize(bsc, bzf, bshift);
        for (size_t j = 0; j < av.size(); ++j) {
            if constexpr (Op == 0) av[j] = av[j] + bv[j];
            else if constexpr (Op == 1) av[j] = av[j] - bv[j];
            else if constexpr (Op == 2) av[j] = av[j] * bv[j];
            else av[j] = av[j] / bv[j];
            // Keeping a value inside the grid is the pair of compares that a
            // single instruction each already performs; the wider form that
            // also carries a NaN into the result spends an extra compare and
            // blend per bound, and a NaN is turned into a boundary code by the
            // conversion below regardless of which bound reached it.
            av[j] = vec::clamp_max(vec::clamp_min(av[j], at_least), upper);
        }
        QV::quantize(av, ys, yz, inv_ys).store(y + i);
    }
    for (; i < size; ++i) {
        const float av = static_cast<float>(static_cast<int64_t>(a[i]) - az) * static_cast<float>(as);
        const float bv = static_cast<float>(static_cast<int64_t>(b[i]) - bz) * static_cast<float>(bs);
        float v;
        if constexpr (Op == 0) v = av + bv;
        else if constexpr (Op == 1) v = av - bv;
        else if constexpr (Op == 2) v = av * bv;
        else v = av / bv;
        if constexpr (Relu) v = std::fmax(v, 0.f);
        y[i] = quant::encode<T>(v, 1.f / static_cast<float>(ys), yz);
    }
}

template<class Q, int Op>
void binary_relu(const void* a, const void* b, void* y, int64_t size,
        double as, int64_t az, double bs, int64_t bz, double ys, int64_t yz, bool relu) {
    if (relu) binary_codes<Q, Op, true>(a, b, y, size, as, az, bs, bz, ys, yz);
    else binary_codes<Q, Op, false>(a, b, y, size, as, az, bs, bz, ys, yz);
}

template<class Q>
void binary_typed(const void* a, const void* b, void* y, int64_t size,
        double as, int64_t az, double bs, int64_t bz, double ys, int64_t yz, int op, bool relu) {
    switch (op) {
        case 0: binary_relu<Q, 0>(a, b, y, size, as, az, bs, bz, ys, yz, relu); break;
        case 1: binary_relu<Q, 1>(a, b, y, size, as, az, bs, bz, ys, yz, relu); break;
        case 2: binary_relu<Q, 2>(a, b, y, size, as, az, bs, bz, ys, yz, relu); break;
        default: binary_relu<Q, 3>(a, b, y, size, as, az, bs, bz, ys, yz, relu); break;
    }
}

void binary_impl(const void* a, const void* b, void* y, int64_t size, DType dtype,
        double as, int64_t az, double bs, int64_t bz, double ys, int64_t yz, int op, bool relu) {
    if (dtype == DType::QInt8) binary_typed<qint8>(a,b,y,size,as,az,bs,bz,ys,yz,op,relu);
    else if (dtype == DType::QUInt8) binary_typed<quint8>(a,b,y,size,as,az,bs,bz,ys,yz,op,relu);
}

template<class T>
void softmax_rows(const T* x, T* y, int64_t width, int64_t inner, int64_t first, int64_t last,
        int64_t zp, float scale, float inverse) {
    using V = vec::Vectorized<float>;
    constexpr int lanes = V::size();
    // A row of codes sits next to each other in storage, so it is read through the
    // vector of its own type: finding the largest and turning a run of codes into
    // the values they stand for then cost one instruction per run instead of one
    // per code.
    using Q = std::conditional_t<std::is_same_v<T, int8_t>, qint8,
            std::conditional_t<std::is_same_v<T, uint8_t>, quint8, qint32>>;
    using QV = vec::Vectorized<Q>;
    constexpr int codes_per_run = QV::size();
    const V one(1.f), zero(0.f), grid(scale);
    std::vector<float> exponentials;
    if (inner == 1) exponentials.resize(width);
    for (int64_t row = first; row < last; ++row) {
        const int64_t base = row / inner * width * inner + row % inner;
        int64_t maximum = std::numeric_limits<T>::lowest();
        if (inner == 1) {
            // A code grows with the value it stands for, so the largest code of a
            // row is the value every exponent of that row is shifted by.
            QV best = QV(Q(std::numeric_limits<T>::lowest()));
            int64_t c = 0;
            for (; c + codes_per_run <= width; c += codes_per_run)
                best = best.maximum(QV::loadu(x + base + c));
            alignas(64) T largest[codes_per_run];
            best.store(largest);
            for (int lane = 0; lane < codes_per_run; ++lane) maximum = std::max<int64_t>(maximum, largest[lane]);
            for (; c < width; ++c) maximum = std::max<int64_t>(maximum, x[base + c]);
            V partial(0.f);
            const V shift(static_cast<float>(maximum));
            int64_t j = 0;
            for (; j + codes_per_run <= width; j += codes_per_run) {
                const auto raw = QV::loadu(x + base + j).dequantize(one, zero);
                for (size_t part = 0; part < raw.size(); ++part) {
                    const V exp = ((raw[part] - shift) * grid).exp();
                    exp.store(exponentials.data() + j + part * lanes);
                    partial += exp;
                }
            }
            float sum = 0.f;
            alignas(64) float values[lanes];
            partial.store(values);
            for (float value : values) sum += value;
            for (; j < width; ++j) {
                const float exp = ::expf(static_cast<float>(static_cast<int64_t>(x[base + j]) - maximum) * scale);
                exponentials[j] = exp;
                sum += exp;
            }
            const float normalization = 1.f / sum;
            int64_t output_end = 0;
#if defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512)
            if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
                using Q8 = std::conditional_t<std::is_same_v<T, int8_t>, qint8, quint8>;
                using Q8V = vec::Vectorized<Q8>;
                int64_t k = 0;
                for (; k + Q8V::size() <= width; k += Q8V::size()) {
                    typename Q8V::float_vec_return_type normalized;
                    for (size_t part = 0; part < normalized.size(); ++part)
                        normalized[part] = V::loadu(exponentials.data() + k + part * lanes) * V(normalization);
                    Q8V::quantize(normalized, 1.f, static_cast<int32_t>(zp), inverse).store(y + base + k);
                }
                output_end = k;
            }
#endif
            for (c = output_end; c < width; ++c)
                y[base + c] = quant::encode<T>(exponentials[c] * normalization, inverse, zp);
        } else {
            // A strided row has no contiguous run to read, so its largest code is
            // found one step at a time.
            for (int64_t c = 0; c < width; ++c) maximum = std::max<int64_t>(maximum, x[base + c * inner]);
            float sum = 0.f;
            for (int64_t c = 0; c < width; ++c)
                sum += ::expf(static_cast<float>(static_cast<int64_t>(x[base + c * inner]) - maximum) * scale);
            for (int64_t c = 0; c < width; ++c) {
                const float value = ::expf(static_cast<float>(static_cast<int64_t>(x[base + c * inner]) - maximum) * scale) / sum;
                y[base + c * inner] = quant::encode<T>(value, inverse, zp);
            }
        }
    }
}

void softmax_impl(const void* x, void* y, DType dtype, int64_t width, int64_t inner,
        int64_t rows, int64_t zp, float scale, float inverse) {
    parallel::parallel_for(0, rows, 1, [&](int64_t first, int64_t last) {
        switch (dtype) {
            case DType::QInt8: softmax_rows(static_cast<const int8_t*>(x), static_cast<int8_t*>(y), width, inner, first, last, zp, scale, inverse); break;
            case DType::QUInt8: softmax_rows(static_cast<const uint8_t*>(x), static_cast<uint8_t*>(y), width, inner, first, last, zp, scale, inverse); break;
            case DType::QInt32: softmax_rows(static_cast<const int32_t*>(x), static_cast<int32_t*>(y), width, inner, first, last, zp, scale, inverse); break;
            default: break;
        }
    });
}

float rowwise_loss(const float* x, int64_t size, float lo, float hi, int bits) {
    lo = static_cast<float>(Half(lo));
    const float range = hi - lo, qmax = static_cast<float>((1 << bits) - 1);
    const float scale = range == 0.f ? 1.f : static_cast<float>(Half(range / qmax));
    const float inverse = scale == 0.f ? 1.f : 1.f / scale;
    float sum = 0.f;
    for (int64_t i = 0; i < size; ++i) {
        const float code = ::fmaxf(0.f, ::fminf(qmax, ::nearbyintf((x[i] - lo) * inverse)));
        const float error = x[i] - (code * scale + lo);
        sum += error * error;
    }
    return ::sqrtf(sum);
}

// The width of a row's codes is decided before any row is looked at, so it
// arrives as a template argument: the packing loops then divide a column count
// by a constant rather than by a register, and a row of whole bytes carries
// none of the shifting that only a sub-byte width needs.
template<int Bits>
void rowwise_pack_rows(const float* input, const float* ranges, uint8_t* output,
        int64_t rows, int64_t columns, int64_t width, int64_t bins,
        bool optimized, float ratio) {
    using V = vec::Vectorized<float>;
    constexpr int lanes = V::size();
    constexpr int values_per_byte = 8 / Bits;
    // Rounding cannot change while the rows are being packed, so it is read once
    // for the whole call instead of on every row.
    const bool nearest = std::fegetround() == FE_TONEAREST;
    parallel::parallel_for(0, rows, 1, [&](int64_t first, int64_t last) {
        for (int64_t row = first; row < last; ++row) {
            const float* src = input + row * columns;
            uint8_t* dst = output + row * width;
            float lo, hi;
            if (ranges && !optimized) {
                lo = ranges[2 * row]; hi = ranges[2 * row + 1];
            } else if (nearest && columns >= lanes) {
                // A single accumulator waits for its own previous step, so the row
                // is folded by four independent chains that are merged at the end.
                // A bound only moves toward the value that overtakes it, which is
                // what a compare-and-select does in one instruction; the form that
                // also carries a NaN through the result costs two more per step to
                // preserve a value that the cross-lane fold below drops anyway.
                const float infinity = std::numeric_limits<float>::infinity();
                V low_a(infinity), low_b(infinity), low_c(infinity), low_d(infinity);
                V high_a(-infinity), high_b(-infinity), high_c(-infinity), high_d(-infinity);
                int64_t col = 0;
                for (; col + 4 * lanes <= columns; col += 4 * lanes) {
                    const V a = V::loadu(src + col), b = V::loadu(src + col + lanes);
                    const V c = V::loadu(src + col + 2 * lanes), d = V::loadu(src + col + 3 * lanes);
                    low_a = vec::clamp_max(low_a, a); high_a = vec::clamp_min(high_a, a);
                    low_b = vec::clamp_max(low_b, b); high_b = vec::clamp_min(high_b, b);
                    low_c = vec::clamp_max(low_c, c); high_c = vec::clamp_min(high_c, c);
                    low_d = vec::clamp_max(low_d, d); high_d = vec::clamp_min(high_d, d);
                }
                for (; col + lanes <= columns; col += lanes) {
                    const V values = V::loadu(src + col);
                    low_a = vec::clamp_max(low_a, values);
                    high_a = vec::clamp_min(high_a, values);
                }
                const V minimum = vec::clamp_max(vec::clamp_max(low_a, low_b), vec::clamp_max(low_c, low_d));
                const V maximum = vec::clamp_min(vec::clamp_min(high_a, high_b), vec::clamp_min(high_c, high_d));
                // The scale of a row is derived from these two values, so a store
                // followed by eight lane reads would put a memory round trip in
                // front of every code of the row. A narrow row offers no other
                // work to fill that gap, so the fold stays in registers.
                lo = minimum.reduce_min();
                hi = maximum.reduce_max();
                for (; col < columns; ++col) { lo = std::min(lo, src[col]); hi = std::max(hi, src[col]); }
            } else {
                lo = src[0]; hi = src[0];
                for (int64_t col = 1; col < columns; ++col) {
                    lo = ::fminf(lo, src[col]); hi = ::fmaxf(hi, src[col]);
                }
            }
            if (optimized && Bits != 8 && hi > lo) {
                const float step = (hi - lo) / static_cast<float>(bins);
                const float threshold = static_cast<float>(bins) * (1.f - ratio) * step;
                float best = rowwise_loss(src, columns, lo, hi, Bits), current = best;
                float left = lo, right = hi;
                while (left + threshold < right) {
                    const float loss_left = rowwise_loss(src, columns, left + step, right, Bits);
                    const float loss_right = rowwise_loss(src, columns, left, right - step, Bits);
                    if (current < loss_left && current < loss_right && current < best) {
                        best = current; lo = left; hi = right;
                    }
                    if (loss_left < loss_right) {
                        if (left + step == left) break;
                        left += step; current = loss_left;
                    } else {
                        if (right - step == right) break;
                        right -= step; current = loss_right;
                    }
                }
            }
            float scale, inverse;
            if (Bits == 8) {
                scale = (hi - lo) / 255.f;
                inverse = 255.f / (hi - lo + 1.e-8f);
            } else {
                lo = static_cast<float>(Half(lo));
                scale = hi == lo ? 1.f : static_cast<float>(Half((hi - lo) / ((1 << Bits) - 1)));
                inverse = scale == 0.f ? 1.f : 1.f / scale;
                if (scale == 0.f || std::isinf(inverse)) scale = inverse = 1.f;
            }
            int64_t col = 0;
            if (Bits == 8 && nearest) {
                // One byte per value asks for no decision per lane: a whole vector
                // of codes leaves through a single byte store instead of being
                // shifted into place one lane at a time.
                using QV = vec::Vectorized<quint8>;
                for (; col + QV::size() <= columns; col += QV::size()) {
                    typename QV::float_vec_return_type shifted;
                    for (size_t part = 0; part < shifted.size(); ++part)
                        shifted[part] = (V::loadu(src + col + part * lanes) - V(lo)) * V(inverse);
                    QV::quantize(shifted, 1.f, 0, 1.f).store(dst + col);
                }
            }
            if (nearest && lanes >= values_per_byte && lanes % values_per_byte == 0) {
                alignas(64) float codes[lanes];
#if defined(CPU_CAPABILITY_AVX2)
                if (Bits == 4) {
                    for (; col + 2 * lanes <= columns; col += 2 * lanes)
                        pack_row_chunk<4>(src, col, lo, inverse, dst + col / 2);
                } else if (Bits == 2) {
                    for (; col + 2 * lanes <= columns; col += 2 * lanes)
                        pack_row_chunk<2>(src, col, lo, inverse, dst + col / 4);
                }
#endif
                for (; col + lanes <= columns; col += lanes) {
                    V values = ((V::loadu(src + col) - V(lo)) * V(inverse)).round();
                    values = vec::clamp_max(vec::clamp_min(values, V(0.f)), V(static_cast<float>((1 << Bits) - 1)));
                    values.store(codes);
                    for (int lane = 0; lane < lanes; lane += values_per_byte) {
                        uint8_t packed = 0;
                        for (int v = 0; v < values_per_byte; ++v)
                            packed |= static_cast<uint8_t>(codes[lane + v]) << (v * Bits);
                        dst[(col + lane) / values_per_byte] = packed;
                    }
                }
            }
            for (; col < columns; col += values_per_byte) {
                uint8_t packed = 0;
                for (int v = 0; v < values_per_byte; ++v) {
                    const float code = ::nearbyintf((src[col + v] - lo) * inverse);
                    const uint8_t quantized = static_cast<uint8_t>(::fmaxf(0.f, ::fminf((1 << Bits) - 1, code)));
                    packed |= quantized << (v * Bits);
                }
                dst[col / values_per_byte] = packed;
            }
            if (Bits == 8) {
                quant::put_float(dst + width - 8, scale); quant::put_float(dst + width - 4, lo);
            } else {
                quant::put_half(dst + width - 4, scale); quant::put_half(dst + width - 2, lo);
            }
        }
    });
}

void rowwise_pack_impl(const float* input, const float* ranges, uint8_t* output,
        int64_t rows, int64_t columns, int64_t width, int64_t bins, int bits,
        bool optimized, float ratio) {
    switch (bits) {
        case 8:
            rowwise_pack_rows<8>(input, ranges, output, rows, columns, width, bins, optimized, ratio);
            break;
        case 4:
            rowwise_pack_rows<4>(input, ranges, output, rows, columns, width, bins, optimized, ratio);
            break;
        default:
            rowwise_pack_rows<2>(input, ranges, output, rows, columns, width, bins, optimized, ratio);
            break;
    }
}

void fp16_linear_impl(const float* x, const Half* w, const float* bias, float* y,
        int64_t first, int64_t last, int64_t n, int64_t k, bool relu) {
    using FV = vec::Vectorized<float>;
    using HV = vec::Vectorized<Half>;
    constexpr int width = FV::size();
    static_assert(HV::size() == 2 * width);
    for (int64_t i = first; i < last; ++i) {
        const float* row = x + i / n * k; const Half* weight = w + i % n * k;
        FV sum0(0.f), sum1(0.f); int64_t j = 0;
        for (; j + HV::size() <= k; j += HV::size()) {
            const auto values = vec::convert<float,2>(vec::VectorizedN<Half,1>(HV::loadu(weight + j)));
            sum0 = vec::fmadd(FV::loadu(row + j), values[0], sum0);
            sum1 = vec::fmadd(FV::loadu(row + j + width), values[1], sum1);
        }
        alignas(64) float lanes[width]; (sum0 + sum1).store(lanes);
        float sum = 0.f;
        for (int lane = 0; lane < width; ++lane) sum += lanes[lane];
        for (; j < k; ++j) sum += row[j] * static_cast<float>(weight[j]);
        if (bias) sum += bias[i % n];
        y[i] = relu ? std::fmax(sum, 0.f) : sum;
    }
}

// A packed row keeps its codes in bytes, nibbles or pairs of bits, so a block of
// them can be widened straight into float lanes: a byte is read as it stands, a
// nibble stream splits into the two halves of its bytes, and a bit stream into the
// four shifts of its words.
template <int Bits>
inline vec::Vectorized<float> row_codes(const uint8_t* row, int64_t first) {
    using FV = vec::Vectorized<float>;
    constexpr int lanes = FV::size();
#if defined(CPU_CAPABILITY_AVX2)
    if constexpr (Bits == 8) {
        const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + first));
        return FV(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes)));
    } else if constexpr (Bits == 4) {
        int32_t stream_words;
        std::memcpy(&stream_words, row + first / 2, sizeof(stream_words));
        const auto stream = _mm_cvtsi32_si128(stream_words);
        const auto low = _mm_and_si128(stream, _mm_set1_epi8(0x0F));
        const auto high = _mm_and_si128(_mm_srli_epi16(stream, 4), _mm_set1_epi8(0x0F));
        return FV(_mm256_cvtepi32_ps(
            _mm256_cvtepu8_epi32(_mm_unpacklo_epi8(low, high))));
    } else {
        int32_t stream_words;
        std::memcpy(&stream_words, row + first / 4, sizeof(stream_words));
        const auto stream = _mm_cvtsi32_si128(stream_words);
        const auto mask = _mm_set1_epi8(0x03);
        const auto pair = _mm_unpacklo_epi8(_mm_and_si128(stream, mask),
            _mm_and_si128(_mm_srli_epi16(stream, 2), mask));
        const auto quad = _mm_unpacklo_epi8(_mm_and_si128(_mm_srli_epi16(stream, 4), mask),
            _mm_and_si128(_mm_srli_epi16(stream, 6), mask));
        return FV(_mm256_cvtepi32_ps(
            _mm256_cvtepu8_epi32(_mm_unpacklo_epi16(pair, quad))));
    }
#else
    alignas(64) float codes[lanes];
    for (int c = 0; c < lanes; ++c) codes[c] = static_cast<float>(quant::row_code(row, first + c, Bits));
    return FV::loadu(codes);
#endif
}

// Two codes share a byte, so sixteen bytes carry thirty-two of them and one split
// serves four vectors: taking a byte apart into its low and its high nibble gives
// every code a byte of its own, and interleaving the two streams puts the codes
// back in the order of their columns because the low nibble of a byte is its
// earlier column.
template <int Groups>
inline void nibble_codes(const uint8_t* row, int64_t first, vec::Vectorized<float>* codes) {
    using FV = vec::Vectorized<float>;
    constexpr int lanes = FV::size();
    for (int g = 0; g < Groups; ++g) {
#if defined(CPU_CAPABILITY_AVX2)
        const auto stream = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(row + (first + g * 4 * lanes) / 2));
        const auto low = _mm_and_si128(stream, _mm_set1_epi8(0x0F));
        const auto high = _mm_and_si128(_mm_srli_epi16(stream, 4), _mm_set1_epi8(0x0F));
        const auto lead = _mm_unpacklo_epi8(low, high);
        const auto after = _mm_unpackhi_epi8(low, high);
        codes[g * 4 + 0] = FV(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lead)));
        codes[g * 4 + 1] = FV(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lead, 8))));
        codes[g * 4 + 2] = FV(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(after)));
        codes[g * 4 + 3] = FV(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(after, 8))));
#else
        float unpacked[4 * lanes];
        for (int c = 0; c < 4 * lanes; ++c) {
            unpacked[c] = static_cast<float>(
                quant::row_code(row, first + g * 4 * lanes + c, 4));
        }
        for (int t = 0; t < 4; ++t) codes[g * 4 + t] = FV::loadu(unpacked + t * lanes);
#endif
    }
}

// Four codes share a byte, so sixteen bytes carry sixty-four of them and one
// split serves eight vectors: the four fields of every byte are gathered apart
// under their own mask, and two levels of interleaving put the fields of a byte
// back in the order of their columns because the lowest field is its earliest
// column.
template <int Groups>
inline void pair_codes(const uint8_t* row, int64_t first, vec::Vectorized<float>* codes) {
    using FV = vec::Vectorized<float>;
    constexpr int lanes = FV::size();
    for (int g = 0; g < Groups; ++g) {
#if defined(CPU_CAPABILITY_AVX2)
        const auto stream = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(row + (first + g * 8 * lanes) / 4));
        const auto mask = _mm_set1_epi8(0x03);
        const auto lead = _mm_and_si128(stream, mask);
        const auto after = _mm_and_si128(_mm_srli_epi16(stream, 2), mask);
        const auto third = _mm_and_si128(_mm_srli_epi16(stream, 4), mask);
        const auto last = _mm_and_si128(_mm_srli_epi16(stream, 6), mask);
        const auto near = _mm_unpacklo_epi8(lead, after);
        const auto far = _mm_unpackhi_epi8(lead, after);
        const auto upper = _mm_unpacklo_epi8(third, last);
        const auto under = _mm_unpackhi_epi8(third, last);
        const auto front = _mm_unpacklo_epi16(near, upper);
        const auto middle = _mm_unpackhi_epi16(near, upper);
        const auto back = _mm_unpacklo_epi16(far, under);
        const auto end = _mm_unpackhi_epi16(far, under);
        codes[g * 8 + 0] = FV(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(front)));
        codes[g * 8 + 1] = FV(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(front, 8))));
        codes[g * 8 + 2] = FV(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(middle)));
        codes[g * 8 + 3] = FV(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(middle, 8))));
        codes[g * 8 + 4] = FV(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(back)));
        codes[g * 8 + 5] = FV(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(back, 8))));
        codes[g * 8 + 6] = FV(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(end)));
        codes[g * 8 + 7] = FV(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(end, 8))));
#else
        float unpacked[8 * lanes];
        for (int c = 0; c < 8 * lanes; ++c) {
            unpacked[c] = static_cast<float>(
                quant::row_code(row, first + g * 8 * lanes + c, 2));
        }
        for (int t = 0; t < 8; ++t) codes[g * 8 + t] = FV::loadu(unpacked + t * lanes);
#endif
    }
}

// A run of blocks, one per column vector, holds its sums in registers while the
// rows of the bag pass through: a block count fixed here is what keeps the
// accumulators out of memory, and every column adds its own rows in order
// whichever way the blocks are gathered.
//
// The grid bias of a row lands on every column of it, so the whole run shares one
// bias total and it enters each accumulator before a code is ever multiplied:
// adding a row's bias where it stands costs a vector add per column vector of the
// run, which is as many adds as there are fused products.
template <int Bits, int Blocks>
TP_ALWAYS_INLINE void hold_blocks(const uint8_t* const* rows,
        const float* gradients, int held, float biases, int64_t columns, int64_t col,
        float* y, int64_t bag, bool carried) {
    using FV = vec::Vectorized<float>;
    constexpr int lanes = FV::size();
    const FV bias_total(biases);
    FV sums[Blocks];
    for (int t = 0; t < Blocks; ++t)
        sums[t] = carried ? bias_total + FV::loadu(y + bag * columns + col + t * lanes) : bias_total;
    for (int k = 0; k < held; ++k) {
        const FV gradient(gradients[k]);
        if constexpr (Bits == 4 && Blocks >= 4) {
            // One split fills four vectors, so a block of eight is folded as two
            // runs: the codes of the whole block never have to stay live at once.
            for (int t = 0; t < Blocks; t += 4) {
                FV codes[4];
                nibble_codes<1>(rows[k], col + t * lanes, codes);
                for (int u = 0; u < 4; ++u)
                    sums[t + u] = vec::fmadd(codes[u], gradient, sums[t + u]);
            }
        } else if constexpr (Bits == 2 && Blocks >= 8) {
            FV codes[Blocks];
            pair_codes<Blocks / 8>(rows[k], col, codes);
            for (int t = 0; t < Blocks; ++t)
                sums[t] = vec::fmadd(codes[t], gradient, sums[t]);
        } else {
            for (int t = 0; t < Blocks; ++t)
                sums[t] = vec::fmadd(row_codes<Bits>(rows[k], col + t * lanes), gradient, sums[t]);
        }
    }
    for (int t = 0; t < Blocks; ++t) sums[t].store(y + bag * columns + col + t * lanes);
}

// A packed row closes with its grid: two halfs when a code is narrower than a
// byte.  They are read as the words of the row and widened by the instruction
// made for the pair, instead of byte by byte through the software conversion that
// walks the exponent field and branches on the subnormal case.
inline void row_grid_words(const uint8_t* row, int64_t width, int bits, float& scale, float& bias) {
#if defined(__F16C__)
    const uint8_t* tail = row + width - (bits == 8 ? 8 : 4);
    if (bits != 8) {
        // The four bytes hold the two halfs in the order of the row, so they go
        // into the low word of a vector as they stand: the widening reads sixteen
        // bits at a time, and a half placed every second slot would be skipped.
        const uint32_t words = static_cast<uint32_t>(tail[0]) | static_cast<uint32_t>(tail[1]) << 8
                             | static_cast<uint32_t>(tail[2]) << 16 | static_cast<uint32_t>(tail[3]) << 24;
        alignas(16) float widened[4];
        _mm_store_ps(widened, _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(words))));
        scale = widened[0];
        bias = widened[1];
        return;
    }
#endif
    quant::row_grid(row, width, bits, scale, bias);
}

template <int Bits>
void embedding_rows(const uint8_t* w, const int64_t* indices, const int64_t* offsets,
        const int64_t* mapping, const float* weights, float* y, int64_t first_bag, int64_t last_bag,
        int64_t bags, int64_t count, int64_t fixed, int64_t columns, int64_t width, bool embedding) {
    using FV = vec::Vectorized<float>;
    constexpr int lanes = FV::size();
    constexpr int held_rows = 32;
    // A row's grid and weight hold for every column of it, and reading them apart
    // from the codes costs four byte loads each, so a run of rows is resolved once
    // into an array of gradients that the column walk only reads, with the biases
    // of the run folded into one total.
    const uint8_t* rows[held_rows];
    float gradients[held_rows];
    alignas(64) float codes[lanes]{};
    for (int64_t bag = first_bag; bag < last_bag; ++bag) {
        const int64_t first = embedding ? bag : (offsets ? offsets[bag] : bag * fixed);
        const int64_t last = embedding ? bag + 1 : (offsets ? (bag + 1 < bags ? offsets[bag+1] : count) : first + fixed);
        if (first >= last) {
            // A bag that gathers no row still owns an output row, and it holds zeros.
            for (int64_t col = 0; col < columns; col += lanes)
                FV(0.f).store(y + bag * columns + col,
                              static_cast<int>(std::min<int64_t>(lanes, columns - col)));
            continue;
        }
        for (int64_t start = first; start < last; start += held_rows) {
            const int64_t stop = std::min(start + held_rows, last);
            const bool carried = start > first;
            int held = 0;
            float biases = 0.f;
            for (int64_t j = start; j < stop; ++j) {
                const int64_t row_index = mapping ? mapping[indices[j]] : indices[j];
                if (row_index == -1) continue;
                const uint8_t* row = w + row_index * width;
                float scale, bias;
                row_grid_words(row, width, Bits, scale, bias);
                const float weight = weights ? weights[j] : 1.f;
                rows[held] = row;
                gradients[held] = scale * weight;
                biases += bias * weight;
                ++held;
            }
            int64_t col = 0;
            for (; col + 8 * lanes <= columns; col += 8 * lanes)
                hold_blocks<Bits, 8>(rows, gradients, held, biases, columns, col, y, bag, carried);
            for (; col + 4 * lanes <= columns; col += 4 * lanes)
                hold_blocks<Bits, 4>(rows, gradients, held, biases, columns, col, y, bag, carried);
            for (; col + 2 * lanes <= columns; col += 2 * lanes)
                hold_blocks<Bits, 2>(rows, gradients, held, biases, columns, col, y, bag, carried);
            for (; col + lanes <= columns; col += lanes)
                hold_blocks<Bits, 1>(rows, gradients, held, biases, columns, col, y, bag, carried);
            if (col < columns) {
                const int take = static_cast<int>(columns - col);
                float tail[lanes]{};
                if (carried) for (int c = 0; c < take; ++c) tail[c] = y[bag * columns + col + c];
                FV sum = FV::loadu(tail) + FV(biases);
                for (int k = 0; k < held; ++k) {
                    for (int c = 0; c < take; ++c) codes[c] = static_cast<float>(quant::row_code(rows[k], col + c, Bits));
                    sum = vec::fmadd(FV::loadu(codes), FV(gradients[k]), sum);
                }
                sum.store(y + bag * columns + col, take);
            }
        }
    }
}

void embedding_impl(const uint8_t* w, const int64_t* indices, const int64_t* offsets,
        const int64_t* mapping, const float* weights, float* y, int64_t first_bag, int64_t last_bag,
        int64_t bags, int64_t count, int64_t fixed, int64_t columns, int64_t width, int64_t bits, bool embedding) {
    if (bits == 8) embedding_rows<8>(w, indices, offsets, mapping, weights, y, first_bag, last_bag,
        bags, count, fixed, columns, width, embedding);
    else if (bits == 4) embedding_rows<4>(w, indices, offsets, mapping, weights, y, first_bag, last_bag,
        bags, count, fixed, columns, width, embedding);
    else embedding_rows<2>(w, indices, offsets, mapping, weights, y, first_bag, last_bag,
        bags, count, fixed, columns, width, embedding);
}

// Both affine grids hold for the whole call, so each of the 256 input codes has
// exactly one output code. Deciding them up front with the double to float path
// fixes the half way cases a float vector round could land on either side of,
// and turns every element of every row into one lookup.
void fill_cat_code_table(int8_t* table, int64_t input_zero_point, double input_scale,
        double output_scale, int64_t output_zero_point, bool relu) {
    const float inverse = 1.f / static_cast<float>(output_scale);
    const int8_t zero = static_cast<int8_t>(output_zero_point);
    for (int64_t i = 0; i < 256; ++i) {
        const int8_t code = static_cast<int8_t>(i - 128);
        const float value = static_cast<float>(
            (static_cast<double>(code) - input_zero_point) * input_scale);
        const float rounded = std::nearbyintf(value * inverse) +
            static_cast<float>(output_zero_point);
        int8_t entry = static_cast<int8_t>(std::clamp(
            static_cast<int64_t>(rounded), int64_t(-128), int64_t(127)));
        if (relu) entry = std::max(entry, zero);
        table[i] = entry;
    }
}

void cat_rows_impl(const int8_t* input, int8_t* output, int64_t rows,
        int64_t chunk, int64_t width, int64_t offset, double input_scale,
        int64_t input_zero_point, double output_scale, int64_t output_zero_point,
        bool same_qparams, bool relu) {
    using QV = vec::Vectorized<qint8>;
    const int8_t zero = static_cast<int8_t>(output_zero_point);
    const int64_t vector_end = chunk - chunk % QV::size();
    alignas(64) int8_t table[256];
    fill_cat_code_table(table, input_zero_point, input_scale, output_scale,
                        output_zero_point, relu);
    parallel::parallel_for(0, rows, 1, [&](int64_t first, int64_t last) {
        for (int64_t row = first; row < last; ++row) {
            const int8_t* src = input + row * chunk;
            int8_t* dst = output + row * width + offset;
            if (same_qparams) {
                int64_t col = 0;
                if (relu) {
                    const QV minimum{qint8(zero)};
                    for (; col < vector_end; col += QV::size())
                        QV::loadu(src + col).relu(minimum).store(dst + col);
                }
                if (!relu) {
                    std::memcpy(dst, src, static_cast<size_t>(chunk));
                } else {
                    for (; col < chunk; ++col) dst[col] = std::max(src[col], zero);
                }
                continue;
            }
            for (int64_t column = 0; column < chunk; ++column)
                dst[column] = table[static_cast<int64_t>(src[column]) + 128];
        }
    });
}

}
}

#ifndef CPU_CAPABILITY_AVX512
REGISTER_DISPATCH(quantized_subbyte_pack_stub, &subbyte_pack_impl);
REGISTER_DISPATCH(quantized_subbyte_unpack_stub, &subbyte_unpack_impl);
REGISTER_DISPATCH(quantized_unsigned_pack_stub, &unsigned_pack_impl);
REGISTER_DISPATCH(quantized_recurrent_step_stub, &recurrent_step_impl);
REGISTER_DISPATCH(quantized_dynamic_dot_stub, &dynamic_dot_impl);
REGISTER_DISPATCH(quantized_dynamic_block_stub, &dynamic_block_impl);
REGISTER_DISPATCH(quantized_linear_epilogue_stub, &linear_epilogue_impl);
REGISTER_DISPATCH(quantized_int4_pack_stub, &int4_pack_impl);
REGISTER_DISPATCH(quantized_int4_mm_stub, &int4_mm_impl);
REGISTER_DISPATCH(quantized_batch_norm_stub, &batch_norm_impl);
REGISTER_DISPATCH(quantized_bilinear_stub, &bilinear_impl);
REGISTER_DISPATCH(quantized_clip_stub, &clip_impl);
REGISTER_DISPATCH(quantized_prelu_stub, &prelu_impl);
REGISTER_DISPATCH(quantized_float_prelu_stub, &float_prelu_impl);
REGISTER_DISPATCH(quantized_sigmoid_stub, &word_activation_codes<false>);
REGISTER_DISPATCH(quantized_tanh_stub, &word_activation_codes<true>);
REGISTER_DISPATCH(quantized_moment_stub, &moment_impl);
REGISTER_DISPATCH(quantized_spatial_mean_stub, &spatial_mean_impl);
REGISTER_DISPATCH(quantized_pool_stub, &pool_impl);
REGISTER_DISPATCH(quantized_lookup_stub, &lookup_impl);
REGISTER_DISPATCH(quantized_softmax_stub, &softmax_impl);
REGISTER_DISPATCH(quantized_rowwise_pack_stub, &rowwise_pack_impl);
REGISTER_DISPATCH(quantized_binary_stub, &binary_impl);
REGISTER_DISPATCH(quantized_embedding_stub, &embedding_impl);
REGISTER_DISPATCH(quantized_fp16_linear_stub, &fp16_linear_impl);
REGISTER_DISPATCH(quantized_cat_rows_stub, &cat_rows_impl);
REGISTER_DISPATCH(quantized_normalize_stub, &normalize_impl);
#else
ALSO_REGISTER_AVX512_DISPATCH(quantized_subbyte_pack_stub, &subbyte_pack_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_subbyte_unpack_stub, &subbyte_unpack_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_unsigned_pack_stub, &unsigned_pack_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_recurrent_step_stub, &recurrent_step_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_dynamic_dot_stub, &dynamic_dot_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_dynamic_block_stub, &dynamic_block_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_linear_epilogue_stub, &linear_epilogue_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_int4_pack_stub, &int4_pack_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_int4_mm_stub, &int4_mm_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_batch_norm_stub, &batch_norm_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_bilinear_stub, &bilinear_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_clip_stub, &clip_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_prelu_stub, &prelu_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_float_prelu_stub, &float_prelu_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_sigmoid_stub, &word_activation_codes<false>);
ALSO_REGISTER_AVX512_DISPATCH(quantized_tanh_stub, &word_activation_codes<true>);
ALSO_REGISTER_AVX512_DISPATCH(quantized_moment_stub, &moment_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_spatial_mean_stub, &spatial_mean_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_pool_stub, &pool_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_lookup_stub, &lookup_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_softmax_stub, &softmax_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_rowwise_pack_stub, &rowwise_pack_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_binary_stub, &binary_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_embedding_stub, &embedding_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_fp16_linear_stub, &fp16_linear_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_cat_rows_stub, &cat_rows_impl);
ALSO_REGISTER_AVX512_DISPATCH(quantized_normalize_stub, &normalize_impl);
#endif
}
