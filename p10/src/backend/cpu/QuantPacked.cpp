#include "QuantPacked.h"
#include "Allocator.h"
#include "QuantNative.h"
#include "Dispatcher.h"
#include "Parallel.h"
#include "QuantElementwise.h"
#include "cpu/QuantizedElementwiseKernels.h"
#include <array>
#include <cfenv>
#include "OneDNNContext.h"
#include <map>
#include <cstring>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tensorplay::quant {
namespace {
struct ActivationTable {
    bool valid = false;
    Activation fn{0};
    float scale = 0, inverse_scale = 0;
    int64_t zero_point = 0, output_zero_point = 0;
    DType dtype = DType::QInt8;
    int rounding = 0;
    std::array<uint8_t, 256> codes{};
    std::array<float, 256> wide_codes{};
};

const ActivationTable& activation_table(const Tensor& input,
        float inverse_scale, int64_t output_zero_point, Activation fn) {
    // The finite input code domain admits exact evaluation once per grid.
    // Each calling thread owns a bounded cache; parallel readers share a
    // completed immutable table for the duration of one invocation.
    thread_local std::array<ActivationTable, 16> cache;
    thread_local size_t next = 0;
    const float scale = static_cast<float>(quantized::q_scale(input));
    const int64_t zp = quantized::q_zero_point(input);
    const int rounding = std::fegetround();
    for (auto& entry : cache) {
        if (entry.valid && entry.fn == fn && entry.scale == scale &&
            entry.inverse_scale == inverse_scale && entry.zero_point == zp &&
            entry.output_zero_point == output_zero_point && entry.dtype == input.dtype() &&
            entry.rounding == rounding) return entry;
    }
    auto& entry = cache[next++ % cache.size()];
    entry.valid = true; entry.fn = fn; entry.scale = scale;
    entry.inverse_scale = inverse_scale; entry.zero_point = zp;
    entry.output_zero_point = output_zero_point; entry.dtype = input.dtype();
    entry.rounding = rounding;
    for (int code = 0; code < 256; ++code) {
        const int value = input.dtype() == DType::QInt8 ? static_cast<int8_t>(code) : code;
        const float y = fn(static_cast<float>(value - zp) * scale);
        entry.codes[code] = input.dtype() == DType::QInt8
            ? static_cast<uint8_t>(encode<int8_t>(y, inverse_scale, output_zero_point))
            : encode<uint8_t>(y, inverse_scale, output_zero_point);
        entry.wide_codes[code] = entry.codes[code];
    }
    return entry;
}
}

Tensor activation_cpu(const Tensor& input, double scale, int64_t zp, Activation fn) {
    auto grid = make_per_tensor_affine_quantizer(scale, zp, input.dtype());
    const float input_scale = static_cast<float>(quantized::q_scale(input));
    const int64_t input_zp = quantized::q_zero_point(input);
    const float inverse_scale = 1.f / static_cast<float>(scale);
    const auto format = quant::activation_format(input);
    const Tensor x = input.contiguous(static_cast<int64_t>(format));
    Tensor out = quant::activation_output(input, format);
    if (fn.op == 7 && scale == quantized::q_scale(input) && zp == input_zp) {
        auto clip = [&]<class T>() {
            const int64_t lo = encode<T>(fn.slope, inverse_scale, zp);
            const int64_t hi = encode<T>(fn.alpha, inverse_scale, zp);
            const auto* src = x.data_ptr<T>();
            auto* dst = out.data_ptr<T>();
            parallel::parallel_for(0, input.numel(), 32768, [&](int64_t begin, int64_t end) {
                cpu::quantized_clip_stub(DeviceType::CPU, src + begin, dst + begin,
                                         end - begin, input.dtype(), lo, hi);
            });
        };
        switch (input.dtype()) {
            case DType::QInt8: clip.template operator()<int8_t>(); break;
            case DType::QUInt8: clip.template operator()<uint8_t>(); break;
            case DType::QInt32: clip.template operator()<int32_t>(); break;
            default: TP_THROW(TypeError, "Clipping requires quantized integer input");
        }
    } else if (input.dtype() == DType::QInt8 || input.dtype() == DType::QUInt8) {
        const auto& cached = activation_table(input, inverse_scale, zp, fn);
        const auto* src = static_cast<const uint8_t*>(x.data_ptr());
        auto* dst = static_cast<uint8_t*>(out.data_ptr());
        parallel::parallel_for(0, input.numel(), 32768, [&](int64_t begin, int64_t end) {
            cpu::quantized_lookup_stub(DeviceType::CPU, src + begin, dst + begin,
                                        end - begin, cached.wide_codes.data());
        });
    } else if (input.dtype() == DType::QInt32) {
        const auto* src = x.data_ptr<int32_t>();
        auto* dst = out.data_ptr<int32_t>();
        parallel::parallel_for(0, input.numel(), 32768, [&](int64_t begin, int64_t end) {
            if (fn.op == 4 || fn.op == 5) {
                if (fn.op == 4)
                    cpu::quantized_sigmoid_stub(DeviceType::CPU, src + begin, dst + begin,
                        end - begin, input_scale, input_zp, scale, zp, input.impl()->is_contiguous_in(format));
                else
                    cpu::quantized_tanh_stub(DeviceType::CPU, src + begin, dst + begin,
                        end - begin, input_scale, input_zp, scale, zp, input.impl()->is_contiguous_in(format));
                return;
            }
            for (int64_t i = begin; i < end; ++i)
                dst[i] = encode<int32_t>(fn(static_cast<float>(static_cast<int64_t>(src[i]) - input_zp) * input_scale), inverse_scale, zp);
        });
    } else TP_THROW(TypeError, "Activation requires quantized integer input");
    out.impl()->set_quantizer(std::move(grid));
    return out;
}

Tensor rectify_cpu(const Tensor& input, bool clamp_six) {
    const double scale = quantized::q_scale(input);
    const int64_t zp = quantized::q_zero_point(input);
    const auto format = quant::activation_format(input);
    const Tensor x = input.contiguous(static_cast<int64_t>(format));
    Tensor out = quant::activation_output(input, format);
    auto apply = [&]<class T>() {
        const T hi = clamp_six ? encode<T>(6.f, 1.f / static_cast<float>(scale), zp) : std::numeric_limits<T>::max();
        const auto* src = x.data_ptr<T>(); auto* dst = out.data_ptr<T>();
        parallel::parallel_for(0, input.numel(), 32768, [&](int64_t begin, int64_t end) {
            cpu::quantized_clip_stub(DeviceType::CPU, src + begin, dst + begin,
                                      end - begin, input.dtype(), zp, hi);
        });
    };
    switch (input.dtype()) {
        case DType::QInt8: apply.template operator()<int8_t>(); break;
        case DType::QUInt8: apply.template operator()<uint8_t>(); break;
        case DType::QInt32: apply.template operator()<int32_t>(); break;
        default: TP_THROW(TypeError, "Rectification requires quantized integer input");
    }
    out.impl()->set_quantizer(input.impl()->quantizer());
    return out;
}
Tensor relu_cpu(const Tensor& input) { return rectify_cpu(input, false); }
Tensor relu6_cpu(const Tensor& input) { return rectify_cpu(input, true); }
} // namespace tensorplay::quant

namespace tensorplay::cpu {
DEFINE_DISPATCH(quantized_subbyte_pack_stub);
DEFINE_DISPATCH(quantized_subbyte_unpack_stub);
DEFINE_DISPATCH(quantized_unsigned_pack_stub);
DEFINE_DISPATCH(quantized_spatial_mean_stub);
DEFINE_DISPATCH(quantized_dynamic_dot_stub);
DEFINE_DISPATCH(quantized_dynamic_block_stub);
DEFINE_DISPATCH(quantized_linear_epilogue_stub);
DEFINE_DISPATCH(quantized_recurrent_step_stub);
DEFINE_DISPATCH(quantized_int4_pack_stub);
DEFINE_DISPATCH(quantized_int4_mm_stub);
DEFINE_DISPATCH(quantized_batch_norm_stub);
DEFINE_DISPATCH(quantized_bilinear_stub);
DEFINE_DISPATCH(quantized_clip_stub);
DEFINE_DISPATCH(quantized_prelu_stub);
DEFINE_DISPATCH(quantized_float_prelu_stub);
DEFINE_DISPATCH(quantized_sigmoid_stub);
DEFINE_DISPATCH(quantized_tanh_stub);
DEFINE_DISPATCH(quantized_moment_stub);
DEFINE_DISPATCH(quantized_pool_stub);
DEFINE_DISPATCH(quantized_lookup_stub);
DEFINE_DISPATCH(quantized_softmax_stub);
DEFINE_DISPATCH(quantized_rowwise_pack_stub);
DEFINE_DISPATCH(quantized_cat_rows_stub);
DEFINE_DISPATCH(quantized_normalize_stub);
DEFINE_DISPATCH(quantized_binary_stub);
DEFINE_DISPATCH(quantized_embedding_stub);
DEFINE_DISPATCH(quantized_fp16_linear_stub);
namespace {

template<class X>
int64_t dot_scalar(const X* x, const int8_t* w, int64_t K) {
    int64_t sum = 0;
    for (int64_t k = 0; k < K; ++k) sum += static_cast<int64_t>(x[k]) * w[k];
    return sum;
}

#ifdef USE_ONEDNN
struct IntegerProduct {
    dnnl::memory::desc src, weight, dst,logical_weight;
    dnnl::matmul product;
    dnnl::reorder weight_reorder;
    bool need_weight_reorder = true;
    dnnl::memory weight_memory;
    Tensor weight_source;
    uint32_t weight_version=0;
    dnnl::memory::desc scratch_desc;
    std::vector<uint8_t> scratch;
    IntegerProduct(const std::array<int64_t, 6>& key) {
        using DT = dnnl::memory::data_type;
        auto& eng = OneDNNContext::get_engine();
        src = dnnl::memory::desc({key[0], key[2]}, key[4] ? DT::u8 : DT::s8, {key[2], 1});
        logical_weight = dnnl::memory::desc({key[2], key[1]}, DT::s8, {1, key[3]});
        weight = dnnl::memory::desc({key[2], key[1]}, DT::s8,dnnl::memory::format_tag::any);
        dst = dnnl::memory::desc({key[0], key[1]}, DT::s32, {key[1], 1});
        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        const auto desc = dnnl::matmul::primitive_desc(eng, src, weight, dst, attr);
        product = dnnl::matmul(desc);
        weight=desc.weights_desc();
        weight_memory=dnnl::memory(weight,eng);
        need_weight_reorder = (weight != logical_weight);
        if (need_weight_reorder) {
            weight_reorder = dnnl::reorder(
                dnnl::reorder::primitive_desc(eng, logical_weight, eng, weight));
        }
        scratch_desc = desc.scratchpad_desc();
        scratch.resize(scratch_desc.get_size());
    }
};

template<class X>
bool linear_integer_product(const X* x, const Tensor& packed, const int64_t* offsets,
        const float* scales, const int64_t* zps, const float* bias,
        const quant::PackedGeometry& g, Tensor& out, double xs, int64_t xz,
        double ys, int64_t yz, bool relu, bool output_float) {
    // The raw product fits signed 32-bit storage for this K bound. Affine
    // corrections widen to 64 bits, including arbitrary weight zero points.
    if (!OneDNNContext::is_enabled() || !g.linear || g.K == 0 || g.K > 65536 ||
        g.rows < 8 || g.rows * g.outputs * g.K < 1048576) return false;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!__builtin_cpu_supports("avxvnni") && !__builtin_cpu_supports("avx512vnni")) return false;
#endif
    thread_local std::map<std::array<int64_t, 6>, std::unique_ptr<IntegerProduct>> cache;
    const std::array<int64_t, 6> key{g.rows, g.outputs, g.K, g.padded_K,
        std::is_same_v<X, uint8_t>, parallel::get_num_threads()};
    auto it = cache.find(key);
    if (it == cache.end()) {
        if (cache.size() >= 32) cache.clear();
        try { it = cache.emplace(key, std::make_unique<IntegerProduct>(key)).first; }
        catch (const dnnl::error&) { return false; }
    }
    auto& kernel = *it->second;
    Tensor acc = Tensor::empty({g.rows, g.outputs}, DType::Int32, out.device());
    auto& engine = OneDNNContext::get_engine();
    auto& stream = OneDNNContext::get_stream();
    const bool cacheable=packed.impl()->version_counter().is_enabled();
    const uint32_t version=cacheable ? packed._version() : 0;
    dnnl::memory weight_arg = kernel.weight_memory;
    if (!kernel.need_weight_reorder) {
        weight_arg = dnnl::memory(kernel.logical_weight, engine,
                                  const_cast<int8_t*>(packed.data_ptr<int8_t>()));
    } else if (!cacheable || !kernel.weight_source.defined() || kernel.weight_source.impl()!=packed.impl()
        || kernel.weight_version!=version) {
        auto original=dnnl::memory(kernel.logical_weight,engine,const_cast<int8_t*>(packed.data_ptr<int8_t>()));
        kernel.weight_reorder.execute(stream,original,kernel.weight_memory);
        kernel.weight_source=packed;
        kernel.weight_version=version;
    }
    kernel.product.execute(stream, {
        {DNNL_ARG_SRC, dnnl::memory(kernel.src, engine, const_cast<X*>(x))},
        {DNNL_ARG_WEIGHTS, weight_arg},
        {DNNL_ARG_DST, dnnl::memory(kernel.dst, engine, acc.data_ptr())},
        {DNNL_ARG_SCRATCHPAD, dnnl::memory(kernel.scratch_desc, engine, kernel.scratch.data())}});
    stream.wait();
    const auto* raw = acc.data_ptr<int32_t>();
    parallel::parallel_for(0, g.rows, 8, [&](int64_t begin, int64_t end) {
        for (int64_t row = begin; row < end; ++row) {
            int64_t sum = 0;
            for (int64_t k = 0; k < g.K; ++k) sum += x[row * g.K + k];
            const int64_t index = row * g.outputs;
            void* destination = output_float
                ? static_cast<void*>(out.data_ptr<float>() + index)
                : static_cast<void*>(out.data_ptr<X>() + index);
            quantized_linear_epilogue_stub(DeviceType::CPU, raw + index, offsets, scales, zps,
                bias, destination, std::is_same_v<X, uint8_t> ? DType::QUInt8 : DType::QInt8,
                g.outputs, sum, g.K, xz, xs, ys, yz, relu, output_float,
                g.activation, g.negative_slope);
        }
    });
    return true;
}

struct PackedConvOneDNN {
    dnnl::memory::desc user_src_md, expected_src_md;
    dnnl::memory::desc logical_weight_md, expected_weight_md;
    dnnl::memory::desc user_dst_md, expected_dst_md;
    dnnl::memory::desc bias_md;
    dnnl::memory::desc scratch_desc;
    dnnl::convolution_forward conv;
    dnnl::reorder weight_reorder, src_reorder, dst_reorder;
    bool need_weight_reorder = true;
    bool need_src_reorder = false;
    bool need_dst_reorder = false;
    bool has_bias = false;
    bool per_channel = false;
    bool has_src_zp = false;
    bool has_dst_zp = false;
    dnnl::memory weight_memory;
    Tensor weight_source;
    uint32_t weight_version = 0;
    std::vector<uint8_t> src_buf;
    std::vector<uint8_t> dst_buf;
    std::vector<uint8_t> scratch;
    float sc_src_val = 1.0f;
    float sc_dst_val = 1.0f;
    int32_t zp_src_val = 0;
    int32_t zp_dst_val = 0;
    dnnl::memory user_src_mem;
    dnnl::memory src_mem;
    dnnl::memory user_dst_mem;
    dnnl::memory dst_mem;
    dnnl::memory sc_src_mem;
    dnnl::memory sc_wei_mem;
    dnnl::memory sc_dst_mem;
    dnnl::memory zp_src_mem;
    dnnl::memory zp_dst_mem;
    dnnl::memory bias_mem;
    dnnl::memory scratch_mem;
    std::unordered_map<int, dnnl::memory> conv_args;

    PackedConvOneDNN(const std::array<int64_t, 22>& key) {
        using DT = dnnl::memory::data_type;
        using Tag = dnnl::memory::format_tag;
        auto& eng = OneDNNContext::get_engine();
        const int64_t N = key[0], IC = key[1], IH = key[2], IW = key[3];
        const int64_t OC = key[4], KH = key[5], KW = key[6];
        const int64_t sH = key[7], sW = key[8];
        const int64_t pH = key[9], pW = key[10];
        const int64_t dH = key[11], dW = key[12];
        const int64_t groups = key[13];
        has_bias = key[14] != 0;
        const DT x_dt = key[15] ? DT::u8 : DT::s8;
        const bool relu = key[16] != 0;
        per_channel = key[17] != 0;
        const int64_t padded_K = key[18];
        has_src_zp = key[20] != 0;
        has_dst_zp = key[21] != 0;

        const int64_t OH = (IH + 2 * pH - dH * (KH - 1) - 1) / sH + 1;
        const int64_t OW = (IW + 2 * pW - dW * (KW - 1) - 1) / sW + 1;

        dnnl::memory::dims src_dims = {N, IC, IH, IW};
        dnnl::memory::dims dst_dims = {N, OC, OH, OW};
        dnnl::memory::dims wei_dims = groups > 1
            ? dnnl::memory::dims{groups, OC / groups, IC / groups, KH, KW}
            : dnnl::memory::dims{OC, IC, KH, KW};

        user_src_md = dnnl::memory::desc(src_dims, x_dt, Tag::nchw);
        user_dst_md = dnnl::memory::desc(dst_dims, x_dt, Tag::nchw);
        if (groups > 1) {
            logical_weight_md = dnnl::memory::desc(
                wei_dims, DT::s8,
                {(OC / groups) * padded_K, padded_K, KH * KW, KW, 1});
        } else {
            logical_weight_md = dnnl::memory::desc(
                wei_dims, DT::s8, {padded_K, KH * KW, KW, 1});
        }

        dnnl::memory::desc any_src(src_dims, x_dt, Tag::any);
        dnnl::memory::desc any_wei(wei_dims, DT::s8, Tag::any);
        dnnl::memory::desc any_dst(dst_dims, x_dt, Tag::any);
        if (has_bias) {
            bias_md = dnnl::memory::desc({OC}, DT::f32, Tag::x);
        }

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        attr.set_scales_mask(DNNL_ARG_SRC, 0);
        attr.set_scales_mask(DNNL_ARG_WEIGHTS,
                             per_channel ? (groups > 1 ? 3 : 1) : 0);
        attr.set_scales_mask(DNNL_ARG_DST, 0);
        if (has_src_zp) attr.set_zero_points_mask(DNNL_ARG_SRC, 0);
        if (has_dst_zp) attr.set_zero_points_mask(DNNL_ARG_DST, 0);
        if (relu) {
            dnnl::post_ops ops;
            ops.append_eltwise(dnnl::algorithm::eltwise_relu, 0.f, 0.f);
            attr.set_post_ops(ops);
        }

        auto pd = dnnl::convolution_forward::primitive_desc(
            eng, dnnl::prop_kind::forward_inference,
            dnnl::algorithm::convolution_direct,
            any_src, any_wei, bias_md, any_dst,
            {sH, sW}, {dH - 1, dW - 1}, {pH, pW}, {pH, pW}, attr);
        conv = dnnl::convolution_forward(pd);

        expected_src_md = pd.src_desc();
        expected_weight_md = pd.weights_desc();
        expected_dst_md = pd.dst_desc();
        weight_memory = dnnl::memory(expected_weight_md, eng);
        need_weight_reorder = (expected_weight_md != logical_weight_md);
        if (need_weight_reorder) {
            weight_reorder = dnnl::reorder(
                dnnl::reorder::primitive_desc(eng, logical_weight_md, eng, expected_weight_md));
        }

        need_src_reorder = (expected_src_md != user_src_md);
        if (need_src_reorder) {
            src_buf.resize(expected_src_md.get_size());
            src_reorder = dnnl::reorder(
                dnnl::reorder::primitive_desc(eng, user_src_md, eng, expected_src_md));
        }
        need_dst_reorder = (expected_dst_md != user_dst_md);
        if (need_dst_reorder) {
            dst_buf.resize(expected_dst_md.get_size());
            dst_reorder = dnnl::reorder(
                dnnl::reorder::primitive_desc(eng, expected_dst_md, eng, user_dst_md));
        }
        scratch_desc = pd.scratchpad_desc();
        scratch.resize(scratch_desc.get_size());

        user_src_mem = dnnl::memory(user_src_md, eng, nullptr);
        src_mem = need_src_reorder
            ? dnnl::memory(expected_src_md, eng, src_buf.data())
            : user_src_mem;
        user_dst_mem = dnnl::memory(user_dst_md, eng, nullptr);
        dst_mem = need_dst_reorder
            ? dnnl::memory(expected_dst_md, eng, dst_buf.data())
            : user_dst_mem;
        sc_src_mem = dnnl::memory({{1}, DT::f32, {1}}, eng, &sc_src_val);
        sc_wei_mem = dnnl::memory({{per_channel ? OC : 1}, DT::f32, {1}}, eng, nullptr);
        sc_dst_mem = dnnl::memory({{1}, DT::f32, {1}}, eng, &sc_dst_val);
        conv_args.reserve(10);
        conv_args.emplace(DNNL_ARG_SRC, src_mem);
        conv_args.emplace(DNNL_ARG_WEIGHTS, weight_memory);
        conv_args.emplace(DNNL_ARG_DST, dst_mem);
        conv_args.emplace(DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, sc_src_mem);
        conv_args.emplace(DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, sc_wei_mem);
        conv_args.emplace(DNNL_ARG_ATTR_SCALES | DNNL_ARG_DST, sc_dst_mem);
        if (has_src_zp) {
            zp_src_mem = dnnl::memory({{1}, DT::s32, {1}}, eng, &zp_src_val);
            conv_args.emplace(DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_SRC, zp_src_mem);
        }
        if (has_dst_zp) {
            zp_dst_mem = dnnl::memory({{1}, DT::s32, {1}}, eng, &zp_dst_val);
            conv_args.emplace(DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_DST, zp_dst_mem);
        }
        if (has_bias) {
            bias_mem = dnnl::memory(bias_md, eng, nullptr);
            conv_args.emplace(DNNL_ARG_BIAS, bias_mem);
        }
        if (!scratch.empty()) {
            scratch_mem = dnnl::memory(scratch_desc, eng, scratch.data());
            conv_args.emplace(DNNL_ARG_SCRATCHPAD, scratch_mem);
        }
    }
};

template<class X>
bool conv2d_onednn_packed(const X* x, const Tensor& packed,
        const float* scales, const int64_t* zps, const float* bias,
        const quant::PackedGeometry& g, Tensor& out, double xs, int64_t xz,
        double ys, int64_t yz, bool relu, bool output_float) {
    if (!OneDNNContext::is_enabled() || g.linear || (g.rank != 1 && g.rank != 2) ||
        output_float || g.activation != 0 || g.residual != nullptr ||
        g.rows <= 0 || g.outputs <= 0 || g.K <= 0 ||
        std::fegetround() != FE_TONEAREST) {
        return false;
    }
    for (int64_t n = 0; n < g.outputs; ++n) {
        if (zps[n] != 0) return false;
    }
    bool per_channel = false;
    for (int64_t n = 1; n < g.outputs; ++n) {
        if (scales[n] != scales[0]) { per_channel = true; break; }
    }
    const int64_t batch = g.rows / g.spatial;
    const bool is_1d = (g.rank == 1);
    const int64_t ih = is_1d ? 1 : g.in[0];
    const int64_t iw = is_1d ? g.in[0] : g.in[1];
    const int64_t kh = is_1d ? 1 : g.kernel[0];
    const int64_t kw = is_1d ? g.kernel[0] : g.kernel[1];
    const int64_t sh = is_1d ? 1 : g.stride[0];
    const int64_t sw = is_1d ? g.stride[0] : g.stride[1];
    const int64_t ph = is_1d ? 0 : g.padding[0];
    const int64_t pw = is_1d ? g.padding[0] : g.padding[1];
    const int64_t dh = is_1d ? 1 : g.dilation[0];
    const int64_t dw = is_1d ? g.dilation[0] : g.dilation[1];
    const std::array<int64_t, 22> key{
        batch, g.channels, ih, iw, g.outputs,
        kh, kw, sh, sw, ph, pw, dh, dw,
        g.groups, bias ? 1 : 0, std::is_same_v<X, uint8_t> ? 1 : 0,
        relu ? 1 : 0, per_channel ? 1 : 0, g.padded_K,
        parallel::get_num_threads(),
        xz != 0 ? 1 : 0, yz != 0 ? 1 : 0
    };
    thread_local std::map<std::array<int64_t, 22>, std::unique_ptr<PackedConvOneDNN>> cache;
    thread_local std::array<int64_t, 22> last_key{};
    thread_local PackedConvOneDNN* last_kernel = nullptr;
    PackedConvOneDNN* kptr = nullptr;
    if (last_kernel != nullptr && last_key == key) {
        kptr = last_kernel;
    } else {
        auto it = cache.find(key);
        if (it == cache.end()) {
            if (cache.size() >= 32) {
                cache.clear();
                last_kernel = nullptr;
            }
            try {
                it = cache.emplace(key, std::make_unique<PackedConvOneDNN>(key)).first;
            } catch (const dnnl::error&) {
                return false;
            }
        }
        kptr = it->second.get();
        last_key = key;
        last_kernel = kptr;
    }
    auto& kernel = *kptr;
    auto& eng = OneDNNContext::get_engine();
    auto& stream = OneDNNContext::get_stream();

    const bool cacheable = packed.impl()->version_counter().is_enabled();
    const uint32_t version = cacheable ? packed._version() : 0;
    if (!kernel.need_weight_reorder) {
        auto w_mem = dnnl::memory(
            kernel.logical_weight_md, eng,
            const_cast<int8_t*>(packed.data_ptr<int8_t>()));
        kernel.conv_args[DNNL_ARG_WEIGHTS] = w_mem;
    } else if (!cacheable || !kernel.weight_source.defined() ||
        kernel.weight_source.impl() != packed.impl() ||
        kernel.weight_version != version) {
        auto original = dnnl::memory(
            kernel.logical_weight_md, eng,
            const_cast<int8_t*>(packed.data_ptr<int8_t>()));
        kernel.weight_reorder.execute(stream, original, kernel.weight_memory);
        kernel.weight_source = packed;
        kernel.weight_version = version;
    }

    kernel.user_src_mem.set_data_handle(const_cast<X*>(x));
    if (kernel.need_src_reorder) {
        kernel.src_reorder.execute(stream, kernel.user_src_mem, kernel.src_mem);
    }
    kernel.user_dst_mem.set_data_handle(out.data_ptr<X>());

    kernel.sc_src_val = static_cast<float>(xs);
    kernel.sc_dst_val = static_cast<float>(ys);
    kernel.sc_wei_mem.set_data_handle(const_cast<float*>(scales));
    if (kernel.has_src_zp) kernel.zp_src_val = static_cast<int32_t>(xz);
    if (kernel.has_dst_zp) kernel.zp_dst_val = static_cast<int32_t>(yz);
    if (kernel.has_bias) kernel.bias_mem.set_data_handle(const_cast<float*>(bias));

    kernel.conv.execute(stream, kernel.conv_args);
    if (kernel.need_dst_reorder) {
        kernel.dst_reorder.execute(stream, kernel.dst_mem, kernel.user_dst_mem);
    }
    stream.wait();
    return true;
}
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
template<class X>
__attribute__((target("avx2")))
int64_t dot_avx2(const X* x, const int8_t* w, int64_t K) {
    int64_t sum = 0, k = 0;
    alignas(32) int32_t lanes[8];
    while (k + 16 <= K) {
        const int64_t stop = std::min(k + 4096, K - K % 16);
        __m256i accum = _mm256_setzero_si256();
        for (; k < stop; k += 16) {
            const __m128i xb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + k));
            const __m128i wb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + k));
            const __m256i xv = std::is_same_v<X, uint8_t> ? _mm256_cvtepu8_epi16(xb) : _mm256_cvtepi8_epi16(xb);
            const __m256i wv = _mm256_cvtepi8_epi16(wb);
            accum = _mm256_add_epi32(accum, _mm256_madd_epi16(xv, wv));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), accum);
        for (int i = 0; i < 8; ++i) sum += lanes[i];
    }
    return sum + dot_scalar(x + k, w + k, K - k);
}

template<class X, int Rows>
__attribute__((target("avx2"), noinline))
void block_avx2(const X* x, const int8_t* w, int64_t K, int64_t padded_K,
                int64_t columns, int64_t (&totals)[Rows][4]) {
    int64_t k = 0;
    for (int r = 0; r < Rows; ++r) for (int c = 0; c < 4; ++c) totals[r][c] = 0;
    while (k + 16 <= K) {
        const int64_t stop = std::min(k + 8192, K - K % 16);
        __m256i accum[Rows][4];
        for (int r = 0; r < Rows; ++r)
            for (int c = 0; c < 4; ++c)
                accum[r][c] = _mm256_setzero_si256();
        for (; k < stop; k += 16) {
            __m256i wv[4];
            #pragma GCC unroll 4
            for (int c = 0; c < 4; ++c) {
                if (c < columns) {
                    const __m128i wb = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(w + c * padded_K + k));
                    wv[c] = _mm256_cvtepi8_epi16(wb);
                } else {
                    wv[c] = _mm256_setzero_si256();
                }
            }
            for (int r = 0; r < Rows; ++r) {
                const __m128i xb = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(x + r * K + k));
                const __m256i xv = std::is_same_v<X, uint8_t>
                    ? _mm256_cvtepu8_epi16(xb) : _mm256_cvtepi8_epi16(xb);
                #pragma GCC unroll 4
                for (int c = 0; c < 4; ++c) {
                    accum[r][c] = _mm256_add_epi32(
                        accum[r][c], _mm256_madd_epi16(xv, wv[c]));
                }
            }
        }
        alignas(32) int32_t lanes[8];
        for (int r = 0; r < Rows; ++r) {
            for (int c = 0; c < columns; ++c) {
                _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), accum[r][c]);
                for (int lane = 0; lane < 8; ++lane) totals[r][c] += lanes[lane];
            }
        }
    }
    for (; k < K; ++k)
        for (int r = 0; r < Rows; ++r)
            for (int c = 0; c < columns; ++c)
                totals[r][c] += static_cast<int64_t>(x[r * K + k]) * w[c * padded_K + k];
}

#if !defined(TP_NO_AVXVNNI_ASM)
template<class X, int Rows>
__attribute__((target("avx2,avxvnni")))
void block_vnni(const X* x, const int8_t* w, int64_t K, int64_t padded_K,
                int64_t columns, int64_t (&totals)[Rows][4]) {
    int64_t k = 0;
    for (int r = 0; r < Rows; ++r) for (int c = 0; c < 4; ++c) totals[r][c] = 0;
    // Each lane accumulates at most 4096 products of unsigned and signed
    // bytes before widening, including the extrema of both storage ranges.
    while (k + 32 <= K) {
        const int64_t stop = std::min(k + 16384, K - K % 32);
        __m256i accum[Rows][4];
        for (int r = 0; r < Rows; ++r) for (int c = 0; c < 4; ++c) accum[r][c] = _mm256_setzero_si256();
        for (; k < stop; k += 32) {
            __m256i weights[4];
            #pragma GCC unroll 4
            for (int c = 0; c < 4; ++c)
                weights[c] = c < columns ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + c * padded_K + k)) : _mm256_setzero_si256();
            for (int r = 0; r < Rows; ++r) {
                __m256i values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + r * K + k));
                if constexpr (std::is_same_v<X, int8_t>) values = _mm256_xor_si256(values, _mm256_set1_epi8(-128));
                #pragma GCC unroll 4
                for (int c = 0; c < 4; ++c)
                    accum[r][c] = _mm256_dpbusd_epi32(accum[r][c], values, weights[c]);
            }
        }
        alignas(32) int32_t lanes[8];
        for (int r = 0; r < Rows; ++r) for (int c = 0; c < columns; ++c) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), accum[r][c]);
            for (int lane = 0; lane < 8; ++lane) totals[r][c] += lanes[lane];
        }
    }
    if (k + 16 <= K) {
        __m128i accum16[Rows][4];
        for (int r = 0; r < Rows; ++r)
            for (int c = 0; c < 4; ++c)
                accum16[r][c] = _mm_setzero_si128();
        __m128i weights16[4];
        #pragma GCC unroll 4
        for (int c = 0; c < 4; ++c)
            weights16[c] = c < columns
                ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + c * padded_K + k))
                : _mm_setzero_si128();
        for (int r = 0; r < Rows; ++r) {
            __m128i values16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + r * K + k));
            if constexpr (std::is_same_v<X, int8_t>) values16 = _mm_xor_si128(values16, _mm_set1_epi8(-128));
            #pragma GCC unroll 4
            for (int c = 0; c < 4; ++c)
                accum16[r][c] = _mm_dpbusd_epi32(accum16[r][c], values16, weights16[c]);
        }
        alignas(16) int32_t lanes16[4];
        for (int r = 0; r < Rows; ++r) for (int c = 0; c < columns; ++c) {
            _mm_store_si128(reinterpret_cast<__m128i*>(lanes16), accum16[r][c]);
            totals[r][c] += static_cast<int64_t>(lanes16[0]) + lanes16[1] + lanes16[2] + lanes16[3];
        }
        k += 16;
    }
    for (; k < K; ++k) for (int r = 0; r < Rows; ++r) for (int c = 0; c < columns; ++c) {
        const int value = static_cast<int>(x[r * K + k]) + (std::is_same_v<X, int8_t> ? 128 : 0);
        totals[r][c] += static_cast<int64_t>(value) * w[c * padded_K + k];
    }
}
#endif  // !defined(TP_NO_AVXVNNI_ASM)

// Fused AVX-512 VNNI 4x4 microkernel + vectorized 4-column epilogue for
// quantized linear. Processes 64 bytes per vpdpbusd instruction with 16 zmm
// accumulators in registers, reduces 4 columns in-register without stack
// spills when K <= 65000, and vectorizes the double-precision affine epilogue.
template<class X, bool OutputFloat>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni"), noinline))
void linear_rows_avx512_vnni(
        const X* __restrict x, const int8_t* __restrict w, const int64_t* __restrict offsets,
        const float* __restrict scales, const int64_t* __restrict zps, const float* __restrict bias,
        const quant::PackedGeometry& g,
        float* __restrict dst_float, X* __restrict dst_codes,
        int64_t row_begin, int64_t row_end,
        double xs, int64_t xz, double inv_ys, int64_t yz,
        bool relu, bool all_wz_zero, bool fast_round) {
    constexpr int64_t shift = std::is_same_v<X, int8_t> ? 128 : 0;
    constexpr double lo = std::is_same_v<X, uint8_t> ? 0.0 : -128.0;
    constexpr double hi = lo + 255.0;
    const int64_t K = g.K;
    const int64_t padded_K = g.padded_K;
    const int64_t N = g.outputs;
    const __m512i sign_flip = _mm512_set1_epi8(-128);
    const __m256i sign_flip256 = _mm256_set1_epi8(-128);
    const __m128i sign_flip128 = _mm_set1_epi8(-128);

    // For K <= 65000, every raw uint8*int8 dot product fits strictly inside
    // int32 (65000 * 255 * 128 = 2.1216e9 < INT32_MAX), enabling pure
    // in-register horizontal reduction and vectorized 4-column epilogue.
    if (K <= 65000) {
        const bool vec_epilogue = !OutputFloat && all_wz_zero && fast_round &&
                                  g.activation == 0 && g.residual == nullptr &&
                                  xz >= -1000000 && xz <= 1000000 &&
                                  yz >= -1000000 && yz <= 1000000;
        double off_stack[256];
        std::vector<double> off_heap;
        double* off_d = off_stack;
        if (vec_epilogue) {
            if (N > 256) {
                off_heap.resize(static_cast<size_t>(N));
                off_d = off_heap.data();
            }
            const int64_t xz_s = xz + shift;
            for (int64_t col_i = 0; col_i < N; ++col_i) {
                off_d[col_i] = static_cast<double>(xz_s * offsets[col_i]);
            }
        }
        const __m256d v_xs = _mm256_set1_pd(xs);
        const __m256d v_inv_ys = _mm256_set1_pd(inv_ys);
        const __m256d v_yz = _mm256_set1_pd(static_cast<double>(yz));
        const __m256d v_lo = _mm256_set1_pd(lo);
        const __m256d v_hi = _mm256_set1_pd(hi);
        const __m256d v_zero = _mm256_setzero_pd();

        for (int64_t row = row_begin; row < row_end; row += 4) {
            const int64_t rb = std::min<int64_t>(4, row_end - row);
            int64_t rsums[4]{0, 0, 0, 0};
            if (!all_wz_zero) {
                for (int64_t r = 0; r < rb; ++r) {
                    const X* xr = x + (row + r) * K;
                    int64_t s = 0;
                    for (int64_t k = 0; k < K; ++k) s += xr[k];
                    rsums[r] = s;
                }
            }
            for (int64_t n = 0; n < N; n += 4) {
                const int64_t cb = std::min<int64_t>(4, N - n);
                __m512i acc[4][4];
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c)
                        acc[r][c] = _mm512_setzero_si512();
                int64_t k = 0;
                for (; k + 64 <= K; k += 64) {
                    __m512i wv[4];
                    #pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c) {
                        wv[c] = c < cb
                            ? _mm512_loadu_si512(reinterpret_cast<const void*>(w + (n + c) * padded_K + k))
                            : _mm512_setzero_si512();
                    }
                    if (rb == 4) {
                        #pragma GCC unroll 4
                        for (int r = 0; r < 4; ++r) {
                            __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(x + (row + r) * K + k));
                            if constexpr (std::is_same_v<X, int8_t>) xv = _mm512_xor_si512(xv, sign_flip);
                            #pragma GCC unroll 4
                            for (int c = 0; c < 4; ++c)
                                acc[r][c] = _mm512_dpbusd_epi32(acc[r][c], xv, wv[c]);
                        }
                    } else {
                        for (int64_t r = 0; r < rb; ++r) {
                            __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(x + (row + r) * K + k));
                            if constexpr (std::is_same_v<X, int8_t>) xv = _mm512_xor_si512(xv, sign_flip);
                            #pragma GCC unroll 4
                            for (int c = 0; c < 4; ++c)
                                acc[r][c] = _mm512_dpbusd_epi32(acc[r][c], xv, wv[c]);
                        }
                    }
                }
                __m256i a256[4][4];
                for (int64_t r = 0; r < rb; ++r) {
                    #pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c) {
                        a256[r][c] = _mm256_add_epi32(
                            _mm512_castsi512_si256(acc[r][c]),
                            _mm512_extracti64x4_epi64(acc[r][c], 1));
                    }
                }
                if (k + 32 <= K) {
                    __m256i wv[4];
                    #pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                        wv[c] = c < cb ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + (n + c) * padded_K + k)) : _mm256_setzero_si256();
                    for (int64_t r = 0; r < rb; ++r) {
                        __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + (row + r) * K + k));
                        if constexpr (std::is_same_v<X, int8_t>) xv = _mm256_xor_si256(xv, sign_flip256);
                        #pragma GCC unroll 4
                        for (int c = 0; c < 4; ++c)
                            a256[r][c] = _mm256_dpbusd_epi32(a256[r][c], xv, wv[c]);
                    }
                    k += 32;
                }
                __m128i b128[4][4];
                for (int64_t r = 0; r < rb; ++r) {
                    #pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c) {
                        b128[r][c] = _mm_add_epi32(
                            _mm256_castsi256_si128(a256[r][c]),
                            _mm256_extracti128_si256(a256[r][c], 1));
                    }
                }
                if (k + 16 <= K) {
                    __m128i wv[4];
                    #pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                        wv[c] = c < cb ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + (n + c) * padded_K + k)) : _mm_setzero_si128();
                    for (int64_t r = 0; r < rb; ++r) {
                        __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + (row + r) * K + k));
                        if constexpr (std::is_same_v<X, int8_t>) xv = _mm_xor_si128(xv, sign_flip128);
                        #pragma GCC unroll 4
                        for (int c = 0; c < 4; ++c)
                            b128[r][c] = _mm_dpbusd_epi32(b128[r][c], xv, wv[c]);
                    }
                    k += 16;
                }
                __m128i s4[4];
                for (int64_t r = 0; r < rb; ++r) {
                    s4[r] = _mm_hadd_epi32(
                        _mm_hadd_epi32(b128[r][0], b128[r][1]),
                        _mm_hadd_epi32(b128[r][2], b128[r][3]));
                }
                if (__builtin_expect(k < K, 0)) {
                    for (int64_t r = 0; r < rb; ++r) {
                        alignas(16) int32_t tail[4]{0, 0, 0, 0};
                        const X* xr = x + (row + r) * K;
                        for (int64_t kk = k; kk < K; ++kk) {
                            const int32_t xv = static_cast<int32_t>(xr[kk]) + static_cast<int32_t>(shift);
                            for (int64_t c = 0; c < cb; ++c)
                                tail[c] += xv * static_cast<int32_t>(w[(n + c) * padded_K + kk]);
                        }
                        s4[r] = _mm_add_epi32(s4[r], _mm_load_si128(reinterpret_cast<const __m128i*>(tail)));
                    }
                }
                if constexpr (!OutputFloat) {
                    if (vec_epilogue && cb == 4) {
                        const __m256d v_off = _mm256_loadu_pd(off_d + n);
                        const __m256d v_sc = _mm256_cvtps_pd(_mm_loadu_ps(scales + n));
                        const __m256d v_bias = bias ? _mm256_cvtps_pd(_mm_loadu_ps(bias + n)) : v_zero;
                        for (int64_t r = 0; r < rb; ++r) {
                            const __m256d v_acc = _mm256_sub_pd(_mm256_cvtepi32_pd(s4[r]), v_off);
                            __m256d v_val = _mm256_add_pd(_mm256_mul_pd(_mm256_mul_pd(v_acc, v_xs), v_sc), v_bias);
                            if (relu) v_val = _mm256_max_pd(v_val, v_zero);
                            const __m256d v_rnd = _mm256_round_pd(_mm256_mul_pd(v_val, v_inv_ys),
                                                                  _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                            const __m256d v_clamped = _mm256_min_pd(_mm256_max_pd(_mm256_add_pd(v_rnd, v_yz), v_lo), v_hi);
                            const __m128i vi32 = _mm256_cvttpd_epi32(v_clamped);
                            const __m128i vi16 = _mm_packs_epi32(vi32, vi32);
                            const __m128i vi8 = std::is_same_v<X, uint8_t>
                                ? _mm_packus_epi16(vi16, vi16)
                                : _mm_packs_epi16(vi16, vi16);
                            const uint32_t packed4 = static_cast<uint32_t>(_mm_cvtsi128_si32(vi8));
                            std::memcpy(dst_codes + (row + r) * N + n, &packed4, 4);
                        }
                        continue;
                    }
                }
                alignas(16) int32_t dot4[4];
                for (int64_t r = 0; r < rb; ++r) {
                    _mm_store_si128(reinterpret_cast<__m128i*>(dot4), s4[r]);
                    const int64_t idx_base = (row + r) * N + n;
                    const int64_t rsum = rsums[r];
                    for (int64_t c = 0; c < cb; ++c) {
                        const int64_t col_i = n + c;
                        const int64_t acc_val = all_wz_zero
                            ? (static_cast<int64_t>(dot4[c]) - (xz + shift) * offsets[col_i])
                            : (static_cast<int64_t>(dot4[c]) - (xz + shift) * offsets[col_i] - zps[col_i] * rsum + K * xz * zps[col_i]);
                        double value = quant::packed_real_value(acc_val, xs, scales[col_i], bias ? bias[col_i] : 0.f, OutputFloat);
                        if (g.activation != 0 || g.residual != nullptr) value = quant::packed_activation(value, idx_base + c, g);
                        if (relu && value < 0.0) value = 0.0;
                        if constexpr (OutputFloat) {
                            dst_float[idx_base + c] = static_cast<float>(value);
                        } else {
                            double rounded;
                            if (fast_round) {
                                __m128d v = _mm_set_sd(value * inv_ys);
                                rounded = _mm_cvtsd_f64(_mm_round_sd(v, v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                            } else {
                                rounded = std::nearbyint(value * inv_ys);
                            }
                            const double code = rounded + static_cast<double>(yz);
                            const double clamped = code < lo ? lo : (code > hi ? hi : code);
                            dst_codes[idx_base + c] = static_cast<X>(clamped);
                        }
                    }
                }
            }
        }
        return;
    }

    for (int64_t row = row_begin; row < row_end; row += 4) {
        const int64_t rb = std::min<int64_t>(4, row_end - row);
        int64_t rsums[4]{0, 0, 0, 0};
        if (!all_wz_zero) {
            for (int64_t r = 0; r < rb; ++r) {
                const X* xr = x + (row + r) * K;
                int64_t s = 0;
                for (int64_t k = 0; k < K; ++k) s += xr[k];
                rsums[r] = s;
            }
        }
        for (int64_t n = 0; n < N; n += 4) {
            const int64_t cb = std::min<int64_t>(4, N - n);
            int64_t totals[4][4]{};
            int64_t k = 0;
            while (k + 64 <= K) {
                const int64_t stop = std::min(k + 16384, K - (K % 64));
                __m512i acc[4][4];
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c)
                        acc[r][c] = _mm512_setzero_si512();
                for (; k < stop; k += 64) {
                    __m512i wv[4];
                    #pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c) {
                        wv[c] = c < cb
                            ? _mm512_loadu_si512(reinterpret_cast<const void*>(w + (n + c) * padded_K + k))
                            : _mm512_setzero_si512();
                    }
                    if (rb == 4) {
                        #pragma GCC unroll 4
                        for (int r = 0; r < 4; ++r) {
                            __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(x + (row + r) * K + k));
                            if constexpr (std::is_same_v<X, int8_t>) xv = _mm512_xor_si512(xv, sign_flip);
                            #pragma GCC unroll 4
                            for (int c = 0; c < 4; ++c)
                                acc[r][c] = _mm512_dpbusd_epi32(acc[r][c], xv, wv[c]);
                        }
                    } else {
                        for (int64_t r = 0; r < rb; ++r) {
                            __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(x + (row + r) * K + k));
                            if constexpr (std::is_same_v<X, int8_t>) xv = _mm512_xor_si512(xv, sign_flip);
                            #pragma GCC unroll 4
                            for (int c = 0; c < 4; ++c)
                                acc[r][c] = _mm512_dpbusd_epi32(acc[r][c], xv, wv[c]);
                        }
                    }
                }
                alignas(64) int32_t lanes16[16];
                for (int64_t r = 0; r < rb; ++r)
                    for (int64_t c = 0; c < cb; ++c) {
                        _mm512_store_si512(reinterpret_cast<__m512i*>(lanes16), acc[r][c]);
                        int64_t s = 0;
                        #pragma GCC unroll 16
                        for (int l = 0; l < 16; ++l) s += lanes16[l];
                        totals[r][c] += s;
                    }
            }
            if (k + 32 <= K) {
                __m256i wv[4];
                for (int64_t c = 0; c < cb; ++c)
                    wv[c] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + (n + c) * padded_K + k));
                alignas(32) int32_t lanes[8];
                for (int64_t r = 0; r < rb; ++r) {
                    __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + (row + r) * K + k));
                    if constexpr (std::is_same_v<X, int8_t>) xv = _mm256_xor_si256(xv, sign_flip256);
                    for (int64_t c = 0; c < cb; ++c) {
                        __m256i a = _mm256_dpbusd_epi32(_mm256_setzero_si256(), xv, wv[c]);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), a);
                        for (int l = 0; l < 8; ++l) totals[r][c] += lanes[l];
                    }
                }
                k += 32;
            }
            if (k + 16 <= K) {
                __m128i wv[4];
                for (int64_t c = 0; c < cb; ++c)
                    wv[c] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + (n + c) * padded_K + k));
                alignas(16) int32_t lanes[4];
                for (int64_t r = 0; r < rb; ++r) {
                    __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + (row + r) * K + k));
                    if constexpr (std::is_same_v<X, int8_t>) xv = _mm_xor_si128(xv, sign_flip128);
                    for (int64_t c = 0; c < cb; ++c) {
                        __m128i a = _mm_dpbusd_epi32(_mm_setzero_si128(), xv, wv[c]);
                        _mm_store_si128(reinterpret_cast<__m128i*>(lanes), a);
                        totals[r][c] += static_cast<int64_t>(lanes[0]) + lanes[1] + lanes[2] + lanes[3];
                    }
                }
                k += 16;
            }
            for (; k < K; ++k) {
                for (int64_t r = 0; r < rb; ++r) {
                    const int64_t xv = static_cast<int64_t>(x[(row + r) * K + k]) + shift;
                    for (int64_t c = 0; c < cb; ++c)
                        totals[r][c] += xv * w[(n + c) * padded_K + k];
                }
            }
            for (int64_t r = 0; r < rb; ++r) {
                const int64_t idx_base = (row + r) * N + n;
                const int64_t rsum = rsums[r];
                for (int64_t c = 0; c < cb; ++c) {
                    const int64_t col_i = n + c;
                    const int64_t acc_val = all_wz_zero
                        ? (totals[r][c] - (xz + shift) * offsets[col_i])
                        : (totals[r][c] - (xz + shift) * offsets[col_i] - zps[col_i] * rsum + K * xz * zps[col_i]);
                    double value = quant::packed_real_value(acc_val, xs, scales[col_i], bias ? bias[col_i] : 0.f, OutputFloat);
                    if (g.activation != 0 || g.residual != nullptr) value = quant::packed_activation(value, idx_base + c, g);
                    if (relu && value < 0.0) value = 0.0;
                    if constexpr (OutputFloat) {
                        dst_float[idx_base + c] = static_cast<float>(value);
                    } else {
                        double rounded;
                        if (fast_round) {
                            __m128d v = _mm_set_sd(value * inv_ys);
                            rounded = _mm_cvtsd_f64(_mm_round_sd(v, v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                        } else {
                            rounded = std::nearbyint(value * inv_ys);
                        }
                        const double code = rounded + static_cast<double>(yz);
                        const double clamped = code < lo ? lo : (code > hi ? hi : code);
                        dst_codes[idx_base + c] = static_cast<X>(clamped);
                    }
                }
            }
        }
    }
}

#if !defined(TP_NO_AVXVNNI_ASM)
template<class X, bool OutputFloat>
__attribute__((target("avx2,avxvnni"), noinline))
void linear_rows_avx2_vnni(
        const X* __restrict x, const int8_t* __restrict w, const int64_t* __restrict offsets,
        const float* __restrict scales, const int64_t* __restrict zps, const float* __restrict bias,
        const quant::PackedGeometry& g,
        float* __restrict dst_float, X* __restrict dst_codes,
        int64_t row_begin, int64_t row_end,
        double xs, int64_t xz, double inv_ys, int64_t yz,
        bool relu, bool all_wz_zero, bool fast_round) {
    constexpr int64_t shift = std::is_same_v<X, int8_t> ? 128 : 0;
    constexpr double lo = std::is_same_v<X, uint8_t> ? 0.0 : -128.0;
    constexpr double hi = lo + 255.0;
    const int64_t K = g.K;
    const int64_t padded_K = g.padded_K;
    const int64_t N = g.outputs;
    const __m256i sign_flip = _mm256_set1_epi8(-128);
    const __m128i sign_flip128 = _mm_set1_epi8(-128);

    if (K <= 65000) {
        const bool vec_epilogue = !OutputFloat && all_wz_zero && fast_round &&
                                  g.activation == 0 && g.residual == nullptr &&
                                  xz >= -1000000 && xz <= 1000000 &&
                                  yz >= -1000000 && yz <= 1000000;
        double off_stack[256];
        std::vector<double> off_heap;
        double* off_d = off_stack;
        if (vec_epilogue) {
            if (N > 256) {
                off_heap.resize(static_cast<size_t>(N));
                off_d = off_heap.data();
            }
            const int64_t xz_s = xz + shift;
            for (int64_t col_i = 0; col_i < N; ++col_i) {
                off_d[col_i] = static_cast<double>(xz_s * offsets[col_i]);
            }
        }
        const __m256d v_xs = _mm256_set1_pd(xs);
        const __m256d v_inv_ys = _mm256_set1_pd(inv_ys);
        const __m256d v_yz = _mm256_set1_pd(static_cast<double>(yz));
        const __m256d v_lo = _mm256_set1_pd(lo);
        const __m256d v_hi = _mm256_set1_pd(hi);
        const __m256d v_zero = _mm256_setzero_pd();

        for (int64_t row = row_begin; row < row_end; row += 2) {
            const int64_t rb = std::min<int64_t>(2, row_end - row);
            int64_t rsums[2]{0, 0};
            if (!all_wz_zero) {
                for (int64_t r = 0; r < rb; ++r) {
                    const X* xr = x + (row + r) * K;
                    int64_t s = 0;
                    for (int64_t k = 0; k < K; ++k) s += xr[k];
                    rsums[r] = s;
                }
            }
            for (int64_t n = 0; n < N; n += 4) {
                const int64_t cb = std::min<int64_t>(4, N - n);
                __m256i acc[2][4];
                for (int r = 0; r < 2; ++r)
                    for (int c = 0; c < 4; ++c)
                        acc[r][c] = _mm256_setzero_si256();
                int64_t k = 0;
                for (; k + 32 <= K; k += 32) {
                    __m256i wv[4];
                    #pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                        wv[c] = c < cb ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + (n + c) * padded_K + k)) : _mm256_setzero_si256();
                    for (int64_t r = 0; r < rb; ++r) {
                        __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + (row + r) * K + k));
                        if constexpr (std::is_same_v<X, int8_t>) xv = _mm256_xor_si256(xv, sign_flip);
                        #pragma GCC unroll 4
                        for (int c = 0; c < 4; ++c)
                            acc[r][c] = _mm256_dpbusd_epi32(acc[r][c], xv, wv[c]);
                    }
                }
                __m128i b128[2][4];
                for (int64_t r = 0; r < rb; ++r) {
                    #pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c) {
                        b128[r][c] = _mm_add_epi32(
                            _mm256_castsi256_si128(acc[r][c]),
                            _mm256_extracti128_si256(acc[r][c], 1));
                    }
                }
                if (k + 16 <= K) {
                    __m128i wv[4];
                    #pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                        wv[c] = c < cb ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + (n + c) * padded_K + k)) : _mm_setzero_si128();
                    for (int64_t r = 0; r < rb; ++r) {
                        __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + (row + r) * K + k));
                        if constexpr (std::is_same_v<X, int8_t>) xv = _mm_xor_si128(xv, sign_flip128);
                        #pragma GCC unroll 4
                        for (int c = 0; c < 4; ++c)
                            b128[r][c] = _mm_dpbusd_epi32(b128[r][c], xv, wv[c]);
                    }
                    k += 16;
                }
                __m128i s4[2];
                for (int64_t r = 0; r < rb; ++r) {
                    s4[r] = _mm_hadd_epi32(
                        _mm_hadd_epi32(b128[r][0], b128[r][1]),
                        _mm_hadd_epi32(b128[r][2], b128[r][3]));
                }
                if (__builtin_expect(k < K, 0)) {
                    for (int64_t r = 0; r < rb; ++r) {
                        alignas(16) int32_t tail[4]{0, 0, 0, 0};
                        const X* xr = x + (row + r) * K;
                        for (int64_t kk = k; kk < K; ++kk) {
                            const int32_t xv = static_cast<int32_t>(xr[kk]) + static_cast<int32_t>(shift);
                            for (int64_t c = 0; c < cb; ++c)
                                tail[c] += xv * static_cast<int32_t>(w[(n + c) * padded_K + kk]);
                        }
                        s4[r] = _mm_add_epi32(s4[r], _mm_load_si128(reinterpret_cast<const __m128i*>(tail)));
                    }
                }
                if constexpr (!OutputFloat) {
                    if (vec_epilogue && cb == 4) {
                        const __m256d v_off = _mm256_loadu_pd(off_d + n);
                        const __m256d v_sc = _mm256_cvtps_pd(_mm_loadu_ps(scales + n));
                        const __m256d v_bias = bias ? _mm256_cvtps_pd(_mm_loadu_ps(bias + n)) : v_zero;
                        for (int64_t r = 0; r < rb; ++r) {
                            const __m256d v_acc = _mm256_sub_pd(_mm256_cvtepi32_pd(s4[r]), v_off);
                            __m256d v_val = _mm256_add_pd(_mm256_mul_pd(_mm256_mul_pd(v_acc, v_xs), v_sc), v_bias);
                            if (relu) v_val = _mm256_max_pd(v_val, v_zero);
                            const __m256d v_rnd = _mm256_round_pd(_mm256_mul_pd(v_val, v_inv_ys),
                                                                  _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                            const __m256d v_clamped = _mm256_min_pd(_mm256_max_pd(_mm256_add_pd(v_rnd, v_yz), v_lo), v_hi);
                            const __m128i vi32 = _mm256_cvttpd_epi32(v_clamped);
                            const __m128i vi16 = _mm_packs_epi32(vi32, vi32);
                            const __m128i vi8 = std::is_same_v<X, uint8_t>
                                ? _mm_packus_epi16(vi16, vi16)
                                : _mm_packs_epi16(vi16, vi16);
                            const uint32_t packed4 = static_cast<uint32_t>(_mm_cvtsi128_si32(vi8));
                            std::memcpy(dst_codes + (row + r) * N + n, &packed4, 4);
                        }
                        continue;
                    }
                }
                alignas(16) int32_t dot4[4];
                for (int64_t r = 0; r < rb; ++r) {
                    _mm_store_si128(reinterpret_cast<__m128i*>(dot4), s4[r]);
                    const int64_t idx_base = (row + r) * N + n;
                    const int64_t rsum = rsums[r];
                    for (int64_t c = 0; c < cb; ++c) {
                        const int64_t col_i = n + c;
                        const int64_t acc_val = all_wz_zero
                            ? (static_cast<int64_t>(dot4[c]) - (xz + shift) * offsets[col_i])
                            : (static_cast<int64_t>(dot4[c]) - (xz + shift) * offsets[col_i] - zps[col_i] * rsum + K * xz * zps[col_i]);
                        double value = quant::packed_real_value(acc_val, xs, scales[col_i], bias ? bias[col_i] : 0.f, OutputFloat);
                        if (g.activation != 0 || g.residual != nullptr) value = quant::packed_activation(value, idx_base + c, g);
                        if (relu && value < 0.0) value = 0.0;
                        if constexpr (OutputFloat) {
                            dst_float[idx_base + c] = static_cast<float>(value);
                        } else {
                            double rounded;
                            if (fast_round) {
                                __m128d v = _mm_set_sd(value * inv_ys);
                                rounded = _mm_cvtsd_f64(_mm_round_sd(v, v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                            } else {
                                rounded = std::nearbyint(value * inv_ys);
                            }
                            const double code = rounded + static_cast<double>(yz);
                            const double clamped = code < lo ? lo : (code > hi ? hi : code);
                            dst_codes[idx_base + c] = static_cast<X>(clamped);
                        }
                    }
                }
            }
        }
        return;
    }

    for (int64_t row = row_begin; row < row_end; row += 2) {
        const int64_t rb = std::min<int64_t>(2, row_end - row);
        int64_t rsums[2]{0, 0};
        if (!all_wz_zero) {
            for (int64_t r = 0; r < rb; ++r) {
                const X* xr = x + (row + r) * K;
                int64_t s = 0;
                for (int64_t k = 0; k < K; ++k) s += xr[k];
                rsums[r] = s;
            }
        }
        for (int64_t n = 0; n < N; n += 4) {
            const int64_t cb = std::min<int64_t>(4, N - n);
            int64_t totals[2][4]{};
            int64_t k = 0;
            while (k + 32 <= K) {
                const int64_t stop = std::min(k + 16384, K - (K % 32));
                __m256i acc[2][4];
                for (int r = 0; r < 2; ++r)
                    for (int c = 0; c < 4; ++c)
                        acc[r][c] = _mm256_setzero_si256();
                for (; k < stop; k += 32) {
                    __m256i wv[4];
                    #pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                        wv[c] = c < cb ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + (n + c) * padded_K + k)) : _mm256_setzero_si256();
                    for (int64_t r = 0; r < rb; ++r) {
                        __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + (row + r) * K + k));
                        if constexpr (std::is_same_v<X, int8_t>) xv = _mm256_xor_si256(xv, sign_flip);
                        #pragma GCC unroll 4
                        for (int c = 0; c < 4; ++c)
                            acc[r][c] = _mm256_dpbusd_epi32(acc[r][c], xv, wv[c]);
                    }
                }
                alignas(32) int32_t lanes[8];
                for (int64_t r = 0; r < rb; ++r)
                    for (int64_t c = 0; c < cb; ++c) {
                        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc[r][c]);
                        for (int l = 0; l < 8; ++l) totals[r][c] += lanes[l];
                    }
            }
            if (k + 16 <= K) {
                __m128i wv[4];
                for (int64_t c = 0; c < cb; ++c)
                    wv[c] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + (n + c) * padded_K + k));
                alignas(16) int32_t lanes[4];
                for (int64_t r = 0; r < rb; ++r) {
                    __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + (row + r) * K + k));
                    if constexpr (std::is_same_v<X, int8_t>) xv = _mm_xor_si128(xv, sign_flip128);
                    for (int64_t c = 0; c < cb; ++c) {
                        __m128i a = _mm_dpbusd_epi32(_mm_setzero_si128(), xv, wv[c]);
                        _mm_store_si128(reinterpret_cast<__m128i*>(lanes), a);
                        totals[r][c] += static_cast<int64_t>(lanes[0]) + lanes[1] + lanes[2] + lanes[3];
                    }
                }
                k += 16;
            }
            for (; k < K; ++k) {
                for (int64_t r = 0; r < rb; ++r) {
                    const int64_t xv = static_cast<int64_t>(x[(row + r) * K + k]) + shift;
                    for (int64_t c = 0; c < cb; ++c)
                        totals[r][c] += xv * w[(n + c) * padded_K + k];
                }
            }
            for (int64_t r = 0; r < rb; ++r) {
                const int64_t idx_base = (row + r) * N + n;
                const int64_t rsum = rsums[r];
                for (int64_t c = 0; c < cb; ++c) {
                    const int64_t col_i = n + c;
                    const int64_t acc_val = all_wz_zero
                        ? (totals[r][c] - (xz + shift) * offsets[col_i])
                        : (totals[r][c] - (xz + shift) * offsets[col_i] - zps[col_i] * rsum + K * xz * zps[col_i]);
                    double value = quant::packed_real_value(acc_val, xs, scales[col_i], bias ? bias[col_i] : 0.f, OutputFloat);
                    if (g.activation != 0 || g.residual != nullptr) value = quant::packed_activation(value, idx_base + c, g);
                    if (relu && value < 0.0) value = 0.0;
                    if constexpr (OutputFloat) {
                        dst_float[idx_base + c] = static_cast<float>(value);
                    } else {
                        double rounded;
                        if (fast_round) {
                            __m128d v = _mm_set_sd(value * inv_ys);
                            rounded = _mm_cvtsd_f64(_mm_round_sd(v, v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                        } else {
                            rounded = std::nearbyint(value * inv_ys);
                        }
                        const double code = rounded + static_cast<double>(yz);
                        const double clamped = code < lo ? lo : (code > hi ? hi : code);
                        dst_codes[idx_base + c] = static_cast<X>(clamped);
                    }
                }
            }
        }
    }
}
#endif  // !defined(TP_NO_AVXVNNI_ASM)

template<class X, bool OutputFloat>
__attribute__((target("avx2"), noinline))
void linear_rows_avx2(
        const X* __restrict x, const int8_t* __restrict w, const int64_t* __restrict offsets,
        const float* __restrict scales, const int64_t* __restrict zps, const float* __restrict bias,
        const quant::PackedGeometry& g,
        float* __restrict dst_float, X* __restrict dst_codes,
        int64_t row_begin, int64_t row_end,
        double xs, int64_t xz, double inv_ys, int64_t yz,
        bool relu, bool all_wz_zero, bool fast_round) {
    constexpr double lo = std::is_same_v<X, uint8_t> ? 0.0 : -128.0;
    constexpr double hi = lo + 255.0;
    const int64_t K = g.K;
    const int64_t padded_K = g.padded_K;
    const int64_t N = g.outputs;

    if (K <= 65000) {
        const bool vec_epilogue = !OutputFloat && all_wz_zero && fast_round &&
                                  g.activation == 0 && g.residual == nullptr &&
                                  xz >= -1000000 && xz <= 1000000 &&
                                  yz >= -1000000 && yz <= 1000000;
        double off_stack[256];
        std::vector<double> off_heap;
        double* off_d = off_stack;
        if (vec_epilogue) {
            if (N > 256) {
                off_heap.resize(static_cast<size_t>(N));
                off_d = off_heap.data();
            }
            for (int64_t col_i = 0; col_i < N; ++col_i) {
                off_d[col_i] = static_cast<double>(xz * offsets[col_i]);
            }
        }
        const __m256d v_xs = _mm256_set1_pd(xs);
        const __m256d v_inv_ys = _mm256_set1_pd(inv_ys);
        const __m256d v_yz = _mm256_set1_pd(static_cast<double>(yz));
        const __m256d v_lo = _mm256_set1_pd(lo);
        const __m256d v_hi = _mm256_set1_pd(hi);
        const __m256d v_zero = _mm256_setzero_pd();

        for (int64_t row = row_begin; row < row_end; row += 2) {
            const int64_t rb = std::min<int64_t>(2, row_end - row);
            int64_t rsums[2]{0, 0};
            if (!all_wz_zero) {
                for (int64_t r = 0; r < rb; ++r) {
                    const X* xr = x + (row + r) * K;
                    int64_t s = 0;
                    for (int64_t k = 0; k < K; ++k) s += xr[k];
                    rsums[r] = s;
                }
            }
            for (int64_t n = 0; n < N; n += 4) {
                const int64_t cb = std::min<int64_t>(4, N - n);
                __m256i acc[2][4];
                for (int r = 0; r < 2; ++r)
                    for (int c = 0; c < 4; ++c)
                        acc[r][c] = _mm256_setzero_si256();
                int64_t k = 0;
                for (; k + 16 <= K; k += 16) {
                    __m256i wv[4];
                    #pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c) {
                        wv[c] = c < cb
                            ? _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + (n + c) * padded_K + k)))
                            : _mm256_setzero_si256();
                    }
                    for (int64_t r = 0; r < rb; ++r) {
                        const __m128i xb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + (row + r) * K + k));
                        const __m256i xv = std::is_same_v<X, uint8_t> ? _mm256_cvtepu8_epi16(xb) : _mm256_cvtepi8_epi16(xb);
                        #pragma GCC unroll 4
                        for (int c = 0; c < 4; ++c)
                            acc[r][c] = _mm256_add_epi32(acc[r][c], _mm256_madd_epi16(xv, wv[c]));
                    }
                }
                __m128i s4[2];
                for (int64_t r = 0; r < rb; ++r) {
                    __m128i b0 = _mm_add_epi32(_mm256_castsi256_si128(acc[r][0]), _mm256_extracti128_si256(acc[r][0], 1));
                    __m128i b1 = _mm_add_epi32(_mm256_castsi256_si128(acc[r][1]), _mm256_extracti128_si256(acc[r][1], 1));
                    __m128i b2 = _mm_add_epi32(_mm256_castsi256_si128(acc[r][2]), _mm256_extracti128_si256(acc[r][2], 1));
                    __m128i b3 = _mm_add_epi32(_mm256_castsi256_si128(acc[r][3]), _mm256_extracti128_si256(acc[r][3], 1));
                    s4[r] = _mm_hadd_epi32(_mm_hadd_epi32(b0, b1), _mm_hadd_epi32(b2, b3));
                }
                if (__builtin_expect(k < K, 0)) {
                    for (int64_t r = 0; r < rb; ++r) {
                        alignas(16) int32_t tail[4]{0, 0, 0, 0};
                        const X* xr = x + (row + r) * K;
                        for (int64_t kk = k; kk < K; ++kk) {
                            const int32_t xv = static_cast<int32_t>(xr[kk]);
                            for (int64_t c = 0; c < cb; ++c)
                                tail[c] += xv * static_cast<int32_t>(w[(n + c) * padded_K + kk]);
                        }
                        s4[r] = _mm_add_epi32(s4[r], _mm_load_si128(reinterpret_cast<const __m128i*>(tail)));
                    }
                }
                if constexpr (!OutputFloat) {
                    if (vec_epilogue && cb == 4) {
                        const __m256d v_off = _mm256_loadu_pd(off_d + n);
                        const __m256d v_sc = _mm256_cvtps_pd(_mm_loadu_ps(scales + n));
                        const __m256d v_bias = bias ? _mm256_cvtps_pd(_mm_loadu_ps(bias + n)) : v_zero;
                        for (int64_t r = 0; r < rb; ++r) {
                            const __m256d v_acc = _mm256_sub_pd(_mm256_cvtepi32_pd(s4[r]), v_off);
                            __m256d v_val = _mm256_add_pd(_mm256_mul_pd(_mm256_mul_pd(v_acc, v_xs), v_sc), v_bias);
                            if (relu) v_val = _mm256_max_pd(v_val, v_zero);
                            const __m256d v_rnd = _mm256_round_pd(_mm256_mul_pd(v_val, v_inv_ys),
                                                                  _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                            const __m256d v_clamped = _mm256_min_pd(_mm256_max_pd(_mm256_add_pd(v_rnd, v_yz), v_lo), v_hi);
                            const __m128i vi32 = _mm256_cvttpd_epi32(v_clamped);
                            const __m128i vi16 = _mm_packs_epi32(vi32, vi32);
                            const __m128i vi8 = std::is_same_v<X, uint8_t>
                                ? _mm_packus_epi16(vi16, vi16)
                                : _mm_packs_epi16(vi16, vi16);
                            const uint32_t packed4 = static_cast<uint32_t>(_mm_cvtsi128_si32(vi8));
                            std::memcpy(dst_codes + (row + r) * N + n, &packed4, 4);
                        }
                        continue;
                    }
                }
                alignas(16) int32_t dot4[4];
                for (int64_t r = 0; r < rb; ++r) {
                    _mm_store_si128(reinterpret_cast<__m128i*>(dot4), s4[r]);
                    const int64_t idx_base = (row + r) * N + n;
                    const int64_t rsum = rsums[r];
                    for (int64_t c = 0; c < cb; ++c) {
                        const int64_t col_i = n + c;
                        const int64_t acc_val = all_wz_zero
                            ? (static_cast<int64_t>(dot4[c]) - xz * offsets[col_i])
                            : (static_cast<int64_t>(dot4[c]) - xz * offsets[col_i] - zps[col_i] * rsum + K * xz * zps[col_i]);
                        double value = quant::packed_real_value(acc_val, xs, scales[col_i], bias ? bias[col_i] : 0.f, OutputFloat);
                        if (g.activation != 0 || g.residual != nullptr) value = quant::packed_activation(value, idx_base + c, g);
                        if (relu && value < 0.0) value = 0.0;
                        if constexpr (OutputFloat) {
                            dst_float[idx_base + c] = static_cast<float>(value);
                        } else {
                            double rounded;
                            if (fast_round) {
                                __m128d v = _mm_set_sd(value * inv_ys);
                                rounded = _mm_cvtsd_f64(_mm_round_sd(v, v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                            } else {
                                rounded = std::nearbyint(value * inv_ys);
                            }
                            const double code = rounded + static_cast<double>(yz);
                            const double clamped = code < lo ? lo : (code > hi ? hi : code);
                            dst_codes[idx_base + c] = static_cast<X>(clamped);
                        }
                    }
                }
            }
        }
        return;
    }

    for (int64_t row = row_begin; row < row_end; row += 2) {
        const int64_t rb = std::min<int64_t>(2, row_end - row);
        int64_t rsums[2]{0, 0};
        if (!all_wz_zero) {
            for (int64_t r = 0; r < rb; ++r) {
                const X* xr = x + (row + r) * K;
                int64_t s = 0;
                for (int64_t k = 0; k < K; ++k) s += xr[k];
                rsums[r] = s;
            }
        }
        for (int64_t n = 0; n < N; n += 4) {
            const int64_t cb = std::min<int64_t>(4, N - n);
            int64_t totals[2][4]{};
            int64_t k = 0;
            while (k + 16 <= K) {
                const int64_t stop = std::min(k + 8192, K - (K % 16));
                __m256i acc[2][4];
                for (int r = 0; r < 2; ++r)
                    for (int c = 0; c < 4; ++c)
                        acc[r][c] = _mm256_setzero_si256();
                for (; k < stop; k += 16) {
                    __m256i wv[4];
                    #pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c) {
                        wv[c] = c < cb
                            ? _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + (n + c) * padded_K + k)))
                            : _mm256_setzero_si256();
                    }
                    for (int64_t r = 0; r < rb; ++r) {
                        const __m128i xb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + (row + r) * K + k));
                        const __m256i xv = std::is_same_v<X, uint8_t> ? _mm256_cvtepu8_epi16(xb) : _mm256_cvtepi8_epi16(xb);
                        #pragma GCC unroll 4
                        for (int c = 0; c < 4; ++c)
                            acc[r][c] = _mm256_add_epi32(acc[r][c], _mm256_madd_epi16(xv, wv[c]));
                    }
                }
                alignas(32) int32_t lanes[8];
                for (int64_t r = 0; r < rb; ++r)
                    for (int64_t c = 0; c < cb; ++c) {
                        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc[r][c]);
                        for (int l = 0; l < 8; ++l) totals[r][c] += lanes[l];
                    }
            }
            for (; k < K; ++k) {
                for (int64_t r = 0; r < rb; ++r) {
                    const int64_t xv = static_cast<int64_t>(x[(row + r) * K + k]);
                    for (int64_t c = 0; c < cb; ++c)
                        totals[r][c] += xv * w[(n + c) * padded_K + k];
                }
            }
            for (int64_t r = 0; r < rb; ++r) {
                const int64_t idx_base = (row + r) * N + n;
                const int64_t rsum = rsums[r];
                for (int64_t c = 0; c < cb; ++c) {
                    const int64_t col_i = n + c;
                    const int64_t acc_val = all_wz_zero
                        ? (totals[r][c] - xz * offsets[col_i])
                        : (totals[r][c] - xz * offsets[col_i] - zps[col_i] * rsum + K * xz * zps[col_i]);
                    double value = quant::packed_real_value(acc_val, xs, scales[col_i], bias ? bias[col_i] : 0.f, OutputFloat);
                    if (g.activation != 0 || g.residual != nullptr) value = quant::packed_activation(value, idx_base + c, g);
                    if (relu && value < 0.0) value = 0.0;
                    if constexpr (OutputFloat) {
                        dst_float[idx_base + c] = static_cast<float>(value);
                    } else {
                        double rounded;
                        if (fast_round) {
                            __m128d v = _mm_set_sd(value * inv_ys);
                            rounded = _mm_cvtsd_f64(_mm_round_sd(v, v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                        } else {
                            rounded = std::nearbyint(value * inv_ys);
                        }
                        const double code = rounded + static_cast<double>(yz);
                        const double clamped = code < lo ? lo : (code > hi ? hi : code);
                        dst_codes[idx_base + c] = static_cast<X>(clamped);
                    }
                }
            }
        }
    }
}

template<class X>
void linear_vnni(const X* x, const int8_t* w, const int64_t* offsets,
        const float* scales, const int64_t* zps, const float* bias,
        const quant::PackedGeometry& g, Tensor& out, double xs, int64_t xz,
        double ys, int64_t yz, bool relu, bool output_float,bool saturating) {
    const int64_t row_tiles = (g.rows + 1) / 2, column_tiles = (g.outputs + 63) / 64;
    auto* dst_float=output_float ? out.data_ptr<float>() : nullptr;
    auto* dst_codes=output_float ? nullptr : out.data_ptr<X>();
    const double inv_ys = output_float ? 1.0 : (1.0 / ys);
    bool all_wz_zero = true;
    for (int64_t n = 0; n < g.outputs; ++n) {
        if (zps[n] != 0) { all_wz_zero = false; break; }
    }
    const bool fast_round = std::fegetround() == FE_TONEAREST;
    if (!saturating) {
        static const bool has_avx512_vnni =
            __builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512vl") &&
            __builtin_cpu_supports("avx512vnni");
#if !defined(TP_NO_AVXVNNI_ASM)
        static const bool has_avx2_vnni = __builtin_cpu_supports("avxvnni");
#else
        constexpr bool has_avx2_vnni = false;
#endif
        static const bool has_avx2 = __builtin_cpu_supports("avx2");
        const int64_t work = g.rows * g.outputs * g.K;
        const int64_t serial_limit = has_avx512_vnni ? 1048576 : 524288;
        auto run_rows = [&](int64_t r0, int64_t r1) {
            if (has_avx512_vnni) {
                if (output_float)
                    linear_rows_avx512_vnni<X, true>(x, w, offsets, scales, zps, bias, g, dst_float, dst_codes, r0, r1, xs, xz, inv_ys, yz, relu, all_wz_zero, fast_round);
                else
                    linear_rows_avx512_vnni<X, false>(x, w, offsets, scales, zps, bias, g, dst_float, dst_codes, r0, r1, xs, xz, inv_ys, yz, relu, all_wz_zero, fast_round);
            }
#if !defined(TP_NO_AVXVNNI_ASM)
            else if (has_avx2_vnni) {
                if (output_float)
                    linear_rows_avx2_vnni<X, true>(x, w, offsets, scales, zps, bias, g, dst_float, dst_codes, r0, r1, xs, xz, inv_ys, yz, relu, all_wz_zero, fast_round);
                else
                    linear_rows_avx2_vnni<X, false>(x, w, offsets, scales, zps, bias, g, dst_float, dst_codes, r0, r1, xs, xz, inv_ys, yz, relu, all_wz_zero, fast_round);
            }
#endif
            else if (has_avx2) {
                if (output_float)
                    linear_rows_avx2<X, true>(x, w, offsets, scales, zps, bias, g, dst_float, dst_codes, r0, r1, xs, xz, inv_ys, yz, relu, all_wz_zero, fast_round);
                else
                    linear_rows_avx2<X, false>(x, w, offsets, scales, zps, bias, g, dst_float, dst_codes, r0, r1, xs, xz, inv_ys, yz, relu, all_wz_zero, fast_round);
            }
        };
        if (has_avx512_vnni || has_avx2_vnni || has_avx2) {
            if (work <= serial_limit || g.rows <= 4) {
                run_rows(0, g.rows);
            } else {
                const int64_t row_step = has_avx512_vnni ? 4 : 2;
                const int64_t nblocks = (g.rows + row_step - 1) / row_step;
                const int64_t grain = std::max<int64_t>(1, 131072 / std::max<int64_t>(row_step * g.outputs * g.K, 1));
                parallel::parallel_for(0, nblocks, grain, [&](int64_t b0, int64_t b1) {
                    run_rows(b0 * row_step, std::min(b1 * row_step, g.rows));
                });
            }
            return;
        }
    }
    auto store = [&](int64_t row, int64_t n, int64_t dot, int64_t sum) {
        const int64_t shift = std::is_same_v<X, int8_t> ? 128 : 0;
        const int64_t acc = dot - (xz + shift) * offsets[n] - zps[n] * sum + g.K * xz * zps[n];
        double value = quant::packed_real_value(acc,xs,scales[n],bias ? bias[n] : 0.f,output_float);
        const int64_t index = row * g.outputs + n;
        value = quant::packed_activation(value, index, g);
        if (relu) value = std::max(value, 0.);
        if (output_float) dst_float[index] = static_cast<float>(value);
        else {
            constexpr int64_t lo = std::is_same_v<X, uint8_t> ? 0 : -128;
            dst_codes[index] = static_cast<X>(std::clamp(std::nearbyint(value * inv_ys) + yz, static_cast<double>(lo), static_cast<double>(lo + 255)));
        }
    };
    const int64_t tasks = row_tiles * column_tiles;
    const int64_t parallel_work = 262144;
    const int64_t grain = g.rows * g.outputs * g.K < parallel_work ? tasks : 1;
    parallel::parallel_for(0, tasks, grain, [&](int64_t begin, int64_t end) {
        for (int64_t task = begin; task < end; ++task) {
            const int64_t row = (task / column_tiles) * 2;
            const int64_t n0 = (task % column_tiles) * 64, n1 = std::min(n0 + 64, g.outputs);
            const int64_t rows = std::min<int64_t>(2, g.rows - row);
            int64_t sums[4]{};
            if (!all_wz_zero) {
                for (int r = 0; r < rows; ++r) for (int64_t k = 0; k < g.K; ++k) sums[r] += x[(row + r) * g.K + k];
            }
            for (int64_t n = n0; n < n1; n += 4) {
                const int64_t columns = std::min<int64_t>(4, n1 - n);
                if (saturating) {
                    int64_t totals[2][4];
                    quantized_dynamic_block_stub(DeviceType::CPU,reinterpret_cast<const uint8_t*>(x+row*g.K),
                        w+n*g.padded_K,&totals[0][0],g.K,g.padded_K,rows,columns);
                    for (int r=0;r<rows;++r) for (int c=0;c<columns;++c)
                        store(row+r,n+c,totals[r][c],sums[r]);
                }
            }
        }
    });
}
#elif defined(__aarch64__)
template<class X, int Rows>
inline void block_neon(const X* x, const int8_t* w, int64_t K, int64_t padded_K,
                       int64_t columns, int64_t (&totals)[Rows][4]) {
    int64_t k = 0;
    for (int r = 0; r < Rows; ++r) for (int c = 0; c < 4; ++c) totals[r][c] = 0;
    while (k + 16 <= K) {
        const int64_t stop = std::min(k + 8192, K - K % 16);
        int32x4_t accum[Rows][4];
        for (int r = 0; r < Rows; ++r)
            for (int c = 0; c < 4; ++c)
                accum[r][c] = vdupq_n_s32(0);
        for (; k < stop; k += 16) {
            int16x8_t wlo[4], whi[4];
            for (int c = 0; c < columns; ++c) {
                const int8x16_t wb = vld1q_s8(w + c * padded_K + k);
                wlo[c] = vmovl_s8(vget_low_s8(wb));
                whi[c] = vmovl_s8(vget_high_s8(wb));
            }
            for (int r = 0; r < Rows; ++r) {
                int16x8_t xlo, xhi;
                if constexpr (std::is_same_v<X, uint8_t>) {
                    const uint8x16_t xb = vld1q_u8(x + r * K + k);
                    xlo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(xb)));
                    xhi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(xb)));
                } else {
                    const int8x16_t xb = vld1q_s8(x + r * K + k);
                    xlo = vmovl_s8(vget_low_s8(xb));
                    xhi = vmovl_s8(vget_high_s8(xb));
                }
                for (int c = 0; c < columns; ++c) {
                    accum[r][c] = vmlal_s16(accum[r][c], vget_low_s16(xlo), vget_low_s16(wlo[c]));
                    accum[r][c] = vmlal_high_s16(accum[r][c], xlo, wlo[c]);
                    accum[r][c] = vmlal_s16(accum[r][c], vget_low_s16(xhi), vget_low_s16(whi[c]));
                    accum[r][c] = vmlal_high_s16(accum[r][c], xhi, whi[c]);
                }
            }
        }
        for (int r = 0; r < Rows; ++r)
            for (int c = 0; c < columns; ++c)
                totals[r][c] += vaddvq_s32(accum[r][c]);
    }
    for (; k < K; ++k)
        for (int r = 0; r < Rows; ++r)
            for (int c = 0; c < columns; ++c)
                totals[r][c] += static_cast<int64_t>(x[r * K + k]) * w[c * padded_K + k];
}
#endif

template<class X>
int64_t dot(const X* x, const int8_t* w, int64_t K) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool avx2 = __builtin_cpu_supports("avx2");
    if (avx2) return dot_avx2(x, w, K);
#endif
    return dot_scalar(x, w, K);
}

// A tap reads one input address that depends solely on the output position and
// the tap itself, never on the batch, the group or the output channel, so the
// mixed-radix coordinate walk can be answered once per position and reused by
// every row and channel that visits it. The table is held back only when the
// position and tap counts would outgrow a sane scratch size.
constexpr int64_t kPackedGatherLimit = 1 << 20;

std::vector<int32_t> build_gather_table(const quant::PackedGeometry& g) {
    std::vector<int32_t> table;
    if (g.linear || g.spatial * g.kernel_elements > kPackedGatherLimit ||
        g.input_spatial > (1LL << 31) - 1) return table;
    table.resize(g.spatial * g.kernel_elements);
    for (int64_t pos = 0; pos < g.spatial; ++pos) {
        int64_t rest = pos, coord[3]{};
        for (int64_t d = g.rank - 1; d >= 0; --d) { coord[d] = rest % g.out[d]; rest /= g.out[d]; }
        for (int64_t kp = 0; kp < g.kernel_elements; ++kp) {
            int64_t q = kp, index = 0, multiplier = 1;
            bool inside = true;
            for (int64_t d = g.rank - 1; d >= 0; --d) {
                const int64_t coordinate =
                    coord[d] * g.stride[d] - g.padding[d] + (q % g.kernel[d]) * g.dilation[d];
                q /= g.kernel[d];
                inside = inside && coordinate >= 0 && coordinate < g.in[d];
                index += coordinate * multiplier; multiplier *= g.in[d];
            }
            table[pos * g.kernel_elements + kp] = inside ? static_cast<int32_t>(index) : -1;
        }
    }
    return table;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("sse4.1"), always_inline))
static inline double fast_nearbyint_sse41(double x) {
    __m128d v = _mm_set_sd(x);
    return _mm_cvtsd_f64(_mm_round_sd(v, v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

template <bool OutputFloat, bool IsUnsigned>
__attribute__((target("sse4.1"), noinline))
void store_tile_sse41(const int64_t* totals_flat, int64_t rb, int64_t cb,
                      int64_t row_base, int64_t n_base,
                      const int64_t* row_sums, const int64_t* col,
                      const float* sc, const int64_t* wz, const float* bp,
                      int64_t K, int64_t xz, int64_t shift, double xs,
                      double inv_ys, int64_t yz, bool relu,
                      const quant::PackedGeometry& g,
                      float* dst_float,
                      std::conditional_t<IsUnsigned, uint8_t, int8_t>* dst_codes) {
    constexpr double lo = IsUnsigned ? 0.0 : -128.0;
    constexpr double hi = lo + 255.0;
    for (int64_t rr = 0; rr < rb; ++rr) {
        const int64_t row = row_base + rr;
        const int64_t rsum = row_sums[rr];
        const int64_t batch = g.linear ? 0 : (row / g.spatial);
        const int64_t pos = g.linear ? 0 : (row - batch * g.spatial);
        const int64_t base_idx = g.linear ? (row * g.outputs + n_base)
                                          : ((batch * g.outputs + n_base) * g.spatial + pos);
        const int64_t idx_step = g.linear ? 1 : g.spatial;
        for (int64_t c = 0; c < cb; ++c) {
            const int64_t n = n_base + c;
            const int64_t raw = totals_flat[rr * 4 + c];
            const int64_t acc = raw - (xz + shift) * col[n] - wz[n] * rsum + K * xz * wz[n];
            double value = quant::packed_real_value(acc, xs, sc[n], bp ? bp[n] : 0.f, OutputFloat);
            const int64_t index = base_idx + c * idx_step;
            if (g.activation != 0 || g.residual != nullptr) value = quant::packed_activation(value, index, g);
            if (relu && value < 0.0) value = 0.0;
            if constexpr (OutputFloat) {
                dst_float[index] = static_cast<float>(value);
            } else {
                const double code = fast_nearbyint_sse41(value * inv_ys) + static_cast<double>(yz);
                const double clamped = code < lo ? lo : (code > hi ? hi : code);
                dst_codes[index] = static_cast<std::conditional_t<IsUnsigned, uint8_t, int8_t>>(clamped);
            }
        }
    }
}
#endif

template<class X>
void run(const Tensor& input, const Tensor& packed, const Tensor& offsets,
         const Tensor& scales, const Tensor& zps, const std::optional<Tensor>& bias,
         const quant::PackedGeometry& g, Tensor& out, double ys, int64_t yz,
         bool relu, bool output_float) {
    const X* xp = input.data_ptr<X>();
    const int8_t* wp = packed.data_ptr<int8_t>();
    const int64_t* col = offsets.data_ptr<int64_t>();
    const float* sc = scales.data_ptr<float>();
    const int64_t* wz = zps.data_ptr<int64_t>();
    const float* bp = bias ? bias->data_ptr<float>() : nullptr;
    const int64_t xz = quantized::q_zero_point(input);
    const double xs = quantized::q_scale(input);
    bool saturating=false;
    if constexpr (std::is_same_v<X,uint8_t>) {
        if (g.linear && output_float)
            for (int64_t i=0;i<input.numel();++i) if (xp[i]>127) { saturating=true; break; }
    }
#ifdef USE_ONEDNN
    if (!saturating && linear_integer_product(xp, packed, col, sc, wz, bp, g, out, xs, xz, ys, yz, relu, output_float)) return;
    if (!saturating && conv2d_onednn_packed(xp, packed, sc, wz, bp, g, out, xs, xz, ys, yz, relu, output_float)) return;
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#if defined(TP_NO_AVXVNNI_ASM)
    constexpr bool vnni = false;
#else
    static const bool vnni = __builtin_cpu_supports("avxvnni");
#endif
    static const bool has_avx512_vnni =
        __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512vnni");
    static const bool has_avx2_lin = __builtin_cpu_supports("avx2");
    if (g.linear && (has_avx512_vnni || vnni || has_avx2_lin || saturating)) {
        linear_vnni(xp, wp, col, sc, wz, bp, g, out, xs, xz, ys, yz, relu, output_float,saturating);
        return;
    }
#endif
    const int64_t n_per_group = g.outputs / g.groups;
    auto* dst_float=output_float ? out.data_ptr<float>() : nullptr;
    auto* dst_codes=output_float ? nullptr : out.data_ptr<X>();
    const int64_t workers = std::max<int64_t>(1, parallel::get_num_threads());
    const int64_t tile_rows = g.linear
        ? std::max<int64_t>(1, std::min<int64_t>(32, (g.rows + workers - 1) / workers))
        : 32;
    const int64_t tiles = (g.rows + tile_rows - 1) / tile_rows;
    const std::vector<int32_t> gather = build_gather_table(g);
    const int64_t channels_per_group = g.channels / g.groups;
    const double inv_ys = output_float ? 1.0 : (1.0 / ys);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    static const bool has_sse41 = __builtin_cpu_supports("sse4.1");
    const bool use_vnni = !saturating && vnni;
    const bool use_avx2 = !saturating && !use_vnni && has_avx2;
    const bool use_sse41_epilogue = has_sse41 && std::fegetround() == FE_TONEAREST;
#else
    constexpr bool use_vnni = false;
    constexpr bool use_avx2 = false;
    constexpr bool use_sse41_epilogue = false;
#endif
    const int64_t shift = (use_vnni && std::is_same_v<X, int8_t>) ? 128 : 0;
    bool all_wz_zero = true;
    for (int64_t n = 0; n < g.outputs; ++n) {
        if (wz[n] != 0) { all_wz_zero = false; break; }
    }

    const int64_t total_macs = g.rows * (g.outputs / g.groups) * g.K;
    const int64_t total_tasks = tiles * g.groups;
    const int64_t task_grain = total_macs <= 262144 ? total_tasks : 1;
    parallel::parallel_for(0, total_tasks, task_grain, [&](int64_t begin, int64_t end) {
        std::vector<X> columns(g.linear ? 0 : tile_rows * g.K);
        std::vector<int64_t> row_sums(static_cast<size_t>(tile_rows));
        for (int64_t task = begin; task < end; ++task) {
            const int64_t group = task / tiles;
            const int64_t start = (task % tiles) * tile_rows;
            const int64_t stop = std::min(start + tile_rows, g.rows);
            const int64_t rows_in_tile = stop - start;
            if (!g.linear) {
                for (int64_t row = start; row < stop; ++row) {
                    X* column = columns.data() + (row - start) * g.K;
                    const int64_t batch = row / g.spatial, pos = row % g.spatial;
                    const int32_t* taps = gather.empty()
                        ? nullptr : gather.data() + pos * g.kernel_elements;
                    const X* base = xp + (batch * g.channels + group * channels_per_group) * g.input_spatial;
                    int64_t k = 0;
                    for (int64_t c = 0; c < channels_per_group; ++c, base += g.input_spatial) {
                        if (taps) {
                            for (int64_t kp = 0; kp < g.kernel_elements; ++kp, ++k) {
                                const int32_t offset = taps[kp];
                                column[k] = offset >= 0 ? base[offset] : static_cast<X>(xz);
                            }
                        } else {
                            for (int64_t tap = 0; tap < g.kernel_elements; ++tap, ++k) {
                                int64_t kp = tap, walk = pos, index = 0, multiplier = 1;
                                bool inside = true;
                                for (int64_t d = g.rank - 1; d >= 0; --d) {
                                    const int64_t coordinate = (walk % g.out[d]) * g.stride[d]
                                        - g.padding[d] + (kp % g.kernel[d]) * g.dilation[d];
                                    walk /= g.out[d]; kp /= g.kernel[d];
                                    inside = inside && coordinate >= 0 && coordinate < g.in[d];
                                    index += coordinate * multiplier; multiplier *= g.in[d];
                                }
                                column[k] = inside ? base[index] : static_cast<X>(xz);
                            }
                        }
                    }
                }
            }
            const X* tile_x = g.linear ? (xp + start * g.K) : columns.data();
            if (all_wz_zero) {
                std::fill(row_sums.begin(), row_sums.begin() + rows_in_tile, int64_t{0});
            } else {
                for (int64_t r = 0; r < rows_in_tile; ++r) {
                    const X* xr = tile_x + r * g.K;
                    int64_t s = 0;
                    for (int64_t k = 0; k < g.K; ++k) s += xr[k];
                    row_sums[static_cast<size_t>(r)] = s;
                }
            }
            const int64_t n_start = group * n_per_group;
            const int64_t n_end = n_start + n_per_group;
            auto store_out = [&](int64_t row, int64_t n, int64_t raw, int64_t rsum) {
                const int64_t acc = raw - (xz + shift) * col[n] - wz[n] * rsum + g.K * xz * wz[n];
                double value = quant::packed_real_value(acc, xs, sc[n], bp ? bp[n] : 0.f, output_float);
                const int64_t index = g.linear
                    ? row * g.outputs + n
                    : ((row / g.spatial) * g.outputs + n) * g.spatial + row % g.spatial;
                value = quant::packed_activation(value, index, g);
                if (relu) value = std::max(value, 0.);
                if (output_float) dst_float[index] = static_cast<float>(value);
                else {
                    constexpr int64_t lo = std::is_same_v<X, uint8_t> ? 0 : -128;
                    const double code = std::nearbyint(value * inv_ys) + yz;
                    dst_codes[index] = static_cast<X>(std::clamp(code, static_cast<double>(lo), static_cast<double>(lo + 255)));
                }
            };
            if (!saturating) {
                for (int64_t r = 0; r < rows_in_tile; r += 2) {
                    const int64_t rb = std::min<int64_t>(2, rows_in_tile - r);
                    const X* xblk = tile_x + r * g.K;
                    for (int64_t n = n_start; n < n_end; n += 4) {
                        const int64_t cb = std::min<int64_t>(4, n_end - n);
                        int64_t totals[2][4];
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#if !defined(TP_NO_AVXVNNI_ASM)
                        if (use_vnni) {
                            if (rb == 2) {
                                block_vnni<X, 2>(xblk, wp + n * g.padded_K, g.K, g.padded_K, cb, totals);
                            } else {
                                int64_t t1[1][4];
                                block_vnni<X, 1>(xblk, wp + n * g.padded_K, g.K, g.padded_K, cb, t1);
                                for (int64_t c = 0; c < cb; ++c) totals[0][c] = t1[0][c];
                            }
                        } else
#endif
                        if (use_avx2) {
                            if (rb == 2) {
                                block_avx2<X, 2>(xblk, wp + n * g.padded_K, g.K, g.padded_K, cb, totals);
                            } else {
                                int64_t t1[1][4];
                                block_avx2<X, 1>(xblk, wp + n * g.padded_K, g.K, g.padded_K, cb, t1);
                                for (int64_t c = 0; c < cb; ++c) totals[0][c] = t1[0][c];
                            }
                        } else {
                            for (int64_t rr = 0; rr < rb; ++rr)
                                for (int64_t c = 0; c < cb; ++c)
                                    totals[rr][c] = dot_scalar(xblk + rr * g.K, wp + (n + c) * g.padded_K, g.K);
                        }
#elif defined(__aarch64__)
                        if (rb == 2) {
                            block_neon<X, 2>(xblk, wp + n * g.padded_K, g.K, g.padded_K, cb, totals);
                        } else {
                            int64_t t1[1][4];
                            block_neon<X, 1>(xblk, wp + n * g.padded_K, g.K, g.padded_K, cb, t1);
                            for (int64_t c = 0; c < cb; ++c) totals[0][c] = t1[0][c];
                        }
#else
                        for (int64_t rr = 0; rr < rb; ++rr)
                            for (int64_t c = 0; c < cb; ++c)
                                totals[rr][c] = dot_scalar(xblk + rr * g.K, wp + (n + c) * g.padded_K, g.K);
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                        if (use_sse41_epilogue) {
                            if (output_float) {
                                store_tile_sse41<true, std::is_same_v<X, uint8_t>>(
                                    &totals[0][0], rb, cb, start + r, n,
                                    row_sums.data() + r, col, sc, wz, bp,
                                    g.K, xz, shift, xs, inv_ys, yz, relu, g,
                                    dst_float, dst_codes);
                            } else {
                                store_tile_sse41<false, std::is_same_v<X, uint8_t>>(
                                    &totals[0][0], rb, cb, start + r, n,
                                    row_sums.data() + r, col, sc, wz, bp,
                                    g.K, xz, shift, xs, inv_ys, yz, relu, g,
                                    dst_float, dst_codes);
                            }
                        } else
#endif
                        for (int64_t rr = 0; rr < rb; ++rr) {
                            const int64_t rsum = row_sums[static_cast<size_t>(r + rr)];
                            for (int64_t c = 0; c < cb; ++c) {
                                store_out(start + r + rr, n + c, totals[rr][c], rsum);
                            }
                        }
                    }
                }
            } else {
                for (int64_t r = 0; r < rows_in_tile; ++r) {
                    const X* xr = tile_x + r * g.K;
                    const int64_t rsum = row_sums[static_cast<size_t>(r)];
                    for (int64_t n = n_start; n < n_end; ++n) {
                        const int64_t raw = quantized_dynamic_dot_stub(
                            DeviceType::CPU, reinterpret_cast<const uint8_t*>(xr),
                            wp + n * g.padded_K, g.K);
                        store_out(start + r, n, raw, rsum);
                    }
                }
            }
        }
    });
}
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2"), noinline))
int64_t prepack_sum_i8_avx2(const int8_t* src, int64_t K) {
    const __m256i bias = _mm256_set1_epi8(-128);
    const __m256i zero = _mm256_setzero_si256();
    __m256i acc = _mm256_setzero_si256();
    int64_t k = 0;
    for (; k + 32 <= K; k += 32) {
        const __m256i v = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k)), bias);
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(v, zero));
    }
    alignas(32) uint64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc);
    int64_t sum = static_cast<int64_t>(lanes[0] + lanes[1] + lanes[2] + lanes[3]) - k * 128;
    for (; k < K; ++k) sum += src[k];
    return sum;
}
#elif defined(__aarch64__)
inline int64_t prepack_sum_i8_neon(const int8_t* src, int64_t K) {
    int64_t sum = 0;
    int64_t k = 0;
    while (k + 16 <= K) {
        const int64_t stop = std::min<int64_t>(K & ~int64_t(15), k + 16384);
        int32x4_t acc = vdupq_n_s32(0);
        for (; k < stop; k += 16) {
            acc = vpadalq_s16(acc, vpaddlq_s8(vld1q_s8(src + k)));
        }
        sum += vaddvq_s32(acc);
    }
    for (; k < K; ++k) sum += src[k];
    return sum;
}
#endif

inline Tensor alloc_contiguous_cpu_qpacked(const std::vector<int64_t>& shape, DType dt) {
    int64_t numel = 1;
    for (int64_t d : shape) numel *= d;
    const size_t nbytes = static_cast<size_t>(numel) * elementSize(dt);
    Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
    auto impl = make_intrusive<TensorImpl>(std::move(storage), shape, dt);
    return Tensor(std::move(impl));
}

} // namespace

std::tuple<Tensor, Tensor> _quantized_weight_prepack_cpu(const Tensor& weight) {
    const auto [K, padded_K] = quant::packed_weight_shape(weight);
    Tensor w_buf;
    const Tensor& w = weight.is_contiguous() ? weight : (w_buf = weight.contiguous());
    const int64_t N = weight.size(0);
    Tensor packed = alloc_contiguous_cpu_qpacked({N, padded_K}, DType::Int8);
    Tensor offsets = alloc_contiguous_cpu_qpacked({N}, DType::Int64);
    const int8_t* w_ptr = w.data_ptr<int8_t>();
    int8_t* p_ptr = packed.data_ptr<int8_t>();
    int64_t* off_ptr = offsets.data_ptr<int64_t>();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
#endif
    auto run_range = [&](int64_t begin, int64_t end) {
        for (int64_t n = begin; n < end; ++n) {
            const int8_t* src = w_ptr + n * K;
            int8_t* dst = p_ptr + n * padded_K;
            if (K) std::memcpy(dst, src, static_cast<size_t>(K));
            if (padded_K > K) std::memset(dst + K, 0, static_cast<size_t>(padded_K - K));
            int64_t sum = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (has_avx2 && K >= 32) {
                sum = prepack_sum_i8_avx2(src, K);
            } else {
                for (int64_t k = 0; k < K; ++k) sum += src[k];
            }
#elif defined(__aarch64__)
            if (K >= 16) {
                sum = prepack_sum_i8_neon(src, K);
            } else {
                for (int64_t k = 0; k < K; ++k) sum += src[k];
            }
#else
            for (int64_t k = 0; k < K; ++k) sum += src[k];
#endif
            off_ptr[n] = sum;
        }
    };
    if (N * K < 65536) {
        run_range(0, N);
    } else {
        const int64_t grain = std::max<int64_t>(16, 65536 / std::max<int64_t>(K, 1));
        parallel::parallel_for(0, N, grain, run_range);
    }
    return {packed, offsets};
}

Tensor _quantized_packed_run_cpu(
    const Tensor& input, const Tensor& packed, const Tensor& offsets,
    const Tensor& scales, const Tensor& zero_points, const std::optional<Tensor>& bias,
    const std::vector<int64_t>& weight_sizes, double output_scale, int64_t output_zero_point,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, int64_t groups, bool relu, bool output_float,
    int64_t activation, double negative_slope, const std::optional<Tensor>& residual) {
    auto g = quant::packed_geometry(input, packed, offsets, scales, zero_points, bias,
        weight_sizes, stride, padding, dilation, groups, output_scale, output_zero_point, output_float);
    TP_CHECK(activation >= 0 && activation <= 2 && std::isfinite(negative_slope), "Invalid packed activation parameters");
    TP_CHECK(activation == 0 || g.linear, "Packed activation requires linear weights");
    g.activation = activation; g.negative_slope = negative_slope;
    Tensor residual_codes;
    if (residual) {
        TP_CHECK(!g.linear && g.rank == 2 && !output_float && residual->shape() == g.shape &&
            residual->device() == input.device() && residual->dtype() == input.dtype(),
            "Convolution residual must match the output shape, device and quantized dtype");
        residual_codes = residual->contiguous();
        g.residual = residual_codes.data_ptr();
        g.residual_scale = quantized::q_scale(*residual);
        g.residual_zero_point = quantized::q_zero_point(*residual);
        g.residual_unsigned = residual->dtype() == DType::QUInt8;
    }
    Tensor x_buf;
    const Tensor& x = input.is_contiguous() ? input : (x_buf = input.contiguous());
    const DType storage = output_float ? DType::Float32 : (input.dtype() == DType::QUInt8 ? DType::UInt8 : DType::Int8);
    Tensor out = alloc_contiguous_cpu_qpacked(g.shape, storage);
    if (input.dtype() == DType::QUInt8) run<uint8_t>(x, packed, offsets, scales, zero_points, bias, g, out, output_scale, output_zero_point, relu, output_float);
    else run<int8_t>(x, packed, offsets, scales, zero_points, bias, g, out, output_scale, output_zero_point, relu, output_float);
    if (output_float) return out;
    Tensor result = quantized::make_qtensor(out, make_per_tensor_affine_quantizer(output_scale, output_zero_point, input.dtype()), input.dtype());
    if (residual && result.numel()) {
        Tensor destination = residual->contiguous(static_cast<int64_t>(MemoryFormat::ChannelsLast));
        destination.impl()->set_quantizer(result.impl()->quantizer());
        destination.copy_(result);
        return destination;
    }
    return result;
}

Tensor quantized_batch_norm_relu_cpu(
    const Tensor& input, const std::optional<Tensor>& weight, const std::optional<Tensor>& bias,
    const Tensor& mean, const Tensor& var, double eps, double output_scale, int64_t output_zero_point) {
    return quant::batch_norm_cpu(input, weight, bias, mean, var,
        eps, output_scale, output_zero_point, true);
}

TENSORPLAY_LIBRARY_IMPL(CPU, QuantPacked) {
    m.impl("quantized_batch_norm_relu", quantized_batch_norm_relu_cpu);
    m.impl("_quantized_weight_prepack", _quantized_weight_prepack_cpu);
    m.impl("_quantized_packed_run", _quantized_packed_run_cpu);
}
} // namespace tensorplay::cpu
