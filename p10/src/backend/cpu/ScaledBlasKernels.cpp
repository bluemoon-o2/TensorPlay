// Host kernels for scaled narrow-format matrix multiplication (_scaled_mm).

#include "Dispatcher.h"
#include "DType.h"
#include "Exception.h"
#include "Float8_e4m3fn.h"
#include "Float8_e4m3fnuz.h"
#include "Float8_e5m2.h"
#include "Float8_e5m2fnuz.h"
#include "Parallel.h"
#include "Tensor.h"

#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

#ifdef USE_MKL
#include <mkl.h>
#elif defined(USE_BLAS)
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif

namespace tensorplay {
namespace cpu {

namespace {

enum class ScalingMode {
    TensorWise,
    RowWise,
};

ScalingMode resolve_scaling_mode(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b) {
    TP_CHECK_VALUE(
        scale_a.dtype() == DType::Float32 && scale_b.dtype() == DType::Float32,
        "_scaled_mm: scale_a and scale_b must be float32, got ",
        scale_a.dtype(), " and ", scale_b.dtype());

    if (scale_a.numel() == 1 && scale_b.numel() == 1) {
        return ScalingMode::TensorWise;
    }

    const int64_t M = mat1.size(0);
    const int64_t N = mat2.size(1);
    const bool a_rowwise =
        scale_a.dim() == 2 && scale_a.size(0) == M && scale_a.size(1) == 1 &&
        scale_a.stride(1) == 1;
    const bool b_rowwise =
        scale_b.dim() == 2 && scale_b.size(0) == 1 && scale_b.size(1) == N &&
        scale_b.stride(1) == 1;
    if (a_rowwise && b_rowwise) {
        return ScalingMode::RowWise;
    }

    TP_THROW(
        ValueError,
        "_scaled_mm: unsupported scale shapes; expected scalar tensor-wise "
        "scales or row-wise scales of shapes (",
        M, ", 1) and (1, ", N, ")");
}

void check_scaled_mm_cpu_args(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& scale_result,
    std::optional<DType> out_dtype,
    const Tensor& out) {
    TP_CHECK(mat1.dim() == 2, "_scaled_mm: mat1 must be a 2-D matrix, got ",
             mat1.dim(), "-D");
    TP_CHECK(mat2.dim() == 2, "_scaled_mm: mat2 must be a 2-D matrix, got ",
             mat2.dim(), "-D");
    TP_CHECK(mat1.size(1) == mat2.size(0),
             "_scaled_mm: mat1 and mat2 shapes cannot be multiplied (",
             mat1.size(0), "x", mat1.size(1), " and ",
             mat2.size(0), "x", mat2.size(1), ")");
    TP_CHECK_VALUE(
        isFloat8Type(mat1.dtype()) && isFloat8Type(mat2.dtype()),
        "_scaled_mm: mat1 and mat2 must be float8 types, got ",
        mat1.dtype(), " and ", mat2.dtype());
    TP_CHECK_VALUE(
        !out_dtype.has_value() || *out_dtype == out.dtype(),
        "_scaled_mm: out_dtype must match output matrix dtype");
    TP_CHECK(
        !scale_result.has_value() ||
            (scale_result->numel() == 1 &&
             scale_result->dtype() == DType::Float32),
        "_scaled_mm: scale_result must be a single float32 element");
    TP_CHECK(
        !bias.has_value() || bias->numel() == mat2.size(1),
        "_scaled_mm: bias must have ", mat2.size(1), " elements, got ",
        bias.has_value() ? bias->numel() : 0);

    TP_CHECK(
        mat1.device().is_cpu() && mat2.device().is_cpu() &&
            scale_a.device().is_cpu() && scale_b.device().is_cpu() &&
            out.device().is_cpu() &&
            (!bias.has_value() || bias->device().is_cpu()) &&
            (!scale_result.has_value() || scale_result->device().is_cpu()),
        "_scaled_mm: all tensors must reside on CPU");
}

template <typename Fp8T>
const float* build_fp8_lut() {
    static const std::array<float, 256> lut = []() {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) {
            t[static_cast<size_t>(i)] =
                static_cast<float>(Fp8T::from_bits(static_cast<uint8_t>(i)));
        }
        return t;
    }();
    return lut.data();
}

const float* fp8_lut_for_dtype(DType dt) {
    switch (dt) {
        case DType::Float8_e4m3fn:
            return build_fp8_lut<Float8_e4m3fn>();
        case DType::Float8_e5m2:
            return build_fp8_lut<Float8_e5m2>();
        case DType::Float8_e4m3fnuz:
            return build_fp8_lut<Float8_e4m3fnuz>();
        case DType::Float8_e5m2fnuz:
            return build_fp8_lut<Float8_e5m2fnuz>();
        default:
            return nullptr;
    }
}

inline void dequant_fp8_linear(const uint8_t* src, float* dst, int64_t n,
                               const float* lut) {
    auto run_range = [&](int64_t begin, int64_t end) {
        int64_t i = begin;
        for (; i + 4 <= end; i += 4) {
            dst[i + 0] = lut[src[i + 0]];
            dst[i + 1] = lut[src[i + 1]];
            dst[i + 2] = lut[src[i + 2]];
            dst[i + 3] = lut[src[i + 3]];
        }
        for (; i < end; ++i) {
            dst[i] = lut[src[i]];
        }
    };
    if (n >= 65536) {
        parallel::parallel_for(0, n, 16384, run_range);
    } else {
        run_range(0, n);
    }
}

// Dequantizes a 2-D float8 matrix into `buf` without transposing column-major
// views; sets `out_trans` and `out_ld` for row-major BLAS consumption.
void dequant_fp8_2d(const Tensor& mat, std::vector<float>& buf,
                    bool& out_trans, int& out_ld) {
    const int64_t R = mat.size(0);
    const int64_t C = mat.size(1);
    const int64_t total = R * C;
    const int64_t s0 = mat.stride(0);
    const int64_t s1 = mat.stride(1);
    const float* lut = fp8_lut_for_dtype(mat.dtype());
    const auto* src = reinterpret_cast<const uint8_t*>(mat.data_ptr());
    buf.resize(static_cast<size_t>(total));
    float* dst = buf.data();

    if (s1 == 1 && (s0 == C || R == 1)) {
        dequant_fp8_linear(src, dst, total, lut);
        out_trans = false;
        out_ld = static_cast<int>(C);
    } else if (s0 == 1 && (s1 == R || C == 1)) {
        // Storage is contiguous (C, R) row-major, i.e., transpose of (R, C).
        dequant_fp8_linear(src, dst, total, lut);
        out_trans = true;
        out_ld = static_cast<int>(R);
    } else {
        for (int64_t r = 0; r < R; ++r) {
            const uint8_t* row_src = src + r * s0;
            float* row_dst = dst + r * C;
            for (int64_t c = 0; c < C; ++c) {
                row_dst[c] = lut[row_src[c * s1]];
            }
        }
        out_trans = false;
        out_ld = static_cast<int>(C);
    }
}

}  // namespace

Tensor& _scaled_mm_out_cpu(
    const Tensor& self,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& scale_result,
    std::optional<DType> out_dtype,
    bool /*use_fast_accum*/,
    Tensor& out) {
    check_scaled_mm_cpu_args(
        self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, out);
    const ScalingMode mode = resolve_scaling_mode(self, mat2, scale_a, scale_b);

    const int64_t M = self.size(0);
    const int64_t K = self.size(1);
    const int64_t N = mat2.size(1);
    const std::vector<int64_t> target_shape{M, N};
    if (static_cast<std::vector<int64_t>>(out.shape()) != target_shape) {
        out.resize_(target_shape);
    }

    if (M == 0 || K == 0 || N == 0) {
        if (K == 0 && out.numel() > 0) {
            out.zero_();
        }
        return out;
    }

#if defined(USE_MKL) || defined(USE_BLAS)
    if (fp8_lut_for_dtype(self.dtype()) != nullptr &&
        fp8_lut_for_dtype(mat2.dtype()) != nullptr &&
        M <= INT_MAX && N <= INT_MAX && K <= INT_MAX) {
        static thread_local std::vector<float> buf_a;
        static thread_local std::vector<float> buf_b;
        static thread_local std::vector<float> buf_c;

        bool trans_a = false;
        bool trans_b = false;
        int ld_a = 0;
        int ld_b = 0;
        dequant_fp8_2d(self, buf_a, trans_a, ld_a);
        dequant_fp8_2d(mat2, buf_b, trans_b, ld_b);

        float alpha = 1.0f;
        if (mode == ScalingMode::TensorWise) {
            const float sa = scale_a.item<float>();
            const float sb = scale_b.item<float>();
            const float prod = sa * sb;
            if (std::isfinite(prod) &&
                (prod != 0.0f || sa == 0.0f || sb == 0.0f)) {
                alpha = prod;
            } else {
                for (float& v : buf_a) v *= sa;
                for (float& v : buf_b) v *= sb;
            }
        }

        const bool direct_out =
            (out.dtype() == DType::Float32 && out.is_contiguous());
        float* c_ptr = nullptr;
        if (direct_out) {
            c_ptr = out.data_ptr<float>();
        } else {
            buf_c.resize(static_cast<size_t>(M * N));
            c_ptr = buf_c.data();
        }

        cblas_sgemm(
            CblasRowMajor,
            trans_a ? CblasTrans : CblasNoTrans,
            trans_b ? CblasTrans : CblasNoTrans,
            static_cast<int>(M),
            static_cast<int>(N),
            static_cast<int>(K),
            alpha,
            buf_a.data(),
            ld_a,
            buf_b.data(),
            ld_b,
            0.0f,
            c_ptr,
            static_cast<int>(N));

        if (mode == ScalingMode::RowWise) {
            Tensor sa_c = scale_a.is_contiguous() ? scale_a : scale_a.contiguous();
            Tensor sb_c = scale_b.is_contiguous() ? scale_b : scale_b.contiguous();
            const float* sa_p = sa_c.data_ptr<float>();
            const float* sb_p = sb_c.data_ptr<float>();
            auto scale_rows = [&](int64_t r_begin, int64_t r_end) {
                for (int64_t i = r_begin; i < r_end; ++i) {
                    const float sai = sa_p[i];
                    float* row = c_ptr + i * N;
                    for (int64_t j = 0; j < N; ++j) {
                        row[j] *= sai * sb_p[j];
                    }
                }
            };
            if (M * N >= 65536) {
                parallel::parallel_for(0, M, std::max<int64_t>(1, 16384 / N), scale_rows);
            } else {
                scale_rows(0, M);
            }
        }

        if (bias.has_value()) {
            Tensor b_f = (bias->dtype() == DType::Float32 && bias->is_contiguous())
                             ? *bias
                             : bias->to(DType::Float32).contiguous();
            const float* bp = b_f.data_ptr<float>();
            for (int64_t i = 0; i < M; ++i) {
                float* row = c_ptr + i * N;
                for (int64_t j = 0; j < N; ++j) {
                    row[j] += bp[j];
                }
            }
        }

        if (isFloat8Type(out.dtype()) && scale_result.has_value()) {
            const float sr = scale_result->item<float>();
            const int64_t total = M * N;
            for (int64_t i = 0; i < total; ++i) {
                c_ptr[i] *= sr;
            }
        }

        if (!direct_out) {
            Tensor acc = Tensor::empty({M, N}, DType::Float32, out.device());
            std::memcpy(acc.data_ptr<float>(), c_ptr,
                        static_cast<size_t>(M * N) * sizeof(float));
            out.copy_(acc);
        }
        return out;
    }
#endif

    Tensor fp32_a = self.contiguous().to(DType::Float32);
    Tensor fp32_b = mat2.contiguous().to(DType::Float32);
    if (mode == ScalingMode::TensorWise) {
        fp32_a = fp32_a.mul(Scalar(scale_a.item<float>()));
        fp32_b = fp32_b.mul(Scalar(scale_b.item<float>()));
    } else {
        fp32_a = fp32_a.mul(scale_a);
        fp32_b = fp32_b.mul(scale_b);
    }

    Tensor acc = fp32_a.mm(fp32_b);
    if (bias.has_value()) {
        acc = acc.add(bias->to(DType::Float32).reshape({1, N}));
    }

    if (isFloat8Type(out.dtype()) && scale_result.has_value()) {
        acc = acc.mul(Scalar(scale_result->item<float>()));
    }

    out.copy_(acc.to(out.dtype()));
    return out;
}

Tensor _scaled_mm_cpu(
    const Tensor& self,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& scale_result,
    std::optional<DType> out_dtype,
    bool use_fast_accum) {
    const DType resolved_out_dtype = out_dtype.value_or(self.dtype());
    Tensor out = (self.dim() == 2 && mat2.dim() == 2)
                     ? Tensor::empty({self.size(0), mat2.size(1)},
                                     resolved_out_dtype, self.device())
                     : Tensor::empty({0}, resolved_out_dtype, self.device());
    return _scaled_mm_out_cpu(
        self, mat2, scale_a, scale_b, bias, scale_result, out_dtype,
        use_fast_accum, out);
}

namespace {

bool is_grouped_mm_float_dtype(DType dt) {
    return dt == DType::Float32 || dt == DType::Float64 ||
           dt == DType::Float16 || dt == DType::BFloat16;
}

std::vector<int64_t> read_cpu_offsets(const Tensor& offs, int64_t expected_len,
                                      int64_t limit, const char* op) {
    TP_CHECK_VALUE(offs.device().is_cpu(), op, ": offs must reside on CPU");
    TP_CHECK_VALUE(offs.dim() == 1, op, ": offs must be 1D, got ", offs.dim(), "D");
    TP_CHECK_VALUE(offs.dtype() == DType::Int32 || offs.dtype() == DType::Int64,
                   op, ": offs must be int32 or int64");
    const int64_t G = offs.size(0);
    if (expected_len >= 0) {
        TP_CHECK_VALUE(G == expected_len, op, ": offs length must be ",
                       expected_len, ", got ", G);
    }
    const Tensor offs_c = offs.is_contiguous() ? offs : offs.contiguous();
    std::vector<int64_t> ends(static_cast<size_t>(G));
    int64_t prev = 0;
    for (int64_t g = 0; g < G; ++g) {
        const int64_t e =
            offs_c.dtype() == DType::Int32
                ? static_cast<int64_t>(offs_c.data_ptr<int32_t>()[g])
                : offs_c.data_ptr<int64_t>()[g];
        TP_CHECK_VALUE(e >= prev && e <= limit, op,
                       ": offs must be non-decreasing in [0, ", limit,
                       "], got offs[", g, "]=", e);
        ends[static_cast<size_t>(g)] = e;
        prev = e;
    }
    return ends;
}

Tensor reshape_left_scale_cpu(const Tensor& scale, bool is_3d,
                              int64_t G, int64_t M) {
    const Tensor sc = scale.contiguous();
    if (sc.numel() == 1) {
        return is_3d ? sc.reshape({1, 1, 1}) : sc.reshape({1, 1});
    }
    if (!is_3d) {
        if ((sc.dim() == 1 && sc.size(0) == M) ||
            (sc.dim() == 2 && sc.size(0) == M && sc.size(1) == 1)) {
            return sc.reshape({M, 1});
        }
    } else {
        if ((sc.dim() == 2 && sc.size(0) == G && sc.size(1) == M) ||
            (sc.dim() == 3 && sc.size(0) == G && sc.size(1) == M && sc.size(2) == 1)) {
            return sc.reshape({G, M, 1});
        }
        if ((sc.dim() == 2 && sc.size(0) == 1 && sc.size(1) == M) ||
            (sc.dim() == 2 && sc.size(0) == M && sc.size(1) == 1) ||
            (sc.dim() == 3 && sc.size(0) == 1 && sc.size(1) == M && sc.size(2) == 1) ||
            (sc.dim() == 1 && sc.size(0) == M)) {
            return sc.reshape({1, M, 1});
        }
        if ((sc.dim() == 2 && sc.size(0) == G && sc.size(1) == 1) ||
            (sc.dim() == 3 && sc.size(0) == G && sc.size(1) == 1 && sc.size(2) == 1) ||
            (sc.dim() == 1 && sc.size(0) == G)) {
            return sc.reshape({G, 1, 1});
        }
    }
    TP_THROW(ValueError,
             "_scaled_grouped_mm: incompatible scale_a shape for mat_a");
}

Tensor reshape_right_scale_cpu(const Tensor& scale, bool is_3d,
                               int64_t G, int64_t N) {
    const Tensor sc = scale.contiguous();
    if (sc.numel() == 1) {
        return is_3d ? sc.reshape({1, 1, 1}) : sc.reshape({1, 1});
    }
    if (!is_3d) {
        if ((sc.dim() == 1 && sc.size(0) == N) ||
            (sc.dim() == 2 && sc.size(0) == 1 && sc.size(1) == N)) {
            return sc.reshape({1, N});
        }
    } else {
        if ((sc.dim() == 2 && sc.size(0) == G && sc.size(1) == N) ||
            (sc.dim() == 3 && sc.size(0) == G && sc.size(1) == 1 && sc.size(2) == N)) {
            return sc.reshape({G, 1, N});
        }
        if ((sc.dim() == 2 && sc.size(0) == 1 && sc.size(1) == N) ||
            (sc.dim() == 3 && sc.size(0) == 1 && sc.size(1) == 1 && sc.size(2) == N) ||
            (sc.dim() == 1 && sc.size(0) == N)) {
            return sc.reshape({1, 1, N});
        }
        if ((sc.dim() == 2 && sc.size(0) == G && sc.size(1) == 1) ||
            (sc.dim() == 3 && sc.size(0) == G && sc.size(1) == 1 && sc.size(2) == 1) ||
            (sc.dim() == 1 && sc.size(0) == G)) {
            return sc.reshape({G, 1, 1});
        }
    }
    TP_THROW(ValueError,
             "_scaled_grouped_mm: incompatible scale_b shape for mat_b");
}

Tensor reshape_2d2d_scale_cpu(const Tensor& scale, int64_t G, int64_t free_dim,
                              bool is_left) {
    const Tensor sc = scale.contiguous();
    if (sc.numel() == 1) {
        return sc.reshape({1, 1, 1});
    }
    const bool per_group_rowwise =
        (sc.dim() == 2 && sc.size(0) == G && sc.size(1) == free_dim) ||
        (sc.dim() == 1 && G > 1 && sc.size(0) == G * free_dim) ||
        (is_left && sc.dim() == 3 && sc.size(0) == G &&
         sc.size(1) == free_dim && sc.size(2) == 1) ||
        (!is_left && sc.dim() == 3 && sc.size(0) == G &&
         sc.size(1) == 1 && sc.size(2) == free_dim);
    if (per_group_rowwise) {
        return is_left ? sc.reshape({G, free_dim, 1})
                       : sc.reshape({G, 1, free_dim});
    }
    const bool shared_rowwise =
        (sc.dim() == 1 && sc.size(0) == free_dim) ||
        (sc.dim() == 2 && sc.size(0) == 1 && sc.size(1) == free_dim) ||
        (is_left && sc.dim() == 2 && sc.size(0) == free_dim && sc.size(1) == 1) ||
        (is_left && sc.dim() == 3 && sc.size(0) == 1 &&
         sc.size(1) == free_dim && sc.size(2) == 1) ||
        (!is_left && sc.dim() == 3 && sc.size(0) == 1 &&
         sc.size(1) == 1 && sc.size(2) == free_dim);
    if (shared_rowwise) {
        return is_left ? sc.reshape({1, free_dim, 1})
                       : sc.reshape({1, 1, free_dim});
    }
    const bool per_group_tensorwise =
        (sc.dim() == 1 && sc.size(0) == G) ||
        (sc.dim() == 2 && sc.size(0) == G && sc.size(1) == 1) ||
        (sc.dim() == 3 && sc.size(0) == G && sc.size(1) == 1 && sc.size(2) == 1);
    if (per_group_tensorwise) {
        return sc.reshape({G, 1, 1});
    }
    TP_THROW(ValueError,
             "_scaled_grouped_mm: incompatible scale shape for 2D x 2D grouped GEMM");
}

}  // namespace

Tensor _grouped_mm_cpu(
    const Tensor& self,
    const Tensor& mat2,
    const std::optional<Tensor>& offs,
    const std::optional<Tensor>& bias,
    std::optional<DType> out_dtype) {
    TP_CHECK_VALUE(!bias.has_value(), "_grouped_mm: bias is not supported");
    TP_CHECK(self.device().is_cpu() && mat2.device().is_cpu(),
             "_grouped_mm: operands must reside on CPU");
    TP_CHECK_VALUE(
        is_grouped_mm_float_dtype(self.dtype()) &&
            is_grouped_mm_float_dtype(mat2.dtype()),
        "_grouped_mm: expected floating-point tensors, got ",
        self.dtype(), " and ", mat2.dtype());
    TP_CHECK_VALUE(self.dtype() == mat2.dtype(),
                   "_grouped_mm: self and mat2 must have the same dtype");
    TP_CHECK_VALUE(self.dim() == 2 || self.dim() == 3,
                   "_grouped_mm: self must be 2D or 3D, got ", self.dim(), "D");
    TP_CHECK_VALUE(mat2.dim() == 2 || mat2.dim() == 3,
                   "_grouped_mm: mat2 must be 2D or 3D, got ", mat2.dim(), "D");

    const bool a_is_2d = self.dim() == 2;
    const bool b_is_2d = mat2.dim() == 2;
    TP_CHECK_VALUE(
        offs.has_value() == (a_is_2d || b_is_2d),
        "_grouped_mm: offs must be provided iff at least one operand is 2D");
    const DType resolved_out_dtype = out_dtype.value_or(self.dtype());
    TP_CHECK_VALUE(is_grouped_mm_float_dtype(resolved_out_dtype),
                   "_grouped_mm: unsupported out_dtype ", resolved_out_dtype);

    Tensor out;
    if (a_is_2d && !b_is_2d) {
        // 2D x 3D: [M, K] x [G, K, N] -> [M, N]
        const int64_t M = self.size(0);
        const int64_t K = self.size(1);
        const int64_t G = mat2.size(0);
        const int64_t N = mat2.size(2);
        TP_CHECK_VALUE(mat2.size(1) == K,
                       "_grouped_mm: contraction dimensions must match");
        const auto ends = read_cpu_offsets(*offs, G, M, "_grouped_mm");
        out = Tensor::empty({M, N}, self.dtype(), self.device());
        if (out.numel() > 0) out.zero_();
        if (K > 0 && N > 0) {
            int64_t start = 0;
            for (int64_t g = 0; g < G; ++g) {
                const int64_t end = ends[static_cast<size_t>(g)];
                if (end > start) {
                    out.slice(0, start, end)
                        .copy_(self.slice(0, start, end).mm(mat2.select(0, g)));
                }
                start = end;
            }
        }
    } else if (!a_is_2d && b_is_2d) {
        // 3D x 2D: [G, M, K] x [K, N] -> [M, N]
        const int64_t G = self.size(0);
        const int64_t M = self.size(1);
        const int64_t K = self.size(2);
        const int64_t N = mat2.size(1);
        TP_CHECK_VALUE(mat2.size(0) == K,
                       "_grouped_mm: contraction dimensions must match");
        const auto ends = read_cpu_offsets(*offs, G, N, "_grouped_mm");
        out = Tensor::empty({M, N}, self.dtype(), self.device());
        if (out.numel() > 0) out.zero_();
        if (K > 0 && M > 0) {
            int64_t start = 0;
            for (int64_t g = 0; g < G; ++g) {
                const int64_t end = ends[static_cast<size_t>(g)];
                if (end > start) {
                    out.slice(1, start, end)
                        .copy_(self.select(0, g).mm(mat2.slice(1, start, end)));
                }
                start = end;
            }
        }
    } else if (a_is_2d && b_is_2d) {
        // 2D x 2D: [M, K_total] x [K_total, N], offs[G] -> [G, M, N]
        const int64_t M = self.size(0);
        const int64_t K = self.size(1);
        const int64_t N = mat2.size(1);
        TP_CHECK_VALUE(mat2.size(0) == K,
                       "_grouped_mm: contraction dimensions must match");
        const auto ends = read_cpu_offsets(*offs, -1, K, "_grouped_mm");
        const int64_t G = static_cast<int64_t>(ends.size());
        out = Tensor::empty({G, M, N}, self.dtype(), self.device());
        if (out.numel() > 0) out.zero_();
        if (M > 0 && N > 0) {
            int64_t start = 0;
            for (int64_t g = 0; g < G; ++g) {
                const int64_t end = ends[static_cast<size_t>(g)];
                if (end > start) {
                    out.select(0, g).copy_(
                        self.slice(1, start, end).mm(mat2.slice(0, start, end)));
                }
                start = end;
            }
        }
    } else {
        // 3D x 3D: [G, M, K] x [G, K, N] -> [G, M, N]
        TP_CHECK_VALUE(self.size(0) == mat2.size(0),
                       "_grouped_mm: batch dimensions must match");
        TP_CHECK_VALUE(self.size(2) == mat2.size(1),
                       "_grouped_mm: contraction dimensions must match");
        out = self.bmm(mat2);
    }

    return out.dtype() == resolved_out_dtype ? out : out.to(resolved_out_dtype);
}

Tensor _scaled_grouped_mm_cpu(
    const Tensor& self,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& offs,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& scale_result,
    std::optional<DType> out_dtype,
    bool /*use_fast_accum*/) {
    TP_CHECK_VALUE(!bias.has_value(),
                   "_scaled_grouped_mm: bias is not supported");
    TP_CHECK(self.device().is_cpu() && mat2.device().is_cpu() &&
                 scale_a.device().is_cpu() && scale_b.device().is_cpu() &&
                 (!scale_result.has_value() || scale_result->device().is_cpu()),
             "_scaled_grouped_mm: all tensors must reside on CPU");
    TP_CHECK_VALUE(isFloat8Type(self.dtype()) && isFloat8Type(mat2.dtype()),
                   "_scaled_grouped_mm: self and mat2 must be float8 types, got ",
                   self.dtype(), " and ", mat2.dtype());
    TP_CHECK_VALUE(
        scale_a.dtype() == DType::Float32 && scale_b.dtype() == DType::Float32,
        "_scaled_grouped_mm: scale_a and scale_b must be float32, got ",
        scale_a.dtype(), " and ", scale_b.dtype());
    TP_CHECK_VALUE(self.dim() == 2 || self.dim() == 3,
                   "_scaled_grouped_mm: self must be 2D or 3D");
    TP_CHECK_VALUE(mat2.dim() == 2 || mat2.dim() == 3,
                   "_scaled_grouped_mm: mat2 must be 2D or 3D");
    if (scale_result.has_value()) {
        TP_CHECK_VALUE(scale_result->numel() == 1 &&
                           scale_result->dtype() == DType::Float32,
                       "_scaled_grouped_mm: scale_result must be a single float32 element");
    }
    const bool a_is_2d = self.dim() == 2;
    const bool b_is_2d = mat2.dim() == 2;
    TP_CHECK_VALUE(
        offs.has_value() == (a_is_2d || b_is_2d),
        "_scaled_grouped_mm: offs must be provided iff at least one operand is 2D");
    if (offs.has_value()) {
        TP_CHECK_VALUE(offs->dim() == 1,
                       "_scaled_grouped_mm: offs must be 1D, got ",
                       offs->dim(), "D");
    }

    const DType resolved_out_dtype = out_dtype.value_or(DType::BFloat16);
    TP_CHECK_VALUE(is_grouped_mm_float_dtype(resolved_out_dtype),
                   "_scaled_grouped_mm: unsupported out_dtype ",
                   resolved_out_dtype);

    Tensor a_f = self.contiguous().to(DType::Float32);
    Tensor b_f = mat2.contiguous().to(DType::Float32);
    Tensor acc;
    if (a_is_2d && !b_is_2d) {
        const int64_t M = self.size(0);
        const int64_t G = mat2.size(0);
        const int64_t N = mat2.size(2);
        a_f = a_f.mul(reshape_left_scale_cpu(scale_a, false, 1, M));
        b_f = b_f.mul(reshape_right_scale_cpu(scale_b, true, G, N));
        acc = _grouped_mm_cpu(a_f, b_f, offs, std::nullopt, DType::Float32);
    } else if (!a_is_2d && b_is_2d) {
        const int64_t G = self.size(0);
        const int64_t M = self.size(1);
        const int64_t N = mat2.size(1);
        a_f = a_f.mul(reshape_left_scale_cpu(scale_a, true, G, M));
        b_f = b_f.mul(reshape_right_scale_cpu(scale_b, false, 1, N));
        acc = _grouped_mm_cpu(a_f, b_f, offs, std::nullopt, DType::Float32);
    } else if (a_is_2d && b_is_2d) {
        const int64_t M = self.size(0);
        const int64_t N = mat2.size(1);
        const int64_t G = offs->size(0);
        Tensor sa = reshape_2d2d_scale_cpu(scale_a, G, M, true);
        Tensor sb = reshape_2d2d_scale_cpu(scale_b, G, N, false);
        acc = _grouped_mm_cpu(a_f, b_f, offs, std::nullopt, DType::Float32);
        acc = acc.mul(sa).mul(sb);
    } else {
        const int64_t G = self.size(0);
        const int64_t M = self.size(1);
        const int64_t N = mat2.size(2);
        a_f = a_f.mul(reshape_left_scale_cpu(scale_a, true, G, M));
        b_f = b_f.mul(reshape_right_scale_cpu(scale_b, true, G, N));
        acc = _grouped_mm_cpu(a_f, b_f, std::nullopt, std::nullopt, DType::Float32);
    }

    if (scale_result.has_value()) {
        acc = acc.mul(Scalar(scale_result->item<float>()));
    }
    return acc.dtype() == resolved_out_dtype ? acc : acc.to(resolved_out_dtype);
}

TENSORPLAY_LIBRARY_IMPL(CPU, ScaledBlasKernels) {
    m.impl("_scaled_mm", _scaled_mm_cpu);
    m.impl("_scaled_mm.out", _scaled_mm_out_cpu);
    m.impl("_grouped_mm", _grouped_mm_cpu);
    m.impl("_scaled_grouped_mm", _scaled_grouped_mm_cpu);
}

}  // namespace cpu
}  // namespace tensorplay
