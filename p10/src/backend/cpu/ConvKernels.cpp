#include "Tensor.h"
#include "Convolution.h"
#include "TensorImpl.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "Parallel.h"
#include "Context.h"
#include "OneDNNContext.h"
#include "Allocator.h"
#include "GradMode.h"
#include <memory>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <iostream>
#include <mutex>
#include <unordered_map>
#include <string>
#include <sstream>
#include <tuple>
#include <chrono>
#include <cstdlib>

#ifdef USE_MKL
#include <mkl.h>
#elif defined(USE_BLAS)
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define TP_CONV_CPU_X86_AVX2 1
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#ifdef USE_ONEDNN
struct ConvKey {
    int64_t n, ic, ih, iw;
    int64_t oc, kh, kw;
    int64_t oh, ow;
    int64_t sh, sw;
    int64_t ph_t, ph_b, pw_l, pw_r;
    int64_t dh, dw;
    int64_t groups;
    bool has_bias;
    bool fused_relu = false;
    // Activations are handed to the primitive in NHWC order; a primitive
    // built for that order is a different primitive from the one built for
    // the engine's own choice.
    bool nhwc = false;
    // Element type of src/weights/dst as a oneDNN data_type tag; f32, f16
    // and bf16 convolutions each build their own primitives.
    int dt = 0;
    int type; // 0: fwd, 1: bwd_data, 2: bwd_weights, 4: deconv fwd, 6: deconv bwd_w
    // Depth fields (3d convolutions / deconvolutions); defaulted so 2d keys
    // keep working without touching them.
    int64_t id = 1, od = 1, kd = 1;
    int64_t sd = 1;
    int64_t pd_f = 0, pd_k = 0;
    int64_t dd = 1;

    bool operator==(const ConvKey& other) const {
        return n == other.n && ic == other.ic && ih == other.ih && iw == other.iw &&
               oc == other.oc && kh == other.kh && kw == other.kw &&
               oh == other.oh && ow == other.ow &&
               sh == other.sh && sw == other.sw &&
               ph_t == other.ph_t && ph_b == other.ph_b && pw_l == other.pw_l && pw_r == other.pw_r &&
               dh == other.dh && dw == other.dw &&
               groups == other.groups && has_bias == other.has_bias &&
               fused_relu == other.fused_relu && nhwc == other.nhwc &&
               dt == other.dt &&
               type == other.type &&
               id == other.id && od == other.od && kd == other.kd &&
               sd == other.sd && pd_f == other.pd_f && pd_k == other.pd_k &&
               dd == other.dd;
    }
};

namespace std {
    template<> struct hash<ConvKey> {
        size_t operator()(const ConvKey& k) const {
            size_t h = 0;
            auto hc = [&](size_t val) {
                h ^= val + 0x9e3779b9 + (h << 6) + (h >> 2);
            };
            hc(k.n); hc(k.ic); hc(k.ih); hc(k.iw);
            hc(k.oc); hc(k.kh); hc(k.kw);
            hc(k.oh); hc(k.ow);
            hc(k.sh); hc(k.sw);
            hc(k.ph_t); hc(k.ph_b); hc(k.pw_l); hc(k.pw_r);
            hc(k.dh); hc(k.dw);
            hc(k.groups); hc(k.has_bias); hc(k.fused_relu); hc(k.nhwc);
            hc(k.dt); hc(k.type);
            hc(k.id); hc(k.od); hc(k.kd); hc(k.sd); hc(k.pd_f); hc(k.pd_k); hc(k.dd);
            return h;
        }
    };
}
#endif

namespace tensorplay {
namespace cpu {
using namespace tensorplay::parallel;

#ifdef USE_ONEDNN
using namespace dnnl;
#endif

// Forward declaration of mm_kernel from LinearAlgebraKernels.cpp
Tensor mm_kernel(const Tensor& self, const Tensor& mat2);

// Forward declaration from PadKernels.cpp
Tensor constant_pad_nd_cpu(const Tensor& self, const std::vector<int64_t>& pad, const Scalar& value);

// Naive Float64 conv drivers and helpers, defined near the bottom of this
// file but used by the conv paths above.
static bool conv_is_low_precision(DType d);
template <typename T> static Tensor conv_grad_bias_generic(const Tensor& grad_output);
static Tensor slow_conv2d_forward(const Tensor& input, const Tensor& weight, const Tensor& bias,
                                  const std::vector<int64_t>& stride,
                                  const std::vector<int64_t>& padding,
                                  const std::vector<int64_t>& dilation,
                                  int64_t groups, bool fused_relu);
static Tensor slow_conv2d_grad_input(const Tensor& grad_output, const Tensor& input, const Tensor& weight,
                                     const std::vector<int64_t>& stride,
                                     const std::vector<int64_t>& padding,
                                     const std::vector<int64_t>& dilation,
                                     int64_t groups);
static Tensor slow_conv2d_grad_weight(const Tensor& grad_output, const Tensor& input, const Tensor& weight,
                                      const std::vector<int64_t>& stride,
                                      const std::vector<int64_t>& padding,
                                      const std::vector<int64_t>& dilation,
                                      int64_t groups);
static Tensor slow_conv3d_forward(const Tensor& input, const Tensor& weight, const Tensor& bias,
                                  const std::vector<int64_t>& stride,
                                  const std::vector<int64_t>& padding,
                                  const std::vector<int64_t>& dilation,
                                  int64_t groups);
static Tensor slow_conv3d_grad_input(const Tensor& grad_output, const Tensor& input, const Tensor& weight,
                                     const std::vector<int64_t>& stride,
                                     const std::vector<int64_t>& padding,
                                     const std::vector<int64_t>& dilation,
                                     int64_t groups);
static Tensor slow_conv3d_grad_weight(const Tensor& grad_output, const Tensor& input, const Tensor& weight,
                                      const std::vector<int64_t>& stride,
                                      const std::vector<int64_t>& padding,
                                      const std::vector<int64_t>& dilation,
                                      int64_t groups);
static Tensor conv_transpose2d_naive(const Tensor& input, const Tensor& weight, const Tensor& bias,
                                     const std::vector<int64_t>& stride,
                                     const std::vector<int64_t>& padding,
                                     const std::vector<int64_t>& output_padding,
                                     int64_t groups, const std::vector<int64_t>& dilation);
static Tensor conv_transpose3d_naive(const Tensor& input, const Tensor& weight, const Tensor& bias,
                                     const std::vector<int64_t>& stride,
                                     const std::vector<int64_t>& padding,
                                     const std::vector<int64_t>& output_padding,
                                     int64_t groups, const std::vector<int64_t>& dilation);

// oneDNN matmul-primitive based GEMM.
//
// dnnl_sgemm (the raw BLAS-style API) cannot be used: in oneDNN 3.4.1 the JIT
// AVX2 "nocopy" gemm driver corrupts the heap for every small-N shape
// (N <= ~128), and the conv kernels always call GEMM with N == C_out_group,
// which is small. The matmul primitive is a fully supported path with its own
// kernels and is correct for all shapes (verified standalone and in-tree).
// Every gemm_direct call site passes contiguous row-major matrices
// (lda == M or K, ldb == K or N, ldc == N), so plain 'ab' descs map 1:1.
namespace {
#ifdef USE_ONEDNN
struct MatmulGemmKey {
    bool transA, transB;
    int64_t M, N, K;
    bool operator==(const MatmulGemmKey& o) const {
        return transA == o.transA && transB == o.transB && M == o.M && N == o.N && K == o.K;
    }
};

struct MatmulGemmKeyHash {
    size_t operator()(const MatmulGemmKey& k) const {
        size_t h = std::hash<bool>{}(k.transA);
        h = h * 31 + std::hash<bool>{}(k.transB);
        h = h * 31 + std::hash<int64_t>{}(k.M);
        h = h * 31 + std::hash<int64_t>{}(k.N);
        h = h * 31 + std::hash<int64_t>{}(k.K);
        return h;
    }
};

struct MatmulGemmEntry {
    dnnl::matmul::primitive_desc pd;
    dnnl::matmul prim;
    dnnl::memory::desc user_src, user_wei, user_dst;
    dnnl::memory::desc exp_src, exp_wei, exp_dst;
    bool reorder_src = false, reorder_wei = false, reorder_dst = false;
};

struct MatmulGemmCache {
    std::mutex mtx;
    std::unordered_map<MatmulGemmKey, MatmulGemmEntry, MatmulGemmKeyHash> map;
};

void onednn_matmul_gemm(bool transA, bool transB, int64_t M, int64_t N, int64_t K,
                        float alpha, const float* A, int64_t lda,
                        const float* B, int64_t ldb,
                        float beta, float* C, int64_t ldc) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0 || alpha == 0.0f) {
        if (beta == 0.0f) {
            std::memset(C, 0, M * N * sizeof(float));
        } else if (beta != 1.0f) {
            for (int64_t i = 0; i < M * N; ++i) C[i] *= beta;
        }
        return;
    }

    auto& eng = OneDNNContext::get_engine();
    auto& s = OneDNNContext::get_stream();

    auto key = MatmulGemmKey{transA, transB, M, N, K};
    static MatmulGemmCache cache;

    MatmulGemmEntry* entry = nullptr;
    {
        std::lock_guard<std::mutex> lock(cache.mtx);
        auto it = cache.map.find(key);
        if (it == cache.map.end()) {
            MatmulGemmEntry e;
            dnnl::memory::dims src_dims = {M, K};
            dnnl::memory::dims wei_dims = {K, N};
            dnnl::memory::dims dst_dims = {M, N};
            // A transposed row-major matrix is expressed as a 'ba' plain desc
            // (the matrix is stored column-major). The pointer is the same.
            auto src_tag = transA ? dnnl::memory::format_tag::ba : dnnl::memory::format_tag::ab;
            auto wei_tag = transB ? dnnl::memory::format_tag::ba : dnnl::memory::format_tag::ab;
            e.user_src = dnnl::memory::desc(src_dims, dnnl::memory::data_type::f32, src_tag);
            e.user_wei = dnnl::memory::desc(wei_dims, dnnl::memory::data_type::f32, wei_tag);
            e.user_dst = dnnl::memory::desc(dst_dims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ab);
            try {
            e.pd = dnnl::matmul::primitive_desc(eng, e.user_src, e.user_wei, e.user_dst);
            } catch (dnnl::error& ex) {
                fprintf(stderr, "[gemm] pd FAIL transA=%d transB=%d M=%ld N=%ld K=%ld lda=%ld ldb=%ld ldc=%ld: %s\n",
                        (int)transA, (int)transB, (long)M, (long)N, (long)K, (long)lda, (long)ldb, (long)ldc, ex.what());
                throw;
            }
            e.exp_src = e.pd.src_desc();
            e.exp_wei = e.pd.weights_desc();
            e.exp_dst = e.pd.dst_desc();
            e.reorder_src = e.exp_src != e.user_src;
            e.reorder_wei = e.exp_wei != e.user_wei;
            e.reorder_dst = e.exp_dst != e.user_dst;
            e.prim = dnnl::matmul(e.pd);
            it = cache.map.emplace(key, std::move(e)).first;
        }
        entry = &it->second;
    }

    // The scratchpad is written by the primitive, so it must not be shared
    // between threads executing concurrently (conv kernels call this from
    // inside an OpenMP parallel region).
    thread_local std::unordered_map<MatmulGemmKey, dnnl::memory, MatmulGemmKeyHash> scratch;
    auto sit = scratch.find(key);
    if (sit == scratch.end()) {
        sit = scratch.emplace(key, dnnl::memory(entry->pd.scratchpad_desc(), eng)).first;
    }

    dnnl::memory src_mem(entry->user_src, eng, const_cast<float*>(A));
    dnnl::memory wei_mem(entry->user_wei, eng, const_cast<float*>(B));

    // Result buffer: the primitive computes dst = src * weights; the
    // alpha/beta combination is applied afterwards.  The direct path below
    // writes the user buffer, so the staging copy is only built for a caller
    // that actually needs the mix.
    int64_t out_count = M * N;

    Storage src_tmp, wei_tmp;
    if (entry->reorder_src) {
        src_tmp = Storage(entry->exp_src.get_size(), getAllocator(DeviceType::CPU));
        auto m = dnnl::memory(entry->exp_src, eng, src_tmp.data());
        dnnl::reorder(src_mem, m).execute(s, src_mem, m);
        src_mem = m;
    }
    if (entry->reorder_wei) {
        wei_tmp = Storage(entry->exp_wei.get_size(), getAllocator(DeviceType::CPU));
        auto m = dnnl::memory(entry->exp_wei, eng, wei_tmp.data());
        dnnl::reorder(wei_mem, m).execute(s, wei_mem, m);
        wei_mem = m;
    }

    // dst == C * 1.0 + 0.0 is the shape the 1x1 projection asks for, and
    // there the plain destination descriptor already matches the user buffer:
    // writing C directly drops a full-size staging buffer and the copy back.
    if (!entry->reorder_dst && alpha == 1.0f && beta == 0.0f) {
        dnnl::memory direct_dst(entry->user_dst, eng, C);
        entry->prim.execute(s, {
            {DNNL_ARG_SRC, src_mem},
            {DNNL_ARG_WEIGHTS, wei_mem},
            {DNNL_ARG_DST, direct_dst},
            {DNNL_ARG_SCRATCHPAD, sit->second},
        });
        s.wait();
        return;
    }

    std::vector<float> tmp(out_count, 0.0f);
    dnnl::memory tmp_mem(entry->user_dst, eng, tmp.data());

    entry->prim.execute(s, {
        {DNNL_ARG_SRC, src_mem},
        {DNNL_ARG_WEIGHTS, wei_mem},
        {DNNL_ARG_DST, tmp_mem},
        {DNNL_ARG_SCRATCHPAD, sit->second},
    });
    s.wait();

    if (beta == 0.0f) {
        if (alpha == 1.0f) {
            std::memcpy(C, tmp.data(), out_count * sizeof(float));
        } else {
            for (int64_t i = 0; i < out_count; ++i) C[i] = alpha * tmp[i];
        }
    } else {
        for (int64_t i = 0; i < out_count; ++i) C[i] = alpha * tmp[i] + beta * C[i];
    }
}
#endif // USE_ONEDNN
} // namespace

// Helper for GEMM (reuse from LinearAlgebraKernels logic implicitly or duplicate for now)
// We need a direct gemm call to avoid tensor overhead
void gemm_direct(bool transA, bool transB, int64_t M, int64_t N, int64_t K, float alpha, const float* A, int64_t lda, const float* B, int64_t ldb, float beta, float* C, int64_t ldc) {
    #if defined(USE_MKL) || defined(USE_BLAS)
        cblas_sgemm(CblasRowMajor, transA ? CblasTrans : CblasNoTrans, transB ? CblasTrans : CblasNoTrans, 
                    (int)M, (int)N, (int)K, alpha, A, (int)lda, B, (int)ldb, beta, C, (int)ldc);
    #elif defined(USE_ONEDNN)
        onednn_matmul_gemm(transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    #else
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                float sum = 0.0f;
                for (int64_t k = 0; k < K; ++k) {
                    const float a = transA ? A[k * lda + m] : A[m * lda + k];
                    const float b = transB ? B[n * ldb + k] : B[k * ldb + n];
                    sum += a * b;
                }
                if (beta == 0.0f) {
                    C[m * ldc + n] = alpha * sum;
                } else {
                    C[m * ldc + n] = beta * C[m * ldc + n] + alpha * sum;
                }
            }
        }
    #endif
}

// Helper to expand parameters
std::vector<int64_t> expand_param(const std::vector<int64_t>& param, int64_t expected_dim, const char* name) {
    if (param.size() == 1) {
        return std::vector<int64_t>(expected_dim, param[0]);
    } else if (param.size() == expected_dim) {
        return param;
    } else if (param.size() == expected_dim * 2) {
        // Support asymmetric padding (e.g., 2D padding with 4 values: top, bottom, left, right)
        return param;
    } else {
        TP_THROW(RuntimeError, std::string(name) + " must have size 1 or " + std::to_string(expected_dim) + " or " + std::to_string(expected_dim * 2));
    }
}

// Winograd F(2,3) implementation details
// F(2,3) means: Output 2x2, Filter 3x3, Input 4x4
// B' = [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]]
// G  = [[1, 0, 0], [1/2, 1/2, 1/2], [1/2, -1/2, 1/2], [0, 0, 1]]
// A' = [[1, 1, 1, 0], [0, 1, -1, -1]]

static void winograd_f23_transform_weight(const float* weight, int64_t K, int64_t C, float* U) {
    // weight: (K, C, 3, 3)
    // U: (16, K, C) - Transformed weights packed for GEMM
    // U[xi][k][c]
    
    // G matrix logic
    // g: 3x3
    // T = G * g * G'
    
    // 16 components
    parallel_for(0, K, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
    for (int64_t k = begin; k < end; ++k) {
        for (int64_t c = 0; c < C; ++c) {
            const float* w_ptr = weight + (k * C + c) * 9;
            float g[3][3];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    g[i][j] = w_ptr[i * 3 + j];

            // Compute G * g
            // Row 0: g0
            // Row 1: (g0 + g1 + g2) * 0.5
            // Row 2: (g0 - g1 + g2) * 0.5
            // Row 3: g2
            float M[4][3];
            for (int j = 0; j < 3; ++j) {
                M[0][j] = g[0][j];
                M[1][j] = (g[0][j] + g[1][j] + g[2][j]) * 0.5f;
                M[2][j] = (g[0][j] - g[1][j] + g[2][j]) * 0.5f;
                M[3][j] = g[2][j];
            }

            // Compute M * G'
            // Col 0: m0
            // Col 1: (m0 + m1 + m2) * 0.5
            // Col 2: (m0 - m1 + m2) * 0.5
            // Col 3: m2
            float UT[4][4];
            for (int i = 0; i < 4; ++i) {
                UT[i][0] = M[i][0];
                UT[i][1] = (M[i][0] + M[i][1] + M[i][2]) * 0.5f;
                UT[i][2] = (M[i][0] - M[i][1] + M[i][2]) * 0.5f;
                UT[i][3] = M[i][2];
            }

            // Scatter to U buffer (16, K, C)
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    int64_t idx = i * 4 + j;
                    U[idx * K * C + k * C + c] = UT[i][j];
                }
            }
        }
    }
    });
}

static void winograd_f23_transform_input(const float* input, int64_t C, int64_t H, int64_t W, 
                                        int64_t padding_h, int64_t padding_w,
                                        int64_t tile_h, int64_t tile_w, float* V) {
    // input: (C, H, W)
    // V: (16, C, tile_h * tile_w) - Transformed input packed for GEMM
    // V[xi][c][tile_idx]
    
    int64_t num_tiles = tile_h * tile_w;
    int64_t stride_v = C * num_tiles; // Stride between components in V
    
    parallel_for(0, C, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
    for (int64_t c = begin; c < end; ++c) {
        for (int64_t t = 0; t < num_tiles; ++t) {
            int64_t th = t / tile_w;
            int64_t tw = t % tile_w;
            
            int64_t h_start = th * 2 - padding_h;
            int64_t w_start = tw * 2 - padding_w;
            
            float d[4][4];
            
            // Optimization: Fast path for valid tiles (no boundary checks)
            if (h_start >= 0 && h_start + 3 < H && w_start >= 0 && w_start + 3 < W) {
                const float* in_ptr = input + c * H * W + h_start * W + w_start;
                // Unroll reads
                d[0][0] = in_ptr[0]; d[0][1] = in_ptr[1]; d[0][2] = in_ptr[2]; d[0][3] = in_ptr[3];
                d[1][0] = in_ptr[W]; d[1][1] = in_ptr[W+1]; d[1][2] = in_ptr[W+2]; d[1][3] = in_ptr[W+3];
                d[2][0] = in_ptr[2*W]; d[2][1] = in_ptr[2*W+1]; d[2][2] = in_ptr[2*W+2]; d[2][3] = in_ptr[2*W+3];
                d[3][0] = in_ptr[3*W]; d[3][1] = in_ptr[3*W+1]; d[3][2] = in_ptr[3*W+2]; d[3][3] = in_ptr[3*W+3];
            } else {
                // Slow path
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 4; ++j) {
                        int64_t h_idx = h_start + i;
                        int64_t w_idx = w_start + j;
                        if (h_idx >= 0 && h_idx < H && w_idx >= 0 && w_idx < W) {
                            d[i][j] = input[c * H * W + h_idx * W + w_idx];
                        } else {
                            d[i][j] = 0.0f;
                        }
                    }
                }
            }
            
            // Compute T = B' * d
            // B' = [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]]
            float T[4][4];
            // Manually unroll
            for (int j = 0; j < 4; ++j) {
                T[0][j] = d[0][j] - d[2][j];
                T[1][j] = d[1][j] + d[2][j];
                T[2][j] = d[2][j] - d[1][j];
                T[3][j] = d[1][j] - d[3][j];
            }
            
            // Compute VT = T * B
            // Col 0: t0 - t2 ...
            float VT[4][4];
            for (int i = 0; i < 4; ++i) {
                VT[i][0] = T[i][0] - T[i][2];
                VT[i][1] = T[i][1] + T[i][2];
                VT[i][2] = T[i][2] - T[i][1];
                VT[i][3] = T[i][1] - T[i][3];
            }
            
            // Scatter to V buffer
            int64_t base_idx = c * num_tiles + t;
            float* v_ptr = V + base_idx;
            
            // Unroll scatter
            v_ptr[0 * stride_v] = VT[0][0];
            v_ptr[1 * stride_v] = VT[0][1];
            v_ptr[2 * stride_v] = VT[0][2];
            v_ptr[3 * stride_v] = VT[0][3];
            v_ptr[4 * stride_v] = VT[1][0];
            v_ptr[5 * stride_v] = VT[1][1];
            v_ptr[6 * stride_v] = VT[1][2];
            v_ptr[7 * stride_v] = VT[1][3];
            v_ptr[8 * stride_v] = VT[2][0];
            v_ptr[9 * stride_v] = VT[2][1];
            v_ptr[10 * stride_v] = VT[2][2];
            v_ptr[11 * stride_v] = VT[2][3];
            v_ptr[12 * stride_v] = VT[3][0];
            v_ptr[13 * stride_v] = VT[3][1];
            v_ptr[14 * stride_v] = VT[3][2];
            v_ptr[15 * stride_v] = VT[3][3];
        }
    }
    });
}

static void winograd_f23_transform_output(const float* M, int64_t K, int64_t H_out, int64_t W_out,
                                         int64_t tile_h, int64_t tile_w, float* output) {
    // M: (16, K, num_tiles)
    // output: (K, H_out, W_out)
    
    int64_t num_tiles = tile_h * tile_w;
    
    parallel_for(0, K, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
    for (int64_t k = begin; k < end; ++k) {
        for (int64_t t = 0; t < num_tiles; ++t) {
            // Gather 4x4 matrix MT from M
            // M is (16, K, num_tiles)
            // Stride for 16 components is K * num_tiles
            int64_t stride_m = K * num_tiles;
            int64_t base_idx = k * num_tiles + t;
            
            float MT[4][4];
            const float* m_ptr = M + base_idx;
            
            // Unroll gather
            MT[0][0] = m_ptr[0 * stride_m]; MT[0][1] = m_ptr[1 * stride_m]; MT[0][2] = m_ptr[2 * stride_m]; MT[0][3] = m_ptr[3 * stride_m];
            MT[1][0] = m_ptr[4 * stride_m]; MT[1][1] = m_ptr[5 * stride_m]; MT[1][2] = m_ptr[6 * stride_m]; MT[1][3] = m_ptr[7 * stride_m];
            MT[2][0] = m_ptr[8 * stride_m]; MT[2][1] = m_ptr[9 * stride_m]; MT[2][2] = m_ptr[10 * stride_m]; MT[2][3] = m_ptr[11 * stride_m];
            MT[3][0] = m_ptr[12 * stride_m]; MT[3][1] = m_ptr[13 * stride_m]; MT[3][2] = m_ptr[14 * stride_m]; MT[3][3] = m_ptr[15 * stride_m];
            
            // Y = A' * M * A
            // A' = [[1, 1, 1, 0], [0, 1, -1, -1]]
            
            // Compute T = A' * MT
            // Row 0: m0 + m1 + m2
            // Row 1: m1 - m2 - m3
            float T[2][4];
            // Unroll T computation
            T[0][0] = MT[0][0] + MT[1][0] + MT[2][0]; T[0][1] = MT[0][1] + MT[1][1] + MT[2][1]; T[0][2] = MT[0][2] + MT[1][2] + MT[2][2]; T[0][3] = MT[0][3] + MT[1][3] + MT[2][3];
            T[1][0] = MT[1][0] - MT[2][0] - MT[3][0]; T[1][1] = MT[1][1] - MT[2][1] - MT[3][1]; T[1][2] = MT[1][2] - MT[2][2] - MT[3][2]; T[1][3] = MT[1][3] - MT[2][3] - MT[3][3];
            
            // Compute Y = T * A
            // Col 0: t0 + t1 + t2
            // Col 1: t1 - t2 - t3
            float Y[2][2];
            // Unroll Y computation
            Y[0][0] = T[0][0] + T[0][1] + T[0][2]; Y[0][1] = T[0][1] - T[0][2] - T[0][3];
            Y[1][0] = T[1][0] + T[1][1] + T[1][2]; Y[1][1] = T[1][1] - T[1][2] - T[1][3];
            
            // Write to output
            int64_t th = t / tile_w;
            int64_t tw = t % tile_w;
            int64_t h_start = th * 2;
            int64_t w_start = tw * 2;
            
            // Fast path for valid tiles
            if (h_start + 1 < H_out && w_start + 1 < W_out) {
                float* out_ptr = output + k * H_out * W_out + h_start * W_out + w_start;
                out_ptr[0] = Y[0][0]; out_ptr[1] = Y[0][1];
                out_ptr[W_out] = Y[1][0]; out_ptr[W_out+1] = Y[1][1];
            } else {
                // Slow path
                for (int i = 0; i < 2; ++i) {
                    for (int j = 0; j < 2; ++j) {
                        int64_t h_idx = h_start + i;
                        int64_t w_idx = w_start + j;
                        if (h_idx < H_out && w_idx < W_out) {
                            output[k * H_out * W_out + h_idx * W_out + w_idx] = Y[i][j];
                        }
                    }
                }
            }
        }
    }
    });
}

static void conv2d_winograd_3x3(const Tensor& input, const Tensor& weight, const Tensor& bias,
                               int64_t pH, int64_t pW, Tensor& output) {
    int64_t N = input.size(0);
    int64_t C = input.size(1);
    int64_t H = input.size(2);
    int64_t W = input.size(3);
    int64_t K = weight.size(0);
    int64_t H_out = output.size(2);
    int64_t W_out = output.size(3);
    
    int64_t tile_h = (H_out + 1) / 2;
    int64_t tile_w = (W_out + 1) / 2;
    int64_t num_tiles = tile_h * tile_w;
    
    // Allocate buffers
    // U: 16 * K * C
    // V: 16 * C * num_tiles (per image)
    // M: 16 * K * num_tiles (per image)
    
    std::unique_ptr<float[]> U_buf(new float[16 * K * C]);
    winograd_f23_transform_weight(weight.data_ptr<float>(), K, C, U_buf.get());
    
    // Per-image processing
    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    {
        std::unique_ptr<float[]> V_buf(new float[16 * C * num_tiles]);
        std::unique_ptr<float[]> M_buf(new float[16 * K * num_tiles]);
        
        #ifdef _OPENMP
        #pragma omp for
        #endif
        for (int64_t n = 0; n < N; ++n) {
            // 1. Transform Input
            const float* in_ptr = input.data_ptr<float>() + n * C * H * W;
            winograd_f23_transform_input(in_ptr, C, H, W, pH, pW, tile_h, tile_w, V_buf.get());
            
            // 2. Batched GEMM (16x)
            for (int i = 0; i < 16; ++i) {
                // M[i] = U[i] * V[i]
                // U[i]: K x C
                // V[i]: C x num_tiles
                // M[i]: K x num_tiles
                const float* u_ptr = U_buf.get() + i * K * C;
                const float* v_ptr = V_buf.get() + i * C * num_tiles;
                float* m_ptr = M_buf.get() + i * K * num_tiles;
                
                gemm_direct(false, false, K, num_tiles, C, 
                            1.0f, u_ptr, C, 
                            v_ptr, num_tiles, 
                            0.0f, m_ptr, num_tiles);
            }
            
            // 3. Transform Output
            float* out_ptr = output.data_ptr<float>() + n * K * H_out * W_out;
            winograd_f23_transform_output(M_buf.get(), K, H_out, W_out, tile_h, tile_w, out_ptr);
            
            // 4. Add Bias
            if (bias.defined() && bias.numel() > 0) {
                const float* b_ptr = bias.data_ptr<float>();
                for (int64_t k = 0; k < K; ++k) {
                    float b = b_ptr[k];
                    float* out_k = out_ptr + k * H_out * W_out;
                    for (int64_t idx = 0; idx < H_out * W_out; ++idx) {
                        out_k[idx] += b;
                    }
                }
            }
        }
    }
}


// Im2Col implementation
template <typename T>
void im2col(const T* data_im, int64_t channels, int64_t height, int64_t width,
            int64_t height_col, int64_t width_col,
            int64_t kernel_h, int64_t kernel_w, int64_t pad_h, int64_t pad_w,
            int64_t stride_h, int64_t stride_w, int64_t dilation_h, int64_t dilation_w,
            T* data_col) {
    int64_t channels_col = channels * kernel_h * kernel_w;
    
    parallel_for(0, channels_col, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
    for (int64_t c = begin; c < end; ++c) {
        int64_t w_offset = c % kernel_w;
        int64_t h_offset = (c / kernel_w) % kernel_h;
        int64_t c_im = c / kernel_h / kernel_w;
        
        for (int64_t h = 0; h < height_col; ++h) {
            for (int64_t w = 0; w < width_col; ++w) {
                int64_t h_pad = h * stride_h - pad_h + h_offset * dilation_h;
                int64_t w_pad = w * stride_w - pad_w + w_offset * dilation_w;
                
                if (h_pad >= 0 && h_pad < height && w_pad >= 0 && w_pad < width)
                    data_col[(c * height_col + h) * width_col + w] =
                        data_im[(c_im * height + h_pad) * width + w_pad];
                else
                    data_col[(c * height_col + h) * width_col + w] = 0;
            }
        }
    }
    });
}

// callers that do not pass an explicit output size.
template <typename T>
void im2col(const T* data_im, int64_t channels, int64_t height, int64_t width,
            int64_t kernel_h, int64_t kernel_w, int64_t pad_h, int64_t pad_w,
            int64_t stride_h, int64_t stride_w, int64_t dilation_h, int64_t dilation_w,
            T* data_col) {
    int64_t height_col = (height + 2 * pad_h - (dilation_h * (kernel_h - 1) + 1)) / stride_h + 1;
    int64_t width_col = (width + 2 * pad_w - (dilation_w * (kernel_w - 1) + 1)) / stride_w + 1;
    im2col(data_im, channels, height, width, height_col, width_col,
           kernel_h, kernel_w, pad_h, pad_w, stride_h, stride_w, dilation_h, dilation_w,
           data_col);
}

// Col2Im implementation
template <typename T>
void col2im_slice(const T* data_col, int64_t channels, int64_t height, int64_t width,
                  int64_t output_height, int64_t output_width,
                  int64_t kernel_h, int64_t kernel_w, int64_t pad_h, int64_t pad_w,
                  int64_t stride_h, int64_t stride_w, int64_t dilation_h, int64_t dilation_w,
                  T* data_im) {
    const int64_t col_size = output_height * output_width;

    // Tiles that cover the output without overlap can write each pixel once:
    // 2x2 kernels at stride 2 with no padding or dilation.
    if (kernel_h == 2 && kernel_w == 2 && stride_h == 2 && stride_w == 2 &&
        dilation_h == 1 && dilation_w == 1 && pad_h == 0 && pad_w == 0 &&
        height % 2 == 0 && width % 2 == 0 &&
        output_height == height / 2 && output_width == width / 2) {
        for (int64_t c = 0; c < channels; ++c) {
            for (int64_t h = 0; h < output_height; ++h) {
                const T* src = data_col + c * 4 * col_size + h * output_width;
                T* dst = data_im + c * height * width + h * 2 * width;
                for (int64_t w = 0; w < output_width; ++w) {
                    // Accumulate into a zeroed pixel keeps signed-zero behavior.
                    dst[2 * w] = T(0) + src[w];
                    dst[2 * w + 1] = T(0) + src[col_size + w];
                    dst[width + 2 * w] = T(0) + src[2 * col_size + w];
                    dst[width + 2 * w + 1] = T(0) + src[3 * col_size + w];
                }
            }
        }
        return;
    }

    // General non-overlapping tiles: stride == kernel, no padding/dilation,
    // image divisible by the kernel.
    if (dilation_h == 1 && dilation_w == 1 && stride_h == kernel_h &&
        stride_w == kernel_w && pad_h == 0 && pad_w == 0 &&
        height % kernel_h == 0 && width % kernel_w == 0 &&
        output_height == height / kernel_h && output_width == width / kernel_w) {
        if (kernel_h == 1 && kernel_w == 1) {
            for (int64_t i = 0; i < channels * height * width; ++i)
                data_im[i] = T(0) + data_col[i];
            return;
        }
        for (int64_t c_col = 0; c_col < channels * kernel_h * kernel_w; ++c_col) {
            const int64_t w_offset = c_col % kernel_w;
            const int64_t h_offset = (c_col / kernel_w) % kernel_h;
            const int64_t c_im = c_col / kernel_h / kernel_w;
            for (int64_t h_col = 0; h_col < output_height; ++h_col) {
                T* dst = data_im +
                    (c_im * height + h_col * kernel_h + h_offset) * width + w_offset;
                const T* src = data_col +
                    (c_col * output_height + h_col) * output_width;
                for (int64_t w_col = 0; w_col < output_width; ++w_col)
                    dst[w_col * kernel_w] = T(0) + src[w_col];
            }
        }
        return;
    }

    std::memset(data_im, 0, height * width * channels * sizeof(T));

    const int64_t height_col = output_height;
    const int64_t width_col = output_width;
    for (int64_t c_col = 0; c_col < channels * kernel_h * kernel_w; ++c_col) {
        const int64_t w_offset = c_col % kernel_w;
        const int64_t h_offset = (c_col / kernel_w) % kernel_h;
        const int64_t c_im = c_col / kernel_h / kernel_w;

        // Each (kernel position, column) pair writes a strided run of output
        // columns; compute the run bounds once instead of testing every pixel.
        const int64_t first_w = w_offset * dilation_w - pad_w;
        const int64_t first_col = first_w < 0
            ? std::min<int64_t>(width_col, -(first_w + 1) / stride_w + 1)
            : 0;
        if (first_col == width_col) continue;
        const int64_t start_w = first_w < 0
            ? stride_w - 1 - (-(first_w + 1) % stride_w)
            : first_w;
        if (start_w >= width) continue;
        const int64_t count = std::min<int64_t>(
            width_col - first_col, (width - 1 - start_w) / stride_w + 1);
        for (int64_t h_col = 0; h_col < height_col; ++h_col) {
            const int64_t h_im = h_col * stride_h - pad_h + h_offset * dilation_h;
            if (h_im >= 0 && h_im < height) {
                T* dst = data_im + (c_im * height + h_im) * width + start_w;
                const T* src = data_col +
                    (c_col * height_col + h_col) * width_col + first_col;
                for (int64_t w = 0; w < count; ++w)
                    dst[w * stride_w] += src[w];
            }
        }
    }
}

template <typename T>
void col2im(const T* data_col, int64_t channels, int64_t height, int64_t width,
            int64_t kernel_h, int64_t kernel_w, int64_t pad_h, int64_t pad_w,
            int64_t stride_h, int64_t stride_w, int64_t dilation_h, int64_t dilation_w,
            T* data_im) {
    const int64_t output_height =
        (height + 2 * pad_h - (dilation_h * (kernel_h - 1) + 1)) / stride_h + 1;
    const int64_t output_width =
        (width + 2 * pad_w - (dilation_w * (kernel_w - 1) + 1)) / stride_w + 1;
    const int64_t image_size = height * width;
    const int64_t col_size = kernel_h * kernel_w * output_height * output_width;
    const auto run = [&](int64_t begin, int64_t end) {
        col2im_slice(
            data_col + begin * col_size, end - begin, height, width,
            output_height, output_width, kernel_h, kernel_w, pad_h, pad_w,
            stride_h, stride_w, dilation_h, dilation_w,
            data_im + begin * image_size);
    };
    // Cap the estimate when most columns contain padding so the grain stays
    // meaningful for thin images.
    const int64_t work_size = std::max(
        image_size,
        std::min<int64_t>(image_size, output_height * output_width) *
            kernel_h * kernel_w);
    if (channels > 1 && work_size * channels > GRAIN_SIZE) {
        parallel_for(0, channels, std::max<int64_t>(1, GRAIN_SIZE / work_size), run);
    } else {
        run(0, channels);
    }
}

// Im2Col 3D implementation
template <typename T>
void im2col3d(const T* data_im, int64_t channels, int64_t depth, int64_t height, int64_t width,
            int64_t depth_col, int64_t height_col, int64_t width_col,
            int64_t kernel_d, int64_t kernel_h, int64_t kernel_w,
            int64_t pad_d, int64_t pad_h, int64_t pad_w,
            int64_t stride_d, int64_t stride_h, int64_t stride_w,
            int64_t dilation_d, int64_t dilation_h, int64_t dilation_w,
            T* data_col) {
    int64_t channels_col = channels * kernel_d * kernel_h * kernel_w;
    
    parallel_for(0, channels_col, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
    for (int64_t c = begin; c < end; ++c) {
        int64_t w_offset = c % kernel_w;
        int64_t h_offset = (c / kernel_w) % kernel_h;
        int64_t d_offset = (c / kernel_w / kernel_h) % kernel_d;
        int64_t c_im = c / kernel_w / kernel_h / kernel_d;
        
        for (int64_t d = 0; d < depth_col; ++d) {
            for (int64_t h = 0; h < height_col; ++h) {
                for (int64_t w = 0; w < width_col; ++w) {
                    int64_t d_pad = d * stride_d - pad_d + d_offset * dilation_d;
                    int64_t h_pad = h * stride_h - pad_h + h_offset * dilation_h;
                    int64_t w_pad = w * stride_w - pad_w + w_offset * dilation_w;
                    
                    if (d_pad >= 0 && d_pad < depth && h_pad >= 0 && h_pad < height && w_pad >= 0 && w_pad < width)
                        data_col[((c * depth_col + d) * height_col + h) * width_col + w] =
                            data_im[((c_im * depth + d_pad) * height + h_pad) * width + w_pad];
                    else
                        data_col[((c * depth_col + d) * height_col + h) * width_col + w] = 0;
                }
            }
        }
    }
    });
}

template <typename T>
void im2col3d(const T* data_im, int64_t channels, int64_t depth, int64_t height, int64_t width,
            int64_t kernel_d, int64_t kernel_h, int64_t kernel_w,
            int64_t pad_d, int64_t pad_h, int64_t pad_w,
            int64_t stride_d, int64_t stride_h, int64_t stride_w,
            int64_t dilation_d, int64_t dilation_h, int64_t dilation_w,
            T* data_col) {
    int64_t depth_col = (depth + 2 * pad_d - (dilation_d * (kernel_d - 1) + 1)) / stride_d + 1;
    int64_t height_col = (height + 2 * pad_h - (dilation_h * (kernel_h - 1) + 1)) / stride_h + 1;
    int64_t width_col = (width + 2 * pad_w - (dilation_w * (kernel_w - 1) + 1)) / stride_w + 1;
    im2col3d(data_im, channels, depth, height, width, depth_col, height_col, width_col,
             kernel_d, kernel_h, kernel_w, pad_d, pad_h, pad_w,
             stride_d, stride_h, stride_w, dilation_d, dilation_h, dilation_w,
             data_col);
}

// Col2Im 3D implementation
template <typename T>
void col2im3d(const T* data_col, int64_t channels, int64_t depth, int64_t height, int64_t width,
            int64_t kernel_d, int64_t kernel_h, int64_t kernel_w,
            int64_t pad_d, int64_t pad_h, int64_t pad_w,
            int64_t stride_d, int64_t stride_h, int64_t stride_w,
            int64_t dilation_d, int64_t dilation_h, int64_t dilation_w,
            T* data_im) {
    std::memset(data_im, 0, depth * height * width * channels * sizeof(T));
    
    int64_t depth_col = (depth + 2 * pad_d - (dilation_d * (kernel_d - 1) + 1)) / stride_d + 1;
    int64_t height_col = (height + 2 * pad_h - (dilation_h * (kernel_h - 1) + 1)) / stride_h + 1;
    int64_t width_col = (width + 2 * pad_w - (dilation_w * (kernel_w - 1) + 1)) / stride_w + 1;
    
    parallel_for(0, channels, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
    for (int64_t c_im = begin; c_im < end; ++c_im) {
        for (int64_t kd = 0; kd < kernel_d; ++kd) {
            for (int64_t kh = 0; kh < kernel_h; ++kh) {
                for (int64_t kw = 0; kw < kernel_w; ++kw) {
                    int64_t c = ((c_im * kernel_d + kd) * kernel_h + kh) * kernel_w + kw;
                    int64_t d_offset = kd;
                    int64_t h_offset = kh;
                    int64_t w_offset = kw;
                    
                    for (int64_t d = 0; d < depth_col; ++d) {
                        for (int64_t h = 0; h < height_col; ++h) {
                            for (int64_t w = 0; w < width_col; ++w) {
                                int64_t d_pad = d * stride_d - pad_d + d_offset * dilation_d;
                                int64_t h_pad = h * stride_h - pad_h + h_offset * dilation_h;
                                int64_t w_pad = w * stride_w - pad_w + w_offset * dilation_w;
                                
                                if (d_pad >= 0 && d_pad < depth && h_pad >= 0 && h_pad < height && w_pad >= 0 && w_pad < width)
                                    data_im[((c_im * depth + d_pad) * height + h_pad) * width + w_pad] +=
                                        data_col[((c * depth_col + d) * height_col + h) * width_col + w];
                            }
                        }
                    }
                }
            }
        }
    }
    });
}

#ifdef USE_ONEDNN
// The oneDNN scratchpad tuning below reads the OpenMP thread count; on
// builds without an OpenMP runtime (AppleClang defaults) the guarded
// call sites degrade to the single-thread behavior.
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace dnnl;

static dnnl::algorithm get_onednn_algo(int64_t /*kh*/, int64_t /*kw*/) {
    const char* env_p = std::getenv("TP_ONEDNN_ALGO");
    if (env_p) {
        std::string algo(env_p);
        if (algo == "direct") return algorithm::convolution_direct;
        if (algo == "winograd") return algorithm::convolution_winograd;
        if (algo == "auto") return algorithm::convolution_auto;
    }
    // oneDNN v3.12 CPU paths choose the optimal kernel (jit:avx512/avx2 or
    // brgemm) via convolution_auto without throwing on unsupported winograd.
    return algorithm::convolution_auto;
}

// Reusable 64-byte-aligned thread-local workspace for oneDNN temporary
// activation reorders and user-mode scratchpads.  Eliminates multi-MB
// mmap/munmap page-fault churn per conv/deconv call while capping retained
// memory at 16 MiB per slot (with exact reserve to avoid 2x vector growth).
struct ConvTlsWorkspace {
    std::vector<uint8_t> buf;
    static constexpr size_t kMaxRetain = 16ull << 20;

    void* acquire(size_t bytes, Storage& fallback_storage, DeviceType dev) {
        if (bytes == 0) return nullptr;
        if (bytes > kMaxRetain) {
            fallback_storage = Storage(bytes, getAllocator(dev));
            return fallback_storage.data();
        }
        const size_t need = bytes + 64;
        if (buf.size() < need) {
            buf.clear();
            buf.reserve(need);
            buf.resize(need);
        }
        uintptr_t p = reinterpret_cast<uintptr_t>(buf.data());
        return reinterpret_cast<void*>((p + 63u) & ~uintptr_t(63u));
    }
};

static inline void* conv_tl_src_buf(size_t bytes, Storage& fallback, DeviceType dev) {
    thread_local ConvTlsWorkspace ws;
    return ws.acquire(bytes, fallback, dev);
}

static inline void* conv_tl_dst_buf(size_t bytes, Storage& fallback, DeviceType dev) {
    thread_local ConvTlsWorkspace ws;
    return ws.acquire(bytes, fallback, dev);
}

static inline void* conv_tl_scratch_buf(size_t bytes, Storage& fallback, DeviceType dev) {
    thread_local ConvTlsWorkspace ws;
    return ws.acquire(bytes, fallback, dev);
}

// Execute a oneDNN primitive with a stack-allocated C argument array,
// eliminating per-call std::unordered_map<int, memory> heap allocations.
static inline void conv_onednn_exec(const primitive& prim, const stream& s,
                                    const memory& src, const memory& weights,
                                    const memory& dst,
                                    const memory* bias_opt = nullptr,
                                    const memory* scratch_opt = nullptr) {
    dnnl_exec_arg_t c_args[5];
    int nargs = 0;
    c_args[nargs++] = {DNNL_ARG_SRC, src.get()};
    c_args[nargs++] = {DNNL_ARG_WEIGHTS, weights.get()};
    c_args[nargs++] = {DNNL_ARG_DST, dst.get()};
    if (bias_opt != nullptr) {
        c_args[nargs++] = {DNNL_ARG_BIAS, bias_opt->get()};
    }
    if (scratch_opt != nullptr) {
        c_args[nargs++] = {DNNL_ARG_SCRATCHPAD, scratch_opt->get()};
    }
    dnnl_status_t st = dnnl_primitive_execute(prim.get(), s.get(), nargs, c_args);
    if (st != dnnl_success) {
        throw dnnl::error(st, "could not execute a primitive");
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2"), noinline))
static void conv_abcd8b_to_nchw_avx2_range(
        const float* __restrict__ src, float* __restrict__ dst,
        int64_t C, int64_t HW, int64_t nb, int64_t b_beg, int64_t b_end) {
    for (int64_t idx = b_beg; idx < b_end; ++idx) {
        const int64_t n = idx / nb;
        const int64_t b = idx % nb;
        const float* sp = src + idx * HW * 8;
        float* dp = dst + (n * C + b * 8) * HW;
        int64_t p = 0;
        for (; p + 8 <= HW; p += 8) {
            __m256 r0 = _mm256_loadu_ps(sp + (p + 0) * 8);
            __m256 r1 = _mm256_loadu_ps(sp + (p + 1) * 8);
            __m256 r2 = _mm256_loadu_ps(sp + (p + 2) * 8);
            __m256 r3 = _mm256_loadu_ps(sp + (p + 3) * 8);
            __m256 r4 = _mm256_loadu_ps(sp + (p + 4) * 8);
            __m256 r5 = _mm256_loadu_ps(sp + (p + 5) * 8);
            __m256 r6 = _mm256_loadu_ps(sp + (p + 6) * 8);
            __m256 r7 = _mm256_loadu_ps(sp + (p + 7) * 8);
            __m256 t0 = _mm256_unpacklo_ps(r0, r1);
            __m256 t1 = _mm256_unpackhi_ps(r0, r1);
            __m256 t2 = _mm256_unpacklo_ps(r2, r3);
            __m256 t3 = _mm256_unpackhi_ps(r2, r3);
            __m256 t4 = _mm256_unpacklo_ps(r4, r5);
            __m256 t5 = _mm256_unpackhi_ps(r4, r5);
            __m256 t6 = _mm256_unpacklo_ps(r6, r7);
            __m256 t7 = _mm256_unpackhi_ps(r6, r7);
            __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44);
            __m256 s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
            __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44);
            __m256 s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
            __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44);
            __m256 s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
            __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44);
            __m256 s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
            _mm256_storeu_ps(dp + 0 * HW + p, _mm256_permute2f128_ps(s0, s4, 0x20));
            _mm256_storeu_ps(dp + 1 * HW + p, _mm256_permute2f128_ps(s1, s5, 0x20));
            _mm256_storeu_ps(dp + 2 * HW + p, _mm256_permute2f128_ps(s2, s6, 0x20));
            _mm256_storeu_ps(dp + 3 * HW + p, _mm256_permute2f128_ps(s3, s7, 0x20));
            _mm256_storeu_ps(dp + 4 * HW + p, _mm256_permute2f128_ps(s0, s4, 0x31));
            _mm256_storeu_ps(dp + 5 * HW + p, _mm256_permute2f128_ps(s1, s5, 0x31));
            _mm256_storeu_ps(dp + 6 * HW + p, _mm256_permute2f128_ps(s2, s6, 0x31));
            _mm256_storeu_ps(dp + 7 * HW + p, _mm256_permute2f128_ps(s3, s7, 0x31));
        }
        for (; p < HW; ++p) {
            const float* sp_p = sp + p * 8;
            for (int c = 0; c < 8; ++c) dp[c * HW + p] = sp_p[c];
        }
    }
}

static inline void conv_abcd8b_to_nchw_avx2(
        const float* src, float* dst, int64_t N, int64_t C, int64_t HW) {
    const int64_t nb = C / 8;
    const int64_t total_blocks = N * nb;
    const int64_t grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(HW * 8, 1));
    parallel_for(0, total_blocks, grain, [&](int64_t b0, int64_t b1) {
        conv_abcd8b_to_nchw_avx2_range(src, dst, C, HW, nb, b0, b1);
    });
}

// Fast AVX2 8x8 transpose kernels for planar [N, C, S] <-> channels-last
// [N, S, C] when C % 8 == 0 (e.g. conv3d brg_conv_fwd ndhwc reorders).
// Parallelized along disjoint output slices to avoid cache-line false sharing.
__attribute__((target("avx2"), noinline))
static void conv_ncs_to_nsc_avx2_tiles(
        const float* __restrict__ src, float* __restrict__ dst,
        int64_t C, int64_t S, int64_t tiles_per_n,
        int64_t t_beg, int64_t t_end) {
    constexpr int64_t kSpatialTile = 64;
    for (int64_t t = t_beg; t < t_end; ++t) {
        const int64_t n = t / tiles_per_n;
        const int64_t s0 = (t % tiles_per_n) * kSpatialTile;
        const int64_t s1 = std::min(S, s0 + kSpatialTile);
        const float* s_base = src + n * C * S;
        float* d_base = dst + n * S * C;
        for (int64_t c = 0; c < C; c += 8) {
            const float* sp = s_base + c * S;
            int64_t p = s0;
            for (; p + 8 <= s1; p += 8) {
                __m256 r0 = _mm256_loadu_ps(sp + 0 * S + p);
                __m256 r1 = _mm256_loadu_ps(sp + 1 * S + p);
                __m256 r2 = _mm256_loadu_ps(sp + 2 * S + p);
                __m256 r3 = _mm256_loadu_ps(sp + 3 * S + p);
                __m256 r4 = _mm256_loadu_ps(sp + 4 * S + p);
                __m256 r5 = _mm256_loadu_ps(sp + 5 * S + p);
                __m256 r6 = _mm256_loadu_ps(sp + 6 * S + p);
                __m256 r7 = _mm256_loadu_ps(sp + 7 * S + p);
                __m256 t0 = _mm256_unpacklo_ps(r0, r1);
                __m256 t1 = _mm256_unpackhi_ps(r0, r1);
                __m256 t2 = _mm256_unpacklo_ps(r2, r3);
                __m256 t3 = _mm256_unpackhi_ps(r2, r3);
                __m256 t4 = _mm256_unpacklo_ps(r4, r5);
                __m256 t5 = _mm256_unpackhi_ps(r4, r5);
                __m256 t6 = _mm256_unpacklo_ps(r6, r7);
                __m256 t7 = _mm256_unpackhi_ps(r6, r7);
                __m256 s0v = _mm256_shuffle_ps(t0, t2, 0x44);
                __m256 s1v = _mm256_shuffle_ps(t0, t2, 0xEE);
                __m256 s2v = _mm256_shuffle_ps(t1, t3, 0x44);
                __m256 s3v = _mm256_shuffle_ps(t1, t3, 0xEE);
                __m256 s4v = _mm256_shuffle_ps(t4, t6, 0x44);
                __m256 s5v = _mm256_shuffle_ps(t4, t6, 0xEE);
                __m256 s6v = _mm256_shuffle_ps(t5, t7, 0x44);
                __m256 s7v = _mm256_shuffle_ps(t5, t7, 0xEE);
                float* dp = d_base + p * C + c;
                _mm256_storeu_ps(dp + 0 * C, _mm256_permute2f128_ps(s0v, s4v, 0x20));
                _mm256_storeu_ps(dp + 1 * C, _mm256_permute2f128_ps(s1v, s5v, 0x20));
                _mm256_storeu_ps(dp + 2 * C, _mm256_permute2f128_ps(s2v, s6v, 0x20));
                _mm256_storeu_ps(dp + 3 * C, _mm256_permute2f128_ps(s3v, s7v, 0x20));
                _mm256_storeu_ps(dp + 4 * C, _mm256_permute2f128_ps(s0v, s4v, 0x31));
                _mm256_storeu_ps(dp + 5 * C, _mm256_permute2f128_ps(s1v, s5v, 0x31));
                _mm256_storeu_ps(dp + 6 * C, _mm256_permute2f128_ps(s2v, s6v, 0x31));
                _mm256_storeu_ps(dp + 7 * C, _mm256_permute2f128_ps(s3v, s7v, 0x31));
            }
            for (; p < s1; ++p) {
                float* dp = d_base + p * C + c;
                for (int k = 0; k < 8; ++k) dp[k] = sp[k * S + p];
            }
        }
    }
}

static inline void conv_ncs_to_nsc_avx2(
        const float* src, float* dst, int64_t N, int64_t C, int64_t S) {
    constexpr int64_t kSpatialTile = 64;
    const int64_t tiles_per_n = (S + kSpatialTile - 1) / kSpatialTile;
    const int64_t total_tiles = N * tiles_per_n;
    const int64_t tile_elems = std::max<int64_t>(1, kSpatialTile * C);
    const int64_t grain = std::max<int64_t>(1, GRAIN_SIZE / tile_elems);
    parallel_for(0, total_tiles, grain, [&](int64_t t0, int64_t t1) {
        conv_ncs_to_nsc_avx2_tiles(src, dst, C, S, tiles_per_n, t0, t1);
    });
}

__attribute__((target("avx2"), noinline))
static void conv_nsc_to_ncs_avx2_range(
        const float* __restrict__ src, float* __restrict__ dst,
        int64_t C, int64_t S, int64_t nb, int64_t b_beg, int64_t b_end) {
    for (int64_t idx = b_beg; idx < b_end; ++idx) {
        const int64_t n = idx / nb;
        const int64_t b = idx % nb;
        const float* sp = src + n * S * C + b * 8;
        float* dp = dst + (n * C + b * 8) * S;
        int64_t p = 0;
        for (; p + 8 <= S; p += 8) {
            __m256 r0 = _mm256_loadu_ps(sp + (p + 0) * C);
            __m256 r1 = _mm256_loadu_ps(sp + (p + 1) * C);
            __m256 r2 = _mm256_loadu_ps(sp + (p + 2) * C);
            __m256 r3 = _mm256_loadu_ps(sp + (p + 3) * C);
            __m256 r4 = _mm256_loadu_ps(sp + (p + 4) * C);
            __m256 r5 = _mm256_loadu_ps(sp + (p + 5) * C);
            __m256 r6 = _mm256_loadu_ps(sp + (p + 6) * C);
            __m256 r7 = _mm256_loadu_ps(sp + (p + 7) * C);
            __m256 t0 = _mm256_unpacklo_ps(r0, r1);
            __m256 t1 = _mm256_unpackhi_ps(r0, r1);
            __m256 t2 = _mm256_unpacklo_ps(r2, r3);
            __m256 t3 = _mm256_unpackhi_ps(r2, r3);
            __m256 t4 = _mm256_unpacklo_ps(r4, r5);
            __m256 t5 = _mm256_unpackhi_ps(r4, r5);
            __m256 t6 = _mm256_unpacklo_ps(r6, r7);
            __m256 t7 = _mm256_unpackhi_ps(r6, r7);
            __m256 s0v = _mm256_shuffle_ps(t0, t2, 0x44);
            __m256 s1v = _mm256_shuffle_ps(t0, t2, 0xEE);
            __m256 s2v = _mm256_shuffle_ps(t1, t3, 0x44);
            __m256 s3v = _mm256_shuffle_ps(t1, t3, 0xEE);
            __m256 s4v = _mm256_shuffle_ps(t4, t6, 0x44);
            __m256 s5v = _mm256_shuffle_ps(t4, t6, 0xEE);
            __m256 s6v = _mm256_shuffle_ps(t5, t7, 0x44);
            __m256 s7v = _mm256_shuffle_ps(t5, t7, 0xEE);
            _mm256_storeu_ps(dp + 0 * S + p, _mm256_permute2f128_ps(s0v, s4v, 0x20));
            _mm256_storeu_ps(dp + 1 * S + p, _mm256_permute2f128_ps(s1v, s5v, 0x20));
            _mm256_storeu_ps(dp + 2 * S + p, _mm256_permute2f128_ps(s2v, s6v, 0x20));
            _mm256_storeu_ps(dp + 3 * S + p, _mm256_permute2f128_ps(s3v, s7v, 0x20));
            _mm256_storeu_ps(dp + 4 * S + p, _mm256_permute2f128_ps(s0v, s4v, 0x31));
            _mm256_storeu_ps(dp + 5 * S + p, _mm256_permute2f128_ps(s1v, s5v, 0x31));
            _mm256_storeu_ps(dp + 6 * S + p, _mm256_permute2f128_ps(s2v, s6v, 0x31));
            _mm256_storeu_ps(dp + 7 * S + p, _mm256_permute2f128_ps(s3v, s7v, 0x31));
        }
        for (; p < S; ++p) {
            const float* sp_p = sp + p * C;
            for (int k = 0; k < 8; ++k) dp[k * S + p] = sp_p[k];
        }
    }
}

static inline void conv_nsc_to_ncs_avx2(
        const float* src, float* dst, int64_t N, int64_t C, int64_t S) {
    const int64_t nb = C / 8;
    const int64_t total_blocks = N * nb;
    const int64_t grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(S * 8, 1));
    parallel_for(0, total_blocks, grain, [&](int64_t b0, int64_t b1) {
        conv_nsc_to_ncs_avx2_range(src, dst, C, S, nb, b0, b1);
    });
}
#endif

// Activation/weight element types the convolution primitives accept. Full
// precision and the two reduced-precision float types run natively in the
// engine (accumulation stays f32); anything else has no engine conv.
static dnnl::memory::data_type onednn_conv_dt(DType d) {
    switch (d) {
        case DType::Float32: return dnnl::memory::data_type::f32;
        case DType::Float16: return dnnl::memory::data_type::f16;
        case DType::BFloat16: return dnnl::memory::data_type::bf16;
        default: return dnnl::memory::data_type::undef;
    }
}

static bool conv2d_onednn(const Tensor& input, const Tensor& weight, const Tensor& bias,
                         const std::vector<int64_t>& stride, 
                         int64_t pH_top, int64_t pH_bottom, int64_t pW_left, int64_t pW_right,
                         const std::vector<int64_t>& dilation, int64_t groups,
                         Tensor& output, bool fused_relu = false,
                         const intrusive_ptr<TensorImpl>& weight_owner_override = {}) {
    
    if (!OneDNNContext::is_enabled()) {
        return false;
    }
    const dnnl::memory::data_type dt = onednn_conv_dt(input.dtype());
    // Reduced-precision activations require matching weights: the engine
    // convolves in one element type. Mixed inputs keep the widen-to-f32
    // fallback in the caller.
    if (dt == dnnl::memory::data_type::undef || weight.dtype() != input.dtype()) {
        return false;
    }
    
    try {
        auto& eng = OneDNNContext::get_engine();
        auto& s = OneDNNContext::get_stream();
        
        // Cache key generation
        ConvKey key;
        key.n = input.size(0); key.ic = input.size(1); key.ih = input.size(2); key.iw = input.size(3);
        key.oc = output.size(1); key.kh = weight.size(2); key.kw = weight.size(3);
        key.oh = output.size(2); key.ow = output.size(3);
        key.sh = stride[0]; key.sw = stride[1];
        key.ph_t = pH_top; key.ph_b = pH_bottom; key.pw_l = pW_left; key.pw_r = pW_right;
        key.dh = dilation[0]; key.dw = dilation[1];
        key.groups = groups;
        key.has_bias = (bias.defined() && bias.numel() > 0);
        key.fused_relu = fused_relu;
        key.dt = static_cast<int>(dt);
        key.type = 0; // Forward
        // Channels-last activations go to the engine as they are stored: the
        // primitive is built for an NHWC source and destination, so neither
        // is repacked into a blocked layout and back.  The weights stay with
        // the engine's own choice.
        const bool nhwc_act =
            !input.unsafeGetTensorImpl()->has_onednn_md() &&
            input.is_contiguous(MemoryFormat::ChannelsLast) &&
            output.is_contiguous(MemoryFormat::ChannelsLast);
        key.nhwc = nhwc_act;
        
        struct CachedConv {
            convolution_forward::primitive_desc pd;
            convolution_forward prim;
            memory::desc expected_src_md;
            memory::desc expected_weights_md;
            memory::desc expected_dst_md;
            memory::desc expected_bias_md;
            memory::desc scratchpad_md;
            size_t scratchpad_bytes = 0;
            bool dst_is_abcd8b = false;
            std::mutex reorder_mtx;
            std::vector<std::pair<memory::desc, reorder>> reorder_input_cache;
            std::vector<std::pair<memory::desc, reorder>> reorder_output_cache;
        };

        static std::unordered_map<ConvKey, std::shared_ptr<CachedConv>> cache;
        static std::mutex mtx;

        struct TlConv2dSlot {
            ConvKey key;
            std::shared_ptr<CachedConv> entry;
            memory::desc src_md;
            reorder r_src;
            bool has_r_src = false;
            memory::desc dst_md;
            reorder r_dst;
            bool has_r_dst = false;
        };
        thread_local TlConv2dSlot tl_conv;

        std::shared_ptr<CachedConv> cached_entry;
        const bool tl_conv_hit = (tl_conv.entry && tl_conv.key == key);
        if (tl_conv_hit) {
            cached_entry = tl_conv.entry;
        } else {
            {
                std::lock_guard<std::mutex> lock(mtx);
                auto it = cache.find(key);
                if (it != cache.end()) {
                    cached_entry = it->second;
                }
            }
        }
        
        memory::dims src_dims = {input.size(0), input.size(1), input.size(2), input.size(3)};
        memory::dims dst_dims = {output.size(0), output.size(1), output.size(2), output.size(3)};
        
        memory::dims weights_dims;
        if (groups > 1) {
            weights_dims = {groups, weight.size(0)/groups, weight.size(1), weight.size(2), weight.size(3)};
        } else {
            weights_dims = {weight.size(0), weight.size(1), weight.size(2), weight.size(3)};
        }
        
        if (!cached_entry) {
            auto src_tag = nhwc_act ? memory::format_tag::nhwc : memory::format_tag::any;
            auto dst_tag = nhwc_act ? memory::format_tag::nhwc : memory::format_tag::any;
            
            auto src_md = memory::desc(src_dims, dt, src_tag);
            auto dst_md = memory::desc(dst_dims, dt, dst_tag);
            auto weights_md = memory::desc(weights_dims, dt, memory::format_tag::any);
            
            memory::desc bias_md;
            if (key.has_bias) {
                 int64_t b_sz = (bias.dim() == 0) ? 1 : bias.size(0);
                 bias_md = memory::desc({b_sz}, memory::data_type::f32, memory::format_tag::any); 
            } else {
                 bias_md = memory::desc();
            }

            memory::dims strides_dims = {stride[0], stride[1]};
            memory::dims padding_l_dims = {pH_top, pW_left};
            memory::dims padding_r_dims = {pH_bottom, pW_right};
            memory::dims dilates_dims = {dilation[0] - 1, dilation[1] - 1};
            
            dnnl::algorithm algo = get_onednn_algo(key.kh, key.kw);
            primitive_attr conv_attr;
            conv_attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
            if (fused_relu) {
                post_ops conv_ops;
                conv_ops.append_eltwise(algorithm::eltwise_relu, 0.0f, 0.0f);
                conv_attr.set_post_ops(conv_ops);
            }

            // On x86_64 plain NCHW Float32, oneDNN's forward_inference with
            // format_tag::any routes to NHWC brg_conv_fwd (~25-30% slower and
            // requires NCHW<->NHWC reorders even for ic=3 7x7). Using
            // forward_training matches PyTorch's blocked jit:avx512/avx2
            // selection (with zero input reorder on ic=3 7x7) and produces
            // identical forward outputs.
            const prop_kind pk =
#if defined(__x86_64__)
                (!nhwc_act && dt == memory::data_type::f32)
                    ? prop_kind::forward_training
                    : prop_kind::forward_inference;
#else
                prop_kind::forward_inference;
#endif
            convolution_forward::primitive_desc conv_pd;
            try {
                conv_pd = convolution_forward::primitive_desc(
                    eng, pk, algo,
                    src_md, weights_md, bias_md, dst_md,
                    strides_dims, dilates_dims, padding_l_dims, padding_r_dims,
                    conv_attr);
            } catch (dnnl::error&) {
                if (algo != algorithm::convolution_auto) {
                    conv_pd = convolution_forward::primitive_desc(
                        eng, pk, algorithm::convolution_auto,
                        src_md, weights_md, bias_md, dst_md,
                        strides_dims, dilates_dims, padding_l_dims, padding_r_dims,
                        conv_attr);
                } else {
                    throw;
                }
            }
            
            auto entry = std::make_shared<CachedConv>();
            entry->pd = std::move(conv_pd);
            entry->prim = convolution_forward(entry->pd);
            entry->expected_src_md = entry->pd.src_desc();
            entry->expected_weights_md = entry->pd.weights_desc();
            entry->expected_dst_md = entry->pd.dst_desc();
            if (key.has_bias) entry->expected_bias_md = entry->pd.bias_desc();
            entry->scratchpad_md = entry->pd.scratchpad_desc();
            entry->scratchpad_bytes = entry->scratchpad_md.get_size();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (dt == memory::data_type::f32 && !nhwc_act &&
                (dst_dims[1] % 8 == 0) && dst_dims[2] * dst_dims[3] >= 64) {
                auto abcd8b_md = memory::desc(dst_dims, dt, memory::format_tag::aBcd8b);
                entry->dst_is_abcd8b = (entry->expected_dst_md == abcd8b_md);
            }
#endif

            {
                std::lock_guard<std::mutex> lock(mtx);
                auto [it, inserted] = cache.emplace(key, entry);
                cached_entry = it->second;
            }
        }
        if (!tl_conv_hit) {
            tl_conv.key = key;
            tl_conv.entry = cached_entry;
            tl_conv.has_r_src = false;
            tl_conv.has_r_dst = false;
        }
        
        auto& conv = cached_entry->prim;
        const auto& expected_src_md = cached_entry->expected_src_md;
        const auto& expected_weights_md = cached_entry->expected_weights_md;
        const auto& expected_dst_md = cached_entry->expected_dst_md;

        struct CachedWeight {
            weak_intrusive_ptr<TensorImpl> owner;
            const void* data;
            uint32_t version;
            memory::desc source_md;
            memory::desc expected_md;
            Storage storage;

            CachedWeight(
                weak_intrusive_ptr<TensorImpl> owner_,
                const void* data_,
                uint32_t version_,
                const memory::desc& source_md_,
                const memory::desc& expected_md_,
                const Storage& storage_)
                : owner(std::move(owner_)), data(data_), version(version_),
                  source_md(source_md_), expected_md(expected_md_),
                  storage(storage_) {}
        };
        static std::unordered_map<const TensorImpl*, std::vector<CachedWeight>> weight_cache;
        static std::mutex weight_cache_mutex;
        // conv1d_cpu passes a transient unsqueeze(2) view of weight; key the
        // weight reorder cache on the persistent caller TensorImpl when it
        // backs the same contiguous data buffer so conv1d hits the cache.
        const intrusive_ptr<TensorImpl>& weight_owner =
            (weight_owner_override &&
             weight.unsafeGetTensorImpl()->raw_data_ptr() == weight_owner_override->raw_data_ptr())
                ? weight_owner_override
                : weight.unsafeGetTensorImpl();
        const TensorImpl* weight_impl = weight_owner.get();
        const void* weight_data = weight.data_ptr();
        const uint32_t weight_version = weight_impl->version();
        const bool cache_weight = true;
        
        // 1. Input Reorder (cached primitive + thread-local aligned workspace)
        memory src_mem;
        Storage reordered_input_fallback;
        memory::desc user_src_md;
        
        if (input.unsafeGetTensorImpl()->has_onednn_md()) {
             auto stored_md = std::static_pointer_cast<memory::desc>(input.unsafeGetTensorImpl()->get_onednn_md());
             user_src_md = *stored_md;
        } else if (input.is_contiguous(MemoryFormat::ChannelsLast)) {
             user_src_md = memory::desc(src_dims, dt, memory::format_tag::nhwc);
        } else {
             user_src_md = memory::desc(src_dims, dt, memory::format_tag::nchw);
        }

        auto user_src_mem = memory(user_src_md, eng, input.data_ptr());
        
        if (expected_src_md != user_src_md) {
             void* src_buf = conv_tl_src_buf(expected_src_md.get_size(),
                                             reordered_input_fallback,
                                             input.device().type());
             src_mem = memory(expected_src_md, eng, src_buf);
             
             reorder r_prim;
             if (tl_conv.has_r_src && tl_conv.src_md == user_src_md) {
                 r_prim = tl_conv.r_src;
             } else {
                 bool r_found = false;
                 {
                     std::lock_guard<std::mutex> rlock(cached_entry->reorder_mtx);
                     for (const auto& item : cached_entry->reorder_input_cache) {
                         if (item.first == user_src_md) {
                             r_prim = item.second;
                             r_found = true;
                             break;
                         }
                     }
                     if (!r_found) {
                         r_prim = reorder(user_src_mem, src_mem);
                         cached_entry->reorder_input_cache.push_back({user_src_md, r_prim});
                     }
                 }
                 tl_conv.src_md = user_src_md;
                 tl_conv.r_src = r_prim;
                 tl_conv.has_r_src = true;
             }
             r_prim.execute(s, user_src_mem, src_mem);
        } else {
             src_mem = user_src_mem;
        }

        // 2. Weights (cached per TensorImpl + version + layout, with 1-entry TLS fast hit)
        memory weights_mem;
        Storage reordered_weight_storage;
        struct TlConv2dWeight {
            weak_intrusive_ptr<TensorImpl> owner;
            const TensorImpl* impl = nullptr;
            const void* data = nullptr;
            uint32_t version = 0;
            memory::desc source_md;
            memory::desc expected_md;
            Storage storage;
        };
        thread_local TlConv2dWeight tl_weight;
        constexpr size_t kMaxTlWeightBytes = 4ull << 20;

        auto load_cached_weight = [&](const memory::desc& source_md) -> bool {
            if (!cache_weight) return false;
            if (tl_weight.impl == weight_impl && tl_weight.data == weight_data &&
                tl_weight.version == weight_version && !tl_weight.owner.expired() &&
                tl_weight.owner.lock().get() == weight_impl &&
                tl_weight.source_md == source_md &&
                tl_weight.expected_md == expected_weights_md) {
                reordered_weight_storage = tl_weight.storage;
                weights_mem = memory(
                    expected_weights_md, eng, reordered_weight_storage.data());
                return true;
            }
            std::lock_guard<std::mutex> lock(weight_cache_mutex);
            auto it = weight_cache.find(weight_impl);
            if (it == weight_cache.end()) return false;
            auto& entries = it->second;
            entries.erase(
                std::remove_if(entries.begin(), entries.end(),
                               [](const CachedWeight& cached) {
                                   return cached.owner.expired();
                               }),
                entries.end());
            if (entries.empty()) {
                weight_cache.erase(it);
                return false;
            }
            for (const auto& cached : entries) {
                if (cached.owner.lock().get() == weight_impl &&
                    cached.data == weight_data && cached.version == weight_version &&
                    cached.source_md == source_md &&
                    cached.expected_md == expected_weights_md) {
                    reordered_weight_storage = cached.storage;
                    weights_mem = memory(
                        expected_weights_md, eng, reordered_weight_storage.data());
                    if (expected_weights_md.get_size() <= kMaxTlWeightBytes) {
                        tl_weight = {weight_owner, weight_impl, weight_data, weight_version,
                                     source_md, expected_weights_md, reordered_weight_storage};
                    }
                    return true;
                }
            }
            return false;
        };

        auto save_cached_weight = [&](const memory::desc& source_md) {
            if (!cache_weight) return;
            if (expected_weights_md.get_size() <= kMaxTlWeightBytes) {
                tl_weight = {weight_owner, weight_impl, weight_data, weight_version,
                             source_md, expected_weights_md, reordered_weight_storage};
            }
            std::lock_guard<std::mutex> lock(weight_cache_mutex);
            auto& entries = weight_cache[weight_impl];
            entries.erase(
                std::remove_if(
                    entries.begin(), entries.end(),
                    [&](const CachedWeight& cached) {
                        return cached.owner.expired() ||
                               (cached.source_md == source_md &&
                                cached.expected_md == expected_weights_md);
                    }),
                entries.end());
            entries.emplace_back(
                weight_owner, weight_data, weight_version,
                source_md, expected_weights_md, reordered_weight_storage);
        };
        
        if (weight.unsafeGetTensorImpl()->has_onednn_md()) {
             auto stored_md = std::static_pointer_cast<memory::desc>(weight.unsafeGetTensorImpl()->get_onednn_md());
             if (*stored_md == expected_weights_md) {
                 weights_mem = memory(*stored_md, eng, weight.data_ptr());
             } else if (!load_cached_weight(*stored_md)) {
                 auto w_src_mem = memory(*stored_md, eng, weight.data_ptr());
                 size_t required_size = expected_weights_md.get_size();
                 Allocator* allocator = getAllocator(weight.device().type());
                 reordered_weight_storage = Storage(required_size, allocator);
                 weights_mem = memory(
                     expected_weights_md, eng, reordered_weight_storage.data());
                 reorder(w_src_mem, weights_mem).execute(s, w_src_mem, weights_mem);
                 save_cached_weight(*stored_md);
             }
        } else {
             auto user_weights_md = groups > 1 
                 ? memory::desc(weights_dims, dt, memory::format_tag::goihw)
                 : memory::desc(weights_dims, dt, memory::format_tag::oihw);
                 
             if (expected_weights_md != user_weights_md &&
                 !load_cached_weight(user_weights_md)) {
                 auto user_mem = memory(user_weights_md, eng, weight.data_ptr());
                 
                 size_t required_size = expected_weights_md.get_size();
                 Allocator* allocator = getAllocator(weight.device().type());
                 reordered_weight_storage = Storage(required_size, allocator);
                 weights_mem = memory(
                     expected_weights_md, eng, reordered_weight_storage.data());
                 reorder(user_mem, weights_mem).execute(s, user_mem, weights_mem);
                 save_cached_weight(user_weights_md);
             } else {
                 if (expected_weights_md == user_weights_md) {
                     weights_mem = memory(user_weights_md, eng, weight.data_ptr());
                 }
             }
        }
        
        // 3. Output (cached output reorder + thread-local aligned workspace)
        memory dst_mem;
        const bool output_was_blocked = output.unsafeGetTensorImpl()->has_onednn_md();
        memory::desc user_dst_md;
        if (output_was_blocked) {
            auto stored_md = std::static_pointer_cast<memory::desc>(
                output.unsafeGetTensorImpl()->get_onednn_md());
            user_dst_md = *stored_md;
        } else if (output.is_contiguous(MemoryFormat::ChannelsLast)) {
            user_dst_md = memory::desc(dst_dims, dt, memory::format_tag::nhwc);
        } else {
            user_dst_md = memory::desc(dst_dims, dt, memory::format_tag::nchw);
        }

        const bool need_reorder_dst = (expected_dst_md != user_dst_md);
        Storage blocked_storage_fallback;
        if (need_reorder_dst) {
             void* dst_buf = conv_tl_dst_buf(expected_dst_md.get_size(),
                                             blocked_storage_fallback,
                                             output.device().type());
             dst_mem = memory(expected_dst_md, eng, dst_buf);
        } else {
             dst_mem = memory(expected_dst_md, eng, output.data_ptr());
        }
        
        memory bias_mem;
        const memory* bias_arg_ptr = nullptr;
        if (key.has_bias) {
            auto user_bias_md = memory::desc({bias.size(0)}, onednn_conv_dt(bias.dtype()), memory::format_tag::x);
            const auto& expected_bias_md = cached_entry->expected_bias_md;

            if (expected_bias_md != user_bias_md) {
                 auto user_bias_mem = memory(user_bias_md, eng, bias.data_ptr());
                 bias_mem = memory(expected_bias_md, eng);
                 reorder(user_bias_mem, bias_mem).execute(s, user_bias_mem, bias_mem);
            } else {
                 bias_mem = memory(user_bias_md, eng, bias.data_ptr());
            }
            bias_arg_ptr = &bias_mem;
        }

        Storage scratch_fallback;
        memory scratch_mem;
        const memory* scratch_arg_ptr = nullptr;
        if (cached_entry->scratchpad_bytes > 0) {
            void* sp_buf = conv_tl_scratch_buf(cached_entry->scratchpad_bytes,
                                               scratch_fallback,
                                               output.device().type());
            scratch_mem = memory(cached_entry->scratchpad_md, eng, sp_buf);
            scratch_arg_ptr = &scratch_mem;
        }

        conv_onednn_exec(conv, s, src_mem, weights_mem, dst_mem, bias_arg_ptr, scratch_arg_ptr);
        
        if (need_reorder_dst) {
             bool fast_dst_done = false;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
             if (cached_entry->dst_is_abcd8b && !output_was_blocked && !nhwc_act &&
                 output.is_contiguous() && !output.is_contiguous(MemoryFormat::ChannelsLast) &&
                 dt == memory::data_type::f32 && __builtin_cpu_supports("avx2")) {
                 s.wait();
                 conv_abcd8b_to_nchw_avx2(
                     static_cast<const float*>(dst_mem.get_data_handle()),
                     output.data_ptr<float>(),
                     dst_dims[0], dst_dims[1], dst_dims[2] * dst_dims[3]);
                 fast_dst_done = true;
             }
#endif
             if (!fast_dst_done) {
                 auto user_dst_mem = memory(user_dst_md, eng, output.data_ptr());
                 reorder r_dst;
                 if (tl_conv.has_r_dst && tl_conv.dst_md == user_dst_md) {
                     r_dst = tl_conv.r_dst;
                 } else {
                     bool r_found = false;
                     {
                         std::lock_guard<std::mutex> rlock(cached_entry->reorder_mtx);
                         for (const auto& item : cached_entry->reorder_output_cache) {
                             if (item.first == user_dst_md) {
                                 r_dst = item.second;
                                 r_found = true;
                                 break;
                             }
                         }
                         if (!r_found) {
                             r_dst = reorder(dst_mem, user_dst_mem);
                             cached_entry->reorder_output_cache.push_back({user_dst_md, r_dst});
                         }
                     }
                     tl_conv.dst_md = user_dst_md;
                     tl_conv.r_dst = r_dst;
                     tl_conv.has_r_dst = true;
                 }
                 r_dst.execute(s, dst_mem, user_dst_mem);
                 s.wait();
             }
        } else {
             s.wait();
        }

        if (output.unsafeGetTensorImpl()->has_onednn_md() && !output_was_blocked) {
            output.unsafeGetTensorImpl()->set_onednn_md(nullptr);
        }

        return true;
    } catch (dnnl::error& e) {
        return false;
    }
    catch (...) {
        return false;
    }
}

bool conv2d_onednn_qint8(
    const Tensor& input, const Tensor& weight, const Tensor& bias_f,
    double input_scale, int64_t input_zero_point, double weight_scale,
    int64_t weight_zero_point, double out_scale, int64_t out_zero_point,
    const std::vector<int64_t>& stride, int64_t pH_top, int64_t pH_bottom,
    int64_t pW_left, int64_t pW_right, const std::vector<int64_t>& dilation,
    int64_t groups, Tensor& output) {
    if (!OneDNNContext::is_enabled()) return false;
    if (input.dtype() != DType::QInt8 || weight.dtype() != DType::QInt8) {
        return false;
    }
    // oneDNN CPU int8 convolution does not support non-zero weight zero points
    // and throws unimplemented if DNNL_ARG_WEIGHTS zero_points mask is set.
    if (weight_zero_point != 0) {
        return false;
    }
    try {
        auto& eng = OneDNNContext::get_engine();
        auto& s = OneDNNContext::get_stream();
        const dnnl::memory::data_type dt = dnnl::memory::data_type::s8;

        const int64_t N = input.size(0), IC = input.size(1);
        const int64_t IH = input.size(2), IW = input.size(3);
        const int64_t OC = output.size(1);
        const int64_t OH = output.size(2), OW = output.size(3);
        const int64_t KH = weight.size(2), KW = weight.size(3);
        memory::dims src_dims = {N, IC, IH, IW};
        memory::dims dst_dims = {N, OC, OH, OW};
        memory::dims weights_dims =
            (groups > 1)
                ? memory::dims{groups, weight.size(0) / groups, weight.size(1),
                               KH, KW}
                : memory::dims{weight.size(0), weight.size(1), KH, KW};

        ConvKey key;
        key.n = N;
        key.ic = IC;
        key.ih = IH;
        key.iw = IW;
        key.oc = OC;
        key.kh = KH;
        key.kw = KW;
        key.oh = OH;
        key.ow = OW;
        key.sh = stride[0];
        key.sw = stride[1];
        key.ph_t = pH_top;
        key.ph_b = pH_bottom;
        key.pw_l = pW_left;
        key.pw_r = pW_right;
        key.dh = dilation[0];
        key.dw = dilation[1];
        key.groups = groups;
        key.has_bias = (bias_f.defined() && bias_f.numel() > 0);
        key.dt = static_cast<int>(dt);
        key.type = 0;

        dnnl::primitive_attr attr;
        attr.set_scales_mask(DNNL_ARG_SRC, 0);
        attr.set_scales_mask(DNNL_ARG_WEIGHTS, 0);
        attr.set_scales_mask(DNNL_ARG_DST, 0);
        attr.set_zero_points_mask(DNNL_ARG_SRC, 0);
        attr.set_zero_points_mask(DNNL_ARG_DST, 0);

        struct CachedQConv {
            convolution_forward::primitive_desc pd;
            convolution_forward prim;
            memory::desc expected_src_md;
            memory::desc expected_weights_md;
            memory::desc expected_dst_md;
            dnnl::memory scratchpad;
            bool has_scratchpad = false;
        };
        static std::unordered_map<ConvKey, CachedQConv> cache;
        static std::mutex mtx;

        CachedQConv entry;
        bool found = false;
        {
            std::lock_guard<std::mutex> lock(mtx);
            auto it = cache.find(key);
            if (it != cache.end()) {
                entry = it->second;
                found = true;
            }
        }

        if (!found) {
            memory::desc src_md(src_dims, dt, memory::format_tag::any);
            memory::desc weights_md(weights_dims, dt, memory::format_tag::any);
            memory::desc dst_md(dst_dims, dt, memory::format_tag::any);
            memory::desc bias_md;
            if (key.has_bias) {
                bias_md = memory::desc({bias_f.size(0)},
                                    memory::data_type::f32,
                                    memory::format_tag::any);
            }
            memory::dims strides_dims = {stride[0], stride[1]};
            memory::dims padding_l_dims = {pH_top, pW_left};
            memory::dims padding_r_dims = {pH_bottom, pW_right};
            memory::dims dilates_dims = {dilation[0] - 1, dilation[1] - 1};
            auto conv_pd = convolution_forward::primitive_desc(
                eng, prop_kind::forward_inference,
                algorithm::convolution_auto, src_md, weights_md, bias_md,
                dst_md, strides_dims, dilates_dims, padding_l_dims,
                padding_r_dims, attr);
            auto conv = convolution_forward(conv_pd);
            entry = CachedQConv{conv_pd,
                                 conv,
                                 conv_pd.src_desc(),
                                 conv_pd.weights_desc(),
                                 conv_pd.dst_desc(),
                                 dnnl::memory(),
                                 false};
            if (conv_pd.scratchpad_desc().get_size() > 0) {
                entry.scratchpad = dnnl::memory(conv_pd.scratchpad_desc(), eng);
                entry.has_scratchpad = true;
            }
            std::lock_guard<std::mutex> lock(mtx);
            cache.insert({key, entry});
        }

        memory src_mem;
        Storage reordered_input_storage;
        const auto user_src_md =
            memory::desc(src_dims, dt, memory::format_tag::nchw);
        auto user_src_mem = memory(user_src_md, eng, input.data_ptr());
        if (entry.expected_src_md != user_src_md) {
            const size_t req_size = entry.expected_src_md.get_size();
            Allocator* allocator = getAllocator(input.device().type());
            reordered_input_storage = Storage(req_size, allocator);
            src_mem = memory(entry.expected_src_md, eng,
                             reordered_input_storage.data());
            reorder(user_src_mem, src_mem).execute(s, user_src_mem, src_mem);
        } else {
            src_mem = user_src_mem;
        }

        memory weights_mem;
        Storage reordered_weight_storage;
        const auto user_w_md =
            memory::desc(weights_dims, dt, memory::format_tag::nchw);
        auto user_w_mem = memory(user_w_md, eng, weight.data_ptr());
        if (entry.expected_weights_md != user_w_md) {
            const size_t req_size = entry.expected_weights_md.get_size();
            Allocator* allocator = getAllocator(weight.device().type());
            reordered_weight_storage = Storage(req_size, allocator);
            weights_mem = memory(entry.expected_weights_md, eng,
                              reordered_weight_storage.data());
            reorder(user_w_mem, weights_mem).execute(s, user_w_mem, weights_mem);
        } else {
            weights_mem = user_w_mem;
        }

        std::unordered_map<int, memory> args;
        args.insert({DNNL_ARG_SRC, src_mem});
        args.insert({DNNL_ARG_WEIGHTS, weights_mem});

        if (key.has_bias) {
            const auto user_bias_md =
                memory::desc({bias_f.size(0)}, memory::data_type::f32,
                             memory::format_tag::x);
            const auto expected_bias_md = entry.pd.bias_desc();
            memory bias_mem;
            if (expected_bias_md != user_bias_md) {
                auto user_bias_mem =
                    memory(user_bias_md, eng, bias_f.data_ptr());
                bias_mem = memory(expected_bias_md, eng);
                reorder(user_bias_mem, bias_mem)
                    .execute(s, user_bias_mem, bias_mem);
            } else {
                bias_mem = memory(user_bias_md, eng, bias_f.data_ptr());
            }
            args.insert({DNNL_ARG_BIAS, bias_mem});
        }

        memory dst_mem;
        Storage blocked_output_storage;
        const auto user_dst_md =
            memory::desc(dst_dims, dt, memory::format_tag::nchw);
        const bool need_reorder_dst =
            (entry.expected_dst_md != user_dst_md);
        if (need_reorder_dst) {
            const size_t req_size = entry.expected_dst_md.get_size();
            Allocator* allocator = getAllocator(output.device().type());
            blocked_output_storage = Storage(req_size, allocator);
            dst_mem = memory(entry.expected_dst_md, eng,
                         blocked_output_storage.data());
        } else {
            dst_mem = memory(entry.expected_dst_md, eng, output.data_ptr());
        }
        args.insert({DNNL_ARG_DST, dst_mem});

        float sc_src = static_cast<float>(input_scale);
        float sc_wei = static_cast<float>(weight_scale);
        float sc_dst = static_cast<float>(out_scale);
        int32_t zp_src = static_cast<int32_t>(input_zero_point);
        int32_t zp_dst = static_cast<int32_t>(out_zero_point);
        memory sc_src_mem({{1}, memory::data_type::f32, {1}}, eng, &sc_src);
        memory sc_wei_mem({{1}, memory::data_type::f32, {1}}, eng, &sc_wei);
        memory sc_dst_mem({{1}, memory::data_type::f32, {1}}, eng, &sc_dst);
        memory zp_src_mem({{1}, memory::data_type::s32, {1}}, eng, &zp_src);
        memory zp_dst_mem({{1}, memory::data_type::s32, {1}}, eng, &zp_dst);
        args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, sc_src_mem});
        args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, sc_wei_mem});
        args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_DST, sc_dst_mem});
        args.insert({DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_SRC, zp_src_mem});
        args.insert({DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_DST, zp_dst_mem});

        if (entry.has_scratchpad) {
            args.insert({DNNL_ARG_SCRATCHPAD, entry.scratchpad});
        }

        entry.prim.execute(s, args);
        if (need_reorder_dst) {
            auto user_dst_mem = memory(user_dst_md, eng, output.data_ptr());
            reorder(dst_mem, user_dst_mem).execute(s, dst_mem, user_dst_mem);
        }
        s.wait();
        return true;
    } catch (...) {
        return false;
    }
}

static bool conv3d_onednn(const Tensor& input, const Tensor& weight, const Tensor& bias,
                         const std::vector<int64_t>& stride, 
                         int64_t pD_front, int64_t pD_back,
                         int64_t pH_top, int64_t pH_bottom, 
                         int64_t pW_left, int64_t pW_right,
                         const std::vector<int64_t>& dilation, int64_t groups,
                         Tensor& output) {
    
    if (!OneDNNContext::is_enabled()) return false;
    const dnnl::memory::data_type dt = onednn_conv_dt(input.dtype());
    if (dt == dnnl::memory::data_type::undef || weight.dtype() != input.dtype()) return false;
    if (std::getenv("TP_DISABLE_ONEDNN_CONV3D")) return false;
    try {
        auto& eng = OneDNNContext::get_engine();
        auto& s = OneDNNContext::get_stream();

        const bool src_cl = input.is_contiguous(MemoryFormat::ChannelsLast3d);
        const bool dst_cl = output.is_contiguous(MemoryFormat::ChannelsLast3d);

        memory::dims src_dims = {input.size(0), input.size(1), input.size(2), input.size(3), input.size(4)};
        memory::dims dst_dims = {output.size(0), output.size(1), output.size(2), output.size(3), output.size(4)};

        memory::dims weights_dims;
        if (groups > 1) {
            weights_dims = {groups, weight.size(0)/groups, weight.size(1), weight.size(2), weight.size(3), weight.size(4)};
        } else {
            weights_dims = {weight.size(0), weight.size(1), weight.size(2), weight.size(3), weight.size(4)};
        }

        ConvKey key;
        key.n = input.size(0); key.ic = input.size(1);
        key.id = input.size(2); key.ih = input.size(3); key.iw = input.size(4);
        key.oc = output.size(1);
        key.od = output.size(2); key.oh = output.size(3); key.ow = output.size(4);
        key.kd = weight.size(2); key.kh = weight.size(3); key.kw = weight.size(4);
        key.sd = stride[0]; key.sh = stride[1]; key.sw = stride[2];
        key.pd_f = pD_front; key.pd_k = pD_back;
        key.ph_t = pH_top; key.ph_b = pH_bottom;
        key.pw_l = pW_left; key.pw_r = pW_right;
        key.dd = dilation[0]; key.dh = dilation[1]; key.dw = dilation[2];
        key.groups = groups;
        key.has_bias = (bias.defined() && bias.numel() > 0);
        key.nhwc = (src_cl || dst_cl);
        key.dt = static_cast<int>(dt);
        key.type = 10; // conv3d forward

        struct CachedConv3d {
            convolution_forward::primitive_desc pd;
            convolution_forward prim;
            memory::desc expected_src_md;
            memory::desc expected_weights_md;
            memory::desc expected_dst_md;
            memory::desc expected_bias_md;
            memory::desc scratchpad_md;
            size_t scratchpad_bytes = 0;
            bool src_is_ndhwc = false;
            bool dst_is_ndhwc = false;
            bool dst_is_abcde8b = false;
            std::mutex reorder_mtx;
            std::vector<std::pair<memory::desc, reorder>> reorder_src_cache;
            std::vector<std::pair<memory::desc, reorder>> reorder_dst_cache;
        };
        static std::unordered_map<ConvKey, std::shared_ptr<CachedConv3d>> cache;
        static std::mutex mtx;

        struct TlConv3dSlot {
            ConvKey key;
            std::shared_ptr<CachedConv3d> entry;
            memory::desc src_md;
            reorder r_src;
            bool has_r_src = false;
            memory::desc dst_md;
            reorder r_dst;
            bool has_r_dst = false;
        };
        thread_local TlConv3dSlot tl_conv3d;

        std::shared_ptr<CachedConv3d> cached_entry;
        const bool tl_conv3d_hit = (tl_conv3d.entry && tl_conv3d.key == key);
        if (tl_conv3d_hit) {
            cached_entry = tl_conv3d.entry;
        } else {
            std::lock_guard<std::mutex> lock(mtx);
            auto it = cache.find(key);
            if (it != cache.end()) cached_entry = it->second;
        }
        if (!cached_entry) {
            memory::dims strides_dims = {stride[0], stride[1], stride[2]};
            memory::dims padding_l_dims = {pD_front, pH_top, pW_left};
            memory::dims padding_r_dims = {pD_back, pH_bottom, pW_right};
            memory::dims dilates_dims = {dilation[0] - 1, dilation[1] - 1, dilation[2] - 1};

            auto user_src_md = memory::desc(src_dims, dt,
                                            src_cl ? memory::format_tag::ndhwc
                                                   : memory::format_tag::ncdhw);
            auto user_dst_md = memory::desc(dst_dims, dt,
                                            dst_cl ? memory::format_tag::ndhwc
                                                   : memory::format_tag::ncdhw);
            memory::desc weights_any = memory::desc(weights_dims, dt, memory::format_tag::any);
            if (groups > 1 && (src_cl || dst_cl)) {
                weights_any = memory::desc(weights_dims, dt, memory::format_tag::godhwi);
            }
            auto bias_md = key.has_bias
                ? memory::desc({key.oc}, memory::data_type::f32, memory::format_tag::x)
                : memory::desc();

            dnnl::primitive_attr sp_attr;
            sp_attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
            auto probe_pd = convolution_forward::primitive_desc(
                eng, prop_kind::forward_inference, algorithm::convolution_auto,
                memory::desc(src_dims, dt, memory::format_tag::any),
                weights_any, bias_md,
                memory::desc(dst_dims, dt, memory::format_tag::any),
                strides_dims, dilates_dims, padding_l_dims, padding_r_dims, sp_attr);
            convolution_forward::primitive_desc conv_pd;
            if (src_cl || dst_cl) {
                try {
                    conv_pd = convolution_forward::primitive_desc(
                        eng, prop_kind::forward_inference, algorithm::convolution_auto,
                        user_src_md, probe_pd.weights_desc(), bias_md, user_dst_md,
                        strides_dims, dilates_dims, padding_l_dims, padding_r_dims, sp_attr);
                } catch (const dnnl::error&) {
                    conv_pd = probe_pd;
                }
            } else {
                conv_pd = probe_pd;
            }
            auto entry = std::make_shared<CachedConv3d>();
            entry->pd = std::move(conv_pd);
            entry->prim = convolution_forward(entry->pd);
            entry->expected_src_md = entry->pd.src_desc();
            entry->expected_weights_md = entry->pd.weights_desc();
            entry->expected_dst_md = entry->pd.dst_desc();
            if (key.has_bias) entry->expected_bias_md = entry->pd.bias_desc();
            entry->scratchpad_md = entry->pd.scratchpad_desc();
            entry->scratchpad_bytes = entry->scratchpad_md.get_size();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (dt == memory::data_type::f32) {
                const int64_t src_sp = src_dims[2] * src_dims[3] * src_dims[4];
                if (!src_cl && (src_dims[1] % 8 == 0) && src_sp >= 64) {
                    auto ndhwc_s = memory::desc(src_dims, dt, memory::format_tag::ndhwc);
                    entry->src_is_ndhwc = (entry->expected_src_md == ndhwc_s) ||
                        (src_dims[1] == 8 && entry->expected_src_md ==
                             memory::desc(src_dims, dt, memory::format_tag::aBcde8b)) ||
                        (src_dims[1] == 16 && entry->expected_src_md ==
                             memory::desc(src_dims, dt, memory::format_tag::aBcde16b));
                }
                const int64_t dst_sp = dst_dims[2] * dst_dims[3] * dst_dims[4];
                if (!dst_cl && (dst_dims[1] % 8 == 0) && dst_sp >= 64) {
                    auto ndhwc_d = memory::desc(dst_dims, dt, memory::format_tag::ndhwc);
                    auto abcde8b_d = memory::desc(dst_dims, dt, memory::format_tag::aBcde8b);
                    entry->dst_is_ndhwc = (entry->expected_dst_md == ndhwc_d) ||
                        (dst_dims[1] == 8 && entry->expected_dst_md == abcde8b_d) ||
                        (dst_dims[1] == 16 && entry->expected_dst_md ==
                             memory::desc(dst_dims, dt, memory::format_tag::aBcde16b));
                    if (!entry->dst_is_ndhwc) {
                        entry->dst_is_abcde8b = (entry->expected_dst_md == abcde8b_d);
                    }
                }
            }
#endif
            {
                std::lock_guard<std::mutex> lock(mtx);
                auto [it, inserted] = cache.emplace(key, entry);
                cached_entry = it->second;
            }
        }
        if (!tl_conv3d_hit) {
            tl_conv3d.key = key;
            tl_conv3d.entry = cached_entry;
            tl_conv3d.has_r_src = false;
            tl_conv3d.has_r_dst = false;
        }

        const auto& expected_dst_md = cached_entry->expected_dst_md;
        const bool output_was_blocked = output.unsafeGetTensorImpl()->has_onednn_md();
        memory::desc user_dst_md;
        if (output_was_blocked) {
            auto stored_md = std::static_pointer_cast<memory::desc>(
                output.unsafeGetTensorImpl()->get_onednn_md());
            user_dst_md = *stored_md;
        } else {
            user_dst_md = memory::desc(
                dst_dims, dt,
                dst_cl ? memory::format_tag::ndhwc
                       : memory::format_tag::ncdhw);
        }
        const bool need_reorder_dst = (expected_dst_md != user_dst_md);

        memory dst_mem;
        Storage blocked_storage_fallback;
        if (need_reorder_dst) {
             void* dst_buf = conv_tl_dst_buf(expected_dst_md.get_size(),
                                             blocked_storage_fallback,
                                             output.device().type());
             dst_mem = memory(expected_dst_md, eng, dst_buf);
        } else {
             dst_mem = memory(expected_dst_md, eng, output.data_ptr());
        }

        const auto& expected_src_md = cached_entry->expected_src_md;
        const auto& expected_weights_md = cached_entry->expected_weights_md;

        // 1. Input (fast AVX2 ncdhw->ndhwc transpose or cached reorder + TLS buffer)
        memory src_mem;
        Storage src_storage_fallback;
        auto user_src_md = memory::desc(
            src_dims, dt,
            src_cl ? memory::format_tag::ndhwc
                   : memory::format_tag::ncdhw);
        if (expected_src_md != user_src_md) {
             void* src_buf = conv_tl_src_buf(expected_src_md.get_size(),
                                             src_storage_fallback,
                                             input.device().type());
             src_mem = memory(expected_src_md, eng, src_buf);
             bool fast_src_done = false;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
             if (cached_entry->src_is_ndhwc && !src_cl &&
                 !input.unsafeGetTensorImpl()->has_onednn_md() &&
                 input.is_contiguous() && dt == memory::data_type::f32 &&
                 __builtin_cpu_supports("avx2")) {
                 conv_ncs_to_nsc_avx2(
                     input.data_ptr<float>(),
                     static_cast<float*>(src_buf),
                     src_dims[0], src_dims[1],
                     src_dims[2] * src_dims[3] * src_dims[4]);
                 fast_src_done = true;
             }
#endif
             if (!fast_src_done) {
                 auto user_src_mem = memory(user_src_md, eng, input.data_ptr());
                 reorder r_src;
                 if (tl_conv3d.has_r_src && tl_conv3d.src_md == user_src_md) {
                     r_src = tl_conv3d.r_src;
                 } else {
                     bool r_found = false;
                     {
                         std::lock_guard<std::mutex> rlock(cached_entry->reorder_mtx);
                         for (const auto& item : cached_entry->reorder_src_cache) {
                             if (item.first == user_src_md) {
                                 r_src = item.second;
                                 r_found = true;
                                 break;
                             }
                         }
                         if (!r_found) {
                             r_src = reorder(user_src_mem, src_mem);
                             cached_entry->reorder_src_cache.push_back({user_src_md, r_src});
                         }
                     }
                     tl_conv3d.src_md = user_src_md;
                     tl_conv3d.r_src = r_src;
                     tl_conv3d.has_r_src = true;
                 }
                 r_src.execute(s, user_src_mem, src_mem);
             }
        } else {
             src_mem = memory(user_src_md, eng, input.data_ptr());
        }

        // 2. Weights reorder (cached per live TensorImpl + version + layout, with 1-entry TLS fast hit)
        memory weights_mem;
        Storage weights_storage_handle;
        {
            memory::desc user_weights_md = weight.is_contiguous(MemoryFormat::ChannelsLast3d)
                ? memory::desc(weights_dims, dt,
                               groups > 1 ? memory::format_tag::godhwi : memory::format_tag::odhwi)
                : memory::desc(weights_dims, dt,
                               groups > 1 ? memory::format_tag::goidhw : memory::format_tag::oidhw);
            if (expected_weights_md != user_weights_md) {
                struct CachedReorder {
                    weak_intrusive_ptr<TensorImpl> owner;
                    const void* data;
                    uint32_t version;
                    memory::desc user_md;
                    memory::desc expected_md;
                    Storage storage;
                };
                struct TlConv3dWeight {
                    weak_intrusive_ptr<TensorImpl> owner;
                    const TensorImpl* impl = nullptr;
                    const void* data = nullptr;
                    uint32_t version = 0;
                    memory::desc user_md;
                    memory::desc expected_md;
                    Storage storage;
                };
                static std::mutex wr_mtx;
                static std::unordered_map<const TensorImpl*, std::vector<CachedReorder>> wr_cache;
                thread_local TlConv3dWeight tl_w3d;
                constexpr size_t kMaxTlWeightBytes = 4ull << 20;

                const auto& w_owner = weight.unsafeGetTensorImpl();
                const TensorImpl* w_impl = w_owner.get();
                void* w_mutable = weight.data_ptr();
                const void* w_data = w_mutable;
                const uint32_t w_version = w_impl->version();

                bool hit = false;
                if (tl_w3d.impl == w_impl && tl_w3d.data == w_data &&
                    tl_w3d.version == w_version && !tl_w3d.owner.expired() &&
                    tl_w3d.owner.lock().get() == w_impl &&
                    tl_w3d.user_md == user_weights_md &&
                    tl_w3d.expected_md == expected_weights_md) {
                    weights_storage_handle = tl_w3d.storage;
                    weights_mem = memory(expected_weights_md, eng, weights_storage_handle.data());
                    hit = true;
                }
                if (!hit) {
                    std::lock_guard<std::mutex> lock(wr_mtx);
                    auto wit = wr_cache.find(w_impl);
                    if (wit != wr_cache.end()) {
                        auto& entries = wit->second;
                        entries.erase(
                            std::remove_if(entries.begin(), entries.end(),
                                           [](const CachedReorder& c) { return c.owner.expired(); }),
                            entries.end());
                        if (entries.empty()) {
                            wr_cache.erase(wit);
                        } else {
                            for (const auto& c : entries) {
                                if (c.owner.lock().get() == w_impl &&
                                    c.data == w_data && c.version == w_version &&
                                    c.user_md == user_weights_md &&
                                    c.expected_md == expected_weights_md) {
                                    weights_storage_handle = c.storage;
                                    weights_mem = memory(expected_weights_md, eng, weights_storage_handle.data());
                                    if (expected_weights_md.get_size() <= kMaxTlWeightBytes) {
                                        tl_w3d = {w_owner, w_impl, w_data, w_version,
                                                  user_weights_md, expected_weights_md, weights_storage_handle};
                                    }
                                    hit = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (!hit) {
                    size_t req_size = expected_weights_md.get_size();
                    Allocator* allocator = getAllocator(weight.device().type());
                    weights_storage_handle = Storage(req_size, allocator);
                    weights_mem = memory(expected_weights_md, eng, weights_storage_handle.data());
                    auto user_weights_mem = memory(user_weights_md, eng, w_mutable);
                    reorder(user_weights_mem, weights_mem).execute(s, user_weights_mem, weights_mem);
                    if (req_size <= kMaxTlWeightBytes) {
                        tl_w3d = {w_owner, w_impl, w_data, w_version,
                                  user_weights_md, expected_weights_md, weights_storage_handle};
                    }
                    std::lock_guard<std::mutex> lock(wr_mtx);
                    auto& entries = wr_cache[w_impl];
                    entries.erase(std::remove_if(entries.begin(), entries.end(),
                                                 [&](const CachedReorder& c) {
                                                     return c.owner.expired() ||
                                                            (c.user_md == user_weights_md &&
                                                             c.expected_md == expected_weights_md);
                                                 }),
                                  entries.end());
                    entries.push_back({w_owner, w_data, w_version,
                                       user_weights_md, expected_weights_md, weights_storage_handle});
                }
            } else {
                weights_mem = memory(user_weights_md, eng, weight.data_ptr());
            }
        }

        memory bias_mem;
        Storage bias_storage_handle;
        const memory* bias_arg_ptr = nullptr;
        if (key.has_bias) {
            const auto& expected_bias_md = cached_entry->expected_bias_md;
            auto user_bias_md = memory::desc({bias.size(0)}, onednn_conv_dt(bias.dtype()), memory::format_tag::x);
            if (expected_bias_md != user_bias_md) {
                 size_t req_size = expected_bias_md.get_size();
                 Allocator* allocator = getAllocator(bias.device().type());
                 bias_storage_handle = Storage(req_size, allocator);
                 bias_mem = memory(expected_bias_md, eng, bias_storage_handle.data());
                 auto user_bias_mem = memory(user_bias_md, eng, bias.data_ptr());
                 reorder(user_bias_mem, bias_mem).execute(s, user_bias_mem, bias_mem);
            } else {
                 bias_mem = memory(user_bias_md, eng, bias.data_ptr());
            }
            bias_arg_ptr = &bias_mem;
        }

        Storage scratch_fallback;
        memory scratch_mem;
        const memory* scratch_arg_ptr = nullptr;
        if (cached_entry->scratchpad_bytes > 0) {
            void* sp_buf = conv_tl_scratch_buf(cached_entry->scratchpad_bytes,
                                               scratch_fallback,
                                               output.device().type());
            scratch_mem = memory(cached_entry->scratchpad_md, eng, sp_buf);
            scratch_arg_ptr = &scratch_mem;
        }

        conv_onednn_exec(cached_entry->prim, s, src_mem, weights_mem, dst_mem,
                         bias_arg_ptr, scratch_arg_ptr);

        if (need_reorder_dst) {
             bool fast_dst_done = false;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
             if (!output_was_blocked && !dst_cl && output.is_contiguous() &&
                 dt == memory::data_type::f32 && __builtin_cpu_supports("avx2")) {
                 if (cached_entry->dst_is_ndhwc) {
                     s.wait();
                     conv_nsc_to_ncs_avx2(
                         static_cast<const float*>(dst_mem.get_data_handle()),
                         output.data_ptr<float>(),
                         dst_dims[0], dst_dims[1],
                         dst_dims[2] * dst_dims[3] * dst_dims[4]);
                     fast_dst_done = true;
                 } else if (cached_entry->dst_is_abcde8b) {
                     s.wait();
                     conv_abcd8b_to_nchw_avx2(
                         static_cast<const float*>(dst_mem.get_data_handle()),
                         output.data_ptr<float>(),
                         dst_dims[0], dst_dims[1],
                         dst_dims[2] * dst_dims[3] * dst_dims[4]);
                     fast_dst_done = true;
                 }
             }
#endif
             if (!fast_dst_done) {
                 auto user_dst_mem = memory(user_dst_md, eng, output.data_ptr());
                 reorder r_dst;
                 if (tl_conv3d.has_r_dst && tl_conv3d.dst_md == user_dst_md) {
                     r_dst = tl_conv3d.r_dst;
                 } else {
                     bool r_found = false;
                     {
                         std::lock_guard<std::mutex> rlock(cached_entry->reorder_mtx);
                         for (const auto& item : cached_entry->reorder_dst_cache) {
                             if (item.first == user_dst_md) {
                                 r_dst = item.second;
                                 r_found = true;
                                 break;
                             }
                         }
                         if (!r_found) {
                             r_dst = reorder(dst_mem, user_dst_mem);
                             cached_entry->reorder_dst_cache.push_back({user_dst_md, r_dst});
                         }
                     }
                     tl_conv3d.dst_md = user_dst_md;
                     tl_conv3d.r_dst = r_dst;
                     tl_conv3d.has_r_dst = true;
                 }
                 r_dst.execute(s, dst_mem, user_dst_mem);
                 s.wait();
             }
        } else {
             s.wait();
        }

        if (output.unsafeGetTensorImpl()->has_onednn_md() && !output_was_blocked) {
            output.unsafeGetTensorImpl()->set_onednn_md(nullptr);
        }

        return true;
    } catch (dnnl::error& e) {
        if (std::getenv("TP_DBG_CONV3D"))
            std::cerr << "[conv3d] dnnl error: " << e.what() << std::endl;
        return false;
    }
    catch (...) {
        return false;
    }
}

// NHWC 直通 backward 路径：oneDNN 在连续 NHWC 用户内存上直接执行卷积
// backward（权重用 HWIO），避免每次调用中 NCHW<->blocked 的显式重排。
// 输入/梯度先转为 NHWC 连续，结果再转回 NCHW/OIHW。
#ifdef USE_ONEDNN
static bool conv2d_grad_input_nhwc(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    const std::vector<int64_t>& stride,
    int64_t pH_top, int64_t pH_bottom, int64_t pW_left, int64_t pW_right,
    const std::vector<int64_t>& dilation, int64_t groups,
    Tensor& grad_input) {
    if (!OneDNNContext::is_enabled()) return false;
    if (input.dtype() != DType::Float32) return false;
    if (groups != 1) return false;
    if (input.dim() != 4 || weight.dim() != 4) return false;

    const int64_t N = input.size(0);
    const int64_t C_in = input.size(1);
    const int64_t H_in = input.size(2);
    const int64_t W_in = input.size(3);
    const int64_t C_out = weight.size(0);
    const int64_t kH = weight.size(2);
    const int64_t kW = weight.size(3);
    const int64_t H_out = grad_output.size(2);
    const int64_t W_out = grad_output.size(3);

    ConvKey key;
    key.n = N; key.ic = C_in; key.ih = H_in; key.iw = W_in;
    key.oc = C_out; key.kh = kH; key.kw = kW;
    key.oh = H_out; key.ow = W_out;
    key.sh = stride[0]; key.sw = stride[1];
    key.ph_t = pH_top; key.ph_b = pH_bottom; key.pw_l = pW_left; key.pw_r = pW_right;
    key.dh = dilation[0]; key.dw = dilation[1];
    key.groups = groups;
    key.has_bias = false;
    key.type = 1; // bwd_data

    struct CachedNHWCBwdData {
        convolution_backward_data::primitive_desc pd;
        convolution_backward_data prim;
        // Allocated once with the primitive and reused across calls; the
        // scratchpad is written by the primitive during execute().
        dnnl::memory scratchpad;
        bool has_scratchpad = false;
    };
    static std::unordered_map<ConvKey, CachedNHWCBwdData> cache;
    static std::mutex mtx;

    try {
        auto& eng = OneDNNContext::get_engine();
        auto& s = OneDNNContext::get_stream();

        memory::dims src_dims = {N, H_out, W_out, C_out};
        memory::dims diff_src_dims = {N, H_in, W_in, C_in};
        memory::dims weights_dims = {kH, kW, C_in, C_out};
        memory::dims strides_dims = {stride[0], stride[1]};
        memory::dims padding_l = {pH_top, pW_left};
        memory::dims padding_r = {pH_bottom, pW_right};
        memory::dims dilates = {dilation[0] - 1, dilation[1] - 1};

        auto src_md = memory::desc(src_dims, memory::data_type::f32, memory::format_tag::nhwc);
        auto diff_src_md = memory::desc(diff_src_dims, memory::data_type::f32, memory::format_tag::nhwc);
        auto weights_md = memory::desc(weights_dims, memory::data_type::f32, memory::format_tag::hwio);

        CachedNHWCBwdData entry;
        bool found = false;
        {
            std::lock_guard<std::mutex> lock(mtx);
            auto it = cache.find(key);
            if (it != cache.end()) {
                entry = it->second;
                found = true;
            }
        }
        if (!found) {
            // Backward kernels leave the algorithm to the engine heuristics:
            // hand-picking winograd here silently executes a slow emulated
            // path on ISAs without native winograd backward support.
            dnnl::algorithm algo = algorithm::convolution_auto;
            convolution_forward::primitive_desc fwd_pd;
            try {
                fwd_pd = convolution_forward::primitive_desc(
                    eng, prop_kind::forward_inference, algo,
                    src_md, weights_md, memory::desc(), src_md,
                    strides_dims, dilates, padding_l, padding_r);
            } catch (...) {
                if (algo == algorithm::convolution_auto) return false;
                try {
                    fwd_pd = convolution_forward::primitive_desc(
                        eng, prop_kind::forward_inference, algorithm::convolution_auto,
                        src_md, weights_md, memory::desc(), src_md,
                        strides_dims, dilates, padding_l, padding_r);
                } catch (...) {
                    return false;
                }
                algo = algorithm::convolution_auto;
            }

            convolution_backward_data::primitive_desc bwd_pd;
            try {
                bwd_pd = convolution_backward_data::primitive_desc(
                    eng, algo,
                    src_md, weights_md, src_md,
                    strides_dims, dilates, padding_l, padding_r,
                    fwd_pd);
            } catch (...) {
                if (algo != algorithm::convolution_auto) {
                    try {
                        bwd_pd = convolution_backward_data::primitive_desc(
                            eng, algorithm::convolution_auto,
                            src_md, weights_md, src_md,
                            strides_dims, dilates, padding_l, padding_r,
                            fwd_pd);
                    } catch (...) {
                        return false;
                    }
                } else {
                    return false;
                }
            }

            entry = {bwd_pd, convolution_backward_data(bwd_pd), memory(), false};
            if (bwd_pd.scratchpad_desc().get_size() > 0) {
                entry.scratchpad = memory(bwd_pd.scratchpad_desc(), eng);
                entry.has_scratchpad = true;
            }
            {
                std::lock_guard<std::mutex> lock(mtx);
                cache.insert({key, entry});
            }
        }

        auto& bwd = entry.prim;
        auto& bwd_pd = entry.pd;

        // grad_output arrives row-major or channels-last; a channels-last
        // buffer is already in the NHWC order the primitive consumes.
        Tensor grad_output_nhwc = grad_output.is_contiguous(MemoryFormat::ChannelsLast)
            ? grad_output
            : grad_output.permute({0, 2, 3, 1}).contiguous();
        Tensor weight_hwio = weight.contiguous().permute({2, 3, 1, 0}).contiguous();

        memory src_mem(src_md, eng, grad_output_nhwc.data_ptr<float>());
        memory weights_mem(weights_md, eng, weight_hwio.data_ptr<float>());

        Tensor grad_input_nhwc = Tensor::empty({N, H_in, W_in, C_in}, input.dtype(), input.device());
        memory diff_src_mem(diff_src_md, eng, grad_input_nhwc.data_ptr<float>());

        std::unordered_map<int, memory> args = {
            {DNNL_ARG_DIFF_DST, src_mem},
            {DNNL_ARG_WEIGHTS, weights_mem},
            {DNNL_ARG_DIFF_SRC, diff_src_mem},
        };
        if (entry.has_scratchpad) {
            args.insert({DNNL_ARG_SCRATCHPAD, entry.scratchpad});
        }
        bwd.execute(s, args);
        s.wait();

        if (grad_input.is_contiguous(MemoryFormat::ChannelsLast)) {
            // The primitive's diff-src order already matches the output
            // buffer's storage order; copy it across directly.
            std::memcpy(grad_input.data_ptr<float>(), grad_input_nhwc.data_ptr<float>(),
                        grad_input.numel() * sizeof(float));
        } else {
            Tensor grad_input_nchw = grad_input_nhwc.permute({0, 3, 1, 2}).contiguous();
            if (grad_input.numel() == grad_input_nchw.numel()) {
                std::memcpy(grad_input.data_ptr<float>(), grad_input_nchw.data_ptr<float>(),
                           grad_input.numel() * sizeof(float));
            }
        }
        return true;
    } catch (...) {
        return false;
    }
}

static bool conv2d_grad_weight_nhwc(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    const std::vector<int64_t>& stride,
    int64_t pH_top, int64_t pH_bottom, int64_t pW_left, int64_t pW_right,
    const std::vector<int64_t>& dilation, int64_t groups,
    Tensor& grad_weight) {
    if (!OneDNNContext::is_enabled()) return false;
    if (input.dtype() != DType::Float32) return false;
    if (groups != 1) return false;
    if (input.dim() != 4 || weight.dim() != 4) return false;

    const int64_t N = input.size(0);
    const int64_t C_in = input.size(1);
    const int64_t H_in = input.size(2);
    const int64_t W_in = input.size(3);
    const int64_t C_out = weight.size(0);
    const int64_t kH = weight.size(2);
    const int64_t kW = weight.size(3);
    const int64_t H_out = grad_output.size(2);
    const int64_t W_out = grad_output.size(3);

    ConvKey key;
    key.n = N; key.ic = C_in; key.ih = H_in; key.iw = W_in;
    key.oc = C_out; key.kh = kH; key.kw = kW;
    key.oh = H_out; key.ow = W_out;
    key.sh = stride[0]; key.sw = stride[1];
    key.ph_t = pH_top; key.ph_b = pH_bottom; key.pw_l = pW_left; key.pw_r = pW_right;
    key.dh = dilation[0]; key.dw = dilation[1];
    key.groups = groups;
    key.has_bias = false;
    key.type = 2; // bwd_weights

    struct CachedNHWCBwdWeights {
        convolution_backward_weights::primitive_desc pd;
        convolution_backward_weights prim;
        // Allocated once with the primitive and reused across calls; the
        // scratchpad is written by the primitive during execute().
        dnnl::memory scratchpad;
        bool has_scratchpad = false;
    };
    static std::unordered_map<ConvKey, CachedNHWCBwdWeights> cache;
    static std::mutex mtx;

    try {
        auto& eng = OneDNNContext::get_engine();
        auto& s = OneDNNContext::get_stream();

        memory::dims src_dims = {N, H_in, W_in, C_in};
        memory::dims diff_dst_dims = {N, H_out, W_out, C_out};
        memory::dims weights_dims = {kH, kW, C_in, C_out};
        memory::dims strides_dims = {stride[0], stride[1]};
        memory::dims padding_l = {pH_top, pW_left};
        memory::dims padding_r = {pH_bottom, pW_right};
        memory::dims dilates = {dilation[0] - 1, dilation[1] - 1};

        auto src_md = memory::desc(src_dims, memory::data_type::f32, memory::format_tag::nhwc);
        auto diff_dst_md = memory::desc(diff_dst_dims, memory::data_type::f32, memory::format_tag::nhwc);
        auto weights_md = memory::desc(weights_dims, memory::data_type::f32, memory::format_tag::hwio);

        CachedNHWCBwdWeights entry;
        bool found = false;
        {
            std::lock_guard<std::mutex> lock(mtx);
            auto it = cache.find(key);
            if (it != cache.end()) {
                entry = it->second;
                found = true;
            }
        }
        if (!found) {
            // Engine heuristics pick the backward algorithm; see the
            // backward-data note above.
            dnnl::algorithm algo = algorithm::convolution_auto;
            convolution_forward::primitive_desc fwd_pd;
            try {
                fwd_pd = convolution_forward::primitive_desc(
                    eng, prop_kind::forward_inference, algo,
                    src_md, weights_md, memory::desc(), diff_dst_md,
                    strides_dims, dilates, padding_l, padding_r);
            } catch (...) {
                if (algo == algorithm::convolution_auto) return false;
                try {
                    fwd_pd = convolution_forward::primitive_desc(
                        eng, prop_kind::forward_inference, algorithm::convolution_auto,
                        src_md, weights_md, memory::desc(), diff_dst_md,
                        strides_dims, dilates, padding_l, padding_r);
                } catch (...) {
                    return false;
                }
                algo = algorithm::convolution_auto;
            }

            convolution_backward_weights::primitive_desc bwd_w_pd;
            try {
                bwd_w_pd = convolution_backward_weights::primitive_desc(
                    eng, algo,
                    src_md, weights_md, memory::desc(), diff_dst_md,
                    strides_dims, dilates, padding_l, padding_r,
                    fwd_pd);
            } catch (...) {
                if (algo != algorithm::convolution_auto) {
                    try {
                        bwd_w_pd = convolution_backward_weights::primitive_desc(
                            eng, algorithm::convolution_auto,
                            src_md, weights_md, memory::desc(), diff_dst_md,
                            strides_dims, dilates, padding_l, padding_r,
                            fwd_pd);
                    } catch (...) {
                        return false;
                    }
                } else {
                    return false;
                }
            }

            entry = {bwd_w_pd, convolution_backward_weights(bwd_w_pd), memory(), false};
            if (bwd_w_pd.scratchpad_desc().get_size() > 0) {
                entry.scratchpad = memory(bwd_w_pd.scratchpad_desc(), eng);
                entry.has_scratchpad = true;
            }
            {
                std::lock_guard<std::mutex> lock(mtx);
                cache.insert({key, entry});
            }
        }

        auto& bwd_w = entry.prim;
        auto& bwd_w_pd = entry.pd;

        // Row-major buffers need one permute-copy; channels-last buffers are
        // already stored in the NHWC order the primitive consumes.
        Tensor input_nhwc = input.is_contiguous(MemoryFormat::ChannelsLast)
            ? input
            : input.permute({0, 2, 3, 1}).contiguous();
        Tensor grad_output_nhwc = grad_output.is_contiguous(MemoryFormat::ChannelsLast)
            ? grad_output
            : grad_output.permute({0, 2, 3, 1}).contiguous();

        memory src_mem(src_md, eng, input_nhwc.data_ptr<float>());
        memory diff_dst_mem(diff_dst_md, eng, grad_output_nhwc.data_ptr<float>());

        Tensor grad_w_hwio = Tensor::empty({kH, kW, C_in, C_out}, input.dtype(), input.device());
        memory diff_weights_mem(weights_md, eng, grad_w_hwio.data_ptr<float>());

        std::unordered_map<int, memory> args = {
            {DNNL_ARG_SRC, src_mem},
            {DNNL_ARG_DIFF_DST, diff_dst_mem},
            {DNNL_ARG_DIFF_WEIGHTS, diff_weights_mem},
        };
        if (entry.has_scratchpad) {
            args.insert({DNNL_ARG_SCRATCHPAD, entry.scratchpad});
        }
        bwd_w.execute(s, args);
        s.wait();

        Tensor grad_w_oihw = grad_w_hwio.permute({3, 2, 0, 1}).contiguous();
        if (grad_weight.is_contiguous(MemoryFormat::ChannelsLast)) {
            // Channels-last grad storage is physically (O, H, W, I), which the
            // HWIO result reaches with one transpose; copy it across directly.
            Tensor grad_w_ohwi = grad_w_hwio.permute({3, 0, 1, 2}).contiguous();
            std::memcpy(grad_weight.data_ptr<float>(), grad_w_ohwi.data_ptr<float>(),
                        grad_weight.numel() * sizeof(float));
        } else if (grad_weight.numel() == grad_w_oihw.numel()) {
            std::memcpy(grad_weight.data_ptr<float>(), grad_w_oihw.data_ptr<float>(),
                       grad_weight.numel() * sizeof(float));
        }
        return true;
    } catch (...) {
        return false;
    }
}
#endif // USE_ONEDNN

static bool conv2d_grad_input_onednn(const Tensor& grad_output, const Tensor& input, const Tensor& weight,
                                    const std::vector<int64_t>& stride,
                                    int64_t pH_top, int64_t pH_bottom, int64_t pW_left, int64_t pW_right,
                                    const std::vector<int64_t>& dilation, int64_t groups,
                                    Tensor& grad_input) {
    if (!OneDNNContext::is_enabled()) {
        return false;
    }
    // std::cout << "DEBUG: conv2d_grad_input_onednn called" << std::endl;
    if (input.dtype() != DType::Float32) return false;

    // Accept row-major, channels-last, or engine-tagged buffers as-is; the
    // user-memory descriptors below are derived from each tensor's layout.
    Tensor input_c = (input.is_contiguous() || input.is_contiguous(MemoryFormat::ChannelsLast) || input.unsafeGetTensorImpl()->has_onednn_md()) ? input : detail::contiguous_clone(input);
    Tensor weight_c = (weight.is_contiguous() || weight.unsafeGetTensorImpl()->has_onednn_md()) ? weight : detail::contiguous_clone(weight);
    Tensor grad_output_c = (grad_output.is_contiguous() || grad_output.is_contiguous(MemoryFormat::ChannelsLast) || grad_output.unsafeGetTensorImpl()->has_onednn_md()) ? grad_output : detail::contiguous_clone(grad_output);

    try {
        auto& eng = OneDNNContext::get_engine();
        auto& s = OneDNNContext::get_stream();

        // Cache Key
        ConvKey key;
        key.n = input_c.size(0); key.ic = input_c.size(1); key.ih = input_c.size(2); key.iw = input_c.size(3);
        key.oc = grad_output_c.size(1); key.kh = weight.size(2); key.kw = weight.size(3);
        key.oh = grad_output_c.size(2); key.ow = grad_output_c.size(3);
        key.sh = stride[0]; key.sw = stride[1];
        key.ph_t = pH_top; key.ph_b = pH_bottom; key.pw_l = pW_left; key.pw_r = pW_right;
        key.dh = dilation[0]; key.dw = dilation[1];
        key.groups = groups;
        key.has_bias = false;
        key.type = 1; // BwdData
        // A channels-last gradient written into a channels-last buffer runs
        // on an NHWC primitive, with no repack on either side.
        const bool nhwc_act =
            !grad_output_c.unsafeGetTensorImpl()->has_onednn_md() &&
            grad_output_c.is_contiguous(MemoryFormat::ChannelsLast) &&
            grad_input.is_contiguous(MemoryFormat::ChannelsLast);
        key.nhwc = nhwc_act;

        struct CachedConvBwdData {
            convolution_backward_data::primitive_desc pd;
            convolution_backward_data prim;
            std::vector<std::pair<memory::desc, reorder>> reorder_grad_output_cache;
            std::vector<std::pair<memory::desc, reorder>> reorder_weight_cache;
            dnnl::memory scratchpad;
            bool has_scratchpad = false;
        };

        static std::unordered_map<ConvKey, CachedConvBwdData> cache;
        static std::mutex mtx;
        
        bool found = false;
        CachedConvBwdData cached_entry;
        
        {
            std::lock_guard<std::mutex> lock(mtx);
            auto it = cache.find(key);
            if (it != cache.end()) {
                cached_entry = it->second;
                found = true;
            }
        }

        memory::dims src_dims = {input_c.size(0), input_c.size(1), input_c.size(2), input_c.size(3)};
        memory::dims dst_dims = {grad_output_c.size(0), grad_output_c.size(1), grad_output_c.size(2), grad_output_c.size(3)};
        
        memory::dims weights_dims;
        if (groups > 1) {
            weights_dims = {groups, weight.size(0)/groups, weight.size(1), weight.size(2), weight.size(3)};
        } else {
            weights_dims = {weight.size(0), weight.size(1), weight.size(2), weight.size(3)};
        }

        auto strides_dims = memory::dims{stride[0], stride[1]};
        auto padding_l_dims = memory::dims{pH_top, pW_left};
        auto padding_r_dims = memory::dims{pH_bottom, pW_right};
        auto dilates_dims = memory::dims{dilation[0] - 1, dilation[1] - 1};

        // For 1x1 convolutions, use NHWC to avoid reorders and match Forward
        bool is_1x1 = (key.kh == 1 && key.kw == 1 && key.sh == 1 && key.sw == 1 && key.ph_t == 0 && key.ph_b == 0 && key.pw_l == 0 && key.pw_r == 0);
        auto src_tag = (is_1x1 || nhwc_act) ? memory::format_tag::nhwc : memory::format_tag::any;
        auto dst_tag = (is_1x1 || nhwc_act) ? memory::format_tag::nhwc : memory::format_tag::any;

        auto src_md = memory::desc(src_dims, memory::data_type::f32, src_tag);
        auto dst_md = memory::desc(dst_dims, memory::data_type::f32, dst_tag);
        auto weights_md = groups > 1 
            ? memory::desc(weights_dims, memory::data_type::f32, memory::format_tag::any)
            : memory::desc(weights_dims, memory::data_type::f32, memory::format_tag::any);

        if (!found) {
             // Forward PD (Hint) - must use ANY too
             dnnl::algorithm algo = get_onednn_algo(key.kh, key.kw);
             
             convolution_forward::primitive_desc fwd_pd;
             try {
                fwd_pd = convolution_forward::primitive_desc(
                    eng, prop_kind::forward_inference, algo,
                    src_md, weights_md, memory::desc(), dst_md,
                    strides_dims, dilates_dims, padding_l_dims, padding_r_dims);
             } catch (...) {
                 fwd_pd = convolution_forward::primitive_desc(
                    eng, prop_kind::forward_inference, algorithm::convolution_auto,
                    src_md, weights_md, memory::desc(), dst_md,
                    strides_dims, dilates_dims, padding_l_dims, padding_r_dims);
                 algo = algorithm::convolution_auto; // Fallback algo for backward too
             }

             // Backward Data PD
             convolution_backward_data::primitive_desc bwd_d_pd;
             try {
                 bwd_d_pd = convolution_backward_data::primitive_desc(
                     eng, algo,
                     src_md, weights_md, dst_md,
                     strides_dims, dilates_dims, padding_l_dims, padding_r_dims,
                     fwd_pd);
             } catch (...) {
                 if (algo != algorithm::convolution_auto) {
                      bwd_d_pd = convolution_backward_data::primitive_desc(
                         eng, algorithm::convolution_auto,
                         src_md, weights_md, dst_md,
                         strides_dims, dilates_dims, padding_l_dims, padding_r_dims,
                         fwd_pd);
                 } else {
                     throw;
                 }
             }

             auto bwd_d = convolution_backward_data(bwd_d_pd);
             cached_entry = {bwd_d_pd, bwd_d, {}, {}, memory(), false};
             if (bwd_d_pd.scratchpad_desc().get_size() > 0) {
                 cached_entry.scratchpad = memory(bwd_d_pd.scratchpad_desc(), eng);
                 cached_entry.has_scratchpad = true;
             }
             
             {
                 std::lock_guard<std::mutex> lock(mtx);
                 cache.insert({key, cached_entry});
             }
        }

        auto& bwd_d = cached_entry.prim;
        auto& pd = cached_entry.pd;
        
        auto expected_diff_dst_md = pd.diff_dst_desc();
        auto expected_weights_md = pd.weights_desc();
        auto expected_diff_src_md = pd.diff_src_desc();

        // Prepare Diff Dst (grad_output)
        memory diff_dst_mem;
        if (grad_output_c.unsafeGetTensorImpl()->has_onednn_md()) {
            auto stored_md = std::static_pointer_cast<memory::desc>(grad_output_c.unsafeGetTensorImpl()->get_onednn_md());
            if (*stored_md == expected_diff_dst_md) {
                diff_dst_mem = memory(*stored_md, eng, grad_output_c.data_ptr<float>());
            } else {
                auto src = memory(*stored_md, eng, grad_output_c.data_ptr<float>());
                diff_dst_mem = memory(expected_diff_dst_md, eng);
                reorder(src, diff_dst_mem).execute(s, src, diff_dst_mem);
            }
        } else {
            auto user_tag = grad_output_c.is_contiguous(MemoryFormat::ChannelsLast)
                ? memory::format_tag::nhwc : memory::format_tag::nchw;
            auto user_md = memory::desc(dst_dims, memory::data_type::f32, user_tag);
            auto user_mem = memory(user_md, eng, grad_output_c.data_ptr<float>());
            if (user_md != expected_diff_dst_md) {
                diff_dst_mem = memory(expected_diff_dst_md, eng);

                reorder r_prim;
                bool r_found = false;
                for (const auto& item : cached_entry.reorder_grad_output_cache) {
                    if (item.first == user_md) {
                        r_prim = item.second;
                        r_found = true;
                        break;
                    }
                }
                if (!r_found) {
                    r_prim = reorder(user_mem, diff_dst_mem);
                    cached_entry.reorder_grad_output_cache.push_back({user_md, r_prim});
                    {
                        std::lock_guard<std::mutex> lock(mtx);
                        auto it = cache.find(key);
                        if (it != cache.end()) {
                            it->second.reorder_grad_output_cache.push_back({user_md, r_prim});
                        }
                    }
                }
                r_prim.execute(s, user_mem, diff_dst_mem);
            } else {
                diff_dst_mem = user_mem;
            }
        }

        // Prepare Weights
        memory weights_mem;
        if (weight_c.unsafeGetTensorImpl()->has_onednn_md()) {
             auto stored_md = std::static_pointer_cast<memory::desc>(weight_c.unsafeGetTensorImpl()->get_onednn_md());
             if (*stored_md == expected_weights_md) {
                 weights_mem = memory(*stored_md, eng, weight_c.data_ptr<float>());
             } else {
                 auto src = memory(*stored_md, eng, weight_c.data_ptr<float>());
                 weights_mem = memory(expected_weights_md, eng);
                 reorder(src, weights_mem).execute(s, src, weights_mem);
             }
        } else {
             auto user_md = groups > 1 
                 ? memory::desc(weights_dims, memory::data_type::f32, memory::format_tag::goihw)
                 : memory::desc(weights_dims, memory::data_type::f32, memory::format_tag::oihw);
             auto user_mem = memory(user_md, eng, weight_c.data_ptr<float>());
             if (user_md != expected_weights_md) {
                 weights_mem = memory(expected_weights_md, eng);

                 reorder r_prim;
                 bool r_found = false;
                 for (const auto& item : cached_entry.reorder_weight_cache) {
                     if (item.first == user_md) {
                         r_prim = item.second;
                         r_found = true;
                         break;
                     }
                 }
                 
                 if (!r_found) {
                     r_prim = reorder(user_mem, weights_mem);
                     cached_entry.reorder_weight_cache.push_back({user_md, r_prim});
                     {
                         std::lock_guard<std::mutex> lock(mtx);
                         auto it = cache.find(key);
                         if (it != cache.end()) {
                             it->second.reorder_weight_cache.push_back({user_md, r_prim});
                         }
                     }
                 }
                 r_prim.execute(s, user_mem, weights_mem);
             } else {
                 weights_mem = user_mem;
             }
        }

        // Prepare Diff Src (grad_input)
        memory diff_src_mem;
        auto user_diff_src_tag = grad_input.is_contiguous(MemoryFormat::ChannelsLast)
            ? memory::format_tag::nhwc : memory::format_tag::nchw;
        auto user_diff_src_md = memory::desc(src_dims, memory::data_type::f32, user_diff_src_tag);
        bool need_reorder_diff_src = (expected_diff_src_md != user_diff_src_md);
        Storage blocked_storage_handle;

        if (need_reorder_diff_src) {
             size_t required_size = expected_diff_src_md.get_size();
             Allocator* allocator = getAllocator(grad_input.device().type());
             blocked_storage_handle = Storage(required_size, allocator);
             diff_src_mem = memory(expected_diff_src_md, eng, blocked_storage_handle.data());
        } else {
             diff_src_mem = memory(expected_diff_src_md, eng, grad_input.data_ptr<float>());
        }

        auto start_conv = std::chrono::high_resolution_clock::now();
        std::unordered_map<int, memory> bwd_d_args = {
            {DNNL_ARG_DIFF_DST, diff_dst_mem},
            {DNNL_ARG_WEIGHTS, weights_mem},
            {DNNL_ARG_DIFF_SRC, diff_src_mem}
        };
        if (cached_entry.has_scratchpad) {
            bwd_d_args.insert({DNNL_ARG_SCRATCHPAD, cached_entry.scratchpad});
        }
        bwd_d.execute(s, bwd_d_args);
        
        if (need_reorder_diff_src) {
             auto user_mem = memory(user_diff_src_md, eng, grad_input.data_ptr<float>());
             reorder(diff_src_mem, user_mem).execute(s, diff_src_mem, user_mem);
        }
        s.wait();
        
        if (grad_input.unsafeGetTensorImpl()->has_onednn_md()) {
            grad_input.unsafeGetTensorImpl()->set_onednn_md(nullptr);
        }
        auto end_conv = std::chrono::high_resolution_clock::now();
        // std::cout << "DEBUG: ConvBwdData Time: " << std::chrono::duration_cast<std::chrono::microseconds>(end_conv - start_conv).count() << " us" << std::endl;

        return true;
    } catch (...) {
        return false;
    }
}

static bool conv2d_grad_weight_onednn(const Tensor& grad_output, const Tensor& input, const Tensor& weight,
                                     const std::vector<int64_t>& stride,
                                     int64_t pH_top, int64_t pH_bottom, int64_t pW_left, int64_t pW_right,
                                     const std::vector<int64_t>& dilation, int64_t groups,
                                     Tensor& grad_weight) {
    if (!OneDNNContext::is_enabled()) {
        return false;
    }
    // std::cout << "DEBUG: conv2d_grad_weight_onednn called" << std::endl;
    if (input.dtype() != DType::Float32) return false;

    // Accept row-major, channels-last, or engine-tagged buffers as-is; the
    // user-memory descriptors below are derived from each tensor's layout.
    Tensor input_c = (input.is_contiguous() || input.is_contiguous(MemoryFormat::ChannelsLast) || input.unsafeGetTensorImpl()->has_onednn_md()) ? input : detail::contiguous_clone(input);
    Tensor grad_output_c = (grad_output.is_contiguous() || grad_output.is_contiguous(MemoryFormat::ChannelsLast) || grad_output.unsafeGetTensorImpl()->has_onednn_md()) ? grad_output : detail::contiguous_clone(grad_output);

#ifdef _OPENMP
    // A oneDNN jit primitive bakes the OpenMP team size into the kernel it
    // builds, so execute() must run with the team the primitive was created
    // for.  Shrinking the team only around execute() (as this used to) left
    // the primitive built for the full team while a single thread ran it:
    // the threads that no longer showed up never contributed their share, so
    // only the first block of output channels reached diff_weights and the
    // rest of the blocked buffer stayed uninitialized; once the spatial
    // extent was large enough for the kernel to spread work across the team,
    // its barrier then waited for threads that would never arrive and
    // backward() never returned (issue #113).
    // The restriction depends only on the batch size and the weight element
    // count, both of which are part of the primitive cache key, so a cached
    // primitive is always replayed with the team it was created with.
    struct TeamSizeScope {
        int saved = omp_get_max_threads();
        bool restricted = false;
        explicit TeamSizeScope(bool restrict) {
            if (restrict && saved > 1) {
                omp_set_num_threads(1);
                restricted = true;
            }
        }
        ~TeamSizeScope() {
            if (restricted) omp_set_num_threads(saved);
        }
    };
    // Heuristic: a small batch with small weights pays more in cross-team
    // reduction than it gains in parallelism, so run it single-threaded.
    const bool shrink_team = input_c.size(0) < omp_get_max_threads() * 2 &&
                             weight.numel() < 20000;
    TeamSizeScope team_size_scope(shrink_team);
#endif

    try {
        auto& eng = OneDNNContext::get_engine();
        auto& s = OneDNNContext::get_stream();

        // Cache Key
        ConvKey key;
        key.n = input_c.size(0); key.ic = input_c.size(1); key.ih = input_c.size(2); key.iw = input_c.size(3);
        key.oc = grad_output_c.size(1); key.kh = weight.size(2); key.kw = weight.size(3);
        key.oh = grad_output_c.size(2); key.ow = grad_output_c.size(3);
        key.sh = stride[0]; key.sw = stride[1];
        key.ph_t = pH_top; key.ph_b = pH_bottom; key.pw_l = pW_left; key.pw_r = pW_right;
        key.dh = dilation[0]; key.dw = dilation[1];
        key.groups = groups;
        key.has_bias = false;
        key.type = 2; // BwdWeights
        // Channels-last input and gradient feed an NHWC primitive directly.
        const bool nhwc_act =
            !input_c.unsafeGetTensorImpl()->has_onednn_md() &&
            !grad_output_c.unsafeGetTensorImpl()->has_onednn_md() &&
            input_c.is_contiguous(MemoryFormat::ChannelsLast) &&
            grad_output_c.is_contiguous(MemoryFormat::ChannelsLast);
        key.nhwc = nhwc_act;

        struct CachedConvBwdWeights {
            convolution_backward_weights::primitive_desc pd;
            convolution_backward_weights prim;
            std::vector<std::pair<memory::desc, reorder>> reorder_input_cache;
            std::vector<std::pair<memory::desc, reorder>> reorder_grad_output_cache;
            dnnl::memory scratchpad;
            bool has_scratchpad = false;
        };

        static std::unordered_map<ConvKey, CachedConvBwdWeights> cache;
        static std::mutex mtx;
        
        bool found = false;
        CachedConvBwdWeights cached_entry;
        
        {
            std::lock_guard<std::mutex> lock(mtx);
            auto it = cache.find(key);
            if (it != cache.end()) {
                cached_entry = it->second;
                found = true;
            }
        }

        memory::dims src_dims = {input_c.size(0), input_c.size(1), input_c.size(2), input_c.size(3)};
        memory::dims dst_dims = {grad_output_c.size(0), grad_output_c.size(1), grad_output_c.size(2), grad_output_c.size(3)};
        
        memory::dims weights_dims;
        if (groups > 1) {
            weights_dims = {groups, weight.size(0)/groups, weight.size(1), weight.size(2), weight.size(3)};
        } else {
            weights_dims = {weight.size(0), weight.size(1), weight.size(2), weight.size(3)};
        }

        memory::dims strides_dims = {stride[0], stride[1]};
        memory::dims padding_l_dims = {pH_top, pW_left};
        memory::dims padding_r_dims = {pH_bottom, pW_right};
        memory::dims dilates_dims = {dilation[0] - 1, dilation[1] - 1};

        // For 1x1 convolutions, use NHWC to avoid reorders and match Forward
        bool is_1x1 = (key.kh == 1 && key.kw == 1 && key.sh == 1 && key.sw == 1 && key.ph_t == 0 && key.ph_b == 0 && key.pw_l == 0 && key.pw_r == 0);
        auto src_tag = (is_1x1 || nhwc_act) ? memory::format_tag::nhwc : memory::format_tag::any;
        auto dst_tag = (is_1x1 || nhwc_act) ? memory::format_tag::nhwc : memory::format_tag::any;

        auto src_md = memory::desc(src_dims, memory::data_type::f32, src_tag);
        auto dst_md = memory::desc(dst_dims, memory::data_type::f32, dst_tag);
        auto weights_md = groups > 1 
            ? memory::desc(weights_dims, memory::data_type::f32, memory::format_tag::any)
            : memory::desc(weights_dims, memory::data_type::f32, memory::format_tag::any);
            
        auto bias_md = memory::desc();

        if (!found) {
            // Forward PD (Hint)
            dnnl::algorithm algo = get_onednn_algo(key.kh, key.kw);
            
            convolution_forward::primitive_desc fwd_pd;
            try {
                fwd_pd = convolution_forward::primitive_desc(
                    eng, prop_kind::forward_inference, algo,
                    src_md, weights_md, bias_md, dst_md,
                    strides_dims, dilates_dims, padding_l_dims, padding_r_dims);
            } catch (...) {
                fwd_pd = convolution_forward::primitive_desc(
                    eng, prop_kind::forward_inference, algorithm::convolution_auto,
                    src_md, weights_md, bias_md, dst_md,
                    strides_dims, dilates_dims, padding_l_dims, padding_r_dims);
                algo = algorithm::convolution_auto;
            }

            // Backward Weights PD
            convolution_backward_weights::primitive_desc bwd_w_pd;
            try {
                bwd_w_pd = convolution_backward_weights::primitive_desc(
                    eng, algo,
                    src_md, weights_md, bias_md, dst_md,
                    strides_dims, dilates_dims, padding_l_dims, padding_r_dims,
                    fwd_pd);
            } catch (...) {
                if (algo != algorithm::convolution_auto) {
                    bwd_w_pd = convolution_backward_weights::primitive_desc(
                        eng, algorithm::convolution_auto,
                        src_md, weights_md, bias_md, dst_md,
                        strides_dims, dilates_dims, padding_l_dims, padding_r_dims,
                        fwd_pd);
                } else {
                    throw;
                }
            }

            auto bwd_w = convolution_backward_weights(bwd_w_pd);
            cached_entry = {bwd_w_pd, bwd_w, {}, {}, memory(), false};
            if (bwd_w_pd.scratchpad_desc().get_size() > 0) {
                cached_entry.scratchpad = memory(bwd_w_pd.scratchpad_desc(), eng);
                cached_entry.has_scratchpad = true;
            }
            
            {
                std::lock_guard<std::mutex> lock(mtx);
                cache.insert({key, cached_entry});
            }
        }

        auto& bwd_w = cached_entry.prim;
        auto& pd = cached_entry.pd;

        auto expected_src_md = pd.src_desc();
        auto expected_diff_dst_md = pd.diff_dst_desc();
        auto expected_diff_weights_md = pd.diff_weights_desc();

        // Prepare Src (Input)
        memory src_mem;
        if (input_c.unsafeGetTensorImpl()->has_onednn_md()) {
             auto stored_md = std::static_pointer_cast<memory::desc>(input_c.unsafeGetTensorImpl()->get_onednn_md());
             if (*stored_md == expected_src_md) {
                 src_mem = memory(*stored_md, eng, input_c.data_ptr<float>());
             } else {
                 // std::cout << "DEBUG: Reordering input (stored) in conv2d_grad_weight_onednn" << std::endl;
                 auto src = memory(*stored_md, eng, input_c.data_ptr<float>());
                 src_mem = memory(expected_src_md, eng);
                 reorder(src, src_mem).execute(s, src, src_mem);
             }
        } else {
             auto user_tag = input_c.is_contiguous(MemoryFormat::ChannelsLast)
                 ? memory::format_tag::nhwc : memory::format_tag::nchw;
             auto user_md = memory::desc(src_dims, memory::data_type::f32, user_tag);
             auto user_mem = memory(user_md, eng, input_c.data_ptr<float>());
             if (user_md != expected_src_md) {
                 // std::cout << "DEBUG: Reordering input (NCHW) in conv2d_grad_weight_onednn" << std::endl;
                 src_mem = memory(expected_src_md, eng);
                 
                 reorder r_prim;
                 bool r_found = false;
                 for (const auto& item : cached_entry.reorder_input_cache) {
                     if (item.first == user_md) {
                         r_prim = item.second;
                         r_found = true;
                         break;
                     }
                 }
                 
                 if (!r_found) {
                     r_prim = reorder(user_mem, src_mem);
                     cached_entry.reorder_input_cache.push_back({user_md, r_prim});
                     {
                         std::lock_guard<std::mutex> lock(mtx);
                         auto it = cache.find(key);
                         if (it != cache.end()) {
                             it->second.reorder_input_cache.push_back({user_md, r_prim});
                         }
                     }
                 }
                 r_prim.execute(s, user_mem, src_mem);
             } else {
                 src_mem = user_mem;
             }
        }

        // Prepare Diff Dst (Grad Output)
        memory diff_dst_mem;
        if (grad_output_c.unsafeGetTensorImpl()->has_onednn_md()) {
            auto stored_md = std::static_pointer_cast<memory::desc>(grad_output_c.unsafeGetTensorImpl()->get_onednn_md());
            if (*stored_md == expected_diff_dst_md) {
                diff_dst_mem = memory(*stored_md, eng, grad_output_c.data_ptr<float>());
            } else {
                auto src = memory(*stored_md, eng, grad_output_c.data_ptr<float>());
                diff_dst_mem = memory(expected_diff_dst_md, eng);
                reorder(src, diff_dst_mem).execute(s, src, diff_dst_mem);
            }
        } else {
            auto user_tag = grad_output_c.is_contiguous(MemoryFormat::ChannelsLast)
                ? memory::format_tag::nhwc : memory::format_tag::nchw;
            auto user_md = memory::desc(dst_dims, memory::data_type::f32, user_tag);
            auto user_mem = memory(user_md, eng, grad_output_c.data_ptr<float>());
            if (user_md != expected_diff_dst_md) {
                diff_dst_mem = memory(expected_diff_dst_md, eng);

                reorder r_prim;
                bool r_found = false;
                for (const auto& item : cached_entry.reorder_grad_output_cache) {
                    if (item.first == user_md) {
                        r_prim = item.second;
                        r_found = true;
                        break;
                    }
                }
                if (!r_found) {
                    r_prim = reorder(user_mem, diff_dst_mem);
                    cached_entry.reorder_grad_output_cache.push_back({user_md, r_prim});
                    {
                        std::lock_guard<std::mutex> lock(mtx);
                        auto it = cache.find(key);
                        if (it != cache.end()) {
                            it->second.reorder_grad_output_cache.push_back({user_md, r_prim});
                        }
                    }
                }
                r_prim.execute(s, user_mem, diff_dst_mem);
            } else {
                diff_dst_mem = user_mem;
            }
        }

        // Prepare Diff Weights (Grad Weight)
        memory diff_weights_mem;

        // A channels-last grad buffer stores weights as (O, H, W, I); grouped
        // weights keep the same physical order across the flattened out-channel.
        auto user_diff_weights_md = grad_weight.is_contiguous(MemoryFormat::ChannelsLast)
             ? memory::desc(weights_dims, memory::data_type::f32,
                            groups > 1 ? memory::format_tag::gohwi : memory::format_tag::ohwi)
             : (groups > 1
             ? memory::desc(weights_dims, memory::data_type::f32, memory::format_tag::goihw)
             : memory::desc(weights_dims, memory::data_type::f32, memory::format_tag::oihw));

        bool need_reorder_diff_weights = (expected_diff_weights_md != user_diff_weights_md);
        Storage blocked_storage_handle;

        if (need_reorder_diff_weights) {
             size_t required_size = expected_diff_weights_md.get_size();
             Allocator* allocator = getAllocator(grad_weight.device().type());
             blocked_storage_handle = Storage(required_size, allocator);
             diff_weights_mem = memory(expected_diff_weights_md, eng, blocked_storage_handle.data());
        } else {
             diff_weights_mem = memory(expected_diff_weights_md, eng, grad_weight.data_ptr<float>());
        }

        std::unordered_map<int, memory> bwd_w_args = {
            {DNNL_ARG_SRC, src_mem},
            {DNNL_ARG_DIFF_DST, diff_dst_mem},
            {DNNL_ARG_DIFF_WEIGHTS, diff_weights_mem}
        };
        if (cached_entry.has_scratchpad) {
            bwd_w_args.insert({DNNL_ARG_SCRATCHPAD, cached_entry.scratchpad});
        }
        bwd_w.execute(s, bwd_w_args);

        if (need_reorder_diff_weights) {
             auto user_mem = memory(user_diff_weights_md, eng, grad_weight.data_ptr<float>());
             reorder(diff_weights_mem, user_mem).execute(s, diff_weights_mem, user_mem);
        }
        s.wait();
        
        if (grad_weight.unsafeGetTensorImpl()->has_onednn_md()) {
            grad_weight.unsafeGetTensorImpl()->set_onednn_md(nullptr);
        }

        return true;
    } catch (...) {
        return false;
    }
}
#endif

#ifdef USE_NNPACK
#include <nnpack.h>

namespace {

// NNPACK works on scratch buffers whose size depends on the chosen algorithm;
// a thread-local arena sized by the first size-query call avoids repeated
// allocation. 64-byte alignment satisfies the vector load/store requirements.
constexpr size_t kNnpackAlignment = 64;

struct NnpackWorkspace {
    void* buffer = nullptr;
    size_t size = 0;
    void allocate() {
        deallocate();
        void* p = nullptr;
        if (posix_memalign(&p, kNnpackAlignment, size) != 0) {
            TP_THROW(RuntimeError, "NNPACK: failed to allocate workspace of size " +
                                     std::to_string(size));
        }
        buffer = p;
    }
    void deallocate() {
        std::free(buffer);
        buffer = nullptr;
    }
    ~NnpackWorkspace() { deallocate(); }
};

thread_local NnpackWorkspace nnpack_workspace;

bool nnpack_available() {
    static const nnp_status status = nnp_initialize();
    return status == nnp_status_success;
}

pthreadpool_t nnpack_threadpool() {
    static pthreadpool_t pool = pthreadpool_create(static_cast<uint32_t>(
        std::max(1, tensorplay::parallel::get_num_threads())));
    return pool;
}

// Backend claim check for the NNPACK inference path: master switch, runtime
// availability, float32 CPU tensors, kernel size up to 16x16 with padding
// smaller than the kernel, and a batch large enough for NNPACK to pay off.
bool use_nnpack_conv2d(const Tensor& input, const Tensor& weight,
                       int64_t pH_top, int64_t pW_left) {
    if (!tensorplay::globalContext().userEnabledNNPACK()) return false;
    if (!nnpack_available()) return false;
    if (input.dtype() != DType::Float32) return false;
    const int64_t kH = weight.size(2);
    const int64_t kW = weight.size(3);
    if (kH >= 17 || kW >= 17) return false;
    if (pH_top >= kH || pW_left >= kW) return false;
    if (input.size(0) < 16) return false;
    return true;
}

// Inference 2-D convolution through NNPACK for float32 NCHW tensors. Returns
// false when the request falls outside the supported shape envelope or NNPACK
// rejects the call, so the caller falls back to the generic kernels.
bool conv2d_nnpack(const Tensor& input, const Tensor& weight, const Tensor& bias,
                   int64_t pH_top, int64_t pH_bottom, int64_t pW_left, int64_t pW_right,
                   int64_t sH, int64_t sW, int64_t dH, int64_t dW,
                   int64_t groups, bool fused_relu, Tensor& out) {
    if (!nnpack_available()) return false;
    // NNPACK computes plain ungrouped, undilated convolutions only.
    if (groups != 1 || dH != 1 || dW != 1) return false;
    const int64_t N = input.size(0);
    // Batch threshold below which the oneDNN/native paths measure faster.
    if (N < 16) return false;
    const int64_t kH = weight.size(2);
    const int64_t kW = weight.size(3);
    if (kH < 1 || kH > 16 || kW < 1 || kW > 16) return false;
    // Symmetric padding smaller than the kernel only.
    if (pH_top != pH_bottom || pW_left != pW_right) return false;
    if (pH_top < 0 || pH_top >= kH || pW_left < 0 || pW_left >= kW) return false;
    // Skip blocked oneDNN layouts; plain row-major NCHW is required.
    if (input.unsafeGetTensorImpl()->has_onednn_md() ||
        weight.unsafeGetTensorImpl()->has_onednn_md()) return false;

    const int64_t C_in = input.size(1);
    const int64_t H_in = input.size(2);
    const int64_t W_in = input.size(3);
    const int64_t C_out = weight.size(0);
    const int64_t H_out = out.size(2);
    const int64_t W_out = out.size(3);

    Tensor bias_flat;
    if (bias.defined()) {
        if (bias.numel() != C_out) return false;
        bias_flat = bias.contiguous();
    } else {
        bias_flat = Tensor::zeros({C_out}, input.dtype(), input.device());
    }

    const nnp_size input_size = {static_cast<size_t>(W_in), static_cast<size_t>(H_in)};
    const nnp_padding input_padding = {
        static_cast<size_t>(pH_top), static_cast<size_t>(pW_right),
        static_cast<size_t>(pH_bottom), static_cast<size_t>(pW_left)};
    const nnp_size kernel_size = {static_cast<size_t>(kW), static_cast<size_t>(kH)};
    const nnp_size output_subsample = {static_cast<size_t>(sW), static_cast<size_t>(sH)};

    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    const float* bias_ptr = bias_flat.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();

    const nnp_activation activation = fused_relu ? nnp_activation_relu : nnp_activation_identity;
    const size_t input_stride_n = static_cast<size_t>(C_in * H_in * W_in);
    const size_t output_stride_n = static_cast<size_t>(C_out * H_out * W_out);

    auto compute = [&](size_t batch_size) -> nnp_status {
        // Strided inference runs per sample; unit stride handles the whole
        // batch in one call once batch is 1 anyway.
        if (batch_size == 1 || sH != 1 || sW != 1) {
            for (size_t n = 0; n < batch_size; ++n) {
                const nnp_status st = nnp_convolution_inference(
                    nnp_convolution_algorithm_auto,
                    nnp_convolution_transform_strategy_compute,
                    static_cast<size_t>(C_in), static_cast<size_t>(C_out),
                    input_size, input_padding, kernel_size, output_subsample,
                    input_ptr + n * input_stride_n,
                    weight_ptr, bias_ptr,
                    out_ptr + n * output_stride_n,
                    nnpack_workspace.buffer, &nnpack_workspace.size,
                    activation, nullptr, nnpack_threadpool(), nullptr);
                if (st != nnp_status_success) return st;
            }
            return nnp_status_success;
        }
        return nnp_convolution_output(
            nnp_convolution_algorithm_auto,
            batch_size,
            static_cast<size_t>(C_in), static_cast<size_t>(C_out),
            input_size, input_padding, kernel_size,
            input_ptr, weight_ptr, bias_ptr, out_ptr,
            nnpack_workspace.buffer, &nnpack_workspace.size,
            activation, nullptr, nnpack_threadpool(), nullptr);
    };

    if (nnpack_workspace.buffer == nullptr) {
        // First call with a null buffer only records the required size.
        if (compute(static_cast<size_t>(N)) != nnp_status_success) return false;
        nnpack_workspace.allocate();
    }
    nnp_status status = compute(static_cast<size_t>(N));
    if (status == nnp_status_insufficient_buffer) {
        nnpack_workspace.deallocate();
        if (compute(static_cast<size_t>(N)) != nnp_status_success) return false;
        nnpack_workspace.allocate();
        status = compute(static_cast<size_t>(N));
    }
    return status == nnp_status_success;
}

} // namespace
#endif // USE_NNPACK

#ifdef USE_ONEDNN
namespace {

// Backend claim check for the oneDNN convolution path: master switch first,
// then the shape heuristics. Strided, dilated, batched, large, or non-1x1
// calls are claimed; tiny single-image 1x1 convolutions measure faster on the
// native GEMM path and stay there. Blocked oneDNN-layout inputs are always
// claimed because only this backend understands that layout.
bool onednn_claims_conv2d(const Tensor& input, const Tensor& weight,
                          int64_t sH, int64_t sW, int64_t dH, int64_t dW,
                          int64_t groups, int64_t pad_sum, bool cl_out) {
    if (!tensorplay::globalContext().userEnabledMkldnn()) return false;
    if (input.unsafeGetTensorImpl()->has_onednn_md()) return true;
    // Reduced-precision activations have no native kernel behind this call:
    // the engine is the only accelerated path, so it takes every shape it
    // supports (it declines internally when the ISA lacks the datatype).
    if (conv_is_low_precision(input.dtype())) return true;
    if (input.dtype() != DType::Float32) return false;
    const bool strided = (sH != 1) || (sW != 1);
    const bool dilated = (dH != 1) || (dW != 1);
    const int64_t N = input.size(0);
    const int64_t kH = weight.size(2);
    const int64_t kW = weight.size(3);
    // Pure 1x1 projection on a contiguous NCHW batch runs faster through
    // direct GEMM per image (writing directly into out without staging/reorder).
    if (N > 1 && kH == 1 && kW == 1 && !strided && !dilated &&
        groups == 1 && pad_sum == 0 && !cl_out) {
        return false;
    }
    const bool shape_prefers_onednn =
        strided || dilated || N >= 16 || kW != 1 || kH != 1 ||
        tensorplay::parallel::get_num_threads() > 1;
    const bool native_slower =
        groups > 1 || (kW > 3 && kH > 3) || N > 1 || input.numel() > 20480;
    return shape_prefers_onednn && native_slower;
}

} // namespace
#endif // USE_ONEDNN

// Gate for the channels-last fast path: the layout is honored when either
// operand already carries it; the conv result adopts the same layout so
// consecutive convolutions reuse it without repacking.
static bool conv2d_use_channels_last(const Tensor& input, const Tensor& weight) {
    // Double falls back to the slow reference kernels, which address buffers
    // as row-major; a channels-last double operand would be misread there.
    return input.dim() == 4 && weight.dim() == 4 &&
           input.dtype() != DType::Float64 && weight.dtype() != DType::Float64 &&
           (input.is_contiguous(MemoryFormat::ChannelsLast) ||
            weight.is_contiguous(MemoryFormat::ChannelsLast));
}

// Materialize `t` in the requested activation layout. Tensors already stored
// in that layout pass through without a copy.
static Tensor contiguous_in(const Tensor& t, bool channels_last) {
    if (!channels_last) return t.contiguous();
    if (t.is_contiguous(MemoryFormat::ChannelsLast)) return t;
    return detail::contiguous_impl(t, static_cast<int64_t>(MemoryFormat::ChannelsLast));
}

// Freshly allocated tensor with channels-last strides over a dense buffer.
static Tensor empty_channels_last(const std::vector<int64_t>& sizes, DType dt, const Device& dev) {
    Tensor out = Tensor::empty(sizes, dt, dev);
    return out.as_strided(sizes, get_channels_last_strides(sizes), 0);
}

static Tensor zeros_channels_last(const std::vector<int64_t>& sizes, DType dt, const Device& dev) {
    Tensor out = Tensor::zeros(sizes, dt, dev);
    return out.as_strided(sizes, get_channels_last_strides(sizes), 0);
}

// 5-D (NDHWC) counterparts of the helpers above.
static bool conv3d_use_channels_last3d(const Tensor& input, const Tensor& weight) {
    return input.dim() == 5 && weight.dim() == 5 &&
           input.dtype() != DType::Float64 && weight.dtype() != DType::Float64 &&
           (input.is_contiguous(MemoryFormat::ChannelsLast3d) ||
            weight.is_contiguous(MemoryFormat::ChannelsLast3d));
}

static Tensor contiguous_in3d(const Tensor& t, bool channels_last3d) {
    if (!channels_last3d) return t.contiguous();
    if (t.is_contiguous(MemoryFormat::ChannelsLast3d)) return t;
    return detail::contiguous_impl(t, static_cast<int64_t>(MemoryFormat::ChannelsLast3d));
}

static Tensor empty_channels_last3d(const std::vector<int64_t>& sizes, DType dt, const Device& dev) {
    Tensor out = Tensor::empty(sizes, dt, dev);
    return out.as_strided(sizes, get_channels_last_strides(sizes), 0);
}

static Tensor zeros_channels_last3d(const std::vector<int64_t>& sizes, DType dt, const Device& dev) {
    Tensor out = Tensor::zeros(sizes, dt, dev);
    return out.as_strided(sizes, get_channels_last_strides(sizes), 0);
}

// Epilogue for convolutions that asked for a fused ReLU: run in place,
// parallel over the output with an explicit simd hint.  Applied after the
// GEMM stage, the pass would otherwise be a single-thread scalar sweep over
// the whole output tensor.
static void apply_fused_relu_inplace(Tensor& out) {
    float* relu_ptr = out.data_ptr<float>();
    const int64_t numel = out.numel();
    parallel_for(0, numel, /*grain=*/8192, [&](int64_t begin, int64_t end) {
        #if defined(_OPENMP) && !(defined(_MSC_VER) && !defined(__clang__))
        #pragma omp simd
        #endif
        for (int64_t i = begin; i < end; ++i) {
            relu_ptr[i] = std::max(0.0f, relu_ptr[i]);
        }
    });
}

#if defined(TP_CONV_CPU_X86_AVX2)
static inline bool depthwise_has_avx2_fma() {
    static const bool supported =
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return supported;
}

__attribute__((target("avx2,fma"), noinline))
static void depthwise_conv2d_forward_f32_avx2_range(
        const float* __restrict__ in_ptr, const float* __restrict__ w_ptr,
        const float* __restrict__ bias_ptr, float* __restrict__ out_ptr,
        int64_t begin, int64_t end,
        int64_t C, int64_t H_in, int64_t W_in,
        int64_t kH, int64_t kW, int64_t H_out, int64_t W_out,
        int64_t sH, int64_t pH_top, int64_t pW_left, int64_t dH,
        int64_t H_pad, int64_t W_pad, bool fused_relu) {
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    const int64_t k_plane = kH * kW;
    const int64_t pad_plane_elems = H_pad * W_pad;
    constexpr int64_t kStackCap = 4096;

    alignas(32) float stack_pad[kStackCap];
    thread_local std::vector<float> heap_pad;
    float* pad_plane = stack_pad;
    if (pad_plane_elems > kStackCap) {
        if (static_cast<int64_t>(heap_pad.size()) < pad_plane_elems) {
            heap_pad.resize(static_cast<size_t>(pad_plane_elems));
        }
        pad_plane = heap_pad.data();
    }
    // Zero the padded border once per thread; interior pixels are overwritten
    // for every channel while top/bottom/left/right borders stay zero.
    std::memset(pad_plane, 0, static_cast<size_t>(pad_plane_elems) * sizeof(float));

    const __m256 vzero = _mm256_setzero_ps();
    const size_t row_bytes = static_cast<size_t>(W_in) * sizeof(float);
    const int64_t sH_stride = sH * W_pad;
    const int64_t dH_stride = dH * W_pad;

    for (int64_t nc = begin; nc < end; ++nc) {
        const int64_t c = nc % C;
        const float* in_nc = in_ptr + nc * in_plane;
        const float* w_c = w_ptr + c * k_plane;
        float* out_nc = out_ptr + nc * out_plane;
        const float bval = bias_ptr ? bias_ptr[c] : 0.0f;
        const __m256 vbias = _mm256_set1_ps(bval);

        float* pad_interior = pad_plane + pH_top * W_pad + pW_left;
        for (int64_t ih = 0; ih < H_in; ++ih) {
            std::memcpy(pad_interior + ih * W_pad, in_nc + ih * W_in, row_bytes);
        }

        int64_t oh = 0;
        for (; oh + 4 <= H_out; oh += 4) {
            float* out_r0 = out_nc + (oh + 0) * W_out;
            float* out_r1 = out_nc + (oh + 1) * W_out;
            float* out_r2 = out_nc + (oh + 2) * W_out;
            float* out_r3 = out_nc + (oh + 3) * W_out;
            const float* base0 = pad_plane + oh * sH_stride;
            int64_t ow = 0;
            for (; ow + 8 <= W_out; ow += 8) {
                __m256 acc0 = vbias;
                __m256 acc1 = vbias;
                __m256 acc2 = vbias;
                __m256 acc3 = vbias;
                const float* p0 = base0 + ow;
                for (int64_t kh = 0; kh < kH; ++kh) {
                    const float* r0 = p0 + kh * dH_stride;
                    const float* r1 = r0 + sH_stride;
                    const float* r2 = r1 + sH_stride;
                    const float* r3 = r2 + sH_stride;
                    const float* w_row = w_c + kh * kW;
                    for (int64_t kw = 0; kw < kW; ++kw) {
                        const __m256 wv = _mm256_set1_ps(w_row[kw]);
                        acc0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(r0 + kw), acc0);
                        acc1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(r1 + kw), acc1);
                        acc2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(r2 + kw), acc2);
                        acc3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(r3 + kw), acc3);
                    }
                }
                if (fused_relu) {
                    acc0 = _mm256_max_ps(acc0, vzero);
                    acc1 = _mm256_max_ps(acc1, vzero);
                    acc2 = _mm256_max_ps(acc2, vzero);
                    acc3 = _mm256_max_ps(acc3, vzero);
                }
                _mm256_storeu_ps(out_r0 + ow, acc0);
                _mm256_storeu_ps(out_r1 + ow, acc1);
                _mm256_storeu_ps(out_r2 + ow, acc2);
                _mm256_storeu_ps(out_r3 + ow, acc3);
            }
            if (ow < W_out) {
                __m256 acc0 = vbias;
                __m256 acc1 = vbias;
                __m256 acc2 = vbias;
                __m256 acc3 = vbias;
                const float* p0 = base0 + ow;
                for (int64_t kh = 0; kh < kH; ++kh) {
                    const float* r0 = p0 + kh * dH_stride;
                    const float* r1 = r0 + sH_stride;
                    const float* r2 = r1 + sH_stride;
                    const float* r3 = r2 + sH_stride;
                    const float* w_row = w_c + kh * kW;
                    for (int64_t kw = 0; kw < kW; ++kw) {
                        const __m256 wv = _mm256_set1_ps(w_row[kw]);
                        acc0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(r0 + kw), acc0);
                        acc1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(r1 + kw), acc1);
                        acc2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(r2 + kw), acc2);
                        acc3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(r3 + kw), acc3);
                    }
                }
                if (fused_relu) {
                    acc0 = _mm256_max_ps(acc0, vzero);
                    acc1 = _mm256_max_ps(acc1, vzero);
                    acc2 = _mm256_max_ps(acc2, vzero);
                    acc3 = _mm256_max_ps(acc3, vzero);
                }
                alignas(32) float t0[8], t1[8], t2[8], t3[8];
                _mm256_store_ps(t0, acc0);
                _mm256_store_ps(t1, acc1);
                _mm256_store_ps(t2, acc2);
                _mm256_store_ps(t3, acc3);
                const int64_t rem = W_out - ow;
                for (int64_t r = 0; r < rem; ++r) {
                    out_r0[ow + r] = t0[r];
                    out_r1[ow + r] = t1[r];
                    out_r2[ow + r] = t2[r];
                    out_r3[ow + r] = t3[r];
                }
            }
        }
        for (; oh < H_out; ++oh) {
            float* out_row = out_nc + oh * W_out;
            const float* base0 = pad_plane + oh * sH_stride;
            int64_t ow = 0;
            for (; ow + 16 <= W_out; ow += 16) {
                __m256 acc0 = vbias;
                __m256 acc1 = vbias;
                const float* p0 = base0 + ow;
                for (int64_t kh = 0; kh < kH; ++kh) {
                    const float* prow = p0 + kh * dH_stride;
                    const float* w_row = w_c + kh * kW;
                    for (int64_t kw = 0; kw < kW; ++kw) {
                        const __m256 wv = _mm256_set1_ps(w_row[kw]);
                        acc0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(prow + kw), acc0);
                        acc1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(prow + kw + 8), acc1);
                    }
                }
                if (fused_relu) {
                    acc0 = _mm256_max_ps(acc0, vzero);
                    acc1 = _mm256_max_ps(acc1, vzero);
                }
                _mm256_storeu_ps(out_row + ow, acc0);
                _mm256_storeu_ps(out_row + ow + 8, acc1);
            }
            for (; ow + 8 <= W_out; ow += 8) {
                __m256 acc0 = vbias;
                const float* p0 = base0 + ow;
                for (int64_t kh = 0; kh < kH; ++kh) {
                    const float* prow = p0 + kh * dH_stride;
                    const float* w_row = w_c + kh * kW;
                    for (int64_t kw = 0; kw < kW; ++kw) {
                        const __m256 wv = _mm256_set1_ps(w_row[kw]);
                        acc0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(prow + kw), acc0);
                    }
                }
                if (fused_relu) {
                    acc0 = _mm256_max_ps(acc0, vzero);
                }
                _mm256_storeu_ps(out_row + ow, acc0);
            }
            if (ow < W_out) {
                __m256 acc0 = vbias;
                const float* p0 = base0 + ow;
                for (int64_t kh = 0; kh < kH; ++kh) {
                    const float* prow = p0 + kh * dH_stride;
                    const float* w_row = w_c + kh * kW;
                    for (int64_t kw = 0; kw < kW; ++kw) {
                        const __m256 wv = _mm256_set1_ps(w_row[kw]);
                        acc0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(prow + kw), acc0);
                    }
                }
                if (fused_relu) {
                    acc0 = _mm256_max_ps(acc0, vzero);
                }
                alignas(32) float tmp[8];
                _mm256_store_ps(tmp, acc0);
                const int64_t rem = W_out - ow;
                for (int64_t r = 0; r < rem; ++r) {
                    out_row[ow + r] = tmp[r];
                }
            }
        }
    }
}

static void depthwise_conv2d_forward_f32_avx2(
        const float* in_ptr, const float* w_ptr,
        const float* bias_ptr, float* out_ptr,
        int64_t N, int64_t C, int64_t H_in, int64_t W_in,
        int64_t kH, int64_t kW, int64_t H_out, int64_t W_out,
        int64_t sH, int64_t pH_top, int64_t pW_left, int64_t dH,
        int64_t H_pad, int64_t W_pad, bool fused_relu) {
    const int64_t total_macs = N * C * H_out * W_out * kH * kW;
    const int64_t grain = total_macs < 32768 ? (N * C) : 1;

    parallel_for(0, N * C, grain, [&](int64_t begin, int64_t end) {
        depthwise_conv2d_forward_f32_avx2_range(
            in_ptr, w_ptr, bias_ptr, out_ptr, begin, end,
            C, H_in, W_in, kH, kW, H_out, W_out,
            sH, pH_top, pW_left, dH, H_pad, W_pad, fused_relu);
    });
}
#endif

// Direct SIMD-vectorized CPU depthwise Conv2d forward/backward kernels for
// Float32 contiguous NCHW (groups == C_in == C_out > 1). Each (n, c) plane is
// independent, avoiding oneDNN layout reorders, im2col staging buffers, and
// single-threaded small-weight reductions.
static void depthwise_conv2d_forward_f32(
        const float* in_ptr, const float* w_ptr, const float* bias_ptr,
        float* out_ptr, int64_t N, int64_t C, int64_t H_in, int64_t W_in,
        int64_t kH, int64_t kW, int64_t H_out, int64_t W_out,
        int64_t sH, int64_t sW, int64_t pH_top, int64_t pW_left,
        int64_t dH, int64_t dW, bool fused_relu) {
#if defined(TP_CONV_CPU_X86_AVX2)
    if (sW == 1 && dW == 1 && pH_top >= 0 && pW_left >= 0 && H_in > 0 &&
        W_in > 0 && H_out > 0 && W_out > 0 && depthwise_has_avx2_fma()) {
        const int64_t h_pad_raw = std::max<int64_t>(
            pH_top + H_in, (H_out - 1) * sH + (kH - 1) * dH + 1);
        const int64_t w_pad_raw = std::max<int64_t>(pW_left + W_in, (W_out - 1) + kW);
        const int64_t W_pad = ((w_pad_raw + 7) & ~int64_t(7)) + 8;
        if (h_pad_raw * W_pad <= 131072) {
            depthwise_conv2d_forward_f32_avx2(
                in_ptr, w_ptr, bias_ptr, out_ptr, N, C, H_in, W_in,
                kH, kW, H_out, W_out, sH, pH_top, pW_left, dH,
                h_pad_raw, W_pad, fused_relu);
            return;
        }
    }
#endif
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    const int64_t k_plane = kH * kW;
    const bool unit_w = (sW == 1 && dW == 1);
    parallel_for(0, N * C, 1, [&](int64_t begin, int64_t end) {
        for (int64_t nc = begin; nc < end; ++nc) {
            const int64_t c = nc % C;
            const float* in_nc = in_ptr + nc * in_plane;
            const float* w_c = w_ptr + c * k_plane;
            float* out_nc = out_ptr + nc * out_plane;
            const float bval = bias_ptr ? bias_ptr[c] : 0.0f;
            if (bval == 0.0f) {
                std::memset(out_nc, 0, static_cast<size_t>(out_plane) * sizeof(float));
            } else {
                std::fill(out_nc, out_nc + out_plane, bval);
            }
            for (int64_t oh = 0; oh < H_out; ++oh) {
                float* out_row = out_nc + oh * W_out;
                const int64_t ih_base = oh * sH - pH_top;
                for (int64_t kh = 0; kh < kH; ++kh) {
                    const int64_t ih = ih_base + kh * dH;
                    if (ih < 0 || ih >= H_in) continue;
                    const float* in_row = in_nc + ih * W_in;
                    const float* w_row = w_c + kh * kW;
                    if (unit_w) {
                        for (int64_t kw = 0; kw < kW; ++kw) {
                            const float wv = w_row[kw];
                            const int64_t iw_off = kw - pW_left;
                            const int64_t ow_start = std::max<int64_t>(0, -iw_off);
                            const int64_t ow_end = std::min<int64_t>(W_out, W_in - iw_off);
                            const float* src = in_row + iw_off;
                            #if defined(_OPENMP) && !(defined(_MSC_VER) && !defined(__clang__))
                            #pragma omp simd
                            #endif
                            for (int64_t ow = ow_start; ow < ow_end; ++ow) {
                                out_row[ow] += wv * src[ow];
                            }
                        }
                    } else {
                        for (int64_t kw = 0; kw < kW; ++kw) {
                            const float wv = w_row[kw];
                            const int64_t iw_base = kw * dW - pW_left;
                            for (int64_t ow = 0; ow < W_out; ++ow) {
                                const int64_t iw = ow * sW + iw_base;
                                if (iw >= 0 && iw < W_in) {
                                    out_row[ow] += wv * in_row[iw];
                                }
                            }
                        }
                    }
                }
            }
            if (fused_relu) {
                #if defined(_OPENMP) && !(defined(_MSC_VER) && !defined(__clang__))
                #pragma omp simd
                #endif
                for (int64_t i = 0; i < out_plane; ++i) {
                    out_nc[i] = std::max(0.0f, out_nc[i]);
                }
            }
        }
    });
}

static void depthwise_conv2d_grad_input_f32(
        const float* go_ptr, const float* w_ptr, float* gi_ptr,
        int64_t N, int64_t C, int64_t H_in, int64_t W_in,
        int64_t kH, int64_t kW, int64_t H_out, int64_t W_out,
        int64_t sH, int64_t sW, int64_t pH, int64_t pW,
        int64_t dH, int64_t dW) {
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    const int64_t k_plane = kH * kW;
    const bool unit_w = (sW == 1 && dW == 1);
    parallel_for(0, N * C, 1, [&](int64_t begin, int64_t end) {
        for (int64_t nc = begin; nc < end; ++nc) {
            const int64_t c = nc % C;
            const float* go_nc = go_ptr + nc * out_plane;
            const float* w_c = w_ptr + c * k_plane;
            float* gi_nc = gi_ptr + nc * in_plane;
            std::memset(gi_nc, 0, static_cast<size_t>(in_plane) * sizeof(float));
            for (int64_t oh = 0; oh < H_out; ++oh) {
                const float* go_row = go_nc + oh * W_out;
                const int64_t ih_base = oh * sH - pH;
                for (int64_t kh = 0; kh < kH; ++kh) {
                    const int64_t ih = ih_base + kh * dH;
                    if (ih < 0 || ih >= H_in) continue;
                    float* gi_row = gi_nc + ih * W_in;
                    const float* w_row = w_c + kh * kW;
                    if (unit_w) {
                        for (int64_t kw = 0; kw < kW; ++kw) {
                            const float wv = w_row[kw];
                            const int64_t iw_off = kw - pW;
                            const int64_t ow_start = std::max<int64_t>(0, -iw_off);
                            const int64_t ow_end = std::min<int64_t>(W_out, W_in - iw_off);
                            float* dst = gi_row + iw_off;
                            #if defined(_OPENMP) && !(defined(_MSC_VER) && !defined(__clang__))
                            #pragma omp simd
                            #endif
                            for (int64_t ow = ow_start; ow < ow_end; ++ow) {
                                dst[ow] += wv * go_row[ow];
                            }
                        }
                    } else {
                        for (int64_t kw = 0; kw < kW; ++kw) {
                            const float wv = w_row[kw];
                            const int64_t iw_base = kw * dW - pW;
                            for (int64_t ow = 0; ow < W_out; ++ow) {
                                const int64_t iw = ow * sW + iw_base;
                                if (iw >= 0 && iw < W_in) {
                                    gi_row[iw] += wv * go_row[ow];
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

static void depthwise_conv2d_grad_weight_f32(
        const float* go_ptr, const float* in_ptr, float* gw_ptr,
        int64_t N, int64_t C, int64_t H_in, int64_t W_in,
        int64_t kH, int64_t kW, int64_t H_out, int64_t W_out,
        int64_t sH, int64_t sW, int64_t pH, int64_t pW,
        int64_t dH, int64_t dW) {
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    const int64_t k_plane = kH * kW;
    const bool unit_w = (sW == 1 && dW == 1);
    parallel_for(0, C, 1, [&](int64_t begin, int64_t end) {
        std::vector<float> gw_local(static_cast<size_t>(k_plane));
        for (int64_t c = begin; c < end; ++c) {
            std::fill(gw_local.begin(), gw_local.end(), 0.0f);
            for (int64_t n = 0; n < N; ++n) {
                const float* go_nc = go_ptr + (n * C + c) * out_plane;
                const float* in_nc = in_ptr + (n * C + c) * in_plane;
                for (int64_t oh = 0; oh < H_out; ++oh) {
                    const float* go_row = go_nc + oh * W_out;
                    const int64_t ih_base = oh * sH - pH;
                    for (int64_t kh = 0; kh < kH; ++kh) {
                        const int64_t ih = ih_base + kh * dH;
                        if (ih < 0 || ih >= H_in) continue;
                        const float* in_row = in_nc + ih * W_in;
                        float* gw_row = gw_local.data() + kh * kW;
                        if (unit_w) {
                            for (int64_t kw = 0; kw < kW; ++kw) {
                                const int64_t iw_off = kw - pW;
                                const int64_t ow_start = std::max<int64_t>(0, -iw_off);
                                const int64_t ow_end = std::min<int64_t>(W_out, W_in - iw_off);
                                const float* src = in_row + iw_off;
                                float acc = 0.0f;
                                #if defined(_OPENMP) && !(defined(_MSC_VER) && !defined(__clang__))
                                #pragma omp simd reduction(+:acc)
                                #endif
                                for (int64_t ow = ow_start; ow < ow_end; ++ow) {
                                    acc += go_row[ow] * src[ow];
                                }
                                gw_row[kw] += acc;
                            }
                        } else {
                            for (int64_t kw = 0; kw < kW; ++kw) {
                                const int64_t iw_base = kw * dW - pW;
                                float acc = 0.0f;
                                for (int64_t ow = 0; ow < W_out; ++ow) {
                                    const int64_t iw = ow * sW + iw_base;
                                    if (iw >= 0 && iw < W_in) {
                                        acc += go_row[ow] * in_row[iw];
                                    }
                                }
                                gw_row[kw] += acc;
                            }
                        }
                    }
                }
            }
            std::memcpy(gw_ptr + c * k_plane, gw_local.data(),
                        static_cast<size_t>(k_plane) * sizeof(float));
        }
    });
}

static Tensor conv2d_cpu_impl(const Tensor& input_arg, const Tensor& weight_arg, const Tensor& bias_arg, const std::vector<int64_t>& stride_arg, const std::vector<int64_t>& padding_arg, const std::vector<int64_t>& dilation_arg, int64_t groups, bool fused_relu, const intrusive_ptr<TensorImpl>& weight_owner_override = {}) {
    const bool use_cl = conv2d_use_channels_last(input_arg, weight_arg);
    Tensor input = contiguous_in(input_arg, use_cl);
    Tensor weight = weight_arg.contiguous();
    Tensor bias = (bias_arg.defined() && bias_arg.numel() > 0 && !bias_arg.is_contiguous())
                      ? bias_arg.contiguous()
                      : bias_arg;
    
    if (input.dim() != 4 || weight.dim() != 4) TP_THROW(RuntimeError, "conv2d: Expected 4D input and weight");
    
    int64_t N = input.size(0);
    int64_t C_in = input.size(1);
    int64_t H_in = input.size(2);
    int64_t W_in = input.size(3);
    
    int64_t C_out = weight.size(0);
    int64_t C_in_group = weight.size(1); 
    int64_t kH = weight.size(2);
    int64_t kW = weight.size(3);
    
    if (C_in % groups != 0) TP_THROW(RuntimeError, "in_channels must be divisible by groups");
    if (C_out % groups != 0) TP_THROW(RuntimeError, "out_channels must be divisible by groups");
    if (C_in / groups != C_in_group) TP_THROW(RuntimeError, "Weight shape mismatch: expected " + std::to_string(C_in/groups) + " input channels per group, got " + std::to_string(C_in_group));
    
    auto stride = expand_param(stride_arg, 2, "stride");
    auto padding = expand_param(padding_arg, 2, "padding");
    auto dilation = expand_param(dilation_arg, 2, "dilation");

    convolution::check_conv_geometry(input, weight, stride, padding, dilation, "conv2d");

    int64_t sH = stride[0]; int64_t sW = stride[1];

    // Support asymmetric padding
    int64_t pH_top, pH_bottom, pW_left, pW_right;
    if (padding.size() == 2) {
        pH_top = pH_bottom = padding[0];
        pW_left = pW_right = padding[1];
    } else {
        // Assume order: top, bottom, left, right
        pH_top = padding[0]; pH_bottom = padding[1];
        pW_left = padding[2]; pW_right = padding[3];
    }

    int64_t dH = dilation[0]; int64_t dW = dilation[1];
    
    int64_t H_out = (H_in + pH_top + pH_bottom - dH * (kH - 1) - 1) / sH + 1;
    int64_t W_out = (W_in + pW_left + pW_right - dW * (kW - 1) - 1) / sW + 1;
    
    if (H_out <= 0 || W_out <= 0) TP_THROW(RuntimeError, "conv2d: Calculated output size is too small");

    if (input.dtype() == DType::Float64) {
        if (pH_top == pH_bottom && pW_left == pW_right) {
            return slow_conv2d_forward(input, weight, bias, stride, {pH_top, pW_left},
                                       dilation, groups, fused_relu);
        }
        Tensor padded = constant_pad_nd_cpu(input, {pW_left, pW_right, pH_top, pH_bottom}, Scalar(0.0));
        Tensor full = slow_conv2d_forward(padded, weight, bias, stride, {0, 0},
                                          dilation, groups, fused_relu);
        return full.slice(2, 0, H_out).slice(3, 0, W_out);
    }

    const std::vector<int64_t> out_sizes{N, C_out, H_out, W_out};
    // Direct SIMD depthwise fast path for contiguous NCHW Float32.
    if (!use_cl && !input.unsafeGetTensorImpl()->has_onednn_md() &&
        input.dtype() == DType::Float32 && groups > 1 &&
        groups == C_in && C_out == C_in) {
        Tensor out_dw = Tensor::empty(out_sizes, input.dtype(), input.device());
        const float* b_ptr = (bias.defined() && bias.numel() > 0) ? bias.data_ptr<float>() : nullptr;
        depthwise_conv2d_forward_f32(
            input.data_ptr<float>(), weight.data_ptr<float>(), b_ptr,
            out_dw.data_ptr<float>(), N, C_in, H_in, W_in,
            kH, kW, H_out, W_out, sH, sW, pH_top, pW_left, dH, dW, fused_relu);
        return out_dw;
    }

    // The accelerated paths honor a channels-last request; the buffer only
    // stays in that layout when such a path actually claims the call.
    Tensor out = use_cl ? empty_channels_last(out_sizes, input.dtype(), input.device())
                        : Tensor::empty(out_sizes, input.dtype(), input.device());

    bool handled = false;
#ifdef USE_ONEDNN
    // oneDNN claims the call first when enabled and its shape heuristics hold;
    // otherwise the call falls through to NNPACK or the native kernels.
    if (onednn_claims_conv2d(input, weight, sH, sW, dH, dW, groups,
                             pH_top + pH_bottom + pW_left + pW_right, use_cl)) {
        handled = conv2d_onednn(input, weight, bias, stride, pH_top, pH_bottom, pW_left, pW_right, dilation, groups, out, fused_relu, weight_owner_override);
    }
#else
    (void)weight_owner_override;
#endif
    if (handled) {
        return out;
    }

    // Native paths below address activations and the output buffer as
    // row-major; fall back to the canonical layout for them.
    if (!out.is_contiguous()) {
        out = Tensor::empty(out_sizes, input.dtype(), input.device());
    }
    if (!input.is_contiguous()) {
        input = input.contiguous();
    }

#ifdef USE_NNPACK
    // NNPACK inference path when oneDNN did not claim the call.
    if (use_nnpack_conv2d(input, weight, pH_top, pW_left) &&
        conv2d_nnpack(input, weight, bias, pH_top, pH_bottom, pW_left, pW_right,
                      sH, sW, dH, dW, groups, fused_relu, out)) {
        return out;
    }
#endif
    
    if (input.dtype() == DType::Float32) {
        // Winograd Check (F(2,3) for 3x3s1)
        // Only apply if groups=1 (Standard Conv)
        if (groups == 1 && kH == 3 && kW == 3 && sH == 1 && sW == 1 && dH == 1 && dW == 1) {
             conv2d_winograd_3x3(input, weight, bias, pH_top, pW_left, out);
             if (fused_relu) {
                 apply_fused_relu_inplace(out);
             }
             return out;
        }

        int64_t C_out_group = C_out / groups;
        int64_t col_size = C_in_group * kH * kW;
        int64_t out_spatial = H_out * W_out;
        
        const float* in_ptr = input.data_ptr<float>();
        const float* w_ptr = weight.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();

        const bool is_1x1 = (kH == 1 && kW == 1 && sH == 1 && sW == 1 && dH == 1 && dW == 1 &&
                             pH_top == 0 && pH_bottom == 0 && pW_left == 0 && pW_right == 0);

        // A 1x1 projection feeds the GEMM one raw activation block per batch
        // image.  Under MKL, a single strided batched GEMM with stridea=0
        // shares the weight matrix across all N images inside one OpenMP team
        // (~16% faster than N sequential multi-threaded GEMM calls).
        if (is_1x1 && groups == 1 && N > 1) {
            if (C_out > 0 && out_spatial > 0) {
                if (C_in == 0) {
                    std::memset(out_ptr, 0,
                                static_cast<size_t>(N * C_out * out_spatial) * sizeof(float));
                } else {
#ifdef USE_MKL
                    const int64_t mkl_max = static_cast<int64_t>(std::numeric_limits<MKL_INT>::max());
                    const int64_t max_ch = std::max<int64_t>(C_in, C_out);
                    if (C_out <= mkl_max && out_spatial <= mkl_max && C_in <= mkl_max &&
                        N <= mkl_max && out_spatial <= mkl_max / max_ch) {
                        cblas_sgemm_batch_strided(
                            CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            static_cast<MKL_INT>(C_out),
                            static_cast<MKL_INT>(out_spatial),
                            static_cast<MKL_INT>(C_in),
                            1.0f,
                            w_ptr, static_cast<MKL_INT>(C_in), static_cast<MKL_INT>(0),
                            in_ptr, static_cast<MKL_INT>(out_spatial),
                            static_cast<MKL_INT>(C_in * out_spatial),
                            0.0f,
                            out_ptr, static_cast<MKL_INT>(out_spatial),
                            static_cast<MKL_INT>(C_out * out_spatial),
                            static_cast<MKL_INT>(N));
                    } else {
                        for (int64_t n = 0; n < N; ++n) {
                            gemm_direct(false, false, C_out, out_spatial, C_in, 1.0f,
                                        w_ptr, C_in,
                                        in_ptr + n * C_in * out_spatial, out_spatial,
                                        0.0f, out_ptr + n * C_out * out_spatial, out_spatial);
                        }
                    }
#else
                    for (int64_t n = 0; n < N; ++n) {
                        gemm_direct(false, false, C_out, out_spatial, C_in, 1.0f,
                                    w_ptr, C_in,
                                    in_ptr + n * C_in * out_spatial, out_spatial,
                                    0.0f, out_ptr + n * C_out * out_spatial, out_spatial);
                    }
#endif
                }
            }
        } else {
        // Parallelize over batch size N
        // Each thread needs its own 'col' buffer
        #ifdef _OPENMP
        #pragma omp parallel
        #endif
        {
            #ifdef USE_MKL
            struct MklLocalGuard {
                int prev;
                explicit MklLocalGuard(int n) : prev(mkl_set_num_threads_local(n)) {}
                ~MklLocalGuard() { mkl_set_num_threads_local(prev); }
            } mkl_guard(1);
            #endif

            // Optimization: Avoid zero-initialization using unique_ptr + new[]
            std::unique_ptr<float[]> col_buffer;
            if (!is_1x1) {
                col_buffer.reset(new float[col_size * out_spatial]);
            }
            float* col_ptr = col_buffer.get();
            
            #ifdef _OPENMP
            #pragma omp for
            #endif
            for (int64_t n = 0; n < N; ++n) {
                for (int64_t g = 0; g < groups; ++g) {
                    const float* in_n_g = in_ptr + (n * C_in + g * C_in_group) * H_in * W_in;
                    const float* gemm_col_ptr = nullptr;
                    
                    if (is_1x1) {
                        // 1x1 Fast Path: Direct pointer, skip im2col and allocation
                        gemm_col_ptr = in_n_g;
                    } else {
                        // Standard Im2Col Path
                        gemm_col_ptr = col_ptr;
                        
                        // Optimized im2col (Split Loop Strategy)
                        for (int64_t c = 0; c < col_size; ++c) {
                            int64_t w_offset = c % kW;
                            int64_t h_offset = (c / kW) % kH;
                            int64_t c_im = c / kH / kW;
                            
                            // Calculate valid range for h
                            int64_t h_start_num = pH_top - h_offset * dH;
                            int64_t h_start = 0;
                            if (h_start_num > 0) h_start = (h_start_num + sH - 1) / sH;
                            
                            int64_t h_end_num = H_in + pH_top - h_offset * dH;
                            int64_t h_end = H_out;
                            if (h_end_num > 0) h_end = std::min(H_out, (h_end_num + sH - 1) / sH);
                            else h_end = 0;

                            // Calculate valid range for w
                            int64_t w_start_num = pW_left - w_offset * dW;
                            int64_t w_start = 0;
                            if (w_start_num > 0) w_start = (w_start_num + sW - 1) / sW;

                            int64_t w_end_num = W_in + pW_left - w_offset * dW;
                            int64_t w_end = W_out;
                            if (w_end_num > 0) w_end = std::min(W_out, (w_end_num + sW - 1) / sW);
                            else w_end = 0;

                            int64_t row_in_base = c_im * H_in * W_in;
                            int64_t row_out_base = c * out_spatial;

                            // 1. Top padding
                            if (h_start > 0) {
                                std::memset(col_ptr + row_out_base, 0, h_start * W_out * sizeof(float));
                            }
                            
                            // 2. Middle rows
                            for (int64_t h = h_start; h < h_end; ++h) {
                                 int64_t h_pad = h * sH - pH_top + h_offset * dH;
                                 int64_t in_h_idx = row_in_base + h_pad * W_in;
                                 int64_t out_h_idx = row_out_base + h * W_out;
                                 
                                 // Left padding
                                 if (w_start > 0) {
                                     std::memset(col_ptr + out_h_idx, 0, w_start * sizeof(float));
                                 }
                                 
                                 // Center
                                 if (sW == 1 && dW == 1) {
                                     int64_t len = w_end - w_start;
                                     if (len > 0) {
                                         int64_t w_pad_start = w_start - pW_left + w_offset;
                                         std::memcpy(col_ptr + out_h_idx + w_start, 
                                                     in_n_g + in_h_idx + w_pad_start, 
                                                     len * sizeof(float));
                                     }
                                 } else {
                                     for (int64_t w = w_start; w < w_end; ++w) {
                                         int64_t w_pad = w * sW - pW_left + w_offset * dW;
                                         col_ptr[out_h_idx + w] = in_n_g[in_h_idx + w_pad];
                                     }
                                 }

                                 // Right padding
                                 if (w_end < W_out) {
                                     std::memset(col_ptr + out_h_idx + w_end, 0, (W_out - w_end) * sizeof(float));
                                 }
                            }
                            
                            // 3. Bottom padding
                            if (h_end < H_out) {
                                std::memset(col_ptr + row_out_base + h_end * W_out, 0, (H_out - h_end) * W_out * sizeof(float));
                            }
                        }
                    }
                    
                    // GEMM: Weight_g (C_out_g, col_size) * Col (col_size, out_spatial) -> Out (C_out_g, out_spatial)
                    // C = alpha * A * B + beta * C
                    // We want to write directly to out tensor
                    float* out_n_g = out_ptr + (n * C_out + g * C_out_group) * out_spatial;
                    const float* w_g = w_ptr + g * C_out_group * col_size;
                    
                    // M = C_out_group, N = out_spatial, K = col_size
                    // A = w_g (M x K), B = col (K x N), C = out_n_g (M x N)
                    gemm_direct(false, false, C_out_group, out_spatial, col_size, 
                                1.0f, w_g, col_size, 
                                gemm_col_ptr, out_spatial, 
                                0.0f, out_n_g, out_spatial);
                }
            }
        }
        }
        
        // Add bias if present (Parallelized)
        if (bias.defined() && bias.numel() > 0) {
             const float* b_ptr = bias.data_ptr<float>();

             // Split over (batch x output channel) runs: batches alone are too
             // few to spread the tail across workers at the global grain.
             const int64_t nc_total = N * C_out;
             const int64_t nc_grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(out_spatial, 1));
             parallel_for(0, nc_total, nc_grain, [&](int64_t begin, int64_t end) {
             for (int64_t nc = begin; nc < end; ++nc) {
                 float b = b_ptr[nc % C_out];
                 float* out_n_c = out_ptr + nc * out_spatial;

                 #if defined(_OPENMP) && !(defined(_MSC_VER) && !defined(__clang__))
                 #pragma omp simd
                 #endif
                 for (int64_t i = 0; i < out_spatial; ++i) {
                     out_n_c[i] += b;
                 }
             }
             });
        }

    } else if (conv_is_low_precision(input.dtype())) {
        // The engine declined the call (datatype unsupported on this ISA, or
        // mkldnn disabled). Run full precision and narrow the result back.
        Tensor wide = conv2d_cpu_impl(
            input.to(DType::Float32), weight.to(DType::Float32),
            (bias.defined() && bias.numel() > 0) ? bias.to(DType::Float32) : bias,
            stride_arg, padding_arg, dilation_arg, groups, fused_relu);
        return wide.to(input_arg.dtype());
    } else {
        TP_THROW(NotImplementedError, "conv2d only supports Float32");
    }

    if (fused_relu) {
        apply_fused_relu_inplace(out);
    }
    return out;
}

Tensor conv2d_cpu(const Tensor& input, const Tensor& weight, const Tensor& bias,
                  const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                  const std::vector<int64_t>& dilation, int64_t groups) {
    convolution::check_conv_shapes(input, weight, bias, groups, false);
    // Reduced-precision inputs run the engine natively when it can and fall
    // back to a full-precision round trip inside the impl otherwise; no
    // caller-side widening.
    return conv2d_cpu_impl(input, weight, bias, stride, padding, dilation, groups, false);
}

Tensor conv2d_relu_cpu(const Tensor& input, const Tensor& weight, const std::optional<Tensor>& bias_opt,
                       const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                       const std::vector<int64_t>& dilation, int64_t groups) {
    const Tensor bias = bias_opt.has_value() ? *bias_opt : Tensor();
    convolution::check_conv_shapes(input, weight, bias, groups, false);
    return conv2d_cpu_impl(input, weight, bias, stride, padding, dilation, groups, true);
}

Tensor conv1d_cpu(const Tensor& input, const Tensor& weight, const Tensor& bias, const std::vector<int64_t>& stride, const std::vector<int64_t>& padding, const std::vector<int64_t>& dilation, int64_t groups) {
    // Map 1D to 2D: (N, C, L) -> (N, C, 1, L)
    // Weight: (Out, In/G, K) -> (Out, In/G, 1, K)
    // Stride/Padding/Dilation: (S) -> (1, S)
    
    if (input.dim() != 3) TP_THROW(RuntimeError, "conv1d: Expected 3D input (N, C, L)");
    if (weight.dim() != 3) TP_THROW(RuntimeError, "conv1d: Expected 3D weight");
    convolution::check_conv_shapes(input, weight, bias, groups, false);
    
    Tensor in_2d = input.unsqueeze(2);
    Tensor w_2d = weight.unsqueeze(2);
    
    std::vector<int64_t> s_2d = {1, stride.empty() ? 1 : stride[0]};
    std::vector<int64_t> p_2d = {0, padding.empty() ? 0 : padding[0]};
    std::vector<int64_t> d_2d = {1, dilation.empty() ? 1 : dilation[0]};
    
    Tensor out_2d = conv2d_cpu_impl(
        in_2d, w_2d, bias, s_2d, p_2d, d_2d, groups, false,
        weight.is_contiguous() ? weight.unsafeGetTensorImpl() : intrusive_ptr<TensorImpl>{});
    
    return out_2d.squeeze(2);
}

Tensor conv3d_cpu(const Tensor& input_arg, const Tensor& weight_arg, const Tensor& bias_arg, const std::vector<int64_t>& stride_arg, const std::vector<int64_t>& padding_arg, const std::vector<int64_t>& dilation_arg, int64_t groups) {
    // A channels-last (NDHWC) operand is consumed in its own layout and the
    // result adopts it, so consecutive convolutions reuse it without repacking.
    const bool use_cl3d = conv3d_use_channels_last3d(input_arg, weight_arg);
    Tensor input = contiguous_in3d(input_arg, use_cl3d);
    Tensor weight = weight_arg.contiguous();
    Tensor bias = (bias_arg.defined() && bias_arg.numel() > 0 && !bias_arg.is_contiguous())
                      ? bias_arg.contiguous()
                      : bias_arg;

    if (input.dim() != 5 || weight.dim() != 5) TP_THROW(RuntimeError, "conv3d: Expected 5D input and weight");
    convolution::check_conv_shapes(input, weight, bias, groups, false);

    int64_t N = input.size(0);
    int64_t C_in = input.size(1);
    int64_t D_in = input.size(2);
    int64_t H_in = input.size(3);
    int64_t W_in = input.size(4);
    
    int64_t C_out = weight.size(0);
    int64_t C_in_group = weight.size(1);
    int64_t kD = weight.size(2);
    int64_t kH = weight.size(3);
    int64_t kW = weight.size(4);
    
    auto stride = expand_param(stride_arg, 3, "stride");
    auto padding = expand_param(padding_arg, 3, "padding");
    auto dilation = expand_param(dilation_arg, 3, "dilation");

    convolution::check_conv_geometry(input, weight, stride, padding, dilation, "conv3d");

    int64_t sD = stride[0]; int64_t sH = stride[1]; int64_t sW = stride[2];
    int64_t pD = padding[0]; int64_t pH = padding[1]; int64_t pW = padding[2];
    int64_t dD = dilation[0]; int64_t dH = dilation[1]; int64_t dW = dilation[2];

    int64_t D_out = (D_in + 2 * pD - dD * (kD - 1) - 1) / sD + 1;
    int64_t H_out = (H_in + 2 * pH - dH * (kH - 1) - 1) / sH + 1;
    int64_t W_out = (W_in + 2 * pW - dW * (kW - 1) - 1) / sW + 1;

    if (D_out <= 0 || H_out <= 0 || W_out <= 0) TP_THROW(RuntimeError, "conv3d: Calculated output size is too small");

    if (input.dtype() == DType::Float64) {
        return slow_conv3d_forward(input, weight, bias, stride, padding, dilation, groups);
    }

    const std::vector<int64_t> out_sizes{N, C_out, D_out, H_out, W_out};
    // The accelerated path honors a channels-last request; the buffer only
    // stays in that layout when such a path actually claims the call.
    Tensor out;
    if (use_cl3d) {
        out = empty_channels_last3d(out_sizes, input.dtype(), input.device());
    } else if (input.device().type() == DeviceType::CPU && N > 0 && C_out > 0) {
        const size_t esz = elementSize(input.dtype());
        const uint64_t sp = static_cast<uint64_t>(D_out) * static_cast<uint64_t>(H_out);
        bool ok = (D_out <= std::numeric_limits<int64_t>::max() / H_out) &&
                  (sp <= static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / static_cast<uint64_t>(W_out));
        const size_t sp3 = ok ? static_cast<size_t>(sp) * static_cast<size_t>(W_out) : 0;
        ok = ok && (static_cast<size_t>(N) <= std::numeric_limits<size_t>::max() / static_cast<size_t>(C_out));
        const size_t nc = ok ? static_cast<size_t>(N) * static_cast<size_t>(C_out) : 0;
        ok = ok && (nc <= (std::numeric_limits<size_t>::max() / esz) / sp3);
        if (ok) {
            const size_t nbytes = nc * sp3 * esz;
            Storage out_st(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
            out = Tensor(make_intrusive<TensorImpl>(std::move(out_st), out_sizes, input.dtype()));
        } else {
            out = Tensor::empty(out_sizes, input.dtype(), input.device());
        }
    } else {
        out = Tensor::empty(out_sizes, input.dtype(), input.device());
    }

    #ifdef USE_ONEDNN
    // Try oneDNN implementation first
    if (conv3d_onednn(input, weight, bias, stride, pD, pD, pH, pH, pW, pW, dilation, groups, out)) {
        return out;
    }
    #endif

    // Native paths below address activations and the output buffer as
    // row-major; fall back to the canonical layout for them.
    if (!out.is_contiguous()) {
        out = Tensor::empty(out_sizes, input.dtype(), input.device());
    }
    if (!input.is_contiguous()) {
        input = input.contiguous();
    }

    if (input.dtype() == DType::Float32) {
        int64_t C_out_group = C_out / groups;
        int64_t col_size = C_in_group * kD * kH * kW;
        int64_t out_volume = D_out * H_out * W_out;
        
        const float* in_ptr = input.data_ptr<float>();
        const float* w_ptr = weight.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();

        #ifdef _OPENMP
        #pragma omp parallel
        #endif
        {
            #ifdef USE_MKL
            struct MklLocalGuard {
                int prev;
                explicit MklLocalGuard(int n) : prev(mkl_set_num_threads_local(n)) {}
                ~MklLocalGuard() { mkl_set_num_threads_local(prev); }
            } mkl_guard(1);
            #endif

            // Optimization: 1x1x1 Conv check
            bool is_1x1 = (kD == 1 && kH == 1 && kW == 1 && 
                           sD == 1 && sH == 1 && sW == 1 && 
                           dD == 1 && dH == 1 && dW == 1 && 
                           pD == 0 && pH == 0 && pW == 0);

            // Optimization: Avoid zero-initialization using unique_ptr + new[]
            std::unique_ptr<float[]> col_buffer;
            if (!is_1x1) {
                col_buffer.reset(new float[col_size * out_volume]);
            }
            float* col_ptr = col_buffer.get();
            
            #ifdef _OPENMP
            #pragma omp for
            #endif
            for (int64_t n = 0; n < N; ++n) {
                for (int64_t g = 0; g < groups; ++g) {
                    const float* in_n_g = in_ptr + (n * C_in + g * C_in_group) * D_in * H_in * W_in;
                    const float* gemm_col_ptr = nullptr;

                    if (is_1x1) {
                        gemm_col_ptr = in_n_g;
                    } else {
                        gemm_col_ptr = col_ptr;
                        // Serial im2col3d
                        for (int64_t c = 0; c < col_size; ++c) {
                            int64_t w_offset = c % kW;
                            int64_t h_offset = (c / kW) % kH;
                            int64_t d_offset = (c / kW / kH) % kD;
                            int64_t c_im = c / kW / kH / kD;
                            
                            for (int64_t d = 0; d < D_out; ++d) {
                                for (int64_t h = 0; h < H_out; ++h) {
                                    for (int64_t w = 0; w < W_out; ++w) {
                                        int64_t d_pad = d * sD - pD + d_offset * dD;
                                        int64_t h_pad = h * sH - pH + h_offset * dH;
                                        int64_t w_pad = w * sW - pW + w_offset * dW;
                                        
                                        int64_t val_idx = (c * out_volume + (d * H_out + h) * W_out + w);
                                        
                                        if (d_pad >= 0 && d_pad < D_in && h_pad >= 0 && h_pad < H_in && w_pad >= 0 && w_pad < W_in) {
                                            col_ptr[val_idx] = in_n_g[((c_im * D_in + d_pad) * H_in + h_pad) * W_in + w_pad];
                                        } else {
                                            col_ptr[val_idx] = 0;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    
                    float* out_n_g = out_ptr + (n * C_out + g * C_out_group) * out_volume;
                    const float* w_g = w_ptr + g * C_out_group * col_size;
                    
                    gemm_direct(false, false, C_out_group, out_volume, col_size, 
                                1.0f, w_g, col_size, 
                                gemm_col_ptr, out_volume, 
                                0.0f, out_n_g, out_volume);
                }
            }
        }
        
        // Bias addition
        if (bias.defined() && bias.numel() > 0) {
             const float* b_ptr = bias.data_ptr<float>();
             parallel_for(0, N, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
             for (int64_t n = begin; n < end; ++n) {
                 for (int64_t c = 0; c < C_out; ++c) {
                     float b = b_ptr[c];
                     float* out_n_c = out_ptr + (n * C_out + c) * out_volume;
                     for (int64_t i = 0; i < out_volume; ++i) {
                         out_n_c[i] += b;
                     }
                 }
             }
             });
        }
    } else if (conv_is_low_precision(input.dtype())) {
        // The engine declined the call; widen, run full precision, narrow back.
        Tensor wide = conv3d_cpu(
            input.to(DType::Float32), weight.to(DType::Float32),
            (bias.defined() && bias.numel() > 0) ? bias.to(DType::Float32) : bias,
            stride_arg, padding_arg, dilation_arg, groups);
        return wide.to(input_arg.dtype());
    } else {
        TP_THROW(NotImplementedError, "conv3d only supports Float32");
    }
    return out;
}

// oneDNN deconvolution forward for conv_transpose2d/3d.
//
// oneDNN deconvolution expects them in OIHW order (C_out/g, C_in/g per
// group).  Like mkldnn_convolution_transpose in
// strides-only view (no copy); the reorder into the blocked layout the
// primitive wants is cached per parameter (TensorImpl + version), so steady
// state training pays it once.  oneDNN deconv computes
// osize = (isize-1)*s - pad_l - pad_r + d*(k-1) + 1, hence
// pad_l = padding, pad_r = padding - output_padding.
namespace {
#if defined(TP_CONV_CPU_X86_AVX2)
__attribute__((target("avx512f"), noinline))
static void deconv_vec_add_f32_avx512(float* __restrict__ dst,
                                      const float* __restrict__ src, int64_t n) {
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        _mm512_storeu_ps(dst + i,      _mm512_add_ps(_mm512_loadu_ps(dst + i),      _mm512_loadu_ps(src + i)));
        _mm512_storeu_ps(dst + i + 16, _mm512_add_ps(_mm512_loadu_ps(dst + i + 16), _mm512_loadu_ps(src + i + 16)));
    }
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
}

__attribute__((target("avx2"), noinline))
static void deconv_vec_add_f32_avx2(float* __restrict__ dst,
                                    const float* __restrict__ src, int64_t n) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(dst + i,     _mm256_add_ps(_mm256_loadu_ps(dst + i),     _mm256_loadu_ps(src + i)));
        _mm256_storeu_ps(dst + i + 8, _mm256_add_ps(_mm256_loadu_ps(dst + i + 8), _mm256_loadu_ps(src + i + 8)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
}
#endif

static inline void deconv_vec_add_f32(float* __restrict__ dst,
                                      const float* __restrict__ src, int64_t n) {
#if defined(TP_CONV_CPU_X86_AVX2)
    static const int isa = __builtin_cpu_supports("avx512f") ? 2 : (__builtin_cpu_supports("avx2") ? 1 : 0);
    if (isa == 2) { deconv_vec_add_f32_avx512(dst, src, n); return; }
    if (isa == 1) { deconv_vec_add_f32_avx2(dst, src, n); return; }
#elif defined(__aarch64__)
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(dst + i,      vaddq_f32(vld1q_f32(dst + i),      vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4,  vaddq_f32(vld1q_f32(dst + i + 4),  vld1q_f32(src + i + 4)));
        vst1q_f32(dst + i + 8,  vaddq_f32(vld1q_f32(dst + i + 8),  vld1q_f32(src + i + 8)));
        vst1q_f32(dst + i + 12, vaddq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
    return;
#endif
    for (int64_t i = 0; i < n; ++i) dst[i] += src[i];
}

// Vectorized stride-2 scatter-add: dst_row[2 * wi + off] += src_row[wi] for
// wi in [w_beg, w_end), preserving odd/even neighbor lanes untouched.
static inline void deconv_vec_add_stride2_f32(float* __restrict__ dst_row,
                                              int64_t W_out,
                                              const float* __restrict__ src_row,
                                              int64_t w_beg, int64_t w_end,
                                              int64_t off) {
    int64_t wi = w_beg;
#if defined(__aarch64__)
    // vld2q_f32 / vst2q_f32 touches 8 consecutive floats starting at
    // dst_row + 2 * wi + off; guard (2 * wi + off + 8 <= W_out) so it never
    // reads or writes past the row boundary.
    for (; wi + 4 <= w_end && (2 * wi + off + 8) <= W_out; wi += 4) {
        float* dp = dst_row + 2 * wi + off;
        float32x4x2_t d = vld2q_f32(dp);
        d.val[0] = vaddq_f32(d.val[0], vld1q_f32(src_row + wi));
        vst2q_f32(dp, d);
    }
#else
    (void)W_out;
#endif
    for (; wi < w_end; ++wi) {
        dst_row[2 * wi + off] += src_row[wi];
    }
}

#if defined(TP_CONV_CPU_X86_AVX2)
__attribute__((target("avx512f"), noinline))
static void deconv_acc_k3_row_f32_avx512(float* __restrict__ acc,
                                         const float* __restrict__ s0,
                                         const float* __restrict__ s1,
                                         const float* __restrict__ s2,
                                         int64_t W_in) {
    acc[0] += s0[0];
    if (W_in >= 2) {
        acc[1] += s0[1] + s1[0];
        int64_t w = 2;
        for (; w + 16 <= W_in; w += 16) {
            __m512 v = _mm512_loadu_ps(acc + w);
            v = _mm512_add_ps(v, _mm512_loadu_ps(s0 + w));
            v = _mm512_add_ps(v, _mm512_loadu_ps(s1 + w - 1));
            v = _mm512_add_ps(v, _mm512_loadu_ps(s2 + w - 2));
            _mm512_storeu_ps(acc + w, v);
        }
        for (; w < W_in; ++w) acc[w] += s0[w] + s1[w - 1] + s2[w - 2];
        acc[W_in]     += s1[W_in - 1] + s2[W_in - 2];
        acc[W_in + 1] += s2[W_in - 1];
    } else {
        acc[1] += s1[0];
        acc[2] += s2[0];
    }
}

__attribute__((target("avx2"), noinline))
static void deconv_acc_k3_row_f32_avx2(float* __restrict__ acc,
                                       const float* __restrict__ s0,
                                       const float* __restrict__ s1,
                                       const float* __restrict__ s2,
                                       int64_t W_in) {
    acc[0] += s0[0];
    if (W_in >= 2) {
        acc[1] += s0[1] + s1[0];
        int64_t w = 2;
        for (; w + 8 <= W_in; w += 8) {
            __m256 v = _mm256_loadu_ps(acc + w);
            v = _mm256_add_ps(v, _mm256_loadu_ps(s0 + w));
            v = _mm256_add_ps(v, _mm256_loadu_ps(s1 + w - 1));
            v = _mm256_add_ps(v, _mm256_loadu_ps(s2 + w - 2));
            _mm256_storeu_ps(acc + w, v);
        }
        for (; w < W_in; ++w) acc[w] += s0[w] + s1[w - 1] + s2[w - 2];
        acc[W_in]     += s1[W_in - 1] + s2[W_in - 2];
        acc[W_in + 1] += s2[W_in - 1];
    } else {
        acc[1] += s1[0];
        acc[2] += s2[0];
    }
}
#endif

// Fused 3-tap (kW == 3, sW == 1, dW == 1, pW == 0) row accumulation into an
// L1/stack-resident accumulator acc[0..W_in+1], cutting output read-modify-
// write traffic by 3x and eliminating per-tap function call overhead.
static inline void deconv_acc_k3_row_f32(float* __restrict__ acc,
                                         const float* __restrict__ s0,
                                         const float* __restrict__ s1,
                                         const float* __restrict__ s2,
                                         int64_t W_in) {
#if defined(TP_CONV_CPU_X86_AVX2)
    static const int isa = __builtin_cpu_supports("avx512f") ? 2 : (__builtin_cpu_supports("avx2") ? 1 : 0);
    if (isa == 2) { deconv_acc_k3_row_f32_avx512(acc, s0, s1, s2, W_in); return; }
    if (isa == 1) { deconv_acc_k3_row_f32_avx2(acc, s0, s1, s2, W_in); return; }
#elif defined(__aarch64__)
    acc[0] += s0[0];
    if (W_in >= 2) {
        acc[1] += s0[1] + s1[0];
        int64_t w = 2;
        for (; w + 8 <= W_in; w += 8) {
            float32x4_t v0 = vaddq_f32(vld1q_f32(acc + w), vld1q_f32(s0 + w));
            float32x4_t v1 = vaddq_f32(vld1q_f32(acc + w + 4), vld1q_f32(s0 + w + 4));
            v0 = vaddq_f32(v0, vaddq_f32(vld1q_f32(s1 + w - 1), vld1q_f32(s2 + w - 2)));
            v1 = vaddq_f32(v1, vaddq_f32(vld1q_f32(s1 + w + 3), vld1q_f32(s2 + w + 2)));
            vst1q_f32(acc + w, v0);
            vst1q_f32(acc + w + 4, v1);
        }
        for (; w + 4 <= W_in; w += 4) {
            float32x4_t v = vaddq_f32(vld1q_f32(acc + w), vld1q_f32(s0 + w));
            v = vaddq_f32(v, vaddq_f32(vld1q_f32(s1 + w - 1), vld1q_f32(s2 + w - 2)));
            vst1q_f32(acc + w, v);
        }
        for (; w < W_in; ++w) acc[w] += s0[w] + s1[w - 1] + s2[w - 2];
        acc[W_in]     += s1[W_in - 1] + s2[W_in - 2];
        acc[W_in + 1] += s2[W_in - 1];
    } else {
        acc[1] += s1[0];
        acc[2] += s2[0];
    }
    return;
#endif
    acc[0] += s0[0];
    if (W_in >= 2) {
        acc[1] += s0[1] + s1[0];
        for (int64_t w = 2; w < W_in; ++w) acc[w] += s0[w] + s1[w - 1] + s2[w - 2];
        acc[W_in]     += s1[W_in - 1] + s2[W_in - 2];
        acc[W_in + 1] += s2[W_in - 1];
    } else {
        acc[1] += s1[0];
        acc[2] += s2[0];
    }
}

#if defined(__aarch64__)
// Register-resident NEON fused 3-tap (kW == 3, sW == 1, dW == 1, pW == 0)
// row combiner for W_in == 4 * NVec (e.g. NVec = 4 -> W_in = 16, W_out = 18;
// NVec = 7 -> W_in = 28, W_out = 30).
// Hoisting the +1/+2 horizontal vextq_f32 shifts OUT of the (kd, kh) loop
// reduces shuffle instructions by 9x (3D) / 3x (2D) and replaces inner-loop
// shifted accumulations with 3 independent pure-vaddq_f32 chains.
template <int NVec>
static inline void deconv_store_k3_w4n_neon(
        float* __restrict__ out_row,
        const float32x4_t (&a0)[NVec],
        const float32x4_t (&a1)[NVec],
        const float32x4_t (&a2)[NVec],
        float bval) {
    constexpr int64_t W_in = NVec * 4;
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const bool has_bias = (bval != 0.0f);
    const float32x4_t vbias = has_bias ? vdupq_n_f32(bval) : zero;
    float32x4_t p_prev = zero;
    float32x4_t q_prev = zero;
    for (int i = 0; i < NVec; ++i) {
        const float32x4_t p = a1[i];
        const float32x4_t q = a2[i];
        float32x4_t v = vaddq_f32(a0[i], vextq_f32(p_prev, p, 3));
        v = vaddq_f32(v, vextq_f32(q_prev, q, 2));
        if (has_bias) v = vaddq_f32(v, vbias);
        vst1q_f32(out_row + i * 4, v);
        p_prev = p;
        q_prev = q;
    }
    const float32x2_t p_hi = vext_f32(vget_high_f32(p_prev), vdup_n_f32(0.0f), 1);
    float32x2_t tail = vadd_f32(vget_high_f32(q_prev), p_hi);
    if (has_bias) tail = vadd_f32(tail, vdup_n_f32(bval));
    vst1_f32(out_row + W_in, tail);
}

template <int NVec>
static void deconv_scatter_plane_k3_w4n_neon(
        const float* __restrict__ col_c, int64_t col_row_stride,
        float* __restrict__ out_c, float bval,
        int64_t H_in, int64_t kH, int64_t H_out) {
    constexpr int64_t W_in = NVec * 4;
    constexpr int64_t W_out = W_in + 2;
    const int64_t kh_step = 3 * col_row_stride;
    for (int64_t ho = 0; ho < H_out; ++ho) {
        const int64_t kh_beg = std::max<int64_t>(0, ho - (H_in - 1));
        const int64_t kh_end = std::min<int64_t>(kH, ho + 1);
        float* out_row = out_c + ho * W_out;
        if (kh_beg >= kh_end) {
            const float32x4_t vb = vdupq_n_f32(bval);
            for (int i = 0; i < NVec; ++i) vst1q_f32(out_row + i * 4, vb);
            vst1_f32(out_row + W_in, vdup_n_f32(bval));
            continue;
        }
        float32x4_t a0[NVec], a1[NVec], a2[NVec];
        {
            const float* base = col_c + kh_beg * kh_step + (ho - kh_beg) * W_in;
            const float* s1 = base + col_row_stride;
            const float* s2 = base + 2 * col_row_stride;
            for (int i = 0; i < NVec; ++i) {
                a0[i] = vld1q_f32(base + i * 4);
                a1[i] = vld1q_f32(s1 + i * 4);
                a2[i] = vld1q_f32(s2 + i * 4);
            }
        }
        for (int64_t kh = kh_beg + 1; kh < kh_end; ++kh) {
            const float* base = col_c + kh * kh_step + (ho - kh) * W_in;
            const float* s1 = base + col_row_stride;
            const float* s2 = base + 2 * col_row_stride;
            for (int i = 0; i < NVec; ++i) {
                a0[i] = vaddq_f32(a0[i], vld1q_f32(base + i * 4));
                a1[i] = vaddq_f32(a1[i], vld1q_f32(s1 + i * 4));
                a2[i] = vaddq_f32(a2[i], vld1q_f32(s2 + i * 4));
            }
        }
        deconv_store_k3_w4n_neon<NVec>(out_row, a0, a1, a2, bval);
    }
}

template <int NVec>
static void deconv_scatter_vol_k3_w4n_neon(
        const float* __restrict__ col_c, int64_t col_row_stride,
        float* __restrict__ out_c, float bval,
        int64_t D_in, int64_t H_in, int64_t kD, int64_t kH,
        int64_t D_out, int64_t H_out) {
    constexpr int64_t W_in = NVec * 4;
    constexpr int64_t W_out = W_in + 2;
    const int64_t in_hw = H_in * W_in;
    const int64_t out_hw = H_out * W_out;
    const int64_t kh_step = 3 * col_row_stride;
    const int64_t kd_step = kH * kh_step;
    const int64_t stride2 = 2 * col_row_stride;

    for (int64_t do_ = 0; do_ < D_out; ++do_) {
        const int64_t kd_beg = std::max<int64_t>(0, do_ - (D_in - 1));
        const int64_t kd_end = std::min<int64_t>(kD, do_ + 1);
        float* out_d = out_c + do_ * out_hw;
        const float* kd_ptrs[4];
        const int64_t n_kd = kd_end - kd_beg;
        if (n_kd > 0 && n_kd <= 4) {
            for (int64_t idx = 0; idx < n_kd; ++idx) {
                const int64_t kd = kd_beg + idx;
                kd_ptrs[idx] = col_c + kd * kd_step + (do_ - kd) * in_hw;
            }
            for (int64_t ho = 0; ho < H_out; ++ho) {
                const int64_t kh_beg = std::max<int64_t>(0, ho - (H_in - 1));
                const int64_t kh_end = std::min<int64_t>(kH, ho + 1);
                float* out_row = out_d + ho * W_out;
                if (kh_beg >= kh_end) {
                    const float32x4_t vb = vdupq_n_f32(bval);
                    for (int i = 0; i < NVec; ++i) vst1q_f32(out_row + i * 4, vb);
                    vst1_f32(out_row + W_in, vdup_n_f32(bval));
                    continue;
                }
                float32x4_t a0[NVec], a1[NVec], a2[NVec];
                bool first = true;
                for (int64_t idx = 0; idx < n_kd; ++idx) {
                    const float* d_base = kd_ptrs[idx];
                    for (int64_t kh = kh_beg; kh < kh_end; ++kh) {
                        const float* base = d_base + kh * kh_step + (ho - kh) * W_in;
                        const float* s1 = base + col_row_stride;
                        const float* s2 = base + stride2;
                        if (first) {
                            for (int i = 0; i < NVec; ++i) {
                                a0[i] = vld1q_f32(base + i * 4);
                                a1[i] = vld1q_f32(s1 + i * 4);
                                a2[i] = vld1q_f32(s2 + i * 4);
                            }
                            first = false;
                        } else {
                            for (int i = 0; i < NVec; ++i) {
                                a0[i] = vaddq_f32(a0[i], vld1q_f32(base + i * 4));
                                a1[i] = vaddq_f32(a1[i], vld1q_f32(s1 + i * 4));
                                a2[i] = vaddq_f32(a2[i], vld1q_f32(s2 + i * 4));
                            }
                        }
                    }
                }
                deconv_store_k3_w4n_neon<NVec>(out_row, a0, a1, a2, bval);
            }
        } else {
            for (int64_t ho = 0; ho < H_out; ++ho) {
                const int64_t kh_beg = std::max<int64_t>(0, ho - (H_in - 1));
                const int64_t kh_end = std::min<int64_t>(kH, ho + 1);
                float* out_row = out_d + ho * W_out;
                if (kd_beg >= kd_end || kh_beg >= kh_end) {
                    const float32x4_t vb = vdupq_n_f32(bval);
                    for (int i = 0; i < NVec; ++i) vst1q_f32(out_row + i * 4, vb);
                    vst1_f32(out_row + W_in, vdup_n_f32(bval));
                    continue;
                }
                float32x4_t a0[NVec], a1[NVec], a2[NVec];
                bool first = true;
                for (int64_t kd = kd_beg; kd < kd_end; ++kd) {
                    const float* d_base = col_c + kd * kd_step + (do_ - kd) * in_hw;
                    for (int64_t kh = kh_beg; kh < kh_end; ++kh) {
                        const float* base = d_base + kh * kh_step + (ho - kh) * W_in;
                        const float* s1 = base + col_row_stride;
                        const float* s2 = base + stride2;
                        if (first) {
                            for (int i = 0; i < NVec; ++i) {
                                a0[i] = vld1q_f32(base + i * 4);
                                a1[i] = vld1q_f32(s1 + i * 4);
                                a2[i] = vld1q_f32(s2 + i * 4);
                            }
                            first = false;
                        } else {
                            for (int i = 0; i < NVec; ++i) {
                                a0[i] = vaddq_f32(a0[i], vld1q_f32(base + i * 4));
                                a1[i] = vaddq_f32(a1[i], vld1q_f32(s1 + i * 4));
                                a2[i] = vaddq_f32(a2[i], vld1q_f32(s2 + i * 4));
                            }
                        }
                    }
                }
                deconv_store_k3_w4n_neon<NVec>(out_row, a0, a1, a2, bval);
            }
        }
    }
}
#endif

#if defined(USE_MKL) || defined(USE_BLAS)
// Pad column-buffer row stride by 16 floats (64B) whenever it is a multiple of
// 256 floats (1 KiB) so adjacent kernel planes do not alias in L1D cache sets.
static inline int64_t deconv_pad_col_ld(int64_t stride) {
    return (stride > 0 && (stride & 255) == 0) ? (stride + 16) : stride;
}
#endif

#if defined(USE_MKL) || defined(USE_BLAS)
// Acquire a float scratch buffer from thread-local storage up to 16 MiB
// (4M floats) using exact capacity (no 2x vector growth slack); larger
// transient requests fall back to a caller-scoped vector freed on return.
static inline float* acquire_deconv_tls_f32(std::vector<float>& tl,
                                            std::vector<float>& fallback,
                                            size_t count) {
    constexpr size_t kMaxRetainFloats = 4ull << 20; // 16 MiB
    if (count > kMaxRetainFloats) {
        fallback.resize(count);
        return fallback.data();
    }
    if (tl.size() < count) {
        tl.clear();
        tl.reserve(count);
        tl.resize(count);
    }
    return tl.data();
}
#endif

// Fast BLAS GEMM + SIMD col2im for Float32 conv_transpose2d.
// On ARM64 (where oneDNN has no USE_CBLAS/ACL and SVE128 brgemm pads small
// C_out < 16 or rejects stride > 1), OpenBLAS cblas_sgemm + parallel NEON
// col2im with L1-resident output planes beats oneDNN by ~1.5-3x.
static bool conv_transpose2d_blas_f32(
        const Tensor& input, const Tensor& weight, const Tensor& bias,
        int64_t sH, int64_t sW, int64_t pH, int64_t pW,
        int64_t dH, int64_t dW, int64_t groups, Tensor& out) {
#if !defined(USE_MKL) && !defined(USE_BLAS)
    (void)input; (void)weight; (void)bias; (void)sH; (void)sW;
    (void)pH; (void)pW; (void)dH; (void)dW; (void)groups; (void)out;
    return false;
#else
    const int64_t N = input.size(0);
    const int64_t C_in = input.size(1);
    const int64_t H_in = input.size(2);
    const int64_t W_in = input.size(3);
    const int64_t C_out_g = weight.size(1);
    const int64_t kH = weight.size(2);
    const int64_t kW = weight.size(3);
    const int64_t C_out = out.size(1);
    const int64_t H_out = out.size(2);
    const int64_t W_out = out.size(3);
    const int64_t C_in_g = C_in / groups;
    const int64_t in_spatial = H_in * W_in;
    const int64_t out_spatial = H_out * W_out;
    const int64_t k_spatial = kH * kW;
    const int64_t col_rows = C_out_g * k_spatial;
    if (N <= 0 || C_in_g <= 0 || C_out_g <= 0 || in_spatial <= 0 || out_spatial <= 0) {
        return false;
    }
    if (col_rows > (16LL << 20) / std::max<int64_t>(in_spatial, 1)) {
        return false;
    }
#ifndef USE_MKL
    if (col_rows > INT32_MAX || C_in_g > INT32_MAX || in_spatial > INT32_MAX) return false;
#endif

    const float* in_ptr = input.data_ptr<float>();
    const float* w_ptr = weight.data_ptr<float>();
    const float* b_ptr = (bias.defined() && bias.numel() > 0) ? bias.data_ptr<float>() : nullptr;
    float* out_ptr = out.data_ptr<float>();

    auto scatter_plane_2d = [&](const float* col_c, int64_t col_row_stride,
                                float* out_c, float bval) {
        // Output-row-major fused gather for stride-1, dilation-1, pad-0, kW==3:
        // accumulates all contributing (kh, kw) taps in an L1-hot stack row
        // and writes each output row exactly once (zero memset, zero RMW).
        if (sH == 1 && sW == 1 && dH == 1 && dW == 1 &&
            pH == 0 && pW == 0 && kW == 3 && W_out <= 128 &&
            H_out == H_in + kH - 1 && W_out == W_in + 2) {
#if defined(__aarch64__)
            if (W_in == 28) {
                deconv_scatter_plane_k3_w4n_neon<7>(col_c, col_row_stride, out_c, bval, H_in, kH, H_out);
                return;
            }
            if (W_in == 16) {
                deconv_scatter_plane_k3_w4n_neon<4>(col_c, col_row_stride, out_c, bval, H_in, kH, H_out);
                return;
            }
#endif
            alignas(64) float acc[128];
            for (int64_t ho = 0; ho < H_out; ++ho) {
                if (bval == 0.0f) {
                    std::memset(acc, 0, static_cast<size_t>(W_out) * sizeof(float));
                } else {
                    for (int64_t w = 0; w < W_out; ++w) acc[w] = bval;
                }
                const int64_t kh_beg = std::max<int64_t>(0, ho - (H_in - 1));
                const int64_t kh_end = std::min<int64_t>(kH, ho + 1);
                for (int64_t kh = kh_beg; kh < kh_end; ++kh) {
                    const int64_t hi = ho - kh;
                    const float* base = col_c + (kh * 3) * col_row_stride + hi * W_in;
                    deconv_acc_k3_row_f32(acc, base, base + col_row_stride,
                                          base + 2 * col_row_stride, W_in);
                }
                std::memcpy(out_c + ho * W_out, acc, static_cast<size_t>(W_out) * sizeof(float));
            }
            return;
        }
        if (bval == 0.0f) {
            std::memset(out_c, 0, static_cast<size_t>(out_spatial) * sizeof(float));
        } else {
            std::fill(out_c, out_c + out_spatial, bval);
        }
        const bool unit_w = (sW == 1 && dW == 1);
        for (int64_t kh = 0; kh < kH; ++kh) {
            const int64_t h_lo = pH - kh * dH;
            const int64_t h_beg = (h_lo <= 0) ? 0 : (h_lo + sH - 1) / sH;
            const int64_t h_hi = H_out + pH - kh * dH;
            const int64_t h_end = (h_hi <= 0) ? 0 : std::min<int64_t>(H_in, (h_hi + sH - 1) / sH);
            if (h_beg >= h_end) continue;
            for (int64_t kw = 0; kw < kW; ++kw) {
                const int64_t w_lo = pW - kw * dW;
                const int64_t w_beg = (w_lo <= 0) ? 0 : (w_lo + sW - 1) / sW;
                const int64_t w_hi = W_out + pW - kw * dW;
                const int64_t w_end = (w_hi <= 0) ? 0 : std::min<int64_t>(W_in, (w_hi + sW - 1) / sW);
                if (w_beg >= w_end) continue;
                const float* col_k = col_c + (kh * kW + kw) * col_row_stride;
                if (unit_w) {
                    const int64_t w_out_beg = w_beg + kw - pW;
                    const int64_t w_len = w_end - w_beg;
                    for (int64_t hi = h_beg; hi < h_end; ++hi) {
                        const int64_t ho = hi * sH + kh * dH - pH;
                        deconv_vec_add_f32(out_c + ho * W_out + w_out_beg,
                                           col_k + hi * W_in + w_beg, w_len);
                    }
                } else if (sW == 2) {
                    const int64_t w_off = kw * dW - pW;
                    for (int64_t hi = h_beg; hi < h_end; ++hi) {
                        const int64_t ho = hi * sH + kh * dH - pH;
                        deconv_vec_add_stride2_f32(out_c + ho * W_out, W_out,
                                                   col_k + hi * W_in, w_beg, w_end, w_off);
                    }
                } else {
                    for (int64_t hi = h_beg; hi < h_end; ++hi) {
                        const int64_t ho = hi * sH + kh * dH - pH;
                        float* dst_row = out_c + ho * W_out;
                        const float* src_row = col_k + hi * W_in;
                        for (int64_t wi = w_beg; wi < w_end; ++wi) {
                            dst_row[wi * sW + kw * dW - pW] += src_row[wi];
                        }
                    }
                }
            }
        }
    };

    thread_local std::vector<float> tl_col;
    thread_local std::vector<float> tl_in_pack;

    // For small per-image GEMMs with groups == 1 and N > 1 (e.g. [8,16,28,28]),
    // pack [N, C_in, H*W] -> [C_in, N*H*W] and run ONE multi-threaded GEMM,
    // then scatter all N * C_out output planes in parallel with L1-hot writes.
    const int64_t per_img_macs = col_rows * in_spatial * C_in_g;
    const bool batch_pack =
        (groups == 1 && N > 1 && per_img_macs < 4000000 &&
         N <= INT32_MAX / std::max<int64_t>(in_spatial, 1) &&
         col_rows <= (4LL << 20) / std::max<int64_t>(N * in_spatial, 1) &&
         C_in <= (4LL << 20) / std::max<int64_t>(N * in_spatial, 1));
    if (batch_pack) {
        const int64_t total_spatial = N * in_spatial;
        const int64_t col_ld = deconv_pad_col_ld(total_spatial);
        std::vector<float> in_pack_fallback;
        std::vector<float> col_fallback;
        float* in_packed = acquire_deconv_tls_f32(
            tl_in_pack, in_pack_fallback, static_cast<size_t>(C_in * total_spatial));
        float* col_buf = acquire_deconv_tls_f32(
            tl_col, col_fallback, static_cast<size_t>(col_rows * col_ld));
        const int64_t pack_total = C_in * N;
        const int64_t pack_grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(in_spatial, 1));
        parallel_for(0, pack_total, pack_grain, [&](int64_t b, int64_t e) {
            for (int64_t cn = b; cn < e; ++cn) {
                const int64_t c = cn / N;
                const int64_t n = cn % N;
                std::memcpy(in_packed + (c * N + n) * in_spatial,
                            in_ptr + (n * C_in + c) * in_spatial,
                            static_cast<size_t>(in_spatial) * sizeof(float));
            }
        });
        gemm_direct(true, false, col_rows, total_spatial, C_in,
                    1.0f, w_ptr, col_rows,
                    in_packed, total_spatial,
                    0.0f, col_buf, col_ld);
        const int64_t total_planes = N * C_out;
        const int64_t scatter_grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(out_spatial * k_spatial, 1));
        parallel_for(0, total_planes, scatter_grain, [&](int64_t b, int64_t e) {
            for (int64_t nc = b; nc < e; ++nc) {
                const int64_t n = nc / C_out;
                const int64_t c = nc % C_out;
                const float bval = b_ptr ? b_ptr[c] : 0.0f;
                const float* col_nc = col_buf + c * k_spatial * col_ld + n * in_spatial;
                float* out_nc = out_ptr + nc * out_spatial;
                scatter_plane_2d(col_nc, col_ld, out_nc, bval);
            }
        });
        return true;
    }

    const int64_t col_ld = deconv_pad_col_ld(in_spatial);
    std::vector<float> col_fallback;
    float* col_buf = acquire_deconv_tls_f32(
        tl_col, col_fallback, static_cast<size_t>(col_rows * col_ld));
    const int64_t scatter_grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(out_spatial * k_spatial, 1));
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t g = 0; g < groups; ++g) {
            const float* in_n_g = in_ptr + (n * C_in + g * C_in_g) * in_spatial;
            const float* w_g = w_ptr + g * C_in_g * col_rows;
            gemm_direct(true, false, col_rows, in_spatial, C_in_g,
                        1.0f, w_g, col_rows,
                        in_n_g, in_spatial,
                        0.0f, col_buf, col_ld);
            parallel_for(0, C_out_g, scatter_grain, [&](int64_t cb, int64_t ce) {
                for (int64_t co = cb; co < ce; ++co) {
                    const int64_t c = g * C_out_g + co;
                    const float bval = b_ptr ? b_ptr[c] : 0.0f;
                    scatter_plane_2d(col_buf + co * k_spatial * col_ld, col_ld,
                                     out_ptr + (n * C_out + c) * out_spatial, bval);
                }
            });
        }
    }
    return true;
#endif
}

// Fast BLAS GEMM + SIMD col2vol for Float32 conv_transpose3d.
static bool conv_transpose3d_blas_f32(
        const Tensor& input, const Tensor& weight, const Tensor& bias,
        int64_t sD, int64_t sH, int64_t sW,
        int64_t pD, int64_t pH, int64_t pW,
        int64_t dD, int64_t dH, int64_t dW,
        int64_t groups, Tensor& out) {
#if !defined(USE_MKL) && !defined(USE_BLAS)
    (void)input; (void)weight; (void)bias; (void)sD; (void)sH; (void)sW;
    (void)pD; (void)pH; (void)pW; (void)dD; (void)dH; (void)dW; (void)groups; (void)out;
    return false;
#else
    const int64_t N = input.size(0);
    const int64_t C_in = input.size(1);
    const int64_t D_in = input.size(2);
    const int64_t H_in = input.size(3);
    const int64_t W_in = input.size(4);
    const int64_t C_out_g = weight.size(1);
    const int64_t kD = weight.size(2);
    const int64_t kH = weight.size(3);
    const int64_t kW = weight.size(4);
    const int64_t C_out = out.size(1);
    const int64_t D_out = out.size(2);
    const int64_t H_out = out.size(3);
    const int64_t W_out = out.size(4);
    const int64_t C_in_g = C_in / groups;
    const int64_t in_vol = D_in * H_in * W_in;
    const int64_t out_vol = D_out * H_out * W_out;
    const int64_t k_vol = kD * kH * kW;
    const int64_t col_rows = C_out_g * k_vol;
    if (N <= 0 || C_in_g <= 0 || C_out_g <= 0 || in_vol <= 0 || out_vol <= 0) {
        return false;
    }
    if (col_rows > (16LL << 20) / std::max<int64_t>(in_vol, 1)) {
        return false;
    }
#ifndef USE_MKL
    if (col_rows > INT32_MAX || C_in_g > INT32_MAX || in_vol > INT32_MAX) return false;
#endif

    const float* in_ptr = input.data_ptr<float>();
    const float* w_ptr = weight.data_ptr<float>();
    const float* b_ptr = (bias.defined() && bias.numel() > 0) ? bias.data_ptr<float>() : nullptr;
    float* out_ptr = out.data_ptr<float>();

    auto scatter_vol_3d = [&](const float* col_c, int64_t col_row_stride,
                              float* out_c, float bval) {
        const int64_t in_hw = H_in * W_in;
        const int64_t out_hw = H_out * W_out;
        // Output-row-major fused gather for stride-1, dilation-1, pad-0, kW==3:
        // replaces 27 separate scatter passes (55 memory passes over out_c and
        // 100k+ row calls) with a single write pass via an L1-hot stack row.
        if (sD == 1 && sH == 1 && sW == 1 && dD == 1 && dH == 1 && dW == 1 &&
            pD == 0 && pH == 0 && pW == 0 && kW == 3 && W_out <= 128 &&
            D_out == D_in + kD - 1 && H_out == H_in + kH - 1 && W_out == W_in + 2) {
#if defined(__aarch64__)
            if (W_in == 16) {
                deconv_scatter_vol_k3_w4n_neon<4>(
                    col_c, col_row_stride, out_c, bval, D_in, H_in, kD, kH, D_out, H_out);
                return;
            }
            if (W_in == 8) {
                deconv_scatter_vol_k3_w4n_neon<2>(
                    col_c, col_row_stride, out_c, bval, D_in, H_in, kD, kH, D_out, H_out);
                return;
            }
#endif
            alignas(64) float acc[128];
            for (int64_t do_ = 0; do_ < D_out; ++do_) {
                const int64_t kd_beg = std::max<int64_t>(0, do_ - (D_in - 1));
                const int64_t kd_end = std::min<int64_t>(kD, do_ + 1);
                float* out_d = out_c + do_ * out_hw;
                for (int64_t ho = 0; ho < H_out; ++ho) {
                    if (bval == 0.0f) {
                        std::memset(acc, 0, static_cast<size_t>(W_out) * sizeof(float));
                    } else {
                        for (int64_t w = 0; w < W_out; ++w) acc[w] = bval;
                    }
                    const int64_t kh_beg = std::max<int64_t>(0, ho - (H_in - 1));
                    const int64_t kh_end = std::min<int64_t>(kH, ho + 1);
                    for (int64_t kd = kd_beg; kd < kd_end; ++kd) {
                        const int64_t di_off = (do_ - kd) * in_hw;
                        for (int64_t kh = kh_beg; kh < kh_end; ++kh) {
                            const int64_t hi = ho - kh;
                            const float* base = col_c + ((kd * kH + kh) * 3) * col_row_stride +
                                                di_off + hi * W_in;
                            deconv_acc_k3_row_f32(acc, base, base + col_row_stride,
                                                  base + 2 * col_row_stride, W_in);
                        }
                    }
                    std::memcpy(out_d + ho * W_out, acc, static_cast<size_t>(W_out) * sizeof(float));
                }
            }
            return;
        }
        if (bval == 0.0f) {
            std::memset(out_c, 0, static_cast<size_t>(out_vol) * sizeof(float));
        } else {
            std::fill(out_c, out_c + out_vol, bval);
        }
        const bool unit_w = (sW == 1 && dW == 1);
        for (int64_t kd = 0; kd < kD; ++kd) {
            const int64_t d_lo = pD - kd * dD;
            const int64_t d_beg = (d_lo <= 0) ? 0 : (d_lo + sD - 1) / sD;
            const int64_t d_hi = D_out + pD - kd * dD;
            const int64_t d_end = (d_hi <= 0) ? 0 : std::min<int64_t>(D_in, (d_hi + sD - 1) / sD);
            if (d_beg >= d_end) continue;
            for (int64_t kh = 0; kh < kH; ++kh) {
                const int64_t h_lo = pH - kh * dH;
                const int64_t h_beg = (h_lo <= 0) ? 0 : (h_lo + sH - 1) / sH;
                const int64_t h_hi = H_out + pH - kh * dH;
                const int64_t h_end = (h_hi <= 0) ? 0 : std::min<int64_t>(H_in, (h_hi + sH - 1) / sH);
                if (h_beg >= h_end) continue;
                for (int64_t kw = 0; kw < kW; ++kw) {
                    const int64_t w_lo = pW - kw * dW;
                    const int64_t w_beg = (w_lo <= 0) ? 0 : (w_lo + sW - 1) / sW;
                    const int64_t w_hi = W_out + pW - kw * dW;
                    const int64_t w_end = (w_hi <= 0) ? 0 : std::min<int64_t>(W_in, (w_hi + sW - 1) / sW);
                    if (w_beg >= w_end) continue;
                    const float* col_k = col_c + ((kd * kH + kh) * kW + kw) * col_row_stride;
                    if (unit_w) {
                        const int64_t w_out_beg = w_beg + kw - pW;
                        const int64_t w_len = w_end - w_beg;
                        for (int64_t di = d_beg; di < d_end; ++di) {
                            const int64_t d_out_off = (di * sD + kd * dD - pD) * out_hw;
                            const int64_t d_in_off = di * in_hw;
                            for (int64_t hi = h_beg; hi < h_end; ++hi) {
                                const int64_t ho = hi * sH + kh * dH - pH;
                                deconv_vec_add_f32(out_c + d_out_off + ho * W_out + w_out_beg,
                                                   col_k + d_in_off + hi * W_in + w_beg, w_len);
                            }
                        }
                    } else if (sW == 2) {
                        const int64_t w_off = kw * dW - pW;
                        for (int64_t di = d_beg; di < d_end; ++di) {
                            const int64_t d_out_off = (di * sD + kd * dD - pD) * out_hw;
                            const int64_t d_in_off = di * in_hw;
                            for (int64_t hi = h_beg; hi < h_end; ++hi) {
                                const int64_t ho = hi * sH + kh * dH - pH;
                                deconv_vec_add_stride2_f32(out_c + d_out_off + ho * W_out, W_out,
                                                           col_k + d_in_off + hi * W_in,
                                                           w_beg, w_end, w_off);
                            }
                        }
                    } else {
                        for (int64_t di = d_beg; di < d_end; ++di) {
                            const int64_t d_out_off = (di * sD + kd * dD - pD) * out_hw;
                            const int64_t d_in_off = di * in_hw;
                            for (int64_t hi = h_beg; hi < h_end; ++hi) {
                                const int64_t ho = hi * sH + kh * dH - pH;
                                float* dst_row = out_c + d_out_off + ho * W_out;
                                const float* src_row = col_k + d_in_off + hi * W_in;
                                for (int64_t wi = w_beg; wi < w_end; ++wi) {
                                    dst_row[wi * sW + kw * dW - pW] += src_row[wi];
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    thread_local std::vector<float> tl_col3d;
    thread_local std::vector<float> tl_in3d_pack;

    // Batch-pack [N, C_in, D*H*W] -> [C_in, N*D*H*W] ONLY for tiny per-image
    // volumes (in_vol < 1024) where batching is needed to saturate GEMM threads.
    // Larger volumes (e.g. [2,16,16,16,16] with in_vol=4096) already saturate
    // BLAS per image, so skipping batch_pack avoids the input pack copy and cuts
    // col_buf footprint in half; padding col_ld eliminates 16 KiB L1D cache-set
    // aliasing across the 27 kernel planes.
    const bool batch_pack =
        (groups == 1 && N > 1 && in_vol < 1024 &&
         N <= INT32_MAX / std::max<int64_t>(in_vol, 1) &&
         col_rows <= (8LL << 20) / std::max<int64_t>(N * in_vol, 1) &&
         C_in <= (4LL << 20) / std::max<int64_t>(N * in_vol, 1));
    if (batch_pack) {
        const int64_t total_vol = N * in_vol;
        const int64_t col_ld = deconv_pad_col_ld(total_vol);
        std::vector<float> in_pack_fallback;
        std::vector<float> col_fallback;
        float* in_packed = acquire_deconv_tls_f32(
            tl_in3d_pack, in_pack_fallback, static_cast<size_t>(C_in * total_vol));
        float* col_buf = acquire_deconv_tls_f32(
            tl_col3d, col_fallback, static_cast<size_t>(col_rows * col_ld));
        const int64_t pack_total = C_in * N;
        const int64_t pack_grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(in_vol, 1));
        parallel_for(0, pack_total, pack_grain, [&](int64_t b, int64_t e) {
            for (int64_t cn = b; cn < e; ++cn) {
                const int64_t c = cn / N;
                const int64_t n = cn % N;
                std::memcpy(in_packed + (c * N + n) * in_vol,
                            in_ptr + (n * C_in + c) * in_vol,
                            static_cast<size_t>(in_vol) * sizeof(float));
            }
        });
        gemm_direct(true, false, col_rows, total_vol, C_in,
                    1.0f, w_ptr, col_rows,
                    in_packed, total_vol,
                    0.0f, col_buf, col_ld);
        const int64_t total_vols = N * C_out;
        const int64_t scatter_grain = std::max<int64_t>(
            1, total_vols / std::max<int64_t>(1, 2 * get_num_threads()));
        parallel_for(0, total_vols, scatter_grain, [&](int64_t b, int64_t e) {
            for (int64_t nc = b; nc < e; ++nc) {
                const int64_t n = nc / C_out;
                const int64_t c = nc % C_out;
                const float bval = b_ptr ? b_ptr[c] : 0.0f;
                const float* col_nc = col_buf + c * k_vol * col_ld + n * in_vol;
                scatter_vol_3d(col_nc, col_ld, out_ptr + nc * out_vol, bval);
            }
        });
        return true;
    }

    const int64_t col_ld = deconv_pad_col_ld(in_vol);
    std::vector<float> col_fallback;
    float* col_buf = acquire_deconv_tls_f32(
        tl_col3d, col_fallback, static_cast<size_t>(col_rows * col_ld));
    const int64_t scatter_grain = std::max<int64_t>(
        1, C_out_g / std::max<int64_t>(1, 2 * get_num_threads()));
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t g = 0; g < groups; ++g) {
            const float* in_n_g = in_ptr + (n * C_in + g * C_in_g) * in_vol;
            const float* w_g = w_ptr + g * C_in_g * col_rows;
            gemm_direct(true, false, col_rows, in_vol, C_in_g,
                        1.0f, w_g, col_rows,
                        in_n_g, in_vol,
                        0.0f, col_buf, col_ld);
            parallel_for(0, C_out_g, scatter_grain, [&](int64_t cb, int64_t ce) {
                for (int64_t co = cb; co < ce; ++co) {
                    const int64_t c = g * C_out_g + co;
                    const float bval = b_ptr ? b_ptr[c] : 0.0f;
                    scatter_vol_3d(col_buf + co * k_vol * col_ld, col_ld,
                                   out_ptr + (n * C_out + c) * out_vol, bval);
                }
            });
        }
    }
    return true;
#endif
}

#ifdef USE_ONEDNN

struct CachedDeconvWeight {
    weak_intrusive_ptr<TensorImpl> owner;
    const void* data;
    uint32_t version;
    memory::desc source_md;
    memory::desc expected_md;
    Storage storage;
};

#endif // USE_ONEDNN
} // namespace

#ifdef USE_ONEDNN
static bool conv_transpose2d_onednn(const Tensor& input, const Tensor& weight, const Tensor& bias,
                                    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                                    const std::vector<int64_t>& output_padding, const std::vector<int64_t>& dilation,
                                    int64_t groups, Tensor& output) {
    if (!OneDNNContext::is_enabled()) return false;
    if (input.dtype() != DType::Float32) return false;

    try {
        auto& eng = OneDNNContext::get_engine();
        auto& s = OneDNNContext::get_stream();

        Tensor input_c = (input.unsafeGetTensorImpl()->has_onednn_md() ||
                          input.is_contiguous(MemoryFormat::ChannelsLast))
                             ? input : input.contiguous();
        Tensor weight_c = weight.contiguous();
        Tensor bias_c = (bias.defined() && bias.numel() > 0) ? bias.contiguous() : bias;

        const int64_t N = input_c.size(0), C_in = input_c.size(1);
        const int64_t H_in = input_c.size(2), W_in = input_c.size(3);
        const int64_t C_out = output.size(1);
        const int64_t H_out = output.size(2), W_out = output.size(3);
        const int64_t kH = weight_c.size(2), kW = weight_c.size(3);
        const int64_t C_out_g = weight_c.size(1), C_in_g = C_in / groups;

        ConvKey key;
        key.n = N; key.ic = C_in; key.ih = H_in; key.iw = W_in;
        key.oc = C_out; key.kh = kH; key.kw = kW;
        key.oh = H_out; key.ow = W_out;
        key.sh = stride[0]; key.sw = stride[1];
        key.ph_t = padding[0]; key.ph_b = padding[0] - output_padding[0];
        key.pw_l = padding[1]; key.pw_r = padding[1] - output_padding[1];
        key.dh = dilation[0]; key.dw = dilation[1];
        key.groups = groups;
        key.has_bias = (bias_c.defined() && bias_c.numel() > 0);
        key.fused_relu = false;
        key.type = 4; // Deconv forward

        struct CachedDeconv {
            deconvolution_forward::primitive_desc pd;
            deconvolution_forward prim;
            memory::desc expected_src_md;
            memory::desc expected_weights_md;
            memory::desc expected_dst_md;
            memory::desc expected_bias_md;
            memory::desc scratchpad_md;
            size_t scratchpad_bytes = 0;
            bool reject_slow = false;
            std::mutex reorder_mtx;
            std::vector<std::pair<memory::desc, reorder>> reorder_src_cache;
            std::vector<std::pair<memory::desc, reorder>> reorder_dst_cache;
        };
        static std::unordered_map<ConvKey, std::shared_ptr<CachedDeconv>> cache;
        static std::mutex mtx;

        std::shared_ptr<CachedDeconv> cached_entry;
        {
            std::lock_guard<std::mutex> lock(mtx);
            auto it = cache.find(key);
            if (it != cache.end()) cached_entry = it->second;
        }

        memory::dims src_dims = {N, C_in, H_in, W_in};
        memory::dims dst_dims = {N, C_out, H_out, W_out};
        memory::dims weights_dims, weight_strides;
        if (groups > 1) {
            weights_dims = {groups, C_out_g, C_in_g, kH, kW};
            weight_strides = {C_in_g * C_out_g * kH * kW, kH * kW,
                              C_out_g * kH * kW, kW, 1};
        } else {
            weights_dims = {C_out, C_in, kH, kW};
            weight_strides = {kH * kW, C_out * kH * kW, kW, 1};
        }

        if (!cached_entry) {
            auto src_md = memory::desc(src_dims, memory::data_type::f32, memory::format_tag::any);
            auto dst_md = memory::desc(dst_dims, memory::data_type::f32, memory::format_tag::any);
            auto weights_md = memory::desc(weights_dims, memory::data_type::f32, memory::format_tag::any);
            memory::desc bias_md;
            if (key.has_bias) {
                int64_t b_sz = (bias_c.dim() == 0) ? 1 : bias_c.size(0);
                bias_md = memory::desc({b_sz}, memory::data_type::f32, memory::format_tag::any);
            } else {
                bias_md = memory::desc();
            }

            memory::dims strides_dims = {stride[0], stride[1]};
            memory::dims dilates_dims = {dilation[0] - 1, dilation[1] - 1};
            memory::dims padding_l_dims = {padding[0], padding[1]};
            memory::dims padding_r_dims = {padding[0] - output_padding[0],
                                           padding[1] - output_padding[1]};

            primitive_attr attr;
            attr.set_scratchpad_mode(scratchpad_mode::user);
            auto deconv_pd = deconvolution_forward::primitive_desc(
                eng, prop_kind::forward_inference, algorithm::deconvolution_direct,
                src_md, weights_md, bias_md, dst_md,
                strides_dims, dilates_dims, padding_l_dims, padding_r_dims, attr);

            auto entry = std::make_shared<CachedDeconv>();
            entry->pd = std::move(deconv_pd);
#if defined(__aarch64__) && defined(USE_BLAS)
            const char* info = entry->pd.impl_info_str();
            if (info != nullptr &&
                (std::strstr(info, "ref") != nullptr || std::strstr(info, "gemm") != nullptr)) {
                entry->reject_slow = true;
            }
#endif
            if (!entry->reject_slow) {
                entry->prim = deconvolution_forward(entry->pd);
                entry->expected_src_md = entry->pd.src_desc();
                entry->expected_weights_md = entry->pd.weights_desc();
                entry->expected_dst_md = entry->pd.dst_desc();
                if (key.has_bias) entry->expected_bias_md = entry->pd.bias_desc();
                entry->scratchpad_md = entry->pd.scratchpad_desc();
                entry->scratchpad_bytes = entry->scratchpad_md.get_size();
            }
            {
                std::lock_guard<std::mutex> lock(mtx);
                auto [it, inserted] = cache.emplace(key, entry);
                cached_entry = it->second;
            }
        }
        if (cached_entry->reject_slow) return false;

        const auto& expected_src_md = cached_entry->expected_src_md;
        const auto& expected_weights_md = cached_entry->expected_weights_md;
        const auto& expected_dst_md = cached_entry->expected_dst_md;

        // 1. Input
        memory src_mem;
        Storage reordered_input_fallback;
        memory::desc user_src_md;
        if (input_c.unsafeGetTensorImpl()->has_onednn_md()) {
            user_src_md = *std::static_pointer_cast<memory::desc>(
                input_c.unsafeGetTensorImpl()->get_onednn_md());
        } else if (input_c.is_contiguous(MemoryFormat::ChannelsLast)) {
            user_src_md = memory::desc(src_dims, memory::data_type::f32, memory::format_tag::nhwc);
        } else {
            user_src_md = memory::desc(src_dims, memory::data_type::f32, memory::format_tag::nchw);
        }
        auto user_src_mem = memory(user_src_md, eng, input_c.data_ptr<float>());
        if (expected_src_md != user_src_md) {
            void* src_buf = conv_tl_src_buf(expected_src_md.get_size(),
                                            reordered_input_fallback,
                                            input_c.device().type());
            src_mem = memory(expected_src_md, eng, src_buf);
            reorder r_src;
            bool r_found = false;
            {
                std::lock_guard<std::mutex> rlock(cached_entry->reorder_mtx);
                for (const auto& item : cached_entry->reorder_src_cache) {
                    if (item.first == user_src_md) { r_src = item.second; r_found = true; break; }
                }
                if (!r_found) {
                    r_src = reorder(user_src_mem, src_mem);
                    cached_entry->reorder_src_cache.push_back({user_src_md, r_src});
                }
            }
            r_src.execute(s, user_src_mem, src_mem);
        } else {
            src_mem = user_src_mem;
        }

        // 2. Weights (transposed view -> blocked, cached per live TensorImpl)
        memory weights_mem;
        Storage reordered_weight_storage;
        auto user_weights_md = memory::desc(weights_dims, memory::data_type::f32, weight_strides);

        static std::unordered_map<const TensorImpl*, std::vector<CachedDeconvWeight>> weight_cache;
        static std::mutex weight_cache_mutex;
        const TensorImpl* weight_impl = weight.unsafeGetTensorImpl().get();
        const void* weight_data = weight_c.data_ptr<float>();
        const uint32_t weight_version = weight_impl->version();

        bool weight_hit = false;
        if (expected_weights_md == user_weights_md) {
            weights_mem = memory(user_weights_md, eng, weight_c.data_ptr<float>());
            weight_hit = true;
        } else {
            std::lock_guard<std::mutex> lock(weight_cache_mutex);
            auto it = weight_cache.find(weight_impl);
            if (it != weight_cache.end()) {
                auto& entries = it->second;
                entries.erase(std::remove_if(entries.begin(), entries.end(),
                                             [](const CachedDeconvWeight& c) { return c.owner.expired(); }),
                              entries.end());
                if (entries.empty()) {
                    weight_cache.erase(it);
                } else {
                    for (const auto& cached : entries) {
                        if (cached.owner.lock().get() == weight_impl &&
                            cached.data == weight_data && cached.version == weight_version &&
                            cached.source_md == user_weights_md &&
                            cached.expected_md == expected_weights_md) {
                            reordered_weight_storage = cached.storage;
                            weights_mem = memory(expected_weights_md, eng,
                                                 reordered_weight_storage.data());
                            weight_hit = true;
                            break;
                        }
                    }
                }
            }
        }
        if (!weight_hit) {
            auto user_mem = memory(user_weights_md, eng, weight_c.data_ptr<float>());
            reordered_weight_storage = Storage(expected_weights_md.get_size(),
                                               getAllocator(weight_c.device().type()));
            weights_mem = memory(expected_weights_md, eng, reordered_weight_storage.data());
            reorder(user_mem, weights_mem).execute(s, user_mem, weights_mem);
            std::lock_guard<std::mutex> lock(weight_cache_mutex);
            auto& entries = weight_cache[weight_impl];
            entries.erase(std::remove_if(entries.begin(), entries.end(),
                                         [&](const CachedDeconvWeight& cached) {
                                             return cached.owner.expired() ||
                                                    (cached.source_md == user_weights_md &&
                                                     cached.expected_md == expected_weights_md);
                                         }),
                          entries.end());
            entries.push_back({weight.unsafeGetTensorImpl(), weight_data, weight_version,
                               user_weights_md, expected_weights_md, reordered_weight_storage});
        }

        // 3. Output
        memory dst_mem;
        auto user_dst_md = memory::desc(
            dst_dims, memory::data_type::f32,
            output.is_contiguous(MemoryFormat::ChannelsLast)
                ? memory::format_tag::nhwc
                : memory::format_tag::nchw);
        const bool need_reorder_dst = (expected_dst_md != user_dst_md);
        Storage blocked_storage_fallback;
        if (need_reorder_dst) {
            void* dst_buf = conv_tl_dst_buf(expected_dst_md.get_size(),
                                            blocked_storage_fallback,
                                            output.device().type());
            dst_mem = memory(expected_dst_md, eng, dst_buf);
        } else {
            dst_mem = memory(expected_dst_md, eng, output.data_ptr<float>());
        }

        std::unordered_map<int, memory> args;
        args.emplace(DNNL_ARG_SRC, src_mem);
        args.emplace(DNNL_ARG_WEIGHTS, weights_mem);
        args.emplace(DNNL_ARG_DST, dst_mem);

        if (key.has_bias) {
            auto user_bias_md = memory::desc({bias_c.size(0)}, memory::data_type::f32, memory::format_tag::x);
            const auto& expected_bias_md = cached_entry->expected_bias_md;
            memory bias_mem;
            if (expected_bias_md != user_bias_md) {
                auto user_bias_mem = memory(user_bias_md, eng, bias_c.data_ptr<float>());
                bias_mem = memory(expected_bias_md, eng);
                reorder(user_bias_mem, bias_mem).execute(s, user_bias_mem, bias_mem);
            } else {
                bias_mem = memory(user_bias_md, eng, bias_c.data_ptr<float>());
            }
            args.emplace(DNNL_ARG_BIAS, bias_mem);
        }

        Storage scratch_fallback;
        if (cached_entry->scratchpad_bytes > 0) {
            void* sp_buf = conv_tl_scratch_buf(cached_entry->scratchpad_bytes,
                                               scratch_fallback,
                                               output.device().type());
            args.emplace(DNNL_ARG_SCRATCHPAD,
                         memory(cached_entry->scratchpad_md, eng, sp_buf));
        }

        cached_entry->prim.execute(s, args);

        if (need_reorder_dst) {
            auto user_dst_mem = memory(user_dst_md, eng, output.data_ptr<float>());
            reorder r_dst;
            bool r_found = false;
            {
                std::lock_guard<std::mutex> rlock(cached_entry->reorder_mtx);
                for (const auto& item : cached_entry->reorder_dst_cache) {
                    if (item.first == user_dst_md) { r_dst = item.second; r_found = true; break; }
                }
                if (!r_found) {
                    r_dst = reorder(dst_mem, user_dst_mem);
                    cached_entry->reorder_dst_cache.push_back({user_dst_md, r_dst});
                }
            }
            r_dst.execute(s, dst_mem, user_dst_mem);
        }

        s.wait();

        if (output.unsafeGetTensorImpl()->has_onednn_md()) {
            output.unsafeGetTensorImpl()->set_onednn_md(nullptr);
        }
        return true;
    } catch (dnnl::error& e) {
        if (std::getenv("TP_DBG_DECONV"))
            std::cerr << "[deconv2d] dnnl error: " << e.what() << " status=" << (int)e.status << std::endl;
        return false;
    } catch (...) {
        if (std::getenv("TP_DBG_DECONV"))
            std::cerr << "[deconv2d] unknown error" << std::endl;
        return false;
    }
}
#endif // USE_ONEDNN

#ifdef USE_ONEDNN
static bool conv_transpose3d_onednn(const Tensor& input, const Tensor& weight, const Tensor& bias,
                                    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                                    const std::vector<int64_t>& output_padding, const std::vector<int64_t>& dilation,
                                    int64_t groups, Tensor& output) {
    if (!OneDNNContext::is_enabled()) return false;
    if (input.dtype() != DType::Float32) return false;

    try {
        auto& eng = OneDNNContext::get_engine();
        auto& s = OneDNNContext::get_stream();

        Tensor input_c = input.unsafeGetTensorImpl()->has_onednn_md()
                             ? input : input.contiguous();
        Tensor weight_c = weight.contiguous();
        Tensor bias_c = (bias.defined() && bias.numel() > 0) ? bias.contiguous() : bias;

        const int64_t N = input_c.size(0), C_in = input_c.size(1);
        const int64_t D_in = input_c.size(2), H_in = input_c.size(3), W_in = input_c.size(4);
        const int64_t C_out = output.size(1);
        const int64_t D_out = output.size(2), H_out = output.size(3), W_out = output.size(4);
        const int64_t kD = weight_c.size(2), kH = weight_c.size(3), kW = weight_c.size(4);
        const int64_t C_out_g = weight_c.size(1), C_in_g = C_in / groups;

        ConvKey key;
        key.n = N; key.ic = C_in; key.ih = H_in; key.iw = W_in;
        key.oc = C_out; key.kh = kH; key.kw = kW;
        key.oh = H_out; key.ow = W_out;
        key.sh = stride[1]; key.sw = stride[2];
        key.ph_t = padding[1]; key.ph_b = padding[1] - output_padding[1];
        key.pw_l = padding[2]; key.pw_r = padding[2] - output_padding[2];
        key.dh = dilation[1]; key.dw = dilation[2];
        key.id = D_in; key.od = D_out; key.kd = kD;
        key.sd = stride[0]; key.pd_f = padding[0]; key.pd_k = padding[0] - output_padding[0];
        key.dd = dilation[0];
        key.groups = groups;
        key.has_bias = (bias_c.defined() && bias_c.numel() > 0);
        key.fused_relu = false;
        key.type = 5; // Deconv3d forward

        struct CachedDeconv3d {
            deconvolution_forward::primitive_desc pd;
            deconvolution_forward prim;
            memory::desc expected_src_md;
            memory::desc expected_weights_md;
            memory::desc expected_dst_md;
            memory::desc expected_bias_md;
            memory::desc scratchpad_md;
            size_t scratchpad_bytes = 0;
            bool reject_slow = false;
            std::mutex reorder_mtx;
            std::vector<std::pair<memory::desc, reorder>> reorder_src_cache;
            std::vector<std::pair<memory::desc, reorder>> reorder_dst_cache;
        };
        static std::unordered_map<ConvKey, std::shared_ptr<CachedDeconv3d>> cache;
        static std::mutex mtx;

        struct TlDeconv3dSlot {
            ConvKey key;
            std::shared_ptr<CachedDeconv3d> entry;
            memory::desc src_md;
            reorder r_src;
            bool has_r_src = false;
            memory::desc dst_md;
            reorder r_dst;
            bool has_r_dst = false;
        };
        thread_local TlDeconv3dSlot tl_deconv3d;

        std::shared_ptr<CachedDeconv3d> cached_entry;
        const bool tl_hit = (tl_deconv3d.entry && tl_deconv3d.key == key);
        if (tl_hit) {
            cached_entry = tl_deconv3d.entry;
        } else {
            std::lock_guard<std::mutex> lock(mtx);
            auto it = cache.find(key);
            if (it != cache.end()) cached_entry = it->second;
        }

        memory::dims src_dims = {N, C_in, D_in, H_in, W_in};
        memory::dims dst_dims = {N, C_out, D_out, H_out, W_out};
        memory::dims weights_dims, weight_strides;
        if (groups > 1) {
            weights_dims = {groups, C_out_g, C_in_g, kD, kH, kW};
            weight_strides = {C_in_g * C_out_g * kD * kH * kW, kD * kH * kW,
                              C_out_g * kD * kH * kW, kH * kW, kW, 1};
        } else {
            weights_dims = {C_out, C_in, kD, kH, kW};
            weight_strides = {kD * kH * kW, C_out * kD * kH * kW, kH * kW, kW, 1};
        }

        if (!cached_entry) {
            auto src_md = memory::desc(src_dims, memory::data_type::f32, memory::format_tag::any);
            auto dst_md = memory::desc(dst_dims, memory::data_type::f32, memory::format_tag::any);
            auto weights_md = memory::desc(weights_dims, memory::data_type::f32, memory::format_tag::any);
            memory::desc bias_md;
            if (key.has_bias) {
                int64_t b_sz = (bias_c.dim() == 0) ? 1 : bias_c.size(0);
                bias_md = memory::desc({b_sz}, memory::data_type::f32, memory::format_tag::any);
            } else {
                bias_md = memory::desc();
            }

            memory::dims strides_dims = {stride[0], stride[1], stride[2]};
            memory::dims dilates_dims = {dilation[0] - 1, dilation[1] - 1, dilation[2] - 1};
            memory::dims padding_l_dims = {padding[0], padding[1], padding[2]};
            memory::dims padding_r_dims = {padding[0] - output_padding[0],
                                           padding[1] - output_padding[1],
                                           padding[2] - output_padding[2]};

            primitive_attr attr;
            attr.set_scratchpad_mode(scratchpad_mode::user);
            auto deconv_pd = deconvolution_forward::primitive_desc(
                eng, prop_kind::forward_inference, algorithm::deconvolution_direct,
                src_md, weights_md, bias_md, dst_md,
                strides_dims, dilates_dims, padding_l_dims, padding_r_dims, attr);

            auto entry = std::make_shared<CachedDeconv3d>();
            entry->pd = std::move(deconv_pd);
#if defined(__aarch64__) && defined(USE_BLAS)
            const char* info = entry->pd.impl_info_str();
            if (info != nullptr &&
                (std::strstr(info, "ref") != nullptr || std::strstr(info, "gemm") != nullptr)) {
                entry->reject_slow = true;
            }
#endif
            if (!entry->reject_slow) {
                entry->prim = deconvolution_forward(entry->pd);
                entry->expected_src_md = entry->pd.src_desc();
                entry->expected_weights_md = entry->pd.weights_desc();
                entry->expected_dst_md = entry->pd.dst_desc();
                if (key.has_bias) entry->expected_bias_md = entry->pd.bias_desc();
                entry->scratchpad_md = entry->pd.scratchpad_desc();
                entry->scratchpad_bytes = entry->scratchpad_md.get_size();
            }
            {
                std::lock_guard<std::mutex> lock(mtx);
                auto [it, inserted] = cache.emplace(key, entry);
                cached_entry = it->second;
            }
        }
        if (!tl_hit) {
            tl_deconv3d.key = key;
            tl_deconv3d.entry = cached_entry;
            tl_deconv3d.has_r_src = false;
            tl_deconv3d.has_r_dst = false;
        }
        if (cached_entry->reject_slow) return false;

        const auto& expected_src_md = cached_entry->expected_src_md;
        const auto& expected_weights_md = cached_entry->expected_weights_md;
        const auto& expected_dst_md = cached_entry->expected_dst_md;

        // 1. Input
        memory src_mem;
        Storage reordered_input_fallback;
        memory::desc user_src_md;
        if (input_c.unsafeGetTensorImpl()->has_onednn_md()) {
            user_src_md = *std::static_pointer_cast<memory::desc>(
                input_c.unsafeGetTensorImpl()->get_onednn_md());
        } else {
            user_src_md = memory::desc(src_dims, memory::data_type::f32, memory::format_tag::ncdhw);
        }
        auto user_src_mem = memory(user_src_md, eng, input_c.data_ptr<float>());
        if (expected_src_md != user_src_md) {
            void* src_buf = conv_tl_src_buf(expected_src_md.get_size(),
                                            reordered_input_fallback,
                                            input_c.device().type());
            src_mem = memory(expected_src_md, eng, src_buf);
            reorder r_src;
            if (tl_deconv3d.has_r_src && tl_deconv3d.src_md == user_src_md) {
                r_src = tl_deconv3d.r_src;
            } else {
                bool r_found = false;
                {
                    std::lock_guard<std::mutex> rlock(cached_entry->reorder_mtx);
                    for (const auto& item : cached_entry->reorder_src_cache) {
                        if (item.first == user_src_md) { r_src = item.second; r_found = true; break; }
                    }
                    if (!r_found) {
                        r_src = reorder(user_src_mem, src_mem);
                        cached_entry->reorder_src_cache.push_back({user_src_md, r_src});
                    }
                }
                tl_deconv3d.src_md = user_src_md;
                tl_deconv3d.r_src = r_src;
                tl_deconv3d.has_r_src = true;
            }
            r_src.execute(s, user_src_mem, src_mem);
        } else {
            src_mem = user_src_mem;
        }

        // 2. Weights (transposed view -> blocked, cached per live TensorImpl with 1-entry TLS fast hit)
        memory weights_mem;
        Storage reordered_weight_storage;
        auto user_weights_md = memory::desc(weights_dims, memory::data_type::f32, weight_strides);

        static std::unordered_map<const TensorImpl*, std::vector<CachedDeconvWeight>> weight_cache;
        static std::mutex weight_cache_mutex;
        struct TlDeconv3dWeight {
            weak_intrusive_ptr<TensorImpl> owner;
            const TensorImpl* impl = nullptr;
            const void* data = nullptr;
            uint32_t version = 0;
            memory::desc source_md;
            memory::desc expected_md;
            Storage storage;
        };
        thread_local TlDeconv3dWeight tl_w3d;
        constexpr size_t kMaxTlWeightBytes = 4ull << 20;

        const TensorImpl* weight_impl = weight.unsafeGetTensorImpl().get();
        const void* weight_data = weight_c.data_ptr<float>();
        const uint32_t weight_version = weight_impl->version();

        bool weight_hit = false;
        if (expected_weights_md == user_weights_md) {
            weights_mem = memory(user_weights_md, eng, weight_c.data_ptr<float>());
            weight_hit = true;
        } else if (tl_w3d.impl == weight_impl && tl_w3d.data == weight_data &&
                   tl_w3d.version == weight_version && !tl_w3d.owner.expired() &&
                   tl_w3d.owner.lock().get() == weight_impl &&
                   tl_w3d.source_md == user_weights_md &&
                   tl_w3d.expected_md == expected_weights_md) {
            reordered_weight_storage = tl_w3d.storage;
            weights_mem = memory(expected_weights_md, eng, reordered_weight_storage.data());
            weight_hit = true;
        } else {
            std::lock_guard<std::mutex> lock(weight_cache_mutex);
            auto it = weight_cache.find(weight_impl);
            if (it != weight_cache.end()) {
                auto& entries = it->second;
                entries.erase(std::remove_if(entries.begin(), entries.end(),
                                             [](const CachedDeconvWeight& c) { return c.owner.expired(); }),
                              entries.end());
                if (entries.empty()) {
                    weight_cache.erase(it);
                } else {
                    for (const auto& cached : entries) {
                        if (cached.owner.lock().get() == weight_impl &&
                            cached.data == weight_data && cached.version == weight_version &&
                            cached.source_md == user_weights_md &&
                            cached.expected_md == expected_weights_md) {
                            reordered_weight_storage = cached.storage;
                            weights_mem = memory(expected_weights_md, eng,
                                                 reordered_weight_storage.data());
                            if (expected_weights_md.get_size() <= kMaxTlWeightBytes) {
                                tl_w3d = {weight.unsafeGetTensorImpl(), weight_impl, weight_data,
                                          weight_version, user_weights_md, expected_weights_md,
                                          reordered_weight_storage};
                            }
                            weight_hit = true;
                            break;
                        }
                    }
                }
            }
        }
        if (!weight_hit) {
            auto user_mem = memory(user_weights_md, eng, weight_c.data_ptr<float>());
            reordered_weight_storage = Storage(expected_weights_md.get_size(),
                                               getAllocator(weight_c.device().type()));
            weights_mem = memory(expected_weights_md, eng, reordered_weight_storage.data());
            reorder(user_mem, weights_mem).execute(s, user_mem, weights_mem);
            if (expected_weights_md.get_size() <= kMaxTlWeightBytes) {
                tl_w3d = {weight.unsafeGetTensorImpl(), weight_impl, weight_data,
                          weight_version, user_weights_md, expected_weights_md,
                          reordered_weight_storage};
            }
            std::lock_guard<std::mutex> lock(weight_cache_mutex);
            auto& entries = weight_cache[weight_impl];
            entries.erase(std::remove_if(entries.begin(), entries.end(),
                                         [&](const CachedDeconvWeight& cached) {
                                             return cached.owner.expired() ||
                                                    (cached.source_md == user_weights_md &&
                                                     cached.expected_md == expected_weights_md);
                                         }),
                          entries.end());
            entries.push_back({weight.unsafeGetTensorImpl(), weight_data, weight_version,
                               user_weights_md, expected_weights_md, reordered_weight_storage});
        }

        // 3. Output
        memory dst_mem;
        auto user_dst_md = memory::desc(dst_dims, memory::data_type::f32, memory::format_tag::ncdhw);
        const bool need_reorder_dst = (expected_dst_md != user_dst_md);
        Storage blocked_storage_fallback;
        if (need_reorder_dst) {
            void* dst_buf = conv_tl_dst_buf(expected_dst_md.get_size(),
                                            blocked_storage_fallback,
                                            output.device().type());
            dst_mem = memory(expected_dst_md, eng, dst_buf);
        } else {
            dst_mem = memory(expected_dst_md, eng, output.data_ptr<float>());
        }

        memory bias_mem;
        const memory* bias_arg_ptr = nullptr;
        if (key.has_bias) {
            auto user_bias_md = memory::desc({bias_c.size(0)}, memory::data_type::f32, memory::format_tag::x);
            const auto& expected_bias_md = cached_entry->expected_bias_md;
            if (expected_bias_md != user_bias_md) {
                auto user_bias_mem = memory(user_bias_md, eng, bias_c.data_ptr<float>());
                bias_mem = memory(expected_bias_md, eng);
                reorder(user_bias_mem, bias_mem).execute(s, user_bias_mem, bias_mem);
            } else {
                bias_mem = memory(user_bias_md, eng, bias_c.data_ptr<float>());
            }
            bias_arg_ptr = &bias_mem;
        }

        Storage scratch_fallback;
        memory scratch_mem;
        const memory* scratch_arg_ptr = nullptr;
        if (cached_entry->scratchpad_bytes > 0) {
            void* sp_buf = conv_tl_scratch_buf(cached_entry->scratchpad_bytes,
                                               scratch_fallback,
                                               output.device().type());
            scratch_mem = memory(cached_entry->scratchpad_md, eng, sp_buf);
            scratch_arg_ptr = &scratch_mem;
        }

        conv_onednn_exec(cached_entry->prim, s, src_mem, weights_mem, dst_mem,
                         bias_arg_ptr, scratch_arg_ptr);

        if (need_reorder_dst) {
            auto user_dst_mem = memory(user_dst_md, eng, output.data_ptr<float>());
            reorder r_dst;
            if (tl_deconv3d.has_r_dst && tl_deconv3d.dst_md == user_dst_md) {
                r_dst = tl_deconv3d.r_dst;
            } else {
                bool r_found = false;
                {
                    std::lock_guard<std::mutex> rlock(cached_entry->reorder_mtx);
                    for (const auto& item : cached_entry->reorder_dst_cache) {
                        if (item.first == user_dst_md) { r_dst = item.second; r_found = true; break; }
                    }
                    if (!r_found) {
                        r_dst = reorder(dst_mem, user_dst_mem);
                        cached_entry->reorder_dst_cache.push_back({user_dst_md, r_dst});
                    }
                }
                tl_deconv3d.dst_md = user_dst_md;
                tl_deconv3d.r_dst = r_dst;
                tl_deconv3d.has_r_dst = true;
            }
            r_dst.execute(s, dst_mem, user_dst_mem);
        }

        s.wait();

        if (output.unsafeGetTensorImpl()->has_onednn_md()) {
            output.unsafeGetTensorImpl()->set_onednn_md(nullptr);
        }
        return true;
    } catch (dnnl::error& e) {
        if (std::getenv("TP_DBG_DECONV"))
            std::cerr << "[deconv3d] dnnl error: " << e.what() << " status=" << (int)e.status << std::endl;
        return false;
    } catch (...) {
        if (std::getenv("TP_DBG_DECONV"))
            std::cerr << "[deconv3d] unknown error" << std::endl;
        return false;
    }
}
#endif // USE_ONEDNN

Tensor conv_transpose2d_cpu(const Tensor& input_arg, const Tensor& weight_arg, const Tensor& bias_arg, const std::vector<int64_t>& stride_arg, const std::vector<int64_t>& padding_arg, const std::vector<int64_t>& output_padding_arg, int64_t groups, const std::vector<int64_t>& dilation_arg) {
    // Input: (N, C_in, H_in, W_in)
    // Weight: (C_in, C_out/groups, kH, kW) - NOTE: Inverted compared to conv2d!
    // Output: (N, C_out, H_out, W_out)
    // A channels-last operand is consumed in its own layout and the result
    // adopts it when the deconvolution path claims the call; the kernels
    // below address activations as row-major and fall back to the canonical
    // layout instead.
    convolution::check_conv_shapes(input_arg, weight_arg, bias_arg, groups, true);
    const bool use_cl = conv2d_use_channels_last(input_arg, weight_arg);
    Tensor input = contiguous_in(input_arg, use_cl);
    const Tensor weight = weight_arg.contiguous();
    const Tensor bias = (bias_arg.defined() && bias_arg.numel() > 0 && !bias_arg.is_contiguous())
                            ? bias_arg.contiguous()
                            : bias_arg;
    if (conv_is_low_precision(input.dtype())) {
        return conv_transpose2d_cpu(input.to(DType::Float32), weight.to(DType::Float32),
                                    (bias.defined() && bias.numel() > 0) ? bias.to(DType::Float32) : bias,
                                    stride_arg, padding_arg, output_padding_arg, groups,
                                    dilation_arg).to(input.dtype());
    }
    if (input.dtype() == DType::Float64) {
        auto stride = expand_param(stride_arg, 2, "stride");
        auto padding = expand_param(padding_arg, 2, "padding");
        auto output_padding = expand_param(output_padding_arg, 2, "output_padding");
        auto dilation = expand_param(dilation_arg, 2, "dilation");
        return conv_transpose2d_naive(input, weight, bias, stride, padding, output_padding,
                                      groups, dilation);
    }

    int64_t N = input.size(0);
    int64_t C_in = input.size(1);
    int64_t H_in = input.size(2);
    int64_t W_in = input.size(3);
    
    int64_t C_in_weight = weight.size(0);
    int64_t C_out_group = weight.size(1);
    int64_t kH = weight.size(2);
    int64_t kW = weight.size(3);
    
    if (C_in != C_in_weight) TP_THROW(RuntimeError, "Input channels mismatch weight channels");
    int64_t C_out = C_out_group * groups;
    
    auto stride = expand_param(stride_arg, 2, "stride");
    auto padding = expand_param(padding_arg, 2, "padding");
    auto output_padding = expand_param(output_padding_arg, 2, "output_padding");
    auto dilation = expand_param(dilation_arg, 2, "dilation");
    
    int64_t sH = stride[0]; int64_t sW = stride[1];
    int64_t pH = padding[0]; int64_t pW = padding[1];
    int64_t opH = output_padding[0]; int64_t opW = output_padding[1];
    int64_t dH = dilation[0]; int64_t dW = dilation[1];
    
    int64_t H_out = (H_in - 1) * sH - 2 * pH + dH * (kH - 1) + opH + 1;
    int64_t W_out = (W_in - 1) * sW - 2 * pW + dW * (kW - 1) + opW + 1;
#if defined(__aarch64__) && defined(USE_BLAS)
    // On ARM64, OpenBLAS GEMM + parallel NEON col2im avoids oneDNN's
    // small-channel (C_out < 16) padding, NCHW<->NHWC reorders, and scalar
    // ref_gemm fallback on strided/dilated deconvolutions.
    if (input.dtype() == DType::Float32 && !use_cl &&
        !input.unsafeGetTensorImpl()->has_onednn_md() &&
        N > 0 && C_out > 0 && H_out > 0 && W_out > 0 &&
        (C_out_group < 16 || sH != 1 || sW != 1 || dH != 1 || dW != 1)) {
        Tensor out_blas = Tensor::empty({N, C_out, H_out, W_out}, input.dtype(), input.device());
        if (conv_transpose2d_blas_f32(input, weight, bias, sH, sW, pH, pW, dH, dW, groups, out_blas)) {
            return out_blas;
        }
    }
#endif
#ifdef USE_ONEDNN

    if (input.dtype() == DType::Float32) {
        const std::vector<int64_t> out_sizes{N, C_out, H_out, W_out};
        Tensor out_dnn = use_cl ? empty_channels_last(out_sizes, input.dtype(), input.device())
                                : Tensor::empty(out_sizes, input.dtype(), input.device());
        if (conv_transpose2d_onednn(input, weight, bias, stride, padding, output_padding,
                                    dilation, groups, out_dnn)) {
            return out_dnn;
        }
    }
#endif // USE_ONEDNN

    // The kernels below address activations as row-major; fall back to the
    // canonical layout for them.
    if (!input.is_contiguous()) {
        input = input.contiguous();
    }

    if (input.dtype() == DType::Float32 && N > 0 && C_out > 0 && H_out > 0 && W_out > 0) {
        Tensor out_blas = Tensor::empty({N, C_out, H_out, W_out}, input.dtype(), input.device());
        if (conv_transpose2d_blas_f32(input, weight, bias, sH, sW, pH, pW, dH, dW, groups, out_blas)) {
            return out_blas;
        }
    }

    Tensor out = Tensor::zeros({N, C_out, H_out, W_out}, input.dtype(), input.device()); // Initialize with zeros for accumulation
    
    if (input.dtype() == DType::Float32) {
        float* out_ptr = out.data_ptr<float>();
        const float* in_ptr = input.data_ptr<float>();
        const float* w_ptr = weight.data_ptr<float>();
        const float* b_ptr = (bias.defined() && bias.numel() > 0) ? bias.data_ptr<float>() : nullptr;
        
        // Add bias first
        if (b_ptr) {
            for (int64_t n = 0; n < N; ++n) {
                for (int64_t c = 0; c < C_out; ++c) {
                    float b = b_ptr[c];
                    for (int64_t h = 0; h < H_out; ++h) {
                        for (int64_t w = 0; w < W_out; ++w) {
                            out_ptr[((n * C_out + c) * H_out + h) * W_out + w] = b;
                        }
                    }
                }
            }
        }
        
        int64_t C_in_group_size = C_in / groups;
        
        // Transposed Conv Logic: Distribute input to output
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t g = 0; g < groups; ++g) {
                for (int64_t c_in_i = 0; c_in_i < C_in_group_size; ++c_in_i) {
                    int64_t c_in = g * C_in_group_size + c_in_i;
                    
                    for (int64_t h_in = 0; h_in < H_in; ++h_in) {
                        for (int64_t w_in = 0; w_in < W_in; ++w_in) {
                            
                            // Input value
                            int64_t in_idx = ((n * C_in + c_in) * H_in + h_in) * W_in + w_in;
                            float in_val = in_ptr[in_idx];
                            
                            for (int64_t c_out_i = 0; c_out_i < C_out_group; ++c_out_i) {
                                int64_t c_out = g * C_out_group + c_out_i;
                                
                                for (int64_t kh = 0; kh < kH; ++kh) {
                                    for (int64_t kw = 0; kw < kW; ++kw) {
                                        // Calculate output position
                                        // out_pos = in_pos * stride + kernel_pos * dilation - padding
                                        int64_t h_out_pos = h_in * sH + kh * dH - pH;
                                        int64_t w_out_pos = w_in * sW + kw * dW - pW;
                                        
                                        if (h_out_pos >= 0 && h_out_pos < H_out && w_out_pos >= 0 && w_out_pos < W_out) {
                                            // Weight: (c_in, c_out_group, kh, kw)
                                            int64_t w_idx = ((c_in * C_out_group + c_out_i) * kH + kh) * kW + kw;
                                            
                                            // Output Accumulate
                                            int64_t out_idx = ((n * C_out + c_out) * H_out + h_out_pos) * W_out + w_out_pos;
                                            out_ptr[out_idx] += in_val * w_ptr[w_idx];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
         TP_THROW(NotImplementedError, "conv_transpose2d only supports Float32");
    }
    
    return out;
}

Tensor conv_transpose3d_cpu(const Tensor& input_arg, const Tensor& weight_arg, const Tensor& bias_arg, const std::vector<int64_t>& stride_arg, const std::vector<int64_t>& padding_arg, const std::vector<int64_t>& output_padding_arg, int64_t groups, const std::vector<int64_t>& dilation_arg) {
    if (input_arg.dim() != 5 || weight_arg.dim() != 5) TP_THROW(RuntimeError, "conv_transpose3d: Expected 5D input and weight");
    convolution::check_conv_shapes(input_arg, weight_arg, bias_arg, groups, true);
    const Tensor input = input_arg.is_contiguous() ? input_arg : input_arg.contiguous();
    const Tensor weight = weight_arg.is_contiguous() ? weight_arg : weight_arg.contiguous();
    const Tensor bias = (bias_arg.defined() && bias_arg.numel() > 0 && !bias_arg.is_contiguous())
                            ? bias_arg.contiguous()
                            : bias_arg;

    if (conv_is_low_precision(input.dtype())) {
        return conv_transpose3d_cpu(input.to(DType::Float32), weight.to(DType::Float32),
                                    (bias.defined() && bias.numel() > 0) ? bias.to(DType::Float32) : bias,
                                    stride_arg, padding_arg, output_padding_arg, groups,
                                    dilation_arg).to(input.dtype());
    }
    if (input.dtype() == DType::Float64) {
        auto stride = expand_param(stride_arg, 3, "stride");
        auto padding = expand_param(padding_arg, 3, "padding");
        auto output_padding = expand_param(output_padding_arg, 3, "output_padding");
        auto dilation = expand_param(dilation_arg, 3, "dilation");
        return conv_transpose3d_naive(input, weight, bias, stride, padding, output_padding,
                                      groups, dilation);
    }

    int64_t N = input.size(0);
    int64_t C_in = input.size(1);
    int64_t D_in = input.size(2);
    int64_t H_in = input.size(3);
    int64_t W_in = input.size(4);

    int64_t C_in_weight = weight.size(0);
    int64_t C_out_group = weight.size(1);
    int64_t kD = weight.size(2);
    int64_t kH = weight.size(3);
    int64_t kW = weight.size(4);

    if (C_in != C_in_weight) TP_THROW(RuntimeError, "Input channels mismatch weight channels");
    int64_t C_out = C_out_group * groups;

    auto stride = expand_param(stride_arg, 3, "stride");
    auto padding = expand_param(padding_arg, 3, "padding");
    auto output_padding = expand_param(output_padding_arg, 3, "output_padding");
    auto dilation = expand_param(dilation_arg, 3, "dilation");

    int64_t sD = stride[0]; int64_t sH = stride[1]; int64_t sW = stride[2];
    int64_t pD = padding[0]; int64_t pH = padding[1]; int64_t pW = padding[2];
    int64_t opD = output_padding[0]; int64_t opH = output_padding[1]; int64_t opW = output_padding[2];
    int64_t dD = dilation[0]; int64_t dH = dilation[1]; int64_t dW = dilation[2];

    int64_t D_out = (D_in - 1) * sD - 2 * pD + dD * (kD - 1) + opD + 1;
    int64_t H_out = (H_in - 1) * sH - 2 * pH + dH * (kH - 1) + opH + 1;
    int64_t W_out = (W_in - 1) * sW - 2 * pW + dW * (kW - 1) + opW + 1;
#if defined(__aarch64__) && defined(USE_BLAS)
    // On ARM64, OpenBLAS GEMM + parallel NEON col2vol outperforms oneDNN's
    // 3D deconvolution (which lacks USE_CBLAS/ACL and pays NCDHW<->NDHWC
    // reorders or scalar ref_gemm fallback).
    if (input.dtype() == DType::Float32 && !input.unsafeGetTensorImpl()->has_onednn_md() &&
        N > 0 && C_out > 0 && D_out > 0 && H_out > 0 && W_out > 0) {
        Tensor out_blas = Tensor::empty({N, C_out, D_out, H_out, W_out}, input.dtype(), input.device());
        if (conv_transpose3d_blas_f32(input, weight, bias, sD, sH, sW, pD, pH, pW, dD, dH, dW, groups, out_blas)) {
            return out_blas;
        }
    }
#endif
#ifdef USE_ONEDNN
    if (input.dtype() == DType::Float32) {
        Tensor out_dnn = Tensor::empty({N, C_out, D_out, H_out, W_out}, input.dtype(), input.device());
        if (conv_transpose3d_onednn(input, weight, bias, stride, padding, output_padding,
                                    dilation, groups, out_dnn)) {
            return out_dnn;
        }
    }
#endif // USE_ONEDNN

    if (input.dtype() == DType::Float32 && N > 0 && C_out > 0 && D_out > 0 && H_out > 0 && W_out > 0) {
        Tensor out_blas = Tensor::empty({N, C_out, D_out, H_out, W_out}, input.dtype(), input.device());
        if (conv_transpose3d_blas_f32(input, weight, bias, sD, sH, sW, pD, pH, pW, dD, dH, dW, groups, out_blas)) {
            return out_blas;
        }
    }

    Tensor out = Tensor::zeros({N, C_out, D_out, H_out, W_out}, input.dtype(), input.device());

    if (input.dtype() == DType::Float32) {
        float* out_ptr = out.data_ptr<float>();
        const float* in_ptr = input.data_ptr<float>();
        const float* w_ptr = weight.data_ptr<float>();
        const float* b_ptr = (bias.defined() && bias.numel() > 0) ? bias.data_ptr<float>() : nullptr;

        if (b_ptr) {
            for (int64_t n = 0; n < N; ++n) {
                for (int64_t c = 0; c < C_out; ++c) {
                    float b = b_ptr[c];
                    for (int64_t d = 0; d < D_out; ++d) {
                        for (int64_t h = 0; h < H_out; ++h) {
                            for (int64_t w = 0; w < W_out; ++w) {
                                out_ptr[(((n * C_out + c) * D_out + d) * H_out + h) * W_out + w] = b;
                            }
                        }
                    }
                }
            }
        }

        int64_t C_in_group_size = C_in / groups;

        for (int64_t n = 0; n < N; ++n) {
            for (int64_t g = 0; g < groups; ++g) {
                for (int64_t c_in_i = 0; c_in_i < C_in_group_size; ++c_in_i) {
                    int64_t c_in = g * C_in_group_size + c_in_i;
                    
                    for (int64_t d_in = 0; d_in < D_in; ++d_in) {
                        for (int64_t h_in = 0; h_in < H_in; ++h_in) {
                            for (int64_t w_in = 0; w_in < W_in; ++w_in) {
                                
                                int64_t in_idx = (((n * C_in + c_in) * D_in + d_in) * H_in + h_in) * W_in + w_in;
                                float in_val = in_ptr[in_idx];
                                
                                for (int64_t c_out_i = 0; c_out_i < C_out_group; ++c_out_i) {
                                    int64_t c_out = g * C_out_group + c_out_i;
                                    
                                    for (int64_t kd = 0; kd < kD; ++kd) {
                                        for (int64_t kh = 0; kh < kH; ++kh) {
                                            for (int64_t kw = 0; kw < kW; ++kw) {
                                                
                                                int64_t d_out_pos = d_in * sD + kd * dD - pD;
                                                int64_t h_out_pos = h_in * sH + kh * dH - pH;
                                                int64_t w_out_pos = w_in * sW + kw * dW - pW;
                                                
                                                if (d_out_pos >= 0 && d_out_pos < D_out &&
                                                    h_out_pos >= 0 && h_out_pos < H_out &&
                                                    w_out_pos >= 0 && w_out_pos < W_out) {
                                                    
                                                    int64_t w_idx = ((((c_in * C_out_group + c_out_i) * kD + kd) * kH + kh) * kW + kw);
                                                    
                                                    int64_t out_idx = (((n * C_out + c_out) * D_out + d_out_pos) * H_out + h_out_pos) * W_out + w_out_pos;
                                                    out_ptr[out_idx] += in_val * w_ptr[w_idx];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        TP_THROW(NotImplementedError, "conv_transpose3d only supports Float32");
    }
    return out;
}

// conv2d_grad_input implementation (using col2im)
// Validate the operand shapes of a conv2d backward call before any parallel
// section: a mismatch discovered inside an OpenMP region would unwind through
// the structured block, which terminates the process instead of reporting.
// extra_output_h/w widen the accepted grad_output extent in both directions
// for callers whose spatial sizes come from a transposed convolution with
// output padding; the kernels derive every loop bound from the actual
// grad_output extent, so anything inside the window computes correctly.
static void check_conv2d_backward_shapes(
        const Tensor& grad_output, const Tensor& input, const Tensor& weight,
        const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
        const std::vector<int64_t>& dilation, int64_t groups,
        int64_t extra_output_h = 0, int64_t extra_output_w = 0) {
    if (input.dim() != 4 || weight.dim() != 4 || grad_output.dim() != 4) {
        TP_THROW(RuntimeError, "conv2d backward: expected 4D grad_output, input and weight");
    }
    const int64_t N = input.size(0);
    const int64_t C_in = input.size(1);
    const int64_t C_out = weight.size(0);
    const int64_t C_in_group = weight.size(1);
    if (C_in % groups != 0) {
        TP_THROW(RuntimeError, "in_channels must be divisible by groups");
    }
    if (C_out % groups != 0) {
        TP_THROW(RuntimeError, "out_channels must be divisible by groups");
    }
    if (C_in / groups != C_in_group) {
        TP_THROW(RuntimeError, "Weight shape mismatch: expected " + std::to_string(C_in / groups) +
                 " input channels per group, got " + std::to_string(C_in_group));
    }
    if (grad_output.size(0) != N) {
        TP_THROW(RuntimeError, "grad_output batch size (" + std::to_string(grad_output.size(0)) +
                 ") must match input batch size (" + std::to_string(N) + ")");
    }
    if (grad_output.size(1) != C_out) {
        TP_THROW(RuntimeError, "grad_output channels (" + std::to_string(grad_output.size(1)) +
                 ") must match weight out_channels (" + std::to_string(C_out) + ")");
    }
    const int64_t H_in = input.size(2);
    const int64_t W_in = input.size(3);
    const int64_t kH = weight.size(2);
    const int64_t kW = weight.size(3);
    const int64_t H_out =
        (H_in + 2 * padding[0] - dilation[0] * (kH - 1) - 1) / stride[0] + 1;
    const int64_t W_out =
        (W_in + 2 * padding[1] - dilation[1] * (kW - 1) - 1) / stride[1] + 1;
    if (grad_output.size(2) < H_out - extra_output_h ||
        grad_output.size(2) > H_out + extra_output_h) {
        TP_THROW(RuntimeError, "grad_output height (" + std::to_string(grad_output.size(2)) +
                 ") must match the expected output height (" + std::to_string(H_out) +
                 (extra_output_h ? " +/- " + std::to_string(extra_output_h) : "") + ")");
    }
    if (grad_output.size(3) < W_out - extra_output_w ||
        grad_output.size(3) > W_out + extra_output_w) {
        TP_THROW(RuntimeError, "grad_output width (" + std::to_string(grad_output.size(3)) +
                 ") must match the expected output width (" + std::to_string(W_out) +
                 (extra_output_w ? " +/- " + std::to_string(extra_output_w) : "") + ")");
    }
}

Tensor conv2d_grad_input_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight, const std::vector<int64_t>& stride_arg, const std::vector<int64_t>& padding_arg, const std::vector<int64_t>& dilation_arg, int64_t groups) {
    // grad_output: (N, C_out, H_out, W_out)
    // weight: (C_out, C_in_group, kH, kW)
    // input: Used only for shape (N, C_in, H_in, W_in)
    if (conv_is_low_precision(grad_output.dtype())) {
        return conv2d_grad_input_cpu(grad_output.to(DType::Float32), input.to(DType::Float32),
                                     weight.to(DType::Float32),
                                     stride_arg, padding_arg, dilation_arg, groups).to(grad_output.dtype());
    }
    if (grad_output.dtype() == DType::Float64) {
        auto stride = expand_param(stride_arg, 2, "stride");
        auto padding = expand_param(padding_arg, 2, "padding");
        auto dilation = expand_param(dilation_arg, 2, "dilation");
        return slow_conv2d_grad_input(grad_output, input, weight, stride, padding, dilation, groups);
    }

    int64_t N = input.size(0);
    int64_t C_in = input.size(1);
    int64_t H_in = input.size(2);
    int64_t W_in = input.size(3);
    
    int64_t C_out = weight.size(0);
    int64_t C_in_group = weight.size(1);
    int64_t kH = weight.size(2);
    int64_t kW = weight.size(3);
    
    auto stride = expand_param(stride_arg, 2, "stride");
    auto padding = expand_param(padding_arg, 2, "padding");
    auto dilation = expand_param(dilation_arg, 2, "dilation");

    int64_t sH = stride[0]; int64_t sW = stride[1];
    int64_t pH = padding[0]; int64_t pW = padding[1];
    int64_t dH = dilation[0]; int64_t dW = dilation[1];

    check_conv2d_backward_shapes(grad_output, input, weight, stride, padding, dilation, groups);

    int64_t H_out = grad_output.size(2);
    int64_t W_out = grad_output.size(3);

    // Grad buffers follow the activation layout the forward chain produced,
    // so the gradient keeps flowing without a repack at this boundary.  Every
    // kernel tried first writes the whole buffer, so it is handed over as
    // allocated; only the column fallback at the end adds into it, and that
    // one clears it before it starts.
    const bool use_cl = conv2d_use_channels_last(input, weight);
    Tensor grad_input = use_cl
        ? empty_channels_last({N, C_in, H_in, W_in}, input.dtype(), input.device())
        : Tensor::empty({N, C_in, H_in, W_in}, input.dtype(), input.device());

    Tensor grad_output_contig = contiguous_in(grad_output, use_cl);

    // Optimization: 1x1 NCHW MatMul (User Request: MatMul Algorithm)
    bool is_1x1_s1 = (groups == 1 && kH == 1 && kW == 1 && sH == 1 && sW == 1 &&
                      dH == 1 && dW == 1 && pH == 0 && pW == 0);

    if (is_1x1_s1 && input.is_contiguous() && weight.is_contiguous() &&
        grad_output_contig.is_contiguous() && grad_input.is_contiguous() &&
        input.dtype() == DType::Float32 && !input.unsafeGetTensorImpl()->has_onednn_md()) {
         
         // GradInput = Weight^T * GradOutput
         // Weight: (C_out, C_in)
         // GradOutput: (N, C_out, Pixels)
         // GradInput: (N, C_in, Pixels)
         // Per batch item:
         // GI_n = W^T * GO_n
         // M = C_in, N = Pixels, K = C_out
         
         const float* w_ptr = weight.data_ptr<float>();
         const float* go_ptr = grad_output_contig.data_ptr<float>();
         float* gi_ptr = grad_input.data_ptr<float>();
         
         int64_t M = C_in;
         int64_t K = C_out;
         int64_t N_pixels = H_in * W_in;
         
#ifdef _OPENMP
#pragma omp parallel for
#endif
         for (int64_t n = 0; n < N; ++n) {
             const float* go_n = go_ptr + n * C_out * N_pixels;
             float* gi_n = gi_ptr + n * C_in * N_pixels;
             
             gemm_direct(true, false, M, N_pixels, K,
                         1.0f, w_ptr, C_in, // lda = C_in (since A is C_out x C_in)
                         go_n, N_pixels,    // ldb = N_pixels
                         0.0f, gi_n, N_pixels); // ldc = N_pixels
         }
         return grad_input;
    }

    if (!use_cl && !input.unsafeGetTensorImpl()->has_onednn_md() &&
        input.dtype() == DType::Float32 && groups > 1 &&
        groups == C_in && C_out == C_in) {
        Tensor weight_c = weight.is_contiguous() ? weight : weight.contiguous();
        depthwise_conv2d_grad_input_f32(
            grad_output_contig.data_ptr<float>(), weight_c.data_ptr<float>(),
            grad_input.data_ptr<float>(), N, C_in, H_in, W_in,
            kH, kW, H_out, W_out, sH, sW, pH, pW, dH, dW);
        return grad_input;
    }

    #ifdef USE_ONEDNN
    if (conv2d_grad_input_onednn(grad_output_contig, input, weight, stride, pH, pH, pW, pW, dilation, groups, grad_input)) {
        return grad_input;
    }
    if (conv2d_grad_input_nhwc(grad_output_contig, input, weight, stride, pH, pH, pW, pW, dilation, groups, grad_input)) {
        return grad_input;
    }
    #endif

    // The col2im fallback addresses the grad buffer as row-major and adds
    // each column into it, so it starts from a cleared buffer.
    if (!grad_output_contig.is_contiguous()) {
        grad_output_contig = grad_output_contig.contiguous();
    }
    grad_input = Tensor::zeros({N, C_in, H_in, W_in}, input.dtype(), input.device());

    if (input.dtype() == DType::Float32) {
        int64_t C_out_group = C_out / groups;
        int64_t col_size = C_in_group * kH * kW;
        int64_t out_spatial = H_out * W_out;
        
        Tensor weight_contig = weight.is_contiguous() ? weight : weight.contiguous();
        Tensor weight_reshaped = weight_contig.reshape({groups, C_out_group, col_size});
        
        #pragma omp parallel
        {
            // Allocate per-thread buffer
            Tensor grad_col = Tensor::empty({col_size, out_spatial}, input.dtype(), input.device());
            
            #pragma omp for
            for (int64_t idx = 0; idx < N * groups; ++idx) {
                int64_t n = idx / groups;
                int64_t g = idx % groups;

                // grad_col = weight_g^T * grad_output_g
                
                Tensor w_g = weight_reshaped.select(0, g); // (C_out_group, col_size)
                
                // Use contig version for slicing to avoid overhead? 
                // slice creates view. copy if needed.
                Tensor grad_out_g = grad_output_contig.slice(1, g * C_out_group, (g + 1) * C_out_group);
                grad_out_g = grad_out_g.select(0, n).reshape({C_out_group, out_spatial});
                
                // Check contiguous for gemm
                if (!grad_out_g.is_contiguous()) {
                    grad_out_g = grad_out_g.contiguous();
                }

                gemm_direct(true, false, col_size, out_spatial, C_out_group,
                            1.0f, w_g.data_ptr<float>(), col_size, // lda = col_size (RowMajor)
                            grad_out_g.data_ptr<float>(), out_spatial, // ldb = out_spatial
                            0.0f, grad_col.data_ptr<float>(), out_spatial);
                
                // col2im
                col2im<float>(grad_col.data_ptr<float>(),
                              C_in_group, H_in, W_in, kH, kW, pH, pW, sH, sW, dH, dW,
                              grad_input.data_ptr<float>() + (n * C_in + g * C_in_group) * H_in * W_in);
            }
        }
    } else {
        TP_THROW(NotImplementedError, "conv2d_grad_input only supports Float32");
    }
    
    return grad_input;
}

static Tensor conv2d_grad_weight_cpu_impl(const Tensor& grad_output, const Tensor& input, const Tensor& weight, const std::vector<int64_t>& stride_arg, const std::vector<int64_t>& padding_arg, const std::vector<int64_t>& dilation_arg, int64_t groups, int64_t extra_output_h, int64_t extra_output_w) {
    if (conv_is_low_precision(grad_output.dtype())) {
        return conv2d_grad_weight_cpu_impl(grad_output.to(DType::Float32), input.to(DType::Float32),
                                      weight.to(DType::Float32),
                                      stride_arg, padding_arg, dilation_arg, groups,
                                      extra_output_h, extra_output_w).to(grad_output.dtype());
    }
    if (grad_output.dtype() == DType::Float64) {
        auto stride = expand_param(stride_arg, 2, "stride");
        auto padding = expand_param(padding_arg, 2, "padding");
        auto dilation = expand_param(dilation_arg, 2, "dilation");
        return slow_conv2d_grad_weight(grad_output, input, weight, stride, padding, dilation, groups);
    }
    // Feed the backward kernels in the activation layout the forward chain
    // produced; already-matching buffers pass through without a copy.
    const bool use_cl = conv2d_use_channels_last(input, weight);
    Tensor grad_output_contig = contiguous_in(grad_output, use_cl);
    Tensor input_contig = contiguous_in(input, use_cl);
    
    int64_t N = input_contig.size(0);
    int64_t C_in = input_contig.size(1);
    int64_t H_in = input_contig.size(2);
    int64_t W_in = input_contig.size(3);
    
    int64_t C_out = weight.size(0); 
    int64_t C_in_group = weight.size(1);
    int64_t kH = weight.size(2);
    int64_t kW = weight.size(3);
    
    auto stride = expand_param(stride_arg, 2, "stride");
    auto padding = expand_param(padding_arg, 2, "padding");
    auto dilation = expand_param(dilation_arg, 2, "dilation");

    int64_t sH = stride[0]; int64_t sW = stride[1];
    int64_t pH = padding[0]; int64_t pW = padding[1];
    int64_t dH = dilation[0]; int64_t dW = dilation[1];

    check_conv2d_backward_shapes(grad_output, input, weight, stride, padding, dilation, groups,
                                 extra_output_h, extra_output_w);

    int64_t H_out = grad_output_contig.size(2);
    int64_t W_out = grad_output_contig.size(3);

    // The grad buffer follows the activation layout so parameter grads land
    // in the same layout the forward chain keeps its weights in.
    Tensor grad_weight = use_cl
        ? zeros_channels_last(static_cast<std::vector<int64_t>>(weight.shape()), weight.dtype(), weight.device())
        : Tensor::zeros(static_cast<std::vector<int64_t>>(weight.shape()), weight.dtype(), weight.device());

    // Optimization: 1x1 NCHW MatMul (User Request: MatMul Algorithm)
    bool is_1x1_s1 = (groups == 1 && kH == 1 && kW == 1 && sH == 1 && sW == 1 &&
                      dH == 1 && dW == 1 && pH == 0 && pW == 0);

    if (is_1x1_s1 && input_contig.is_contiguous() && weight.is_contiguous() &&
        grad_output_contig.is_contiguous() && grad_weight.is_contiguous() &&
        input_contig.dtype() == DType::Float32 && !input_contig.unsafeGetTensorImpl()->has_onednn_md()) {
         
         // GradWeight = GradOutput * Input^T
         // GradOutput: (N, C_out, Pixels)
         // Input: (N, C_in, Pixels)
         // GW (C_out, C_in) = GO (C_out, N*Pixels) * Input^T (N*Pixels, C_in)
         //
         // Standard NCHW layout is (N, C, H, W), which is not (C, N*Pixels)
         // in memory, so both operands are transposed once into contiguous
         // (C, N, Pixels) buffers; the batch reduction then becomes a single
         // GEMM instead of N accumulating ones.
         
         int64_t P = H_in * W_in;
         int64_t K_total = N * P;
         
         Tensor go_perm = grad_output_contig.permute({1, 0, 2, 3}).contiguous();
         Tensor in_perm = input_contig.permute({1, 0, 2, 3}).contiguous();
         const float* go_perm_ptr = go_perm.data_ptr<float>();
         const float* in_perm_ptr = in_perm.data_ptr<float>();
         float* gw_ptr = grad_weight.data_ptr<float>();
         
#ifdef USE_ONEDNN
         if (OneDNNContext::is_enabled()) {
             onednn_matmul_gemm(false, true, C_out, C_in, K_total,
                                 1.0f, go_perm_ptr, K_total,
                                 in_perm_ptr, K_total,
                                 0.0f, gw_ptr, C_in);
         } else
#endif
         {
             gemm_direct(false, true, C_out, C_in, K_total,
                         1.0f, go_perm_ptr, K_total,
                         in_perm_ptr, K_total,
                         0.0f, gw_ptr, C_in);
         }
         return grad_weight;
    }

    if (!use_cl && !input_contig.unsafeGetTensorImpl()->has_onednn_md() &&
        input_contig.dtype() == DType::Float32 && groups > 1 &&
        groups == C_in && C_out == C_in &&
        extra_output_h == 0 && extra_output_w == 0) {
        depthwise_conv2d_grad_weight_f32(
            grad_output_contig.data_ptr<float>(), input_contig.data_ptr<float>(),
            grad_weight.data_ptr<float>(), N, C_in, H_in, W_in,
            kH, kW, H_out, W_out, sH, sW, pH, pW, dH, dW);
        return grad_weight;
    }

    #ifdef USE_ONEDNN
    if (conv2d_grad_weight_onednn(grad_output_contig, input_contig, weight, stride, pH, pH, pW, pW, dilation, groups, grad_weight)) {
        return grad_weight;
    }
    if (conv2d_grad_weight_nhwc(grad_output_contig, input_contig, weight, stride, pH, pH, pW, pW, dilation, groups, grad_weight)) {
        return grad_weight;
    }
    #endif

    // The im2col fallback addresses the activation buffers as row-major.
    if (!grad_output_contig.is_contiguous()) {
        grad_output_contig = grad_output_contig.contiguous();
    }
    if (!input_contig.is_contiguous()) {
        input_contig = input_contig.contiguous();
    }
    if (!grad_weight.is_contiguous()) {
        grad_weight = Tensor::zeros(static_cast<std::vector<int64_t>>(weight.shape()), weight.dtype(), weight.device());
    }

    if (input_contig.dtype() == DType::Float32) {
        int64_t C_out_group = C_out / groups;
        int64_t col_size = C_in_group * kH * kW;
        int64_t out_spatial = H_out * W_out;
        
        Tensor grad_weight_reshaped = grad_weight.reshape({groups, C_out_group, col_size});
        const float* in_ptr = input_contig.data_ptr<float>();
        
        if (groups > 1) {
            #pragma omp parallel
            {
                Tensor col = Tensor::empty({col_size, out_spatial}, input_contig.dtype(), input_contig.device());
                float* col_ptr = col.data_ptr<float>();
                
                #pragma omp for
                for (int64_t g = 0; g < groups; ++g) {
                    Tensor gw_g = grad_weight_reshaped.select(0, g);
                    float* gw_ptr = gw_g.data_ptr<float>();
                    
                    for (int64_t n = 0; n < N; ++n) {
                        im2col<float>(in_ptr + (n * C_in + g * C_in_group) * H_in * W_in,
                                      C_in_group, H_in, W_in, H_out, W_out,
                                      kH, kW, pH, pW, sH, sW, dH, dW,
                                      col_ptr);
                        
                        Tensor grad_out_g = grad_output_contig.slice(1, g * C_out_group, (g + 1) * C_out_group);
                        grad_out_g = grad_out_g.select(0, n).reshape({C_out_group, out_spatial});
                        
                        if (!grad_out_g.is_contiguous()) grad_out_g = grad_out_g.contiguous();
                        
                        gemm_direct(false, true, C_out_group, col_size, out_spatial,
                                    1.0f, grad_out_g.data_ptr<float>(), out_spatial,
                                    col_ptr, out_spatial,
                                    1.0f, gw_ptr, col_size);
                    }
                }
            }
        } else {
            // groups == 1, parallelize over N with reduction
            #pragma omp parallel
            {
                Tensor local_gw = Tensor::zeros_like(grad_weight);
                float* local_gw_ptr = local_gw.data_ptr<float>();
                
                Tensor col = Tensor::empty({col_size, out_spatial}, input_contig.dtype(), input_contig.device());
                float* col_ptr = col.data_ptr<float>();
                
                #pragma omp for
                for (int64_t n = 0; n < N; ++n) {
                    im2col<float>(in_ptr + n * C_in * H_in * W_in,
                                  C_in_group, H_in, W_in, H_out, W_out,
                                  kH, kW, pH, pW, sH, sW, dH, dW,
                                  col_ptr);
                    
                    Tensor grad_out_g = grad_output_contig.select(0, n).reshape({C_out_group, out_spatial});
                     // grad_output_contig is (N, C, H, W). select(0, n) is (C, H, W). It is contiguous.
                    
                    gemm_direct(false, true, C_out_group, col_size, out_spatial,
                                1.0f, grad_out_g.data_ptr<float>(), out_spatial,
                                col_ptr, out_spatial,
                                1.0f, local_gw_ptr, col_size);
                }
                
                #pragma omp critical
                {
                    float* dst = grad_weight.data_ptr<float>();
                    int64_t len = grad_weight.numel();
                    for(int64_t i=0; i<len; ++i) dst[i] += local_gw_ptr[i];
                }
            }
        }

    } else {
        TP_THROW(NotImplementedError, "conv2d_grad_weight only supports Float32");
    }

    // The row-major fallback buffer returns to the activation layout so the
    // parameter grad matches the rest of the channels-last chain.
    if (use_cl && !grad_weight.is_contiguous(MemoryFormat::ChannelsLast)) {
        return contiguous_in(grad_weight, true);
    }
    return grad_weight;
}

Tensor conv2d_grad_weight_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight, const std::vector<int64_t>& stride_arg, const std::vector<int64_t>& padding_arg, const std::vector<int64_t>& dilation_arg, int64_t groups) {
    return conv2d_grad_weight_cpu_impl(grad_output, input, weight, stride_arg, padding_arg, dilation_arg, groups, 0, 0);
}

Tensor conv2d_grad_bias_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight, const std::vector<int64_t>& stride_arg, const std::vector<int64_t>& padding_arg, const std::vector<int64_t>& dilation_arg, int64_t groups) {
    if (conv_is_low_precision(grad_output.dtype())) {
        return conv2d_grad_bias_cpu(grad_output.to(DType::Float32), input.to(DType::Float32),
                                    weight.to(DType::Float32),
                                    stride_arg, padding_arg, dilation_arg, groups).to(grad_output.dtype());
    }
    if (grad_output.dtype() == DType::Float64) {
        return conv_grad_bias_generic<double>(grad_output);
    }
    int64_t N = grad_output.size(0);
    int64_t C_out = grad_output.size(1);
    int64_t H_out = grad_output.size(2);
    int64_t W_out = grad_output.size(3);
    
    Tensor grad_bias = Tensor::zeros({C_out}, grad_output.dtype(), grad_output.device());
    if (grad_output.dtype() == DType::Float32) {
        float* gb_ptr = grad_bias.data_ptr<float>();
        const int64_t spatial = H_out * W_out;
        if (grad_output.is_contiguous(MemoryFormat::ChannelsLast) && !grad_output.is_contiguous()) {
            // Channels-last NHWC: accumulate contiguous channel vectors directly
            // without materializing an NCHW transpose copy.
            const float* go_ptr = grad_output.data_ptr<float>();
            const int64_t pixels = N * spatial;
            const int64_t grain = std::max<int64_t>(1, 4096 / std::max<int64_t>(1, C_out));
            if (pixels <= grain || parallel::get_num_threads() <= 1) {
                std::vector<double> acc(static_cast<size_t>(C_out), 0.0);
                for (int64_t p = 0; p < pixels; ++p) {
                    const float* row = go_ptr + p * C_out;
                    for (int64_t c = 0; c < C_out; ++c) {
                        acc[static_cast<size_t>(c)] += static_cast<double>(row[c]);
                    }
                }
                for (int64_t c = 0; c < C_out; ++c) gb_ptr[c] = static_cast<float>(acc[static_cast<size_t>(c)]);
            } else {
                const int64_t nthreads = parallel::get_num_threads();
                const int64_t chunks = std::min<int64_t>(nthreads, (pixels + grain - 1) / grain);
                std::vector<std::vector<double>> partials(
                    static_cast<size_t>(chunks), std::vector<double>(static_cast<size_t>(C_out), 0.0));
                const int64_t chunk_sz = (pixels + chunks - 1) / chunks;
                parallel_for(0, chunks, 1, [&](int64_t b, int64_t e) {
                    for (int64_t cid = b; cid < e; ++cid) {
                        const int64_t p0 = cid * chunk_sz;
                        const int64_t p1 = std::min<int64_t>(pixels, p0 + chunk_sz);
                        double* acc = partials[static_cast<size_t>(cid)].data();
                        for (int64_t p = p0; p < p1; ++p) {
                            const float* row = go_ptr + p * C_out;
                            for (int64_t c = 0; c < C_out; ++c) {
                                acc[c] += static_cast<double>(row[c]);
                            }
                        }
                    }
                });
                for (int64_t c = 0; c < C_out; ++c) {
                    double total = 0.0;
                    for (int64_t cid = 0; cid < chunks; ++cid) {
                        total += partials[static_cast<size_t>(cid)][static_cast<size_t>(c)];
                    }
                    gb_ptr[c] = static_cast<float>(total);
                }
            }
            return grad_bias;
        }
        Tensor grad_output_contig = grad_output.contiguous();
        const float* go_ptr = grad_output_contig.data_ptr<float>();
        const int64_t c_grain = std::max<int64_t>(1, 4096 / std::max<int64_t>(1, N * spatial));
        parallel_for(0, C_out, c_grain, [&](int64_t begin, int64_t end) {
            for (int64_t c = begin; c < end; ++c) {
                double sum = 0.0;
                for (int64_t n = 0; n < N; ++n) {
                    const float* ptr = go_ptr + (n * C_out + c) * spatial;
                    float local_sum = 0.0f;
                    #if defined(_OPENMP) && !(defined(_MSC_VER) && !defined(__clang__))
                    #pragma omp simd reduction(+:local_sum)
                    #endif
                    for (int64_t i = 0; i < spatial; ++i) {
                        local_sum += ptr[i];
                    }
                    sum += static_cast<double>(local_sum);
                }
                gb_ptr[c] = static_cast<float>(sum);
            }
        });
    } else {
         TP_THROW(NotImplementedError, "conv2d_grad_bias only supports Float32");
    }
    
    return grad_bias;
}

// Conv1d Backward (Reuse Conv2d)
Tensor conv1d_grad_input_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight, const std::vector<int64_t>& stride, const std::vector<int64_t>& padding, const std::vector<int64_t>& dilation, int64_t groups) {
    Tensor grad_out_2d = grad_output.unsqueeze(2); // (N, C, 1, L)
    Tensor in_2d = input.unsqueeze(2);
    Tensor w_2d = weight.unsqueeze(2);
    std::vector<int64_t> s_2d = {1, stride.empty() ? 1 : stride[0]};
    std::vector<int64_t> p_2d = {0, padding.empty() ? 0 : padding[0]};
    std::vector<int64_t> d_2d = {1, dilation.empty() ? 1 : dilation[0]};
    
    Tensor grad_in_2d = conv2d_grad_input_cpu(grad_out_2d, in_2d, w_2d, s_2d, p_2d, d_2d, groups);
    return grad_in_2d.squeeze(2);
}

Tensor conv1d_grad_weight_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight, const std::vector<int64_t>& stride, const std::vector<int64_t>& padding, const std::vector<int64_t>& dilation, int64_t groups) {
    Tensor grad_out_2d = grad_output.unsqueeze(2);
    Tensor in_2d = input.unsqueeze(2);
    Tensor w_2d = weight.unsqueeze(2);
    std::vector<int64_t> s_2d = {1, stride.empty() ? 1 : stride[0]};
    std::vector<int64_t> p_2d = {0, padding.empty() ? 0 : padding[0]};
    std::vector<int64_t> d_2d = {1, dilation.empty() ? 1 : dilation[0]};
    
    Tensor grad_w_2d = conv2d_grad_weight_cpu(grad_out_2d, in_2d, w_2d, s_2d, p_2d, d_2d, groups);
    return grad_w_2d.squeeze(2);
}

Tensor conv1d_grad_bias_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight, const std::vector<int64_t>& stride, const std::vector<int64_t>& padding, const std::vector<int64_t>& dilation, int64_t groups) {
    Tensor grad_out_2d = grad_output.unsqueeze(2);
    Tensor in_2d = input.unsqueeze(2); // Not used but kept for API consistency
    Tensor w_2d = weight.unsqueeze(2); // Not used
    std::vector<int64_t> s_2d = {1, stride.empty() ? 1 : stride[0]};
    std::vector<int64_t> p_2d = {0, padding.empty() ? 0 : padding[0]};
    std::vector<int64_t> d_2d = {1, dilation.empty() ? 1 : dilation[0]};
    
    return conv2d_grad_bias_cpu(grad_out_2d, in_2d, w_2d, s_2d, p_2d, d_2d, groups);
}

// Conv3d Backward
#ifdef USE_ONEDNN
// oneDNN backward-data for conv3d.  Activations and gradients may arrive in
// either row-major or channels-last (NDHWC) storage; each user-memory
// descriptor is derived from the buffer it binds, and the blocked layout the
// primitive picks is bridged with reorders.
static bool conv3d_grad_input_onednn(const Tensor& grad_output, const Tensor& input, const Tensor& weight,
                                     const std::vector<int64_t>& stride,
                                     int64_t pD, int64_t pH, int64_t pW,
                                     const std::vector<int64_t>& dilation, int64_t groups,
                                     Tensor& grad_input) {
    if (!OneDNNContext::is_enabled()) return false;
    if (input.dtype() != DType::Float32) return false;
    if (std::getenv("TP_DISABLE_ONEDNN_CONV3D")) return false;

    // Bind each operand as-is when its storage is one of the supported user
    // layouts; anything else is materialized row-major first.
    auto bindable = [](const Tensor& t) {
        return (t.is_contiguous() || t.is_contiguous(MemoryFormat::ChannelsLast3d))
                   ? t : detail::contiguous_clone(t);
    };
    Tensor grad_output_c = bindable(grad_output);
    Tensor input_c = bindable(input);
    Tensor weight_c = weight.is_contiguous() ? weight : detail::contiguous_clone(weight);

    try {
        auto& eng = OneDNNContext::get_engine();
        auto& s = OneDNNContext::get_stream();

        // Cached primitive: steady-state training hits the same shape every
        // step, so the primitive descriptors are built once.
        ConvKey key;
        key.n = input_c.size(0); key.ic = input_c.size(1);
        key.ih = input_c.size(2); key.iw = input_c.size(3); key.id = input_c.size(4);
        key.oc = grad_output_c.size(1);
        key.oh = grad_output_c.size(2); key.ow = grad_output_c.size(3); key.od = grad_output_c.size(4);
        key.kh = weight_c.size(2); key.kw = weight_c.size(3); key.kd = weight_c.size(4);
        key.sh = stride[0]; key.sw = stride[1]; key.sd = stride[2];
        key.ph_t = pD; key.ph_b = pD; key.pw_l = pH; key.pw_r = pH;
        key.pd_f = pW; key.pd_k = pW;
        key.dh = dilation[0]; key.dw = dilation[1]; key.dd = dilation[2];
        key.groups = groups;
        key.has_bias = false;
        key.type = 8; // conv3d bwd_data

        struct CachedBwd3d {
            convolution_backward_data::primitive_desc pd;
            convolution_backward_data prim;
            // Reused across calls: the scratchpad is written during execute()
            // and re-allocating it (tens to hundreds of MB for backward
            // kernels) would dominate steady-state steps with page faults.
            dnnl::memory scratchpad;
            bool has_scratchpad = false;
        };
        static std::unordered_map<ConvKey, CachedBwd3d> cache;
        static std::mutex mtx;

        convolution_backward_data::primitive_desc pd;
        convolution_backward_data bwd_d;
        dnnl::memory entry_scratchpad;
        bool has_entry_scratchpad = false;
        {
            std::lock_guard<std::mutex> lock(mtx);
            auto it = cache.find(key);
            if (it != cache.end()) {
                pd = it->second.pd;
                bwd_d = it->second.prim;
                entry_scratchpad = it->second.scratchpad;
                has_entry_scratchpad = it->second.has_scratchpad;
            } else {
                memory::dims src_dims_l = {key.n, key.ic, key.ih, key.iw, key.id};
                memory::dims dst_dims_l = {key.n, key.oc, key.oh, key.ow, key.od};
                memory::dims weights_dims_l;
                if (groups > 1) {
                    weights_dims_l = {groups, key.oc / groups, key.ic / groups, key.kd, key.kh, key.kw};
                } else {
                    weights_dims_l = {key.oc, key.ic, key.kd, key.kh, key.kw};
                }
                memory::dims strides_dims = {key.sd, key.sh, key.sw};
                memory::dims padding_l_dims = {key.ph_t, key.ph_b, key.pd_f};
                memory::dims padding_r_dims = {key.ph_t, key.ph_b, key.pd_f};
                memory::dims dilates_dims = {key.dd - 1, key.dh - 1, key.dw - 1};

                // Plain activation tags let the primitive consume the
                // buffers the forward chain produced with no per-call
                // reorders; the weights stay blocked as the engine chooses.
                auto go_cl = grad_output_c.is_contiguous(MemoryFormat::ChannelsLast3d);
                auto gi_cl = grad_input.is_contiguous(MemoryFormat::ChannelsLast3d);
                auto user_src_md = memory::desc(src_dims_l, memory::data_type::f32,
                                                gi_cl ? memory::format_tag::ndhwc
                                                      : memory::format_tag::ncdhw);
                auto user_dst_md = memory::desc(dst_dims_l, memory::data_type::f32,
                                                go_cl ? memory::format_tag::ndhwc
                                                      : memory::format_tag::ncdhw);
                // Library-managed scratchpads are freshly mmapped on every
                // execution; user mode lets the cached buffer below actually
                // serve, keeping multi-hundred-MB im2col regions resident.
                dnnl::primitive_attr sp_attr;
                sp_attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
                auto probe_fwd = convolution_forward::primitive_desc(
                    eng, prop_kind::forward_inference, algorithm::convolution_auto,
                    memory::desc(src_dims_l, memory::data_type::f32, memory::format_tag::any),
                    memory::desc(weights_dims_l, memory::data_type::f32, memory::format_tag::any),
                    memory::desc(),
                    memory::desc(dst_dims_l, memory::data_type::f32, memory::format_tag::any),
                    strides_dims, dilates_dims, padding_l_dims, padding_r_dims, sp_attr);
                auto probe_pd = convolution_backward_data::primitive_desc(
                    eng, algorithm::convolution_auto,
                    memory::desc(src_dims_l, memory::data_type::f32, memory::format_tag::any),
                    memory::desc(weights_dims_l, memory::data_type::f32, memory::format_tag::any),
                    memory::desc(dst_dims_l, memory::data_type::f32, memory::format_tag::any),
                    strides_dims, dilates_dims, padding_l_dims, padding_r_dims,
                    probe_fwd, sp_attr);
                // Stage 2 (channels-last only): plain ndhwc activations +
                // blocked weights run the fast brg kernel on the user's
                // buffers.  Row-major keeps the all-any primitive.
                if (gi_cl || go_cl) {
                    try {
                        auto hint = convolution_forward::primitive_desc(
                            eng, prop_kind::forward_inference, algorithm::convolution_auto,
                            user_src_md, probe_pd.weights_desc(), memory::desc(), user_dst_md,
                            strides_dims, dilates_dims, padding_l_dims, padding_r_dims, sp_attr);
                        pd = convolution_backward_data::primitive_desc(
                            eng, algorithm::convolution_auto,
                            user_src_md, probe_pd.weights_desc(), user_dst_md,
                            strides_dims, dilates_dims, padding_l_dims, padding_r_dims,
                            hint, sp_attr);
                    } catch (const dnnl::error&) {
                        pd = probe_pd;
                    }
                } else {
                    pd = probe_pd;
                }
                entry_scratchpad = dnnl::memory();
                if (pd.scratchpad_desc().get_size() > 0) {
                    entry_scratchpad = dnnl::memory(pd.scratchpad_desc(), eng);
                    has_entry_scratchpad = true;
                }
                bwd_d = convolution_backward_data(pd);
                cache.insert({key, {pd, bwd_d, entry_scratchpad, has_entry_scratchpad}});
            }
        }
        // Local logical dims for the user-memory descriptors below.
        const memory::dims src_dims = {key.n, key.ic, key.ih, key.iw, key.id};
        const memory::dims dst_dims = {key.n, key.oc, key.oh, key.ow, key.od};
        const memory::dims weights_dims = groups > 1
            ? memory::dims{groups, key.oc / groups, key.ic / groups, key.kd, key.kh, key.kw}
            : memory::dims{key.oc, key.ic, key.kd, key.kh, key.kw};

        auto expected_diff_src_md = pd.diff_src_desc();
        auto expected_weights_md = pd.weights_desc();
        auto expected_diff_dst_md = pd.diff_dst_desc();

        // Diff Dst (grad_output)
        memory diff_dst_mem;
        {
            auto user_md = grad_output_c.is_contiguous(MemoryFormat::ChannelsLast3d)
                ? memory::desc(dst_dims, memory::data_type::f32, memory::format_tag::ndhwc)
                : memory::desc(dst_dims, memory::data_type::f32, memory::format_tag::ncdhw);
            auto user_mem = memory(user_md, eng, grad_output_c.data_ptr<float>());
            if (user_md != expected_diff_dst_md) {
                diff_dst_mem = memory(expected_diff_dst_md, eng);
                reorder(user_mem, diff_dst_mem).execute(s, user_mem, diff_dst_mem);
            } else {
                diff_dst_mem = user_mem;
            }
        }

        // Weights: the blocked copy is cached per parameter (buffer, version,
        // layout) so steady-state steps reuse it until the optimizer updates.
        memory weights_mem;
        {
            memory::desc user_md = weight_c.is_contiguous(MemoryFormat::ChannelsLast3d)
                ? memory::desc(weights_dims, memory::data_type::f32,
                               groups > 1 ? memory::format_tag::godhwi : memory::format_tag::odhwi)
                : memory::desc(weights_dims, memory::data_type::f32,
                               groups > 1 ? memory::format_tag::goidhw : memory::format_tag::oidhw);
            auto user_mem = memory(user_md, eng, weight_c.data_ptr<float>());
            if (user_md != expected_weights_md) {
                struct CachedReorder {
                    const void* data;
                    uint32_t version;
                    memory::desc user_md;
                    memory mem;
                };
                static std::mutex wr_mtx;
                static std::unordered_map<const TensorImpl*, std::vector<CachedReorder>> wr_cache;
                const TensorImpl* w_impl = weight_c.unsafeGetTensorImpl().get();
                void* w_data = weight_c.data_ptr<float>();
                const uint32_t w_version = w_impl->version();

                bool hit = false;
                {
                    std::lock_guard<std::mutex> lock(wr_mtx);
                    auto wit = wr_cache.find(w_impl);
                    if (wit != wr_cache.end()) {
                        for (const auto& c : wit->second) {
                            if (c.data == w_data && c.version == w_version &&
                                c.user_md == user_md &&
                                c.mem.get_desc() == expected_weights_md) {
                                weights_mem = c.mem;
                                hit = true;
                                break;
                            }
                        }
                    }
                }
                if (!hit) {
                    weights_mem = memory(expected_weights_md, eng);
                    reorder(user_mem, weights_mem).execute(s, user_mem, weights_mem);
                    std::lock_guard<std::mutex> lock(wr_mtx);
                    auto& entries = wr_cache[w_impl];
                    entries.erase(std::remove_if(entries.begin(), entries.end(),
                                                 [&](const CachedReorder& c) {
                                                     return c.user_md == user_md &&
                                                            c.mem.get_desc() == expected_weights_md;
                                                 }),
                                  entries.end());
                    entries.push_back({w_data, w_version, user_md, weights_mem});
                }
            } else {
                weights_mem = user_mem;
            }
        }

        // Diff Src (grad_input)
        memory diff_src_mem;
        auto user_diff_src_md = grad_input.is_contiguous(MemoryFormat::ChannelsLast3d)
            ? memory::desc(src_dims, memory::data_type::f32, memory::format_tag::ndhwc)
            : memory::desc(src_dims, memory::data_type::f32, memory::format_tag::ncdhw);
        bool need_reorder_diff_src = (expected_diff_src_md != user_diff_src_md);
        Storage blocked_storage_handle;
        if (need_reorder_diff_src) {
            blocked_storage_handle = Storage(expected_diff_src_md.get_size(),
                                             getAllocator(grad_input.device().type()));
            diff_src_mem = memory(expected_diff_src_md, eng, blocked_storage_handle.data());
        } else {
            diff_src_mem = memory(expected_diff_src_md, eng, grad_input.data_ptr<float>());
        }

        std::unordered_map<int, memory> bwd_d_args = {
            {DNNL_ARG_DIFF_DST, diff_dst_mem},
            {DNNL_ARG_WEIGHTS, weights_mem},
            {DNNL_ARG_DIFF_SRC, diff_src_mem}
        };
        if (has_entry_scratchpad) {
            bwd_d_args.insert({DNNL_ARG_SCRATCHPAD, entry_scratchpad});
        }
        bwd_d.execute(s, bwd_d_args);

        if (need_reorder_diff_src) {
            auto user_mem = memory(user_diff_src_md, eng, grad_input.data_ptr<float>());
            reorder(diff_src_mem, user_mem).execute(s, diff_src_mem, user_mem);
        }
        s.wait();
        if (std::getenv("TP_DBG_CONV3D")) std::cerr << "[conv3d] bwd_data onednn claimed" << std::endl;
        return true;
    } catch (...) {
        return false;
    }
}

// oneDNN backward-weights for conv3d.  The diff-weights user descriptor
// follows the grad buffer's layout, so a channels-last weight gradient is
// produced in place without a trailing conversion.
static bool conv3d_grad_weight_onednn(const Tensor& grad_output, const Tensor& input, const Tensor& weight,
                                      const std::vector<int64_t>& stride,
                                      int64_t pD, int64_t pH, int64_t pW,
                                      const std::vector<int64_t>& dilation, int64_t groups,
                                      Tensor& grad_weight) {
    if (!OneDNNContext::is_enabled()) return false;
    if (input.dtype() != DType::Float32) return false;
    if (std::getenv("TP_DISABLE_ONEDNN_CONV3D")) return false;

    auto bindable = [](const Tensor& t) {
        return (t.is_contiguous() || t.is_contiguous(MemoryFormat::ChannelsLast3d))
                   ? t : detail::contiguous_clone(t);
    };
    Tensor grad_output_c = bindable(grad_output);
    Tensor input_c = bindable(input);

    try {
        auto& eng = OneDNNContext::get_engine();
        auto& s = OneDNNContext::get_stream();

        // Cached primitive, same rationale as backward-data.
        ConvKey key;
        key.n = input_c.size(0); key.ic = input_c.size(1);
        key.ih = input_c.size(2); key.iw = input_c.size(3); key.id = input_c.size(4);
        key.oc = grad_output_c.size(1);
        key.oh = grad_output_c.size(2); key.ow = grad_output_c.size(3); key.od = grad_output_c.size(4);
        key.kh = weight.size(2); key.kw = weight.size(3); key.kd = weight.size(4);
        key.sh = stride[0]; key.sw = stride[1]; key.sd = stride[2];
        key.ph_t = pD; key.ph_b = pD; key.pw_l = pH; key.pw_r = pH;
        key.pd_f = pW; key.pd_k = pW;
        key.dh = dilation[0]; key.dw = dilation[1]; key.dd = dilation[2];
        key.groups = groups;
        key.has_bias = false;
        key.type = 9; // conv3d bwd_weights

        struct CachedBwdW3d {
            convolution_backward_weights::primitive_desc pd;
            convolution_backward_weights prim;
            // Reused across calls (see the backward-data cache note): the
            // im2col scratchpad for backward-weights reaches hundreds of MB
            // on large shapes, and re-allocating it per call turns the step
            // into a page-fault benchmark.
            dnnl::memory scratchpad;
            bool has_scratchpad = false;
        };
        static std::unordered_map<ConvKey, CachedBwdW3d> cache;
        static std::mutex mtx;

        convolution_backward_weights::primitive_desc pd;
        convolution_backward_weights bwd_w;
        dnnl::memory entry_scratchpad;
        bool has_entry_scratchpad = false;
        {
            std::lock_guard<std::mutex> lock(mtx);
            auto it = cache.find(key);
            if (it != cache.end()) {
                pd = it->second.pd;
                bwd_w = it->second.prim;
                entry_scratchpad = it->second.scratchpad;
                has_entry_scratchpad = it->second.has_scratchpad;
            } else {
                memory::dims src_dims_l = {key.n, key.ic, key.ih, key.iw, key.id};
                memory::dims dst_dims_l = {key.n, key.oc, key.oh, key.ow, key.od};
                memory::dims weights_dims_l;
                if (groups > 1) {
                    weights_dims_l = {groups, key.oc / groups, key.ic / groups, key.kd, key.kh, key.kw};
                } else {
                    weights_dims_l = {key.oc, key.ic, key.kd, key.kh, key.kw};
                }
                memory::dims strides_dims = {key.sd, key.sh, key.sw};
                memory::dims padding_l_dims = {key.ph_t, key.ph_b, key.pd_f};
                memory::dims padding_r_dims = {key.ph_t, key.ph_b, key.pd_f};
                memory::dims dilates_dims = {key.dd - 1, key.dh - 1, key.dw - 1};

                // Library-managed scratchpads are freshly mmapped on every
                // execution; user mode lets the cached buffer below actually
                // serve, keeping multi-hundred-MB im2col regions resident.
                dnnl::primitive_attr sp_attr;
                sp_attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
                auto probe_fwd = convolution_forward::primitive_desc(
                    eng, prop_kind::forward_inference, algorithm::convolution_auto,
                    memory::desc(src_dims_l, memory::data_type::f32, memory::format_tag::any),
                    memory::desc(weights_dims_l, memory::data_type::f32, memory::format_tag::any),
                    memory::desc(),
                    memory::desc(dst_dims_l, memory::data_type::f32, memory::format_tag::any),
                    strides_dims, dilates_dims, padding_l_dims, padding_r_dims, sp_attr);
                auto probe_pd = convolution_backward_weights::primitive_desc(
                    eng, algorithm::convolution_auto,
                    memory::desc(src_dims_l, memory::data_type::f32, memory::format_tag::any),
                    memory::desc(weights_dims_l, memory::data_type::f32, memory::format_tag::any),
                    memory::desc(),
                    memory::desc(dst_dims_l, memory::data_type::f32, memory::format_tag::any),
                    strides_dims, dilates_dims, padding_l_dims, padding_r_dims,
                    probe_fwd, sp_attr);
                // Keep the all-any primitive: its engine-chosen kernel beats
                // every fixed-tag combination for backward-weights (plain
                // activations there drop to the reference implementation).
                pd = probe_pd;
                if (pd.scratchpad_desc().get_size() > 0) {
                    entry_scratchpad = dnnl::memory(pd.scratchpad_desc(), eng);
                    has_entry_scratchpad = true;
                }
                bwd_w = convolution_backward_weights(pd);
                cache.insert({key, {pd, bwd_w, entry_scratchpad, has_entry_scratchpad}});
            }
        }
        // Local logical dims for the user-memory descriptors below.
        const memory::dims src_dims = {key.n, key.ic, key.ih, key.iw, key.id};
        const memory::dims dst_dims = {key.n, key.oc, key.oh, key.ow, key.od};
        const memory::dims weights_dims = groups > 1
            ? memory::dims{groups, key.oc / groups, key.ic / groups, key.kd, key.kh, key.kw}
            : memory::dims{key.oc, key.ic, key.kd, key.kh, key.kw};

        auto expected_src_md = pd.src_desc();
        auto expected_diff_dst_md = pd.diff_dst_desc();
        auto expected_diff_weights_md = pd.diff_weights_desc();

        // Src (input)
        memory src_mem;
        {
            auto user_md = input_c.is_contiguous(MemoryFormat::ChannelsLast3d)
                ? memory::desc(src_dims, memory::data_type::f32, memory::format_tag::ndhwc)
                : memory::desc(src_dims, memory::data_type::f32, memory::format_tag::ncdhw);
            auto user_mem = memory(user_md, eng, input_c.data_ptr<float>());
            if (user_md != expected_src_md) {
                src_mem = memory(expected_src_md, eng);
                reorder(user_mem, src_mem).execute(s, user_mem, src_mem);
            } else {
                src_mem = user_mem;
            }
        }

        // Diff Dst (grad_output)
        memory diff_dst_mem;
        {
            auto user_md = grad_output_c.is_contiguous(MemoryFormat::ChannelsLast3d)
                ? memory::desc(dst_dims, memory::data_type::f32, memory::format_tag::ndhwc)
                : memory::desc(dst_dims, memory::data_type::f32, memory::format_tag::ncdhw);
            auto user_mem = memory(user_md, eng, grad_output_c.data_ptr<float>());
            if (user_md != expected_diff_dst_md) {
                diff_dst_mem = memory(expected_diff_dst_md, eng);
                reorder(user_mem, diff_dst_mem).execute(s, user_mem, diff_dst_mem);
            } else {
                diff_dst_mem = user_mem;
            }
        }

        // Diff Weights (grad_weight)
        memory diff_weights_mem;
        memory::desc user_diff_weights_md = grad_weight.is_contiguous(MemoryFormat::ChannelsLast3d)
            ? memory::desc(weights_dims, memory::data_type::f32,
                           groups > 1 ? memory::format_tag::godhwi : memory::format_tag::odhwi)
            : memory::desc(weights_dims, memory::data_type::f32,
                           groups > 1 ? memory::format_tag::goidhw : memory::format_tag::oidhw);
        bool need_reorder_diff_weights = (expected_diff_weights_md != user_diff_weights_md);
        Storage blocked_storage_handle;
        if (need_reorder_diff_weights) {
            blocked_storage_handle = Storage(expected_diff_weights_md.get_size(),
                                             getAllocator(grad_weight.device().type()));
            diff_weights_mem = memory(expected_diff_weights_md, eng, blocked_storage_handle.data());
        } else {
            diff_weights_mem = memory(expected_diff_weights_md, eng, grad_weight.data_ptr<float>());
        }

        std::unordered_map<int, memory> bwd_w_args = {
            {DNNL_ARG_SRC, src_mem},
            {DNNL_ARG_DIFF_DST, diff_dst_mem},
            {DNNL_ARG_DIFF_WEIGHTS, diff_weights_mem}
        };
        if (has_entry_scratchpad) {
            bwd_w_args.insert({DNNL_ARG_SCRATCHPAD, entry_scratchpad});
        }
        bwd_w.execute(s, bwd_w_args);

        if (need_reorder_diff_weights) {
            auto user_mem = memory(user_diff_weights_md, eng, grad_weight.data_ptr<float>());
            reorder(diff_weights_mem, user_mem).execute(s, diff_weights_mem, user_mem);
        }
        s.wait();
        if (std::getenv("TP_DBG_CONV3D")) std::cerr << "[conv3d] bwd_weights onednn claimed" << std::endl;
        return true;
    } catch (...) {
        return false;
    }
}
#endif // USE_ONEDNN

Tensor conv3d_grad_input_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight, const std::vector<int64_t>& stride_arg, const std::vector<int64_t>& padding_arg, const std::vector<int64_t>& dilation_arg, int64_t groups) {
    if (conv_is_low_precision(grad_output.dtype())) {
        return conv3d_grad_input_cpu(grad_output.to(DType::Float32), input.to(DType::Float32),
                                     weight.to(DType::Float32),
                                     stride_arg, padding_arg, dilation_arg, groups).to(grad_output.dtype());
    }
    if (grad_output.dtype() == DType::Float64) {
        auto stride = expand_param(stride_arg, 3, "stride");
        auto padding = expand_param(padding_arg, 3, "padding");
        auto dilation = expand_param(dilation_arg, 3, "dilation");
        return slow_conv3d_grad_input(grad_output, input, weight, stride, padding, dilation, groups);
    }
    int64_t N = input.size(0);
    int64_t C_in = input.size(1);
    int64_t D_in = input.size(2);
    int64_t H_in = input.size(3);
    int64_t W_in = input.size(4);
    
    int64_t C_out = weight.size(0);
    int64_t C_in_group = weight.size(1);
    int64_t kD = weight.size(2);
    int64_t kH = weight.size(3);
    int64_t kW = weight.size(4);
    
    auto stride = expand_param(stride_arg, 3, "stride");
    auto padding = expand_param(padding_arg, 3, "padding");
    auto dilation = expand_param(dilation_arg, 3, "dilation");
    
    int64_t sD = stride[0]; int64_t sH = stride[1]; int64_t sW = stride[2];
    int64_t pD = padding[0]; int64_t pH = padding[1]; int64_t pW = padding[2];
    int64_t dD = dilation[0]; int64_t dH = dilation[1]; int64_t dW = dilation[2];
    
    int64_t D_out = grad_output.size(2);
    int64_t H_out = grad_output.size(3);
    int64_t W_out = grad_output.size(4);
    
    // Grad buffers follow the activation layout the forward chain produced,
    // so the gradient keeps flowing without a repack at this boundary.
    const bool use_cl3d = conv3d_use_channels_last3d(input, weight);
    Tensor grad_input = use_cl3d
        ? zeros_channels_last3d({N, C_in, D_in, H_in, W_in}, input.dtype(), input.device())
        : Tensor::zeros({N, C_in, D_in, H_in, W_in}, input.dtype(), input.device());

    Tensor grad_output_contig = contiguous_in3d(grad_output, use_cl3d);

#ifdef USE_ONEDNN
    if (conv3d_grad_input_onednn(grad_output_contig, input, weight, stride, pD, pH, pW, dilation, groups, grad_input)) {
        return grad_input;
    }
#endif

    if (input.dtype() == DType::Float32) {
        int64_t C_out_group = C_out / groups;
        int64_t col_size = C_in_group * kD * kH * kW;
        int64_t out_spatial = D_out * H_out * W_out;

        // The col2im fallback addresses the grad buffer as row-major.
        if (!grad_output_contig.is_contiguous()) {
            grad_output_contig = grad_output_contig.contiguous();
        }
        if (!grad_input.is_contiguous()) {
            grad_input = Tensor::zeros({N, C_in, D_in, H_in, W_in}, input.dtype(), input.device());
        }
        Tensor weight_nchw = weight.is_contiguous() ? weight : weight.contiguous();
        const float* grad_out_ptr = grad_output_contig.data_ptr<float>();
        const float* w_ptr = weight_nchw.data_ptr<float>();
        
        // Buffer for col result
        std::vector<float> grad_col_vec(col_size * out_spatial);
        float* grad_col_ptr = grad_col_vec.data();
        
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t g = 0; g < groups; ++g) {
                const float* w_g = w_ptr + g * C_out_group * col_size;
                const float* grad_out_g_ptr = grad_out_ptr + (n * C_out + g * C_out_group) * out_spatial;
                
                // GEMM: Weight^T * Grad_Out
                // Weight: (C_out_group, col_size) -> Transpose -> (col_size, C_out_group)
                // Grad_Out: (C_out_group, out_spatial)
                // Result: (col_size, out_spatial)
                
                gemm_direct(true, false, col_size, out_spatial, C_out_group,
                            1.0f, w_g, col_size,
                            grad_out_g_ptr, out_spatial,
                            0.0f, grad_col_ptr, out_spatial);
                
                col2im3d<float>(grad_col_ptr,
                              C_in_group, D_in, H_in, W_in, kD, kH, kW, pD, pH, pW, sD, sH, sW, dD, dH, dW,
                              grad_input.data_ptr<float>() + (n * C_in + g * C_in_group) * D_in * H_in * W_in);
            }
        }
    } else {
        TP_THROW(NotImplementedError, "conv3d_grad_input only supports Float32");
    }
    return grad_input;
}

Tensor conv3d_grad_weight_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight, const std::vector<int64_t>& stride_arg, const std::vector<int64_t>& padding_arg, const std::vector<int64_t>& dilation_arg, int64_t groups) {
    if (conv_is_low_precision(grad_output.dtype())) {
        return conv3d_grad_weight_cpu(grad_output.to(DType::Float32), input.to(DType::Float32),
                                      weight.to(DType::Float32),
                                      stride_arg, padding_arg, dilation_arg, groups).to(grad_output.dtype());
    }
    if (grad_output.dtype() == DType::Float64) {
        auto stride = expand_param(stride_arg, 3, "stride");
        auto padding = expand_param(padding_arg, 3, "padding");
        auto dilation = expand_param(dilation_arg, 3, "dilation");
        return slow_conv3d_grad_weight(grad_output, input, weight, stride, padding, dilation, groups);
    }
    // Feed the backward kernels in the activation layout the forward chain
    // produced; already-matching buffers pass through without a copy.
    const bool use_cl3d = conv3d_use_channels_last3d(input, weight);
    Tensor grad_output_contig = contiguous_in3d(grad_output, use_cl3d);
    Tensor input_contig = contiguous_in3d(input, use_cl3d);
    
    int64_t N = input_contig.size(0);
    int64_t C_in = input_contig.size(1);
    int64_t D_in = input_contig.size(2);
    int64_t H_in = input_contig.size(3);
    int64_t W_in = input_contig.size(4);
    
    int64_t C_out = weight.size(0);
    int64_t C_in_group = weight.size(1);
    int64_t kD = weight.size(2);
    int64_t kH = weight.size(3);
    int64_t kW = weight.size(4);
    
    auto stride = expand_param(stride_arg, 3, "stride");
    auto padding = expand_param(padding_arg, 3, "padding");
    auto dilation = expand_param(dilation_arg, 3, "dilation");

    int64_t sD = stride[0]; int64_t sH = stride[1]; int64_t sW = stride[2];
    int64_t pD = padding[0]; int64_t pH = padding[1]; int64_t pW = padding[2];
    int64_t dD = dilation[0]; int64_t dH = dilation[1]; int64_t dW = dilation[2];
    
    int64_t D_out = grad_output_contig.size(2);
    int64_t H_out = grad_output_contig.size(3);
    int64_t W_out = grad_output_contig.size(4);
    
    // The grad buffer follows the activation layout so parameter grads land
    // in the same layout the forward chain keeps its weights in.
    Tensor grad_weight = use_cl3d
        ? zeros_channels_last3d(static_cast<std::vector<int64_t>>(weight.shape()), weight.dtype(), weight.device())
        : Tensor::zeros(static_cast<std::vector<int64_t>>(weight.shape()), weight.dtype(), weight.device());

#ifdef USE_ONEDNN
    if (conv3d_grad_weight_onednn(grad_output_contig, input_contig, weight, stride, pD, pH, pW, dilation, groups, grad_weight)) {
        return grad_weight;
    }
#endif

    if (input_contig.dtype() == DType::Float32) {
        int64_t C_out_group = C_out / groups;
        int64_t col_size = C_in_group * kD * kH * kW;
        int64_t out_spatial = D_out * H_out * W_out;

        // The im2col fallback addresses the activation buffers as row-major.
        if (!grad_output_contig.is_contiguous()) {
            grad_output_contig = grad_output_contig.contiguous();
        }
        if (!input_contig.is_contiguous()) {
            input_contig = input_contig.contiguous();
        }
        if (!grad_weight.is_contiguous()) {
            grad_weight = Tensor::zeros(static_cast<std::vector<int64_t>>(weight.shape()), weight.dtype(), weight.device());
        }
        float* grad_weight_ptr = grad_weight.data_ptr<float>();
        
        // Buffer
        std::vector<float> col_vec(col_size * out_spatial);
        float* col_ptr = col_vec.data();
        
        const float* in_ptr = input_contig.data_ptr<float>();
        const float* grad_out_ptr = grad_output_contig.data_ptr<float>();
        
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t g = 0; g < groups; ++g) {
                im2col3d<float>(in_ptr + (n * C_in + g * C_in_group) * D_in * H_in * W_in,
                                C_in_group, D_in, H_in, W_in, D_out, H_out, W_out,
                                kD, kH, kW, pD, pH, pW, sD, sH, sW, dD, dH, dW,
                                col_ptr);
                
                const float* grad_ptr = grad_out_ptr + (n * C_out + g * C_out_group) * out_spatial;
                float* gw_ptr = grad_weight_ptr + g * C_out_group * col_size;
                
                gemm_direct(false, true, C_out_group, col_size, out_spatial,
                            1.0f, grad_ptr, out_spatial, // lda
                            col_ptr, out_spatial,        // ldb
                            1.0f, gw_ptr, col_size);     // ldc
            }
        }
    } else {
        TP_THROW(NotImplementedError, "conv3d_grad_weight only supports Float32");
    }

    // No layout-aware path claimed the call; hand the parameter grad back in
    // the layout the forward chain keeps its weights in.
    if (use_cl3d && !grad_weight.is_contiguous(MemoryFormat::ChannelsLast3d)) {
        return contiguous_in3d(grad_weight, true);
    }
    return grad_weight;
}

Tensor conv3d_grad_bias_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight, const std::vector<int64_t>& stride_arg, const std::vector<int64_t>& padding_arg, const std::vector<int64_t>& dilation_arg, int64_t groups) {
    if (conv_is_low_precision(grad_output.dtype())) {
        return conv3d_grad_bias_cpu(grad_output.to(DType::Float32), input.to(DType::Float32),
                                    weight.to(DType::Float32),
                                    stride_arg, padding_arg, dilation_arg, groups).to(grad_output.dtype());
    }
    if (grad_output.dtype() == DType::Float64) {
        return conv_grad_bias_generic<double>(grad_output);
    }
    int64_t N = grad_output.size(0);
    int64_t C_out = grad_output.size(1);
    int64_t D_out = grad_output.size(2);
    int64_t H_out = grad_output.size(3);
    int64_t W_out = grad_output.size(4);
    
    Tensor grad_bias = Tensor::zeros({C_out}, grad_output.dtype(), grad_output.device());
    Tensor grad_output_contig = grad_output.contiguous();
    
    if (grad_output_contig.dtype() == DType::Float32) {
        float* gb_ptr = grad_bias.data_ptr<float>();
        const float* go_ptr = grad_output_contig.data_ptr<float>();

        const int64_t spatial = D_out * H_out * W_out;
        parallel_for(0, C_out, 1, [&](int64_t begin, int64_t end) {
        for (int64_t c = begin; c < end; ++c) {
            double sum = 0.0;
            for (int64_t n = 0; n < N; ++n) {
                const float* ptr = go_ptr + (n * C_out + c) * spatial;
                for (int64_t i = 0; i < spatial; ++i) {
                    sum += ptr[i];
                }
            }
            gb_ptr[c] = (float)sum;
        }
        });
    } else {
         TP_THROW(NotImplementedError, "conv3d_grad_bias only supports Float32");
    }
    return grad_bias;
}

// ConvTranspose2d Backward (Reuse Conv2d)
//
// grad_input is a plain forward convolution of grad_output with the same
// weight/stride/padding/dilation, grad_weight is the forward-conv weight
// gradient with input and grad_output swapped (oneDNN implements its deconv
// bwd primitives exactly this way). output_padding does not change the
// output_padding < dilation (NaiveConvolutionTranspose2d.cpp check), and the
// plain convolution then produces floor(op/s) extra trailing elements per
// spatial axis that lie outside the input support; slow_conv_transpose2d_backward
// resizes grad_input to the input size, so we crop to match.
Tensor conv_transpose2d_grad_input_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight, const std::vector<int64_t>& stride, const std::vector<int64_t>& padding, const std::vector<int64_t>& output_padding, int64_t groups, const std::vector<int64_t>& dilation) {
    Tensor grad_input = conv2d_cpu(grad_output, weight, Tensor(), stride, padding, dilation, groups);
    if (grad_input.size(2) != input.size(2) || grad_input.size(3) != input.size(3)) {
        grad_input = grad_input.slice(2, 0, input.size(2))
                             .slice(3, 0, input.size(3))
                             .contiguous();
    }
    return grad_input;
}

// oneDNN deconvolution backward_weights for conv_transpose grad_weight.
// Delegating to conv_grad_weight with (input, grad_output) fails oneDNN's
// channel check (transpose weights are IOHW, not OIHW) and silently falls
// back to the slow im2col path.  Use the native deconvolution
// backward_weights primitive instead: src=input, diff_dst=grad_output,
// diff_weights produced in oneDNN's layout and reordered into the user's
// IOHW buffer through a strides-only view.
#ifdef USE_ONEDNN
static bool conv_transpose2d_grad_weight_onednn(const Tensor& grad_output, const Tensor& input, const Tensor& weight,
                                                const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                                                const std::vector<int64_t>& output_padding, const std::vector<int64_t>& dilation,
                                                int64_t groups, Tensor& grad_weight) {
    if (!OneDNNContext::is_enabled()) return false;
    if (input.dtype() != DType::Float32) return false;

    try {
        auto& eng = OneDNNContext::get_engine();
        auto& s = OneDNNContext::get_stream();

        Tensor input_c = input.contiguous();
        Tensor go_c = grad_output.contiguous();

        const int64_t N = input_c.size(0), C_in = input_c.size(1);
        const int64_t H_in = input_c.size(2), W_in = input_c.size(3);
        const int64_t C_out = go_c.size(1);
        const int64_t H_out = go_c.size(2), W_out = go_c.size(3);
        const int64_t kH = weight.size(2), kW = weight.size(3);
        const int64_t C_out_g = weight.size(1), C_in_g = C_in / groups;

        ConvKey key;
        key.n = N; key.ic = C_in; key.ih = H_in; key.iw = W_in;
        key.oc = C_out; key.kh = kH; key.kw = kW;
        key.oh = H_out; key.ow = W_out;
        key.sh = stride[0]; key.sw = stride[1];
        key.ph_t = padding[0]; key.ph_b = padding[0] - output_padding[0];
        key.pw_l = padding[1]; key.pw_r = padding[1] - output_padding[1];
        key.dh = dilation[0]; key.dw = dilation[1];
        key.groups = groups;
        key.has_bias = false;
        key.fused_relu = false;
        key.type = 6; // Deconv bwd weights

        struct CachedDeconvBwdW {
            deconvolution_forward::primitive_desc fwd_pd;
            deconvolution_backward_weights::primitive_desc pd;
            deconvolution_backward_weights prim;
        };
        static std::unordered_map<ConvKey, CachedDeconvBwdW> cache;
        static std::mutex mtx;

        CachedDeconvBwdW cached_entry;
        bool found = false;
        {
            std::lock_guard<std::mutex> lock(mtx);
            auto it = cache.find(key);
            if (it != cache.end()) { cached_entry = it->second; found = true; }
        }

        memory::dims src_dims = {N, C_in, H_in, W_in};
        memory::dims dst_dims = {N, C_out, H_out, W_out};
        // deconv weights in logical OIHW order; the strides below realize the
        // user's IOHW grad_weight buffer (same transposed view as fwd weights).
        memory::dims weights_dims, user_gw_strides;
        if (groups > 1) {
            weights_dims = {groups, C_out_g, C_in_g, kH, kW};
            user_gw_strides = {C_in_g * C_out_g * kH * kW, kH * kW,
                               C_out_g * kH * kW, kW, 1};
        } else {
            weights_dims = {C_out, C_in, kH, kW};
            user_gw_strides = {kH * kW, C_out * kH * kW, kW, 1};
        }

        if (!found) {
            auto src_md = memory::desc(src_dims, memory::data_type::f32, memory::format_tag::any);
            auto dst_md = memory::desc(dst_dims, memory::data_type::f32, memory::format_tag::any);
            auto weights_md = memory::desc(weights_dims, memory::data_type::f32, memory::format_tag::any);

            memory::dims strides_dims = {stride[0], stride[1]};
            memory::dims dilates_dims = {dilation[0] - 1, dilation[1] - 1};
            memory::dims padding_l_dims = {padding[0], padding[1]};
            memory::dims padding_r_dims = {padding[0] - output_padding[0],
                                           padding[1] - output_padding[1]};

            auto fwd_pd = deconvolution_forward::primitive_desc(
                eng, prop_kind::forward_training, algorithm::deconvolution_direct,
                src_md, weights_md, dst_md,
                strides_dims, dilates_dims, padding_l_dims, padding_r_dims);
            auto bwd_pd = deconvolution_backward_weights::primitive_desc(
                eng, algorithm::deconvolution_direct,
                src_md, weights_md, dst_md,
                strides_dims, dilates_dims, padding_l_dims, padding_r_dims, fwd_pd);
            cached_entry = {fwd_pd, bwd_pd, deconvolution_backward_weights(bwd_pd)};
            std::lock_guard<std::mutex> lock(mtx);
            cache.insert({key, cached_entry});
        }

        auto& prim = cached_entry.prim;
        auto& pd = cached_entry.pd;
        auto expected_src_md = pd.src_desc();
        auto expected_diff_dst_md = pd.diff_dst_desc();
        auto expected_dw_md = pd.diff_weights_desc();

        // 1. src = input
        memory src_mem;
        Storage src_storage;
        auto user_src_md = memory::desc(src_dims, memory::data_type::f32, memory::format_tag::nchw);
        auto user_src_mem = memory(user_src_md, eng, input_c.data_ptr<float>());
        if (expected_src_md != user_src_md) {
            src_storage = Storage(expected_src_md.get_size(), getAllocator(input_c.device().type()));
            src_mem = memory(expected_src_md, eng, src_storage.data());
            reorder(user_src_mem, src_mem).execute(s, user_src_mem, src_mem);
        } else {
            src_mem = user_src_mem;
        }

        // 2. diff_dst = grad_output
        memory diff_dst_mem;
        Storage diff_dst_storage;
        auto user_dst_md = memory::desc(dst_dims, memory::data_type::f32, memory::format_tag::nchw);
        auto user_dst_mem = memory(user_dst_md, eng, go_c.data_ptr<float>());
        if (expected_diff_dst_md != user_dst_md) {
            diff_dst_storage = Storage(expected_diff_dst_md.get_size(), getAllocator(go_c.device().type()));
            diff_dst_mem = memory(expected_diff_dst_md, eng, diff_dst_storage.data());
            reorder(user_dst_mem, diff_dst_mem).execute(s, user_dst_mem, diff_dst_mem);
        } else {
            diff_dst_mem = user_dst_mem;
        }

        // 3. diff_weights into oneDNN's layout, then reorder to user IOHW.
        Storage dw_storage(expected_dw_md.get_size(), getAllocator(grad_weight.device().type()));
        memory dw_mem(expected_dw_md, eng, dw_storage.data());

        std::unordered_map<int, memory> args;
        args.insert({DNNL_ARG_SRC, src_mem});
        args.insert({DNNL_ARG_DIFF_DST, diff_dst_mem});
        args.insert({DNNL_ARG_DIFF_WEIGHTS, dw_mem});

        Storage scratch_storage_handle;
        if (pd.scratchpad_desc().get_size() > 0) {
            scratch_storage_handle = Storage(pd.scratchpad_desc().get_size(),
                                             getAllocator(grad_weight.device().type()));
            args.insert({DNNL_ARG_SCRATCHPAD,
                         memory(pd.scratchpad_desc(), eng, scratch_storage_handle.data())});
        }

        prim.execute(s, args);

        auto user_gw_md = memory::desc(weights_dims, memory::data_type::f32, user_gw_strides);
        auto user_gw_mem = memory(user_gw_md, eng, grad_weight.data_ptr<float>());
        reorder(dw_mem, user_gw_mem).execute(s, dw_mem, user_gw_mem);

        s.wait();
        return true;
    } catch (dnnl::error& e) {
        if (std::getenv("TP_DBG_DECONV"))
            std::cerr << "[deconv2d bwd_w] dnnl error: " << e.what() << std::endl;
        return false;
    } catch (...) {
        return false;
    }
}
#endif // USE_ONEDNN

#ifdef USE_ONEDNN
static bool conv_transpose3d_grad_weight_onednn(const Tensor& grad_output, const Tensor& input, const Tensor& weight,
                                                const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                                                const std::vector<int64_t>& output_padding, const std::vector<int64_t>& dilation,
                                                int64_t groups, Tensor& grad_weight) {
    if (!OneDNNContext::is_enabled()) return false;
    if (input.dtype() != DType::Float32) return false;

    try {
        auto& eng = OneDNNContext::get_engine();
        auto& s = OneDNNContext::get_stream();

        Tensor input_c = input.contiguous();
        Tensor go_c = grad_output.contiguous();

        const int64_t N = input_c.size(0), C_in = input_c.size(1);
        const int64_t D_in = input_c.size(2), H_in = input_c.size(3), W_in = input_c.size(4);
        const int64_t C_out = go_c.size(1);
        const int64_t D_out = go_c.size(2), H_out = go_c.size(3), W_out = go_c.size(4);
        const int64_t kD = weight.size(2), kH = weight.size(3), kW = weight.size(4);
        const int64_t C_out_g = weight.size(1), C_in_g = C_in / groups;

        ConvKey key;
        key.n = N; key.ic = C_in; key.ih = H_in; key.iw = W_in;
        key.oc = C_out; key.kh = kH; key.kw = kW;
        key.oh = H_out; key.ow = W_out;
        key.sh = stride[1]; key.sw = stride[2];
        key.ph_t = padding[1]; key.ph_b = padding[1] - output_padding[1];
        key.pw_l = padding[2]; key.pw_r = padding[2] - output_padding[2];
        key.dh = dilation[1]; key.dw = dilation[2];
        key.id = D_in; key.od = D_out; key.kd = kD;
        key.sd = stride[0]; key.pd_f = padding[0]; key.pd_k = padding[0] - output_padding[0];
        key.dd = dilation[0];
        key.groups = groups;
        key.has_bias = false;
        key.fused_relu = false;
        key.type = 7; // Deconv3d bwd weights

        struct CachedDeconv3dBwdW {
            deconvolution_forward::primitive_desc fwd_pd;
            deconvolution_backward_weights::primitive_desc bwd_pd;
            deconvolution_backward_weights prim;
        };
        static std::unordered_map<ConvKey, CachedDeconv3dBwdW> cache;
        static std::mutex mtx;

        CachedDeconv3dBwdW cached_entry;
        bool found = false;
        {
            std::lock_guard<std::mutex> lock(mtx);
            auto it = cache.find(key);
            if (it != cache.end()) { cached_entry = it->second; found = true; }
        }

        memory::dims src_dims = {N, C_in, D_in, H_in, W_in};
        memory::dims dst_dims = {N, C_out, D_out, H_out, W_out};
        memory::dims weights_dims, user_gw_strides;
        if (groups > 1) {
            weights_dims = {groups, C_out_g, C_in_g, kD, kH, kW};
            user_gw_strides = {C_in_g * C_out_g * kD * kH * kW, kD * kH * kW,
                               C_out_g * kD * kH * kW, kH * kW, kW, 1};
        } else {
            weights_dims = {C_out, C_in, kD, kH, kW};
            user_gw_strides = {kD * kH * kW, C_out * kD * kH * kW, kH * kW, kW, 1};
        }

        if (!found) {
            auto src_md = memory::desc(src_dims, memory::data_type::f32, memory::format_tag::any);
            auto dst_md = memory::desc(dst_dims, memory::data_type::f32, memory::format_tag::any);
            auto weights_md = memory::desc(weights_dims, memory::data_type::f32, memory::format_tag::any);

            memory::dims strides_dims = {stride[0], stride[1], stride[2]};
            memory::dims dilates_dims = {dilation[0] - 1, dilation[1] - 1, dilation[2] - 1};
            memory::dims padding_l_dims = {padding[0], padding[1], padding[2]};
            memory::dims padding_r_dims = {padding[0] - output_padding[0],
                                           padding[1] - output_padding[1],
                                           padding[2] - output_padding[2]};

            auto fwd_pd = deconvolution_forward::primitive_desc(
                eng, prop_kind::forward_training, algorithm::deconvolution_direct,
                src_md, weights_md, dst_md,
                strides_dims, dilates_dims, padding_l_dims, padding_r_dims);
            auto bwd_pd = deconvolution_backward_weights::primitive_desc(
                eng, algorithm::deconvolution_direct,
                src_md, weights_md, dst_md,
                strides_dims, dilates_dims, padding_l_dims, padding_r_dims, fwd_pd);
            cached_entry = {fwd_pd, bwd_pd, deconvolution_backward_weights(bwd_pd)};
            std::lock_guard<std::mutex> lock(mtx);
            cache.insert({key, cached_entry});
        }

        auto& prim = cached_entry.prim;
        auto& pd = cached_entry.bwd_pd;
        auto expected_src_md = pd.src_desc();
        auto expected_diff_dst_md = pd.diff_dst_desc();
        auto expected_dw_md = pd.diff_weights_desc();

        memory src_mem;
        Storage src_storage;
        auto user_src_md = memory::desc(src_dims, memory::data_type::f32, memory::format_tag::ncdhw);
        auto user_src_mem = memory(user_src_md, eng, input_c.data_ptr<float>());
        if (expected_src_md != user_src_md) {
            src_storage = Storage(expected_src_md.get_size(), getAllocator(input_c.device().type()));
            src_mem = memory(expected_src_md, eng, src_storage.data());
            reorder(user_src_mem, src_mem).execute(s, user_src_mem, src_mem);
        } else {
            src_mem = user_src_mem;
        }

        memory diff_dst_mem;
        Storage diff_dst_storage;
        auto user_dst_md = memory::desc(dst_dims, memory::data_type::f32, memory::format_tag::ncdhw);
        auto user_dst_mem = memory(user_dst_md, eng, go_c.data_ptr<float>());
        if (expected_diff_dst_md != user_dst_md) {
            diff_dst_storage = Storage(expected_diff_dst_md.get_size(), getAllocator(go_c.device().type()));
            diff_dst_mem = memory(expected_diff_dst_md, eng, diff_dst_storage.data());
            reorder(user_dst_mem, diff_dst_mem).execute(s, user_dst_mem, diff_dst_mem);
        } else {
            diff_dst_mem = user_dst_mem;
        }

        Storage dw_storage(expected_dw_md.get_size(), getAllocator(grad_weight.device().type()));
        memory dw_mem(expected_dw_md, eng, dw_storage.data());

        std::unordered_map<int, memory> args;
        args.insert({DNNL_ARG_SRC, src_mem});
        args.insert({DNNL_ARG_DIFF_DST, diff_dst_mem});
        args.insert({DNNL_ARG_DIFF_WEIGHTS, dw_mem});

        Storage scratch_storage_handle;
        if (pd.scratchpad_desc().get_size() > 0) {
            scratch_storage_handle = Storage(pd.scratchpad_desc().get_size(),
                                             getAllocator(grad_weight.device().type()));
            args.insert({DNNL_ARG_SCRATCHPAD,
                         memory(pd.scratchpad_desc(), eng, scratch_storage_handle.data())});
        }

        prim.execute(s, args);

        auto user_gw_md = memory::desc(weights_dims, memory::data_type::f32, user_gw_strides);
        auto user_gw_mem = memory(user_gw_md, eng, grad_weight.data_ptr<float>());
        reorder(dw_mem, user_gw_mem).execute(s, dw_mem, user_gw_mem);

        s.wait();
        return true;
    } catch (dnnl::error& e) {
        if (std::getenv("TP_DBG_DECONV"))
            std::cerr << "[deconv3d bwd_w] dnnl error: " << e.what() << std::endl;
        return false;
    } catch (...) {
        return false;
    }
}
#endif // USE_ONEDNN

Tensor conv_transpose2d_grad_weight_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight, const std::vector<int64_t>& stride, const std::vector<int64_t>& padding, const std::vector<int64_t>& output_padding, int64_t groups, const std::vector<int64_t>& dilation) {
    // plain conv weight gradient. im2col runs over grad_output (the large tensor),
    // the MM against input (the small one); output_padding rows fall outside the
    // conv windows and correctly do not contribute.
#ifdef USE_ONEDNN
    if (input.dtype() == DType::Float32) {
        Tensor gw = Tensor::empty(static_cast<std::vector<int64_t>>(weight.shape()), input.dtype(), input.device());
        if (conv_transpose2d_grad_weight_onednn(grad_output, input, weight, stride, padding,
                                                output_padding, dilation, groups, gw)) {
            return gw;
        }
    }
#endif // USE_ONEDNN
    return conv2d_grad_weight_cpu_impl(input, grad_output, weight, stride, padding, dilation, groups,
                                       output_padding.empty() ? 0 : output_padding[0],
                                       output_padding.size() < 2 ? 0 : output_padding[1]);
}

Tensor conv_transpose2d_grad_bias_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight, const std::vector<int64_t>& stride, const std::vector<int64_t>& padding, const std::vector<int64_t>& output_padding, int64_t groups, const std::vector<int64_t>& dilation) {
    return conv2d_grad_bias_cpu(grad_output, input, weight, stride, padding, dilation, groups);
}

// ConvTranspose3d Backward (Reuse Conv3d)
Tensor conv_transpose3d_grad_input_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight, const std::vector<int64_t>& stride, const std::vector<int64_t>& padding, const std::vector<int64_t>& output_padding, int64_t groups, const std::vector<int64_t>& dilation) {
    Tensor grad_input = conv3d_cpu(grad_output, weight, Tensor(), stride, padding, dilation, groups);
    if (grad_input.size(2) != input.size(2) || grad_input.size(3) != input.size(3) ||
        grad_input.size(4) != input.size(4)) {
        grad_input = grad_input.slice(2, 0, input.size(2))
                             .slice(3, 0, input.size(3))
                             .slice(4, 0, input.size(4))
                             .contiguous();
    }
    return grad_input;
}

Tensor conv_transpose3d_grad_weight_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight, const std::vector<int64_t>& stride, const std::vector<int64_t>& padding, const std::vector<int64_t>& output_padding, int64_t groups, const std::vector<int64_t>& dilation) {
    if (input.dtype() == DType::Float32) {
#ifdef USE_ONEDNN
        Tensor gw = Tensor::empty(static_cast<std::vector<int64_t>>(weight.shape()), input.dtype(), input.device());
        if (conv_transpose3d_grad_weight_onednn(grad_output, input, weight, stride, padding,
                                                output_padding, dilation, groups, gw)) {
            return gw;
        }
#endif // USE_ONEDNN
    }
    return conv3d_grad_weight_cpu(input, grad_output, weight, stride, padding, dilation, groups);
}

Tensor conv_transpose3d_grad_bias_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight, const std::vector<int64_t>& stride, const std::vector<int64_t>& padding, const std::vector<int64_t>& output_padding, int64_t groups, const std::vector<int64_t>& dilation) {
    return conv3d_grad_bias_cpu(grad_output, input, weight, stride, padding, dilation, groups);
}

// =========================================================================
//
// * unfold / fold: public im2col / col2im entry points wrap the templates
//   unfold_backward / col2im_backward.
// * conv_transpose1d: mapped onto conv_transpose2d exactly the way
//   conv1d_cpu maps onto conv2d (unsqueeze the spatial axis).
//   Float16/BFloat16 are computed in Float32 and cast back.
// =========================================================================

static bool conv_is_low_precision(DType d) {
    return d == DType::Float16 || d == DType::BFloat16;
}

// --- naive direct convolution for Float64 ---------------------------------

template <typename T>
static void slow_conv2d_frame(const T* in, const T* w, const T* bias, T* out,
                              int64_t C_in, int64_t C_out, int64_t groups,
                              int64_t H, int64_t W, int64_t kH, int64_t kW,
                              int64_t sH, int64_t sW, int64_t pH, int64_t pW,
                              int64_t dH, int64_t dW, int64_t OH, int64_t OW,
                              bool fused_relu) {
    const int64_t cg_in = C_in / groups;
    const int64_t cg_out = C_out / groups;
    for (int64_t co = 0; co < C_out; ++co) {
        const int64_t g = co / cg_out;
        const T* w_co = w + co * cg_in * kH * kW;
        for (int64_t oh = 0; oh < OH; ++oh) {
            for (int64_t ow = 0; ow < OW; ++ow) {
                T acc = bias ? bias[co] : static_cast<T>(0);
                for (int64_t ci = 0; ci < cg_in; ++ci) {
                    const T* w_row = w_co + ci * kH * kW;
                    const T* in_c = in + (g * cg_in + ci) * H * W;
                    for (int64_t kh = 0; kh < kH; ++kh) {
                        const int64_t ih = oh * sH - pH + kh * dH;
                        if (ih < 0 || ih >= H) continue;
                        for (int64_t kw = 0; kw < kW; ++kw) {
                            const int64_t iw = ow * sW - pW + kw * dW;
                            if (iw < 0 || iw >= W) continue;
                            acc += w_row[kh * kW + kw] * in_c[ih * W + iw];
                        }
                    }
                }
                if (fused_relu && acc < static_cast<T>(0)) acc = static_cast<T>(0);
                out[(co * OH + oh) * OW + ow] = acc;
            }
        }
    }
}

template <typename T>
static void slow_conv2d_grad_input_frame(const T* go, const T* w, T* gin,
                                         int64_t C_in, int64_t C_out, int64_t groups,
                                         int64_t H, int64_t W, int64_t kH, int64_t kW,
                                         int64_t sH, int64_t sW, int64_t pH, int64_t pW,
                                         int64_t dH, int64_t dW, int64_t OH, int64_t OW) {
    const int64_t cg_in = C_in / groups;
    const int64_t cg_out = C_out / groups;
    std::memset(gin, 0, C_in * H * W * sizeof(T));
    for (int64_t co = 0; co < C_out; ++co) {
        const int64_t g = co / cg_out;
        const T* w_co = w + co * cg_in * kH * kW;
        for (int64_t oh = 0; oh < OH; ++oh) {
            for (int64_t ow = 0; ow < OW; ++ow) {
                const T go_v = go[(co * OH + oh) * OW + ow];
                for (int64_t ci = 0; ci < cg_in; ++ci) {
                    const T* w_row = w_co + ci * kH * kW;
                    T* gin_c = gin + (g * cg_in + ci) * H * W;
                    for (int64_t kh = 0; kh < kH; ++kh) {
                        const int64_t ih = oh * sH - pH + kh * dH;
                        if (ih < 0 || ih >= H) continue;
                        for (int64_t kw = 0; kw < kW; ++kw) {
                            const int64_t iw = ow * sW - pW + kw * dW;
                            if (iw < 0 || iw >= W) continue;
                            gin_c[ih * W + iw] += go_v * w_row[kh * kW + kw];
                        }
                    }
                }
            }
        }
    }
}

// One output-channel row of the weight gradient; parallelised over co so
// distinct threads never touch the same gw slice.
template <typename T>
static void slow_conv2d_grad_weight_outchan(int64_t co, int64_t N,
                                            const T* in, const T* go, T* gw,
                                            int64_t C_in, int64_t C_out, int64_t groups,
                                            int64_t H, int64_t W, int64_t kH, int64_t kW,
                                            int64_t sH, int64_t sW, int64_t pH, int64_t pW,
                                            int64_t dH, int64_t dW, int64_t OH, int64_t OW) {
    const int64_t cg_in = C_in / groups;
    const int64_t cg_out = C_out / groups;
    const int64_t g = co / cg_out;
    const int64_t frame_in = C_in * H * W;
    const int64_t frame_out = C_out * OH * OW;
    T* gw_co = gw + co * cg_in * kH * kW;
    std::memset(gw_co, 0, cg_in * kH * kW * sizeof(T));
    for (int64_t n = 0; n < N; ++n) {
        const T* in_n = in + n * frame_in;
        const T* go_n = go + n * frame_out + co * OH * OW;
        for (int64_t ci = 0; ci < cg_in; ++ci) {
            const T* in_c = in_n + (g * cg_in + ci) * H * W;
            T* gw_row = gw_co + ci * kH * kW;
            for (int64_t kh = 0; kh < kH; ++kh) {
                for (int64_t kw = 0; kw < kW; ++kw) {
                    T acc = static_cast<T>(0);
                    for (int64_t oh = 0; oh < OH; ++oh) {
                        const int64_t ih = oh * sH - pH + kh * dH;
                        if (ih < 0 || ih >= H) continue;
                        for (int64_t ow = 0; ow < OW; ++ow) {
                            const int64_t iw = ow * sW - pW + kw * dW;
                            if (iw < 0 || iw >= W) continue;
                            acc += go_n[oh * OW + ow] * in_c[ih * W + iw];
                        }
                    }
                    gw_row[kh * kW + kw] += acc;
                }
            }
        }
    }
}

template <typename T>
static void slow_conv3d_frame(const T* in, const T* w, const T* bias, T* out,
                              int64_t C_in, int64_t C_out, int64_t groups,
                              int64_t D, int64_t H, int64_t W,
                              int64_t kD, int64_t kH, int64_t kW,
                              int64_t sD, int64_t sH, int64_t sW,
                              int64_t pD, int64_t pH, int64_t pW,
                              int64_t dD, int64_t dH, int64_t dW,
                              int64_t OD, int64_t OH, int64_t OW) {
    const int64_t cg_in = C_in / groups;
    const int64_t cg_out = C_out / groups;
    for (int64_t co = 0; co < C_out; ++co) {
        const int64_t g = co / cg_out;
        const T* w_co = w + co * cg_in * kD * kH * kW;
        for (int64_t od = 0; od < OD; ++od) {
            for (int64_t oh = 0; oh < OH; ++oh) {
                for (int64_t ow = 0; ow < OW; ++ow) {
                    T acc = bias ? bias[co] : static_cast<T>(0);
                    for (int64_t ci = 0; ci < cg_in; ++ci) {
                        const T* w_row = w_co + ci * kD * kH * kW;
                        const T* in_c = in + (g * cg_in + ci) * D * H * W;
                        for (int64_t kd = 0; kd < kD; ++kd) {
                            const int64_t id = od * sD - pD + kd * dD;
                            if (id < 0 || id >= D) continue;
                            for (int64_t kh = 0; kh < kH; ++kh) {
                                const int64_t ih = oh * sH - pH + kh * dH;
                                if (ih < 0 || ih >= H) continue;
                                for (int64_t kw = 0; kw < kW; ++kw) {
                                    const int64_t iw = ow * sW - pW + kw * dW;
                                    if (iw < 0 || iw >= W) continue;
                                    acc += w_row[(kd * kH + kh) * kW + kw] *
                                           in_c[(id * H + ih) * W + iw];
                                }
                            }
                        }
                    }
                    out[((co * OD + od) * OH + oh) * OW + ow] = acc;
                }
            }
        }
    }
}

template <typename T>
static void slow_conv3d_grad_input_frame(const T* go, const T* w, T* gin,
                                         int64_t C_in, int64_t C_out, int64_t groups,
                                         int64_t D, int64_t H, int64_t W,
                                         int64_t kD, int64_t kH, int64_t kW,
                                         int64_t sD, int64_t sH, int64_t sW,
                                         int64_t pD, int64_t pH, int64_t pW,
                                         int64_t dD, int64_t dH, int64_t dW,
                                         int64_t OD, int64_t OH, int64_t OW) {
    const int64_t cg_in = C_in / groups;
    const int64_t cg_out = C_out / groups;
    std::memset(gin, 0, C_in * D * H * W * sizeof(T));
    for (int64_t co = 0; co < C_out; ++co) {
        const int64_t g = co / cg_out;
        const T* w_co = w + co * cg_in * kD * kH * kW;
        for (int64_t od = 0; od < OD; ++od) {
            for (int64_t oh = 0; oh < OH; ++oh) {
                for (int64_t ow = 0; ow < OW; ++ow) {
                    const T go_v = go[((co * OD + od) * OH + oh) * OW + ow];
                    for (int64_t ci = 0; ci < cg_in; ++ci) {
                        const T* w_row = w_co + ci * kD * kH * kW;
                        T* gin_c = gin + (g * cg_in + ci) * D * H * W;
                        for (int64_t kd = 0; kd < kD; ++kd) {
                            const int64_t id = od * sD - pD + kd * dD;
                            if (id < 0 || id >= D) continue;
                            for (int64_t kh = 0; kh < kH; ++kh) {
                                const int64_t ih = oh * sH - pH + kh * dH;
                                if (ih < 0 || ih >= H) continue;
                                for (int64_t kw = 0; kw < kW; ++kw) {
                                    const int64_t iw = ow * sW - pW + kw * dW;
                                    if (iw < 0 || iw >= W) continue;
                                    gin_c[(id * H + ih) * W + iw] +=
                                        go_v * w_row[(kd * kH + kh) * kW + kw];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

template <typename T>
static void slow_conv3d_grad_weight_outchan(int64_t co, int64_t N,
                                            const T* in, const T* go, T* gw,
                                            int64_t C_in, int64_t C_out, int64_t groups,
                                            int64_t D, int64_t H, int64_t W,
                                            int64_t kD, int64_t kH, int64_t kW,
                                            int64_t sD, int64_t sH, int64_t sW,
                                            int64_t pD, int64_t pH, int64_t pW,
                                            int64_t dD, int64_t dH, int64_t dW,
                                            int64_t OD, int64_t OH, int64_t OW) {
    const int64_t cg_in = C_in / groups;
    const int64_t cg_out = C_out / groups;
    const int64_t g = co / cg_out;
    const int64_t frame_in = C_in * D * H * W;
    const int64_t frame_out = C_out * OD * OH * OW;
    T* gw_co = gw + co * cg_in * kD * kH * kW;
    std::memset(gw_co, 0, cg_in * kD * kH * kW * sizeof(T));
    for (int64_t n = 0; n < N; ++n) {
        const T* in_n = in + n * frame_in;
        const T* go_n = go + n * frame_out + co * OD * OH * OW;
        for (int64_t ci = 0; ci < cg_in; ++ci) {
            const T* in_c = in_n + (g * cg_in + ci) * D * H * W;
            T* gw_row = gw_co + ci * kD * kH * kW;
            for (int64_t kd = 0; kd < kD; ++kd) {
                for (int64_t kh = 0; kh < kH; ++kh) {
                    for (int64_t kw = 0; kw < kW; ++kw) {
                        T acc = static_cast<T>(0);
                        for (int64_t od = 0; od < OD; ++od) {
                            const int64_t id = od * sD - pD + kd * dD;
                            if (id < 0 || id >= D) continue;
                            for (int64_t oh = 0; oh < OH; ++oh) {
                                const int64_t ih = oh * sH - pH + kh * dH;
                                if (ih < 0 || ih >= H) continue;
                                for (int64_t ow = 0; ow < OW; ++ow) {
                                    const int64_t iw = ow * sW - pW + kw * dW;
                                    if (iw < 0 || iw >= W) continue;
                                    acc += go_n[(od * OH + oh) * OW + ow] *
                                           in_c[(id * H + ih) * W + iw];
                                }
                            }
                        }
                        gw_row[(kd * kH + kh) * kW + kw] += acc;
                    }
                }
            }
        }
    }
}

template <typename T>
static void conv_transpose2d_naive_frame(const T* in, const T* w, const T* bias, T* out,
                                         int64_t C_in, int64_t C_out_group, int64_t groups,
                                         int64_t H_in, int64_t W_in, int64_t kH, int64_t kW,
                                         int64_t sH, int64_t sW, int64_t pH, int64_t pW,
                                         int64_t dH, int64_t dW,
                                         int64_t H_out, int64_t W_out) {
    const int64_t C_in_group = C_in / groups;
    const int64_t C_out = C_out_group * groups;
    const int64_t out_frame = C_out * H_out * W_out;
    if (bias) {
        for (int64_t c = 0; c < C_out; ++c) {
            T b = bias[c];
            T* out_c = out + c * H_out * W_out;
            for (int64_t i = 0; i < H_out * W_out; ++i) out_c[i] = b;
        }
    } else {
        std::memset(out, 0, out_frame * sizeof(T));
    }
    for (int64_t g = 0; g < groups; ++g) {
        for (int64_t ci = 0; ci < C_in_group; ++ci) {
            const int64_t c_in = g * C_in_group + ci;
            const T* in_c = in + c_in * H_in * W_in;
            const T* w_c = w + c_in * C_out_group * kH * kW;
            for (int64_t h_in = 0; h_in < H_in; ++h_in) {
                for (int64_t w_in = 0; w_in < W_in; ++w_in) {
                    const T v = in_c[h_in * W_in + w_in];
                    for (int64_t co_i = 0; co_i < C_out_group; ++co_i) {
                        T* out_co = out + (g * C_out_group + co_i) * H_out * W_out;
                        const T* w_co = w_c + co_i * kH * kW;
                        for (int64_t kh = 0; kh < kH; ++kh) {
                            const int64_t h_out = h_in * sH + kh * dH - pH;
                            if (h_out < 0 || h_out >= H_out) continue;
                            for (int64_t kw = 0; kw < kW; ++kw) {
                                const int64_t w_out = w_in * sW + kw * dW - pW;
                                if (w_out < 0 || w_out >= W_out) continue;
                                out_co[h_out * W_out + w_out] += v * w_co[kh * kW + kw];
                            }
                        }
                    }
                }
            }
        }
    }
}

template <typename T>
static void conv_transpose3d_naive_frame(const T* in, const T* w, const T* bias, T* out,
                                         int64_t C_in, int64_t C_out_group, int64_t groups,
                                         int64_t D_in, int64_t H_in, int64_t W_in,
                                         int64_t kD, int64_t kH, int64_t kW,
                                         int64_t sD, int64_t sH, int64_t sW,
                                         int64_t pD, int64_t pH, int64_t pW,
                                         int64_t dD, int64_t dH, int64_t dW,
                                         int64_t D_out, int64_t H_out, int64_t W_out) {
    const int64_t C_in_group = C_in / groups;
    const int64_t C_out = C_out_group * groups;
    const int64_t out_spatial = D_out * H_out * W_out;
    if (bias) {
        for (int64_t c = 0; c < C_out; ++c) {
            T b = bias[c];
            T* out_c = out + c * out_spatial;
            for (int64_t i = 0; i < out_spatial; ++i) out_c[i] = b;
        }
    } else {
        std::memset(out, 0, C_out * out_spatial * sizeof(T));
    }
    for (int64_t g = 0; g < groups; ++g) {
        for (int64_t ci = 0; ci < C_in_group; ++ci) {
            const int64_t c_in = g * C_in_group + ci;
            const T* in_c = in + c_in * D_in * H_in * W_in;
            const T* w_c = w + c_in * C_out_group * kD * kH * kW;
            for (int64_t d_in = 0; d_in < D_in; ++d_in) {
                for (int64_t h_in = 0; h_in < H_in; ++h_in) {
                    for (int64_t w_in = 0; w_in < W_in; ++w_in) {
                        const T v = in_c[(d_in * H_in + h_in) * W_in + w_in];
                        for (int64_t co_i = 0; co_i < C_out_group; ++co_i) {
                            T* out_co = out + (g * C_out_group + co_i) * out_spatial;
                            const T* w_co = w_c + co_i * kD * kH * kW;
                            for (int64_t kd = 0; kd < kD; ++kd) {
                                const int64_t d_out = d_in * sD + kd * dD - pD;
                                if (d_out < 0 || d_out >= D_out) continue;
                                for (int64_t kh = 0; kh < kH; ++kh) {
                                    const int64_t h_out = h_in * sH + kh * dH - pH;
                                    if (h_out < 0 || h_out >= H_out) continue;
                                    for (int64_t kw = 0; kw < kW; ++kw) {
                                        const int64_t w_out = w_in * sW + kw * dW - pW;
                                        if (w_out < 0 || w_out >= W_out) continue;
                                        out_co[(d_out * H_out + h_out) * W_out + w_out] +=
                                            v * w_co[(kd * kH + kh) * kW + kw];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// --- public Float64 / low-precision entry glue ------------------------------

static Tensor slow_conv2d_forward(const Tensor& input_arg, const Tensor& weight_arg, const Tensor& bias_arg,
                                  const std::vector<int64_t>& stride,
                                  const std::vector<int64_t>& padding,
                                  const std::vector<int64_t>& dilation,
                                  int64_t groups, bool fused_relu) {
    Tensor input = input_arg.is_contiguous() ? input_arg : input_arg.contiguous();
    Tensor weight = weight_arg.is_contiguous() ? weight_arg : weight_arg.contiguous();
    Tensor bias = (bias_arg.defined() && bias_arg.numel() > 0 && !bias_arg.is_contiguous())
                      ? bias_arg.contiguous()
                      : bias_arg;
    const int64_t N = input.size(0), C_in = input.size(1), H = input.size(2), W = input.size(3);
    const int64_t C_out = weight.size(0), cg_in = weight.size(1);
    const int64_t kH = weight.size(2), kW = weight.size(3);
    const int64_t OH = (H + 2 * padding[0] - dilation[0] * (kH - 1) - 1) / stride[0] + 1;
    const int64_t OW = (W + 2 * padding[1] - dilation[1] * (kW - 1) - 1) / stride[1] + 1;
    Tensor out = Tensor::empty({N, C_out, OH, OW}, input.dtype(), input.device());
    const double* in_p = input.data_ptr<double>();
    const double* w_p = weight.data_ptr<double>();
    const double* b_p = (bias.defined() && bias.numel() > 0) ? bias.data_ptr<double>() : nullptr;
    double* out_p = out.data_ptr<double>();
    const int64_t frame = C_in * H * W, out_frame = C_out * OH * OW;
    parallel_for(0, N, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t n = begin; n < end; ++n)
            slow_conv2d_frame<double>(in_p + n * frame, w_p, b_p, out_p + n * out_frame,
                                      C_in, C_out, groups, H, W, kH, kW,
                                      stride[0], stride[1], padding[0], padding[1],
                                      dilation[0], dilation[1], OH, OW, fused_relu);
    });
    return out;
}

static Tensor slow_conv2d_grad_input(const Tensor& grad_output_arg, const Tensor& input, const Tensor& weight_arg,
                                     const std::vector<int64_t>& stride,
                                     const std::vector<int64_t>& padding,
                                     const std::vector<int64_t>& dilation,
                                     int64_t groups) {
    Tensor grad_output = grad_output_arg.is_contiguous() ? grad_output_arg : grad_output_arg.contiguous();
    Tensor weight = weight_arg.is_contiguous() ? weight_arg : weight_arg.contiguous();
    const int64_t N = input.size(0), C_in = input.size(1), H = input.size(2), W = input.size(3);
    const int64_t C_out = weight.size(0), kH = weight.size(2), kW = weight.size(3);
    const int64_t OH = grad_output.size(2), OW = grad_output.size(3);
    Tensor gin = Tensor::empty(input.shape(), input.dtype(), input.device());
    const double* go_p = grad_output.data_ptr<double>();
    const double* w_p = weight.data_ptr<double>();
    double* gin_p = gin.data_ptr<double>();
    const int64_t frame = C_in * H * W, out_frame = C_out * OH * OW;
    parallel_for(0, N, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t n = begin; n < end; ++n)
            slow_conv2d_grad_input_frame<double>(go_p + n * out_frame, w_p, gin_p + n * frame,
                                                 C_in, C_out, groups, H, W, kH, kW,
                                                 stride[0], stride[1], padding[0], padding[1],
                                                 dilation[0], dilation[1], OH, OW);
    });
    return gin;
}

static Tensor slow_conv2d_grad_weight(const Tensor& grad_output_arg, const Tensor& input_arg, const Tensor& weight,
                                      const std::vector<int64_t>& stride,
                                      const std::vector<int64_t>& padding,
                                      const std::vector<int64_t>& dilation,
                                      int64_t groups) {
    Tensor grad_output = grad_output_arg.is_contiguous() ? grad_output_arg : grad_output_arg.contiguous();
    Tensor input = input_arg.is_contiguous() ? input_arg : input_arg.contiguous();
    const int64_t N = input.size(0), C_in = input.size(1), H = input.size(2), W = input.size(3);
    const int64_t C_out = weight.size(0), kH = weight.size(2), kW = weight.size(3);
    const int64_t OH = grad_output.size(2), OW = grad_output.size(3);
    Tensor gw = Tensor::zeros(weight.shape(), weight.dtype(), weight.device());
    const double* go_p = grad_output.data_ptr<double>();
    const double* in_p = input.data_ptr<double>();
    double* gw_p = gw.data_ptr<double>();
    parallel_for(0, C_out, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t co = begin; co < end; ++co)
            slow_conv2d_grad_weight_outchan<double>(co, N, in_p, go_p, gw_p,
                                                    C_in, C_out, groups, H, W, kH, kW,
                                                    stride[0], stride[1], padding[0], padding[1],
                                                    dilation[0], dilation[1], OH, OW);
    });
    return gw;
}

static Tensor slow_conv3d_forward(const Tensor& input_arg, const Tensor& weight_arg, const Tensor& bias_arg,
                                  const std::vector<int64_t>& stride,
                                  const std::vector<int64_t>& padding,
                                  const std::vector<int64_t>& dilation,
                                  int64_t groups) {
    Tensor input = input_arg.is_contiguous() ? input_arg : input_arg.contiguous();
    Tensor weight = weight_arg.is_contiguous() ? weight_arg : weight_arg.contiguous();
    Tensor bias = (bias_arg.defined() && bias_arg.numel() > 0 && !bias_arg.is_contiguous())
                      ? bias_arg.contiguous()
                      : bias_arg;
    const int64_t N = input.size(0), C_in = input.size(1);
    const int64_t D = input.size(2), H = input.size(3), W = input.size(4);
    const int64_t C_out = weight.size(0);
    const int64_t kD = weight.size(2), kH = weight.size(3), kW = weight.size(4);
    const int64_t OD = (D + 2 * padding[0] - dilation[0] * (kD - 1) - 1) / stride[0] + 1;
    const int64_t OH = (H + 2 * padding[1] - dilation[1] * (kH - 1) - 1) / stride[1] + 1;
    const int64_t OW = (W + 2 * padding[2] - dilation[2] * (kW - 1) - 1) / stride[2] + 1;
    Tensor out = Tensor::empty({N, C_out, OD, OH, OW}, input.dtype(), input.device());
    const double* in_p = input.data_ptr<double>();
    const double* w_p = weight.data_ptr<double>();
    const double* b_p = (bias.defined() && bias.numel() > 0) ? bias.data_ptr<double>() : nullptr;
    double* out_p = out.data_ptr<double>();
    const int64_t frame = C_in * D * H * W, out_frame = C_out * OD * OH * OW;
    parallel_for(0, N, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t n = begin; n < end; ++n)
            slow_conv3d_frame<double>(in_p + n * frame, w_p, b_p, out_p + n * out_frame,
                                      C_in, C_out, groups, D, H, W, kD, kH, kW,
                                      stride[0], stride[1], stride[2],
                                      padding[0], padding[1], padding[2],
                                      dilation[0], dilation[1], dilation[2],
                                      OD, OH, OW);
    });
    return out;
}

static Tensor slow_conv3d_grad_input(const Tensor& grad_output_arg, const Tensor& input, const Tensor& weight_arg,
                                     const std::vector<int64_t>& stride,
                                     const std::vector<int64_t>& padding,
                                     const std::vector<int64_t>& dilation,
                                     int64_t groups) {
    Tensor grad_output = grad_output_arg.is_contiguous() ? grad_output_arg : grad_output_arg.contiguous();
    Tensor weight = weight_arg.is_contiguous() ? weight_arg : weight_arg.contiguous();
    const int64_t N = input.size(0), C_in = input.size(1);
    const int64_t D = input.size(2), H = input.size(3), W = input.size(4);
    const int64_t C_out = weight.size(0);
    const int64_t kD = weight.size(2), kH = weight.size(3), kW = weight.size(4);
    const int64_t OD = grad_output.size(2), OH = grad_output.size(3), OW = grad_output.size(4);
    Tensor gin = Tensor::empty(input.shape(), input.dtype(), input.device());
    const double* go_p = grad_output.data_ptr<double>();
    const double* w_p = weight.data_ptr<double>();
    double* gin_p = gin.data_ptr<double>();
    const int64_t frame = C_in * D * H * W, out_frame = C_out * OD * OH * OW;
    parallel_for(0, N, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t n = begin; n < end; ++n)
            slow_conv3d_grad_input_frame<double>(go_p + n * out_frame, w_p, gin_p + n * frame,
                                                 C_in, C_out, groups, D, H, W, kD, kH, kW,
                                                 stride[0], stride[1], stride[2],
                                                 padding[0], padding[1], padding[2],
                                                 dilation[0], dilation[1], dilation[2],
                                                 OD, OH, OW);
    });
    return gin;
}

static Tensor slow_conv3d_grad_weight(const Tensor& grad_output_arg, const Tensor& input_arg, const Tensor& weight,
                                      const std::vector<int64_t>& stride,
                                      const std::vector<int64_t>& padding,
                                      const std::vector<int64_t>& dilation,
                                      int64_t groups) {
    Tensor grad_output = grad_output_arg.is_contiguous() ? grad_output_arg : grad_output_arg.contiguous();
    Tensor input = input_arg.is_contiguous() ? input_arg : input_arg.contiguous();
    const int64_t N = input.size(0), C_in = input.size(1);
    const int64_t D = input.size(2), H = input.size(3), W = input.size(4);
    const int64_t C_out = weight.size(0);
    const int64_t kD = weight.size(2), kH = weight.size(3), kW = weight.size(4);
    const int64_t OD = grad_output.size(2), OH = grad_output.size(3), OW = grad_output.size(4);
    Tensor gw = Tensor::zeros(weight.shape(), weight.dtype(), weight.device());
    const double* go_p = grad_output.data_ptr<double>();
    const double* in_p = input.data_ptr<double>();
    double* gw_p = gw.data_ptr<double>();
    parallel_for(0, C_out, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t co = begin; co < end; ++co)
            slow_conv3d_grad_weight_outchan<double>(co, N, in_p, go_p, gw_p,
                                                    C_in, C_out, groups, D, H, W, kD, kH, kW,
                                                    stride[0], stride[1], stride[2],
                                                    padding[0], padding[1], padding[2],
                                                    dilation[0], dilation[1], dilation[2],
                                                    OD, OH, OW);
    });
    return gw;
}

static Tensor conv_transpose2d_naive(const Tensor& input_arg, const Tensor& weight_arg, const Tensor& bias_arg,
                                     const std::vector<int64_t>& stride,
                                     const std::vector<int64_t>& padding,
                                     const std::vector<int64_t>& output_padding,
                                     int64_t groups, const std::vector<int64_t>& dilation) {
    Tensor input = input_arg.contiguous();
    Tensor weight = weight_arg.contiguous();
    Tensor bias = (bias_arg.defined() && bias_arg.numel() > 0 && !bias_arg.is_contiguous())
                      ? bias_arg.contiguous()
                      : bias_arg;
    const int64_t N = input.size(0), C_in = input.size(1), H_in = input.size(2), W_in = input.size(3);
    const int64_t C_out_group = weight.size(1), kH = weight.size(2), kW = weight.size(3);
    const int64_t C_out = C_out_group * groups;
    const int64_t H_out = (H_in - 1) * stride[0] - 2 * padding[0] + dilation[0] * (kH - 1) + output_padding[0] + 1;
    const int64_t W_out = (W_in - 1) * stride[1] - 2 * padding[1] + dilation[1] * (kW - 1) + output_padding[1] + 1;
    Tensor out = Tensor::zeros({N, C_out, H_out, W_out}, input.dtype(), input.device());
    const double* in_p = input.data_ptr<double>();
    const double* w_p = weight.data_ptr<double>();
    const double* b_p = (bias.defined() && bias.numel() > 0) ? bias.data_ptr<double>() : nullptr;
    double* out_p = out.data_ptr<double>();
    const int64_t frame = C_in * H_in * W_in, out_frame = C_out * H_out * W_out;
    parallel_for(0, N, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t n = begin; n < end; ++n)
            conv_transpose2d_naive_frame<double>(in_p + n * frame, w_p, b_p, out_p + n * out_frame,
                                                 C_in, C_out_group, groups, H_in, W_in, kH, kW,
                                                 stride[0], stride[1], padding[0], padding[1],
                                                 dilation[0], dilation[1], H_out, W_out);
    });
    return out;
}

static Tensor conv_transpose3d_naive(const Tensor& input_arg, const Tensor& weight_arg, const Tensor& bias_arg,
                                     const std::vector<int64_t>& stride,
                                     const std::vector<int64_t>& padding,
                                     const std::vector<int64_t>& output_padding,
                                     int64_t groups, const std::vector<int64_t>& dilation) {
    Tensor input = input_arg.contiguous();
    Tensor weight = weight_arg.contiguous();
    Tensor bias = (bias_arg.defined() && bias_arg.numel() > 0 && !bias_arg.is_contiguous())
                      ? bias_arg.contiguous()
                      : bias_arg;
    const int64_t N = input.size(0), C_in = input.size(1);
    const int64_t D_in = input.size(2), H_in = input.size(3), W_in = input.size(4);
    const int64_t C_out_group = weight.size(1);
    const int64_t kD = weight.size(2), kH = weight.size(3), kW = weight.size(4);
    const int64_t C_out = C_out_group * groups;
    const int64_t D_out = (D_in - 1) * stride[0] - 2 * padding[0] + dilation[0] * (kD - 1) + output_padding[0] + 1;
    const int64_t H_out = (H_in - 1) * stride[1] - 2 * padding[1] + dilation[1] * (kH - 1) + output_padding[1] + 1;
    const int64_t W_out = (W_in - 1) * stride[2] - 2 * padding[2] + dilation[2] * (kW - 1) + output_padding[2] + 1;
    Tensor out = Tensor::zeros({N, C_out, D_out, H_out, W_out}, input.dtype(), input.device());
    const double* in_p = input.data_ptr<double>();
    const double* w_p = weight.data_ptr<double>();
    const double* b_p = (bias.defined() && bias.numel() > 0) ? bias.data_ptr<double>() : nullptr;
    double* out_p = out.data_ptr<double>();
    const int64_t frame = C_in * D_in * H_in * W_in, out_frame = C_out * D_out * H_out * W_out;
    parallel_for(0, N, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t n = begin; n < end; ++n)
            conv_transpose3d_naive_frame<double>(in_p + n * frame, w_p, b_p, out_p + n * out_frame,
                                                 C_in, C_out_group, groups, D_in, H_in, W_in,
                                                 kD, kH, kW,
                                                 stride[0], stride[1], stride[2],
                                                 padding[0], padding[1], padding[2],
                                                 dilation[0], dilation[1], dilation[2],
                                                 D_out, H_out, W_out);
    });
    return out;
}

// Generic bias-grad reduction over (N, spatial); works for every dtype that
// has a C++ scalar type.
template <typename T>
static Tensor conv_grad_bias_generic(const Tensor& grad_output) {
    const int64_t N = grad_output.size(0);
    const int64_t C_out = grad_output.size(1);
    const int64_t spatial = grad_output.numel() / (N * C_out);
    Tensor gb = Tensor::zeros({C_out}, grad_output.dtype(), grad_output.device());
    Tensor go_c = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    const T* go_p = go_c.data_ptr<T>();
    T* gb_p = gb.data_ptr<T>();
    parallel_for(0, C_out, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t c = begin; c < end; ++c) {
            double sum = 0.0;
            for (int64_t n = 0; n < N; ++n) {
                const T* ptr = go_p + (n * C_out + c) * spatial;
                for (int64_t i = 0; i < spatial; ++i) sum += static_cast<double>(ptr[i]);
            }
            gb_p[c] = static_cast<T>(sum);
        }
    });
    return gb;
}

// preserve that behavior by upcasting around the Float32 path.


static void im2col_check_args(const char* op, const Tensor& input,
                              const std::vector<int64_t>& kernel_size,
                              const std::vector<int64_t>& dilation,
                              const std::vector<int64_t>& padding,
                              const std::vector<int64_t>& stride) {
    if (kernel_size.size() != 2) TP_THROW(ValueError, op, ": kernel_size must have 2 elements");
    if (dilation.size() != 2) TP_THROW(ValueError, op, ": dilation must have 2 elements");
    if (padding.size() != 2) TP_THROW(ValueError, op, ": padding must have 2 elements");
    if (stride.size() != 2) TP_THROW(ValueError, op, ": stride must have 2 elements");
    if (input.dim() != 3 && input.dim() != 4)
        TP_THROW(ValueError, op, ": expected 3D (unbatched) or 4D input, got ", input.dim(), "D");
}

Tensor im2col_cpu(const Tensor& self, const std::vector<int64_t>& kernel_size,
                  const std::vector<int64_t>& dilation,
                  const std::vector<int64_t>& padding,
                  const std::vector<int64_t>& stride) {
    im2col_check_args("im2col", self, kernel_size, dilation, padding, stride);
    Tensor input = self.contiguous();
    const bool batched = input.dim() == 4;
    const int64_t b = batched ? 1 : 0;
    const int64_t N = batched ? input.size(0) : 1;
    const int64_t C = input.size(b);
    const int64_t H = input.size(b + 1);
    const int64_t W = input.size(b + 2);

    const int64_t OH = (H + 2 * padding[0] - (dilation[0] * (kernel_size[0] - 1) + 1)) / stride[0] + 1;
    const int64_t OW = (W + 2 * padding[1] - (dilation[1] * (kernel_size[1] - 1) + 1)) / stride[1] + 1;
    if (OH <= 0 || OW <= 0)
        TP_THROW(RuntimeError, "im2col: calculated shape is too small (", OH, "x", OW, ")");

    const int64_t CP = C * kernel_size[0] * kernel_size[1];
    const int64_t L = OH * OW;
    Tensor out = Tensor::empty({N, CP, L}, input.dtype(), input.device());

    const int64_t frame = C * H * W;
    const int64_t out_frame = CP * L;
    switch (input.dtype()) {
        case DType::Float32: {
            const float* in_p = input.data_ptr<float>();
            float* out_p = out.data_ptr<float>();
            parallel_for(0, N, 1, [&](int64_t begin, int64_t end) {
                for (int64_t n = begin; n < end; ++n)
                    im2col<float>(in_p + n * frame, C, H, W, kernel_size[0], kernel_size[1],
                                  padding[0], padding[1], stride[0], stride[1],
                                  dilation[0], dilation[1], out_p + n * out_frame);
            });
            break;
        }
        case DType::Float64: {
            const double* in_p = input.data_ptr<double>();
            double* out_p = out.data_ptr<double>();
            parallel_for(0, N, 1, [&](int64_t begin, int64_t end) {
                for (int64_t n = begin; n < end; ++n)
                    im2col<double>(in_p + n * frame, C, H, W, kernel_size[0], kernel_size[1],
                                   padding[0], padding[1], stride[0], stride[1],
                                   dilation[0], dilation[1], out_p + n * out_frame);
            });
            break;
        }
        case DType::Float16: {
            const Half* in_p = input.data_ptr<Half>();
            Half* out_p = out.data_ptr<Half>();
            for (int64_t n = 0; n < N; ++n)
                im2col<Half>(in_p + n * frame, C, H, W, kernel_size[0], kernel_size[1],
                             padding[0], padding[1], stride[0], stride[1],
                             dilation[0], dilation[1], out_p + n * out_frame);
            break;
        }
        case DType::BFloat16: {
            const BFloat16* in_p = input.data_ptr<BFloat16>();
            BFloat16* out_p = out.data_ptr<BFloat16>();
            for (int64_t n = 0; n < N; ++n)
                im2col<BFloat16>(in_p + n * frame, C, H, W, kernel_size[0], kernel_size[1],
                                 padding[0], padding[1], stride[0], stride[1],
                                 dilation[0], dilation[1], out_p + n * out_frame);
            break;
        }
        default:
            TP_THROW(NotImplementedError, "im2col only supports floating point dtypes");
    }
    return batched ? out : out.squeeze(0);
}

static void col2im_compute(const Tensor& self, const std::vector<int64_t>& output_size,
                           const std::vector<int64_t>& kernel_size,
                           const std::vector<int64_t>& dilation,
                           const std::vector<int64_t>& padding,
                           const std::vector<int64_t>& stride, Tensor& out,
                           int64_t& N, int64_t& C, int64_t& H, int64_t& W, bool& batched) {
    if (output_size.size() != 2) TP_THROW(ValueError, "col2im: output_size must have 2 elements");
    if (kernel_size.size() != 2 || dilation.size() != 2 || padding.size() != 2 || stride.size() != 2)
        TP_THROW(ValueError, "col2im: kernel_size/dilation/padding/stride must have 2 elements");
    if (self.dim() != 2 && self.dim() != 3)
        TP_THROW(ValueError, "col2im: expected 2D (unbatched) or 3D input, got ", self.dim(), "D");
    H = output_size[0];
    W = output_size[1];
    const int64_t OH = (H + 2 * padding[0] - (dilation[0] * (kernel_size[0] - 1) + 1)) / stride[0] + 1;
    const int64_t OW = (W + 2 * padding[1] - (dilation[1] * (kernel_size[1] - 1) + 1)) / stride[1] + 1;
    const int64_t CP = self.size(self.dim() - 2);
    if (CP % (kernel_size[0] * kernel_size[1]) != 0)
        TP_THROW(RuntimeError, "col2im: expected size of input's dimension 1 to be divisible by "
                               "prod(kernel_size) but it does not match");
    C = CP / (kernel_size[0] * kernel_size[1]);
    if (self.size(self.dim() - 1) != OH * OW)
        TP_THROW(RuntimeError, "col2im: expected size of input's dimension 2 to match the "
                               "calculated number of patches but it does not match");
    batched = self.dim() == 3;
    N = batched ? self.size(0) : 1;
    out = Tensor::zeros({N, C, H, W}, self.dtype(), self.device());
}


Tensor col2im_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                  const std::vector<int64_t>& kernel_size,
                  const std::vector<int64_t>& dilation,
                  const std::vector<int64_t>& padding,
                  const std::vector<int64_t>& stride) {
    Tensor input = self.contiguous();
    Tensor out;
    int64_t N, C, H, W;
    bool batched;
    col2im_compute(input, output_size, kernel_size, dilation, padding, stride,
                   out, N, C, H, W, batched);
    // Input and output are both contiguous, so the batch can be folded into
    // the channel range and the kernel partitions all of it.
    const int64_t channels = C * N;
    switch (input.dtype()) {
        case DType::Float32: {
            const float* in_p = input.data_ptr<float>();
            float* out_p = out.data_ptr<float>();
            col2im<float>(in_p, channels, H, W, kernel_size[0], kernel_size[1],
                          padding[0], padding[1], stride[0], stride[1],
                          dilation[0], dilation[1], out_p);
            break;
        }
        case DType::Float64: {
            const double* in_p = input.data_ptr<double>();
            double* out_p = out.data_ptr<double>();
            col2im<double>(in_p, channels, H, W, kernel_size[0], kernel_size[1],
                           padding[0], padding[1], stride[0], stride[1],
                           dilation[0], dilation[1], out_p);
            break;
        }
        case DType::Float16: {
            const Half* in_p = input.data_ptr<Half>();
            Half* out_p = out.data_ptr<Half>();
            col2im<Half>(in_p, channels, H, W, kernel_size[0], kernel_size[1],
                         padding[0], padding[1], stride[0], stride[1],
                         dilation[0], dilation[1], out_p);
            break;
        }
        case DType::BFloat16: {
            const BFloat16* in_p = input.data_ptr<BFloat16>();
            BFloat16* out_p = out.data_ptr<BFloat16>();
            col2im<BFloat16>(in_p, channels, H, W, kernel_size[0], kernel_size[1],
                             padding[0], padding[1], stride[0], stride[1],
                             dilation[0], dilation[1], out_p);
            break;
        }
        default:
            TP_THROW(NotImplementedError, "col2im only supports floating point dtypes");
    }
    return batched ? out : out.squeeze(0);
}

Tensor im2col_backward_cpu(const Tensor& grad_output, const std::vector<int64_t>& input_size,
                           const std::vector<int64_t>& kernel_size,
                           const std::vector<int64_t>& dilation,
                           const std::vector<int64_t>& padding,
                           const std::vector<int64_t>& stride) {
    if (input_size.size() != 3 && input_size.size() != 4)
        TP_THROW(ValueError, "im2col_backward: expected input_size with 3 (unbatched) or 4 elements");
    std::vector<int64_t> output_size = {input_size[input_size.size() - 2],
                                        input_size[input_size.size() - 1]};
    return col2im_cpu(grad_output, output_size, kernel_size, dilation, padding, stride);
}

Tensor col2im_backward_cpu(const Tensor& grad_output, const std::vector<int64_t>& input_size,
                           const std::vector<int64_t>& output_size,
                           const std::vector<int64_t>& kernel_size,
                           const std::vector<int64_t>& dilation,
                           const std::vector<int64_t>& padding,
                           const std::vector<int64_t>& stride) {
    // input_size describes the col2im input (N, C*prod(kernel), L); the
    // adjoint is the im2col gather of the incoming gradient.
    return im2col_cpu(grad_output, kernel_size, dilation, padding, stride);
}

// --- conv_transpose1d (mapped onto conv_transpose2d like conv1d_cpu) --------

Tensor conv_transpose1d_cpu(const Tensor& input, const Tensor& weight, const Tensor& bias,
                            const std::vector<int64_t>& stride,
                            const std::vector<int64_t>& padding,
                            const std::vector<int64_t>& output_padding,
                            int64_t groups,
                            const std::vector<int64_t>& dilation) {
    if (input.dim() != 3) TP_THROW(RuntimeError, "conv_transpose1d: Expected 3D input (N, C, L)");
    if (weight.dim() != 3) TP_THROW(RuntimeError, "conv_transpose1d: Expected 3D weight");
    convolution::check_conv_shapes(input, weight, bias, groups, true);

    Tensor in_2d = input.unsqueeze(2);
    Tensor w_2d = weight.unsqueeze(2);

    std::vector<int64_t> s_2d = {1, stride.empty() ? 1 : stride[0]};
    std::vector<int64_t> p_2d = {0, padding.empty() ? 0 : padding[0]};
    std::vector<int64_t> op_2d = {0, output_padding.empty() ? 0 : output_padding[0]};
    std::vector<int64_t> d_2d = {1, dilation.empty() ? 1 : dilation[0]};

    Tensor out_2d = conv_transpose2d_cpu(in_2d, w_2d, bias, s_2d, p_2d, op_2d, groups, d_2d);
    return out_2d.squeeze(2);
}

Tensor conv_transpose1d_grad_input_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight,
                                       const std::vector<int64_t>& stride,
                                       const std::vector<int64_t>& padding,
                                       const std::vector<int64_t>& output_padding,
                                       int64_t groups,
                                       const std::vector<int64_t>& dilation) {
    Tensor go_2d = grad_output.unsqueeze(2);
    Tensor in_2d = input.unsqueeze(2);
    Tensor w_2d = weight.unsqueeze(2);
    std::vector<int64_t> s_2d = {1, stride.empty() ? 1 : stride[0]};
    std::vector<int64_t> p_2d = {0, padding.empty() ? 0 : padding[0]};
    std::vector<int64_t> op_2d = {0, output_padding.empty() ? 0 : output_padding[0]};
    std::vector<int64_t> d_2d = {1, dilation.empty() ? 1 : dilation[0]};
    return conv_transpose2d_grad_input_cpu(go_2d, in_2d, w_2d, s_2d, p_2d, op_2d, groups, d_2d).squeeze(2);
}

Tensor conv_transpose1d_grad_weight_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight,
                                        const std::vector<int64_t>& stride,
                                        const std::vector<int64_t>& padding,
                                        const std::vector<int64_t>& output_padding,
                                        int64_t groups,
                                        const std::vector<int64_t>& dilation) {
    Tensor go_2d = grad_output.unsqueeze(2);
    Tensor in_2d = input.unsqueeze(2);
    Tensor w_2d = weight.unsqueeze(2);
    std::vector<int64_t> s_2d = {1, stride.empty() ? 1 : stride[0]};
    std::vector<int64_t> p_2d = {0, padding.empty() ? 0 : padding[0]};
    std::vector<int64_t> op_2d = {0, output_padding.empty() ? 0 : output_padding[0]};
    std::vector<int64_t> d_2d = {1, dilation.empty() ? 1 : dilation[0]};
    return conv_transpose2d_grad_weight_cpu(go_2d, in_2d, w_2d, s_2d, p_2d, op_2d, groups, d_2d).squeeze(2);
}

Tensor conv_transpose1d_grad_bias_cpu(const Tensor& grad_output, const Tensor& input, const Tensor& weight,
                                      const std::vector<int64_t>& stride,
                                      const std::vector<int64_t>& padding,
                                      const std::vector<int64_t>& output_padding,
                                      int64_t groups,
                                      const std::vector<int64_t>& dilation) {
    Tensor go_2d = grad_output.unsqueeze(2);
    Tensor in_2d = input.unsqueeze(2);
    Tensor w_2d = weight.unsqueeze(2);
    std::vector<int64_t> s_2d = {1, stride.empty() ? 1 : stride[0]};
    std::vector<int64_t> p_2d = {0, padding.empty() ? 0 : padding[0]};
    std::vector<int64_t> op_2d = {0, output_padding.empty() ? 0 : output_padding[0]};
    std::vector<int64_t> d_2d = {1, dilation.empty() ? 1 : dilation[0]};
    return conv_transpose2d_grad_bias_cpu(go_2d, in_2d, w_2d, s_2d, p_2d, op_2d, groups, d_2d);
}

// --- MKLDNN kernels: to_mkldnn, mkldnn_linear, mkldnn_convolution ---
//
// These wrap the oneDNN primitives exposed through the dispatcher.  The
// blocked-layout metadata (dnnl::memory::desc) travels on the tensor via
// TensorImpl::onednn_md so that consecutive mkldnn ops reuse the engine
// layout without repeated reorders.

#ifdef USE_ONEDNN

// Map dimension count to the plain row-major format tag oneDNN expects for a
// dense contiguous buffer.
static dnnl::memory::format_tag plain_format_tag(int64_t ndims) {
    switch (ndims) {
        case 1: return dnnl::memory::format_tag::a;
        case 2: return dnnl::memory::format_tag::ab;
        case 3: return dnnl::memory::format_tag::abc;
        case 4: return dnnl::memory::format_tag::abcd;
        case 5: return dnnl::memory::format_tag::abcde;
        case 6: return dnnl::memory::format_tag::abcdef;
        default: return dnnl::memory::format_tag::undef;
    }
}

// to_mkldnn: mark a dense contiguous tensor as oneDNN-managed.  The data
// stays in its plain row-major layout; a plain memory descriptor is stored
// so downstream mkldnn ops route through oneDNN primitives (which resolve
// blocked layouts internally from the plain tag).
static Tensor to_mkldnn_cpu(const Tensor& self, std::optional<DType> dtype) {
    if (!OneDNNContext::is_enabled()) {
        TP_THROW(RuntimeError, "to_mkldnn: oneDNN is not enabled");
    }

    DType out_dt = dtype.value_or(self.dtype());
    if (out_dt != self.dtype()) {
        TP_THROW(RuntimeError, "to_mkldnn: dtype cast is not supported; cast before calling to_mkldnn");
    }

    const dnnl::memory::data_type dt = onednn_conv_dt(self.dtype());
    if (dt == dnnl::memory::data_type::undef) {
        TP_THROW(RuntimeError, "to_mkldnn: unsupported dtype");
    }

    Tensor input = self.contiguous();
    auto dims = input.sizes();

    // Plain-format descriptor: oneDNN primitives resolve blocked layouts
    // internally from this, so no reorder is needed here.
    auto plain_md = dnnl::memory::desc(dims, dt, plain_format_tag(dims.size()));

    // Copy data into a fresh contiguous buffer and tag it with the plain md.
    Tensor output = Tensor::empty(dims, input.dtype(), input.device());
    std::memcpy(output.data_ptr(), input.data_ptr(),
                input.numel() * input.itemsize());

    output.unsafeGetTensorImpl()->set_onednn_md(
        std::make_shared<dnnl::memory::desc>(plain_md));

    return output;
}

// mkldnn_linear: inner product on a blocked-layout input.
// Computes y = x @ w^T + b where x is in oneDNN blocked layout (produced by
// to_mkldnn), w may be dense or blocked, and the result stays blocked.
static Tensor mkldnn_linear_cpu(const Tensor& self, const Tensor& weight,
                                const std::optional<Tensor>& bias) {
    if (!OneDNNContext::is_enabled()) {
        TP_THROW(RuntimeError, "mkldnn_linear: oneDNN is not enabled");
    }

    if (!self.unsafeGetTensorImpl()->has_onednn_md()) {
        TP_THROW(RuntimeError, "mkldnn_linear: input must be in mkldnn layout (call to_mkldnn first)");
    }

    const dnnl::memory::data_type dt = onednn_conv_dt(self.dtype());
    if (dt == dnnl::memory::data_type::undef) {
        TP_THROW(RuntimeError, "mkldnn_linear: unsupported dtype");
    }

    if (self.dim() != 2) {
        TP_THROW(RuntimeError, "mkldnn_linear: input must be 2D");
    }

    int64_t M = self.size(0);
    int64_t K = self.size(1);
    int64_t N = weight.size(0);

    try {
        auto& eng = OneDNNContext::get_engine();
        auto& s = OneDNNContext::get_stream();

        auto src_md = *std::static_pointer_cast<dnnl::memory::desc>(
            self.unsafeGetTensorImpl()->get_onednn_md());

        // Weight descriptor: use the stored blocked md if present, otherwise
        // describe the dense row-major buffer.
        dnnl::memory::desc weights_md;
        bool weight_blocked = weight.unsafeGetTensorImpl()->has_onednn_md();
        if (weight_blocked) {
            weights_md = *std::static_pointer_cast<dnnl::memory::desc>(
                weight.unsafeGetTensorImpl()->get_onednn_md());
        } else {
            weights_md = dnnl::memory::desc(
                {N, K}, dt, dnnl::memory::format_tag::ab);
        }

        bool has_bias = bias.has_value() && bias->defined() && bias->numel() > 0;
        dnnl::memory::desc bias_md;
        if (has_bias) {
            bias_md = dnnl::memory::desc(
                {bias->size(0)}, dnnl::memory::data_type::f32,
                dnnl::memory::format_tag::x);
        }

        dnnl::memory::desc dst_md = dnnl::memory::desc(
            {M, N}, dt, dnnl::memory::format_tag::any);

        dnnl::inner_product_forward::primitive_desc pd;
        if (has_bias) {
            pd = dnnl::inner_product_forward::primitive_desc(
                eng, dnnl::prop_kind::forward_inference,
                src_md, weights_md, bias_md, dst_md);
        } else {
            pd = dnnl::inner_product_forward::primitive_desc(
                eng, dnnl::prop_kind::forward_inference,
                src_md, weights_md, dst_md);
        }

        auto expected_weights_md = pd.weights_desc();
        auto expected_dst_md = pd.dst_desc();

        // Reorder weight if its layout differs from what the primitive expects.
        dnnl::memory weights_mem;
        Storage reordered_weight_storage;
        if (weights_md == expected_weights_md) {
            weights_mem = dnnl::memory(weights_md, eng, weight.data_ptr());
        } else {
            auto src_mem = dnnl::memory(weights_md, eng, weight.data_ptr());
            size_t req = expected_weights_md.get_size();
            Allocator* allocator = getAllocator(weight.device().type());
            reordered_weight_storage = Storage(req, allocator);
            weights_mem = dnnl::memory(expected_weights_md, eng,
                reordered_weight_storage.data());
            dnnl::reorder(src_mem, weights_mem).execute(s, src_mem, weights_mem);
        }

        // Reorder bias if needed.
        dnnl::memory bias_mem;
        if (has_bias) {
            auto expected_bias_md = pd.bias_desc();
            if (bias_md != expected_bias_md) {
                auto src_mem = dnnl::memory(bias_md, eng, bias->data_ptr());
                bias_mem = dnnl::memory(expected_bias_md, eng);
                dnnl::reorder(src_mem, bias_mem).execute(s, src_mem, bias_mem);
            } else {
                bias_mem = dnnl::memory(bias_md, eng, bias->data_ptr());
            }
        }

        // Allocate output in the resolved blocked layout.
        size_t req_size = expected_dst_md.get_size();
        Allocator* allocator = getAllocator(self.device().type());
        Storage dst_storage(req_size, allocator);

        Tensor output(std::move(dst_storage), {M, N}, self.dtype());

        dnnl::memory src_mem = dnnl::memory(src_md, eng, self.data_ptr());
        dnnl::memory dst_mem = dnnl::memory(expected_dst_md, eng, output.data_ptr());

        std::unordered_map<int, dnnl::memory> args;
        args.insert({DNNL_ARG_SRC, src_mem});
        args.insert({DNNL_ARG_WEIGHTS, weights_mem});
        args.insert({DNNL_ARG_DST, dst_mem});
        if (has_bias) {
            args.insert({DNNL_ARG_BIAS, bias_mem});
        }

        dnnl::memory scratchpad;
        if (pd.scratchpad_desc().get_size() > 0) {
            scratchpad = dnnl::memory(pd.scratchpad_desc(), eng);
            args.insert({DNNL_ARG_SCRATCHPAD, scratchpad});
        }

        dnnl::inner_product_forward(pd).execute(s, args);
        s.wait();

        output.unsafeGetTensorImpl()->set_onednn_md(
            std::make_shared<dnnl::memory::desc>(expected_dst_md));

        return output;
    } catch (dnnl::error& e) {
        TP_THROW(RuntimeError, std::string("mkldnn_linear: oneDNN error: ") + e.what());
    }
}

// mkldnn_convolution: oneDNN convolution with blocked-layout propagation.
// When the input is already blocked (from to_mkldnn), the output is allocated
// in the engine's blocked layout and the descriptor is preserved.  Otherwise
// the layout follows the standard channels-last heuristic.
static Tensor mkldnn_convolution_cpu(const Tensor& self, const Tensor& weight,
                                     const std::optional<Tensor>& bias,
                                     const std::vector<int64_t>& padding,
                                     const std::vector<int64_t>& stride,
                                     const std::vector<int64_t>& dilation,
                                     int64_t groups) {
    if (!OneDNNContext::is_enabled()) {
        TP_THROW(RuntimeError, "mkldnn_convolution: oneDNN is not enabled");
    }

    const dnnl::memory::data_type dt = onednn_conv_dt(self.dtype());
    if (dt == dnnl::memory::data_type::undef || weight.dtype() != self.dtype()) {
        TP_THROW(RuntimeError, "mkldnn_convolution: unsupported dtype or mixed dtypes");
    }

    const bool is_3d = self.dim() == 5;
    const bool input_blocked = self.unsafeGetTensorImpl()->has_onednn_md();

    int64_t spatial = is_3d ? 3 : 2;
    auto pad = expand_param(padding, spatial, "padding");
    auto st = expand_param(stride, spatial, "stride");
    auto dil = expand_param(dilation, spatial, "dilation");

    auto out_size = [](int64_t in, int64_t k, int64_t s, int64_t d,
                       int64_t pl, int64_t pr) -> int64_t {
        return (in + pl + pr - d * (k - 1) - 1) / s + 1;
    };

    Tensor bias_tensor;
    if (bias.has_value()) bias_tensor = bias.value();

    if (is_3d) {
        if (self.dim() != 5 || weight.dim() != 5) {
            TP_THROW(RuntimeError, "mkldnn_convolution: expected 5D input and weight for 3D conv");
        }
        int64_t N = self.size(0), C_in = self.size(1);
        int64_t D_in = self.size(2), H_in = self.size(3), W_in = self.size(4);
        int64_t C_out = weight.size(0);
        int64_t kD = weight.size(2), kH = weight.size(3), kW = weight.size(4);
        if (C_in % groups != 0 || C_out % groups != 0) {
            TP_THROW(RuntimeError, "mkldnn_convolution: channels must be divisible by groups");
        }

        int64_t pD_f, pD_b, pH_t, pH_b, pW_l, pW_r;
        if (pad.size() == 3) {
            pD_f = pD_b = pad[0];
            pH_t = pH_b = pad[1];
            pW_l = pW_r = pad[2];
        } else {
            pD_f = pad[0]; pD_b = pad[1];
            pH_t = pad[2]; pH_b = pad[3];
            pW_l = pad[4]; pW_r = pad[5];
        }

        int64_t D_out = out_size(D_in, kD, st[0], dil[0], pD_f, pD_b);
        int64_t H_out = out_size(H_in, kH, st[1], dil[1], pH_t, pH_b);
        int64_t W_out = out_size(W_in, kW, st[2], dil[2], pW_l, pW_r);
        std::vector<int64_t> out_dims = {N, C_out, D_out, H_out, W_out};

        Tensor output;
        if (input_blocked) {
            // Allocate a plain contiguous output.  conv3d_onednn reorders
            // the input from plain to blocked internally and reorders the
            // result back to plain.  The plain md is preserved so downstream
            // mkldnn ops know to route through oneDNN.
            output = Tensor::empty(out_dims, self.dtype(), self.device());
            auto plain_md = dnnl::memory::desc(
                out_dims, dt, plain_format_tag(out_dims.size()));
            output.unsafeGetTensorImpl()->set_onednn_md(
                std::make_shared<dnnl::memory::desc>(plain_md));
        } else {
            output = Tensor::empty(out_dims, self.dtype(), self.device());
        }

        bool handled = conv3d_onednn(self, weight, bias_tensor, st,
                                     pD_f, pD_b, pH_t, pH_b, pW_l, pW_r,
                                     dil, groups, output);
        if (!handled) {
            TP_THROW(RuntimeError, "mkldnn_convolution: 3D oneDNN conv failed");
        }
        return output;
    } else {
        if (self.dim() != 4 || weight.dim() != 4) {
            TP_THROW(RuntimeError, "mkldnn_convolution: expected 4D input and weight for 2D conv");
        }
        int64_t N = self.size(0), C_in = self.size(1);
        int64_t H_in = self.size(2), W_in = self.size(3);
        int64_t C_out = weight.size(0);
        int64_t kH = weight.size(2), kW = weight.size(3);
        if (C_in % groups != 0 || C_out % groups != 0) {
            TP_THROW(RuntimeError, "mkldnn_convolution: channels must be divisible by groups");
        }

        int64_t pH_t, pH_b, pW_l, pW_r;
        if (pad.size() == 2) {
            pH_t = pH_b = pad[0];
            pW_l = pW_r = pad[1];
        } else {
            pH_t = pad[0]; pH_b = pad[1];
            pW_l = pad[2]; pW_r = pad[3];
        }

        int64_t H_out = out_size(H_in, kH, st[0], dil[0], pH_t, pH_b);
        int64_t W_out = out_size(W_in, kW, st[1], dil[1], pW_l, pW_r);
        std::vector<int64_t> out_dims = {N, C_out, H_out, W_out};

        Tensor output;
        if (input_blocked) {
            // Allocate a plain contiguous output.  conv2d_onednn reorders
            // the input from plain to blocked internally and reorders the
            // result back to plain.  The plain md is preserved so downstream
            // mkldnn ops know to route through oneDNN.
            output = Tensor::empty(out_dims, self.dtype(), self.device());
            auto plain_md = dnnl::memory::desc(
                out_dims, dt, plain_format_tag(out_dims.size()));
            output.unsafeGetTensorImpl()->set_onednn_md(
                std::make_shared<dnnl::memory::desc>(plain_md));
        } else {
            bool use_cl = conv2d_use_channels_last(self, weight);
            if (use_cl) {
                output = empty_channels_last(out_dims, self.dtype(), self.device());
            } else {
                output = Tensor::empty(out_dims, self.dtype(), self.device());
            }
        }

        bool handled = conv2d_onednn(self, weight, bias_tensor, st,
                                     pH_t, pH_b, pW_l, pW_r,
                                     dil, groups, output);
        if (!handled) {
            TP_THROW(RuntimeError, "mkldnn_convolution: 2D oneDNN conv failed");
        }
        return output;
    }
}

// Convert a tensor carrying an onednn_md to a dense tensor with the requested
// dtype.  A plain descriptor already lays the data out contiguously, so the
// copy can be a memcpy; a blocked descriptor is reordered.  The returned
// tensor carries no descriptor.
static Tensor onednn_to_dense(const Tensor& t,
                              std::optional<DType> dst_dtype = std::nullopt) {
    const DType want = dst_dtype.value_or(t.dtype());

    if (!t.unsafeGetTensorImpl()->has_onednn_md()) {
        return t.dtype() == want ? t.contiguous() : t.to(want).contiguous();
    }

    const dnnl::memory::data_type want_dt = onednn_conv_dt(want);
    if (want_dt == dnnl::memory::data_type::undef) {
        TP_THROW(RuntimeError, "onednn_to_dense: unsupported destination dtype");
    }

    auto t_md = *std::static_pointer_cast<dnnl::memory::desc>(
        t.unsafeGetTensorImpl()->get_onednn_md());
    auto dims = t.sizes();
    auto plain_md = dnnl::memory::desc(dims, want_dt, plain_format_tag(dims.size()));

    if (t.dtype() == want && t_md == plain_md) {
        Tensor output = Tensor::empty(dims, want, t.device());
        std::memcpy(output.data_ptr(), t.data_ptr(),
                    t.numel() * t.itemsize());
        return output;
    }

    auto& eng = OneDNNContext::get_engine();
    auto& s = OneDNNContext::get_stream();

    dnnl::memory src_mem = dnnl::memory(t_md, eng, t.data_ptr());
    size_t req_size = plain_md.get_size();
    Allocator* allocator = getAllocator(t.device().type());
    Storage dst_storage(req_size, allocator);
    dnnl::memory dst_mem = dnnl::memory(plain_md, eng, dst_storage.data());

    dnnl::reorder(src_mem, dst_mem).execute(s, src_mem, dst_mem);
    s.wait();

    return Tensor(std::move(dst_storage), dims, want);
}

// Bring an inner-product operand to rank 2 without changing its values.
// A rank-2 operand is returned as is, keeping any descriptor it carries.  A
// higher-rank operand is reordered to a dense buffer and reshaped to
// {rows, cols}; the result has no descriptor and is read as a plain 2D buffer.
static Tensor linear_operand_as_2d(const Tensor& t) {
    if (t.dim() == 2) {
        return t;
    }
    if (t.dim() < 2) {
        TP_THROW(RuntimeError,
                 "mkldnn linear backward: operand must have at least 2 dimensions");
    }
    const int64_t cols = t.size(t.dim() - 1);
    const int64_t rows = t.numel() / cols;
    return onednn_to_dense(t).reshape({rows, cols});
}

// Describe a rank-2 inner-product operand for a oneDNN primitive.  An operand
// that carries a descriptor keeps it; a plain buffer is described row-major.
static dnnl::memory::desc linear_operand_md(const Tensor& t) {
    if (t.unsafeGetTensorImpl()->has_onednn_md()) {
        return *std::static_pointer_cast<dnnl::memory::desc>(
            t.unsafeGetTensorImpl()->get_onednn_md());
    }
    const dnnl::memory::data_type dt = onednn_conv_dt(t.dtype());
    if (dt == dnnl::memory::data_type::undef) {
        TP_THROW(RuntimeError, "mkldnn linear backward: unsupported operand dtype");
    }
    return dnnl::memory::desc({t.size(0), t.size(1)}, dt,
                              dnnl::memory::format_tag::ab);
}

// to_mkldnn_backward: convert an mkldnn-layout gradient to a dense tensor with
// the dtype of the reference input.  The input must itself be dense.
static Tensor to_mkldnn_backward_cpu(const Tensor& grad, const Tensor& input) {
    if (!OneDNNContext::is_enabled()) {
        TP_THROW(RuntimeError, "to_mkldnn_backward: oneDNN is not enabled");
    }
    if (input.unsafeGetTensorImpl()->has_onednn_md()) {
        TP_THROW(RuntimeError, "to_mkldnn_backward: input must be a dense tensor");
    }
    return onednn_to_dense(grad, input.dtype());
}

// mkldnn_linear_backward_input: compute the gradient w.r.t. the input of an
// inner product.  grad_output must be in mkldnn layout; weight is a dense CPU
// float32 tensor.  The result stays in mkldnn layout.
static Tensor mkldnn_linear_backward_input_cpu(
    const std::vector<int64_t>& input_size,
    const Tensor& grad_output,
    const Tensor& weight) {
    if (!OneDNNContext::is_enabled()) {
        TP_THROW(RuntimeError, "mkldnn_linear_backward_input: oneDNN is not enabled");
    }

    if (!grad_output.unsafeGetTensorImpl()->has_onednn_md()) {
        TP_THROW(RuntimeError, "mkldnn_linear_backward_input: grad_output must be in mkldnn layout");
    }
    if (!weight.device().is_cpu() || weight.dtype() != DType::Float32) {
        TP_THROW(RuntimeError, "mkldnn_linear_backward_input: weight must be a dense CPU float32 tensor");
    }
    if (weight.dim() != 2) {
        TP_THROW(RuntimeError, "mkldnn_linear_backward_input: weight must be 2D");
    }
    if (input_size.size() < 2) {
        TP_THROW(RuntimeError, "mkldnn_linear_backward_input: input_size must have at least 2 dimensions");
    }

    const dnnl::memory::data_type dt = onednn_conv_dt(grad_output.dtype());
    if (dt == dnnl::memory::data_type::undef) {
        TP_THROW(RuntimeError, "mkldnn_linear_backward_input: unsupported grad_output dtype");
    }

    // One inner product over a flattened batch: a rank above 2 flattens to
    // {rows, out_features} first.
    Tensor grad_2d = linear_operand_as_2d(grad_output);
    const int64_t rows = grad_2d.size(0);
    const int64_t N = grad_2d.size(1);
    const int64_t K = weight.size(1);
    if (weight.size(0) != N) {
        TP_THROW(RuntimeError, "mkldnn_linear_backward_input: grad_output width does not match weight");
    }

    try {
        auto& eng = OneDNNContext::get_engine();
        auto& s = OneDNNContext::get_stream();

        auto grad_md = linear_operand_md(grad_2d);

        dnnl::memory::desc weights_md = dnnl::memory::desc(
            {N, K}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ab);

        dnnl::memory::desc diff_src_md = dnnl::memory::desc(
            {rows, K}, dt, dnnl::memory::format_tag::any);

        dnnl::inner_product_forward::primitive_desc hint_pd(
            eng, dnnl::prop_kind::forward_inference,
            diff_src_md, weights_md, grad_md);

        dnnl::inner_product_backward_data::primitive_desc bwd_pd(
            eng, diff_src_md, weights_md, grad_md, hint_pd);

        auto expected_diff_src_md = bwd_pd.diff_src_desc();
        auto expected_weights_md = bwd_pd.weights_desc();

        dnnl::memory weights_mem;
        Storage reordered_weight_storage;
        if (weights_md == expected_weights_md) {
            weights_mem = dnnl::memory(weights_md, eng, weight.data_ptr());
        } else {
            auto src_mem = dnnl::memory(weights_md, eng, weight.data_ptr());
            size_t req = expected_weights_md.get_size();
            Allocator* allocator = getAllocator(weight.device().type());
            reordered_weight_storage = Storage(req, allocator);
            weights_mem = dnnl::memory(expected_weights_md, eng,
                reordered_weight_storage.data());
            dnnl::reorder(src_mem, weights_mem).execute(s, src_mem, weights_mem);
        }

        size_t req_size = expected_diff_src_md.get_size();
        Allocator* allocator = getAllocator(grad_output.device().type());
        Storage diff_src_storage(req_size, allocator);

        Tensor grad_input(std::move(diff_src_storage), {rows, K},
                          grad_output.dtype());

        dnnl::memory grad_output_mem = dnnl::memory(grad_md, eng, grad_2d.data_ptr());
        dnnl::memory diff_src_mem = dnnl::memory(expected_diff_src_md, eng, grad_input.data_ptr());

        std::unordered_map<int, dnnl::memory> args;
        args.insert({DNNL_ARG_DIFF_SRC, diff_src_mem});
        args.insert({DNNL_ARG_WEIGHTS, weights_mem});
        args.insert({DNNL_ARG_DIFF_DST, grad_output_mem});

        dnnl::memory scratchpad;
        if (bwd_pd.scratchpad_desc().get_size() > 0) {
            scratchpad = dnnl::memory(bwd_pd.scratchpad_desc(), eng);
            args.insert({DNNL_ARG_SCRATCHPAD, scratchpad});
        }

        dnnl::inner_product_backward_data(bwd_pd).execute(s, args);
        s.wait();

        grad_input.unsafeGetTensorImpl()->set_onednn_md(
            std::make_shared<dnnl::memory::desc>(expected_diff_src_md));

        if (input_size.size() > 2) {
            // The gradient batch was flattened; put it back into the input's
            // shape and keep a layout descriptor on the result.
            Tensor dense = onednn_to_dense(grad_input);
            dense = dense.reshape(input_size);
            dense.unsafeGetTensorImpl()->set_onednn_md(
                std::make_shared<dnnl::memory::desc>(
                    input_size, dt, plain_format_tag(input_size.size())));
            return dense;
        }

        return grad_input;
    } catch (dnnl::error& e) {
        TP_THROW(RuntimeError, std::string("mkldnn_linear_backward_input: oneDNN error: ") + e.what());
    }
}

// mkldnn_linear_backward_weights: compute the gradients w.r.t. the weight and
// bias of an inner product.  grad_output and input must be in mkldnn layout;
// weight is a dense CPU float32 tensor.  The gradients come back dense.
static std::tuple<Tensor, Tensor> mkldnn_linear_backward_weights_cpu(
    const Tensor& grad_output,
    const Tensor& input,
    const Tensor& weight,
    bool bias_defined) {
    if (!OneDNNContext::is_enabled()) {
        TP_THROW(RuntimeError, "mkldnn_linear_backward_weights: oneDNN is not enabled");
    }

    if (!grad_output.unsafeGetTensorImpl()->has_onednn_md()) {
        TP_THROW(RuntimeError, "mkldnn_linear_backward_weights: grad_output must be in mkldnn layout");
    }
    if (!input.unsafeGetTensorImpl()->has_onednn_md()) {
        TP_THROW(RuntimeError, "mkldnn_linear_backward_weights: input must be in mkldnn layout");
    }
    if (!weight.device().is_cpu() || weight.dtype() != DType::Float32) {
        TP_THROW(RuntimeError, "mkldnn_linear_backward_weights: weight must be a dense CPU float32 tensor");
    }
    if (weight.dim() != 2) {
        TP_THROW(RuntimeError, "mkldnn_linear_backward_weights: weight must be 2D");
    }

    const dnnl::memory::data_type dt = onednn_conv_dt(grad_output.dtype());
    if (dt == dnnl::memory::data_type::undef) {
        TP_THROW(RuntimeError, "mkldnn_linear_backward_weights: unsupported grad_output dtype");
    }
    if (input.dtype() != grad_output.dtype()) {
        TP_THROW(RuntimeError, "mkldnn_linear_backward_weights: input and grad_output dtypes differ");
    }

    // Rank above 2 flattens to {rows, features} for a single inner product.
    Tensor grad_2d = linear_operand_as_2d(grad_output);
    Tensor input_2d = linear_operand_as_2d(input);

    const int64_t M = input_2d.size(0);
    const int64_t K = input_2d.size(1);
    const int64_t N = grad_2d.size(1);
    if (grad_2d.size(0) != M || weight.size(0) != N || weight.size(1) != K) {
        TP_THROW(RuntimeError, "mkldnn_linear_backward_weights: operand shapes are inconsistent");
    }

    try {
        auto& eng = OneDNNContext::get_engine();
        auto& s = OneDNNContext::get_stream();

        auto grad_md = linear_operand_md(grad_2d);
        auto input_md = linear_operand_md(input_2d);

        dnnl::memory::desc weights_md = dnnl::memory::desc(
            {N, K}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ab);

        dnnl::memory::desc diff_weights_md = dnnl::memory::desc(
            {N, K}, dt, dnnl::memory::format_tag::any);

        dnnl::memory::desc diff_bias_md;
        if (bias_defined) {
            diff_bias_md = dnnl::memory::desc(
                {N}, dt, dnnl::memory::format_tag::x);
        }

        dnnl::inner_product_forward::primitive_desc hint_pd(
            eng, dnnl::prop_kind::forward_inference,
            input_md, weights_md, grad_md);

        dnnl::inner_product_backward_weights::primitive_desc bwd_pd;
        if (bias_defined) {
            bwd_pd = dnnl::inner_product_backward_weights::primitive_desc(
                eng, input_md, diff_weights_md, diff_bias_md,
                grad_md, hint_pd);
        } else {
            bwd_pd = dnnl::inner_product_backward_weights::primitive_desc(
                eng, input_md, diff_weights_md,
                grad_md, hint_pd);
        }

        auto expected_diff_weights_md = bwd_pd.diff_weights_desc();
        auto expected_diff_bias_md = bwd_pd.diff_bias_desc();

        Allocator* allocator = getAllocator(grad_output.device().type());

        size_t w_req = expected_diff_weights_md.get_size();
        Storage grad_w_storage(w_req, allocator);
        Tensor grad_weight(std::move(grad_w_storage), {N, K}, grad_output.dtype());
        grad_weight.unsafeGetTensorImpl()->set_onednn_md(
            std::make_shared<dnnl::memory::desc>(expected_diff_weights_md));

        Tensor grad_bias;
        Storage grad_b_storage;
        if (bias_defined) {
            size_t b_req = expected_diff_bias_md.get_size();
            grad_b_storage = Storage(b_req, allocator);
            grad_bias = Tensor(std::move(grad_b_storage), {N}, grad_output.dtype());
            grad_bias.unsafeGetTensorImpl()->set_onednn_md(
                std::make_shared<dnnl::memory::desc>(expected_diff_bias_md));
        }

        dnnl::memory input_mem = dnnl::memory(input_md, eng, input_2d.data_ptr());
        dnnl::memory grad_output_mem = dnnl::memory(grad_md, eng, grad_2d.data_ptr());
        dnnl::memory grad_w_mem = dnnl::memory(expected_diff_weights_md, eng, grad_weight.data_ptr());

        std::unordered_map<int, dnnl::memory> args;
        args.insert({DNNL_ARG_SRC, input_mem});
        args.insert({DNNL_ARG_DIFF_WEIGHTS, grad_w_mem});
        args.insert({DNNL_ARG_DIFF_DST, grad_output_mem});

        dnnl::memory grad_b_mem;
        if (bias_defined) {
            grad_b_mem = dnnl::memory(expected_diff_bias_md, eng, grad_bias.data_ptr());
            args.insert({DNNL_ARG_DIFF_BIAS, grad_b_mem});
        }

        dnnl::memory scratchpad;
        if (bwd_pd.scratchpad_desc().get_size() > 0) {
            scratchpad = dnnl::memory(bwd_pd.scratchpad_desc(), eng);
            args.insert({DNNL_ARG_SCRATCHPAD, scratchpad});
        }

        dnnl::inner_product_backward_weights(bwd_pd).execute(s, args);
        s.wait();

        Tensor dense_grad_w = onednn_to_dense(grad_weight);
        // With no bias the primitive leaves the bias gradient empty; report
        // it as a defined zero-dimensional tensor.
        Tensor dense_grad_b = bias_defined
            ? onednn_to_dense(grad_bias)
            : Tensor::empty(std::vector<int64_t>{}, grad_output.dtype(),
                            grad_output.device());

        return std::tuple<Tensor, Tensor>{std::move(dense_grad_w), std::move(dense_grad_b)};
    } catch (dnnl::error& e) {
        TP_THROW(RuntimeError, std::string("mkldnn_linear_backward_weights: oneDNN error: ") + e.what());
    }
}

// mkldnn_linear_backward: combined backward for an inner product.  Dispatches
// to the input and weights backward kernels based on the output mask.
static std::tuple<Tensor, Tensor, Tensor> mkldnn_linear_backward_cpu(
    const Tensor& self,
    const Tensor& grad_output,
    const Tensor& weight,
    const std::vector<bool>& output_mask) {
    if (!OneDNNContext::is_enabled()) {
        TP_THROW(RuntimeError, "mkldnn_linear_backward: oneDNN is not enabled");
    }

    TP_CHECK(output_mask.size() == 3,
             "mkldnn_linear_backward: output_mask must have 3 entries, got ",
             output_mask.size());

    Tensor grad_input;
    Tensor grad_weight;
    Tensor grad_bias;

    bool want_input = output_mask[0];
    bool want_weights = output_mask[1] || output_mask[2];
    bool bias_defined = output_mask[2];

    if (want_input) {
        grad_input = mkldnn_linear_backward_input_cpu(
            self.sizes(), grad_output, weight);
    }

    if (want_weights) {
        auto weights_result = mkldnn_linear_backward_weights_cpu(
            grad_output, self, weight, bias_defined);
        std::tie(grad_weight, grad_bias) = weights_result;
    }

    return std::tuple<Tensor, Tensor, Tensor>{
        std::move(grad_input), std::move(grad_weight), std::move(grad_bias)};
}

#endif // USE_ONEDNN

TENSORPLAY_LIBRARY_IMPL(CPU, ConvKernels) {
    m.impl("conv1d", conv1d_cpu);
    m.impl("conv2d", conv2d_cpu);
    m.impl("conv2d_relu", conv2d_relu_cpu);
    m.impl("conv3d", conv3d_cpu);
    m.impl("conv_transpose2d", conv_transpose2d_cpu);
    m.impl("conv_transpose3d", conv_transpose3d_cpu);

    m.impl("conv2d_grad_input", conv2d_grad_input_cpu);
    m.impl("conv2d_grad_weight", conv2d_grad_weight_cpu);
    m.impl("conv2d_grad_bias", conv2d_grad_bias_cpu);

    m.impl("conv1d_grad_input", conv1d_grad_input_cpu);
    m.impl("conv1d_grad_weight", conv1d_grad_weight_cpu);
    m.impl("conv1d_grad_bias", conv1d_grad_bias_cpu);

    m.impl("conv3d_grad_input", conv3d_grad_input_cpu);
    m.impl("conv3d_grad_weight", conv3d_grad_weight_cpu);
    m.impl("conv3d_grad_bias", conv3d_grad_bias_cpu);

    m.impl("conv_transpose2d_grad_input", conv_transpose2d_grad_input_cpu);
    m.impl("conv_transpose2d_grad_weight", conv_transpose2d_grad_weight_cpu);
    m.impl("conv_transpose2d_grad_bias", conv_transpose2d_grad_bias_cpu);

    m.impl("conv_transpose3d_grad_input", conv_transpose3d_grad_input_cpu);
    m.impl("conv_transpose3d_grad_weight", conv_transpose3d_grad_weight_cpu);
    m.impl("conv_transpose3d_grad_bias", conv_transpose3d_grad_bias_cpu);

    m.impl("conv_transpose1d", conv_transpose1d_cpu);
    m.impl("conv_transpose1d_grad_input", conv_transpose1d_grad_input_cpu);
    m.impl("conv_transpose1d_grad_weight", conv_transpose1d_grad_weight_cpu);
    m.impl("conv_transpose1d_grad_bias", conv_transpose1d_grad_bias_cpu);

    m.impl("im2col", im2col_cpu);
    m.impl("im2col_backward", im2col_backward_cpu);
    m.impl("col2im", col2im_cpu);
    m.impl("col2im_backward", col2im_backward_cpu);

#ifdef USE_ONEDNN
    m.impl("mkldnn_convolution", mkldnn_convolution_cpu);
    m.impl("mkldnn_linear", mkldnn_linear_cpu);
    m.impl("to_mkldnn", to_mkldnn_cpu);
    m.impl("to_mkldnn_backward", to_mkldnn_backward_cpu);
    m.impl("mkldnn_linear_backward_input", mkldnn_linear_backward_input_cpu);
    m.impl("mkldnn_linear_backward_weights", mkldnn_linear_backward_weights_cpu);
    m.impl("mkldnn_linear_backward", mkldnn_linear_backward_cpu);
#endif
}

} // namespace cpu
} // namespace tensorplay
