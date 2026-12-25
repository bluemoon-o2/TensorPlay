// Host kernel for the integer matrix product.
//
// _int_mm multiplies two 8-bit matrices and accumulates in 32 bits, which is
// the shape a quantized linear layer needs before its requantization step.
// When oneDNN is available, dispatch through dnnl::matmul (s8/u8 x s8 -> s32)
// so AVX2/AVX512/VNNI/AMX hardware paths run automatically; fall back to a
// cache-blocked, 4-row unrolled parallel kernel otherwise.

#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "Parallel.h"

#ifdef USE_ONEDNN
#include "OneDNNContext.h"
#include "oneapi/dnnl/dnnl.hpp"
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace tensorplay {
namespace cpu {

namespace {

void check_int_mm_operands(const Tensor& self, const Tensor& mat2) {
    TP_CHECK(self.dim() == 2 && mat2.dim() == 2,
             "_int_mm: expected two matrices but got ", self.dim(), "-D and ",
             mat2.dim(), "-D tensors");
    TP_CHECK(self.size(1) == mat2.size(0),
             "_int_mm: cannot multiply a ", self.size(0), " by ", self.size(1),
             " matrix with a ", mat2.size(0), " by ", mat2.size(1), " matrix");
    TP_CHECK(self.dtype() == DType::Int8 || self.dtype() == DType::UInt8,
             "_int_mm: expected the left operand to be int8 or uint8");
    TP_CHECK(mat2.dtype() == DType::Int8,
             "_int_mm: expected the right operand to be int8");
}

#ifdef USE_ONEDNN
struct IntMMKey {
    bool lhs_unsigned;
    int64_t M;
    int64_t K;
    int64_t N;
    bool operator==(const IntMMKey& o) const {
        return lhs_unsigned == o.lhs_unsigned && M == o.M && K == o.K && N == o.N;
    }
};

struct IntMMKeyHash {
    size_t operator()(const IntMMKey& k) const {
        size_t h = std::hash<bool>{}(k.lhs_unsigned);
        h = h * 31 + std::hash<int64_t>{}(k.M);
        h = h * 31 + std::hash<int64_t>{}(k.K);
        h = h * 31 + std::hash<int64_t>{}(k.N);
        return h;
    }
};

struct IntMMPlan {
    dnnl::matmul prim;
    dnnl::memory::desc src_md;
    dnnl::memory::desc wei_md;
    dnnl::memory::desc dst_md;
};

bool try_onednn_int_mm(const Tensor& lhs, const Tensor& rhs, Tensor& out,
                       int64_t M, int64_t K, int64_t N) {
    if (!OneDNNContext::is_enabled()) return false;
    // Avoid primitive setup overhead for tiny matrices where the blocked loop
    // finishes in microseconds.
    if (M * K * N < 4096) return false;
    try {
        auto& eng = OneDNNContext::get_engine();
        auto& stream = OneDNNContext::get_stream();
        const bool lhs_u8 = lhs.dtype() == DType::UInt8;
        const IntMMKey key{lhs_u8, M, K, N};
        static std::mutex cache_mtx;
        static std::unordered_map<IntMMKey, IntMMPlan, IntMMKeyHash> cache;

        IntMMPlan* plan = nullptr;
        {
            std::lock_guard<std::mutex> lock(cache_mtx);
            auto it = cache.find(key);
            if (it == cache.end()) {
                if (cache.size() >= 256) cache.clear();
                IntMMPlan p;
                const auto src_dt = lhs_u8 ? dnnl::memory::data_type::u8
                                           : dnnl::memory::data_type::s8;
                p.src_md = dnnl::memory::desc(
                    {M, K}, src_dt, dnnl::memory::format_tag::ab);
                p.wei_md = dnnl::memory::desc(
                    {K, N}, dnnl::memory::data_type::s8,
                    dnnl::memory::format_tag::ab);
                p.dst_md = dnnl::memory::desc(
                    {M, N}, dnnl::memory::data_type::s32,
                    dnnl::memory::format_tag::ab);
                dnnl::matmul::primitive_desc pd(eng, p.src_md, p.wei_md, p.dst_md);
                p.prim = dnnl::matmul(pd);
                it = cache.emplace(key, std::move(p)).first;
            }
            plan = &it->second;
        }
        dnnl::memory src_mem(plan->src_md, eng, const_cast<void*>(lhs.data_ptr()));
        dnnl::memory wei_mem(plan->wei_md, eng, const_cast<void*>(rhs.data_ptr()));
        dnnl::memory dst_mem(plan->dst_md, eng, out.data_ptr());
        plan->prim.execute(stream, {
            {DNNL_ARG_SRC, src_mem},
            {DNNL_ARG_WEIGHTS, wei_mem},
            {DNNL_ARG_DST, dst_mem},
        });
        stream.wait();
        return true;
    } catch (...) {
        return false;
    }
}
#endif

template <typename lhs_t>
void int_mm_loop(const Tensor& lhs, const Tensor& rhs, Tensor& out,
                 int64_t M, int64_t K, int64_t N) {
    const lhs_t* a = lhs.data_ptr<lhs_t>();
    const int8_t* b = rhs.data_ptr<int8_t>();
    int32_t* c = out.data_ptr<int32_t>();
    constexpr int64_t kBlockK = 64;
    constexpr int64_t kBlockN = 256;
    parallel::parallel_for(0, M, 1, [&](int64_t begin, int64_t end) {
        int64_t i = begin;
        for (; i < end; ++i) {
            std::memset(c + i * N, 0, sizeof(int32_t) * static_cast<size_t>(N));
        }
        for (int64_t k0 = 0; k0 < K; k0 += kBlockK) {
            const int64_t k1 = std::min(K, k0 + kBlockK);
            for (int64_t n0 = 0; n0 < N; n0 += kBlockN) {
                const int64_t n1 = std::min(N, n0 + kBlockN);
                for (i = begin; i + 3 < end; i += 4) {
                    int32_t* c0 = c + (i + 0) * N;
                    int32_t* c1 = c + (i + 1) * N;
                    int32_t* c2 = c + (i + 2) * N;
                    int32_t* c3 = c + (i + 3) * N;
                    for (int64_t k = k0; k < k1; ++k) {
                        const int32_t a0 = static_cast<int32_t>(a[(i + 0) * K + k]);
                        const int32_t a1 = static_cast<int32_t>(a[(i + 1) * K + k]);
                        const int32_t a2 = static_cast<int32_t>(a[(i + 2) * K + k]);
                        const int32_t a3 = static_cast<int32_t>(a[(i + 3) * K + k]);
                        const int8_t* brow = b + k * N;
                        for (int64_t j = n0; j < n1; ++j) {
                            const int32_t bv = static_cast<int32_t>(brow[j]);
                            c0[j] += a0 * bv;
                            c1[j] += a1 * bv;
                            c2[j] += a2 * bv;
                            c3[j] += a3 * bv;
                        }
                    }
                }
                for (; i < end; ++i) {
                    int32_t* row = c + i * N;
                    for (int64_t k = k0; k < k1; ++k) {
                        const int32_t scale = static_cast<int32_t>(a[i * K + k]);
                        if (scale == 0) continue;
                        const int8_t* brow = b + k * N;
                        for (int64_t j = n0; j < n1; ++j) {
                            row[j] += scale * static_cast<int32_t>(brow[j]);
                        }
                    }
                }
            }
        }
    });
}

}  // namespace

Tensor _int_mm_cpu(const Tensor& self, const Tensor& mat2) {
    check_int_mm_operands(self, mat2);
    const int64_t M = self.size(0);
    const int64_t K = self.size(1);
    const int64_t N = mat2.size(1);
    Tensor out = Tensor::empty({M, N}, DType::Int32, self.device());
    if (out.numel() == 0) return out;
    if (K == 0) return Tensor::zeros({M, N}, DType::Int32, self.device());

    const Tensor lhs = self.contiguous();
    const Tensor rhs = mat2.contiguous();
#ifdef USE_ONEDNN
    if (try_onednn_int_mm(lhs, rhs, out, M, K, N)) {
        return out;
    }
#endif
    if (self.dtype() == DType::Int8) {
        int_mm_loop<int8_t>(lhs, rhs, out, M, K, N);
    } else {
        int_mm_loop<uint8_t>(lhs, rhs, out, M, K, N);
    }
    return out;
}

Tensor& _int_mm_out_cpu(const Tensor& self, const Tensor& mat2, Tensor& out) {
    const Tensor value = _int_mm_cpu(self, mat2);
    TP_CHECK(out.dtype() == DType::Int32,
             "_int_mm: expected an int32 destination");
    const auto target = static_cast<std::vector<int64_t>>(value.shape());
    if (static_cast<std::vector<int64_t>>(out.shape()) != target) {
        out.resize_(target);
    }
    out.copy_(value);
    return out;
}

TENSORPLAY_LIBRARY_IMPL(CPU, IntMMKernels) {
    m.impl("_int_mm", _int_mm_cpu);
    m.impl("_int_mm.out", _int_mm_out_cpu);
}

}  // namespace cpu
}  // namespace tensorplay
