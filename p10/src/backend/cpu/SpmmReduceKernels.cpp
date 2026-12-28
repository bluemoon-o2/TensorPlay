// Entry points for _sparse_mm_reduce_impl and its backward on SparseCPU.
// The arithmetic lives in the per-ISA stub kernels (SpmmReduceKernelsImpl
// .cpp); this file owns validation, the CSR<->CSC bookkeeping and the
// operator registrations.

#include "SparseKernels.h"
#include "cpu/SpmmReduceKernels.h"
#include "Exception.h"
#include "GradMode.h"

#include <array>
#include <string>
#include <tuple>
#include <vector>

namespace tensorplay {
namespace cpu {

namespace {

int get_reduction_enum(const std::string& reduce) {
    if (reduce == "sum") return 0;
    if (reduce == "mean") return 1;
    if (reduce == "amax") return 2;
    if (reduce == "amin") return 3;
    TP_THROW(RuntimeError, "sparse_mm_reduce: unsupported reduce type \"",
             reduce, "\"");
}

void check_spmm_reduce_inputs(const Tensor& self, const Tensor& other,
                                const std::string& reduce) {
    if (!self.is_sparse_csr()) {
        TP_THROW(RuntimeError,
                 "sparse_mm_reduce: expected self to be a sparse CSR "
                 "tensor, got layout ",
                 (self.is_sparse() ? "sparse" : "strided"));
    }
    if (self.dense_dim() != 0) {
        TP_THROW(RuntimeError,
                 "sparse_mm_reduce: expected non-hybrid self tensor");
    }
    if (self.dim() != 2) {
        TP_THROW(RuntimeError,
                 "sparse_mm_reduce: expected self to be a 2-D tensor, got ",
                 self.dim(), "-D tensor");
    }
    if (other.is_sparse()) {
        TP_THROW(RuntimeError,
                 "sparse_mm_reduce: expected other to be a strided tensor, "
                 "got layout ",
                 (other.is_sparse() ? "sparse" : "strided"));
    }
    if (other.dtype() != self.dtype()) {
        TP_THROW(TypeError,
                 "sparse_mm_reduce: self and other must share one dtype");
    }
    if (other.dim() != 2 || other.size(0) != self.size(1)) {
        TP_THROW(RuntimeError,
                 "sparse_mm_reduce: other must be a 2-D tensor whose "
                 "leading dimension matches self.size(1)");
    }
    if (self.device() != other.device()) {
        TP_THROW(DeviceMismatchError,
                 "sparse_mm_reduce: self and other must be on the same "
                 "device");
    }
    // Match the reference contract: prod is declared but not enabled.
    if (reduce == "prod") {
        TP_THROW(RuntimeError,
                 "sparse_mm_reduce: reduce type of prod has not been "
                 "enabled");
    }
}

void check_spmm_reduce_backward_inputs(const Tensor& self,
                                       const Tensor& grad_out,
                                       const Tensor& other) {
    if (!self.is_sparse_csr()) {
        TP_THROW(RuntimeError,
                 "sparse_mm_reduce_backward: expected self to be a sparse "
                 "CSR tensor, got layout ",
                 (self.is_sparse() ? "sparse" : "strided"));
    }
    if (grad_out.is_sparse() ||
        grad_out.dtype() != self.dtype()) {
        TP_THROW(TypeError,
                 "sparse_mm_reduce_backward: grad_out must be a strided "
                 "tensor sharing self's dtype");
    }
    if (grad_out.dim() != 2 || grad_out.size(0) != self.size(0) ||
        grad_out.size(1) != other.size(1)) {
        TP_THROW(RuntimeError,
                 "sparse_mm_reduce_backward: grad_out shape mismatch");
    }
    if (other.is_sparse() ||
        other.dtype() != self.dtype()) {
        TP_THROW(TypeError,
                 "sparse_mm_reduce_backward: other must be a strided tensor "
                 "sharing self's dtype");
    }
    if (other.dim() != 2 || other.size(0) != self.size(1)) {
        TP_THROW(RuntimeError,
                 "sparse_mm_reduce_backward: other shape mismatch");
    }
}

} // namespace

std::tuple<Tensor, Tensor> _sparse_mm_reduce_impl_sparse_csr_cpu(
    const Tensor& self, const Tensor& other, const std::string& reduce) {
    // The fused evaluation works on CSR; other 2-D compressed layouts are
    // expanded to CSR first (blocked layouts unrolled to scalar entries).
    Tensor self_csr = self;
    if (!self.is_sparse_csr() && self.is_sparse_compressed() &&
        self.dim() == 2) {
        self_csr = compressed_to_csr_cpu(self);
    }
    check_spmm_reduce_inputs(self_csr, other, reduce);
    const int op = get_reduction_enum(reduce);

    Tensor crow = self_csr._crow_indices().contiguous();
    Tensor col = self_csr._col_indices().contiguous();
    Tensor val = self_csr._values().contiguous();
    Tensor other_c = other.is_contiguous() ? other : other.contiguous();

    Tensor out = Tensor::zeros({self_csr.size(0), other.size(1)},
                               other.dtype(), other.device());
    Tensor arg_out = Tensor::empty({0}, col.dtype(), col.device());

    const int64_t nnz = self_csr._nnz();
    if (nnz == 0) {
        return std::make_tuple(std::move(out), std::move(arg_out));
    }

    // amax/amin only need the winning indices during autograd.
    const bool need_arg = GradMode::is_enabled() &&
                          (self.requires_grad() || other.requires_grad()) &&
                          (op == 2 || op == 3);
    if (need_arg) {
        arg_out.resize_(static_cast<std::vector<int64_t>>(out.shape()));
        arg_out.fill_(nnz);
    }

    spmm_reduce_stub(DeviceType::CPU, out, arg_out, crow, col, val, other_c,
                     op, need_arg);
    return std::make_tuple(std::move(out), std::move(arg_out));
}

std::tuple<Tensor, Tensor> _sparse_mm_reduce_impl_backward_sparse_csr_cpu(
    const Tensor& self, const Tensor& grad_out, const Tensor& other,
    const std::string& reduce, const Tensor& arg_out,
    const std::vector<bool>& output_mask) {
    check_spmm_reduce_backward_inputs(self, grad_out, other);
    const int op = get_reduction_enum(reduce);
    // The mask names the backward's own two inputs (self, other).  A longer
    // mask is the full forward-input mask of a multi-input op (e.g. sparse
    // addmm), whose matmul operands sit at positions 1 and 2.
    const std::array<bool, 2> mask = {
        output_mask.size() > 2 ? output_mask[1] : output_mask[0],
        output_mask.size() > 2 ? output_mask[2] : output_mask[1]};

Tensor crow = self._crow_indices().contiguous();
    Tensor col = self._col_indices().contiguous();
    Tensor val = self._values().contiguous();
    Tensor grad_out_c = grad_out.is_contiguous() ? grad_out
                                                 : grad_out.contiguous();
    Tensor other_c = other.is_contiguous() ? other : other.contiguous();

    // Linear-time O(M + N + nnz) CSR-to-CSC transpose via 2-pass counting sort.
    // Because CSR rows are visited in ascending order 0..M-1, entries written
    // into each column bucket are automatically ordered by ascending row index.
    Tensor row;
    Tensor ccol;
    Tensor permute;
    if ((op == 0 || op == 1) && (mask[0] || mask[1])) {
        const DType idx_dtype = col.dtype();
        if (crow.dtype() != idx_dtype) crow = crow.to(idx_dtype);
        const int64_t M = self.size(0);
        const int64_t N = self.size(1);
        const int64_t nnz = col.numel();
        row = Tensor::empty({nnz}, idx_dtype, col.device());
        if (mask[1]) {
            ccol = Tensor::zeros({N + 1}, idx_dtype, col.device());
            permute = Tensor::empty({nnz}, idx_dtype, col.device());
        }
        auto build_csc = [&](auto tag) {
            using index_t = typename decltype(tag)::type;
            const index_t* crow_p = crow.data_ptr<index_t>();
            const index_t* col_p = col.data_ptr<index_t>();
            index_t* row_p = row.data_ptr<index_t>();
            for (int64_t r = 0; r < M; ++r) {
                const int64_t start = static_cast<int64_t>(crow_p[r]);
                const int64_t end = static_cast<int64_t>(crow_p[r + 1]);
                for (int64_t k = start; k < end; ++k) {
                    row_p[k] = static_cast<index_t>(r);
                }
            }
            if (mask[1]) {
                index_t* ccol_p = ccol.data_ptr<index_t>();
                index_t* perm_p = permute.data_ptr<index_t>();
                for (int64_t k = 0; k < nnz; ++k) {
                    ccol_p[static_cast<int64_t>(col_p[k]) + 1] += 1;
                }
                for (int64_t c = 0; c < N; ++c) {
                    ccol_p[c + 1] += ccol_p[c];
                }
                std::vector<index_t> cursor(ccol_p, ccol_p + N);
                for (int64_t k = 0; k < nnz; ++k) {
                    const int64_t c = static_cast<int64_t>(col_p[k]);
                    perm_p[cursor[static_cast<size_t>(c)]++] = static_cast<index_t>(k);
                }
            }
        };
        struct Int32Tag { using type = int32_t; };
        struct Int64Tag { using type = int64_t; };
        if (idx_dtype == DType::Int32) {
            build_csc(Int32Tag{});
        } else {
            build_csc(Int64Tag{});
        }
    }

    Tensor grad_self;
    if (mask[0]) {
        grad_self = Tensor::make_sparse_csr_tensor(
            self._crow_indices().clone(), self._col_indices().clone(),
            Tensor::zeros_like(self._values()),
            static_cast<std::vector<int64_t>>(self.shape()));
        spmm_reduce_backward_input_stub(
            DeviceType::CPU, grad_self, grad_out_c, crow, col, other_c,
            arg_out, row, op);
    }
    Tensor grad_other;
    if (mask[1]) {
        grad_other = Tensor::zeros({other.size(0), other.size(1)},
                                    other.dtype(), other.device());
        spmm_reduce_backward_other_stub(
            DeviceType::CPU, grad_other, grad_out_c, crow, col, val, arg_out,
            row, ccol, permute, op);
    }
    return std::make_tuple(std::move(grad_self), std::move(grad_other));
}

DEFINE_DISPATCH(spmm_reduce_stub);
DEFINE_DISPATCH(spmm_reduce_backward_input_stub);
DEFINE_DISPATCH(spmm_reduce_backward_other_stub);

} // namespace cpu
} // namespace tensorplay

TENSORPLAY_LIBRARY_IMPL(SparseCPU, SpmmReduceKernels) {
    using namespace tensorplay::cpu;
    using tensorplay::Tensor;
    m.impl("_sparse_mm_reduce_impl",
           [](const Tensor& self, const Tensor& other,
              const std::string& reduce) {
               return _sparse_mm_reduce_impl_sparse_csr_cpu(self, other,
                                                            reduce);
           });
    m.impl("_sparse_mm_reduce_impl_backward",
           [](const Tensor& self, const Tensor& grad_out, const Tensor& other,
              const std::string& reduce, const Tensor& arg_out,
              const std::vector<bool>& output_mask) {
               return _sparse_mm_reduce_impl_backward_sparse_csr_cpu(
                   self, grad_out, other, reduce, arg_out, output_mask);
           });
}
