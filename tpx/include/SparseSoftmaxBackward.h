#pragma once

#include "Autograd.h"
#include "GradMode.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <algorithm>
#include <array>
#include <map>
#include <vector>

namespace tensorplay {
namespace tpx {
namespace sparse_softmax_detail {

inline Tensor canonical(const Tensor& input) {
    return input.is_coalesced() ? input : input.coalesce();
}

inline Tensor from_values(const Tensor& pattern, const Tensor& values);
inline Tensor values_at(const Tensor& input, const Tensor& pattern);

// Values and COO construction are adjoints on the stored coordinates.
// Keep their history separate from the raw storage accessors.
struct ValuesBackward : Node {
    explicit ValuesBackward(const Tensor& pattern) : pattern_(pattern.detach()) {}
    variable_list apply(variable_list&& inputs) override {
        if (!inputs[0].defined()) return {Tensor()};
        return {from_values(pattern_, inputs[0])};
    }
    Tensor pattern_;
};

struct FromValuesBackward : Node {
    explicit FromValuesBackward(const Tensor& pattern) : pattern_(pattern.detach()) {}
    variable_list apply(variable_list&& inputs) override {
        if (!inputs[0].defined()) return {Tensor()};
        return {values_at(inputs[0], pattern_)};
    }
    Tensor pattern_;
};

inline Tensor values(const Tensor& input) {
    Tensor pattern = canonical(input);
    Tensor result = pattern._values().detach();
    if (GradMode::is_enabled() && input.requires_grad()) {
        auto node = std::make_shared<ValuesBackward>(pattern);
        node->add_next_edge_list(collect_next_edges(input));
        impl::set_requires_grad(result, true);
        impl::set_grad_fn(result, std::move(node));
    }
    return result;
}

inline Tensor from_values(const Tensor& pattern, const Tensor& payload) {
    Tensor result = Tensor::make_sparse_coo_tensor(
        pattern._indices(), payload, pattern.shape(), true);
    if (GradMode::is_enabled() && payload.requires_grad()) {
        auto node = std::make_shared<FromValuesBackward>(pattern);
        node->add_next_edge_list(collect_next_edges(payload));
        impl::set_requires_grad(result, true);
        impl::set_grad_fn(result, std::move(node));
    }
    return result;
}

inline Tensor index_tensor(const std::vector<int64_t>& entries, Device device) {
    Tensor result = Tensor::empty({static_cast<int64_t>(entries.size())}, DType::Int64);
    std::copy(entries.begin(), entries.end(), result.data_ptr<int64_t>());
    return result.to(device);
}

inline std::vector<int64_t> coordinate(const Tensor& indices, int64_t entry,
                                       int64_t omitted = -1) {
    std::vector<int64_t> result;
    const int64_t* data = indices.data_ptr<int64_t>();
    for (int64_t d = 0; d < indices.size(0); ++d) {
        if (d != omitted) result.push_back(data[d * indices.size(1) + entry]);
    }
    return result;
}

// Match coordinates before reducing: missing gradient entries contribute
// zero, and entries outside the output's support contribute nothing.
inline Tensor values_at(const Tensor& input, const Tensor& pattern) {
    Tensor target_indices = pattern._indices().to(Device(DeviceType::CPU)).contiguous();
    std::vector<int64_t> positions(static_cast<size_t>(pattern._nnz()));
    if (!input.is_sparse()) {
        int64_t cells = 1;
        for (int64_t d = 0; d < pattern.sparse_dim(); ++d) cells *= pattern.size(d);
        std::vector<int64_t> shape{cells};
        for (int64_t d = pattern.sparse_dim(); d < pattern.dim(); ++d)
            shape.push_back(pattern.size(d));
        for (int64_t i = 0; i < pattern._nnz(); ++i) {
            int64_t offset = 0;
            const auto coords = coordinate(target_indices, i);
            for (int64_t d = 0; d < pattern.sparse_dim(); ++d)
                offset = offset * pattern.size(d) + coords[static_cast<size_t>(d)];
            positions[static_cast<size_t>(i)] = offset;
        }
        return ops::index_select(ops::reshape(input, shape), 0,
                                 index_tensor(positions, input.device()));
    }
    Tensor source = canonical(input);
    Tensor source_indices = source._indices().to(Device(DeviceType::CPU)).contiguous();
    std::map<std::vector<int64_t>, int64_t> lookup;
    for (int64_t i = 0; i < source._nnz(); ++i)
        lookup.emplace(coordinate(source_indices, i), i);
    for (int64_t i = 0; i < pattern._nnz(); ++i) {
        const auto found = lookup.find(coordinate(target_indices, i));
        positions[static_cast<size_t>(i)] = found == lookup.end() ? source._nnz() : found->second;
    }
    Tensor payload = values(input);
    auto zero_shape = static_cast<std::vector<int64_t>>(payload.shape());
    zero_shape[0] = 1;
    Tensor padded = ops::cat({payload, Tensor::zeros(zero_shape, payload.dtype(), payload.device())}, 0);
    return ops::index_select(padded, 0, index_tensor(positions, input.device()));
}

// Sum and broadcast within a COO pool using compact segment IDs. Storage
// scales with nnz and the dense payload, independent of the sparse extents.
inline Tensor pool_sum(const Tensor& payload, const Tensor& pattern, int64_t dim) {
    if (dim < 0) dim += pattern.dim();
    if (dim >= pattern.sparse_dim())
        return ops::sum(payload, std::vector<int64_t>{dim - pattern.sparse_dim() + 1}, true);
    Tensor indices = pattern._indices().to(Device(DeviceType::CPU)).contiguous();
    std::map<std::vector<int64_t>, int64_t> pools;
    std::vector<int64_t> entries(static_cast<size_t>(pattern._nnz()));
    for (int64_t i = 0; i < pattern._nnz(); ++i) {
        auto inserted = pools.emplace(coordinate(indices, i, dim), static_cast<int64_t>(pools.size()));
        entries[static_cast<size_t>(i)] = inserted.first->second;
    }
    Tensor pool_ids = index_tensor(entries, payload.device());
    auto shape = static_cast<std::vector<int64_t>>(payload.shape());
    shape[0] = static_cast<int64_t>(pools.size());
    Tensor sums = ops::index_add(Tensor::zeros(shape, payload.dtype(), payload.device()),
                                  0, pool_ids, payload);
    return ops::index_select(sums, 0, pool_ids);
}

// Convert any sparse tensor (COO or compressed) into a COO tensor.
inline Tensor sparse_to_coo_any(const Tensor& t) {
    if (!t.is_sparse()) return ops::to_sparse(t);
    if (!t.is_sparse_compressed()) return t;
    if (t.is_sparse_csr()) return ops::to_sparse(t);
    return ops::to_sparse(ops::to_sparse_csr(t));
}

// Fast structural check for identical 2-D CSR sparsity patterns.
inline bool same_csr_pattern_2d(const Tensor& a, const Tensor& b) {
    if (!a.is_sparse_csr() || !b.is_sparse_csr()) return false;
    if (a.shape() != b.shape() || a._nnz() != b._nnz()) return false;
    const Tensor a_crow = a._crow_indices();
    const Tensor b_crow = b._crow_indices();
    const Tensor a_col = a._col_indices();
    const Tensor b_col = b._col_indices();
    if (a_crow.is_contiguous() && b_crow.is_contiguous() &&
        a_col.is_contiguous() && b_col.is_contiguous() &&
        a_crow.dtype() == b_crow.dtype() && a_col.dtype() == b_col.dtype() &&
        a_crow.raw_data_ptr() == b_crow.raw_data_ptr() &&
        a_col.raw_data_ptr() == b_col.raw_data_ptr()) {
        return true;
    }
    return ops::equal(a_crow, b_crow) && ops::equal(a_col, b_col);
}

// Project a 2-D gradient onto a 2-D sparse CSR pattern without materializing a
// dense M x N intermediate.
inline Tensor project_grad_to_csr_2d(const Tensor& grad, const Tensor& self) {
    if (same_csr_pattern_2d(grad, self)) {
        return grad;
    }
    if (!grad.is_sparse()) {
        return ops::to_sparse_csr(ops::sparse_mask(grad, self));
    }
    Tensor pattern = canonical(sparse_to_coo_any(self));
    Tensor grad_coo = canonical(sparse_to_coo_any(grad));
    Tensor projected = from_values(pattern, values_at(grad_coo, pattern));
    return ops::to_sparse_csr(projected);
}

// 2-D sparse CSR times dense matmul (csr @ rhs) without dense materialization.
inline Tensor csr_spmm_2d(const Tensor& csr, const Tensor& rhs) {
    if (csr._nnz() == 0) {
        return ops::zeros({csr.size(0), rhs.size(1)}, rhs.dtype(), rhs.device());
    }
    if (isComplexType(csr.dtype()) && csr.device().is_cpu()) {
        const auto shape = static_cast<std::vector<int64_t>>(csr.shape());
        const Tensor crow = csr._crow_indices();
        const Tensor col = csr._col_indices();
        const Tensor vals = csr._values();
        const Tensor csr_re = Tensor::make_sparse_csr_tensor(
            crow, col, ops::real(vals).contiguous(), shape);
        const Tensor csr_im = Tensor::make_sparse_csr_tensor(
            crow, col, ops::imag(vals).contiguous(), shape);
        const Tensor rhs_re = ops::real(rhs).contiguous();
        const Tensor rhs_im = ops::imag(rhs).contiguous();
        const Tensor out_re = ops::sub(
            std::get<0>(ops::_sparse_mm_reduce_impl(csr_re, rhs_re, "sum")),
            std::get<0>(ops::_sparse_mm_reduce_impl(csr_im, rhs_im, "sum")));
        const Tensor out_im = ops::add(
            std::get<0>(ops::_sparse_mm_reduce_impl(csr_re, rhs_im, "sum")),
            std::get<0>(ops::_sparse_mm_reduce_impl(csr_im, rhs_re, "sum")));
        return ops::complex(out_re, out_im);
    }
    return std::get<0>(ops::_sparse_mm_reduce_impl(csr, rhs, "sum"));
}

// 2-D transposed sparse CSR times dense matmul (csr^T @ rhs) without dense
// materialization.
inline Tensor csr_spmm_transpose_2d(const Tensor& csr, const Tensor& rhs) {
    if (csr._nnz() == 0) {
        return ops::zeros({csr.size(1), rhs.size(1)}, rhs.dtype(), rhs.device());
    }
    if (isComplexType(csr.dtype()) && csr.device().is_cpu()) {
        const auto shape = static_cast<std::vector<int64_t>>(csr.shape());
        const Tensor crow = csr._crow_indices();
        const Tensor col = csr._col_indices();
        const Tensor vals = csr._values();
        const Tensor csr_re = Tensor::make_sparse_csr_tensor(
            crow, col, ops::real(vals).contiguous(), shape);
        const Tensor csr_im = Tensor::make_sparse_csr_tensor(
            crow, col, ops::imag(vals).contiguous(), shape);
        const Tensor rhs_re = ops::real(rhs).contiguous();
        const Tensor rhs_im = ops::imag(rhs).contiguous();
        const Tensor dummy = Tensor::empty(
            {csr.size(1), rhs.size(1)}, rhs_re.dtype(), rhs_re.device());
        const Tensor empty_arg = Tensor::empty({0}, DType::Int64, rhs_re.device());
        const std::vector<bool> mask_other = {false, true};
        const Tensor out_re = ops::sub(
            std::get<1>(ops::_sparse_mm_reduce_impl_backward(
                csr_re, rhs_re, dummy, "sum", empty_arg, mask_other)),
            std::get<1>(ops::_sparse_mm_reduce_impl_backward(
                csr_im, rhs_im, dummy, "sum", empty_arg, mask_other)));
        const Tensor out_im = ops::add(
            std::get<1>(ops::_sparse_mm_reduce_impl_backward(
                csr_re, rhs_im, dummy, "sum", empty_arg, mask_other)),
            std::get<1>(ops::_sparse_mm_reduce_impl_backward(
                csr_im, rhs_re, dummy, "sum", empty_arg, mask_other)));
        return ops::complex(out_re, out_im);
    }
    const Tensor dummy = Tensor::empty(
        {csr.size(1), rhs.size(1)}, rhs.dtype(), rhs.device());
    const Tensor empty_arg = Tensor::empty({0}, DType::Int64, rhs.device());
    return std::get<1>(ops::_sparse_mm_reduce_impl_backward(
        csr, rhs, dummy, "sum", empty_arg, {false, true}));
}

// Extract one 2-D CSR slice from a flattened batch of CSR matrices.
inline Tensor csr_batch_slice(const Tensor& csr, int64_t flat_idx,
                              int64_t batch_count) {
    if (csr.dim() == 2) return csr;
    const int64_t m = csr.size(csr.dim() - 2);
    const int64_t n = csr.size(csr.dim() - 1);
    const Tensor crow = csr._crow_indices().reshape({batch_count, m + 1})
                            .select(0, flat_idx).contiguous();
    const int64_t nnz = csr._col_indices().size(csr._col_indices().dim() - 1);
    const Tensor col = csr._col_indices().reshape({batch_count, nnz})
                           .select(0, flat_idx).contiguous();
    const Tensor vals = csr._values().reshape({batch_count, nnz})
                            .select(0, flat_idx).contiguous();
    return Tensor::make_sparse_csr_tensor(crow, col, vals, {m, n});
}

// Conjugate transpose of a 2-D sparse tensor in COO representation.
inline Tensor sparse_coo_adjoint_2d(const Tensor& x) {
    Tensor c = canonical(sparse_to_coo_any(x));
    Tensor idx = c._indices();
    Tensor r0 = ops::select(idx, 0, 0);
    Tensor r1 = ops::select(idx, 0, 1);
    Tensor swapped = ops::stack({r1, r0}, 0);
    Tensor vals = c._values();
    if (isComplexType(vals.dtype())) {
        vals = ops::conj(vals);
    }
    std::vector<int64_t> out_shape = static_cast<std::vector<int64_t>>(c.shape());
    std::swap(out_shape[0], out_shape[1]);
    return Tensor::make_sparse_coo_tensor(swapped, vals, out_shape, false).coalesce();
}

}  // namespace sparse_softmax_detail

// Convert an incoming gradient back to the layout (strided, COO, CSR, CSC,
// BSR, or BSC) of `self`.
inline Tensor to_sparse_backward(const Tensor& grad, const Tensor& self) {
    if (!self.is_sparse()) {
        return grad.is_sparse() ? ops::to_dense(grad) : grad;
    }
    if (self.is_sparse_csr()) {
        return grad.is_sparse_csr() ? grad : ops::to_sparse_csr(grad);
    }
    if (self.is_sparse_csc()) {
        if (grad.is_sparse_csc()) return grad;
        const int64_t dd = self.dense_dim();
        return ops::to_sparse_csc(
            grad, dd > 0 ? std::optional<int64_t>(dd) : std::nullopt);
    }
    if (self.is_sparse_bsr()) {
        const auto bs = self.sparse_blocksize();
        if (grad.is_sparse_bsr() && grad.sparse_blocksize() == bs) return grad;
        const int64_t dd = self.dense_dim();
        return ops::to_sparse_bsr(
            grad, std::vector<int64_t>{bs[0], bs[1]},
            dd > 0 ? std::optional<int64_t>(dd) : std::nullopt);
    }
    if (self.is_sparse_bsc()) {
        const auto bs = self.sparse_blocksize();
        if (grad.is_sparse_bsc() && grad.sparse_blocksize() == bs) return grad;
        const int64_t dd = self.dense_dim();
        return ops::to_sparse_bsc(
            grad, std::vector<int64_t>{bs[0], bs[1]},
            dd > 0 ? std::optional<int64_t>(dd) : std::nullopt);
    }
    if (grad.is_sparse() && !grad.is_sparse_compressed()) {
        return grad;
    }
    if (grad.is_sparse_compressed()) {
        return sparse_softmax_detail::sparse_to_coo_any(grad);
    }
    return ops::to_sparse(grad, self.sparse_dim());
}

inline Tensor coo_to_dense_backward(const Tensor& grad, const Tensor& self) {
    if (!self.is_sparse()) return grad;
    if (self.is_sparse_compressed()) {
        Tensor mask_coo = sparse_softmax_detail::sparse_to_coo_any(self);
        Tensor masked_coo = ops::sparse_mask(grad, mask_coo);
        return to_sparse_backward(masked_coo, self);
    }
    Tensor pattern = sparse_softmax_detail::canonical(self);
    return sparse_softmax_detail::from_values(
        pattern, sparse_softmax_detail::values_at(grad, pattern));
}

// Sparse-only backward for sparse_sampled_addmm wrt mat1:
// dL/dmat1 = conj(alpha) * (grad_projected @ mat2^H).
inline Tensor sparse_sampled_addmm_backward_mat1(
    const Tensor& grad, const Tensor& self, const Tensor& mat2,
    const Scalar& alpha) {
    using namespace sparse_softmax_detail;
    const Scalar alpha_c = scalar_conj_if_complex(alpha);
    if (mat2.dim() == 2 && self.dim() == 2 && grad.dim() == 2) {
        const Tensor grad_csr = project_grad_to_csr_2d(grad, self);
        const Tensor mat2_adj = ops::transpose(
            isComplexType(mat2.dtype()) ? ops::conj(mat2) : mat2, 0, 1).contiguous();
        return maybe_multiply(csr_spmm_2d(grad_csr, mat2_adj), alpha_c);
    }
    const int64_t m = self.size(self.dim() - 2);
    const int64_t k = mat2.size(mat2.dim() - 2);
    const int64_t n = mat2.size(mat2.dim() - 1);
    std::vector<int64_t> out_shape(mat2.sizes().begin(), mat2.sizes().end() - 2);
    int64_t batch_count = 1;
    for (int64_t d : out_shape) batch_count *= d;
    out_shape.push_back(m);
    out_shape.push_back(k);

    const Tensor mat2_flat = mat2.reshape({batch_count, k, n});
    std::vector<Tensor> slices;
    slices.reserve(static_cast<size_t>(batch_count));
    for (int64_t b = 0; b < batch_count; ++b) {
        const Tensor g_b = grad.is_sparse()
            ? csr_batch_slice(grad, b, batch_count)
            : grad.reshape({batch_count, m, n}).select(0, b);
        const Tensor s_b = csr_batch_slice(self, b, batch_count);
        const Tensor m2_b = mat2_flat.select(0, b);
        const Tensor grad_csr = project_grad_to_csr_2d(g_b, s_b);
        const Tensor m2_adj = ops::transpose(
            isComplexType(m2_b.dtype()) ? ops::conj(m2_b) : m2_b, 0, 1).contiguous();
        slices.push_back(csr_spmm_2d(grad_csr, m2_adj));
    }
    const Tensor stacked = ops::stack(slices, 0).reshape(out_shape);
    return maybe_multiply(stacked, alpha_c);
}

// Sparse-only backward for sparse_sampled_addmm wrt mat2:
// dL/dmat2 = conj(alpha) * (mat1^H @ grad_projected)
//          = conj(alpha) * (grad_projected^T @ conj(mat1))^T.
inline Tensor sparse_sampled_addmm_backward_mat2(
    const Tensor& grad, const Tensor& self, const Tensor& mat1,
    const Scalar& alpha) {
    using namespace sparse_softmax_detail;
    const Scalar alpha_c = scalar_conj_if_complex(alpha);
    if (mat1.dim() == 2 && self.dim() == 2 && grad.dim() == 2) {
        const Tensor grad_csr = project_grad_to_csr_2d(grad, self);
        const Tensor mat1_conj = (isComplexType(mat1.dtype()) ? ops::conj(mat1) : mat1).contiguous();
        const Tensor res_t = csr_spmm_transpose_2d(grad_csr, mat1_conj);
        return maybe_multiply(ops::transpose(res_t, 0, 1), alpha_c);
    }
    const int64_t m = mat1.size(mat1.dim() - 2);
    const int64_t k = mat1.size(mat1.dim() - 1);
    const int64_t n = self.size(self.dim() - 1);
    std::vector<int64_t> out_shape(mat1.sizes().begin(), mat1.sizes().end() - 2);
    int64_t batch_count = 1;
    for (int64_t d : out_shape) batch_count *= d;
    out_shape.push_back(k);
    out_shape.push_back(n);

    const Tensor mat1_flat = mat1.reshape({batch_count, m, k});
    std::vector<Tensor> slices;
    slices.reserve(static_cast<size_t>(batch_count));
    for (int64_t b = 0; b < batch_count; ++b) {
        const Tensor g_b = grad.is_sparse()
            ? csr_batch_slice(grad, b, batch_count)
            : grad.reshape({batch_count, m, n}).select(0, b);
        const Tensor s_b = csr_batch_slice(self, b, batch_count);
        const Tensor m1_b = mat1_flat.select(0, b);
        const Tensor grad_csr = project_grad_to_csr_2d(g_b, s_b);
        const Tensor m1_conj = (isComplexType(m1_b.dtype()) ? ops::conj(m1_b) : m1_b).contiguous();
        const Tensor res_t = csr_spmm_transpose_2d(grad_csr, m1_conj);
        slices.push_back(ops::transpose(res_t, 0, 1));
    }
    const Tensor stacked = ops::stack(slices, 0).reshape(out_shape);
    return maybe_multiply(stacked, alpha_c);
}

// Backward for sparse_mask(self, mask): project and accumulate incoming
// gradient onto `mask`, returning dense if `self` was dense or matching
// `self`'s sparse layout otherwise.
inline Tensor sparse_mask_backward(const Tensor& grad, const Tensor& self,
                                   const Tensor& mask) {
    using namespace sparse_softmax_detail;
    const Tensor mask_coo = canonical(sparse_to_coo_any(mask));
    Tensor projected;
    if (!grad.is_sparse()) {
        projected = ops::sparse_mask(grad, mask_coo);
    } else {
        const Tensor grad_coo = canonical(sparse_to_coo_any(grad));
        projected = from_values(mask_coo, values_at(grad_coo, mask_coo));
    }
    return to_sparse_backward(projected, self);
}

// Backward for _sparse_sparse_matmul(self, other):
// grad_order == 0 -> mask(grad @ other^H, self)
// grad_order == 1 -> mask(self^H @ grad, other)
inline Tensor sparse_sparse_matmul_backward(const Tensor& grad,
                                            const Tensor& self,
                                            const Tensor& other,
                                            int64_t grad_order) {
    using namespace sparse_softmax_detail;
    if (grad_order == 0) {
        const Tensor other_adj = sparse_coo_adjoint_2d(other);
        const Tensor raw = ops::_sparse_sparse_matmul(grad, other_adj);
        return sparse_mask_backward(raw, self, self);
    }
    const Tensor self_adj = sparse_coo_adjoint_2d(self);
    const Tensor raw = ops::_sparse_sparse_matmul(self_adj, grad);
    return sparse_mask_backward(raw, other, other);
}

// Backward for _sparse_coo_tensor_with_dims_and_tensors wrt values:
// gather gradient entries at the coordinates of `result`.
inline Tensor sparse_coo_values_backward(const Tensor& grad,
                                         const Tensor& result) {
    using namespace sparse_softmax_detail;
    const Tensor grad_src =
        grad.is_sparse_compressed() ? sparse_to_coo_any(grad) : grad;
    return values_at(grad_src, result);
}

inline Tensor sparse_softmax_double_backward_grad_output(
    const Tensor& grad, const Tensor& grad_output, const Tensor& output,
    int64_t dim, bool logarithmic) {
    using namespace sparse_softmax_detail;
    Tensor pattern = canonical(output);
    Tensor incoming = values_at(grad, pattern);
    Tensor probability = logarithmic ? ops::exp(values(output)) : values(output);
    Tensor weighted = ops::mul(probability, incoming);
    Tensor result = logarithmic
        ? ops::sub(incoming, pool_sum(weighted, pattern, dim))
        : ops::mul(probability, ops::sub(incoming, pool_sum(weighted, pattern, dim)));
    Tensor target = canonical(grad_output);
    return from_values(target, values_at(from_values(pattern, result), target));
}

inline Tensor sparse_softmax_double_backward_output(
    const Tensor& grad, const Tensor& grad_output, const Tensor& output,
    int64_t dim, bool logarithmic) {
    using namespace sparse_softmax_detail;
    Tensor pattern = canonical(output);
    Tensor incoming = values_at(grad, pattern);
    Tensor g = values_at(grad_output, pattern);
    Tensor out = values(output);
    Tensor result;
    if (logarithmic) {
        result = ops::neg(ops::mul(ops::mul(incoming, ops::exp(out)), pool_sum(g, pattern, dim)));
    } else {
        result = ops::sub(
            ops::sub(ops::mul(incoming, g),
                     ops::mul(incoming, pool_sum(ops::mul(out, g), pattern, dim))),
            ops::mul(g, pool_sum(ops::mul(out, incoming), pattern, dim)));
    }
    return from_values(pattern, result);
}

}  // namespace tpx
}  // namespace tensorplay
