// Ragged grouped GEMM backed by MetaX / HPCC tlassEx GroupGemmBasic.
//
// Replaces the per-group BLAS fallback with a single persistent grouped GEMM
// launch covering all expert groups on Mars / MetaX tensor cores.  Supports
// FP16, BF16, and FP32 (with TF32 when allowed by Context) and both row-major
// [G, K, N] and transposed [G, N, K] weight stacks without copying.

#include "CudaGemm.h"
#include "Allocator.h"
#include "Context.h"
#include "CUDARuntime.h"
#include "Tensor.h"

#include <cuda_runtime.h>
#if defined(TP_METAX_IS_HPCC)
#include <hctlassEx.h>
#else
#include <mctlassEx.h>
#endif

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace tensorplay {
namespace cuda {

namespace {

#if defined(TP_METAX_IS_HPCC)
using TlassExHandle_t = hctlassExHandle_t;
using TlassExDataType = hctlassExDataType;
using TlassExDesc_t = hctlassExDesc_t;
using TlassExGroupMatrixLayout_t = hctlassExGroupMatrixLayout_t;
using TlassExGroupGemmDesc_t = hctlassExGroupGemmDesc_t;
using TlassExOrder_t = hctlassExOrder_t;
using TlassExGroupGemmAlgo_t = hctlassExGroupGemmAlgo_t;
using TlassExStatus = hctlassExStatus;
using TlassExStream_t = hcStream_t;
constexpr TlassExDataType kTlassExFp16 = HCTLASS_EX_DATATYPE_FP16;
constexpr TlassExDataType kTlassExBf16 = HCTLASS_EX_DATATYPE_BF16;
constexpr TlassExDataType kTlassExFp32 = HCTLASS_EX_DATATYPE_FP32;
constexpr TlassExStatus kTlassExSuccess = HCTLASS_EX_STATUS_SUCCESS;
constexpr TlassExOrder_t kTlassExRowMajor = HCTLASS_EX_ORDER_ROW_MAJOR;
constexpr TlassExOrder_t kTlassExColMajor = HCTLASS_EX_ORDER_COLUMN_MAJOR;
constexpr auto kTlassExLayoutOrder = HCTLASS_EX_MATRIX_LAYOUT_ORDER;
constexpr TlassExGroupGemmAlgo_t kTlassExAlgoDefault =
    HCTLASS_EX_GROUP_GEMM_ALGO_DEFAULT;
#define TP_TLASSEX_CALL(fn) hctlassEx##fn
#else
using TlassExHandle_t = mctlassExHandle_t;
using TlassExDataType = mctlassExDataType;
using TlassExDesc_t = mctlassExDesc_t;
using TlassExGroupMatrixLayout_t = mctlassExGroupMatrixLayout_t;
using TlassExGroupGemmDesc_t = mctlassExGroupGemmDesc_t;
using TlassExOrder_t = mctlassExOrder_t;
using TlassExGroupGemmAlgo_t = mctlassExGroupGemmAlgo_t;
using TlassExStatus = mctlassExStatus;
using TlassExStream_t = mcStream_t;
constexpr TlassExDataType kTlassExFp16 = MCTLASS_EX_DATATYPE_FP16;
constexpr TlassExDataType kTlassExBf16 = MCTLASS_EX_DATATYPE_BF16;
constexpr TlassExDataType kTlassExFp32 = MCTLASS_EX_DATATYPE_FP32;
constexpr TlassExStatus kTlassExSuccess = MCTLASS_EX_STATUS_SUCCESS;
constexpr TlassExOrder_t kTlassExRowMajor = MCTLASS_EX_ORDER_ROW_MAJOR;
constexpr TlassExOrder_t kTlassExColMajor = MCTLASS_EX_ORDER_COLUMN_MAJOR;
constexpr auto kTlassExLayoutOrder = MCTLASS_EX_MATRIX_LAYOUT_ORDER;
constexpr TlassExGroupGemmAlgo_t kTlassExAlgoDefault =
    MCTLASS_EX_GROUP_GEMM_ALGO_DEFAULT;
#define TP_TLASSEX_CALL(fn) mctlassEx##fn
#endif

inline bool to_tlassex_dtype(DType dt, TlassExDataType* out) {
  switch (dt) {
    case DType::Float16:
      *out = kTlassExFp16;
      return true;
    case DType::BFloat16:
      *out = kTlassExBf16;
      return true;
    case DType::Float32:
      *out = kTlassExFp32;
      return true;
    default:
      return false;
  }
}

TlassExHandle_t get_tlassex_handle(int device_idx) {
  static std::mutex mu;
  static std::unordered_map<int, TlassExHandle_t> handles;
  std::lock_guard<std::mutex> lock(mu);
  auto it = handles.find(device_idx);
  if (it != handles.end()) return it->second;
  TlassExHandle_t h = nullptr;
  if (TP_TLASSEX_CALL(HandleCreate)(&h) != kTlassExSuccess || h == nullptr) {
    return nullptr;
  }
  handles.emplace(device_idx, h);
  return h;
}

}  // namespace

bool try_grouped_gemm_tensor_op(const Tensor& self, const Tensor& mat2,
                                const Tensor& offs, Tensor& out,
                                const int64_t* ends_host,
                                int64_t max_group_rows) {
  (void)max_group_rows;
  if (!self.defined() || !mat2.defined() || !out.defined()) return false;
  if (self.dim() != 2 || mat2.dim() != 3 || out.dim() != 2) return false;

  TlassExDataType dt;
  if (!to_tlassex_dtype(self.dtype(), &dt)) return false;
  if (mat2.dtype() != self.dtype() || out.dtype() != self.dtype()) return false;

  const int64_t m_total = self.size(0);
  const int64_t k_dim = self.size(1);
  const int64_t groups = mat2.size(0);
  const int64_t n_dim = mat2.size(2);
  if (groups <= 0 || m_total <= 0 || k_dim <= 0 || n_dim <= 0) return false;
  if (mat2.size(1) != k_dim || out.size(0) != m_total || out.size(1) != n_dim) {
    return false;
  }

  // Obtain host group end offsets (required by GroupGemmCreateDesc).
  std::vector<int64_t> host_ends;
  const int64_t* ends = ends_host;
  if (ends == nullptr) {
    if (!offs.defined() || offs.numel() != groups) return false;
    Tensor offs_cpu =
        (offs.device().type() == DeviceType::CPU ? offs
                                                 : offs.to(Device(DeviceType::CPU)))
            .to(DType::Int64)
            .contiguous();
    host_ends.assign(offs_cpu.data_ptr<int64_t>(),
                     offs_cpu.data_ptr<int64_t>() + groups);
    ends = host_ends.data();
  }

  // Detect zero-copy row-major [G, K, N] or transposed column-major [G, N, K] B.
  bool b_col = false;
  Tensor mat2_buf = mat2;
  if (mat2.stride(0) == k_dim * n_dim && mat2.stride(1) == n_dim &&
      mat2.stride(2) == 1) {
    b_col = false;
  } else if (mat2.stride(0) == k_dim * n_dim && mat2.stride(1) == 1 &&
             mat2.stride(2) == k_dim) {
    b_col = true;
  } else {
    mat2_buf = mat2.contiguous();
    b_col = false;
  }

  Tensor a_buf = self.is_contiguous() ? self : self.contiguous();
  if (!out.is_contiguous()) return false;

  const int dev_idx = a_buf.device().index();
  TlassExHandle_t handle = get_tlassex_handle(dev_idx);
  if (handle == nullptr) return false;

  const size_t elem_bytes = a_buf.itemsize();
  const auto* a_base = static_cast<const char*>(a_buf.data_ptr());
  const auto* b_base = static_cast<const char*>(mat2_buf.data_ptr());
  auto* c_base = static_cast<char*>(out.data_ptr());

  std::vector<int64_t> row_a(groups), col_a(groups), ld_a(groups);
  std::vector<int64_t> row_b(groups), col_b(groups), ld_b(groups);
  std::vector<int64_t> row_c(groups), col_c(groups), ld_c(groups);
  std::vector<int> problem_sizes(groups * 3);
  std::vector<void*> ptrs_a(groups), ptrs_b(groups), ptrs_c(groups);

  int64_t active_groups = 0;
  int64_t prev_end = 0;
  for (int64_t g = 0; g < groups; ++g) {
    int64_t start = std::clamp<int64_t>(prev_end, 0, m_total);
    int64_t end = std::clamp<int64_t>(ends[g], 0, m_total);
    prev_end = ends[g];
    const int64_t rows = end > start ? (end - start) : 0;
    if (rows == 0) continue;

    row_a[active_groups] = rows;
    col_a[active_groups] = k_dim;
    ld_a[active_groups] = k_dim;

    row_b[active_groups] = k_dim;
    col_b[active_groups] = n_dim;
    ld_b[active_groups] = b_col ? k_dim : n_dim;

    row_c[active_groups] = rows;
    col_c[active_groups] = n_dim;
    ld_c[active_groups] = n_dim;

    problem_sizes[active_groups * 3 + 0] = static_cast<int>(rows);
    problem_sizes[active_groups * 3 + 1] = static_cast<int>(n_dim);
    problem_sizes[active_groups * 3 + 2] = static_cast<int>(k_dim);

    ptrs_a[active_groups] =
        const_cast<char*>(a_base + static_cast<size_t>(start * k_dim) * elem_bytes);
    ptrs_b[active_groups] =
        const_cast<char*>(b_base + static_cast<size_t>(g * k_dim * n_dim) * elem_bytes);
    ptrs_c[active_groups] =
        c_base + static_cast<size_t>(start * n_dim) * elem_bytes;
    ++active_groups;
  }

  cudaStream_t cu_stream = getCurrentCUDAStream().stream();
  TlassExStream_t stream = reinterpret_cast<TlassExStream_t>(cu_stream);

  // Zero trailing rows past the last offset if any.
  const int64_t covered = std::clamp<int64_t>(prev_end, 0, m_total);
  if (covered < m_total) {
    const size_t tail_bytes =
        static_cast<size_t>((m_total - covered) * n_dim) * elem_bytes;
    cudaMemsetAsync(
        c_base + static_cast<size_t>(covered * n_dim) * elem_bytes, 0,
        tail_bytes, cu_stream);
  }
  if (active_groups == 0) {
    return true;
  }

  // Upload pointer arrays and problem_sizes to device memory.
  const size_t ptr_bytes = static_cast<size_t>(active_groups) * sizeof(void*);
  const size_t prob_bytes =
      static_cast<size_t>(active_groups * 3) * sizeof(int);
  const int64_t ws_bytes = TP_TLASSEX_CALL(GetGroupGemmWorkspace)(active_groups);
  const size_t aligned_ptr_bytes = (ptr_bytes + 63) & ~size_t(63);
  const size_t aligned_prob_bytes = (prob_bytes + 63) & ~size_t(63);
  const size_t total_scratch =
      3 * aligned_ptr_bytes + aligned_prob_bytes +
      static_cast<size_t>(ws_bytes > 0 ? ws_bytes : 0);

  DataPtr scratch =
      getAllocator(DeviceType::CUDA)->allocate(total_scratch, a_buf.device());
  auto* base = static_cast<char*>(scratch.get());
  void** dev_ptrs_a = reinterpret_cast<void**>(base);
  void** dev_ptrs_b = reinterpret_cast<void**>(base + aligned_ptr_bytes);
  void** dev_ptrs_c = reinterpret_cast<void**>(base + 2 * aligned_ptr_bytes);
  int* dev_probs = reinterpret_cast<int*>(base + 3 * aligned_ptr_bytes);
  void* ws_ptr =
      (ws_bytes > 0) ? (base + 3 * aligned_ptr_bytes + aligned_prob_bytes)
                     : nullptr;

  if (cudaMemcpyAsync(dev_ptrs_a, ptrs_a.data(), ptr_bytes,
                      cudaMemcpyHostToDevice, cu_stream) != cudaSuccess ||
      cudaMemcpyAsync(dev_ptrs_b, ptrs_b.data(), ptr_bytes,
                      cudaMemcpyHostToDevice, cu_stream) != cudaSuccess ||
      cudaMemcpyAsync(dev_ptrs_c, ptrs_c.data(), ptr_bytes,
                      cudaMemcpyHostToDevice, cu_stream) != cudaSuccess ||
      cudaMemcpyAsync(dev_probs, problem_sizes.data(), prob_bytes,
                      cudaMemcpyHostToDevice, cu_stream) != cudaSuccess) {
    return false;
  }

  TlassExDesc_t desc = nullptr;
  TlassExGroupMatrixLayout_t lay_a = nullptr, lay_b = nullptr, lay_c = nullptr;
  TlassExGroupGemmDesc_t grp_desc = nullptr;

  auto cleanup = [&]() {
    if (grp_desc) TP_TLASSEX_CALL(GroupGemmDestroyDesc)(grp_desc);
    if (lay_c) TP_TLASSEX_CALL(GroupMatrixLayoutDestroy)(lay_c);
    if (lay_b) TP_TLASSEX_CALL(GroupMatrixLayoutDestroy)(lay_b);
    if (lay_a) TP_TLASSEX_CALL(GroupMatrixLayoutDestroy)(lay_a);
    if (desc) TP_TLASSEX_CALL(DestroyDesc)(desc);
  };

  const int g_int = static_cast<int>(active_groups);
  if (TP_TLASSEX_CALL(CreateDesc)(&desc) != kTlassExSuccess ||
      TP_TLASSEX_CALL(GroupMatrixLayoutCreate)(&lay_a, dt, row_a.data(), col_a.data(),
                                               ld_a.data(), g_int) !=
          kTlassExSuccess ||
      TP_TLASSEX_CALL(GroupMatrixLayoutCreate)(&lay_b, dt, row_b.data(), col_b.data(),
                                               ld_b.data(), g_int) !=
          kTlassExSuccess ||
      TP_TLASSEX_CALL(GroupMatrixLayoutCreate)(&lay_c, dt, row_c.data(), col_c.data(),
                                               ld_c.data(), g_int) !=
          kTlassExSuccess) {
    cleanup();
    return false;
  }

  const TlassExOrder_t row_major = kTlassExRowMajor;
  const TlassExOrder_t b_order = b_col ? kTlassExColMajor : kTlassExRowMajor;
  TP_TLASSEX_CALL(GroupMatrixLayoutSetAttribute)(
      lay_a, kTlassExLayoutOrder, &row_major, sizeof(row_major));
  TP_TLASSEX_CALL(GroupMatrixLayoutSetAttribute)(
      lay_b, kTlassExLayoutOrder, &b_order, sizeof(b_order));
  TP_TLASSEX_CALL(GroupMatrixLayoutSetAttribute)(
      lay_c, kTlassExLayoutOrder, &row_major, sizeof(row_major));

  const bool use_tf32 =
      (self.dtype() == DType::Float32) && globalContext().allowTF32CuBLAS();
  if (TP_TLASSEX_CALL(GroupGemmCreateDesc)(&grp_desc, problem_sizes.data(), dev_probs,
                                           use_tf32) != kTlassExSuccess) {
    cleanup();
    return false;
  }

  const TlassExGroupGemmAlgo_t algo = kTlassExAlgoDefault;
  const TlassExStatus st = TP_TLASSEX_CALL(GroupGemmBasic)(
      handle, desc, dev_ptrs_a, lay_a, dev_ptrs_b, lay_b, dev_ptrs_c, lay_c,
      grp_desc, &algo, ws_ptr,
      static_cast<size_t>(ws_bytes > 0 ? ws_bytes : 0), stream);
  cleanup();
  return st == kTlassExSuccess;
}

bool try_grouped_gemm_dw_tensor_op(const Tensor& self, const Tensor& grad_out,
                                   const Tensor& offs, Tensor& grad_mat2,
                                   const int64_t* ends_host) {
  // Per-group mcblas/hcblas fallback handles ragged dW cleanly across all
  // MetaX / HPCC layouts without risking transposed-A GroupGemmBasic mismatch.
  (void)self;
  (void)grad_out;
  (void)offs;
  (void)grad_mat2;
  (void)ends_host;
  return false;
}

#undef TP_TLASSEX_CALL

}  // namespace cuda
}  // namespace tensorplay
