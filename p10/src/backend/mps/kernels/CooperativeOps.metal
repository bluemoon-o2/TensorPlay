// High-throughput BLAS & cooperative-tensor kernels for Apple Silicon Metal.
//
// - Bandwidth-saturating SIMD-group GEMV (NN & NT, M <= 8, FP32/FP16/BF16,
//   optional fused addmm bias) compiled for both Metal 3.2 and Metal 4.0.
// - Metal 4.0 MetalPerformancePrimitives `mpp::tensor_ops::matmul2d` and
//   `convolution2d` targeting per-core GPU Neural Accelerators (gated at
//   runtime on `has_mpp()`).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

#if __METAL_VERSION__ >= 400
#define COOP_IF_CONSTEXPR constexpr
#else
#define COOP_IF_CONSTEXPR
#endif

// Shared params for MoE grouped GEMM (used by both Metal 3.2 simdgroup_matrix
// and Metal 4.0 MPP paths so non-MPP GPUs never sync offs back to CPU).
struct GroupedMMMPPParams {
  uint32_t total_m;
  uint32_t k;
  uint32_t n;
  uint32_t num_groups;
  uint32_t lda;
  uint32_t ldb;
  uint32_t ldc;
  uint32_t pad0;
  uint64_t b_group_stride;
};

// Metal 3.2+ zero-D2H-sync simdgroup_matrix grouped GEMM (32x32 output tile,
// 4 simdgroups = 2x2 of 16x16 subtiles, BK = 16, FP32 accumulation).
template <typename T, bool TRANS_B>
[[kernel, max_total_threads_per_threadgroup(128)]]
void grouped_mm_2d3d_sg(
    device const T* a [[buffer(0)]],
    device const T* b [[buffer(1)]],
    device const int32_t* offs [[buffer(2)]],
    device T* c [[buffer(3)]],
    constant GroupedMMMPPParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]) {
  const int g = int(tgid.z);
  if (g >= int(p.num_groups)) {
    return;
  }
  const int start = (g == 0) ? 0 : offs[g - 1];
  const int end = offs[g];
  const int gm = end - start;
  const int local_row = int(tgid.y) * 32;
  const int col = int(tgid.x) * 32;
  const int n = int(p.n);
  const int k = int(p.k);
  if (gm <= 0 || local_row >= gm || col >= n) {
    return;
  }

  const uint64_t lda = uint64_t(p.lda);
  const uint64_t ldb = uint64_t(p.ldb);
  const uint64_t ldc = uint64_t(p.ldc);
  device const T* Ag = a + uint64_t(start) * lda;
  device const T* Bg = b + uint64_t(g) * p.b_group_stride;
  device T* Cg = c + uint64_t(start) * ldc;

  threadgroup float As[32][16];
  threadgroup float Bs[16][32];

  simdgroup_float8x8 acc[2][2];
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc[i][j] = simdgroup_float8x8(0.0f);
    }
  }

  const int sg_r = int(sgid >> 1u) * 16;
  const int sg_c = int(sgid & 1u) * 16;

  for (int kk = 0; kk < k; kk += 16) {
    // 128 threads load 32x16 = 512 elements (4 elements/thread).
    for (int idx = int(tid); idx < 512; idx += 128) {
      const int r = idx >> 4;
      const int c_k = idx & 15;
      const int gr = local_row + r;
      const int gk = kk + c_k;
      As[r][c_k] = (gr < gm && gk < k)
          ? float(Ag[uint64_t(gr) * lda + uint64_t(gk)])
          : 0.0f;
    }
    for (int idx = int(tid); idx < 512; idx += 128) {
      const int r_k = idx >> 5;
      const int c_n = idx & 31;
      const int gk = kk + r_k;
      const int gn = col + c_n;
      float bv = 0.0f;
      if (gk < k && gn < n) {
        bv = TRANS_B
            ? float(Bg[uint64_t(gn) * ldb + uint64_t(gk)])
            : float(Bg[uint64_t(gk) * ldb + uint64_t(gn)]);
      }
      Bs[r_k][c_n] = bv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int ks = 0; ks < 16; ks += 8) {
      simdgroup_float8x8 ma0, ma1, mb0, mb1;
      simdgroup_load(ma0, &As[sg_r][ks], 16);
      simdgroup_load(ma1, &As[sg_r + 8][ks], 16);
      simdgroup_load(mb0, &Bs[ks][sg_c], 32);
      simdgroup_load(mb1, &Bs[ks][sg_c + 8], 32);
      simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float Cs[32][32];
  simdgroup_store(acc[0][0], &Cs[sg_r][sg_c], 32);
  simdgroup_store(acc[0][1], &Cs[sg_r][sg_c + 8], 32);
  simdgroup_store(acc[1][0], &Cs[sg_r + 8][sg_c], 32);
  simdgroup_store(acc[1][1], &Cs[sg_r + 8][sg_c + 8], 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 1024; idx += 128) {
    const int r = idx >> 5;
    const int c_n = idx & 31;
    const int gr = local_row + r;
    const int gn = col + c_n;
    if (gr < gm && gn < n) {
      Cg[uint64_t(gr) * ldc + uint64_t(gn)] = T(Cs[r][c_n]);
    }
  }
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]]
void grouped_mm_2d2d_sg(
    device const T* a [[buffer(0)]],
    device const T* b [[buffer(1)]],
    device const int32_t* offs [[buffer(2)]],
    device T* c [[buffer(3)]],
    constant GroupedMMMPPParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]) {
  const int g = int(tgid.z);
  const int m = int(p.total_m);
  const int n = int(p.n);
  const int row = int(tgid.y) * 32;
  const int col = int(tgid.x) * 32;
  if (g >= int(p.num_groups) || row >= m || col >= n) {
    return;
  }
  const int k_start = (g == 0) ? 0 : offs[g - 1];
  const int k_end = offs[g];
  const int gk_len = k_end - k_start;
  if (gk_len <= 0) {
    return;
  }

  const uint64_t lda = uint64_t(p.lda);
  const uint64_t ldb = uint64_t(p.ldb);
  const uint64_t ldc = uint64_t(p.ldc);
  device const T* Ag = a + uint64_t(k_start);
  device const T* Bg = b + uint64_t(k_start) * ldb;
  device T* Cg = c + uint64_t(g) * uint64_t(m) * ldc;

  threadgroup float As[32][16];
  threadgroup float Bs[16][32];

  simdgroup_float8x8 acc[2][2];
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc[i][j] = simdgroup_float8x8(0.0f);
    }
  }

  const int sg_r = int(sgid >> 1u) * 16;
  const int sg_c = int(sgid & 1u) * 16;

  for (int kk = 0; kk < gk_len; kk += 16) {
    for (int idx = int(tid); idx < 512; idx += 128) {
      const int r = idx >> 4;
      const int c_k = idx & 15;
      const int gr = row + r;
      const int lk = kk + c_k;
      As[r][c_k] = (gr < m && lk < gk_len)
          ? float(Ag[uint64_t(gr) * lda + uint64_t(lk)])
          : 0.0f;
    }
    for (int idx = int(tid); idx < 512; idx += 128) {
      const int r_k = idx >> 5;
      const int c_n = idx & 31;
      const int lk = kk + r_k;
      const int gn = col + c_n;
      Bs[r_k][c_n] = (lk < gk_len && gn < n)
          ? float(Bg[uint64_t(lk) * ldb + uint64_t(gn)])
          : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int ks = 0; ks < 16; ks += 8) {
      simdgroup_float8x8 ma0, ma1, mb0, mb1;
      simdgroup_load(ma0, &As[sg_r][ks], 16);
      simdgroup_load(ma1, &As[sg_r + 8][ks], 16);
      simdgroup_load(mb0, &Bs[ks][sg_c], 32);
      simdgroup_load(mb1, &Bs[ks][sg_c + 8], 32);
      simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float Cs[32][32];
  simdgroup_store(acc[0][0], &Cs[sg_r][sg_c], 32);
  simdgroup_store(acc[0][1], &Cs[sg_r][sg_c + 8], 32);
  simdgroup_store(acc[1][0], &Cs[sg_r + 8][sg_c], 32);
  simdgroup_store(acc[1][1], &Cs[sg_r + 8][sg_c + 8], 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 1024; idx += 128) {
    const int r = idx >> 5;
    const int c_n = idx & 31;
    const int gr = row + r;
    const int gn = col + c_n;
    if (gr < m && gn < n) {
      Cg[uint64_t(gr) * ldc + uint64_t(gn)] = T(Cs[r][c_n]);
    }
  }
}

#define REGISTER_GROUPED_MM_SG_DTYPE(DT)                                       \
  template [[host_name("grouped_mm_2d3d_sg_" #DT "_nn")]] kernel void          \
  grouped_mm_2d3d_sg<DT, false>(                                               \
      device const DT * a [[buffer(0)]],                                       \
      device const DT * b [[buffer(1)]],                                       \
      device const int32_t * offs [[buffer(2)]],                               \
      device DT * c [[buffer(3)]],                                             \
      constant GroupedMMMPPParams & p [[buffer(4)]],                           \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint sgid [[simdgroup_index_in_threadgroup]]);                           \
  template [[host_name("grouped_mm_2d3d_sg_" #DT "_nt")]] kernel void          \
  grouped_mm_2d3d_sg<DT, true>(                                                \
      device const DT * a [[buffer(0)]],                                       \
      device const DT * b [[buffer(1)]],                                       \
      device const int32_t * offs [[buffer(2)]],                               \
      device DT * c [[buffer(3)]],                                             \
      constant GroupedMMMPPParams & p [[buffer(4)]],                           \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint sgid [[simdgroup_index_in_threadgroup]]);                           \
  template [[host_name("grouped_mm_2d2d_sg_" #DT)]] kernel void                \
  grouped_mm_2d2d_sg<DT>(                                                      \
      device const DT * a [[buffer(0)]],                                       \
      device const DT * b [[buffer(1)]],                                       \
      device const int32_t * offs [[buffer(2)]],                               \
      device DT * c [[buffer(3)]],                                             \
      constant GroupedMMMPPParams & p [[buffer(4)]],                           \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint sgid [[simdgroup_index_in_threadgroup]]);

REGISTER_GROUPED_MM_SG_DTYPE(float)
REGISTER_GROUPED_MM_SG_DTYPE(half)
REGISTER_GROUPED_MM_SG_DTYPE(bfloat)

// ---------------------------------------------------------------------------
// Bandwidth-Saturated Multi-Row SIMD-Group GEMV (M <= 8, NN & NT, Batched)
//
// - gemv_nn: C[b, M, N] = alpha * (A[b, M, K] @ B[b, K, N]) + beta * bias
//   B is row-major (contiguous along N). Uses 2D simdgroup lane layout
//   (KQ k-sublanes x C_LANES column groups) with 128-bit coalesced loads
//   (16 bytes/lane = 128B full cache line per row when C_LANES=8), interleaved
//   K-slabs across NSIMD simdgroups for L1/TLB locality, in-register
//   simd_shuffle_down fold + padded threadgroup reduction.
// - gemv_nt: C[b, M, N] = alpha * (A[b, M, K] @ B[b, N, K]^T) + beta * bias
//   B is row-major along K. Each simdgroup owns NR output columns across
//   M_TILE activation rows, reading each activation vector once across NR
//   weight rows and each weight row once across M_TILE activation rows with
//   128-bit coalesced loads along K and barrier-free simd_sum reduction.
// ---------------------------------------------------------------------------

struct GemvParams {
  uint32_t m;
  uint32_t k;
  uint32_t n;
  uint32_t batch;
  uint32_t lda;
  uint32_t ldb;
  uint32_t ldc;
  uint32_t bias_row_stride;
  uint32_t bias_col_stride;
  uint32_t pad0;
  float alpha;
  float beta;
  uint64_t batch_stride_a;
  uint64_t batch_stride_b;
  uint64_t batch_stride_c;
};

template <typename T, int N>
struct alignas(sizeof(T) * N) GemvVec {
  T v[N];
};

template <typename T, int VEC, bool ALIGNED>
inline GemvVec<T, VEC> gemv_load_vec(device const T* ptr) {
  if COOP_IF_CONSTEXPR (ALIGNED) {
    return *reinterpret_cast<device const GemvVec<T, VEC>*>(ptr);
  } else {
    GemvVec<T, VEC> out;
    #pragma unroll
    for (int i = 0; i < VEC; ++i) {
      out.v[i] = ptr[i];
    }
    return out;
  }
}

template <typename T>
struct GemvIsBFloat {
  static constant constexpr bool value = false;
};

template <>
struct GemvIsBFloat<bfloat> {
  static constant constexpr bool value = true;
};

template <typename T, int NR, bool ALIGNED, bool PAIRED>
struct GemvNtM1Step {
  static inline void run(thread float (&acc)[NR],
                         device const T* bp,
                         ulong ldb,
                         const thread GemvVec<T, 8>& xv) {
    const float4 x0 = float4(float(xv.v[0]), float(xv.v[1]),
                             float(xv.v[2]), float(xv.v[3]));
    const float4 x1 = float4(float(xv.v[4]), float(xv.v[5]),
                             float(xv.v[6]), float(xv.v[7]));
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
      const GemvVec<T, 8> wv = gemv_load_vec<T, 8, ALIGNED>(bp);
      const float4 w0 = float4(float(wv.v[0]), float(wv.v[1]),
                               float(wv.v[2]), float(wv.v[3]));
      const float4 w1 = float4(float(wv.v[4]), float(wv.v[5]),
                               float(wv.v[6]), float(wv.v[7]));
      acc[r] = (acc[r] + dot(w0, x0)) + dot(w1, x1);
      bp += ldb;
    }
  }
};

template <typename T, bool ALIGNED>
struct GemvNtM1Step<T, 4, ALIGNED, true> {
  static inline void run(thread float (&acc)[4],
                         device const T* b_base,
                         ulong ldb,
                         const thread GemvVec<T, 8>& xv) {
    const float4 x0 = float4(float(xv.v[0]), float(xv.v[1]),
                             float(xv.v[2]), float(xv.v[3]));
    const float4 x1 = float4(float(xv.v[4]), float(xv.v[5]),
                             float(xv.v[6]), float(xv.v[7]));
    const GemvVec<T, 8> wv0 = gemv_load_vec<T, 8, ALIGNED>(b_base);
    const GemvVec<T, 8> wv1 = gemv_load_vec<T, 8, ALIGNED>(b_base + ldb);
    acc[0] = (acc[0] + dot(float4(float(wv0.v[0]), float(wv0.v[1]),
                                  float(wv0.v[2]), float(wv0.v[3])), x0)) +
             dot(float4(float(wv0.v[4]), float(wv0.v[5]),
                        float(wv0.v[6]), float(wv0.v[7])), x1);
    acc[1] = (acc[1] + dot(float4(float(wv1.v[0]), float(wv1.v[1]),
                                  float(wv1.v[2]), float(wv1.v[3])), x0)) +
             dot(float4(float(wv1.v[4]), float(wv1.v[5]),
                        float(wv1.v[6]), float(wv1.v[7])), x1);
    device const T* b2 = b_base + 2ul * ldb;
    const GemvVec<T, 8> wv2 = gemv_load_vec<T, 8, ALIGNED>(b2);
    const GemvVec<T, 8> wv3 = gemv_load_vec<T, 8, ALIGNED>(b2 + ldb);
    acc[2] = (acc[2] + dot(float4(float(wv2.v[0]), float(wv2.v[1]),
                                  float(wv2.v[2]), float(wv2.v[3])), x0)) +
             dot(float4(float(wv2.v[4]), float(wv2.v[5]),
                        float(wv2.v[6]), float(wv2.v[7])), x1);
    acc[3] = (acc[3] + dot(float4(float(wv3.v[0]), float(wv3.v[1]),
                                  float(wv3.v[2]), float(wv3.v[3])), x0)) +
             dot(float4(float(wv3.v[4]), float(wv3.v[5]),
                        float(wv3.v[6]), float(wv3.v[7])), x1);
  }
};

template <int NR, bool ALIGNED, bool PAIRED>
struct GemvNtM1Step<float, NR, ALIGNED, PAIRED> {
  static inline void run(thread float (&acc)[NR],
                         device const float* bp,
                         ulong ldb,
                         const thread GemvVec<float, 4>& xv) {
    const float4 x0 = float4(xv.v[0], xv.v[1], xv.v[2], xv.v[3]);
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
      const GemvVec<float, 4> wv = gemv_load_vec<float, 4, ALIGNED>(bp);
      const float4 w0 = float4(wv.v[0], wv.v[1], wv.v[2], wv.v[3]);
      acc[r] += dot(w0, x0);
      bp += ldb;
    }
  }
};

template <bool ALIGNED>
struct GemvNtM1Step<float, 4, ALIGNED, true> {
  static inline void run(thread float (&acc)[4],
                         device const float* b_base,
                         ulong ldb,
                         const thread GemvVec<float, 4>& xv) {
    const float4 x0 = float4(xv.v[0], xv.v[1], xv.v[2], xv.v[3]);
    const GemvVec<float, 4> wv0 = gemv_load_vec<float, 4, ALIGNED>(b_base);
    const GemvVec<float, 4> wv1 = gemv_load_vec<float, 4, ALIGNED>(b_base + ldb);
    acc[0] += dot(float4(wv0.v[0], wv0.v[1], wv0.v[2], wv0.v[3]), x0);
    acc[1] += dot(float4(wv1.v[0], wv1.v[1], wv1.v[2], wv1.v[3]), x0);
    device const float* b2 = b_base + 2ul * ldb;
    const GemvVec<float, 4> wv2 = gemv_load_vec<float, 4, ALIGNED>(b2);
    const GemvVec<float, 4> wv3 = gemv_load_vec<float, 4, ALIGNED>(b2 + ldb);
    acc[2] += dot(float4(wv2.v[0], wv2.v[1], wv2.v[2], wv2.v[3]), x0);
    acc[3] += dot(float4(wv3.v[0], wv3.v[1], wv3.v[2], wv3.v[3]), x0);
  }
};

template <typename T, bool HAS_BIAS>
inline T gemv_apply_epilogue(float acc,
                             uint row,
                             uint col,
                             device const T* bias,
                             constant GemvParams& p) {
  if COOP_IF_CONSTEXPR (HAS_BIAS) {
    float v = p.alpha * acc;
    if (p.beta != 0.0f) {
      const ulong bi = ulong(row) * ulong(p.bias_row_stride) +
                       ulong(col) * ulong(p.bias_col_stride);
      v = fma(p.beta, float(bias[bi]), v);
    }
    return T(v);
  } else {
    return T(acc);
  }
}

template <typename T, int NSIMD, int KQ, int M_TILE, bool ALIGNED, bool HAS_BIAS>
[[kernel, max_total_threads_per_threadgroup(NSIMD * 32)]] void gemv_nn(
    device const T* a [[buffer(0)]],
    device const T* b [[buffer(1)]],
    device const T* bias [[buffer(2)]],
    device T* c [[buffer(3)]],
    constant GemvParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int VEC = 16 / int(sizeof(T));
  constexpr int C_LANES = 32 / KQ;
  constexpr int BLOCK_N = C_LANES * VEC;
  constexpr uint K_CHUNK = uint(KQ) * 4u;
  constexpr uint K_STRIDE = uint(NSIMD) * K_CHUNK;

  const uint batch_idx = tgid.z;
  const uint m_base = tgid.y * uint(M_TILE);
  const uint col0 = tgid.x * uint(BLOCK_N);
  if (batch_idx >= p.batch || m_base >= p.m || col0 >= p.n) {
    return;
  }

  const uint m_count = min(uint(M_TILE), p.m - m_base);
  const uint K = p.k;
  const uint N = p.n;
  const ulong lda = ulong(p.lda);
  const ulong ldb = ulong(p.ldb);
  const ulong ldc = ulong(p.ldc);

  device const T* Ab = a + ulong(batch_idx) * p.batch_stride_a;
  device const T* Bb = b + ulong(batch_idx) * p.batch_stride_b;
  device T* Cb = c + ulong(batch_idx) * p.batch_stride_c;

  const int kq = int(lane) / C_LANES;
  const int cl = int(lane) % C_LANES;
  const uint n0 = col0 + uint(cl * VEC);

  device const T* a_row[M_TILE];
  #pragma unroll
  for (int im = 0; im < M_TILE; ++im) {
    const uint mr = (m_base + uint(im) < p.m) ? (m_base + uint(im)) : m_base;
    a_row[im] = Ab + ulong(mr) * lda;
  }

  float acc[M_TILE][VEC];
  #pragma unroll
  for (int im = 0; im < M_TILE; ++im) {
    #pragma unroll
    for (int i = 0; i < VEC; ++i) {
      acc[im][i] = 0.0f;
    }
  }

  const uint k_full = (K / K_STRIDE) * K_STRIDE;

  if (n0 + uint(VEC) <= N) {
    // Hot path: full 128-bit coalesced row loads, 4x unrolled along K with
    // pre-incremented 64-bit base pointers (zero per-load 64-bit multiplies).
    const ulong kq_stride = ulong(KQ) * ldb;
    const ulong kq_stride2 = kq_stride * 2ul;
    const ulong kq_stride3 = kq_stride * 3ul;
    const ulong k_step_elems = ulong(K_STRIDE) * ldb;
    device const T* bp = Bb + ulong(sgid * K_CHUNK + uint(kq)) * ldb + n0;

    for (uint kb = sgid * K_CHUNK; kb < k_full; kb += K_STRIDE) {
      const uint k0 = kb + uint(kq);
      const uint k1 = k0 + uint(KQ);
      const uint k2 = k0 + uint(2 * KQ);
      const uint k3 = k0 + uint(3 * KQ);

      const GemvVec<T, VEC> b0 = gemv_load_vec<T, VEC, ALIGNED>(bp);
      const GemvVec<T, VEC> b1 =
          gemv_load_vec<T, VEC, ALIGNED>(bp + kq_stride);
      const GemvVec<T, VEC> b2 =
          gemv_load_vec<T, VEC, ALIGNED>(bp + kq_stride2);
      const GemvVec<T, VEC> b3 =
          gemv_load_vec<T, VEC, ALIGNED>(bp + kq_stride3);
      bp += k_step_elems;

      #pragma unroll
      for (int im = 0; im < M_TILE; ++im) {
        const float x0 = float(a_row[im][k0]);
        const float x1 = float(a_row[im][k1]);
        const float x2 = float(a_row[im][k2]);
        const float x3 = float(a_row[im][k3]);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
          float s = fma(float(b0.v[i]), x0, acc[im][i]);
          s = fma(float(b1.v[i]), x1, s);
          s = fma(float(b2.v[i]), x2, s);
          acc[im][i] = fma(float(b3.v[i]), x3, s);
        }
      }
    }
    for (uint k = k_full + sgid * uint(KQ) + uint(kq); k < K;
         k += uint(NSIMD * KQ)) {
      const GemvVec<T, VEC> bv =
          gemv_load_vec<T, VEC, ALIGNED>(Bb + ulong(k) * ldb + n0);
      #pragma unroll
      for (int im = 0; im < M_TILE; ++im) {
        const float xk = float(a_row[im][k]);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
          acc[im][i] = fma(float(bv.v[i]), xk, acc[im][i]);
        }
      }
    }
  } else {
    // Partial N-tail lane path.
    for (uint k = sgid * uint(KQ) + uint(kq); k < K; k += uint(NSIMD * KQ)) {
      device const T* brow = Bb + ulong(k) * ldb;
      #pragma unroll
      for (int i = 0; i < VEC; ++i) {
        const uint gn = n0 + uint(i);
        if (gn < N) {
          const float bval = float(brow[gn]);
          #pragma unroll
          for (int im = 0; im < M_TILE; ++im) {
            acc[im][i] = fma(bval, float(a_row[im][k]), acc[im][i]);
          }
        }
      }
    }
  }

  // Fold KQ k-sublanes inside each simdgroup using register shuffles.
  #pragma unroll
  for (int im = 0; im < M_TILE; ++im) {
    #pragma unroll
    for (int i = 0; i < VEC; ++i) {
      for (ushort off = 16; off >= ushort(C_LANES); off >>= 1) {
        acc[im][i] += simd_shuffle_down(acc[im][i], off);
      }
    }
  }

  // Bank-conflict-free (+1 padded) cross-simdgroup reduction.
  threadgroup float partials[NSIMD][BLOCK_N + 1];
  for (uint im = 0; im < m_count; ++im) {
    if (im > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (kq == 0) {
      #pragma unroll
      for (int i = 0; i < VEC; ++i) {
        partials[sgid][cl * VEC + i] = acc[im][i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint gr = m_base + im;
    for (uint cc = sgid; cc < uint(BLOCK_N); cc += uint(NSIMD)) {
      float v = (lane < uint(NSIMD)) ? partials[lane][cc] : 0.0f;
      v = simd_sum(v);
      const uint gn = col0 + cc;
      if (lane == 0u && gn < N) {
        Cb[ulong(gr) * ldc + gn] =
            gemv_apply_epilogue<T, HAS_BIAS>(v, gr, gn, bias, p);
      }
    }
  }
}

template <typename T, int NSIMD, int NR, int M_TILE, bool ALIGNED, bool HAS_BIAS>
[[kernel, max_total_threads_per_threadgroup(NSIMD * 32)]] void gemv_nt(
    device const T* a [[buffer(0)]],
    device const T* b [[buffer(1)]],
    device const T* bias [[buffer(2)]],
    device T* c [[buffer(3)]],
    constant GemvParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int VEC = 16 / int(sizeof(T));
  constexpr uint K_STRIDE = uint(32 * VEC);

  const uint batch_idx = tgid.z;
  const uint m_base = tgid.y * uint(M_TILE);
  const uint n_base = (tgid.x * uint(NSIMD) + sgid) * uint(NR);
  if (batch_idx >= p.batch || m_base >= p.m || n_base >= p.n) {
    return;
  }

  const uint m_count = min(uint(M_TILE), p.m - m_base);
  const uint K = p.k;
  const uint N = p.n;
  const ulong lda = ulong(p.lda);
  const ulong ldb = ulong(p.ldb);
  const ulong ldc = ulong(p.ldc);

  device const T* Ab = a + ulong(batch_idx) * p.batch_stride_a;
  device const T* Bb = b + ulong(batch_idx) * p.batch_stride_b;
  device T* Cb = c + ulong(batch_idx) * p.batch_stride_c;
  const uint k_vec_end = (K / uint(VEC)) * uint(VEC);

  // Register-minimal single-token decode fast path: 1 base weight pointer
  // (no b_row[NR] or wv[NR] register bloat) -> full GPU occupancy at NSIMD=8.
  if COOP_IF_CONSTEXPR (M_TILE == 1) {
    if (n_base + uint(NR) <= N) {
      device const T* a0 = Ab + ulong(m_base) * lda;
      device const T* b_base = Bb + ulong(n_base) * ldb;
      float acc1[NR];
      #pragma unroll
      for (int r = 0; r < NR; ++r) {
        acc1[r] = 0.0f;
      }
      constexpr bool kPaired = (NSIMD < 8) || !GemvIsBFloat<T>::value;
      for (uint k = lane * uint(VEC); k + uint(VEC) <= K; k += K_STRIDE) {
        const GemvVec<T, VEC> xv = gemv_load_vec<T, VEC, ALIGNED>(a0 + k);
        GemvNtM1Step<T, NR, ALIGNED, kPaired>::run(acc1, b_base + k, ldb, xv);
      }
      const uint kt = k_vec_end + lane;
      if (kt < K) {
        const float xtail = float(a0[kt]);
        device const T* bp = b_base + kt;
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
          acc1[r] = fma(float(*bp), xtail, acc1[r]);
          bp += ldb;
        }
      }
      #pragma unroll
      for (int r = 0; r < NR; ++r) {
        const float tot = simd_sum(acc1[r]);
        if (lane == 0u) {
          const uint gn = n_base + uint(r);
          Cb[ulong(m_base) * ldc + gn] =
              gemv_apply_epilogue<T, HAS_BIAS>(tot, m_base, gn, bias, p);
        }
      }
      return;
    }
  }

  device const T* a_row[M_TILE];
  #pragma unroll
  for (int im = 0; im < M_TILE; ++im) {
    const uint mr = (m_base + uint(im) < p.m) ? (m_base + uint(im)) : m_base;
    a_row[im] = Ab + ulong(mr) * lda;
  }

  device const T* b_row[NR];
  #pragma unroll
  for (int r = 0; r < NR; ++r) {
    const uint nr = (n_base + uint(r) < N) ? (n_base + uint(r)) : n_base;
    b_row[r] = Bb + ulong(nr) * ldb;
  }

  float acc[M_TILE][NR];
  #pragma unroll
  for (int im = 0; im < M_TILE; ++im) {
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
      acc[im][r] = 0.0f;
    }
  }

  uint k = lane * uint(VEC);
  for (; k + uint(VEC) <= K; k += K_STRIDE) {
    float xf[M_TILE][VEC];
    #pragma unroll
    for (int im = 0; im < M_TILE; ++im) {
      const GemvVec<T, VEC> xv =
          gemv_load_vec<T, VEC, ALIGNED>(a_row[im] + k);
      #pragma unroll
      for (int i = 0; i < VEC; ++i) {
        xf[im][i] = float(xv.v[i]);
      }
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
      const GemvVec<T, VEC> wv =
          gemv_load_vec<T, VEC, ALIGNED>(b_row[r] + k);
      #pragma unroll
      for (int im = 0; im < M_TILE; ++im) {
        float s = acc[im][r];
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
          s = fma(float(wv.v[i]), xf[im][i], s);
        }
        acc[im][r] = s;
      }
    }
  }

  // Scalar K-tail (at most VEC - 1 elements, handled in parallel by low lanes).
  const uint kt = k_vec_end + lane;
  if (kt < K) {
    float xtail[M_TILE];
    #pragma unroll
    for (int im = 0; im < M_TILE; ++im) {
      xtail[im] = float(a_row[im][kt]);
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
      const float wt = float(b_row[r][kt]);
      #pragma unroll
      for (int im = 0; im < M_TILE; ++im) {
        acc[im][r] = fma(wt, xtail[im], acc[im][r]);
      }
    }
  }

  #pragma unroll
  for (int r = 0; r < NR; ++r) {
    const uint gn = n_base + uint(r);
    if (gn >= N) {
      break;
    }
    #pragma unroll
    for (int im = 0; im < M_TILE; ++im) {
      const float tot = simd_sum(acc[im][r]);
      if (lane == 0u && uint(im) < m_count) {
        const uint gr = m_base + uint(im);
        Cb[ulong(gr) * ldc + gn] =
            gemv_apply_epilogue<T, HAS_BIAS>(tot, gr, gn, bias, p);
      }
    }
  }
}

// Intra-threadgroup Split-K NT GEMV for small-N / long-K projections (e.g.
// GQA K/V projections, MoE routers, dot products). NSIMD simdgroups split K
// cooperatively across NR output rows and reduce in 128B threadgroup scratch.
template <typename T, int NSIMD, int NR, bool ALIGNED, bool HAS_BIAS>
[[kernel, max_total_threads_per_threadgroup(NSIMD * 32)]] void gemv_nt_splitk(
    device const T* a [[buffer(0)]],
    device const T* b [[buffer(1)]],
    device const T* bias [[buffer(2)]],
    device T* c [[buffer(3)]],
    constant GemvParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int VEC = 16 / int(sizeof(T));
  constexpr uint K_STEP = uint(32 * VEC);
  constexpr uint K_STRIDE = uint(NSIMD) * K_STEP;

  const uint batch_idx = tgid.z;
  const uint gr = tgid.y;
  const uint n_base = tgid.x * uint(NR);
  if (batch_idx >= p.batch || gr >= p.m || n_base >= p.n) {
    return;
  }

  const uint K = p.k;
  const uint N = p.n;
  const ulong lda = ulong(p.lda);
  const ulong ldb = ulong(p.ldb);
  const ulong ldc = ulong(p.ldc);

  device const T* a_row =
      a + ulong(batch_idx) * p.batch_stride_a + ulong(gr) * lda;
  device const T* Bb = b + ulong(batch_idx) * p.batch_stride_b;
  device T* Cb = c + ulong(batch_idx) * p.batch_stride_c;

  const uint k_vec_end = (K / uint(VEC)) * uint(VEC);
  uint k = sgid * K_STEP + lane * uint(VEC);

  float acc[NR];
  #pragma unroll
  for (int r = 0; r < NR; ++r) {
    acc[r] = 0.0f;
  }

  if (n_base + uint(NR) <= N) {
    device const T* b_base = Bb + ulong(n_base) * ldb;
    for (; k + uint(VEC) <= K; k += K_STRIDE) {
      const GemvVec<T, VEC> xv = gemv_load_vec<T, VEC, ALIGNED>(a_row + k);
      GemvNtM1Step<T, NR, ALIGNED, true>::run(acc, b_base + k, ldb, xv);
    }
    if (sgid == 0u) {
      const uint kt = k_vec_end + lane;
      if (kt < K) {
        const float xt = float(a_row[kt]);
        device const T* bp = b_base + kt;
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
          acc[r] = fma(float(*bp), xt, acc[r]);
          bp += ldb;
        }
      }
    }
  } else {
    device const T* b_row[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
      const uint nr = (n_base + uint(r) < N) ? (n_base + uint(r)) : n_base;
      b_row[r] = Bb + ulong(nr) * ldb;
    }
    for (; k + uint(VEC) <= K; k += K_STRIDE) {
      const GemvVec<T, VEC> xv = gemv_load_vec<T, VEC, ALIGNED>(a_row + k);
      float xf[VEC];
      #pragma unroll
      for (int i = 0; i < VEC; ++i) {
        xf[i] = float(xv.v[i]);
      }
      #pragma unroll
      for (int r = 0; r < NR; ++r) {
        const GemvVec<T, VEC> wv = gemv_load_vec<T, VEC, ALIGNED>(b_row[r] + k);
        float s = acc[r];
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
          s = fma(float(wv.v[i]), xf[i], s);
        }
        acc[r] = s;
      }
    }
    if (sgid == 0u) {
      const uint kt = k_vec_end + lane;
      if (kt < K) {
        const float xt = float(a_row[kt]);
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
          acc[r] = fma(float(b_row[r][kt]), xt, acc[r]);
        }
      }
    }
  }

  threadgroup float partials[NSIMD][NR];
  #pragma unroll
  for (int r = 0; r < NR; ++r) {
    const float s = simd_sum(acc[r]);
    if (lane == 0u) {
      partials[sgid][r] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sgid == 0u) {
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
      const uint gn = n_base + uint(r);
      if (gn >= N) {
        break;
      }
      float v = (lane < uint(NSIMD)) ? partials[lane][r] : 0.0f;
      v = simd_sum(v);
      if (lane == 0u) {
        Cb[ulong(gr) * ldc + gn] =
            gemv_apply_epilogue<T, HAS_BIAS>(v, gr, gn, bias, p);
      }
    }
  }
}

#define REGISTER_GEMV_NN(DT, NSIMD, KQ, MT, AL_TAG, AL, BI_TAG, BI)           \
  template [[host_name("gemv_nn_" #DT "_" #NSIMD "_" #KQ "_m" #MT "_" AL_TAG  \
                       "_" BI_TAG)]]                                           \
  kernel void gemv_nn<DT, NSIMD, KQ, MT, AL, BI>(                              \
      device const DT * a [[buffer(0)]],                                       \
      device const DT * b [[buffer(1)]],                                       \
      device const DT * bias [[buffer(2)]],                                    \
      device DT * c [[buffer(3)]],                                             \
      constant GemvParams & p [[buffer(4)]],                                   \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint sgid [[simdgroup_index_in_threadgroup]],                            \
      uint lane [[thread_index_in_simdgroup]]);

#define REGISTER_GEMV_NN_BI(DT, NSIMD, KQ, MT, AL_TAG, AL)                    \
  REGISTER_GEMV_NN(DT, NSIMD, KQ, MT, AL_TAG, AL, "none", false)              \
  REGISTER_GEMV_NN(DT, NSIMD, KQ, MT, AL_TAG, AL, "bias", true)

#define REGISTER_GEMV_NT(DT, NSIMD, NR, MT, AL_TAG, AL, BI_TAG, BI)           \
  template [[host_name("gemv_nt_" #DT "_" #NSIMD "_r" #NR "_m" #MT "_" AL_TAG \
                       "_" BI_TAG)]]                                           \
  kernel void gemv_nt<DT, NSIMD, NR, MT, AL, BI>(                              \
      device const DT * a [[buffer(0)]],                                       \
      device const DT * b [[buffer(1)]],                                       \
      device const DT * bias [[buffer(2)]],                                    \
      device DT * c [[buffer(3)]],                                             \
      constant GemvParams & p [[buffer(4)]],                                   \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint sgid [[simdgroup_index_in_threadgroup]],                            \
      uint lane [[thread_index_in_simdgroup]]);

#define REGISTER_GEMV_NT_BI(DT, NSIMD, NR, MT, AL_TAG, AL)                    \
  REGISTER_GEMV_NT(DT, NSIMD, NR, MT, AL_TAG, AL, "none", false)              \
  REGISTER_GEMV_NT(DT, NSIMD, NR, MT, AL_TAG, AL, "bias", true)

#define REGISTER_GEMV_NT_SK(DT, NSIMD, NR, AL_TAG, AL, BI_TAG, BI)            \
  template [[host_name("gemv_nt_sk_" #DT "_" #NSIMD "_r" #NR "_" AL_TAG "_"   \
                       BI_TAG)]]                                               \
  kernel void gemv_nt_splitk<DT, NSIMD, NR, AL, BI>(                           \
      device const DT * a [[buffer(0)]],                                       \
      device const DT * b [[buffer(1)]],                                       \
      device const DT * bias [[buffer(2)]],                                    \
      device DT * c [[buffer(3)]],                                             \
      constant GemvParams & p [[buffer(4)]],                                   \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint sgid [[simdgroup_index_in_threadgroup]],                            \
      uint lane [[thread_index_in_simdgroup]]);

#define REGISTER_GEMV_NT_SK_BI(DT, NSIMD, NR, AL_TAG, AL)                     \
  REGISTER_GEMV_NT_SK(DT, NSIMD, NR, AL_TAG, AL, "none", false)               \
  REGISTER_GEMV_NT_SK(DT, NSIMD, NR, AL_TAG, AL, "bias", true)

#define REGISTER_GEMV_DTYPE(DT)                  \
  REGISTER_GEMV_NN_BI(DT, 16, 4, 1, "al", true)  \
  REGISTER_GEMV_NN_BI(DT,  8, 4, 1, "al", true)  \
  REGISTER_GEMV_NN_BI(DT, 16, 8, 1, "al", true)  \
  REGISTER_GEMV_NN_BI(DT,  8, 4, 4, "al", true)  \
  REGISTER_GEMV_NN_BI(DT,  8, 4, 1, "un", false) \
  REGISTER_GEMV_NN_BI(DT,  8, 4, 4, "un", false) \
  REGISTER_GEMV_NT_BI(DT,  8, 4, 1, "al", true)  \
  REGISTER_GEMV_NT_BI(DT,  8, 2, 1, "al", true)  \
  REGISTER_GEMV_NT_BI(DT,  8, 4, 1, "un", false) \
  REGISTER_GEMV_NT_BI(DT,  8, 2, 1, "un", false) \
  REGISTER_GEMV_NT_BI(DT,  4, 4, 1, "al", true)  \
  REGISTER_GEMV_NT_BI(DT,  4, 1, 1, "al", true)  \
  REGISTER_GEMV_NT_BI(DT,  4, 4, 4, "al", true)  \
  REGISTER_GEMV_NT_BI(DT,  4, 4, 1, "un", false) \
  REGISTER_GEMV_NT_BI(DT,  4, 1, 1, "un", false) \
  REGISTER_GEMV_NT_BI(DT,  4, 4, 4, "un", false) \
  REGISTER_GEMV_NT_SK_BI(DT, 4, 4, "al", true)   \
  REGISTER_GEMV_NT_SK_BI(DT, 4, 2, "al", true)   \
  REGISTER_GEMV_NT_SK_BI(DT, 4, 4, "un", false)  \
  REGISTER_GEMV_NT_SK_BI(DT, 4, 2, "un", false)  \
  REGISTER_GEMV_NT_SK_BI(DT, 8, 4, "al", true)   \
  REGISTER_GEMV_NT_SK_BI(DT, 8, 2, "al", true)   \
  REGISTER_GEMV_NT_SK_BI(DT, 8, 1, "al", true)   \
  REGISTER_GEMV_NT_SK_BI(DT, 8, 4, "un", false)  \
  REGISTER_GEMV_NT_SK_BI(DT, 8, 2, "un", false)  \
  REGISTER_GEMV_NT_SK_BI(DT, 8, 1, "un", false)

REGISTER_GEMV_DTYPE(float)
REGISTER_GEMV_DTYPE(half)
REGISTER_GEMV_DTYPE(bfloat)

// ---------------------------------------------------------------------------
// Metal 3.2+ Tiled Integer Matrix Product: C[M, N] (int32) = A[M, K] @ B[K, N]
// ---------------------------------------------------------------------------

struct IntMMParams {
  uint32_t m;
  uint32_t k;
  uint32_t n;
  uint32_t pad0;
};

template <typename AType>
[[kernel, max_total_threads_per_threadgroup(256)]]
void int_mm_tiled(
    device const AType* a [[buffer(0)]],
    device const int8_t* b [[buffer(1)]],
    device int32_t* c [[buffer(2)]],
    constant IntMMParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]) {
  threadgroup int32_t As[16][17];
  threadgroup int32_t Bs[16][17];

  const uint row = tgid.y * 16u + ltid.y;
  const uint col = tgid.x * 16u + ltid.x;
  const uint M = p.m;
  const uint K = p.k;
  const uint N = p.n;
  const ulong k_stride = ulong(K);
  const ulong n_stride = ulong(N);

  int32_t acc = 0;
  for (uint kk = 0u; kk < K; kk += 16u) {
    const uint ak = kk + ltid.x;
    As[ltid.y][ltid.x] =
        (row < M && ak < K) ? int32_t(a[ulong(row) * k_stride + ulong(ak)]) : 0;
    const uint bk = kk + ltid.y;
    Bs[ltid.y][ltid.x] =
        (bk < K && col < N) ? int32_t(b[ulong(bk) * n_stride + ulong(col)]) : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
      acc += As[ltid.y][i] * Bs[i][ltid.x];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (row < M && col < N) {
    c[ulong(row) * n_stride + ulong(col)] = acc;
  }
}

template [[host_name("int_mm_tiled_i8")]]
kernel void int_mm_tiled<int8_t>(
    device const int8_t* a [[buffer(0)]],
    device const int8_t* b [[buffer(1)]],
    device int32_t* c [[buffer(2)]],
    constant IntMMParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]);

template [[host_name("int_mm_tiled_u8")]]
kernel void int_mm_tiled<uint8_t>(
    device const uint8_t* a [[buffer(0)]],
    device const int8_t* b [[buffer(1)]],
    device int32_t* c [[buffer(2)]],
    constant IntMMParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]);

// ---------------------------------------------------------------------------
// Metal 3.2+ Fused Outer-Product Update: out[i, j] = beta * self + alpha * v1[i] * v2[j]
// ---------------------------------------------------------------------------

struct AddrParams {
  uint32_t m;
  uint32_t n;
  uint32_t self_row_stride;
  uint32_t self_col_stride;
  float alpha;
  float beta;
};

template <typename T>
kernel void addr_fused(
    device const T* self_in [[buffer(0)]],
    device const T* vec1 [[buffer(1)]],
    device const T* vec2 [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant AddrParams& p [[buffer(4)]],
    uint2 pos [[thread_position_in_grid]]) {
  if (pos.x >= p.n || pos.y >= p.m) {
    return;
  }
  float v = p.alpha * float(vec1[pos.y]) * float(vec2[pos.x]);
  if (p.beta != 0.0f) {
    const ulong si = ulong(pos.y) * ulong(p.self_row_stride) +
                     ulong(pos.x) * ulong(p.self_col_stride);
    v = fma(p.beta, float(self_in[si]), v);
  }
  out[ulong(pos.y) * ulong(p.n) + ulong(pos.x)] = T(v);
}

#define REGISTER_ADDR_FUSED(DT)                                                \
  template [[host_name("addr_fused_" #DT)]] kernel void addr_fused<DT>(        \
      device const DT * self_in [[buffer(0)]],                                 \
      device const DT * vec1 [[buffer(1)]],                                    \
      device const DT * vec2 [[buffer(2)]],                                    \
      device DT * out [[buffer(3)]],                                           \
      constant AddrParams & p [[buffer(4)]],                                   \
      uint2 pos [[thread_position_in_grid]]);

REGISTER_ADDR_FUSED(float)
REGISTER_ADDR_FUSED(half)
REGISTER_ADDR_FUSED(bfloat)

// ---------------------------------------------------------------------------
// Metal 3.2+ Linear Combination: out[o, s] (+)= sum_j coeff[o, j] * in[j, s]
// ---------------------------------------------------------------------------

struct LinearCombParams {
  uint32_t n_out;
  uint32_t n_in;
  uint32_t accumulate;
  uint32_t pad0;
  uint64_t inner;
};

template <typename T>
kernel void compute_linear_combination_float(
    device const T* in_buf [[buffer(0)]],
    device const T* coeff [[buffer(1)]],
    device T* out_buf [[buffer(2)]],
    constant LinearCombParams& p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
  const uint o = pos.y;
  const ulong s = ulong(pos.x);
  if (o >= p.n_out || s >= p.inner) {
    return;
  }
  const ulong out_idx = ulong(o) * p.inner + s;
  float acc = (p.accumulate != 0u) ? float(out_buf[out_idx]) : 0.0f;
  const ulong crow = ulong(o) * ulong(p.n_in);
  for (uint j = 0u; j < p.n_in; ++j) {
    acc = fma(float(coeff[crow + ulong(j)]),
              float(in_buf[ulong(j) * p.inner + s]), acc);
  }
  out_buf[out_idx] = T(acc);
}

template <typename T>
kernel void compute_linear_combination_int(
    device const T* in_buf [[buffer(0)]],
    device const T* coeff [[buffer(1)]],
    device T* out_buf [[buffer(2)]],
    constant LinearCombParams& p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
  const uint o = pos.y;
  const ulong s = ulong(pos.x);
  if (o >= p.n_out || s >= p.inner) {
    return;
  }
  const ulong out_idx = ulong(o) * p.inner + s;
  T acc = (p.accumulate != 0u) ? out_buf[out_idx] : T(0);
  const ulong crow = ulong(o) * ulong(p.n_in);
  for (uint j = 0u; j < p.n_in; ++j) {
    acc += in_buf[ulong(j) * p.inner + s] * coeff[crow + ulong(j)];
  }
  out_buf[out_idx] = acc;
}

template <typename CT, typename RT>
kernel void compute_linear_combination_complex(
    device const CT* in_buf [[buffer(0)]],
    device const RT* coeff [[buffer(1)]],
    device CT* out_buf [[buffer(2)]],
    constant LinearCombParams& p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
  const uint o = pos.y;
  const ulong s = ulong(pos.x);
  if (o >= p.n_out || s >= p.inner) {
    return;
  }
  const ulong out_idx = ulong(o) * p.inner + s;
  float2 acc = (p.accumulate != 0u) ? float2(out_buf[out_idx]) : float2(0.0f);
  const ulong crow = ulong(o) * ulong(p.n_in);
  for (uint j = 0u; j < p.n_in; ++j) {
    const float c = float(coeff[crow + ulong(j)]);
    acc += float2(in_buf[ulong(j) * p.inner + s]) * c;
  }
  out_buf[out_idx] = CT(acc);
}

#define REGISTER_CLC_FLOAT(DT)                                                 \
  template [[host_name("compute_linear_combination_" #DT)]] kernel void        \
  compute_linear_combination_float<DT>(                                        \
      device const DT * in_buf [[buffer(0)]],                                  \
      device const DT * coeff [[buffer(1)]],                                   \
      device DT * out_buf [[buffer(2)]],                                       \
      constant LinearCombParams & p [[buffer(3)]],                             \
      uint2 pos [[thread_position_in_grid]]);

#define REGISTER_CLC_INT(DT)                                                   \
  template [[host_name("compute_linear_combination_" #DT)]] kernel void        \
  compute_linear_combination_int<DT>(                                          \
      device const DT * in_buf [[buffer(0)]],                                  \
      device const DT * coeff [[buffer(1)]],                                   \
      device DT * out_buf [[buffer(2)]],                                       \
      constant LinearCombParams & p [[buffer(3)]],                             \
      uint2 pos [[thread_position_in_grid]]);

REGISTER_CLC_FLOAT(float)
REGISTER_CLC_FLOAT(half)
REGISTER_CLC_FLOAT(bfloat)
REGISTER_CLC_INT(int)
REGISTER_CLC_INT(long)

template [[host_name("compute_linear_combination_complex_float")]]
kernel void compute_linear_combination_complex<float2, float>(
    device const float2* in_buf [[buffer(0)]],
    device const float* coeff [[buffer(1)]],
    device float2* out_buf [[buffer(2)]],
    constant LinearCombParams& p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]);

template [[host_name("compute_linear_combination_complex_half")]]
kernel void compute_linear_combination_complex<half2, half>(
    device const half2* in_buf [[buffer(0)]],
    device const half* coeff [[buffer(1)]],
    device half2* out_buf [[buffer(2)]],
    constant LinearCombParams& p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]);

// ---------------------------------------------------------------------------
// Metal 3.2+ OCP FP8 (E4M3FN / E5M2) -> Float32 Dequantization Kernels
// ---------------------------------------------------------------------------

kernel void fp8_e4m3fn_to_float(
    device const uint8_t* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint64_t& n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  if (ulong(tid) >= n) {
    return;
  }
  const uint8_t bits = src[tid];
  const uint32_t sign = (uint32_t(bits & 0x80u) << 24u);
  const uint32_t exp = uint32_t((bits >> 3u) & 0x0Fu);
  const uint32_t mant = uint32_t(bits & 0x07u);
  uint32_t fbits = 0u;
  if (exp == 0x0Fu && mant == 0x07u) {
    fbits = sign | 0x7FC00000u;
  } else if (exp == 0u) {
    if (mant == 0u) {
      fbits = sign;
    } else {
      float v = float(mant) * (1.0f / 512.0f);
      fbits = as_type<uint32_t>(v) | sign;
    }
  } else {
    fbits = sign | ((exp + 120u) << 23u) | (mant << 20u);
  }
  dst[tid] = as_type<float>(fbits);
}

kernel void fp8_e5m2_to_float(
    device const uint8_t* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint64_t& n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  if (ulong(tid) >= n) {
    return;
  }
  const uint8_t bits = src[tid];
  const uint32_t sign = (uint32_t(bits & 0x80u) << 24u);
  const uint32_t exp = uint32_t((bits >> 2u) & 0x1Fu);
  const uint32_t mant = uint32_t(bits & 0x03u);
  uint32_t fbits = 0u;
  if (exp == 0x1Fu) {
    fbits = sign | 0x7F800000u | (mant << 21u);
  } else if (exp == 0u) {
    if (mant == 0u) {
      fbits = sign;
    } else {
      float v = float(mant) * (1.0f / 65536.0f);
      fbits = as_type<uint32_t>(v) | sign;
    }
  } else {
    fbits = sign | ((exp + 112u) << 23u) | (mant << 21u);
  }
  dst[tid] = as_type<float>(fbits);
}

// ---------------------------------------------------------------------------
// Shared Dense GEMM / AddMM Parameter Structs & Hardware-Friendly Bit Swizzle
// ---------------------------------------------------------------------------

struct GemmMPPParams {
  uint32_t m;
  uint32_t k;
  uint32_t n;
  uint32_t batch;
  uint32_t lda;
  uint32_t ldb;
  uint32_t ldc;
  uint32_t swizzle_log;
  uint64_t batch_stride_a;
  uint64_t batch_stride_b;
  uint64_t batch_stride_c;
};

struct AddMMMPPParams {
  uint32_t m;
  uint32_t k;
  uint32_t n;
  uint32_t lda;
  uint32_t ldb;
  uint32_t ldc;
  uint32_t bias_row_stride;
  uint32_t bias_col_stride;
  float alpha;
  float beta;
  uint32_t swizzle_log;
  uint32_t pad1;
};

// Bit-swizzled 2D threadgroup mapping compatible with hardware 2D scheduling:
// groups (1 << swizzle_log) M-tiles along X so adjacent cores share B slabs
// in L2/SLC without fighting the GPU's native 2D rasterizer.
inline uint2 bit_swizzle_tile_2d(uint2 tgid_xy, uint swizzle_log) {
  const uint mask = (1u << swizzle_log) - 1u;
  const uint tile_y = (tgid_xy.y << swizzle_log) + (tgid_xy.x & mask);
  const uint tile_x = tgid_xy.x >> swizzle_log;
  return uint2(tile_x, tile_y);
}

// 4-column vertical-strip 2D threadgroup swizzle for large square NN GEMMs:
// sweeps M within 4-column B strips so B stays resident in L2/SLC across all
// M-tiles while preserving 2D hardware locality on (tiles_n, tiles_m) grids.
template <int BM, int BN>
inline uint2 swizzle_tile_2d(uint2 tgid_xy, uint m, uint n) {
  const uint tiles_n = (n + uint(BN) - 1u) / uint(BN);
  const uint tiles_m = (m + uint(BM) - 1u) / uint(BM);
  const uint linear_id = tgid_xy.y * tiles_n + tgid_xy.x;
  if (tiles_m <= 8u && tiles_n > tiles_m) {
    const uint tile_m = linear_id % tiles_m;
    const uint tile_n = linear_id / tiles_m;
    return uint2(tile_n, tile_m);
  }
  const uint group_n = 4u;
  const uint tiles_per_group = tiles_m * group_n;
  const uint group_id = linear_id / tiles_per_group;
  const uint first_n = group_id * group_n;
  const uint group_width = min(group_n, tiles_n - first_n);
  const uint id_in_group = linear_id - group_id * tiles_per_group;
  const uint tile_m = id_in_group / group_width;
  const uint tile_n = first_n + (id_in_group % group_width);
  return uint2(tile_n, tile_m);
}

template <int BM, int BN>
inline uint2 resolve_gemm_tile_2d(uint2 tgid_xy, uint m, uint n,
                                  uint swizzle_log) {
  if (swizzle_log == 0xFFFFFFFFu) {
    return swizzle_tile_2d<BM, BN>(tgid_xy, m, n);
  }
  return bit_swizzle_tile_2d(tgid_xy, swizzle_log);
}

// ---------------------------------------------------------------------------
// Metal 3.2+ Strict IEEE-754 FP32 SIMD-Group Matrix GEMM & Fused AddMM
// Runs inside the concurrent Metal compute encoder (zero encoder breaks, zero
// external framework dispatch) with zero-spill float2 accumulator tiling,
// direct 1-row-per-thread 128-bit float4 loads into +4 padded threadgroup
// scratch, serpentine 8x8 MMA, and 64-bit float2 stores + fused bias epilogue.
// ---------------------------------------------------------------------------

inline short2 sg8x8_lane_coord(ushort lane) {
  const short qid = short(lane >> 2u);
  const short fm = (qid & 4) + ((short(lane) >> 1) & 3);
  const short fn = ((qid & 2) * 2) + ((short(lane) & 1) * 2);
  return short2(fn, fm);
}

inline void sg8x8_mma_f2(thread float2& d,
                         const thread float2& a,
                         const thread float2& b,
                         const thread float2& c) {
  simdgroup_float8x8 dm;
  simdgroup_float8x8 am;
  simdgroup_float8x8 bm;
  simdgroup_float8x8 cm;
  am.thread_elements()[0] = a.x;
  am.thread_elements()[1] = a.y;
  bm.thread_elements()[0] = b.x;
  bm.thread_elements()[1] = b.y;
  cm.thread_elements()[0] = c.x;
  cm.thread_elements()[1] = c.y;
  simdgroup_multiply_accumulate(dm, am, bm, cm);
  d = float2(dm.thread_elements()[0], dm.thread_elements()[1]);
}

template <int BM, int BN, int BK, int WM, int WN, bool TRANS_A, bool TRANS_B>
inline void sg_fp32_mma_step(
    thread float2 (&acc)[BM / (8 * WM)][BN / (8 * WN)],
    const threadgroup float* As,
    const threadgroup float* Bs,
    int as_base,
    int bs_base) {
  constexpr int TM = BM / (8 * WM);
  constexpr int TN = BN / (8 * WN);
  constexpr int LDA_TG = (TRANS_A ? BM : BK) + 4;
  constexpr int LDB_TG = (TRANS_B ? BK : BN) + 4;
  constexpr int A_STR_M = TRANS_A ? 1 : LDA_TG;
  constexpr int A_STR_K = TRANS_A ? LDA_TG : 1;
  constexpr int B_STR_K = TRANS_B ? 1 : LDB_TG;
  constexpr int B_STR_N = TRANS_B ? LDB_TG : 1;
  constexpr int A_M_STEP = 8 * WM * A_STR_M;
  constexpr int B_N_STEP = 8 * WN * B_STR_N;
  constexpr int A_K_STEP = 8 * A_STR_K;
  constexpr int B_K_STEP = 8 * B_STR_K;

  const threadgroup float* ap = As + as_base;
  const threadgroup float* bp = Bs + bs_base;

  #pragma unroll
  for (int kk = 0; kk < BK; kk += 8) {
    simdgroup_barrier(mem_flags::mem_none);
    float2 ma[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
      const threadgroup float* p = ap + m * A_M_STEP;
      ma[m] = (!TRANS_A) ? *reinterpret_cast<const threadgroup float2*>(p)
                         : float2(p[0], p[A_STR_K]);
    }

    simdgroup_barrier(mem_flags::mem_none);
    float2 mb[TN];
    #pragma unroll
    for (int n = 0; n < TN; ++n) {
      const threadgroup float* p = bp + n * B_N_STEP;
      mb[n] = (!TRANS_B) ? *reinterpret_cast<const threadgroup float2*>(p)
                         : float2(p[0], p[B_STR_N]);
    }

    simdgroup_barrier(mem_flags::mem_none);
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
      #pragma unroll
      for (int n = 0; n < TN; ++n) {
        const int ns = ((m & 1) != 0) ? (TN - 1 - n) : n;
        sg8x8_mma_f2(acc[m][ns], ma[m], mb[ns], acc[m][ns]);
      }
    }

    ap += A_K_STEP;
    bp += B_K_STEP;
  }
}

template <int BM, int BN, int BK, int WM, int WN, bool TRANS_A, bool TRANS_B>
inline void sg_fp32_k_loop(
    thread float2 (&acc)[BM / (8 * WM)][BN / (8 * WN)],
    device const float* Ap,
    device const float* Bp,
    int lda,
    int ldb,
    int k,
    threadgroup float* As,
    threadgroup float* Bs,
    uint tid,
    int as_base,
    int bs_base) {
  constexpr int TM = BM / (8 * WM);
  constexpr int TN = BN / (8 * WN);
  constexpr int TGP_SIZE = WM * WN * 32;
  constexpr int A_ROWS = TRANS_A ? BK : BM;
  constexpr int A_COLS = TRANS_A ? BM : BK;
  constexpr int B_ROWS = TRANS_B ? BN : BK;
  constexpr int B_COLS = TRANS_B ? BK : BN;
  constexpr int LDA_TG = A_COLS + 4;
  constexpr int LDB_TG = B_COLS + 4;
  constexpr int VEC_A4 = (A_ROWS * A_COLS) / (TGP_SIZE * 4);
  constexpr int VEC_B4 = (B_ROWS * B_COLS) / (TGP_SIZE * 4);
  constexpr int TCOLS_A = A_COLS / (VEC_A4 * 4);
  constexpr int TCOLS_B = B_COLS / (VEC_B4 * 4);

  #pragma unroll
  for (int m = 0; m < TM; ++m) {
    #pragma unroll
    for (int n = 0; n < TN; ++n) {
      acc[m][n] = float2(0.0f);
    }
  }

  const int ar0 = int(tid) / TCOLS_A;
  const int ac0 = (int(tid) % TCOLS_A) * (VEC_A4 * 4);
  const int br0 = int(tid) / TCOLS_B;
  const int bc0 = (int(tid) % TCOLS_B) * (VEC_B4 * 4);

  device const float4* a_src4 = reinterpret_cast<device const float4*>(
      Ap + uint64_t(ar0) * uint64_t(lda) + uint64_t(ac0));
  device const float4* b_src4 = reinterpret_cast<device const float4*>(
      Bp + uint64_t(br0) * uint64_t(ldb) + uint64_t(bc0));
  threadgroup float4* a_dst4 =
      reinterpret_cast<threadgroup float4*>(As + ar0 * LDA_TG + ac0);
  threadgroup float4* b_dst4 =
      reinterpret_cast<threadgroup float4*>(Bs + br0 * LDB_TG + bc0);

  const uint64_t a_step4 =
      (TRANS_A ? (uint64_t(BK) * uint64_t(lda)) : uint64_t(BK)) >> 2u;
  const uint64_t b_step4 =
      (TRANS_B ? uint64_t(BK) : (uint64_t(BK) * uint64_t(ldb))) >> 2u;
  const int k_iters = k / BK;

  for (int it = 0; it < k_iters; ++it) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int v = 0; v < VEC_A4; ++v) {
      a_dst4[v] = a_src4[v];
    }
    #pragma unroll
    for (int v = 0; v < VEC_B4; ++v) {
      b_dst4[v] = b_src4[v];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sg_fp32_mma_step<BM, BN, BK, WM, WN, TRANS_A, TRANS_B>(
        acc, As, Bs, as_base, bs_base);

    a_src4 += a_step4;
    b_src4 += b_step4;
  }
}

template <int BM, int BN, int BK, int WM, int WN, bool TRANS_A, bool TRANS_B>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]]
void gemm_sg_fp32_al(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant GemmMPPParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int batch_idx = int(tgid.z);
  if (batch_idx >= int(p.batch)) {
    return;
  }

  const uint2 sw = resolve_gemm_tile_2d<BM, BN>(tgid.xy, p.m, p.n, p.swizzle_log);
  const int c_row = int(sw.y) * BM;
  const int c_col = int(sw.x) * BN;
  if (c_row >= int(p.m) || c_col >= int(p.n)) {
    return;
  }

  constexpr int TM = BM / (8 * WM);
  constexpr int TN = BN / (8 * WN);
  constexpr int A_ROWS = TRANS_A ? BK : BM;
  constexpr int A_COLS = TRANS_A ? BM : BK;
  constexpr int B_ROWS = TRANS_B ? BN : BK;
  constexpr int B_COLS = TRANS_B ? BK : BN;
  constexpr int LDA_TG = A_COLS + 4;
  constexpr int LDB_TG = B_COLS + 4;
  constexpr int A_STR_M = TRANS_A ? 1 : LDA_TG;
  constexpr int A_STR_K = TRANS_A ? LDA_TG : 1;
  constexpr int B_STR_K = TRANS_B ? 1 : LDB_TG;
  constexpr int B_STR_N = TRANS_B ? LDB_TG : 1;

  threadgroup float4 As4[(A_ROWS * LDA_TG) / 4];
  threadgroup float4 Bs4[(B_ROWS * LDB_TG) / 4];
  threadgroup float* As = reinterpret_cast<threadgroup float*>(As4);
  threadgroup float* Bs = reinterpret_cast<threadgroup float*>(Bs4);

  const int lda = int(p.lda);
  const int ldb = int(p.ldb);
  const int ldc = int(p.ldc);

  device const float* Ab =
      a + uint64_t(batch_idx) * p.batch_stride_a +
      (TRANS_A ? uint64_t(c_row) : uint64_t(c_row) * uint64_t(lda));
  device const float* Bb =
      b + uint64_t(batch_idx) * p.batch_stride_b +
      (TRANS_B ? uint64_t(c_col) * uint64_t(ldb) : uint64_t(c_col));
  device float* Cb =
      c + uint64_t(batch_idx) * p.batch_stride_c +
      uint64_t(c_row) * uint64_t(ldc) + uint64_t(c_col);

  const short2 sc = sg8x8_lane_coord(ushort(lane));
  const int sm = int(sgid / uint(WN)) * 8 + int(sc.y);
  const int sn = int(sgid % uint(WN)) * 8 + int(sc.x);
  const int as_base = sm * A_STR_M + int(sc.x) * A_STR_K;
  const int bs_base = int(sc.y) * B_STR_K + sn * B_STR_N;

  float2 acc[TM][TN];
  sg_fp32_k_loop<BM, BN, BK, WM, WN, TRANS_A, TRANS_B>(
      acc, Ab, Bb, lda, ldb, int(p.k), As, Bs, tid, as_base, bs_base);

  #pragma unroll
  for (int m = 0; m < TM; ++m) {
    const uint64_t row_off = uint64_t(sm + m * (8 * WM)) * uint64_t(ldc);
    #pragma unroll
    for (int n = 0; n < TN; ++n) {
      const uint64_t col_off = uint64_t(sn + n * (8 * WN));
      *reinterpret_cast<device float2*>(Cb + row_off + col_off) = acc[m][n];
    }
  }
}

template <int BM, int BN, int BK, int WM, int WN, bool TRANS_B>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]]
void addmm_sg_fp32_al(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* c [[buffer(3)]],
    constant AddMMMPPParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint2 sw = resolve_gemm_tile_2d<BM, BN>(tgid.xy, p.m, p.n, p.swizzle_log);
  const int c_row = int(sw.y) * BM;
  const int c_col = int(sw.x) * BN;
  if (c_row >= int(p.m) || c_col >= int(p.n)) {
    return;
  }

  constexpr int TM = BM / (8 * WM);
  constexpr int TN = BN / (8 * WN);
  constexpr int A_ROWS = BM;
  constexpr int A_COLS = BK;
  constexpr int B_ROWS = TRANS_B ? BN : BK;
  constexpr int B_COLS = TRANS_B ? BK : BN;
  constexpr int LDA_TG = A_COLS + 4;
  constexpr int LDB_TG = B_COLS + 4;
  constexpr int A_STR_M = LDA_TG;
  constexpr int A_STR_K = 1;
  constexpr int B_STR_K = TRANS_B ? 1 : LDB_TG;
  constexpr int B_STR_N = TRANS_B ? LDB_TG : 1;

  threadgroup float4 As4[(A_ROWS * LDA_TG) / 4];
  threadgroup float4 Bs4[(B_ROWS * LDB_TG) / 4];
  threadgroup float* As = reinterpret_cast<threadgroup float*>(As4);
  threadgroup float* Bs = reinterpret_cast<threadgroup float*>(Bs4);

  const int lda = int(p.lda);
  const int ldb = int(p.ldb);
  const int ldc = int(p.ldc);

  device const float* Ab = a + uint64_t(c_row) * uint64_t(lda);
  device const float* Bb =
      b + (TRANS_B ? uint64_t(c_col) * uint64_t(ldb) : uint64_t(c_col));
  device float* Cb = c + uint64_t(c_row) * uint64_t(ldc) + uint64_t(c_col);

  const short2 sc = sg8x8_lane_coord(ushort(lane));
  const int sm = int(sgid / uint(WN)) * 8 + int(sc.y);
  const int sn = int(sgid % uint(WN)) * 8 + int(sc.x);
  const int as_base = sm * A_STR_M + int(sc.x) * A_STR_K;
  const int bs_base = int(sc.y) * B_STR_K + sn * B_STR_N;

  float2 acc[TM][TN];
  sg_fp32_k_loop<BM, BN, BK, WM, WN, false, TRANS_B>(
      acc, Ab, Bb, lda, ldb, int(p.k), As, Bs, tid, as_base, bs_base);

  const float alpha = p.alpha;
  const float beta = p.beta;
  if (beta == 0.0f) {
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
      const uint64_t row_off = uint64_t(sm + m * (8 * WM)) * uint64_t(ldc);
      #pragma unroll
      for (int n = 0; n < TN; ++n) {
        const uint64_t col_off = uint64_t(sn + n * (8 * WN));
        *reinterpret_cast<device float2*>(Cb + row_off + col_off) =
            alpha * acc[m][n];
      }
    }
    return;
  }

  if (p.bias_row_stride == 0u && p.bias_col_stride == 1u) {
    float2 bv[TN];
    #pragma unroll
    for (int n = 0; n < TN; ++n) {
      const int gc = c_col + sn + n * (8 * WN);
      bv[n] = float2(beta * bias[gc], beta * bias[gc + 1]);
    }
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
      const uint64_t row_off = uint64_t(sm + m * (8 * WM)) * uint64_t(ldc);
      #pragma unroll
      for (int n = 0; n < TN; ++n) {
        const uint64_t col_off = uint64_t(sn + n * (8 * WN));
        const float2 out_v =
            (alpha == 1.0f) ? (acc[m][n] + bv[n]) : fma(alpha, acc[m][n], bv[n]);
        *reinterpret_cast<device float2*>(Cb + row_off + col_off) = out_v;
      }
    }
    return;
  }

  if (p.bias_row_stride == 0u && p.bias_col_stride == 0u) {
    const float2 bv = float2(beta * bias[0]);
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
      const uint64_t row_off = uint64_t(sm + m * (8 * WM)) * uint64_t(ldc);
      #pragma unroll
      for (int n = 0; n < TN; ++n) {
        const uint64_t col_off = uint64_t(sn + n * (8 * WN));
        *reinterpret_cast<device float2*>(Cb + row_off + col_off) =
            fma(alpha, acc[m][n], bv);
      }
    }
    return;
  }

  #pragma unroll
  for (int m = 0; m < TM; ++m) {
    const int lr = sm + m * (8 * WM);
    const uint64_t row_off = uint64_t(lr) * uint64_t(ldc);
    const uint64_t b_row = uint64_t(c_row + lr) * uint64_t(p.bias_row_stride);
    #pragma unroll
    for (int n = 0; n < TN; ++n) {
      const int lc = sn + n * (8 * WN);
      const float2 bv = float2(
          bias[b_row + uint64_t(c_col + lc) * uint64_t(p.bias_col_stride)],
          bias[b_row + uint64_t(c_col + lc + 1) * uint64_t(p.bias_col_stride)]);
      *reinterpret_cast<device float2*>(Cb + row_off + uint64_t(lc)) =
          fma(alpha, acc[m][n], beta * bv);
    }
  }
}

#define REGISTER_GEMM_SG_FP32_AL(BM, BN, BK, WM, WN, TA, TB, TTAG)             \
  template [[host_name("gemm_sg_fp32_al_" #TTAG "_" #BM "_" #BN "_" #BK)]]    \
  kernel void gemm_sg_fp32_al<BM, BN, BK, WM, WN, TA, TB>(                     \
      device const float * a [[buffer(0)]],                                    \
      device const float * b [[buffer(1)]],                                    \
      device float * c [[buffer(2)]],                                          \
      constant GemmMPPParams & p [[buffer(3)]],                                \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint sgid [[simdgroup_index_in_threadgroup]],                            \
      uint lane [[thread_index_in_simdgroup]]);

#define REGISTER_ADDMM_SG_FP32_AL(BM, BN, BK, WM, WN, TB, TTAG)                \
  template [[host_name("addmm_sg_fp32_al_" #TTAG "_" #BM "_" #BN "_" #BK)]]   \
  kernel void addmm_sg_fp32_al<BM, BN, BK, WM, WN, TB>(                        \
      device const float * a [[buffer(0)]],                                    \
      device const float * b [[buffer(1)]],                                    \
      device const float * bias [[buffer(2)]],                                 \
      device float * c [[buffer(3)]],                                          \
      constant AddMMMPPParams & p [[buffer(4)]],                               \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint sgid [[simdgroup_index_in_threadgroup]],                            \
      uint lane [[thread_index_in_simdgroup]]);

REGISTER_GEMM_SG_FP32_AL(64, 64, 16, 2, 2, false, false, nn)
REGISTER_GEMM_SG_FP32_AL(64, 64, 16, 2, 2, false, true,  nt)
REGISTER_GEMM_SG_FP32_AL(64, 32, 32, 2, 2, false, true,  nt)
REGISTER_GEMM_SG_FP32_AL(64, 64, 16, 2, 2, true,  false, tn)
REGISTER_GEMM_SG_FP32_AL(64, 64, 16, 2, 2, true,  true,  tt)
REGISTER_ADDMM_SG_FP32_AL(64, 64, 16, 2, 2, false, nn)
REGISTER_ADDMM_SG_FP32_AL(64, 64, 16, 2, 2, true,  nt)
REGISTER_ADDMM_SG_FP32_AL(64, 32, 32, 2, 2, true,  nt)

#if __METAL_VERSION__ >= 400 && \
    __has_include(<MetalPerformancePrimitives/MetalPerformancePrimitives.h>)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_cooperative_tensor>

using namespace mpp::tensor_ops;

// Stores an FP32 cooperative-tensor accumulator into a row-major output view
// using hardware cooperative stores for all dtypes. For half/bfloat, converts
// each thread-local register fragment into a T cooperative tensor before the
// hardware cooperative tile store, preserving full FP32 accumulation precision
// with zero per-element address arithmetic or scattered writes.
template <typename T, typename AViewT, typename BViewT, typename OpT,
          typename AccCoopT, typename OutViewT>
inline void store_coop_tile_fast(thread OpT& op,
                                 thread AccCoopT& res,
                                 OutViewT c_view) {
  if constexpr (is_same_v<T, float>) {
    res.store(c_view);
  } else {
    auto out_ct = op.template get_destination_cooperative_tensor<
        AViewT, BViewT, T>();
    for (uint16_t i = 0; i < res.get_capacity(); ++i) {
      out_ct[i] = T(res[i]);
    }
    out_ct.store(c_view);
  }
}

// ---------------------------------------------------------------------------
// Dense & Batched GEMM: C = A @ B (FP32 / FP16 / BF16, NN/NT/TN/TT)
// Uses 64-bit tile pointer offsets (zero non-zero tensor::slice offsets,
// avoiding int32 byte-offset wrap past 2 GiB).
// ---------------------------------------------------------------------------

template <typename T, int BM, int BN, int NSG, bool TRANS_A, bool TRANS_B>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void gemm_mpp(
    device T* a [[buffer(0)]],
    device T* b [[buffer(1)]],
    device T* c [[buffer(2)]],
    constant GemmMPPParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int m = int(p.m);
  const int k = int(p.k);
  const int n = int(p.n);
  const int batch_idx = int(tgid.z);
  if (batch_idx >= int(p.batch)) {
    return;
  }

  const uint2 sw = resolve_gemm_tile_2d<BM, BN>(tgid.xy, p.m, p.n, p.swizzle_log);
  const int row = int(sw.y) * BM;
  const int col = int(sw.x) * BN;
  if (row >= m || col >= n) {
    return;
  }

  constexpr bool kRelaxed = !is_same_v<T, float>;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      BM,
      BN,
      dynamic_length_v<int>,
      TRANS_A,
      TRANS_B,
      kRelaxed,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

  // 64-bit pointer offsets keep every tensor view anchored at (0, 0).
  device T* Ab = a + uint64_t(batch_idx) * p.batch_stride_a +
                 (TRANS_A ? uint64_t(row) : uint64_t(row) * uint64_t(p.lda));
  device T* Bb = b + uint64_t(batch_idx) * p.batch_stride_b +
                 (TRANS_B ? uint64_t(col) * uint64_t(p.ldb) : uint64_t(col));
  device T* Cb = c + uint64_t(batch_idx) * p.batch_stride_c +
                 uint64_t(row) * uint64_t(p.ldc) + uint64_t(col);

  const int rem_m = min(BM, m - row);
  const int rem_n = min(BN, n - col);

  tensor<device T, dextents<int32_t, 2>, tensor_inline> mat1(
      Ab,
      TRANS_A ? dextents<int32_t, 2>(rem_m, k) : dextents<int32_t, 2>(k, rem_m),
      array<int32_t, 2>{1, int(p.lda)});
  tensor<device T, dextents<int32_t, 2>, tensor_inline> mat2(
      Bb,
      TRANS_B ? dextents<int32_t, 2>(k, rem_n) : dextents<int32_t, 2>(rem_n, k),
      array<int32_t, 2>{1, int(p.ldb)});
  tensor<device T, dextents<int32_t, 2>, tensor_inline> output(
      Cb,
      dextents<int32_t, 2>(rem_n, rem_m),
      array<int32_t, 2>{1, int(p.ldc)});

  const bool inside = (rem_m == BM) && (rem_n == BN);
  if (inside) {
    if constexpr (!TRANS_A && !TRANS_B) {
      auto a_ = mat1.template slice<dynamic_extent, BM>(0, 0);
      auto b_ = mat2.template slice<BN, dynamic_extent>(0, 0);
      auto c_ = output.template slice<BN, BM>(0, 0);
      auto res = op.template get_destination_cooperative_tensor<
          decltype(a_), decltype(b_), float>();
      op.run(a_, b_, res);
      store_coop_tile_fast<T, decltype(a_), decltype(b_)>(op, res, c_);
    } else if constexpr (!TRANS_A && TRANS_B) {
      auto a_ = mat1.template slice<dynamic_extent, BM>(0, 0);
      auto b_ = mat2.template slice<dynamic_extent, BN>(0, 0);
      auto c_ = output.template slice<BN, BM>(0, 0);
      auto res = op.template get_destination_cooperative_tensor<
          decltype(a_), decltype(b_), float>();
      op.run(a_, b_, res);
      store_coop_tile_fast<T, decltype(a_), decltype(b_)>(op, res, c_);
    } else if constexpr (TRANS_A && !TRANS_B) {
      auto a_ = mat1.template slice<BM, dynamic_extent>(0, 0);
      auto b_ = mat2.template slice<BN, dynamic_extent>(0, 0);
      auto c_ = output.template slice<BN, BM>(0, 0);
      auto res = op.template get_destination_cooperative_tensor<
          decltype(a_), decltype(b_), float>();
      op.run(a_, b_, res);
      store_coop_tile_fast<T, decltype(a_), decltype(b_)>(op, res, c_);
    } else {
      auto a_ = mat1.template slice<BM, dynamic_extent>(0, 0);
      auto b_ = mat2.template slice<dynamic_extent, BN>(0, 0);
      auto c_ = output.template slice<BN, BM>(0, 0);
      auto res = op.template get_destination_cooperative_tensor<
          decltype(a_), decltype(b_), float>();
      op.run(a_, b_, res);
      store_coop_tile_fast<T, decltype(a_), decltype(b_)>(op, res, c_);
    }
  } else {
    auto res = op.template get_destination_cooperative_tensor<
        decltype(mat1), decltype(mat2), float>();
    op.run(mat1, mat2, res);
    store_coop_tile_fast<T, decltype(mat1), decltype(mat2)>(op, res, output);
  }
}

#define REGISTER_GEMM_MPP(DT, BM, BN, NSG, TA, TB, TAG)                        \
  template [[host_name("gemm_mpp_" #DT "_" #TAG "_" #BM "_" #BN "_" #NSG)]]   \
  kernel void gemm_mpp<DT, BM, BN, NSG, TA, TB>(                               \
      device DT * a [[buffer(0)]],                                             \
      device DT * b [[buffer(1)]],                                             \
      device DT * c [[buffer(2)]],                                             \
      constant GemmMPPParams & p [[buffer(3)]],                                \
      uint3 tgid [[threadgroup_position_in_grid]]);

#define REGISTER_GEMM_MPP_DTYPE(DT)                      \
  REGISTER_GEMM_MPP(DT,  64,  64, 4, false, false, nn)   \
  REGISTER_GEMM_MPP(DT,  64,  64, 4, false, true,  nt)   \
  REGISTER_GEMM_MPP(DT,  64,  64, 4, true,  false, tn)   \
  REGISTER_GEMM_MPP(DT,  64,  64, 4, true,  true,  tt)   \
  REGISTER_GEMM_MPP(DT,  32,  32, 2, false, false, nn)   \
  REGISTER_GEMM_MPP(DT,  32,  32, 2, false, true,  nt)   \
  REGISTER_GEMM_MPP(DT,  32,  32, 2, true,  false, tn)   \
  REGISTER_GEMM_MPP(DT,  64, 128, 4, false, false, nn)   \
  REGISTER_GEMM_MPP(DT,  64, 128, 4, false, true,  nt)   \
  REGISTER_GEMM_MPP(DT,  64, 128, 4, true,  false, tn)   \
  REGISTER_GEMM_MPP(DT, 128,  64, 8, false, false, nn)   \
  REGISTER_GEMM_MPP(DT, 128,  64, 8, false, true,  nt)   \
  REGISTER_GEMM_MPP(DT, 128,  64, 8, true,  false, tn)   \
  REGISTER_GEMM_MPP(DT,  64, 128, 8, false, false, nn)   \
  REGISTER_GEMM_MPP(DT,  64, 128, 8, false, true,  nt)   \
  REGISTER_GEMM_MPP(DT,  64, 128, 8, true,  false, tn)   \
  REGISTER_GEMM_MPP(DT, 128, 128, 8, false, false, nn)   \
  REGISTER_GEMM_MPP(DT, 128, 128, 8, false, true,  nt)   \
  REGISTER_GEMM_MPP(DT, 128, 128, 8, true,  false, tn)

REGISTER_GEMM_MPP_DTYPE(float)
REGISTER_GEMM_MPP_DTYPE(half)
REGISTER_GEMM_MPP_DTYPE(bfloat)

// ---------------------------------------------------------------------------
// Register-Tiled 16x32x16 Cooperative NAX Engine (TF32 FP32 + FP16/BF16)
// Uses single-simdgroup 16x32x16 cooperative MMA (`relaxed_precision=true`)
// with direct device-to-register fragment loads, full loop unrolling on all
// cooperative-tensor transfers, and threadgroup-uniform aligned interior vs
// boundary tile specialization for zero stack spills and peak NAX throughput.
// ---------------------------------------------------------------------------

#define COOP_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")
#define COOP_PRAGMA_NO_UNROLL _Pragma("clang loop unroll(disable)")

inline short2 reg_nax_coord(uint lane) {
  const short qid = short(lane >> 2u);
  const short fm = ((qid & 4) | ((short(lane) >> 1) & 3));
  const short fn = ((qid & 2) | (short(lane) & 1)) * 4;
  return short2(fn, fm);
}

template <typename T>
inline void reg_nax_load_frag_v4(thread vec<T, 8>& dst,
                                 device const T* src,
                                 int ld,
                                 int r_off,
                                 int c_off,
                                 short2 sc) {
  device const T* base =
      src + (r_off + int(sc.y)) * ld + (c_off + int(sc.x));
  const vec<T, 4> v0 = *reinterpret_cast<device const vec<T, 4>*>(base);
  const vec<T, 4> v1 =
      *reinterpret_cast<device const vec<T, 4>*>(base + 8 * ld);
  dst[0] = v0[0];
  dst[1] = v0[1];
  dst[2] = v0[2];
  dst[3] = v0[3];
  dst[4] = v1[0];
  dst[5] = v1[1];
  dst[6] = v1[2];
  dst[7] = v1[3];
}

template <typename T>
inline void reg_nax_load_frag_rows_v4(thread vec<T, 8>& dst,
                                      device const T* src,
                                      int ld,
                                      int r_off,
                                      int c_off,
                                      int lim_r,
                                      short2 sc) {
  const int r0 = r_off + int(sc.y);
  const int c0 = c_off + int(sc.x);
  if (r0 < lim_r) {
    const vec<T, 4> v0 =
        *reinterpret_cast<device const vec<T, 4>*>(src + r0 * ld + c0);
    dst[0] = v0[0];
    dst[1] = v0[1];
    dst[2] = v0[2];
    dst[3] = v0[3];
  } else {
    dst[0] = T(0);
    dst[1] = T(0);
    dst[2] = T(0);
    dst[3] = T(0);
  }
  const int r1 = r0 + 8;
  if (r1 < lim_r) {
    const vec<T, 4> v1 =
        *reinterpret_cast<device const vec<T, 4>*>(src + r1 * ld + c0);
    dst[4] = v1[0];
    dst[5] = v1[1];
    dst[6] = v1[2];
    dst[7] = v1[3];
  } else {
    dst[4] = T(0);
    dst[5] = T(0);
    dst[6] = T(0);
    dst[7] = T(0);
  }
}

template <typename T>
inline void reg_nax_store_frag_v4(const thread vec<float, 8>& src,
                                  device T* dst,
                                  int ld,
                                  int r_off,
                                  int c_off,
                                  short2 sc) {
  device T* base = dst + (r_off + int(sc.y)) * ld + (c_off + int(sc.x));
  const vec<T, 4> v0 = vec<T, 4>(
      static_cast<T>(src[0]), static_cast<T>(src[1]),
      static_cast<T>(src[2]), static_cast<T>(src[3]));
  const vec<T, 4> v1 = vec<T, 4>(
      static_cast<T>(src[4]), static_cast<T>(src[5]),
      static_cast<T>(src[6]), static_cast<T>(src[7]));
  *reinterpret_cast<device vec<T, 4>*>(base) = v0;
  *reinterpret_cast<device vec<T, 4>*>(base + 8 * ld) = v1;
}

template <typename T>
inline void reg_nax_store_frag_rows_v4(const thread vec<float, 8>& src,
                                       device T* dst,
                                       int ld,
                                       int r_off,
                                       int c_off,
                                       int lim_r,
                                       short2 sc) {
  const int r0 = r_off + int(sc.y);
  const int c0 = c_off + int(sc.x);
  if (r0 < lim_r) {
    const vec<T, 4> v0 = vec<T, 4>(
        static_cast<T>(src[0]), static_cast<T>(src[1]),
        static_cast<T>(src[2]), static_cast<T>(src[3]));
    *reinterpret_cast<device vec<T, 4>*>(dst + r0 * ld + c0) = v0;
  }
  const int r1 = r0 + 8;
  if (r1 < lim_r) {
    const vec<T, 4> v1 = vec<T, 4>(
        static_cast<T>(src[4]), static_cast<T>(src[5]),
        static_cast<T>(src[6]), static_cast<T>(src[7]));
    *reinterpret_cast<device vec<T, 4>*>(dst + r1 * ld + c0) = v1;
  }
}

template <typename T>
inline void reg_nax_load_frag(thread vec<T, 8>& dst,
                              device const T* src,
                              int ld,
                              int r_off,
                              int c_off,
                              short2 sc) {
  device const T* base =
      src + (r_off + int(sc.y)) * ld + (c_off + int(sc.x));
  COOP_PRAGMA_UNROLL
  for (short i = 0; i < 2; ++i) {
    device const T* row_p = base + int(i) * 8 * ld;
    COOP_PRAGMA_UNROLL
    for (short j = 0; j < 4; ++j) {
      dst[i * 4 + j] = row_p[j];
    }
  }
}

template <typename T>
inline void reg_nax_load_frag_safe(thread vec<T, 8>& dst,
                                   device const T* src,
                                   int ld,
                                   int r_off,
                                   int c_off,
                                   int lim_r,
                                   int lim_c,
                                   short2 sc) {
  COOP_PRAGMA_UNROLL
  for (short i = 0; i < 2; ++i) {
    const int r = r_off + int(sc.y) + int(i) * 8;
    const int c0 = c_off + int(sc.x);
    if (r < lim_r) {
      device const T* row_p = src + r * ld + c0;
      COOP_PRAGMA_UNROLL
      for (short j = 0; j < 4; ++j) {
        dst[i * 4 + j] = (c0 + int(j) < lim_c) ? row_p[j] : T(0);
      }
    } else {
      COOP_PRAGMA_UNROLL
      for (short j = 0; j < 4; ++j) {
        dst[i * 4 + j] = T(0);
      }
    }
  }
}

template <typename T>
inline void reg_nax_store_frag(const thread vec<float, 8>& src,
                               device T* dst,
                               int ld,
                               int r_off,
                               int c_off,
                               short2 sc) {
  device T* base = dst + (r_off + int(sc.y)) * ld + (c_off + int(sc.x));
  COOP_PRAGMA_UNROLL
  for (short i = 0; i < 2; ++i) {
    device T* row_p = base + int(i) * 8 * ld;
    COOP_PRAGMA_UNROLL
    for (short j = 0; j < 4; ++j) {
      row_p[j] = T(src[i * 4 + j]);
    }
  }
}

template <typename T>
inline void reg_nax_store_frag_safe(const thread vec<float, 8>& src,
                                    device T* dst,
                                    int ld,
                                    int r_off,
                                    int c_off,
                                    int lim_r,
                                    int lim_c,
                                    short2 sc) {
  COOP_PRAGMA_UNROLL
  for (short i = 0; i < 2; ++i) {
    const int r = r_off + int(sc.y) + int(i) * 8;
    const int c0 = c_off + int(sc.x);
    if (r < lim_r) {
      device T* row_p = dst + r * ld + c0;
      COOP_PRAGMA_UNROLL
      for (short j = 0; j < 4; ++j) {
        if (c0 + int(j) < lim_c) {
          row_p[j] = T(src[i * 4 + j]);
        }
      }
    }
  }
}

template <typename T, bool TRANS_A, bool TRANS_B>
inline void reg_nax_mma_16x32x16(
    thread vec<float, 8>& Cn0,
    thread vec<float, 8>& Cn1,
    const thread vec<T, 8>& A,
    const thread vec<T, 8>& Bn0,
    const thread vec<T, 8>& Bn1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16,
      32,
      16,
      TRANS_A,
      TRANS_B,
      true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>,
      remove_addrspace_t<decltype(ct_b)>,
      float>();

  COOP_PRAGMA_UNROLL
  for (short i = 0; i < 8; ++i) {
    ct_a[i] = A[i];
    ct_b[i] = Bn0[i];
    ct_b[8 + i] = Bn1[i];
    ct_c[i] = Cn0[i];
    ct_c[8 + i] = Cn1[i];
  }

  op.run(ct_a, ct_b, ct_c);

  COOP_PRAGMA_UNROLL
  for (short i = 0; i < 8; ++i) {
    Cn0[i] = ct_c[i];
    Cn1[i] = ct_c[8 + i];
  }
}

template <typename T, int TM, int TN>
struct RegNaxTile {
  vec<T, 8> f[TM][TN];

  template <bool TRANS>
  inline const thread vec<T, 8>& at(short i, short j) const thread {
    if constexpr (TRANS) {
      return f[j][i];
    } else {
      return f[i][j];
    }
  }
};

template <typename T, int SM, int SN, int SK, int BK,
          bool TRANS_A, bool TRANS_B, bool ALIGNED_MN>
inline void reg_nax_gemm_loop(
    thread RegNaxTile<float, SM / 16, SN / 16>& acc,
    device const T* A,
    device const T* B,
    int lda,
    int ldb,
    int k,
    int sgp_sm,
    int sgp_sn,
    short2 sc) {
  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;
  constexpr short RA = TRANS_A ? TK : TM;
  constexpr short CA = TRANS_A ? TM : TK;
  constexpr short RB = TRANS_B ? TN : TK;
  constexpr short CB = TRANS_B ? TK : TN;

  COOP_PRAGMA_UNROLL
  for (short mm = 0; mm < TM; ++mm) {
    COOP_PRAGMA_UNROLL
    for (short nn = 0; nn < TN; ++nn) {
      acc.f[mm][nn] = vec<float, 8>(0.0f);
    }
  }

  const bool has_output = (sgp_sm > 0) && (sgp_sn > 0);
  const int k_iters = k / BK;

  COOP_PRAGMA_NO_UNROLL
  for (int kk0 = 0; kk0 < k_iters; ++kk0) {
    threadgroup_barrier(mem_flags::mem_none);
    if constexpr (!ALIGNED_MN) {
      if (!has_output) {
        continue;
      }
    }

    COOP_PRAGMA_NO_UNROLL
    for (int kk1 = 0; kk1 < BK; kk1 += SK) {
      volatile int compiler_barrier;
      RegNaxTile<T, RA, CA> Atile;
      RegNaxTile<T, RB, CB> Btile;

      device const T* Ap =
          A + (TRANS_A ? int64_t(kk1) * int64_t(lda) : int64_t(kk1));
      device const T* Bp =
          B + (TRANS_B ? int64_t(kk1) : int64_t(kk1) * int64_t(ldb));

      if constexpr (ALIGNED_MN) {
        COOP_PRAGMA_UNROLL
        for (short r = 0; r < RA; ++r) {
          COOP_PRAGMA_UNROLL
          for (short c = 0; c < CA; ++c) {
            reg_nax_load_frag(Atile.f[r][c], Ap, lda, int(r) * 16, int(c) * 16, sc);
          }
        }
        COOP_PRAGMA_UNROLL
        for (short r = 0; r < RB; ++r) {
          COOP_PRAGMA_UNROLL
          for (short c = 0; c < CB; ++c) {
            reg_nax_load_frag(Btile.f[r][c], Bp, ldb, int(r) * 16, int(c) * 16, sc);
          }
        }
      } else {
        // Per-simdgroup fast loads inside the shared TG-uniform barrier loop:
        // interior simdgroups on ragged/edge tiles still avoid bounds checks.
        if (sgp_sm == int(SM)) {
          COOP_PRAGMA_UNROLL
          for (short r = 0; r < RA; ++r) {
            COOP_PRAGMA_UNROLL
            for (short c = 0; c < CA; ++c) {
              reg_nax_load_frag(Atile.f[r][c], Ap, lda, int(r) * 16, int(c) * 16, sc);
            }
          }
        } else {
          const int lim_ar = TRANS_A ? int(SK) : sgp_sm;
          const int lim_ac = TRANS_A ? sgp_sm : int(SK);
          COOP_PRAGMA_UNROLL
          for (short r = 0; r < RA; ++r) {
            COOP_PRAGMA_UNROLL
            for (short c = 0; c < CA; ++c) {
              reg_nax_load_frag_safe(
                  Atile.f[r][c], Ap, lda, int(r) * 16, int(c) * 16, lim_ar, lim_ac, sc);
            }
          }
        }
        if (sgp_sn == int(SN)) {
          COOP_PRAGMA_UNROLL
          for (short r = 0; r < RB; ++r) {
            COOP_PRAGMA_UNROLL
            for (short c = 0; c < CB; ++c) {
              reg_nax_load_frag(Btile.f[r][c], Bp, ldb, int(r) * 16, int(c) * 16, sc);
            }
          }
        } else {
          const int lim_br = TRANS_B ? sgp_sn : int(SK);
          const int lim_bc = TRANS_B ? int(SK) : sgp_sn;
          COOP_PRAGMA_UNROLL
          for (short r = 0; r < RB; ++r) {
            COOP_PRAGMA_UNROLL
            for (short c = 0; c < CB; ++c) {
              reg_nax_load_frag_safe(
                  Btile.f[r][c], Bp, ldb, int(r) * 16, int(c) * 16, lim_br, lim_bc, sc);
            }
          }
        }
      }

      COOP_PRAGMA_UNROLL
      for (short mm = 0; mm < TM; ++mm) {
        COOP_PRAGMA_UNROLL
        for (short nn = 0; nn < TN; nn += 2) {
          COOP_PRAGMA_UNROLL
          for (short kk = 0; kk < TK; ++kk) {
            reg_nax_mma_16x32x16<T, TRANS_A, TRANS_B>(
                acc.f[mm][nn], acc.f[mm][nn + 1],
                Atile.template at<TRANS_A>(mm, kk),
                Btile.template at<TRANS_B>(kk, nn),
                Btile.template at<TRANS_B>(kk, nn + 1));
          }
        }
      }
      (void)compiler_barrier;
    }

    A += TRANS_A ? (int64_t(BK) * int64_t(lda)) : int64_t(BK);
    B += TRANS_B ? int64_t(BK) : (int64_t(BK) * int64_t(ldb));
  }

  const int rem_k = k - k_iters * BK;
  if (rem_k > 0) {
    simdgroup_barrier(mem_flags::mem_none);
    if constexpr (!ALIGNED_MN) {
      if (!has_output) {
        return;
      }
    }
    const int eff_m = ALIGNED_MN ? int(SM) : sgp_sm;
    const int eff_n = ALIGNED_MN ? int(SN) : sgp_sn;

    COOP_PRAGMA_NO_UNROLL
    for (int kk1 = 0; kk1 < rem_k; kk1 += SK) {
      RegNaxTile<T, RA, CA> Atile;
      RegNaxTile<T, RB, CB> Btile;
      const int psk = min(int(SK), rem_k - kk1);
      device const T* Ap =
          A + (TRANS_A ? int64_t(kk1) * int64_t(lda) : int64_t(kk1));
      device const T* Bp =
          B + (TRANS_B ? int64_t(kk1) : int64_t(kk1) * int64_t(ldb));

      const int lim_ar = TRANS_A ? psk : eff_m;
      const int lim_ac = TRANS_A ? eff_m : psk;
      const int lim_br = TRANS_B ? eff_n : psk;
      const int lim_bc = TRANS_B ? psk : eff_n;

      COOP_PRAGMA_UNROLL
      for (short r = 0; r < RA; ++r) {
        COOP_PRAGMA_UNROLL
        for (short c = 0; c < CA; ++c) {
          reg_nax_load_frag_safe(
              Atile.f[r][c], Ap, lda, int(r) * 16, int(c) * 16, lim_ar, lim_ac, sc);
        }
      }
      COOP_PRAGMA_UNROLL
      for (short r = 0; r < RB; ++r) {
        COOP_PRAGMA_UNROLL
        for (short c = 0; c < CB; ++c) {
          reg_nax_load_frag_safe(
              Btile.f[r][c], Bp, ldb, int(r) * 16, int(c) * 16, lim_br, lim_bc, sc);
        }
      }

      COOP_PRAGMA_UNROLL
      for (short mm = 0; mm < TM; ++mm) {
        COOP_PRAGMA_UNROLL
        for (short nn = 0; nn < TN; nn += 2) {
          COOP_PRAGMA_UNROLL
          for (short kk = 0; kk < TK; ++kk) {
            reg_nax_mma_16x32x16<T, TRANS_A, TRANS_B>(
                acc.f[mm][nn], acc.f[mm][nn + 1],
                Atile.template at<TRANS_A>(mm, kk),
                Btile.template at<TRANS_B>(kk, nn),
                Btile.template at<TRANS_B>(kk, nn + 1));
          }
        }
      }
    }
  }
}

template <typename T, int SM, int SN, int SK, int BK,
          bool TRANS_A, bool TRANS_B>
inline void reg_nax_gemm_loop_al(
    thread RegNaxTile<float, SM / 16, SN / 16>& acc,
    device const T* A,
    device const T* B,
    int lda,
    int ldb,
    int k,
    short2 sc) {
  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;
  constexpr short RA = TRANS_A ? TK : TM;
  constexpr short CA = TRANS_A ? TM : TK;
  constexpr short RB = TRANS_B ? TN : TK;
  constexpr short CB = TRANS_B ? TK : TN;

  COOP_PRAGMA_UNROLL
  for (short mm = 0; mm < TM; ++mm) {
    COOP_PRAGMA_UNROLL
    for (short nn = 0; nn < TN; ++nn) {
      acc.f[mm][nn] = vec<float, 8>(0.0f);
    }
  }

  const int k_iters = k / BK;
  const int64_t a_sk_step =
      TRANS_A ? (int64_t(SK) * int64_t(lda)) : int64_t(SK);
  const int64_t b_sk_step =
      TRANS_B ? int64_t(SK) : (int64_t(SK) * int64_t(ldb));

  COOP_PRAGMA_NO_UNROLL
  for (int kk0 = 0; kk0 < k_iters; ++kk0) {
    threadgroup_barrier(mem_flags::mem_none);

    device const T* Ap = A;
    device const T* Bp = B;
    COOP_PRAGMA_NO_UNROLL
    for (int kk1 = 0; kk1 < BK; kk1 += SK) {
      volatile int compiler_barrier;
      RegNaxTile<T, RA, CA> Atile;
      RegNaxTile<T, RB, CB> Btile;

      COOP_PRAGMA_UNROLL
      for (short r = 0; r < RA; ++r) {
        COOP_PRAGMA_UNROLL
        for (short c = 0; c < CA; ++c) {
          reg_nax_load_frag_v4(
              Atile.f[r][c], Ap, lda, int(r) * 16, int(c) * 16, sc);
        }
      }
      COOP_PRAGMA_UNROLL
      for (short r = 0; r < RB; ++r) {
        COOP_PRAGMA_UNROLL
        for (short c = 0; c < CB; ++c) {
          reg_nax_load_frag_v4(
              Btile.f[r][c], Bp, ldb, int(r) * 16, int(c) * 16, sc);
        }
      }

      COOP_PRAGMA_UNROLL
      for (short mm = 0; mm < TM; ++mm) {
        COOP_PRAGMA_UNROLL
        for (short nn = 0; nn < TN; nn += 2) {
          COOP_PRAGMA_UNROLL
          for (short kk = 0; kk < TK; ++kk) {
            reg_nax_mma_16x32x16<T, TRANS_A, TRANS_B>(
                acc.f[mm][nn], acc.f[mm][nn + 1],
                Atile.template at<TRANS_A>(mm, kk),
                Btile.template at<TRANS_B>(kk, nn),
                Btile.template at<TRANS_B>(kk, nn + 1));
          }
        }
      }
      Ap += a_sk_step;
      Bp += b_sk_step;
      (void)compiler_barrier;
    }

    A = Ap;
    B = Bp;
  }
}

// Aligned-N, Aligned-K, ragged-M register-NAX loop for grouped_mm (TRANS_A=false):
// zero rem_k loop, zero B bounds checks, vectorized 4-elem loads on both A & B.
template <typename T, int SM, int SN, int SK, int BK, bool TRANS_B>
inline void reg_nax_gemm_loop_ak_m_ragged(
    thread RegNaxTile<float, SM / 16, SN / 16>& acc,
    device const T* A,
    device const T* B,
    int lda,
    int ldb,
    int k,
    int sgp_sm,
    short2 sc) {
  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;
  constexpr short RB = TRANS_B ? TN : TK;
  constexpr short CB = TRANS_B ? TK : TN;

  COOP_PRAGMA_UNROLL
  for (short mm = 0; mm < TM; ++mm) {
    COOP_PRAGMA_UNROLL
    for (short nn = 0; nn < TN; ++nn) {
      acc.f[mm][nn] = vec<float, 8>(0.0f);
    }
  }

  const int k_iters = k / BK;
  const int64_t b_sk_step =
      TRANS_B ? int64_t(SK) : (int64_t(SK) * int64_t(ldb));
  const bool active = (sgp_sm > 0);
  const bool full_m = (sgp_sm == int(SM));

  COOP_PRAGMA_NO_UNROLL
  for (int kk0 = 0; kk0 < k_iters; ++kk0) {
    threadgroup_barrier(mem_flags::mem_none);
    if (!active) {
      continue;
    }

    device const T* Ap = A;
    device const T* Bp = B;
    COOP_PRAGMA_NO_UNROLL
    for (int kk1 = 0; kk1 < BK; kk1 += SK) {
      volatile int compiler_barrier;
      RegNaxTile<T, TM, TK> Atile;
      RegNaxTile<T, RB, CB> Btile;

      if (full_m) {
        COOP_PRAGMA_UNROLL
        for (short r = 0; r < TM; ++r) {
          COOP_PRAGMA_UNROLL
          for (short c = 0; c < TK; ++c) {
            reg_nax_load_frag_v4(
                Atile.f[r][c], Ap, lda, int(r) * 16, int(c) * 16, sc);
          }
        }
        COOP_PRAGMA_UNROLL
        for (short r = 0; r < RB; ++r) {
          COOP_PRAGMA_UNROLL
          for (short c = 0; c < CB; ++c) {
            reg_nax_load_frag_v4(
                Btile.f[r][c], Bp, ldb, int(r) * 16, int(c) * 16, sc);
          }
        }
        COOP_PRAGMA_UNROLL
        for (short mm = 0; mm < TM; ++mm) {
          COOP_PRAGMA_UNROLL
          for (short nn = 0; nn < TN; nn += 2) {
            COOP_PRAGMA_UNROLL
            for (short kk = 0; kk < TK; ++kk) {
              reg_nax_mma_16x32x16<T, false, TRANS_B>(
                  acc.f[mm][nn], acc.f[mm][nn + 1],
                  Atile.f[mm][kk],
                  Btile.template at<TRANS_B>(kk, nn),
                  Btile.template at<TRANS_B>(kk, nn + 1));
            }
          }
        }
      } else if (TM == 2 && sgp_sm <= 16) {
        // Only the lower 16-row subtile has valid rows; skip upper 16-row MMA.
        COOP_PRAGMA_UNROLL
        for (short c = 0; c < TK; ++c) {
          reg_nax_load_frag_rows_v4(
              Atile.f[0][c], Ap, lda, 0, int(c) * 16, sgp_sm, sc);
        }
        COOP_PRAGMA_UNROLL
        for (short r = 0; r < RB; ++r) {
          COOP_PRAGMA_UNROLL
          for (short c = 0; c < CB; ++c) {
            reg_nax_load_frag_v4(
                Btile.f[r][c], Bp, ldb, int(r) * 16, int(c) * 16, sc);
          }
        }
        COOP_PRAGMA_UNROLL
        for (short nn = 0; nn < TN; nn += 2) {
          COOP_PRAGMA_UNROLL
          for (short kk = 0; kk < TK; ++kk) {
            reg_nax_mma_16x32x16<T, false, TRANS_B>(
                acc.f[0][nn], acc.f[0][nn + 1],
                Atile.f[0][kk],
                Btile.template at<TRANS_B>(kk, nn),
                Btile.template at<TRANS_B>(kk, nn + 1));
          }
        }
      } else {
        COOP_PRAGMA_UNROLL
        for (short r = 0; r < TM; ++r) {
          COOP_PRAGMA_UNROLL
          for (short c = 0; c < TK; ++c) {
            if (int(r) * 16 + 16 <= sgp_sm) {
              reg_nax_load_frag_v4(
                  Atile.f[r][c], Ap, lda, int(r) * 16, int(c) * 16, sc);
            } else {
              reg_nax_load_frag_rows_v4(
                  Atile.f[r][c], Ap, lda, int(r) * 16, int(c) * 16, sgp_sm, sc);
            }
          }
        }
        COOP_PRAGMA_UNROLL
        for (short r = 0; r < RB; ++r) {
          COOP_PRAGMA_UNROLL
          for (short c = 0; c < CB; ++c) {
            reg_nax_load_frag_v4(
                Btile.f[r][c], Bp, ldb, int(r) * 16, int(c) * 16, sc);
          }
        }
        COOP_PRAGMA_UNROLL
        for (short mm = 0; mm < TM; ++mm) {
          COOP_PRAGMA_UNROLL
          for (short nn = 0; nn < TN; nn += 2) {
            COOP_PRAGMA_UNROLL
            for (short kk = 0; kk < TK; ++kk) {
              reg_nax_mma_16x32x16<T, false, TRANS_B>(
                  acc.f[mm][nn], acc.f[mm][nn + 1],
                  Atile.f[mm][kk],
                  Btile.template at<TRANS_B>(kk, nn),
                  Btile.template at<TRANS_B>(kk, nn + 1));
            }
          }
        }
      }
      Ap += int64_t(SK);
      Bp += b_sk_step;
      (void)compiler_barrier;
    }

    A = Ap;
    B = Bp;
  }
}

// Aligned-M, Aligned-N register-NAX loop for 2D x 2D grouped_mm (ragged gk):
// zero M/N bounds checks; vectorized loads on B and transposed A in full BK steps.
template <typename T, int SM, int SN, int SK, int BK, bool TRANS_A>
inline void reg_nax_gemm_loop_am_k_ragged(
    thread RegNaxTile<float, SM / 16, SN / 16>& acc,
    device const T* A,
    device const T* B,
    int lda,
    int ldb,
    int k,
    short2 sc) {
  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;
  constexpr short RA = TRANS_A ? TK : TM;
  constexpr short CA = TRANS_A ? TM : TK;

  COOP_PRAGMA_UNROLL
  for (short mm = 0; mm < TM; ++mm) {
    COOP_PRAGMA_UNROLL
    for (short nn = 0; nn < TN; ++nn) {
      acc.f[mm][nn] = vec<float, 8>(0.0f);
    }
  }

  const int k_iters = k / BK;
  const int64_t a_sk_step =
      TRANS_A ? (int64_t(SK) * int64_t(lda)) : int64_t(SK);
  const int64_t b_sk_step = int64_t(SK) * int64_t(ldb);

  COOP_PRAGMA_NO_UNROLL
  for (int kk0 = 0; kk0 < k_iters; ++kk0) {
    threadgroup_barrier(mem_flags::mem_none);

    device const T* Ap = A;
    device const T* Bp = B;
    COOP_PRAGMA_NO_UNROLL
    for (int kk1 = 0; kk1 < BK; kk1 += SK) {
      volatile int compiler_barrier;
      RegNaxTile<T, RA, CA> Atile;
      RegNaxTile<T, TK, TN> Btile;

      COOP_PRAGMA_UNROLL
      for (short r = 0; r < RA; ++r) {
        COOP_PRAGMA_UNROLL
        for (short c = 0; c < CA; ++c) {
          if constexpr (TRANS_A) {
            reg_nax_load_frag_v4(
                Atile.f[r][c], Ap, lda, int(r) * 16, int(c) * 16, sc);
          } else {
            reg_nax_load_frag(
                Atile.f[r][c], Ap, lda, int(r) * 16, int(c) * 16, sc);
          }
        }
      }
      COOP_PRAGMA_UNROLL
      for (short r = 0; r < TK; ++r) {
        COOP_PRAGMA_UNROLL
        for (short c = 0; c < TN; ++c) {
          reg_nax_load_frag_v4(
              Btile.f[r][c], Bp, ldb, int(r) * 16, int(c) * 16, sc);
        }
      }

      COOP_PRAGMA_UNROLL
      for (short mm = 0; mm < TM; ++mm) {
        COOP_PRAGMA_UNROLL
        for (short nn = 0; nn < TN; nn += 2) {
          COOP_PRAGMA_UNROLL
          for (short kk = 0; kk < TK; ++kk) {
            reg_nax_mma_16x32x16<T, TRANS_A, false>(
                acc.f[mm][nn], acc.f[mm][nn + 1],
                Atile.template at<TRANS_A>(mm, kk),
                Btile.f[kk][nn],
                Btile.f[kk][nn + 1]);
          }
        }
      }
      Ap += a_sk_step;
      Bp += b_sk_step;
      (void)compiler_barrier;
    }

    A = Ap;
    B = Bp;
  }

  const int rem_k = k - k_iters * BK;
  if (rem_k > 0) {
    simdgroup_barrier(mem_flags::mem_none);
    COOP_PRAGMA_NO_UNROLL
    for (int kk1 = 0; kk1 < rem_k; kk1 += SK) {
      RegNaxTile<T, RA, CA> Atile;
      RegNaxTile<T, TK, TN> Btile;
      const int psk = min(int(SK), rem_k - kk1);
      device const T* Ap =
          A + (TRANS_A ? int64_t(kk1) * int64_t(lda) : int64_t(kk1));
      device const T* Bp = B + int64_t(kk1) * int64_t(ldb);

      const int lim_ar = TRANS_A ? psk : int(SM);
      const int lim_ac = TRANS_A ? int(SM) : psk;

      COOP_PRAGMA_UNROLL
      for (short r = 0; r < RA; ++r) {
        COOP_PRAGMA_UNROLL
        for (short c = 0; c < CA; ++c) {
          reg_nax_load_frag_safe(
              Atile.f[r][c], Ap, lda, int(r) * 16, int(c) * 16, lim_ar, lim_ac, sc);
        }
      }
      COOP_PRAGMA_UNROLL
      for (short r = 0; r < TK; ++r) {
        COOP_PRAGMA_UNROLL
        for (short c = 0; c < TN; ++c) {
          reg_nax_load_frag_rows_v4(
              Btile.f[r][c], Bp, ldb, int(r) * 16, int(c) * 16, psk, sc);
        }
      }

      COOP_PRAGMA_UNROLL
      for (short mm = 0; mm < TM; ++mm) {
        COOP_PRAGMA_UNROLL
        for (short nn = 0; nn < TN; nn += 2) {
          COOP_PRAGMA_UNROLL
          for (short kk = 0; kk < TK; ++kk) {
            reg_nax_mma_16x32x16<T, TRANS_A, false>(
                acc.f[mm][nn], acc.f[mm][nn + 1],
                Atile.template at<TRANS_A>(mm, kk),
                Btile.f[kk][nn],
                Btile.f[kk][nn + 1]);
          }
        }
      }
    }
  }
}

template <typename T, int TM, int TN>
inline void reg_nax_store_tile_v4(
    const thread RegNaxTile<float, TM, TN>& acc,
    device T* dst,
    int ldc,
    short2 sc) {
  COOP_PRAGMA_UNROLL
  for (short mm = 0; mm < TM; ++mm) {
    COOP_PRAGMA_UNROLL
    for (short nn = 0; nn < TN; ++nn) {
      reg_nax_store_frag_v4(
          acc.f[mm][nn], dst, ldc, int(mm) * 16, int(nn) * 16, sc);
    }
  }
}

template <typename T, int TM, int TN>
inline void reg_nax_store_tile_rows_v4(
    const thread RegNaxTile<float, TM, TN>& acc,
    device T* dst,
    int ldc,
    int lim_r,
    short2 sc) {
  COOP_PRAGMA_UNROLL
  for (short mm = 0; mm < TM; ++mm) {
    if (int(mm) * 16 < lim_r) {
      COOP_PRAGMA_UNROLL
      for (short nn = 0; nn < TN; ++nn) {
        reg_nax_store_frag_rows_v4(
            acc.f[mm][nn], dst, ldc, int(mm) * 16, int(nn) * 16, lim_r, sc);
      }
    }
  }
}

template <typename T, int TM, int TN, bool ALIGNED_MN>
inline void reg_nax_store_tile(
    const thread RegNaxTile<float, TM, TN>& acc,
    device T* dst,
    int ldc,
    int lim_r,
    int lim_c,
    short2 sc) {
  COOP_PRAGMA_UNROLL
  for (short mm = 0; mm < TM; ++mm) {
    COOP_PRAGMA_UNROLL
    for (short nn = 0; nn < TN; ++nn) {
      if constexpr (ALIGNED_MN) {
        reg_nax_store_frag(
            acc.f[mm][nn], dst, ldc, int(mm) * 16, int(nn) * 16, sc);
      } else {
        reg_nax_store_frag_safe(
            acc.f[mm][nn], dst, ldc, int(mm) * 16, int(nn) * 16, lim_r, lim_c, sc);
      }
    }
  }
}

template <typename T, int BM, int BN, int BK, int WM, int WN,
          bool TRANS_A, bool TRANS_B>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]]
void gemm_nax_reg(
    device const T* a [[buffer(0)]],
    device const T* b [[buffer(1)]],
    device T* c [[buffer(2)]],
    constant GemmMPPParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int m = int(p.m);
  const int k = int(p.k);
  const int n = int(p.n);
  const int batch_idx = int(tgid.z);
  if (batch_idx >= int(p.batch)) {
    return;
  }

  const uint2 sw = resolve_gemm_tile_2d<BM, BN>(tgid.xy, p.m, p.n, p.swizzle_log);
  const int c_row = int(sw.y) * BM;
  const int c_col = int(sw.x) * BN;
  if (c_row >= m || c_col >= n) {
    return;
  }

  constexpr int SM = BM / WM;
  constexpr int SN = BN / WN;
  constexpr int SK = 32;
  constexpr int TM = SM / 16;
  constexpr int TN = SN / 16;

  const int tm = SM * int(sgid / uint(WN));
  const int tn = SN * int(sgid % uint(WN));
  const int lda = int(p.lda);
  const int ldb = int(p.ldb);
  const int ldc = int(p.ldc);

  const uint64_t row_off = uint64_t(c_row + tm);
  const uint64_t col_off = uint64_t(c_col + tn);
  device const T* Ab = a + uint64_t(batch_idx) * p.batch_stride_a +
                       (TRANS_A ? row_off : row_off * uint64_t(lda));
  device const T* Bb = b + uint64_t(batch_idx) * p.batch_stride_b +
                       (TRANS_B ? col_off * uint64_t(ldb) : col_off);
  device T* Cb = c + uint64_t(batch_idx) * p.batch_stride_c +
                 row_off * uint64_t(ldc) + col_off;

  const short2 sc = reg_nax_coord(lane);
  const bool tg_aligned_mn = (c_row + BM <= m) && (c_col + BN <= n);

  if (tg_aligned_mn) {
    RegNaxTile<float, TM, TN> acc;
    reg_nax_gemm_loop<T, SM, SN, SK, BK, TRANS_A, TRANS_B, true>(
        acc, Ab, Bb, lda, ldb, k, SM, SN, sc);
    reg_nax_store_tile<T, TM, TN, true>(acc, Cb, ldc, SM, SN, sc);
    return;
  }

  const int sgp_sm = min(SM, m - (c_row + tm));
  const int sgp_sn = min(SN, n - (c_col + tn));
  RegNaxTile<float, TM, TN> acc;
  reg_nax_gemm_loop<T, SM, SN, SK, BK, TRANS_A, TRANS_B, false>(
      acc, Ab, Bb, lda, ldb, k, sgp_sm, sgp_sn, sc);
  if (sgp_sm == SM && sgp_sn == SN) {
    reg_nax_store_tile<T, TM, TN, true>(acc, Cb, ldc, SM, SN, sc);
  } else if (sgp_sm > 0 && sgp_sn > 0) {
    reg_nax_store_tile<T, TM, TN, false>(acc, Cb, ldc, sgp_sm, sgp_sn, sc);
  }
}

// Zero-bounds-check, zero-rem_k aligned specialization of gemm_nax_reg
// (M%BM==0, N%BN==0, K%BK==0, 4-elem aligned pointers/strides) for minimal
// register footprint and 128-bit vectorized fragment loads/stores.
template <typename T, int BM, int BN, int BK, int WM, int WN,
          bool TRANS_A, bool TRANS_B>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]]
void gemm_nax_reg_al(
    device const T* a [[buffer(0)]],
    device const T* b [[buffer(1)]],
    device T* c [[buffer(2)]],
    constant GemmMPPParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int batch_idx = int(tgid.z);
  if (batch_idx >= int(p.batch)) {
    return;
  }

  const uint2 sw = resolve_gemm_tile_2d<BM, BN>(tgid.xy, p.m, p.n, p.swizzle_log);
  const int c_row = int(sw.y) * BM;
  const int c_col = int(sw.x) * BN;
  if (c_row >= int(p.m) || c_col >= int(p.n)) {
    return;
  }

  constexpr int SM = BM / WM;
  constexpr int SN = BN / WN;
  constexpr int SK = 32;
  constexpr int TM = SM / 16;
  constexpr int TN = SN / 16;

  const int tm = SM * int(sgid / uint(WN));
  const int tn = SN * int(sgid % uint(WN));
  const int lda = int(p.lda);
  const int ldb = int(p.ldb);
  const int ldc = int(p.ldc);

  const uint64_t row_off = uint64_t(c_row + tm);
  const uint64_t col_off = uint64_t(c_col + tn);
  device const T* Ab = a + uint64_t(batch_idx) * p.batch_stride_a +
                       (TRANS_A ? row_off : row_off * uint64_t(lda));
  device const T* Bb = b + uint64_t(batch_idx) * p.batch_stride_b +
                       (TRANS_B ? col_off * uint64_t(ldb) : col_off);
  device T* Cb = c + uint64_t(batch_idx) * p.batch_stride_c +
                 row_off * uint64_t(ldc) + col_off;

  const short2 sc = reg_nax_coord(lane);
  RegNaxTile<float, TM, TN> acc;
  reg_nax_gemm_loop_al<T, SM, SN, SK, BK, TRANS_A, TRANS_B>(
      acc, Ab, Bb, lda, ldb, int(p.k), sc);
  reg_nax_store_tile_v4<T, TM, TN>(acc, Cb, ldc, sc);
}

#define REGISTER_GEMM_NAX_REG(DT, DTAG, BM, BN, BK, WM, WN, TA, TB, TTAG)      \
  template [[host_name("gemm_nax_reg_" DTAG "_" #TTAG "_" #BM "_" #BN "_" #BK  \
                       )]]                                                     \
  kernel void gemm_nax_reg<DT, BM, BN, BK, WM, WN, TA, TB>(                    \
      device const DT * a [[buffer(0)]],                                       \
      device const DT * b [[buffer(1)]],                                       \
      device DT * c [[buffer(2)]],                                             \
      constant GemmMPPParams & p [[buffer(3)]],                                \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint sgid [[simdgroup_index_in_threadgroup]],                            \
      uint lane [[thread_index_in_simdgroup]]);                                \
  template [[host_name("gemm_nax_reg_al_" DTAG "_" #TTAG "_" #BM "_" #BN "_"   \
                       #BK)]]                                                  \
  kernel void gemm_nax_reg_al<DT, BM, BN, BK, WM, WN, TA, TB>(                 \
      device const DT * a [[buffer(0)]],                                       \
      device const DT * b [[buffer(1)]],                                       \
      device DT * c [[buffer(2)]],                                             \
      constant GemmMPPParams & p [[buffer(3)]],                                \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint sgid [[simdgroup_index_in_threadgroup]],                            \
      uint lane [[thread_index_in_simdgroup]]);

#define REGISTER_GEMM_NAX_REG_MODE(DT, DTAG, TA, TB, TTAG)                     \
  REGISTER_GEMM_NAX_REG(DT, DTAG, 128, 128, 512, 4, 4, TA, TB, TTAG)           \
  REGISTER_GEMM_NAX_REG(DT, DTAG, 128, 128, 256, 4, 4, TA, TB, TTAG)           \
  REGISTER_GEMM_NAX_REG(DT, DTAG, 128, 128,  64, 4, 4, TA, TB, TTAG)           \
  REGISTER_GEMM_NAX_REG(DT, DTAG,  64, 128, 512, 2, 4, TA, TB, TTAG)           \
  REGISTER_GEMM_NAX_REG(DT, DTAG,  64, 128, 256, 2, 4, TA, TB, TTAG)           \
  REGISTER_GEMM_NAX_REG(DT, DTAG,  64, 128,  64, 2, 4, TA, TB, TTAG)           \
  REGISTER_GEMM_NAX_REG(DT, DTAG, 128,  64, 512, 4, 2, TA, TB, TTAG)           \
  REGISTER_GEMM_NAX_REG(DT, DTAG,  64,  64, 256, 2, 2, TA, TB, TTAG)           \
  REGISTER_GEMM_NAX_REG(DT, DTAG,  64,  64,  64, 2, 2, TA, TB, TTAG)

#define REGISTER_GEMM_NAX_REG_DTYPE(DT, DTAG)                                  \
  REGISTER_GEMM_NAX_REG_MODE(DT, DTAG, false, false, nn)                       \
  REGISTER_GEMM_NAX_REG_MODE(DT, DTAG, false, true,  nt)                       \
  REGISTER_GEMM_NAX_REG_MODE(DT, DTAG, true,  false, tn)                       \
  REGISTER_GEMM_NAX_REG_MODE(DT, DTAG, true,  true,  tt)

REGISTER_GEMM_NAX_REG_DTYPE(float,  "tf32")

#define REGISTER_GEMM_NAX_REG_AL_ONLY(DT, DTAG, BM, BN, BK, WM, WN, TA, TB, TTAG) \
  template [[host_name("gemm_nax_reg_al_" DTAG "_" #TTAG "_" #BM "_" #BN "_"      \
                       #BK)]]                                                     \
  kernel void gemm_nax_reg_al<DT, BM, BN, BK, WM, WN, TA, TB>(                    \
      device const DT * a [[buffer(0)]],                                          \
      device const DT * b [[buffer(1)]],                                          \
      device DT * c [[buffer(2)]],                                                \
      constant GemmMPPParams & p [[buffer(3)]],                                   \
      uint3 tgid [[threadgroup_position_in_grid]],                                \
      uint sgid [[simdgroup_index_in_threadgroup]],                               \
      uint lane [[thread_index_in_simdgroup]]);

REGISTER_GEMM_NAX_REG_AL_ONLY(bfloat, "bfloat", 128, 128, 512, 4, 4, false, false, nn)
REGISTER_GEMM_NAX_REG_AL_ONLY(bfloat, "bfloat", 128, 128, 256, 4, 4, false, false, nn)
REGISTER_GEMM_NAX_REG_AL_ONLY(bfloat, "bfloat", 128, 128, 512, 4, 4, false, true,  nt)
REGISTER_GEMM_NAX_REG_AL_ONLY(bfloat, "bfloat", 128, 128, 256, 4, 4, false, true,  nt)
REGISTER_GEMM_NAX_REG_AL_ONLY(half,   "half",   128, 128, 512, 4, 4, false, false, nn)
REGISTER_GEMM_NAX_REG_AL_ONLY(half,   "half",   128, 128, 256, 4, 4, false, false, nn)
REGISTER_GEMM_NAX_REG_AL_ONLY(half,   "half",   128, 128, 512, 4, 4, false, true,  nt)
REGISTER_GEMM_NAX_REG_AL_ONLY(half,   "half",   128, 128, 256, 4, 4, false, true,  nt)

// ---------------------------------------------------------------------------
// Thin-M Split-K NAX GEMM / AddMM (M in 9..64, half / bfloat, NN & NT)
// Each simdgroup owns a TSM x TSN tile with register-resident A chunks (BK=64)
// and KS-way intra-threadgroup K splitting reduced in threadgroup memory.
// M-first grid ordering keeps concurrent cores sharing B columns in L2/SLC.
// ---------------------------------------------------------------------------

template <typename T, int TSM, int TSN, int SM, int SN, int KS,
          bool TRANS_B, bool HAS_BIAS>
[[kernel, max_total_threads_per_threadgroup(SM * SN * KS * 32)]]
void gemm_thin_mpp(
    device T* a [[buffer(0)]],
    device T* b [[buffer(1)]],
    device T* bias [[buffer(2)]],
    device T* c [[buffer(3)]],
    constant GemvParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]]) {
  constexpr int BK = 64;
  constexpr int kBlockM = SM * TSM;
  constexpr int kBlockN = SN * TSN;

  const int batch_idx = int(tgid.z);
  if (batch_idx >= int(p.batch)) {
    return;
  }

  const int M = int(p.m);
  const int K = int(p.k);
  const int N = int(p.n);
  const int tiles_m = (M + kBlockM - 1) / kBlockM;
  const int tiles_n = (N + kBlockN - 1) / kBlockN;

  // M-first threadgroup order so concurrently scheduled TGs share B weights.
  const int tgp = int(tgid.x);
  const int tile_m = tgp % tiles_m;
  const int tile_n = tgp / tiles_m;
  if (tile_n >= tiles_n) {
    return;
  }

  const int k_group = int(sgid) / (SM * SN);
  const int sg = int(sgid) % (SM * SN);
  const int m_off = (tile_m * SM + (sg % SM)) * TSM;
  const int n_off = (tile_n * SN + (sg / SM)) * TSN;

  const bool active = (m_off < M) && (n_off < N);
  const int rows = active ? min(TSM, M - m_off) : 0;
  const int cols = active ? min(TSN, N - n_off) : 0;
  const bool inside = (rows == TSM) && (cols == TSN);

  device T* Ab = a + uint64_t(batch_idx) * p.batch_stride_a +
                 uint64_t(active ? m_off : 0) * uint64_t(p.lda);
  device T* Bb = b + uint64_t(batch_idx) * p.batch_stride_b +
                 (TRANS_B ? uint64_t(active ? n_off : 0) * uint64_t(p.ldb)
                          : uint64_t(active ? n_off : 0));
  device T* Cb = c + uint64_t(batch_idx) * p.batch_stride_c +
                 uint64_t(active ? m_off : 0) * uint64_t(p.ldc) +
                 uint64_t(active ? n_off : 0);

  using extents_t = dextents<int32_t, 2>;
  using strides_t = array<int32_t, 2>;
  using tensor_t = tensor<device T, extents_t, tensor_inline>;

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      TSM,
      TSN,
      BK,
      false,
      TRANS_B,
      true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

  // Probe view types for static-extent cooperative tensors.
  tensor_t dummyA(Ab, extents_t(BK, TSM), strides_t{1, int(p.lda)});
  tensor_t dummyB(
      Bb,
      TRANS_B ? extents_t(BK, TSN) : extents_t(TSN, BK),
      strides_t{1, int(p.ldb)});
  auto a_probe = dummyA.template slice<BK, TSM>(0, 0);
  auto b_probe = dummyB.template slice<TRANS_B ? BK : TSN,
                                       TRANS_B ? TSN : BK>(0, 0);
  using a_chunk_t = decltype(a_probe);
  using b_chunk_t = decltype(b_probe);

  auto Dacc = op.template get_destination_cooperative_tensor<
      a_chunk_t, b_chunk_t, float>();
  for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
    Dacc[i] = 0.0f;
  }
  auto Areg = op.template get_left_input_cooperative_tensor<T, T, float>();

  const int k_blocks = (K + BK - 1) / BK;
  const int k_iters = (k_blocks + KS - 1) / KS;

  for (int it = 0; it < k_iters; ++it) {
    // Keep all simdgroups lockstep in K so shared B loads hit in L2/SLC.
    if ((it & 3) == 0) {
      threadgroup_barrier(mem_flags::mem_none);
    }
    const int k = (it * KS + k_group) * BK;
    if (!active || k >= K) {
      continue;
    }
    const int kk = min(BK, K - k);
    device T* Ak = Ab + uint64_t(k);
    device T* Bk = Bb + (TRANS_B ? uint64_t(k) : uint64_t(k) * uint64_t(p.ldb));
    if (inside && kk == BK) {
      tensor_t tAk(Ak, extents_t(BK, TSM), strides_t{1, int(p.lda)});
      tensor_t tBk(
          Bk,
          TRANS_B ? extents_t(BK, TSN) : extents_t(TSN, BK),
          strides_t{1, int(p.ldb)});
      auto a_c = tAk.template slice<BK, TSM>(0, 0);
      Areg.load(a_c);
      if constexpr (TRANS_B) {
        auto b_c = tBk.template slice<BK, TSN>(0, 0);
        op.run(Areg, b_c, Dacc);
      } else {
        auto b_c = tBk.template slice<TSN, BK>(0, 0);
        op.run(Areg, b_c, Dacc);
      }
    } else {
      tensor_t vA(Ak, extents_t(kk, rows), strides_t{1, int(p.lda)});
      tensor_t vB(
          Bk,
          TRANS_B ? extents_t(kk, cols) : extents_t(cols, kk),
          strides_t{1, int(p.ldb)});
      op.run(vA, vB, Dacc);
    }
  }

  if constexpr (KS > 1) {
    using tg_tensor_t = tensor<threadgroup float, extents_t, tensor_inline>;
    constexpr int kTileElems = TSM * TSN;
    threadgroup float partials[(KS - 1) * SM * SN * kTileElems];

    if (active && k_group > 0) {
      tg_tensor_t tP(
          partials + ((k_group - 1) * SM * SN + sg) * kTileElems,
          extents_t(TSN, TSM),
          strides_t{1, TSN});
      Dacc.store(tP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active && k_group == 0) {
      for (int g = 0; g < KS - 1; ++g) {
        tg_tensor_t tP(
            partials + (g * SM * SN + sg) * kTileElems,
            extents_t(TSN, TSM),
            strides_t{1, TSN});
        auto part = op.template get_destination_cooperative_tensor<
            a_chunk_t, b_chunk_t, float>();
        part.load(tP);
        for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
          Dacc[i] += part[i];
        }
      }
    }
  }

  if (k_group != 0 || !active) {
    return;
  }

  tensor_t tD(Cb, extents_t(cols, rows), strides_t{1, int(p.ldc)});
  auto Dout = op.template get_destination_cooperative_tensor<
      a_chunk_t, b_chunk_t, T>();

  if constexpr (HAS_BIAS) {
    const float alpha = p.alpha;
    const float beta = p.beta;
    if (beta == 0.0f) {
      for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
        Dout[i] = T(alpha * Dacc[i]);
      }
    } else if (p.bias_row_stride > 0u && p.bias_col_stride == 1u) {
      device T* bias_tile = bias + uint64_t(m_off) * uint64_t(p.bias_row_stride) +
                            uint64_t(n_off);
      tensor_t tBias(
          bias_tile, extents_t(cols, rows),
          strides_t{1, int(p.bias_row_stride)});
      if (inside) {
        auto b_sl = tBias.template slice<TSN, TSM>(0, 0);
        Dout.load(b_sl);
      } else {
        Dout.load(tBias);
      }
      if (alpha == 1.0f && beta == 1.0f) {
        for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
          Dout[i] = T(Dacc[i] + float(Dout[i]));
        }
      } else {
        for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
          Dout[i] = T(fma(alpha, Dacc[i], beta * float(Dout[i])));
        }
      }
    } else {
      for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
        auto idx = Dacc.get_multidimensional_index(i);
        const int gc = min(n_off + int(idx[0]), N - 1);
        const int gr = min(m_off + int(idx[1]), M - 1);
        const uint64_t bi = uint64_t(gr) * uint64_t(p.bias_row_stride) +
                            uint64_t(gc) * uint64_t(p.bias_col_stride);
        Dout[i] = T(fma(alpha, Dacc[i], beta * float(bias[bi])));
      }
    }
  } else {
    for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
      Dout[i] = T(Dacc[i]);
    }
  }

  if (inside) {
    auto d_sl = tD.template slice<TSN, TSM>(0, 0);
    Dout.store(d_sl);
  } else {
    Dout.store(tD);
  }
}

#define REGISTER_GEMM_THIN_MPP(DT, TSM, TSN, SM, SN, KS, TB, TAG, BI, BTAG)  \
  template [[host_name("gemm_thin_mpp_" #DT "_" #TAG "_m" #TSM "_n" #TSN      \
                       "_s" #SM #SN "_k" #KS "_" BTAG)]]                      \
  kernel void gemm_thin_mpp<DT, TSM, TSN, SM, SN, KS, TB, BI>(                \
      device DT * a [[buffer(0)]],                                            \
      device DT * b [[buffer(1)]],                                            \
      device DT * bias [[buffer(2)]],                                         \
      device DT * c [[buffer(3)]],                                            \
      constant GemvParams & p [[buffer(4)]],                                  \
      uint3 tgid [[threadgroup_position_in_grid]],                            \
      uint sgid [[simdgroup_index_in_threadgroup]]);

#define REGISTER_GEMM_THIN_CFG(DT, TSM, TSN, SM, SN, KS)                      \
  REGISTER_GEMM_THIN_MPP(DT, TSM, TSN, SM, SN, KS, false, nn, false, "none")  \
  REGISTER_GEMM_THIN_MPP(DT, TSM, TSN, SM, SN, KS, false, nn, true,  "bias")  \
  REGISTER_GEMM_THIN_MPP(DT, TSM, TSN, SM, SN, KS, true,  nt, false, "none")  \
  REGISTER_GEMM_THIN_MPP(DT, TSM, TSN, SM, SN, KS, true,  nt, true,  "bias")

REGISTER_GEMM_THIN_CFG(half,   32, 32, 1, 1, 4)
REGISTER_GEMM_THIN_CFG(half,   32, 32, 1, 2, 2)
REGISTER_GEMM_THIN_CFG(bfloat, 32, 32, 1, 1, 4)
REGISTER_GEMM_THIN_CFG(bfloat, 32, 32, 1, 2, 2)

// ---------------------------------------------------------------------------
// Fused AddMM: C = beta * bias + alpha * (A @ B) (single MPP pass, zero temp)
// ---------------------------------------------------------------------------

template <typename T, int BM, int BN, int NSG, bool INSIDE, typename OpT,
          typename AViewT, typename BViewT, typename AccCoopT, typename CViewT>
inline void addmm_epilogue_and_store(
    thread OpT& op,
    thread AccCoopT& res,
    CViewT c_,
    device T* bias,
    constant AddMMMPPParams& p,
    threadgroup float* tg_bias,
    int row,
    int col,
    int rem_m,
    int rem_n,
    uint tid) {
  const float alpha = p.alpha;
  const float beta = p.beta;
  const int m = int(p.m);
  const int n = int(p.n);

  if (beta == 0.0f) {
    if (alpha != 1.0f) {
      for (uint16_t i = 0; i < res.get_capacity(); ++i) {
        res[i] *= alpha;
      }
    }
    store_coop_tile_fast<T, AViewT, BViewT>(op, res, c_);
    return;
  }

  // Fast path A: 2D contiguous bias [M, N] — 64-bit tile pointer offset,
  // hardware cooperative tile load, in-register FMA, and cooperative store.
  if (p.bias_row_stride > 0u && p.bias_col_stride == 1u) {
    device T* bias_tile =
        bias + uint64_t(row) * uint64_t(p.bias_row_stride) + uint64_t(col);
    tensor<device T, dextents<int32_t, 2>, tensor_inline> tBias(
        bias_tile,
        dextents<int32_t, 2>(rem_n, rem_m),
        array<int32_t, 2>{1, int(p.bias_row_stride)});
    auto bias_ct = op.template get_destination_cooperative_tensor<
        AViewT, BViewT, T>();
    if constexpr (INSIDE) {
      auto bias_ = tBias.template slice<BN, BM>(0, 0);
      bias_ct.load(bias_);
    } else {
      bias_ct.load(tBias);
    }
    if constexpr (is_same_v<T, float>) {
      if (alpha == 1.0f && beta == 1.0f) {
        for (uint16_t i = 0; i < res.get_capacity(); ++i) {
          res[i] = res[i] + bias_ct[i];
        }
      } else {
        for (uint16_t i = 0; i < res.get_capacity(); ++i) {
          res[i] = fma(alpha, res[i], beta * bias_ct[i]);
        }
      }
      res.store(c_);
    } else {
      if (alpha == 1.0f && beta == 1.0f) {
        for (uint16_t i = 0; i < res.get_capacity(); ++i) {
          bias_ct[i] = T(res[i] + float(bias_ct[i]));
        }
      } else {
        for (uint16_t i = 0; i < res.get_capacity(); ++i) {
          bias_ct[i] = T(fma(alpha, res[i], beta * float(bias_ct[i])));
        }
      }
      bias_ct.store(c_);
    }
    return;
  }

  // Fast path B: 1D bias [N] — prefetch BN scaled floats into threadgroup
  // memory once, fuse in registers, and emit a hardware cooperative store.
  if (p.bias_row_stride == 0u && p.bias_col_stride == 1u) {
    for (int ci = int(tid); ci < BN; ci += NSG * 32) {
      const int gc = col + ci;
      tg_bias[ci] = (gc < n) ? (beta * float(bias[gc])) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (is_same_v<T, float>) {
      if (alpha == 1.0f) {
        for (uint16_t i = 0; i < res.get_capacity(); ++i) {
          const int lc = min(int(res.get_multidimensional_index(i)[0]), BN - 1);
          res[i] = res[i] + tg_bias[lc];
        }
      } else {
        for (uint16_t i = 0; i < res.get_capacity(); ++i) {
          const int lc = min(int(res.get_multidimensional_index(i)[0]), BN - 1);
          res[i] = fma(alpha, res[i], tg_bias[lc]);
        }
      }
      res.store(c_);
    } else {
      auto out_ct = op.template get_destination_cooperative_tensor<
          AViewT, BViewT, T>();
      if (alpha == 1.0f) {
        for (uint16_t i = 0; i < res.get_capacity(); ++i) {
          const int lc = min(int(res.get_multidimensional_index(i)[0]), BN - 1);
          out_ct[i] = T(res[i] + tg_bias[lc]);
        }
      } else {
        for (uint16_t i = 0; i < res.get_capacity(); ++i) {
          const int lc = min(int(res.get_multidimensional_index(i)[0]), BN - 1);
          out_ct[i] = T(fma(alpha, res[i], tg_bias[lc]));
        }
      }
      out_ct.store(c_);
    }
    return;
  }

  // Fast path C: scalar bias [1] — single register broadcast + cooperative store.
  if (p.bias_row_stride == 0u && p.bias_col_stride == 0u) {
    const float b_val = beta * float(bias[0]);
    if constexpr (is_same_v<T, float>) {
      for (uint16_t i = 0; i < res.get_capacity(); ++i) {
        res[i] = fma(alpha, res[i], b_val);
      }
      res.store(c_);
    } else {
      auto out_ct = op.template get_destination_cooperative_tensor<
          AViewT, BViewT, T>();
      for (uint16_t i = 0; i < res.get_capacity(); ++i) {
        out_ct[i] = T(fma(alpha, res[i], b_val));
      }
      out_ct.store(c_);
    }
    return;
  }

  // General broadcast (e.g. [M, 1]): clamped bias gather + cooperative store.
  if constexpr (is_same_v<T, float>) {
    for (uint16_t i = 0; i < res.get_capacity(); ++i) {
      auto idx = res.get_multidimensional_index(i);
      const int gc = min(col + int(idx[0]), n - 1);
      const int gr = min(row + int(idx[1]), m - 1);
      const int64_t bi = int64_t(gr) * int64_t(p.bias_row_stride) +
                         int64_t(gc) * int64_t(p.bias_col_stride);
      res[i] = fma(alpha, res[i], beta * float(bias[bi]));
    }
    res.store(c_);
  } else {
    auto out_ct = op.template get_destination_cooperative_tensor<
        AViewT, BViewT, T>();
    for (uint16_t i = 0; i < res.get_capacity(); ++i) {
      auto idx = res.get_multidimensional_index(i);
      const int gc = min(col + int(idx[0]), n - 1);
      const int gr = min(row + int(idx[1]), m - 1);
      const int64_t bi = int64_t(gr) * int64_t(p.bias_row_stride) +
                         int64_t(gc) * int64_t(p.bias_col_stride);
      out_ct[i] = T(fma(alpha, res[i], beta * float(bias[bi])));
    }
    out_ct.store(c_);
  }
}

template <typename T, int BM, int BN, int NSG, bool INSIDE, typename OpT,
          typename AViewT, typename BViewT, typename CViewT>
inline void addmm_run_and_store(
    thread OpT& op,
    AViewT a_,
    BViewT b_,
    CViewT c_,
    device T* bias,
    constant AddMMMPPParams& p,
    threadgroup float* tg_bias,
    int row,
    int col,
    int rem_m,
    int rem_n,
    uint tid) {
  auto res = op.template get_destination_cooperative_tensor<
      AViewT, BViewT, float>();
  op.run(a_, b_, res);
  addmm_epilogue_and_store<T, BM, BN, NSG, INSIDE, OpT, AViewT, BViewT>(
      op, res, c_, bias, p, tg_bias, row, col, rem_m, rem_n, tid);
}

template <typename T, int BM, int BN, int NSG, bool TRANS_A, bool TRANS_B>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void addmm_mpp(
    device T* a [[buffer(0)]],
    device T* b [[buffer(1)]],
    device T* bias [[buffer(2)]],
    device T* c [[buffer(3)]],
    constant AddMMMPPParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const int m = int(p.m);
  const int k = int(p.k);
  const int n = int(p.n);
  const uint2 sw = resolve_gemm_tile_2d<BM, BN>(tgid.xy, p.m, p.n, p.swizzle_log);
  const int row = int(sw.y) * BM;
  const int col = int(sw.x) * BN;
  if (row >= m || col >= n) {
    return;
  }

  constexpr bool kRelaxed = !is_same_v<T, float>;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      BM,
      BN,
      dynamic_length_v<int>,
      TRANS_A,
      TRANS_B,
      kRelaxed,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

  // 64-bit tile pointer offsets (zero non-zero tensor::slice offsets).
  device T* a_tile =
      a + (TRANS_A ? uint64_t(row) : uint64_t(row) * uint64_t(p.lda));
  device T* b_tile =
      b + (TRANS_B ? uint64_t(col) * uint64_t(p.ldb) : uint64_t(col));
  device T* c_tile = c + uint64_t(row) * uint64_t(p.ldc) + uint64_t(col);

  const int rem_m = min(BM, m - row);
  const int rem_n = min(BN, n - col);

  tensor<device T, dextents<int32_t, 2>, tensor_inline> mat1(
      a_tile,
      TRANS_A ? dextents<int32_t, 2>(rem_m, k) : dextents<int32_t, 2>(k, rem_m),
      array<int32_t, 2>{1, int(p.lda)});
  tensor<device T, dextents<int32_t, 2>, tensor_inline> mat2(
      b_tile,
      TRANS_B ? dextents<int32_t, 2>(k, rem_n) : dextents<int32_t, 2>(rem_n, k),
      array<int32_t, 2>{1, int(p.ldb)});
  tensor<device T, dextents<int32_t, 2>, tensor_inline> output(
      c_tile,
      dextents<int32_t, 2>(rem_n, rem_m),
      array<int32_t, 2>{1, int(p.ldc)});

  threadgroup float tg_bias[BN];

  const bool inside = (rem_m == BM) && (rem_n == BN);
  if (inside) {
    if constexpr (!TRANS_A && !TRANS_B) {
      auto a_ = mat1.template slice<dynamic_extent, BM>(0, 0);
      auto b_ = mat2.template slice<BN, dynamic_extent>(0, 0);
      auto c_ = output.template slice<BN, BM>(0, 0);
      addmm_run_and_store<T, BM, BN, NSG, true>(
          op, a_, b_, c_, bias, p, tg_bias, row, col, rem_m, rem_n, tid);
    } else if constexpr (!TRANS_A && TRANS_B) {
      auto a_ = mat1.template slice<dynamic_extent, BM>(0, 0);
      auto b_ = mat2.template slice<dynamic_extent, BN>(0, 0);
      auto c_ = output.template slice<BN, BM>(0, 0);
      addmm_run_and_store<T, BM, BN, NSG, true>(
          op, a_, b_, c_, bias, p, tg_bias, row, col, rem_m, rem_n, tid);
    } else if constexpr (TRANS_A && !TRANS_B) {
      auto a_ = mat1.template slice<BM, dynamic_extent>(0, 0);
      auto b_ = mat2.template slice<BN, dynamic_extent>(0, 0);
      auto c_ = output.template slice<BN, BM>(0, 0);
      addmm_run_and_store<T, BM, BN, NSG, true>(
          op, a_, b_, c_, bias, p, tg_bias, row, col, rem_m, rem_n, tid);
    } else {
      auto a_ = mat1.template slice<BM, dynamic_extent>(0, 0);
      auto b_ = mat2.template slice<dynamic_extent, BN>(0, 0);
      auto c_ = output.template slice<BN, BM>(0, 0);
      addmm_run_and_store<T, BM, BN, NSG, true>(
          op, a_, b_, c_, bias, p, tg_bias, row, col, rem_m, rem_n, tid);
    }
  } else {
    addmm_run_and_store<T, BM, BN, NSG, false>(
        op, mat1, mat2, output, bias, p, tg_bias, row, col, rem_m, rem_n, tid);
  }
}

#define REGISTER_ADDMM_MPP(DT, BM, BN, NSG, TA, TB, TAG)                       \
  template [[host_name("addmm_mpp_" #DT "_" #TAG "_" #BM "_" #BN "_" #NSG)]]  \
  kernel void addmm_mpp<DT, BM, BN, NSG, TA, TB>(                              \
      device DT * a [[buffer(0)]],                                             \
      device DT * b [[buffer(1)]],                                             \
      device DT * bias [[buffer(2)]],                                          \
      device DT * c [[buffer(3)]],                                             \
      constant AddMMMPPParams & p [[buffer(4)]],                               \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]]);

#define REGISTER_ADDMM_MPP_DTYPE(DT)                      \
  REGISTER_ADDMM_MPP(DT,  64,  64, 4, false, false, nn)   \
  REGISTER_ADDMM_MPP(DT,  64,  64, 4, false, true,  nt)   \
  REGISTER_ADDMM_MPP(DT,  32,  32, 2, false, false, nn)   \
  REGISTER_ADDMM_MPP(DT,  32,  32, 2, false, true,  nt)   \
  REGISTER_ADDMM_MPP(DT,  64, 128, 4, false, false, nn)   \
  REGISTER_ADDMM_MPP(DT,  64, 128, 4, false, true,  nt)   \
  REGISTER_ADDMM_MPP(DT, 128,  64, 8, false, false, nn)   \
  REGISTER_ADDMM_MPP(DT, 128,  64, 8, false, true,  nt)   \
  REGISTER_ADDMM_MPP(DT,  64, 128, 8, false, false, nn)   \
  REGISTER_ADDMM_MPP(DT,  64, 128, 8, false, true,  nt)   \
  REGISTER_ADDMM_MPP(DT, 128, 128, 8, false, false, nn)   \
  REGISTER_ADDMM_MPP(DT, 128, 128, 8, false, true,  nt)

REGISTER_ADDMM_MPP_DTYPE(float)
REGISTER_ADDMM_MPP_DTYPE(half)
REGISTER_ADDMM_MPP_DTYPE(bfloat)

template <typename T, int TM, int TN, bool ALIGNED_MN>
inline void reg_nax_apply_bias(
    thread RegNaxTile<float, TM, TN>& acc,
    device const T* bias,
    constant AddMMMPPParams& p,
    int base_row,
    int base_col,
    int lim_r,
    int lim_c,
    short2 sc) {
  const float alpha = p.alpha;
  const float beta = p.beta;
  if (beta == 0.0f) {
    if (alpha != 1.0f) {
      COOP_PRAGMA_UNROLL
      for (short mm = 0; mm < TM; ++mm) {
        COOP_PRAGMA_UNROLL
        for (short nn = 0; nn < TN; ++nn) {
          COOP_PRAGMA_UNROLL
          for (short k = 0; k < 8; ++k) {
            acc.f[mm][nn][k] *= alpha;
          }
        }
      }
    }
    return;
  }
  if (p.bias_row_stride == 0u && p.bias_col_stride == 1u) {
    COOP_PRAGMA_UNROLL
    for (short nn = 0; nn < TN; ++nn) {
      const int gc0 = base_col + int(nn) * 16 + int(sc.x);
      float bv[4];
      COOP_PRAGMA_UNROLL
      for (short j = 0; j < 4; ++j) {
        const int lc = int(nn) * 16 + int(sc.x) + int(j);
        bv[j] = (ALIGNED_MN || lc < lim_c)
                    ? (beta * float(bias[gc0 + int(j)]))
                    : 0.0f;
      }
      COOP_PRAGMA_UNROLL
      for (short mm = 0; mm < TM; ++mm) {
        COOP_PRAGMA_UNROLL
        for (short i = 0; i < 2; ++i) {
          COOP_PRAGMA_UNROLL
          for (short j = 0; j < 4; ++j) {
            acc.f[mm][nn][i * 4 + j] =
                (alpha == 1.0f)
                    ? (acc.f[mm][nn][i * 4 + j] + bv[j])
                    : fma(alpha, acc.f[mm][nn][i * 4 + j], bv[j]);
          }
        }
      }
    }
    return;
  }
  if (p.bias_row_stride == 0u && p.bias_col_stride == 0u) {
    const float bv = beta * float(bias[0]);
    COOP_PRAGMA_UNROLL
    for (short mm = 0; mm < TM; ++mm) {
      COOP_PRAGMA_UNROLL
      for (short nn = 0; nn < TN; ++nn) {
        COOP_PRAGMA_UNROLL
        for (short k = 0; k < 8; ++k) {
          acc.f[mm][nn][k] = fma(alpha, acc.f[mm][nn][k], bv);
        }
      }
    }
    return;
  }
  COOP_PRAGMA_UNROLL
  for (short mm = 0; mm < TM; ++mm) {
    COOP_PRAGMA_UNROLL
    for (short nn = 0; nn < TN; ++nn) {
      COOP_PRAGMA_UNROLL
      for (short i = 0; i < 2; ++i) {
        const int lr = int(mm) * 16 + int(sc.y) + int(i) * 8;
        if (ALIGNED_MN || lr < lim_r) {
          const int64_t r_off =
              int64_t(base_row + lr) * int64_t(p.bias_row_stride);
          COOP_PRAGMA_UNROLL
          for (short j = 0; j < 4; ++j) {
            const int lc = int(nn) * 16 + int(sc.x) + int(j);
            if (ALIGNED_MN || lc < lim_c) {
              const int64_t bi =
                  r_off + int64_t(base_col + lc) * int64_t(p.bias_col_stride);
              acc.f[mm][nn][i * 4 + j] =
                  fma(alpha, acc.f[mm][nn][i * 4 + j], beta * float(bias[bi]));
            }
          }
        }
      }
    }
  }
}

template <typename T, int BM, int BN, int BK, int WM, int WN, bool TRANS_B>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]]
void addmm_nax_reg(
    device const T* a [[buffer(0)]],
    device const T* b [[buffer(1)]],
    device const T* bias [[buffer(2)]],
    device T* c [[buffer(3)]],
    constant AddMMMPPParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int m = int(p.m);
  const int k = int(p.k);
  const int n = int(p.n);
  const uint2 sw = resolve_gemm_tile_2d<BM, BN>(tgid.xy, p.m, p.n, p.swizzle_log);
  const int c_row = int(sw.y) * BM;
  const int c_col = int(sw.x) * BN;
  if (c_row >= m || c_col >= n) {
    return;
  }

  constexpr int SM = BM / WM;
  constexpr int SN = BN / WN;
  constexpr int SK = 32;
  constexpr int TM = SM / 16;
  constexpr int TN = SN / 16;

  const int tm = SM * int(sgid / uint(WN));
  const int tn = SN * int(sgid % uint(WN));
  const int lda = int(p.lda);
  const int ldb = int(p.ldb);
  const int ldc = int(p.ldc);

  const uint64_t row_off = uint64_t(c_row + tm);
  const uint64_t col_off = uint64_t(c_col + tn);
  device const T* Ab = a + row_off * uint64_t(lda);
  device const T* Bb = b + (TRANS_B ? col_off * uint64_t(ldb) : col_off);
  device T* Cb = c + row_off * uint64_t(ldc) + col_off;

  const short2 sc = reg_nax_coord(lane);
  const bool tg_aligned_mn = (c_row + BM <= m) && (c_col + BN <= n);

  if (tg_aligned_mn) {
    RegNaxTile<float, TM, TN> acc;
    reg_nax_gemm_loop<T, SM, SN, SK, BK, false, TRANS_B, true>(
        acc, Ab, Bb, lda, ldb, k, SM, SN, sc);
    reg_nax_apply_bias<T, TM, TN, true>(
        acc, bias, p, c_row + tm, c_col + tn, SM, SN, sc);
    reg_nax_store_tile<T, TM, TN, true>(acc, Cb, ldc, SM, SN, sc);
    return;
  }

  const int sgp_sm = min(SM, m - (c_row + tm));
  const int sgp_sn = min(SN, n - (c_col + tn));
  RegNaxTile<float, TM, TN> acc;
  reg_nax_gemm_loop<T, SM, SN, SK, BK, false, TRANS_B, false>(
      acc, Ab, Bb, lda, ldb, k, sgp_sm, sgp_sn, sc);
  if (sgp_sm > 0 && sgp_sn > 0) {
    reg_nax_apply_bias<T, TM, TN, false>(
        acc, bias, p, c_row + tm, c_col + tn, sgp_sm, sgp_sn, sc);
    reg_nax_store_tile<T, TM, TN, false>(acc, Cb, ldc, sgp_sm, sgp_sn, sc);
  }
}

template <typename T, int BM, int BN, int BK, int WM, int WN, bool TRANS_B>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]]
void addmm_nax_reg_al(
    device const T* a [[buffer(0)]],
    device const T* b [[buffer(1)]],
    device const T* bias [[buffer(2)]],
    device T* c [[buffer(3)]],
    constant AddMMMPPParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint2 sw = resolve_gemm_tile_2d<BM, BN>(tgid.xy, p.m, p.n, p.swizzle_log);
  const int c_row = int(sw.y) * BM;
  const int c_col = int(sw.x) * BN;
  if (c_row >= int(p.m) || c_col >= int(p.n)) {
    return;
  }

  constexpr int SM = BM / WM;
  constexpr int SN = BN / WN;
  constexpr int SK = 32;
  constexpr int TM = SM / 16;
  constexpr int TN = SN / 16;

  const int tm = SM * int(sgid / uint(WN));
  const int tn = SN * int(sgid % uint(WN));
  const int lda = int(p.lda);
  const int ldb = int(p.ldb);
  const int ldc = int(p.ldc);

  const uint64_t row_off = uint64_t(c_row + tm);
  const uint64_t col_off = uint64_t(c_col + tn);
  device const T* Ab = a + row_off * uint64_t(lda);
  device const T* Bb = b + (TRANS_B ? col_off * uint64_t(ldb) : col_off);
  device T* Cb = c + row_off * uint64_t(ldc) + col_off;

  const short2 sc = reg_nax_coord(lane);
  RegNaxTile<float, TM, TN> acc;
  reg_nax_gemm_loop_al<T, SM, SN, SK, BK, false, TRANS_B>(
      acc, Ab, Bb, lda, ldb, int(p.k), sc);
  reg_nax_apply_bias<T, TM, TN, true>(
      acc, bias, p, c_row + tm, c_col + tn, SM, SN, sc);
  reg_nax_store_tile_v4<T, TM, TN>(acc, Cb, ldc, sc);
}

#define REGISTER_ADDMM_NAX_REG(DT, DTAG, BM, BN, BK, WM, WN, TB, TTAG)         \
  template [[host_name("addmm_nax_reg_" DTAG "_" #TTAG "_" #BM "_" #BN "_" #BK \
                       )]]                                                     \
  kernel void addmm_nax_reg<DT, BM, BN, BK, WM, WN, TB>(                       \
      device const DT * a [[buffer(0)]],                                       \
      device const DT * b [[buffer(1)]],                                       \
      device const DT * bias [[buffer(2)]],                                    \
      device DT * c [[buffer(3)]],                                             \
      constant AddMMMPPParams & p [[buffer(4)]],                               \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint sgid [[simdgroup_index_in_threadgroup]],                            \
      uint lane [[thread_index_in_simdgroup]]);                                \
  template [[host_name("addmm_nax_reg_al_" DTAG "_" #TTAG "_" #BM "_" #BN "_"  \
                       #BK)]]                                                  \
  kernel void addmm_nax_reg_al<DT, BM, BN, BK, WM, WN, TB>(                    \
      device const DT * a [[buffer(0)]],                                       \
      device const DT * b [[buffer(1)]],                                       \
      device const DT * bias [[buffer(2)]],                                    \
      device DT * c [[buffer(3)]],                                             \
      constant AddMMMPPParams & p [[buffer(4)]],                               \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint sgid [[simdgroup_index_in_threadgroup]],                            \
      uint lane [[thread_index_in_simdgroup]]);

REGISTER_ADDMM_NAX_REG(float, "tf32", 128, 128, 512, 4, 4, false, nn)
REGISTER_ADDMM_NAX_REG(float, "tf32", 128, 128,  64, 4, 4, false, nn)
REGISTER_ADDMM_NAX_REG(float, "tf32",  64,  64,  64, 2, 2, false, nn)
REGISTER_ADDMM_NAX_REG(float, "tf32", 128, 128, 512, 4, 4, true,  nt)
REGISTER_ADDMM_NAX_REG(float, "tf32", 128, 128,  64, 4, 4, true,  nt)
REGISTER_ADDMM_NAX_REG(float, "tf32",  64,  64,  64, 2, 2, true,  nt)

// ---------------------------------------------------------------------------
// Fused _mm_plus_mm: C = A1 @ B1 + A2 @ B2 (single pass, shared accumulator)
// ---------------------------------------------------------------------------

struct MMPlusMMMPPParams {
  uint32_t m;
  uint32_t k1;
  uint32_t k2;
  uint32_t n;
  uint32_t lda1;
  uint32_t ldb1;
  uint32_t lda2;
  uint32_t ldb2;
  uint32_t ldc;
};

template <typename T, int BM, int BN, int NSG>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void mm_plus_mm_mpp(
    device T* a1 [[buffer(0)]],
    device T* b1 [[buffer(1)]],
    device T* a2 [[buffer(2)]],
    device T* b2 [[buffer(3)]],
    device T* c [[buffer(4)]],
    constant MMPlusMMMPPParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int m = int(p.m);
  const int n = int(p.n);
  const uint2 sw = swizzle_tile_2d<BM, BN>(tgid.xy, p.m, p.n);
  const int row = int(sw.y) * BM;
  const int col = int(sw.x) * BN;
  if (row >= m || col >= n) {
    return;
  }

  constexpr bool kRelaxed = !is_same_v<T, float>;
  constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
      BM, BN, dynamic_length_v<int>, false, false, kRelaxed,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
      BM, BN, dynamic_length_v<int>, false, false, kRelaxed,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroups<NSG>> op1;
  mpp::tensor_ops::matmul2d<desc_acc, execution_simdgroups<NSG>> op2;

  const int rem_m = min(BM, m - row);
  const int rem_n = min(BN, n - col);

  tensor<device T, dextents<int32_t, 2>, tensor_inline> mA1(
      a1 + uint64_t(row) * uint64_t(p.lda1),
      dextents<int32_t, 2>(int(p.k1), rem_m),
      array<int32_t, 2>{1, int(p.lda1)});
  tensor<device T, dextents<int32_t, 2>, tensor_inline> mB1(
      b1 + uint64_t(col),
      dextents<int32_t, 2>(rem_n, int(p.k1)),
      array<int32_t, 2>{1, int(p.ldb1)});
  tensor<device T, dextents<int32_t, 2>, tensor_inline> mA2(
      a2 + uint64_t(row) * uint64_t(p.lda2),
      dextents<int32_t, 2>(int(p.k2), rem_m),
      array<int32_t, 2>{1, int(p.lda2)});
  tensor<device T, dextents<int32_t, 2>, tensor_inline> mB2(
      b2 + uint64_t(col),
      dextents<int32_t, 2>(rem_n, int(p.k2)),
      array<int32_t, 2>{1, int(p.ldb2)});
  tensor<device T, dextents<int32_t, 2>, tensor_inline> mC(
      c + uint64_t(row) * uint64_t(p.ldc) + uint64_t(col),
      dextents<int32_t, 2>(rem_n, rem_m),
      array<int32_t, 2>{1, int(p.ldc)});

  const bool inside = (rem_m == BM) && (rem_n == BN);
  if (inside) {
    auto a1_ = mA1.template slice<dynamic_extent, BM>(0, 0);
    auto b1_ = mB1.template slice<BN, dynamic_extent>(0, 0);
    auto a2_ = mA2.template slice<dynamic_extent, BM>(0, 0);
    auto b2_ = mB2.template slice<BN, dynamic_extent>(0, 0);
    auto c_ = mC.template slice<BN, BM>(0, 0);
    auto res = op1.template get_destination_cooperative_tensor<
        decltype(a1_), decltype(b1_), float>();
    op1.run(a1_, b1_, res);
    op2.run(a2_, b2_, res);
    store_coop_tile_fast<T, decltype(a1_), decltype(b1_)>(op1, res, c_);
  } else {
    auto res = op1.template get_destination_cooperative_tensor<
        decltype(mA1), decltype(mB1), float>();
    op1.run(mA1, mB1, res);
    op2.run(mA2, mB2, res);
    store_coop_tile_fast<T, decltype(mA1), decltype(mB1)>(op1, res, mC);
  }
}

#define REGISTER_MM_PLUS_MM_MPP(DT, BM, BN, NSG)                               \
  template [[host_name("mm_plus_mm_mpp_" #DT "_" #BM "_" #BN "_" #NSG)]]      \
  kernel void mm_plus_mm_mpp<DT, BM, BN, NSG>(                                 \
      device DT * a1 [[buffer(0)]],                                            \
      device DT * b1 [[buffer(1)]],                                            \
      device DT * a2 [[buffer(2)]],                                            \
      device DT * b2 [[buffer(3)]],                                            \
      device DT * c [[buffer(4)]],                                             \
      constant MMPlusMMMPPParams & p [[buffer(5)]],                            \
      uint3 tgid [[threadgroup_position_in_grid]]);

REGISTER_MM_PLUS_MM_MPP(float,  64, 64, 4)
REGISTER_MM_PLUS_MM_MPP(half,   64, 64, 4)
REGISTER_MM_PLUS_MM_MPP(bfloat, 64, 64, 4)

// ---------------------------------------------------------------------------
// Native Metal 4 MPP MoE Ragged Grouped GEMM (zero D2H sync, 64-bit offsets)
//   - grouped_mm_2d3d_mpp: A[M, K] x B[G, K, N] (or [G, N, K] NT) with offs[G] -> C[M, N]
//     Uses compact 2D row-tile scheduling: grid_y = (M - 1) / BM + G, grid_z = 1,
//     eliminating O(G * M/BM) empty threadgroups with zero extra kernels.
//   - grouped_mm_2d2d_mpp: A[M, K] (or [K, M] TN) x B[K, N] split along K by offs[G] -> C[G, M, N]
//     Zeros empty gk == 0 tiles in-kernel (no pre-dispatch fill kernel).
//   - grouped_mm_2d3d_nax_reg / grouped_mm_2d2d_nax_reg: 16x32x16 register-NAX
//     variants for TF32 FP32 and 16-bit MoE grouped GEMM.
// ---------------------------------------------------------------------------

template <int BM>
inline bool resolve_compact_group_row_tile(
    device const int32_t* offs,
    int target_tile,
    int num_groups,
    int total_m,
    uint lane,
    thread int& out_g,
    thread int& out_start,
    thread int& out_gm,
    thread int& out_local_row) {
  int tiles_before = 0;
  for (int e = 0; e < num_groups; e += 32) {
    const int g = e + int(lane);
    int start = total_m;
    int end = total_m;
    int n_tiles = 0;
    if (g < num_groups) {
      const int raw_end = clamp(offs[g], 0, total_m);
      const int raw_prev = (g == 0) ? 0 : clamp(offs[g - 1], 0, total_m);
      start = raw_prev;
      end = max(raw_end, raw_prev);
      const int len = end - start;
      n_tiles = (len > 0) ? ((len + BM - 1) / BM) : 0;
    }
    const int tiles_through = tiles_before + simd_prefix_inclusive_sum(n_tiles);
    const ushort owner_lane =
        ushort(simd_sum(int(tiles_through <= target_tile)));
    if (owner_lane < 32u) {
      const int g_found = e + int(owner_lane);
      if (g_found >= num_groups) {
        return false;
      }
      const int st = simd_shuffle(start, owner_lane);
      const int en = simd_shuffle(end, owner_lane);
      const int t_start = simd_shuffle(tiles_through - n_tiles, owner_lane);
      out_g = g_found;
      out_start = st;
      out_gm = en - st;
      out_local_row = (target_tile - t_start) * BM;
      return (out_gm > 0) && (out_local_row < out_gm);
    }
    tiles_before = simd_shuffle(tiles_through, ushort(31));
  }
  return false;
}

template <typename T, int BM, int BN, int NSG, bool TRANS_B>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]]
void grouped_mm_2d3d_mpp(
    device T* a [[buffer(0)]],
    device T* b [[buffer(1)]],
    device const int32_t* offs [[buffer(2)]],
    device T* c [[buffer(3)]],
    constant GroupedMMMPPParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int col = int(tgid.x) * BN;
  if (col >= int(p.n)) {
    return;
  }
  int g = 0;
  int start = 0;
  int gm = 0;
  int local_row = 0;
  if (!resolve_compact_group_row_tile<BM>(
          offs, int(tgid.y), int(p.num_groups), int(p.total_m), lane,
          g, start, gm, local_row)) {
    return;
  }

  constexpr bool kRelaxed = !is_same_v<T, float>;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      BM, BN, dynamic_length_v<int>, false, TRANS_B, kRelaxed,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

  const int rem_m = min(BM, gm - local_row);
  const int rem_n = min(BN, int(p.n) - col);

  device T* Ag = a + uint64_t(start + local_row) * uint64_t(p.lda);
  device T* Bg = b + uint64_t(g) * p.b_group_stride +
                 (TRANS_B ? uint64_t(col) * uint64_t(p.ldb) : uint64_t(col));
  device T* Cg =
      c + uint64_t(start + local_row) * uint64_t(p.ldc) + uint64_t(col);

  tensor<device T, dextents<int32_t, 2>, tensor_inline> mat1(
      Ag, dextents<int32_t, 2>(int(p.k), rem_m),
      array<int32_t, 2>{1, int(p.lda)});
  tensor<device T, dextents<int32_t, 2>, tensor_inline> mat2(
      Bg,
      TRANS_B ? dextents<int32_t, 2>(int(p.k), rem_n)
              : dextents<int32_t, 2>(rem_n, int(p.k)),
      array<int32_t, 2>{1, int(p.ldb)});
  tensor<device T, dextents<int32_t, 2>, tensor_inline> output(
      Cg, dextents<int32_t, 2>(rem_n, rem_m),
      array<int32_t, 2>{1, int(p.ldc)});

  const bool inside = (rem_m == BM) && (rem_n == BN);
  if (inside) {
    if constexpr (!TRANS_B) {
      auto a_ = mat1.template slice<dynamic_extent, BM>(0, 0);
      auto b_ = mat2.template slice<BN, dynamic_extent>(0, 0);
      auto c_ = output.template slice<BN, BM>(0, 0);
      auto res = op.template get_destination_cooperative_tensor<
          decltype(a_), decltype(b_), float>();
      op.run(a_, b_, res);
      store_coop_tile_fast<T, decltype(a_), decltype(b_)>(op, res, c_);
    } else {
      auto a_ = mat1.template slice<dynamic_extent, BM>(0, 0);
      auto b_ = mat2.template slice<dynamic_extent, BN>(0, 0);
      auto c_ = output.template slice<BN, BM>(0, 0);
      auto res = op.template get_destination_cooperative_tensor<
          decltype(a_), decltype(b_), float>();
      op.run(a_, b_, res);
      store_coop_tile_fast<T, decltype(a_), decltype(b_)>(op, res, c_);
    }
  } else {
    auto res = op.template get_destination_cooperative_tensor<
        decltype(mat1), decltype(mat2), float>();
    op.run(mat1, mat2, res);
    store_coop_tile_fast<T, decltype(mat1), decltype(mat2)>(op, res, output);
  }
}

template <typename T, int BM, int BN, int NSG, bool TRANS_A>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]]
void grouped_mm_2d2d_mpp(
    device T* a [[buffer(0)]],
    device T* b [[buffer(1)]],
    device const int32_t* offs [[buffer(2)]],
    device T* c [[buffer(3)]],
    constant GroupedMMMPPParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const int g = int(tgid.z);
  const int m = int(p.total_m);
  const int n = int(p.n);
  const int row = int(tgid.y) * BM;
  const int col = int(tgid.x) * BN;
  if (g >= int(p.num_groups) || row >= m || col >= n) {
    return;
  }
  const int k_lim = int(p.k);
  const int k_start = (g == 0) ? 0 : min(max(offs[g - 1], 0), k_lim);
  const int k_end = min(max(offs[g], k_start), k_lim);
  const int gk = k_end - k_start;

  const int rem_m = min(BM, m - row);
  const int rem_n = min(BN, n - col);
  device T* Cg = c + (uint64_t(g) * uint64_t(m) + uint64_t(row)) * uint64_t(p.ldc) +
                 uint64_t(col);

  if (gk <= 0) {
    const int total = rem_m * rem_n;
    for (int idx = int(tid); idx < total; idx += NSG * 32) {
      const int r = idx / rem_n;
      const int c_i = idx - r * rem_n;
      Cg[uint64_t(r) * uint64_t(p.ldc) + uint64_t(c_i)] = T(0);
    }
    return;
  }

  constexpr bool kRelaxed = !is_same_v<T, float>;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      BM, BN, dynamic_length_v<int>, TRANS_A, false, kRelaxed,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

  device T* Ag = TRANS_A
      ? (a + uint64_t(k_start) * uint64_t(p.lda) + uint64_t(row))
      : (a + uint64_t(row) * uint64_t(p.lda) + uint64_t(k_start));
  device T* Bg = b + uint64_t(k_start) * uint64_t(p.ldb) + uint64_t(col);

  tensor<device T, dextents<int32_t, 2>, tensor_inline> mat1(
      Ag,
      TRANS_A ? dextents<int32_t, 2>(rem_m, gk)
              : dextents<int32_t, 2>(gk, rem_m),
      array<int32_t, 2>{1, int(p.lda)});
  tensor<device T, dextents<int32_t, 2>, tensor_inline> mat2(
      Bg, dextents<int32_t, 2>(rem_n, gk),
      array<int32_t, 2>{1, int(p.ldb)});
  tensor<device T, dextents<int32_t, 2>, tensor_inline> output(
      Cg, dextents<int32_t, 2>(rem_n, rem_m),
      array<int32_t, 2>{1, int(p.ldc)});

  const bool inside = (rem_m == BM) && (rem_n == BN);
  if (inside) {
    if constexpr (!TRANS_A) {
      auto a_ = mat1.template slice<dynamic_extent, BM>(0, 0);
      auto b_ = mat2.template slice<BN, dynamic_extent>(0, 0);
      auto c_ = output.template slice<BN, BM>(0, 0);
      auto res = op.template get_destination_cooperative_tensor<
          decltype(a_), decltype(b_), float>();
      op.run(a_, b_, res);
      store_coop_tile_fast<T, decltype(a_), decltype(b_)>(op, res, c_);
    } else {
      auto a_ = mat1.template slice<BM, dynamic_extent>(0, 0);
      auto b_ = mat2.template slice<BN, dynamic_extent>(0, 0);
      auto c_ = output.template slice<BN, BM>(0, 0);
      auto res = op.template get_destination_cooperative_tensor<
          decltype(a_), decltype(b_), float>();
      op.run(a_, b_, res);
      store_coop_tile_fast<T, decltype(a_), decltype(b_)>(op, res, c_);
    }
  } else {
    auto res = op.template get_destination_cooperative_tensor<
        decltype(mat1), decltype(mat2), float>();
    op.run(mat1, mat2, res);
    store_coop_tile_fast<T, decltype(mat1), decltype(mat2)>(op, res, output);
  }
}

template <typename T, int BM, int BN, int BK, int WM, int WN, bool TRANS_B>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]]
void grouped_mm_2d3d_nax_reg(
    device const T* a [[buffer(0)]],
    device const T* b [[buffer(1)]],
    device const int32_t* offs [[buffer(2)]],
    device T* c [[buffer(3)]],
    constant GroupedMMMPPParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int col = int(tgid.x) * BN;
  if (col >= int(p.n)) {
    return;
  }
  int g = 0;
  int start = 0;
  int gm = 0;
  int local_row = 0;
  if (!resolve_compact_group_row_tile<BM>(
          offs, int(tgid.y), int(p.num_groups), int(p.total_m), lane,
          g, start, gm, local_row)) {
    return;
  }

  constexpr int SM = BM / WM;
  constexpr int SN = BN / WN;
  constexpr int SK = 32;
  constexpr int TM = SM / 16;
  constexpr int TN = SN / 16;

  const int tm = SM * int(sgid / uint(WN));
  const int tn = SN * int(sgid % uint(WN));
  const int lda = int(p.lda);
  const int ldb = int(p.ldb);
  const int ldc = int(p.ldc);

  device const T* Ag =
      a + uint64_t(start + local_row + tm) * uint64_t(lda);
  device const T* Bg =
      b + uint64_t(g) * p.b_group_stride +
      (TRANS_B ? uint64_t(col + tn) * uint64_t(ldb) : uint64_t(col + tn));
  device T* Cg =
      c + uint64_t(start + local_row + tm) * uint64_t(ldc) + uint64_t(col + tn);

  const short2 sc = reg_nax_coord(lane);
  const bool tg_aligned_mn = (local_row + BM <= gm) && (col + BN <= int(p.n));

  if (tg_aligned_mn) {
    RegNaxTile<float, TM, TN> acc;
    reg_nax_gemm_loop<T, SM, SN, SK, BK, false, TRANS_B, true>(
        acc, Ag, Bg, lda, ldb, int(p.k), SM, SN, sc);
    reg_nax_store_tile<T, TM, TN, true>(acc, Cg, ldc, SM, SN, sc);
    return;
  }

  const int sgp_sm = min(SM, gm - (local_row + tm));
  const int sgp_sn = min(SN, int(p.n) - (col + tn));
  RegNaxTile<float, TM, TN> acc;
  reg_nax_gemm_loop<T, SM, SN, SK, BK, false, TRANS_B, false>(
      acc, Ag, Bg, lda, ldb, int(p.k), sgp_sm, sgp_sn, sc);
  if (sgp_sm == SM && sgp_sn == SN) {
    reg_nax_store_tile<T, TM, TN, true>(acc, Cg, ldc, SM, SN, sc);
  } else if (sgp_sm > 0 && sgp_sn > 0) {
    reg_nax_store_tile<T, TM, TN, false>(acc, Cg, ldc, sgp_sm, sgp_sn, sc);
  }
}

template <typename T, int BM, int BN, int BK, int WM, int WN, bool TRANS_A>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]]
void grouped_mm_2d2d_nax_reg(
    device const T* a [[buffer(0)]],
    device const T* b [[buffer(1)]],
    device const int32_t* offs [[buffer(2)]],
    device T* c [[buffer(3)]],
    constant GroupedMMMPPParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int g = int(tgid.z);
  const int m = int(p.total_m);
  const int n = int(p.n);
  const int row = int(tgid.y) * BM;
  const int col = int(tgid.x) * BN;
  if (g >= int(p.num_groups) || row >= m || col >= n) {
    return;
  }
  const int k_lim = int(p.k);
  const int k_start = (g == 0) ? 0 : min(max(offs[g - 1], 0), k_lim);
  const int k_end = min(max(offs[g], k_start), k_lim);
  const int gk = k_end - k_start;

  const int lda = int(p.lda);
  const int ldb = int(p.ldb);
  const int ldc = int(p.ldc);

  if (gk <= 0) {
    const int rem_m = min(BM, m - row);
    const int rem_n = min(BN, n - col);
    device T* C_tile =
        c + (uint64_t(g) * uint64_t(m) + uint64_t(row)) * uint64_t(ldc) +
        uint64_t(col);
    const int total = rem_m * rem_n;
    for (int idx = int(tid); idx < total; idx += WM * WN * 32) {
      const int r = idx / rem_n;
      const int c_i = idx - r * rem_n;
      C_tile[uint64_t(r) * uint64_t(ldc) + uint64_t(c_i)] = T(0);
    }
    return;
  }

  constexpr int SM = BM / WM;
  constexpr int SN = BN / WN;
  constexpr int SK = 32;
  constexpr int TM = SM / 16;
  constexpr int TN = SN / 16;

  const int tm = SM * int(sgid / uint(WN));
  const int tn = SN * int(sgid % uint(WN));

  device const T* Ag = TRANS_A
      ? (a + uint64_t(k_start) * uint64_t(lda) + uint64_t(row + tm))
      : (a + uint64_t(row + tm) * uint64_t(lda) + uint64_t(k_start));
  device const T* Bg =
      b + uint64_t(k_start) * uint64_t(ldb) + uint64_t(col + tn);
  device T* Cg =
      c + (uint64_t(g) * uint64_t(m) + uint64_t(row + tm)) * uint64_t(ldc) +
      uint64_t(col + tn);

  const short2 sc = reg_nax_coord(lane);
  const bool tg_aligned_mn = (row + BM <= m) && (col + BN <= n);

  if (tg_aligned_mn) {
    RegNaxTile<float, TM, TN> acc;
    reg_nax_gemm_loop<T, SM, SN, SK, BK, TRANS_A, false, true>(
        acc, Ag, Bg, lda, ldb, gk, SM, SN, sc);
    reg_nax_store_tile<T, TM, TN, true>(acc, Cg, ldc, SM, SN, sc);
    return;
  }

  const int sgp_sm = min(SM, m - (row + tm));
  const int sgp_sn = min(SN, n - (col + tn));
  RegNaxTile<float, TM, TN> acc;
  reg_nax_gemm_loop<T, SM, SN, SK, BK, TRANS_A, false, false>(
      acc, Ag, Bg, lda, ldb, gk, sgp_sm, sgp_sn, sc);
  if (sgp_sm == SM && sgp_sn == SN) {
    reg_nax_store_tile<T, TM, TN, true>(acc, Cg, ldc, SM, SN, sc);
  } else if (sgp_sm > 0 && sgp_sn > 0) {
    reg_nax_store_tile<T, TM, TN, false>(acc, Cg, ldc, sgp_sm, sgp_sn, sc);
  }
}

template <typename T, int BM, int BN, int BK, int WM, int WN, bool TRANS_B>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]]
void grouped_mm_2d3d_nax_reg_ak(
    device const T* a [[buffer(0)]],
    device const T* b [[buffer(1)]],
    device const int32_t* offs [[buffer(2)]],
    device T* c [[buffer(3)]],
    constant GroupedMMMPPParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int col = int(tgid.x) * BN;
  if (col >= int(p.n)) {
    return;
  }
  int g = 0;
  int start = 0;
  int gm = 0;
  int local_row = 0;
  if (!resolve_compact_group_row_tile<BM>(
          offs, int(tgid.y), int(p.num_groups), int(p.total_m), lane,
          g, start, gm, local_row)) {
    return;
  }

  constexpr int SM = BM / WM;
  constexpr int SN = BN / WN;
  constexpr int SK = 32;
  constexpr int TM = SM / 16;
  constexpr int TN = SN / 16;

  const int tm = SM * int(sgid / uint(WN));
  const int tn = SN * int(sgid % uint(WN));
  const int lda = int(p.lda);
  const int ldb = int(p.ldb);
  const int ldc = int(p.ldc);

  device const T* Ag =
      a + uint64_t(start + local_row + tm) * uint64_t(lda);
  device const T* Bg =
      b + uint64_t(g) * p.b_group_stride +
      (TRANS_B ? uint64_t(col + tn) * uint64_t(ldb) : uint64_t(col + tn));
  device T* Cg =
      c + uint64_t(start + local_row + tm) * uint64_t(ldc) + uint64_t(col + tn);

  const short2 sc = reg_nax_coord(lane);
  const bool tg_aligned_m = (local_row + BM <= gm);

  if (tg_aligned_m) {
    RegNaxTile<float, TM, TN> acc;
    reg_nax_gemm_loop_al<T, SM, SN, SK, BK, false, TRANS_B>(
        acc, Ag, Bg, lda, ldb, int(p.k), sc);
    reg_nax_store_tile_v4<T, TM, TN>(acc, Cg, ldc, sc);
    return;
  }

  const int sgp_sm = min(SM, gm - (local_row + tm));
  RegNaxTile<float, TM, TN> acc;
  reg_nax_gemm_loop_ak_m_ragged<T, SM, SN, SK, BK, TRANS_B>(
      acc, Ag, Bg, lda, ldb, int(p.k), sgp_sm, sc);
  if (sgp_sm == SM) {
    reg_nax_store_tile_v4<T, TM, TN>(acc, Cg, ldc, sc);
  } else if (sgp_sm > 0) {
    reg_nax_store_tile_rows_v4<T, TM, TN>(acc, Cg, ldc, sgp_sm, sc);
  }
}

template <typename T, int BM, int BN, int BK, int WM, int WN, bool TRANS_A>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]]
void grouped_mm_2d2d_nax_reg_am(
    device const T* a [[buffer(0)]],
    device const T* b [[buffer(1)]],
    device const int32_t* offs [[buffer(2)]],
    device T* c [[buffer(3)]],
    constant GroupedMMMPPParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int g = int(tgid.z);
  const int m = int(p.total_m);
  const int row = int(tgid.y) * BM;
  const int col = int(tgid.x) * BN;
  if (g >= int(p.num_groups)) {
    return;
  }
  const int k_lim = int(p.k);
  const int k_start = (g == 0) ? 0 : min(max(offs[g - 1], 0), k_lim);
  const int k_end = min(max(offs[g], k_start), k_lim);
  const int gk = k_end - k_start;

  const int lda = int(p.lda);
  const int ldb = int(p.ldb);
  const int ldc = int(p.ldc);

  if (gk <= 0) {
    device T* C_tile =
        c + (uint64_t(g) * uint64_t(m) + uint64_t(row)) * uint64_t(ldc) +
        uint64_t(col);
    const int total = BM * BN;
    for (int idx = int(tid); idx < total; idx += WM * WN * 32) {
      const int r = idx / BN;
      const int c_i = idx - r * BN;
      C_tile[uint64_t(r) * uint64_t(ldc) + uint64_t(c_i)] = T(0);
    }
    return;
  }

  constexpr int SM = BM / WM;
  constexpr int SN = BN / WN;
  constexpr int SK = 32;
  constexpr int TM = SM / 16;
  constexpr int TN = SN / 16;

  const int tm = SM * int(sgid / uint(WN));
  const int tn = SN * int(sgid % uint(WN));

  device const T* Ag = TRANS_A
      ? (a + uint64_t(k_start) * uint64_t(lda) + uint64_t(row + tm))
      : (a + uint64_t(row + tm) * uint64_t(lda) + uint64_t(k_start));
  device const T* Bg =
      b + uint64_t(k_start) * uint64_t(ldb) + uint64_t(col + tn);
  device T* Cg =
      c + (uint64_t(g) * uint64_t(m) + uint64_t(row + tm)) * uint64_t(ldc) +
      uint64_t(col + tn);

  const short2 sc = reg_nax_coord(lane);
  RegNaxTile<float, TM, TN> acc;
  reg_nax_gemm_loop_am_k_ragged<T, SM, SN, SK, BK, TRANS_A>(
      acc, Ag, Bg, lda, ldb, gk, sc);
  reg_nax_store_tile_v4<T, TM, TN>(acc, Cg, ldc, sc);
}

#define REGISTER_GROUPED_MM_2D3D(DT, BM, BN, NSG, TB, TAG)                     \
  template [[host_name("grouped_mm_2d3d_mpp_" #DT "_" #TAG "_" #BM "_" #BN     \
                       "_" #NSG)]]                                             \
  kernel void grouped_mm_2d3d_mpp<DT, BM, BN, NSG, TB>(                        \
      device DT * a [[buffer(0)]],                                             \
      device DT * b [[buffer(1)]],                                             \
      device const int32_t * offs [[buffer(2)]],                               \
      device DT * c [[buffer(3)]],                                             \
      constant GroupedMMMPPParams & p [[buffer(4)]],                           \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint lane [[thread_index_in_simdgroup]]);

#define REGISTER_GROUPED_MM_2D2D(DT, BM, BN, NSG, TA, TAG)                     \
  template [[host_name("grouped_mm_2d2d_mpp_" #DT "_" #TAG "_" #BM "_" #BN     \
                       "_" #NSG)]]                                             \
  kernel void grouped_mm_2d2d_mpp<DT, BM, BN, NSG, TA>(                        \
      device DT * a [[buffer(0)]],                                             \
      device DT * b [[buffer(1)]],                                             \
      device const int32_t * offs [[buffer(2)]],                               \
      device DT * c [[buffer(3)]],                                             \
      constant GroupedMMMPPParams & p [[buffer(4)]],                           \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]]);

#define REGISTER_GROUPED_MM_DTYPE(DT)                   \
  REGISTER_GROUPED_MM_2D3D(DT, 32,  32, 2, false, nn)   \
  REGISTER_GROUPED_MM_2D3D(DT, 32,  32, 2, true,  nt)   \
  REGISTER_GROUPED_MM_2D3D(DT, 32,  64, 2, false, nn)   \
  REGISTER_GROUPED_MM_2D3D(DT, 32,  64, 2, true,  nt)   \
  REGISTER_GROUPED_MM_2D3D(DT, 32,  64, 4, false, nn)   \
  REGISTER_GROUPED_MM_2D3D(DT, 32,  64, 4, true,  nt)   \
  REGISTER_GROUPED_MM_2D3D(DT, 64,  64, 4, false, nn)   \
  REGISTER_GROUPED_MM_2D3D(DT, 64,  64, 4, true,  nt)   \
  REGISTER_GROUPED_MM_2D3D(DT, 64, 128, 4, false, nn)   \
  REGISTER_GROUPED_MM_2D3D(DT, 64, 128, 4, true,  nt)   \
  REGISTER_GROUPED_MM_2D3D(DT, 64, 128, 8, false, nn)   \
  REGISTER_GROUPED_MM_2D3D(DT, 64, 128, 8, true,  nt)   \
  REGISTER_GROUPED_MM_2D2D(DT, 32,  32, 2, false, nn)   \
  REGISTER_GROUPED_MM_2D2D(DT, 32,  32, 2, true,  tn)   \
  REGISTER_GROUPED_MM_2D2D(DT, 32,  64, 4, false, nn)   \
  REGISTER_GROUPED_MM_2D2D(DT, 32,  64, 4, true,  tn)   \
  REGISTER_GROUPED_MM_2D2D(DT, 64,  64, 4, false, nn)   \
  REGISTER_GROUPED_MM_2D2D(DT, 64,  64, 4, true,  tn)   \
  REGISTER_GROUPED_MM_2D2D(DT, 64, 128, 4, false, nn)   \
  REGISTER_GROUPED_MM_2D2D(DT, 64, 128, 4, true,  tn)   \
  REGISTER_GROUPED_MM_2D2D(DT, 64, 128, 8, false, nn)   \
  REGISTER_GROUPED_MM_2D2D(DT, 64, 128, 8, true,  tn)

REGISTER_GROUPED_MM_DTYPE(float)
REGISTER_GROUPED_MM_DTYPE(half)
REGISTER_GROUPED_MM_DTYPE(bfloat)

#define REGISTER_GROUPED_2D3D_NAX(DT, DTAG, BM, BN, BK, WM, WN, TB, TTAG)      \
  template [[host_name("grouped_mm_2d3d_nax_reg_" DTAG "_" #TTAG "_" #BM "_"   \
                       #BN "_" #BK)]]                                          \
  kernel void grouped_mm_2d3d_nax_reg<DT, BM, BN, BK, WM, WN, TB>(             \
      device const DT * a [[buffer(0)]],                                       \
      device const DT * b [[buffer(1)]],                                       \
      device const int32_t * offs [[buffer(2)]],                               \
      device DT * c [[buffer(3)]],                                             \
      constant GroupedMMMPPParams & p [[buffer(4)]],                           \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint sgid [[simdgroup_index_in_threadgroup]],                            \
      uint lane [[thread_index_in_simdgroup]]);                                \
  template [[host_name("grouped_mm_2d3d_nax_reg_ak_" DTAG "_" #TTAG "_" #BM    \
                       "_" #BN "_" #BK)]]                                      \
  kernel void grouped_mm_2d3d_nax_reg_ak<DT, BM, BN, BK, WM, WN, TB>(          \
      device const DT * a [[buffer(0)]],                                       \
      device const DT * b [[buffer(1)]],                                       \
      device const int32_t * offs [[buffer(2)]],                               \
      device DT * c [[buffer(3)]],                                             \
      constant GroupedMMMPPParams & p [[buffer(4)]],                           \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint sgid [[simdgroup_index_in_threadgroup]],                            \
      uint lane [[thread_index_in_simdgroup]]);

#define REGISTER_GROUPED_2D2D_NAX(DT, DTAG, BM, BN, BK, WM, WN, TA, TTAG)      \
  template [[host_name("grouped_mm_2d2d_nax_reg_" DTAG "_" #TTAG "_" #BM "_"   \
                       #BN "_" #BK)]]                                          \
  kernel void grouped_mm_2d2d_nax_reg<DT, BM, BN, BK, WM, WN, TA>(             \
      device const DT * a [[buffer(0)]],                                       \
      device const DT * b [[buffer(1)]],                                       \
      device const int32_t * offs [[buffer(2)]],                               \
      device DT * c [[buffer(3)]],                                             \
      constant GroupedMMMPPParams & p [[buffer(4)]],                           \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint sgid [[simdgroup_index_in_threadgroup]],                            \
      uint lane [[thread_index_in_simdgroup]]);                                \
  template [[host_name("grouped_mm_2d2d_nax_reg_am_" DTAG "_" #TTAG "_" #BM    \
                       "_" #BN "_" #BK)]]                                      \
  kernel void grouped_mm_2d2d_nax_reg_am<DT, BM, BN, BK, WM, WN, TA>(          \
      device const DT * a [[buffer(0)]],                                       \
      device const DT * b [[buffer(1)]],                                       \
      device const int32_t * offs [[buffer(2)]],                               \
      device DT * c [[buffer(3)]],                                             \
      constant GroupedMMMPPParams & p [[buffer(4)]],                           \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint sgid [[simdgroup_index_in_threadgroup]],                            \
      uint lane [[thread_index_in_simdgroup]]);

#define REGISTER_GROUPED_NAX_DTYPE(DT, DTAG)                                   \
  REGISTER_GROUPED_2D3D_NAX(DT, DTAG, 16, 128, 128, 1, 4, false, nn)           \
  REGISTER_GROUPED_2D3D_NAX(DT, DTAG, 16, 128, 128, 1, 4, true,  nt)           \
  REGISTER_GROUPED_2D3D_NAX(DT, DTAG, 32, 128, 128, 1, 4, false, nn)           \
  REGISTER_GROUPED_2D3D_NAX(DT, DTAG, 32, 128, 128, 1, 4, true,  nt)           \
  REGISTER_GROUPED_2D3D_NAX(DT, DTAG, 64,  64,  64, 2, 2, false, nn)           \
  REGISTER_GROUPED_2D3D_NAX(DT, DTAG, 64,  64,  64, 2, 2, true,  nt)           \
  REGISTER_GROUPED_2D3D_NAX(DT, DTAG, 64,  64, 128, 2, 2, false, nn)           \
  REGISTER_GROUPED_2D3D_NAX(DT, DTAG, 64,  64, 128, 2, 2, true,  nt)           \
  REGISTER_GROUPED_2D3D_NAX(DT, DTAG, 64, 128,  64, 2, 4, false, nn)           \
  REGISTER_GROUPED_2D3D_NAX(DT, DTAG, 64, 128,  64, 2, 4, true,  nt)           \
  REGISTER_GROUPED_2D3D_NAX(DT, DTAG, 64, 128, 128, 2, 4, false, nn)           \
  REGISTER_GROUPED_2D3D_NAX(DT, DTAG, 64, 128, 128, 2, 4, true,  nt)           \
  REGISTER_GROUPED_2D3D_NAX(DT, DTAG, 64, 128, 256, 2, 4, false, nn)           \
  REGISTER_GROUPED_2D3D_NAX(DT, DTAG, 64, 128, 256, 2, 4, true,  nt)           \
  REGISTER_GROUPED_2D2D_NAX(DT, DTAG, 64,  64,  64, 2, 2, false, nn)           \
  REGISTER_GROUPED_2D2D_NAX(DT, DTAG, 64,  64,  64, 2, 2, true,  tn)           \
  REGISTER_GROUPED_2D2D_NAX(DT, DTAG, 64,  64, 128, 2, 2, false, nn)           \
  REGISTER_GROUPED_2D2D_NAX(DT, DTAG, 64,  64, 128, 2, 2, true,  tn)           \
  REGISTER_GROUPED_2D2D_NAX(DT, DTAG, 64, 128,  64, 2, 4, false, nn)           \
  REGISTER_GROUPED_2D2D_NAX(DT, DTAG, 64, 128,  64, 2, 4, true,  tn)           \
  REGISTER_GROUPED_2D2D_NAX(DT, DTAG, 64, 128, 128, 2, 4, false, nn)           \
  REGISTER_GROUPED_2D2D_NAX(DT, DTAG, 64, 128, 128, 2, 4, true,  tn)

REGISTER_GROUPED_NAX_DTYPE(float,  "tf32")
REGISTER_GROUPED_NAX_DTYPE(half,   "half")
REGISTER_GROUPED_NAX_DTYPE(bfloat, "bfloat")

// ---------------------------------------------------------------------------
// Cooperative-tensor convolution (conv2d).
// ---------------------------------------------------------------------------

struct ConvWeightPermuteParams {
  uint32_t output_channels;
  uint32_t input_channels_per_group;
  uint32_t kernel_height;
  uint32_t kernel_width;
  uint32_t output_channel_stride;
  uint32_t input_channel_stride;
  uint32_t height_stride;
  uint32_t width_stride;
};

struct Conv2DParams {
  int32_t N;
  int32_t C_in;
  int32_t C_out;
  int32_t H;
  int32_t W;
  int32_t outH;
  int32_t outW;
  int32_t kH;
  int32_t kW;
  int32_t sH;
  int32_t sW;
  int32_t padH;
  int32_t padW;
  int32_t dH;
  int32_t dW;
  int32_t C_in_per_group;
  int32_t C_out_per_group;
  bool has_bias;
};

// NCHW -> NHWC layout copy.
template <typename T>
kernel void nchw_to_nhwc(
    device const T* src [[buffer(0)]],
    device T* dst [[buffer(1)]],
    constant uint& channels [[buffer(2)]],
    constant uint& spatial [[buffer(3)]],
    uint3 tid [[thread_position_in_grid]]) {
  const uint n = tid.z;
  const uint c = tid.y;
  const uint s = tid.x;
  if (c >= channels || s >= spatial) {
    return;
  }
  const uint src_off = (n * channels + c) * spatial + s;
  const uint dst_off = (n * spatial + s) * channels + c;
  dst[dst_off] = src[src_off];
}

// OIHW -> HWIO weight copy.
template <typename T>
kernel void conv_weight_to_hwio(
    device const T* source [[buffer(0)]],
    device T* destination [[buffer(1)]],
    constant ConvWeightPermuteParams& params [[buffer(2)]],
    uint3 position [[thread_position_in_grid]]) {
  const int output_channel = int(position.x);
  const int input_channel = int(position.y);
  const int kernel_height_index = int(position.z);
  device const T* source_row =
      source +
      output_channel * int(params.output_channel_stride) +
      input_channel * int(params.input_channel_stride) +
      kernel_height_index * int(params.height_stride);
  device T* destination_row =
      destination +
      (kernel_height_index * int(params.kernel_width) *
           int(params.input_channels_per_group) +
       input_channel) *
          int(params.output_channels) +
      output_channel;
  for (uint kernel_width_index = 0;
       kernel_width_index < params.kernel_width; ++kernel_width_index) {
    destination_row[kernel_width_index *
                    int(params.input_channels_per_group) *
                    int(params.output_channels)] =
        source_row[kernel_width_index * int(params.width_stride)];
  }
}

template <int X, int Y, int Z>
struct StaticInt3 {
  static constexpr constant int x = X;
  static constexpr constant int y = Y;
  static constexpr constant int z = Z;
};

template <
    typename T,
    typename Block,
    int NSG,
    typename Kernel,
    typename Stride,
    typename Dilation,
    typename Source,
    bool RELAXED,
    bool HAS_BIAS>
kernel void conv2d_mpp(
    device T* act [[buffer(0)]],
    device T* wts [[buffer(1)]],
    device T* dst [[buffer(2)]],
    constant Conv2DParams& p [[buffer(3)]],
    device const T* bias [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  constexpr int BO = Block::x, BW = Block::y, BH = Block::z;
  constexpr int KW = Kernel::x, KH = Kernel::y;
  constexpr int SX = Stride::x, SY = Stride::y;
  constexpr int DX = Dilation::x, DY = Dilation::y;
  constexpr int SRCC = Source::x;
  const int h_tiles = p.outH / BH + (p.outH % BH != 0);
  const int o_tiles = p.C_out / BO + (p.C_out % BO != 0);
  const int o_off = int(tgid.x) % o_tiles * BO;
  const int o_end = p.C_out;
  const int wo_off = int(tgid.y) * BW;
  const int ho_off = (int(tgid.z) % h_tiles) * BH;
  const int nb = int(tgid.z) / h_tiles;

  tensor<device T, dextents<int32_t, 4>, tensor_inline> tWt(
      wts,
      dextents<int32_t, 4>(p.C_out, p.C_in, KW, KH));

  constexpr auto desc = convolution2d_descriptor(
      int4(BO, BW, BH, 1),
      int4(SRCC, 16384, 16384, 1),
      int2(KW, KH),
      convolution2d_activation_layout::nhwc,
      convolution2d_weights_layout::hwio,
      int2(SX, SY),
      int2(DX, DY),
      1,
      RELAXED,
      convolution2d_descriptor::mode::multiply_accumulate);
  convolution2d<desc, execution_simdgroups<NSG>> op;
  op.set_offsets(int2(
      wo_off * SX - p.padW + ((KW - 1) * DX + 1) / 2,
      ho_off * SY - p.padH + ((KH - 1) * DY + 1) / 2));

  const int64_t plane = (int64_t)p.H * p.W * p.C_in;
  device T* actn = act + (int64_t)nb * plane;
  tensor<device T, dextents<int32_t, 4>, tensor_inline> tA(
      actn,
      dextents<int32_t, 4>(p.C_in, p.W, p.H, 1),
      array<int32_t, 4>{1, p.C_in, p.C_in * p.W, p.C_in * p.W * p.H});
  auto mA = tA.slice(0, 0, 0, 0);
  auto mW = tWt.slice(o_off, 0, 0, 0);

  auto cT = op.template get_destination_cooperative_tensor<
      decltype(mA),
      decltype(mW),
      float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    cT[i] = 0.0f;
  }

  op.run(mA, mW, cT);

  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    auto idx = cT.get_multidimensional_index(i);
    const int o = o_off + int(idx[0]);
    const int x = wo_off + int(idx[1]);
    const int y = ho_off + int(idx[2]);
    if (o >= o_end || x >= p.outW || y >= p.outH) {
      continue;
    }
    float v = cT[i];
    if constexpr (HAS_BIAS) {
      v += float(bias[o]);
    }
    const int64_t di =
        ((((int64_t)nb * p.C_out + o) * p.outH + y) * p.outW + x);
    dst[di] = T(v);
  }
}

#define INSTANTIATE_CONV2D_MPP(                                            \
    DT, RELAXED, BO, BW, BH, NSG, KD, KH, KW, SX, SY, DX, DY, CNAME,        \
    SRCC, BNAME, HAS_BIAS)                                                  \
  template [[host_name("conv2d_mpp_" #DT "_b" #BO "_w" #BW "_h" #BH "_s"   \
                       #NSG "_k" #KH #KW "_s" #SX #SY "_d" #DX #DY         \
                       "_c" #CNAME "_" #BNAME)]]                           \
  kernel void conv2d_mpp<                                                   \
      DT,                                                                   \
      StaticInt3<BO, BW, BH>,                                               \
      NSG,                                                                  \
      StaticInt3<KW, KH, 1>,                                                \
      StaticInt3<SX, SY, 1>,                                                \
      StaticInt3<DX, DY, 1>,                                                \
      StaticInt3<SRCC, 16384, 16384>,                                        \
      RELAXED,                                                             \
      HAS_BIAS>(                                                            \
      device DT * act [[buffer(0)]],                                        \
      device DT * wts [[buffer(1)]],                                        \
      device DT * dst [[buffer(2)]],                                        \
      constant Conv2DParams & p [[buffer(3)]],                              \
      device const DT * bias [[buffer(4)]],                                 \
      uint3 tgid [[threadgroup_position_in_grid]]);

#define INSTANTIATE_CONV2D_MPP_DTYPES(                                     \
    BO, BW, BH, NSG, KH, KW, SX, SY, DX, DY, CNAME, SRCC, BNAME, HAS_BIAS) \
  INSTANTIATE_CONV2D_MPP(                                                  \
      float, false, BO, BW, BH, NSG, 1, KH, KW, SX, SY, DX, DY, CNAME,      \
      SRCC, BNAME, HAS_BIAS)                                                \
  INSTANTIATE_CONV2D_MPP(                                                  \
      half, true, BO, BW, BH, NSG, 1, KH, KW, SX, SY, DX, DY, CNAME,        \
      SRCC, BNAME, HAS_BIAS)                                                \
  INSTANTIATE_CONV2D_MPP(                                                  \
      bfloat, true, BO, BW, BH, NSG, 1, KH, KW, SX, SY, DX, DY, CNAME,      \
      SRCC, BNAME, HAS_BIAS);

#define INSTANTIATE_CONV2D_MPP_KERNEL(KH, KW, CNAME, SRCC)                 \
  INSTANTIATE_CONV2D_MPP_DTYPES(                                           \
      32, 8, 8, 2, KH, KW, 1, 1, 1, 1, CNAME, SRCC, bias, true)           \
  INSTANTIATE_CONV2D_MPP_DTYPES(                                           \
      32, 8, 8, 2, KH, KW, 1, 1, 1, 1, CNAME, SRCC, nobias, false);

INSTANTIATE_CONV2D_MPP_KERNEL(1, 1, c1, 1)
INSTANTIATE_CONV2D_MPP_KERNEL(1, 1, c3, 3)
INSTANTIATE_CONV2D_MPP_KERNEL(1, 1, c16, 16)
INSTANTIATE_CONV2D_MPP_KERNEL(1, 1, c32, 32)
INSTANTIATE_CONV2D_MPP_KERNEL(1, 1, c64, 64)
INSTANTIATE_CONV2D_MPP_KERNEL(2, 2, c1, 1)
INSTANTIATE_CONV2D_MPP_KERNEL(2, 2, c3, 3)
INSTANTIATE_CONV2D_MPP_KERNEL(2, 2, c16, 16)
INSTANTIATE_CONV2D_MPP_KERNEL(2, 2, c32, 32)
INSTANTIATE_CONV2D_MPP_KERNEL(2, 2, c64, 64)
INSTANTIATE_CONV2D_MPP_KERNEL(3, 3, c1, 1)
INSTANTIATE_CONV2D_MPP_KERNEL(3, 3, c3, 3)
INSTANTIATE_CONV2D_MPP_KERNEL(3, 3, c16, 16)
INSTANTIATE_CONV2D_MPP_KERNEL(3, 3, c32, 32)
INSTANTIATE_CONV2D_MPP_KERNEL(3, 3, c64, 64)

#define REGISTER_CONV_WEIGHT_TO_HWIO(DT)                                   \
  template [[host_name("conv_weight_to_hwio_" #DT)]] kernel void           \
  conv_weight_to_hwio<DT>(                                                 \
      device const DT * source [[buffer(0)]],                               \
      device DT * destination [[buffer(1)]],                                \
      constant ConvWeightPermuteParams & params [[buffer(2)]],              \
      uint3 position [[thread_position_in_grid]]);

#define REGISTER_NCHW_TO_NHWC(DT)                                          \
  template [[host_name("nchw_to_nhwc_" #DT)]] kernel void                   \
  nchw_to_nhwc<DT>(                                                         \
      device const DT * src [[buffer(0)]],                                  \
      device DT * dst [[buffer(1)]],                                        \
      constant uint & channels [[buffer(2)]],                               \
      constant uint & spatial [[buffer(3)]],                                \
      uint3 tid [[thread_position_in_grid]]);

REGISTER_CONV_WEIGHT_TO_HWIO(float)
REGISTER_CONV_WEIGHT_TO_HWIO(half)
REGISTER_CONV_WEIGHT_TO_HWIO(bfloat)
REGISTER_NCHW_TO_NHWC(float)
REGISTER_NCHW_TO_NHWC(half)
REGISTER_NCHW_TO_NHWC(bfloat)

#endif // __METAL_VERSION__ >= 400 && MPP header present
