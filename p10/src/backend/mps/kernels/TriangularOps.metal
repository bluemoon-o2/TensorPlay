#include <metal_atomic>
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ triu/tril ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
template <bool upper>
inline bool triul_mask(int row, int col, int k);
template <>
inline bool triul_mask<true>(int row, int col, int k) {
  return col - row >= k;
}
template <>
inline bool triul_mask<false>(int row, int col, int k) {
  return col - row <= k;
}

template <typename IndexType>
inline IndexType compute_offs(
    constant IndexType* strides,
    constant uint* sizes,
    uint3 pos,
    int ndim) {
  auto offs = pos.x * strides[0] + pos.y * strides[1];
  if (ndim < 4) {
    return ndim == 3 ? offs + pos.z * strides[2] : offs;
  }
  auto idx = pos.z;
  for (int i = 2; i < ndim; ++i) {
    offs += strides[i] * (idx % sizes[i]);
    idx /= sizes[i];
  }
  return offs;
}

template <typename T, typename IndexType, bool upper>
kernel void triul_inplace(
    device T* self,
    constant IndexType* strides,
    constant uint* sizes,
    constant int2& k_ndim,
    uint3 pos [[thread_position_in_grid]]) {
  if (triul_mask<upper>(pos.y, pos.x, k_ndim.x)) {
    return;
  }
  auto offs = compute_offs(strides, sizes, pos, k_ndim.y);
  self[offs] = 0;
}

template <typename T, typename IndexType, bool upper>
kernel void triul(
    device T* out,
    device T* inp,
    constant IndexType* out_strides,
    constant IndexType* inp_strides,
    constant uint* sizes,
    constant int2& k_ndim,
    uint3 pos [[thread_position_in_grid]]) {
  auto out_offs = compute_offs(out_strides, sizes, pos, k_ndim.y);
  if (!triul_mask<upper>(pos.y, pos.x, k_ndim.x)) {
    out[out_offs] = 0;
    return;
  }
  auto inp_offs = compute_offs(inp_strides, sizes, pos, k_ndim.y);
  out[out_offs] = inp[inp_offs];
}

// The dense two-dimensional form: one thread covers four consecutive columns of
// one row, so an access is one 16-byte vector instead of one element. A vector
// entirely on the masked side is written without reading the operand, and one
// entirely on the kept side is copied whole, which leaves the per-element path
// only the vector that straddles the diagonal.
template <bool upper>
kernel void triul_dense_vec4(device float4* out [[buffer(0)]],
                             const device float4* src [[buffer(1)]],
                             constant uint& nvec [[buffer(2)]],
                             constant int& k [[buffer(3)]],
                             uint2 pos [[thread_position_in_grid]]) {
  const int first = static_cast<int>(pos.x * 4) -
                    static_cast<int>(pos.y) - k;
  const uint index = pos.y * nvec + pos.x;
  const float4 zero = float4(0.0f);
  if (upper) {
    if (first >= 0) {
      out[index] = src[index];
      return;
    }
    if (first + 3 < 0) {
      out[index] = zero;
      return;
    }
    const float4 value = src[index];
    out[index] = float4(first >= 0 ? value.x : 0.0f,
                        first + 1 >= 0 ? value.y : 0.0f,
                        first + 2 >= 0 ? value.z : 0.0f,
                        first + 3 >= 0 ? value.w : 0.0f);
    return;
  }
  if (first + 3 <= 0) {
    out[index] = src[index];
    return;
  }
  if (first > 0) {
    out[index] = zero;
    return;
  }
  const float4 value = src[index];
  out[index] = float4(first <= 0 ? value.x : 0.0f,
                      first + 1 <= 0 ? value.y : 0.0f,
                      first + 2 <= 0 ? value.z : 0.0f,
                      first + 3 <= 0 ? value.w : 0.0f);
}

#define INSTANTIATE_TRIUL_VEC(DTYPE, HOST_NAME, UPPER)                     \
  template [[host_name(#HOST_NAME "_dense_vec4_" #DTYPE)]] kernel void    \
  triul_dense_vec4<UPPER>(device float4 * out, const device float4 * src, \
                          constant uint & nvec, constant int & k,         \
                          uint2 pos [[thread_position_in_grid]])

INSTANTIATE_TRIUL_VEC(float, triu, true);
INSTANTIATE_TRIUL_VEC(float, tril, false);

#define INSTANTIATE_TRIUL_KERNELS(DTYPE, IDX_TYPE)                         \
  template [[host_name("triu_inplace_" #IDX_TYPE "_" #DTYPE)]] kernel void \
  triul_inplace<DTYPE, IDX_TYPE, true>(                                    \
      device DTYPE * self,                                                 \
      constant IDX_TYPE * strides,                                         \
      constant uint * sizes,                                               \
      constant int2 & k_ndim,                                              \
      uint3 pos [[thread_position_in_grid]]);                              \
  template [[host_name("tril_inplace_" #IDX_TYPE "_" #DTYPE)]] kernel void \
  triul_inplace<DTYPE, IDX_TYPE, false>(                                   \
      device DTYPE * self,                                                 \
      constant IDX_TYPE * strides,                                         \
      constant uint * sizes,                                               \
      constant int2 & k_ndim,                                              \
      uint3 pos [[thread_position_in_grid]]);                              \
  template [[host_name("triu_" #IDX_TYPE "_" #DTYPE)]] kernel void         \
  triul<DTYPE, IDX_TYPE, true>(                                            \
      device DTYPE * out,                                                  \
      device DTYPE * inp,                                                  \
      constant IDX_TYPE * out_strides,                                     \
      constant IDX_TYPE * inp_strides,                                     \
      constant uint * sizes,                                               \
      constant int2 & k_ndim,                                              \
      uint3 pos [[thread_position_in_grid]]);                              \
  template [[host_name("tril_" #IDX_TYPE "_" #DTYPE)]] kernel void         \
  triul<DTYPE, IDX_TYPE, false>(                                           \
      device DTYPE * out,                                                  \
      device DTYPE * inp,                                                  \
      constant IDX_TYPE * out_strides,                                     \
      constant IDX_TYPE * inp_strides,                                     \
      constant uint * sizes,                                               \
      constant int2 & k_ndim,                                              \
      uint3 pos [[thread_position_in_grid]])

INSTANTIATE_TRIUL_KERNELS(float, int);
INSTANTIATE_TRIUL_KERNELS(half, int);
INSTANTIATE_TRIUL_KERNELS(bfloat, int);

INSTANTIATE_TRIUL_KERNELS(float2, int);
INSTANTIATE_TRIUL_KERNELS(half2, int);

INSTANTIATE_TRIUL_KERNELS(long, int);
INSTANTIATE_TRIUL_KERNELS(int, int);
INSTANTIATE_TRIUL_KERNELS(short, int);
INSTANTIATE_TRIUL_KERNELS(char, int);
INSTANTIATE_TRIUL_KERNELS(uchar, int);
INSTANTIATE_TRIUL_KERNELS(bool, int);

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ triangle ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// To find the max integer that does not exceed the root of an int64_t variable,
// we could use a loop to test one bit at a time, which takes up to 31
// iterations. This would give the accurate result, but is relatively slow and
// is an overkill for most cases where double's precision suffice.
//
// If we directly use sqrt to calculate the root, the conversion from int64_t
// to double would lose 11 bits precision.
//
// The following solution uses sqrt directly for most cases, and would only
// special handle it if there is indeed precision loss.
inline int64_t resolve_root_int(
    int64_t b,
    int64_t cX4,
    int64_t x,
    int32_t sign) {
  int64_t bXb_cX4 = b * b - cX4;
  // precision loss could occur here when casting int64_t (63 bits
  // precision) to float (23 bits precision)
  float sr = sqrt((float)bXb_cX4);
  int64_t res = floor((-b + sign * sr) / 2);

  // have to cast double to int64_t, otherwise it would only compare up to the
  // precision of a double variable, ignoring the precision loss
  if (bXb_cX4 != (int64_t)(sr * sr)) {
    // handle precision loss by using binary search
    int64_t llsr = floor(sr);
    // Use the following math to reduce search space.
    // Suppose z is the accurate result of sqrt(bXb_cX4) without precision loss
    // let d = abs(bXb_cX4 - llsr * llsr), then we have:
    // z = sqrt(bXb_cX4) <= sqrt(llsr * llsr + d) <= llsr + sqrt(d)
    // z = sqrt(bXb_cX4) >= sqrt(llsr * llsr - d) >= llsr - sqrt(d)
    // Hence, it is sufficient to search range [llsr - sqrt(d), llsr + sqrt(d)).
    // And the true value of row would also be with in range,
    //            [res - sqrt(d), res + sqrt(d) + 1)
    // as the denominator would only reduce the precision penalty.
    int64_t diff = ceil(sqrt(abs((float)(bXb_cX4 - llsr * llsr))));
    // l never exceeds (could equal to) the target row index
    auto l = res > diff ? res - diff : 0;
    // r is always larger than the target row index
    auto r = res + diff + 1;

    // binary search for the correct answer
    x <<= 1; // the loop always compares with 2x, so do it once here
    while (l + 1 < r) {
      auto m = (l + r) >> 1;
      // for tril:
      //    b = 2f - 1, sign = 1, hence (2f + m - 1) * m / 2
      // for triu:
      //    b = -2f - 1, sign = -1, hence (2f - m + 1) * m / 2
      if (sign * (b + m) * m > x) {
        r = m;
      } else {
        l = m;
      }
    }
    res = l;
  }

  return res;
}

// f: the number of elements in the first row of the trapezoid.
// x: the index of the target coordinates ordered by row and then column.
//
// View the tril as a top trapezoid stacked on a bottom rectangle. Assume x
// corresponds to the coordinate (row, col) in the trapezoid, where the row and
// the col both start from 0, then we have:
//
//                   (f + f + row - 1) * row / 2 <= x                       [1]
//                 (f + f + row) * (row + 1) / 2  > x                       [2]
//
// Therefore, row is the maximum integer satisfying the following inequality:
//
//                       (row + 2f - 1)row <= 2x
//                  row^2 + (2f-1)row - 2x <= 0.                            [3]
//
// Based on inequality [3], we have the following coefficients for formula of
// root:
//                               a = 1
//                               b = 2f - 1
//                               c = -2x
// There are two roots, and we should use the largest integer that does not
// exceed the root on the right. Intuitively, it is because:
//  i)  the valid solution range of row is between two roots, as it is <= 0;
//  ii) as we count in more rows, the total # of elements should always
//      increase, hence so does the left-hand side row^2 + (2f-1)row - 2x.
//      Therefore, the valid range of row lies in between the nadir point and
//      the larger root on the right.
// Full proof can be derived from inequality [2]. So, we calculate the result
// coordinate as:
//
//                   row = floor((-b + sqrt(b^2 - 4c)) / 2)
//                   col = x - (f + f + row - 1) * row / 2
inline void get_coordinate_in_tril_trapezoid(
    int64_t f,
    int64_t x,
    thread int64_t& row,
    thread int64_t& col) {
  f <<= 1; // all statements use 2f, so only calculate it once here.
  auto b = f - 1;
  auto cX4 = -(x << 3); // 4 * c = 4 * (-2x) = -8x;
  row = resolve_root_int(b, cX4, x, 1);
  col = x - ((f + row - 1) * row >> 1);
}

// f: the number of elements in the first row of the bottom trapezoid.
// x: the index of the target coordinates ordered by row and then column.
//
// View the triu as a top rectangle stacked on a bottom trapezoid, where the
// trapezoid is upside down. Assume x corresponds to the coordinate (row, col)
// in the bottom trapezoid, where the row and the col start from 0, then we
// have:
//
//                   (f + f - row + 1) * row / 2 <= x                       [1]
//                 (f + f - row) * (row + 1) / 2  > x                       [2]
//
// Therefore, row is the maximum integer satisfying the following inequality:
//
//                       (-row + 2f + 1)row <= 2x
//                   row^2 - (2f+1)row + 2x >= 0.                           [3]
//
// Based on inequality [3], we have the following coefficients for formula of
// root:
//                               a = 1
//                               b = -1 - 2f
//                               c = 2x
// There are two roots, and we should use the largest integer that does not
// exceed the root on the left. Intuitively, it is because:
//  i)  the valid solution range of row is outside of the two roots, as it is <
//      > 0;
//  ii) as we count in more rows, the total # of elements should always
//      increase, hence so does the left-hand side row^2 - (2f+1)row + 2x.
//      Therefore, the valid range of row lies to the left of the smaller root
//      on the left.
// Full proof can be derived from inequality [2]. So, we calculate the result
// coordinate as:
//
//                   row = floor((-b - sqrt(b^2 - 4c)) / 2)
//                   col = x - (f + f - row + 1) * row / 2
inline void get_coordinate_in_triu_trapezoid(
    int64_t f,
    int64_t x,
    thread int64_t& row,
    thread int64_t& col) {
  f <<= 1; // all statements use 2f, so only calculate it once here.
  auto b = -1 - f;
  auto cX4 = x << 3; // 4 * c = 4 * (2x) = 8x;
  row = resolve_root_int(b, cX4, x, -1);
  col = x - ((f - row + 1) * row >> 1) + row;
}

template <typename scalar_t>
kernel void tril_indices(
    device scalar_t* tensor,
    constant int64_t& row_offset,
    constant int64_t& m_first_row,
    constant int64_t& col,
    constant int64_t& trapezoid_size,
    constant int64_t& tril_size,
    uint linear_index [[thread_position_in_grid]]) {
  int64_t r, c;
  if (linear_index < trapezoid_size) {
    // the coordinate is within the top trapezoid
    get_coordinate_in_tril_trapezoid(m_first_row, linear_index, r, c);
  } else {
    // the coordinate falls in the bottom rectangle
    auto surplus = linear_index - trapezoid_size;
    // add the height of trapezoid: m_last_row (col) - m_first_row + 1
    r = surplus / col + col - m_first_row + 1;
    c = surplus % col;
  }
  r += row_offset;

  tensor[linear_index] = r;
  tensor[linear_index + tril_size] = c;
}

template <typename scalar_t>
kernel void triu_indices(
    device scalar_t* tensor,
    constant int64_t& col_offset,
    constant int64_t& m_first_row,
    constant int64_t& col,
    constant int64_t& rectangle_size,
    constant int64_t& triu_size,
    uint linear_index [[thread_position_in_grid]]) {
  int64_t r, c;
  if (linear_index < rectangle_size) {
    // the coordinate is within the top rectangle
    r = linear_index / col;
    c = linear_index % col;
  } else {
    // the coordinate falls in the bottom trapezoid
    get_coordinate_in_triu_trapezoid(
        m_first_row, linear_index - rectangle_size, r, c);
    r += rectangle_size / col;
  }

  c += col_offset;
  tensor[linear_index] = r;
  tensor[linear_index + triu_size] = c;
}

#define INSTANTIATE_TRI_INDICES(NAME, DTYPE)                   \
  template [[host_name(#NAME "_indices_" #DTYPE)]] kernel void \
      NAME##_indices<DTYPE>(                                   \
          device DTYPE * tensor,                               \
          constant int64_t& col_offset,                        \
          constant int64_t& m_first_row,                       \
          constant int64_t& col,                               \
          constant int64_t& rectangle_size,                    \
          constant int64_t& triu_size,                         \
          uint linear_index [[thread_position_in_grid]])

INSTANTIATE_TRI_INDICES(triu, long);
INSTANTIATE_TRI_INDICES(triu, int);
INSTANTIATE_TRI_INDICES(tril, long);
INSTANTIATE_TRI_INDICES(tril, int);

// ============================================================================
// GatedDeltaNet (GDN) kernels
// ============================================================================

kernel void gdn_chunk_decay_fwd(
    device const float* g [[buffer(0)]],
    device float* decay [[buffer(1)]],
    constant uint& num_mats [[buffer(2)]],
    constant uint& C [[buffer(3)]],
    uint n [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]]) {
  if (n >= num_mats) {
    return;
  }
  threadgroup float sg[128];
  device const float* g_row = g + ulong(n) * ulong(C);
  for (uint i = tid; i < C; i += tptg) {
    sg[i] = g_row[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float* out = decay + ulong(n) * ulong(C) * ulong(C);
  const uint total = C * C;
  for (uint idx = tid; idx < total; idx += tptg) {
    const uint i = idx / C;
    const uint j = idx - i * C;
    if (j <= i) {
      const float diff = sg[i] - sg[j];
      out[idx] = ::metal::precise::exp(diff < 0.0f ? diff : 0.0f);
    } else {
      out[idx] = 0.0f;
    }
  }
}

kernel void gdn_chunk_decay_bwd(
    device const float* grad_decay [[buffer(0)]],
    device const float* decay [[buffer(1)]],
    device const float* g [[buffer(2)]],
    device float* grad_g [[buffer(3)]],
    constant uint& num_mats [[buffer(4)]],
    constant uint& C [[buffer(5)]],
    uint n [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  if (n >= num_mats) {
    return;
  }
  threadgroup float sg[128];
  device const float* g_row = g + ulong(n) * ulong(C);
  if (tid < C) {
    sg[tid] = g_row[tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid >= C) {
    return;
  }

  const float gt = sg[tid];
  const ulong mat_off = ulong(n) * ulong(C) * ulong(C);
  device const float* gd = grad_decay + mat_off;
  device const float* d = decay + mat_off;

  float row_sum = 0.0f;
  const uint row_base = tid * C;
  for (uint j = 0; j < tid; ++j) {
    if (gt <= sg[j]) {
      row_sum = ::metal::fma(gd[row_base + j], d[row_base + j], row_sum);
    }
  }
  float col_sum = 0.0f;
  for (uint r = tid + 1; r < C; ++r) {
    if (sg[r] <= gt) {
      const uint off = r * C + tid;
      col_sum = ::metal::fma(gd[off], d[off], col_sum);
    }
  }
  grad_g[ulong(n) * ulong(C) + tid] = row_sum - col_sum;
}

kernel void gdn_unit_lower_tri_inv_fwd(
    device const float* in_ptr [[buffer(0)]],
    device float* out_ptr [[buffer(1)]],
    constant uint& num_mats [[buffer(2)]],
    constant uint& C [[buffer(3)]],
    uint n [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  if (n >= num_mats) {
    return;
  }
  // +1 column padding avoids bank conflicts in 32-bank threadgroup memory.
  threadgroup float s[64][65];
  const ulong mat_off = ulong(n) * ulong(C) * ulong(C);
  device const float* in_m = in_ptr + mat_off;
  device float* out_m = out_ptr + mat_off;

  for (uint r = 0; r < C; ++r) {
    if (tid < C) {
      s[r][tid] = (tid < r) ? in_m[r * C + tid] : (tid == r ? 1.0f : 0.0f);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = 1; r < C; ++r) {
    float acc = 0.0f;
    if (tid < r) {
      for (uint k = tid; k < r; ++k) {
        acc = ::metal::fma(s[r][k], s[k][tid], acc);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < r) {
      s[r][tid] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint r = 0; r < C; ++r) {
    if (tid < C) {
      out_m[r * C + tid] = s[r][tid];
    }
  }
}

kernel void gdn_mask_strict_lower_inplace(
    device float* mat [[buffer(0)]],
    constant uint& num_mats [[buffer(1)]],
    constant uint& C [[buffer(2)]],
    uint n [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]]) {
  if (n >= num_mats) {
    return;
  }
  device float* m = mat + ulong(n) * ulong(C) * ulong(C);
  const uint total = C * C;
  for (uint idx = tid; idx < total; idx += tptg) {
    const uint r = idx / C;
    const uint c = idx - r * C;
    if (c >= r) {
      m[idx] = 0.0f;
    }
  }
}

struct GdnStateParams {
  uint BH;
  uint num_chunks;
  uint chunk_idx;
  uint state_elems;
};

kernel void gdn_state_scale(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float* last_exp [[buffer(2)]],
    constant GdnStateParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
  const ulong total = ulong(p.BH) * ulong(p.state_elems);
  if (ulong(idx) >= total) {
    return;
  }
  const uint bh = idx / p.state_elems;
  const float s = last_exp[ulong(bh) * ulong(p.num_chunks) + p.chunk_idx];
  dst[idx] = src[idx] * s;
}

kernel void gdn_state_dot(
    device const float* d_state [[buffer(0)]],
    device const float* state_c [[buffer(1)]],
    device float* grad_last_exp [[buffer(2)]],
    constant GdnStateParams& p [[buffer(3)]],
    uint bh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  if (bh >= p.BH) {
    return;
  }
  const ulong base = ulong(bh) * ulong(p.state_elems);
  device const float* ds = d_state + base;
  device const float* sc = state_c + base;
  float sum = 0.0f;
  for (uint i = tid; i < p.state_elems; i += tptg) {
    sum = ::metal::fma(ds[i], sc[i], sum);
  }
  sum = simd_sum(sum);
  threadgroup float smem[32];
  if (sgroup == 0) {
    smem[lane] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    smem[sgroup] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgroup == 0) {
    const float total = simd_sum(smem[lane]);
    if (lane == 0) {
      grad_last_exp[ulong(bh) * ulong(p.num_chunks) + p.chunk_idx] = total;
    }
  }
}

// ============================================================================
// Transformer Fused Ops: RoPE (interleaved + NeoX) & SwiGLU / silu_and_mul
// ============================================================================

struct RopeInterleavedParams {
  uint query_pairs;
  uint key_pairs;
  uint half_dim;
  uint tokens;
  uint query_heads;
  uint key_heads;
  uint table_rows;
  uint position_offset;
  ulong q_batch_stride;
  ulong q_head_stride;
  ulong q_token_stride;
  ulong qo_batch_stride;
  ulong qo_head_stride;
  ulong qo_token_stride;
  ulong k_batch_stride;
  ulong k_head_stride;
  ulong k_token_stride;
  ulong ko_batch_stride;
  ulong ko_head_stride;
  ulong ko_token_stride;
};

template <typename T, typename C>
kernel void fused_rope_interleaved(
    device const T* query [[buffer(0)]],
    device T* query_out [[buffer(1)]],
    device const T* key [[buffer(2)]],
    device T* key_out [[buffer(3)]],
    device const C* cos_tbl [[buffer(4)]],
    device const C* sin_tbl [[buffer(5)]],
    constant RopeInterleavedParams& p [[buffer(6)]],
    uint pair [[thread_position_in_grid]]) {
  const uint total_pairs = p.query_pairs + p.key_pairs;
  if (pair >= total_pairs) {
    return;
  }
  const bool is_key = pair >= p.query_pairs;
  const uint local_pair = is_key ? (pair - p.query_pairs) : pair;
  const uint row = local_pair / p.half_dim;
  const uint pair_in_row = local_pair - row * p.half_dim;
  const uint token = row % p.tokens;
  const uint outer = row / p.tokens;
  const uint heads = is_key ? p.key_heads : p.query_heads;
  const uint batch = outer / heads;
  const uint head = outer - batch * heads;

  const ulong in_off = is_key
      ? (ulong(batch) * p.k_batch_stride + ulong(head) * p.k_head_stride +
         ulong(token) * p.k_token_stride + ulong(2 * pair_in_row))
      : (ulong(batch) * p.q_batch_stride + ulong(head) * p.q_head_stride +
         ulong(token) * p.q_token_stride + ulong(2 * pair_in_row));
  const ulong out_off = is_key
      ? (ulong(batch) * p.ko_batch_stride + ulong(head) * p.ko_head_stride +
         ulong(token) * p.ko_token_stride + ulong(2 * pair_in_row))
      : (ulong(batch) * p.qo_batch_stride + ulong(head) * p.qo_head_stride +
         ulong(token) * p.qo_token_stride + ulong(2 * pair_in_row));

  const ulong tbl_row = (p.table_rows == 1) ? 0ul : ulong(p.position_offset + token);
  const ulong tbl_off = tbl_row * ulong(p.half_dim) + ulong(pair_in_row);

  device const T* src = is_key ? key : query;
  device T* dst = is_key ? key_out : query_out;
  const float x0 = static_cast<float>(src[in_off]);
  const float x1 = static_cast<float>(src[in_off + 1]);
  const float c = static_cast<float>(cos_tbl[tbl_off]);
  const float s = static_cast<float>(sin_tbl[tbl_off]);
  dst[out_off] = static_cast<T>(x0 * c - x1 * s);
  dst[out_off + 1] = static_cast<T>(x0 * s + x1 * c);
}

struct RopeNeoxParams {
  uint pairs;
  uint half_dim;
  uint tokens;
  uint heads;
  uint negate_sin;
  uint pad;
  ulong in_batch_stride;
  ulong in_head_stride;
  ulong in_token_stride;
  ulong out_batch_stride;
  ulong out_head_stride;
  ulong out_token_stride;
  ulong tbl_batch_stride;
  ulong tbl_token_stride;
};

template <typename T, typename C>
kernel void fused_rope_neox_kernel(
    device const T* input [[buffer(0)]],
    device T* output [[buffer(1)]],
    device const C* cos_tbl [[buffer(2)]],
    device const C* sin_tbl [[buffer(3)]],
    constant RopeNeoxParams& p [[buffer(4)]],
    uint pair [[thread_position_in_grid]]) {
  if (pair >= p.pairs) {
    return;
  }
  const uint row = pair / p.half_dim;
  const uint pair_in_row = pair - row * p.half_dim;
  const uint token = row % p.tokens;
  const uint outer = row / p.tokens;
  const uint head = outer % p.heads;
  const uint batch = outer / p.heads;

  const ulong in_off = ulong(batch) * p.in_batch_stride +
                       ulong(head) * p.in_head_stride +
                       ulong(token) * p.in_token_stride + ulong(pair_in_row);
  const ulong out_off = ulong(batch) * p.out_batch_stride +
                        ulong(head) * p.out_head_stride +
                        ulong(token) * p.out_token_stride + ulong(pair_in_row);
  const ulong tbl_off = ulong(batch) * p.tbl_batch_stride +
                        ulong(token) * p.tbl_token_stride + ulong(pair_in_row);

  const float x0 = static_cast<float>(input[in_off]);
  const float x1 = static_cast<float>(input[in_off + p.half_dim]);
  const float c = static_cast<float>(cos_tbl[tbl_off]);
  const float s = static_cast<float>(sin_tbl[tbl_off]);
  const float sn = p.negate_sin ? -s : s;
  output[out_off] = static_cast<T>(x0 * c - x1 * sn);
  output[out_off + p.half_dim] = static_cast<T>(x1 * c + x0 * sn);
}

struct RopeNeoxQKParams {
  uint q_pairs;
  uint k_pairs;
  uint half_dim;
  uint tokens;
  uint q_heads;
  uint k_heads;
  uint negate_sin;
  uint pad;
  ulong q_batch_stride;
  ulong q_head_stride;
  ulong q_token_stride;
  ulong qo_batch_stride;
  ulong qo_head_stride;
  ulong qo_token_stride;
  ulong k_batch_stride;
  ulong k_head_stride;
  ulong k_token_stride;
  ulong ko_batch_stride;
  ulong ko_head_stride;
  ulong ko_token_stride;
  ulong tbl_batch_stride;
  ulong tbl_token_stride;
};

// Single-launch Q+K NeoX rotary embedding (halves dispatch count vs 2 launches).
template <typename T, typename C>
kernel void fused_rope_neox_qk_kernel(
    device const T* query [[buffer(0)]],
    device T* query_out [[buffer(1)]],
    device const T* key [[buffer(2)]],
    device T* key_out [[buffer(3)]],
    device const C* cos_tbl [[buffer(4)]],
    device const C* sin_tbl [[buffer(5)]],
    constant RopeNeoxQKParams& p [[buffer(6)]],
    uint pair [[thread_position_in_grid]]) {
  const uint total = p.q_pairs + p.k_pairs;
  if (pair >= total) {
    return;
  }
  const bool is_k = (pair >= p.q_pairs);
  const uint local_pair = is_k ? (pair - p.q_pairs) : pair;
  const uint heads = is_k ? p.k_heads : p.q_heads;
  const uint row = local_pair / p.half_dim;
  const uint pair_in_row = local_pair - row * p.half_dim;
  const uint token = row % p.tokens;
  const uint outer = row / p.tokens;
  const uint head = outer % heads;
  const uint batch = outer / heads;

  const ulong tbl_off = ulong(batch) * p.tbl_batch_stride +
                        ulong(token) * p.tbl_token_stride + ulong(pair_in_row);
  const float c = static_cast<float>(cos_tbl[tbl_off]);
  const float s = static_cast<float>(sin_tbl[tbl_off]);
  const float sn = p.negate_sin ? -s : s;

  if (!is_k) {
    const ulong in_off = ulong(batch) * p.q_batch_stride +
                         ulong(head) * p.q_head_stride +
                         ulong(token) * p.q_token_stride + ulong(pair_in_row);
    const ulong out_off = ulong(batch) * p.qo_batch_stride +
                          ulong(head) * p.qo_head_stride +
                          ulong(token) * p.qo_token_stride + ulong(pair_in_row);
    const float x0 = static_cast<float>(query[in_off]);
    const float x1 = static_cast<float>(query[in_off + p.half_dim]);
    query_out[out_off] = static_cast<T>(x0 * c - x1 * sn);
    query_out[out_off + p.half_dim] = static_cast<T>(x1 * c + x0 * sn);
  } else {
    const ulong in_off = ulong(batch) * p.k_batch_stride +
                         ulong(head) * p.k_head_stride +
                         ulong(token) * p.k_token_stride + ulong(pair_in_row);
    const ulong out_off = ulong(batch) * p.ko_batch_stride +
                          ulong(head) * p.ko_head_stride +
                          ulong(token) * p.ko_token_stride + ulong(pair_in_row);
    const float x0 = static_cast<float>(key[in_off]);
    const float x1 = static_cast<float>(key[in_off + p.half_dim]);
    key_out[out_off] = static_cast<T>(x0 * c - x1 * sn);
    key_out[out_off + p.half_dim] = static_cast<T>(x1 * c + x0 * sn);
  }
}

// Vectorized load/store helpers for Metal 3.2+ (zero `if constexpr`).
template <typename T>
inline float4 tri_load4_f32(device const T* p);

template <>
inline float4 tri_load4_f32<float>(device const float* p) {
  return *reinterpret_cast<device const float4*>(p);
}

template <>
inline float4 tri_load4_f32<half>(device const half* p) {
  return float4(*reinterpret_cast<device const half4*>(p));
}

template <>
inline float4 tri_load4_f32<bfloat>(device const bfloat* p) {
  const uint2 u = *reinterpret_cast<device const uint2*>(p);
  return float4(as_type<float>(u.x << 16u), as_type<float>(u.x & 0xFFFF0000u),
                as_type<float>(u.y << 16u), as_type<float>(u.y & 0xFFFF0000u));
}

template <typename T>
inline void tri_store4_f32(device T* p, float4 v);

template <>
inline void tri_store4_f32<float>(device float* p, float4 v) {
  *reinterpret_cast<device float4*>(p) = v;
}

template <>
inline void tri_store4_f32<half>(device half* p, float4 v) {
  *reinterpret_cast<device half4*>(p) = half4(v);
}

template <>
inline void tri_store4_f32<bfloat>(device bfloat* p, float4 v) {
  *reinterpret_cast<device bfloat4*>(p) = bfloat4(v);
}

template <typename T>
inline void tri_load8_f32(device const T* p, thread float4& lo, thread float4& hi);

template <>
inline void tri_load8_f32<float>(device const float* p,
                                 thread float4& lo,
                                 thread float4& hi) {
  device const float4* vp = reinterpret_cast<device const float4*>(p);
  lo = vp[0];
  hi = vp[1];
}

template <>
inline void tri_load8_f32<half>(device const half* p,
                                thread float4& lo,
                                thread float4& hi) {
  const uint4 u = *reinterpret_cast<device const uint4*>(p);
  lo = float4(as_type<half4>(u.xy));
  hi = float4(as_type<half4>(u.zw));
}

template <>
inline void tri_load8_f32<bfloat>(device const bfloat* p,
                                  thread float4& lo,
                                  thread float4& hi) {
  const uint4 u = *reinterpret_cast<device const uint4*>(p);
  lo = float4(as_type<float>(u.x << 16u), as_type<float>(u.x & 0xFFFF0000u),
              as_type<float>(u.y << 16u), as_type<float>(u.y & 0xFFFF0000u));
  hi = float4(as_type<float>(u.z << 16u), as_type<float>(u.z & 0xFFFF0000u),
              as_type<float>(u.w << 16u), as_type<float>(u.w & 0xFFFF0000u));
}

template <typename T>
inline void tri_store8_f32(device T* p, float4 lo, float4 hi);

template <>
inline void tri_store8_f32<float>(device float* p, float4 lo, float4 hi) {
  device float4* vp = reinterpret_cast<device float4*>(p);
  vp[0] = lo;
  vp[1] = hi;
}

template <>
inline void tri_store8_f32<half>(device half* p, float4 lo, float4 hi) {
  *reinterpret_cast<device uint4*>(p) =
      uint4(as_type<uint2>(half4(lo)), as_type<uint2>(half4(hi)));
}

template <>
inline void tri_store8_f32<bfloat>(device bfloat* p, float4 lo, float4 hi) {
  *reinterpret_cast<device uint4*>(p) =
      uint4(as_type<uint2>(bfloat4(lo)), as_type<uint2>(bfloat4(hi)));
}

struct RopeNeox3DParams {
  uint d_groups;
  uint half_dim;
  uint tokens;
  uint batch_size;
  uint heads;
  uint head_groups;
  uint heads_per_thr;
  uint negate_sin;
  ulong in_batch_stride;
  ulong in_head_stride;
  ulong in_token_stride;
  ulong out_batch_stride;
  ulong out_head_stride;
  ulong out_token_stride;
  ulong tbl_batch_stride;
  ulong tbl_token_stride;
};

// Zero-division 3D multi-head NeoX RoPE (8 pairs/thread, 128-bit uint4 I/O).
template <typename T, typename C>
kernel void fused_rope_neox_3d8_kernel(
    device const T* input [[buffer(0)]],
    device T* output [[buffer(1)]],
    device const C* cos_tbl [[buffer(2)]],
    device const C* sin_tbl [[buffer(3)]],
    constant RopeNeox3DParams& p [[buffer(4)]],
    uint3 pos [[thread_position_in_grid]]) {
  if (pos.x >= p.d_groups || pos.y >= p.tokens ||
      pos.z >= p.batch_size * p.head_groups) {
    return;
  }
  uint batch = 0u;
  uint hg = pos.z;
  if (p.batch_size > 1u) {
    batch = pos.z / p.head_groups;
    hg = pos.z - batch * p.head_groups;
  }
  const uint tok = pos.y;
  const uint d_off = pos.x * 8u;
  const ulong tbl_off = ulong(batch) * p.tbl_batch_stride +
                        ulong(tok) * p.tbl_token_stride + ulong(d_off);
  float4 c0, c1, s0, s1;
  tri_load8_f32(cos_tbl + tbl_off, c0, c1);
  tri_load8_f32(sin_tbl + tbl_off, s0, s1);
  if (p.negate_sin != 0u) {
    s0 = -s0;
    s1 = -s1;
  }
  const uint h0 = hg * p.heads_per_thr;
  const uint h_end = min(h0 + p.heads_per_thr, p.heads);
  ulong in_off = ulong(batch) * p.in_batch_stride +
                 ulong(h0) * p.in_head_stride +
                 ulong(tok) * p.in_token_stride + ulong(d_off);
  ulong out_off = ulong(batch) * p.out_batch_stride +
                  ulong(h0) * p.out_head_stride +
                  ulong(tok) * p.out_token_stride + ulong(d_off);
  if (h0 + 1u == h_end) {
    float4 x0_lo, x0_hi, x1_lo, x1_hi;
    tri_load8_f32(input + in_off, x0_lo, x0_hi);
    tri_load8_f32(input + in_off + p.half_dim, x1_lo, x1_hi);
    tri_store8_f32(output + out_off,
                   fma(x0_lo, c0, -(x1_lo * s0)),
                   fma(x0_hi, c1, -(x1_hi * s1)));
    tri_store8_f32(output + out_off + p.half_dim,
                   fma(x1_lo, c0, x0_lo * s0),
                   fma(x1_hi, c1, x0_hi * s1));
  } else if (h0 + 2u == h_end) {
    const ulong in_off1 = in_off + p.in_head_stride;
    const ulong out_off1 = out_off + p.out_head_stride;
    float4 a0_lo, a0_hi, a1_lo, a1_hi;
    float4 b0_lo, b0_hi, b1_lo, b1_hi;
    tri_load8_f32(input + in_off, a0_lo, a0_hi);
    tri_load8_f32(input + in_off + p.half_dim, a1_lo, a1_hi);
    tri_load8_f32(input + in_off1, b0_lo, b0_hi);
    tri_load8_f32(input + in_off1 + p.half_dim, b1_lo, b1_hi);
    tri_store8_f32(output + out_off,
                   fma(a0_lo, c0, -(a1_lo * s0)),
                   fma(a0_hi, c1, -(a1_hi * s1)));
    tri_store8_f32(output + out_off + p.half_dim,
                   fma(a1_lo, c0, a0_lo * s0),
                   fma(a1_hi, c1, a0_hi * s1));
    tri_store8_f32(output + out_off1,
                   fma(b0_lo, c0, -(b1_lo * s0)),
                   fma(b0_hi, c1, -(b1_hi * s1)));
    tri_store8_f32(output + out_off1 + p.half_dim,
                   fma(b1_lo, c0, b0_lo * s0),
                   fma(b1_hi, c1, b0_hi * s1));
  } else {
    for (uint h = h0; h < h_end; ++h) {
      float4 x0_lo, x0_hi, x1_lo, x1_hi;
      tri_load8_f32(input + in_off, x0_lo, x0_hi);
      tri_load8_f32(input + in_off + p.half_dim, x1_lo, x1_hi);
      tri_store8_f32(output + out_off,
                     fma(x0_lo, c0, -(x1_lo * s0)),
                     fma(x0_hi, c1, -(x1_hi * s1)));
      tri_store8_f32(output + out_off + p.half_dim,
                     fma(x1_lo, c0, x0_lo * s0),
                     fma(x1_hi, c1, x0_hi * s1));
      in_off += p.in_head_stride;
      out_off += p.out_head_stride;
    }
  }
}

// Zero-division 3D multi-head NeoX RoPE (4 pairs/thread, 128-bit float4 I/O).
template <typename T, typename C>
kernel void fused_rope_neox_3d4_kernel(
    device const T* input [[buffer(0)]],
    device T* output [[buffer(1)]],
    device const C* cos_tbl [[buffer(2)]],
    device const C* sin_tbl [[buffer(3)]],
    constant RopeNeox3DParams& p [[buffer(4)]],
    uint3 pos [[thread_position_in_grid]]) {
  if (pos.x >= p.d_groups || pos.y >= p.tokens ||
      pos.z >= p.batch_size * p.head_groups) {
    return;
  }
  uint batch = 0u;
  uint hg = pos.z;
  if (p.batch_size > 1u) {
    batch = pos.z / p.head_groups;
    hg = pos.z - batch * p.head_groups;
  }
  const uint tok = pos.y;
  const uint d_off = pos.x * 4u;
  const ulong tbl_off = ulong(batch) * p.tbl_batch_stride +
                        ulong(tok) * p.tbl_token_stride + ulong(d_off);
  const float4 c = tri_load4_f32(cos_tbl + tbl_off);
  float4 s = tri_load4_f32(sin_tbl + tbl_off);
  if (p.negate_sin != 0u) {
    s = -s;
  }
  const uint h0 = hg * p.heads_per_thr;
  const uint h_end = min(h0 + p.heads_per_thr, p.heads);
  ulong in_off = ulong(batch) * p.in_batch_stride +
                 ulong(h0) * p.in_head_stride +
                 ulong(tok) * p.in_token_stride + ulong(d_off);
  ulong out_off = ulong(batch) * p.out_batch_stride +
                  ulong(h0) * p.out_head_stride +
                  ulong(tok) * p.out_token_stride + ulong(d_off);
  if (h0 + 1u == h_end) {
    const float4 x0 = tri_load4_f32(input + in_off);
    const float4 x1 = tri_load4_f32(input + in_off + p.half_dim);
    tri_store4_f32(output + out_off, fma(x0, c, -(x1 * s)));
    tri_store4_f32(output + out_off + p.half_dim, fma(x1, c, x0 * s));
  } else if (h0 + 2u == h_end) {
    const ulong in_off1 = in_off + p.in_head_stride;
    const ulong out_off1 = out_off + p.out_head_stride;
    const float4 a0 = tri_load4_f32(input + in_off);
    const float4 a1 = tri_load4_f32(input + in_off + p.half_dim);
    const float4 b0 = tri_load4_f32(input + in_off1);
    const float4 b1 = tri_load4_f32(input + in_off1 + p.half_dim);
    tri_store4_f32(output + out_off, fma(a0, c, -(a1 * s)));
    tri_store4_f32(output + out_off + p.half_dim, fma(a1, c, a0 * s));
    tri_store4_f32(output + out_off1, fma(b0, c, -(b1 * s)));
    tri_store4_f32(output + out_off1 + p.half_dim, fma(b1, c, b0 * s));
  } else if (h0 + 4u == h_end) {
    const ulong hs = p.in_head_stride;
    const ulong os = p.out_head_stride;
    const float4 a0 = tri_load4_f32(input + in_off);
    const float4 a1 = tri_load4_f32(input + in_off + p.half_dim);
    const float4 b0 = tri_load4_f32(input + in_off + hs);
    const float4 b1 = tri_load4_f32(input + in_off + hs + p.half_dim);
    tri_store4_f32(output + out_off, fma(a0, c, -(a1 * s)));
    tri_store4_f32(output + out_off + p.half_dim, fma(a1, c, a0 * s));
    tri_store4_f32(output + out_off + os, fma(b0, c, -(b1 * s)));
    tri_store4_f32(output + out_off + os + p.half_dim, fma(b1, c, b0 * s));
    const ulong in_off2 = in_off + hs * 2ul;
    const ulong out_off2 = out_off + os * 2ul;
    const float4 c0 = tri_load4_f32(input + in_off2);
    const float4 c1 = tri_load4_f32(input + in_off2 + p.half_dim);
    const float4 d0 = tri_load4_f32(input + in_off2 + hs);
    const float4 d1 = tri_load4_f32(input + in_off2 + hs + p.half_dim);
    tri_store4_f32(output + out_off2, fma(c0, c, -(c1 * s)));
    tri_store4_f32(output + out_off2 + p.half_dim, fma(c1, c, c0 * s));
    tri_store4_f32(output + out_off2 + os, fma(d0, c, -(d1 * s)));
    tri_store4_f32(output + out_off2 + os + p.half_dim, fma(d1, c, d0 * s));
  } else {
    for (uint h = h0; h < h_end; ++h) {
      const float4 x0 = tri_load4_f32(input + in_off);
      const float4 x1 = tri_load4_f32(input + in_off + p.half_dim);
      tri_store4_f32(output + out_off, fma(x0, c, -(x1 * s)));
      tri_store4_f32(output + out_off + p.half_dim, fma(x1, c, x0 * s));
      in_off += p.in_head_stride;
      out_off += p.out_head_stride;
    }
  }
}

struct RopeNeoxQK3DParams {
  uint d_groups;
  uint half_dim;
  uint tokens;
  uint batch_size;
  uint q_heads;
  uint k_heads;
  uint q_head_groups;
  uint total_hg;
  uint heads_per_thr;
  uint negate_sin;
  ulong q_batch_stride;
  ulong q_head_stride;
  ulong q_token_stride;
  ulong qo_batch_stride;
  ulong qo_head_stride;
  ulong qo_token_stride;
  ulong k_batch_stride;
  ulong k_head_stride;
  ulong k_token_stride;
  ulong ko_batch_stride;
  ulong ko_head_stride;
  ulong ko_token_stride;
  ulong tbl_batch_stride;
  ulong tbl_token_stride;
};

// Single-launch 3D zero-division vectorized Q+K NeoX RoPE (8 pairs/thread,
// 128-bit uint4 I/O on half/bfloat, amortizing cos/sin across heads_per_thr).
template <typename T, typename C>
kernel void fused_rope_neox_qk_3d8_kernel(
    device const T* query [[buffer(0)]],
    device T* query_out [[buffer(1)]],
    device const T* key [[buffer(2)]],
    device T* key_out [[buffer(3)]],
    device const C* cos_tbl [[buffer(4)]],
    device const C* sin_tbl [[buffer(5)]],
    constant RopeNeoxQK3DParams& p [[buffer(6)]],
    uint3 pos [[thread_position_in_grid]]) {
  if (pos.x >= p.d_groups || pos.y >= p.tokens ||
      pos.z >= p.batch_size * p.total_hg) {
    return;
  }
  uint batch = 0u;
  uint hg = pos.z;
  if (p.batch_size > 1u) {
    batch = pos.z / p.total_hg;
    hg = pos.z - batch * p.total_hg;
  }
  const uint tok = pos.y;
  const uint d_off = pos.x * 8u;
  const ulong tbl_off = ulong(batch) * p.tbl_batch_stride +
                        ulong(tok) * p.tbl_token_stride + ulong(d_off);
  float4 c0, c1, s0, s1;
  tri_load8_f32(cos_tbl + tbl_off, c0, c1);
  tri_load8_f32(sin_tbl + tbl_off, s0, s1);
  if (p.negate_sin != 0u) {
    s0 = -s0;
    s1 = -s1;
  }
  if (hg < p.q_head_groups) {
    const uint h0 = hg * p.heads_per_thr;
    const uint h_end = min(h0 + p.heads_per_thr, p.q_heads);
    ulong in_off = ulong(batch) * p.q_batch_stride +
                   ulong(h0) * p.q_head_stride +
                   ulong(tok) * p.q_token_stride + ulong(d_off);
    ulong out_off = ulong(batch) * p.qo_batch_stride +
                    ulong(h0) * p.qo_head_stride +
                    ulong(tok) * p.qo_token_stride + ulong(d_off);
    if (h0 + 1u == h_end) {
      float4 x0_lo, x0_hi, x1_lo, x1_hi;
      tri_load8_f32(query + in_off, x0_lo, x0_hi);
      tri_load8_f32(query + in_off + p.half_dim, x1_lo, x1_hi);
      tri_store8_f32(query_out + out_off,
                     fma(x0_lo, c0, -(x1_lo * s0)),
                     fma(x0_hi, c1, -(x1_hi * s1)));
      tri_store8_f32(query_out + out_off + p.half_dim,
                     fma(x1_lo, c0, x0_lo * s0),
                     fma(x1_hi, c1, x0_hi * s1));
    } else if (h0 + 2u == h_end) {
      const ulong in_off1 = in_off + p.q_head_stride;
      const ulong out_off1 = out_off + p.qo_head_stride;
      float4 a0_lo, a0_hi, a1_lo, a1_hi;
      float4 b0_lo, b0_hi, b1_lo, b1_hi;
      tri_load8_f32(query + in_off, a0_lo, a0_hi);
      tri_load8_f32(query + in_off + p.half_dim, a1_lo, a1_hi);
      tri_load8_f32(query + in_off1, b0_lo, b0_hi);
      tri_load8_f32(query + in_off1 + p.half_dim, b1_lo, b1_hi);
      tri_store8_f32(query_out + out_off,
                     fma(a0_lo, c0, -(a1_lo * s0)),
                     fma(a0_hi, c1, -(a1_hi * s1)));
      tri_store8_f32(query_out + out_off + p.half_dim,
                     fma(a1_lo, c0, a0_lo * s0),
                     fma(a1_hi, c1, a0_hi * s1));
      tri_store8_f32(query_out + out_off1,
                     fma(b0_lo, c0, -(b1_lo * s0)),
                     fma(b0_hi, c1, -(b1_hi * s1)));
      tri_store8_f32(query_out + out_off1 + p.half_dim,
                     fma(b1_lo, c0, b0_lo * s0),
                     fma(b1_hi, c1, b0_hi * s1));
    } else {
      for (uint h = h0; h < h_end; ++h) {
        float4 x0_lo, x0_hi, x1_lo, x1_hi;
        tri_load8_f32(query + in_off, x0_lo, x0_hi);
        tri_load8_f32(query + in_off + p.half_dim, x1_lo, x1_hi);
        tri_store8_f32(query_out + out_off,
                       fma(x0_lo, c0, -(x1_lo * s0)),
                       fma(x0_hi, c1, -(x1_hi * s1)));
        tri_store8_f32(query_out + out_off + p.half_dim,
                       fma(x1_lo, c0, x0_lo * s0),
                       fma(x1_hi, c1, x0_hi * s1));
        in_off += p.q_head_stride;
        out_off += p.qo_head_stride;
      }
    }
  } else {
    const uint h0 = (hg - p.q_head_groups) * p.heads_per_thr;
    const uint h_end = min(h0 + p.heads_per_thr, p.k_heads);
    ulong in_off = ulong(batch) * p.k_batch_stride +
                   ulong(h0) * p.k_head_stride +
                   ulong(tok) * p.k_token_stride + ulong(d_off);
    ulong out_off = ulong(batch) * p.ko_batch_stride +
                    ulong(h0) * p.ko_head_stride +
                    ulong(tok) * p.ko_token_stride + ulong(d_off);
    if (h0 + 1u == h_end) {
      float4 x0_lo, x0_hi, x1_lo, x1_hi;
      tri_load8_f32(key + in_off, x0_lo, x0_hi);
      tri_load8_f32(key + in_off + p.half_dim, x1_lo, x1_hi);
      tri_store8_f32(key_out + out_off,
                     fma(x0_lo, c0, -(x1_lo * s0)),
                     fma(x0_hi, c1, -(x1_hi * s1)));
      tri_store8_f32(key_out + out_off + p.half_dim,
                     fma(x1_lo, c0, x0_lo * s0),
                     fma(x1_hi, c1, x0_hi * s1));
    } else if (h0 + 2u == h_end) {
      const ulong in_off1 = in_off + p.k_head_stride;
      const ulong out_off1 = out_off + p.ko_head_stride;
      float4 a0_lo, a0_hi, a1_lo, a1_hi;
      float4 b0_lo, b0_hi, b1_lo, b1_hi;
      tri_load8_f32(key + in_off, a0_lo, a0_hi);
      tri_load8_f32(key + in_off + p.half_dim, a1_lo, a1_hi);
      tri_load8_f32(key + in_off1, b0_lo, b0_hi);
      tri_load8_f32(key + in_off1 + p.half_dim, b1_lo, b1_hi);
      tri_store8_f32(key_out + out_off,
                     fma(a0_lo, c0, -(a1_lo * s0)),
                     fma(a0_hi, c1, -(a1_hi * s1)));
      tri_store8_f32(key_out + out_off + p.half_dim,
                     fma(a1_lo, c0, a0_lo * s0),
                     fma(a1_hi, c1, a0_hi * s1));
      tri_store8_f32(key_out + out_off1,
                     fma(b0_lo, c0, -(b1_lo * s0)),
                     fma(b0_hi, c1, -(b1_hi * s1)));
      tri_store8_f32(key_out + out_off1 + p.half_dim,
                     fma(b1_lo, c0, b0_lo * s0),
                     fma(b1_hi, c1, b0_hi * s1));
    } else {
      for (uint h = h0; h < h_end; ++h) {
        float4 x0_lo, x0_hi, x1_lo, x1_hi;
        tri_load8_f32(key + in_off, x0_lo, x0_hi);
        tri_load8_f32(key + in_off + p.half_dim, x1_lo, x1_hi);
        tri_store8_f32(key_out + out_off,
                       fma(x0_lo, c0, -(x1_lo * s0)),
                       fma(x0_hi, c1, -(x1_hi * s1)));
        tri_store8_f32(key_out + out_off + p.half_dim,
                       fma(x1_lo, c0, x0_lo * s0),
                       fma(x1_hi, c1, x0_hi * s1));
        in_off += p.k_head_stride;
        out_off += p.ko_head_stride;
      }
    }
  }
}

// Single-launch 3D zero-division vectorized Q+K NeoX RoPE (4 pairs/thread,
// 128-bit float4 I/O on float32 and 64-bit fallback on half/bfloat).
template <typename T, typename C>
kernel void fused_rope_neox_qk_3d4_kernel(
    device const T* query [[buffer(0)]],
    device T* query_out [[buffer(1)]],
    device const T* key [[buffer(2)]],
    device T* key_out [[buffer(3)]],
    device const C* cos_tbl [[buffer(4)]],
    device const C* sin_tbl [[buffer(5)]],
    constant RopeNeoxQK3DParams& p [[buffer(6)]],
    uint3 pos [[thread_position_in_grid]]) {
  if (pos.x >= p.d_groups || pos.y >= p.tokens ||
      pos.z >= p.batch_size * p.total_hg) {
    return;
  }
  uint batch = 0u;
  uint hg = pos.z;
  if (p.batch_size > 1u) {
    batch = pos.z / p.total_hg;
    hg = pos.z - batch * p.total_hg;
  }
  const uint tok = pos.y;
  const uint d_off = pos.x * 4u;
  const ulong tbl_off = ulong(batch) * p.tbl_batch_stride +
                        ulong(tok) * p.tbl_token_stride + ulong(d_off);
  const float4 c = tri_load4_f32(cos_tbl + tbl_off);
  float4 s = tri_load4_f32(sin_tbl + tbl_off);
  if (p.negate_sin != 0u) {
    s = -s;
  }
  if (hg < p.q_head_groups) {
    const uint h0 = hg * p.heads_per_thr;
    const uint h_end = min(h0 + p.heads_per_thr, p.q_heads);
    ulong in_off = ulong(batch) * p.q_batch_stride +
                   ulong(h0) * p.q_head_stride +
                   ulong(tok) * p.q_token_stride + ulong(d_off);
    ulong out_off = ulong(batch) * p.qo_batch_stride +
                    ulong(h0) * p.qo_head_stride +
                    ulong(tok) * p.qo_token_stride + ulong(d_off);
    if (h0 + 1u == h_end) {
      const float4 x0 = tri_load4_f32(query + in_off);
      const float4 x1 = tri_load4_f32(query + in_off + p.half_dim);
      tri_store4_f32(query_out + out_off, fma(x0, c, -(x1 * s)));
      tri_store4_f32(query_out + out_off + p.half_dim, fma(x1, c, x0 * s));
    } else if (h0 + 2u == h_end) {
      const ulong in_off1 = in_off + p.q_head_stride;
      const ulong out_off1 = out_off + p.qo_head_stride;
      const float4 a0 = tri_load4_f32(query + in_off);
      const float4 a1 = tri_load4_f32(query + in_off + p.half_dim);
      const float4 b0 = tri_load4_f32(query + in_off1);
      const float4 b1 = tri_load4_f32(query + in_off1 + p.half_dim);
      tri_store4_f32(query_out + out_off, fma(a0, c, -(a1 * s)));
      tri_store4_f32(query_out + out_off + p.half_dim, fma(a1, c, a0 * s));
      tri_store4_f32(query_out + out_off1, fma(b0, c, -(b1 * s)));
      tri_store4_f32(query_out + out_off1 + p.half_dim, fma(b1, c, b0 * s));
    } else if (h0 + 4u == h_end) {
      const ulong hs = p.q_head_stride;
      const ulong os = p.qo_head_stride;
      const float4 a0 = tri_load4_f32(query + in_off);
      const float4 a1 = tri_load4_f32(query + in_off + p.half_dim);
      const float4 b0 = tri_load4_f32(query + in_off + hs);
      const float4 b1 = tri_load4_f32(query + in_off + hs + p.half_dim);
      tri_store4_f32(query_out + out_off, fma(a0, c, -(a1 * s)));
      tri_store4_f32(query_out + out_off + p.half_dim, fma(a1, c, a0 * s));
      tri_store4_f32(query_out + out_off + os, fma(b0, c, -(b1 * s)));
      tri_store4_f32(query_out + out_off + os + p.half_dim, fma(b1, c, b0 * s));
      const ulong in_off2 = in_off + hs * 2ul;
      const ulong out_off2 = out_off + os * 2ul;
      const float4 c0 = tri_load4_f32(query + in_off2);
      const float4 c1 = tri_load4_f32(query + in_off2 + p.half_dim);
      const float4 d0 = tri_load4_f32(query + in_off2 + hs);
      const float4 d1 = tri_load4_f32(query + in_off2 + hs + p.half_dim);
      tri_store4_f32(query_out + out_off2, fma(c0, c, -(c1 * s)));
      tri_store4_f32(query_out + out_off2 + p.half_dim, fma(c1, c, c0 * s));
      tri_store4_f32(query_out + out_off2 + os, fma(d0, c, -(d1 * s)));
      tri_store4_f32(query_out + out_off2 + os + p.half_dim, fma(d1, c, d0 * s));
    } else {
      for (uint h = h0; h < h_end; ++h) {
        const float4 x0 = tri_load4_f32(query + in_off);
        const float4 x1 = tri_load4_f32(query + in_off + p.half_dim);
        tri_store4_f32(query_out + out_off, fma(x0, c, -(x1 * s)));
        tri_store4_f32(query_out + out_off + p.half_dim, fma(x1, c, x0 * s));
        in_off += p.q_head_stride;
        out_off += p.qo_head_stride;
      }
    }
  } else {
    const uint h0 = (hg - p.q_head_groups) * p.heads_per_thr;
    const uint h_end = min(h0 + p.heads_per_thr, p.k_heads);
    ulong in_off = ulong(batch) * p.k_batch_stride +
                   ulong(h0) * p.k_head_stride +
                   ulong(tok) * p.k_token_stride + ulong(d_off);
    ulong out_off = ulong(batch) * p.ko_batch_stride +
                    ulong(h0) * p.ko_head_stride +
                    ulong(tok) * p.ko_token_stride + ulong(d_off);
    if (h0 + 1u == h_end) {
      const float4 x0 = tri_load4_f32(key + in_off);
      const float4 x1 = tri_load4_f32(key + in_off + p.half_dim);
      tri_store4_f32(key_out + out_off, fma(x0, c, -(x1 * s)));
      tri_store4_f32(key_out + out_off + p.half_dim, fma(x1, c, x0 * s));
    } else if (h0 + 2u == h_end) {
      const ulong in_off1 = in_off + p.k_head_stride;
      const ulong out_off1 = out_off + p.ko_head_stride;
      const float4 a0 = tri_load4_f32(key + in_off);
      const float4 a1 = tri_load4_f32(key + in_off + p.half_dim);
      const float4 b0 = tri_load4_f32(key + in_off1);
      const float4 b1 = tri_load4_f32(key + in_off1 + p.half_dim);
      tri_store4_f32(key_out + out_off, fma(a0, c, -(a1 * s)));
      tri_store4_f32(key_out + out_off + p.half_dim, fma(a1, c, a0 * s));
      tri_store4_f32(key_out + out_off1, fma(b0, c, -(b1 * s)));
      tri_store4_f32(key_out + out_off1 + p.half_dim, fma(b1, c, b0 * s));
    } else if (h0 + 4u == h_end) {
      const ulong hs = p.k_head_stride;
      const ulong os = p.ko_head_stride;
      const float4 a0 = tri_load4_f32(key + in_off);
      const float4 a1 = tri_load4_f32(key + in_off + p.half_dim);
      const float4 b0 = tri_load4_f32(key + in_off + hs);
      const float4 b1 = tri_load4_f32(key + in_off + hs + p.half_dim);
      tri_store4_f32(key_out + out_off, fma(a0, c, -(a1 * s)));
      tri_store4_f32(key_out + out_off + p.half_dim, fma(a1, c, a0 * s));
      tri_store4_f32(key_out + out_off + os, fma(b0, c, -(b1 * s)));
      tri_store4_f32(key_out + out_off + os + p.half_dim, fma(b1, c, b0 * s));
      const ulong in_off2 = in_off + hs * 2ul;
      const ulong out_off2 = out_off + os * 2ul;
      const float4 c0 = tri_load4_f32(key + in_off2);
      const float4 c1 = tri_load4_f32(key + in_off2 + p.half_dim);
      const float4 d0 = tri_load4_f32(key + in_off2 + hs);
      const float4 d1 = tri_load4_f32(key + in_off2 + hs + p.half_dim);
      tri_store4_f32(key_out + out_off2, fma(c0, c, -(c1 * s)));
      tri_store4_f32(key_out + out_off2 + p.half_dim, fma(c1, c, c0 * s));
      tri_store4_f32(key_out + out_off2 + os, fma(d0, c, -(d1 * s)));
      tri_store4_f32(key_out + out_off2 + os + p.half_dim, fma(d1, c, d0 * s));
    } else {
      for (uint h = h0; h < h_end; ++h) {
        const float4 x0 = tri_load4_f32(key + in_off);
        const float4 x1 = tri_load4_f32(key + in_off + p.half_dim);
        tri_store4_f32(key_out + out_off, fma(x0, c, -(x1 * s)));
        tri_store4_f32(key_out + out_off + p.half_dim, fma(x1, c, x0 * s));
        in_off += p.k_head_stride;
        out_off += p.ko_head_stride;
      }
    }
  }
}

#define REGISTER_ROPE_PAIR(T, C)                                            \
  template [[host_name("fused_rope_interleaved_" #T "_" #C)]] kernel void   \
  fused_rope_interleaved<T, C>(                                             \
      device const T* query [[buffer(0)]],                                  \
      device T* query_out [[buffer(1)]],                                    \
      device const T* key [[buffer(2)]],                                    \
      device T* key_out [[buffer(3)]],                                      \
      device const C* cos_tbl [[buffer(4)]],                                \
      device const C* sin_tbl [[buffer(5)]],                                \
      constant RopeInterleavedParams& p [[buffer(6)]],                      \
      uint pair [[thread_position_in_grid]]);                               \
  template [[host_name("fused_rope_neox_" #T "_" #C)]] kernel void          \
  fused_rope_neox_kernel<T, C>(                                             \
      device const T* input [[buffer(0)]],                                  \
      device T* output [[buffer(1)]],                                       \
      device const C* cos_tbl [[buffer(2)]],                                \
      device const C* sin_tbl [[buffer(3)]],                                \
      constant RopeNeoxParams& p [[buffer(4)]],                             \
      uint pair [[thread_position_in_grid]]);                               \
  template [[host_name("fused_rope_neox_3d8_" #T "_" #C)]] kernel void      \
  fused_rope_neox_3d8_kernel<T, C>(                                         \
      device const T* input [[buffer(0)]],                                  \
      device T* output [[buffer(1)]],                                       \
      device const C* cos_tbl [[buffer(2)]],                                \
      device const C* sin_tbl [[buffer(3)]],                                \
      constant RopeNeox3DParams& p [[buffer(4)]],                           \
      uint3 pos [[thread_position_in_grid]]);                               \
  template [[host_name("fused_rope_neox_3d4_" #T "_" #C)]] kernel void      \
  fused_rope_neox_3d4_kernel<T, C>(                                         \
      device const T* input [[buffer(0)]],                                  \
      device T* output [[buffer(1)]],                                       \
      device const C* cos_tbl [[buffer(2)]],                                \
      device const C* sin_tbl [[buffer(3)]],                                \
      constant RopeNeox3DParams& p [[buffer(4)]],                           \
      uint3 pos [[thread_position_in_grid]]);                               \
  template [[host_name("fused_rope_neox_qk_" #T "_" #C)]] kernel void       \
  fused_rope_neox_qk_kernel<T, C>(                                          \
      device const T* query [[buffer(0)]],                                  \
      device T* query_out [[buffer(1)]],                                    \
      device const T* key [[buffer(2)]],                                    \
      device T* key_out [[buffer(3)]],                                      \
      device const C* cos_tbl [[buffer(4)]],                                \
      device const C* sin_tbl [[buffer(5)]],                                \
      constant RopeNeoxQKParams& p [[buffer(6)]],                           \
      uint pair [[thread_position_in_grid]]);                               \
  template [[host_name("fused_rope_neox_qk_3d8_" #T "_" #C)]] kernel void   \
  fused_rope_neox_qk_3d8_kernel<T, C>(                                      \
      device const T* query [[buffer(0)]],                                  \
      device T* query_out [[buffer(1)]],                                    \
      device const T* key [[buffer(2)]],                                    \
      device T* key_out [[buffer(3)]],                                      \
      device const C* cos_tbl [[buffer(4)]],                                \
      device const C* sin_tbl [[buffer(5)]],                                \
      constant RopeNeoxQK3DParams& p [[buffer(6)]],                         \
      uint3 pos [[thread_position_in_grid]]);                               \
  template [[host_name("fused_rope_neox_qk_3d4_" #T "_" #C)]] kernel void   \
  fused_rope_neox_qk_3d4_kernel<T, C>(                                      \
      device const T* query [[buffer(0)]],                                  \
      device T* query_out [[buffer(1)]],                                    \
      device const T* key [[buffer(2)]],                                    \
      device T* key_out [[buffer(3)]],                                      \
      device const C* cos_tbl [[buffer(4)]],                                \
      device const C* sin_tbl [[buffer(5)]],                                \
      constant RopeNeoxQK3DParams& p [[buffer(6)]],                         \
      uint3 pos [[thread_position_in_grid]]);

REGISTER_ROPE_PAIR(float, float)
REGISTER_ROPE_PAIR(half, half)
REGISTER_ROPE_PAIR(half, float)
REGISTER_ROPE_PAIR(bfloat, bfloat)
REGISTER_ROPE_PAIR(bfloat, float)

// SwiGLU: out = silu(gate) * up (vectorized 4-wide path with scalar tail).
// Uses hardware SFU fast::exp2(-g * log2(e)) for 1-cycle sigmoid evaluation.
template <typename T>
kernel void fused_swiglu_fwd(
    device T* out [[buffer(0)]],
    device const T* gate [[buffer(1)]],
    device const T* up [[buffer(2)]],
    constant uint& numel [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
  constexpr float kNegLog2E = -1.4426950408889634f;
  const uint base = idx * 4u;
  if (base + 4u <= numel) {
    const float4 g = tri_load4_f32(gate + base);
    const float4 u = tri_load4_f32(up + base);
    const float4 s = 1.0f / (1.0f + ::metal::fast::exp2(g * kNegLog2E));
    tri_store4_f32(out + base, g * s * u);
  } else {
    for (uint i = base; i < numel; ++i) {
      const float g = static_cast<float>(gate[i]);
      const float u = static_cast<float>(up[i]);
      const float s = 1.0f / (1.0f + ::metal::fast::exp2(g * kNegLog2E));
      out[i] = static_cast<T>(g * s * u);
    }
  }
}

// 128-bit (8-element) vectorized SwiGLU for 16-bit half/bfloat when aligned.
template <typename T>
kernel void fused_swiglu_fwd_v8(
    device T* out [[buffer(0)]],
    device const T* gate [[buffer(1)]],
    device const T* up [[buffer(2)]],
    constant uint& vec8_count [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
  if (idx >= vec8_count) {
    return;
  }
  constexpr float kNegLog2E = -1.4426950408889634f;
  const ulong off = ulong(idx) * 8ul;
  float4 g0, g1, u0, u1;
  tri_load8_f32(gate + off, g0, g1);
  tri_load8_f32(up + off, u0, u1);
  const float4 s0 = 1.0f / (1.0f + ::metal::fast::exp2(g0 * kNegLog2E));
  const float4 s1 = 1.0f / (1.0f + ::metal::fast::exp2(g1 * kNegLog2E));
  tri_store8_f32(out + off, g0 * s0 * u0, g1 * s1 * u1);
}

template <typename T>
kernel void fused_swiglu_bwd(
    device T* grad_gate [[buffer(0)]],
    device T* grad_up [[buffer(1)]],
    device const T* grad_out [[buffer(2)]],
    device const T* gate [[buffer(3)]],
    device const T* up [[buffer(4)]],
    constant uint& numel [[buffer(5)]],
    uint idx [[thread_position_in_grid]]) {
  if (idx >= numel) {
    return;
  }
  const float dy = static_cast<float>(grad_out[idx]);
  const float g = static_cast<float>(gate[idx]);
  const float u = static_cast<float>(up[idx]);
  const float s = 1.0f / (1.0f + ::metal::exp(-g));
  const float silu_g = g * s;
  const float dsilu = s * (1.0f + g * (1.0f - s));
  grad_gate[idx] = static_cast<T>(dy * u * dsilu);
  grad_up[idx] = static_cast<T>(dy * silu_g);
}

struct SiluAndMul2DParams {
  uint rows;
  uint half_width;
  uint vec_cols;
  uint pad;
};

// Zero-division 2D 128-bit vectorized SiLU-and-mul (8 elems/thread for 16-bit).
template <typename T>
kernel void silu_and_mul_fwd_2d_v8(
    device T* out [[buffer(0)]],
    device const T* input [[buffer(1)]],
    constant SiluAndMul2DParams& p [[buffer(2)]],
    uint2 pos [[thread_position_in_grid]]) {
  if (pos.x >= p.vec_cols || pos.y >= p.rows) {
    return;
  }
  constexpr float kNegLog2E = -1.4426950408889634f;
  const ulong col = ulong(pos.x) * 8ul;
  const ulong in_base = ulong(pos.y) * ulong(2u * p.half_width) + col;
  const ulong out_base = ulong(pos.y) * ulong(p.half_width) + col;
  float4 g0, g1, u0, u1;
  tri_load8_f32(input + in_base, g0, g1);
  tri_load8_f32(input + in_base + ulong(p.half_width), u0, u1);
  const float4 s0 = 1.0f / (1.0f + ::metal::fast::exp2(g0 * kNegLog2E));
  const float4 s1 = 1.0f / (1.0f + ::metal::fast::exp2(g1 * kNegLog2E));
  tri_store8_f32(out + out_base, g0 * s0 * u0, g1 * s1 * u1);
}

// Zero-division 2D vectorized SiLU-and-mul (4 elems/thread: 128-bit float4 or 64-bit 16-bit).
template <typename T>
kernel void silu_and_mul_fwd_2d_v4(
    device T* out [[buffer(0)]],
    device const T* input [[buffer(1)]],
    constant SiluAndMul2DParams& p [[buffer(2)]],
    uint2 pos [[thread_position_in_grid]]) {
  if (pos.x >= p.vec_cols || pos.y >= p.rows) {
    return;
  }
  constexpr float kNegLog2E = -1.4426950408889634f;
  const ulong col = ulong(pos.x) * 4ul;
  const ulong in_base = ulong(pos.y) * ulong(2u * p.half_width) + col;
  const ulong out_base = ulong(pos.y) * ulong(p.half_width) + col;
  const float4 g = tri_load4_f32(input + in_base);
  const float4 u = tri_load4_f32(input + in_base + ulong(p.half_width));
  const float4 s = 1.0f / (1.0f + ::metal::fast::exp2(g * kNegLog2E));
  tri_store4_f32(out + out_base, g * s * u);
}

template <typename T>
kernel void silu_and_mul_fwd(
    device T* out [[buffer(0)]],
    device const T* input [[buffer(1)]],
    constant uint& out_numel [[buffer(2)]],
    constant uint& half_width [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
  if (idx >= out_numel) {
    return;
  }
  constexpr float kNegLog2E = -1.4426950408889634f;
  const uint row = idx / half_width;
  const uint col = idx - row * half_width;
  const ulong base = ulong(row) * ulong(2u * half_width) + ulong(col);
  const float g = static_cast<float>(input[base]);
  const float u = static_cast<float>(input[base + half_width]);
  const float s = 1.0f / (1.0f + ::metal::fast::exp2(g * kNegLog2E));
  out[idx] = static_cast<T>(g * s * u);
}

template <typename T>
kernel void silu_and_mul_bwd(
    device T* grad_in [[buffer(0)]],
    device const T* grad_out [[buffer(1)]],
    device const T* input [[buffer(2)]],
    constant uint& out_numel [[buffer(3)]],
    constant uint& half_width [[buffer(4)]],
    uint idx [[thread_position_in_grid]]) {
  if (idx >= out_numel) {
    return;
  }
  const uint row = idx / half_width;
  const uint col = idx - row * half_width;
  const ulong base = ulong(row) * ulong(2u * half_width) + ulong(col);
  const float dy = static_cast<float>(grad_out[idx]);
  const float g = static_cast<float>(input[base]);
  const float u = static_cast<float>(input[base + half_width]);
  const float s = 1.0f / (1.0f + ::metal::exp(-g));
  const float silu_g = g * s;
  const float dsilu = s * (1.0f + g * (1.0f - s));
  grad_in[base] = static_cast<T>(dy * u * dsilu);
  grad_in[base + half_width] = static_cast<T>(dy * silu_g);
}

#define REGISTER_SWIGLU(DTYPE)                                              \
  template [[host_name("fused_swiglu_fwd_" #DTYPE)]] kernel void            \
  fused_swiglu_fwd<DTYPE>(device DTYPE* out, device const DTYPE* gate,      \
                          device const DTYPE* up, constant uint& numel,     \
                          uint idx [[thread_position_in_grid]]);            \
  template [[host_name("fused_swiglu_fwd_v8_" #DTYPE)]] kernel void         \
  fused_swiglu_fwd_v8<DTYPE>(device DTYPE* out, device const DTYPE* gate,   \
                             device const DTYPE* up,                        \
                             constant uint& vec8_count,                     \
                             uint idx [[thread_position_in_grid]]);         \
  template [[host_name("fused_swiglu_bwd_" #DTYPE)]] kernel void            \
  fused_swiglu_bwd<DTYPE>(device DTYPE* grad_gate, device DTYPE* grad_up,   \
                          device const DTYPE* grad_out,                     \
                          device const DTYPE* gate,                         \
                          device const DTYPE* up, constant uint& numel,     \
                          uint idx [[thread_position_in_grid]]);            \
  template [[host_name("silu_and_mul_fwd_2d_v8_" #DTYPE)]] kernel void      \
  silu_and_mul_fwd_2d_v8<DTYPE>(device DTYPE* out,                          \
                                device const DTYPE* input,                  \
                                constant SiluAndMul2DParams& p,             \
                                uint2 pos [[thread_position_in_grid]]);     \
  template [[host_name("silu_and_mul_fwd_2d_v4_" #DTYPE)]] kernel void      \
  silu_and_mul_fwd_2d_v4<DTYPE>(device DTYPE* out,                          \
                                device const DTYPE* input,                  \
                                constant SiluAndMul2DParams& p,             \
                                uint2 pos [[thread_position_in_grid]]);     \
  template [[host_name("silu_and_mul_fwd_" #DTYPE)]] kernel void            \
  silu_and_mul_fwd<DTYPE>(device DTYPE* out, device const DTYPE* input,     \
                          constant uint& out_numel,                         \
                          constant uint& half_width,                        \
                          uint idx [[thread_position_in_grid]]);            \
  template [[host_name("silu_and_mul_bwd_" #DTYPE)]] kernel void            \
  silu_and_mul_bwd<DTYPE>(device DTYPE* grad_in,                            \
                          device const DTYPE* grad_out,                     \
                          device const DTYPE* input,                        \
                          constant uint& out_numel,                         \
                          constant uint& half_width,                        \
                          uint idx [[thread_position_in_grid]]);

REGISTER_SWIGLU(float)
REGISTER_SWIGLU(half)
REGISTER_SWIGLU(bfloat)

// ============================================================================
// Vision Spatial Ops: Upsample 2D (nearest/bilinear/bicubic) & grid_sampler_2d
// ============================================================================

struct Upsample2dParams {
  uint NC;
  uint in_H;
  uint in_W;
  uint out_H;
  uint out_W;
  uint align_corners;
  float scale_h;
  float scale_w;
};

inline float upsample_source_index(float scale, uint dst_idx,
                                   bool align_corners) {
  if (align_corners) {
    return scale * static_cast<float>(dst_idx);
  }
  const float src_idx = scale * (static_cast<float>(dst_idx) + 0.5f) - 0.5f;
  return src_idx < 0.0f ? 0.0f : src_idx;
}

inline float upsample_source_index_unclamped(float scale, uint dst_idx,
                                             bool align_corners) {
  if (align_corners) {
    return scale * static_cast<float>(dst_idx);
  }
  return scale * (static_cast<float>(dst_idx) + 0.5f) - 0.5f;
}

template <typename T>
kernel void upsample_nearest2d_kernel(
    device T* out [[buffer(0)]],
    device const T* src [[buffer(1)]],
    constant Upsample2dParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
  const ulong out_hw = ulong(p.out_H) * ulong(p.out_W);
  const ulong total = ulong(p.NC) * out_hw;
  if (ulong(idx) >= total) {
    return;
  }
  const uint nc = uint(ulong(idx) / out_hw);
  const uint rem = uint(ulong(idx) - ulong(nc) * out_hw);
  const uint oh = rem / p.out_W;
  const uint ow = rem - oh * p.out_W;
  const uint ih = min(uint(::metal::floor(static_cast<float>(oh) * p.scale_h)),
                      p.in_H - 1u);
  const uint iw = min(uint(::metal::floor(static_cast<float>(ow) * p.scale_w)),
                      p.in_W - 1u);
  const ulong in_off =
      ulong(nc) * ulong(p.in_H) * ulong(p.in_W) + ulong(ih) * ulong(p.in_W) + iw;
  out[idx] = src[in_off];
}

template <typename T>
kernel void upsample_bilinear2d_kernel(
    device T* out [[buffer(0)]],
    device const T* src [[buffer(1)]],
    constant Upsample2dParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
  const ulong out_hw = ulong(p.out_H) * ulong(p.out_W);
  const ulong total = ulong(p.NC) * out_hw;
  if (ulong(idx) >= total) {
    return;
  }
  const uint nc = uint(ulong(idx) / out_hw);
  const uint rem = uint(ulong(idx) - ulong(nc) * out_hw);
  const uint oh = rem / p.out_W;
  const uint ow = rem - oh * p.out_W;

  const float h_real = upsample_source_index(p.scale_h, oh, p.align_corners != 0);
  const float w_real = upsample_source_index(p.scale_w, ow, p.align_corners != 0);
  const uint h0 = min(uint(h_real), p.in_H - 1u);
  const uint h1 = min(h0 + 1u, p.in_H - 1u);
  const float h1l = (h0 == h1) ? 0.0f : (h_real - static_cast<float>(h0));
  const float h0l = 1.0f - h1l;

  const uint w0 = min(uint(w_real), p.in_W - 1u);
  const uint w1 = min(w0 + 1u, p.in_W - 1u);
  const float w1l = (w0 == w1) ? 0.0f : (w_real - static_cast<float>(w0));
  const float w0l = 1.0f - w1l;

  device const T* plane = src + ulong(nc) * ulong(p.in_H) * ulong(p.in_W);
  const float v00 = static_cast<float>(plane[ulong(h0) * p.in_W + w0]);
  const float v01 = static_cast<float>(plane[ulong(h0) * p.in_W + w1]);
  const float v10 = static_cast<float>(plane[ulong(h1) * p.in_W + w0]);
  const float v11 = static_cast<float>(plane[ulong(h1) * p.in_W + w1]);
  const float val = h0l * (w0l * v00 + w1l * v01) + h1l * (w0l * v10 + w1l * v11);
  out[idx] = static_cast<T>(val);
}

inline float cubic_w1(float x, float A) {
  return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
}

inline float cubic_w2(float x, float A) {
  return ((A * x - 5.0f * A) * x + 8.0f * A) * x - 4.0f * A;
}

inline float cubic_interp4(float x0, float x1, float x2, float x3, float t) {
  constexpr float A = -0.75f;
  const float c0 = cubic_w2(t + 1.0f, A);
  const float c1 = cubic_w1(t, A);
  const float c2 = cubic_w1(1.0f - t, A);
  const float c3 = cubic_w2(2.0f - t, A);
  return x0 * c0 + x1 * c1 + x2 * c2 + x3 * c3;
}

template <typename T>
kernel void upsample_bicubic2d_kernel(
    device T* out [[buffer(0)]],
    device const T* src [[buffer(1)]],
    constant Upsample2dParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
  const ulong out_hw = ulong(p.out_H) * ulong(p.out_W);
  const ulong total = ulong(p.NC) * out_hw;
  if (ulong(idx) >= total) {
    return;
  }
  const uint nc = uint(ulong(idx) / out_hw);
  const uint rem = uint(ulong(idx) - ulong(nc) * out_hw);
  const uint oh = rem / p.out_W;
  const uint ow = rem - oh * p.out_W;

  const float h_real =
      upsample_source_index_unclamped(p.scale_h, oh, p.align_corners != 0);
  const float w_real =
      upsample_source_index_unclamped(p.scale_w, ow, p.align_corners != 0);
  const int ih = int(::metal::floor(h_real));
  const int iw = int(::metal::floor(w_real));
  const float ty = h_real - static_cast<float>(ih);
  const float tx = w_real - static_cast<float>(iw);

  device const T* plane = src + ulong(nc) * ulong(p.in_H) * ulong(p.in_W);
  const int max_h = int(p.in_H) - 1;
  const int max_w = int(p.in_W) - 1;
  float col[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int y = clamp(ih - 1 + j, 0, max_h);
    const int x0 = clamp(iw - 1, 0, max_w);
    const int x1 = clamp(iw, 0, max_w);
    const int x2 = clamp(iw + 1, 0, max_w);
    const int x3 = clamp(iw + 2, 0, max_w);
    col[j] = cubic_interp4(static_cast<float>(plane[ulong(y) * p.in_W + x0]),
                           static_cast<float>(plane[ulong(y) * p.in_W + x1]),
                           static_cast<float>(plane[ulong(y) * p.in_W + x2]),
                           static_cast<float>(plane[ulong(y) * p.in_W + x3]),
                           tx);
  }
  out[idx] = static_cast<T>(cubic_interp4(col[0], col[1], col[2], col[3], ty));
}

struct GridSampler2dParams {
  uint N;
  uint C;
  uint in_H;
  uint in_W;
  uint out_H;
  uint out_W;
  uint interpolation_mode; // 0=bilinear, 1=nearest, 2=bicubic
  uint padding_mode;       // 0=zeros, 1=border, 2=reflection
  uint align_corners;
  uint pad;
};

inline float gs_unnormalize(float coord, int size, bool align_corners) {
  if (align_corners) {
    return ((coord + 1.0f) * 0.5f) * static_cast<float>(size - 1);
  }
  return ((coord + 1.0f) * static_cast<float>(size) - 1.0f) * 0.5f;
}

inline float gs_clip_coord(float in, int clip_limit) {
  return min(static_cast<float>(clip_limit - 1), max(in, 0.0f));
}

inline float gs_reflect_coord(float in, int twice_low, int twice_high) {
  if (twice_low == twice_high) {
    return 0.0f;
  }
  const float lo = static_cast<float>(twice_low) * 0.5f;
  const float span = static_cast<float>(twice_high - twice_low) * 0.5f;
  float x = ::metal::abs(in - lo);
  const float extra = ::metal::fmod(x, span);
  const int flips = int(::metal::floor(x / span));
  return (flips & 1) == 0 ? (extra + lo) : (span - extra + lo);
}

inline float gs_compute_source_index(float coord, int size, uint padding_mode,
                                     bool align_corners) {
  float c = gs_unnormalize(coord, size, align_corners);
  if (padding_mode == 1u) {
    c = gs_clip_coord(c, size);
  } else if (padding_mode == 2u) {
    if (align_corners) {
      c = gs_reflect_coord(c, 0, 2 * (size - 1));
    } else {
      c = gs_reflect_coord(c, -1, 2 * size - 1);
    }
    c = gs_clip_coord(c, size);
  }
  return c;
}

template <typename T>
inline float gs_get_bounded(device const T* plane, int x, int y, int W, int H,
                            uint padding_mode, bool align_corners) {
  float fx = static_cast<float>(x);
  float fy = static_cast<float>(y);
  if (padding_mode == 1u) {
    fx = gs_clip_coord(fx, W);
    fy = gs_clip_coord(fy, H);
  } else if (padding_mode == 2u) {
    if (align_corners) {
      fx = gs_clip_coord(gs_reflect_coord(fx, 0, 2 * (W - 1)), W);
      fy = gs_clip_coord(gs_reflect_coord(fy, 0, 2 * (H - 1)), H);
    } else {
      fx = gs_clip_coord(gs_reflect_coord(fx, -1, 2 * W - 1), W);
      fy = gs_clip_coord(gs_reflect_coord(fy, -1, 2 * H - 1), H);
    }
  }
  const int ix = int(fx);
  const int iy = int(fy);
  if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
    return static_cast<float>(plane[ulong(iy) * ulong(W) + ulong(ix)]);
  }
  return 0.0f;
}

template <typename T>
kernel void grid_sampler_2d_kernel(
    device T* output [[buffer(0)]],
    device const T* input [[buffer(1)]],
    device const T* grid [[buffer(2)]],
    constant GridSampler2dParams& p [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
  const ulong out_hw = ulong(p.out_H) * ulong(p.out_W);
  const ulong total = ulong(p.N) * out_hw;
  if (ulong(index) >= total) {
    return;
  }
  const uint n = uint(ulong(index) / out_hw);
  const uint rem = uint(ulong(index) - ulong(n) * out_hw);
  const uint h = rem / p.out_W;
  const uint w = rem - h * p.out_W;

  const float gx = static_cast<float>(grid[ulong(index) * 2ul]);
  const float gy = static_cast<float>(grid[ulong(index) * 2ul + 1ul]);
  const bool ac = (p.align_corners != 0u);
  const int H = int(p.in_H);
  const int W = int(p.in_W);

  device const T* inp_n = input + ulong(n) * ulong(p.C) * ulong(H) * ulong(W);
  device T* out_nhw = output + ulong(n) * ulong(p.C) * out_hw + ulong(h) * p.out_W + w;

  if (p.interpolation_mode == 0u) {
    const float ix = gs_compute_source_index(gx, W, p.padding_mode, ac);
    const float iy = gs_compute_source_index(gy, H, p.padding_mode, ac);
    const int ix_nw = int(::metal::floor(ix));
    const int iy_nw = int(::metal::floor(iy));
    const int ix_ne = ix_nw + 1;
    const int iy_sw = iy_nw + 1;
    const float nw = (static_cast<float>(ix_ne) - ix) * (static_cast<float>(iy_sw) - iy);
    const float ne = (ix - static_cast<float>(ix_nw)) * (static_cast<float>(iy_sw) - iy);
    const float sw = (static_cast<float>(ix_ne) - ix) * (iy - static_cast<float>(iy_nw));
    const float se = (ix - static_cast<float>(ix_nw)) * (iy - static_cast<float>(iy_nw));

    for (uint c = 0; c < p.C; ++c) {
      device const T* plane = inp_n + ulong(c) * ulong(H) * ulong(W);
      float acc = 0.0f;
      if (iy_nw >= 0 && iy_nw < H && ix_nw >= 0 && ix_nw < W) {
        acc += static_cast<float>(plane[ulong(iy_nw) * W + ix_nw]) * nw;
      }
      if (iy_nw >= 0 && iy_nw < H && ix_ne >= 0 && ix_ne < W) {
        acc += static_cast<float>(plane[ulong(iy_nw) * W + ix_ne]) * ne;
      }
      if (iy_sw >= 0 && iy_sw < H && ix_nw >= 0 && ix_nw < W) {
        acc += static_cast<float>(plane[ulong(iy_sw) * W + ix_nw]) * sw;
      }
      if (iy_sw >= 0 && iy_sw < H && ix_ne >= 0 && ix_ne < W) {
        acc += static_cast<float>(plane[ulong(iy_sw) * W + ix_ne]) * se;
      }
      out_nhw[ulong(c) * out_hw] = static_cast<T>(acc);
    }
  } else if (p.interpolation_mode == 1u) {
    const float ix = gs_compute_source_index(gx, W, p.padding_mode, ac);
    const float iy = gs_compute_source_index(gy, H, p.padding_mode, ac);
    const int ix_n = int(::metal::rint(ix));
    const int iy_n = int(::metal::rint(iy));
    for (uint c = 0; c < p.C; ++c) {
      device const T* plane = inp_n + ulong(c) * ulong(H) * ulong(W);
      T v = static_cast<T>(0.0f);
      if (iy_n >= 0 && iy_n < H && ix_n >= 0 && ix_n < W) {
        v = plane[ulong(iy_n) * W + ix_n];
      }
      out_nhw[ulong(c) * out_hw] = v;
    }
  } else {
    const float x = gs_unnormalize(gx, W, ac);
    const float y = gs_unnormalize(gy, H, ac);
    const int ix_nw = int(::metal::floor(x));
    const int iy_nw = int(::metal::floor(y));
    const float tx = x - static_cast<float>(ix_nw);
    const float ty = y - static_cast<float>(iy_nw);
    for (uint c = 0; c < p.C; ++c) {
      device const T* plane = inp_n + ulong(c) * ulong(H) * ulong(W);
      float coeffs[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        coeffs[i] = cubic_interp4(
            gs_get_bounded(plane, ix_nw - 1, iy_nw - 1 + i, W, H, p.padding_mode, ac),
            gs_get_bounded(plane, ix_nw + 0, iy_nw - 1 + i, W, H, p.padding_mode, ac),
            gs_get_bounded(plane, ix_nw + 1, iy_nw - 1 + i, W, H, p.padding_mode, ac),
            gs_get_bounded(plane, ix_nw + 2, iy_nw - 1 + i, W, H, p.padding_mode, ac),
            tx);
      }
      out_nhw[ulong(c) * out_hw] =
          static_cast<T>(cubic_interp4(coeffs[0], coeffs[1], coeffs[2], coeffs[3], ty));
    }
  }
}

#define REGISTER_VISION_SPATIAL(DTYPE)                                      \
  template [[host_name("upsample_nearest2d_" #DTYPE)]] kernel void          \
  upsample_nearest2d_kernel<DTYPE>(device DTYPE* out,                       \
                                   device const DTYPE* src,                 \
                                   constant Upsample2dParams& p,            \
                                   uint idx [[thread_position_in_grid]]);   \
  template [[host_name("upsample_bilinear2d_" #DTYPE)]] kernel void         \
  upsample_bilinear2d_kernel<DTYPE>(device DTYPE* out,                      \
                                    device const DTYPE* src,                \
                                    constant Upsample2dParams& p,           \
                                    uint idx [[thread_position_in_grid]]);  \
  template [[host_name("upsample_bicubic2d_" #DTYPE)]] kernel void          \
  upsample_bicubic2d_kernel<DTYPE>(device DTYPE* out,                       \
                                   device const DTYPE* src,                 \
                                   constant Upsample2dParams& p,            \
                                   uint idx [[thread_position_in_grid]]);   \
  template [[host_name("grid_sampler_2d_" #DTYPE)]] kernel void             \
  grid_sampler_2d_kernel<DTYPE>(device DTYPE* output,                       \
                                device const DTYPE* input,                  \
                                device const DTYPE* grid,                   \
                                constant GridSampler2dParams& p,            \
                                uint index [[thread_position_in_grid]]);

REGISTER_VISION_SPATIAL(float)
REGISTER_VISION_SPATIAL(half)
REGISTER_VISION_SPATIAL(bfloat)

// ============================================================================
// Vision Spatial Backward Ops: Upsample 2D BWD & grid_sampler_2d_backward
// ============================================================================

// Race-free gather backward for upsample_nearest2d: one thread per input pixel
// sums the exact rectangular output region that mapped to it.
template <typename T>
kernel void upsample_nearest2d_bwd_kernel(
    device T* grad_in [[buffer(0)]],
    device const T* grad_out [[buffer(1)]],
    constant Upsample2dParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
  const ulong in_hw = ulong(p.in_H) * ulong(p.in_W);
  const ulong total = ulong(p.NC) * in_hw;
  if (ulong(idx) >= total) {
    return;
  }
  const uint nc = uint(ulong(idx) / in_hw);
  const uint rem = uint(ulong(idx) - ulong(nc) * in_hw);
  const uint ih = rem / p.in_W;
  const uint iw = rem - ih * p.in_W;

  const uint sy0 = (p.out_H == p.in_H)
      ? ih
      : min(uint(::metal::ceil(static_cast<float>(ih) * p.scale_h)), p.out_H);
  const uint sy1 = (p.out_H == p.in_H)
      ? (ih + 1u)
      : min(uint(::metal::ceil(static_cast<float>(ih + 1u) * p.scale_h)),
            p.out_H);
  const uint sx0 = (p.out_W == p.in_W)
      ? iw
      : min(uint(::metal::ceil(static_cast<float>(iw) * p.scale_w)), p.out_W);
  const uint sx1 = (p.out_W == p.in_W)
      ? (iw + 1u)
      : min(uint(::metal::ceil(static_cast<float>(iw + 1u) * p.scale_w)),
            p.out_W);

  device const T* go_plane =
      grad_out + ulong(nc) * ulong(p.out_H) * ulong(p.out_W);
  float acc = 0.0f;
  for (uint y = sy0; y < sy1; ++y) {
    const ulong row_off = ulong(y) * ulong(p.out_W);
    for (uint x = sx0; x < sx1; ++x) {
      acc += static_cast<float>(go_plane[row_off + x]);
    }
  }
  grad_in[idx] = static_cast<T>(acc);
}

// Hardware FP32 atomic scatter backward for upsample_bilinear2d.
template <typename T>
kernel void upsample_bilinear2d_bwd_kernel(
    device atomic<float>* grad_in_f32 [[buffer(0)]],
    device const T* grad_out [[buffer(1)]],
    constant Upsample2dParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
  const ulong out_hw = ulong(p.out_H) * ulong(p.out_W);
  const ulong total = ulong(p.NC) * out_hw;
  if (ulong(idx) >= total) {
    return;
  }
  const uint nc = uint(ulong(idx) / out_hw);
  const uint rem = uint(ulong(idx) - ulong(nc) * out_hw);
  const uint oh = rem / p.out_W;
  const uint ow = rem - oh * p.out_W;

  const float h_real = upsample_source_index(p.scale_h, oh, p.align_corners != 0);
  const float w_real = upsample_source_index(p.scale_w, ow, p.align_corners != 0);
  const uint h0 = min(uint(h_real), p.in_H - 1u);
  const uint h1 = min(h0 + 1u, p.in_H - 1u);
  const float h1l = (h0 == h1) ? 0.0f : (h_real - static_cast<float>(h0));
  const float h0l = 1.0f - h1l;

  const uint w0 = min(uint(w_real), p.in_W - 1u);
  const uint w1 = min(w0 + 1u, p.in_W - 1u);
  const float w1l = (w0 == w1) ? 0.0f : (w_real - static_cast<float>(w0));
  const float w0l = 1.0f - w1l;

  const float go = static_cast<float>(grad_out[idx]);
  device atomic<float>* plane =
      grad_in_f32 + ulong(nc) * ulong(p.in_H) * ulong(p.in_W);
  atomic_fetch_add_explicit(
      plane + ulong(h0) * p.in_W + w0, h0l * w0l * go, memory_order_relaxed);
  atomic_fetch_add_explicit(
      plane + ulong(h0) * p.in_W + w1, h0l * w1l * go, memory_order_relaxed);
  atomic_fetch_add_explicit(
      plane + ulong(h1) * p.in_W + w0, h1l * w0l * go, memory_order_relaxed);
  atomic_fetch_add_explicit(
      plane + ulong(h1) * p.in_W + w1, h1l * w1l * go, memory_order_relaxed);
}

// Hardware FP32 atomic scatter backward for upsample_bicubic2d.
template <typename T>
kernel void upsample_bicubic2d_bwd_kernel(
    device atomic<float>* grad_in_f32 [[buffer(0)]],
    device const T* grad_out [[buffer(1)]],
    constant Upsample2dParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
  const ulong out_hw = ulong(p.out_H) * ulong(p.out_W);
  const ulong total = ulong(p.NC) * out_hw;
  if (ulong(idx) >= total) {
    return;
  }
  const uint nc = uint(ulong(idx) / out_hw);
  const uint rem = uint(ulong(idx) - ulong(nc) * out_hw);
  const uint oh = rem / p.out_W;
  const uint ow = rem - oh * p.out_W;

  const float h_real =
      upsample_source_index_unclamped(p.scale_h, oh, p.align_corners != 0);
  const float w_real =
      upsample_source_index_unclamped(p.scale_w, ow, p.align_corners != 0);
  const int ih = int(::metal::floor(h_real));
  const int iw = int(::metal::floor(w_real));
  const float ty = h_real - static_cast<float>(ih);
  const float tx = w_real - static_cast<float>(iw);

  constexpr float A = -0.75f;
  float yc[4] = {cubic_w2(ty + 1.0f, A), cubic_w1(ty, A),
                 cubic_w1(1.0f - ty, A), cubic_w2(2.0f - ty, A)};
  float xc[4] = {cubic_w2(tx + 1.0f, A), cubic_w1(tx, A),
                 cubic_w1(1.0f - tx, A), cubic_w2(2.0f - tx, A)};

  const float go = static_cast<float>(grad_out[idx]);
  device atomic<float>* plane =
      grad_in_f32 + ulong(nc) * ulong(p.in_H) * ulong(p.in_W);
  const int max_h = int(p.in_H) - 1;
  const int max_w = int(p.in_W) - 1;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int y = clamp(ih - 1 + i, 0, max_h);
    const float wy = go * yc[i];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int x = clamp(iw - 1 + j, 0, max_w);
      atomic_fetch_add_explicit(
          plane + ulong(y) * p.in_W + ulong(x), wy * xc[j],
          memory_order_relaxed);
    }
  }
}

struct GridSampler2dBwdParams {
  uint N;
  uint C;
  uint in_H;
  uint in_W;
  uint out_H;
  uint out_W;
  uint interpolation_mode;
  uint padding_mode;
  uint align_corners;
  uint need_gi;
  uint need_gg;
  uint pad;
};

inline float gs_unnormalize_set_grad(float coord, int size, bool align_corners,
                                     thread float& grad_in) {
  if (align_corners) {
    grad_in = static_cast<float>(size - 1) * 0.5f;
    return ((coord + 1.0f) * 0.5f) * static_cast<float>(size - 1);
  }
  grad_in = static_cast<float>(size) * 0.5f;
  return ((coord + 1.0f) * static_cast<float>(size) - 1.0f) * 0.5f;
}

inline float gs_clip_coord_set_grad(float in, int clip_limit,
                                    thread float& grad_in) {
  if (in <= 0.0f) {
    grad_in = 0.0f;
    return 0.0f;
  }
  const float hi = static_cast<float>(clip_limit - 1);
  if (in >= hi) {
    grad_in = 0.0f;
    return hi;
  }
  grad_in = 1.0f;
  return in;
}

inline float gs_reflect_coord_set_grad(float in, int twice_low, int twice_high,
                                       thread float& grad_in) {
  if (twice_low == twice_high) {
    grad_in = 0.0f;
    return 0.0f;
  }
  int grad_mult = 1;
  const float lo = static_cast<float>(twice_low) * 0.5f;
  const float span = static_cast<float>(twice_high - twice_low) * 0.5f;
  float x = in - lo;
  if (x < 0.0f) {
    grad_mult = -grad_mult;
    x = -x;
  }
  const float extra = ::metal::fmod(x, span);
  const int flips = int(::metal::floor(x / span));
  if ((flips & 1) == 0) {
    grad_in = static_cast<float>(grad_mult);
    return extra + lo;
  }
  grad_in = static_cast<float>(-grad_mult);
  return span - extra + lo;
}

inline float gs_compute_source_index_set_grad(float coord, int size,
                                              uint padding_mode,
                                              bool align_corners,
                                              thread float& grad_in) {
  float g_unnorm = 1.0f;
  float c = gs_unnormalize_set_grad(coord, size, align_corners, g_unnorm);
  if (padding_mode == 1u) {
    float g_clip = 1.0f;
    c = gs_clip_coord_set_grad(c, size, g_clip);
    grad_in = g_unnorm * g_clip;
  } else if (padding_mode == 2u) {
    float g_ref = 1.0f;
    if (align_corners) {
      c = gs_reflect_coord_set_grad(c, 0, 2 * (size - 1), g_ref);
    } else {
      c = gs_reflect_coord_set_grad(c, -1, 2 * size - 1, g_ref);
    }
    float g_clip = 1.0f;
    c = gs_clip_coord_set_grad(c, size, g_clip);
    grad_in = g_unnorm * g_ref * g_clip;
  } else {
    grad_in = g_unnorm;
  }
  return c;
}

inline float cubic_w1_grad(float x, float A) {
  return (3.0f * (A + 2.0f) * x - 2.0f * (A + 3.0f)) * x;
}

inline float cubic_w2_grad(float x, float A) {
  return (3.0f * A * x - 10.0f * A) * x + 8.0f * A;
}

template <typename T>
kernel void grid_sampler_2d_bwd_kernel(
    device atomic<float>* grad_in_f32 [[buffer(0)]],
    device T* grad_grid [[buffer(1)]],
    device const T* grad_out [[buffer(2)]],
    device const T* input [[buffer(3)]],
    device const T* grid [[buffer(4)]],
    constant GridSampler2dBwdParams& p [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
  const ulong out_hw = ulong(p.out_H) * ulong(p.out_W);
  const ulong total = ulong(p.N) * out_hw;
  if (ulong(index) >= total) {
    return;
  }
  const uint n = uint(ulong(index) / out_hw);
  const uint rem = uint(ulong(index) - ulong(n) * out_hw);
  const uint h = rem / p.out_W;
  const uint w = rem - h * p.out_W;

  const float gx = static_cast<float>(grid[ulong(index) * 2ul]);
  const float gy = static_cast<float>(grid[ulong(index) * 2ul + 1ul]);
  const bool ac = (p.align_corners != 0u);
  const bool need_gi = (p.need_gi != 0u);
  const bool need_gg = (p.need_gg != 0u);
  const int H = int(p.in_H);
  const int W = int(p.in_W);
  const ulong in_hw = ulong(H) * ulong(W);

  device const T* inp_n = input + ulong(n) * ulong(p.C) * in_hw;
  device atomic<float>* ginp_n = grad_in_f32 + ulong(n) * ulong(p.C) * in_hw;
  device const T* gout_nhw =
      grad_out + ulong(n) * ulong(p.C) * out_hw + ulong(h) * p.out_W + w;

  float gix_mult = 0.0f;
  float giy_mult = 0.0f;
  const float ix =
      gs_compute_source_index_set_grad(gx, W, p.padding_mode, ac, gix_mult);
  const float iy =
      gs_compute_source_index_set_grad(gy, H, p.padding_mode, ac, giy_mult);

  if (p.interpolation_mode == 0u) {
    const int ix_nw = int(::metal::floor(ix));
    const int iy_nw = int(::metal::floor(iy));
    const int ix_ne = ix_nw + 1;
    const int iy_sw = iy_nw + 1;
    const float nw = (static_cast<float>(ix_ne) - ix) * (static_cast<float>(iy_sw) - iy);
    const float ne = (ix - static_cast<float>(ix_nw)) * (static_cast<float>(iy_sw) - iy);
    const float sw = (static_cast<float>(ix_ne) - ix) * (iy - static_cast<float>(iy_nw));
    const float se = (ix - static_cast<float>(ix_nw)) * (iy - static_cast<float>(iy_nw));

    float gix = 0.0f;
    float giy = 0.0f;
    for (uint c = 0; c < p.C; ++c) {
      const float go = static_cast<float>(gout_nhw[ulong(c) * out_hw]);
      device const T* plane = inp_n + ulong(c) * in_hw;
      device atomic<float>* gplane = ginp_n + ulong(c) * in_hw;
      if (iy_nw >= 0 && iy_nw < H && ix_nw >= 0 && ix_nw < W) {
        if (need_gi) {
          atomic_fetch_add_explicit(
              gplane + ulong(iy_nw) * W + ix_nw, nw * go, memory_order_relaxed);
        }
        if (need_gg) {
          const float v = static_cast<float>(plane[ulong(iy_nw) * W + ix_nw]);
          gix -= v * (static_cast<float>(iy_sw) - iy) * go;
          giy -= v * (static_cast<float>(ix_ne) - ix) * go;
        }
      }
      if (iy_nw >= 0 && iy_nw < H && ix_ne >= 0 && ix_ne < W) {
        if (need_gi) {
          atomic_fetch_add_explicit(
              gplane + ulong(iy_nw) * W + ix_ne, ne * go, memory_order_relaxed);
        }
        if (need_gg) {
          const float v = static_cast<float>(plane[ulong(iy_nw) * W + ix_ne]);
          gix += v * (static_cast<float>(iy_sw) - iy) * go;
          giy -= v * (ix - static_cast<float>(ix_nw)) * go;
        }
      }
      if (iy_sw >= 0 && iy_sw < H && ix_nw >= 0 && ix_nw < W) {
        if (need_gi) {
          atomic_fetch_add_explicit(
              gplane + ulong(iy_sw) * W + ix_nw, sw * go, memory_order_relaxed);
        }
        if (need_gg) {
          const float v = static_cast<float>(plane[ulong(iy_sw) * W + ix_nw]);
          gix -= v * (iy - static_cast<float>(iy_nw)) * go;
          giy += v * (static_cast<float>(ix_ne) - ix) * go;
        }
      }
      if (iy_sw >= 0 && iy_sw < H && ix_ne >= 0 && ix_ne < W) {
        if (need_gi) {
          atomic_fetch_add_explicit(
              gplane + ulong(iy_sw) * W + ix_ne, se * go, memory_order_relaxed);
        }
        if (need_gg) {
          const float v = static_cast<float>(plane[ulong(iy_sw) * W + ix_ne]);
          gix += v * (iy - static_cast<float>(iy_nw)) * go;
          giy += v * (ix - static_cast<float>(ix_nw)) * go;
        }
      }
    }
    if (need_gg) {
      grad_grid[ulong(index) * 2ul] = static_cast<T>(gix_mult * gix);
      grad_grid[ulong(index) * 2ul + 1ul] = static_cast<T>(giy_mult * giy);
    }
  } else if (p.interpolation_mode == 1u) {
    if (need_gi) {
      const int ix_n = int(::metal::rint(ix));
      const int iy_n = int(::metal::rint(iy));
      if (iy_n >= 0 && iy_n < H && ix_n >= 0 && ix_n < W) {
        for (uint c = 0; c < p.C; ++c) {
          const float go = static_cast<float>(gout_nhw[ulong(c) * out_hw]);
          device atomic<float>* gplane = ginp_n + ulong(c) * in_hw;
          atomic_fetch_add_explicit(
              gplane + ulong(iy_n) * W + ix_n, go, memory_order_relaxed);
        }
      }
    }
    if (need_gg) {
      grad_grid[ulong(index) * 2ul] = static_cast<T>(0.0f);
      grad_grid[ulong(index) * 2ul + 1ul] = static_cast<T>(0.0f);
    }
  } else {
    // Bicubic backward.
    float bx_mult = 0.0f;
    float by_mult = 0.0f;
    const float x = gs_unnormalize_set_grad(gx, W, ac, bx_mult);
    const float y = gs_unnormalize_set_grad(gy, H, ac, by_mult);
    const int ix_nw = int(::metal::floor(x));
    const int iy_nw = int(::metal::floor(y));
    const float tx = x - static_cast<float>(ix_nw);
    const float ty = y - static_cast<float>(iy_nw);

    constexpr float A = -0.75f;
    const float xc[4] = {cubic_w2(tx + 1.0f, A), cubic_w1(tx, A),
                         cubic_w1(1.0f - tx, A), cubic_w2(2.0f - tx, A)};
    const float yc[4] = {cubic_w2(ty + 1.0f, A), cubic_w1(ty, A),
                         cubic_w1(1.0f - ty, A), cubic_w2(2.0f - ty, A)};
    const float xcg[4] = {cubic_w2_grad(tx + 1.0f, A), cubic_w1_grad(tx, A),
                          -cubic_w1_grad(1.0f - tx, A),
                          -cubic_w2_grad(2.0f - tx, A)};
    const float ycg[4] = {cubic_w2_grad(ty + 1.0f, A), cubic_w1_grad(ty, A),
                          -cubic_w1_grad(1.0f - ty, A),
                          -cubic_w2_grad(2.0f - ty, A)};

    float gix = 0.0f;
    float giy = 0.0f;
    for (uint c = 0; c < p.C; ++c) {
      const float go = static_cast<float>(gout_nhw[ulong(c) * out_hw]);
      device const T* plane = inp_n + ulong(c) * in_hw;
      device atomic<float>* gplane = ginp_n + ulong(c) * in_hw;
      for (int i = 0; i < 4; ++i) {
        const int sy_raw = iy_nw - 1 + i;
        for (int j = 0; j < 4; ++j) {
          const int sx_raw = ix_nw - 1 + j;
          if (need_gi) {
            float fx = static_cast<float>(sx_raw);
            float fy = static_cast<float>(sy_raw);
            if (p.padding_mode == 1u) {
              fx = gs_clip_coord(fx, W);
              fy = gs_clip_coord(fy, H);
            } else if (p.padding_mode == 2u) {
              if (ac) {
                fx = gs_clip_coord(gs_reflect_coord(fx, 0, 2 * (W - 1)), W);
                fy = gs_clip_coord(gs_reflect_coord(fy, 0, 2 * (H - 1)), H);
              } else {
                fx = gs_clip_coord(gs_reflect_coord(fx, -1, 2 * W - 1), W);
                fy = gs_clip_coord(gs_reflect_coord(fy, -1, 2 * H - 1), H);
              }
            }
            const int bix = int(fx);
            const int biy = int(fy);
            if (bix >= 0 && bix < W && biy >= 0 && biy < H) {
              atomic_fetch_add_explicit(
                  gplane + ulong(biy) * W + bix, go * yc[i] * xc[j],
                  memory_order_relaxed);
            }
          }
          if (need_gg) {
            const float v = gs_get_bounded(
                plane, sx_raw, sy_raw, W, H, p.padding_mode, ac);
            gix += v * go * yc[i] * xcg[j];
            giy += v * go * ycg[i] * xc[j];
          }
        }
      }
    }
    if (need_gg) {
      grad_grid[ulong(index) * 2ul] = static_cast<T>(bx_mult * gix);
      grad_grid[ulong(index) * 2ul + 1ul] = static_cast<T>(by_mult * giy);
    }
  }
}

#define REGISTER_VISION_SPATIAL_BWD(DTYPE)                                     \
  template [[host_name("upsample_nearest2d_bwd_" #DTYPE)]] kernel void         \
  upsample_nearest2d_bwd_kernel<DTYPE>(device DTYPE* grad_in,                  \
                                       device const DTYPE* grad_out,           \
                                       constant Upsample2dParams& p,           \
                                       uint idx [[thread_position_in_grid]]);  \
  template [[host_name("upsample_bilinear2d_bwd_" #DTYPE)]] kernel void        \
  upsample_bilinear2d_bwd_kernel<DTYPE>(device atomic<float>* grad_in_f32,     \
                                        device const DTYPE* grad_out,          \
                                        constant Upsample2dParams& p,          \
                                        uint idx [[thread_position_in_grid]]); \
  template [[host_name("upsample_bicubic2d_bwd_" #DTYPE)]] kernel void         \
  upsample_bicubic2d_bwd_kernel<DTYPE>(device atomic<float>* grad_in_f32,      \
                                       device const DTYPE* grad_out,           \
                                       constant Upsample2dParams& p,           \
                                       uint idx [[thread_position_in_grid]]);  \
  template [[host_name("grid_sampler_2d_bwd_" #DTYPE)]] kernel void            \
  grid_sampler_2d_bwd_kernel<DTYPE>(device atomic<float>* grad_in_f32,         \
                                    device DTYPE* grad_grid,                   \
                                    device const DTYPE* grad_out,              \
                                    device const DTYPE* input,                 \
                                    device const DTYPE* grid,                  \
                                    constant GridSampler2dBwdParams& p,        \
                                    uint index [[thread_position_in_grid]]);

REGISTER_VISION_SPATIAL_BWD(float)
REGISTER_VISION_SPATIAL_BWD(half)
REGISTER_VISION_SPATIAL_BWD(bfloat)

// ============================================================================
// Fused LSTM / GRU Cell Forward Kernels (1 dispatch per timestep)
// ============================================================================

inline float rnn_sigmoid(float x) {
  return 1.0f / (1.0f + ::metal::exp(-x));
}

template <typename T>
kernel void lstm_cell_fwd_kernel(
    device T* hy [[buffer(0)]],
    device T* cy [[buffer(1)]],
    device const T* igates [[buffer(2)]],
    device const T* hgates [[buffer(3)]],
    device const T* cx [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& H [[buffer(6)]],
    uint idx [[thread_position_in_grid]]) {
  const uint total = N * H;
  if (idx >= total) {
    return;
  }
  const uint n = idx / H;
  const uint h = idx - n * H;
  const ulong gbase = ulong(n) * ulong(4u * H) + ulong(h);
  const float i_g = rnn_sigmoid(
      static_cast<float>(igates[gbase]) + static_cast<float>(hgates[gbase]));
  const float f_g = rnn_sigmoid(
      static_cast<float>(igates[gbase + H]) +
      static_cast<float>(hgates[gbase + H]));
  const float g_g = ::metal::tanh(
      static_cast<float>(igates[gbase + 2u * H]) +
      static_cast<float>(hgates[gbase + 2u * H]));
  const float o_g = rnn_sigmoid(
      static_cast<float>(igates[gbase + 3u * H]) +
      static_cast<float>(hgates[gbase + 3u * H]));
  const float c_new = f_g * static_cast<float>(cx[idx]) + i_g * g_g;
  const float h_new = o_g * ::metal::tanh(c_new);
  hy[idx] = static_cast<T>(h_new);
  cy[idx] = static_cast<T>(c_new);
}

template <typename T>
kernel void gru_cell_fwd_kernel(
    device T* hy [[buffer(0)]],
    device const T* igates [[buffer(1)]],
    device const T* hgates [[buffer(2)]],
    device const T* hx [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& H [[buffer(5)]],
    uint idx [[thread_position_in_grid]]) {
  const uint total = N * H;
  if (idx >= total) {
    return;
  }
  const uint n = idx / H;
  const uint h = idx - n * H;
  const ulong gbase = ulong(n) * ulong(3u * H) + ulong(h);
  const float r_g = rnn_sigmoid(
      static_cast<float>(igates[gbase]) + static_cast<float>(hgates[gbase]));
  const float z_g = rnn_sigmoid(
      static_cast<float>(igates[gbase + H]) +
      static_cast<float>(hgates[gbase + H]));
  const float n_g = ::metal::tanh(
      static_cast<float>(igates[gbase + 2u * H]) +
      r_g * static_cast<float>(hgates[gbase + 2u * H]));
  const float h_old = static_cast<float>(hx[idx]);
  hy[idx] = static_cast<T>(n_g + z_g * (h_old - n_g));
}

template <typename T>
kernel void lstm_fused_cell_fwd_ws_kernel(
    device T* hy [[buffer(0)]],
    device T* cy [[buffer(1)]],
    device T* ws [[buffer(2)]],
    const device T* igates [[buffer(3)]],
    const device T* hgates [[buffer(4)]],
    const device T* cx [[buffer(5)]],
    const device T* bias_i [[buffer(6)]],
    const device T* bias_h [[buffer(7)]],
    constant uint& N [[buffer(8)]],
    constant uint& H [[buffer(9)]],
    constant uint& flags [[buffer(10)]],
    uint idx [[thread_position_in_grid]]) {
  const uint total = N * H;
  if (idx >= total) {
    return;
  }
  const uint n = idx / H;
  const uint h = idx - n * H;
  const ulong gbase = ulong(n) * ulong(4u * H) + ulong(h);
  float g0 = static_cast<float>(igates[gbase]);
  float g1 = static_cast<float>(igates[gbase + H]);
  float g2 = static_cast<float>(igates[gbase + 2u * H]);
  float g3 = static_cast<float>(igates[gbase + 3u * H]);
  if (flags & 1u) {
    g0 += static_cast<float>(hgates[gbase]);
    g1 += static_cast<float>(hgates[gbase + H]);
    g2 += static_cast<float>(hgates[gbase + 2u * H]);
    g3 += static_cast<float>(hgates[gbase + 3u * H]);
  }
  if (flags & 2u) {
    g0 += static_cast<float>(bias_i[h]);
    g1 += static_cast<float>(bias_i[h + H]);
    g2 += static_cast<float>(bias_i[h + 2u * H]);
    g3 += static_cast<float>(bias_i[h + 3u * H]);
  }
  if (flags & 4u) {
    g0 += static_cast<float>(bias_h[h]);
    g1 += static_cast<float>(bias_h[h + H]);
    g2 += static_cast<float>(bias_h[h + 2u * H]);
    g3 += static_cast<float>(bias_h[h + 3u * H]);
  }
  const float i_g = rnn_sigmoid(g0);
  const float f_g = rnn_sigmoid(g1);
  const float g_g = ::metal::tanh(g2);
  const float o_g = rnn_sigmoid(g3);
  const float c_new = f_g * static_cast<float>(cx[idx]) + i_g * g_g;
  const float h_new = o_g * ::metal::tanh(c_new);
  hy[idx] = static_cast<T>(h_new);
  cy[idx] = static_cast<T>(c_new);
  ws[gbase] = static_cast<T>(i_g);
  ws[gbase + H] = static_cast<T>(f_g);
  ws[gbase + 2u * H] = static_cast<T>(g_g);
  ws[gbase + 3u * H] = static_cast<T>(o_g);
}

template <typename T>
kernel void lstm_fused_cell_bwd_kernel(
    device T* dgates [[buffer(0)]],
    device T* dcx [[buffer(1)]],
    const device T* ghy [[buffer(2)]],
    const device T* gcy [[buffer(3)]],
    const device T* cx [[buffer(4)]],
    const device T* cy [[buffer(5)]],
    const device T* ws [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& H [[buffer(8)]],
    constant uint& flags [[buffer(9)]],
    uint idx [[thread_position_in_grid]]) {
  const uint total = N * H;
  if (idx >= total) {
    return;
  }
  const uint n = idx / H;
  const uint h = idx - n * H;
  const ulong gbase = ulong(n) * ulong(4u * H) + ulong(h);
  const float i_g = static_cast<float>(ws[gbase]);
  const float f_g = static_cast<float>(ws[gbase + H]);
  const float g_g = static_cast<float>(ws[gbase + 2u * H]);
  const float o_g = static_cast<float>(ws[gbase + 3u * H]);
  const float gh = (flags & 1u) ? static_cast<float>(ghy[idx]) : 0.0f;
  const float gc = (flags & 2u) ? static_cast<float>(gcy[idx]) : 0.0f;
  const float tc = ::metal::tanh(static_cast<float>(cy[idx]));
  const float dc = gc + gh * o_g * (1.0f - tc * tc);
  const float di = dc * g_g * i_g * (1.0f - i_g);
  const float df = dc * static_cast<float>(cx[idx]) * f_g * (1.0f - f_g);
  const float dg = dc * i_g * (1.0f - g_g * g_g);
  const float do_ = gh * tc * o_g * (1.0f - o_g);
  dgates[gbase] = static_cast<T>(di);
  dgates[gbase + H] = static_cast<T>(df);
  dgates[gbase + 2u * H] = static_cast<T>(dg);
  dgates[gbase + 3u * H] = static_cast<T>(do_);
  dcx[idx] = static_cast<T>(dc * f_g);
}

#define REGISTER_RNN_CELLS(DTYPE)                                           \
  template [[host_name("lstm_cell_fwd_" #DTYPE)]] kernel void               \
  lstm_cell_fwd_kernel<DTYPE>(device DTYPE* hy, device DTYPE* cy,           \
                              device const DTYPE* igates,                   \
                              device const DTYPE* hgates,                   \
                              device const DTYPE* cx, constant uint& N,     \
                              constant uint& H,                             \
                              uint idx [[thread_position_in_grid]]);        \
  template [[host_name("gru_cell_fwd_" #DTYPE)]] kernel void                \
  gru_cell_fwd_kernel<DTYPE>(device DTYPE* hy, device const DTYPE* igates,  \
                             device const DTYPE* hgates,                    \
                             device const DTYPE* hx, constant uint& N,      \
                             constant uint& H,                              \
                             uint idx [[thread_position_in_grid]]);         \
  template [[host_name("lstm_fused_cell_fwd_ws_" #DTYPE)]] kernel void      \
  lstm_fused_cell_fwd_ws_kernel<DTYPE>(                                     \
      device DTYPE* hy, device DTYPE* cy, device DTYPE* ws,                 \
      const device DTYPE* igates, const device DTYPE* hgates,               \
      const device DTYPE* cx, const device DTYPE* bias_i,                   \
      const device DTYPE* bias_h, constant uint& N, constant uint& H,       \
      constant uint& flags, uint idx [[thread_position_in_grid]]);          \
  template [[host_name("lstm_fused_cell_bwd_" #DTYPE)]] kernel void         \
  lstm_fused_cell_bwd_kernel<DTYPE>(                                        \
      device DTYPE* dgates, device DTYPE* dcx, const device DTYPE* ghy,     \
      const device DTYPE* gcy, const device DTYPE* cx,                      \
      const device DTYPE* cy, const device DTYPE* ws, constant uint& N,     \
      constant uint& H, constant uint& flags,                               \
      uint idx [[thread_position_in_grid]]);

REGISTER_RNN_CELLS(float)
REGISTER_RNN_CELLS(half)
REGISTER_RNN_CELLS(bfloat)

// ============================================================================
// Dynamic / MoE Routing Ops: nonzero & bincount
// ============================================================================

template <typename T>
inline bool is_nonzero_elem(T v) {
  return v != static_cast<T>(0);
}

inline bool is_nonzero_elem(half v) { return static_cast<float>(v) != 0.0f; }
inline bool is_nonzero_elem(bfloat v) { return static_cast<float>(v) != 0.0f; }
inline bool is_nonzero_elem(bool v) { return v; }

template <typename T>
kernel void nonzero_flag_kernel(
    device uint* flags [[buffer(0)]],
    device const T* src [[buffer(1)]],
    constant uint& numel [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
  if (idx < numel) {
    flags[idx] = is_nonzero_elem(src[idx]) ? 1u : 0u;
  }
}

kernel void nonzero_scatter_coords(
    device long* out_coords [[buffer(0)]],
    device const uint* flags [[buffer(1)]],
    device const uint* prefix [[buffer(2)]],
    constant uint& numel [[buffer(3)]],
    constant uint& ndim [[buffer(4)]],
    constant uint* sizes [[buffer(5)]],
    uint idx [[thread_position_in_grid]]) {
  if (idx >= numel || flags[idx] == 0u) {
    return;
  }
  const uint row = prefix[idx] - 1u;
  uint rem = idx;
  device long* dst = out_coords + ulong(row) * ulong(ndim);
  for (int d = int(ndim) - 1; d >= 0; --d) {
    const uint s = sizes[d];
    dst[d] = static_cast<long>(rem % s);
    rem /= s;
  }
}

#define REGISTER_NONZERO_FLAG(DTYPE)                                        \
  template [[host_name("nonzero_flag_" #DTYPE)]] kernel void                \
  nonzero_flag_kernel<DTYPE>(device uint* flags, device const DTYPE* src,   \
                             constant uint& numel,                          \
                             uint idx [[thread_position_in_grid]]);

REGISTER_NONZERO_FLAG(float)
REGISTER_NONZERO_FLAG(half)
REGISTER_NONZERO_FLAG(bfloat)
REGISTER_NONZERO_FLAG(long)
REGISTER_NONZERO_FLAG(int)
REGISTER_NONZERO_FLAG(short)
REGISTER_NONZERO_FLAG(char)
REGISTER_NONZERO_FLAG(uchar)
REGISTER_NONZERO_FLAG(bool)

// Bincount (unweighted: atomic_uint -> int64; weighted: atomic CAS float32).
template <typename IdxT>
kernel void bincount_unweighted_kernel(
    device atomic_uint* counts [[buffer(0)]],
    device const IdxT* input [[buffer(1)]],
    constant uint& numel [[buffer(2)]],
    constant uint& nbins [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
  if (idx >= numel) {
    return;
  }
  const long v = static_cast<long>(input[idx]);
  if (v >= 0L && ulong(v) < ulong(nbins)) {
    atomic_fetch_add_explicit(&counts[uint(v)], 1u, memory_order_relaxed);
  }
}

kernel void bincount_u32_to_i64(
    device long* out [[buffer(0)]],
    device const uint* counts [[buffer(1)]],
    constant uint& nbins [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
  if (idx < nbins) {
    out[idx] = static_cast<long>(counts[idx]);
  }
}

inline void atomic_add_float(device atomic_uint* addr, float val) {
  uint old_bits = atomic_load_explicit(addr, memory_order_relaxed);
  while (true) {
    const float next_val = as_type<float>(old_bits) + val;
    const uint new_bits = as_type<uint>(next_val);
    if (atomic_compare_exchange_weak_explicit(
            addr, &old_bits, new_bits, memory_order_relaxed,
            memory_order_relaxed)) {
      break;
    }
  }
}

template <typename IdxT, typename WT>
kernel void bincount_weighted_kernel(
    device atomic_uint* out_bits [[buffer(0)]],
    device const IdxT* input [[buffer(1)]],
    device const WT* weights [[buffer(2)]],
    constant uint& numel [[buffer(3)]],
    constant uint& nbins [[buffer(4)]],
    uint idx [[thread_position_in_grid]]) {
  if (idx >= numel) {
    return;
  }
  const long v = static_cast<long>(input[idx]);
  if (v >= 0L && ulong(v) < ulong(nbins)) {
    atomic_add_float(&out_bits[uint(v)], static_cast<float>(weights[idx]));
  }
}

#define REGISTER_BINCOUNT_IDX(IDXT)                                         \
  template [[host_name("bincount_unweighted_" #IDXT)]] kernel void          \
  bincount_unweighted_kernel<IDXT>(device atomic_uint* counts,              \
                                   device const IDXT* input,                \
                                   constant uint& numel,                    \
                                   constant uint& nbins,                    \
                                   uint idx [[thread_position_in_grid]]);   \
  template [[host_name("bincount_weighted_" #IDXT "_float")]] kernel void   \
  bincount_weighted_kernel<IDXT, float>(device atomic_uint* out_bits,       \
                                        device const IDXT* input,           \
                                        device const float* weights,        \
                                        constant uint& numel,               \
                                        constant uint& nbins,               \
                                        uint idx [[thread_position_in_grid]]); \
  template [[host_name("bincount_weighted_" #IDXT "_half")]] kernel void    \
  bincount_weighted_kernel<IDXT, half>(device atomic_uint* out_bits,        \
                                       device const IDXT* input,            \
                                       device const half* weights,          \
                                       constant uint& numel,                \
                                       constant uint& nbins,                \
                                       uint idx [[thread_position_in_grid]]); \
  template [[host_name("bincount_weighted_" #IDXT "_bfloat")]] kernel void  \
  bincount_weighted_kernel<IDXT, bfloat>(device atomic_uint* out_bits,      \
                                         device const IDXT* input,          \
                                         device const bfloat* weights,      \
                                         constant uint& numel,              \
                                         constant uint& nbins,              \
                                         uint idx [[thread_position_in_grid]]);

REGISTER_BINCOUNT_IDX(long)
REGISTER_BINCOUNT_IDX(int)
REGISTER_BINCOUNT_IDX(short)
REGISTER_BINCOUNT_IDX(char)
REGISTER_BINCOUNT_IDX(uchar)

// Single-launch minmax reduction for bincount (1 kernel + 1 read of 2 longs).
template <typename IdxT>
kernel void bincount_minmax_kernel(
    device long* out_minmax [[buffer(0)]],
    device const IdxT* input [[buffer(1)]],
    constant uint& numel [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]]) {
  threadgroup long sh_min[256];
  threadgroup long sh_max[256];
  long lo = 9223372036854775807L;
  long hi = -9223372036854775807L - 1L;
  for (uint i = tid; i < numel; i += tptg) {
    const long v = static_cast<long>(input[i]);
    lo = min(lo, v);
    hi = max(hi, v);
  }
  sh_min[tid] = lo;
  sh_max[tid] = hi;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = tptg >> 1u; stride > 0u; stride >>= 1u) {
    if (tid < stride) {
      sh_min[tid] = min(sh_min[tid], sh_min[tid + stride]);
      sh_max[tid] = max(sh_max[tid], sh_max[tid + stride]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    out_minmax[0] = sh_min[0];
    out_minmax[1] = sh_max[0];
  }
}

#define REGISTER_BINCOUNT_MINMAX(IDXT)                                      \
  template [[host_name("bincount_minmax_" #IDXT)]] kernel void              \
  bincount_minmax_kernel<IDXT>(device long* out_minmax,                     \
                               device const IDXT* input,                    \
                               constant uint& numel,                        \
                               uint tid [[thread_position_in_threadgroup]], \
                               uint tptg [[threads_per_threadgroup]]);

REGISTER_BINCOUNT_MINMAX(long)
REGISTER_BINCOUNT_MINMAX(int)
REGISTER_BINCOUNT_MINMAX(short)
REGISTER_BINCOUNT_MINMAX(char)
REGISTER_BINCOUNT_MINMAX(uchar)

// ============================================================================
// Graph-Safe In-Place KV Cache Update (_kv_cache_update)
// ============================================================================

struct KvCacheUpdateParams {
  uint B;
  uint Hkv;
  uint T_new;
  uint MaxT;
  uint D;
  uint per_batch;
  ulong k_s0;
  ulong k_s1;
  ulong k_s2;
  ulong v_s0;
  ulong v_s1;
  ulong v_s2;
};

template <typename T>
kernel void kv_cache_update_kernel(
    device T* k_cache [[buffer(0)]],
    device T* v_cache [[buffer(1)]],
    device const T* k_new [[buffer(2)]],
    device const T* v_new [[buffer(3)]],
    device const long* cache_pos [[buffer(4)]],
    constant KvCacheUpdateParams& p [[buffer(5)]],
    uint idx [[thread_position_in_grid]]) {
  const ulong total = ulong(p.B) * ulong(p.Hkv) * ulong(p.T_new) * ulong(p.D);
  if (ulong(idx) >= total) {
    return;
  }
  const uint d = idx % p.D;
  uint rem = idx / p.D;
  const uint t = rem % p.T_new;
  rem /= p.T_new;
  const uint h = rem % p.Hkv;
  const uint b = rem / p.Hkv;

  const long pos = p.per_batch != 0u ? cache_pos[b] : cache_pos[0];
  const long dst_t = pos + long(t);
  if (dst_t < 0L || dst_t >= long(p.MaxT)) {
    return;
  }
  const ulong k_off = ulong(b) * p.k_s0 + ulong(h) * p.k_s1 +
                      ulong(dst_t) * p.k_s2 + ulong(d);
  const ulong v_off = ulong(b) * p.v_s0 + ulong(h) * p.v_s1 +
                      ulong(dst_t) * p.v_s2 + ulong(d);
  k_cache[k_off] = k_new[idx];
  v_cache[v_off] = v_new[idx];
}

#define REGISTER_KV_CACHE_UPDATE(DTYPE)                                     \
  template [[host_name("kv_cache_update_" #DTYPE)]] kernel void             \
  kv_cache_update_kernel<DTYPE>(device DTYPE* k_cache,                      \
                                device DTYPE* v_cache,                      \
                                device const DTYPE* k_new,                  \
                                device const DTYPE* v_new,                  \
                                device const long* cache_pos,               \
                                constant KvCacheUpdateParams& p,            \
                                uint idx [[thread_position_in_grid]]);

REGISTER_KV_CACHE_UPDATE(float)
REGISTER_KV_CACHE_UPDATE(half)
REGISTER_KV_CACHE_UPDATE(bfloat)

// ============================================================================
// Single-Token GatedDeltaNet Decode Kernels:
//   gdn_conv1d_silu_step & gdn_decode_step (Metal 4 Graph-capturable!)
// ============================================================================

inline float gdn_load_f32_kind(device const uchar* ptr, uint kind, ulong idx) {
  if (kind == 0u) {
    return reinterpret_cast<device const float*>(ptr)[idx];
  }
  if (kind == 1u) {
    return static_cast<float>(reinterpret_cast<device const half*>(ptr)[idx]);
  }
  return static_cast<float>(reinterpret_cast<device const bfloat*>(ptr)[idx]);
}

inline bool gdn_read_active_flag(device const uchar* ptr, uint kind, ulong b) {
  if (kind == 0u) {
    return true;
  }
  if (kind == 1u) {
    return ptr[b] != 0;
  }
  if (kind == 2u) {
    return reinterpret_cast<device const int*>(ptr)[b] != 0;
  }
  if (kind == 3u) {
    return reinterpret_cast<device const long*>(ptr)[b] != 0L;
  }
  if (kind == 4u) {
    return reinterpret_cast<device const float*>(ptr)[b] != 0.0f;
  }
  if (kind == 5u) {
    return static_cast<float>(reinterpret_cast<device const half*>(ptr)[b]) != 0.0f;
  }
  return static_cast<float>(reinterpret_cast<device const bfloat*>(ptr)[b]) != 0.0f;
}

struct GdnConv1dStepParams {
  uint B;
  uint C;
  uint K;
  uint w_kind;
  uint has_bias;
  uint b_kind;
  uint mask_kind;
  uint pad;
};

template <typename T>
kernel void gdn_conv1d_silu_step_kernel(
    device T* conv_state [[buffer(0)]],
    device const T* x [[buffer(1)]],
    device const uchar* weight [[buffer(2)]],
    device const uchar* bias [[buffer(3)]],
    device const uchar* active_mask [[buffer(4)]],
    device T* out [[buffer(5)]],
    constant GdnConv1dStepParams& p [[buffer(6)]],
    uint idx [[thread_position_in_grid]]) {
  const ulong total = ulong(p.B) * ulong(p.C);
  if (ulong(idx) >= total) {
    return;
  }
  const uint b = idx / p.C;
  const uint c = idx - b * p.C;
  const uint km1 = p.K - 1u;
  const bool active = gdn_read_active_flag(active_mask, p.mask_kind, ulong(b));
  const float x_val = active ? static_cast<float>(x[idx]) : 0.0f;

  device T* st = conv_state + ulong(idx) * ulong(km1);
  const ulong w_base = ulong(c) * ulong(p.K);
  float acc = (p.has_bias != 0u)
      ? gdn_load_f32_kind(bias, p.b_kind, ulong(c))
      : 0.0f;
  float hist[8];
  for (uint j = 0u; j < km1; ++j) {
    hist[j] = static_cast<float>(st[j]);
    acc = ::metal::fma(hist[j], gdn_load_f32_kind(weight, p.w_kind, w_base + j),
                       acc);
  }
  acc = ::metal::fma(x_val, gdn_load_f32_kind(weight, p.w_kind, w_base + km1),
                     acc);
  const float silu_v = acc / (1.0f + ::metal::exp(-acc));
  out[idx] = static_cast<T>(silu_v);

  if (active && km1 > 0u) {
    for (uint j = 0u; j + 1u < km1; ++j) {
      st[j] = static_cast<T>(hist[j + 1u]);
    }
    st[km1 - 1u] = static_cast<T>(x_val);
  }
}

struct GdnDecodeStepParams {
  uint H_k;
  uint H_v;
  uint key_repeat;
  uint D_k;
  uint D_v;
  uint a_kind;
  uint b_kind;
  uint A_log_kind;
  uint dt_bias_kind;
  uint norm_w_kind;
  uint mask_kind;
  uint output_gate_sigmoid;
  float scale;
  float eps;
};

template <typename T>
kernel void gdn_decode_step_kernel(
    device const T* q [[buffer(0)]],
    device const T* k [[buffer(1)]],
    device const T* v [[buffer(2)]],
    device const uchar* a_ptr [[buffer(3)]],
    device const uchar* b_ptr [[buffer(4)]],
    device const uchar* A_log_ptr [[buffer(5)]],
    device const uchar* dt_bias_ptr [[buffer(6)]],
    device float* state [[buffer(7)]],
    device const uchar* norm_w_ptr [[buffer(8)]],
    device const T* z [[buffer(9)]],
    device const uchar* active_mask [[buffer(10)]],
    device T* out [[buffer(11)]],
    constant GdnDecodeStepParams& p [[buffer(12)]],
    uint bh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  const uint b = bh / p.H_v;
  const uint hv = bh - b * p.H_v;
  const uint hk = hv / p.key_repeat;
  const uint tx = tid & 127u;
  const uint ty = tid >> 7u;
  const bool active = gdn_read_active_flag(active_mask, p.mask_kind, ulong(b));

  threadgroup float sq[128];
  threadgroup float sk[128];
  threadgroup float s_mem[4][128];
  threadgroup float s_out[4][128];
  threadgroup float s_red[128];

  const ulong qk_base = (ulong(b) * ulong(p.H_k) + ulong(hk)) * ulong(p.D_k);
  float qv = 0.0f;
  float kv = 0.0f;
  if (ty == 0u) {
    if (tx < p.D_k) {
      qv = static_cast<float>(q[qk_base + tx]);
      kv = static_cast<float>(k[qk_base + tx]);
    }
    s_red[tx] = qv * qv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = 64u; off > 0u; off >>= 1u) {
    if (ty == 0u && tx < off) {
      s_red[tx] += s_red[tx + off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (ty == 0u) {
    const float q_inv = ::metal::rsqrt(s_red[0] + 1e-6f) * p.scale;
    sq[tx] = (tx < p.D_k) ? (qv * q_inv) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (ty == 0u) {
    s_red[tx] = kv * kv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = 64u; off > 0u; off >>= 1u) {
    if (ty == 0u && tx < off) {
      s_red[tx] += s_red[tx + off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (ty == 0u) {
    const float k_inv = active ? ::metal::rsqrt(s_red[0] + 1e-6f) : 0.0f;
    sk[tx] = (tx < p.D_k) ? (kv * k_inv) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float a_val = gdn_load_f32_kind(a_ptr, p.a_kind, ulong(bh)) +
                      gdn_load_f32_kind(dt_bias_ptr, p.dt_bias_kind, ulong(hv));
  const float sp = (a_val > 20.0f) ? a_val : ::metal::log(1.0f + ::metal::exp(a_val));
  const float log_decay =
      active ? (-::metal::exp(gdn_load_f32_kind(A_log_ptr, p.A_log_kind, ulong(hv))) * sp)
             : 0.0f;
  const float decay = ::metal::exp(log_decay);
  const float b_val = gdn_load_f32_kind(b_ptr, p.b_kind, ulong(bh));
  const float beta = active ? (1.0f / (1.0f + ::metal::exp(-b_val))) : 0.0f;

  device float* st_ptr = state + ulong(bh) * ulong(p.D_k) * ulong(p.D_v);
  float s_reg[32];
  float mem_part = 0.0f;
  const uint row_base = ty * 32u;
  if (tx < p.D_v) {
#pragma unroll
    for (uint r = 0u; r < 32u; ++r) {
      const uint row = row_base + r;
      if (row < p.D_k) {
        const float sv = st_ptr[ulong(row) * ulong(p.D_v) + tx] * decay;
        s_reg[r] = sv;
        mem_part = ::metal::fma(sk[row], sv, mem_part);
      }
    }
    s_mem[ty][tx] = mem_part;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong vz_base = ulong(bh) * ulong(p.D_v);
  if (ty == 0u && tx < p.D_v) {
    const float mem = s_mem[0][tx] + s_mem[1][tx] + s_mem[2][tx] + s_mem[3][tx];
    const float vv = active ? static_cast<float>(v[vz_base + tx]) : 0.0f;
    s_mem[0][tx] = (vv - mem) * beta;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float delta_j = (tx < p.D_v) ? s_mem[0][tx] : 0.0f;
  float out_part = 0.0f;
  if (tx < p.D_v) {
#pragma unroll
    for (uint r = 0u; r < 32u; ++r) {
      const uint row = row_base + r;
      if (row < p.D_k) {
        const float sv = ::metal::fma(sk[row], delta_j, s_reg[r]);
        st_ptr[ulong(row) * ulong(p.D_v) + tx] = sv;
        out_part = ::metal::fma(sq[row], sv, out_part);
      }
    }
    s_out[ty][tx] = out_part;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float out_val = 0.0f;
  if (ty == 0u) {
    if (tx < p.D_v) {
      out_val = s_out[0][tx] + s_out[1][tx] + s_out[2][tx] + s_out[3][tx];
    }
    s_red[tx] = out_val * out_val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = 64u; off > 0u; off >>= 1u) {
    if (ty == 0u && tx < off) {
      s_red[tx] += s_red[tx + off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (ty == 0u && tx < p.D_v) {
    const float rstd = ::metal::rsqrt(s_red[0] / static_cast<float>(p.D_v) + p.eps);
    const float nw = gdn_load_f32_kind(norm_w_ptr, p.norm_w_kind, ulong(tx));
    const float zv = static_cast<float>(z[vz_base + tx]);
    const float sig = 1.0f / (1.0f + ::metal::exp(-zv));
    const float z_act = (p.output_gate_sigmoid != 0u) ? sig : (zv * sig);
    out[vz_base + tx] = static_cast<T>(out_val * rstd * nw * z_act);
  }
}

#define REGISTER_GDN_DECODE_STEP(DTYPE)                                     \
  template [[host_name("gdn_conv1d_silu_step_" #DTYPE)]] kernel void        \
  gdn_conv1d_silu_step_kernel<DTYPE>(                                       \
      device DTYPE* conv_state, device const DTYPE* x,                      \
      device const uchar* weight, device const uchar* bias,                 \
      device const uchar* active_mask, device DTYPE* out,                   \
      constant GdnConv1dStepParams& p,                                      \
      uint idx [[thread_position_in_grid]]);                                \
  template [[host_name("gdn_decode_step_" #DTYPE)]] kernel void             \
  gdn_decode_step_kernel<DTYPE>(                                            \
      device const DTYPE* q, device const DTYPE* k, device const DTYPE* v,  \
      device const uchar* a_ptr, device const uchar* b_ptr,                 \
      device const uchar* A_log_ptr, device const uchar* dt_bias_ptr,       \
      device float* state, device const uchar* norm_w_ptr,                  \
      device const DTYPE* z, device const uchar* active_mask,               \
      device DTYPE* out, constant GdnDecodeStepParams& p,                   \
      uint bh [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_position_in_threadgroup]]);

REGISTER_GDN_DECODE_STEP(float)
REGISTER_GDN_DECODE_STEP(half)
REGISTER_GDN_DECODE_STEP(bfloat)

