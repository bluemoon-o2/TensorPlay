#include "atomic.h"
#include "utils.h"
#include <metal_stdlib>

using namespace metal;

// ============================================================================
// Circular Padding ND (forward & atomic-FP32 backward)
// ============================================================================

struct CircularPadParams {
  uint32_t ndim;
  uint32_t k_padded;
  int32_t pad_pairs[8];
  int32_t src_sizes[8];
  int64_t src_strides[8];
  int32_t dst_sizes[8];
  int64_t dst_strides[8];
  uint64_t total;
};

inline long circular_pad_coord(long q, long left, long size) {
  long src = q - left;
  long rem = src % size;
  return (rem < 0l) ? (rem + size) : rem;
}

template <typename T>
kernel void circular_pad_fwd(
    device const T* src [[buffer(0)]],
    device T* dst [[buffer(1)]],
    constant CircularPadParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total) {
    return;
  }
  long rem = long(idx);
  long src_off = 0l;
  const uint pad_start = p.ndim - p.k_padded;
  for (uint d = 0u; d < p.ndim; ++d) {
    const long st = long(p.dst_strides[d]);
    const long q = rem / st;
    rem -= q * st;
    long s = q;
    if (d >= pad_start) {
      const uint pair = p.ndim - 1u - d;
      s = circular_pad_coord(q, long(p.pad_pairs[2u * pair]),
                             long(p.src_sizes[d]));
    }
    src_off += s * long(p.src_strides[d]);
  }
  dst[idx] = src[src_off];
}

template <typename T>
kernel void circular_pad_bwd_f32(
    device const T* grad_out [[buffer(0)]],
    device atomic<float>* grad_in [[buffer(1)]],
    constant CircularPadParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total) {
    return;
  }
  const float g = static_cast<float>(grad_out[idx]);
  if (g == 0.0f) {
    return;
  }
  long rem = long(idx);
  long src_off = 0l;
  const uint pad_start = p.ndim - p.k_padded;
  for (uint d = 0u; d < p.ndim; ++d) {
    const long st = long(p.dst_strides[d]);
    const long q = rem / st;
    rem -= q * st;
    long s = q;
    if (d >= pad_start) {
      const uint pair = p.ndim - 1u - d;
      s = circular_pad_coord(q, long(p.pad_pairs[2u * pair]),
                             long(p.src_sizes[d]));
    }
    src_off += s * long(p.src_strides[d]);
  }
  atomic_fetch_add_explicit(grad_in + src_off, g, memory_order_relaxed);
}

// ============================================================================
// 3D Average Pooling (forward & atomic-FP32 backward)
// ============================================================================

struct AvgPool3DParams {
  uint32_t NC;
  uint32_t D_in;
  uint32_t H_in;
  uint32_t W_in;
  uint32_t D_out;
  uint32_t H_out;
  uint32_t W_out;
  uint32_t kD;
  uint32_t kH;
  uint32_t kW;
  uint32_t sD;
  uint32_t sH;
  uint32_t sW;
  uint32_t pD;
  uint32_t pH;
  uint32_t pW;
  uint32_t count_include_pad;
  int32_t divisor_override;
  uint64_t total_out;
};

template <typename T>
kernel void avg_pool3d_fwd(
    device const T* input [[buffer(0)]],
    device T* output [[buffer(1)]],
    constant AvgPool3DParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const long W_out = long(p.W_out);
  const long H_out = long(p.H_out);
  const long D_out = long(p.D_out);
  const long ow = long(idx) % W_out;
  const long oh = (long(idx) / W_out) % H_out;
  const long od = (long(idx) / (W_out * H_out)) % D_out;
  const long nc = long(idx) / (W_out * H_out * D_out);

  const long d_start_raw = od * long(p.sD) - long(p.pD);
  const long h_start_raw = oh * long(p.sH) - long(p.pH);
  const long w_start_raw = ow * long(p.sW) - long(p.pW);
  const long d_end_raw = min(d_start_raw + long(p.kD), long(p.D_in) + long(p.pD));
  const long h_end_raw = min(h_start_raw + long(p.kH), long(p.H_in) + long(p.pH));
  const long w_end_raw = min(w_start_raw + long(p.kW), long(p.W_in) + long(p.pW));

  const long pool_size =
      (d_end_raw - d_start_raw) * (h_end_raw - h_start_raw) * (w_end_raw - w_start_raw);
  const long d_start = max(d_start_raw, 0l);
  const long h_start = max(h_start_raw, 0l);
  const long w_start = max(w_start_raw, 0l);
  const long d_end = min(d_end_raw, long(p.D_in));
  const long h_end = min(h_end_raw, long(p.H_in));
  const long w_end = min(w_end_raw, long(p.W_in));

  if (d_start >= d_end || h_start >= h_end || w_start >= w_end) {
    output[idx] = static_cast<T>(0.0f);
    return;
  }

  const long valid_size = (d_end - d_start) * (h_end - h_start) * (w_end - w_start);
  const long divisor = (p.divisor_override != 0)
      ? long(p.divisor_override)
      : ((p.count_include_pad != 0u) ? pool_size : valid_size);

  const long in_h = long(p.H_in);
  const long in_w = long(p.W_in);
  device const T* plane = input + nc * long(p.D_in) * in_h * in_w;
  float sum = 0.0f;
  for (long d = d_start; d < d_end; ++d) {
    for (long h = h_start; h < h_end; ++h) {
      device const T* row = plane + (d * in_h + h) * in_w;
      for (long w = w_start; w < w_end; ++w) {
        sum += static_cast<float>(row[w]);
      }
    }
  }
  output[idx] = static_cast<T>(sum / static_cast<float>(divisor));
}

template <typename T>
kernel void avg_pool3d_bwd_f32(
    device const T* grad_output [[buffer(0)]],
    device atomic<float>* grad_input [[buffer(1)]],
    constant AvgPool3DParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const float go = static_cast<float>(grad_output[idx]);
  if (go == 0.0f) {
    return;
  }
  const long W_out = long(p.W_out);
  const long H_out = long(p.H_out);
  const long D_out = long(p.D_out);
  const long ow = long(idx) % W_out;
  const long oh = (long(idx) / W_out) % H_out;
  const long od = (long(idx) / (W_out * H_out)) % D_out;
  const long nc = long(idx) / (W_out * H_out * D_out);

  const long d_start_raw = od * long(p.sD) - long(p.pD);
  const long h_start_raw = oh * long(p.sH) - long(p.pH);
  const long w_start_raw = ow * long(p.sW) - long(p.pW);
  const long d_end_raw = min(d_start_raw + long(p.kD), long(p.D_in) + long(p.pD));
  const long h_end_raw = min(h_start_raw + long(p.kH), long(p.H_in) + long(p.pH));
  const long w_end_raw = min(w_start_raw + long(p.kW), long(p.W_in) + long(p.pW));

  const long pool_size =
      (d_end_raw - d_start_raw) * (h_end_raw - h_start_raw) * (w_end_raw - w_start_raw);
  const long d_start = max(d_start_raw, 0l);
  const long h_start = max(h_start_raw, 0l);
  const long w_start = max(w_start_raw, 0l);
  const long d_end = min(d_end_raw, long(p.D_in));
  const long h_end = min(h_end_raw, long(p.H_in));
  const long w_end = min(w_end_raw, long(p.W_in));

  if (d_start >= d_end || h_start >= h_end || w_start >= w_end) {
    return;
  }
  const long valid_size = (d_end - d_start) * (h_end - h_start) * (w_end - w_start);
  const long divisor = (p.divisor_override != 0)
      ? long(p.divisor_override)
      : ((p.count_include_pad != 0u) ? pool_size : valid_size);
  const float val = go / static_cast<float>(divisor);

  const long in_h = long(p.H_in);
  const long in_w = long(p.W_in);
  device atomic<float>* plane = grad_input + nc * long(p.D_in) * in_h * in_w;
  for (long d = d_start; d < d_end; ++d) {
    for (long h = h_start; h < h_end; ++h) {
      const long row_off = (d * in_h + h) * in_w;
      for (long w = w_start; w < w_end; ++w) {
        atomic_fetch_add_explicit(plane + row_off + w, val, memory_order_relaxed);
      }
    }
  }
}

// ============================================================================
// 3D Max Pooling with Indices (forward)
// ============================================================================

struct MaxPool3DParams {
  uint32_t NC;
  uint32_t D_in;
  uint32_t H_in;
  uint32_t W_in;
  uint32_t D_out;
  uint32_t H_out;
  uint32_t W_out;
  uint32_t kD;
  uint32_t kH;
  uint32_t kW;
  uint32_t sD;
  uint32_t sH;
  uint32_t sW;
  uint32_t pD;
  uint32_t pH;
  uint32_t pW;
  uint32_t dD;
  uint32_t dH;
  uint32_t dW;
  uint32_t pad0;
  uint64_t total_out;
};

template <typename T>
kernel void max_pool3d_with_indices_fwd(
    device const T* input [[buffer(0)]],
    device T* output [[buffer(1)]],
    device int64_t* indices [[buffer(2)]],
    constant MaxPool3DParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const long W_out = long(p.W_out);
  const long H_out = long(p.H_out);
  const long D_out = long(p.D_out);
  const long ow = long(idx) % W_out;
  const long oh = (long(idx) / W_out) % H_out;
  const long od = (long(idx) / (W_out * H_out)) % D_out;
  const long nc = long(idx) / (W_out * H_out * D_out);

  const long in_d = long(p.D_in);
  const long in_h = long(p.H_in);
  const long in_w = long(p.W_in);
  device const T* plane = input + nc * in_d * in_h * in_w;

  float max_val = -INFINITY;
  int64_t max_idx = -1;
  bool has_val = false;
  for (uint kd = 0u; kd < p.kD; ++kd) {
    const long id = od * long(p.sD) - long(p.pD) + long(kd) * long(p.dD);
    if (id < 0l || id >= in_d) {
      continue;
    }
    for (uint kh = 0u; kh < p.kH; ++kh) {
      const long ih = oh * long(p.sH) - long(p.pH) + long(kh) * long(p.dH);
      if (ih < 0l || ih >= in_h) {
        continue;
      }
      const long row_off = (id * in_h + ih) * in_w;
      for (uint kw = 0u; kw < p.kW; ++kw) {
        const long iw = ow * long(p.sW) - long(p.pW) + long(kw) * long(p.dW);
        if (iw < 0l || iw >= in_w) {
          continue;
        }
        const int64_t pos = int64_t(row_off + iw);
        const float v = static_cast<float>(plane[pos]);
        if (!has_val || (v > max_val) || (v != v && !(max_val != max_val))) {
          max_val = v;
          max_idx = pos;
          has_val = true;
        }
      }
    }
  }
  output[idx] = static_cast<T>(has_val ? max_val : 0.0f);
  indices[idx] = has_val ? max_idx : 0;
}

// ============================================================================
// Unified Adaptive Avg / Max Pooling (2D when D_in=D_out=1, and 3D)
// ============================================================================

struct AdaptivePoolNDParams {
  uint32_t NC;
  uint32_t D_in;
  uint32_t H_in;
  uint32_t W_in;
  uint32_t D_out;
  uint32_t H_out;
  uint32_t W_out;
  uint32_t pad0;
  uint64_t total_out;
  uint64_t total_in;
};

inline long adaptive_start_index(long a, long b, long c) {
  return (a / b) * c + ((a % b) * c) / b;
}

inline long adaptive_end_index(long a, long b, long c) {
  return 1l + ((a + 1l) * c - 1l) / b;
}

template <typename T>
kernel void adaptive_avg_pool_nd_fwd(
    device const T* input [[buffer(0)]],
    device T* output [[buffer(1)]],
    constant AdaptivePoolNDParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const long W_out = long(p.W_out);
  const long H_out = long(p.H_out);
  const long D_out = long(p.D_out);
  const long ow = long(idx) % W_out;
  const long oh = (long(idx) / W_out) % H_out;
  const long od = (long(idx) / (W_out * H_out)) % D_out;
  const long nc = long(idx) / (W_out * H_out * D_out);

  const long d_start = adaptive_start_index(od, D_out, long(p.D_in));
  const long d_end = adaptive_end_index(od, D_out, long(p.D_in));
  const long h_start = adaptive_start_index(oh, H_out, long(p.H_in));
  const long h_end = adaptive_end_index(oh, H_out, long(p.H_in));
  const long w_start = adaptive_start_index(ow, W_out, long(p.W_in));
  const long w_end = adaptive_end_index(ow, W_out, long(p.W_in));

  const long in_h = long(p.H_in);
  const long in_w = long(p.W_in);
  device const T* plane = input + nc * long(p.D_in) * in_h * in_w;
  float sum = 0.0f;
  for (long d = d_start; d < d_end; ++d) {
    for (long h = h_start; h < h_end; ++h) {
      device const T* row = plane + (d * in_h + h) * in_w;
      for (long w = w_start; w < w_end; ++w) {
        sum += static_cast<float>(row[w]);
      }
    }
  }
  const long denom = (d_end - d_start) * (h_end - h_start) * (w_end - w_start);
  output[idx] = static_cast<T>(sum / static_cast<float>(denom));
}

// Race-free gather backward for adaptive average pooling (2D and 3D).
template <typename T>
kernel void adaptive_avg_pool_nd_bwd(
    device const T* grad_output [[buffer(0)]],
    device T* grad_input [[buffer(1)]],
    constant AdaptivePoolNDParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_in) {
    return;
  }
  const long W_in = long(p.W_in);
  const long H_in = long(p.H_in);
  const long D_in = long(p.D_in);
  const long W_out = long(p.W_out);
  const long H_out = long(p.H_out);
  const long D_out = long(p.D_out);

  const long iw = long(idx) % W_in;
  const long ih = (long(idx) / W_in) % H_in;
  const long id = (long(idx) / (W_in * H_in)) % D_in;
  const long nc = long(idx) / (W_in * H_in * D_in);

  const long od_start = adaptive_start_index(id, D_in, D_out);
  const long od_end = adaptive_end_index(id, D_in, D_out);
  const long oh_start = adaptive_start_index(ih, H_in, H_out);
  const long oh_end = adaptive_end_index(ih, H_in, H_out);
  const long ow_start = adaptive_start_index(iw, W_in, W_out);
  const long ow_end = adaptive_end_index(iw, W_in, W_out);

  device const T* go_plane = grad_output + nc * D_out * H_out * W_out;
  float acc = 0.0f;
  for (long od = od_start; od < od_end; ++od) {
    const long d_len =
        adaptive_end_index(od, D_out, D_in) - adaptive_start_index(od, D_out, D_in);
    for (long oh = oh_start; oh < oh_end; ++oh) {
      const long h_len =
          adaptive_end_index(oh, H_out, H_in) - adaptive_start_index(oh, H_out, H_in);
      for (long ow = ow_start; ow < ow_end; ++ow) {
        const long w_len =
            adaptive_end_index(ow, W_out, W_in) - adaptive_start_index(ow, W_out, W_in);
        const long denom = d_len * h_len * w_len;
        acc += static_cast<float>(go_plane[(od * H_out + oh) * W_out + ow]) /
               static_cast<float>(denom);
      }
    }
  }
  grad_input[idx] = static_cast<T>(acc);
}

template <typename T>
kernel void adaptive_max_pool_nd_fwd(
    device const T* input [[buffer(0)]],
    device T* output [[buffer(1)]],
    device int64_t* indices [[buffer(2)]],
    constant AdaptivePoolNDParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const long W_out = long(p.W_out);
  const long H_out = long(p.H_out);
  const long D_out = long(p.D_out);
  const long ow = long(idx) % W_out;
  const long oh = (long(idx) / W_out) % H_out;
  const long od = (long(idx) / (W_out * H_out)) % D_out;
  const long nc = long(idx) / (W_out * H_out * D_out);

  const long d_start = adaptive_start_index(od, D_out, long(p.D_in));
  const long d_end = adaptive_end_index(od, D_out, long(p.D_in));
  const long h_start = adaptive_start_index(oh, H_out, long(p.H_in));
  const long h_end = adaptive_end_index(oh, H_out, long(p.H_in));
  const long w_start = adaptive_start_index(ow, W_out, long(p.W_in));
  const long w_end = adaptive_end_index(ow, W_out, long(p.W_in));

  const long in_h = long(p.H_in);
  const long in_w = long(p.W_in);
  device const T* plane = input + nc * long(p.D_in) * in_h * in_w;

  float max_val = -INFINITY;
  int64_t max_idx = int64_t((d_start * in_h + h_start) * in_w + w_start);
  bool has_val = false;
  for (long d = d_start; d < d_end; ++d) {
    for (long h = h_start; h < h_end; ++h) {
      const long row_off = (d * in_h + h) * in_w;
      for (long w = w_start; w < w_end; ++w) {
        const int64_t pos = int64_t(row_off + w);
        const float v = static_cast<float>(plane[pos]);
        if (!has_val || (v > max_val) || (v != v && !(max_val != max_val))) {
          max_val = v;
          max_idx = pos;
          has_val = true;
        }
      }
    }
  }
  output[idx] = static_cast<T>(max_val);
  indices[idx] = max_idx;
}

// ============================================================================
// Unified Indexed Pool Backward Scatter (max_pool3d, adaptive_max_pool2d/3d,
// fractional_max_pool2d/3d) and Max Unpool 2D/3D
// ============================================================================

struct PoolIndexScatterParams {
  uint64_t total_out;
  uint64_t out_vol;
  uint64_t in_vol;
};

template <typename T>
kernel void pool_indices_bwd_f32(
    device const T* grad_output [[buffer(0)]],
    device const int64_t* indices [[buffer(1)]],
    device atomic<float>* grad_input [[buffer(2)]],
    constant PoolIndexScatterParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const float g = static_cast<float>(grad_output[idx]);
  if (g == 0.0f) {
    return;
  }
  const ulong plane = idx / ulong(p.out_vol);
  const int64_t pos = indices[idx];
  if (pos < 0 || ulong(pos) >= ulong(p.in_vol)) {
    return;
  }
  atomic_fetch_add_explicit(grad_input + plane * ulong(p.in_vol) + ulong(pos),
                            g, memory_order_relaxed);
}

template <typename T>
kernel void max_unpool_fwd(
    device const T* input [[buffer(0)]],
    device const int64_t* indices [[buffer(1)]],
    device T* output [[buffer(2)]],
    constant PoolIndexScatterParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const ulong plane = idx / ulong(p.out_vol);
  const int64_t pos = indices[idx];
  if (pos < 0 || ulong(pos) >= ulong(p.in_vol)) {
    return;
  }
  output[plane * ulong(p.in_vol) + ulong(pos)] = input[idx];
}

template <typename T>
kernel void max_unpool_bwd(
    device const T* grad_output [[buffer(0)]],
    device const int64_t* indices [[buffer(1)]],
    device T* grad_input [[buffer(2)]],
    constant PoolIndexScatterParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const ulong plane = idx / ulong(p.out_vol);
  const int64_t pos = indices[idx];
  if (pos < 0 || ulong(pos) >= ulong(p.in_vol)) {
    grad_input[idx] = static_cast<T>(0.0f);
    return;
  }
  grad_input[idx] = grad_output[plane * ulong(p.in_vol) + ulong(pos)];
}

// ============================================================================
// Fractional Max Pooling 2D & 3D (forward; backward uses pool_indices_bwd_f32)
// ============================================================================

struct FractionalPoolParams {
  uint32_t num_batch;
  uint32_t num_planes;
  uint32_t in_d;
  uint32_t in_h;
  uint32_t in_w;
  uint32_t out_d;
  uint32_t out_h;
  uint32_t out_w;
  uint32_t pool_d;
  uint32_t pool_h;
  uint32_t pool_w;
  uint32_t pad0;
  uint64_t total_out;
};

inline long fractional_get_interval(float sample, long index, long input_size,
                                    long output_size, long pool_size) {
  if (index == output_size - 1l) {
    return input_size - pool_size;
  }
  const float alpha = static_cast<float>(input_size - pool_size) /
                      static_cast<float>(output_size - 1l);
  return long(int((static_cast<float>(index) + sample) * alpha) -
              int(sample * alpha));
}

template <typename T>
kernel void fractional_max_pool2d_fwd(
    device const T* input [[buffer(0)]],
    device const T* samples [[buffer(1)]],
    device T* output [[buffer(2)]],
    device int64_t* indices [[buffer(3)]],
    constant FractionalPoolParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const long out_w = long(p.out_w);
  const long out_h = long(p.out_h);
  const long ow = long(idx) % out_w;
  const long oh = (long(idx) / out_w) % out_h;
  const long nc = long(idx) / (out_w * out_h);

  device const T* s_plane = samples + nc * 2l;
  const long pool_w = fractional_get_interval(
      static_cast<float>(s_plane[0]), ow, long(p.in_w), out_w, long(p.pool_w));
  const long pool_h = fractional_get_interval(
      static_cast<float>(s_plane[1]), oh, long(p.in_h), out_h, long(p.pool_h));

  const long in_w = long(p.in_w);
  device const T* plane = input + nc * long(p.in_h) * in_w;
  float max_val = -INFINITY;
  int64_t max_idx = int64_t(pool_h * in_w + pool_w);
  bool has_val = false;
  for (long h = pool_h; h < pool_h + long(p.pool_h); ++h) {
    for (long w = pool_w; w < pool_w + long(p.pool_w); ++w) {
      const int64_t pos = int64_t(h * in_w + w);
      const float v = static_cast<float>(plane[pos]);
      if (!has_val || (v > max_val) || (v != v && !(max_val != max_val))) {
        max_val = v;
        max_idx = pos;
        has_val = true;
      }
    }
  }
  output[idx] = static_cast<T>(max_val);
  indices[idx] = max_idx;
}

template <typename T>
kernel void fractional_max_pool3d_fwd(
    device const T* input [[buffer(0)]],
    device const T* samples [[buffer(1)]],
    device T* output [[buffer(2)]],
    device int64_t* indices [[buffer(3)]],
    constant FractionalPoolParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const long out_w = long(p.out_w);
  const long out_h = long(p.out_h);
  const long out_d = long(p.out_d);
  const long ow = long(idx) % out_w;
  const long oh = (long(idx) / out_w) % out_h;
  const long od = (long(idx) / (out_w * out_h)) % out_d;
  const long nc = long(idx) / (out_w * out_h * out_d);

  device const T* s_plane = samples + nc * 3l;
  const long pool_t = fractional_get_interval(
      static_cast<float>(s_plane[0]), od, long(p.in_d), out_d, long(p.pool_d));
  const long pool_h = fractional_get_interval(
      static_cast<float>(s_plane[1]), oh, long(p.in_h), out_h, long(p.pool_h));
  const long pool_w = fractional_get_interval(
      static_cast<float>(s_plane[2]), ow, long(p.in_w), out_w, long(p.pool_w));

  const long in_h = long(p.in_h);
  const long in_w = long(p.in_w);
  device const T* plane = input + nc * long(p.in_d) * in_h * in_w;
  float max_val = -INFINITY;
  int64_t max_idx = int64_t((pool_t * in_h + pool_h) * in_w + pool_w);
  bool has_val = false;
  for (long t = pool_t; t < pool_t + long(p.pool_d); ++t) {
    for (long h = pool_h; h < pool_h + long(p.pool_h); ++h) {
      const long row_off = (t * in_h + h) * in_w;
      for (long w = pool_w; w < pool_w + long(p.pool_w); ++w) {
        const int64_t pos = int64_t(row_off + w);
        const float v = static_cast<float>(plane[pos]);
        if (!has_val || (v > max_val) || (v != v && !(max_val != max_val))) {
          max_val = v;
          max_idx = pos;
          has_val = true;
        }
      }
    }
  }
  output[idx] = static_cast<T>(max_val);
  indices[idx] = max_idx;
}

// ============================================================================
// Im2Col & Col2Im (race-free gather col2im, FP32 accumulation)
// ============================================================================

struct Im2ColParams {
  uint32_t N;
  uint32_t C;
  uint32_t H;
  uint32_t W;
  uint32_t kH;
  uint32_t kW;
  uint32_t pH;
  uint32_t pW;
  uint32_t sH;
  uint32_t sW;
  uint32_t dH;
  uint32_t dW;
  uint32_t OH;
  uint32_t OW;
  uint64_t total_col;
  uint64_t total_im;
};

template <typename T>
kernel void im2col_fwd(
    device const T* input [[buffer(0)]],
    device T* col [[buffer(1)]],
    constant Im2ColParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_col) {
    return;
  }
  const long OH = long(p.OH);
  const long OW = long(p.OW);
  const long L = OH * OW;
  const long kH = long(p.kH);
  const long kW = long(p.kW);
  const long CP = long(p.C) * kH * kW;

  const long n = long(idx) / (CP * L);
  const long rem = long(idx) - n * (CP * L);
  const long plane = rem / L;
  const long l = rem - plane * L;
  const long ow = l % OW;
  const long oh = l / OW;
  const long kw = plane % kW;
  const long kh = (plane / kW) % kH;
  const long ci = plane / (kW * kH);

  const long ih = oh * long(p.sH) - long(p.pH) + kh * long(p.dH);
  const long iw = ow * long(p.sW) - long(p.pW) + kw * long(p.dW);
  if (ih >= 0l && ih < long(p.H) && iw >= 0l && iw < long(p.W)) {
    col[idx] = input[((n * long(p.C) + ci) * long(p.H) + ih) * long(p.W) + iw];
  } else {
    col[idx] = static_cast<T>(0.0f);
  }
}

template <typename T>
kernel void col2im_fwd(
    device const T* col [[buffer(0)]],
    device T* im [[buffer(1)]],
    constant Im2ColParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_im) {
    return;
  }
  const long H = long(p.H);
  const long W = long(p.W);
  const long C = long(p.C);
  const long frame = C * H * W;
  const long n = long(idx) / frame;
  const long local = long(idx) - n * frame;
  const long iw = local % W;
  const long ih = (local / W) % H;
  const long ci = local / (W * H);

  const long kH = long(p.kH);
  const long kW = long(p.kW);
  const long sH = long(p.sH);
  const long sW = long(p.sW);
  const long pH = long(p.pH);
  const long pW = long(p.pW);
  const long dH = long(p.dH);
  const long dW = long(p.dW);
  const long OH = long(p.OH);
  const long OW = long(p.OW);
  const long L = OH * OW;
  const long n_base = n * C * kH * kW;

  float acc = 0.0f;
  for (long kh = 0l; kh < kH; ++kh) {
    const long h_pad = ih + pH - kh * dH;
    if (h_pad < 0l || (h_pad % sH) != 0l) {
      continue;
    }
    const long oh = h_pad / sH;
    if (oh >= OH) {
      continue;
    }
    for (long kw = 0l; kw < kW; ++kw) {
      const long w_pad = iw + pW - kw * dW;
      if (w_pad < 0l || (w_pad % sW) != 0l) {
        continue;
      }
      const long ow = w_pad / sW;
      if (ow >= OW) {
        continue;
      }
      const long plane = (ci * kH + kh) * kW + kw;
      acc += static_cast<float>(col[(n_base + plane) * L + oh * OW + ow]);
    }
  }
  im[idx] = static_cast<T>(acc);
}

// ============================================================================
// Instantiations
// ============================================================================

#define REGISTER_CIRCULAR_PAD_FWD(DTYPE)                             \
  template [[host_name("circular_pad_fwd_" #DTYPE)]] kernel void     \
  circular_pad_fwd<DTYPE>(                                           \
      device const DTYPE* src [[buffer(0)]],                         \
      device DTYPE* dst [[buffer(1)]],                               \
      constant CircularPadParams& p [[buffer(2)]],                   \
      uint tid [[thread_position_in_grid]]);

REGISTER_CIRCULAR_PAD_FWD(float)
REGISTER_CIRCULAR_PAD_FWD(half)
REGISTER_CIRCULAR_PAD_FWD(bfloat)
REGISTER_CIRCULAR_PAD_FWD(int)
REGISTER_CIRCULAR_PAD_FWD(long)
REGISTER_CIRCULAR_PAD_FWD(short)
REGISTER_CIRCULAR_PAD_FWD(char)
REGISTER_CIRCULAR_PAD_FWD(uchar)
REGISTER_CIRCULAR_PAD_FWD(bool)

#define REGISTER_VISION_FLOAT_OPS(DTYPE)                                       \
  template [[host_name("circular_pad_bwd_f32_" #DTYPE)]] kernel void           \
  circular_pad_bwd_f32<DTYPE>(                                                 \
      device const DTYPE* grad_out [[buffer(0)]],                              \
      device atomic<float>* grad_in [[buffer(1)]],                             \
      constant CircularPadParams& p [[buffer(2)]],                             \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("avg_pool3d_fwd_" #DTYPE)]] kernel void                 \
  avg_pool3d_fwd<DTYPE>(                                                       \
      device const DTYPE* input [[buffer(0)]],                                 \
      device DTYPE* output [[buffer(1)]],                                      \
      constant AvgPool3DParams& p [[buffer(2)]],                               \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("avg_pool3d_bwd_f32_" #DTYPE)]] kernel void             \
  avg_pool3d_bwd_f32<DTYPE>(                                                   \
      device const DTYPE* grad_output [[buffer(0)]],                           \
      device atomic<float>* grad_input [[buffer(1)]],                          \
      constant AvgPool3DParams& p [[buffer(2)]],                               \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("max_pool3d_with_indices_fwd_" #DTYPE)]] kernel void    \
  max_pool3d_with_indices_fwd<DTYPE>(                                          \
      device const DTYPE* input [[buffer(0)]],                                 \
      device DTYPE* output [[buffer(1)]],                                      \
      device int64_t* indices [[buffer(2)]],                                   \
      constant MaxPool3DParams& p [[buffer(3)]],                               \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("adaptive_avg_pool_nd_fwd_" #DTYPE)]] kernel void       \
  adaptive_avg_pool_nd_fwd<DTYPE>(                                             \
      device const DTYPE* input [[buffer(0)]],                                 \
      device DTYPE* output [[buffer(1)]],                                      \
      constant AdaptivePoolNDParams& p [[buffer(2)]],                          \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("adaptive_avg_pool_nd_bwd_" #DTYPE)]] kernel void       \
  adaptive_avg_pool_nd_bwd<DTYPE>(                                             \
      device const DTYPE* grad_output [[buffer(0)]],                           \
      device DTYPE* grad_input [[buffer(1)]],                                  \
      constant AdaptivePoolNDParams& p [[buffer(2)]],                          \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("adaptive_max_pool_nd_fwd_" #DTYPE)]] kernel void       \
  adaptive_max_pool_nd_fwd<DTYPE>(                                             \
      device const DTYPE* input [[buffer(0)]],                                 \
      device DTYPE* output [[buffer(1)]],                                      \
      device int64_t* indices [[buffer(2)]],                                   \
      constant AdaptivePoolNDParams& p [[buffer(3)]],                          \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("pool_indices_bwd_f32_" #DTYPE)]] kernel void           \
  pool_indices_bwd_f32<DTYPE>(                                                 \
      device const DTYPE* grad_output [[buffer(0)]],                           \
      device const int64_t* indices [[buffer(1)]],                             \
      device atomic<float>* grad_input [[buffer(2)]],                          \
      constant PoolIndexScatterParams& p [[buffer(3)]],                        \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("max_unpool_fwd_" #DTYPE)]] kernel void                 \
  max_unpool_fwd<DTYPE>(                                                       \
      device const DTYPE* input [[buffer(0)]],                                 \
      device const int64_t* indices [[buffer(1)]],                             \
      device DTYPE* output [[buffer(2)]],                                      \
      constant PoolIndexScatterParams& p [[buffer(3)]],                        \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("max_unpool_bwd_" #DTYPE)]] kernel void                 \
  max_unpool_bwd<DTYPE>(                                                       \
      device const DTYPE* grad_output [[buffer(0)]],                           \
      device const int64_t* indices [[buffer(1)]],                             \
      device DTYPE* grad_input [[buffer(2)]],                                  \
      constant PoolIndexScatterParams& p [[buffer(3)]],                        \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("fractional_max_pool2d_fwd_" #DTYPE)]] kernel void      \
  fractional_max_pool2d_fwd<DTYPE>(                                            \
      device const DTYPE* input [[buffer(0)]],                                 \
      device const DTYPE* samples [[buffer(1)]],                               \
      device DTYPE* output [[buffer(2)]],                                      \
      device int64_t* indices [[buffer(3)]],                                   \
      constant FractionalPoolParams& p [[buffer(4)]],                          \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("fractional_max_pool3d_fwd_" #DTYPE)]] kernel void      \
  fractional_max_pool3d_fwd<DTYPE>(                                            \
      device const DTYPE* input [[buffer(0)]],                                 \
      device const DTYPE* samples [[buffer(1)]],                               \
      device DTYPE* output [[buffer(2)]],                                      \
      device int64_t* indices [[buffer(3)]],                                   \
      constant FractionalPoolParams& p [[buffer(4)]],                          \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("im2col_fwd_" #DTYPE)]] kernel void                     \
  im2col_fwd<DTYPE>(                                                           \
      device const DTYPE* input [[buffer(0)]],                                 \
      device DTYPE* col [[buffer(1)]],                                         \
      constant Im2ColParams& p [[buffer(2)]],                                  \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("col2im_fwd_" #DTYPE)]] kernel void                     \
  col2im_fwd<DTYPE>(                                                           \
      device const DTYPE* col [[buffer(0)]],                                   \
      device DTYPE* im [[buffer(1)]],                                          \
      constant Im2ColParams& p [[buffer(2)]],                                  \
      uint tid [[thread_position_in_grid]]);

REGISTER_VISION_FLOAT_OPS(float)
REGISTER_VISION_FLOAT_OPS(half)
REGISTER_VISION_FLOAT_OPS(bfloat)

// ============================================================================
// Upsampling: Nearest / Nearest-Exact (1D/2D/3D), Linear 1D, Trilinear 3D,
// Anti-Aliased Bilinear 2D & Bicubic 2D
// ============================================================================

struct UpsampleNearestNDParams {
  uint32_t NC;
  uint32_t D_in;
  uint32_t H_in;
  uint32_t W_in;
  uint32_t D_out;
  uint32_t H_out;
  uint32_t W_out;
  uint32_t exact;
  float scale_d;
  float scale_h;
  float scale_w;
  uint32_t pad0;
  uint64_t total_out;
};

inline long upsample_nearest_idx(float scale, long dst, long in_sz, uint exact) {
  const float coord = (exact != 0u)
      ? (scale * (static_cast<float>(dst) + 0.5f))
      : (scale * static_cast<float>(dst));
  long src = long(floor(coord));
  if (src < 0l) {
    src = 0l;
  }
  if (src >= in_sz) {
    src = in_sz - 1l;
  }
  return src;
}

template <typename T>
kernel void upsample_nearest_nd_fwd(
    device const T* input [[buffer(0)]],
    device T* output [[buffer(1)]],
    constant UpsampleNearestNDParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const long W_out = long(p.W_out);
  const long H_out = long(p.H_out);
  const long D_out = long(p.D_out);
  const long ow = long(idx) % W_out;
  const long oh = (long(idx) / W_out) % H_out;
  const long od = (long(idx) / (W_out * H_out)) % D_out;
  const long nc = long(idx) / (W_out * H_out * D_out);

  const long id = upsample_nearest_idx(p.scale_d, od, long(p.D_in), p.exact);
  const long ih = upsample_nearest_idx(p.scale_h, oh, long(p.H_in), p.exact);
  const long iw = upsample_nearest_idx(p.scale_w, ow, long(p.W_in), p.exact);
  const long in_off =
      ((nc * long(p.D_in) + id) * long(p.H_in) + ih) * long(p.W_in) + iw;
  output[idx] = input[in_off];
}

template <typename T>
kernel void upsample_nearest_nd_bwd_f32(
    device const T* grad_output [[buffer(0)]],
    device atomic<float>* grad_input [[buffer(1)]],
    constant UpsampleNearestNDParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const float g = static_cast<float>(grad_output[idx]);
  if (g == 0.0f) {
    return;
  }
  const long W_out = long(p.W_out);
  const long H_out = long(p.H_out);
  const long D_out = long(p.D_out);
  const long ow = long(idx) % W_out;
  const long oh = (long(idx) / W_out) % H_out;
  const long od = (long(idx) / (W_out * H_out)) % D_out;
  const long nc = long(idx) / (W_out * H_out * D_out);

  const long id = upsample_nearest_idx(p.scale_d, od, long(p.D_in), p.exact);
  const long ih = upsample_nearest_idx(p.scale_h, oh, long(p.H_in), p.exact);
  const long iw = upsample_nearest_idx(p.scale_w, ow, long(p.W_in), p.exact);
  const long in_off =
      ((nc * long(p.D_in) + id) * long(p.H_in) + ih) * long(p.W_in) + iw;
  atomic_fetch_add_explicit(grad_input + in_off, g, memory_order_relaxed);
}

inline float area_pixel_source_index(float scale, long dst, uint align_corners) {
  if (align_corners != 0u) {
    return scale * static_cast<float>(dst);
  }
  const float src = scale * (static_cast<float>(dst) + 0.5f) - 0.5f;
  return (src < 0.0f) ? 0.0f : src;
}

struct UpsampleLinear1DParams {
  uint32_t NC;
  uint32_t W_in;
  uint32_t W_out;
  uint32_t align_corners;
  float rwidth;
  uint32_t pad0;
  uint64_t total_out;
};

template <typename T>
kernel void upsample_linear1d_fwd(
    device const T* input [[buffer(0)]],
    device T* output [[buffer(1)]],
    constant UpsampleLinear1DParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const long W_out = long(p.W_out);
  const long W_in = long(p.W_in);
  const long w2 = long(idx) % W_out;
  const long nc = long(idx) / W_out;

  const float w1r = area_pixel_source_index(p.rwidth, w2, p.align_corners);
  const long w1 = long(w1r);
  const long w1p = (w1 < W_in - 1l) ? 1l : 0l;
  const float w1lambda = w1r - static_cast<float>(w1);
  const float w0lambda = 1.0f - w1lambda;
  device const T* row = input + nc * W_in;
  const float val = w0lambda * static_cast<float>(row[w1]) +
                    w1lambda * static_cast<float>(row[w1 + w1p]);
  output[idx] = static_cast<T>(val);
}

template <typename T>
kernel void upsample_linear1d_bwd_f32(
    device const T* grad_output [[buffer(0)]],
    device atomic<float>* grad_input [[buffer(1)]],
    constant UpsampleLinear1DParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const float g = static_cast<float>(grad_output[idx]);
  if (g == 0.0f) {
    return;
  }
  const long W_out = long(p.W_out);
  const long W_in = long(p.W_in);
  const long w2 = long(idx) % W_out;
  const long nc = long(idx) / W_out;

  const float w1r = area_pixel_source_index(p.rwidth, w2, p.align_corners);
  const long w1 = long(w1r);
  const long w1p = (w1 < W_in - 1l) ? 1l : 0l;
  const float w1lambda = w1r - static_cast<float>(w1);
  const float w0lambda = 1.0f - w1lambda;
  device atomic<float>* base = grad_input + nc * W_in;
  atomic_fetch_add_explicit(base + w1, w0lambda * g, memory_order_relaxed);
  atomic_fetch_add_explicit(base + w1 + w1p, w1lambda * g, memory_order_relaxed);
}

struct UpsampleTrilinear3DParams {
  uint32_t NC;
  uint32_t D_in;
  uint32_t H_in;
  uint32_t W_in;
  uint32_t D_out;
  uint32_t H_out;
  uint32_t W_out;
  uint32_t align_corners;
  float rdepth;
  float rheight;
  float rwidth;
  uint32_t pad0;
  uint64_t total_out;
};

template <typename T>
kernel void upsample_trilinear3d_fwd(
    device const T* input [[buffer(0)]],
    device T* output [[buffer(1)]],
    constant UpsampleTrilinear3DParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const long W_out = long(p.W_out);
  const long H_out = long(p.H_out);
  const long D_out = long(p.D_out);
  const long w2 = long(idx) % W_out;
  const long h2 = (long(idx) / W_out) % H_out;
  const long d2 = (long(idx) / (W_out * H_out)) % D_out;
  const long nc = long(idx) / (W_out * H_out * D_out);

  const long D_in = long(p.D_in);
  const long H_in = long(p.H_in);
  const long W_in = long(p.W_in);

  const float d1r = area_pixel_source_index(p.rdepth, d2, p.align_corners);
  const long d1 = long(d1r);
  const long d1p = (d1 < D_in - 1l) ? 1l : 0l;
  const float d1l = d1r - static_cast<float>(d1);
  const float d0l = 1.0f - d1l;

  const float h1r = area_pixel_source_index(p.rheight, h2, p.align_corners);
  const long h1 = long(h1r);
  const long h1p = (h1 < H_in - 1l) ? 1l : 0l;
  const float h1l = h1r - static_cast<float>(h1);
  const float h0l = 1.0f - h1l;

  const float w1r = area_pixel_source_index(p.rwidth, w2, p.align_corners);
  const long w1 = long(w1r);
  const long w1p = (w1 < W_in - 1l) ? 1l : 0l;
  const float w1l = w1r - static_cast<float>(w1);
  const float w0l = 1.0f - w1l;

  device const T* plane = input + nc * D_in * H_in * W_in;
  const long o000 = (d1 * H_in + h1) * W_in + w1;
  const long o001 = o000 + w1p;
  const long o010 = (d1 * H_in + h1 + h1p) * W_in + w1;
  const long o011 = o010 + w1p;
  const long o100 = ((d1 + d1p) * H_in + h1) * W_in + w1;
  const long o101 = o100 + w1p;
  const long o110 = ((d1 + d1p) * H_in + h1 + h1p) * W_in + w1;
  const long o111 = o110 + w1p;

  const float val =
      d0l * (h0l * (w0l * static_cast<float>(plane[o000]) +
                    w1l * static_cast<float>(plane[o001])) +
             h1l * (w0l * static_cast<float>(plane[o010]) +
                    w1l * static_cast<float>(plane[o011]))) +
      d1l * (h0l * (w0l * static_cast<float>(plane[o100]) +
                    w1l * static_cast<float>(plane[o101])) +
             h1l * (w0l * static_cast<float>(plane[o110]) +
                    w1l * static_cast<float>(plane[o111])));
  output[idx] = static_cast<T>(val);
}

template <typename T>
kernel void upsample_trilinear3d_bwd_f32(
    device const T* grad_output [[buffer(0)]],
    device atomic<float>* grad_input [[buffer(1)]],
    constant UpsampleTrilinear3DParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const float g = static_cast<float>(grad_output[idx]);
  if (g == 0.0f) {
    return;
  }
  const long W_out = long(p.W_out);
  const long H_out = long(p.H_out);
  const long D_out = long(p.D_out);
  const long w2 = long(idx) % W_out;
  const long h2 = (long(idx) / W_out) % H_out;
  const long d2 = (long(idx) / (W_out * H_out)) % D_out;
  const long nc = long(idx) / (W_out * H_out * D_out);

  const long D_in = long(p.D_in);
  const long H_in = long(p.H_in);
  const long W_in = long(p.W_in);

  const float d1r = area_pixel_source_index(p.rdepth, d2, p.align_corners);
  const long d1 = long(d1r);
  const long d1p = (d1 < D_in - 1l) ? 1l : 0l;
  const float d1l = d1r - static_cast<float>(d1);
  const float d0l = 1.0f - d1l;

  const float h1r = area_pixel_source_index(p.rheight, h2, p.align_corners);
  const long h1 = long(h1r);
  const long h1p = (h1 < H_in - 1l) ? 1l : 0l;
  const float h1l = h1r - static_cast<float>(h1);
  const float h0l = 1.0f - h1l;

  const float w1r = area_pixel_source_index(p.rwidth, w2, p.align_corners);
  const long w1 = long(w1r);
  const long w1p = (w1 < W_in - 1l) ? 1l : 0l;
  const float w1l = w1r - static_cast<float>(w1);
  const float w0l = 1.0f - w1l;

  device atomic<float>* base = grad_input + nc * D_in * H_in * W_in;
  const long o000 = (d1 * H_in + h1) * W_in + w1;
  const long o010 = (d1 * H_in + h1 + h1p) * W_in + w1;
  const long o100 = ((d1 + d1p) * H_in + h1) * W_in + w1;
  const long o110 = ((d1 + d1p) * H_in + h1 + h1p) * W_in + w1;

  atomic_fetch_add_explicit(base + o000, d0l * h0l * w0l * g, memory_order_relaxed);
  atomic_fetch_add_explicit(base + o000 + w1p, d0l * h0l * w1l * g, memory_order_relaxed);
  atomic_fetch_add_explicit(base + o010, d0l * h1l * w0l * g, memory_order_relaxed);
  atomic_fetch_add_explicit(base + o010 + w1p, d0l * h1l * w1l * g, memory_order_relaxed);
  atomic_fetch_add_explicit(base + o100, d1l * h0l * w0l * g, memory_order_relaxed);
  atomic_fetch_add_explicit(base + o100 + w1p, d1l * h0l * w1l * g, memory_order_relaxed);
  atomic_fetch_add_explicit(base + o110, d1l * h1l * w0l * g, memory_order_relaxed);
  atomic_fetch_add_explicit(base + o110 + w1p, d1l * h1l * w1l * g, memory_order_relaxed);
}

// ============================================================================
// Anti-Aliased 2D Separable Upsampling (bilinear & Keys cubic)
// ============================================================================

struct AaBuildTableParams {
  uint32_t in_size;
  uint32_t out_size;
  uint32_t max_taps;
  uint32_t is_cubic;
  float scale;
  float support;
  float invscale;
  uint32_t pad0;
};

struct Aa2DParams {
  uint32_t NC;
  uint32_t H1;
  uint32_t W1;
  uint32_t H2;
  uint32_t W2;
  uint32_t max_taps_h;
  uint32_t max_taps_w;
  uint32_t pad0;
  uint64_t total;
};

inline float aa_filter_eval(float x, uint is_cubic) {
  x = fabs(x);
  if (is_cubic == 0u) {
    return (x < 1.0f) ? (1.0f - x) : 0.0f;
  }
  constexpr float A = -0.5f;
  if (x < 1.0f) {
    return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
  }
  if (x < 2.0f) {
    return ((A * x - 5.0f * A) * x + 8.0f * A) * x - 4.0f * A;
  }
  return 0.0f;
}

kernel void aa_build_tables_f32(
    device int64_t* begins [[buffer(0)]],
    device int64_t* taps [[buffer(1)]],
    device float* weights [[buffer(2)]],
    constant AaBuildTableParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.out_size) {
    return;
  }
  const float center = p.scale * (static_cast<float>(tid) + 0.5f);
  const long lo_raw = long(center - p.support + 0.5f);
  const long lo = max(0l, lo_raw);
  const long hi_raw = long(center + p.support + 0.5f);
  const long hi = min(long(p.in_size), hi_raw);
  long n = hi - lo;
  if (n < 0l) {
    n = 0l;
  }
  if (n > long(p.max_taps)) {
    n = long(p.max_taps);
  }
  float total = 0.0f;
  for (long j = 0l; j < n; ++j) {
    const float arg = (static_cast<float>(j + lo) - center + 0.5f) * p.invscale;
    total += aa_filter_eval(arg, p.is_cubic);
  }
  device float* w_row = weights + ulong(tid) * ulong(p.max_taps);
  const float inv_total = (total != 0.0f) ? (1.0f / total) : 0.0f;
  for (long j = 0l; j < n; ++j) {
    const float arg = (static_cast<float>(j + lo) - center + 0.5f) * p.invscale;
    w_row[j] = aa_filter_eval(arg, p.is_cubic) * inv_total;
  }
  for (long j = n; j < long(p.max_taps); ++j) {
    w_row[j] = 0.0f;
  }
  begins[tid] = int64_t(lo);
  taps[tid] = int64_t(n);
}

template <typename T>
kernel void aa_2d_horizontal(
    device const T* input [[buffer(0)]],
    device const int64_t* begins [[buffer(1)]],
    device const int64_t* taps [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    device T* scratch [[buffer(4)]],
    constant Aa2DParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total) {
    return;
  }
  const long W2 = long(p.W2);
  const long w2 = long(idx) % W2;
  const long h1nc = long(idx) / W2;
  const long lo = long(begins[w2]);
  const long n = long(taps[w2]);
  device const float* w = weights + w2 * long(p.max_taps_w);
  device const T* src = input + h1nc * long(p.W1);
  float acc = 0.0f;
  for (long j = 0l; j < n; ++j) {
    acc += w[j] * static_cast<float>(src[lo + j]);
  }
  scratch[idx] = static_cast<T>(acc);
}

template <typename T>
kernel void aa_2d_vertical(
    device const T* scratch [[buffer(0)]],
    device const int64_t* begins [[buffer(1)]],
    device const int64_t* taps [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    device T* output [[buffer(4)]],
    constant Aa2DParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total) {
    return;
  }
  const long W2 = long(p.W2);
  const long H2 = long(p.H2);
  const long w2 = long(idx) % W2;
  const long h2 = (long(idx) / W2) % H2;
  const long nc = long(idx) / (W2 * H2);
  const long lo = long(begins[h2]);
  const long n = long(taps[h2]);
  device const float* w = weights + h2 * long(p.max_taps_h);
  float acc = 0.0f;
  for (long k = 0l; k < n; ++k) {
    acc += w[k] *
           static_cast<float>(scratch[(nc * long(p.H1) + lo + k) * W2 + w2]);
  }
  output[idx] = static_cast<T>(acc);
}

template <typename T>
kernel void aa_2d_backward_f32(
    device const T* grad_output [[buffer(0)]],
    device const int64_t* begins_h [[buffer(1)]],
    device const int64_t* taps_h [[buffer(2)]],
    device const float* weights_h [[buffer(3)]],
    device const int64_t* begins_w [[buffer(4)]],
    device const int64_t* taps_w [[buffer(5)]],
    device const float* weights_w [[buffer(6)]],
    device atomic<float>* grad_input [[buffer(7)]],
    constant Aa2DParams& p [[buffer(8)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total) {
    return;
  }
  const float g = static_cast<float>(grad_output[idx]);
  if (g == 0.0f) {
    return;
  }
  const long W2 = long(p.W2);
  const long H2 = long(p.H2);
  const long w2 = long(idx) % W2;
  const long h2 = (long(idx) / W2) % H2;
  const long nc = long(idx) / (W2 * H2);

  const long ylo = long(begins_h[h2]);
  const long yn = long(taps_h[h2]);
  const long xlo = long(begins_w[w2]);
  const long xn = long(taps_w[w2]);
  device const float* wy = weights_h + h2 * long(p.max_taps_h);
  device const float* wx = weights_w + w2 * long(p.max_taps_w);
  device atomic<float>* base = grad_input + nc * long(p.H1) * long(p.W1);
  for (long k = 0l; k < yn; ++k) {
    const float gy = wy[k] * g;
    device atomic<float>* row = base + (ylo + k) * long(p.W1);
    for (long j = 0l; j < xn; ++j) {
      atomic_fetch_add_explicit(row + xlo + j, wx[j] * gy, memory_order_relaxed);
    }
  }
}

// ============================================================================
// GridSampler 3D (Bilinear / Nearest; Zeros / Border / Reflection)
// ============================================================================

struct GridSampler3DParams {
  uint32_t N;
  uint32_t C;
  uint32_t inp_D;
  uint32_t inp_H;
  uint32_t inp_W;
  uint32_t out_D;
  uint32_t out_H;
  uint32_t out_W;
  uint32_t interp_mode;
  uint32_t pad_mode;
  uint32_t align_corners;
  uint32_t flags;  // bit 0: need_gi, bit 1: need_gg
  uint64_t total_pts;
};

inline float gs3d_unnormalize(float coord, long size, uint align_corners) {
  if (align_corners != 0u) {
    return ((coord + 1.0f) * 0.5f) * static_cast<float>(size - 1l);
  }
  return ((coord + 1.0f) * static_cast<float>(size) - 1.0f) * 0.5f;
}

inline float gs3d_unnormalize_grad(float coord, long size, uint align_corners,
                                   thread float& grad_in) {
  if (align_corners != 0u) {
    grad_in = static_cast<float>(size - 1l) * 0.5f;
    return ((coord + 1.0f) * 0.5f) * static_cast<float>(size - 1l);
  }
  grad_in = static_cast<float>(size) * 0.5f;
  return ((coord + 1.0f) * static_cast<float>(size) - 1.0f) * 0.5f;
}

inline float gs3d_clip(float in_v, long limit) {
  const float hi = static_cast<float>(limit - 1l);
  return (in_v < 0.0f) ? 0.0f : ((in_v > hi) ? hi : in_v);
}

inline float gs3d_clip_grad(float in_v, long limit, thread float& grad_in) {
  if (in_v <= 0.0f) {
    grad_in = 0.0f;
    return 0.0f;
  }
  const float hi = static_cast<float>(limit - 1l);
  if (in_v >= hi) {
    grad_in = 0.0f;
    return hi;
  }
  grad_in = 1.0f;
  return in_v;
}

inline float gs3d_reflect(float in_v, long twice_low, long twice_high) {
  if (twice_low == twice_high) {
    return 0.0f;
  }
  const float mn = static_cast<float>(twice_low) * 0.5f;
  const float span = static_cast<float>(twice_high - twice_low) * 0.5f;
  in_v = fabs(in_v - mn);
  const float extra = fmod(in_v, span);
  const int flips = int(floor(in_v / span));
  return ((flips & 1) == 0) ? (extra + mn) : (span - extra + mn);
}

inline float gs3d_reflect_grad(float in_v, long twice_low, long twice_high,
                               thread float& grad_in) {
  if (twice_low == twice_high) {
    grad_in = 0.0f;
    return 0.0f;
  }
  const float mn = static_cast<float>(twice_low) * 0.5f;
  const float span = static_cast<float>(twice_high - twice_low) * 0.5f;
  in_v = in_v - mn;
  float mult = 1.0f;
  if (in_v < 0.0f) {
    mult = -1.0f;
    in_v = -in_v;
  }
  const float extra = fmod(in_v, span);
  const int flips = int(floor(in_v / span));
  if ((flips & 1) == 0) {
    grad_in = mult;
    return extra + mn;
  }
  grad_in = -mult;
  return span - extra + mn;
}

inline float gs3d_safe_coord(float c) {
  return (!isfinite(c) || c > 2147483520.0f || c < -2147483520.0f) ? -100.0f : c;
}

inline float gs3d_source_idx(float coord, long size, uint pad_mode,
                             uint align_corners) {
  coord = gs3d_unnormalize(coord, size, align_corners);
  if (pad_mode == 1u) {
    coord = gs3d_clip(coord, size);
  } else if (pad_mode == 2u) {
    if (align_corners != 0u) {
      coord = gs3d_reflect(coord, 0l, 2l * (size - 1l));
    } else {
      coord = gs3d_reflect(coord, -1l, 2l * size - 1l);
    }
    coord = gs3d_clip(coord, size);
  }
  return gs3d_safe_coord(coord);
}

inline float gs3d_source_idx_grad(float coord, long size, uint pad_mode,
                                  uint align_corners, thread float& grad_in) {
  coord = gs3d_unnormalize_grad(coord, size, align_corners, grad_in);
  if (pad_mode == 1u) {
    float gc = 1.0f;
    coord = gs3d_clip_grad(coord, size, gc);
    grad_in *= gc;
  } else if (pad_mode == 2u) {
    float gr = 1.0f;
    float gc = 1.0f;
    if (align_corners != 0u) {
      coord = gs3d_reflect_grad(coord, 0l, 2l * (size - 1l), gr);
    } else {
      coord = gs3d_reflect_grad(coord, -1l, 2l * size - 1l, gr);
    }
    coord = gs3d_clip_grad(coord, size, gc);
    grad_in *= gr * gc;
  }
  return gs3d_safe_coord(coord);
}

inline bool gs3d_in_bounds(long d, long h, long w, long D, long H, long W) {
  return d >= 0l && d < D && h >= 0l && h < H && w >= 0l && w < W;
}

template <typename T>
kernel void grid_sampler_3d_fwd(
    device const T* input [[buffer(0)]],
    device const T* grid [[buffer(1)]],
    device T* output [[buffer(2)]],
    constant GridSampler3DParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_pts) {
    return;
  }
  const long out_W = long(p.out_W);
  const long out_H = long(p.out_H);
  const long out_D = long(p.out_D);
  const long out_vol = out_D * out_H * out_W;
  const long w = long(idx) % out_W;
  const long h = (long(idx) / out_W) % out_H;
  const long d = (long(idx) / (out_W * out_H)) % out_D;
  const long n = long(idx) / out_vol;

  const long inp_D = long(p.inp_D);
  const long inp_H = long(p.inp_H);
  const long inp_W = long(p.inp_W);
  const long inp_vol = inp_D * inp_H * inp_W;
  const long C = long(p.C);

  const float gx = static_cast<float>(grid[idx * 3ul + 0ul]);
  const float gy = static_cast<float>(grid[idx * 3ul + 1ul]);
  const float gz = static_cast<float>(grid[idx * 3ul + 2ul]);
  const float ix = gs3d_source_idx(gx, inp_W, p.pad_mode, p.align_corners);
  const float iy = gs3d_source_idx(gy, inp_H, p.pad_mode, p.align_corners);
  const float iz = gs3d_source_idx(gz, inp_D, p.pad_mode, p.align_corners);

  device const T* inp_n = input + n * C * inp_vol;
  device T* out_pt = output + n * C * out_vol + (d * out_H + h) * out_W + w;

  if (p.interp_mode == 0u) {
    const long ix_tnw = long(floor(ix));
    const long iy_tnw = long(floor(iy));
    const long iz_tnw = long(floor(iz));
    const long ix_bse = ix_tnw + 1l;
    const long iy_bse = iy_tnw + 1l;
    const long iz_bse = iz_tnw + 1l;

    const float dx1 = ix - static_cast<float>(ix_tnw);
    const float dy1 = iy - static_cast<float>(iy_tnw);
    const float dz1 = iz - static_cast<float>(iz_tnw);
    const float dx0 = 1.0f - dx1;
    const float dy0 = 1.0f - dy1;
    const float dz0 = 1.0f - dz1;

    const float tnw = dx0 * dy0 * dz0;
    const float tne = dx1 * dy0 * dz0;
    const float tsw = dx0 * dy1 * dz0;
    const float tse = dx1 * dy1 * dz0;
    const float bnw = dx0 * dy0 * dz1;
    const float bne = dx1 * dy0 * dz1;
    const float bsw = dx0 * dy1 * dz1;
    const float bse = dx1 * dy1 * dz1;

    for (long c = 0l; c < C; ++c) {
      device const T* pl = inp_n + c * inp_vol;
      float acc = 0.0f;
      if (gs3d_in_bounds(iz_tnw, iy_tnw, ix_tnw, inp_D, inp_H, inp_W))
        acc += static_cast<float>(pl[(iz_tnw * inp_H + iy_tnw) * inp_W + ix_tnw]) * tnw;
      if (gs3d_in_bounds(iz_tnw, iy_tnw, ix_bse, inp_D, inp_H, inp_W))
        acc += static_cast<float>(pl[(iz_tnw * inp_H + iy_tnw) * inp_W + ix_bse]) * tne;
      if (gs3d_in_bounds(iz_tnw, iy_bse, ix_tnw, inp_D, inp_H, inp_W))
        acc += static_cast<float>(pl[(iz_tnw * inp_H + iy_bse) * inp_W + ix_tnw]) * tsw;
      if (gs3d_in_bounds(iz_tnw, iy_bse, ix_bse, inp_D, inp_H, inp_W))
        acc += static_cast<float>(pl[(iz_tnw * inp_H + iy_bse) * inp_W + ix_bse]) * tse;
      if (gs3d_in_bounds(iz_bse, iy_tnw, ix_tnw, inp_D, inp_H, inp_W))
        acc += static_cast<float>(pl[(iz_bse * inp_H + iy_tnw) * inp_W + ix_tnw]) * bnw;
      if (gs3d_in_bounds(iz_bse, iy_tnw, ix_bse, inp_D, inp_H, inp_W))
        acc += static_cast<float>(pl[(iz_bse * inp_H + iy_tnw) * inp_W + ix_bse]) * bne;
      if (gs3d_in_bounds(iz_bse, iy_bse, ix_tnw, inp_D, inp_H, inp_W))
        acc += static_cast<float>(pl[(iz_bse * inp_H + iy_bse) * inp_W + ix_tnw]) * bsw;
      if (gs3d_in_bounds(iz_bse, iy_bse, ix_bse, inp_D, inp_H, inp_W))
        acc += static_cast<float>(pl[(iz_bse * inp_H + iy_bse) * inp_W + ix_bse]) * bse;
      out_pt[c * out_vol] = static_cast<T>(acc);
    }
  } else {
    const long ix_n = long(rint(ix));
    const long iy_n = long(rint(iy));
    const long iz_n = long(rint(iz));
    const bool ok = gs3d_in_bounds(iz_n, iy_n, ix_n, inp_D, inp_H, inp_W);
    const long off = (iz_n * inp_H + iy_n) * inp_W + ix_n;
    for (long c = 0l; c < C; ++c) {
      out_pt[c * out_vol] = ok ? inp_n[c * inp_vol + off] : static_cast<T>(0.0f);
    }
  }
}

template <typename T>
kernel void grid_sampler_3d_bwd_f32(
    device const T* grad_output [[buffer(0)]],
    device const T* input [[buffer(1)]],
    device const T* grid [[buffer(2)]],
    device atomic<float>* grad_input [[buffer(3)]],
    device T* grad_grid [[buffer(4)]],
    constant GridSampler3DParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_pts) {
    return;
  }
  const long out_W = long(p.out_W);
  const long out_H = long(p.out_H);
  const long out_D = long(p.out_D);
  const long out_vol = out_D * out_H * out_W;
  const long w = long(idx) % out_W;
  const long h = (long(idx) / out_W) % out_H;
  const long d = (long(idx) / (out_W * out_H)) % out_D;
  const long n = long(idx) / out_vol;

  const long inp_D = long(p.inp_D);
  const long inp_H = long(p.inp_H);
  const long inp_W = long(p.inp_W);
  const long inp_vol = inp_D * inp_H * inp_W;
  const long C = long(p.C);
  const bool need_gi = (p.flags & 1u) != 0u;
  const bool need_gg = (p.flags & 2u) != 0u;

  float gix_mult = 1.0f;
  float giy_mult = 1.0f;
  float giz_mult = 1.0f;
  const float ix = gs3d_source_idx_grad(
      static_cast<float>(grid[idx * 3ul + 0ul]), inp_W, p.pad_mode,
      p.align_corners, gix_mult);
  const float iy = gs3d_source_idx_grad(
      static_cast<float>(grid[idx * 3ul + 1ul]), inp_H, p.pad_mode,
      p.align_corners, giy_mult);
  const float iz = gs3d_source_idx_grad(
      static_cast<float>(grid[idx * 3ul + 2ul]), inp_D, p.pad_mode,
      p.align_corners, giz_mult);

  device const T* go_pt = grad_output + n * C * out_vol + (d * out_H + h) * out_W + w;
  device const T* inp_n = input + n * C * inp_vol;
  device atomic<float>* gi_n = grad_input + n * C * inp_vol;

  if (p.interp_mode == 0u) {
    const long ix_tnw = long(floor(ix));
    const long iy_tnw = long(floor(iy));
    const long iz_tnw = long(floor(iz));
    const long ix_bse = ix_tnw + 1l;
    const long iy_bse = iy_tnw + 1l;
    const long iz_bse = iz_tnw + 1l;

    const float dx1 = ix - static_cast<float>(ix_tnw);
    const float dy1 = iy - static_cast<float>(iy_tnw);
    const float dz1 = iz - static_cast<float>(iz_tnw);
    const float dx0 = 1.0f - dx1;
    const float dy0 = 1.0f - dy1;
    const float dz0 = 1.0f - dz1;

    const float tnw = dx0 * dy0 * dz0;
    const float tne = dx1 * dy0 * dz0;
    const float tsw = dx0 * dy1 * dz0;
    const float tse = dx1 * dy1 * dz0;
    const float bnw = dx0 * dy0 * dz1;
    const float bne = dx1 * dy0 * dz1;
    const float bsw = dx0 * dy1 * dz1;
    const float bse = dx1 * dy1 * dz1;

    float gix = 0.0f;
    float giy = 0.0f;
    float giz = 0.0f;
    for (long c = 0l; c < C; ++c) {
      const float gOut = static_cast<float>(go_pt[c * out_vol]);
      device const T* pl = inp_n + c * inp_vol;
      device atomic<float>* gi_pl = gi_n + c * inp_vol;

      if (gs3d_in_bounds(iz_tnw, iy_tnw, ix_tnw, inp_D, inp_H, inp_W)) {
        const long off = (iz_tnw * inp_H + iy_tnw) * inp_W + ix_tnw;
        if (need_gi) atomic_fetch_add_explicit(gi_pl + off, tnw * gOut, memory_order_relaxed);
        if (need_gg) {
          const float v = static_cast<float>(pl[off]);
          gix -= v * dy0 * dz0 * gOut;
          giy -= v * dx0 * dz0 * gOut;
          giz -= v * dx0 * dy0 * gOut;
        }
      }
      if (gs3d_in_bounds(iz_tnw, iy_tnw, ix_bse, inp_D, inp_H, inp_W)) {
        const long off = (iz_tnw * inp_H + iy_tnw) * inp_W + ix_bse;
        if (need_gi) atomic_fetch_add_explicit(gi_pl + off, tne * gOut, memory_order_relaxed);
        if (need_gg) {
          const float v = static_cast<float>(pl[off]);
          gix += v * dy0 * dz0 * gOut;
          giy -= v * dx1 * dz0 * gOut;
          giz -= v * dx1 * dy0 * gOut;
        }
      }
      if (gs3d_in_bounds(iz_tnw, iy_bse, ix_tnw, inp_D, inp_H, inp_W)) {
        const long off = (iz_tnw * inp_H + iy_bse) * inp_W + ix_tnw;
        if (need_gi) atomic_fetch_add_explicit(gi_pl + off, tsw * gOut, memory_order_relaxed);
        if (need_gg) {
          const float v = static_cast<float>(pl[off]);
          gix -= v * dy1 * dz0 * gOut;
          giy += v * dx0 * dz0 * gOut;
          giz -= v * dx0 * dy1 * gOut;
        }
      }
      if (gs3d_in_bounds(iz_tnw, iy_bse, ix_bse, inp_D, inp_H, inp_W)) {
        const long off = (iz_tnw * inp_H + iy_bse) * inp_W + ix_bse;
        if (need_gi) atomic_fetch_add_explicit(gi_pl + off, tse * gOut, memory_order_relaxed);
        if (need_gg) {
          const float v = static_cast<float>(pl[off]);
          gix += v * dy1 * dz0 * gOut;
          giy += v * dx1 * dz0 * gOut;
          giz -= v * dx1 * dy1 * gOut;
        }
      }
      if (gs3d_in_bounds(iz_bse, iy_tnw, ix_tnw, inp_D, inp_H, inp_W)) {
        const long off = (iz_bse * inp_H + iy_tnw) * inp_W + ix_tnw;
        if (need_gi) atomic_fetch_add_explicit(gi_pl + off, bnw * gOut, memory_order_relaxed);
        if (need_gg) {
          const float v = static_cast<float>(pl[off]);
          gix -= v * dy0 * dz1 * gOut;
          giy -= v * dx0 * dz1 * gOut;
          giz += v * dx0 * dy0 * gOut;
        }
      }
      if (gs3d_in_bounds(iz_bse, iy_tnw, ix_bse, inp_D, inp_H, inp_W)) {
        const long off = (iz_bse * inp_H + iy_tnw) * inp_W + ix_bse;
        if (need_gi) atomic_fetch_add_explicit(gi_pl + off, bne * gOut, memory_order_relaxed);
        if (need_gg) {
          const float v = static_cast<float>(pl[off]);
          gix += v * dy0 * dz1 * gOut;
          giy -= v * dx1 * dz1 * gOut;
          giz += v * dx1 * dy0 * gOut;
        }
      }
      if (gs3d_in_bounds(iz_bse, iy_bse, ix_tnw, inp_D, inp_H, inp_W)) {
        const long off = (iz_bse * inp_H + iy_bse) * inp_W + ix_tnw;
        if (need_gi) atomic_fetch_add_explicit(gi_pl + off, bsw * gOut, memory_order_relaxed);
        if (need_gg) {
          const float v = static_cast<float>(pl[off]);
          gix -= v * dy1 * dz1 * gOut;
          giy += v * dx0 * dz1 * gOut;
          giz += v * dx0 * dy1 * gOut;
        }
      }
      if (gs3d_in_bounds(iz_bse, iy_bse, ix_bse, inp_D, inp_H, inp_W)) {
        const long off = (iz_bse * inp_H + iy_bse) * inp_W + ix_bse;
        if (need_gi) atomic_fetch_add_explicit(gi_pl + off, bse * gOut, memory_order_relaxed);
        if (need_gg) {
          const float v = static_cast<float>(pl[off]);
          gix += v * dy1 * dz1 * gOut;
          giy += v * dx1 * dz1 * gOut;
          giz += v * dx1 * dy1 * gOut;
        }
      }
    }
    if (need_gg) {
      grad_grid[idx * 3ul + 0ul] = static_cast<T>(gix_mult * gix);
      grad_grid[idx * 3ul + 1ul] = static_cast<T>(giy_mult * giy);
      grad_grid[idx * 3ul + 2ul] = static_cast<T>(giz_mult * giz);
    }
  } else {
    if (need_gi) {
      const long ix_n = long(rint(ix));
      const long iy_n = long(rint(iy));
      const long iz_n = long(rint(iz));
      if (gs3d_in_bounds(iz_n, iy_n, ix_n, inp_D, inp_H, inp_W)) {
        const long off = (iz_n * inp_H + iy_n) * inp_W + ix_n;
        for (long c = 0l; c < C; ++c) {
          atomic_fetch_add_explicit(
              gi_n + c * inp_vol + off, static_cast<float>(go_pt[c * out_vol]),
              memory_order_relaxed);
        }
      }
    }
    if (need_gg) {
      grad_grid[idx * 3ul + 0ul] = static_cast<T>(0.0f);
      grad_grid[idx * 3ul + 1ul] = static_cast<T>(0.0f);
      grad_grid[idx * 3ul + 2ul] = static_cast<T>(0.0f);
    }
  }
}

// ============================================================================
// RoIAlign, RoIPool, PSRoIAlign, PSRoIPool, NMS, BoxIoU
// ============================================================================

struct RoiParams {
  uint32_t N;
  uint32_t C;
  uint32_t H;
  uint32_t W;
  uint32_t R;
  uint32_t out_C;
  uint32_t pooled_h;
  uint32_t pooled_w;
  int32_t sampling_ratio;
  uint32_t aligned;
  float spatial_scale;
  uint32_t pad0;
  uint64_t total_out;
};

template <typename T>
inline float roi_bilinear_sample(device const T* plane, int height, int width,
                                 float y, float x) {
  if (y < -1.0f || y > float(height) || x < -1.0f || x > float(width)) {
    return 0.0f;
  }
  if (y <= 0.0f) y = 0.0f;
  if (x <= 0.0f) x = 0.0f;
  int y_low = int(y);
  int x_low = int(x);
  int y_high = y_low + 1;
  int x_high = x_low + 1;
  if (y_low >= height - 1) {
    y_high = y_low;
    y = float(y_low);
  }
  if (x_low >= width - 1) {
    x_high = x_low;
    x = float(x_low);
  }
  const float ly = y - float(y_low);
  const float lx = x - float(x_low);
  const float hy = 1.0f - ly;
  const float hx = 1.0f - lx;
  return hy * hx * static_cast<float>(plane[y_low * width + x_low]) +
         hy * lx * static_cast<float>(plane[y_low * width + x_high]) +
         ly * hx * static_cast<float>(plane[y_high * width + x_low]) +
         ly * lx * static_cast<float>(plane[y_high * width + x_high]);
}

inline void roi_bilinear_bwd_scatter(device atomic<float>* g_plane, int height,
                                     int width, float y, float x,
                                     float grad_val) {
  if (y < -1.0f || y > float(height) || x < -1.0f || x > float(width)) {
    return;
  }
  if (y <= 0.0f) y = 0.0f;
  if (x <= 0.0f) x = 0.0f;
  int y_low = int(y);
  int x_low = int(x);
  int y_high = y_low + 1;
  int x_high = x_low + 1;
  if (y_low >= height - 1) {
    y_high = y_low;
    y = float(y_low);
  }
  if (x_low >= width - 1) {
    x_high = x_low;
    x = float(x_low);
  }
  const float ly = y - float(y_low);
  const float lx = x - float(x_low);
  const float hy = 1.0f - ly;
  const float hx = 1.0f - lx;
  atomic_fetch_add_explicit(g_plane + y_low * width + x_low, hy * hx * grad_val,
                            memory_order_relaxed);
  atomic_fetch_add_explicit(g_plane + y_low * width + x_high, hy * lx * grad_val,
                            memory_order_relaxed);
  atomic_fetch_add_explicit(g_plane + y_high * width + x_low, ly * hx * grad_val,
                            memory_order_relaxed);
  atomic_fetch_add_explicit(g_plane + y_high * width + x_high, ly * lx * grad_val,
                            memory_order_relaxed);
}

template <typename T>
kernel void roi_align_fwd(
    device const T* input [[buffer(0)]],
    device const T* rois [[buffer(1)]],
    device T* output [[buffer(2)]],
    constant RoiParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const long pw = long(idx) % long(p.pooled_w);
  const long ph = (long(idx) / long(p.pooled_w)) % long(p.pooled_h);
  const long c = (long(idx) / (long(p.pooled_w) * long(p.pooled_h))) % long(p.C);
  const long r = long(idx) / (long(p.C) * long(p.pooled_h) * long(p.pooled_w));
  device const T* rv = rois + r * 5l;
  const int batch = int(static_cast<float>(rv[0]));
  if (batch < 0 || batch >= int(p.N)) {
    output[idx] = static_cast<T>(0.0f);
    return;
  }
  const float offset = (p.aligned != 0u) ? 0.5f : 0.0f;
  const float roi_start_w = static_cast<float>(rv[1]) * p.spatial_scale - offset;
  const float roi_start_h = static_cast<float>(rv[2]) * p.spatial_scale - offset;
  const float roi_end_w = static_cast<float>(rv[3]) * p.spatial_scale - offset;
  const float roi_end_h = static_cast<float>(rv[4]) * p.spatial_scale - offset;
  float roi_w = roi_end_w - roi_start_w;
  float roi_h = roi_end_h - roi_start_h;
  if (p.aligned == 0u) {
    roi_w = max(roi_w, 1.0f);
    roi_h = max(roi_h, 1.0f);
  }
  const float bin_h = roi_h / float(p.pooled_h);
  const float bin_w = roi_w / float(p.pooled_w);
  const int grid_h = (p.sampling_ratio > 0) ? p.sampling_ratio : int(ceil(bin_h));
  const int grid_w = (p.sampling_ratio > 0) ? p.sampling_ratio : int(ceil(bin_w));
  const float count = float(max(grid_h * grid_w, 1));
  device const T* plane = input + (long(batch) * long(p.C) + c) * long(p.H) * long(p.W);
  float val = 0.0f;
  for (int iy = 0; iy < grid_h; ++iy) {
    const float y = roi_start_h + float(ph) * bin_h +
                    (float(iy) + 0.5f) * bin_h / float(grid_h);
    for (int ix = 0; ix < grid_w; ++ix) {
      const float x = roi_start_w + float(pw) * bin_w +
                      (float(ix) + 0.5f) * bin_w / float(grid_w);
      val += roi_bilinear_sample(plane, int(p.H), int(p.W), y, x);
    }
  }
  output[idx] = static_cast<T>(val / count);
}

template <typename T>
kernel void roi_align_bwd_f32(
    device const T* grad_output [[buffer(0)]],
    device const T* rois [[buffer(1)]],
    device atomic<float>* grad_input [[buffer(2)]],
    constant RoiParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const float go = static_cast<float>(grad_output[idx]);
  if (go == 0.0f) {
    return;
  }
  const long pw = long(idx) % long(p.pooled_w);
  const long ph = (long(idx) / long(p.pooled_w)) % long(p.pooled_h);
  const long c = (long(idx) / (long(p.pooled_w) * long(p.pooled_h))) % long(p.C);
  const long r = long(idx) / (long(p.C) * long(p.pooled_h) * long(p.pooled_w));
  device const T* rv = rois + r * 5l;
  const int batch = int(static_cast<float>(rv[0]));
  if (batch < 0 || batch >= int(p.N)) {
    return;
  }
  const float offset = (p.aligned != 0u) ? 0.5f : 0.0f;
  const float roi_start_w = static_cast<float>(rv[1]) * p.spatial_scale - offset;
  const float roi_start_h = static_cast<float>(rv[2]) * p.spatial_scale - offset;
  const float roi_end_w = static_cast<float>(rv[3]) * p.spatial_scale - offset;
  const float roi_end_h = static_cast<float>(rv[4]) * p.spatial_scale - offset;
  float roi_w = roi_end_w - roi_start_w;
  float roi_h = roi_end_h - roi_start_h;
  if (p.aligned == 0u) {
    roi_w = max(roi_w, 1.0f);
    roi_h = max(roi_h, 1.0f);
  }
  const float bin_h = roi_h / float(p.pooled_h);
  const float bin_w = roi_w / float(p.pooled_w);
  const int grid_h = (p.sampling_ratio > 0) ? p.sampling_ratio : int(ceil(bin_h));
  const int grid_w = (p.sampling_ratio > 0) ? p.sampling_ratio : int(ceil(bin_w));
  const float grad_val = go / float(max(grid_h * grid_w, 1));
  device atomic<float>* g_plane =
      grad_input + (long(batch) * long(p.C) + c) * long(p.H) * long(p.W);
  for (int iy = 0; iy < grid_h; ++iy) {
    const float y = roi_start_h + float(ph) * bin_h +
                    (float(iy) + 0.5f) * bin_h / float(grid_h);
    for (int ix = 0; ix < grid_w; ++ix) {
      const float x = roi_start_w + float(pw) * bin_w +
                      (float(ix) + 0.5f) * bin_w / float(grid_w);
      roi_bilinear_bwd_scatter(g_plane, int(p.H), int(p.W), y, x, grad_val);
    }
  }
}

inline long roi_round_half_away(float x) {
  return long(copysign(floor(fabs(x) + 0.5f), x));
}

template <typename T>
kernel void roi_pool_fwd(
    device const T* input [[buffer(0)]],
    device const T* rois [[buffer(1)]],
    device T* output [[buffer(2)]],
    constant RoiParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const long pw = long(idx) % long(p.pooled_w);
  const long ph = (long(idx) / long(p.pooled_w)) % long(p.pooled_h);
  const long c = (long(idx) / (long(p.pooled_w) * long(p.pooled_h))) % long(p.C);
  const long r = long(idx) / (long(p.C) * long(p.pooled_h) * long(p.pooled_w));
  device const T* rv = rois + r * 5l;
  const int batch = int(static_cast<float>(rv[0]));
  output[idx] = static_cast<T>(0.0f);
  if (batch < 0 || batch >= int(p.N)) {
    return;
  }
  const long start_w = roi_round_half_away(static_cast<float>(rv[1]) * p.spatial_scale);
  const long start_h = roi_round_half_away(static_cast<float>(rv[2]) * p.spatial_scale);
  const long end_w = roi_round_half_away(static_cast<float>(rv[3]) * p.spatial_scale);
  const long end_h = roi_round_half_away(static_cast<float>(rv[4]) * p.spatial_scale);
  const long roi_w = max(end_w - start_w + 1l, 1l);
  const long roi_h = max(end_h - start_h + 1l, 1l);
  const long ph_lim = long(p.pooled_h);
  const long pw_lim = long(p.pooled_w);
  const long hstart = clamp((ph * roi_h) / ph_lim + start_h, 0l, long(p.H));
  const long hend = clamp(((ph + 1l) * roi_h + ph_lim - 1l) / ph_lim + start_h, 0l, long(p.H));
  const long wstart = clamp((pw * roi_w) / pw_lim + start_w, 0l, long(p.W));
  const long wend = clamp(((pw + 1l) * roi_w + pw_lim - 1l) / pw_lim + start_w, 0l, long(p.W));
  if (hend <= hstart || wend <= wstart) {
    return;
  }
  device const T* plane = input + (long(batch) * long(p.C) + c) * long(p.H) * long(p.W);
  float maxval = -INFINITY;
  for (long h = hstart; h < hend; ++h) {
    for (long w = wstart; w < wend; ++w) {
      maxval = max(maxval, static_cast<float>(plane[h * long(p.W) + w]));
    }
  }
  output[idx] = static_cast<T>(maxval);
}

template <typename T>
kernel void roi_pool_bwd_f32(
    device const T* grad_output [[buffer(0)]],
    device const T* input [[buffer(1)]],
    device const T* rois [[buffer(2)]],
    device atomic<float>* grad_input [[buffer(3)]],
    constant RoiParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const float go = static_cast<float>(grad_output[idx]);
  if (go == 0.0f) {
    return;
  }
  const long pw = long(idx) % long(p.pooled_w);
  const long ph = (long(idx) / long(p.pooled_w)) % long(p.pooled_h);
  const long c = (long(idx) / (long(p.pooled_w) * long(p.pooled_h))) % long(p.C);
  const long r = long(idx) / (long(p.C) * long(p.pooled_h) * long(p.pooled_w));
  device const T* rv = rois + r * 5l;
  const int batch = int(static_cast<float>(rv[0]));
  if (batch < 0 || batch >= int(p.N)) {
    return;
  }
  const long start_w = roi_round_half_away(static_cast<float>(rv[1]) * p.spatial_scale);
  const long start_h = roi_round_half_away(static_cast<float>(rv[2]) * p.spatial_scale);
  const long end_w = roi_round_half_away(static_cast<float>(rv[3]) * p.spatial_scale);
  const long end_h = roi_round_half_away(static_cast<float>(rv[4]) * p.spatial_scale);
  const long roi_w = max(end_w - start_w + 1l, 1l);
  const long roi_h = max(end_h - start_h + 1l, 1l);
  const long ph_lim = long(p.pooled_h);
  const long pw_lim = long(p.pooled_w);
  const long hstart = clamp((ph * roi_h) / ph_lim + start_h, 0l, long(p.H));
  const long hend = clamp(((ph + 1l) * roi_h + ph_lim - 1l) / ph_lim + start_h, 0l, long(p.H));
  const long wstart = clamp((pw * roi_w) / pw_lim + start_w, 0l, long(p.W));
  const long wend = clamp(((pw + 1l) * roi_w + pw_lim - 1l) / pw_lim + start_w, 0l, long(p.W));
  if (hend <= hstart || wend <= wstart) {
    return;
  }
  const long plane_off = (long(batch) * long(p.C) + c) * long(p.H) * long(p.W);
  device const T* plane = input + plane_off;
  float maxval = -INFINITY;
  long max_h = hstart;
  long max_w = wstart;
  for (long h = hstart; h < hend; ++h) {
    for (long w = wstart; w < wend; ++w) {
      const float v = static_cast<float>(plane[h * long(p.W) + w]);
      if (v > maxval) {
        maxval = v;
        max_h = h;
        max_w = w;
      }
    }
  }
  atomic_fetch_add_explicit(grad_input + plane_off + max_h * long(p.W) + max_w,
                            go, memory_order_relaxed);
}

template <typename T>
kernel void ps_roi_align_fwd(
    device const T* input [[buffer(0)]],
    device const T* rois [[buffer(1)]],
    device T* output [[buffer(2)]],
    constant RoiParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const long pw = long(idx) % long(p.pooled_w);
  const long ph = (long(idx) / long(p.pooled_w)) % long(p.pooled_h);
  const long c = (long(idx) / (long(p.pooled_w) * long(p.pooled_h))) % long(p.out_C);
  const long r = long(idx) / (long(p.out_C) * long(p.pooled_h) * long(p.pooled_w));
  device const T* rv = rois + r * 5l;
  const int batch = int(static_cast<float>(rv[0]));
  if (batch < 0 || batch >= int(p.N)) {
    output[idx] = static_cast<T>(0.0f);
    return;
  }
  const float roi_start_w = static_cast<float>(rv[1]) * p.spatial_scale - 0.5f;
  const float roi_start_h = static_cast<float>(rv[2]) * p.spatial_scale - 0.5f;
  const float roi_end_w = static_cast<float>(rv[3]) * p.spatial_scale - 0.5f;
  const float roi_end_h = static_cast<float>(rv[4]) * p.spatial_scale - 0.5f;
  const float bin_h = (roi_end_h - roi_start_h) / float(p.pooled_h);
  const float bin_w = (roi_end_w - roi_start_w) / float(p.pooled_w);
  const int grid_h = (p.sampling_ratio > 0) ? p.sampling_ratio : int(ceil(bin_h));
  const int grid_w = (p.sampling_ratio > 0) ? p.sampling_ratio : int(ceil(bin_w));
  const float count = float(max(grid_h * grid_w, 1));
  const long c_in = (c * long(p.pooled_h) + ph) * long(p.pooled_w) + pw;
  device const T* plane = input + (long(batch) * long(p.C) + c_in) * long(p.H) * long(p.W);
  float val = 0.0f;
  for (int iy = 0; iy < grid_h; ++iy) {
    const float y = roi_start_h + float(ph) * bin_h +
                    (float(iy) + 0.5f) * bin_h / float(grid_h);
    for (int ix = 0; ix < grid_w; ++ix) {
      const float x = roi_start_w + float(pw) * bin_w +
                      (float(ix) + 0.5f) * bin_w / float(grid_w);
      val += roi_bilinear_sample(plane, int(p.H), int(p.W), y, x);
    }
  }
  output[idx] = static_cast<T>(val / count);
}

template <typename T>
kernel void ps_roi_align_bwd_f32(
    device const T* grad_output [[buffer(0)]],
    device const T* rois [[buffer(1)]],
    device atomic<float>* grad_input [[buffer(2)]],
    constant RoiParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const float go = static_cast<float>(grad_output[idx]);
  if (go == 0.0f) {
    return;
  }
  const long pw = long(idx) % long(p.pooled_w);
  const long ph = (long(idx) / long(p.pooled_w)) % long(p.pooled_h);
  const long c = (long(idx) / (long(p.pooled_w) * long(p.pooled_h))) % long(p.out_C);
  const long r = long(idx) / (long(p.out_C) * long(p.pooled_h) * long(p.pooled_w));
  device const T* rv = rois + r * 5l;
  const int batch = int(static_cast<float>(rv[0]));
  if (batch < 0 || batch >= int(p.N)) {
    return;
  }
  const float roi_start_w = static_cast<float>(rv[1]) * p.spatial_scale - 0.5f;
  const float roi_start_h = static_cast<float>(rv[2]) * p.spatial_scale - 0.5f;
  const float roi_end_w = static_cast<float>(rv[3]) * p.spatial_scale - 0.5f;
  const float roi_end_h = static_cast<float>(rv[4]) * p.spatial_scale - 0.5f;
  const float bin_h = (roi_end_h - roi_start_h) / float(p.pooled_h);
  const float bin_w = (roi_end_w - roi_start_w) / float(p.pooled_w);
  const int grid_h = (p.sampling_ratio > 0) ? p.sampling_ratio : int(ceil(bin_h));
  const int grid_w = (p.sampling_ratio > 0) ? p.sampling_ratio : int(ceil(bin_w));
  const float grad_val = go / float(max(grid_h * grid_w, 1));
  const long c_in = (c * long(p.pooled_h) + ph) * long(p.pooled_w) + pw;
  device atomic<float>* g_plane =
      grad_input + (long(batch) * long(p.C) + c_in) * long(p.H) * long(p.W);
  for (int iy = 0; iy < grid_h; ++iy) {
    const float y = roi_start_h + float(ph) * bin_h +
                    (float(iy) + 0.5f) * bin_h / float(grid_h);
    for (int ix = 0; ix < grid_w; ++ix) {
      const float x = roi_start_w + float(pw) * bin_w +
                      (float(ix) + 0.5f) * bin_w / float(grid_w);
      roi_bilinear_bwd_scatter(g_plane, int(p.H), int(p.W), y, x, grad_val);
    }
  }
}

template <typename T>
kernel void ps_roi_pool_fwd(
    device const T* input [[buffer(0)]],
    device const T* rois [[buffer(1)]],
    device T* output [[buffer(2)]],
    constant RoiParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const long pw = long(idx) % long(p.pooled_w);
  const long ph = (long(idx) / long(p.pooled_w)) % long(p.pooled_h);
  const long c = (long(idx) / (long(p.pooled_w) * long(p.pooled_h))) % long(p.out_C);
  const long r = long(idx) / (long(p.out_C) * long(p.pooled_h) * long(p.pooled_w));
  device const T* rv = rois + r * 5l;
  const int batch = int(static_cast<float>(rv[0]));
  output[idx] = static_cast<T>(0.0f);
  if (batch < 0 || batch >= int(p.N)) {
    return;
  }
  const long start_w = roi_round_half_away(static_cast<float>(rv[1]) * p.spatial_scale);
  const long start_h = roi_round_half_away(static_cast<float>(rv[2]) * p.spatial_scale);
  const long end_w = roi_round_half_away(static_cast<float>(rv[3]) * p.spatial_scale);
  const long end_h = roi_round_half_away(static_cast<float>(rv[4]) * p.spatial_scale);
  const long roi_w = max(end_w - start_w, 1l);
  const long roi_h = max(end_h - start_h, 1l);
  const long ph_lim = long(p.pooled_h);
  const long pw_lim = long(p.pooled_w);
  const long hstart = clamp((ph * roi_h) / ph_lim + start_h, 0l, long(p.H) - 1l);
  const long hend = clamp(((ph + 1l) * roi_h + ph_lim - 1l) / ph_lim + start_h, 0l, long(p.H) - 1l);
  const long wstart = clamp((pw * roi_w) / pw_lim + start_w, 0l, long(p.W) - 1l);
  const long wend = clamp(((pw + 1l) * roi_w + pw_lim - 1l) / pw_lim + start_w, 0l, long(p.W) - 1l);
  if (hend <= hstart || wend <= wstart) {
    return;
  }
  const long c_in = (c * long(p.pooled_h) + ph) * long(p.pooled_w) + pw;
  device const T* plane = input + (long(batch) * long(p.C) + c_in) * long(p.H) * long(p.W);
  float sum = 0.0f;
  for (long h = hstart; h < hend; ++h) {
    for (long w = wstart; w < wend; ++w) {
      sum += static_cast<float>(plane[h * long(p.W) + w]);
    }
  }
  const float area = float((hend - hstart) * (wend - wstart));
  output[idx] = static_cast<T>(sum / area);
}

template <typename T>
kernel void ps_roi_pool_bwd_f32(
    device const T* grad_output [[buffer(0)]],
    device const T* rois [[buffer(1)]],
    device atomic<float>* grad_input [[buffer(2)]],
    constant RoiParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_out) {
    return;
  }
  const float go = static_cast<float>(grad_output[idx]);
  if (go == 0.0f) {
    return;
  }
  const long pw = long(idx) % long(p.pooled_w);
  const long ph = (long(idx) / long(p.pooled_w)) % long(p.pooled_h);
  const long c = (long(idx) / (long(p.pooled_w) * long(p.pooled_h))) % long(p.out_C);
  const long r = long(idx) / (long(p.out_C) * long(p.pooled_h) * long(p.pooled_w));
  device const T* rv = rois + r * 5l;
  const int batch = int(static_cast<float>(rv[0]));
  if (batch < 0 || batch >= int(p.N)) {
    return;
  }
  const long start_w = roi_round_half_away(static_cast<float>(rv[1]) * p.spatial_scale);
  const long start_h = roi_round_half_away(static_cast<float>(rv[2]) * p.spatial_scale);
  const long end_w = roi_round_half_away(static_cast<float>(rv[3]) * p.spatial_scale);
  const long end_h = roi_round_half_away(static_cast<float>(rv[4]) * p.spatial_scale);
  const long roi_w = max(end_w - start_w, 1l);
  const long roi_h = max(end_h - start_h, 1l);
  const long ph_lim = long(p.pooled_h);
  const long pw_lim = long(p.pooled_w);
  const long hstart = clamp((ph * roi_h) / ph_lim + start_h, 0l, long(p.H) - 1l);
  const long hend = clamp(((ph + 1l) * roi_h + ph_lim - 1l) / ph_lim + start_h, 0l, long(p.H) - 1l);
  const long wstart = clamp((pw * roi_w) / pw_lim + start_w, 0l, long(p.W) - 1l);
  const long wend = clamp(((pw + 1l) * roi_w + pw_lim - 1l) / pw_lim + start_w, 0l, long(p.W) - 1l);
  if (hend <= hstart || wend <= wstart) {
    return;
  }
  const long c_in = (c * long(p.pooled_h) + ph) * long(p.pooled_w) + pw;
  device atomic<float>* g_plane =
      grad_input + (long(batch) * long(p.C) + c_in) * long(p.H) * long(p.W);
  const float grad_val = go / float((hend - hstart) * (wend - wstart));
  for (long h = hstart; h < hend; ++h) {
    for (long w = wstart; w < wend; ++w) {
      atomic_fetch_add_explicit(g_plane + h * long(p.W) + w, grad_val,
                                memory_order_relaxed);
    }
  }
}

struct NmsParams {
  uint32_t N;
  uint32_t words_per_row;
  float iou_threshold;
  uint32_t pad0;
  uint64_t total;
};

struct BoxIouParams {
  uint32_t N1;
  uint32_t N2;
  uint64_t total;
};

template <typename T>
inline float box_iou_single(device const T* a, device const T* b) {
  const float ax1 = static_cast<float>(a[0]);
  const float ay1 = static_cast<float>(a[1]);
  const float ax2 = static_cast<float>(a[2]);
  const float ay2 = static_cast<float>(a[3]);
  const float bx1 = static_cast<float>(b[0]);
  const float by1 = static_cast<float>(b[1]);
  const float bx2 = static_cast<float>(b[2]);
  const float by2 = static_cast<float>(b[3]);
  const float iw = max(min(ax2, bx2) - max(ax1, bx1), 0.0f);
  const float ih = max(min(ay2, by2) - max(ay1, by1), 0.0f);
  const float inter = iw * ih;
  const float uni = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter;
  return (uni > 0.0f) ? (inter / uni) : 0.0f;
}

template <typename T>
kernel void nms_gather_boxes(
    device const T* src [[buffer(0)]],
    device const int64_t* order [[buffer(1)]],
    device T* dst [[buffer(2)]],
    constant uint32_t& N [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= ulong(N) * 4ul) {
    return;
  }
  const long row = long(order[idx >> 2]);
  dst[idx] = src[row * 4l + long(idx & 3ul)];
}

template <typename T>
kernel void nms_suppression_mask(
    device const T* sorted_boxes [[buffer(0)]],
    device uint64_t* mask [[buffer(1)]],
    constant NmsParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total) {
    return;
  }
  const long i = long(idx / ulong(p.words_per_row));
  const long word = long(idx % ulong(p.words_per_row));
  const long j_begin = word * 64l;
  const long j_end = min(j_begin + 64l, long(p.N));
  if (j_end <= i + 1l) {
    mask[idx] = 0ul;
    return;
  }
  uint64_t bits = 0ul;
  device const T* bi = sorted_boxes + i * 4l;
  for (long j = max(j_begin, i + 1l); j < j_end; ++j) {
    if (box_iou_single(bi, sorted_boxes + j * 4l) > p.iou_threshold) {
      bits |= (1ul << ulong(j - j_begin));
    }
  }
  mask[idx] = bits;
}

template <typename T>
kernel void box_iou_fwd(
    device const T* boxes1 [[buffer(0)]],
    device const T* boxes2 [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant BoxIouParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total) {
    return;
  }
  const long i = long(idx / ulong(p.N2));
  const long j = long(idx % ulong(p.N2));
  out[idx] = static_cast<T>(box_iou_single(boxes1 + i * 4l, boxes2 + j * 4l));
}

template [[host_name("upsample_nearest_nd_fwd_uchar")]] kernel void
upsample_nearest_nd_fwd<uchar>(
    device const uchar* input [[buffer(0)]],
    device uchar* output [[buffer(1)]],
    constant UpsampleNearestNDParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]);

#define REGISTER_VISION_BATCH3_OPS(DTYPE)                                      \
  template [[host_name("upsample_nearest_nd_fwd_" #DTYPE)]] kernel void        \
  upsample_nearest_nd_fwd<DTYPE>(                                              \
      device const DTYPE* input [[buffer(0)]],                                 \
      device DTYPE* output [[buffer(1)]],                                      \
      constant UpsampleNearestNDParams& p [[buffer(2)]],                       \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("upsample_nearest_nd_bwd_f32_" #DTYPE)]] kernel void    \
  upsample_nearest_nd_bwd_f32<DTYPE>(                                          \
      device const DTYPE* grad_output [[buffer(0)]],                           \
      device atomic<float>* grad_input [[buffer(1)]],                          \
      constant UpsampleNearestNDParams& p [[buffer(2)]],                       \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("upsample_linear1d_fwd_" #DTYPE)]] kernel void          \
  upsample_linear1d_fwd<DTYPE>(                                                \
      device const DTYPE* input [[buffer(0)]],                                 \
      device DTYPE* output [[buffer(1)]],                                      \
      constant UpsampleLinear1DParams& p [[buffer(2)]],                        \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("upsample_linear1d_bwd_f32_" #DTYPE)]] kernel void      \
  upsample_linear1d_bwd_f32<DTYPE>(                                            \
      device const DTYPE* grad_output [[buffer(0)]],                           \
      device atomic<float>* grad_input [[buffer(1)]],                          \
      constant UpsampleLinear1DParams& p [[buffer(2)]],                        \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("upsample_trilinear3d_fwd_" #DTYPE)]] kernel void       \
  upsample_trilinear3d_fwd<DTYPE>(                                             \
      device const DTYPE* input [[buffer(0)]],                                 \
      device DTYPE* output [[buffer(1)]],                                      \
      constant UpsampleTrilinear3DParams& p [[buffer(2)]],                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("upsample_trilinear3d_bwd_f32_" #DTYPE)]] kernel void   \
  upsample_trilinear3d_bwd_f32<DTYPE>(                                         \
      device const DTYPE* grad_output [[buffer(0)]],                           \
      device atomic<float>* grad_input [[buffer(1)]],                          \
      constant UpsampleTrilinear3DParams& p [[buffer(2)]],                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("aa_2d_horizontal_" #DTYPE)]] kernel void               \
  aa_2d_horizontal<DTYPE>(                                                     \
      device const DTYPE* input [[buffer(0)]],                                 \
      device const int64_t* begins [[buffer(1)]],                              \
      device const int64_t* taps [[buffer(2)]],                                \
      device const float* weights [[buffer(3)]],                               \
      device DTYPE* scratch [[buffer(4)]],                                     \
      constant Aa2DParams& p [[buffer(5)]],                                    \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("aa_2d_vertical_" #DTYPE)]] kernel void                 \
  aa_2d_vertical<DTYPE>(                                                       \
      device const DTYPE* scratch [[buffer(0)]],                               \
      device const int64_t* begins [[buffer(1)]],                              \
      device const int64_t* taps [[buffer(2)]],                                \
      device const float* weights [[buffer(3)]],                               \
      device DTYPE* output [[buffer(4)]],                                      \
      constant Aa2DParams& p [[buffer(5)]],                                    \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("aa_2d_backward_f32_" #DTYPE)]] kernel void             \
  aa_2d_backward_f32<DTYPE>(                                                   \
      device const DTYPE* grad_output [[buffer(0)]],                           \
      device const int64_t* begins_h [[buffer(1)]],                            \
      device const int64_t* taps_h [[buffer(2)]],                              \
      device const float* weights_h [[buffer(3)]],                             \
      device const int64_t* begins_w [[buffer(4)]],                            \
      device const int64_t* taps_w [[buffer(5)]],                              \
      device const float* weights_w [[buffer(6)]],                             \
      device atomic<float>* grad_input [[buffer(7)]],                          \
      constant Aa2DParams& p [[buffer(8)]],                                    \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("grid_sampler_3d_fwd_" #DTYPE)]] kernel void            \
  grid_sampler_3d_fwd<DTYPE>(                                                  \
      device const DTYPE* input [[buffer(0)]],                                 \
      device const DTYPE* grid [[buffer(1)]],                                  \
      device DTYPE* output [[buffer(2)]],                                      \
      constant GridSampler3DParams& p [[buffer(3)]],                           \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("grid_sampler_3d_bwd_f32_" #DTYPE)]] kernel void        \
  grid_sampler_3d_bwd_f32<DTYPE>(                                              \
      device const DTYPE* grad_output [[buffer(0)]],                           \
      device const DTYPE* input [[buffer(1)]],                                 \
      device const DTYPE* grid [[buffer(2)]],                                  \
      device atomic<float>* grad_input [[buffer(3)]],                          \
      device DTYPE* grad_grid [[buffer(4)]],                                   \
      constant GridSampler3DParams& p [[buffer(5)]],                           \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("roi_align_fwd_" #DTYPE)]] kernel void                  \
  roi_align_fwd<DTYPE>(                                                        \
      device const DTYPE* input [[buffer(0)]],                                 \
      device const DTYPE* rois [[buffer(1)]],                                  \
      device DTYPE* output [[buffer(2)]],                                      \
      constant RoiParams& p [[buffer(3)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("roi_align_bwd_f32_" #DTYPE)]] kernel void              \
  roi_align_bwd_f32<DTYPE>(                                                    \
      device const DTYPE* grad_output [[buffer(0)]],                           \
      device const DTYPE* rois [[buffer(1)]],                                  \
      device atomic<float>* grad_input [[buffer(2)]],                          \
      constant RoiParams& p [[buffer(3)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("roi_pool_fwd_" #DTYPE)]] kernel void                   \
  roi_pool_fwd<DTYPE>(                                                         \
      device const DTYPE* input [[buffer(0)]],                                 \
      device const DTYPE* rois [[buffer(1)]],                                  \
      device DTYPE* output [[buffer(2)]],                                      \
      constant RoiParams& p [[buffer(3)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("roi_pool_bwd_f32_" #DTYPE)]] kernel void               \
  roi_pool_bwd_f32<DTYPE>(                                                     \
      device const DTYPE* grad_output [[buffer(0)]],                           \
      device const DTYPE* input [[buffer(1)]],                                 \
      device const DTYPE* rois [[buffer(2)]],                                  \
      device atomic<float>* grad_input [[buffer(3)]],                          \
      constant RoiParams& p [[buffer(4)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("ps_roi_align_fwd_" #DTYPE)]] kernel void               \
  ps_roi_align_fwd<DTYPE>(                                                     \
      device const DTYPE* input [[buffer(0)]],                                 \
      device const DTYPE* rois [[buffer(1)]],                                  \
      device DTYPE* output [[buffer(2)]],                                      \
      constant RoiParams& p [[buffer(3)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("ps_roi_align_bwd_f32_" #DTYPE)]] kernel void           \
  ps_roi_align_bwd_f32<DTYPE>(                                                 \
      device const DTYPE* grad_output [[buffer(0)]],                           \
      device const DTYPE* rois [[buffer(1)]],                                  \
      device atomic<float>* grad_input [[buffer(2)]],                          \
      constant RoiParams& p [[buffer(3)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("ps_roi_pool_fwd_" #DTYPE)]] kernel void                \
  ps_roi_pool_fwd<DTYPE>(                                                      \
      device const DTYPE* input [[buffer(0)]],                                 \
      device const DTYPE* rois [[buffer(1)]],                                  \
      device DTYPE* output [[buffer(2)]],                                      \
      constant RoiParams& p [[buffer(3)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("ps_roi_pool_bwd_f32_" #DTYPE)]] kernel void            \
  ps_roi_pool_bwd_f32<DTYPE>(                                                  \
      device const DTYPE* grad_output [[buffer(0)]],                           \
      device const DTYPE* rois [[buffer(1)]],                                  \
      device atomic<float>* grad_input [[buffer(2)]],                          \
      constant RoiParams& p [[buffer(3)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("nms_gather_boxes_" #DTYPE)]] kernel void               \
  nms_gather_boxes<DTYPE>(                                                     \
      device const DTYPE* src [[buffer(0)]],                                   \
      device const int64_t* order [[buffer(1)]],                               \
      device DTYPE* dst [[buffer(2)]],                                         \
      constant uint32_t& N [[buffer(3)]],                                      \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("nms_suppression_mask_" #DTYPE)]] kernel void           \
  nms_suppression_mask<DTYPE>(                                                 \
      device const DTYPE* sorted_boxes [[buffer(0)]],                          \
      device uint64_t* mask [[buffer(1)]],                                     \
      constant NmsParams& p [[buffer(2)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("box_iou_fwd_" #DTYPE)]] kernel void                    \
  box_iou_fwd<DTYPE>(                                                          \
      device const DTYPE* boxes1 [[buffer(0)]],                                \
      device const DTYPE* boxes2 [[buffer(1)]],                                \
      device DTYPE* out [[buffer(2)]],                                         \
      constant BoxIouParams& p [[buffer(3)]],                                  \
      uint tid [[thread_position_in_grid]]);

REGISTER_VISION_BATCH3_OPS(float)
REGISTER_VISION_BATCH3_OPS(half)
REGISTER_VISION_BATCH3_OPS(bfloat)
