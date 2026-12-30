// Native Metal compute shaders for Complex arithmetic, Spectral windows,
// FFT scaling/extraction helpers, and STFT / iSTFT forward & backward.
//
// Compiled for both Metal 3.2 and Metal 4.0 (pure Metal 3.2-compatible
// templates). Complex values are stored as interleaved (real, imag) pairs
// so the same addressing works uniformly for float, half, and bfloat.

#include <metal_stdlib>

using namespace metal;

constant float kSpectralPi = 3.14159265358979323846f;
constant float kSpectralTwoPi = 6.28318530717958647692f;

// ---------------------------------------------------------------------------
// Complex elementwise & factory kernels
// ---------------------------------------------------------------------------

template <typename T>
kernel void complex_pack_kernel(
    device const T* re [[buffer(0)]],
    device const T* im [[buffer(1)]],
    device T* out_pair [[buffer(2)]],
    constant uint64_t& n [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= n) {
    return;
  }
  out_pair[2ul * i] = re[i];
  out_pair[2ul * i + 1ul] = im[i];
}

template <typename T>
kernel void complex_polar_kernel(
    device const T* mag [[buffer(0)]],
    device const T* ang [[buffer(1)]],
    device T* out_pair [[buffer(2)]],
    constant uint64_t& n [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= n) {
    return;
  }
  const float r = float(mag[i]);
  const float theta = float(ang[i]);
  out_pair[2ul * i] = T(r * cos(theta));
  out_pair[2ul * i + 1ul] = T(r * sin(theta));
}

template <typename T>
kernel void complex_conj_kernel(
    device const T* in_pair [[buffer(0)]],
    device T* out_pair [[buffer(1)]],
    constant uint64_t& n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= n) {
    return;
  }
  out_pair[2ul * i] = in_pair[2ul * i];
  out_pair[2ul * i + 1ul] = T(-float(in_pair[2ul * i + 1ul]));
}

template <typename T>
kernel void complex_angle_kernel(
    device const T* in_pair [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant uint64_t& n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= n) {
    return;
  }
  const float re = float(in_pair[2ul * i]);
  const float im = float(in_pair[2ul * i + 1ul]);
  out[i] = T(atan2(im, re));
}

template <typename T>
kernel void real_angle_kernel(
    device const T* src [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant uint64_t& n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= n) {
    return;
  }
  const float x = float(src[i]);
  if (isnan(x)) {
    out[i] = T(x);
  } else {
    out[i] = T((x < 0.0f) ? kSpectralPi : 0.0f);
  }
}

template <typename T>
kernel void complex_isreal_kernel(
    device const T* in_pair [[buffer(0)]],
    device bool* out [[buffer(1)]],
    constant uint64_t& n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= n) {
    return;
  }
  out[i] = (float(in_pair[2ul * i + 1ul]) == 0.0f);
}

template <typename T>
kernel void real_to_complex_kernel(
    device const T* src [[buffer(0)]],
    device T* out_pair [[buffer(1)]],
    constant uint64_t& n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= n) {
    return;
  }
  out_pair[2ul * i] = src[i];
  out_pair[2ul * i + 1ul] = T(0.0f);
}

template <typename T>
kernel void complex_extract_real_kernel(
    device const T* in_pair [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant uint64_t& n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= n) {
    return;
  }
  out[i] = in_pair[2ul * i];
}

template <typename T>
kernel void complex_extract_imag_kernel(
    device const T* in_pair [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant uint64_t& n [[buffer(2)]],
    constant uint32_t& negate [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= n) {
    return;
  }
  const float im = float(in_pair[2ul * i + 1ul]);
  out[i] = T((negate != 0u) ? -im : im);
}

#define REGISTER_COMPLEX_OPS(DT)                                               \
  template [[host_name("complex_pack_" #DT)]] kernel void                      \
  complex_pack_kernel<DT>(                                                     \
      device const DT * re [[buffer(0)]],                                      \
      device const DT * im [[buffer(1)]],                                      \
      device DT * out_pair [[buffer(2)]],                                      \
      constant uint64_t & n [[buffer(3)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("complex_polar_" #DT)]] kernel void                     \
  complex_polar_kernel<DT>(                                                    \
      device const DT * mag [[buffer(0)]],                                     \
      device const DT * ang [[buffer(1)]],                                     \
      device DT * out_pair [[buffer(2)]],                                      \
      constant uint64_t & n [[buffer(3)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("complex_conj_" #DT)]] kernel void                      \
  complex_conj_kernel<DT>(                                                     \
      device const DT * in_pair [[buffer(0)]],                                 \
      device DT * out_pair [[buffer(1)]],                                      \
      constant uint64_t & n [[buffer(2)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("complex_angle_" #DT)]] kernel void                     \
  complex_angle_kernel<DT>(                                                    \
      device const DT * in_pair [[buffer(0)]],                                 \
      device DT * out [[buffer(1)]],                                           \
      constant uint64_t & n [[buffer(2)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("real_angle_" #DT)]] kernel void                        \
  real_angle_kernel<DT>(                                                       \
      device const DT * src [[buffer(0)]],                                     \
      device DT * out [[buffer(1)]],                                           \
      constant uint64_t & n [[buffer(2)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("complex_isreal_" #DT)]] kernel void                    \
  complex_isreal_kernel<DT>(                                                   \
      device const DT * in_pair [[buffer(0)]],                                 \
      device bool * out [[buffer(1)]],                                         \
      constant uint64_t & n [[buffer(2)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("real_to_complex_" #DT)]] kernel void                   \
  real_to_complex_kernel<DT>(                                                  \
      device const DT * src [[buffer(0)]],                                     \
      device DT * out_pair [[buffer(1)]],                                      \
      constant uint64_t & n [[buffer(2)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("complex_extract_real_" #DT)]] kernel void              \
  complex_extract_real_kernel<DT>(                                             \
      device const DT * in_pair [[buffer(0)]],                                 \
      device DT * out [[buffer(1)]],                                           \
      constant uint64_t & n [[buffer(2)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("complex_extract_imag_" #DT)]] kernel void              \
  complex_extract_imag_kernel<DT>(                                             \
      device const DT * in_pair [[buffer(0)]],                                 \
      device DT * out [[buffer(1)]],                                           \
      constant uint64_t & n [[buffer(2)]],                                     \
      constant uint32_t & negate [[buffer(3)]],                                \
      uint tid [[thread_position_in_grid]]);

REGISTER_COMPLEX_OPS(float)
REGISTER_COMPLEX_OPS(half)
REGISTER_COMPLEX_OPS(bfloat)

// ---------------------------------------------------------------------------
// FFT interior-bin scaling (irfft_backward / rfft2_backward / irfft2_backward)
// ---------------------------------------------------------------------------

struct FFTScaleBinsParams {
  uint64_t rows;
  uint32_t width;
  uint32_t start_bin;
  uint32_t end_bin;
  float scale;
};

template <typename T>
kernel void fft_scale_bins_kernel(
    device T* data_pair [[buffer(0)]],
    constant FFTScaleBinsParams& p [[buffer(1)]],
    uint2 pos [[thread_position_in_grid]]) {
  const ulong row = ulong(pos.y);
  const uint col = pos.x;
  if (row >= p.rows || col < p.start_bin || col >= p.end_bin || col >= p.width) {
    return;
  }
  const ulong idx = (row * ulong(p.width) + ulong(col)) * 2ul;
  data_pair[idx] = T(float(data_pair[idx]) * p.scale);
  data_pair[idx + 1ul] = T(float(data_pair[idx + 1ul]) * p.scale);
}

template [[host_name("fft_scale_bins_float")]]
kernel void fft_scale_bins_kernel<float>(
    device float* data_pair [[buffer(0)]],
    constant FFTScaleBinsParams& p [[buffer(1)]],
    uint2 pos [[thread_position_in_grid]]);

template [[host_name("fft_scale_bins_half")]]
kernel void fft_scale_bins_kernel<half>(
    device half* data_pair [[buffer(0)]],
    constant FFTScaleBinsParams& p [[buffer(1)]],
    uint2 pos [[thread_position_in_grid]]);

// ---------------------------------------------------------------------------
// Spectral window functions (hann=0, hamming=1, bartlett=2, blackman=3)
// ---------------------------------------------------------------------------

struct WindowFillParams {
  uint32_t length;
  uint32_t denom;
  uint32_t kind;
  uint32_t pad0;
  float alpha;
  float beta;
};

template <typename T>
kernel void spectral_window_fill_kernel(
    device T* out [[buffer(0)]],
    constant WindowFillParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.length) {
    return;
  }
  if (p.length == 1u) {
    out[0] = T(1.0f);
    return;
  }
  const float n = float(tid);
  const float L = float(p.denom);
  float val = 1.0f;
  if (p.kind == 0u) {
    val = 0.5f - 0.5f * cos(kSpectralTwoPi * n / L);
  } else if (p.kind == 1u) {
    val = p.alpha - p.beta * cos(kSpectralTwoPi * n / L);
  } else if (p.kind == 2u) {
    const float num = 2.0f * n;
    if (num < L) {
      val = num / L;
    } else if (num > L) {
      val = 2.0f - num / L;
    } else {
      val = 1.0f;
    }
  } else {
    const float x = kSpectralTwoPi * n / L;
    val = 0.42f - 0.5f * cos(x) + 0.08f * cos(2.0f * x);
  }
  out[tid] = T(val);
}

#define REGISTER_WINDOW_FILL(DT)                                               \
  template [[host_name("spectral_window_fill_" #DT)]] kernel void              \
  spectral_window_fill_kernel<DT>(                                             \
      device DT * out [[buffer(0)]],                                           \
      constant WindowFillParams & p [[buffer(1)]],                             \
      uint tid [[thread_position_in_grid]]);

REGISTER_WINDOW_FILL(float)
REGISTER_WINDOW_FILL(half)
REGISTER_WINDOW_FILL(bfloat)

// ---------------------------------------------------------------------------
// STFT & iSTFT Forward / Backward Native GPU Kernels (FP32)
// ---------------------------------------------------------------------------

struct STFTPadParams {
  uint32_t batch;
  uint32_t len;
  uint32_t pad;
  uint32_t reflect;  // 0 = constant(0), 1 = reflect
};

inline int32_t stft_reflect_idx(int32_t idx, int32_t len) {
  if (len <= 1) {
    return 0;
  }
  const int32_t period = 2 * len - 2;
  int32_t r = idx % period;
  if (r < 0) {
    r += period;
  }
  return (r >= len) ? (period - r) : r;
}

kernel void stft_pad_1d_float(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant STFTPadParams& p [[buffer(2)]],
    uint2 pos [[thread_position_in_grid]]) {
  const uint out_len = p.len + 2u * p.pad;
  const uint b = pos.y;
  const uint i = pos.x;
  if (b >= p.batch || i >= out_len) {
    return;
  }
  const ulong out_idx = ulong(b) * ulong(out_len) + ulong(i);
  const ulong src_base = ulong(b) * ulong(p.len);
  const int32_t rel = int32_t(i) - int32_t(p.pad);
  if (rel >= 0 && rel < int32_t(p.len)) {
    dst[out_idx] = src[src_base + ulong(rel)];
  } else if (p.reflect == 0u) {
    dst[out_idx] = 0.0f;
  } else {
    const int32_t mapped = stft_reflect_idx(rel, int32_t(p.len));
    dst[out_idx] = src[src_base + ulong(mapped)];
  }
}

inline void atomic_add_f32_cas(device atomic_uint* addr, float val) {
  uint expected = atomic_load_explicit(addr, memory_order_relaxed);
  for (;;) {
    const float next = as_type<float>(expected) + val;
    if (atomic_compare_exchange_weak_explicit(
            addr, &expected, as_type<uint>(next),
            memory_order_relaxed, memory_order_relaxed)) {
      return;
    }
  }
}

kernel void stft_unpad_scatter_float(
    device const float* padded_grad [[buffer(0)]],
    device atomic_uint* out_grad [[buffer(1)]],
    constant STFTPadParams& p [[buffer(2)]],
    uint2 pos [[thread_position_in_grid]]) {
  const uint padded_len = p.len + 2u * p.pad;
  const uint b = pos.y;
  const uint i = pos.x;
  if (b >= p.batch || i >= padded_len) {
    return;
  }
  const float g = padded_grad[ulong(b) * ulong(padded_len) + ulong(i)];
  const int32_t rel = int32_t(i) - int32_t(p.pad);
  if (rel >= 0 && rel < int32_t(p.len)) {
    atomic_add_f32_cas(out_grad + ulong(b) * ulong(p.len) + ulong(rel), g);
  } else if (p.reflect != 0u) {
    const int32_t mapped = stft_reflect_idx(rel, int32_t(p.len));
    atomic_add_f32_cas(out_grad + ulong(b) * ulong(p.len) + ulong(mapped), g);
  }
}

struct STFTFrameParams {
  uint32_t batch;
  uint32_t plen;
  uint32_t n_fft;
  uint32_t hop;
  uint32_t n_frames;
  uint32_t pad0;
};

kernel void stft_build_frames_float(
    device const float* signal [[buffer(0)]],
    device const float* win_full [[buffer(1)]],
    device float* frames [[buffer(2)]],
    constant STFTFrameParams& p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
  const uint bf = pos.y;
  const uint k = pos.x;
  const uint total_frames = p.batch * p.n_frames;
  if (bf >= total_frames || k >= p.n_fft) {
    return;
  }
  const uint b = bf / p.n_frames;
  const uint t = bf % p.n_frames;
  const ulong src_idx = ulong(b) * ulong(p.plen) + ulong(t) * ulong(p.hop) + ulong(k);
  frames[ulong(bf) * ulong(p.n_fft) + ulong(k)] = signal[src_idx] * win_full[k];
}

// Gather-based overlap-add for STFT backward (zero atomics, deterministic).
kernel void stft_bwd_overlap_add_float(
    device const float* time_frames [[buffer(0)]],
    device const float* win_full [[buffer(1)]],
    device float* xg [[buffer(2)]],
    constant STFTFrameParams& p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
  const uint b = pos.y;
  const uint idx = pos.x;
  if (b >= p.batch || idx >= p.plen) {
    return;
  }
  const uint t_lo = (idx >= p.n_fft) ? ((idx - p.n_fft + p.hop) / p.hop) : 0u;
  uint t_hi = idx / p.hop;
  if (t_hi >= p.n_frames) {
    t_hi = p.n_frames - 1u;
  }
  float acc = 0.0f;
  const ulong batch_base = ulong(b) * ulong(p.n_frames);
  for (uint t = t_lo; t <= t_hi; ++t) {
    const uint k = idx - t * p.hop;
    acc = fma(time_frames[(batch_base + ulong(t)) * ulong(p.n_fft) + ulong(k)],
              win_full[k], acc);
  }
  xg[ulong(b) * ulong(p.plen) + ulong(idx)] = acc;
}

struct ISTFTOlapParams {
  uint32_t batch;
  uint32_t n_frames;
  uint32_t n_fft;
  uint32_t hop;
  uint32_t expected_len;
  uint32_t start;
  uint32_t out_len;
  uint32_t pad0;
};

// Gather-based fused iSTFT overlap-add + window envelope division + cropping.
kernel void istft_overlap_add_div_float(
    device const float* time_frames [[buffer(0)]],
    device const float* win_full [[buffer(1)]],
    device float* out [[buffer(2)]],
    device atomic_uint* collapsed_flag [[buffer(3)]],
    constant ISTFTOlapParams& p [[buffer(4)]],
    uint2 pos [[thread_position_in_grid]]) {
  const uint b = pos.y;
  const uint oi = pos.x;
  if (b >= p.batch || oi >= p.out_len) {
    return;
  }
  const uint idx = p.start + oi;
  const uint t_lo = (idx >= p.n_fft) ? ((idx - p.n_fft + p.hop) / p.hop) : 0u;
  uint t_hi = idx / p.hop;
  if (t_hi >= p.n_frames) {
    t_hi = p.n_frames - 1u;
  }
  float y_acc = 0.0f;
  float env_acc = 0.0f;
  const ulong batch_base = ulong(b) * ulong(p.n_frames);
  for (uint t = t_lo; t <= t_hi; ++t) {
    const uint k = idx - t * p.hop;
    const float w = win_full[k];
    y_acc = fma(time_frames[(batch_base + ulong(t)) * ulong(p.n_fft) + ulong(k)],
                w, y_acc);
    env_acc = fma(w, w, env_acc);
  }
  if (env_acc < 1e-11f) {
    atomic_store_explicit(collapsed_flag, 1u, memory_order_relaxed);
    out[ulong(b) * ulong(p.out_len) + ulong(oi)] = 0.0f;
  } else {
    out[ulong(b) * ulong(p.out_len) + ulong(oi)] = y_acc / env_acc;
  }
}

// Fused iSTFT backward envelope computation + grad_out / env scatter into g_y.
kernel void istft_bwd_env_scatter_float(
    device const float* grad_out [[buffer(0)]],
    device const float* win_full [[buffer(1)]],
    device float* g_y [[buffer(2)]],
    constant ISTFTOlapParams& p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
  const uint b = pos.y;
  const uint idx = pos.x;
  if (b >= p.batch || idx >= p.expected_len) {
    return;
  }
  const ulong out_pos = ulong(b) * ulong(p.expected_len) + ulong(idx);
  if (idx < p.start || idx >= p.start + p.out_len) {
    g_y[out_pos] = 0.0f;
    return;
  }
  const uint t_lo = (idx >= p.n_fft) ? ((idx - p.n_fft + p.hop) / p.hop) : 0u;
  uint t_hi = idx / p.hop;
  if (t_hi >= p.n_frames) {
    t_hi = p.n_frames - 1u;
  }
  float env = 0.0f;
  for (uint t = t_lo; t <= t_hi; ++t) {
    const float w = win_full[idx - t * p.hop];
    env = fma(w, w, env);
  }
  const uint oi = idx - p.start;
  g_y[out_pos] = (env >= 1e-11f)
      ? (grad_out[ulong(b) * ulong(p.out_len) + ulong(oi)] / env)
      : 0.0f;
}

struct ISTFTBwdHermParams {
  uint32_t batch;
  uint32_t fft_size;
  uint32_t frames;
  uint32_t bins;
  int32_t nyquist_bin;
  uint32_t pad0;
};

// Applies Hermitian multiplicity (2x for interior bins, 1x for DC/Nyquist)
// and transposes (batch, frames, bins) -> (batch, fft_size, frames).
kernel void istft_bwd_hermitian_transpose_c64(
    device const float2* spec [[buffer(0)]],
    device float2* grad_in [[buffer(1)]],
    constant ISTFTBwdHermParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong total = ulong(p.batch) * ulong(p.bins) * ulong(p.frames);
  const ulong idx = ulong(tid);
  if (idx >= total) {
    return;
  }
  const uint t = uint(idx % ulong(p.frames));
  const ulong bk = idx / ulong(p.frames);
  const uint k = uint(bk % ulong(p.bins));
  const uint b = uint(bk / ulong(p.bins));
  const float mult = (k == 0u || int32_t(k) == p.nyquist_bin) ? 1.0f : 2.0f;
  const float2 val = spec[(ulong(b) * ulong(p.frames) + ulong(t)) * ulong(p.bins) + ulong(k)];
  grad_in[(ulong(b) * ulong(p.fft_size) + ulong(k)) * ulong(p.frames) + ulong(t)] =
      val * mult;
}
