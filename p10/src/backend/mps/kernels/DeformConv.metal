#include "atomic.h"
#include <metal_stdlib>

using namespace metal;

// Parameter block matching MpsDeformConv2DParams in ConvolutionKernels.mm.
struct DeformConv2DParams {
  int32_t N;
  int32_t C;
  int32_t H;
  int32_t W;
  int32_t OC;
  int32_t IC;
  int32_t kH;
  int32_t kW;
  int32_t outH;
  int32_t outW;
  int32_t sH;
  int32_t sW;
  int32_t padH;
  int32_t padW;
  int32_t dH;
  int32_t dW;
  int32_t in_per_group;
  int32_t out_per_group;
  int32_t c_per_off;
  int32_t offset_groups;
  uint32_t flags;
  uint32_t nthreads;
};

// Bit definitions for DeformConv2DParams::flags.
constant uint32_t kDeformFlagUseMask    = 1u << 0;
constant uint32_t kDeformFlagHasBias    = 1u << 1;
constant uint32_t kDeformFlagNeedInput  = 1u << 2;
constant uint32_t kDeformFlagNeedWeight = 1u << 3;
constant uint32_t kDeformFlagNeedOffset = 1u << 4;
constant uint32_t kDeformFlagNeedMask   = 1u << 5;

// Bilinear sample with exact per-corner zero padding (valid for H == 1 / W == 1
// as well as general feature maps). Populates corner values and interpolation
// weights so the backward pass differentiates border-clipped taps accurately.
template <typename T>
inline float deform_bilinear_sample(
    device const T* data,
    int height,
    int width,
    float y,
    float x,
    thread int& y_low,
    thread int& x_low,
    thread float& ly,
    thread float& lx,
    thread float& hy,
    thread float& hx,
    thread float& v1,
    thread float& v2,
    thread float& v3,
    thread float& v4) {
  y_low = int(floor(y));
  x_low = int(floor(x));
  v1 = 0.0f;
  v2 = 0.0f;
  v3 = 0.0f;
  v4 = 0.0f;
  ly = 0.0f;
  lx = 0.0f;
  hy = 0.0f;
  hx = 0.0f;
  if (!(y > -1.0f && y < float(height) && x > -1.0f && x < float(width))) {
    return 0.0f;
  }
  const int y_high = y_low + 1;
  const int x_high = x_low + 1;
  ly = y - float(y_low);
  lx = x - float(x_low);
  hy = 1.0f - ly;
  hx = 1.0f - lx;
  if (y_low >= 0 && y_low < height) {
    const long row = long(y_low) * long(width);
    if (x_low >= 0 && x_low < width) {
      v1 = float(data[row + x_low]);
    }
    if (x_high >= 0 && x_high < width) {
      v2 = float(data[row + x_high]);
    }
  }
  if (y_high >= 0 && y_high < height) {
    const long row = long(y_high) * long(width);
    if (x_low >= 0 && x_low < width) {
      v3 = float(data[row + x_low]);
    }
    if (x_high >= 0 && x_high < width) {
      v4 = float(data[row + x_high]);
    }
  }
  return hy * hx * v1 + hy * lx * v2 + ly * hx * v3 + ly * lx * v4;
}

template <typename T>
kernel void deform_conv2d_fwd(
    device const T* input [[buffer(0)]],
    device const T* weight [[buffer(1)]],
    device const T* offset [[buffer(2)]],
    device const T* mask [[buffer(3)]],
    device const T* bias [[buffer(4)]],
    device T* output [[buffer(5)]],
    constant DeformConv2DParams& p [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.nthreads) {
    return;
  }
  const bool use_mask = (p.flags & kDeformFlagUseMask) != 0u;
  const bool has_bias = (p.flags & kDeformFlagHasBias) != 0u;

  const long out_hw = long(p.outH) * long(p.outW);
  const long out_per_batch = long(p.OC) * out_hw;
  const long idx = long(tid);
  const int ox = int(idx % long(p.outW));
  const int oy = int((idx / long(p.outW)) % long(p.outH));
  const int oc = int((idx / out_hw) % long(p.OC));
  const int n = int(idx / out_per_batch);
  const int g_w = oc / p.out_per_group;

  const long in_hw = long(p.H) * long(p.W);
  const long k_area = long(p.kH) * long(p.kW);
  const long out_pos = long(oy) * long(p.outW) + long(ox);
  device const T* in_n = input + long(n) * long(p.C) * in_hw;
  device const T* off_n =
      offset + long(n) * 2L * long(p.offset_groups) * k_area * out_hw;
  device const T* mask_n =
      mask + long(n) * long(p.offset_groups) * k_area * out_hw;
  device const T* w_oc = weight + long(oc) * long(p.in_per_group) * k_area;

  float acc = has_bias ? float(bias[oc]) : 0.0f;
  const int in_c_base = g_w * p.in_per_group;

  for (int i = 0; i < p.kH; ++i) {
    const float base_y = float(oy * p.sH - p.padH + i * p.dH);
    for (int j = 0; j < p.kW; ++j) {
      const float base_x = float(ox * p.sW - p.padW + j * p.dW);
      const long k = long(i) * long(p.kW) + long(j);

      int cached_go = -1;
      float y = 0.0f;
      float x = 0.0f;
      float mval = 1.0f;
      bool in_bounds = false;
      int y_low = 0;
      int x_low = 0;
      int y_high = 0;
      int x_high = 0;
      float w1 = 0.0f;
      float w2 = 0.0f;
      float w3 = 0.0f;
      float w4 = 0.0f;
      bool y_low_ok = false;
      bool y_high_ok = false;
      bool x_low_ok = false;
      bool x_high_ok = false;

      for (int ic = 0; ic < p.in_per_group; ++ic) {
        const int in_c = in_c_base + ic;
        const int g_o = in_c / p.c_per_off;
        if (g_o != cached_go) {
          cached_go = g_o;
          const long off_base = (2L * long(g_o) * k_area + 2L * k) * out_hw + out_pos;
          y = base_y + float(off_n[off_base]);
          x = base_x + float(off_n[off_base + out_hw]);
          mval = use_mask
                     ? float(mask_n[(long(g_o) * k_area + k) * out_hw + out_pos])
                     : 1.0f;
          in_bounds =
              (y > -1.0f && y < float(p.H) && x > -1.0f && x < float(p.W));
          if (in_bounds) {
            y_low = int(floor(y));
            x_low = int(floor(x));
            y_high = y_low + 1;
            x_high = x_low + 1;
            const float ly = y - float(y_low);
            const float lx = x - float(x_low);
            const float hy = 1.0f - ly;
            const float hx = 1.0f - lx;
            w1 = hy * hx;
            w2 = hy * lx;
            w3 = ly * hx;
            w4 = ly * lx;
            y_low_ok = (y_low >= 0 && y_low < p.H);
            y_high_ok = (y_high >= 0 && y_high < p.H);
            x_low_ok = (x_low >= 0 && x_low < p.W);
            x_high_ok = (x_high >= 0 && x_high < p.W);
          }
        }
        if (!in_bounds) {
          continue;
        }
        device const T* plane = in_n + long(in_c) * in_hw;
        float sample = 0.0f;
        if (y_low_ok) {
          const long row = long(y_low) * long(p.W);
          if (x_low_ok) {
            sample += w1 * float(plane[row + x_low]);
          }
          if (x_high_ok) {
            sample += w2 * float(plane[row + x_high]);
          }
        }
        if (y_high_ok) {
          const long row = long(y_high) * long(p.W);
          if (x_low_ok) {
            sample += w3 * float(plane[row + x_low]);
          }
          if (x_high_ok) {
            sample += w4 * float(plane[row + x_high]);
          }
        }
        acc += float(w_oc[long(ic) * k_area + k]) * (sample * mval);
      }
    }
  }
  output[idx] = T(acc);
}

// Backward kernel: accumulates into FP32 atomic buffers for high throughput
// and precision across float, half, and bfloat inputs.
template <typename T>
kernel void deform_conv2d_bwd(
    device const T* grad_output [[buffer(0)]],
    device const T* input [[buffer(1)]],
    device const T* weight [[buffer(2)]],
    device const T* offset [[buffer(3)]],
    device const T* mask [[buffer(4)]],
    device atomic<float>* grad_input [[buffer(5)]],
    device atomic<float>* grad_weight [[buffer(6)]],
    device atomic<float>* grad_offset [[buffer(7)]],
    device atomic<float>* grad_mask [[buffer(8)]],
    constant DeformConv2DParams& p [[buffer(9)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.nthreads) {
    return;
  }
  const long idx = long(tid);
  const float g = float(grad_output[idx]);
  if (g == 0.0f) {
    return;
  }

  const bool use_mask = (p.flags & kDeformFlagUseMask) != 0u;
  const bool need_input = (p.flags & kDeformFlagNeedInput) != 0u;
  const bool need_weight = (p.flags & kDeformFlagNeedWeight) != 0u;
  const bool need_offset = (p.flags & kDeformFlagNeedOffset) != 0u;
  const bool need_mask = ((p.flags & kDeformFlagNeedMask) != 0u) && use_mask;

  const long out_hw = long(p.outH) * long(p.outW);
  const long out_per_batch = long(p.OC) * out_hw;
  const int ox = int(idx % long(p.outW));
  const int oy = int((idx / long(p.outW)) % long(p.outH));
  const int oc = int((idx / out_hw) % long(p.OC));
  const int n = int(idx / out_per_batch);
  const int g_w = oc / p.out_per_group;

  const long in_hw = long(p.H) * long(p.W);
  const long k_area = long(p.kH) * long(p.kW);
  const long out_pos = long(oy) * long(p.outW) + long(ox);
  const long in_n_off = long(n) * long(p.C) * in_hw;
  const long off_n_off =
      long(n) * 2L * long(p.offset_groups) * k_area * out_hw;
  const long mask_n_off = long(n) * long(p.offset_groups) * k_area * out_hw;

  device const T* in_n = input + in_n_off;
  device const T* off_n = offset + off_n_off;
  device const T* mask_n = mask + mask_n_off;
  device const T* w_oc = weight + long(oc) * long(p.in_per_group) * k_area;

  const int in_c_base = g_w * p.in_per_group;

  for (int i = 0; i < p.kH; ++i) {
    const float base_y = float(oy * p.sH - p.padH + i * p.dH);
    for (int j = 0; j < p.kW; ++j) {
      const float base_x = float(ox * p.sW - p.padW + j * p.dW);
      const long k = long(i) * long(p.kW) + long(j);

      for (int ic = 0; ic < p.in_per_group; ++ic) {
        const int in_c = in_c_base + ic;
        const int g_o = in_c / p.c_per_off;
        const long off_rel = (2L * long(g_o) * k_area + 2L * k) * out_hw + out_pos;
        const float y = base_y + float(off_n[off_rel]);
        const float x = base_x + float(off_n[off_rel + out_hw]);
        if (!(y > -1.0f && y < float(p.H) && x > -1.0f && x < float(p.W))) {
          continue;
        }
        int y_low = 0;
        int x_low = 0;
        float ly = 0.0f;
        float lx = 0.0f;
        float hy = 0.0f;
        float hx = 0.0f;
        float v1 = 0.0f;
        float v2 = 0.0f;
        float v3 = 0.0f;
        float v4 = 0.0f;
        const float sample = deform_bilinear_sample(
            in_n + long(in_c) * in_hw, p.H, p.W, y, x,
            y_low, x_low, ly, lx, hy, hx, v1, v2, v3, v4);
        const int y_high = y_low + 1;
        const int x_high = x_low + 1;
        const long mask_rel = (long(g_o) * k_area + k) * out_hw + out_pos;
        const float mval = use_mask ? float(mask_n[mask_rel]) : 1.0f;
        const float w_val = float(w_oc[long(ic) * k_area + k]);

        if (need_weight) {
          const long gw_off =
              (long(oc) * long(p.in_per_group) + long(ic)) * k_area + k;
          p10::metal::AtomicType<float>::atomic_add(
              grad_weight, gw_off, g * sample * mval);
        }
        const float contrib = g * w_val * mval;
        if (need_input) {
          const long plane_off = in_n_off + long(in_c) * in_hw;
          if (y_low >= 0 && y_low < p.H) {
            const long row_off = plane_off + long(y_low) * long(p.W);
            if (x_low >= 0 && x_low < p.W) {
              p10::metal::AtomicType<float>::atomic_add(
                  grad_input, row_off + x_low, contrib * hy * hx);
            }
            if (x_high >= 0 && x_high < p.W) {
              p10::metal::AtomicType<float>::atomic_add(
                  grad_input, row_off + x_high, contrib * hy * lx);
            }
          }
          if (y_high >= 0 && y_high < p.H) {
            const long row_off = plane_off + long(y_high) * long(p.W);
            if (x_low >= 0 && x_low < p.W) {
              p10::metal::AtomicType<float>::atomic_add(
                  grad_input, row_off + x_low, contrib * ly * hx);
            }
            if (x_high >= 0 && x_high < p.W) {
              p10::metal::AtomicType<float>::atomic_add(
                  grad_input, row_off + x_high, contrib * ly * lx);
            }
          }
        }
        if (need_offset) {
          const float dval_dy = -hx * v1 - lx * v2 + hx * v3 + lx * v4;
          const float dval_dx = -hy * v1 + hy * v2 - ly * v3 + ly * v4;
          p10::metal::AtomicType<float>::atomic_add(
              grad_offset, off_n_off + off_rel, contrib * dval_dy);
          p10::metal::AtomicType<float>::atomic_add(
              grad_offset, off_n_off + off_rel + out_hw, contrib * dval_dx);
        }
        if (need_mask) {
          p10::metal::AtomicType<float>::atomic_add(
              grad_mask, mask_n_off + mask_rel, g * w_val * sample);
        }
      }
    }
  }
}

#define REGISTER_DEFORM_CONV2D(DTYPE)                                    \
  template [[host_name("deform_conv2d_fwd_" #DTYPE)]] kernel void        \
  deform_conv2d_fwd<DTYPE>(                                              \
      device const DTYPE*,                                               \
      device const DTYPE*,                                               \
      device const DTYPE*,                                               \
      device const DTYPE*,                                               \
      device const DTYPE*,                                               \
      device DTYPE*,                                                     \
      constant DeformConv2DParams&,                                      \
      uint);                                                             \
  template [[host_name("deform_conv2d_bwd_" #DTYPE)]] kernel void        \
  deform_conv2d_bwd<DTYPE>(                                              \
      device const DTYPE*,                                               \
      device const DTYPE*,                                               \
      device const DTYPE*,                                               \
      device const DTYPE*,                                               \
      device const DTYPE*,                                               \
      device atomic<float>*,                                             \
      device atomic<float>*,                                             \
      device atomic<float>*,                                             \
      device atomic<float>*,                                             \
      constant DeformConv2DParams&,                                      \
      uint)

REGISTER_DEFORM_CONV2D(float);
REGISTER_DEFORM_CONV2D(half);
REGISTER_DEFORM_CONV2D(bfloat);
