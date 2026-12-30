// Range factory kernels: arange (float & exact 64-bit integer), linspace,
// and logspace with exact endpoint preservation.

#include <metal_stdlib>
using namespace metal;

template <typename T>
kernel void arange_fill(device T* out [[buffer(0)]],
                        constant float& start [[buffer(1)]],
                        constant float& step [[buffer(2)]],
                        constant uint& numel [[buffer(3)]],
                        uint tid [[thread_position_in_grid]]) {
  if (tid < numel) {
    out[tid] = static_cast<T>(start + static_cast<float>(tid) * step);
  }
}

template <typename T>
kernel void arange_int_fill(device T* out [[buffer(0)]],
                            constant long& start [[buffer(1)]],
                            constant long& step [[buffer(2)]],
                            constant uint& numel [[buffer(3)]],
                            uint tid [[thread_position_in_grid]]) {
  if (tid < numel) {
    out[tid] = static_cast<T>(start + static_cast<long>(tid) * step);
  }
}

// linspace: start + i * step with exact endpoint at tid == numel - 1.
template <typename T>
kernel void linspace_fill(device T* out [[buffer(0)]],
                          constant float& start [[buffer(1)]],
                          constant float& end [[buffer(2)]],
                          constant float& step [[buffer(3)]],
                          constant uint& numel [[buffer(4)]],
                          uint tid [[thread_position_in_grid]]) {
  if (tid < numel) {
    const float val = (tid == numel - 1u)
        ? end
        : (start + static_cast<float>(tid) * step);
    out[tid] = static_cast<T>(val);
  }
}

// logspace: base^(start + i * step) with exact endpoint at tid == numel - 1.
template <typename T>
kernel void logspace_fill(device T* out [[buffer(0)]],
                          constant float& base [[buffer(1)]],
                          constant float& start [[buffer(2)]],
                          constant float& end [[buffer(3)]],
                          constant float& step [[buffer(4)]],
                          constant uint& numel [[buffer(5)]],
                          uint tid [[thread_position_in_grid]]) {
  if (tid < numel) {
    const float exp_val = (tid == numel - 1u)
        ? end
        : (start + static_cast<float>(tid) * step);
    out[tid] = static_cast<T>(pow(base, exp_val));
  }
}

#define REGISTER_ARANGE(DTYPE)                                           \
  template [[host_name("arange_" #DTYPE)]] kernel void                   \
  arange_fill<DTYPE>(device DTYPE * out [[buffer(0)]],                   \
                     constant float& start [[buffer(1)]],                \
                     constant float& step [[buffer(2)]],                 \
                     constant uint& numel [[buffer(3)]],                 \
                     uint tid [[thread_position_in_grid]]);

#define REGISTER_ARANGE_INT(DTYPE)                                       \
  template [[host_name("arange_int_" #DTYPE)]] kernel void               \
  arange_int_fill<DTYPE>(device DTYPE * out [[buffer(0)]],               \
                         constant long& start [[buffer(1)]],             \
                         constant long& step [[buffer(2)]],              \
                         constant uint& numel [[buffer(3)]],             \
                         uint tid [[thread_position_in_grid]]);

#define REGISTER_LINSPACE(DTYPE)                                         \
  template [[host_name("linspace_" #DTYPE)]] kernel void                 \
  linspace_fill<DTYPE>(device DTYPE * out [[buffer(0)]],                 \
                       constant float& start [[buffer(1)]],              \
                       constant float& end [[buffer(2)]],                \
                       constant float& step [[buffer(3)]],               \
                       constant uint& numel [[buffer(4)]],               \
                       uint tid [[thread_position_in_grid]]);

#define REGISTER_LOGSPACE(DTYPE)                                         \
  template [[host_name("logspace_" #DTYPE)]] kernel void                 \
  logspace_fill<DTYPE>(device DTYPE * out [[buffer(0)]],                 \
                       constant float& base [[buffer(1)]],               \
                       constant float& start [[buffer(2)]],              \
                       constant float& end [[buffer(3)]],                \
                       constant float& step [[buffer(4)]],               \
                       constant uint& numel [[buffer(5)]],               \
                       uint tid [[thread_position_in_grid]]);

REGISTER_ARANGE(float)
REGISTER_ARANGE(half)
REGISTER_ARANGE(bfloat)
REGISTER_ARANGE(long)
REGISTER_ARANGE(int)
REGISTER_ARANGE(short)
REGISTER_ARANGE(char)
REGISTER_ARANGE(uchar)

REGISTER_ARANGE_INT(long)
REGISTER_ARANGE_INT(int)
REGISTER_ARANGE_INT(short)
REGISTER_ARANGE_INT(char)
REGISTER_ARANGE_INT(uchar)

REGISTER_LINSPACE(float)
REGISTER_LINSPACE(half)
REGISTER_LINSPACE(bfloat)
REGISTER_LINSPACE(long)
REGISTER_LINSPACE(int)
REGISTER_LINSPACE(short)
REGISTER_LINSPACE(char)
REGISTER_LINSPACE(uchar)

REGISTER_LOGSPACE(float)
REGISTER_LOGSPACE(half)
REGISTER_LOGSPACE(bfloat)
REGISTER_LOGSPACE(long)
REGISTER_LOGSPACE(int)
REGISTER_LOGSPACE(short)
REGISTER_LOGSPACE(char)
REGISTER_LOGSPACE(uchar)
