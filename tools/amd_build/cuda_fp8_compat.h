// CUDA FP8 runtime header compatibility for the AMD GPU backend.
//
// The CUDA kernel sources include <cuda_fp8.h> for the small set of host and
// device conversion entry points used by the narrow FP8/FP4 kernels.  HIP
// ships the same operations in <hip/hip_fp8.h> under __hip_ names (and under
// the OCP E4M3/E5M2 interpretation enumerators), so this header maps the CUDA
// spellings onto the HIP ones.  It keeps the numeric interpretation identical
// (OCP E4M3/E5M2, saturating conversions) without changing kernel code.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>

using __nv_fp8_storage_t = __hip_fp8_storage_t;
using __nv_fp8x2_storage_t = __hip_fp8x2_storage_t;
using __nv_saturation_t = __hip_saturation_t;
using __nv_fp8_interpretation_t = __hip_fp8_interpretation_t;

constexpr __nv_saturation_t __NV_SATFINITE = __HIP_SATFINITE;
constexpr __nv_fp8_interpretation_t __NV_E4M3 = __HIP_E4M3;
constexpr __nv_fp8_interpretation_t __NV_E5M2 = __HIP_E5M2;

static __host__ __device__ inline __nv_fp8_storage_t __nv_cvt_float_to_fp8(
    const float value, const __nv_saturation_t saturation,
    const __nv_fp8_interpretation_t interpretation) {
  return __hip_cvt_float_to_fp8(value, saturation, interpretation);
}

static __host__ __device__ inline __half2 __nv_cvt_fp8x2_to_halfraw2(
    const __nv_fp8x2_storage_t value,
    const __nv_fp8_interpretation_t interpretation) {
  return __half2(__hip_cvt_fp8x2_to_halfraw2(value, interpretation));
}
