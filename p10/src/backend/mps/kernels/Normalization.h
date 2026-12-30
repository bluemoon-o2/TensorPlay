#pragma once
// The Metal Standard Library provides the fixed-width integer types; the host
// translation unit gets them from the standard header.
#ifndef __METAL__
#include <cstdint>
#endif

#include "common.h"

// Geometry and flags for LayerNorm forward, moments, and grad-input kernels.
// flags:
//   bit 0 (1): weight tensor is present
//   bit 1 (2): bias tensor is present
//   bit 2 (4): skip writing per-row mean/rstd outputs
struct LayerNormParams {
  uint32_t M;
  uint32_t N;
  float eps;
  uint32_t flags;
};

// Geometry and flags for LayerNorm column-gradient reduction (dweight/dbias).
// flags:
//   bit 0 (1): compute grad_weight
//   bit 1 (2): compute grad_bias
//   bit 2 (4): write FP32 partial rows instead of final outputs
struct LayerNormBwdColParams {
  uint32_t M;
  uint32_t N;
  uint32_t gy;
  uint32_t flags;
};

// Geometry and flags for BatchNorm forward, stats, and backward kernels.
// Input is treated as contiguous (batch, channels, spatial).
// flags:
//   bit 0 (1):  weight tensor is present
//   bit 1 (2):  bias tensor is present
//   bit 2 (4):  training mode
//   bit 3 (8):  update FP32 running_mean / running_var in-place
//   bit 4 (16): write FP32 batch variance to save_var buffer
struct BatchNormParams {
  uint32_t batch;
  uint32_t channels;
  uint32_t spatial;
  uint32_t flags;
  float eps;
  float momentum;
};

// Geometry and flags for GroupNorm forward and backward kernels.
// The input is read as (batch, num_groups, channels_per_group, hxw).
// flags:
//   bit 0 (1): weight (gamma) tensor is present
//   bit 1 (2): bias (beta) tensor is present
//   bit 2 (4): write per-group mean/rstd (forward) or grad_weight (backward)
//   bit 3 (8): compute grad_bias (backward)
struct GroupNormParams {
  uint32_t hxw;
  uint32_t channels_per_group;
  uint32_t elements_per_group;
  uint32_t num_groups;
  uint32_t batch;
  uint32_t channels;
  uint32_t flags;
  float eps;
};

// Geometry and flags for NLL loss forward and backward (both 1D/2D with
// spatial == 1 and 4D with spatial == H * W).
// reduction: 0 = none, 1 = mean, 2 = sum.
// flags:
//   bit 0 (1): class weight tensor is present
//   bit 1 (2): 1D unbatched input (report sample weight in total_weight)
struct NLLLossParams {
  uint32_t rows;
  uint32_t num_classes;
  uint32_t spatial;
  uint32_t reduction;
  int64_t ignore_index;
  uint32_t flags;
  uint32_t num_groups;
};

// Geometry for fused online-softmax cross-entropy forward and in-place
// backward over 2D logits [rows, vocab].
struct FusedCEParams {
  uint32_t rows;
  uint32_t vocab;
  int64_t ignore_index;
  uint32_t scalar_grad;
  uint32_t num_splits;
};
