// CUDA kernel for a decode step against an eight-bit key and value cache.
//
// The cache holds E4M3 bytes and one float scale per key/value head, as
//
//     k[b, h, t, d] = e4m3(byte[b, h, t, d]) * k_scale[b, h]
//
// and the product decodes inside the kernel.  At a decode step the call reads the
// whole cached sequence once and does two multiply-adds per byte, so it is bound
// by cache bytes rather than by arithmetic; keeping the cache narrow is the whole
// point, and materializing a wide copy first would move twice the bytes for
// arithmetic the machine has spare.
//
// The schedule follows from that.  A block owns one key/value head and a slice of
// the sequence, and its four warps are the four query heads that share that
// key/value head, so a cache byte loaded once is spent on all four queries -- the
// grouping that makes a narrow cache pay.
//
// Inside a tile the two products want opposite ownership, so the kernel gives
// each its own pass.  A score is a dot product over the head width, so a lane
// takes two whole keys and walks their rows; the key rows are stored with a
// four-byte pad so that neighbouring keys do not land on the same memory bank.
// The scores of a tile then go to shared memory -- two stores per lane -- and two
// warp reductions turn them into the tile maximum and the tile total, instead of
// one reduction per key.  A weighted sum, on the other hand, is a sum over keys
// for each output dim, so a lane takes four dims and walks the value rows; on a
// tight stride the lanes of a warp then read one contiguous row per step.
//
// A block keeps a running maximum and sum, so a tile never needs its scores
// twice, and a sequence is split across blocks whose partial results are folded
// in one short pass: a single key/value head of one batch item would otherwise
// leave the machine mostly idle.

#include "CUDAContext.h"
#include "CUDARuntime.h"
#include "Dispatcher.h"
#include "DType.h"
#include "Exception.h"
#include "Float8_e4m3fn.h"
#include "Tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace tensorplay {
namespace cuda {
namespace {

constexpr int kHeadWidth = 128;         // head width this kernel serves
constexpr int kGroup = 4;               // query heads per key/value head
constexpr int kTile = 64;               // keys per tile in the split-K path
constexpr int kThreads = kGroup * 32;
constexpr int kDimsPerLane = kHeadWidth / 32;
constexpr int kKeysPerLane = kTile / 32;
constexpr int kStride = kHeadWidth + 4;  // staged key row, pad keeps banks apart
constexpr int kTargetBlocks = 512;

// Short-sequence single-kernel decode parameters: one block per query head,
// eight warps cooperating across keys with direct output writeback and no
// intermediate partial/combine pass.
constexpr int kShortWarps = 8;
constexpr int kShortThreads = kShortWarps * 32;
constexpr int kShortMaxSeq = 512;
constexpr int64_t kShortMaxCacheTokens = 16384;

__device__ __forceinline__ float scalarToFloat(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

__device__ __forceinline__ float scalarToFloat(__half value) {
    return __half2float(value);
}

__device__ __forceinline__ void storeScalar(float value, __nv_bfloat16* slot) {
    *slot = __float2bfloat16(value);
}

__device__ __forceinline__ void storeScalar(float value, __half* slot) {
    *slot = __float2half(value);
}

// One 32-bit word holds four neighbouring E4M3 codes.  Architectures with
// native FP8 conversion instructions decode pairs directly; earlier targets
// index a 256-entry block-shared lookup table populated once at kernel entry,
// avoiding per-element software emulation in the inner loops.
__device__ __forceinline__ void decodeFour(
    uint32_t raw, const float* __restrict__ e4m3_lut, float* wide) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && !defined(USE_ROCM) && !defined(USE_METAX) && !defined(USE_DCU)
    (void)e4m3_lut;
    const __half2 low = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(raw & 0xFFFFu), __NV_E4M3);
    const __half2 high = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(raw >> 16), __NV_E4M3);
    const float2 low_pair = __half22float2(low);
    const float2 high_pair = __half22float2(high);
    wide[0] = low_pair.x;
    wide[1] = low_pair.y;
    wide[2] = high_pair.x;
    wide[3] = high_pair.y;
#else
    wide[0] = e4m3_lut[raw & 0xFFu];
    wide[1] = e4m3_lut[(raw >> 8) & 0xFFu];
    wide[2] = e4m3_lut[(raw >> 16) & 0xFFu];
    wide[3] = e4m3_lut[raw >> 24];
#endif
}

__device__ __forceinline__ void initE4M3Lut(float* __restrict__ e4m3_lut, int stride) {
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && !defined(USE_ROCM) && !defined(USE_METAX) && !defined(USE_DCU))
    for (int i = threadIdx.x; i < 256; i += stride) {
        e4m3_lut[i] = tensorplay::detail::fp8e4m3fn_to_fp32_value(
            static_cast<uint8_t>(i));
    }
#else
    (void)e4m3_lut;
    (void)stride;
#endif
}

__device__ __forceinline__ float warpMax(float value) {
#if defined(USE_ROCM)
    constexpr unsigned long long kWarpMask = 0xffffffffffffffffull;
#else
    constexpr unsigned kWarpMask = 0xffffffffu;
#endif
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(kWarpMask, value, offset));
    }
    return value;
}

__device__ __forceinline__ float warpSum(float value) {
#if defined(USE_ROCM)
    constexpr unsigned long long kWarpMask = 0xffffffffffffffffull;
#else
    constexpr unsigned kWarpMask = 0xffffffffu;
#endif
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(kWarpMask, value, offset);
    }
    return value;
}

// Single-kernel cooperative decode for short sequences whose working set fits
// in L2.  One block serves one (batch, head) query row with eight warps
// splitting the cached sequence; every key and value row is read coalesced
// (128 contiguous bytes per warp), keeping the query in registers and writing
// the final result directly to the output without a split-combine pass.
template <typename T>
__global__ __launch_bounds__(kShortThreads) void fp8KvShortDecodeKernel(
    const T* __restrict__ query,
    const uint8_t* __restrict__ key,
    const uint8_t* __restrict__ value,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    T* __restrict__ out,
    int64_t seq,
    float softmax_scale) {
    __shared__ float e4m3_lut[256];
    __shared__ float scores[kShortMaxSeq];
    __shared__ float warp_out[kShortWarps * kHeadWidth];
    __shared__ float warp_max_buf[kShortWarps];
    __shared__ float warp_sum_buf[kShortWarps];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int lane_bytes = lane * 4;
    const int seq_i = static_cast<int>(seq);

    const int64_t row_index = static_cast<int64_t>(blockIdx.x);
    const int64_t group_index = row_index / kGroup;

    initE4M3Lut(e4m3_lut, kShortThreads);

    // Keep this query head's four assigned dimensions in registers across the
    // entire score pass.
    const T* q_row = query + row_index * kHeadWidth + lane_bytes;
    const float q0 = scalarToFloat(q_row[0]);
    const float q1 = scalarToFloat(q_row[1]);
    const float q2 = scalarToFloat(q_row[2]);
    const float q3 = scalarToFloat(q_row[3]);

    const float score_scale = softmax_scale * __ldg(k_scale + group_index);
    const uint8_t* key_base = key + group_index * seq * kHeadWidth;
    const uint8_t* value_base = value + group_index * seq * kHeadWidth;

    __syncthreads();

#if defined(USE_ROCM)
    constexpr unsigned long long kWarpMask = 0xffffffffffffffffull;
#else
    constexpr unsigned kWarpMask = 0xffffffffu;
#endif

    // Score pass: four keys in flight per warp iteration to overlap cache
    // latency and interleave warp reductions.
    int t = warp;
    for (; t + 3 * kShortWarps < seq_i; t += 4 * kShortWarps) {
        const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(
            key_base + static_cast<int64_t>(t) * kHeadWidth + lane_bytes);
        const uint32_t raw1 = *reinterpret_cast<const uint32_t*>(
            key_base + static_cast<int64_t>(t + kShortWarps) * kHeadWidth + lane_bytes);
        const uint32_t raw2 = *reinterpret_cast<const uint32_t*>(
            key_base + static_cast<int64_t>(t + 2 * kShortWarps) * kHeadWidth + lane_bytes);
        const uint32_t raw3 = *reinterpret_cast<const uint32_t*>(
            key_base + static_cast<int64_t>(t + 3 * kShortWarps) * kHeadWidth + lane_bytes);

        float k0[4], k1[4], k2[4], k3[4];
        decodeFour(raw0, e4m3_lut, k0);
        decodeFour(raw1, e4m3_lut, k1);
        decodeFour(raw2, e4m3_lut, k2);
        decodeFour(raw3, e4m3_lut, k3);

        float d0 = fmaf(q0, k0[0], fmaf(q1, k0[1], fmaf(q2, k0[2], q3 * k0[3])));
        float d1 = fmaf(q0, k1[0], fmaf(q1, k1[1], fmaf(q2, k1[2], q3 * k1[3])));
        float d2 = fmaf(q0, k2[0], fmaf(q1, k2[1], fmaf(q2, k2[2], q3 * k2[3])));
        float d3 = fmaf(q0, k3[0], fmaf(q1, k3[1], fmaf(q2, k3[2], q3 * k3[3])));

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            d0 += __shfl_xor_sync(kWarpMask, d0, offset);
            d1 += __shfl_xor_sync(kWarpMask, d1, offset);
            d2 += __shfl_xor_sync(kWarpMask, d2, offset);
            d3 += __shfl_xor_sync(kWarpMask, d3, offset);
        }
        if (lane == 0) {
            scores[t] = d0 * score_scale;
            scores[t + kShortWarps] = d1 * score_scale;
            scores[t + 2 * kShortWarps] = d2 * score_scale;
            scores[t + 3 * kShortWarps] = d3 * score_scale;
        }
    }
    for (; t < seq_i; t += kShortWarps) {
        const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(
            key_base + static_cast<int64_t>(t) * kHeadWidth + lane_bytes);
        float k0[4];
        decodeFour(raw0, e4m3_lut, k0);
        float d0 = fmaf(q0, k0[0], fmaf(q1, k0[1], fmaf(q2, k0[2], q3 * k0[3])));
        d0 = warpSum(d0);
        if (lane == 0) {
            scores[t] = d0 * score_scale;
        }
    }
    __syncthreads();

    // Block-wide softmax over scores[0..seq_i-1].
    float local_max = -INFINITY;
    for (int i = tid; i < seq_i; i += kShortThreads) {
        local_max = fmaxf(local_max, scores[i]);
    }
    local_max = warpMax(local_max);
    if (lane == 0) {
        warp_max_buf[warp] = local_max;
    }
    __syncthreads();

    float block_max = warp_max_buf[0];
#pragma unroll
    for (int w = 1; w < kShortWarps; ++w) {
        block_max = fmaxf(block_max, warp_max_buf[w]);
    }

    float local_sum = 0.0f;
    for (int i = tid; i < seq_i; i += kShortThreads) {
        const float p = __expf(scores[i] - block_max);
        scores[i] = p;
        local_sum += p;
    }
    local_sum = warpSum(local_sum);
    if (lane == 0) {
        warp_sum_buf[warp] = local_sum;
    }
    __syncthreads();

    float block_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kShortWarps; ++w) {
        block_sum += warp_sum_buf[w];
    }
    const float inv_sum_vscale =
        block_sum > 0.0f ? (__ldg(v_scale + group_index) / block_sum) : 0.0f;

    // Value pass: each warp accumulates its strided subset of value rows for
    // its four assigned output dimensions.
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    t = warp;
    for (; t + 3 * kShortWarps < seq_i; t += 4 * kShortWarps) {
        const float w0 = scores[t];
        const float w1 = scores[t + kShortWarps];
        const float w2 = scores[t + 2 * kShortWarps];
        const float w3 = scores[t + 3 * kShortWarps];

        const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(
            value_base + static_cast<int64_t>(t) * kHeadWidth + lane_bytes);
        const uint32_t raw1 = *reinterpret_cast<const uint32_t*>(
            value_base + static_cast<int64_t>(t + kShortWarps) * kHeadWidth + lane_bytes);
        const uint32_t raw2 = *reinterpret_cast<const uint32_t*>(
            value_base + static_cast<int64_t>(t + 2 * kShortWarps) * kHeadWidth + lane_bytes);
        const uint32_t raw3 = *reinterpret_cast<const uint32_t*>(
            value_base + static_cast<int64_t>(t + 3 * kShortWarps) * kHeadWidth + lane_bytes);

        float v0[4], v1[4], v2[4], v3[4];
        decodeFour(raw0, e4m3_lut, v0);
        decodeFour(raw1, e4m3_lut, v1);
        decodeFour(raw2, e4m3_lut, v2);
        decodeFour(raw3, e4m3_lut, v3);

        acc0 = fmaf(w0, v0[0], fmaf(w1, v1[0], fmaf(w2, v2[0], fmaf(w3, v3[0], acc0))));
        acc1 = fmaf(w0, v0[1], fmaf(w1, v1[1], fmaf(w2, v2[1], fmaf(w3, v3[1], acc1))));
        acc2 = fmaf(w0, v0[2], fmaf(w1, v1[2], fmaf(w2, v2[2], fmaf(w3, v3[2], acc2))));
        acc3 = fmaf(w0, v0[3], fmaf(w1, v1[3], fmaf(w2, v2[3], fmaf(w3, v3[3], acc3))));
    }
    for (; t < seq_i; t += kShortWarps) {
        const float w0 = scores[t];
        const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(
            value_base + static_cast<int64_t>(t) * kHeadWidth + lane_bytes);
        float v0[4];
        decodeFour(raw0, e4m3_lut, v0);
        acc0 = fmaf(w0, v0[0], acc0);
        acc1 = fmaf(w0, v0[1], acc1);
        acc2 = fmaf(w0, v0[2], acc2);
        acc3 = fmaf(w0, v0[3], acc3);
    }

    *reinterpret_cast<float4*>(&warp_out[warp * kHeadWidth + lane_bytes]) =
        make_float4(acc0, acc1, acc2, acc3);
    __syncthreads();

    if (tid < kHeadWidth) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kShortWarps; ++w) {
            total += warp_out[w * kHeadWidth + tid];
        }
        storeScalar(total * inv_sum_vscale, out + row_index * kHeadWidth + tid);
    }
}

template <typename T>
__global__ __launch_bounds__(kThreads) void fp8KvDecodeKernel(
    const T* __restrict__ query,
    const uint8_t* __restrict__ key,
    const uint8_t* __restrict__ value,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ partial,
    float* __restrict__ stats,
    int64_t kv_heads,
    int64_t heads,
    int64_t seq,
    int64_t chunk,
    int64_t splits,
    float softmax_scale) {
    __shared__ __align__(16) uint8_t tile_key[kTile * kStride];
    __shared__ __align__(16) uint8_t tile_value[kTile * kHeadWidth];
    __shared__ float wide_query[kGroup * kHeadWidth];
    __shared__ float scores[kGroup * kTile];
    __shared__ float e4m3_lut[256];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t group_index = blockIdx.y;
    const int kv_head = static_cast<int>(group_index % kv_heads);
    const int batch = static_cast<int>(group_index / kv_heads);
    const int head = kv_head * kGroup + warp;
    const int64_t split = blockIdx.x;

    const int64_t begin = split * chunk;
    const int64_t end = begin + chunk < seq ? begin + chunk : seq;
    if (begin >= end) {
        const int64_t row_index = static_cast<int64_t>(batch) * heads + head;
        const int lane_bytes = lane * 4;
        float* slot = partial + (row_index * splits + split) * kHeadWidth;
#pragma unroll
        for (int dim = 0; dim < kDimsPerLane; ++dim) {
            slot[lane_bytes + dim] = 0.0f;
        }
        if (lane == 0) {
            float* record = stats + (row_index * splits + split) * 2;
            record[0] = -INFINITY;
            record[1] = 0.0f;
        }
        return;
    }

    initE4M3Lut(e4m3_lut, kThreads);

    // The query travels through shared memory in float: a lane reads a whole row
    // of it in the score pass, and a warp reads one address at a time, which the
    // memory broadcasts.
    for (int index = threadIdx.x; index < kGroup * kHeadWidth; index += kThreads) {
        const int owner = index / kHeadWidth;
        const int dim = index % kHeadWidth;
        const int64_t global_head =
            (static_cast<int64_t>(batch) * heads) + kv_head * kGroup + owner;
        wide_query[index] =
            scalarToFloat(query[global_head * kHeadWidth + dim]);
    }
    __syncthreads();

    // Both scales stay on the device: the kernel reads them, so the call never
    // waits for a word to travel back to the host.
    const float score_scale = softmax_scale * __ldg(k_scale + group_index);

    const uint8_t* key_base = key + group_index * seq * kHeadWidth;
    const uint8_t* value_base = value + group_index * seq * kHeadWidth;

    float accumulator[kDimsPerLane];
#pragma unroll
    for (int dim = 0; dim < kDimsPerLane; ++dim) {
        accumulator[dim] = 0.0f;
    }
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    // A lane owns four dims of the weighted sum, four bytes of every value row.
    const int lane_bytes = lane * 4;
    // A lane owns two keys of the score pass, one every other row.
    const int first_key = lane * kKeysPerLane;
    const int second_key = first_key + 1;

    for (int64_t start = begin; start < end; start += kTile) {
        const int64_t remaining = end - start;
        const int valid = static_cast<int>(remaining < kTile ? remaining : kTile);

        __syncthreads();
        // Keys go in four bytes at a time, so the padding that keeps two keys off
        // the same bank costs nothing in alignment.
        for (int index = threadIdx.x; index < kTile * (kHeadWidth / 4);
             index += kThreads) {
            const int row = index / (kHeadWidth / 4);
            const int word = index % (kHeadWidth / 4);
            uint32_t payload = 0;
            if (row < valid) {
                payload = *reinterpret_cast<const uint32_t*>(
                    key_base + (start + row) * kHeadWidth + word * 4);
            }
            *reinterpret_cast<uint32_t*>(&tile_key[row * kStride + word * 4]) =
                payload;
        }
        // Values go in sixteen bytes at a time: the weighted sum reads one row
        // per step, which a tight stride already keeps conflict free.
        for (int index = threadIdx.x; index < kTile * (kHeadWidth / 16);
             index += kThreads) {
            const int row = index / (kHeadWidth / 16);
            const int segment = index % (kHeadWidth / 16);
            uint4 payload = make_uint4(0, 0, 0, 0);
            if (row < valid) {
                payload = *reinterpret_cast<const uint4*>(
                    value_base + (start + row) * kHeadWidth + segment * 16);
            }
            *reinterpret_cast<uint4*>(
                &tile_value[row * kHeadWidth + segment * 16]) = payload;
        }
        __syncthreads();

        // Scores: two whole keys per lane, four accumulators each so the dot
        // product is not one long chain.
        float first[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float second[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int word = 0; word < kHeadWidth / 4; ++word) {
            const float4 query_word = *reinterpret_cast<const float4*>(
                &wide_query[warp * kHeadWidth + word * 4]);
            float narrow_first[4];
            float narrow_second[4];
            decodeFour(*reinterpret_cast<const uint32_t*>(
                           &tile_key[first_key * kStride + word * 4]),
                       e4m3_lut, narrow_first);
            decodeFour(*reinterpret_cast<const uint32_t*>(
                           &tile_key[second_key * kStride + word * 4]),
                       e4m3_lut, narrow_second);
            first[0] = fmaf(query_word.x, narrow_first[0], first[0]);
            first[1] = fmaf(query_word.y, narrow_first[1], first[1]);
            first[2] = fmaf(query_word.z, narrow_first[2], first[2]);
            first[3] = fmaf(query_word.w, narrow_first[3], first[3]);
            second[0] = fmaf(query_word.x, narrow_second[0], second[0]);
            second[1] = fmaf(query_word.y, narrow_second[1], second[1]);
            second[2] = fmaf(query_word.z, narrow_second[2], second[2]);
            second[3] = fmaf(query_word.w, narrow_second[3], second[3]);
        }
        const float first_dot = (first[0] + first[1]) + (first[2] + first[3]);
        const float second_dot = (second[0] + second[1]) + (second[2] + second[3]);
        // A key past the end of the sequence still occupies a row of the tile,
        // padded with zeros; its score must not enter the maximum or the sum.
        const float first_score =
            first_key < valid ? first_dot * score_scale : -INFINITY;
        const float second_score =
            second_key < valid ? second_dot * score_scale : -INFINITY;

        float* row_scores = scores + warp * kTile;
        row_scores[first_key] = first_score;
        row_scores[second_key] = second_score;
        __syncwarp();

        const float tile_max = warpMax(fmaxf(first_score, second_score));
        const float next_max = fmaxf(running_max, tile_max);
        const float previous_weight =
            running_sum > 0.0f ? __expf(running_max - next_max) : 0.0f;
        const float tile_weight = __expf(tile_max - next_max);

        // The exponentials are taken below the tile maximum, one per owned key,
        // and the tile total is the only other reduction this pass needs.
        const float first_exp =
            first_key < valid ? __expf(first_score - tile_max) : 0.0f;
        const float second_exp =
            second_key < valid ? __expf(second_score - tile_max) : 0.0f;
        row_scores[first_key] = first_exp;
        row_scores[second_key] = second_exp;
        const float tile_total = warpSum(first_exp + second_exp);
        __syncwarp();

        running_sum = running_sum * previous_weight + tile_total * tile_weight;
        running_max = next_max;
#pragma unroll
        for (int dim = 0; dim < kDimsPerLane; ++dim) {
            accumulator[dim] *= previous_weight;
        }

        // Weighted sum: four dims per lane, one value row per step, which the
        // whole warp reads as one contiguous run of bytes.
        for (int row = 0; row < valid; ++row) {
            const float weight = row_scores[row] * tile_weight;
            float narrow[4];
            decodeFour(*reinterpret_cast<const uint32_t*>(
                           &tile_value[row * kHeadWidth + lane_bytes]),
                       e4m3_lut, narrow);
            accumulator[0] = fmaf(weight, narrow[0], accumulator[0]);
            accumulator[1] = fmaf(weight, narrow[1], accumulator[1]);
            accumulator[2] = fmaf(weight, narrow[2], accumulator[2]);
            accumulator[3] = fmaf(weight, narrow[3], accumulator[3]);
        }
    }

    const int64_t row_index = static_cast<int64_t>(batch) * heads + head;
    float* slot = partial + (row_index * splits + split) * kHeadWidth;
#pragma unroll
    for (int dim = 0; dim < kDimsPerLane; ++dim) {
        slot[lane_bytes + dim] = accumulator[dim];
    }
    if (lane == 0) {
        float* record = stats + (row_index * splits + split) * 2;
        record[0] = running_max;
        record[1] = running_sum;
    }
}

// Folds the per-split partial products.  Weights of a split follow from how far
// its maximum sat below the largest maximum of the row.
template <typename T>
__global__ void fp8KvCombineKernel(const float* __restrict__ partial,
                                   const float* __restrict__ stats,
                                   const float* __restrict__ v_scale,
                                   T* __restrict__ out,
                                   int64_t splits) {
    const int64_t row_index = blockIdx.x;
    const int dim = threadIdx.x;

    float row_max = -INFINITY;
    for (int64_t split = 0; split < splits; ++split) {
        const float* record = stats + (row_index * splits + split) * 2;
        if (record[1] > 0.0f) {
            row_max = fmaxf(row_max, record[0]);
        }
    }

    float numerator = 0.0f;
    float denominator = 0.0f;
    for (int64_t split = 0; split < splits; ++split) {
        const float* record = stats + (row_index * splits + split) * 2;
        if (record[1] <= 0.0f) {
            continue;
        }
        const float weight = __expf(record[0] - row_max);
        numerator += weight * partial[(row_index * splits + split) * kHeadWidth +
                                      dim];
        denominator += weight * record[1];
    }
    // Query head h of batch b belongs to cache head (b * kv_heads + h / 4).
    const float scale = __ldg(v_scale + (row_index / kGroup));
    storeScalar(numerator / denominator * scale, out + row_index * kHeadWidth + dim);
}

Tensor fp8KvAttention(const Tensor& query, const Tensor& key, const Tensor& value,
                      const Tensor& k_scale, const Tensor& v_scale, double scale) {
    TP_CHECK(query.dim() == 4, "fp8 kv attention expects a four-dimensional query");
    TP_CHECK(key.dim() == 4 && value.dim() == 4,
             "fp8 kv attention expects four-dimensional key and value caches");
    TP_CHECK(query.device().is_cuda() && key.device().is_cuda() &&
                 value.device().is_cuda() && k_scale.device().is_cuda() &&
                 v_scale.device().is_cuda(),
             "fp8 kv attention expects CUDA tensors");
    TP_CHECK(key.device() == query.device() && value.device() == query.device() &&
                 k_scale.device() == query.device() &&
                 v_scale.device() == query.device(),
             "fp8 kv attention expects all tensors on the same CUDA device");
    TP_CHECK(query.dtype() == DType::BFloat16 || query.dtype() == DType::Float16,
             "fp8 kv attention expects a half-precision query");
    TP_CHECK(key.dtype() == DType::Float8_e4m3fn && value.dtype() == DType::Float8_e4m3fn,
             "fp8 kv attention expects E4M3 caches");
    TP_CHECK(k_scale.dtype() == DType::Float32 && v_scale.dtype() == DType::Float32,
             "fp8 kv attention expects Float32 k_scale and v_scale");
    TP_CHECK(key.size(0) == query.size(0) && key.size(2) == value.size(2) &&
                 key.size(3) == value.size(3) && value.size(1) == key.size(1),
             "fp8 kv attention expects key and value of the same shape");
    const int64_t batches = query.size(0);
    const int64_t heads = query.size(1);
    const int64_t queries = query.size(2);
    const int64_t width = query.size(3);
    const int64_t kv_heads = key.size(1);
    const int64_t seq = key.size(2);
    TP_CHECK(queries == 1, "fp8 kv attention serves one query row per call");
    TP_CHECK(width == kHeadWidth, "fp8 kv attention serves a head width of 128");
    TP_CHECK(key.size(3) == kHeadWidth, "fp8 kv attention expects cache width 128");
    TP_CHECK(kv_heads >= 1 && heads == kv_heads * kGroup,
             "fp8 kv attention expects four query heads per cache head");
    TP_CHECK(seq >= 1, "fp8 kv attention expects a non-empty cache");
    TP_CHECK(k_scale.numel() == batches * kv_heads &&
                 v_scale.numel() == batches * kv_heads,
             "fp8 kv attention expects one scale per cache head");
    TP_CHECK(query.is_contiguous() && key.is_contiguous() && value.is_contiguous() &&
                 k_scale.is_contiguous() && v_scale.is_contiguous(),
             "fp8 kv attention expects contiguous operands");

    CUDAGuard device_guard(query.device().index());
    if (batches == 0) {
        return Tensor::empty({batches, heads, queries, width}, query.dtype(),
                             query.device());
    }

    const int64_t groups = batches * kv_heads;
    const float softmax_scale =
        scale > 0.0 ? static_cast<float>(scale)
                    : 1.0f / sqrtf(static_cast<float>(kHeadWidth));

    Tensor out = Tensor::empty({batches, heads, queries, width}, query.dtype(),
                               query.device());
    const cudaStream_t stream = getCurrentCUDAStream(query.device().index()).stream();
    const uint8_t* key_ptr = static_cast<const uint8_t*>(key.data_ptr());
    const uint8_t* value_ptr = static_cast<const uint8_t*>(value.data_ptr());
    const float* k_scale_ptr = static_cast<const float*>(k_scale.data_ptr());
    const float* v_scale_ptr = static_cast<const float*>(v_scale.data_ptr());

    if (seq <= kShortMaxSeq && groups * seq <= kShortMaxCacheTokens) {
        const dim3 short_grid(static_cast<unsigned>(batches * heads));
        if (query.dtype() == DType::BFloat16) {
            fp8KvShortDecodeKernel<__nv_bfloat16>
                <<<short_grid, kShortThreads, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(query.data_ptr()),
                    key_ptr, value_ptr, k_scale_ptr, v_scale_ptr,
                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), seq,
                    softmax_scale);
        } else {
            fp8KvShortDecodeKernel<__half>
                <<<short_grid, kShortThreads, 0, stream>>>(
                    reinterpret_cast<const __half*>(query.data_ptr()), key_ptr,
                    value_ptr, k_scale_ptr, v_scale_ptr,
                    reinterpret_cast<__half*>(out.data_ptr()), seq,
                    softmax_scale);
        }
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess) {
            TP_THROW(RuntimeError, cudaGetErrorString(status));
        }
        return out;
    }

    int64_t splits = (kTargetBlocks + groups - 1) / groups;
    const int64_t most_splits = (seq + kTile - 1) / kTile;
    if (splits > most_splits) {
        splits = most_splits;
    }
    if (splits < 1) {
        splits = 1;
    }
    const int64_t chunk = (seq + splits - 1) / splits;
    // Clamp splits to the actual number of non-empty chunks so no trailing
    // split has begin >= seq.
    splits = (seq + chunk - 1) / chunk;

    Tensor partial = Tensor::empty({groups * kGroup, splits, kHeadWidth},
                                   DType::Float32, query.device());
    Tensor stats = Tensor::empty({groups * kGroup, splits, 2}, DType::Float32,
                                 query.device());

    const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(groups));
    float* partial_ptr = static_cast<float*>(partial.data_ptr());
    float* stats_ptr = static_cast<float*>(stats.data_ptr());

    if (query.dtype() == DType::BFloat16) {
        fp8KvDecodeKernel<__nv_bfloat16><<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(query.data_ptr()), key_ptr,
            value_ptr, k_scale_ptr, v_scale_ptr, partial_ptr, stats_ptr, kv_heads,
            heads, seq, chunk, splits, softmax_scale);
    } else {
        fp8KvDecodeKernel<__half><<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<const __half*>(query.data_ptr()), key_ptr, value_ptr,
            k_scale_ptr, v_scale_ptr, partial_ptr, stats_ptr, kv_heads, heads,
            seq, chunk, splits, softmax_scale);
    }

    const dim3 combine_grid(static_cast<unsigned>(batches * heads));
    if (query.dtype() == DType::BFloat16) {
        fp8KvCombineKernel<__nv_bfloat16><<<combine_grid, kHeadWidth, 0, stream>>>(
            partial_ptr, stats_ptr, v_scale_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), splits);
    } else {
        fp8KvCombineKernel<__half><<<combine_grid, kHeadWidth, 0, stream>>>(
            partial_ptr, stats_ptr, v_scale_ptr,
            reinterpret_cast<__half*>(out.data_ptr()), splits);
    }

    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        TP_THROW(RuntimeError, cudaGetErrorString(status));
    }
    return out;
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, Fp8KvAttentionKernels) {
    m.impl("_fp8_kv_attention", fp8KvAttention);
}

}  // namespace cuda
}  // namespace tensorplay
