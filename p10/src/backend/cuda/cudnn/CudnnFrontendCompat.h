#pragma once

// Selects the cuDNN v8 descriptor frontend headers compatible with the active
// runtime version. Newer cuDNN (>= 8.9) includes the full cudnn_frontend.h
// umbrella; older cuDNN 8.x compatibility layers (such as HPCC 3.8.x cu-bridge,
// reporting cuDNN 8.4.1) expose the complete v8 backend descriptor C API
// (cudnnBackend*) without the v1.x graph-interface / CUDA 12 TMA extensions,
// so we pull only the v8 descriptor headers and provide a self-contained plan
// timing helper.

#include <cudnn.h>

#if defined(CUDNN_VERSION) && CUDNN_VERSION >= 8900 && !defined(USE_METAX)
#include <cudnn_frontend.h>
#include <cudnn_frontend_find_plan.h>
#else
#include <cudnn_frontend_ConvDesc.h>
#include <cudnn_frontend_Engine.h>
#include <cudnn_frontend_EngineConfig.h>
#include <cudnn_frontend_EngineFallbackList.h>
#include <cudnn_frontend_ExecutionPlan.h>
#include <cudnn_frontend_Filters.h>
#include <cudnn_frontend_Heuristics.h>
#include <cudnn_frontend_Operation.h>
#include <cudnn_frontend_OperationGraph.h>
#include <cudnn_frontend_PointWiseDesc.h>
#include <cudnn_frontend_Tensor.h>
#include <cudnn_frontend_VariantPack.h>

#include <algorithm>
#include <cuda_runtime.h>
#include <functional>
#include <limits>
#include <set>
#include <vector>

namespace cudnn_frontend {

using ConvDesc                  = ConvDesc_v8;
using ConvDescBuilder           = ConvDescBuilder_v8;
using EngineHeuristicsBuilder   = EngineHeuristicsBuilder_v8;
using EngineHeuristics          = EngineHeuristics_v8;
using EngineBuilder             = EngineBuilder_v8;
using Engine                    = Engine_v8;
using EngineConfig              = EngineConfig_v8;
using EngineConfigBuilder       = EngineConfigBuilder_v8;
using EngineFallbackList        = EngineFallbackList_v8;
using EngineFallbackListBuilder = EngineFallbackListBuilder_v8;

using executionPlans_t = std::vector<ExecutionPlan>;

enum class CudnnFindSamplingTechnique {
    CUDNN_FIND_SAMPLE_ONCE,
    CUDNN_FIND_SAMPLE_MEDIAN_OF_THREE,
    CUDNN_FIND_SAMPLE_TILL_STABLE,
};

template <CudnnFindSamplingTechnique samplingTechnique>
inline executionPlans_t time_sorted_plan(
    cudnnHandle_t handle,
    executionPlans_t plans,
    VariantPack const& variantPack,
    uint64_t max_plans_to_evaluate = 1000) {
    executionPlans_t sorted_plans;
    auto plan_cmp = [](const ExecutionPlan& a, const ExecutionPlan& b) {
        return a.getExecutionTime() < b.getExecutionTime();
    };
    std::set<std::reference_wrapper<ExecutionPlan>, decltype(plan_cmp)>
        timed_plans(plan_cmp);

    const int max_iters =
        (samplingTechnique == CudnnFindSamplingTechnique::CUDNN_FIND_SAMPLE_ONCE)
            ? 1
            : (samplingTechnique ==
               CudnnFindSamplingTechnique::CUDNN_FIND_SAMPLE_MEDIAN_OF_THREE)
                  ? 3
                  : 100;
    uint64_t evaluated = 0;

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    (void)cudaEventCreate(&start);
    (void)cudaEventCreate(&stop);
    (void)cudaDeviceSynchronize();

    cudaStream_t stream = nullptr;
    (void)cudnnGetStream(handle, &stream);

    for (auto& plan : plans) {
        if (cudnnBackendExecute(handle, plan.get_raw_desc(),
                                variantPack.get_raw_desc()) !=
            CUDNN_STATUS_SUCCESS) {
            continue;
        }
        evaluated++;
        (void)cudaDeviceSynchronize();

        float samples[3] = {0.0f, 0.0f, 0.0f};
        float final_ms = 0.0f;
        float min_ms = std::numeric_limits<float>::max();
        for (int i = 0; i < max_iters; ++i) {
            float iter_ms = 0.0f;
            (void)cudaEventRecord(start, stream);
            (void)cudnnBackendExecute(handle, plan.get_raw_desc(),
                                      variantPack.get_raw_desc());
            (void)cudaEventRecord(stop, stream);
            (void)cudaEventSynchronize(stop);
            (void)cudaEventElapsedTime(&iter_ms, start, stop);

            if constexpr (samplingTechnique ==
                          CudnnFindSamplingTechnique::CUDNN_FIND_SAMPLE_TILL_STABLE) {
                final_ms = std::min(min_ms, iter_ms);
                if (iter_ms / min_ms < 0.95f) {
                    min_ms = final_ms;
                } else {
                    break;
                }
            } else if constexpr (
                samplingTechnique ==
                CudnnFindSamplingTechnique::CUDNN_FIND_SAMPLE_MEDIAN_OF_THREE) {
                samples[i] = iter_ms;
                if (i == max_iters - 1) {
                    const float lo = std::min(samples[0], samples[1]);
                    const float hi = std::max(samples[0], samples[1]);
                    final_ms = std::max(lo, std::min(hi, samples[2]));
                }
            } else {
                final_ms = iter_ms;
            }
        }
        plan.setExecutionTime(final_ms);
        timed_plans.insert(plan);
        if (evaluated >= max_plans_to_evaluate) break;
    }

    for (auto& ref : timed_plans) {
        sorted_plans.emplace_back(std::move(ref.get()));
    }
    if (start) (void)cudaEventDestroy(start);
    if (stop) (void)cudaEventDestroy(stop);
    return sorted_plans;
}

}  // namespace cudnn_frontend
#endif
