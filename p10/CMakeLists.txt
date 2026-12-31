cmake_minimum_required(VERSION 3.18)
project(p10 LANGUAGES CXX)
set(P10_SOURCES
    src/Allocator.cpp
    src/Context.cpp
    src/Device.cpp
    src/Dispatcher.cpp
    src/DispatchStub.cpp
    src/PrivateUse1Hooks.cpp
    src/HostFallback.cpp
    src/StableABI.cpp
    src/PlayRuntime.cpp
    src/Exception.cpp
    src/FileCheck.cpp
    src/Generator.cpp
    src/GradMode.cpp
    src/GraphRuntimeScope.cpp
    src/InferenceMode.cpp
    src/PythonDispatchModeTLS.cpp
    src/Parallel.cpp
    src/Scalar.cpp
    src/SymNodeImpl.cpp
    src/SymInt.cpp
    src/SymBool.cpp
    src/SymFloat.cpp
    src/SymbolicShapeMeta.cpp
    src/SizesAndStrides.cpp
    src/Stacktrace.cpp
    src/CrashHandler.cpp
    src/TensorImpl.cpp
    src/TransformDispatch.cpp
    src/Unicode.cpp
    src/BatchingKernels.cpp
    src/OneDNNContext.cpp
    src/autocast_mode.cpp
    # src/AutogradMetaInterface.cpp (Moved to TPX)
    src/Tensor.cpp
    src/RegisterComposites.cpp
    
    # Kernels
    src/backend/cpu/AmpKernels.cpp
    src/backend/cpu/ArithmeticKernels.cpp
    src/backend/cpu/ComparisonKernels.cpp
    src/backend/cpu/ConvKernels.cpp
    src/backend/cpu/Convolution.cpp
    src/backend/cpu/CopyKernels.cpp
    src/backend/cpu/copy_shards/CopyFloat.cpp
    src/backend/cpu/copy_shards/CopySignedInt.cpp
    src/backend/cpu/copy_shards/CopyUnsignedInt.cpp
    src/backend/cpu/copy_shards/CopyFP8.cpp
    src/backend/cpu/copy_shards/CopyComplex.cpp
    src/backend/cpu/DeformConvKernels.cpp
    src/backend/cpu/EmbeddingBagKernels.cpp
    src/backend/cpu/Cross.cpp
    src/backend/cpu/NmsKernels.cpp
    src/backend/cpu/PsRoiAlignKernels.cpp
    src/backend/cpu/RoiAlignKernels.cpp
    src/backend/cpu/RoiPoolKernels.cpp
    src/backend/cpu/SparseKernels.cpp
    src/backend/cpu/SemiStructuredKernels.cpp
    src/backend/cpu/QuantKernels.cpp
    src/backend/cpu/QuantBatchNormKernels.cpp
    src/backend/cpu/QuantNormalizationKernels.cpp
    src/backend/cpu/QuantConvPacking.cpp
    src/backend/cpu/QuantPacked.cpp
    src/backend/cpu/LowBitGemmKernels.cpp
    src/backend/cpu/QuantNative.cpp
    src/quantized/QTensorImpl.cpp
    src/backend/cpu/ForwardKernels.cpp
    src/backend/cpu/FactoryKernels.cpp
    src/backend/cpu/LinearAlgebraKernels.cpp
    src/backend/cpu/LinalgKernels.cpp
    src/backend/cpu/LuUnpack.cpp
    src/backend/cpu/IntMM.cpp
    src/backend/cpu/ScaledBlasKernels.cpp
    src/backend/cpu/Lapack.cpp
    src/backend/cpu/VecUnaryImpl.cpp
    src/backend/cpu/PointwiseKernels.cpp
    src/backend/cpu/pointwise_shards/PointwiseUnaryExpLog.cpp
    src/backend/cpu/pointwise_shards/PointwiseActivationsA.cpp
    src/backend/cpu/pointwise_shards/PointwiseActivationsB.cpp
    src/backend/cpu/pointwise_shards/PointwiseSoftmax.cpp
    src/backend/cpu/pointwise_shards/PointwiseClampPowLerp.cpp
    src/backend/cpu/PoolingKernels.cpp
    src/backend/cpu/GridSamplerKernels.cpp
    src/backend/cpu/FractionalMaxPoolKernels.cpp
    src/backend/cpu/MaxUnpoolKernels.cpp
    src/backend/cpu/MarginLossKernels.cpp
    src/backend/cpu/UpsampleKernels.cpp
    src/backend/cpu/MiscKernels.cpp
    src/backend/cpu/QuantumKernels.cpp
    src/backend/cpu/SegmentReduce.cpp
    src/backend/cpu/SparseSoftMax.cpp
    src/backend/cpu/SparseBlasKernels.cpp
    src/backend/cpu/SpmmReduceKernels.cpp
    src/backend/cpu/SparseSolveKernels.cpp
    # TensorShape.cpp, LinearAlgebra.cpp, TensorFactories.cpp, Itertools.cpp.
    src/backend/cpu/UnaryOps.cpp
    src/backend/cpu/Pooling.cpp
    src/backend/cpu/MaxPooling.cpp
    src/backend/cpu/TensorShape.cpp
    src/backend/cpu/LinearAlgebra.cpp
    src/backend/cpu/FunctionOfAMatrixUtils.cpp
    src/backend/cpu/TensorFactories.cpp
    src/backend/cpu/Itertools.cpp
    src/backend/cpu/PadKernels.cpp
    src/backend/cpu/NormalizationKernels.cpp
    src/backend/cpu/BatchNormKernels.cpp
    src/backend/cpu/RandomKernels.cpp
    src/backend/cpu/ReductionKernels.cpp
    src/backend/cpu/LossKernels.cpp
    src/backend/cpu/ViewKernels.cpp
    src/backend/cpu/ShapeAlignKernels.cpp
    src/backend/cpu/GradientKernels.cpp
    src/backend/cpu/ForeachKernels.cpp
    src/backend/cpu/OptimizerKernels.cpp
    src/backend/cpu/SamplingKernels.cpp
    src/backend/cpu/TopKKernels.cpp
    src/backend/cpu/TransformersKernels.cpp
    src/backend/cpu/PhysicsKernels.cpp
    src/backend/cpu/IndexingKernels.cpp
    src/backend/cpu/ReduceKernels.cpp
    src/backend/cpu/ShapeOpsKernels.cpp
    src/backend/cpu/TensorAdvancedIndexingKernels.cpp
    src/backend/cpu/SortingKernels.cpp
    src/backend/cpu/TensorCompareKernels.cpp
    src/backend/cpu/OpsKernels.cpp
    src/backend/cpu/SnnKernels.cpp
    src/backend/cpu/BitwiseKernels.cpp
    src/backend/cpu/Blas.cpp
    src/backend/cpu/BatchLinearAlgebra.cpp
    src/backend/cpu/RNNKernels.cpp
    src/backend/cpu/DistanceKernels.cpp
    src/backend/cpu/ComplexFactories.cpp
    src/backend/cpu/ExtraLossKernels.cpp
    src/backend/cpu/SpecialKernels.cpp
    src/backend/cpu/SpecialAliasKernels.cpp
    src/backend/cpu/MetaViewKernels.cpp
    src/backend/cpu/FactoryToolsKernels.cpp
    src/backend/cpu/ActivationMoreKernels.cpp
    src/backend/cpu/SpectralKernels.cpp
    src/backend/cpu/SpectralInteropKernels.cpp
    src/backend/cpu/Spectral2DKernels.cpp
    src/backend/cpu/SpectralMklKernels.cpp
    src/backend/cpu/InplaceCompletionKernels.cpp
    src/backend/cpu/SymScalarKernels.cpp
    # Backend-neutral composite kernels, one file per operator category
    # (CompositeCommon.h holds the shared helpers).
    # Registered under the Composite dispatch key; see the files themselves.
    src/backend/composite/Activation.cpp
    src/backend/composite/BatchNormVariants.cpp
    src/backend/composite/ActivationMore.cpp
    src/backend/composite/BackwardHelperComposites.cpp
    src/backend/composite/GradientBridgeComposites.cpp
    src/backend/composite/OutVariantComposites.cpp
    src/backend/composite/VariantOutCompositesGenerated.cpp
    src/backend/composite/InplaceAliasComposites.cpp
    src/backend/composite/VariantOutComposites.cpp
    src/backend/composite/VariantAliasComposites.cpp
    src/backend/composite/VariantHandComposites.cpp
    src/backend/composite/MiscBridgeComposites.cpp
    src/backend/composite/DeadEndBridgeComposites.cpp
    src/backend/composite/DunderBinaryComposite.cpp
    src/backend/composite/FactoryToolsComposite.cpp
    src/backend/composite/NestedTensorComposite.cpp
    src/backend/composite/ChanelShuffle.cpp
    src/backend/composite/BaseMetaComposites.cpp
    src/backend/composite/AttentionPrivate.cpp
    src/backend/composite/MetaView.cpp
    src/backend/composite/CompositeViewCopyKernels.cpp
    src/backend/composite/ConvolutionTBC.cpp
    src/backend/composite/Distance.cpp
    src/backend/composite/Dropout.cpp
    src/backend/composite/Histogram.cpp
    src/backend/composite/Mode.cpp
    src/backend/composite/PadNdComposite.cpp
    src/backend/composite/Pooling1d.cpp
    src/backend/composite/ConvSlowComposite.cpp
    src/backend/composite/LossNLL.cpp
    src/backend/composite/ExtraLoss.cpp
    src/backend/composite/Integration.cpp
    src/backend/composite/Diag.cpp
    src/backend/composite/ViewBackward.cpp
    src/backend/composite/NanReductions.cpp
    src/backend/composite/Cross.cpp
    src/backend/composite/Itertools.cpp
    src/backend/composite/AffineGrid.cpp
    src/backend/composite/Linear.cpp
    src/backend/composite/LinearAlgebra.cpp
    src/backend/composite/MatrixExp.cpp
    src/backend/composite/ShapeMisc.cpp
    src/backend/composite/OutAndAliasVariants.cpp
    src/backend/composite/WeightNorm.cpp
    src/backend/composite/Pointwise.cpp
    src/backend/composite/Reduction.cpp
    src/backend/composite/Spectral.cpp
    src/backend/meta/MetaFactory.cpp
    src/backend/meta/MetaPointwise.cpp
    src/backend/meta/MetaCompare.cpp
    src/backend/meta/MetaBlas.cpp
    src/backend/meta/MetaConv.cpp
    src/backend/meta/MetaAttention.cpp
    src/backend/meta/MetaLinalg.cpp
    src/backend/meta/MetaActivations.cpp
    src/backend/meta/MetaSoftmax.cpp
    src/backend/meta/MetaNormalization.cpp
    src/backend/meta/MetaPooling.cpp
    src/backend/meta/MetaShape.cpp
    src/backend/meta/MetaLoss.cpp
    src/backend/meta/MetaEmbedding.cpp
    src/backend/meta/MetaNorm.cpp
    src/backend/meta/MetaReduce.cpp
    src/backend/meta/MetaLogic.cpp
    src/backend/meta/MetaSelection.cpp
    src/backend/meta/MetaIndex.cpp
    src/backend/meta/MetaComplex.cpp
    src/backend/meta/MetaPad.cpp
    src/backend/meta/MetaMisc.cpp
    src/backend/meta/MetaSpecial.cpp
    src/backend/composite/RNN.cpp
    src/backend/composite/TensorAdvancedIndexing.cpp
    src/backend/composite/TensorCompare.cpp
    src/backend/composite/TensorFactories.cpp
    src/backend/composite/TensorProperties.cpp
    src/backend/composite/TensorShape.cpp
    src/backend/composite/TypeProperties.cpp
    src/backend/composite/UnaryOps.cpp
    src/backend/composite/Unique.cpp
    # Unconditionally compiled Vulkan dispatch surface: exposes the
    # availability probe and registry so callers link regardless of whether
    # the backend itself is in the build.
    src/vulkan/Context.cpp
    src/Einsum.cpp
    src/Profiler.cpp
    src/MemoryHistory.cpp
    src/ProfilerGpu.cpp
    src/ProfilerDevice.cpp
    src/ProfilerCupti.cpp
    src/ProfilerNvtx.cpp
    src/ProfilerItt.cpp
    src/TensorIterator.cpp
    src/TensorIteratorReduce.cpp
    
    # Generated
    ${GEN_CPP}
)
if(USE_CUDA OR USE_ROCM OR USE_DCU OR USE_METAX OR USE_COREX)
    set(TP_CUDA_BACKEND_SOURCES
        src/backend/cuda/CUDAAllocator.cpp
        src/backend/cuda/VMMArena.cpp
        src/backend/cuda/CUDAIPC.cpp
        src/backend/cuda/CUDAIPCSignals.cu
        src/backend/cuda/ProcessGroupNCCL.cpp
        src/backend/cuda/CUDAContext.cpp
        src/backend/cuda/CUDAGenerator.cpp
        src/backend/cuda/CUDARuntime.cpp
        src/backend/cuda/CUDAGraph.cpp
        src/backend/cuda/JitUtils.cpp
        src/backend/cuda/Jiterator.cpp
        src/backend/cuda/CuFFTPlanCache.cpp
        src/backend/cuda/CUDAGraphKernels.cu
        src/backend/cuda/CUDARuntimeKernels.cu
        src/backend/cuda/BinaryAddKernels.cu
        src/backend/cuda/BinarySubKernels.cu
        src/backend/cuda/BinaryMulKernels.cu
        src/backend/cuda/BinaryDivKernels.cu
        src/backend/cuda/BinaryAddcKernels.cu
        src/backend/cuda/CopyKernels.cu
        src/backend/cuda/HalfGemmKernels.cu
        src/backend/cuda/Cross.cu
        src/backend/cuda/sparse/CopySparseKernels.cu
        src/backend/cuda/sparse/SparseFactoriesKernels.cu
        src/backend/cuda/sparse/SparseTensorMathKernels.cu
        src/backend/cuda/sparse/SparseCsrTensorMathKernels.cu
        src/backend/cuda/sparse/SparseBinaryOpIntersectionKernels.cu
        src/backend/cuda/sparse/SparseMatMulKernels.cu
        src/backend/cuda/sparse/SparseBlasKernels.cu
        src/backend/cuda/sparse/SpmmReduceKernels.cu
        src/backend/cuda/sparse/SparseSolveKernels.cu
        src/backend/cuda/sparse/SparseSoftMaxKernels.cu
        src/backend/cuda/EmbeddingSparseBackwardKernels.cu
        src/backend/cuda/SpdiagsKernels.cu
        src/backend/cuda/SemiStructuredKernels.cu
        src/backend/cuda/QuantKernels.cu
        src/backend/cuda/QuantActivationKernels.cu
        src/backend/cuda/QuantCatKernels.cu
        src/backend/cuda/QuantPoolKernels.cu
        src/backend/cuda/QuantConvKernels.cu
        src/backend/cuda/QuantBatchNormKernels.cu
        src/backend/cuda/QuantNormalizationKernels.cu
        src/backend/cuda/AffineQuantKernels.cu
        src/backend/cuda/FakeQuantKernels.cu
        src/backend/cuda/DynamicQuantKernels.cu
        src/backend/cuda/QuantizedTensorKernels.cu
        src/backend/cuda/QuantIntComputeKernels.cu
        src/backend/cuda/QuantGemmKernels.cu
        src/backend/cuda/NvFp4Kernels.cu
        src/backend/cuda/Fp8GemmKernels.cu
        src/backend/cuda/Fp8KvAttentionKernels.cu
        src/backend/cuda/LowBitGemmKernels.cu
        src/backend/cuda/QuantPacked.cu
        src/backend/cuda/QuantNative.cu
        src/backend/cuda/ForwardKernels.cu
        src/backend/cuda/FactoryKernels.cu
        src/backend/cuda/EmbeddingKernels.cu
        src/backend/cuda/EmbeddingBagKernels.cu
        src/backend/cuda/PointwiseCoreKernels.cu
        src/backend/cuda/PointwiseRoundingKernels.cu
        src/backend/cuda/PointwiseSigmoidKernels.cu
        src/backend/cuda/UnaryExponentialMapKernels.cu
        src/backend/cuda/UnaryLogarithmKernels.cu
        src/backend/cuda/UnaryErfSqrtKernels.cu
        src/backend/cuda/UnaryCircularKernels.cu
        src/backend/cuda/UnaryCircularInverseKernels.cu
        src/backend/cuda/UnaryHyperbolicForwardKernels.cu
        src/backend/cuda/UnaryHyperbolicInverseKernels.cu
        src/backend/cuda/ActivationBackwardPointwiseKernels.cu
        src/backend/cuda/ActivationSmoothForwardKernels.cu
        src/backend/cuda/ActivationThresholdForwardKernels.cu
        src/backend/cuda/ActivationLogSigmoidKernels.cu
        src/backend/cuda/ComparisonEqKernels.cu
        src/backend/cuda/ComparisonNeKernels.cu
        src/backend/cuda/ComparisonLtKernels.cu
        src/backend/cuda/ComparisonLeKernels.cu
        src/backend/cuda/ComparisonGtKernels.cu
        src/backend/cuda/ComparisonGeKernels.cu
        src/backend/cuda/WhereKernels.cu
        src/backend/cuda/MaximumPointwiseKernels.cu
        src/backend/cuda/FmaxPointwiseKernels.cu
        src/backend/cuda/LdexpPointwiseKernels.cu
        src/backend/cuda/ClampTensorKernels.cu
        src/backend/cuda/PowTensorKernels.cu
        src/backend/cuda/PowScalarKernels.cu
        src/backend/cuda/PowFloatPowerKernels.cu
        src/backend/cuda/Atan2Kernels.cu
        src/backend/cuda/LerpKernels.cu
        src/backend/cuda/InplaceUnaryPointwiseKernels.cu
        src/backend/cuda/MaskedSelectKernels.cu
        src/backend/cuda/UnaryOps.cu
        src/backend/cuda/Pooling.cu
        src/backend/cuda/AdaptiveAveragePool2dKernels.cu
        src/backend/cuda/AveragePool2dKernels.cu
        src/backend/cuda/AdaptiveMaxPool2dKernels.cu
        src/backend/cuda/AdaptiveMaxPool3dKernels.cu
        src/backend/cuda/MaxPool2dKernels.cu
        src/backend/cuda/MaxPool3dKernels.cu
        src/backend/cuda/MaxPooling.cu
        src/backend/cuda/AveragePool3d.cu
        src/backend/cuda/AdaptiveAveragePooling3d.cu
        src/backend/cuda/TensorShape.cu
        src/backend/cuda/LinearAlgebra.cu
        src/backend/cuda/TensorFactories.cu
        src/backend/cuda/Itertools.cu
        src/backend/cuda/MiscKernels.cu
        src/backend/cuda/QuantumKernels.cu
        src/backend/cuda/UpsampleNearest1dKernels.cu
        src/backend/cuda/UpsampleNearest2dKernels.cu
        src/backend/cuda/UpsampleNearest3dKernels.cu
        src/backend/cuda/UpsampleLinear1dKernels.cu
        src/backend/cuda/UpsampleBilinear2dKernels.cu
        src/backend/cuda/UpsampleBicubic2dKernels.cu
        src/backend/cuda/UpsampleTrilinear3dKernels.cu
        src/backend/cuda/LinearAlgebraKernels.cu
        src/backend/cuda/LinalgKernels.cu
        src/backend/cuda/FunctionOfAMatrixUtils.cu
        src/backend/cuda/LuUnpack.cu
        src/backend/cuda/IntMM.cu
        src/backend/cuda/LinalgSVD.cu
        src/backend/cuda/LinalgLDL.cu
        src/backend/cuda/CudaBlasGemm.cpp
        src/backend/cuda/ScaledBlasKernels.cpp
        src/backend/cuda/CudaTunable.cpp
        src/backend/cuda/ActivationCudnnKernels.cu
        src/backend/cuda/ActivationThresholdBackwardKernels.cu
        src/backend/cuda/ActivationHardshrinkKernels.cu
        src/backend/cuda/ActivationSoftshrinkKernels.cu
        src/backend/cuda/ActivationThresholdMapKernels.cu
        src/backend/cuda/ActivationGradientKernels.cu
        src/backend/cuda/ActivationFusedKernels.cu
        src/backend/cuda/DecodeGemvKernels.cu
        src/backend/cuda/ActivationPreluKernels.cu
        src/backend/cuda/SoftmaxKernels.cu
        src/backend/cuda/norm/LayerNormKernels.cu
        src/backend/cuda/norm/GroupNormKernels.cu
        src/backend/cuda/norm/BatchNormKernels.cu
        src/backend/cuda/norm/RMSNormKernels.cu
        src/backend/cuda/norm/InstanceNormKernels.cu
        src/backend/cuda/LossFillKernels.cu
        src/backend/cuda/LossCTC.cu
    src/backend/cuda/cudnn/ConvShared.cu
    src/backend/cuda/cudnn/ConvV7Kernels.cu
    src/backend/cuda/cudnn/ConvV8Kernels.cu
    src/backend/cuda/cudnn/MHA.cpp
        src/backend/cuda/ConvTransposeKernels.cu
        src/backend/cuda/Conv1dKernels.cu
        src/backend/cuda/Conv3dKernels.cu
        src/backend/cuda/Im2ColKernels.cu
        src/backend/cuda/ConvFp64Kernels.cu
        src/backend/cuda/Convolution.cu
        src/backend/cuda/DeformConvKernels.cu
        src/backend/cuda/NmsKernels.cu
        src/backend/cuda/PadKernels.cu
        src/backend/cuda/PoolingKernels.cu
        src/backend/cuda/PsRoiAlignKernels.cu
        src/backend/cuda/RoiAlignKernels.cu
        src/backend/cuda/RoiPoolKernels.cu
        src/backend/cuda/GridSamplerKernels.cu
        src/backend/cuda/FractionalMaxPoolKernels.cu
        src/backend/cuda/MaxUnpoolKernels.cu
        src/backend/cuda/MarginLossKernels.cu
        src/backend/cuda/RandomKernels.cu
        src/backend/cuda/RandomSpecialKernels.cu
        src/backend/cuda/PhiloxStatelessKernels.cu
        src/backend/cuda/ReductionKernels.cu
        # aminmax is instantiated one dtype per translation unit so ptxas
        # never compiles the full 13-dtype tree at once (see
        # ReduceAminMax.cuh); the job pool spreads these across jobs.
        src/backend/cuda/reduce_aminmax/UInt8.cu
        src/backend/cuda/reduce_aminmax/Int8.cu
        src/backend/cuda/reduce_aminmax/Int16.cu
        src/backend/cuda/reduce_aminmax/Int32.cu
        src/backend/cuda/reduce_aminmax/Int64.cu
        src/backend/cuda/reduce_aminmax/UInt16.cu
        src/backend/cuda/reduce_aminmax/UInt32.cu
        src/backend/cuda/reduce_aminmax/UInt64.cu
        src/backend/cuda/reduce_aminmax/Float32.cu
        src/backend/cuda/reduce_aminmax/Float64.cu
        src/backend/cuda/reduce_aminmax/Float16.cu
        src/backend/cuda/reduce_aminmax/BFloat16.cu
        src/backend/cuda/reduce_aminmax/Bool.cu
        src/backend/cuda/MedianKernels.cu
        src/backend/cuda/DistanceKernels.cu
        src/backend/cuda/PhysicsKernels.cu
        src/backend/cuda/ViewKernels.cu
        src/backend/cuda/ShapeAlignKernels.cu
        src/backend/cuda/ForeachFallbackKernels.cu
        src/backend/cuda/ForeachOutKernels.cu
        src/backend/cuda/ForeachMTAKernels.cu
        src/backend/cuda/OptimizerKernels.cu
        src/backend/cuda/AmpKernels.cu
        src/backend/cuda/SamplingKernels.cu
        src/backend/cuda/TensorTopK.cu
        src/backend/cuda/SpecialAliasKernels.cu
        src/backend/cuda/transformers/AttentionKernels.cu
        src/backend/cuda/transformers/AttentionGemmKernels.cu
        src/backend/cuda/transformers/AttentionRopeKernels.cu
        src/backend/cuda/transformers/GatedDeltaKernels.cu
        src/backend/cuda/transformers/WideTiledAttention.cu
        # One file per leaf of the fused attention schedule.  They are listed
        # individually rather than globbed so that a leaf added to the
        # directory does not silently join the build without anyone deciding it
        # should; the list is what the generator writes.
        src/backend/cuda/transformers/FlashFwdDispatch.cpp
        src/backend/cuda/transformers/flash_fwd_hdim128_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim128_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim128_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim128_fp16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim128_fp32_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim128_fp32_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim192_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim192_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim192_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim192_fp16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim256_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim256_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim256_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim256_fp16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim32_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim32_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim32_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim32_fp16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim64_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim64_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim64_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim64_fp16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim64_fp32_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim64_fp32_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim96_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim96_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim96_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_hdim96_fp16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim128_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim128_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim128_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim128_fp16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim128_fp32_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim128_fp32_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim192_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim192_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim192_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim192_fp16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim256_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim256_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim256_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim256_fp16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim32_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim32_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim32_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim32_fp16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim64_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim64_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim64_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim64_fp16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim96_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim96_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim96_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_align_hdim96_fp16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim128_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim128_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim128_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim128_fp16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim128_fp32_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim128_fp32_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim192_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim192_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim192_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim192_fp16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim256_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim256_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim256_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim256_fp16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim32_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim32_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim32_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim32_fp16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim64_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim64_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim64_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim64_fp16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim96_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim96_bf16_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim96_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_fwd_split_hdim96_fp16_sm80.cu
        # One file per leaf of the fused attention backward schedule
        # (generated by p10/tools/generate_flash_bwd_leaves.py).
        src/backend/cuda/transformers/FlashBwdDispatch.cpp
        src/backend/cuda/transformers/flash_bwd_hdim128_bf16_causal_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim128_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim128_bf16_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim128_bf16_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim128_fp16_causal_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim128_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim128_fp16_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim128_fp16_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim192_bf16_causal_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim192_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim192_bf16_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim192_bf16_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim192_fp16_causal_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim192_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim192_fp16_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim192_fp16_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim256_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim256_bf16_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim256_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim256_fp16_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim32_bf16_causal_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim32_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim32_bf16_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim32_bf16_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim32_fp16_causal_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim32_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim32_fp16_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim32_fp16_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim64_bf16_causal_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim64_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim64_bf16_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim64_bf16_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim64_fp16_causal_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim64_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim64_fp16_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim64_fp16_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim96_bf16_causal_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim96_bf16_causal_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim96_bf16_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim96_bf16_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim96_fp16_causal_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim96_fp16_causal_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim96_fp16_dropout_sm80.cu
        src/backend/cuda/transformers/flash_bwd_hdim96_fp16_sm80.cu
        src/backend/cuda/GroupedGemmKernels.cu
        src/backend/cuda/IndexingKernels.cu
        src/backend/cuda/MaskedTriangularKernels.cu
        src/backend/cuda/MaskedFillKernels.cu
        src/backend/cuda/MaskedScatterKernels.cu
        src/backend/cuda/GatherScatterKernels.cu
        src/backend/cuda/ScatterReduceKernels.cu
        src/backend/cuda/RepeatKernels.cu
        src/backend/cuda/TensorFactoriesKernels.cu
        src/backend/cuda/UniqueKernels.cu
        src/backend/cuda/NonzeroKernels.cu
        src/backend/cuda/DropoutKernels.cu
        src/backend/cuda/TensorShapeKernels.cu
        src/backend/cuda/CUDAScalarKernels.cu
        src/backend/cuda/DepthwiseConv2dKernels.cu
        src/backend/cuda/DepthwiseConv3dKernels.cu
        src/backend/cuda/ConvolutionMM2dKernels.cu
        src/backend/cuda/NaiveDilatedConvolutionKernels.cu
        src/backend/cuda/NaiveConvolutionTranspose2dKernels.cu
        src/backend/cuda/NaiveConvolutionTranspose3dKernels.cu
        src/backend/cuda/AdaptiveAveragePoolingKernels.cu
        src/backend/cuda/AdaptiveAveragePooling3dKernels.cu
        src/backend/cuda/ShapeOpsKernels.cu
        src/backend/cuda/TensorAdvancedIndexingKernels.cu
        src/backend/cuda/IndexPutKernels.cu
        src/backend/cuda/CountNonzeroKernels.cu
        src/backend/cuda/SortingKernels.cu
        src/backend/cuda/TensorCompareKernels.cu
        src/backend/cuda/SubtractPointwiseKernels.cu
        src/backend/cuda/DividePointwiseKernels.cu
        src/backend/cuda/RemainderPointwiseKernels.cu
        src/backend/cuda/CompareKernels.cu
        src/backend/cuda/BinaryLogicalKernels.cu
        src/backend/cuda/FloatPredicateKernels.cu
        src/backend/cuda/UnarySignKernels.cu
        src/backend/cuda/UnaryScaleKernels.cu
        src/backend/cuda/UnarySpecialKernels.cu
        src/backend/cuda/UnaryLogAddExpKernels.cu
        src/backend/cuda/UnaryCopysignKernels.cu
        src/backend/cuda/UnaryHypotKernels.cu
        src/backend/cuda/UnaryNextafterKernels.cu
        src/backend/cuda/UnaryIntegerPairKernels.cu
        src/backend/cuda/UnaryHeavisideKernels.cu
        src/backend/cuda/SnnKernels.cu
        src/backend/cuda/ClampKernels.cu
        src/backend/cuda/BinaryBitwiseKernels.cu
        src/backend/cuda/BinaryShiftKernels.cu
        src/backend/cuda/BincountKernels.cu
        src/backend/cuda/SearchsortedKernels.cu
        src/backend/cuda/ScanKernels.cu
        src/backend/cuda/ReduceSumKernels.cu
        src/backend/cuda/ReduceNanSumKernels.cu
        src/backend/cuda/ReduceProdKernels.cu
        src/backend/cuda/reduce_sumprod/SumFloatHalf.cu
        src/backend/cuda/reduce_sumprod/SumSignedIntComplex.cu
        src/backend/cuda/reduce_sumprod/SumUnsignedIntBool.cu
        src/backend/cuda/reduce_sumprod/NanSumFloatHalf.cu
        src/backend/cuda/reduce_sumprod/NanSumSignedIntComplex.cu
        src/backend/cuda/reduce_sumprod/NanSumUnsignedIntBool.cu
        src/backend/cuda/reduce_sumprod/ProdFloatHalf.cu
        src/backend/cuda/reduce_sumprod/ProdSignedIntComplex.cu
        src/backend/cuda/reduce_sumprod/ProdUnsignedIntBool.cu
        src/backend/cuda/ReduceMaxValuesKernels.cu
        src/backend/cuda/ReduceMinValuesKernels.cu
        src/backend/cuda/reduce_extrema/MaxFloat.cu
        src/backend/cuda/reduce_extrema/MaxHalf.cu
        src/backend/cuda/reduce_extrema/MaxSignedInt.cu
        src/backend/cuda/reduce_extrema/MaxUnsignedIntBool.cu
        src/backend/cuda/reduce_extrema/MinFloat.cu
        src/backend/cuda/reduce_extrema/MinHalf.cu
        src/backend/cuda/reduce_extrema/MinSignedInt.cu
        src/backend/cuda/reduce_extrema/MinUnsignedIntBool.cu
        src/backend/cuda/ReduceAMinMaxKernels.cu
        src/backend/cuda/ReduceMomentKernels.cu
        src/backend/cuda/reduce_moment/MeanKernels.cu
        src/backend/cuda/reduce_moment/WelfordFloat32.cu
        src/backend/cuda/reduce_moment/WelfordFloat64.cu
        src/backend/cuda/reduce_moment/WelfordFloat16.cu
        src/backend/cuda/reduce_moment/WelfordBFloat16.cu
        src/backend/cuda/ReduceNormKernels.cu
        src/backend/cuda/reduce_norm/NormFloat32.cu
        src/backend/cuda/reduce_norm/NormFloat64.cu
        src/backend/cuda/reduce_norm/NormFloat16.cu
        src/backend/cuda/reduce_norm/NormBFloat16.cu
        src/backend/cuda/ReduceAllKernels.cu
        src/backend/cuda/ReduceAnyKernels.cu
        src/backend/cuda/reduce_logic/AllFloatComplex.cu
        src/backend/cuda/reduce_logic/AllSignedInt.cu
        src/backend/cuda/reduce_logic/AllUnsignedIntBool.cu
        src/backend/cuda/reduce_logic/AnyFloatComplex.cu
        src/backend/cuda/reduce_logic/AnySignedInt.cu
        src/backend/cuda/reduce_logic/AnyUnsignedIntBool.cu
        src/backend/cuda/ReduceArgMaxKernels.cu
        src/backend/cuda/ReduceArgMinKernels.cu
        src/backend/cuda/reduce_arg/ArgMaxFloatHalf.cu
        src/backend/cuda/reduce_arg/ArgMaxSignedInt.cu
        src/backend/cuda/reduce_arg/ArgMaxUnsignedInt.cu
        src/backend/cuda/reduce_arg/ArgMinFloatHalf.cu
        src/backend/cuda/reduce_arg/ArgMinSignedInt.cu
        src/backend/cuda/reduce_arg/ArgMinUnsignedInt.cu
        src/backend/cuda/CumminmaxKernels.cu
        src/backend/cuda/SummaryOpsKernels.cu
        src/backend/cuda/RenormKernels.cu
        src/backend/cuda/RNNKernels.cu
        src/backend/cuda/Blas.cu
        src/backend/cuda/BatchLinearAlgebra.cu
        src/backend/cuda/ComplexFactories.cu
        src/backend/cuda/LossKernels.cu
        src/backend/cuda/SpecialBesselKernels.cu
        src/backend/cuda/SpecialModifiedBesselKernels.cu
        src/backend/cuda/SpecialDistributionKernels.cu
        src/backend/cuda/SpecialGammaKernels.cu
        src/backend/cuda/SpecialChebyshevKernels.cu
        src/backend/cuda/SpecialOrthogonalKernels.cu
        src/backend/cuda/SpecialZetaXlogKernels.cu
        src/backend/cuda/IncompleteGammaKernels.cu
        src/backend/cuda/SpectralKernels.cu
        src/backend/cuda/Spectral2DKernels.cu
        src/backend/cuda/InplaceCompletionKernels.cu
    )
    if(USE_ROCM OR USE_DCU)
        # The wide-tiled fused schedule walks its operands with the
        # asynchronous shared/global copy instruction and derives the shared
        # window address from a generic-address conversion intrinsic, neither
        # of which the HIP/DTK toolchains have; the schedule is compiled out
        # on this lane and the caller routes to the backend-native or fallback
        # path (see AttentionKernels.cu).  The one-file-per-leaf fused schedule
        # targets NVIDIA sm_80+ tensor-core primitives and has no counterpart
        # here.
        list(REMOVE_ITEM TP_CUDA_BACKEND_SOURCES
            src/backend/cuda/transformers/WideTiledAttention.cu
            src/backend/cuda/transformers/FlashFwdDispatch.cpp
            src/backend/cuda/transformers/FlashBwdDispatch.cpp)
        foreach(_tp_src IN LISTS TP_CUDA_BACKEND_SOURCES)
            if(_tp_src MATCHES "^src/backend/cuda/transformers/flash_")
                list(REMOVE_ITEM TP_CUDA_BACKEND_SOURCES ${_tp_src})
            endif()
        endforeach()
        # Compile the hipify-staged translations instead of the originals.
        tp_map_sources(TP_CUDA_BACKEND_SOURCES ${TP_CUDA_BACKEND_SOURCES})
        if(USE_DCU)
            # Split HIP device (.hip) TUs into a dedicated p10_dcu OBJECT target
            # bound to the tp_dcu_device pool so pure C++ TUs in p10 compile
            # unthrottled with C++20 STL precompiled headers and link via ld.lld.
            set(TP_DCU_DEVICE_SOURCES "")
            set(TP_DCU_HOST_SOURCES "")
            foreach(_tp_src IN LISTS TP_CUDA_BACKEND_SOURCES)
                if(_tp_src MATCHES "\\.hip$")
                    list(APPEND TP_DCU_DEVICE_SOURCES "${_tp_src}")
                else()
                    list(APPEND TP_DCU_HOST_SOURCES "${_tp_src}")
                endif()
            endforeach()
            list(APPEND P10_SOURCES ${TP_DCU_HOST_SOURCES})
        else()
            list(APPEND P10_SOURCES ${TP_CUDA_BACKEND_SOURCES})
        endif()
        list(APPEND P10_SOURCES
            "${TP_HIP_STAGING}/p10/src/backend/hip/NCCLContext.cpp")
        # The staged tree also carries translated copies of every shared
        # source; swap the ones whose original TU touches GPU APIs.
        # ProfilerCupti is dropped; the stub keeps its symbols as no-ops
        # (the GPU collector is not available in HIP builds).
        set(TP_P10_SHARED_GPU_SOURCES
            src/Allocator.cpp
            src/ProfilerGpu.cpp
            src/backend/cpu/CopyKernels.cpp
        )
        tp_map_sources(TP_P10_SHARED_GPU_SOURCES ${TP_P10_SHARED_GPU_SOURCES})
        list(REMOVE_ITEM P10_SOURCES
            src/Allocator.cpp
            src/ProfilerGpu.cpp
            src/backend/cpu/CopyKernels.cpp
            src/ProfilerCupti.cpp)
        list(APPEND P10_SOURCES ${TP_P10_SHARED_GPU_SOURCES}
            src/ProfilerCuptiStub.cpp)
    elseif(USE_METAX)
        list(APPEND TP_CUDA_BACKEND_SOURCES src/backend/cuda/NCCLContext.cpp)
        # Sources written against NVIDIA-specific instructions have no
        # counterpart on this architecture: the CUDA CUTLASS grouped-GEMM
        # kernels and the CuTe/wide-tiled attention schedules draw on
        # NVIDIA-only PTX and 32-thread warp assumptions.  QuantGemmKernels.cu
        # stays in the build (its NVIDIA PTX tinygemm sections are guarded with
        # !defined(USE_METAX), preserving the 64-wave GEMV and quantize paths).
        list(REMOVE_ITEM TP_CUDA_BACKEND_SOURCES
            src/backend/cuda/GroupedGemmKernels.cu
            src/backend/cuda/transformers/AttentionKernels.cu
            src/backend/cuda/transformers/AttentionGemmKernels.cu
            src/backend/cuda/transformers/WideTiledAttention.cu
            src/backend/cuda/transformers/FlashFwdDispatch.cpp
            src/backend/cuda/transformers/FlashBwdDispatch.cpp)
        foreach(_tp_src IN LISTS TP_CUDA_BACKEND_SOURCES)
            if(_tp_src MATCHES "^src/backend/cuda/transformers/flash_")
                list(REMOVE_ITEM TP_CUDA_BACKEND_SOURCES ${_tp_src})
            endif()
        endforeach()
        # Device translation units go through mxcc; the host-compiled ones
        # stay in the source list.  The include set matches what a manual
        # mxcc invocation needs (see cmake/LoadMACA.cmake).
        set(TP_METAX_CU_INCLUDES
            ${TP_MACA_INCLUDE_DIRS}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cuda
            ${CMAKE_SOURCE_DIR}/tpx/include
            ${GEN_BASE_DIR})
        # The CUDA-JIT pair is host-side code, but its header reaches the
        # device vector-type definitions, which the SDK exposes to its own
        # compiler alone; both files therefore go through mxcc as well.  They
        # need no template-library directory, so they take the narrower host
        # include set (a template library ships headers named like system
        # ones; see LoadMACA.cmake).
        set(TP_METAX_CU_CPP
            src/backend/cuda/JitUtils.cpp
            src/backend/cuda/Jiterator.cpp)
        set(TP_METAX_CU_HOST_INCLUDES
            ${TP_MACA_HOST_INCLUDE_DIRS}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cuda
            ${CMAKE_SOURCE_DIR}/tpx/include
            ${GEN_BASE_DIR})
        set(TP_METAX_CU_OBJECTS "")
        foreach(_tp_src IN LISTS TP_CUDA_BACKEND_SOURCES)
            if(_tp_src MATCHES "\\.cu$")
                tp_maca_compile_object(_tp_obj "${_tp_src}" DEVICE
                                       ${TP_METAX_CU_INCLUDES})
                list(APPEND TP_METAX_CU_OBJECTS "${_tp_obj}")
            elseif(_tp_src IN_LIST TP_METAX_CU_CPP)
                tp_maca_compile_object(_tp_obj "${_tp_src}" HOST
                                       ${TP_METAX_CU_HOST_INCLUDES})
                list(APPEND TP_METAX_CU_OBJECTS "${_tp_obj}")
            else()
                list(APPEND P10_SOURCES "${_tp_src}")
            endif()
        endforeach()
        # Attach custom device objects to a dedicated target and pass them at
        # link time so host .cpp compilation in p10 is not serialized behind
        # cmake_object_order_depends_target_p10 waiting on all device .cu rules.
        add_custom_target(p10_metax_objects DEPENDS ${TP_METAX_CU_OBJECTS})
        # Native grouped GEMM via hctlassEx/mctlassEx when shipped by the SDK;
        # otherwise fall back to the per-group BLAS stub.
        if(TP_MACA_HAS_TLASS_EX)
            list(APPEND P10_SOURCES src/backend/cuda/GroupedGemmMetax.cpp)
        else()
            list(APPEND P10_SOURCES src/backend/cuda/GroupedGemmFallback.cpp)
        endif()
        # Native FlashAttention v2 via libhcFlashAttn/libmcFlashAttn when
        # shipped by the SDK; otherwise fall back to the composed math path.
        if(TP_MACA_HAS_FLASH_ATTN)
            list(APPEND P10_SOURCES src/backend/cuda/transformers/SdpaMetax.cpp)
        else()
            list(APPEND P10_SOURCES src/backend/cuda/transformers/SdpaComposed.cpp)
        endif()
    elseif(USE_COREX)
        list(APPEND TP_CUDA_BACKEND_SOURCES src/backend/cuda/NCCLContext.cpp)
        # NVIDIA-only instructions have no counterpart on the ivcore ISA:
        # the quantized GEMM kernels carry inline PTX (mma.sync, lop3,
        # cp.async), and the flash/wide-tiled attention schedules draw on the
        # same tensor-core surface.  Their operators fall back to the generic
        # paths, which is the same envelope the MACA lane uses.
        #
        # The cuDNN sources stay: CoreX ships a v7-compatible cudnn.h and
        # libcudnn.so.7, and TP_HAS_CUDNN_FRONTEND is not set, so the graph
        # plans compile out and the descriptor path registers instead.
        list(REMOVE_ITEM TP_CUDA_BACKEND_SOURCES
            src/backend/cuda/QuantGemmKernels.cu
            src/backend/cuda/GroupedGemmKernels.cu
            src/backend/cuda/transformers/AttentionKernels.cu
            src/backend/cuda/transformers/AttentionGemmKernels.cu
            src/backend/cuda/transformers/WideTiledAttention.cu
            src/backend/cuda/transformers/FlashFwdDispatch.cpp
            src/backend/cuda/transformers/FlashBwdDispatch.cpp)
        foreach(_tp_src IN LISTS TP_CUDA_BACKEND_SOURCES)
            if(_tp_src MATCHES "^src/backend/cuda/transformers/flash_")
                list(REMOVE_ITEM TP_CUDA_BACKEND_SOURCES ${_tp_src})
            endif()
        endforeach()
        # Device translation units go through the CoreX clang++; the
        # host-compiled ones stay in the source list.  The include set
        # matches what a manual invocation needs (see cmake/LoadCOREX.cmake).
        set(TP_COREX_CU_INCLUDES
            ${TP_COREX_INCLUDE_DIRS}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cuda
            ${CMAKE_SOURCE_DIR}/tpx/include
            ${GEN_BASE_DIR})
        # The runtime-compilation pair is host-side code, but its header
        # reaches the device vector-type definitions exposed by the SDK.
        # Compile both through the CoreX driver in host mode so the include
        # set matches the device translation units.
        set(TP_COREX_CU_CPP
            src/backend/cuda/JitUtils.cpp
            src/backend/cuda/Jiterator.cpp)
        set(TP_COREX_CU_HOST_INCLUDES
            ${TP_COREX_HOST_INCLUDE_DIRS}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cuda
            ${CMAKE_SOURCE_DIR}/tpx/include
            ${GEN_BASE_DIR})
        set(TP_COREX_CU_OBJECTS "")
        foreach(_tp_src IN LISTS TP_CUDA_BACKEND_SOURCES)
            if(_tp_src MATCHES "\\.cu$")
                tp_corex_compile_object(_tp_obj "${_tp_src}" DEVICE
                                        ${TP_COREX_CU_INCLUDES})
                list(APPEND TP_COREX_CU_OBJECTS "${_tp_obj}")
            elseif(_tp_src IN_LIST TP_COREX_CU_CPP)
                tp_corex_compile_object(_tp_obj "${_tp_src}" HOST
                                        ${TP_COREX_CU_HOST_INCLUDES})
                list(APPEND TP_COREX_CU_OBJECTS "${_tp_obj}")
            else()
                list(APPEND P10_SOURCES "${_tp_src}")
            endif()
        endforeach()
        list(APPEND P10_SOURCES ${TP_COREX_CU_OBJECTS})
        list(APPEND P10_SOURCES src/backend/cuda/GroupedGemmFallback.cpp)
        if(TP_COREX_HAS_IXATTNBKD)
            list(APPEND P10_SOURCES src/backend/cuda/transformers/SdpaCorex.cpp)
        else()
            list(APPEND P10_SOURCES src/backend/cuda/transformers/SdpaComposed.cpp)
        endif()
    else()
        list(APPEND TP_CUDA_BACKEND_SOURCES src/backend/cuda/NCCLContext.cpp)
        # Keep the one-file-per-leaf fused attention schedule in its own
        # object target to bound compiler memory usage independently.
        # The leaves are the heaviest compiler-memory consumers (a single
        # sm80-schedule TU peaks around 4 GiB), so the target gets a
        # dedicated Ninja job pool while every other TU can still use the
        # host's full parallelism.  Multi-architecture wheels compile the
        # sm80 leaves with TP_CUDA_FLASH_ARCH_FLAGS (default 8.0;9.0+PTX)
        # while all other CUDA kernels keep the full TP_CUDA_ARCH_FLAGS.
        set(TP_CUDA_FLASH_SOURCES "")
        foreach(_tp_src IN LISTS TP_CUDA_BACKEND_SOURCES)
            if(_tp_src MATCHES "^src/backend/cuda/transformers/flash_.*\\.cu$")
                list(APPEND TP_CUDA_FLASH_SOURCES "${_tp_src}")
            endif()
        endforeach()
        if(TP_CUDA_FLASH_SOURCES)
            list(REMOVE_ITEM TP_CUDA_BACKEND_SOURCES ${TP_CUDA_FLASH_SOURCES})
        endif()
        set(TP_CUDA_DEVICE_SOURCES "")
        set(TP_CUDA_HOST_SOURCES "")
        foreach(_tp_src IN LISTS TP_CUDA_BACKEND_SOURCES)
            if(_tp_src MATCHES "\\.cu$")
                set_source_files_properties("${_tp_src}" PROPERTIES
                    COMPILE_OPTIONS "${TP_CUDA_ARCH_FLAGS}")
                list(APPEND TP_CUDA_DEVICE_SOURCES "${_tp_src}")
            else()
                list(APPEND TP_CUDA_HOST_SOURCES "${_tp_src}")
            endif()
        endforeach()
        set(_tp_flash_arch_flags "${TP_CUDA_FLASH_ARCH_FLAGS}")
        if(NOT _tp_flash_arch_flags)
            set(_tp_flash_arch_flags "${TP_CUDA_ARCH_FLAGS}")
        endif()
        foreach(_tp_src IN LISTS TP_CUDA_FLASH_SOURCES)
            if(_tp_src MATCHES "\\.cu$")
                set_source_files_properties("${_tp_src}" PROPERTIES
                    COMPILE_OPTIONS "${_tp_flash_arch_flags}")
            endif()
        endforeach()
        if(NOT MSVC)
            # Keep host C++ files inside p10 (unthrottled CPU pool) while .cu
            # device sources build in the dedicated p10_cuda OBJECT target
            # bound to the cuda_compile pool.
            list(APPEND P10_SOURCES ${TP_CUDA_HOST_SOURCES})
        endif()
    endif()
endif()
if(USE_MPS)
    # MPS backend: device/allocator/stream infrastructure plus the factory,
    # copy, arithmetic, elementwise and reduction kernels.  The sources are
    # Objective-C++ and follow manual reference counting.
    set(TP_MPS_BACKEND_SOURCES
        src/ProfilerMps.mm
        src/backend/mps/MPSDevice.mm
        src/backend/mps/MPSAllocator.mm
        src/backend/mps/MPSStream.mm
        src/backend/mps/MPSEvent.mm
        src/backend/mps/MPSCapture.mm
        src/backend/mps/MPSGraphCapture.mm
        src/backend/mps/MPSShaderCompiler.mm
        src/backend/mps/MPSRuntime.mm
        src/backend/mps/OperationUtils.mm
        src/backend/mps/MetalShaderLibrary.mm
        src/backend/mps/FactoryKernels.mm
        src/backend/mps/CopyKernels.mm
        src/backend/mps/ArithmeticKernels.mm
        src/backend/mps/AmpKernels.mm
        src/backend/mps/ElementwiseKernels.mm
        src/backend/mps/ReductionKernels.mm
        src/backend/mps/ShapeKernels.mm
        src/backend/mps/BlasKernels.mm
        src/backend/mps/FFTKernels.mm
        src/backend/mps/LinalgKernels.mm
        src/backend/mps/MiscKernels.mm
        src/backend/mps/ViewKernels.mm
        src/backend/mps/PoolingKernels.mm
        src/backend/mps/NormalizationKernels.mm
        src/backend/mps/IndexingKernels.mm
        src/backend/mps/ConvolutionKernels.mm
        src/backend/mps/ScanSortKernels.mm
        src/backend/mps/BucketizationKernels.mm
        src/backend/mps/TriangularOpsKernels.mm
        src/backend/mps/DropoutKernels.mm
        src/backend/mps/PadKernels.mm
        src/backend/mps/LossKernels.mm
        src/backend/mps/QuantizedKernels.mm
        src/backend/mps/SparseKernels.mm
        src/backend/mps/RMSNormKernels.mm
        src/backend/mps/EmbeddingKernels.mm
        src/backend/mps/EmbeddingBagKernels.mm
        src/backend/mps/FusedOptimizerKernels.mm
        src/backend/mps/ForeachKernels.mm
        src/backend/mps/ShapeExpandKernels.mm
        src/backend/mps/TopKSamplingKernels.mm
        src/backend/mps/AttentionKernels.mm
    )
    # Objective-C++ MPS sources are built in a dedicated p10_mps OBJECT target
    # below so pure-C++ p10 TUs keep a clean C++20 PCH while p10_mps gets its
    # own Metal/MPSGraph Objective-C++ PCH (and optional unity build).

    # Compile the Metal shader sources (.metal) in parallel into dual-standard
    # sidecar libraries placed beside libp10.dylib so .metal-only edits rebuild
    # in <2s without recompiling C++ or relinking libp10:
    #   - `mps_shaders.metallib`: ALL `.metal` shaders compiled at base Metal
    #     3.2 (deployment target 15.0) so M1-M4 / macOS 15 always have every
    #     base kernel without ever touching Metal 4.0 AIR.
    #   - `mps_shaders_m4.metallib` (when TP_MPS_HAS_METAL4=ON): the 4
    #     cooperative/MPP shaders (`CooperativeOps`, `FusedOptimizer`,
    #     `PrefillAttention`, `Quantized`) compiled at `-std=metal4.0`
    #     (deployment target 26.0) and loaded as an overlay only when live
    #     runtime `supportsMetal4()` is true.
    # When Xcode's offline `xcrun metal` / `xcrun metallib` toolchain is not
    # installed (CommandLineTools-only macOS hosts), automatically stage a
    # flattened runtime shader source bundle (`mps_shaders_src/`) beside
    # libp10.dylib that MetalShaderLibrary compiles via Metal's runtime
    # compiler (with macOS AIR caching + persistent MTL4Archive PSO caching).
    # Opt-in TP_MPS_EMBED_METALLIB=ON preserves the legacy embedded byte-array
    # header mode when the offline Metal toolchain is present.
    if(APPLE)
        option(TP_MPS_EMBED_METALLIB
            "Embed compiled Metal shaders as a C++ byte array in libp10 instead of loading sidecar mps_shaders.metallib"
            OFF)
        option(TP_MPS_UNITY_BUILD
            "Enable Unity build for p10_mps Objective-C++ translation units"
            OFF)
        set(TP_MPS_METAL_DEPLOYMENT_TARGET "15.0" CACHE STRING
            "macOS deployment target used for base Metal 3.2 offline shader compilation")
        set(TP_MPS_METAL4_DEPLOYMENT_TARGET "26.0" CACHE STRING
            "macOS deployment target used for Metal 4.0 overlay offline shader compilation")
        set(MPS_SHADER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/backend/mps/kernels)
        set(MPS_SHADER_GEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
        set(MPS_AIR_DIR ${CMAKE_CURRENT_BINARY_DIR}/mps_air)
        file(MAKE_DIRECTORY "${MPS_AIR_DIR}")
        set(MPS_COOP_METAL_STEMS
            CooperativeOps
            FusedOptimizer
            PrefillAttention
            Quantized)

        # Probe whether Xcode's offline `xcrun metal` and `xcrun metallib`
        # tools exist, and probe Metal language standards once per build dir.
        if(NOT CMAKE_CROSSCOMPILING)
            if(NOT DEFINED TP_MPS_HAS_METAL_TOOLCHAIN)
                execute_process(
                    COMMAND xcrun --find metal
                    RESULT_VARIABLE _mps_find_metal_res
                    OUTPUT_QUIET ERROR_QUIET)
                execute_process(
                    COMMAND xcrun --find metallib
                    RESULT_VARIABLE _mps_find_metallib_res
                    OUTPUT_QUIET ERROR_QUIET)
                if(_mps_find_metal_res EQUAL 0 AND _mps_find_metallib_res EQUAL 0)
                    set(TP_MPS_HAS_METAL_TOOLCHAIN TRUE CACHE BOOL "Offline xcrun metal/metallib toolchain available")
                else()
                    set(TP_MPS_HAS_METAL_TOOLCHAIN FALSE CACHE BOOL "Offline xcrun metal/metallib toolchain available")
                endif()
            endif()

            if(TP_MPS_HAS_METAL_TOOLCHAIN)
                set(_mps_metal_probe ${CMAKE_CURRENT_BINARY_DIR}/metal_probe.metal)
                set(_mps_metal_probe_air ${CMAKE_CURRENT_BINARY_DIR}/metal_probe.air)
                if(NOT DEFINED TP_MPS_HAS_METAL4)
                    file(WRITE ${_mps_metal_probe} "kernel void metal_std_probe() {}\n")
                    execute_process(
                        COMMAND ${CMAKE_COMMAND} -E env
                                MACOSX_DEPLOYMENT_TARGET=${TP_MPS_METAL4_DEPLOYMENT_TARGET}
                                xcrun metal -std=metal4.0 -c ${_mps_metal_probe}
                                -o ${_mps_metal_probe_air}
                        RESULT_VARIABLE _mps_metal4_result
                        OUTPUT_QUIET ERROR_QUIET)
                    if(_mps_metal4_result EQUAL 0)
                        set(TP_MPS_HAS_METAL4 TRUE CACHE BOOL "Metal toolchain supports -std=metal4.0")
                    else()
                        set(TP_MPS_HAS_METAL4 FALSE CACHE BOOL "Metal toolchain supports -std=metal4.0")
                    endif()
                endif()
                if(NOT DEFINED TP_MPS_HAS_METAL32)
                    file(WRITE ${_mps_metal_probe} "kernel void metal_std_probe() {}\n")
                    execute_process(
                        COMMAND ${CMAKE_COMMAND} -E env
                                MACOSX_DEPLOYMENT_TARGET=${TP_MPS_METAL_DEPLOYMENT_TARGET}
                                xcrun metal -std=metal3.2 -c ${_mps_metal_probe}
                                -o ${_mps_metal_probe_air}
                        RESULT_VARIABLE _mps_metal32_result
                        OUTPUT_QUIET ERROR_QUIET)
                    if(_mps_metal32_result EQUAL 0)
                        set(TP_MPS_HAS_METAL32 TRUE CACHE BOOL "Metal toolchain supports -std=metal3.2")
                    else()
                        set(TP_MPS_HAS_METAL32 FALSE CACHE BOOL "Metal toolchain supports -std=metal3.2")
                    endif()
                endif()
                if(NOT DEFINED TP_MPS_METAL_HAS_DEPFILE)
                    file(WRITE ${_mps_metal_probe} "kernel void metal_std_probe() {}\n")
                    set(_mps_metal_probe_d ${CMAKE_CURRENT_BINARY_DIR}/metal_probe.air.d)
                    execute_process(
                        COMMAND xcrun metal -std=metal3.1 -MMD -MF ${_mps_metal_probe_d}
                                -c ${_mps_metal_probe} -o ${_mps_metal_probe_air}
                        RESULT_VARIABLE _mps_depfile_result
                        OUTPUT_QUIET ERROR_QUIET)
                    if(_mps_depfile_result EQUAL 0 AND EXISTS "${_mps_metal_probe_d}")
                        set(TP_MPS_METAL_HAS_DEPFILE TRUE CACHE BOOL "xcrun metal supports -MMD -MF depfiles")
                    else()
                        set(TP_MPS_METAL_HAS_DEPFILE FALSE CACHE BOOL "xcrun metal supports -MMD -MF depfiles")
                    endif()
                endif()
            else()
                # Runtime-compiled shader bundle path: probe Metal SDK headers
                # for MTLLanguageVersion4_0 / MTLLanguageVersion3_2 support.
                set(_mps_sdk_path "${CMAKE_OSX_SYSROOT}")
                if(NOT _mps_sdk_path OR NOT EXISTS "${_mps_sdk_path}/System/Library/Frameworks/Metal.framework/Headers/MTLLibrary.h")
                    execute_process(
                        COMMAND xcrun --show-sdk-path
                        OUTPUT_VARIABLE _mps_sdk_path
                        OUTPUT_STRIP_TRAILING_WHITESPACE
                        ERROR_QUIET)
                endif()
                set(_mps_mtl_lib_hdr "${_mps_sdk_path}/System/Library/Frameworks/Metal.framework/Headers/MTLLibrary.h")
                set(_mps_mtl_lib_txt "")
                if(EXISTS "${_mps_mtl_lib_hdr}")
                    file(READ "${_mps_mtl_lib_hdr}" _mps_mtl_lib_txt)
                endif()
                if(NOT DEFINED TP_MPS_HAS_METAL4)
                    if(_mps_mtl_lib_txt MATCHES "MTLLanguageVersion4_0")
                        set(TP_MPS_HAS_METAL4 TRUE CACHE BOOL "Metal SDK supports MTLLanguageVersion4_0")
                    else()
                        set(TP_MPS_HAS_METAL4 FALSE CACHE BOOL "Metal SDK supports MTLLanguageVersion4_0")
                    endif()
                endif()
                if(NOT DEFINED TP_MPS_HAS_METAL32)
                    if(_mps_mtl_lib_txt MATCHES "MTLLanguageVersion3_2")
                        set(TP_MPS_HAS_METAL32 TRUE CACHE BOOL "Metal SDK supports MTLLanguageVersion3_2")
                    else()
                        set(TP_MPS_HAS_METAL32 FALSE CACHE BOOL "Metal SDK supports MTLLanguageVersion3_2")
                    endif()
                endif()
            endif()
        endif()

        if(TP_MPS_HAS_METAL32)
            set(_mps_base_metal_std_default metal3.2)
        else()
            set(_mps_base_metal_std_default metal3.1)
        endif()
        set(TP_MPS_METAL_STD "${_mps_base_metal_std_default}" CACHE STRING
            "Metal language standard for base MPS compute shaders (e.g. metal3.2, metal4.0)")
        if(TP_MPS_HAS_METAL4)
            set(MPS_COOP_METAL_STD metal4.0)
        else()
            set(MPS_COOP_METAL_STD ${TP_MPS_METAL_STD})
        endif()

        file(GLOB MPS_METAL_SOURCES CONFIGURE_DEPENDS
             "${MPS_SHADER_DIR}/*.metal")
        file(GLOB MPS_METAL_HEADERS CONFIGURE_DEPENDS
             "${MPS_SHADER_DIR}/*.h")

        if(NOT DEFINED TP_PACKAGE_DIR)
            set(TP_PACKAGE_DIR "${CMAKE_SOURCE_DIR}/tensorplay")
        endif()

        if(TP_MPS_HAS_METAL_TOOLCHAIN)
            set(_mps_base_env_prefix "")
            if(TP_MPS_METAL_STD STREQUAL "metal3.2")
                set(_mps_base_env_prefix
                    ${CMAKE_COMMAND} -E env
                    MACOSX_DEPLOYMENT_TARGET=${TP_MPS_METAL_DEPLOYMENT_TARGET})
            elseif(TP_MPS_METAL_STD MATCHES "^metal4\\.")
                set(_mps_base_env_prefix
                    ${CMAKE_COMMAND} -E env
                    MACOSX_DEPLOYMENT_TARGET=${TP_MPS_METAL4_DEPLOYMENT_TARGET})
            endif()

            if(TP_MPS_HAS_METAL4 AND NOT TP_MPS_METAL_STD MATCHES "^metal4\\.")
                message(STATUS "MPS Metal shaders (offline dual-standard): base=${TP_MPS_METAL_STD} (mps_shaders.metallib), overlay=${MPS_COOP_METAL_STD} (mps_shaders_m4.metallib)")
            else()
                message(STATUS "MPS Metal shaders (offline): base=${TP_MPS_METAL_STD} (mps_shaders.metallib)")
            endif()

            set(MPS_AIR_OBJECTS "")
            set(_mps_use_depfile FALSE)
            if(TP_MPS_METAL_HAS_DEPFILE AND CMAKE_GENERATOR MATCHES "Ninja")
                set(_mps_use_depfile TRUE)
                if(POLICY CMP0116)
                    # Ninja transforms depfile paths relative to CMAKE_CURRENT_BINARY_DIR.
                    cmake_policy(SET CMP0116 NEW)
                endif()
            endif()
            # Compile ALL Metal shaders at the base standard (${TP_MPS_METAL_STD})
            # into mps_shaders.metallib so M1-M4 / macOS 15 always have every
            # base kernel (including Metal 3.2 paths of the 4 cooperative files).
            foreach(metal_src ${MPS_METAL_SOURCES})
                get_filename_component(metal_stem ${metal_src} NAME_WE)
                set(air_obj "${MPS_AIR_DIR}/${metal_stem}.air")
                if(_mps_use_depfile)
                    set(air_dep "${MPS_AIR_DIR}/${metal_stem}.air.d")
                    set(air_obj_rel "mps_air/${metal_stem}.air")
                    add_custom_command(
                        OUTPUT "${air_obj}"
                        COMMAND ${_mps_base_env_prefix} xcrun metal -std=${TP_MPS_METAL_STD} -O2
                                -MMD -MF "${air_dep}" -MT "${air_obj_rel}"
                                -c "${metal_src}"
                                -I "${MPS_SHADER_DIR}"
                                -o "${air_obj_rel}"
                        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
                        DEPENDS "${metal_src}"
                        DEPFILE "${air_dep}"
                        COMMENT "Compiling Metal shader ${metal_stem}.metal (${TP_MPS_METAL_STD})"
                        VERBATIM)
                else()
                    add_custom_command(
                        OUTPUT "${air_obj}"
                        COMMAND ${_mps_base_env_prefix} xcrun metal -std=${TP_MPS_METAL_STD} -O2
                                -c "${metal_src}"
                                -I "${MPS_SHADER_DIR}"
                                -o "${air_obj}"
                        DEPENDS "${metal_src}" ${MPS_METAL_HEADERS}
                        COMMENT "Compiling Metal shader ${metal_stem}.metal (${TP_MPS_METAL_STD})"
                        VERBATIM)
                endif()
                list(APPEND MPS_AIR_OBJECTS "${air_obj}")
            endforeach()

            set(MPS_METALLIB "${TP_PACKAGE_DIR}/lib/mps_shaders.metallib")
            add_custom_command(
                OUTPUT "${MPS_METALLIB}"
                COMMAND ${CMAKE_COMMAND} -E make_directory "${TP_PACKAGE_DIR}/lib"
                COMMAND ${_mps_base_env_prefix} xcrun metallib -o "${MPS_METALLIB}" ${MPS_AIR_OBJECTS}
                DEPENDS ${MPS_AIR_OBJECTS}
                COMMENT "Linking Metal shader library (mps_shaders.metallib, ${TP_MPS_METAL_STD})"
                VERBATIM)
            install(FILES "${MPS_METALLIB}" DESTINATION tensorplay/lib)

            set(_mps_shader_targets "${MPS_METALLIB}")

            # When Metal 4.0 offline compilation is available, additionally build
            # a separate mps_shaders_m4.metallib overlay containing the 4
            # cooperative/MPP shaders compiled at -std=metal4.0 (target 26.0).
            if(TP_MPS_HAS_METAL4 AND NOT TP_MPS_METAL_STD MATCHES "^metal4\\.")
                set(MPS_AIR_M4_DIR ${CMAKE_CURRENT_BINARY_DIR}/mps_air_m4)
                file(MAKE_DIRECTORY "${MPS_AIR_M4_DIR}")
                set(MPS_AIR_M4_OBJECTS "")
                foreach(metal_src ${MPS_METAL_SOURCES})
                    get_filename_component(metal_stem ${metal_src} NAME_WE)
                    if(metal_stem IN_LIST MPS_COOP_METAL_STEMS)
                        set(air_m4_obj "${MPS_AIR_M4_DIR}/${metal_stem}.air")
                        if(_mps_use_depfile)
                            set(air_m4_dep "${MPS_AIR_M4_DIR}/${metal_stem}.air.d")
                            set(air_m4_obj_rel "mps_air_m4/${metal_stem}.air")
                            add_custom_command(
                                OUTPUT "${air_m4_obj}"
                                COMMAND ${CMAKE_COMMAND} -E env
                                        MACOSX_DEPLOYMENT_TARGET=${TP_MPS_METAL4_DEPLOYMENT_TARGET}
                                        xcrun metal -std=${MPS_COOP_METAL_STD} -O2
                                        -MMD -MF "${air_m4_dep}" -MT "${air_m4_obj_rel}"
                                        -c "${metal_src}"
                                        -I "${MPS_SHADER_DIR}"
                                        -o "${air_m4_obj_rel}"
                                WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
                                DEPENDS "${metal_src}"
                                DEPFILE "${air_m4_dep}"
                                COMMENT "Compiling Metal 4 overlay shader ${metal_stem}.metal (${MPS_COOP_METAL_STD})"
                                VERBATIM)
                        else()
                            add_custom_command(
                                OUTPUT "${air_m4_obj}"
                                COMMAND ${CMAKE_COMMAND} -E env
                                        MACOSX_DEPLOYMENT_TARGET=${TP_MPS_METAL4_DEPLOYMENT_TARGET}
                                        xcrun metal -std=${MPS_COOP_METAL_STD} -O2
                                        -c "${metal_src}"
                                        -I "${MPS_SHADER_DIR}"
                                        -o "${air_m4_obj}"
                                DEPENDS "${metal_src}" ${MPS_METAL_HEADERS}
                                COMMENT "Compiling Metal 4 overlay shader ${metal_stem}.metal (${MPS_COOP_METAL_STD})"
                                VERBATIM)
                        endif()
                        list(APPEND MPS_AIR_M4_OBJECTS "${air_m4_obj}")
                    endif()
                endforeach()

                if(MPS_AIR_M4_OBJECTS)
                    set(MPS_METALLIB_M4 "${TP_PACKAGE_DIR}/lib/mps_shaders_m4.metallib")
                    add_custom_command(
                        OUTPUT "${MPS_METALLIB_M4}"
                        COMMAND ${CMAKE_COMMAND} -E make_directory "${TP_PACKAGE_DIR}/lib"
                        COMMAND ${CMAKE_COMMAND} -E env
                                MACOSX_DEPLOYMENT_TARGET=${TP_MPS_METAL4_DEPLOYMENT_TARGET}
                                xcrun metallib -o "${MPS_METALLIB_M4}" ${MPS_AIR_M4_OBJECTS}
                        DEPENDS ${MPS_AIR_M4_OBJECTS}
                        COMMENT "Linking Metal 4 overlay shader library (mps_shaders_m4.metallib, ${MPS_COOP_METAL_STD})"
                        VERBATIM)
                    install(FILES "${MPS_METALLIB_M4}" DESTINATION tensorplay/lib)
                    list(APPEND _mps_shader_targets "${MPS_METALLIB_M4}")
                endif()
            endif()

            if(TP_MPS_EMBED_METALLIB)
                set(MPS_SHADER_HDR ${MPS_SHADER_GEN_DIR}/mps/Quantized_metallib.h)
                add_custom_command(
                    OUTPUT ${MPS_SHADER_HDR}
                    COMMAND ${CMAKE_COMMAND} -E make_directory "${MPS_SHADER_GEN_DIR}/mps"
                    COMMAND ${Python_EXECUTABLE}
                            ${CMAKE_CURRENT_SOURCE_DIR}/../tools/write_metallib_headers.py
                            "${MPS_METALLIB}" "${MPS_SHADER_HDR}"
                    DEPENDS "${MPS_METALLIB}"
                            ${CMAKE_CURRENT_SOURCE_DIR}/../tools/write_metallib_headers.py
                    COMMENT "Generating embedded metallib header"
                    VERBATIM)
                list(APPEND _mps_shader_targets "${MPS_SHADER_HDR}")
                if(DEFINED MPS_METALLIB_M4)
                    set(MPS_SHADER_M4_HDR ${MPS_SHADER_GEN_DIR}/mps/Metal4_metallib.h)
                    add_custom_command(
                        OUTPUT ${MPS_SHADER_M4_HDR}
                        COMMAND ${CMAKE_COMMAND} -E make_directory "${MPS_SHADER_GEN_DIR}/mps"
                        COMMAND ${Python_EXECUTABLE} -c
                                "import pathlib, sys; data = pathlib.Path(sys.argv[1]).read_bytes(); lines = ['#pragma once', 'namespace tensorplay {', 'namespace mps {', 'static const unsigned char kMetal4Metallib[] = {'] + ['  ' + ', '.join(f'0x{b:02x}' for b in data[i:i+16]) + ',' for i in range(0, len(data), 16)] + ['};', 'static const unsigned long kMetal4MetallibSize = sizeof(kMetal4Metallib);', '} // namespace mps', '} // namespace tensorplay', '']; pathlib.Path(sys.argv[2]).write_text('\\n'.join(lines), encoding='utf-8')"
                                "${MPS_METALLIB_M4}" "${MPS_SHADER_M4_HDR}"
                        DEPENDS "${MPS_METALLIB_M4}"
                        COMMENT "Generating embedded Metal 4 overlay metallib header"
                        VERBATIM)
                    list(APPEND _mps_shader_targets "${MPS_SHADER_M4_HDR}")
                endif()
            endif()
            add_custom_target(mps_shaders ALL DEPENDS ${_mps_shader_targets})
        else()
            if(TP_MPS_HAS_METAL4)
                message(STATUS "MPS Metal shaders (runtime bundle): base=${TP_MPS_METAL_STD}, cooperative=${MPS_COOP_METAL_STD}")
            else()
                message(STATUS "MPS Metal shaders (runtime bundle): base=${TP_MPS_METAL_STD}")
            endif()
            if(TP_MPS_EMBED_METALLIB)
                message(WARNING "TP_MPS_EMBED_METALLIB=ON requires offline xcrun metal/metallib; falling back to runtime shader source bundle (mps_shaders_src/)")
                set(TP_MPS_EMBED_METALLIB OFF)
            endif()
            message(STATUS "MPS offline metal/metallib not found; staging runtime shader source bundle (mps_shaders_src/)")
            set(MPS_SHADER_BUNDLE_DIR "${TP_PACKAGE_DIR}/lib/mps_shaders_src")
            set(MPS_SHADER_MANIFEST "${MPS_SHADER_BUNDLE_DIR}/manifest.txt")
            set(_mps_stage_script "${CMAKE_CURRENT_SOURCE_DIR}/../tools/stage_mps_shaders.py")
            add_custom_command(
                OUTPUT "${MPS_SHADER_MANIFEST}"
                COMMAND ${CMAKE_COMMAND} -E make_directory "${MPS_SHADER_BUNDLE_DIR}"
                COMMAND ${Python_EXECUTABLE} "${_mps_stage_script}"
                        --src-dir "${MPS_SHADER_DIR}"
                        --out-dir "${MPS_SHADER_BUNDLE_DIR}"
                        --base-std "${TP_MPS_METAL_STD}"
                        --coop-std "${MPS_COOP_METAL_STD}"
                DEPENDS ${MPS_METAL_SOURCES} ${MPS_METAL_HEADERS} "${_mps_stage_script}"
                COMMENT "Staging Metal shader source bundle (mps_shaders_src)"
                VERBATIM)
            install(DIRECTORY "${MPS_SHADER_BUNDLE_DIR}" DESTINATION tensorplay/lib)
            add_custom_target(mps_shaders ALL DEPENDS "${MPS_SHADER_MANIFEST}")
        endif()
    endif()
endif()
if(USE_VULKAN)
    # Vulkan backend: api layer, ops and the generated SPIR-V registry.
    # The shader registry is produced at build time from the GLSL sources by
    # tools/gen_vulkan_spv.py (GLSL -> SPIR-V -> embedded C++ pipeline).
    set(TP_VULKAN_GEN_DIR "${GEN_BASE_DIR}/vulkan")
    set(TP_VULKAN_GEN_CPP "${TP_VULKAN_GEN_DIR}/spv.cpp")
    set(TP_VULKAN_GEN_H "${TP_VULKAN_GEN_DIR}/spv.h")
    find_program(TP_GLSLANG_VALIDATOR glslangValidator
        PATHS "${CMAKE_CURRENT_SOURCE_DIR}/../tools/bin"
        NO_DEFAULT_PATH)
    if(NOT TP_GLSLANG_VALIDATOR)
        find_program(TP_GLSLANG_VALIDATOR glslangValidator)
    endif()
    if(NOT TP_GLSLANG_VALIDATOR)
        message(FATAL_ERROR "USE_VULKAN requires glslangValidator (expected under tools/bin).")
    endif()
    # The registry is one generated translation unit holding every shader, so
    # its dependency list has to track newly added sources. Without re-globbing
    # at build time a kernel added since the last configure never enters the
    # list, the generator reports nothing to do, and a relinked library
    # silently predates the .glsl files on disk.  Inlined headers are spliced
    # during generation and belong to the same list: a template that reads one
    # rebuilds only when the header itself is watched.
    file(GLOB_RECURSE TP_VULKAN_GLSL CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan/glsl/*.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan/glsl/*.h")
    list(APPEND TP_VULKAN_GLSL
        "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan/glsl/shader_params.yaml")
    add_custom_command(
        OUTPUT ${TP_VULKAN_GEN_CPP} ${TP_VULKAN_GEN_H}
        COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/..
                ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/gen_vulkan_spv.py
                --glsl-path ${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan/glsl
                --output-path ${TP_VULKAN_GEN_DIR}
                --glslang-path ${TP_GLSLANG_VALIDATOR}
        DEPENDS ${TP_VULKAN_GLSL} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/gen_vulkan_spv.py
        COMMENT "Generating Vulkan SPIR-V shader registry"
    )
    set_source_files_properties(${TP_VULKAN_GEN_CPP} PROPERTIES GENERATED TRUE)
    add_custom_target(vulkan_spv_gen DEPENDS ${TP_VULKAN_GEN_CPP} ${TP_VULKAN_GEN_H})
    list(APPEND P10_SOURCES
        src/backend/vulkan/api/Adapter.cpp
        src/backend/vulkan/api/Allocator.cpp
        src/backend/vulkan/api/Command.cpp
        src/backend/vulkan/api/Context.cpp
        src/backend/vulkan/api/Descriptor.cpp
        src/backend/vulkan/api/Exception.cpp
        src/backend/vulkan/api/MemoryStats.cpp
        src/backend/vulkan/api/Pipeline.cpp
        src/backend/vulkan/api/QueryPool.cpp
        src/backend/vulkan/api/Resource.cpp
        src/backend/vulkan/api/Runtime.cpp
        src/backend/vulkan/api/Shader.cpp
        src/backend/vulkan/api/ShaderRegistry.cpp
        src/backend/vulkan/api/Tensor.cpp
        src/backend/vulkan/VulkanRuntime.cpp
        src/backend/vulkan/ProfilerVulkan.cpp
        src/backend/vulkan/impl/Common.cpp
        src/backend/vulkan/impl/Packing.cpp
        src/backend/vulkan/ops/Activation.cpp
        src/backend/vulkan/ops/Allocator.cpp
        src/backend/vulkan/ops/AutogradOps.cpp
        src/backend/vulkan/ops/BinaryOp.cpp
        src/backend/vulkan/ops/Bucketization.cpp
        src/backend/vulkan/ops/Clamp.cpp
        src/backend/vulkan/ops/Clone.cpp
        src/backend/vulkan/ops/Conv.cpp
        src/backend/vulkan/ops/Copy.cpp
        src/backend/vulkan/ops/Cumsum.cpp
        src/backend/vulkan/ops/Factory.cpp
        src/backend/vulkan/ops/Foreach.cpp
        src/backend/vulkan/ops/Glu.cpp
        src/backend/vulkan/ops/Gru.cpp
        src/backend/vulkan/ops/MaskedFill.cpp
        src/backend/vulkan/ops/Matmul.cpp
        src/backend/vulkan/ops/Memory.cpp
        src/backend/vulkan/ops/Misc.cpp
        src/backend/vulkan/ops/Normalization.cpp
        src/backend/vulkan/ops/Nonzero.cpp
        src/backend/vulkan/ops/Pad.cpp
        src/backend/vulkan/ops/ParamCache.cpp
        src/backend/vulkan/ops/Comparison.cpp
        src/backend/vulkan/ops/ColIm.cpp
        src/backend/vulkan/ops/Indexing.cpp
        src/backend/vulkan/ops/Loss.cpp
        src/backend/vulkan/ops/Upsample.cpp
        src/backend/vulkan/ops/Selection.cpp
        src/backend/vulkan/ops/Where.cpp
        src/backend/vulkan/ops/Pooling.cpp
        src/backend/vulkan/ops/Quant.cpp
        src/backend/vulkan/ops/Random.cpp
        src/backend/vulkan/ops/Repeat.cpp
        src/backend/vulkan/ops/Reduction.cpp
        src/backend/vulkan/ops/Shape.cpp
        src/backend/vulkan/ops/Softmax.cpp
        src/backend/vulkan/ops/UnaryOp.cpp
        src/backend/vulkan/ops/Utils.cpp
        src/backend/vulkan/ops/View.cpp
        src/backend/vulkan/ops/Zero.cpp
        ${TP_VULKAN_GEN_CPP}
    )
endif()
set_source_files_properties(${GEN_CPP} ${GEN_TPX_OPS_CPP}
    ${GEN_TPX_AUTOGRAD_REG_CPP} ${GEN_AUTOCAST_CPP}
    PROPERTIES GENERATED TRUE)
# ------------------------------------------------------------------
# CPU kernel multi-version compilation (DEFAULT + AVX2)
# ------------------------------------------------------------------
# native/cpu mechanism: once with no ISA-specific flags
# (CPU_CAPABILITY=DEFAULT) and once with AVX2 enabled
# (CPU_CAPABILITY_AVX2 -DCPU_CAPABILITY=AVX2 -mavx2 -mfma). Both copies are
# linked into p10 under different inline namespaces (see
# Note [CPU_CAPABILITY namespace] in cpu/vec/vec_base.h); DispatchStub
# selects the AVX2 copy at runtime when the CPU supports it.
# NB: every kernel in this list MUST register an AVX2 kernel via
# REGISTER_DISPATCH (its DEFAULT-only registration is not enough when
# HAVE_AVX2_CPU_DEFINITION is defined).
#
# Note [Linking ISA-tier kernel copies]
# An ISA copy is compiled with its ISA flags for the whole TU, so every inline
# function or template instantiation it does not inline (std::vector's fill
# constructor, Tensor accessors, ...) is emitted as a weak definition that may
# use those instructions.  The linker keeps the first definition it meets: an
# AVX512 copy placed ahead of the baseline objects becomes the one every
# caller uses, dispatched or not, and a CPU without AVX512 dies with SIGILL
# (dot() did, through its partial-sum vector).  The DEFAULT copies are
# baseline code and stay object libraries; the ISA copies are compiled as
# p10's own sources through one-line wrappers and appended after every other
# p10 source (tpx's included), least demanding tier first.  The static
# Windows archive keeps the same member order, which /WHOLEARCHIVE follows.
function(tp_add_cpu_kernel_isa_tier TIER)
    # ARGN: the ISA compile options of the tier.
    foreach(KERNEL_SRC ${TP_CPU_KERNEL_SRCS})
        get_filename_component(KERNEL_NAME ${KERNEL_SRC} NAME_WE)
        set(_wrapper "${CMAKE_CURRENT_BINARY_DIR}/cpu_kernel_tiers/${KERNEL_NAME}.${TIER}.cpp")
        set(IMPL "${CMAKE_CURRENT_SOURCE_DIR}/${KERNEL_SRC}")
        file(CONFIGURE OUTPUT "${_wrapper}" CONTENT "#include \"@IMPL@\"\n" @ONLY)
        set(_defs CPU_CAPABILITY_${TIER} CPU_CAPABILITY=${TIER})
        # ComplexKernels owns the DispatchStub definitions; only its DEFAULT
        # copy emits them.
        if(KERNEL_NAME STREQUAL "ComplexKernels")
            list(APPEND _defs TP_COMPLEX_KERNELS_NO_DISPATCH_DEFINITION)
        endif()
        # The wrapper is only a line of #include, so the object's explicit
        # inputs never name the file the tier actually compiles.  Without this
        # dependency an edit to the implementation leaves the ISA copy at its
        # old timestamp and the runtime keeps dispatching to stale code.
        set_source_files_properties("${_wrapper}" PROPERTIES
            COMPILE_DEFINITIONS "${_defs}"
            COMPILE_OPTIONS "${ARGN}"
            OBJECT_DEPENDS "${IMPL}"
            SKIP_UNITY_BUILD_INCLUSION ON
            SKIP_PRECOMPILE_HEADERS ON)
        set_property(GLOBAL APPEND PROPERTY TP_P10_ISA_TIER_SOURCES "${_wrapper}")
    endforeach()
endfunction()
function(tp_p10_append_isa_tier_sources)
    if(MSVC)
        return()
    endif()
    get_property(_sources GLOBAL PROPERTY TP_P10_ISA_TIER_SOURCES)
    if(_sources)
        target_sources(p10 PRIVATE ${_sources})
    endif()
endfunction()
set(TP_CPU_KERNEL_SRCS
    src/backend/cpu/QuantizedElementwiseKernels.cpp
    src/backend/cpu/ReductionKernelsImpl.cpp
    src/backend/cpu/EmbeddingBagKernelsImpl.cpp
    src/backend/cpu/ActivationUnaryKernels.cpp
    src/backend/cpu/ComplexKernels.cpp
    src/backend/cpu/ReduceMomentsKernels.cpp
    src/backend/cpu/BitwiseKernelsImpl.cpp
    src/backend/cpu/DistanceKernelsImpl.cpp
    src/backend/cpu/ScalarArithVecKernelsImpl.cpp
    src/backend/cpu/UnaryVecKernelsImpl.cpp
    src/backend/cpu/SoftmaxRowKernelsImpl.cpp
    src/backend/cpu/SelectVecKernelsImpl.cpp
    src/backend/cpu/LayerNormRowKernelsImpl.cpp
    src/backend/cpu/LossVecKernelsImpl.cpp
    src/backend/cpu/RangeKernelsImpl.cpp
    src/backend/cpu/PoolingKernelsImpl.cpp
    src/backend/cpu/UpsampleKernelsImpl.cpp
    src/backend/cpu/GridSamplerKernelsImpl.cpp
    src/backend/cpu/ShapeOpsKernelsImpl.cpp
    src/backend/cpu/SparseBlasKernelsImpl.cpp
    src/backend/cpu/SpmmReduceKernelsImpl.cpp
    src/backend/cpu/SoftmaxStridedKernelsImpl.cpp
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i386|i686")
    # (TP_CXX_AVX512_FOUND): only build the tier when the compiler accepts
    # the ISA flags defined by the capability tables. MSVC selects ISA
    # levels with /arch (AVX2 implies the AVX512 baseline when given
    # /arch:AVX512); GNU-compatible compilers use the explicit -m flag set.
    include(CheckCXXCompilerFlag)
    if(MSVC)
        check_cxx_compiler_flag("/arch:AVX512" TP_CXX_AVX512_FOUND)
        set(TP_AVX2_TIER_FLAGS /arch:AVX2)
        set(TP_AVX512_TIER_FLAGS /arch:AVX512)
    else()
        check_cxx_compiler_flag("-mavx512f -mavx512bw -mavx512vl -mavx512dq -mfma"
            TP_CXX_AVX512_FOUND)
        set(TP_AVX2_TIER_FLAGS -mavx2 -mfma -mf16c)
        set(TP_AVX512_TIER_FLAGS -mavx512f -mavx512bw -mavx512vl -mavx512dq -mfma)
    endif()
    foreach(KERNEL_SRC ${TP_CPU_KERNEL_SRCS})
        get_filename_component(KERNEL_NAME ${KERNEL_SRC} NAME_WE)
        add_library(p10_kernel_default_${KERNEL_NAME} OBJECT ${KERNEL_SRC})
        set_target_properties(p10_kernel_default_${KERNEL_NAME} PROPERTIES
            POSITION_INDEPENDENT_CODE ON)
        if(MSVC)
            # Large template-heavy TUs exceed the default COFF section cap.
            target_compile_options(p10_kernel_default_${KERNEL_NAME} PRIVATE /bigobj)
        endif()
        # (add_compile_definitions), so every tier sees the same DispatchStub
        # layout; only CPU_CAPABILITY differs per copy.
        target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
            P10_EXPORTS CPU_CAPABILITY_DEFAULT CPU_CAPABILITY=DEFAULT)
        target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
            HAVE_AVX2_CPU_DEFINITION)
        # MSVC builds the AVX2 tier as a separate object library: its static
        # archive is already near the COFF 4 GiB ceiling, so the tier objects
        # cannot join p10. AVX512 stays off until that split is proven.
        if(TP_CXX_AVX512_FOUND AND NOT MSVC)
            target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
                HAVE_AVX512_CPU_DEFINITION)
        endif()
        target_include_directories(p10_kernel_default_${KERNEL_NAME} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include ${GEN_BASE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../tpx/include)
        target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
            ${BLAS_COMPILE_DEFS})
        # ComplexKernels owns the DispatchStub definitions.  Only its DEFAULT
        # copy emits those definitions; AVX2/AVX512 copies contribute the
        # capability-specific implementations and registrations.
        if(KERNEL_NAME STREQUAL "ComplexKernels")
            target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
                TP_COMPLEX_KERNELS_DEFINE_DISPATCH)
        endif()
        add_dependencies(p10_kernel_default_${KERNEL_NAME} generate_code)
        if(MSVC)
            # Keep default-tier kernel objects out of p10.lib so the static
            # archive stays under lib.exe's 4 GiB COFF ceiling.
            set_property(GLOBAL APPEND PROPERTY TP_P10_DEFAULT_KERNEL_TARGETS
                p10_kernel_default_${KERNEL_NAME})
        else()
            list(APPEND TP_CPU_KERNEL_DEFAULT_OBJS $<TARGET_OBJECTS:p10_kernel_default_${KERNEL_NAME}>)
        endif()
    endforeach()
    if(TP_CPU_KERNEL_DEFAULT_OBJS)
        list(APPEND P10_SOURCES ${TP_CPU_KERNEL_DEFAULT_OBJS})
    endif()
    # Linked after all baseline code; see Note [Linking ISA-tier kernel copies].
    tp_add_cpu_kernel_isa_tier(AVX2 ${TP_AVX2_TIER_FLAGS})
    if(TP_CXX_AVX512_FOUND AND NOT MSVC)
        # Same flag set as the AVX512 capability entry.
        tp_add_cpu_kernel_isa_tier(AVX512 ${TP_AVX512_TIER_FLAGS})
    endif()
elseif(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(powerpc|ppc)64")
    # PowerPC: one DEFAULT copy plus one VSX copy. VSX is a baseline feature
    # of the supported ISA generations, so the VSX tier has no runtime gate
    # beyond the compiler probe below; the DEFAULT copy keeps builds working
    # for toolchains without the vector tier. The arch macro is set on every
    # tier copy so the DispatchStub layout stays identical across TUs.
    include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/Modules/FindVSX.cmake)
    foreach(KERNEL_SRC ${TP_CPU_KERNEL_SRCS})
        get_filename_component(KERNEL_NAME ${KERNEL_SRC} NAME_WE)
        add_library(p10_kernel_default_${KERNEL_NAME} OBJECT ${KERNEL_SRC})
        set_target_properties(p10_kernel_default_${KERNEL_NAME} PROPERTIES
            POSITION_INDEPENDENT_CODE ON)
        target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
            P10_EXPORTS CPU_CAPABILITY_DEFAULT CPU_CAPABILITY=DEFAULT
            HAVE_VSX_CPU_DEFINITION)
        target_include_directories(p10_kernel_default_${KERNEL_NAME} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include ${GEN_BASE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../tpx/include)
        target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
            ${BLAS_COMPILE_DEFS})
        if(KERNEL_NAME STREQUAL "ComplexKernels")
            target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
                TP_COMPLEX_KERNELS_DEFINE_DISPATCH)
        endif()
        add_dependencies(p10_kernel_default_${KERNEL_NAME} generate_code)
        list(APPEND TP_CPU_KERNEL_DEFAULT_OBJS $<TARGET_OBJECTS:p10_kernel_default_${KERNEL_NAME}>)
    endforeach()
    list(APPEND P10_SOURCES ${TP_CPU_KERNEL_DEFAULT_OBJS})
    if(TP_CXX_VSX_FOUND)
        # Linked after all baseline code; see Note [Linking ISA-tier kernel copies].
        tp_add_cpu_kernel_isa_tier(VSX ${TP_CXX_VSX_FLAGS})
    endif()
elseif(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "s390x|S390")
    # s390x: one DEFAULT copy plus one ZVECTOR copy (the vector extension).
    # At runtime the ZVECTOR tier requires the VXE facility, probed via
    # AT_HWCAP by the dispatch layer. The arch macro is set on every tier
    # copy so the DispatchStub layout stays identical across TUs.
    include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/Modules/FindZVECTOR.cmake)
    foreach(KERNEL_SRC ${TP_CPU_KERNEL_SRCS})
        get_filename_component(KERNEL_NAME ${KERNEL_SRC} NAME_WE)
        add_library(p10_kernel_default_${KERNEL_NAME} OBJECT ${KERNEL_SRC})
        set_target_properties(p10_kernel_default_${KERNEL_NAME} PROPERTIES
            POSITION_INDEPENDENT_CODE ON)
        target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
            P10_EXPORTS CPU_CAPABILITY_DEFAULT CPU_CAPABILITY=DEFAULT
            HAVE_ZVECTOR_CPU_DEFINITION)
        target_include_directories(p10_kernel_default_${KERNEL_NAME} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include ${GEN_BASE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../tpx/include)
        target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
            ${BLAS_COMPILE_DEFS})
        if(KERNEL_NAME STREQUAL "ComplexKernels")
            target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
                TP_COMPLEX_KERNELS_DEFINE_DISPATCH)
        endif()
        add_dependencies(p10_kernel_default_${KERNEL_NAME} generate_code)
        list(APPEND TP_CPU_KERNEL_DEFAULT_OBJS $<TARGET_OBJECTS:p10_kernel_default_${KERNEL_NAME}>)
    endforeach()
    list(APPEND P10_SOURCES ${TP_CPU_KERNEL_DEFAULT_OBJS})
    if(TP_CXX_ZVECTOR_FOUND)
        # Linked after all baseline code; see Note [Linking ISA-tier kernel copies].
        tp_add_cpu_kernel_isa_tier(ZVECTOR ${TP_CXX_ZVECTOR_FLAGS})
    endif()
elseif(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64|arm64")
    # aarch64: one DEFAULT copy plus SVE256/SVE128 copies compiled against
    # fixed vector lengths. The runtime tier is selected from the SVE vector
    # length reported by the kernel; bf16 support is required by the SVE
    # kernels and gates both compile-time probe and runtime selection. The
    # arch macro is set on every tier copy so the DispatchStub layout stays
    # identical across TUs.
    include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/Modules/FindARM.cmake)
    foreach(KERNEL_SRC ${TP_CPU_KERNEL_SRCS})
        get_filename_component(KERNEL_NAME ${KERNEL_SRC} NAME_WE)
        add_library(p10_kernel_default_${KERNEL_NAME} OBJECT ${KERNEL_SRC})
        set_target_properties(p10_kernel_default_${KERNEL_NAME} PROPERTIES
            POSITION_INDEPENDENT_CODE ON)
        target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
            P10_EXPORTS CPU_CAPABILITY_DEFAULT CPU_CAPABILITY=DEFAULT)
        # The SVE dispatch slots only exist when the SVE tier objects are
        # actually built; defining the gate unconditionally would make these
        # TUs reference static stub members nobody defines on hosts without
        # the tier probe (e.g. macOS arm64).
        if(TP_CXX_SVE256_FOUND)
            target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
                HAVE_SVE_CPU_DEFINITION)
        endif()
        target_include_directories(p10_kernel_default_${KERNEL_NAME} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include ${GEN_BASE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../tpx/include)
        target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
            ${BLAS_COMPILE_DEFS})
        if(KERNEL_NAME STREQUAL "ComplexKernels")
            target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
                TP_COMPLEX_KERNELS_DEFINE_DISPATCH)
        endif()
        add_dependencies(p10_kernel_default_${KERNEL_NAME} generate_code)
        list(APPEND TP_CPU_KERNEL_DEFAULT_OBJS $<TARGET_OBJECTS:p10_kernel_default_${KERNEL_NAME}>)
    endforeach()
    list(APPEND P10_SOURCES ${TP_CPU_KERNEL_DEFAULT_OBJS})
    if(TP_CXX_SVE256_FOUND)
        # Linked after all baseline code; see Note [Linking ISA-tier kernel copies].
        foreach(SVE_VL 128 256)
            tp_add_cpu_kernel_isa_tier(SVE${SVE_VL} ${TP_CXX_SVE${SVE_VL}_FLAGS})
        endforeach()
    endif()
elseif(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64")
    # riscv64: one DEFAULT copy plus RVVM2/RVVM1 copies compiled against
    # fixed vector lengths.  The runtime tier is selected from the vector
    # register width reported through vlenb; the "V" extension v1.0
    # intrinsics gate both the compile-time probe and the runtime selection.
    # The arch macro is set on every tier copy so the DispatchStub layout
    # stays identical across TUs.
    include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/Modules/FindRVV.cmake)
    foreach(KERNEL_SRC ${TP_CPU_KERNEL_SRCS})
        get_filename_component(KERNEL_NAME ${KERNEL_SRC} NAME_WE)
        add_library(p10_kernel_default_${KERNEL_NAME} OBJECT ${KERNEL_SRC})
        set_target_properties(p10_kernel_default_${KERNEL_NAME} PROPERTIES
            POSITION_INDEPENDENT_CODE ON)
        target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
            P10_EXPORTS CPU_CAPABILITY_DEFAULT CPU_CAPABILITY=DEFAULT
            HAVE_RVV_CPU_DEFINITION)
        target_include_directories(p10_kernel_default_${KERNEL_NAME} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include ${GEN_BASE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../tpx/include)
        target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
            ${BLAS_COMPILE_DEFS})
        if(KERNEL_NAME STREQUAL "ComplexKernels")
            target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
                TP_COMPLEX_KERNELS_DEFINE_DISPATCH)
        endif()
        add_dependencies(p10_kernel_default_${KERNEL_NAME} generate_code)
        list(APPEND TP_CPU_KERNEL_DEFAULT_OBJS $<TARGET_OBJECTS:p10_kernel_default_${KERNEL_NAME}>)
    endforeach()
    list(APPEND P10_SOURCES ${TP_CPU_KERNEL_DEFAULT_OBJS})
    # Linked after all baseline code; see Note [Linking ISA-tier kernel copies].
    if(TP_CXX_RVVM2_FOUND)
        foreach(RVV_VL 128 256)
            tp_add_cpu_kernel_isa_tier(RVVM${RVV_VL} ${TP_CXX_RVVM${RVV_VL}_FLAGS})
        endforeach()
    elseif(TP_CXX_RVVM1_FOUND)
        tp_add_cpu_kernel_isa_tier(RVVM1 ${TP_CXX_RVVM1_FLAGS})
    endif()
else()
    # Targets without the x86 ISA tiers still need one copy of each kernel, or
    # the DispatchStub DEFAULT slots stay empty and the ops report a missing
    # kernel at runtime.  Same defines as the DEFAULT tier above, minus the
    # AVX capability flags.
    foreach(KERNEL_SRC ${TP_CPU_KERNEL_SRCS})
        get_filename_component(KERNEL_NAME ${KERNEL_SRC} NAME_WE)
        add_library(p10_kernel_default_${KERNEL_NAME} OBJECT ${KERNEL_SRC})
        set_target_properties(p10_kernel_default_${KERNEL_NAME} PROPERTIES
            POSITION_INDEPENDENT_CODE ON)
        if(MSVC)
            target_compile_options(p10_kernel_default_${KERNEL_NAME} PRIVATE /bigobj)
        endif()
        target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
            P10_EXPORTS CPU_CAPABILITY_DEFAULT CPU_CAPABILITY=DEFAULT)
        if(KERNEL_NAME STREQUAL "ComplexKernels")
            target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
                TP_COMPLEX_KERNELS_DEFINE_DISPATCH)
        endif()
        target_include_directories(p10_kernel_default_${KERNEL_NAME} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include ${GEN_BASE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../tpx/include)
        target_compile_definitions(p10_kernel_default_${KERNEL_NAME} PRIVATE
            ${BLAS_COMPILE_DEFS})
        add_dependencies(p10_kernel_default_${KERNEL_NAME} generate_code)
        if(MSVC)
            set_property(GLOBAL APPEND PROPERTY TP_P10_DEFAULT_KERNEL_TARGETS
                p10_kernel_default_${KERNEL_NAME})
        else()
            list(APPEND P10_SOURCES $<TARGET_OBJECTS:p10_kernel_default_${KERNEL_NAME}>)
        endif()
    endforeach()
endif()
if(MSVC)
    # lib.exe /LTCG writes one combined LTCG image and rejects anything past
    # the 4 GiB COFF ceiling with LNK1248.  Even with the CUDA backend,
    # generated tpx shards, default CPU kernels and AVX2 tier already moved to
    # object libraries, the remaining C++ translation units cross that
    # ceiling.  Split them into a few static archives; _C links every slice
    # with /WHOLEARCHIVE, preserving the registrations just like one archive.
    set(_tp_p10_archive_slices 4)
    list(LENGTH P10_SOURCES _tp_p10_source_count)
    math(EXPR _tp_p10_slice_size
        "(${_tp_p10_source_count} + ${_tp_p10_archive_slices} - 1) / ${_tp_p10_archive_slices}")
    set(_tp_p10_main_sources)
    math(EXPR _tp_p10_slice_last "${_tp_p10_archive_slices} - 1")
    foreach(_tp_p10_slice_index RANGE 0 ${_tp_p10_slice_last})
        math(EXPR _tp_p10_start "${_tp_p10_slice_index} * ${_tp_p10_slice_size}")
        if(_tp_p10_start GREATER_EQUAL _tp_p10_source_count)
            continue()
        endif()
        math(EXPR _tp_p10_remaining "${_tp_p10_source_count} - ${_tp_p10_start}")
        if(_tp_p10_remaining LESS _tp_p10_slice_size)
            set(_tp_p10_len ${_tp_p10_remaining})
        else()
            set(_tp_p10_len ${_tp_p10_slice_size})
        endif()
        list(SUBLIST P10_SOURCES ${_tp_p10_start} ${_tp_p10_len}
            _tp_p10_slice_sources)
        if(_tp_p10_slice_index EQUAL 0)
            set(_tp_p10_main_sources ${_tp_p10_slice_sources})
        else()
            add_library(p10_part${_tp_p10_slice_index} STATIC
                ${_tp_p10_slice_sources})
            add_dependencies(p10_part${_tp_p10_slice_index} generate_code)
            set_property(GLOBAL APPEND PROPERTY TP_P10_SPLIT_ARCHIVE_TARGETS
                p10_part${_tp_p10_slice_index})
        endif()
    endforeach()
    add_library(p10 ${_tp_p10_main_sources})
else()
    add_library(p10 ${P10_SOURCES})
endif()

if(MSVC)
    # The AVX2 tier copies are compiled as a separate object library: p10's
    # static archive is already near lib.exe's 4 GiB COFF ceiling, and adding
    # one more copy of every tier TU to it pushes the archive over.  The
    # objects are linked into _C after p10 instead, exactly like p10_cuda.
    get_property(_tp_isa_sources GLOBAL PROPERTY TP_P10_ISA_TIER_SOURCES)
    if(_tp_isa_sources)
        add_library(p10_cpu_isa OBJECT ${_tp_isa_sources})
        add_dependencies(p10_cpu_isa generate_code)
        target_include_directories(p10_cpu_isa PRIVATE
            "$<TARGET_PROPERTY:p10,INCLUDE_DIRECTORIES>")
        target_compile_definitions(p10_cpu_isa PRIVATE
            "$<TARGET_PROPERTY:p10,COMPILE_DEFINITIONS>")
        target_compile_options(p10_cpu_isa PRIVATE
            "$<TARGET_PROPERTY:p10,COMPILE_OPTIONS>")
        set_target_properties(p10_cpu_isa PROPERTIES
            POSITION_INDEPENDENT_CODE ON)
    endif()
endif()
if(MSVC AND USE_CUDA)
    # The archiver builds one image out of everything it is handed, and the
    # CUDA backend no longer fits in the image the COFF format allows.  Compile
    # the backend once as an object library instead: an object library has no
    # archive step, and the module that links it takes the objects directly.
    add_library(p10_cuda OBJECT ${TP_CUDA_BACKEND_SOURCES})
    add_dependencies(p10_cuda generate_code)
    target_include_directories(p10_cuda PRIVATE "$<TARGET_PROPERTY:p10,INCLUDE_DIRECTORIES>")
    target_compile_definitions(p10_cuda PRIVATE "$<TARGET_PROPERTY:p10,COMPILE_DEFINITIONS>")
    target_compile_options(p10_cuda PRIVATE "$<TARGET_PROPERTY:p10,COMPILE_OPTIONS>")
endif()
# Whole-program optimization (/GL + lib.exe /LTCG) was originally used when all
# of p10 lived in a single static archive to stay under lib.exe's 4 GiB COFF
# ceiling. When lld-link is selected (TP_LLD_LINK_EXECUTABLE), disable /GL:
# lld-link only links native COFF objects and rejects MSVC /GL CIL bitcode, and
# p10 is already split across 4 static archives + OBJECT libraries so native
# COFF links multi-threaded in seconds instead of 10-18 min of link.exe /LTCG.
if(MSVC AND NOT TP_LLD_LINK_EXECUTABLE)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT TP_MSVC_IPO_SUPPORTED LANGUAGES CXX)
    if(TP_MSVC_IPO_SUPPORTED)
        set_property(TARGET p10 PROPERTY INTERPROCEDURAL_OPTIMIZATION ON)
        get_property(_tp_split_archives GLOBAL
            PROPERTY TP_P10_SPLIT_ARCHIVE_TARGETS)
        foreach(_tp_archive IN LISTS _tp_split_archives)
            set_property(TARGET ${_tp_archive}
                PROPERTY INTERPROCEDURAL_OPTIMIZATION ON)
        endforeach()
        if(TARGET p10_cuda)
            set_property(TARGET p10_cuda PROPERTY INTERPROCEDURAL_OPTIMIZATION ON)
        endif()
        if(TARGET p10_cpu_isa)
            set_property(TARGET p10_cpu_isa PROPERTY INTERPROCEDURAL_OPTIMIZATION ON)
        endif()
        foreach(KERNEL_SRC ${TP_CPU_KERNEL_SRCS})
            get_filename_component(KERNEL_NAME ${KERNEL_SRC} NAME_WE)
            if(TARGET p10_kernel_default_${KERNEL_NAME})
                set_property(TARGET p10_kernel_default_${KERNEL_NAME}
                    PROPERTY INTERPROCEDURAL_OPTIMIZATION ON)
            endif()
        endforeach()
    endif()
endif()
if(USE_METAX)
    # Host translation units of the device backend include the same
    # CUDA-spelling headers as the device ones, so the library include set
    # and the UINT_MAX workaround apply to the whole target.  The template
    # libraries stay off this path (see LoadMACA.cmake).
    target_include_directories(p10 PRIVATE ${TP_MACA_HOST_INCLUDE_DIRS})
    target_compile_options(p10 PRIVATE -include climits)
    target_link_directories(p10 PRIVATE ${TP_MACA_LIBRARY_DIR})
    target_link_libraries(p10 PRIVATE ${TP_METAX_CU_OBJECTS} ${TP_MACA_LIBRARIES})
    # Enable the cuDNN v8 backend graph-plan frontend on HPCC when cudnn_backend.h
    # and the header-only frontend descriptors are present; older MACA SDKs without
    # cudnn_backend.h keep the descriptor-style v7 convolution path.
    target_compile_definitions(p10 PRIVATE USE_CUDA USE_CUDNN USE_METAX TP_WARP_SIZE=64)
    if(TP_MACA_HAS_CUDNN_BACKEND)
        target_compile_definitions(p10 PRIVATE TP_HAS_CUDNN_FRONTEND)
    endif()
    if(USE_NCCL AND TP_MACA_HAS_CCL)
        target_compile_definitions(p10 PRIVATE USE_NCCL)
    endif()
    if(TP_MACA_IS_HPCC)
        target_compile_definitions(p10 PRIVATE TP_METAX_IS_HPCC)
    endif()
    if(TP_MACA_HAS_FLASH_ATTN)
        target_compile_definitions(p10 PRIVATE TP_METAX_HAS_FLASH_ATTN)
    endif()
    if(TP_MACA_HAS_TLASS_EX)
        target_compile_definitions(p10 PRIVATE TP_METAX_HAS_TLASS_EX)
    endif()
    # The collected device image (.mc_fatbin) is large enough that the
    # default read-only segment would push .got/.tbss out of reach of the
    # host code's 32-bit relocations.  Relocate the image to the end of
    # the library; cmake/mc_fatbin_layout.ld explains why that is safe.
    target_link_options(p10 PRIVATE
        "-Wl,--default-script,${CMAKE_SOURCE_DIR}/cmake/mc_fatbin_layout.ld")
    set_property(TARGET p10 APPEND PROPERTY LINK_DEPENDS
        "${CMAKE_SOURCE_DIR}/cmake/mc_fatbin_layout.ld")
endif()
if(USE_COREX)
    # Host translation units include the same CUDA-spelling headers as the
    # device ones, so the SDK include set applies to the whole target.  The
    # device objects were produced by clang++ (see cmake/LoadCOREX.cmake);
    # the normal C++ compiler handles the host files against the same
    # headers.
    target_include_directories(p10 PRIVATE ${TP_COREX_HOST_INCLUDE_DIRS})
    target_link_directories(p10 PRIVATE ${TP_COREX_LIBRARY_DIR})
    target_link_libraries(p10 PRIVATE ${TP_COREX_LIBRARIES})
    target_link_options(p10 PRIVATE "-Wl,-rpath,${TP_COREX_LIBRARY_DIR}")
    # The collected device image is large enough to push the writable
    # relocations out of the host code's 32-bit reach.  Move the image past
    # the writable segment; cmake/nv_fatbin_layout.ld explains the layout.
    target_link_options(p10 PRIVATE
        "-Wl,--default-script,${CMAKE_SOURCE_DIR}/cmake/nv_fatbin_layout.ld")
    set_property(TARGET p10 APPEND PROPERTY LINK_DEPENDS
        "${CMAKE_SOURCE_DIR}/cmake/nv_fatbin_layout.ld")
    target_compile_definitions(p10 PRIVATE
        USE_CUDA USE_COREX TP_WARP_SIZE=64)
    if(TP_COREX_HAS_CUDNN)
        target_compile_definitions(p10 PRIVATE USE_CUDNN)
    endif()
    if(TP_COREX_LIB_nccl)
        target_compile_definitions(p10 PRIVATE USE_NCCL)
    endif()
endif()
if(APPLE AND USE_MPS AND TP_MPS_EMBED_METALLIB)
    target_include_directories(p10 PRIVATE ${MPS_SHADER_GEN_DIR})
    target_compile_definitions(p10 PRIVATE TP_MPS_EMBED_METALLIB)
    if(DEFINED MPS_METALLIB_M4)
        target_compile_definitions(p10 PRIVATE TP_MPS_EMBED_METALLIB_M4)
    endif()
endif()
# The ISA-tier copies join last, after the sources other directories add to
# p10 (tpx); see Note [Linking ISA-tier kernel copies].
if(CMAKE_VERSION VERSION_LESS 3.19)
    # No deferred calls: the tiers still follow every p10 source here.
    tp_p10_append_isa_tier_sources()
else()
    cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}"
        CALL tp_p10_append_isa_tier_sources)
endif()
# Enable UNITY_BUILD for faster compilation
set_target_properties(p10 PROPERTIES UNITY_BUILD OFF)
if(MSVC)
    # Template-heavy kernel TUs exceed the default COFF section cap.
    target_compile_options(p10 PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
elseif(UNIX AND NOT APPLE)
    # Drop unreferenced host functions/data and keep heavy third-party archives
    # (MKL, oneDNN, NNPACK) out of libp10's dynamic symbol table while keeping
    # libsleef exported for stax JIT/AOT SIMD vector math kernels.
    target_compile_options(p10 PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-ffunction-sections;-fdata-sections>)
    target_link_options(p10 PRIVATE
        -Wl,--gc-sections
        -Wl,--exclude-libs,libdnnl.a
        -Wl,--exclude-libs,libmkl_intel_lp64.a
        -Wl,--exclude-libs,libmkl_gnu_thread.a
        -Wl,--exclude-libs,libmkl_core.a
        -Wl,--exclude-libs,libnnpack.a
        -Wl,--exclude-libs,libcpuinfo.a
        -Wl,--exclude-libs,libpthreadpool.a)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i386|i686")
    # Tell DispatchStub (and every TU) that AVX2 kernel copies exist, so the
    # AVX2 dispatch slots are registered and selected at runtime.
    target_compile_definitions(p10 PUBLIC HAVE_AVX2_CPU_DEFINITION)
    if(TP_CXX_AVX512_FOUND AND NOT MSVC)
        target_compile_definitions(p10 PUBLIC HAVE_AVX512_CPU_DEFINITION)
    endif()
    # Probe whether the host assembler supports newer target-attributed ISA
    # extensions (AVX512-BF16 requires binutils >= 2.33, AVX-VNNI >= 2.36);
    # older enterprise Linux assemblers otherwise reject the emitted mnemonics.
    if(NOT MSVC)
        include(CheckCXXSourceCompiles)
        check_cxx_source_compiles("
            #include <immintrin.h>
            __attribute__((target(\"avx512f,avx512bw,avx512bf16\")))
            __m256i _tp_probe_bf16(__m512 x) { return (__m256i)_mm512_cvtneps_pbh(x); }
            int main() { return 0; }
        " TP_CXX_AVX512BF16_ASM_FOUND)
        if(NOT TP_CXX_AVX512BF16_ASM_FOUND)
            target_compile_definitions(p10 PRIVATE TP_NO_AVX512BF16_ASM)
            message(STATUS "Host assembler lacks AVX512-BF16 support; disabling target-attributed AVX512-BF16 CPU paths.")
        endif()
        check_cxx_source_compiles("
            #include <immintrin.h>
            __attribute__((target(\"avx2,avxvnni\")))
            __m256i _tp_probe_vnni(__m256i a, __m256i b, __m256i c) { return _mm256_dpbusd_epi32(a, b, c); }
            int main() { return 0; }
        " TP_CXX_AVXVNNI_ASM_FOUND)
        if(NOT TP_CXX_AVXVNNI_ASM_FOUND)
            target_compile_definitions(p10 PRIVATE TP_NO_AVXVNNI_ASM)
            message(STATUS "Host assembler lacks AVX-VNNI support; disabling target-attributed AVX-VNNI CPU paths.")
        endif()
    endif()
elseif(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(powerpc|ppc)64" AND TP_CXX_VSX_FOUND)
    target_compile_definitions(p10 PUBLIC HAVE_VSX_CPU_DEFINITION)
elseif(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "s390x|S390" AND TP_CXX_ZVECTOR_FOUND)
    target_compile_definitions(p10 PUBLIC HAVE_ZVECTOR_CPU_DEFINITION)
elseif(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64|arm64" AND TP_CXX_SVE256_FOUND)
    target_compile_definitions(p10 PUBLIC HAVE_SVE_CPU_DEFINITION)
elseif(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64" AND (TP_CXX_RVVM1_FOUND OR TP_CXX_RVVM2_FOUND))
    target_compile_definitions(p10 PUBLIC HAVE_RVV_CPU_DEFINITION)
endif()
if(USE_CUDA)
    # The grouped tensor-op route consumes the CUTE/CUTLASS headers of the
    # registered third_party/cutlass submodule; the flash kernel sources
    # are reached through their repo-relative include in
    # AttentionKernels.cu.  Only the header directory joins the include
    # path: the flash source tree carries a lowercase utils.h that must
    # never shadow the core Utils.h on case-insensitive filesystems.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/cutlass/include/cute/tensor.hpp")
        target_include_directories(p10 PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/cutlass/include")
    endif()
    # CUDA kernel alignment: allow __device__ lambdas and constexpr libm calls in .cu kernels
    target_compile_options(p10 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda --expt-relaxed-constexpr>)
    # The local toolkit ships 13.0 headers while nvcc is 13.2; cccl's strict
    # CUDART-vs-compiler check otherwise rejects any TU that includes
    # <cub/cub.cuh> (e.g. SparseKernels.cu).  The macro is cccl's documented
    # escape hatch for exactly this newer-compiler/older-headers pairing.
    target_compile_definitions(p10 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:CCCL_DISABLE_CTK_COMPATIBILITY_CHECK>)
endif()
# Exclude generated files from UNITY_BUILD as they might cause conflicts or be too large
set_source_files_properties(${GEN_CPP} ${GEN_TPX_OPS_CPP} PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
if((USE_DCU OR TP_FAST_CODEGEN_OPT OR TP_MACOS_FAST_DEV) AND NOT MSVC)
    # Generated operator and autograd dispatch shards are thin forwarding tables
    # (~90s each at -O3); compile them at -O1 and skip PCH (different -O level).
    set_source_files_properties(${GEN_CPP} ${GEN_TPX_OPS_CPP} PROPERTIES
        COMPILE_OPTIONS "-O1"
        SKIP_PRECOMPILE_HEADERS ON)
endif()
if(CMAKE_GENERATOR MATCHES "Ninja")
    set_property(TARGET p10 PROPERTY JOB_POOL_LINK link)
    if(USE_DCU)
        # Device .hip TUs live in p10_dcu (bound to tp_dcu_device), keeping
        # pure C++ TUs in p10 unthrottled across all CPU cores.
        if(NOT TP_DCU_DEVICE_SOURCES)
            set_property(TARGET p10 PROPERTY JOB_POOL_COMPILE tp_dcu_device)
        endif()
    elseif(USE_CUDA)
        # Only bind p10 itself to cuda_compile when device TUs still live
        # directly in p10 (ROCm/MetaX/CoreX); standard CUDA builds place .cu
        # files in p10_cuda / p10_cuda_flash so pure C++ TUs run unthrottled.
        if(USE_ROCM OR USE_METAX OR USE_COREX)
            set_property(TARGET p10 PROPERTY JOB_POOL_COMPILE cuda_compile)
        endif()
        if(TARGET p10_cuda)
            set_property(TARGET p10_cuda PROPERTY JOB_POOL_COMPILE cuda_compile)
        endif()
    endif()
endif()
add_dependencies(p10 generate_code)
target_include_directories(p10 PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${GEN_BASE_DIR}
)
if(USE_ROCM OR USE_DCU)
    # Staged headers (translated CUDA-spelling names) must win over the
    # originals for every TU in this target, hence BEFORE on the prefix.
    target_include_directories(p10 BEFORE PUBLIC
        $<BUILD_INTERFACE:${TP_HIP_STAGING}/p10/include>
    )
    # The staging tree contains the CUDA backend root the target searches
    # below.  A TU in a backend subdirectory reaches its neighbours by bare
    # name, and without the staged root those names fall through to the
    # untranslated originals, which then pull in CUDA headers this lane
    # does not have.  Sibling lookups that climb out of the backend with
    # ".." land on the staged copy for the same reason.
    target_include_directories(p10 BEFORE PRIVATE
        ${TP_HIP_STAGING}/src
        ${TP_HIP_STAGING}/p10/src/backend/cuda
    )
    target_include_directories(p10 SYSTEM PRIVATE ${TP_HIP_INCLUDE_DIRS})
endif()
# Backend-internal cross-directory includes (e.g. backend/vulkan/... from
# cpu kernels) resolve against src/.  The CUDA backend root is on the path as
# well so a family kept in a subdirectory still reaches the headers that sit
# beside the other families.
target_include_directories(p10 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cuda
)
# hand-written tpx headers (Autograd.h, Node.h).  Expose tpx/include so those
# generated/native translation units resolve.
target_include_directories(p10 PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../tpx/include>
)
target_compile_definitions(p10 PRIVATE P10_EXPORTS)
target_compile_definitions(p10 PRIVATE ${BLAS_COMPILE_DEFS})
if(WIN32)
    target_link_libraries(p10 PRIVATE Dbghelp)
    if(MSVC)
        # Prevent linker from discarding unused object files (like kernels with static registration)
        target_link_options(p10 PRIVATE "/OPT:NOREF")
    endif()
endif()
if(USE_VULKAN)
    # The vendored trees come in two layouts: a flattened snapshot (headers
    # at the tree root) and a restored source tree (headers under
    # include/); list both roots so either checkout resolves.
    target_include_directories(p10 SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/vulkan-headers"
        "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/vulkan-headers/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/vulkan-memory-allocator"
        "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/vulkan-memory-allocator/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan/api"
        "${TP_VULKAN_GEN_DIR}")
    target_link_libraries(p10 PRIVATE ${VULKAN_LIBRARY})
    target_compile_definitions(p10 PRIVATE USE_VULKAN)
    add_dependencies(p10 vulkan_spv_gen)
endif()
if(USE_MPS)
    # Metal / MetalPerformanceShaders frameworks back the MPS device, the
    # command streams and the MPSGraph-based kernels.
    target_link_libraries(p10 PRIVATE
        "-framework Metal"
        "-framework MetalPerformanceShaders"
        "-framework MetalPerformanceShadersGraph"
        "-framework IOKit"
        "-framework Foundation")
    target_compile_definitions(p10 PRIVATE USE_MPS)
    target_include_directories(p10 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include/backend/mps)
endif()
if(USE_CUDA)
    target_link_libraries(p10 PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::cufft CUDA::cusolver CUDA::cusparse CUDA::nvrtc)
    # CUPTI headers live in the toolkit's extras/CUPTI/include, which the
    # plain toolkit include dirs do not cover; the imported target does.
    if(TARGET CUDA::cupti)
        target_link_libraries(p10 PRIVATE CUDA::cupti)
    elseif(CUDAToolkit_CUPTI_INCLUDE_DIR)
        target_include_directories(p10 PRIVATE "${CUDAToolkit_CUPTI_INCLUDE_DIR}")
    endif()
    target_compile_definitions(p10 PRIVATE USE_CUDA)
    # CUDA 13 moved CUB/thrust under <toolkit>/include/cccl; SparseKernels
    # includes <cub/cub.cuh>, which resolves only with that dir on the path.
    if(EXISTS "${CUDAToolkit_INCLUDE_DIRS}/cccl/cub")
        target_include_directories(p10 PRIVATE "${CUDAToolkit_INCLUDE_DIRS}/cccl")
    endif()
    # Enable NCCL for CUDA builds when it is selected.
    option(USE_NCCL "Use NCCL for tensorplay.distributed" ON)
    if(USE_NCCL)
        if(WIN32)
            set(USE_NCCL OFF CACHE BOOL "Use NCCL for tensorplay.distributed" FORCE)
            message(STATUS "NCCL is not enabled for the Windows CUDA wheel")
        else()
            option(USE_SYSTEM_NCCL "Use a system-wide NCCL" OFF)
            include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/External/nccl.cmake)
            if(NOT TARGET tp::nccl)
                message(FATAL_ERROR "NCCL is required for Linux CUDA wheels")
            endif()
            target_link_libraries(p10 PRIVATE tp::nccl)
            target_compile_definitions(p10 PRIVATE USE_NCCL)
            message(STATUS "Found NCCL: ${NCCL_LIBRARIES}")
        endif()
    endif()
    if(USE_CUDNN)
         target_link_libraries(p10 PRIVATE ${CUDNN_LIBRARY})
         target_include_directories(p10 PRIVATE ${CUDNN_INCLUDE_DIR})
         # The frontend is header-only and its directory was assigned and
         # checked by the CUDA block of the top-level build.  The define is
         # what the convolution sources guard their graph plans with: the
         # AMD backend defines USE_CUDNN for its own compatibility layer and
         # compiles the same sources without the frontend, so the plans are
         # turned on here rather than by a probe of the include paths.
         target_include_directories(p10 PRIVATE ${CUDNN_FRONTEND_INCLUDE_DIR})
         target_compile_definitions(p10 PRIVATE USE_CUDNN TP_HAS_CUDNN_FRONTEND)
    endif()
endif()
if(USE_ROCM OR USE_DCU)
    if(USE_RCCL)
        target_include_directories(p10 SYSTEM PRIVATE ${RCCL_INCLUDE_DIRS})
        target_link_libraries(p10 PRIVATE tp::rccl)
        target_compile_definitions(p10 PRIVATE USE_RCCL)
    endif()
    target_link_libraries(p10 PRIVATE ${TP_HIP_LIBRARIES})
    # The staged tree keeps the CUDA-spelling guard names, so the target
    # carries both defines: existing #ifdef USE_CUDA blocks activate and
    # route to the HIP-backed implementations.
    target_compile_definitions(p10 PRIVATE USE_CUDA USE_ROCM)
    if(USE_DCU)
        target_compile_definitions(p10 PUBLIC USE_DCU)
        target_compile_definitions(p10 PRIVATE TP_WARP_SIZE=64 HIPBLAS_V2)
        if(TP_DCU_GCC_TOOLCHAIN)
            target_link_options(p10 PRIVATE
                $<$<LINK_LANGUAGE:HIP>:--gcc-toolchain=${TP_DCU_GCC_TOOLCHAIN}>)
        endif()
    endif()
    if(USE_CUDNN)
        # The staged compatibility header re-creates the descriptor-style
        # DNN surface on top of MIOpen; this define activates the guarded
        # code paths (the library itself is already on the link line via
        # TP_HIP_LIBRARIES).
        target_compile_definitions(p10 PRIVATE USE_CUDNN)
    endif()
    target_compile_options(p10 PRIVATE
        $<$<COMPILE_LANGUAGE:CXX,HIP>:${TP_HIP_CXX_FLAGS}>)
endif()
if(COMPUTE_LIBS)
    target_link_libraries(p10 PUBLIC ${COMPUTE_LIBS})
endif()
# Vector math (runtime-dispatched entry points; see cpu/vec/SleefShims.h).
if(TARGET sleef)
    target_link_libraries(p10 PRIVATE sleef)
endif()
find_package(Threads REQUIRED)
target_link_libraries(p10 PUBLIC Threads::Threads)
# ProfilerCupti dlopen's libcupti at runtime; libdl is part of libc on
# glibc >= 2.34 but must be linked explicitly elsewhere.
target_link_libraries(p10 PRIVATE ${CMAKE_DL_LIBS})
if(UNIX AND NOT APPLE)
    target_link_libraries(p10 PUBLIC m)
endif()
# Installation logic for p10
if(NOT DEFINED TP_PACKAGE_DIR)
    set(TP_PACKAGE_DIR "${CMAKE_SOURCE_DIR}/tensorplay")
endif()
set(TP_LIB_DIR "${TP_PACKAGE_DIR}/lib")
set_target_properties(p10 PROPERTIES
    OUTPUT_NAME "p10"
    RUNTIME_OUTPUT_DIRECTORY "${TP_LIB_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${TP_LIB_DIR}"
    ARCHIVE_OUTPUT_DIRECTORY "${TP_LIB_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${TP_LIB_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${TP_LIB_DIR}"
    ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${TP_LIB_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${TP_LIB_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_DEBUG "${TP_LIB_DIR}"
    ARCHIVE_OUTPUT_DIRECTORY_DEBUG "${TP_LIB_DIR}"
)
if(NOT MSVC)
    # On MSVC p10 is a build-time static archive (split into slices); the
    # wheel ships only _C.pyd and never exports the .lib, so skip installing
    # multi-gigabyte archives and their staging copies.
    install(TARGETS p10
        RUNTIME DESTINATION tensorplay/lib
        LIBRARY DESTINATION tensorplay/lib
        ARCHIVE DESTINATION tensorplay/lib
    )
endif()

# The FFT translation units embed pocketfft, whose vector lanes are chosen
# at compile time from the architecture macros: with AVX2 each lane holds
# eight floats instead of four, roughly doubling the transform throughput.
# Repeated calls on the same length reuse the transform plan instead of
# rebuilding twiddle tables for every invocation.
# The runtime dispatch of other kernels is untouched; these files only.
# The -m flags are x86-only: arm64 and other non-x86 compilers reject them,
# so those targets build pocketfft with its scalar/default lane width.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i386|i686" OR MSVC)
    set(_TP_FFT_COMPILE_OPTIONS "-mavx2;-mfma")
else()
    set(_TP_FFT_COMPILE_OPTIONS "")
endif()
set_source_files_properties(
    src/backend/cpu/SpectralKernels.cpp
    src/backend/cpu/SpectralInteropKernels.cpp
    src/backend/cpu/Spectral2DKernels.cpp
    PROPERTIES
        COMPILE_OPTIONS "${_TP_FFT_COMPILE_OPTIONS}"
        COMPILE_DEFINITIONS "POCKETFFT_CACHE_SIZE=16"
        SKIP_PRECOMPILE_HEADERS ON
)

# Special-function loops call libm per element.  Dropping the errno side
# effects lets the compiler keep those calls from serializing the hot loop.
set_source_files_properties(
    src/backend/cpu/SpecialKernels.cpp
    PROPERTIES
        COMPILE_OPTIONS "-fno-math-errno;-fno-trapping-math"
        SKIP_PRECOMPILE_HEADERS ON
)

# The fused-attention leaves are split into their own object target so Ninja
# can bound their peak compiler-memory usage with a dedicated job pool while
# the remaining CUDA and C++ translation units keep full parallelism.  The
# pool concurrency is controlled by FLASH_ATTENTION_MAX_JOBS while preserving
# the complete CUDA architecture catalog for every leaf.
# Separate standard CUDA .cu translation units into an OBJECT library on
# non-MSVC platforms so Ninja applies the bounded cuda_compile pool only to
# nvcc invocations while the 300+ pure C++ sources in p10 compile across all
# CPU cores without throttling.
if(USE_CUDA AND NOT MSVC AND NOT USE_ROCM AND NOT USE_DCU AND NOT USE_METAX AND NOT USE_COREX AND TP_CUDA_DEVICE_SOURCES)
    add_library(p10_cuda OBJECT ${TP_CUDA_DEVICE_SOURCES})
    add_dependencies(p10_cuda generate_code)
    get_target_property(_tp_p10_cuda_includes p10 INCLUDE_DIRECTORIES)
    get_target_property(_tp_p10_cuda_defs p10 COMPILE_DEFINITIONS)
    get_target_property(_tp_p10_cuda_opts p10 COMPILE_OPTIONS)
    if(_tp_p10_cuda_includes)
        target_include_directories(p10_cuda PRIVATE ${_tp_p10_cuda_includes})
    endif()
    if(CUDAToolkit_INCLUDE_DIRS)
        target_include_directories(p10_cuda SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    endif()
    if(_tp_p10_cuda_defs)
        target_compile_definitions(p10_cuda PRIVATE ${_tp_p10_cuda_defs})
    endif()
    target_compile_definitions(p10_cuda PRIVATE p10_EXPORTS)
    if(_tp_p10_cuda_opts)
        target_compile_options(p10_cuda PRIVATE ${_tp_p10_cuda_opts})
    endif()
    set_target_properties(p10_cuda PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if(CMAKE_GENERATOR MATCHES "Ninja")
        set_property(TARGET p10_cuda PROPERTY JOB_POOL_COMPILE cuda_compile)
    endif()
    target_sources(p10 PRIVATE $<TARGET_OBJECTS:p10_cuda>)
endif()

if(USE_DCU AND NOT MSVC AND TP_DCU_DEVICE_SOURCES)
    option(TP_DCU_HIP_O2_COLD
        "Compile non-hot DCU HIP kernels at -O2 while keeping hot compute kernels at -O3" ON)
    if(TP_DCU_HIP_O2_COLD)
        foreach(_tp_src IN LISTS TP_DCU_DEVICE_SOURCES)
            if(NOT _tp_src MATCHES "(Attention|Fp8|Softmax|Norm|Reduce|Reduction|Gemm|Conv|Blas|MatMul|Copy|BinaryAdd|BinaryMul|LinearAlgebra)")
                set_source_files_properties("${_tp_src}" PROPERTIES
                    COMPILE_OPTIONS "-O2")
            endif()
        endforeach()
    endif()
    add_library(p10_dcu OBJECT ${TP_DCU_DEVICE_SOURCES})
    add_dependencies(p10_dcu generate_code)
    get_target_property(_tp_p10_dcu_includes p10 INCLUDE_DIRECTORIES)
    get_target_property(_tp_p10_dcu_defs p10 COMPILE_DEFINITIONS)
    get_target_property(_tp_p10_dcu_opts p10 COMPILE_OPTIONS)
    if(_tp_p10_dcu_includes)
        target_include_directories(p10_dcu PRIVATE ${_tp_p10_dcu_includes})
    endif()
    if(TP_HIP_INCLUDE_DIRS)
        target_include_directories(p10_dcu SYSTEM PRIVATE ${TP_HIP_INCLUDE_DIRS})
    endif()
    if(_tp_p10_dcu_defs)
        target_compile_definitions(p10_dcu PRIVATE ${_tp_p10_dcu_defs})
    endif()
    target_compile_definitions(p10_dcu PRIVATE p10_EXPORTS)
    if(_tp_p10_dcu_opts)
        target_compile_options(p10_dcu PRIVATE ${_tp_p10_dcu_opts})
    endif()
    set_target_properties(p10_dcu PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if(CMAKE_GENERATOR MATCHES "Ninja")
        set_property(TARGET p10_dcu PROPERTY JOB_POOL_COMPILE tp_dcu_device)
    endif()
    target_sources(p10 PRIVATE $<TARGET_OBJECTS:p10_dcu>)
endif()

if(APPLE AND USE_MPS AND TP_MPS_BACKEND_SOURCES)
    # Build Objective-C++ MPS sources in a dedicated OBJECT library so pure-C++
    # p10 sources and ObjC++ MPS sources each get clean, non-overlapping PCHs
    # and developers can compile-check MPS TUs via `ninja p10_mps`.
    add_library(p10_mps OBJECT ${TP_MPS_BACKEND_SOURCES})
    add_dependencies(p10_mps generate_code)
    if(TP_MPS_EMBED_METALLIB)
        add_dependencies(p10_mps mps_shaders)
    endif()
    get_target_property(_tp_p10_mps_includes p10 INCLUDE_DIRECTORIES)
    get_target_property(_tp_p10_mps_defs p10 COMPILE_DEFINITIONS)
    get_target_property(_tp_p10_mps_opts p10 COMPILE_OPTIONS)
    if(_tp_p10_mps_includes)
        target_include_directories(p10_mps PRIVATE ${_tp_p10_mps_includes})
    endif()
    if(_tp_p10_mps_defs)
        target_compile_definitions(p10_mps PRIVATE ${_tp_p10_mps_defs})
    endif()
    target_compile_definitions(p10_mps PRIVATE p10_EXPORTS)
    if(_tp_p10_mps_opts)
        target_compile_options(p10_mps PRIVATE ${_tp_p10_mps_opts})
    endif()
    set_target_properties(p10_mps PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if(TP_MPS_UNITY_BUILD)
        set_target_properties(p10_mps PROPERTIES
            UNITY_BUILD ON
            UNITY_BUILD_BATCH_SIZE 8)
    endif()
    if(TP_USE_PCH)
        # ProfilerMps.mm is pure C++ and does not need Metal/MPSGraph headers.
        set_source_files_properties(src/ProfilerMps.mm PROPERTIES
            SKIP_PRECOMPILE_HEADERS ON)
        target_precompile_headers(p10_mps PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/mps/MPSPch.h")
    endif()
    target_sources(p10 PRIVATE $<TARGET_OBJECTS:p10_mps>)
endif()

# Optional C++20 STL precompiled header for pure-C++ p10 sources (safe because
# device/ObjC++ TUs live in p10_cuda / p10_cuda_flash / p10_dcu / p10_mps).
if(TP_USE_PCH AND NOT MSVC AND NOT USE_ROCM AND NOT USE_METAX AND NOT USE_COREX)
    target_precompile_headers(p10 PRIVATE
        <algorithm>
        <atomic>
        <cmath>
        <cstddef>
        <cstdint>
        <cstring>
        <functional>
        <memory>
        <optional>
        <stdexcept>
        <string>
        <tuple>
        <type_traits>
        <utility>
        <vector>
    )
endif()

if(USE_CUDA AND NOT USE_ROCM AND NOT USE_DCU AND NOT USE_METAX AND NOT USE_COREX AND TP_CUDA_FLASH_SOURCES)
    add_library(p10_cuda_flash OBJECT ${TP_CUDA_FLASH_SOURCES})
    add_dependencies(p10_cuda_flash generate_code)
    # Copy p10's fully-populated compile interface rather than referring
    # back with $<TARGET_PROPERTY:p10,...>: p10 consumes these objects, and
    # an eager copy at this point avoids a target-property dependency cycle
    # while preserving every include path, definition and CUDA option.
    get_target_property(_tp_p10_includes p10 INCLUDE_DIRECTORIES)
    get_target_property(_tp_p10_defs p10 COMPILE_DEFINITIONS)
    get_target_property(_tp_p10_opts p10 COMPILE_OPTIONS)
    if(_tp_p10_includes)
        target_include_directories(p10_cuda_flash PRIVATE ${_tp_p10_includes})
    endif()
    if(_tp_p10_defs)
        target_compile_definitions(p10_cuda_flash PRIVATE ${_tp_p10_defs})
    endif()
    if(_tp_p10_opts)
        target_compile_options(p10_cuda_flash PRIVATE ${_tp_p10_opts})
    endif()
    set_target_properties(p10_cuda_flash PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if(CMAKE_GENERATOR MATCHES "Ninja")
        set_property(TARGET p10_cuda_flash PROPERTY JOB_POOL_COMPILE
            flash_attention_compile)
    endif()
    if(NOT MSVC)
        target_sources(p10 PRIVATE $<TARGET_OBJECTS:p10_cuda_flash>)
    endif()
endif()

# The static archive slices were created before p10's compile interface and
# output layout were fully configured, so mirror the completed target
# properties onto them here.  All sources of a slice are compiled exactly like
# p10's own sources; tpx appends its sources to p10 after this directory, so
# that slice is complete before tpx runs.
if(MSVC)
    get_property(_tp_split_archives GLOBAL
        PROPERTY TP_P10_SPLIT_ARCHIVE_TARGETS)
    if(_tp_split_archives)
        get_target_property(_tp_split_includes p10 INCLUDE_DIRECTORIES)
        get_target_property(_tp_split_defs p10 COMPILE_DEFINITIONS)
        get_target_property(_tp_split_opts p10 COMPILE_OPTIONS)
        get_target_property(_tp_split_link_libs p10 LINK_LIBRARIES)
        foreach(_tp_archive IN LISTS _tp_split_archives)
            if(_tp_split_includes)
                target_include_directories(${_tp_archive} PRIVATE
                    ${_tp_split_includes})
            endif()
            if(_tp_split_defs)
                target_compile_definitions(${_tp_archive} PRIVATE
                    ${_tp_split_defs})
            endif()
            if(_tp_split_opts)
                target_compile_options(${_tp_archive} PRIVATE
                    ${_tp_split_opts})
            endif()
            if(_tp_split_link_libs)
                # Imported dependencies such as MKL::MKL carry include
                # directories as usage requirements; mirror the link list so
                # the slices compile with the same headers as p10.
                target_link_libraries(${_tp_archive} PRIVATE
                    ${_tp_split_link_libs})
            endif()
            set_target_properties(${_tp_archive} PROPERTIES
                UNITY_BUILD OFF
                POSITION_INDEPENDENT_CODE ON
                ARCHIVE_OUTPUT_DIRECTORY "${TP_LIB_DIR}"
                ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${TP_LIB_DIR}"
                ARCHIVE_OUTPUT_DIRECTORY_DEBUG "${TP_LIB_DIR}")
            if(CMAKE_GENERATOR MATCHES "Ninja")
                set_property(TARGET ${_tp_archive} PROPERTY JOB_POOL_LINK link)
                if(USE_CUDA)
                    set_property(TARGET ${_tp_archive}
                        PROPERTY JOB_POOL_COMPILE cuda_compile)
                endif()
            endif()
        endforeach()
        target_link_libraries(p10 PUBLIC ${_tp_split_archives})
    endif()
endif()
