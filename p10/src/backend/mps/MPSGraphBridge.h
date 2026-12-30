#pragma once

// Internal bridge header isolating MetalPerformanceShaders / MPSGraph system
// framework includes so pure-Metal translation units and MPSStream.h avoid
// pulling MPSGraph headers unnecessarily.

#ifdef __OBJC__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wobjc-property-no-attribute"
#include <Metal/Metal.h>
#include <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#pragma clang diagnostic pop
#pragma clang diagnostic pop

// Redeclare enableCommitAndContinue as readwrite so MPSStream can configure
// per-stream MPSGraph execution descriptors cleanly.
@interface MPSGraphExecutionDescriptor ()
@property(readwrite, atomic) BOOL enableCommitAndContinue;
@end
#endif
