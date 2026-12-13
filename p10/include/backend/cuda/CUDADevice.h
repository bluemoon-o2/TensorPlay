#pragma once

#include "Macros.h"

namespace tensorplay::cuda {

// Driver probing affects fork safety before lazy runtime setup and seeding.
P10_API bool isCudaInitialized();
P10_API bool isInBadFork();
P10_API void noteCudaDriverCall();
P10_API void noteCudaRuntimeCall();

// Keep device selection and the calling thread's runtime cache in sync.
P10_API void setDeviceCached(int device_index);

} // namespace tensorplay::cuda
