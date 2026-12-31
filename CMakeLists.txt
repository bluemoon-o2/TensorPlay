cmake_minimum_required(VERSION 3.18)
project(TensorPlay LANGUAGES CXX)

include(CMakeDependentOption)

# EnvVarForwarding reads os.environ via Python (see module header), so the
# CMakeLists.txt. Forwarded BUILD_*/USE_*/CMAKE_* env vars become cache
# variables before the USE_CUDA auto-detection below consumes them.
find_package(Python COMPONENTS Interpreter REQUIRED)
include(cmake/EnvVarForwarding.cmake)

# Find modules (cuDNN, MKL, OpenBLAS, MKLDNN, NCCL, ...) live in cmake/Modules
# and must be resolvable by every find_package() below.
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake/Modules)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(APPLE)
    set(CMAKE_MACOSX_RPATH ON)
    if("${CMAKE_OSX_ARCHITECTURES}" STREQUAL "" AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Target macOS architecture" FORCE)
    endif()
    include(CheckLinkerFlag)
    check_linker_flag(CXX "-Wl,-no_warn_duplicate_libraries" TP_HAVE_APPLE_NO_WARN_DUP_LIBS)
    if(TP_HAVE_APPLE_NO_WARN_DUP_LIBS)
        add_link_options(-Wl,-no_warn_duplicate_libraries)
    endif()
endif()
option(TP_MACOS_FAST_DEV
    "Enable fast incremental macOS Apple Silicon MPS developer build defaults" OFF)
option(TP_FAST_CODEGEN_OPT
    "Compile generated dispatch/binding shards at -O1 to cut cold build time" OFF)
if(NOT WIN32)
    set(CMAKE_SKIP_BUILD_RPATH FALSE)
    set(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE)
endif()

# Auto-detect CUDA: default to ON only when an nvcc is available and no other
# GPU backend was explicitly requested so that a plain `pip install .` on a
# CPU-only machine still builds successfully.
if(NOT DEFINED USE_CUDA)
    if(USE_ROCM OR USE_DCU OR USE_METAX OR USE_COREX)
        set(USE_CUDA OFF)
    else()
        find_program(NVCC_CANDIDATE nvcc)
        if(NVCC_CANDIDATE)
            set(USE_CUDA ON)
        else()
            set(USE_CUDA OFF)
        endif()
    endif()
endif()
option(USE_CUDA "Enable CUDA support" ${USE_CUDA})
option(USE_METAX "Enable MetaX GPU (MACA) support" OFF)
option(USE_COREX "Enable 天数智芯 Iluvatar (CoreX) support" OFF)
option(USE_DCU "Enable Hygon DCU (DTK/HIP) support" OFF)
if(USE_METAX AND USE_CUDA)
    message(FATAL_ERROR
        "USE_CUDA and USE_METAX are mutually exclusive; pick one GPU backend per build.")
endif()
if(USE_COREX AND (USE_CUDA OR USE_ROCM OR USE_METAX OR USE_DCU))
    message(FATAL_ERROR
        "USE_COREX is mutually exclusive with USE_CUDA, USE_ROCM, USE_METAX and USE_DCU; "
        "pick one GPU backend per build.")
endif()
if(USE_DCU AND (USE_CUDA OR USE_ROCM OR USE_METAX OR USE_COREX))
    message(FATAL_ERROR
        "USE_DCU is mutually exclusive with USE_CUDA, USE_ROCM, USE_METAX and USE_COREX; "
        "pick one GPU backend per build.")
endif()
if(USE_METAX OR USE_COREX)
    # The MACA and CoreX builds reuse the CUDA backend sources, so the
    # CUDA-language path stays off while the CUDA-flavoured code paths stay on.
    set(USE_CUDA OFF)
endif()
if(USE_CUDA OR USE_METAX OR USE_COREX)
    set(TP_CUDA_ENABLED ON)
else()
    set(TP_CUDA_ENABLED OFF)
endif()

# CMake consumes this variable while enabling the CUDA language.  Accept the
# conventional project-level spelling as a stable override before that point.
if((NOT DEFINED CMAKE_CUDA_HOST_COMPILER OR NOT CMAKE_CUDA_HOST_COMPILER) AND
   DEFINED CUDA_HOST_COMPILER)
    set(CMAKE_CUDA_HOST_COMPILER "${CUDA_HOST_COMPILER}" CACHE FILEPATH
        "Host compiler used by the CUDA compiler")
endif()

# AMD GPU support via the HIP toolchain.  Mutually exclusive with other GPU
# backends: all GPU backends register the same device and dispatch slots, so
# one build can serve only one runtime.
option(USE_ROCM "Enable AMD GPU (HIP) support" OFF)
if(USE_ROCM AND (USE_CUDA OR USE_METAX OR USE_COREX OR USE_DCU))
    message(FATAL_ERROR
        "USE_ROCM is mutually exclusive with USE_CUDA, USE_METAX, USE_COREX and USE_DCU; "
        "pick one GPU backend per build.")
endif()

if(USE_ROCM)
    include(cmake/LoadHIP.cmake)
    if(NOT TP_FOUND_HIP)
        message(FATAL_ERROR "USE_ROCM requested but no usable HIP toolchain was found.")
    endif()
endif()

# Hygon DCU support via the DTK/HIP toolchain.  Uses the same hipified
# backend substrate as ROCm while configuring DTK paths, GCC toolchain
# forwarding, wave64 defaults, and compressed device images natively.
if(USE_DCU)
    include(cmake/LoadDCU.cmake)
    if(NOT TP_FOUND_DCU)
        message(FATAL_ERROR
            "USE_DCU requested but no usable Hygon DTK toolchain was found. "
            "Set DTK_ROOT to the DTK installation root.")
    endif()
endif()

# MetaX GPU support through the MACA SDK.  The device compiler (mxcc) and
# the CUDA-compatible surface live outside the repository, so the module
# only resolves paths and compile flags; the backend sources stay the CUDA
# ones.
if(USE_METAX)
    include(cmake/LoadMACA.cmake)
    if(NOT TP_MACA_FOUND)
        message(FATAL_ERROR
            "USE_METAX requested but no usable MACA SDK was found. Set MACA_PATH to the SDK root.")
    endif()
endif()

# 天数智芯 Iluvatar support through the CoreX SDK.  The SDK supplies both a
# CUDA-shaped runtime/library set and its own clang++ device driver, so the
# backend sources stay the CUDA ones and the module only resolves paths and
# compile flags.
if(USE_COREX)
    include(cmake/LoadCOREX.cmake)
    if(NOT TP_COREX_FOUND)
        message(FATAL_ERROR
            "USE_COREX requested but no usable CoreX SDK was found. "
            "Set COREX_PATH to the SDK root (default /usr/local/corex).")
    endif()
endif()

if(USE_ROCM OR USE_DCU)
    # Stage the CUDA-backed sources into the build tree and translate them
    # to HIP (API-name rewrite + file renames; see tools/amd_build).
    set(TP_HIP_STAGING "${CMAKE_BINARY_DIR}/hipified")
    set(_tp_hipify_extra_args "")
    if(USE_DCU)
        list(APPEND _tp_hipify_extra_args "--incremental")
    endif()
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
                ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/amd_build/build_amd.py
                --output-dir "${TP_HIP_STAGING}"
                --subdir p10
                --subdir src/bindings/python
                --ignore tests
                --ignore benchmark
                ${_tp_hipify_extra_args}
        RESULT_VARIABLE TP_HIPIFY_RESULT)
    if(NOT TP_HIPIFY_RESULT EQUAL 0)
        message(FATAL_ERROR "GPU source staging failed with ${TP_HIPIFY_RESULT}")
    endif()
    include(cmake/HipifyStage.cmake)
endif()

if(USE_CUDA)
    message(STATUS "Checking for CUDA compiler...")
    message(STATUS "CMAKE_CUDA_COMPILER is set to: '${CMAKE_CUDA_COMPILER}'")
    message(STATUS "CACHE{CMAKE_CUDA_COMPILER}: '$CACHE{CMAKE_CUDA_COMPILER}'")
    message(STATUS "ENV{CUDACXX}: '$ENV{CUDACXX}'")

    # Check for CUDA availability before enabling language
    if(NOT CMAKE_CUDA_COMPILER)
        include(CheckLanguage)
        check_language(CUDA)
    endif()

    if(CMAKE_CUDA_COMPILER OR CMAKE_CUDA_COMPILER_ID)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND
           (NOT DEFINED CMAKE_CUDA_HOST_COMPILER OR NOT CMAKE_CUDA_HOST_COMPILER))
            set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}" CACHE FILEPATH
                "Host compiler used by the CUDA compiler")
        endif()
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        # Target architectures resolve in priority order: TP_CUDA_ARCH_LIST
        # (variable or environment), then a user-provided
        # CMAKE_CUDA_ARCHITECTURES environment value, then runtime detection
        # of the local GPU. The resolved list is converted into nvcc gencode
        # flags by the select_compute_arch helper and applied globally; the
        # per-target CMAKE_CUDA_ARCHITECTURES machinery is switched off so
        # the flags are not emitted twice. The cache variable of that same
        # name is seeded by the language enablement with the compiler's
        # default target -- which predates the double-precision atomics used
        # by the kernels and is rejected by toolkits that dropped the
        # pre-sm_75 targets -- so only an explicit user value is honored.
        if((NOT DEFINED TP_CUDA_ARCH_LIST) AND (DEFINED ENV{TP_CUDA_ARCH_LIST}))
            set(TP_CUDA_ARCH_LIST $ENV{TP_CUDA_ARCH_LIST})
        endif()
        set(TP_CUDA_ARCH_INPUT "")
        if(TP_CUDA_ARCH_LIST)
            set(TP_CUDA_ARCH_INPUT ${TP_CUDA_ARCH_LIST})
        elseif(DEFINED ENV{CMAKE_CUDA_ARCHITECTURES})
            # Accept the CMake spellings: "all"/"all-major" map onto the
            # helper's catalog names, and a bare "86" means 8.6; dotted and
            # name entries pass through untouched.
            foreach(_tp_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
                if(_tp_arch STREQUAL "all")
                    set(_tp_arch "All")
                elseif(_tp_arch STREQUAL "all-major")
                    set(_tp_arch "Common")
                elseif(_tp_arch MATCHES "^([0-9]+)([0-9])([af]?(\\+PTX)?)$")
                    string(REGEX REPLACE "^([0-9]+)([0-9])([af]?(\\+PTX)?)$"
                           "\\1.\\2\\3" _tp_arch "${_tp_arch}")
                endif()
                list(APPEND TP_CUDA_ARCH_INPUT "${_tp_arch}")
            endforeach()
        endif()
        if(NOT TP_CUDA_ARCH_INPUT)
            # Neither knob given: build for the GPUs on this machine.
            set(TP_CUDA_ARCH_INPUT "Auto")
        endif()
        include(select_compute_arch)
        cuda_select_nvcc_arch_flags(TP_CUDA_ARCH_FLAGS ${TP_CUDA_ARCH_INPUT})
        # Keep the catalog as a list for per-source COMPILE_OPTIONS; the
        # space-joined copy is only for diagnostics and the build summary.
        string(REPLACE ";" " " NVCC_ARCH_FLAGS_EXTRA "${TP_CUDA_ARCH_FLAGS}")
        string(REGEX MATCHALL "-gencode" _tp_cuda_gencode_list
               "${NVCC_ARCH_FLAGS_EXTRA}")
        list(LENGTH _tp_cuda_gencode_list _tp_cuda_arch_count)
        # FlashAttention-2 leaves (*_sm80.cu) only target sm_80+ Ampere MMA
        # instructions and account for ~124 heavy translation units.  In
        # multi-architecture release wheels, compiling all 124 leaves for 6
        # separate SASS targets (including sm_75 where FA2 never executes)
        # bloats .nv_fatbin by hundreds of megabytes.  Use a focused sm_80+
        # catalog (8.0;9.0+PTX when >=9.0 is present, else 8.0+PTX) so
        # Ampere/Ada/Hopper execute native SASS with zero JIT and newer
        # Blackwell GPUs JIT once from compute_90 PTX, while single-arch local
        # builds keep the exact requested target.
        if((NOT DEFINED TP_CUDA_FLASH_ARCH_LIST) AND (DEFINED ENV{TP_CUDA_FLASH_ARCH_LIST}))
            set(TP_CUDA_FLASH_ARCH_LIST "$ENV{TP_CUDA_FLASH_ARCH_LIST}")
        endif()
        if(TP_CUDA_FLASH_ARCH_LIST)
            cuda_select_nvcc_arch_flags(TP_CUDA_FLASH_ARCH_FLAGS ${TP_CUDA_FLASH_ARCH_LIST})
        elseif(_tp_cuda_arch_count GREATER 1)
            if(NVCC_ARCH_FLAGS_EXTRA MATCHES "compute_(90|100|110|120)")
                cuda_select_nvcc_arch_flags(TP_CUDA_FLASH_ARCH_FLAGS "8.0;9.0+PTX")
            elseif(NVCC_ARCH_FLAGS_EXTRA MATCHES "compute_(80|86|89)")
                cuda_select_nvcc_arch_flags(TP_CUDA_FLASH_ARCH_FLAGS "8.0+PTX")
            else()
                set(TP_CUDA_FLASH_ARCH_FLAGS "${TP_CUDA_ARCH_FLAGS}")
            endif()
        else()
            set(TP_CUDA_FLASH_ARCH_FLAGS "${TP_CUDA_ARCH_FLAGS}")
        endif()
        string(REPLACE ";" " " NVCC_FLASH_ARCH_FLAGS_EXTRA "${TP_CUDA_FLASH_ARCH_FLAGS}")
        message(STATUS "Added FlashAttention CUDA NVCC flags for: ${NVCC_FLASH_ARCH_FLAGS_EXTRA}")
        # Compress every embedded fatbin image, and on CUDA 13+ select the
        # size-oriented codec by default.  This shrinks both the installed
        # library and multi-architecture wheels substantially.
        option(TP_CUDA_FAST_FATBIN
            "Use speed-oriented fatbin compression for faster local CUDA builds" OFF)
        string(APPEND CMAKE_CUDA_FLAGS " -Xfatbin -compress-all")
        if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
            if(TP_CUDA_FAST_FATBIN)
                string(APPEND CMAKE_CUDA_FLAGS " -compress-mode=speed")
            else()
                string(APPEND CMAKE_CUDA_FLAGS " -compress-mode=size")
            endif()
        endif()
        # Compile gencode targets in parallel (`--threads 2` for multi-arch).
        # Two architecture compiles per translation unit keep four-core 16 GB
        # runners busy while four concurrent frontend/ptxas processes stay
        # well inside 16 GB; the Ninja job pool caps concurrent TUs.
        if(NOT DEFINED TP_CUDA_NVCC_THREADS AND DEFINED ENV{TP_CUDA_NVCC_THREADS})
            set(TP_CUDA_NVCC_THREADS "$ENV{TP_CUDA_NVCC_THREADS}")
        endif()
        if(NOT DEFINED TP_CUDA_NVCC_THREADS)
            if(_tp_cuda_arch_count GREATER 1)
                set(_tp_cuda_nvcc_threads_default 2)
            else()
                set(_tp_cuda_nvcc_threads_default 1)
            endif()
            set(TP_CUDA_NVCC_THREADS "${_tp_cuda_nvcc_threads_default}" CACHE STRING
                "Max concurrent architecture compilations per nvcc invocation")
        endif()
        if(NOT TP_CUDA_NVCC_THREADS MATCHES "^[0-9]+$")
            message(FATAL_ERROR
                "TP_CUDA_NVCC_THREADS must be a positive integer, got '${TP_CUDA_NVCC_THREADS}'")
        elseif(TP_CUDA_NVCC_THREADS LESS 1)
            message(FATAL_ERROR
                "TP_CUDA_NVCC_THREADS must be at least 1, got '${TP_CUDA_NVCC_THREADS}'")
        endif()
        string(APPEND CMAKE_CUDA_FLAGS " --threads ${TP_CUDA_NVCC_THREADS}")
        # Do not append NVCC_ARCH_FLAGS_EXTRA to CMAKE_CUDA_FLAGS: the arch
        # catalog is applied per CUDA source below with the list form in
        # TP_CUDA_ARCH_FLAGS, which also keeps repeated -gencode pairs
        # unambiguous.
        set(CMAKE_CUDA_ARCHITECTURES OFF)
        message(STATUS "Added CUDA NVCC flags for: ${NVCC_ARCH_FLAGS_EXTRA}")
        message(STATUS "CUDA fatbin compression: all; nvcc architecture threads: ${TP_CUDA_NVCC_THREADS}")
        if(MSVC AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
            foreach(_cuda_rule IN ITEMS
                    CMAKE_CUDA_COMPILE_OBJECT
                    CMAKE_CUDA_DEVICE_LINK_LIBRARY
                    CMAKE_CUDA_DEVICE_LINK_EXECUTABLE)
                string(REPLACE
                    "-Xcompiler=-Fd<TARGET_COMPILE_PDB>,-FS"
                    "-Xcompiler=-Fd<TARGET_COMPILE_PDB> -Xcompiler=-FS"
                    _cuda_rule_value "${${_cuda_rule}}")
                set("${_cuda_rule}" "${_cuda_rule_value}")
            endforeach()
        endif()
        # Sources genuinely require C++20 even for nvcc (the split float8
        # headers use
        # requires-clauses).  cmake 3.25's NVIDIA module predates nvcc's
        # -std=c++20 and defines no CUDA20 options, so provide them here;
        # newer cmakes already do this natively and the guards below simply
        # overwrite with identical values.
        list(APPEND CMAKE_CUDA_COMPILE_FEATURES cuda_std_20)
        set(CMAKE_CUDA20_COMPILE_FEATURES cuda_std_20)
        set(CMAKE_CUDA20_STANDARD_COMPILE_OPTION "-std=c++20")
        set(CMAKE_CUDA20_EXTENSION_COMPILE_OPTION "-std=c++20")
        # Add basic CUDA flags
        if(MSVC)
            # Windows/MSVC specific flags
            # Flags are handled via add_compile_options below
        else()
            # Linux/GCC specific flags
            set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler -fPIC")
        endif()
    else()
        message(FATAL_ERROR "CUDA compiler not found. USE_CUDA is ON, so this is a fatal error. Please ensure nvcc is in your PATH or set CMAKE_CUDA_COMPILER.")
    endif()
else()
    message(STATUS "CUDA support explicitly disabled by USE_CUDA=OFF")
endif()

# Find CUDA Toolkit if enabled
if(USE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    if(NOT CMAKE_CUDA_COMPILER_VERSION VERSION_EQUAL CUDAToolkit_VERSION)
        message(FATAL_ERROR
            "CUDA compiler version ${CMAKE_CUDA_COMPILER_VERSION} does not match "
            "CUDA toolkit version ${CUDAToolkit_VERSION}. Set CMAKE_CUDA_COMPILER "
            "and CUDAToolkit_ROOT to the same toolkit installation.")
    endif()
    message(STATUS "Found CUDA Toolkit: ${CUDAToolkit_VERSION}")
        string(APPEND CMAKE_CXX_FLAGS " -DUSE_CUDA")
elseif(USE_METAX)
    # No CUDA toolkit: the device compiler and the CUDA-spelling headers
    # come from the MACA SDK, and every device source is compiled by mxcc
    # through the rules in cmake/LoadMACA.cmake.  The backend macro that
    # tells the compatibility surface apart is set on the targets that
    # consume those headers, next to their compile definitions.
    string(APPEND CMAKE_CXX_FLAGS " -DUSE_CUDA")
    message(STATUS "GPU backend: MACA (${TP_MACA_PATH})")
elseif(USE_COREX)
    # No CUDA toolkit: clang++ from the CoreX SDK compiles the CUDA sources
    # for the ivcore ISA, and the SDK's CUDA-named headers and libraries
    # provide the runtime surface.  The device sources are compiled by the
    # rule in cmake/LoadCOREX.cmake; the host sources use the same headers.
    string(APPEND CMAKE_CXX_FLAGS " -DUSE_CUDA")
    message(STATUS "GPU backend: CoreX (${TP_COREX_PATH})")
elseif(USE_DCU)
    message(STATUS "GPU backend: Hygon DCU DTK ${TP_DCU_VERSION} (${TP_DCU_ROOT}, arch=${TP_DCU_ARCH})")
else()
    message(STATUS "CUDA support disabled by user or not found.")
endif()

# MPS backend (macOS Metal Performance Shaders). Auto-enabled on Apple where
# the Metal frameworks are always present; the backend compiles Objective-C++
# (.mm) sources and links Metal / MetalPerformanceShaders frameworks. The
# DeviceType and dispatch slots already exist, so a CPU build on other
# platforms simply leaves the MPS sources out.
if(NOT DEFINED USE_MPS)
    if(APPLE)
        set(USE_MPS ON)
    else()
        set(USE_MPS OFF)
    endif()
endif()
option(USE_MPS "Enable Apple MPS (Metal) support" ${USE_MPS})
if(USE_MPS)
    if(NOT APPLE)
        message(FATAL_ERROR "USE_MPS is ON but this is not an Apple platform")
    endif()
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    # The guard macro must reach both the C++ translation units (e.g. the
    # CPU copy kernel's MPS branch) and the Objective-C++ backend sources.
    add_compile_definitions(USE_MPS)
    message(STATUS "MPS backend enabled (macOS Metal Performance Shaders)")
else()
    message(STATUS "MPS backend disabled")
endif()

# Check for cuDNN.  Discovery (root hints, CUDA toolkit layout, pip wheel,
# Windows v9 nesting, version parsing, frontend header) lives in
# cmake/Modules/FindCUDNN.cmake; only the enable/bundling policy stays here.
set(USE_CUDNN OFF)
if(USE_ROCM)
    # The AMD backend drives the descriptor-style DNN calls through the
    # compatibility header staged by tools/amd_build, which re-creates the
    # cuDNN-style surface on top of MIOpen.  libMIOpen is already on the link
    # line via LoadHIP; enabling the guard here activates the DNN-backed code
    # paths in the staged sources.
    if(EXISTS "${TP_ROCM_PATH}/lib/libMIOpen.so")
        set(USE_CUDNN ON)
        message(STATUS "AMD backend: DNN support enabled via MIOpen (${TP_ROCM_PATH}/lib/libMIOpen.so)")
    else()
        message(STATUS "MIOpen not found; AMD backend will be built without DNN support.")
    endif()
elseif(USE_DCU)
    if(TP_DCU_HAS_MIOPEN)
        set(USE_CUDNN ON)
        message(STATUS "DCU backend: DNN support enabled via MIOpen (${TP_DCU_LIBRARY_DIR}/libMIOpen.so)")
    else()
        message(STATUS "MIOpen not found; DCU backend will be built without DNN support.")
    endif()
endif()
if(USE_CUDA)
    option(USE_STATIC_CUDNN "Use cuDNN static libraries" OFF)
    if(USE_STATIC_CUDNN)
        set(CUDNN_STATIC ON CACHE BOOL "")
    else()
        set(CUDNN_STATIC OFF CACHE BOOL "")
    endif()

    find_package(CUDNN REQUIRED)
    if(CUDNN_VERSION VERSION_LESS "8.1.0")
        message(FATAL_ERROR "TensorPlay requires cuDNN 8.1 and above.")
    endif()
    set(USE_CUDNN ON)
    message(STATUS "Found cuDNN ${CUDNN_VERSION}: ${CUDNN_INCLUDE_PATH}")
    string(APPEND CMAKE_CXX_FLAGS " -DUSE_CUDNN")
    # The header-only frontend is a build input, not a facility to fall back
    # from: the convolution graph plans are written against it, and a library
    # built without them answers reduced-precision convolutions in another
    # layout than the one the convolutions themselves plan.  The directory is
    # therefore assigned from the vendored copy instead of searched for, and a
    # checkout that lacks it fails here rather than configuring successfully
    # and building something else.
    set(CUDNN_FRONTEND_INCLUDE_DIR
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/cudnn_frontend/include)
    if(NOT EXISTS "${CUDNN_FRONTEND_INCLUDE_DIR}/cudnn_frontend.h")
        message(FATAL_ERROR
            "cuDNN frontend headers are missing from ${CUDNN_FRONTEND_INCLUDE_DIR}.\n"
            "Fetch the pinned copy with:\n"
            "  git submodule update --init third_party/cudnn_frontend")
    endif()
    message(STATUS "Found cuDNN frontend: ${CUDNN_FRONTEND_INCLUDE_DIR}")

    add_library(tp::cudnn INTERFACE IMPORTED)
    target_include_directories(tp::cudnn INTERFACE ${CUDNN_INCLUDE_PATH})
    if(CUDNN_STATIC AND NOT WIN32)
        target_link_options(tp::cudnn INTERFACE
            "-Wl,--exclude-libs,libcudnn_static.a")
    else()
        target_link_libraries(tp::cudnn INTERFACE ${CUDNN_LIBRARY_PATH})
    endif()

    # Install CUDA Runtime Libraries (Windows)
    if(WIN32)
        set(CUDA_BIN_DIR "")
        if(DEFINED CUDAToolkit_BIN_DIR)
            set(CUDA_BIN_DIR "${CUDAToolkit_BIN_DIR}")
        elseif(CMAKE_CUDA_COMPILER)
             get_filename_component(CUDA_BIN_DIR "${CMAKE_CUDA_COMPILER}" DIRECTORY)
        elseif(DEFINED ENV{CUDA_PATH})
             set(CUDA_BIN_DIR "$ENV{CUDA_PATH}/bin")
        else()
            # Try to find CUDA bin directory
            # CUDAToolkit_LIBRARY_DIR usually points to lib/x64
            if(DEFINED CUDAToolkit_LIBRARY_DIR)
                get_filename_component(CUDA_LIB_DIR "${CUDAToolkit_LIBRARY_DIR}" ABSOLUTE)
                get_filename_component(CUDA_ROOT_DIR "${CUDA_LIB_DIR}/../.." ABSOLUTE)
                set(CUDA_BIN_DIR "${CUDA_ROOT_DIR}/bin")
            endif()
        endif()
        
        # Convert to forward slashes for CMake consistency
        file(TO_CMAKE_PATH "${CUDA_BIN_DIR}" CUDA_BIN_DIR)
        
        if(EXISTS "${CUDA_BIN_DIR}")
            message(STATUS "Found CUDA bin dir: ${CUDA_BIN_DIR}")
            
            # List of DLLs to bundle
            # The wheel must carry every runtime DLL behind the import
            # libraries linked into p10 and _C (nvjpeg backs the image IO
            # bindings); users' machines have no toolkit.
            # We use glob to find versioned DLLs (e.g. cublas64_11.dll)
            set(CUDA_DLL_PATTERNS
                "cudart64_*.dll"
                "cublas64_*.dll"
                "cublasLt64_*.dll"
                "cufft64_*.dll"
                "cusolver64_*.dll"
                "cusparse64_*.dll"
                "nvrtc*64_*.dll"
                "nvJitLink_*.dll"
                "nvjpeg64_*.dll"
            )
            
            foreach(PATTERN ${CUDA_DLL_PATTERNS})
                file(GLOB CUDA_DLLS "${CUDA_BIN_DIR}/${PATTERN}")
                if(NOT CUDA_DLLS)
                     # Try x64 subdirectory (seen in CUDA 13.0+)
                     file(GLOB CUDA_DLLS "${CUDA_BIN_DIR}/x64/${PATTERN}")
                endif()
                # Skip NVIDIA's duplicate alternate NVRTC binary (e.g.
                # nvrtc64_130_0.alt.dll, ~110 MB) matched by nvrtc*64_*.dll.
                list(FILTER CUDA_DLLS EXCLUDE REGEX "\\.alt\\.dll$")

                if(CUDA_DLLS)
                    foreach(DLL ${CUDA_DLLS})
                        # Install to package lib directory
                        install(FILES ${DLL} DESTINATION tensorplay/lib)
                        # Also copy to source for local dev
                        file(COPY ${DLL} DESTINATION ${CMAKE_SOURCE_DIR}/tensorplay/lib)
                        message(STATUS "  - Bundling CUDA DLL: ${DLL}")
                    endforeach()
                else()
                    message(STATUS "  - No match for pattern ${PATTERN} in ${CUDA_BIN_DIR}")
                endif()
            endforeach()
        else()
            message(WARNING "Could not determine CUDA bin directory. CUDAToolkit_LIBRARY_DIR=${CUDAToolkit_LIBRARY_DIR}")
        endif()
    endif()

    # On Windows, bundle the cuDNN runtime DLLs the build links against;
    # the wheel must import on machines with no toolkit on PATH.
    if(WIN32 AND USE_CUDNN)
        get_filename_component(CUDNN_LIB_DIR "${CUDNN_LIBRARY}" DIRECTORY)
        # Handle v9.x structure: lib/13.1/x64 -> ../../../bin/13.1
        # Or standard: lib/x64 -> ../../bin

        # Try to find root by going up until we find 'bin'
        get_filename_component(CUDNN_ROOT_V9 "${CUDNN_LIB_DIR}/../../.." ABSOLUTE)
        get_filename_component(CUDNN_ROOT_STD "${CUDNN_LIB_DIR}/../.." ABSOLUTE)
        # Wheel-package layout: bin/ sits next to lib/
        get_filename_component(CUDNN_ROOT_PKG "${CUDNN_LIB_DIR}/.." ABSOLUTE)

        set(CUDNN_DLLS "")

        if(CUDNN_ROOT AND EXISTS "${CUDNN_ROOT}/bin")
            file(GLOB CUDNN_DLLS "${CUDNN_ROOT}/bin/cudnn*.dll")
        elseif(DEFINED ENV{CUDNN_ROOT} AND EXISTS "$ENV{CUDNN_ROOT}/bin")
            file(GLOB CUDNN_DLLS "$ENV{CUDNN_ROOT}/bin/cudnn*.dll")
        elseif(EXISTS "${CUDNN_ROOT_V9}/bin/13.1")
            file(GLOB CUDNN_DLLS "${CUDNN_ROOT_V9}/bin/13.1/cudnn*.dll")
        elseif(EXISTS "${CUDNN_ROOT_STD}/bin")
            file(GLOB CUDNN_DLLS "${CUDNN_ROOT_STD}/bin/cudnn*.dll")
        elseif(EXISTS "${CUDNN_ROOT_PKG}/bin")
            file(GLOB CUDNN_DLLS "${CUDNN_ROOT_PKG}/bin/cudnn*.dll")
        endif()

        if(NOT CUDNN_DLLS)
            # Fallback: try to find adjacent to lib if flattened, or in typical paths
            file(GLOB CUDNN_DLLS "${CUDNN_LIB_DIR}/*.dll")
        endif()

        if(NOT CUDNN_DLLS)
            message(WARNING
                "No cuDNN runtime DLLs found to bundle; the wheel will fail "
                "to import where cuDNN is not on PATH "
                "(CUDNN_LIBRARY=${CUDNN_LIBRARY})")
        endif()

        # Skip cudnn_adv (~222 MB raw / ~159 MB compressed): legacy RNN/CTC/MHA
        # sub-library never called by TensorPlay (cudnn64_9 loads sub-libraries
        # lazily on demand).
        list(FILTER CUDNN_DLLS EXCLUDE REGEX "cudnn_adv[^/\\\\]*\\.dll$")

        foreach(DLL ${CUDNN_DLLS})
            file(COPY ${DLL} DESTINATION ${CMAKE_BINARY_DIR}/bin)
            file(COPY ${DLL} DESTINATION ${CMAKE_SOURCE_DIR}/tensorplay/lib)
            install(FILES ${DLL} DESTINATION tensorplay/lib)
            message(STATUS "  - Bundling cuDNN DLL: ${DLL}")
        endforeach()
    endif()
endif()

if(WIN32)
    # Apply C++ standard only to C++ files (CUDA has its own standard setting)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/std:c++20>)
    
    if(MSVC)
        # Common MSVC flags for both CXX and CUDA (Host)
        # /EHsc: Enable exceptions
        # /wd...: Suppress warnings
        # /MP: Multi-processor compilation
        # /Gm-: Disable minimal rebuild
        # /Zc:preprocessor: standard-conforming preprocessor required by CUDA 13.2+ CCCL
        # /wd5105: silence benign macro-expansion warnings in older Windows SDK headers
        set(MSVC_COMMON_FLAGS /EHsc /bigobj /Zc:preprocessor /wd5105 /wd4251 /wd4275 /wd4819 /MP /Gm-)
        # /MP tells cl to expect several input files; nvcc's host compile
        # always passes exactly one, so the flag must stay CXX-only.
        set(MSVC_CUDA_HOST_FLAGS /EHsc /bigobj /Zc:preprocessor /wd5105 /wd4251 /wd4275 /wd4819 /Gm-)
        # MSVC logs these classes on nearly every third-party template
        # instantiation; none of them is actionable in our code here:
        # 4624 implicitly-deleted destructor, 4068 unknown pragma,
        # 4067 unexpected tokens after a directive, 4267 size_t width,
        # 4661 unsatisfied explicit instantiation, 4717 recursive control
        # paths, 4244/4804 numeric conversions, 4273 dll-linkage.
        set(MSVC_SUPPRESSED_WARNINGS
            /wd4624 /wd4068 /wd4067 /wd4267 /wd4661 /wd4717
            /wd4244 /wd4804 /wd4273)
        list(APPEND MSVC_COMMON_FLAGS ${MSVC_SUPPRESSED_WARNINGS})
        list(APPEND MSVC_CUDA_HOST_FLAGS ${MSVC_SUPPRESSED_WARNINGS})
        # M_PI and friends are gated behind this define on MSVC, for both
        # C++ sources and .cu sources (device code shares the host headers).
        add_compile_definitions($<$<COMPILE_LANGUAGE:CXX,CUDA>:_USE_MATH_DEFINES>)
        # windows.h must not inject the min/max macros (they break
        # std::min/std::max call sites) nor the full Win32 declaration set.
        add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
        set(MSVC_REL_FLAGS /O2 /arch:AVX2)
        
        foreach(FLAG ${MSVC_COMMON_FLAGS})
            add_compile_options($<$<COMPILE_LANGUAGE:CXX>:${FLAG}>)
        endforeach()
        foreach(FLAG ${MSVC_CUDA_HOST_FLAGS})
            add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${FLAG}>)
        endforeach()
        
        # Release flags
        foreach(FLAG ${MSVC_REL_FLAGS})
            add_compile_options($<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:${FLAG}>)
            add_compile_options($<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-Xcompiler=${FLAG}>)
        endforeach()
        
        # Suppress NVCC (EDG) frontend warnings on Windows
        # 1394: field of class type without a DLL interface used in a class with a DLL interface
        # 1388: base class dllexport/dllimport specification differs from that of the derived class
        # Note: Use CMAKE_CUDA_FLAGS to avoid list splitting issues with commas in add_compile_options
        # Quote the argument to handle the comma correctly in MSBuild/Command line
        # set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcudafe \"--diag_suppress=1394,1388\"")

    endif()
else()
    # Diagnostics: the -Wno-* list keeps noisy-but-harmless classes out of
    # the build log. Callback-style internal interfaces legitimately leave
    # parameters unused; array-bounds / strict-overflow / strict-aliasing
    # fire false positives on our vector headers and generated code.
    string(APPEND CMAKE_CXX_FLAGS " -std=c++20 -O3 -Wall -Wextra")
    string(APPEND CMAKE_CXX_FLAGS " -Wno-unused-parameter")
    string(APPEND CMAKE_CXX_FLAGS " -Wno-missing-field-initializers")
    string(APPEND CMAKE_CXX_FLAGS " -Wno-array-bounds")
    string(APPEND CMAKE_CXX_FLAGS " -Wno-unknown-pragmas")
    string(APPEND CMAKE_CXX_FLAGS " -Wno-strict-overflow")
    string(APPEND CMAKE_CXX_FLAGS " -Wno-strict-aliasing")
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
        string(APPEND CMAKE_CXX_FLAGS " -fPIC")
    endif()
    if(APPLE AND TP_MACOS_FAST_DEV)
        # Applied via add_compile_options so -O2 follows CMAKE_CXX_FLAGS_RELEASE
        # (-O3) uniformly across pure-C++ TUs (preserving PCH consistency) while
        # per-source -O1 on generated forwarding shards still takes precedence
        # and OBJCXX MPS kernels stay at -O3.
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-O2>)
    endif()
    if(APPLE AND USE_MPS)
        string(APPEND CMAKE_OBJCXX_FLAGS
            " -std=c++20 -Wall -Wextra"
            " -Wno-unused-parameter"
            " -Wno-missing-field-initializers"
            " -Wno-unknown-pragmas"
            " -Wno-deprecated-declarations"
            " -Wno-objc-property-no-attribute")
        if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
            string(APPEND CMAKE_OBJCXX_FLAGS " -O3")
        endif()
    endif()
endif()

option(WERROR "Treat compiler warnings as errors" OFF)
if(WERROR)
    if(MSVC)
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/WX>)
        if(USE_CUDA)
            add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/WX>)
        endif()
    else()
        string(APPEND CMAKE_CXX_FLAGS " -Werror")
        if(USE_CUDA)
            add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror>)
        endif()
    endif()
endif()

# Vendored trees compile with the toolchain's default diagnostic level: the
# project warning flags target our own sources, and third-party code would
# only flood the build log with noise nobody acts on here.
macro(tp_add_third_party DIRECTORY)
    set(_TP_CXX_FLAGS_SAVED "${CMAKE_CXX_FLAGS}")
    if(MSVC)
        string(APPEND CMAKE_CXX_FLAGS " /w")
    else()
        string(APPEND CMAKE_CXX_FLAGS " -w")
    endif()
    add_subdirectory(${DIRECTORY} ${ARGN})
    set(CMAKE_CXX_FLAGS "${_TP_CXX_FLAGS_SAVED}")
endmacro()

set(_tp_ccache_default OFF)
set(_tp_ccache_hints
    "$ENV{HOME}/.local/bin"
    "$ENV{HOME}/tensorplay-work/bin"
    "/tmp/tp-venv/bin"
    "/opt/homebrew/bin"
    "/usr/local/bin")
if("$ENV{TP_CACHE_BACKEND}" STREQUAL "ccache")
    set(_tp_ccache_default ON)
elseif((USE_DCU OR APPLE) AND NOT "$ENV{TP_S3_CACHE}" STREQUAL "1" AND NOT DEFINED ENV{SCCACHE_BUCKET})
    find_program(_tp_ccache_probe ccache HINTS ${_tp_ccache_hints})
    if(_tp_ccache_probe)
        set(_tp_ccache_default ON)
    endif()
endif()
option(USE_CCACHE "Speed up rebuilds with ccache when found (preserves depfiles on C++/OBJCXX/CUDA/HIP hits)" ${_tp_ccache_default})
option(USE_SCCACHE "Speed up rebuilds with the sccache compiler launcher when found" ON)
if((USE_DCU OR APPLE) AND NOT MSVC AND NOT "$ENV{TP_S3_CACHE}" STREQUAL "1" AND NOT DEFINED ENV{SCCACHE_BUCKET})
    set(_tp_pch_default ON)
else()
    set(_tp_pch_default OFF)
endif()
option(TP_USE_PCH "Use precompiled headers for pure-C++ p10 and ObjC++ p10_mps translation units" ${_tp_pch_default})
set(_tp_launcher_configured FALSE)
if(USE_CCACHE)
    find_program(CCACHE_EXECUTABLE ccache HINTS ${_tp_ccache_hints})
    if(CCACHE_EXECUTABLE)
        if(USE_DCU OR APPLE OR TP_USE_PCH)
            set(_tp_ccache_cmd
                "${CMAKE_COMMAND};-E;env;CCACHE_COMPILERCHECK=content;CCACHE_PCH_EXTSUM=true;CCACHE_SLOPPINESS=pch_defines,time_macros,include_file_mtime,include_file_ctime;${CCACHE_EXECUTABLE}")
        else()
            set(_tp_ccache_cmd "${CCACHE_EXECUTABLE}")
        endif()
        foreach(_LANG C CXX OBJCXX CUDA HIP)
            set(CMAKE_${_LANG}_COMPILER_LAUNCHER
                "${_tp_ccache_cmd}"
                CACHE STRING "${_LANG} compiler launcher" FORCE)
        endforeach()
        if(USE_CUDA)
            set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES 0)
            set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_LIBRARIES 0)
            set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_OBJECTS 0)
        endif()
        if(USE_ROCM OR USE_DCU)
            set(CMAKE_HIP_USE_RESPONSE_FILE_FOR_INCLUDES 0)
            set(CMAKE_HIP_USE_RESPONSE_FILE_FOR_LIBRARIES 0)
            set(CMAKE_HIP_USE_RESPONSE_FILE_FOR_OBJECTS 0)
        endif()
        set(_tp_launcher_configured TRUE)
        message(STATUS "Compiler cache enabled: ccache (${CCACHE_EXECUTABLE})")
    else()
        message(STATUS "USE_CCACHE=ON but ccache not found; falling back.")
    endif()
endif()
if(NOT _tp_launcher_configured AND USE_SCCACHE)
    find_program(SCCACHE_EXECUTABLE sccache)
    if(SCCACHE_EXECUTABLE)
        foreach(_LANG C CXX OBJCXX CUDA HIP)
            set(CMAKE_${_LANG}_COMPILER_LAUNCHER
                "${SCCACHE_EXECUTABLE}"
                CACHE STRING "${_LANG} compiler launcher")
        endforeach()
        if(USE_CUDA)
            set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES 0)
            set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_LIBRARIES 0)
            set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_OBJECTS 0)
        endif()
        if(USE_ROCM OR USE_DCU)
            set(CMAKE_HIP_USE_RESPONSE_FILE_FOR_INCLUDES 0)
            set(CMAKE_HIP_USE_RESPONSE_FILE_FOR_LIBRARIES 0)
            set(CMAKE_HIP_USE_RESPONSE_FILE_FOR_OBJECTS 0)
        endif()
    else()
        message(STATUS
            "sccache not found; builds will not be cached.")
    endif()
endif()

# Fast linker auto-detection on Linux (mold -> ld.lld -> ld.gold --threads).
# MACA and CoreX supply custom fatbin linker scripts written for GNU ld, so
# they stay off this path.
if(LINUX AND NOT USE_METAX AND NOT USE_COREX)
    set(_tp_fast_linker_default ON)
else()
    set(_tp_fast_linker_default OFF)
endif()
option(TP_USE_FAST_LINKER "Use a fast linker (mold/lld/gold) when available" ${_tp_fast_linker_default})
if(TP_USE_FAST_LINKER AND NOT WIN32 AND NOT APPLE AND NOT USE_METAX AND NOT USE_COREX)
    include(CheckLinkerFlag)
    set(_tp_lld_hints "")
    if(USE_DCU AND TP_DCU_ROOT)
        list(APPEND _tp_lld_hints "${TP_DCU_ROOT}/llvm/bin" "${TP_DCU_ROOT}/dcc/bin")
    endif()
    find_program(TP_MOLD_EXECUTABLE mold)
    find_program(TP_LLD_EXECUTABLE ld.lld HINTS ${_tp_lld_hints})
    find_program(TP_GOLD_EXECUTABLE ld.gold)
    set(_tp_selected_linker "")
    if(TP_MOLD_EXECUTABLE)
        check_linker_flag(CXX "-fuse-ld=mold" TP_HAVE_MOLD_FLAG)
        if(TP_HAVE_MOLD_FLAG)
            add_link_options($<$<LINK_LANGUAGE:CXX>:-fuse-ld=mold>)
            if(USE_ROCM OR USE_DCU)
                add_link_options($<$<LINK_LANGUAGE:HIP>:-fuse-ld=mold>)
            endif()
            set(_tp_selected_linker "mold (${TP_MOLD_EXECUTABLE})")
        endif()
    endif()
    if(NOT _tp_selected_linker AND TP_LLD_EXECUTABLE)
        get_filename_component(_tp_lld_dir "${TP_LLD_EXECUTABLE}" DIRECTORY)
        check_linker_flag(CXX "-B${_tp_lld_dir};-fuse-ld=lld;-Wl,--threads=0" TP_HAVE_LLD_THREADS_FLAG)
        if(TP_HAVE_LLD_THREADS_FLAG)
            add_link_options(
                $<$<LINK_LANGUAGE:CXX>:-B${_tp_lld_dir}>
                $<$<LINK_LANGUAGE:CXX>:-fuse-ld=lld>
                $<$<LINK_LANGUAGE:CXX>:-Wl,--threads=0>)
            if(USE_ROCM OR USE_DCU)
                add_link_options(
                    $<$<LINK_LANGUAGE:HIP>:-fuse-ld=lld>
                    $<$<LINK_LANGUAGE:HIP>:-Wl,--threads=0>)
            endif()
            set(_tp_selected_linker "lld (${TP_LLD_EXECUTABLE}, --threads=0)")
        else()
            check_linker_flag(CXX "-B${_tp_lld_dir};-fuse-ld=lld" TP_HAVE_LLD_FLAG)
            if(TP_HAVE_LLD_FLAG)
                add_link_options(
                    $<$<LINK_LANGUAGE:CXX>:-B${_tp_lld_dir}>
                    $<$<LINK_LANGUAGE:CXX>:-fuse-ld=lld>)
                if(USE_ROCM OR USE_DCU)
                    add_link_options($<$<LINK_LANGUAGE:HIP>:-fuse-ld=lld>)
                endif()
                set(_tp_selected_linker "lld (${TP_LLD_EXECUTABLE})")
            endif()
        endif()
    endif()
    if(NOT _tp_selected_linker AND TP_GOLD_EXECUTABLE)
        check_linker_flag(CXX "-fuse-ld=gold;-Wl,--threads" TP_HAVE_GOLD_FLAG)
        if(TP_HAVE_GOLD_FLAG)
            add_link_options(
                $<$<LINK_LANGUAGE:CXX>:-fuse-ld=gold>
                $<$<LINK_LANGUAGE:CXX>:-Wl,--threads>)
            set(_tp_selected_linker "gold (${TP_GOLD_EXECUTABLE}, --threads)")
        endif()
    endif()
    if(_tp_selected_linker)
        message(STATUS "Fast linker enabled: ${_tp_selected_linker}")
    else()
        message(STATUS "Fast linker not available; using default system linker")
    endif()
endif()

# Windows MSVC fast linker: prefer multi-threaded lld-link when installed
# (preinstalled at C:/Program Files/LLVM/bin on GitHub-hosted windows-2022
# runners) to avoid single-threaded link.exe bottlenecks on large _C/p10 links.
option(TP_USE_LLD_LINK "Use lld-link on MSVC builds when available for faster linking" ON)
if(MSVC AND TP_USE_LLD_LINK)
    set(_tp_lld_link_hints "C:/Program Files/LLVM/bin")
    if(DEFINED ENV{VSINSTALLDIR} AND NOT "$ENV{VSINSTALLDIR}" STREQUAL "")
        list(APPEND _tp_lld_link_hints "$ENV{VSINSTALLDIR}/VC/Tools/Llvm/x64/bin")
    endif()
    find_program(TP_LLD_LINK_EXECUTABLE lld-link HINTS ${_tp_lld_link_hints})
    if(TP_LLD_LINK_EXECUTABLE)
        set(CMAKE_LINKER "${TP_LLD_LINK_EXECUTABLE}" CACHE FILEPATH "Linker" FORCE)
        message(STATUS "Fast linker enabled: lld-link (${TP_LLD_LINK_EXECUTABLE})")
    else()
        message(STATUS "lld-link not found; using default MSVC link.exe")
    endif()
endif()

# Ninja job pools: serialize heavy links (link=1) and bound concurrent CUDA
# compiles based on physical RAM and CPU cores so smaller hosts never thrash
# swap while high-core/high-RAM hosts saturate compilation.
if(CMAKE_GENERATOR MATCHES "Ninja")
    if(NOT DEFINED TP_CUDA_COMPILE_JOBS AND DEFINED ENV{TP_CUDA_COMPILE_JOBS}
       AND NOT "$ENV{TP_CUDA_COMPILE_JOBS}" STREQUAL "")
        set(TP_CUDA_COMPILE_JOBS "$ENV{TP_CUDA_COMPILE_JOBS}" CACHE STRING
            "Max concurrent CUDA compile jobs in Ninja cuda_compile pool")
    endif()
    if(NOT DEFINED TP_CUDA_COMPILE_JOBS)
        cmake_host_system_information(RESULT _tp_mem_mib QUERY TOTAL_PHYSICAL_MEMORY)
        cmake_host_system_information(RESULT _tp_nproc QUERY NUMBER_OF_LOGICAL_CORES)
        # Reserve ~6 GiB for OS + concurrent flash_attention_compile pool, and
        # budget ~4.5 GiB per standard nvcc worker to prevent OOM kills on
        # 16-32 GiB hosts while saturating higher-RAM machines.
        math(EXPR _tp_cuda_jobs "(${_tp_mem_mib} - 6144) / 4608")
        if(_tp_cuda_jobs LESS 1)
            set(_tp_cuda_jobs 1)
        endif()
        if(_tp_nproc GREATER 0 AND _tp_cuda_jobs GREATER _tp_nproc)
            set(_tp_cuda_jobs "${_tp_nproc}")
        endif()
        if(_tp_cuda_jobs GREATER 16)
            set(_tp_cuda_jobs 16)
        endif()
        set(TP_CUDA_COMPILE_JOBS "${_tp_cuda_jobs}" CACHE STRING
            "Max concurrent CUDA compile jobs in Ninja cuda_compile pool")
    endif()
    if(NOT TP_CUDA_COMPILE_JOBS MATCHES "^[0-9]+$" OR TP_CUDA_COMPILE_JOBS LESS 1)
        message(FATAL_ERROR
            "TP_CUDA_COMPILE_JOBS must be a positive integer, got '${TP_CUDA_COMPILE_JOBS}'")
    endif()
    # The fused attention leaves are the largest CUDA translation units
    # (several GB of peak compiler memory each).  Give them their own pool
    # (overridable via FLASH_ATTENTION_MAX_JOBS), so the rest of the build
    # is not throttled to two jobs while the heavy leaves cannot run
    # unboundedly on a 16 GB hosted runner.
    if(NOT DEFINED TP_FLASH_ATTENTION_COMPILE_JOBS AND DEFINED ENV{FLASH_ATTENTION_MAX_JOBS}
       AND NOT "$ENV{FLASH_ATTENTION_MAX_JOBS}" STREQUAL "")
        set(TP_FLASH_ATTENTION_COMPILE_JOBS "$ENV{FLASH_ATTENTION_MAX_JOBS}")
    endif()
    if(NOT DEFINED TP_FLASH_ATTENTION_COMPILE_JOBS)
        set(TP_FLASH_ATTENTION_COMPILE_JOBS 2)
    endif()
    if(NOT TP_FLASH_ATTENTION_COMPILE_JOBS MATCHES "^[0-9]+$" OR TP_FLASH_ATTENTION_COMPILE_JOBS LESS 1)
        message(FATAL_ERROR
            "FLASH_ATTENTION_MAX_JOBS/TP_FLASH_ATTENTION_COMPILE_JOBS must be a positive integer, got '${TP_FLASH_ATTENTION_COMPILE_JOBS}'")
    endif()
    set(TP_FLASH_ATTENTION_COMPILE_JOBS "${TP_FLASH_ATTENTION_COMPILE_JOBS}" CACHE STRING
        "Max concurrent fused-attention CUDA compilations in Ninja flash_attention_compile pool")
    set_property(GLOBAL APPEND PROPERTY JOB_POOLS
        "link=1"
        "cuda_compile=${TP_CUDA_COMPILE_JOBS}"
        "flash_attention_compile=${TP_FLASH_ATTENTION_COMPILE_JOBS}")
    message(STATUS "Ninja job pools configured: link=1, cuda_compile=${TP_CUDA_COMPILE_JOBS}, flash_attention_compile=${TP_FLASH_ATTENTION_COMPILE_JOBS}")
endif()

include_directories(include)

# Nanobind requires "Python" package to be found first
find_package(Python COMPONENTS Interpreter Development REQUIRED)

# Derive Python Root if not set
if(NOT DEFINED Python_ROOT_DIR)
    get_filename_component(PYTHON_BIN_DIR "${Python_EXECUTABLE}" DIRECTORY)
    # Check if executable is in Scripts or bin or root
    if(EXISTS "${PYTHON_BIN_DIR}/python.exe" OR EXISTS "${PYTHON_BIN_DIR}/python")
        set(Python_ROOT_DIR "${PYTHON_BIN_DIR}")
    endif()
endif()
message(STATUS "Python Root: ${Python_ROOT_DIR}")

# Code generation variables
if(NOT DEFINED GEN_BASE_DIR)
    set(GEN_BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/build/generated")
endif()
set(GEN_INCLUDE_DIR "${GEN_BASE_DIR}/tensorplay/ops")
set(GEN_HEADER "${GEN_INCLUDE_DIR}/TensorGenerated.h")
set(GEN_CPP "")
foreach(_tp_shard RANGE 0 15)
    list(APPEND GEN_CPP "${GEN_INCLUDE_DIR}/TensorGenerated_${_tp_shard}.cpp")
endforeach()
set(GEN_BINDINGS_HEADER "${GEN_INCLUDE_DIR}/TensorBindingsGenerated.h")
set(GEN_CPYTHON_HEADER "${GEN_INCLUDE_DIR}/TensorCPythonGenerated.h")
set(GEN_CPYTHON_CPPS "")
foreach(_tp_shard RANGE 0 31)
    list(APPEND GEN_CPYTHON_CPPS "${GEN_INCLUDE_DIR}/TensorCPythonGenerated_${_tp_shard}.cpp")
endforeach()
set(GEN_AUTOGRAD_NODES_H "${GEN_INCLUDE_DIR}/AutogradNodesGenerated.h")
set(GEN_TPX_OPS_H "${GEN_INCLUDE_DIR}/TPXOpsGenerated.h")
set(GEN_TPX_OPS_CPP "")
foreach(_tp_shard RANGE 0 15)
    list(APPEND GEN_TPX_OPS_CPP "${GEN_INCLUDE_DIR}/TPXOpsGenerated_${_tp_shard}.cpp")
endforeach()
set(GEN_TPX_AUTOGRAD_REG_CPP "${GEN_INCLUDE_DIR}/TPXAutogradRegistration.cpp")
set(GEN_AUTOCAST_CPP "${GEN_INCLUDE_DIR}/AutocastGenerated.cpp")
set(GEN_TPX_REDISPATCH_H "${GEN_INCLUDE_DIR}/TensorRedispatchGenerated.h")
set(GEN_STRUCTURED_H "${GEN_INCLUDE_DIR}/StructuredGenerated.h")
set(GEN_PYTHON_DISPATCH_CPP "")
foreach(_tp_shard RANGE 0 7)
    list(APPEND GEN_PYTHON_DISPATCH_CPP "${GEN_INCLUDE_DIR}/PythonDispatchGenerated_${_tp_shard}.cpp")
endforeach()
set(GEN_KERNEL_SIGNATURES_H "${GEN_INCLUDE_DIR}/KernelSignatures.h")
set(GEN_HOST_FALLBACK_H "${GEN_INCLUDE_DIR}/HostFallbackSchemas.h")

# Python Interface Stub Generation
if(NOT DEFINED TP_PACKAGE_DIR)
    set(TP_PACKAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tensorplay")
endif()

# Generate tensorplay/version.py from version.txt + git metadata
set(TP_VERSION_PY "${TP_PACKAGE_DIR}/version.py")
# The recorded identity is the version base plus the tag or commit the tree
# sits on, and neither of those is a file the rule can watch: a checkout that
# moves between builds changes no dependency of the rule, so a rule keyed on
# file timestamps ships the identity an earlier build of the same tree wrote.
# Regenerate on every build instead.
set(TP_EFFECTIVE_CUDA_VERSION "${CUDAToolkit_VERSION}")
if(USE_COREX AND TP_COREX_CUDA_VERSION)
    set(TP_EFFECTIVE_CUDA_VERSION "${TP_COREX_CUDA_VERSION}")
elseif(USE_METAX AND TP_MACA_CUDA_VERSION)
    set(TP_EFFECTIVE_CUDA_VERSION "${TP_MACA_CUDA_VERSION}")
endif()
string(REPLACE ";" "," TP_DCU_ARCH_STR "${TP_DCU_ARCH}")
# Multi-arch lists contain commas, which cannot be embedded directly in a
# generator expression (the comma separates its arguments). Resolve the
# configure-time value once and pass it as a quoted single argument.
set(TP_DCU_ARCH_ARG "")
if(USE_DCU)
    set(TP_DCU_ARCH_ARG "${TP_DCU_ARCH_STR}")
endif()
add_custom_target(
    gen_tensorplay_version ALL
    COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
            ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_tensorplay_version.py
            --is-debug $<IF:$<CONFIG:Debug>,1,0>
            --cuda-version $<IF:$<BOOL:${TP_EFFECTIVE_CUDA_VERSION}>,${TP_EFFECTIVE_CUDA_VERSION},>
            --hip-version $<IF:$<BOOL:${TP_HIP_VERSION}>,${TP_HIP_VERSION},>
            --rocm-version $<IF:$<BOOL:${TP_ROCM_VERSION}>,${TP_ROCM_VERSION},>
            --corex-version $<IF:$<BOOL:${TP_COREX_VERSION}>,${TP_COREX_VERSION},>
            --corex-arch $<IF:$<BOOL:${USE_COREX}>,${TP_COREX_DEVICE_ARCH},>
            --metax-version $<IF:$<BOOL:${TP_MACA_VERSION}>,${TP_MACA_VERSION},>
            --metax-arch $<IF:$<BOOL:${USE_METAX}>,${TP_MACA_DEVICE_ARCH},>
            --metax-stack $<IF:$<BOOL:${USE_METAX}>,${TP_MACA_STACK},>
            --dcu-version $<IF:$<BOOL:${TP_DCU_VERSION}>,${TP_DCU_VERSION},>
            --dcu-arch "${TP_DCU_ARCH_ARG}"
    BYPRODUCTS ${TP_VERSION_PY}
    COMMENT "Regenerating tensorplay/version.py"
)

# Add a custom target to ensure code generation runs before library building
add_custom_target(generate_code DEPENDS ${GEN_HEADER} ${GEN_CPP} ${GEN_CPYTHON_HEADER} ${GEN_CPYTHON_CPPS} ${GEN_KERNEL_SIGNATURES_H} ${GEN_HOST_FALLBACK_H} ${GEN_TPX_OPS_CPP} ${GEN_TPX_AUTOGRAD_REG_CPP} ${GEN_AUTOCAST_CPP} ${GEN_TPX_REDISPATCH_H} ${GEN_STRUCTURED_H} ${GEN_PYTHON_DISPATCH_CPP})
add_dependencies(generate_code gen_tensorplay_version)

include_directories(${GEN_BASE_DIR})

# pybind11 via pip installation
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
  OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
find_package(pybind11 CONFIG REQUIRED)

# --- Compute Backend Selection ---
set(_tp_omp_lib_dir "")
if(APPLE AND NOT OpenMP_CXX_FOUND)
    set(_tp_omp_candidates "")
    if(DEFINED OMP_PREFIX AND NOT "${OMP_PREFIX}" STREQUAL "")
        list(APPEND _tp_omp_candidates "${OMP_PREFIX}")
    elseif(DEFINED ENV{OMP_PREFIX} AND NOT "$ENV{OMP_PREFIX}" STREQUAL "")
        list(APPEND _tp_omp_candidates "$ENV{OMP_PREFIX}")
    endif()
    list(APPEND _tp_omp_candidates
        "$ENV{HOME}/.local/llvm-openmp"
        "/opt/llvm-openmp")
    foreach(_tp_omp_dir IN LISTS _tp_omp_candidates)
        if(EXISTS "${_tp_omp_dir}/include/omp.h" AND EXISTS "${_tp_omp_dir}/lib/libomp.dylib")
            set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${_tp_omp_dir}/include" CACHE STRING "" FORCE)
            set(OpenMP_CXX_LIB_NAMES "omp" CACHE STRING "" FORCE)
            set(OpenMP_omp_LIBRARY "${_tp_omp_dir}/lib/libomp.dylib" CACHE FILEPATH "" FORCE)
            set(_tp_omp_lib_dir "${_tp_omp_dir}/lib")
            message(STATUS "Using macOS OpenMP prefix: ${_tp_omp_dir}")
            break()
        endif()
    endforeach()
endif()
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    message(STATUS "Found OpenMP")
    # Apply OpenMP flags only to CXX files directly
    # For CUDA, pass them to the host compiler via -Xcompiler
    string(APPEND CMAKE_CXX_FLAGS " ${OpenMP_CXX_FLAGS}")
    
    if(MSVC)
        # MSVC flag is usually -openmp or /openmp
        # Use -Xcompiler to pass flags to host compiler from nvcc
        add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/openmp>)
    else()
        # GCC/Clang flag is -fopenmp
        add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OpenMP_CXX_FLAGS}>)
    endif()
endif()

# --- OneAPI Configuration ---
if(WIN32)
    set(ONEAPI_ROOT "C:/Program Files (x86)/Intel/oneAPI")
    if(EXISTS "${ONEAPI_ROOT}")
        message(STATUS "Found OneAPI Root: ${ONEAPI_ROOT}")
        # Add OneAPI root to prefix path so find_package can locate config files
        # OneDNN config: <root>/dnnl/latest/lib/cmake/dnnl
        # MKL config: <root>/mkl/latest/lib/cmake/mkl
        list(APPEND CMAKE_PREFIX_PATH "${ONEAPI_ROOT}")
    endif()
else()
    # Linux/macOS: honor ONEAPI_ROOT, else the default install location, so
    # find_package(MKL CONFIG) can discover a system oneAPI install.
    if(NOT DEFINED ENV{ONEAPI_ROOT} AND EXISTS "/opt/intel/oneapi")
        set(ENV{ONEAPI_ROOT} "/opt/intel/oneapi")
    endif()
    if(DEFINED ENV{ONEAPI_ROOT} AND EXISTS "$ENV{ONEAPI_ROOT}")
        message(STATUS "Found OneAPI Root: $ENV{ONEAPI_ROOT}")
        list(APPEND CMAKE_PREFIX_PATH "$ENV{ONEAPI_ROOT}/mkl/latest"
                                      "$ENV{ONEAPI_ROOT}/dnnl/latest")
    endif()
endif()

option(USE_BLAS "Enable BLAS linear algebra acceleration" ON)

# Vulkan backend: enabled when the full toolchain can be located.  The
# loader is linked from the system; headers are vendored under
# third_party/vulkan-headers and the GLSL compiler is vendored under
# tools/bin/glslangValidator, so no Vulkan SDK install is required.
# The loader probe accepts the versioned runtime library too: machines
# with driver stacks routinely lack the unversioned development symlink,
# and linking the versioned soname produces the same runtime dependency.
# Auto-detection requires every piece (loader, headers, GLSL compiler) so
# a partial install degrades to a CPU build instead of failing the
# configure step; an explicit USE_VULKAN=ON keeps the hard errors so a
# forced build surfaces what is actually missing.
if(NOT DEFINED USE_VULKAN)
    if(APPLE)
        set(USE_VULKAN OFF)
    else()
        find_library(TP_VULKAN_PROBE_LIB NAMES vulkan libvulkan.so.1)
        find_path(TP_VULKAN_PROBE_INCLUDE vulkan/vulkan.h
            HINTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers"
                  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers/include")
        find_program(TP_VULKAN_PROBE_GLSLANG glslangValidator
            PATHS "${CMAKE_CURRENT_SOURCE_DIR}/tools/bin"
            NO_DEFAULT_PATH)
        if(TP_VULKAN_PROBE_LIB AND TP_VULKAN_PROBE_INCLUDE AND TP_VULKAN_PROBE_GLSLANG)
            set(USE_VULKAN ON)
        else()
            set(USE_VULKAN OFF)
            if(TP_VULKAN_PROBE_LIB)
                message(STATUS "Vulkan loader found but the headers or the GLSL compiler are missing; building without Vulkan support.")
            endif()
        endif()
    endif()
endif()
option(USE_VULKAN "Enable Vulkan support" ${USE_VULKAN})
if(USE_VULKAN)
    find_library(VULKAN_LIBRARY NAMES vulkan libvulkan.so.1)
    if(NOT VULKAN_LIBRARY)
        message(FATAL_ERROR "USE_VULKAN is ON but the Vulkan loader library was not found.")
    endif()
    message(STATUS "Found Vulkan loader: ${VULKAN_LIBRARY}")
    string(APPEND CMAKE_CXX_FLAGS " -DUSE_VULKAN")
endif()

set(COMPUTE_LIBS "")
set(BLAS_COMPILE_DEFS "")
set(BLAS_COMPILE_OPTIONS "")

if(USE_BLAS)
    # Default Accelerate on Apple Silicon (zero third-party build time, native
    # AMX BLAS); default MKL elsewhere with OpenBLAS fallback.
    if(APPLE)
        set(_tp_blas_provider_default "Accelerate")
    else()
        set(_tp_blas_provider_default "MKL")
    endif()
    set(BLAS_PROVIDER "${_tp_blas_provider_default}" CACHE STRING "BLAS provider (Accelerate/MKL/OpenBLAS)")
    set_property(CACHE BLAS_PROVIDER PROPERTY STRINGS "Accelerate" "MKL" "OpenBLAS")

    if(APPLE AND BLAS_PROVIDER STREQUAL "Accelerate")
        find_library(ACCELERATE_FRAMEWORK Accelerate)
        if(ACCELERATE_FRAMEWORK)
            list(APPEND COMPUTE_LIBS "${ACCELERATE_FRAMEWORK}")
            set(BLAS_FOUND TRUE)
            list(APPEND BLAS_COMPILE_DEFS "USE_BLAS" "USE_ACCELERATE")
        endif()
    endif()

    if(NOT BLAS_FOUND AND BLAS_PROVIDER STREQUAL "MKL")
        if(NOT MKL_LINK)
            set(MKL_LINK "static")
        endif()
        # Our kernels use 32-bit cblas indices by default.
        if(NOT MKL_INTERFACE)
            set(MKL_INTERFACE lp64)
        endif()
        # Resolve the interface, threading, and runtime libraries as one
        # link set on every platform.
        find_package(MKL MODULE QUIET)
        
        if(MKL_FOUND)
            message(STATUS "Found MKL: ${MKL_DIR}")
            list(APPEND COMPUTE_LIBS MKL::MKL)
            set(BLAS_FOUND TRUE)
            list(APPEND BLAS_COMPILE_DEFS "USE_MKL")
            
            # Install MKL DLLs (Windows)
            if(WIN32)
                set(MKL_BIN_DIR "")
                # Try to derive from MKL_DIR (Config mode)
                if(MKL_DIR)
                    get_filename_component(MKL_CMAKE_DIR "${MKL_DIR}" ABSOLUTE)
                    # MKL_DIR is usually <root>/lib/cmake/mkl
                    get_filename_component(MKL_ROOT_DERIVED "${MKL_CMAKE_DIR}/../../.." ABSOLUTE)
                    if(EXISTS "${MKL_ROOT_DERIVED}/bin")
                        set(MKL_BIN_DIR "${MKL_ROOT_DERIVED}/bin")
                    endif()
                endif()

                # Fallback to standard locations
                if(NOT MKL_BIN_DIR)
                    if(EXISTS "${ONEAPI_ROOT}/mkl/latest/bin")
                         set(MKL_BIN_DIR "${ONEAPI_ROOT}/mkl/latest/bin")
                    elseif(EXISTS "${ONEAPI_ROOT}/bin")
                         set(MKL_BIN_DIR "${ONEAPI_ROOT}/bin")
                    endif()
                endif()

                if(NOT MKL_BIN_DIR AND MKL_OPENMP_LIBRARY)
                    get_filename_component(MKL_OPENMP_LIB_DIR
                        "${MKL_OPENMP_LIBRARY}" DIRECTORY)
                    get_filename_component(MKL_ROOT_DERIVED
                        "${MKL_OPENMP_LIB_DIR}/.." ABSOLUTE)
                    if(EXISTS "${MKL_ROOT_DERIVED}/bin")
                        set(MKL_BIN_DIR "${MKL_ROOT_DERIVED}/bin")
                    endif()
                endif()
                
                if(MKL_BIN_DIR AND EXISTS "${MKL_BIN_DIR}")
                    message(STATUS "Found MKL bin dir: ${MKL_BIN_DIR}")
                    # Bundle MKL DLLs (using glob to match version suffixes like .2.dll)
                    # Core, Interface, Dispatchers. The OpenMP threading layer
                    # (mkl_intel_thread + libiomp5md) is the only one shipped:
                    # the build links OpenMP, and mkl_rt resolves to it by
                    # default, so the sequential and TBB layers plus the
                    # pre-AVX2 VML fallback would be dead weight that pushes
                    # the wheel over the PyPI per-file limit.
                    set(MKL_PATTERNS
                        "mkl_core*.dll"
                        "mkl_intel_lp64*.dll"
                        "mkl_intel_thread*.dll"
                        "mkl_rt*.dll"
                        "mkl_def*.dll"
                        "mkl_avx2*.dll"
                        "mkl_vml_avx2*.dll"
                        "libiomp5md.dll"
                    )
                    foreach(PATTERN ${MKL_PATTERNS})
                        file(GLOB MKL_DLLS "${MKL_BIN_DIR}/${PATTERN}")
                        foreach(DLL ${MKL_DLLS})
                             install(FILES "${DLL}" DESTINATION tensorplay/lib)
                             file(COPY "${DLL}" DESTINATION ${CMAKE_SOURCE_DIR}/tensorplay/lib)
                             message(STATUS "  - Bundling MKL DLL: ${DLL}")
                        endforeach()
                    endforeach()
                else()
                    message(WARNING "Could not find MKL bin directory to bundle DLLs.")
                endif()
            endif()
        else()
            # Module-mode fallback (cmake/Modules/FindMKL.cmake): manual
            # oneAPI/classic layouts, then a generic FindBLAS pass.  The
            # module reports the result through MKL::MKL.
            find_package(MKL MODULE QUIET)
            if(MKL_FOUND)
                message(STATUS "Found MKL (module): ${MKL_LIBRARIES}")
                list(APPEND COMPUTE_LIBS MKL::MKL)
                set(BLAS_FOUND TRUE)
                list(APPEND BLAS_COMPILE_DEFS "USE_MKL")
            endif()
        endif()

        # MKL absent (CI runners, clean dev boxes): still try OpenBLAS below
        # instead of silently dropping to the naive-GEMM fallback.
        if(NOT BLAS_FOUND)
            set(TP_TRY_OPENBLAS TRUE)
        endif()

    endif()

    if(NOT BLAS_FOUND AND (BLAS_PROVIDER STREQUAL "OpenBLAS" OR TP_TRY_OPENBLAS))
        find_package(OpenBLAS CONFIG QUIET)
        if(OpenBLAS_FOUND AND NOT TARGET OpenBLAS::OpenBLAS)
            # Distribution config scripts only export the plain target name;
            # provide the namespaced alias so downstream references resolve.
            if(TARGET openblas)
                add_library(OpenBLAS::OpenBLAS ALIAS openblas)
            elseif(TARGET libopenblas)
                add_library(OpenBLAS::OpenBLAS ALIAS libopenblas)
            elseif(TARGET openblas_static)
                add_library(OpenBLAS::OpenBLAS ALIAS openblas_static)
            else()
                message(STATUS
                    "OpenBLAS config package found but exports no known "
                    "target; falling back to module-mode detection")
                set(OpenBLAS_FOUND FALSE)
            endif()
        endif()
        if(OpenBLAS_FOUND AND TARGET OpenBLAS::OpenBLAS)
             list(APPEND COMPUTE_LIBS OpenBLAS::OpenBLAS)
             set(BLAS_FOUND TRUE)
             list(APPEND BLAS_COMPILE_DEFS "USE_OPENBLAS" "USE_BLAS")
        else()
             # Module-mode fallback (cmake/Modules/FindOpenBLAS.cmake):
             # pkg-config or manual prefix layouts.
             find_package(OpenBLAS MODULE QUIET)
             if(OpenBLAS_FOUND AND TARGET OpenBLAS::OpenBLAS)
                 list(APPEND COMPUTE_LIBS OpenBLAS::OpenBLAS)
                 set(BLAS_FOUND TRUE)
                 list(APPEND BLAS_COMPILE_DEFS "USE_OPENBLAS" "USE_BLAS")
             endif()
        endif()
    endif()
    
    # Last resort for CI runners / clean machines: build the vendored OpenBLAS
    # (C-only BLAS, no LAPACK/Fortran) as static PIC and link it in, so shipped
    # wheels never fall back to gemm_naive.  Same pattern as the oneDNN vendoring.
    if(NOT BLAS_FOUND AND NOT BLAS_PROVIDER STREQUAL "None"
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/OpenBLAS-0.3.29.tar.gz")
        message(STATUS "Configuring vendored OpenBLAS 0.3.29 (static, C-only)...")
        include(FetchContent)  # normally pulled in by the oneDNN section below
        # BUILD_SHARED_LIBS must be scoped to the vendored subbuild ONLY.
        # A bare set() here leaks into every later add_subdirectory: p10
        # silently builds static, the linker then discards the registration-
        # only kernel objects (nothing references them) and ALL CUDA/CPU
        # kernels vanish from the dispatcher at runtime.
        set(TP_SAVED_BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS})
        set(BUILD_SHARED_LIBS OFF)
        set(BUILD_STATIC_LIBS ON)
        set(NO_LAPACK ON)
        set(C_LAPACK OFF)
        set(NOFORTRAN ON)
        FetchContent_Declare(openblas_vendor
            URL "${CMAKE_CURRENT_SOURCE_DIR}/third_party/OpenBLAS-0.3.29.tar.gz"
            URL_HASH SHA256=38240eee1b29e2bde47ebb5d61160207dc68668a54cac62c076bb5032013b1eb
        )
        FetchContent_MakeAvailable(openblas_vendor)
        set(BUILD_SHARED_LIBS ${TP_SAVED_BUILD_SHARED_LIBS})
        set(BUILD_STATIC_LIBS ${TP_SAVED_BUILD_SHARED_LIBS})
        # `openblas` is an ALIAS; the static archive is the real target.
        if(TARGET openblas_static)
            set_property(TARGET openblas_static PROPERTY POSITION_INDEPENDENT_CODE ON)
            list(APPEND COMPUTE_LIBS openblas_static)
            # Scope the vendored headers to consumers of the target (p10).
            # A global include_directories() here would leak this directory
            # into EVERY later target — oneDNN's bundled xbyak then resolves
            # <cpuid.h> to OpenBLAS's helper of the same name (which does not
            # define GCC's __cpuid macro) and fails to compile on MKL-less
            # machines.  Consumers inherit these dirs transitively.
            target_include_directories(openblas_static SYSTEM INTERFACE
                $<BUILD_INTERFACE:${openblas_vendor_SOURCE_DIR}>
                $<BUILD_INTERFACE:${openblas_vendor_BINARY_DIR}>)
            set(BLAS_FOUND TRUE)
            list(APPEND BLAS_COMPILE_DEFS "USE_OPENBLAS" "USE_BLAS")
            message(STATUS "✅ Vendored OpenBLAS configured")
        endif()
    endif()

    if(NOT BLAS_FOUND AND APPLE AND NOT BLAS_PROVIDER STREQUAL "None")
        find_library(ACCELERATE_FRAMEWORK Accelerate)
        if(ACCELERATE_FRAMEWORK)
            list(APPEND COMPUTE_LIBS "${ACCELERATE_FRAMEWORK}")
            set(BLAS_FOUND TRUE)
            list(APPEND BLAS_COMPILE_DEFS "USE_BLAS" "USE_ACCELERATE")
            message(STATUS "✅ Successfully configured BLAS: Accelerate")
        endif()
    endif()

    if(BLAS_FOUND)
        # Report the provider that actually configured; the cache variable
        # keeps its requested default even when detection fell through to
        # another backend.
        if("USE_MKL" IN_LIST BLAS_COMPILE_DEFS)
            set(TP_BLAS_ACTIVE "MKL")
        elseif("USE_OPENBLAS" IN_LIST BLAS_COMPILE_DEFS)
            set(TP_BLAS_ACTIVE "OpenBLAS")
        elseif("USE_ACCELERATE" IN_LIST BLAS_COMPILE_DEFS)
            set(TP_BLAS_ACTIVE "Accelerate")
        else()
            set(TP_BLAS_ACTIVE "${BLAS_PROVIDER}")
        endif()
        message(STATUS "✅ Successfully configured BLAS: ${TP_BLAS_ACTIVE} (${BLAS_COMPILE_DEFS})")
    else()
        message(WARNING "Could not find ${BLAS_PROVIDER}.")
    endif()
endif()

# --- oneDNN Integration (cmake/Modules/FindMKLDNN.cmake) ---
# Resolution order inside the module: a system installation first, then the
# vendored source tree at third_party/oneDNN built as a static library with
# the OMP CPU runtime (default), the graph API on Linux, and portable codegen
# unless MKLDNN_USE_NATIVE_ARCH is set.
if(APPLE)
    set(_tp_mkldnn_default OFF)
else()
    set(_tp_mkldnn_default ON)
endif()
option(USE_MKLDNN "Enable oneDNN for deep learning primitives" ${_tp_mkldnn_default})
option(USE_NATIVE_ARCH "Let dependencies tune for the build host (-march=native / HostOpts)" OFF)
option(USE_NCCL "Use NCCL for tensorplay.distributed" ON)
if(USE_ROCM OR USE_DCU)
    set(_tp_rccl_default ON)
else()
    set(_tp_rccl_default OFF)
endif()
option(USE_RCCL "Use RCCL for tensorplay.distributed" ${_tp_rccl_default})
if(USE_ROCM)
    set(USE_RCCL ON CACHE BOOL "Use RCCL for tensorplay.distributed" FORCE)
    set(USE_NCCL OFF CACHE BOOL "Use NCCL for tensorplay.distributed" FORCE)
    find_package(RCCL REQUIRED)
elseif(USE_DCU)
    set(USE_NCCL OFF CACHE BOOL "Use NCCL for tensorplay.distributed" FORCE)
    if(USE_RCCL)
        find_package(RCCL QUIET)
        if(RCCL_FOUND)
            message(STATUS "DCU backend: RCCL enabled (${RCCL_LIBRARIES})")
        else()
            set(USE_RCCL OFF CACHE BOOL "Use RCCL for tensorplay.distributed" FORCE)
            message(STATUS "DCU backend: librccl.so not found; building without RCCL.")
        endif()
    endif()
elseif(USE_RCCL)
    message(FATAL_ERROR "USE_RCCL requires USE_ROCM=ON or USE_DCU=ON.")
endif()
# Compatibility alias for the historical knob name.
if(DEFINED USE_ONEDNN AND NOT DEFINED USE_MKLDNN)
    set(USE_MKLDNN "${USE_ONEDNN}")
endif()

set(MKLDNN_USE_NATIVE_ARCH ${USE_NATIVE_ARCH})
set(ONEDNN_FOUND FALSE)
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND TARGET OpenMP::OpenMP_CXX
   AND MKL_OPENMP_TYPE STREQUAL "Intel")
    # Parallel regions and omp_* queries must use the same runtime. The
    # Intel runtime implements the MSVC OpenMP ABI and is already linked
    # by the threaded math library.
    add_compile_definitions(_OPENMP_NOFORCE_MANIFEST)
    set_property(TARGET OpenMP::OpenMP_CXX PROPERTY
        INTERFACE_LINK_LIBRARIES "${MKL_OPENMP_LIBRARY}")
    target_link_options(OpenMP::OpenMP_CXX INTERFACE /NODEFAULTLIB:vcomp /NODEFAULTLIB:vcompd)
endif()
if(USE_MKLDNN)
    find_package(MKLDNN QUIET)
    if(MKLDNN_FOUND)
        list(PREPEND COMPUTE_LIBS ${MKLDNN_LIBRARIES})
        foreach(_inc ${MKLDNN_INCLUDE_DIRS})
            include_directories(SYSTEM ${_inc})
        endforeach()
        set(ONEDNN_FOUND TRUE)
        message(STATUS "✅ Successfully configured oneDNN (MKLDNN_CPU_RUNTIME=${MKLDNN_CPU_RUNTIME})")
    else()
        message(STATUS "oneDNN not found; building without MKL-DNN primitives.")
    endif()
endif()

# --- NNPACK Integration ---
if(APPLE)
    set(_tp_nnpack_default OFF)
else()
    set(_tp_nnpack_default ON)
endif()
option(USE_NNPACK "Use NNPACK" ${_tp_nnpack_default})

# ---[ NNPACK
if(USE_NNPACK)
    include(${CMAKE_CURRENT_LIST_DIR}/cmake/External/nnpack.cmake)
    if(NNPACK_FOUND)
        if(TARGET nnpack)
            # ---[ NNPACK is built together with TensorPlay: explicitly specify dependency
            list(APPEND COMPUTE_LIBS nnpack)
        else()
            include_directories(SYSTEM ${NNPACK_INCLUDE_DIRS})
            list(APPEND COMPUTE_LIBS ${NNPACK_LIBRARIES})
        endif()
    else()
        message(WARNING "Not compiling with NNPACK. Suppress this warning with -DUSE_NNPACK=OFF")
        set(USE_NNPACK OFF)
    endif()
endif()

if(NNPACK_FOUND AND NOT CMAKE_CXX_FLAGS MATCHES "USE_NNPACK")
    string(APPEND CMAKE_CXX_FLAGS " -DUSE_NNPACK")
endif()

# --- SLEEF Integration ---
include(${CMAKE_CURRENT_LIST_DIR}/cmake/External/sleef.cmake)

if(ONEDNN_FOUND)
    string(APPEND CMAKE_CXX_FLAGS " -DUSE_MKLDNN -DUSE_ONEDNN")
endif()
foreach(_def ${BLAS_COMPILE_DEFS})
    string(APPEND CMAKE_CXX_FLAGS " -D${_def}")
endforeach()

# Link the OpenMP runtime into every compute library and the Python extension.
# Compile-only flags (-fopenmp) emit GOMP_* symbols without resolving them,
# producing shared libraries with undefined OpenMP symbols (e.g. GOMP_critical_start).
# COMPUTE_LIBS is propagated PUBLICly through p10 -> tpx -> stax -> _C.
if(OpenMP_CXX_FOUND)
    list(APPEND COMPUTE_LIBS OpenMP::OpenMP_CXX)
endif()

if(MSVC)
  list(APPEND BLAS_COMPILE_OPTIONS "/O2" "/arch:AVX2")
else()
  list(APPEND BLAS_COMPILE_OPTIONS "-O3")
  if(USE_NATIVE_ARCH)
      list(APPEND BLAS_COMPILE_OPTIONS "-march=native")
  endif()
endif()

if(NOT BLAS_FOUND)
    if(WIN32)
        message(STATUS "⚠️ Compute library not found. Attempting to auto-download OpenBLAS (Windows Pre-built)...")
        include(FetchContent)
        
        # Use OpenBLAS 0.3.26 which is stable and has pre-built binaries
        FetchContent_Declare(
            openblas_prebuilt
            URL https://github.com/xianyi/OpenBLAS/releases/download/v0.3.26/OpenBLAS-0.3.26-x64.zip
        )
        
        FetchContent_GetProperties(openblas_prebuilt)
        if(NOT openblas_prebuilt_POPULATED)
            message(STATUS "Downloading OpenBLAS 0.3.26...")
            FetchContent_Populate(openblas_prebuilt)
        endif()
        
        set(OpenBLAS_ROOT ${openblas_prebuilt_SOURCE_DIR})
        set(OpenBLAS_INCLUDE_DIR "${OpenBLAS_ROOT}/include")
        set(OpenBLAS_LIBRARY "${OpenBLAS_ROOT}/lib/libopenblas.lib")
        
        if(EXISTS "${OpenBLAS_INCLUDE_DIR}" AND EXISTS "${OpenBLAS_LIBRARY}")
             message(STATUS "✅ Successfully downloaded OpenBLAS to ${OpenBLAS_ROOT}")
             
             include_directories(SYSTEM ${OpenBLAS_INCLUDE_DIR})
             list(APPEND COMPUTE_LIBS ${OpenBLAS_LIBRARY})
             list(APPEND BLAS_COMPILE_DEFS "USE_OPENBLAS")
             list(APPEND BLAS_COMPILE_DEFS "USE_BLAS")
             set(BLAS_FOUND TRUE)
             
             # Copy DLLs to binary directories for runtime
             file(GLOB OPENBLAS_DLLS "${OpenBLAS_ROOT}/bin/*.dll")
             foreach(DLL ${OPENBLAS_DLLS})
                 # Copy to build output dirs
                 file(COPY ${DLL} DESTINATION ${CMAKE_BINARY_DIR}/Release)
                 file(COPY ${DLL} DESTINATION ${CMAKE_BINARY_DIR}/Debug)
                 # Copy to Python package lib dir (for import tensorplay)
                 file(COPY ${DLL} DESTINATION ${CMAKE_SOURCE_DIR}/tensorplay/lib)
                 # Install to package
                 install(FILES ${DLL} DESTINATION tensorplay/lib)
                 message(STATUS "  - Copied DLL: ${DLL}")
             endforeach()
        else()
             message(WARNING "Downloaded OpenBLAS but verification failed (include/lib not found).")
        endif()
    else()
        message(WARNING "No accelerated compute library (MKL/BLAS) found. Auto-download is only supported on Windows. Using naive implementation.")
    endif()
endif()

if(NOT BLAS_FOUND)
    message(WARNING "No accelerated compute library (MKL/BLAS) found. Using naive implementation.")
endif()

# --- Config Generation ---
set(TP_BUILD_TYPE ${CMAKE_BUILD_TYPE})
if(NOT TP_BUILD_TYPE)
    set(TP_BUILD_TYPE "Release")
endif()

file(STRINGS "version.txt" TENSORPLAY_VERSION)
string(STRIP "${TENSORPLAY_VERSION}" TENSORPLAY_VERSION)

# Collect Build Info
set(TP_CXX_VERSION "202002") # C++20

if(MSVC)
    set(TP_COMPILER_INFO "MSVC ${MSVC_VERSION}")
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
    string(REGEX REPLACE "^([0-9]+)\\.([0-9]+).*" "\\1.\\2" _compiler_ver_short "${CMAKE_CXX_COMPILER_VERSION}")
    set(TP_COMPILER_INFO "GCC ${_compiler_ver_short}")
else()
    set(TP_COMPILER_INFO "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
endif()

if(BLAS_PROVIDER STREQUAL "MKL" AND BLAS_FOUND)
    # Try to find MKL version if possible, otherwise use generic text or placeholder
    # Config mode often sets MKL_VERSION or similar variables.
    if(DEFINED MKL_VERSION)
        set(MKL_VER_STR "${MKL_VERSION}")
    else()
        # Fallback if not explicitly set, though Config mode usually sets it
        set(MKL_VER_STR "Unknown")
    endif()
    set(TP_MKL_INFO "Intel(R) oneAPI Math Kernel Library Version ${MKL_VER_STR} for Intel(R) 64 architecture applications")
    set(TP_LAPACK_INFO "LAPACK is enabled (usually provided by MKL)")
elseif(BLAS_PROVIDER STREQUAL "OpenBLAS" AND BLAS_FOUND)
    set(TP_MKL_INFO "OpenBLAS ${OpenBLAS_VERSION}")
    set(TP_LAPACK_INFO "LAPACK is enabled (via OpenBLAS)")
elseif("USE_ACCELERATE" IN_LIST BLAS_COMPILE_DEFS AND BLAS_FOUND)
    set(TP_MKL_INFO "Apple Accelerate")
    set(TP_LAPACK_INFO "LAPACK is enabled (via Accelerate)")
else()
    set(TP_MKL_INFO "N/A")
    set(TP_LAPACK_INFO "LAPACK is disabled")
endif()

if(ONEDNN_FOUND)
    set(TP_ONEDNN_INFO "Intel(R) MKL-DNN runtime-detected")
else()
    set(TP_ONEDNN_INFO "N/A")
endif()

if(OpenMP_CXX_FOUND)
    set(TP_OPENMP_INFO "OpenMP runtime-detected")
else()
    set(TP_OPENMP_INFO "OpenMP disabled")
endif()

if(CUDAToolkit_FOUND)
    set(TP_CUDA_INFO "CUDA ${CUDAToolkit_VERSION}")
    if(USE_CUDNN)
        set(TP_CUDNN_INFO "cuDNN enabled")
    else()
        set(TP_CUDNN_INFO "cuDNN disabled")
    endif()
elseif(USE_COREX)
    if(TP_COREX_VERSION)
        set(TP_CUDA_INFO "CoreX ${TP_COREX_VERSION} (CUDA ${TP_COREX_CUDA_VERSION})")
    else()
        set(TP_CUDA_INFO "CoreX (CUDA ${TP_COREX_CUDA_VERSION})")
    endif()
    if(TP_COREX_HAS_CUDNN)
        set(TP_CUDNN_INFO "cuDNN enabled")
    else()
        set(TP_CUDNN_INFO "cuDNN disabled")
    endif()
elseif(USE_DCU)
    if(TP_DCU_VERSION)
        set(TP_CUDA_INFO "Hygon DCU DTK ${TP_DCU_VERSION} (HIP ${TP_HIP_VERSION}, arch=${TP_DCU_ARCH_STR})")
    else()
        set(TP_CUDA_INFO "Hygon DCU (HIP ${TP_HIP_VERSION}, arch=${TP_DCU_ARCH_STR})")
    endif()
    if(USE_CUDNN)
        set(TP_CUDNN_INFO "MIOpen enabled")
    else()
        set(TP_CUDNN_INFO "MIOpen disabled")
    endif()
else()
    set(TP_CUDA_INFO "CUDA disabled")
    set(TP_CUDNN_INFO "cuDNN disabled")
endif()
if(MSVC)
    set(TP_CPU_CAPABILITY "AVX2")
else()
    set(TP_CPU_CAPABILITY "Native")
endif()

# Normalize CMake TRUE/FALSE to ON/OFF for build settings
function(tp_bool_to_onoff VAR)
    if(${VAR})
        set(_out "ON")
    else()
        set(_out "OFF")
    endif()
    set("${VAR}_OUT" "${_out}" PARENT_SCOPE)
endfunction()

# Call normalize functions before build settings are assembled
tp_bool_to_onoff(OpenMP_CXX_FOUND)
tp_bool_to_onoff(BLAS_FOUND)
tp_bool_to_onoff(ONEDNN_FOUND)
tp_bool_to_onoff(USE_NNPACK)

# Build Settings String
set(TP_BUILD_SETTINGS_LIST)

if("USE_ACCELERATE" IN_LIST BLAS_COMPILE_DEFS)
    set(BLAS_INFO_VAL "accelerate")
elseif(BLAS_PROVIDER STREQUAL "MKL")
    set(BLAS_INFO_VAL "mkl")
else()
    set(BLAS_INFO_VAL "${BLAS_PROVIDER}")
endif()

# Normalize the CUDA toggle to 0/1 for build settings
if(TP_CUDA_ENABLED)
    set(TP_USE_CUDA_VAL "1")
else()
    set(TP_USE_CUDA_VAL "0")
endif()
if(USE_CUDNN OR (USE_COREX AND TP_COREX_HAS_CUDNN))
    set(TP_USE_CUDNN_VAL "ON")
else()
    set(TP_USE_CUDNN_VAL "OFF")
endif()

# Entries are emitted in alphabetical key order
list(APPEND TP_BUILD_SETTINGS_LIST "BLAS_INFO=${BLAS_INFO_VAL}")
list(APPEND TP_BUILD_SETTINGS_LIST "BUILD_TYPE=${TP_BUILD_TYPE}")

# Get git commit SHA (full hash)
execute_process(
    COMMAND git rev-parse HEAD
    OUTPUT_VARIABLE TP_COMMIT_SHA
    OUTPUT_STRIP_TRAILING_WHITESPACE
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    RESULT_VARIABLE GIT_RESULT
)
if(NOT GIT_RESULT EQUAL 0)
    set(TP_COMMIT_SHA "unknown")
endif()
list(APPEND TP_BUILD_SETTINGS_LIST "COMMIT_SHA=${TP_COMMIT_SHA}")

# CUDA compile flags are recorded even for CPU-only builds; when CUDA is
# disabled this carries the baseline flags a CUDA build would use.
set(TP_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} ${NVCC_ARCH_FLAGS_EXTRA}")
if(NOT TP_CUDA_FLAGS)
    set(TP_CUDA_FLAGS "-Xcompiler -fPIC")
endif()
list(APPEND TP_BUILD_SETTINGS_LIST "CUDA_FLAGS=${TP_CUDA_FLAGS}")

# Sanitize CXX_COMPILER (remove quotes, use forward slashes)
string(REPLACE "\"" "" CXX_COMPILER_NO_QUOTES "${CMAKE_CXX_COMPILER}")
file(TO_CMAKE_PATH "${CXX_COMPILER_NO_QUOTES}" CXX_COMPILER_FWD)
list(APPEND TP_BUILD_SETTINGS_LIST "CXX_COMPILER=${CXX_COMPILER_FWD}")

list(APPEND TP_BUILD_SETTINGS_LIST "CXX_FLAGS=${CMAKE_CXX_FLAGS}")
list(APPEND TP_BUILD_SETTINGS_LIST "LAPACK_INFO=${BLAS_INFO_VAL}")
list(APPEND TP_BUILD_SETTINGS_LIST "PERF_WITH_AVX=1")
list(APPEND TP_BUILD_SETTINGS_LIST "PERF_WITH_AVX2=1")
list(APPEND TP_BUILD_SETTINGS_LIST "TENSORPLAY_VERSION=${TENSORPLAY_VERSION}")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_CUDA=${TP_USE_CUDA_VAL}")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_CUDNN=${TP_USE_CUDNN_VAL}")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_CUSPARSELT=OFF")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_DCU=${USE_DCU}")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_GFLAGS=OFF")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_GLOG=OFF")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_GLOO=ON")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_MKL=${BLAS_FOUND_OUT}")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_MKLDNN=${ONEDNN_FOUND_OUT}")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_MPI=OFF")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_NCCL=${USE_NCCL}")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_RCCL=${USE_RCCL}")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_NNPACK=${USE_NNPACK_OUT}")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_OPENMP=${OpenMP_CXX_FOUND_OUT}")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_ROCM=${USE_ROCM}")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_ROCM_KERNEL_ASSERT=OFF")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_XCCL=OFF")
list(APPEND TP_BUILD_SETTINGS_LIST "USE_XPU=OFF")

string(REPLACE ";" ", " TP_BUILD_SETTINGS_STR "${TP_BUILD_SETTINGS_LIST}")
string(APPEND TP_BUILD_SETTINGS_STR ", ")
# Escape backslashes for C++ string literal
string(REPLACE "\\" "\\\\" TP_BUILD_SETTINGS_STR "${TP_BUILD_SETTINGS_STR}")
# Escape quotes for C++ string literal
string(REPLACE "\"" "\\\"" TP_BUILD_SETTINGS_STR "${TP_BUILD_SETTINGS_STR}")
# Escape CXX_FLAGS for C++ string literal
set(ESCAPED_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
string(REPLACE "\\" "\\\\" ESCAPED_CXX_FLAGS "${ESCAPED_CXX_FLAGS}")
string(REPLACE "\"" "\\\"" ESCAPED_CXX_FLAGS "${ESCAPED_CXX_FLAGS}")

configure_file("${CMAKE_CURRENT_SOURCE_DIR}/src/ConfigInfo.h.in"
               "${GEN_BASE_DIR}/tensorplay/ops/Config.h")

# Code generation: the schema engine is self-contained under tools/codegen.
file(GLOB_RECURSE tp_codegen_reference CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/*.py")
set(TP_CODEGEN_TAGS "${CMAKE_CURRENT_SOURCE_DIR}/config/tags.yaml")
add_custom_command(
            OUTPUT ${GEN_HEADER} ${GEN_CPP} ${GEN_BINDINGS_HEADER}
                   ${GEN_CPYTHON_HEADER} ${GEN_CPYTHON_CPPS}
                   ${GEN_AUTOGRAD_NODES_H} ${GEN_TPX_OPS_H} ${GEN_TPX_OPS_CPP}
                   ${GEN_TPX_AUTOGRAD_REG_CPP} ${GEN_AUTOCAST_CPP} ${GEN_TPX_REDISPATCH_H}
                   ${GEN_STRUCTURED_H} ${GEN_PYTHON_DISPATCH_CPP}
                   ${GEN_KERNEL_SIGNATURES_H} ${GEN_HOST_FALLBACK_H}
            COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR} ${Python_EXECUTABLE} -m tools.codegen.main
                    --yaml ${CMAKE_CURRENT_SOURCE_DIR}/config/native_functions.yaml
                    --derivatives ${CMAKE_CURRENT_SOURCE_DIR}/config/derivatives.yaml
                    --out_dir ${GEN_INCLUDE_DIR}
                    --pkg_out ${CMAKE_CURRENT_SOURCE_DIR}/tensorplay
            DEPENDS
                ${CMAKE_CURRENT_SOURCE_DIR}/config/native_functions.yaml
                ${CMAKE_CURRENT_SOURCE_DIR}/config/derivatives.yaml
                ${TP_CODEGEN_TAGS}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/main.py
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/model.py
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/api_types.py
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/gen_api.py
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/gen_autograd.py
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/gen_autocast.py
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/gen_bindings.py
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/gen_python.py
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/gen_pyi.py
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/gen_tpx.py
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/gen_python_c.py
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/gen_structured.py
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/gen_inplace_or_view.py
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/gen_kernel_signatures.py
                ${tp_codegen_reference}
                ${CMAKE_CURRENT_SOURCE_DIR}/src/bindings/python/CPythonBridge.h
                ${CMAKE_CURRENT_SOURCE_DIR}/src/bindings/python/CPythonBridge.cpp
            COMMENT "Generating Tensor methods, bindings and pyi stubs from native_functions.yaml"
        )

set_source_files_properties(
    ${GEN_HEADER} ${GEN_CPP} ${GEN_BINDINGS_HEADER}
    ${GEN_CPYTHON_HEADER} ${GEN_CPYTHON_CPPS}
    ${GEN_AUTOGRAD_NODES_H} ${GEN_TPX_OPS_H} ${GEN_TPX_OPS_CPP}
    ${GEN_TPX_AUTOGRAD_REG_CPP} ${GEN_AUTOCAST_CPP} ${GEN_TPX_REDISPATCH_H}
    ${GEN_STRUCTURED_H} ${GEN_PYTHON_DISPATCH_CPP}
    ${GEN_KERNEL_SIGNATURES_H} ${GEN_HOST_FALLBACK_H}
    PROPERTIES GENERATED TRUE
)
set_source_files_properties(
    ${GEN_CPYTHON_CPPS} ${GEN_PYTHON_DISPATCH_CPP}
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON
)
if((USE_DCU OR TP_FAST_CODEGEN_OPT OR TP_MACOS_FAST_DEV) AND NOT MSVC)
    # Generated Python/C++ dispatch shards are thin arg-parsing and forwarding
    # glue; compiling them at -O1 cuts cold CXX build time substantially with
    # no impact on GPU kernel throughput.
    set_source_files_properties(
        ${GEN_CPYTHON_CPPS} ${GEN_PYTHON_DISPATCH_CPP}
        PROPERTIES COMPILE_OPTIONS "-O1"
    )
endif()

option(BUILD_SHARED_LIBS "Build shared libraries" ON)
# statically linked into the single Python extension (_C.pyd).  This avoids
# needing __declspec(dllexport) annotations on every p10 symbol that crosses
# the DLL boundary, which the codebase does not carry.
if(WIN32 AND BUILD_SHARED_LIBS)
    set(BUILD_SHARED_LIBS OFF)
endif()

# Add p10
add_subdirectory(p10)
# Add tpx
add_subdirectory(tpx)
if(TP_USE_PCH AND NOT MSVC)
    # tpx/src/Engine.cpp uses explicit -mavx2 -mfma flags; exclude it from p10's
    # baseline PCH so GCC does not warn about option mismatch.
    set_source_files_properties(
        "${CMAKE_CURRENT_SOURCE_DIR}/tpx/src/Engine.cpp"
        PROPERTIES SKIP_PRECOMPILE_HEADERS ON
    )
endif()

# Add stax (Optional)
add_subdirectory(stax)

# ONE shared copy keeps the pybind11 caster substrate and the wrap-identity
# cache registered from a single module boundary: _C registers the Tensor
# type through it at import time, and user op modules (add_tensorplay_op)
# link the same library so their tpx_py_wrap calls resolve against that
# registration.  Compiling CPythonBridge.cpp per-extension segfaults on the
# first returned Tensor (each copy would carry its own registry/cache).
# Windows keeps the historical layout (statically embedded everywhere)
# because the codebase carries no __declspec(dllexport) annotations.
if(NOT WIN32)
    add_library(tp_python SHARED src/bindings/python/CPythonBridge.cpp)
    target_include_directories(tp_python
        PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/p10/include"
               "${CMAKE_CURRENT_SOURCE_DIR}/src/bindings/python"
               "${CMAKE_CURRENT_SOURCE_DIR}/tpx/include")
    target_link_libraries(tp_python PUBLIC p10 pybind11::pybind11)
    if(APPLE)
        target_link_options(tp_python PRIVATE "-undefined" "dynamic_lookup")
    endif()
endif()

# ---------------------------------------------------------------------------
# Distributed transports.  Linux builds enable gloo + MPI + tensorpipe + TB;
# Apple builds enable the lightweight native Store + Thunderbolt 5 RDMA/TCP
# ProcessGroupTB (zero gloo/MPI/tensorpipe dependencies); Windows uses gloo
# when the build environment provides libuv, while RPC remains unavailable.
# ---------------------------------------------------------------------------
if(NOT LINUX AND NOT WIN32 AND NOT APPLE)
    set(USE_TP_DISTRIBUTED OFF CACHE BOOL "Use distributed")
else()
    set(USE_TP_DISTRIBUTED ON CACHE BOOL "Use distributed")
endif()
if(WIN32 AND USE_TP_DISTRIBUTED)
    find_library(
        TP_LIBUV_LIBRARY
        NAMES uv libuv
        HINTS
            "${libuv_ROOT}"
            "$ENV{libuv_ROOT}"
            "$ENV{CONDA_PREFIX}/Library"
            "$ENV{PREFIX}/Library"
        PATH_SUFFIXES lib
        NO_DEFAULT_PATH)
    if(NOT TP_LIBUV_LIBRARY)
        set(USE_TP_DISTRIBUTED OFF)
        message(WARNING
            "Windows distributed bindings disabled because libuv was not found")
    endif()
endif()
cmake_dependent_option(TP_USE_TB "Use the native Thunderbolt 5 RDMA / POSIX TCP process group" ON
    "USE_TP_DISTRIBUTED AND NOT WIN32" OFF)
cmake_dependent_option(TP_USE_GLOO "Use the gloo process-group transport" ON
    "USE_TP_DISTRIBUTED AND NOT APPLE" OFF)
# The tensorpipe sources use POSIX-only interfaces (ssize_t and the fd
# sharing socket API) and do not compile under MSVC; Windows and Apple omit
# tensorpipe RPC.
cmake_dependent_option(TP_USE_TENSORPIPE "Use the tensorpipe RPC transport" ON
    "USE_TP_DISTRIBUTED AND NOT WIN32 AND NOT APPLE" OFF)
cmake_dependent_option(TP_USE_MPI "Enable the MPI process group backend" ON
    "USE_TP_DISTRIBUTED AND NOT APPLE" OFF)

if(USE_METAX AND TP_USE_TENSORPIPE)
    # tensorpipe probes for a CUDA toolkit of its own and has no MACA
    # transport; the RPC layer stays out of a MACA build until one exists.
    set(TP_USE_TENSORPIPE OFF CACHE BOOL "" FORCE)
    message(STATUS "tensorpipe disabled for the MACA backend")
endif()

if(USE_COREX AND TP_USE_TENSORPIPE)
    # tensorpipe probes for a CUDA toolkit of its own and has no CoreX
    # transport; the RPC layer stays out of a CoreX build until one exists.
    set(TP_USE_TENSORPIPE OFF CACHE BOOL "" FORCE)
    message(STATUS "tensorpipe disabled for the CoreX backend")
endif()

if(TP_USE_GLOO AND NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(WARNING "Gloo can only be used on 64-bit systems.")
    set(TP_USE_GLOO OFF)
endif()

# ---------------------------------------------------------------------------
# CPU process-group backends (gloo transport + MPI), kept as a separate
# static library so the pybind11 module stays free of unity-build collisions.
# ---------------------------------------------------------------------------
if(TP_USE_GLOO)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(BUILD_TEST OFF CACHE BOOL "" FORCE)
set(BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)
set(USE_REDIS OFF CACHE BOOL "" FORCE)
set(USE_IBVERBS OFF CACHE BOOL "" FORCE)
set(TP_GLOO_USE_RCCL_SAVE "${USE_RCCL}")
set(TP_GLOO_USE_NCCL_SAVE "${USE_NCCL}")
set(USE_NCCL OFF CACHE BOOL "" FORCE)
set(USE_RCCL OFF)
set(USE_RCCL OFF CACHE BOOL "" FORCE)
# libuv ships as a non-PIC static archive on Linux and cannot be linked
# into the shared transport library there (the TCP transport covers our
# use); Windows gloo only supports the libuv transport, so it stays on and
# consumes the libuv_ROOT provisioned by CI.
if(APPLE)
    set(USE_LIBUV ON CACHE BOOL "" FORCE)
elseif(NOT WIN32)
    set(USE_LIBUV OFF CACHE BOOL "" FORCE)
endif()
set(USE_TCP_OPENSSL_LINK OFF CACHE BOOL "" FORCE)
set(USE_TCP_OPENSSL_LOAD OFF CACHE BOOL "" FORCE)
# Gloo links statically into the distributed objects and is never installed.
# A shared gloo would leave a libgloo.so NEEDED entry on _C plus another
# install tree to ship, and a wheel import then fails wherever the loader
# does not search the extra directory.
set(GLOO_INSTALL OFF CACHE BOOL "" FORCE)
set(GLOO_STATIC_OR_SHARED STATIC CACHE STRING "" FORCE)
# Gloo builds CPU-only, but its USE_CUDA knob lives in the global namespace:
# save the project's own switch and restore it after the subdirectory, or a
# fresh configure silently turns the whole CUDA build off.
    set(TP_GLOO_USE_CUDA_SAVE "${USE_CUDA}")
    set(USE_CUDA OFF CACHE BOOL "" FORCE)
    tp_add_third_party(third_party/gloo)
    set(USE_CUDA "${TP_GLOO_USE_CUDA_SAVE}" CACHE BOOL "" FORCE)
set(USE_RCCL "${TP_GLOO_USE_RCCL_SAVE}")
set(USE_RCCL "${TP_GLOO_USE_RCCL_SAVE}" CACHE BOOL "" FORCE)
# The project-level switch shares the name with the transport's own knob;
# restore it so a fresh configure keeps the requested default instead of
# inheriting the subdirectory's forced-off value.
set(USE_NCCL "${TP_GLOO_USE_NCCL_SAVE}" CACHE BOOL "" FORCE)
endif()

if(TP_USE_TENSORPIPE)
set(TP_USE_CUDA ${TP_CUDA_ENABLED} CACHE BOOL "" FORCE)
set(TP_BUILD_LIBUV OFF CACHE BOOL "" FORCE)
set(TP_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
set(TP_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(TP_BUILD_MISC OFF CACHE BOOL "" FORCE)
    # The cuda_ipc channel compiles against NVML's header. The CUDA 13
    # toolkit no longer ships nvml.h, so the channel drops when the header
    # is absent from the toolkit and the system prefixes.
    find_path(TP_NVML_HEADER nvml.h HINTS ${CUDAToolkit_INCLUDE_DIRS})
    mark_as_advanced(TP_NVML_HEADER)
    if(NOT TP_NVML_HEADER)
        set(TP_ENABLE_CUDA_IPC OFF CACHE BOOL "" FORCE)
        message(STATUS "nvml.h not found; building tensorpipe without the cuda_ipc channel.")
    endif()
    set(TP_BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)
    set(TP_STATIC_OR_SHARED STATIC CACHE STRING "" FORCE)
    tp_add_third_party(
        third_party/tensorpipe
        third_party/tensorpipe-build
        EXCLUDE_FROM_ALL)
    set_target_properties(tensorpipe PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(TARGET tensorpipe_cuda)
    set_target_properties(tensorpipe_cuda PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
endif()

# Process-group library: built when distributed support is enabled. On Apple
# builds only Store + ProcessGroupTB are compiled (zero gloo/MPI/tensorpipe).
if(USE_TP_DISTRIBUTED)
set(TP_DISTRIBUTED_SOURCES
    src/distributed/store/FileStore.cpp
    src/distributed/store/HashStore.cpp
    src/distributed/store/PrefixStore.cpp
    src/distributed/store/Store.cpp
    src/distributed/store/TCPStore.cpp
    src/distributed/hetero/HeteroDeviceAdapter.cpp
    src/distributed/hetero/HeteroRdmaTransport.cpp
    src/distributed/hetero/ProcessGroupHetero.cpp
)
set(TP_DISTRIBUTED_LINK p10 pybind11::pybind11)
set(TP_DISTRIBUTED_DEFINES TP_USE_HETERO=1)
set(TP_DISTRIBUTED_INCLUDES
    "${CMAKE_CURRENT_SOURCE_DIR}/src/distributed"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/distributed/autograd"
    "${CMAKE_CURRENT_SOURCE_DIR}/p10/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/tpx/include"
)
if(TP_USE_TB)
    list(APPEND TP_DISTRIBUTED_SOURCES src/distributed/tb/ProcessGroupTB.cpp)
    list(APPEND TP_DISTRIBUTED_DEFINES TP_USE_TB)
    if(USE_MPS)
        list(APPEND TP_DISTRIBUTED_DEFINES USE_MPS)
    endif()
endif()
if(TP_USE_GLOO)
    list(APPEND TP_DISTRIBUTED_SOURCES src/distributed/gloo/ProcessGroupGloo.cpp)
    list(APPEND TP_DISTRIBUTED_LINK gloo)
    list(APPEND TP_DISTRIBUTED_DEFINES USE_P10D_GLOO)
    list(APPEND TP_DISTRIBUTED_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/third_party/gloo")
endif()
if(TP_USE_MPI)
    list(APPEND TP_DISTRIBUTED_SOURCES src/distributed/mpi/ProcessGroupMPI.cpp)
endif()
if(USE_DCU)
    list(APPEND TP_DISTRIBUTED_DEFINES USE_DCU)
endif()
add_library(tp_distributed STATIC ${TP_DISTRIBUTED_SOURCES})
target_include_directories(tp_distributed PUBLIC ${TP_DISTRIBUTED_INCLUDES})
target_link_libraries(tp_distributed PUBLIC ${TP_DISTRIBUTED_LINK})
target_compile_definitions(tp_distributed PUBLIC ${TP_DISTRIBUTED_DEFINES})

if(TP_USE_MPI)
    find_package(MPI COMPONENTS CXX QUIET)
    if(MPI_CXX_FOUND)
        target_link_libraries(tp_distributed PUBLIC MPI::MPI_CXX)
        target_compile_definitions(tp_distributed PUBLIC USE_P10D_MPI)
        message(STATUS "MPI backend enabled (${MPI_CXX_LIBRARIES})")
    else()
        message(STATUS "MPI runtime not found; the MPI backend stays disabled")
    endif()
endif()
endif()

# Python Bindings
set(TP_C_SOURCES
    src/bindings/python/init.cpp
    src/bindings/python/DType.cpp
    src/bindings/python/Scalar.cpp
    src/bindings/python/SymInt.cpp
    src/bindings/python/Device.cpp
    src/bindings/python/Size.cpp
    src/bindings/python/Generator.cpp
    src/bindings/python/Storage.cpp
    src/bindings/python/TensorNumpy.cpp
    src/bindings/python/Autograd.cpp
    src/bindings/python/autocast_mode.cpp
    src/bindings/python/Transforms.cpp
    src/bindings/python/Ops.cpp
    src/bindings/python/Dispatch.cpp
    src/bindings/python/PythonDispatch.cpp
    ${GEN_PYTHON_DISPATCH_CPP}
    ${GEN_CPYTHON_CPPS}
    src/bindings/python/Tensor.cpp
    src/bindings/python/io.cpp
    src/bindings/python/EnvAllocator.cpp
    src/bindings/python/Stax.cpp
    src/bindings/python/GraphCore.cpp
    src/bindings/python/FrameEval.cpp
    src/bindings/python/Parallel.cpp
    src/bindings/python/Monitor.cpp
    src/bindings/python/Futures.cpp
    src/bindings/python/CudaGraph.cpp
    src/bindings/python/CudaJiterator.cpp
    src/bindings/python/ForwardAd.cpp
     src/bindings/python/FileCheck.cpp
     src/Version.cpp
    src/bindings/python/StaxStaticLauncher.cpp
)
set_source_files_properties(
    src/bindings/python/FrameEval.cpp
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON
)
if(WIN32)
    list(APPEND TP_C_SOURCES src/bindings/python/CPythonBridge.cpp)
endif()
if(USE_TP_DISTRIBUTED)
    list(APPEND TP_C_SOURCES
        src/bindings/python/Distributed.cpp
        src/distributed/bindings.cpp)
endif()
if(TP_USE_TENSORPIPE)
    list(APPEND TP_C_SOURCES
        src/bindings/python/DistributedAutograd.cpp
        src/bindings/python/Rpc.cpp
        src/distributed/rpc/agent_utils.cpp
        src/distributed/rpc/future.cpp
        src/distributed/rpc/message.cpp
        src/distributed/rpc/python_call.cpp
        src/distributed/rpc/python_functions.cpp
        src/distributed/rpc/python_remote_call.cpp
        src/distributed/rpc/python_resp.cpp
        src/distributed/rpc/python_rpc_handler.cpp
        src/distributed/rpc/py_rref.cpp
        src/distributed/rpc/rpc_agent.cpp
        src/distributed/rpc/request_callback.cpp
        src/distributed/rpc/request_callback_impl.cpp
        src/distributed/rpc/request_callback_no_python.cpp
        src/distributed/rpc/rpc_runtime.cpp
        src/distributed/rpc/rref_context.cpp
        src/distributed/rpc/rref_impl.cpp
        src/distributed/rpc/rref_proto.cpp
        src/distributed/rpc/types.cpp
        src/distributed/rpc/unpickled_python_call.cpp
        src/distributed/rpc/unpickled_python_remote_call.cpp
        src/distributed/rpc/utils.cpp
        src/distributed/autograd/autograd.cpp
        src/distributed/autograd/context/container.cpp
        src/distributed/autograd/context/context.cpp
        src/distributed/autograd/engine/dist_engine.cpp
        src/distributed/autograd/functions/recvrpc_backward.cpp
        src/distributed/autograd/functions/sendrpc_backward.cpp
        src/distributed/autograd/rpc_messages/autograd_metadata.cpp
        src/distributed/autograd/rpc_messages/cleanup_autograd_context_req.cpp
        src/distributed/autograd/rpc_messages/cleanup_autograd_context_resp.cpp
        src/distributed/autograd/rpc_messages/propagate_gradients_req.cpp
        src/distributed/autograd/rpc_messages/propagate_gradients_resp.cpp
        src/distributed/autograd/rpc_messages/rpc_with_autograd.cpp
        src/distributed/autograd/rpc_messages/rref_backward_req.cpp
        src/distributed/autograd/rpc_messages/rref_backward_resp.cpp
        src/distributed/autograd/utils.cpp
        src/distributed/rpc/metrics/registry.cpp
        src/distributed/rpc/profiler/remote_profiler_manager.cpp
        src/distributed/rpc/profiler/server_process_global_profiler.cpp
        src/distributed/rpc/tensorpipe_agent.cpp
        src/distributed/rpc/tensorpipe_backend.cpp
        src/distributed/rpc/tensorpipe_utils.cpp)
endif()
if(USE_ROCM OR USE_DCU)
    # Swap every binding TU over to its hipify-staged copy where one exists
    # (raw CUDA runtime calls in the bindings need the HIP translation too).
    tp_map_sources(TP_C_SOURCES ${TP_C_SOURCES})
endif()
option(TP_ENABLE_LTO "Enable LTO for the _C Python extension" OFF)
if(TP_ENABLE_LTO)
    pybind11_add_module(_C ${TP_C_SOURCES})
else()
    pybind11_add_module(_C NO_EXTRAS ${TP_C_SOURCES})
    if(NOT MSVC)
        target_compile_options(_C PRIVATE -fvisibility=hidden)
    endif()
endif()
if(UNIX AND NOT APPLE)
    target_compile_options(_C PRIVATE -ffunction-sections -fdata-sections)
    target_link_options(_C PRIVATE -Wl,--gc-sections -Wl,--exclude-libs,ALL)
elseif(APPLE AND NOT TP_MACOS_FAST_DEV)
    target_link_options(_C PRIVATE -Wl,-dead_strip)
endif()
if(APPLE AND USE_MPS AND TARGET mps_shaders)
    add_dependencies(_C mps_shaders)
endif()
set_target_properties(_C PROPERTIES UNITY_BUILD ON)
if(CMAKE_GENERATOR MATCHES "Ninja")
    set_property(TARGET _C PROPERTY JOB_POOL_LINK link)
endif()
if(USE_TP_DISTRIBUTED)
    target_compile_definitions(_C PRIVATE TP_USE_DISTRIBUTED)
endif()
if(TP_USE_TENSORPIPE)
    target_compile_definitions(_C PRIVATE TP_USE_RPC)
endif()
# The NumPy C-API bootstrap headers (numpy_stub.h) need the NumPy include
# directory; locate it through the interpreter that owns the extension.
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
            "import numpy; print(numpy.get_include())"
    RESULT_VARIABLE TP_NUMPY_PROBE_RESULT
    OUTPUT_VARIABLE TP_NUMPY_INCLUDE
    ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT TP_NUMPY_PROBE_RESULT EQUAL 0 OR NOT TP_NUMPY_INCLUDE)
    message(FATAL_ERROR
        "NumPy headers not found: the Python extension binds the NumPy C API, "
        "so the build interpreter must have numpy installed "
        "(run: ${Python_EXECUTABLE} -m pip install numpy)")
endif()
target_include_directories(_C PRIVATE "${TP_NUMPY_INCLUDE}")
# Transport selection follows the dependent options above; the fallback
# branch keeps the wheel buildable where a transport is unavailable.
if(TARGET tp_python)
    target_link_libraries(_C PRIVATE p10 tpx stax tp_python)
else()
    target_link_libraries(_C PRIVATE p10 tpx stax)
endif()
if(TARGET tp_distributed)
    target_link_libraries(_C PRIVATE tp_distributed)
endif()
if(TP_USE_TENSORPIPE)
    target_link_libraries(_C PRIVATE tensorpipe)
endif()

if(TP_CUDA_ENABLED AND TARGET tensorpipe_cuda)
    target_link_libraries(_C PRIVATE tensorpipe_cuda)
endif()

if(TP_CUDA_ENABLED AND NOT USE_METAX AND NOT USE_COREX)
    target_compile_definitions(_C PRIVATE TENSORPLAY_TENSORPIPE_CUDA)
endif()

if(USE_METAX)
    # The bindings call the runtime directly (device queries, byte copies);
    # the MACA libraries provide the same entry points.  Only the library
    # headers come along: the template headers carry files named after
    # system headers and break host compilation.  The backend macro reaches
    # the shared driver-loader header so it picks the compatibility dialect
    # of the entry-point query.
    target_include_directories(_C PRIVATE ${TP_MACA_HOST_INCLUDE_DIRS})
    target_compile_options(_C PRIVATE -include climits)
    target_compile_definitions(_C PRIVATE USE_METAX)
    target_link_directories(_C PRIVATE ${TP_MACA_LIBRARY_DIR})
    target_link_libraries(_C PRIVATE ${TP_MACA_LIBRARIES})
elseif(USE_COREX)
    # The bindings query devices, copy bytes and capture graphs through the
    # CUDA naming; those entry points live in the CoreX libraries.  The
    # include set is the SDK's own CUDA surface.
    target_include_directories(_C PRIVATE ${TP_COREX_HOST_INCLUDE_DIRS})
    target_compile_definitions(_C PRIVATE USE_COREX USE_CUDA)
    target_link_directories(_C PRIVATE ${TP_COREX_LIBRARY_DIR})
    target_link_libraries(_C PRIVATE ${TP_COREX_LIBRARIES})
    target_link_options(_C PRIVATE "-Wl,-rpath,${TP_COREX_LIBRARY_DIR}")
elseif(TP_CUDA_ENABLED)
    target_link_libraries(_C PRIVATE CUDA::cudart)
endif()

# --- Native codec detection for the image/audio IO bindings ---
# Version-agnostic: codec libraries are located through the regular
# include/lib search plus the already-detected CUDA toolkit (via its
# discovered directories, never a hardcoded toolkit version or path).
set(_tp_codec_prefix "")
if(APPLE)
    if(DEFINED TP_CODEC_PREFIX AND NOT "${TP_CODEC_PREFIX}" STREQUAL "")
        set(_tp_codec_prefix "${TP_CODEC_PREFIX}")
    elseif(DEFINED ENV{TP_CODEC_PREFIX} AND NOT "$ENV{TP_CODEC_PREFIX}" STREQUAL "")
        set(_tp_codec_prefix "$ENV{TP_CODEC_PREFIX}")
    elseif(EXISTS "$ENV{HOME}/.local/tp-codecs/include/jpeglib.h" AND EXISTS "$ENV{HOME}/.local/tp-codecs/include/png.h")
        set(_tp_codec_prefix "$ENV{HOME}/.local/tp-codecs")
    endif()
endif()
if(_tp_codec_prefix)
    message(STATUS "Using staged macOS codec prefix: ${_tp_codec_prefix}")
    find_path(TP_JPEG_INCLUDE_DIR jpeglib.h
              HINTS "${_tp_codec_prefix}/include" NO_DEFAULT_PATH)
    find_library(TP_JPEG_LIBRARY NAMES jpeg libjpeg
                 HINTS "${_tp_codec_prefix}/lib" NO_DEFAULT_PATH)
    find_path(TP_PNG_INCLUDE_DIR png.h
              HINTS "${_tp_codec_prefix}/include" NO_DEFAULT_PATH)
    find_library(TP_PNG_LIBRARY NAMES png16 libpng16 png
                 HINTS "${_tp_codec_prefix}/lib" NO_DEFAULT_PATH)
    find_library(TP_ZLIB_LIBRARY NAMES libz.1.dylib z libz
                 HINTS "${_tp_codec_prefix}/lib" NO_DEFAULT_PATH)
else()
    find_path(TP_JPEG_INCLUDE_DIR jpeglib.h)
    find_library(TP_JPEG_LIBRARY NAMES jpeg libjpeg)
    find_path(TP_PNG_INCLUDE_DIR png.h)
    find_library(TP_PNG_LIBRARY NAMES png libpng16 png16)
endif()
if(TP_JPEG_INCLUDE_DIR AND TP_JPEG_LIBRARY)
    set(TP_USE_LIBJPEG 1)
    message(STATUS "JPEG codec (io bindings): ${TP_JPEG_LIBRARY}")
endif()
if(TP_PNG_INCLUDE_DIR AND TP_PNG_LIBRARY)
    set(TP_USE_LIBPNG 1)
    message(STATUS "PNG codec (io bindings): ${TP_PNG_LIBRARY}")
endif()
if(TP_CUDA_ENABLED)
    find_path(TP_NVJPEG_INCLUDE_DIR nvjpeg.h
              HINTS ${CUDAToolkit_INCLUDE_DIRS})
    find_library(TP_NVJPEG_LIBRARY NAMES nvjpeg
                 HINTS ${CUDAToolkit_LIBRARY_DIR})
    if(TP_NVJPEG_INCLUDE_DIR AND TP_NVJPEG_LIBRARY)
        set(TP_USE_NVJPEG 1)
        message(STATUS "JPEG hardware decoder (io bindings): ${TP_NVJPEG_LIBRARY}")
    endif()
endif()
if(TP_USE_LIBJPEG)
    target_compile_definitions(_C PRIVATE TP_USE_LIBJPEG)
    target_include_directories(_C PRIVATE ${TP_JPEG_INCLUDE_DIR})
    target_link_libraries(_C PRIVATE ${TP_JPEG_LIBRARY})
endif()
if(TP_USE_LIBPNG)
    target_compile_definitions(_C PRIVATE TP_USE_LIBPNG)
    target_include_directories(_C PRIVATE ${TP_PNG_INCLUDE_DIR})
    target_link_libraries(_C PRIVATE ${TP_PNG_LIBRARY})
endif()
if(TP_USE_NVJPEG)
    target_compile_definitions(_C PRIVATE TP_USE_NVJPEG)
    target_include_directories(_C PRIVATE ${TP_NVJPEG_INCLUDE_DIR})
    target_link_libraries(_C PRIVATE ${TP_NVJPEG_LIBRARY})
endif()

if(MSVC)
    # Retain registration-only objects from the static backend archives.
    target_link_options(_C PRIVATE
        "/WHOLEARCHIVE:$<TARGET_FILE:p10>"
        "/WHOLEARCHIVE:$<TARGET_FILE:stax>")
    get_property(_tp_split_archives GLOBAL PROPERTY TP_P10_SPLIT_ARCHIVE_TARGETS)
    foreach(_tp_archive IN LISTS _tp_split_archives)
        target_link_options(_C PRIVATE
            "/WHOLEARCHIVE:$<TARGET_FILE:${_tp_archive}>")
    endforeach()
    get_property(_tp_default_kernel_targets GLOBAL PROPERTY TP_P10_DEFAULT_KERNEL_TARGETS)
    if(_tp_default_kernel_targets)
        # Default-tier CPU kernel objects stay outside p10.lib so the
        # static archive remains under lib.exe's 4 GiB COFF ceiling.
        # Link them before p10_cpu_isa so baseline inline definitions win.
        target_link_libraries(_C PRIVATE ${_tp_default_kernel_targets})
    endif()
    get_property(_tp_extra_object_targets GLOBAL PROPERTY TP_P10_EXTRA_OBJECT_TARGETS)
    if(_tp_extra_object_targets)
        target_link_libraries(_C PRIVATE ${_tp_extra_object_targets})
    endif()
    if(TARGET p10_cuda)
        # The backend objects carry the registrations the module needs, and
        # linking an object library contributes its objects directly, so no
        # archive is formed for them.
        target_link_libraries(_C PRIVATE p10_cuda)
    endif()
    if(TARGET p10_cuda_flash)
        target_link_libraries(_C PRIVATE p10_cuda_flash)
    endif()
    if(TARGET p10_cpu_isa)
        # AVX2 tier copies live in their own object library so p10's archive
        # stays under lib.exe's 4 GiB ceiling.  Linking the objects after
        # p10 keeps the baseline inline definitions selected first.
        target_link_libraries(_C PRIVATE p10_cpu_isa)
    endif()
endif()

# target_compile_definitions(_C PRIVATE TP_STATIC_BUILD)
# Distributed.cpp shares the NCCL stub/context declaration with p10.  Keep
# this include path explicit: p10's include directory is public, but the
# context header intentionally lives beside its CUDA implementation and is
# not part of the public tensor API.
target_include_directories(_C PRIVATE
    ${GEN_BASE_DIR}
    include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/bindings/python
    ${CMAKE_CURRENT_SOURCE_DIR}/p10/src/backend/cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/p10/include
)

if(USE_ROCM OR USE_DCU)
    # Staged headers must win over the repo originals, hence BEFORE.
    # The CUDA backend root is mirrored for the same reason as on the
    # p10 target: a binding TU naming one of its headers by bare name
    # would otherwise reach the untranslated original.
    target_include_directories(_C BEFORE PRIVATE
        ${TP_HIP_STAGING}/p10/include
        ${TP_HIP_STAGING}/src
        ${TP_HIP_STAGING}/src/bindings/python
        ${TP_HIP_STAGING}/p10/src/backend/cuda
    )
    target_include_directories(_C PRIVATE ${TP_HIP_INCLUDE_DIRS})
    target_link_libraries(_C PRIVATE ${TP_HIP_LIBRARIES})
    target_compile_options(_C PRIVATE ${TP_HIP_CXX_FLAGS})
    if(USE_DCU)
        target_compile_definitions(_C PRIVATE USE_DCU TP_WARP_SIZE=64)
    endif()
    # Activate GPU binding paths on translated TUs; keep RCCL and DNN guards
    # matching the enabled libraries.
    set(_tp_c_staged_opts "-DUSE_CUDA")
    if(USE_CUDNN)
        list(APPEND _tp_c_staged_opts "-DUSE_CUDNN")
    endif()
    if(USE_RCCL)
        list(APPEND _tp_c_staged_opts "-DUSE_RCCL")
    endif()
    if(USE_DCU)
        list(APPEND _tp_c_staged_opts "-DUSE_DCU" "-DTP_WARP_SIZE=64")
    endif()
    foreach(_src IN LISTS TP_C_SOURCES)
        if(_src MATCHES "^${TP_HIP_STAGING}")
            set_source_files_properties(${_src} PROPERTIES
                COMPILE_OPTIONS "${_tp_c_staged_opts}")
        endif()
    endforeach()
endif()

if(NOT DEFINED TP_PACKAGE_DIR)
    set(TP_PACKAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tensorplay")
endif()
set(TP_LIB_DIR "${TP_PACKAGE_DIR}/lib")
file(MAKE_DIRECTORY "${TP_LIB_DIR}")

set_target_properties(_C PROPERTIES
    OUTPUT_NAME "__init__"
    RUNTIME_OUTPUT_DIRECTORY "${TP_PACKAGE_DIR}/_C"
    LIBRARY_OUTPUT_DIRECTORY "${TP_PACKAGE_DIR}/_C"
    ARCHIVE_OUTPUT_DIRECTORY "${TP_PACKAGE_DIR}/_C"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${TP_PACKAGE_DIR}/_C"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${TP_PACKAGE_DIR}/_C"
    ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${TP_PACKAGE_DIR}/_C"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${TP_PACKAGE_DIR}/_C"
    LIBRARY_OUTPUT_DIRECTORY_DEBUG "${TP_PACKAGE_DIR}/_C"
    ARCHIVE_OUTPUT_DIRECTORY_DEBUG "${TP_PACKAGE_DIR}/_C"
)

if(NOT WIN32)
    set_target_properties(tp_python PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${TP_LIB_DIR}"
        LIBRARY_OUTPUT_DIRECTORY_RELEASE "${TP_LIB_DIR}"
        LIBRARY_OUTPUT_DIRECTORY_DEBUG "${TP_LIB_DIR}")
endif()

# RPATH: the extension lives in tensorplay/_C while its dependencies
# (libp10.so, libstax.so) live in tensorplay/lib. Without an
# explicit relative RPATH, importing tensorplay from a wheel/venv fails
# with "cannot open shared object file". Windows ignores RPATH (DLL
# search is handled by tensorplay/__init__.py via os.add_dll_directory).
if(NOT WIN32)
    if(APPLE)
        set(_tp_rpath_origin "@loader_path")
    else()
        set(_tp_rpath_origin "$ORIGIN")
    endif()
    set(_tp_lib_rpath "${_tp_rpath_origin}")
    set(_tp_ext_rpath "${_tp_rpath_origin}/../lib")
    if(USE_DCU AND TP_DCU_LIBRARY_DIR)
        list(APPEND _tp_lib_rpath "${TP_DCU_LIBRARY_DIR}")
        list(APPEND _tp_ext_rpath "${TP_DCU_LIBRARY_DIR}")
    endif()
    # Keep INSTALL_RPATH relocatable; libomp.dylib is bundled into tensorplay/lib
    # on macOS, so only BUILD_RPATH retains the staged build-host prefix.
    set(_tp_lib_build_rpath "${_tp_lib_rpath}")
    set(_tp_ext_build_rpath "${_tp_ext_rpath}")
    if(APPLE AND _tp_omp_lib_dir)
        list(APPEND _tp_lib_build_rpath "${_tp_omp_lib_dir}")
        list(APPEND _tp_ext_build_rpath "${_tp_omp_lib_dir}")
    endif()
    set_target_properties(p10 stax PROPERTIES
        INSTALL_RPATH "${_tp_lib_rpath}"
        BUILD_RPATH "${_tp_lib_build_rpath}"
    )
    set_target_properties(tp_python PROPERTIES
        INSTALL_RPATH "${_tp_lib_rpath}"
        BUILD_RPATH "${_tp_lib_build_rpath}"
    )
    set_target_properties(_C PROPERTIES
        INSTALL_RPATH "${_tp_ext_rpath}"
        BUILD_RPATH "${_tp_ext_build_rpath}"
    )
    # DTK's libMIOpen links libhipnn.so, which carries no SONAME; a
    # DT_RPATH inherited from the extension is what lets that dependency
    # resolve from the DTK root without LD_LIBRARY_PATH. RUNPATH would only
    # apply to direct dependencies of each object.
    if(USE_DCU)
        foreach(_tp_dcu_target IN ITEMS p10 stax tp_python _C)
            target_link_options(${_tp_dcu_target} PRIVATE "-Wl,--disable-new-dtags")
        endforeach()
    endif()
endif()

# Installation
set(TP_INSTALL_TARGETS p10 stax)
if(TARGET tp_python)
    list(APPEND TP_INSTALL_TARGETS tp_python)
endif()
if(NOT MSVC)
    install(TARGETS ${TP_INSTALL_TARGETS}
        LIBRARY DESTINATION tensorplay/lib
        RUNTIME DESTINATION tensorplay/lib
    )
endif()

install(TARGETS _C
    LIBRARY DESTINATION tensorplay/_C
    RUNTIME DESTINATION tensorplay/_C
)

if(WIN32 AND TP_USE_GLOO AND TP_LIBUV_LIBRARY)
    set(_TP_LIBUV_DLL_CANDIDATES)
    get_filename_component(_TP_LIBUV_LIB_DIR
        "${TP_LIBUV_LIBRARY}" DIRECTORY)
    get_filename_component(_TP_LIBUV_ROOT
        "${_TP_LIBUV_LIB_DIR}/.." ABSOLUTE)
    list(APPEND _TP_LIBUV_DLL_CANDIDATES
        "${_TP_LIBUV_ROOT}/bin/uv.dll"
        "${_TP_LIBUV_LIB_DIR}/uv.dll")
    if(DEFINED ENV{libuv_ROOT})
        list(APPEND _TP_LIBUV_DLL_CANDIDATES
            "$ENV{libuv_ROOT}/bin/uv.dll"
            "$ENV{libuv_ROOT}/uv.dll")
    endif()
    foreach(_TP_LIBUV_DLL IN LISTS _TP_LIBUV_DLL_CANDIDATES)
        if(EXISTS "${_TP_LIBUV_DLL}")
            install(FILES "${_TP_LIBUV_DLL}" DESTINATION tensorplay/lib)
            file(COPY "${_TP_LIBUV_DLL}" DESTINATION "${TP_LIB_DIR}")
            message(STATUS "Bundling Windows runtime DLL: ${_TP_LIBUV_DLL}")
            break()
        endif()
    endforeach()
endif()

if(APPLE AND OpenMP_CXX_FOUND AND OpenMP_omp_LIBRARY AND EXISTS "${OpenMP_omp_LIBRARY}")
    get_filename_component(_tp_omp_realpath "${OpenMP_omp_LIBRARY}" REALPATH)
    install(FILES "${_tp_omp_realpath}" DESTINATION tensorplay/lib RENAME libomp.dylib)
    configure_file("${_tp_omp_realpath}" "${TP_LIB_DIR}/libomp.dylib" COPYONLY)
    message(STATUS "Bundling macOS OpenMP runtime: ${_tp_omp_realpath}")
    set(_tp_omp_refs "${OpenMP_omp_LIBRARY}")
    if(NOT "${_tp_omp_realpath}" STREQUAL "${OpenMP_omp_LIBRARY}")
        list(APPEND _tp_omp_refs "${_tp_omp_realpath}")
    endif()
    install(CODE "
        set(_tp_omp_installed \"\${CMAKE_INSTALL_PREFIX}/tensorplay/lib/libomp.dylib\")
        if(EXISTS \"\${_tp_omp_installed}\")
            execute_process(COMMAND install_name_tool -id \"@rpath/libomp.dylib\" \"\${_tp_omp_installed}\")
            execute_process(COMMAND codesign -f -s - \"\${_tp_omp_installed}\")
        endif()
        file(GLOB _tp_apple_bins
            \"\${CMAKE_INSTALL_PREFIX}/tensorplay/lib/*.dylib\"
            \"\${CMAKE_INSTALL_PREFIX}/tensorplay/_C/*.so\")
        foreach(_bin IN LISTS _tp_apple_bins)
            if(NOT IS_SYMLINK \"\${_bin}\" AND NOT \"\${_bin}\" STREQUAL \"\${_tp_omp_installed}\")
                execute_process(
                    COMMAND otool -L \"\${_bin}\"
                    OUTPUT_VARIABLE _tp_otool_out
                    ERROR_QUIET)
                set(_tp_changed FALSE)
                foreach(_ref IN ITEMS ${_tp_omp_refs})
                    string(FIND \"\${_tp_otool_out}\" \"\${_ref}\" _tp_idx)
                    if(_tp_idx GREATER_EQUAL 0)
                        execute_process(COMMAND install_name_tool -change \"\${_ref}\" \"@rpath/libomp.dylib\" \"\${_bin}\")
                        set(_tp_changed TRUE)
                    endif()
                endforeach()
                if(_tp_changed)
                    execute_process(COMMAND codesign -f -s - \"\${_bin}\")
                endif()
            endif()
        endforeach()
    ")
endif()

if(APPLE AND _tp_codec_prefix)
    if(TP_USE_LIBJPEG AND EXISTS "${TP_JPEG_LIBRARY}")
        get_filename_component(_tp_jpeg_real "${TP_JPEG_LIBRARY}" REALPATH)
        install(FILES "${_tp_jpeg_real}" DESTINATION tensorplay/lib RENAME libjpeg.8.dylib)
        configure_file("${_tp_jpeg_real}" "${TP_LIB_DIR}/libjpeg.8.dylib" COPYONLY)
        message(STATUS "Bundling macOS JPEG runtime: ${_tp_jpeg_real}")
    endif()
    if(TP_USE_LIBPNG AND EXISTS "${TP_PNG_LIBRARY}")
        get_filename_component(_tp_png_real "${TP_PNG_LIBRARY}" REALPATH)
        install(FILES "${_tp_png_real}" DESTINATION tensorplay/lib RENAME libpng16.16.dylib)
        configure_file("${_tp_png_real}" "${TP_LIB_DIR}/libpng16.16.dylib" COPYONLY)
        message(STATUS "Bundling macOS PNG runtime: ${_tp_png_real}")
    endif()
    if(TP_USE_LIBPNG)
        if(TP_ZLIB_LIBRARY AND EXISTS "${TP_ZLIB_LIBRARY}")
            get_filename_component(_tp_zlib_real "${TP_ZLIB_LIBRARY}" REALPATH)
            install(FILES "${_tp_zlib_real}" DESTINATION tensorplay/lib RENAME libz.1.dylib)
            configure_file("${_tp_zlib_real}" "${TP_LIB_DIR}/libz.1.dylib" COPYONLY)
            message(STATUS "Bundling macOS zlib runtime: ${_tp_zlib_real}")
        else()
            message(FATAL_ERROR "libpng requires libz.1.dylib under ${_tp_codec_prefix}/lib")
        endif()
    endif()
endif()

# version.py is generated at build time (gitignored, so scikit-build-core's
# wheel.packages pass cannot pick it up); it must be installed explicitly or
# the shipped wheel cannot `import tensorplay`.
install(FILES "${TP_VERSION_PY}"
    DESTINATION tensorplay
)

# Install generated stub files (.pyi) to tensorplay/_C
# Generated by the codegen custom target into ${CMAKE_SOURCE_DIR}/tensorplay/_C
# (or ${CMAKE_CURRENT_BINARY_DIR}/tensorplay/_C, whichever exists)
install(DIRECTORY "${CMAKE_SOURCE_DIR}/tensorplay/_C/"
    DESTINATION tensorplay/_C
    FILES_MATCHING PATTERN "*.pyi"
)
install(FILES "${CMAKE_SOURCE_DIR}/tensorplay/functional.pyi"
    DESTINATION tensorplay
)

# Generated kernels are compiled at runtime against the runtime headers; the
# wheel must carry them or the ISA feasibility probe and every JIT route stay
# disabled in installed environments (stax/cpp_builder resolves the installed
# layout under tensorplay/include).  build/include carries the generated
# sleef.h the vector shims gate their per-ISA declarations behind; skip the
# rule for configurations that never generate it.
install(DIRECTORY "${CMAKE_SOURCE_DIR}/p10/include/"
    DESTINATION tensorplay/include/p10
)
if(EXISTS "${CMAKE_BINARY_DIR}/include")
    install(DIRECTORY "${CMAKE_BINARY_DIR}/include/"
        DESTINATION tensorplay/include/generated
    )
endif()
# The generated op declarations that p10's Tensor.h pulls in.  Only the
# headers belong in the wheel; the .cpp definitions are compiled into
# libp10 at build time.
if(EXISTS "${CMAKE_BINARY_DIR}/generated")
    install(DIRECTORY "${CMAKE_BINARY_DIR}/generated/"
        DESTINATION tensorplay/include/generated_ops
        FILES_MATCHING PATTERN "*.h"
    )
endif()
# The Python bridge headers a C++ extension's generated binding includes
# (#include "CPythonBridge.h"); the implementation lives in libtp_python.
install(DIRECTORY "${CMAKE_SOURCE_DIR}/src/bindings/python/"
    DESTINATION tensorplay/include/bindings
    FILES_MATCHING PATTERN "*.h"
)

# Type stubs for the _C extension are generated into the package source tree
# so IDEs and type checkers pick them up both in-tree and from the install
# rule above.  Like the other codegen outputs, the stub is a dedicated custom
# command: its outputs, template, schema, binding source, and documentation
# module are all tracked as dependencies, and the stub target is a dependency
# of the extension target so a stale stub cannot survive a build.
file(GLOB_RECURSE tp_pyi_python CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/*.py")
add_custom_command(
    OUTPUT
    "${TP_PACKAGE_DIR}/_C/__init__.pyi"
    "${TP_PACKAGE_DIR}/_C/_VariableFunctions.pyi"
    "${TP_PACKAGE_DIR}/functional.pyi"
    COMMAND
    ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
        ${Python_EXECUTABLE} -m tools.codegen.main
        --yaml config/native_functions.yaml
        --out_dir ${GEN_INCLUDE_DIR}
        --targets PyiStub
        --pyi_template "${TP_PACKAGE_DIR}"
        --pyi_out "${TP_PACKAGE_DIR}"
    DEPENDS
        "${TP_PACKAGE_DIR}/_C/__init__.pyi.in"
        "${TP_PACKAGE_DIR}/_C/_VariableFunctions.pyi.in"
        "${TP_PACKAGE_DIR}/functional.pyi.in"
        "${TP_PACKAGE_DIR}/functional.py"
        "${TP_PACKAGE_DIR}/_docs.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/config/native_functions.yaml"
        ${TP_CODEGEN_TAGS}
        "${CMAKE_CURRENT_SOURCE_DIR}/src/bindings/python/DType.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/gen_pyi.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/api_types.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/model.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen/main.py"
        ${tp_pyi_python}
        ${tp_codegen_reference}
    WORKING_DIRECTORY
        "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Generating type stubs from native_functions.yaml"
)
add_custom_target(tensorplay_stubs DEPENDS
    "${TP_PACKAGE_DIR}/_C/__init__.pyi"
    "${TP_PACKAGE_DIR}/_C/_VariableFunctions.pyi"
    "${TP_PACKAGE_DIR}/functional.pyi"
)
add_dependencies(_C tensorplay_stubs)

# Add custom target for building python extension
add_custom_target(build_python
    COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target _C
    COMMENT "Building Python extension"
)


# Strip non-dynamic symbol tables (.symtab/.strtab) and debug sections from
# Linux binary release wheels while preserving .dynsym and .nv_fatbin.
set(_tp_strip_default OFF)
if(UNIX AND NOT APPLE AND CMAKE_BUILD_TYPE STREQUAL "Release" AND "$ENV{TENSORPLAY_BINARY_BUILD}" STREQUAL "1")
    set(_tp_strip_default ON)
endif()
option(TP_STRIP_BINARIES "Strip unneeded symbols from shared libraries on Linux" ${_tp_strip_default})
if(TP_STRIP_BINARIES AND UNIX AND NOT APPLE AND CMAKE_STRIP)
    install(CODE "
        file(GLOB_RECURSE _tp_so_files
            \"\${CMAKE_INSTALL_PREFIX}/tensorplay/*.so\"
            \"\${CMAKE_INSTALL_PREFIX}/tensorplay/*.so.*\")
        foreach(_so IN LISTS _tp_so_files)
            if(NOT IS_SYMLINK \"\${_so}\")
                execute_process(COMMAND \"${CMAKE_STRIP}\" --strip-unneeded \"\${_so}\")
            endif()
        endforeach()
    ")
endif()

# Testing support
option(BUILD_TESTS "Build tests" OFF)
if(BUILD_TESTS)
    enable_testing()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/CMakeLists.txt")
        add_subdirectory(test)
    endif()
endif()
