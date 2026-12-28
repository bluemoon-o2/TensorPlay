# Locate the Hygon DCU (DTK) toolchain and enable the HIP language.
#
# Sets TP_FOUND_DCU=TRUE and the variables listed below when a usable DTK
# installation is present; returns silently otherwise so the caller can
# report a clean configuration error.
#
# Exports:
#   TP_FOUND_DCU          TRUE when a usable DTK/HIP toolchain is configured
#   TP_DCU_ROOT           DTK installation root
#   TP_DCU_LIBRARY_DIR    directory containing DTK runtime and math libraries
#   TP_DCU_VERSION        DTK release version (e.g. "26.04")
#   TP_DCU_ARCH           semicolon-separated offload arch list (e.g. "gfx936")
#   TP_DCU_GCC_TOOLCHAIN  GCC prefix forwarded via --gcc-toolchain=<prefix>
#   TP_DCU_HAS_MIOPEN     TRUE when libMIOpen.so is present under DTK
#   TP_DCU_JOBS           max concurrent compiles in Ninja tp_dcu_device pool
#   TP_HIP_VERSION        HIP runtime version reported by hipconfig
#   TP_HIP_LIBRARIES      DTK runtime, math, and DNN libraries
#   TP_HIP_INCLUDE_DIRS   DTK include directories
#   TP_HIP_CXX_FLAGS      compile flags for staged DCU C++/HIP sources

set(TP_FOUND_DCU FALSE)
set(TP_DCU_HAS_MIOPEN FALSE)

function(_tp_dcu_is_dtk_root dir out_var)
  set(_ok FALSE)
  if(EXISTS "${dir}/include/hip/hip_runtime.h")
    if(EXISTS "${dir}/lib/libgalaxyhip.so" OR
       EXISTS "${dir}/lib64/libgalaxyhip.so" OR
       EXISTS "${dir}/.dtk_version" OR
       EXISTS "${dir}/include/du_mma.h" OR
       EXISTS "${dir}/dcc/bin/clang++")
      set(_ok TRUE)
    endif()
  endif()
  set(${out_var} ${_ok} PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# 1. Discover DTK installation root
# ---------------------------------------------------------------------------
set(_tp_dcu_root "")
if(DEFINED DTK_ROOT AND NOT "${DTK_ROOT}" STREQUAL "")
  file(TO_CMAKE_PATH "${DTK_ROOT}" _tp_dcu_root)
  if(NOT EXISTS "${_tp_dcu_root}")
    message(FATAL_ERROR
      "DTK_ROOT is set to '${_tp_dcu_root}' but does not exist.")
  endif()
elseif(DEFINED ENV{DTK_ROOT} AND NOT "$ENV{DTK_ROOT}" STREQUAL "")
  file(TO_CMAKE_PATH "$ENV{DTK_ROOT}" _tp_dcu_root)
  if(NOT EXISTS "${_tp_dcu_root}")
    message(FATAL_ERROR
      "ENV{DTK_ROOT} is set to '${_tp_dcu_root}' but does not exist.")
  endif()
endif()

if(NOT _tp_dcu_root)
  set(_tp_dcu_candidates "")
  if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
    file(TO_CMAKE_PATH "$ENV{ROCM_PATH}" _tp_rocm_env)
    _tp_dcu_is_dtk_root("${_tp_rocm_env}" _tp_rocm_is_dtk)
    if(_tp_rocm_is_dtk)
      list(APPEND _tp_dcu_candidates "${_tp_rocm_env}")
    endif()
  endif()
  list(APPEND _tp_dcu_candidates
    "/opt/dtk"
    "/public/software/compiler/dtk-26.10"
    "/public/software/compiler/dtk-26.04")
  foreach(_cand IN LISTS _tp_dcu_candidates)
    if(EXISTS "${_cand}/include/hip/hip_runtime.h")
      set(_tp_dcu_root "${_cand}")
      break()
    endif()
  endforeach()
endif()

if(NOT _tp_dcu_root OR NOT EXISTS "${_tp_dcu_root}/include/hip/hip_runtime.h")
  message(STATUS "No usable Hygon DTK install found; DCU backend unavailable.")
  return()
endif()

set(TP_DCU_ROOT "${_tp_dcu_root}" CACHE INTERNAL "Hygon DTK root")
# DTK keeps internal CMake packages (amd_comgr, hsa-runtime64) under
# dcc/comgr/lib64/cmake and .hyhal/lib/cmake; expose both the roots and the
# explicit cmake subdirs in CMAKE_PREFIX_PATH and ENV{CMAKE_PREFIX_PATH} so
# enable_language(HIP) try_compile subprojects resolve find_dependency cleanly.
set(_tp_dcu_prefix_dirs "${TP_DCU_ROOT}")
foreach(_sub IN ITEMS
    "lib64/cmake"
    "lib/cmake"
    "dcc/comgr/lib64/cmake"
    "dcc/comgr"
    ".hyhal/lib/cmake"
    ".hyhal")
  if(EXISTS "${TP_DCU_ROOT}/${_sub}")
    list(APPEND _tp_dcu_prefix_dirs "${TP_DCU_ROOT}/${_sub}")
  endif()
endforeach()
list(PREPEND CMAKE_PREFIX_PATH ${_tp_dcu_prefix_dirs})
set(_tp_env_prefix "$ENV{CMAKE_PREFIX_PATH}")
foreach(_dir IN LISTS _tp_dcu_prefix_dirs)
  if(NOT "${_tp_env_prefix}" STREQUAL "")
    string(FIND ":${_tp_env_prefix}:" ":${_dir}:" _tp_dir_pos)
    if(_tp_dir_pos EQUAL -1)
      set(_tp_env_prefix "${_dir}:${_tp_env_prefix}")
    endif()
  else()
    set(_tp_env_prefix "${_dir}")
  endif()
endforeach()
set(ENV{CMAKE_PREFIX_PATH} "${_tp_env_prefix}")
message(STATUS "Found Hygon DTK: ${TP_DCU_ROOT}")

# ---------------------------------------------------------------------------
# 2. Parse DTK release version and HIP runtime version
# ---------------------------------------------------------------------------
set(_tp_dcu_version "")
foreach(_ver_file IN ITEMS
    "${TP_DCU_ROOT}/.info/version-dev"
    "${TP_DCU_ROOT}/.info/rocm_version"
    "${TP_DCU_ROOT}/.info/version"
    "${TP_DCU_ROOT}/.dtk_version")
  if(EXISTS "${_ver_file}")
    file(READ "${_ver_file}" _ver_text)
    string(STRIP "${_ver_text}" _ver_text)
    if(_ver_text MATCHES "([0-9]+\\.[0-9]+(\\.[0-9]+)?)")
      set(_tp_dcu_version "${CMAKE_MATCH_1}")
      break()
    endif()
  endif()
endforeach()
if(NOT _tp_dcu_version)
  get_filename_component(_tp_dcu_realpath "${TP_DCU_ROOT}" REALPATH)
  foreach(_path_cand IN ITEMS "${TP_DCU_ROOT}" "${_tp_dcu_realpath}")
    if(_path_cand MATCHES "[dD][tT][kK][-_]?([0-9]+\\.[0-9]+(\\.[0-9]+)?)")
      set(_tp_dcu_version "${CMAKE_MATCH_1}")
      break()
    endif()
  endforeach()
endif()
set(TP_DCU_VERSION "${_tp_dcu_version}" CACHE INTERNAL "Hygon DTK release version")

set(_tp_hip_version "")
find_program(TP_DCU_HIPCONFIG hipconfig
  HINTS "${TP_DCU_ROOT}/bin"
  NO_DEFAULT_PATH)
if(NOT TP_DCU_HIPCONFIG)
  find_program(TP_DCU_HIPCONFIG hipconfig HINTS "${TP_DCU_ROOT}/bin")
endif()
if(TP_DCU_HIPCONFIG)
  execute_process(
    COMMAND "${TP_DCU_HIPCONFIG}" --version
    RESULT_VARIABLE _tp_hipconfig_rc
    OUTPUT_VARIABLE _tp_hipconfig_out
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(_tp_hipconfig_rc EQUAL 0)
    set(_tp_hip_version "${_tp_hipconfig_out}")
  endif()
endif()
set(TP_HIP_VERSION "${_tp_hip_version}" CACHE INTERNAL "HIP runtime version")

# ---------------------------------------------------------------------------
# 3. Detect DCU target architecture(s) (TP_DCU_ARCH)
# ---------------------------------------------------------------------------
# Note: DTK's rocm_agent_enumerator enumerates every supported target family
# rather than only the local accelerator. Prefer amdgpu-arch, then rocminfo,
# and fall back cleanly to gfx936 on GPU-less build hosts.
if(NOT TP_DCU_ARCH AND DEFINED ENV{TP_DCU_ARCH} AND NOT "$ENV{TP_DCU_ARCH}" STREQUAL "")
  set(TP_DCU_ARCH "$ENV{TP_DCU_ARCH}")
endif()
if(NOT TP_DCU_ARCH)
  set(_tp_dcu_detected_arches "")
  set(_tp_amdgpu_arch "")
  foreach(_arch_bin IN ITEMS
      "${TP_DCU_ROOT}/llvm/bin/amdgpu-arch"
      "${TP_DCU_ROOT}/dcc/bin/amdgpu-arch"
      "${TP_DCU_ROOT}/bin/amdgpu-arch")
    if(EXISTS "${_arch_bin}")
      set(_tp_amdgpu_arch "${_arch_bin}")
      break()
    endif()
  endforeach()
  if(_tp_amdgpu_arch)
    execute_process(
      COMMAND "${_tp_amdgpu_arch}"
      RESULT_VARIABLE _tp_arch_rc
      OUTPUT_VARIABLE _tp_arch_out
      ERROR_QUIET
      OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(_tp_arch_rc EQUAL 0 AND NOT "${_tp_arch_out}" STREQUAL "")
      string(REGEX REPLACE "[\r\n]+" ";" _tp_arch_lines "${_tp_arch_out}")
      foreach(_line IN LISTS _tp_arch_lines)
        string(STRIP "${_line}" _line)
        if(_line MATCHES "^(gfx[0-9a-zA-Z]+)" AND NOT _line STREQUAL "gfx000")
          list(APPEND _tp_dcu_detected_arches "${CMAKE_MATCH_1}")
        endif()
      endforeach()
    endif()
  endif()
  if(NOT _tp_dcu_detected_arches)
    find_program(_tp_rocminfo rocminfo HINTS "${TP_DCU_ROOT}/bin")
    if(_tp_rocminfo)
      execute_process(
        COMMAND "${_tp_rocminfo}"
        RESULT_VARIABLE _tp_rocminfo_rc
        OUTPUT_VARIABLE _tp_rocminfo_out
        ERROR_QUIET)
      if(_tp_rocminfo_rc EQUAL 0 AND NOT "${_tp_rocminfo_out}" STREQUAL "")
        string(REGEX MATCHALL "Name:[ \t]+gfx[0-9a-zA-Z]+" _tp_rocminfo_hits "${_tp_rocminfo_out}")
        foreach(_hit IN LISTS _tp_rocminfo_hits)
          if(_hit MATCHES "Name:[ \t]+(gfx[0-9a-zA-Z]+)")
            set(_arch_name "${CMAKE_MATCH_1}")
            if(NOT _arch_name STREQUAL "gfx000")
              list(APPEND _tp_dcu_detected_arches "${_arch_name}")
            endif()
          endif()
        endforeach()
      endif()
    endif()
  endif()
  if(_tp_dcu_detected_arches)
    list(REMOVE_DUPLICATES _tp_dcu_detected_arches)
    set(TP_DCU_ARCH "${_tp_dcu_detected_arches}")
  else()
    message(STATUS "No live DCU device detected during configure; defaulting TP_DCU_ARCH to gfx936.")
    set(TP_DCU_ARCH "gfx936")
  endif()
endif()

string(REPLACE "," ";" TP_DCU_ARCH "${TP_DCU_ARCH}")
string(REPLACE " " ";" TP_DCU_ARCH "${TP_DCU_ARCH}")
set(_tp_dcu_arch_clean "")
foreach(_a IN LISTS TP_DCU_ARCH)
  string(STRIP "${_a}" _a)
  if(NOT "${_a}" STREQUAL "")
    list(APPEND _tp_dcu_arch_clean "${_a}")
  endif()
endforeach()
list(REMOVE_DUPLICATES _tp_dcu_arch_clean)
set(TP_DCU_ARCH "${_tp_dcu_arch_clean}" CACHE STRING "Hygon DCU offload architectures" FORCE)
message(STATUS "Hygon DCU arch list: ${TP_DCU_ARCH}")

# ---------------------------------------------------------------------------
# 4. Derive GCC toolchain prefix for DTK Clang/HIP (-std=c++20)
# ---------------------------------------------------------------------------
# On enterprise Linux hosts whose system GCC predates C++20 (<bit>, <concepts>,
# <span>), DTK clang++ must receive --gcc-toolchain=<prefix> pointing at the
# modern GCC installation used by CMAKE_CXX_COMPILER.
if(NOT DEFINED TP_DCU_GCC_TOOLCHAIN AND DEFINED ENV{TP_DCU_GCC_TOOLCHAIN}
   AND NOT "$ENV{TP_DCU_GCC_TOOLCHAIN}" STREQUAL "")
  set(TP_DCU_GCC_TOOLCHAIN "$ENV{TP_DCU_GCC_TOOLCHAIN}")
endif()

if(NOT TP_DCU_GCC_TOOLCHAIN)
  set(_tp_gcc_probe_bins "")
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER)
    list(APPEND _tp_gcc_probe_bins "${CMAKE_CXX_COMPILER}")
    get_filename_component(_tp_cxx_real "${CMAKE_CXX_COMPILER}" REALPATH)
    if(NOT _tp_cxx_real STREQUAL "${CMAKE_CXX_COMPILER}")
      list(APPEND _tp_gcc_probe_bins "${_tp_cxx_real}")
    endif()
  else()
    find_program(_tp_gxx_fallback g++)
    if(_tp_gxx_fallback)
      list(APPEND _tp_gcc_probe_bins "${_tp_gxx_fallback}")
      get_filename_component(_tp_gxx_real "${_tp_gxx_fallback}" REALPATH)
      if(NOT _tp_gxx_real STREQUAL "${_tp_gxx_fallback}")
        list(APPEND _tp_gcc_probe_bins "${_tp_gxx_real}")
      endif()
    endif()
  endif()

  foreach(_bin IN LISTS _tp_gcc_probe_bins)
    get_filename_component(_bin_dir "${_bin}" DIRECTORY)
    get_filename_component(_prefix "${_bin_dir}" DIRECTORY)
    if(NOT _prefix STREQUAL "/usr" AND NOT _prefix STREQUAL "/" AND
       (EXISTS "${_prefix}/lib/gcc" OR EXISTS "${_prefix}/lib64" OR
        EXISTS "${_prefix}/include/c++"))
      set(TP_DCU_GCC_TOOLCHAIN "${_prefix}")
      break()
    endif()
  endforeach()
endif()

if(TP_DCU_GCC_TOOLCHAIN)
  file(TO_CMAKE_PATH "${TP_DCU_GCC_TOOLCHAIN}" TP_DCU_GCC_TOOLCHAIN)
  set(TP_DCU_GCC_TOOLCHAIN "${TP_DCU_GCC_TOOLCHAIN}" CACHE PATH
      "GCC toolchain prefix forwarded to DTK Clang/HIP")
  message(STATUS "DCU GCC toolchain for HIP/Clang: ${TP_DCU_GCC_TOOLCHAIN}")
else()
  set(TP_DCU_GCC_TOOLCHAIN "" CACHE PATH
      "GCC toolchain prefix forwarded to DTK Clang/HIP")
endif()

# ---------------------------------------------------------------------------
# 5. Locate DTK HIP compiler and enable the HIP language
# ---------------------------------------------------------------------------
set(_tp_dcu_hip_compiler "")
if(DEFINED ENV{HIP_CLANG_PATH} AND EXISTS "$ENV{HIP_CLANG_PATH}/clang++")
  file(TO_CMAKE_PATH "$ENV{HIP_CLANG_PATH}/clang++" _tp_dcu_hip_compiler)
endif()
if(NOT _tp_dcu_hip_compiler)
  foreach(_cc_cand IN ITEMS
      "${TP_DCU_ROOT}/llvm/bin/clang++"
      "${TP_DCU_ROOT}/dcc/bin/clang++"
      "${TP_DCU_ROOT}/lib/llvm/bin/clang++"
      "${TP_DCU_ROOT}/bin/hipcc")
    if(EXISTS "${_cc_cand}")
      set(_tp_dcu_hip_compiler "${_cc_cand}")
      break()
    endif()
  endforeach()
endif()
if(NOT _tp_dcu_hip_compiler)
  message(STATUS "DTK HIP compiler not found under ${TP_DCU_ROOT}.")
  return()
endif()

if(NOT DEFINED ENV{ROCM_PATH} OR NOT EXISTS "$ENV{ROCM_PATH}")
  set(ENV{ROCM_PATH} "${TP_DCU_ROOT}")
endif()
if(NOT DEFINED ENV{HIP_PATH} OR NOT EXISTS "$ENV{HIP_PATH}")
  set(ENV{HIP_PATH} "${TP_DCU_ROOT}")
endif()

set(CMAKE_HIP_COMPILER "${_tp_dcu_hip_compiler}" CACHE FILEPATH "DTK HIP compiler" FORCE)
set(CMAKE_HIP_PLATFORM "amd" CACHE STRING "HIP platform" FORCE)
set(CMAKE_HIP_ARCHITECTURES ${TP_DCU_ARCH})

# Seed --gcc-toolchain before enable_language(HIP) so CMake's compiler-check
# compile and link steps use the same modern libstdc++ as CMAKE_CXX_COMPILER.
if(TP_DCU_GCC_TOOLCHAIN)
  if(NOT CMAKE_HIP_FLAGS_INIT MATCHES "--gcc-toolchain=")
    string(APPEND CMAKE_HIP_FLAGS_INIT " --gcc-toolchain=${TP_DCU_GCC_TOOLCHAIN}")
  endif()
  if(DEFINED CMAKE_HIP_FLAGS AND NOT CMAKE_HIP_FLAGS MATCHES "--gcc-toolchain=")
    string(APPEND CMAKE_HIP_FLAGS " --gcc-toolchain=${TP_DCU_GCC_TOOLCHAIN}")
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND
     NOT CMAKE_CXX_FLAGS MATCHES "--gcc-toolchain=")
    string(APPEND CMAKE_CXX_FLAGS " --gcc-toolchain=${TP_DCU_GCC_TOOLCHAIN}")
  endif()
endif()

enable_language(HIP)
message(STATUS "DCU HIP language enabled with compiler: ${CMAKE_HIP_COMPILER}")
message(STATUS "DCU HIP architectures: ${CMAKE_HIP_ARCHITECTURES}")

# DTK's hip-lang-config.cmake injects legacy forced early-inlining flags
# (-mllvm -amdgpu-early-inline-all=true -mllvm -amdgpu-function-calls=false)
# that cause severe device IR bloat and slow compiles. Strip them from both
# CMAKE_HIP_FLAGS* and imported hip-lang::device / hip::device targets so
# LLVM uses normal cost-based inlining.
option(TP_DCU_FAST_HIP_COMPILE
       "Strip forced early-inlining AMDGPU flags for faster DCU compiles" ON)
if(TP_DCU_FAST_HIP_COMPILE)
  foreach(_hip_flag_var IN ITEMS
      CMAKE_HIP_FLAGS
      CMAKE_HIP_FLAGS_RELEASE
      CMAKE_HIP_FLAGS_RELWITHDEBINFO
      CMAKE_HIP_FLAGS_MINSIZEREL
      CMAKE_HIP_FLAGS_DEBUG)
    if(DEFINED ${_hip_flag_var})
      string(REGEX REPLACE "-mllvm[ \t]+-amdgpu-early-inline-all=true" ""
             ${_hip_flag_var} "${${_hip_flag_var}}")
      string(REGEX REPLACE "-mllvm[ \t]+-amdgpu-function-calls=false" ""
             ${_hip_flag_var} "${${_hip_flag_var}}")
    endif()
  endforeach()
  foreach(_hip_tgt IN ITEMS hip-lang::device hip::device hip-lang::amdhip64 hip::amdhip64)
    if(TARGET ${_hip_tgt})
      get_target_property(_tgt_opts ${_hip_tgt} INTERFACE_COMPILE_OPTIONS)
      if(_tgt_opts AND NOT _tgt_opts STREQUAL "_tgt_opts-NOTFOUND")
        set(_cleaned_opts "")
        set(_skip_next FALSE)
        list(LENGTH _tgt_opts _opt_len)
        math(EXPR _opt_last "${_opt_len} - 1")
        foreach(_idx RANGE 0 ${_opt_last})
          if(_skip_next)
            set(_skip_next FALSE)
            continue()
          endif()
          list(GET _tgt_opts ${_idx} _item)
          if(_item MATCHES "(^|:)-mllvm>?$" AND _idx LESS _opt_last)
            math(EXPR _next_idx "${_idx} + 1")
            list(GET _tgt_opts ${_next_idx} _next_item)
            if(_next_item MATCHES "amdgpu-early-inline-all=true|amdgpu-function-calls=false")
              set(_skip_next TRUE)
              continue()
            endif()
          endif()
          if(_item MATCHES "amdgpu-early-inline-all=true|amdgpu-function-calls=false")
            string(REGEX REPLACE "-mllvm[ \t]+-amdgpu-early-inline-all=true" "" _item "${_item}")
            string(REGEX REPLACE "-mllvm[ \t]+-amdgpu-function-calls=false" "" _item "${_item}")
            string(REGEX REPLACE "-amdgpu-early-inline-all=true" "" _item "${_item}")
            string(REGEX REPLACE "-amdgpu-function-calls=false" "" _item "${_item}")
            string(STRIP "${_item}" _item_stripped)
            if(_item_stripped STREQUAL "" OR _item_stripped STREQUAL "SHELL:" OR
               _item_stripped MATCHES "^\\$<.*:(SHELL:)?[ \t]*>$")
              continue()
            endif()
          endif()
          list(APPEND _cleaned_opts "${_item}")
        endforeach()
        set_target_properties(${_hip_tgt} PROPERTIES
            INTERFACE_COMPILE_OPTIONS "${_cleaned_opts}")
      endif()
    endif()
  endforeach()
endif()

if(TP_DCU_GCC_TOOLCHAIN AND NOT CMAKE_HIP_FLAGS MATCHES "--gcc-toolchain=")
  string(APPEND CMAKE_HIP_FLAGS " --gcc-toolchain=${TP_DCU_GCC_TOOLCHAIN}")
endif()
if(NOT WIN32 AND NOT CMAKE_HIP_FLAGS MATCHES "(^| )-fPIC( |$)")
  string(APPEND CMAKE_HIP_FLAGS " -fPIC")
endif()
if(NOT CMAKE_HIP_FLAGS MATCHES "-std=c\\+\\+20")
  string(APPEND CMAKE_HIP_FLAGS " -std=c++20")
endif()
if(NOT CMAKE_HIP_FLAGS MATCHES "--offload-compress")
  string(APPEND CMAKE_HIP_FLAGS " --offload-compress")
endif()
if(NOT CMAKE_HIP_FLAGS MATCHES "-Wno-return-type")
  string(APPEND CMAKE_HIP_FLAGS " -Wno-return-type")
endif()
if(NOT CMAKE_HIP_FLAGS_RELEASE MATCHES "(^| )-g0( |$)")
  string(APPEND CMAKE_HIP_FLAGS_RELEASE " -g0")
endif()

# Shared preprocessor flags applied to staged DCU host and device sources.
set(TP_HIP_CXX_FLAGS
    -DTP_WARP_SIZE=64
    -DUSE_DCU
    -DUSE_ROCM
    -DUSE_CUDA
    -D__HIP_PLATFORM_AMD__=1
    -DHIP_ENABLE_WARP_SYNC_BUILTINS=1
    -DHIPBLAS_V2
    -DCUDA_HAS_FP16=1
    -D__HIP_NO_HALF_OPERATORS__=1
    -D__HIP_NO_HALF_CONVERSIONS__=1
    CACHE INTERNAL "HIP build flags applied to staged DCU sources")

# ---------------------------------------------------------------------------
# 6. Resolve DTK runtime, math, and DNN libraries
# ---------------------------------------------------------------------------
set(_tp_dcu_lib_dir "${TP_DCU_ROOT}/lib")
if(NOT EXISTS "${_tp_dcu_lib_dir}/libgalaxyhip.so" AND
   NOT EXISTS "${_tp_dcu_lib_dir}/libamdhip64.so" AND
   EXISTS "${TP_DCU_ROOT}/lib64")
  set(_tp_dcu_lib_dir "${TP_DCU_ROOT}/lib64")
endif()
set(TP_DCU_LIBRARY_DIR "${_tp_dcu_lib_dir}" CACHE INTERNAL "Hygon DTK library dir")

set(_tp_dcu_libs "")
if(EXISTS "${TP_DCU_LIBRARY_DIR}/libgalaxyhip.so")
  list(APPEND _tp_dcu_libs "${TP_DCU_LIBRARY_DIR}/libgalaxyhip.so")
elseif(EXISTS "${TP_DCU_LIBRARY_DIR}/libamdhip64.so")
  list(APPEND _tp_dcu_libs "${TP_DCU_LIBRARY_DIR}/libamdhip64.so")
else()
  message(STATUS "Neither libgalaxyhip.so nor libamdhip64.so found in ${TP_DCU_LIBRARY_DIR}.")
  return()
endif()

foreach(_lib_name IN ITEMS
    librocblas.so
    libhipblas.so
    libhipblaslt.so
    libhipsolver.so
    libhipsparse.so
    libhipfft.so
    libhiprand.so)
  if(EXISTS "${TP_DCU_LIBRARY_DIR}/${_lib_name}")
    list(APPEND _tp_dcu_libs "${TP_DCU_LIBRARY_DIR}/${_lib_name}")
  else()
    message(WARNING "DTK math library missing: ${TP_DCU_LIBRARY_DIR}/${_lib_name}")
  endif()
endforeach()

if(EXISTS "${TP_DCU_LIBRARY_DIR}/libMIOpen.so")
  list(APPEND _tp_dcu_libs "${TP_DCU_LIBRARY_DIR}/libMIOpen.so")
  set(TP_DCU_HAS_MIOPEN TRUE)
endif()

if(NOT WIN32)
  list(APPEND _tp_dcu_libs dl)
endif()

set(TP_HIP_LIBRARIES "${_tp_dcu_libs}" CACHE INTERNAL "DTK HIP runtime and math libraries")
set(TP_HIP_INCLUDE_DIRS "${TP_DCU_ROOT}/include" CACHE INTERNAL "DTK HIP include dirs")

# ---------------------------------------------------------------------------
# 7. Memory-aware Ninja job pool (tp_dcu_device)
# ---------------------------------------------------------------------------
if(NOT TP_DCU_MB_PER_JOB)
  set(TP_DCU_MB_PER_JOB 5120 CACHE STRING
      "Estimated RAM (MiB) per concurrent DCU device compile")
endif()
if(NOT DEFINED TP_DCU_JOBS AND DEFINED ENV{TP_DCU_JOBS} AND NOT "$ENV{TP_DCU_JOBS}" STREQUAL "")
  set(TP_DCU_JOBS "$ENV{TP_DCU_JOBS}" CACHE STRING
      "Max concurrent DCU device compiles in Ninja tp_dcu_device pool")
endif()
if(NOT TP_DCU_JOBS)
  cmake_host_system_information(RESULT _tp_dcu_mem_mb
                                QUERY TOTAL_PHYSICAL_MEMORY)
  cmake_host_system_information(RESULT _tp_dcu_nproc
                                QUERY NUMBER_OF_LOGICAL_CORES)

  # Respect Slurm and Linux cgroup memory limits so batch allocations on
  # large multi-socket nodes do not oversubscribe host RAM.
  if(DEFINED ENV{SLURM_MEM_PER_NODE} AND "$ENV{SLURM_MEM_PER_NODE}" MATCHES "^[0-9]+$")
    if(_tp_dcu_mem_mb LESS_EQUAL 0 OR "$ENV{SLURM_MEM_PER_NODE}" LESS _tp_dcu_mem_mb)
      set(_tp_dcu_mem_mb "$ENV{SLURM_MEM_PER_NODE}")
    endif()
  endif()
  if(EXISTS "/sys/fs/cgroup/memory.max")
    file(READ "/sys/fs/cgroup/memory.max" _tp_mem_max)
    string(STRIP "${_tp_mem_max}" _tp_mem_max)
    if(_tp_mem_max MATCHES "^[0-9]+$")
      # Divide in two steps to stay safely within 64-bit signed integer math.
      math(EXPR _tp_cg_mem_mb "${_tp_mem_max} / 1048576")
      if(_tp_cg_mem_mb GREATER 0 AND _tp_cg_mem_mb LESS _tp_dcu_mem_mb)
        set(_tp_dcu_mem_mb "${_tp_cg_mem_mb}")
      endif()
    endif()
  elseif(EXISTS "/sys/fs/cgroup/memory/memory.limit_in_bytes")
    file(READ "/sys/fs/cgroup/memory/memory.limit_in_bytes" _tp_mem_lim)
    string(STRIP "${_tp_mem_lim}" _tp_mem_lim)
    if(_tp_mem_lim MATCHES "^[0-9]+$" AND _tp_mem_lim LESS 9000000000000000000)
      math(EXPR _tp_cg_mem_mb "${_tp_mem_lim} / 1048576")
      if(_tp_cg_mem_mb GREATER 0 AND _tp_cg_mem_mb LESS _tp_dcu_mem_mb)
        set(_tp_dcu_mem_mb "${_tp_cg_mem_mb}")
      endif()
    endif()
  endif()

  # Respect Slurm and Linux cgroup CPU quotas.
  if(DEFINED ENV{SLURM_CPUS_PER_TASK} AND "$ENV{SLURM_CPUS_PER_TASK}" MATCHES "^[0-9]+$")
    if(_tp_dcu_nproc LESS_EQUAL 0 OR "$ENV{SLURM_CPUS_PER_TASK}" LESS _tp_dcu_nproc)
      set(_tp_dcu_nproc "$ENV{SLURM_CPUS_PER_TASK}")
    endif()
  endif()
  set(_tp_dcu_cgroup_cpus 0)
  if(EXISTS "/sys/fs/cgroup/cpu.max")
    file(READ "/sys/fs/cgroup/cpu.max" _tp_cpu_max)
    string(STRIP "${_tp_cpu_max}" _tp_cpu_max)
    if(_tp_cpu_max MATCHES "^([0-9]+)[ \t]+([0-9]+)$")
      math(EXPR _tp_dcu_cgroup_cpus "(${CMAKE_MATCH_1} + ${CMAKE_MATCH_2} - 1) / ${CMAKE_MATCH_2}")
    endif()
  elseif(EXISTS "/sys/fs/cgroup/cpu/cpu.cfs_quota_us" AND
         EXISTS "/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    file(READ "/sys/fs/cgroup/cpu/cpu.cfs_quota_us" _tp_cfs_quota)
    file(READ "/sys/fs/cgroup/cpu/cpu.cfs_period_us" _tp_cfs_period)
    string(STRIP "${_tp_cfs_quota}" _tp_cfs_quota)
    string(STRIP "${_tp_cfs_period}" _tp_cfs_period)
    if(_tp_cfs_quota MATCHES "^[0-9]+$" AND _tp_cfs_period MATCHES "^[0-9]+$" AND
       _tp_cfs_quota GREATER 0 AND _tp_cfs_period GREATER 0)
      math(EXPR _tp_dcu_cgroup_cpus "(${_tp_cfs_quota} + ${_tp_cfs_period} - 1) / ${_tp_cfs_period}")
    endif()
  endif()
  if(_tp_dcu_cgroup_cpus GREATER 0 AND
     (_tp_dcu_nproc LESS_EQUAL 0 OR _tp_dcu_cgroup_cpus LESS _tp_dcu_nproc))
    set(_tp_dcu_nproc "${_tp_dcu_cgroup_cpus}")
  endif()

  math(EXPR _tp_dcu_jobs "${_tp_dcu_mem_mb} / ${TP_DCU_MB_PER_JOB}")
  if(_tp_dcu_nproc GREATER 0 AND _tp_dcu_jobs GREATER _tp_dcu_nproc)
    set(_tp_dcu_jobs "${_tp_dcu_nproc}")
  endif()
  if(_tp_dcu_jobs LESS 1)
    set(_tp_dcu_jobs 1)
  elseif(_tp_dcu_jobs GREATER 32)
    set(_tp_dcu_jobs 32)
  endif()
  set(TP_DCU_JOBS "${_tp_dcu_jobs}" CACHE STRING
      "Max concurrent DCU device compiles in Ninja tp_dcu_device pool")
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS "tp_dcu_device=${TP_DCU_JOBS}")
  message(STATUS "DCU Ninja device pool: tp_dcu_device=${TP_DCU_JOBS}")
endif()

set(TP_FOUND_DCU TRUE)
message(STATUS "Hygon DCU SDK ready: root=${TP_DCU_ROOT}, dtk=${TP_DCU_VERSION}, hip=${TP_HIP_VERSION}, arch=${TP_DCU_ARCH}, miopen=${TP_DCU_HAS_MIOPEN}")
