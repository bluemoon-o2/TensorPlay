# Locate the MetaX GPU SDK (MACA or HPCC) and expose what a device build needs.
#
# Both SDK layouts ship a clang-based compiler driver (`mxcc` under MACA,
# `htcc` under HPCC) and a CUDA-compatible surface under tools/cu-bridge:
# the runtime, BLAS, DNN, FFT, RNG, solver, sparse and collective headers keep
# their CUDA spelling, and the wrapper headers route every call to the mc* or
# hc* libraries.  A translation unit therefore keeps #include <cuda_runtime.h>
# and friends and is compiled by mxcc/htcc instead of a host C++ compiler.
#
# Sets:
#   TP_MACA_FOUND           TRUE when the SDK and cu-bridge are usable
#   TP_MACA_IS_HPCC         TRUE when using the HPCC SDK (/opt/hpcc, htcc/hc*)
#   TP_MACA_PATH            SDK root ($MACA_PATH, $HPCC_PATH, /opt/maca, /opt/hpcc)
#   TP_MACA_MXCC            compiler driver (mxcc or htcc)
#   TP_MACA_INCLUDE_DIRS    include search path for device TUs
#   TP_MACA_HOST_INCLUDE_DIRS include search path for host TUs
#   TP_MACA_LIBRARY_DIR     library directory (lib64 or lib)
#   TP_MACA_LIBRARIES       libraries a device build links
#   TP_MACA_DEVICE_ARCH     offload architecture (xcore1000 on MACA, native on HPCC)
#   TP_MACA_HAS_FLASH_ATTN  TRUE when native libhcFlashAttn/libmcFlashAttn is present
#   TP_MACA_HAS_TLASS_EX    TRUE when native libhctlassEx/libmctlassEx is present
#   TP_MACA_HAS_CCL         TRUE when libhccl/libmccl and nccl.h are present

set(TP_MACA_FOUND FALSE)
set(TP_MACA_IS_HPCC FALSE)
set(TP_MACA_HAS_FLASH_ATTN FALSE)
set(TP_MACA_HAS_TLASS_EX FALSE)
set(TP_MACA_HAS_CCL FALSE)

# Resolve SDK root: prefer explicit existing env vars, then /opt/maca, then /opt/hpcc.
set(_tp_maca_candidates "")
if(DEFINED ENV{HPCC_PATH} AND EXISTS "$ENV{HPCC_PATH}")
  list(APPEND _tp_maca_candidates "$ENV{HPCC_PATH}")
endif()
if(DEFINED ENV{MACA_PATH} AND EXISTS "$ENV{MACA_PATH}")
  list(APPEND _tp_maca_candidates "$ENV{MACA_PATH}")
endif()
list(APPEND _tp_maca_candidates "/opt/maca" "/opt/hpcc")

set(_tp_detected_path "")
foreach(_cand IN LISTS _tp_maca_candidates)
  if(EXISTS "${_cand}/include/mcr/mc_runtime_api.h" AND
     EXISTS "${_cand}/mxgpu_llvm/bin/mxcc")
    set(_tp_detected_path "${_cand}")
    set(TP_MACA_IS_HPCC FALSE)
    break()
  elseif(EXISTS "${_cand}/include/hcr/hc_runtime_api.h" AND
         EXISTS "${_cand}/htgpu_llvm/bin/htcc")
    set(_tp_detected_path "${_cand}")
    set(TP_MACA_IS_HPCC TRUE)
    break()
  endif()
endforeach()

if(NOT _tp_detected_path)
  message(STATUS "Neither MACA (/opt/maca) nor HPCC (/opt/hpcc) SDK was found; the metax backend is unavailable.")
  return()
endif()

set(TP_MACA_PATH "${_tp_detected_path}" CACHE PATH "MetaX MACA/HPCC SDK root" FORCE)

set(TP_MACA_CU_BRIDGE "${TP_MACA_PATH}/tools/cu-bridge" CACHE PATH
    "cu-bridge root inside the MACA/HPCC SDK" FORCE)
if(NOT EXISTS "${TP_MACA_CU_BRIDGE}/include/cuda_runtime.h")
  message(STATUS "cu-bridge not found at ${TP_MACA_CU_BRIDGE}; the metax backend is unavailable.")
  return()
endif()

if(TP_MACA_IS_HPCC)
  set(TP_MACA_MXCC "${TP_MACA_PATH}/htgpu_llvm/bin/htcc" CACHE FILEPATH
      "HPCC compiler driver" FORCE)
  set(_tp_tlass_name "hctlass")
  set(_tp_lib_prefix "hc")
else()
  set(TP_MACA_MXCC "${TP_MACA_PATH}/mxgpu_llvm/bin/mxcc" CACHE FILEPATH
      "MACA compiler driver" FORCE)
  set(_tp_tlass_name "mctlass")
  set(_tp_lib_prefix "mc")
endif()

if(NOT EXISTS "${TP_MACA_MXCC}")
  message(STATUS "compiler driver not found at ${TP_MACA_MXCC}; the metax backend is unavailable.")
  return()
endif()

if(NOT TP_MACA_DEVICE_ARCH)
  if(TP_MACA_IS_HPCC)
    set(TP_MACA_DEVICE_ARCH "native" CACHE STRING
        "HPCC offload architecture (native auto-detects Mars X203 / C550)")
  else()
    set(TP_MACA_DEVICE_ARCH "xcore1000" CACHE STRING
        "MACA offload architecture (xcore1000 covers the C series)")
  endif()
endif()

# Generate a complete <cutlass/...> forward tree pointing at mctlass/ or hctlass/.
set(TP_MACA_CUTLASS_SHIM "${CMAKE_BINARY_DIR}/metax_cutlass_shim")
if(EXISTS "${TP_MACA_PATH}/include/${_tp_tlass_name}")
  file(GLOB_RECURSE _tp_mctlass_headers
       "${TP_MACA_PATH}/include/${_tp_tlass_name}/*.h"
       "${TP_MACA_PATH}/include/${_tp_tlass_name}/*.hpp")
  foreach(_tp_hdr IN LISTS _tp_mctlass_headers)
    file(RELATIVE_PATH _tp_rel "${TP_MACA_PATH}/include/${_tp_tlass_name}" "${_tp_hdr}")
    set(_tp_out "${TP_MACA_CUTLASS_SHIM}/cutlass/${_tp_rel}")
    set(_tp_body "#pragma once\n#include <cutlass/cutlass_wrapper.h>\n#include <${_tp_tlass_name}/${_tp_rel}>\n")
    get_filename_component(_tp_dir "${_tp_out}" DIRECTORY)
    file(MAKE_DIRECTORY "${_tp_dir}")
    set(_tp_old "")
    if(EXISTS "${_tp_out}")
      file(READ "${_tp_out}" _tp_old)
    endif()
    if(NOT _tp_old STREQUAL _tp_body)
      file(WRITE "${_tp_out}" "${_tp_body}")
    endif()
  endforeach()
endif()

if(TP_MACA_IS_HPCC)
  # On HPCC, clang's <built-in> runtime wrapper includes <thrust/limits.h>
  # before device macros finish defining, so /opt/hpcc/include must precede
  # cu-bridge/include to avoid circularly pulling <hcr/hc_runtime.h> too early.
  set(TP_MACA_INCLUDE_DIRS
    "${TP_MACA_CUTLASS_SHIM}"
    "${TP_MACA_PATH}/include"
    "${TP_MACA_CU_BRIDGE}/include"
  )
  set(_tp_dev_subdirs
      hcr hcblas hcdnn hcdnnLt hccl hcrand hcfft hcsolver hcsparse hcpti
      hcimage hcjpeg hctlass hctlassEx hcflashinfer flash_attn hccub cute)
  set(_tp_host_subdirs
      hcr hcblas hcdnn hcdnnLt hccl hcrand hcfft hcsolver hcsparse hcpti
      flash_attn hctlassEx)
else()
  set(TP_MACA_INCLUDE_DIRS
    "${TP_MACA_CUTLASS_SHIM}"
    "${TP_MACA_CU_BRIDGE}/include"
    "${TP_MACA_PATH}/include"
  )
  set(_tp_dev_subdirs
      mcr mcblas mcdnn mccl mcrand mcfft mcsolver mcsparse mcpti mcimage
      mcjpeg mctlass mctlassEx mcflashinfer flash_attn mccub cute)
  set(_tp_host_subdirs
      mcr mcblas mcdnn mccl mcrand mcfft mcsolver mcsparse mcpti
      flash_attn mctlassEx)
endif()

foreach(_tp_maca_sub IN LISTS _tp_dev_subdirs)
  if(EXISTS "${TP_MACA_PATH}/include/${_tp_maca_sub}")
    list(APPEND TP_MACA_INCLUDE_DIRS "${TP_MACA_PATH}/include/${_tp_maca_sub}")
  endif()
endforeach()

# Host translation units see only the library headers (template libraries like
# mctlass/hctlass/cute ship semaphore.h which shadows <semaphore.h>).
set(TP_MACA_HOST_INCLUDE_DIRS
  "${TP_MACA_CU_BRIDGE}/include"
  "${TP_MACA_PATH}/include"
  "${TP_MACA_PATH}/include/common"
)
foreach(_tp_maca_sub IN LISTS _tp_host_subdirs)
  if(EXISTS "${TP_MACA_PATH}/include/${_tp_maca_sub}")
    list(APPEND TP_MACA_HOST_INCLUDE_DIRS "${TP_MACA_PATH}/include/${_tp_maca_sub}")
  endif()
endforeach()

if(EXISTS "${TP_MACA_PATH}/lib64")
  set(TP_MACA_LIBRARY_DIR "${TP_MACA_PATH}/lib64")
else()
  set(TP_MACA_LIBRARY_DIR "${TP_MACA_PATH}/lib")
endif()

set(TP_MACA_LIBRARIES
  "${TP_MACA_LIBRARY_DIR}/lib${_tp_lib_prefix}runtime.so"
  "${TP_MACA_LIBRARY_DIR}/libruntime_cu.so"
  "${TP_MACA_LIBRARY_DIR}/lib${_tp_lib_prefix}compiler.so"
  "${TP_MACA_LIBRARY_DIR}/lib${_tp_lib_prefix}blas.so"
  "${TP_MACA_LIBRARY_DIR}/lib${_tp_lib_prefix}blasLt.so"
  "${TP_MACA_LIBRARY_DIR}/lib${_tp_lib_prefix}dnn.so"
  "${TP_MACA_LIBRARY_DIR}/lib${_tp_lib_prefix}cl.so"
  "${TP_MACA_LIBRARY_DIR}/lib${_tp_lib_prefix}rand.so"
  "${TP_MACA_LIBRARY_DIR}/lib${_tp_lib_prefix}fft.so"
  "${TP_MACA_LIBRARY_DIR}/lib${_tp_lib_prefix}solver.so"
  "${TP_MACA_LIBRARY_DIR}/lib${_tp_lib_prefix}sparse.so"
  "${TP_MACA_LIBRARY_DIR}/lib${_tp_lib_prefix}pti.so"
)

# Optional high-performance native libraries bundled with newer MACA/HPCC SDKs.
set(_tp_ccl_lib "${TP_MACA_LIBRARY_DIR}/lib${_tp_lib_prefix}cl.so")
if(EXISTS "${_tp_ccl_lib}" AND EXISTS "${TP_MACA_CU_BRIDGE}/include/nccl.h")
  set(TP_MACA_HAS_CCL TRUE)
endif()

set(_tp_flash_lib "${TP_MACA_LIBRARY_DIR}/lib${_tp_lib_prefix}FlashAttn.so")
if(EXISTS "${_tp_flash_lib}" AND EXISTS "${TP_MACA_PATH}/include/flash_attn/flash_attn.h")
  set(TP_MACA_HAS_FLASH_ATTN TRUE)
  list(APPEND TP_MACA_LIBRARIES "${_tp_flash_lib}")
endif()

set(_tp_tlassex_lib "${TP_MACA_LIBRARY_DIR}/lib${_tp_lib_prefix}tlassEx.so")
set(_tp_tlassex_hdr "${TP_MACA_PATH}/include/${_tp_lib_prefix}tlassEx/${_tp_lib_prefix}tlassEx.h")
if(EXISTS "${_tp_tlassex_lib}" AND EXISTS "${_tp_tlassex_hdr}")
  set(TP_MACA_HAS_TLASS_EX TRUE)
  list(APPEND TP_MACA_LIBRARIES "${_tp_tlassex_lib}")
endif()

set(_tp_dnnlt_lib "${TP_MACA_LIBRARY_DIR}/lib${_tp_lib_prefix}dnnLt.so")
if(EXISTS "${_tp_dnnlt_lib}")
  list(APPEND TP_MACA_LIBRARIES "${_tp_dnnlt_lib}")
endif()

foreach(_tp_maca_lib IN LISTS TP_MACA_LIBRARIES)
  if(NOT EXISTS "${_tp_maca_lib}")
    message(STATUS "MACA/HPCC library missing: ${_tp_maca_lib}")
  endif()
endforeach()

set(TP_MACA_EXTRA_DEFINES "")
if(TP_MACA_IS_HPCC)
  list(APPEND TP_MACA_EXTRA_DEFINES -DTP_METAX_IS_HPCC)
endif()
if(TP_MACA_HAS_FLASH_ATTN)
  list(APPEND TP_MACA_EXTRA_DEFINES -DTP_METAX_HAS_FLASH_ATTN)
endif()
if(TP_MACA_HAS_TLASS_EX)
  list(APPEND TP_MACA_EXTRA_DEFINES -DTP_METAX_HAS_TLASS_EX)
endif()

# Probe whether mxcc/htcc supports compressing the bundled device fatbin
# (--offload-compress); this shrinks .hc_fatbin/.mc_fatbin by ~3-4x with no
# kernel performance impact.
option(TP_MACA_OFFLOAD_COMPRESS "Compress bundled MetaX device fatbins when supported" ON)
set(TP_MACA_HAS_OFFLOAD_COMPRESS FALSE)
if(TP_MACA_OFFLOAD_COMPRESS)
  set(_tp_compress_probe_src "${CMAKE_BINARY_DIR}/tp_maca_compress_probe.cu")
  set(_tp_compress_probe_obj "${CMAKE_BINARY_DIR}/tp_maca_compress_probe.o")
  file(WRITE "${_tp_compress_probe_src}" "__global__ void _tp_probe() {}\n")
  execute_process(
    COMMAND "${TP_MACA_MXCC}" -offload-arch=${TP_MACA_DEVICE_ARCH}
            --offload-compress -c "${_tp_compress_probe_src}"
            -o "${_tp_compress_probe_obj}"
    RESULT_VARIABLE _tp_compress_rc
    OUTPUT_QUIET ERROR_QUIET)
  file(REMOVE "${_tp_compress_probe_src}" "${_tp_compress_probe_obj}")
  if(_tp_compress_rc EQUAL 0)
    set(TP_MACA_HAS_OFFLOAD_COMPRESS TRUE)
  endif()
endif()

# Flags shared by every device translation unit.  Use joined -Xdevice=... so
# compiler launchers such as ccache do not misread -D__CUDA_ARCH__=800 as a
# host-side preprocessor define.
set(TP_MACA_COMPILE_FLAGS
  -std=c++20
  -offload-arch=${TP_MACA_DEVICE_ARCH}
  -D__CUDACC__
  -DUSE_CUDA
  -DUSE_CUDNN
  -DUSE_METAX
  ${TP_MACA_EXTRA_DEFINES}
  -Xdevice=-D__CUDA_ARCH__=800
  -include
  climits
  -fPIC
  -O3
)
if(TP_MACA_HAS_OFFLOAD_COMPRESS)
  list(APPEND TP_MACA_COMPILE_FLAGS --offload-compress)
endif()

# Host translation units that still pull the SDK's CUDA-spelling headers.
set(TP_MACA_HOST_COMPILE_FLAGS
  -std=c++20
  -DUSE_CUDA
  -DUSE_CUDNN
  -DUSE_METAX
  ${TP_MACA_EXTRA_DEFINES}
  -include
  climits
  -fPIC
  -O3
)

set(TP_MACA_FOUND TRUE)
message(STATUS "MetaX SDK: ${TP_MACA_PATH} (hpcc=${TP_MACA_IS_HPCC}, driver=${TP_MACA_MXCC}, arch=${TP_MACA_DEVICE_ARCH}, ccl=${TP_MACA_HAS_CCL}, flash_attn=${TP_MACA_HAS_FLASH_ATTN}, tlassEx=${TP_MACA_HAS_TLASS_EX}, compress=${TP_MACA_HAS_OFFLOAD_COMPRESS})")

if(NOT TP_MACA_MB_PER_JOB)
  set(TP_MACA_MB_PER_JOB 3072)
endif()
if(NOT DEFINED TP_MACA_JOBS AND DEFINED ENV{TP_MACA_JOBS} AND NOT "$ENV{TP_MACA_JOBS}" STREQUAL "")
  set(TP_MACA_JOBS "$ENV{TP_MACA_JOBS}" CACHE STRING
      "Max concurrent MetaX device compiles in Ninja tp_maca_device pool")
endif()
if(NOT TP_MACA_JOBS)
  cmake_host_system_information(RESULT _tp_maca_mem_mb
                                QUERY TOTAL_PHYSICAL_MEMORY)
  cmake_host_system_information(RESULT _tp_maca_nproc
                                QUERY NUMBER_OF_LOGICAL_CORES)
  # Respect Linux cgroup v2/v1 CPU quotas so containerized builds saturate
  # their allocated vCPUs without oversubscribing smaller quotas.
  set(_tp_maca_cgroup_cpus 0)
  if(EXISTS "/sys/fs/cgroup/cpu.max")
    file(READ "/sys/fs/cgroup/cpu.max" _tp_cpu_max)
    string(STRIP "${_tp_cpu_max}" _tp_cpu_max)
    if(_tp_cpu_max MATCHES "^([0-9]+)[ \t]+([0-9]+)$")
      math(EXPR _tp_maca_cgroup_cpus "(${CMAKE_MATCH_1} + ${CMAKE_MATCH_2} - 1) / ${CMAKE_MATCH_2}")
    endif()
  elseif(EXISTS "/sys/fs/cgroup/cpu/cpu.cfs_quota_us" AND
         EXISTS "/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    file(READ "/sys/fs/cgroup/cpu/cpu.cfs_quota_us" _tp_cfs_quota)
    file(READ "/sys/fs/cgroup/cpu/cpu.cfs_period_us" _tp_cfs_period)
    string(STRIP "${_tp_cfs_quota}" _tp_cfs_quota)
    string(STRIP "${_tp_cfs_period}" _tp_cfs_period)
    if(_tp_cfs_quota MATCHES "^[0-9]+$" AND _tp_cfs_period MATCHES "^[0-9]+$" AND
       _tp_cfs_quota GREATER 0 AND _tp_cfs_period GREATER 0)
      math(EXPR _tp_maca_cgroup_cpus "(${_tp_cfs_quota} + ${_tp_cfs_period} - 1) / ${_tp_cfs_period}")
    endif()
  endif()
  if(_tp_maca_cgroup_cpus GREATER 0 AND
     (_tp_maca_nproc LESS_EQUAL 0 OR _tp_maca_cgroup_cpus LESS _tp_maca_nproc))
    set(_tp_maca_nproc "${_tp_maca_cgroup_cpus}")
  endif()

  math(EXPR _tp_maca_jobs "${_tp_maca_mem_mb} / ${TP_MACA_MB_PER_JOB}")
  if(_tp_maca_nproc GREATER 0 AND _tp_maca_jobs GREATER _tp_maca_nproc)
    set(_tp_maca_jobs "${_tp_maca_nproc}")
  endif()
  if(_tp_maca_jobs LESS 1)
    set(_tp_maca_jobs 1)
  elseif(_tp_maca_jobs GREATER 32)
    set(_tp_maca_jobs 32)
  endif()
  set(TP_MACA_JOBS "${_tp_maca_jobs}")
endif()
set_property(GLOBAL APPEND PROPERTY JOB_POOLS "tp_maca_device=${TP_MACA_JOBS}")

# Cache device/host mxcc/htcc objects with ccache when installed.  ccache 4.x
# preserves -MD -MF depfiles on direct hits (unlike sccache, which drops them
# on hits and causes stale header layouts).
option(TP_MACA_USE_CCACHE "Use ccache to cache MetaX mxcc/htcc compilations" ON)
set(TP_MACA_COMPILER_LAUNCHER "")
if(TP_MACA_USE_CCACHE)
  find_program(TP_MACA_CCACHE ccache)
  if(TP_MACA_CCACHE)
    set(TP_MACA_COMPILER_LAUNCHER "${TP_MACA_CCACHE}")
  endif()
endif()
if(TP_MACA_COMPILER_LAUNCHER)
  message(STATUS "MetaX device compiles: ${TP_MACA_JOBS} concurrent (launcher=${TP_MACA_COMPILER_LAUNCHER})")
else()
  message(STATUS "MetaX device compiles: ${TP_MACA_JOBS} concurrent")
endif()

function(tp_maca_compile_object out_obj src mode)
  cmake_policy(PUSH)
  if(POLICY CMP0116)
    cmake_policy(SET CMP0116 NEW)
  endif()
  if(mode STREQUAL "HOST")
    set(_flags ${TP_MACA_HOST_COMPILE_FLAGS})
  else()
    set(_flags ${TP_MACA_COMPILE_FLAGS})
  endif()
  set(_includes "")
  foreach(_dir IN LISTS ARGN)
    list(APPEND _includes "-I${_dir}")
  endforeach()
  get_filename_component(_obj_name "${src}" NAME)
  set(_obj_dir "${CMAKE_CURRENT_BINARY_DIR}/metax_objects")
  set(_obj "${_obj_dir}/${_obj_name}.o")
  set(_obj_mt "metax_objects/${_obj_name}.o")
  set(_deps "${CMAKE_CURRENT_SOURCE_DIR}/${src}")
  if(DEFINED GEN_HEADER)
    list(APPEND _deps "${GEN_HEADER}")
  endif()
  set(_cmd ${TP_MACA_COMPILER_LAUNCHER} "${TP_MACA_MXCC}")
  add_custom_command(
    OUTPUT "${_obj}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${_obj_dir}"
    COMMAND ${_cmd} ${_flags} ${_includes}
            -MD -MF "${_obj}.d" -MT "${_obj_mt}"
            -c "${CMAKE_CURRENT_SOURCE_DIR}/${src}" -o "${_obj}"
    DEPENDS ${_deps}
    DEPFILE "${_obj}.d"
    JOB_POOL tp_maca_device
    VERBATIM
    COMMENT "metax ${_obj_name}")
  cmake_policy(POP)
  set(${out_obj} "${_obj}" PARENT_SCOPE)
endfunction()
