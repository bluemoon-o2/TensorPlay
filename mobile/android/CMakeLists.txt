cmake_minimum_required(VERSION 3.22)
project(tensorplay_play_mobile LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(TP_MOBILE_BUILD_JNI "Build Android JNI bridge shared library" ON)
option(TP_MOBILE_BUILD_CLI "Build standalone zero-Python .play CLI runner" ON)

get_filename_component(TP_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(TP_PLAY_INCLUDE_DIR "${TP_REPO_ROOT}/p10/include")
set(TP_PLAY_RUNTIME_SRC "${TP_REPO_ROOT}/p10/src/PlayRuntime.cpp")
set(TP_EDGE_CPP_INCLUDE_DIR "${TP_REPO_ROOT}/tensorplay/compiler/backends/stax/codegen/edge_cpp")

if(NOT EXISTS "${TP_PLAY_RUNTIME_SRC}")
    message(FATAL_ERROR "Missing PlayRuntime.cpp at ${TP_PLAY_RUNTIME_SRC}")
endif()

# Shared size-and-speed flags for zero-Python mobile deployment.
set(TP_MOBILE_COMMON_FLAGS
    -O3
    -fvisibility=hidden
    -ffunction-sections
    -fdata-sections
)
if(ANDROID AND ANDROID_ABI STREQUAL "arm64-v8a")
    list(APPEND TP_MOBILE_COMMON_FLAGS -march=armv8.2-a+dotprod+fp16)
endif()

# 1. Static runtime library (embeddable into Android/iOS/C++ apps).
add_library(tp_play_mobile STATIC "${TP_PLAY_RUNTIME_SRC}")
target_include_directories(tp_play_mobile PUBLIC "${TP_PLAY_INCLUDE_DIR}")
target_compile_definitions(tp_play_mobile PRIVATE TP_STATIC_BUILD)
target_compile_options(tp_play_mobile PRIVATE ${TP_MOBILE_COMMON_FLAGS})
set_target_properties(tp_play_mobile PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(NOT WIN32)
    target_link_libraries(tp_play_mobile PUBLIC dl)
endif()

# 2. Shared C11 ABI library (libtp_play_mobile.so).
add_library(tp_play_mobile_shared SHARED "${TP_PLAY_RUNTIME_SRC}")
target_include_directories(tp_play_mobile_shared PUBLIC "${TP_PLAY_INCLUDE_DIR}")
target_compile_options(tp_play_mobile_shared PRIVATE ${TP_MOBILE_COMMON_FLAGS})
set_target_properties(tp_play_mobile_shared PROPERTIES OUTPUT_NAME "tp_play_mobile")
if(NOT WIN32)
    target_link_libraries(tp_play_mobile_shared PRIVATE dl)
    target_link_options(tp_play_mobile_shared PRIVATE -Wl,--gc-sections)
endif()

# 3. Android JNI bridge (libtp_play_jni.so).
if(TP_MOBILE_BUILD_JNI AND ANDROID)
    find_library(ANDROID_LOG_LIB log REQUIRED)
    add_library(tp_play_jni SHARED "${CMAKE_CURRENT_SOURCE_DIR}/jni/tp_play_jni.cpp")
    target_include_directories(tp_play_jni PRIVATE
        "${TP_PLAY_INCLUDE_DIR}"
        "${TP_EDGE_CPP_INCLUDE_DIR}"
    )
    target_compile_options(tp_play_jni PRIVATE ${TP_MOBILE_COMMON_FLAGS} -ffp-contract=off)
    target_link_libraries(tp_play_jni PRIVATE tp_play_mobile ${ANDROID_LOG_LIB})
    target_link_options(tp_play_jni PRIVATE -Wl,--gc-sections)
endif()

# 4. Standalone zero-Python CLI runner (adb shell / edge Linux verification).
if(TP_MOBILE_BUILD_CLI)
    add_executable(tp_play_cli "${CMAKE_CURRENT_SOURCE_DIR}/cli/tp_play_cli.cpp")
    target_include_directories(tp_play_cli PRIVATE "${TP_PLAY_INCLUDE_DIR}")
    target_compile_options(tp_play_cli PRIVATE ${TP_MOBILE_COMMON_FLAGS})
    target_link_libraries(tp_play_cli PRIVATE tp_play_mobile)
    if(NOT WIN32)
        target_link_options(tp_play_cli PRIVATE -Wl,--gc-sections)
    endif()
endif()
