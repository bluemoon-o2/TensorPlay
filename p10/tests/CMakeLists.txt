cmake_minimum_required(VERSION 3.18)
get_filename_component(TP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(p10_native_tests LANGUAGES CXX)
    enable_testing()
    find_package(GTest REQUIRED)
    find_package(Threads REQUIRED)

    # Standalone builds use the generated headers and library from one build.
    # The engine is part of p10. In a full build tpx exports these paths.
    set(TP_GENERATED "${TP_ROOT}/build/generated" CACHE PATH "Generated headers")
    set(TP_LIBRARY_DIR "${TP_ROOT}/tensorplay/lib" CACHE PATH "Runtime libraries")
    find_library(P10_LIBRARY NAMES p10 PATHS "${TP_LIBRARY_DIR}" NO_DEFAULT_PATH REQUIRED)
    add_library(tpx INTERFACE)
    target_include_directories(tpx INTERFACE
        "${TP_ROOT}/p10/include" "${TP_ROOT}/tpx/include" "${TP_GENERATED}")
    target_link_libraries(tpx INTERFACE "${P10_LIBRARY}")
endif()

add_executable(p10_tests
    main.cpp
    filecheck.cpp
    dtype_scalar.cpp
    tensor.cpp
    dispatch.cpp
    boxed_dispatch.cpp
    stable_abi.cpp
    distributions.cpp
    generator.cpp
    exception.cpp
)

target_compile_features(p10_tests PRIVATE cxx_std_20)
target_link_libraries(p10_tests PRIVATE tpx GTest::gtest Threads::Threads)

add_executable(test_intrusive_ptr "${TP_ROOT}/test/cpp/test_intrusive_ptr.cpp")
target_compile_features(test_intrusive_ptr PRIVATE cxx_std_20)
target_link_libraries(test_intrusive_ptr PRIVATE tpx GTest::gtest_main Threads::Threads)

include(GoogleTest)
gtest_discover_tests(p10_tests DISCOVERY_MODE PRE_TEST)
gtest_discover_tests(test_intrusive_ptr DISCOVERY_MODE PRE_TEST)
