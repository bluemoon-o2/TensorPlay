cmake_minimum_required(VERSION 3.18)

project(tpx LANGUAGES CXX)

set(TPX_SOURCES
    src/Autograd.cpp
    src/CtcBackward.cpp
    src/AnomalyMode.cpp
    src/autocast_mode.cpp
    src/Engine.cpp
    src/ForwardAdOps.cpp
    src/ForwardGrad.cpp
    src/SavedVariable.cpp
    src/SymbolicShapes.cpp
    ${GEN_TPX_OPS_CPP}
    ${GEN_TPX_AUTOGRAD_REG_CPP}
    ${GEN_AUTOCAST_CPP}
)

# The autograd surface is compiled into libp10, not into a separate dylib.
# Backend and composite kernels call tensorplay::tpx::ops entry points, so a
# standalone autograd library would create a p10<->tpx dependency cycle that
# linkers with strict shared-library symbol resolution (macOS two-level
# namespace) reject.  A single core library also binds these symbols without
# cross-image indirection and ships one fewer dylib per wheel.
if(MSVC)
    # Generated operator shards are large enough to push p10.lib over
    # lib.exe's 4 GiB COFF ceiling.  Compile them as an object library and
    # link the objects straight into _C instead of archiving them in p10.
    set(TPX_GENERATED_SOURCES
        ${GEN_TPX_OPS_CPP}
        ${GEN_TPX_AUTOGRAD_REG_CPP}
        ${GEN_AUTOCAST_CPP}
    )
    list(REMOVE_ITEM TPX_SOURCES ${TPX_GENERATED_SOURCES})
    target_sources(p10 PRIVATE ${TPX_SOURCES})
    add_dependencies(p10 generate_code)

    set_source_files_properties(${TPX_GENERATED_SOURCES} PROPERTIES GENERATED TRUE)
    add_library(p10_tpx_generated OBJECT ${TPX_GENERATED_SOURCES})
    add_dependencies(p10_tpx_generated generate_code)
    target_include_directories(p10_tpx_generated PRIVATE
        "$<TARGET_PROPERTY:p10,INCLUDE_DIRECTORIES>")
    target_compile_definitions(p10_tpx_generated PRIVATE
        "$<TARGET_PROPERTY:p10,COMPILE_DEFINITIONS>")
    target_compile_options(p10_tpx_generated PRIVATE
        "$<TARGET_PROPERTY:p10,COMPILE_OPTIONS>")
    option(TP_MSVC_FAST_CODEGEN_OPT
        "Compile generated TPX wrapper shards at /O1 on MSVC to cut compile time and COFF size" ON)
    if(TP_MSVC_FAST_CODEGEN_OPT OR TP_FAST_CODEGEN_OPT)
        target_compile_options(p10_tpx_generated PRIVATE
            $<$<CONFIG:Release>:/O1>)
    endif()
    set_property(GLOBAL APPEND PROPERTY TP_P10_EXTRA_OBJECT_TARGETS p10_tpx_generated)
else()
    # The GENERATED marker for the generated list lives in p10's scope, next to
    # the p10 target; a directory-local property here would not cover the
    # existence check CMake runs for target_sources at the owning scope.
    target_sources(p10 PRIVATE ${TPX_SOURCES})
    add_dependencies(p10 generate_code)
    if((USE_DCU OR TP_FAST_CODEGEN_OPT OR TP_MACOS_FAST_DEV) AND NOT MSVC)
        set_source_files_properties(
            ${GEN_TPX_OPS_CPP}
            ${GEN_TPX_AUTOGRAD_REG_CPP}
            ${GEN_AUTOCAST_CPP}
            TARGET_DIRECTORY p10
            PROPERTIES
                COMPILE_OPTIONS "-O1"
                SKIP_PRECOMPILE_HEADERS ON)
    endif()
endif()

# Engine.cpp instantiates cpu::veccomplex AVX2 inline helpers (VecComplex.h);
# compile this TU with matching ISA flags so always_inline succeeds.  The
# complex fast paths themselves are runtime-guarded at their dispatch sites,
# and the helpers compile away entirely on non-x86 hosts, where the flags
# below are not valid options.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64)|(AMD64|i[3-9]86)")
    set_source_files_properties(src/Engine.cpp PROPERTIES
        COMPILE_OPTIONS "-mavx2;-mfma")
endif()

# Header-only usage point: consumers keep including tpx headers and linking
# the tpx target for its include paths; the symbols now come from libp10.
add_library(tpx INTERFACE)
target_include_directories(tpx INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    ${GEN_BASE_DIR}
)
target_link_libraries(tpx INTERFACE p10)
