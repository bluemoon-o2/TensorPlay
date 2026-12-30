# SLEEF vector math library (vendored at third_party/sleef).
#
# Built as a static libsleef with libm only: no DFT, no quad, no tests.
# SLEEF 4.x compiles its scalar fallback objects against TLFloat, which it
# provisions through its own ExternalProject from submodules/tlfloat; the
# install prefix is therefore scoped to a private directory under the build
# tree so nothing leaks into the project's own install rules.
#
# After this file is included, the `sleef` target exists and p10 links it.
# Call sites go through p10/include/cpu/vec/SleefShims.h, which declares the
# runtime-dispatched entry points directly and therefore does not need
# sleef.h on the include path.  The SIMD kernels reference those entry points
# unconditionally, so SLEEF is a hard dependency: a build without it would
# link a compute library full of undefined symbols that only fails at load
# time.  Configure therefore refuses to proceed instead of degrading.

option(USE_SLEEF "Build the vendored SLEEF vector math library" ON)
set(_tp_system_sleef_default OFF)
if(APPLE)
    foreach(_tp_sleef_hint IN ITEMS "${SLEEF_ROOT}" "$ENV{SLEEF_ROOT}" "$ENV{HOME}/.local/sleef")
        if(_tp_sleef_hint AND EXISTS "${_tp_sleef_hint}/lib/libsleef.a")
            set(_tp_system_sleef_default ON)
            break()
        endif()
    endforeach()
endif()
option(USE_SYSTEM_SLEEF "Link a system-provided libsleef instead of the vendored one" ${_tp_system_sleef_default})

if(NOT USE_SLEEF)
    message(FATAL_ERROR
        "USE_SLEEF=OFF is not supported: the CPU SIMD kernels call SLEEF "
        "entry points unconditionally, so the compute library cannot link "
        "without it. Reconfigure with USE_SLEEF=ON (the default).")
endif()

if(USE_SYSTEM_SLEEF)
    find_library(SLEEF_LIBRARY NAMES sleef
        HINTS "${SLEEF_ROOT}" "$ENV{SLEEF_ROOT}" "$ENV{HOME}/.local/sleef" "$ENV{HOME}/.local"
        PATH_SUFFIXES lib lib64)
    if(NOT SLEEF_LIBRARY)
        message(FATAL_ERROR "USE_SYSTEM_SLEEF=ON but libsleef was not found")
    endif()
    message(STATUS "Found system SLEEF: ${SLEEF_LIBRARY}")
    add_library(sleef UNKNOWN IMPORTED)
    set_target_properties(sleef PROPERTIES IMPORTED_LOCATION "${SLEEF_LIBRARY}")
    get_filename_component(_tp_sleef_lib_dir "${SLEEF_LIBRARY}" DIRECTORY)
    find_library(TLFLOAT_LIBRARY NAMES tlfloat
        HINTS "${_tp_sleef_lib_dir}" "${SLEEF_ROOT}" "$ENV{SLEEF_ROOT}" "$ENV{HOME}/.local/sleef" "$ENV{HOME}/.local"
        PATH_SUFFIXES lib lib64)
    if(TLFLOAT_LIBRARY)
        set_target_properties(sleef PROPERTIES INTERFACE_LINK_LIBRARIES "${TLFLOAT_LIBRARY}")
        message(STATUS "Found system TLFloat for SLEEF: ${TLFLOAT_LIBRARY}")
    endif()
    return()
endif()

if(NOT EXISTS "${CMAKE_CURRENT_LIST_DIR}/../../third_party/sleef/CMakeLists.txt")
    # No vendored checkout: the SIMD kernels still reference the SLEEF entry
    # points, so proceeding would produce a compute library that fails to
    # load. Fail here with the remedy instead of silently linking broken.
    message(FATAL_ERROR
        "Vendored SLEEF checkout not found at third_party/sleef. The CPU "
        "SIMD kernels require it; restore the pinned revision with "
        "`git submodule update --init third_party/sleef` (and its "
        "submodules/tlfloat) before configuring.")
endif()
if(NOT EXISTS "${CMAKE_CURRENT_LIST_DIR}/../../third_party/sleef/submodules/tlfloat/CMakeLists.txt")
    message(FATAL_ERROR
        "third_party/sleef/submodules/tlfloat is empty; SLEEF 4.x needs it for "
        "the scalar fallback objects (git submodule update --init submodules/tlfloat).")
endif()

# Everything set inside this function stays function-local except the
# install-prefix cache entry SLEEF's own configure checks; the private
# prefix keeps the vendored tree's install rules out of the project's.
function(_tp_add_vendored_sleef)
    set(TP_SAVED_C_LAUNCHER "${CMAKE_C_COMPILER_LAUNCHER}")
    set(TP_SAVED_CXX_LAUNCHER "${CMAKE_CXX_COMPILER_LAUNCHER}")
    set(TP_SAVED_CUDA_LAUNCHER "${CMAKE_CUDA_COMPILER_LAUNCHER}")
    set(CMAKE_C_COMPILER_LAUNCHER "")
    set(CMAKE_CXX_COMPILER_LAUNCHER "")
    set(CMAKE_CUDA_COMPILER_LAUNCHER "")
    set(TP_SAVED_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")
    set(CMAKE_INSTALL_PREFIX "${CMAKE_BINARY_DIR}/third_party/sleef-prefix"
        CACHE PATH "" FORCE)
    unset(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    unset(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT CACHE)
    # The vendored tree provisions tlfloat itself; never let SLEEF's
    # pkg-config probe answer instead, because it resolves the dependency
    # to a bare -l name whose search directory stays scoped to SLEEF's
    # subdirectory and never reaches the compute library's link line.
    set(CMAKE_DISABLE_FIND_PACKAGE_PkgConfig ON)
    set(BUILD_SHARED_LIBS OFF)
    set(SLEEF_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(SLEEF_BUILD_LIBM ON CACHE BOOL "" FORCE)
    set(SLEEF_BUILD_DFT OFF CACHE BOOL "" FORCE)
    set(SLEEF_BUILD_QUAD OFF CACHE BOOL "" FORCE)
    set(SLEEF_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(SLEEF_ENABLE_TESTER4 OFF CACHE BOOL "" FORCE)
    set(SLEEF_ENABLE_TLFLOAT ON CACHE BOOL "" FORCE)
    set(SLEEF_ENABLE_MPFR OFF CACHE BOOL "" FORCE)
    set(SLEEF_ENABLE_SSL OFF CACHE BOOL "" FORCE)
    set(SLEEF_ENABLE_FFTW OFF CACHE BOOL "" FORCE)
    set(SLEEF_ENABLE_OPENMP OFF CACHE BOOL "" FORCE)
    set(SLEEF_ENABLE_LTO OFF CACHE BOOL "" FORCE)
    set(SLEEF_SHOW_CONFIG OFF CACHE BOOL "" FORCE)
    # Per-target SIMD variants: the vec backends of the compute library call
    # the SLEEF entry points compiled for the matching ISA (VSX on PowerPC,
    # VXE on s390x, SVE on aarch64), so each architecture must request its
    # variant here in addition to the host-detected x86 set.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(powerpc|ppc)64" OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(powerpc|ppc)")
        set(SLEEF_ENABLE_VSX ON CACHE BOOL "" FORCE)
        set(SLEEF_ENABLE_VSX3 ON CACHE BOOL "" FORCE)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "s390x")
        set(SLEEF_ENABLE_VXE ON CACHE BOOL "" FORCE)
        set(SLEEF_ENABLE_VXE2 ON CACHE BOOL "" FORCE)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64" AND NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")
        set(SLEEF_ENABLE_SVE ON CACHE BOOL "" FORCE)
    endif()
    tp_add_third_party(
        "${CMAKE_CURRENT_LIST_DIR}/../../third_party/sleef"
        "${CMAKE_BINARY_DIR}/third_party/sleef"
        EXCLUDE_FROM_ALL)
    if(NOT SLEEF_BUILD_TESTS)
        foreach(_TP_SLEEF_TEST_HELPER psha_obj testerutil_obj qtesterutil_obj)
            if(TARGET ${_TP_SLEEF_TEST_HELPER})
                set_property(
                    TARGET ${_TP_SLEEF_TEST_HELPER}
                    PROPERTY EXCLUDE_FROM_ALL TRUE)
            endif()
        endforeach()
    endif()
    # SLEEF's tlfloat ExternalProject bakes CMAKE_INSTALL_PREFIX into its
    # configure step at generate time; restore the project prefix only
    # after that value has been captured.
    set(CMAKE_INSTALL_PREFIX "${TP_SAVED_INSTALL_PREFIX}"
        CACHE PATH "" FORCE)
    set(CMAKE_DISABLE_FIND_PACKAGE_PkgConfig OFF)
    set(CMAKE_C_COMPILER_LAUNCHER "${TP_SAVED_C_LAUNCHER}")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${TP_SAVED_CXX_LAUNCHER}")
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${TP_SAVED_CUDA_LAUNCHER}")
endfunction()

_tp_add_vendored_sleef()
message(STATUS "Building vendored SLEEF (static)")
if(MSVC AND TARGET commonxx_obj)
    # The CPU-extension probe guards itself with SEH (__try/__except), which
    # the compiler rejects inside a function whose locals need unwinding
    # (C2712) when exception handling is enabled. The project appends /EHsc
    # globally; appending /EHs-c- here puts a later /EH on this object's
    # command line, which cl resolves in favor of the last one, so the file
    # compiles with exceptions disabled and keeps the SEH guard.
    target_compile_options(commonxx_obj PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/EHs-c->)
endif()
# Some of SLEEF's tlfloat resolution paths answer with a bare -l style
# entry whose search directory stays scoped to SLEEF's subdirectory and
# never reaches the compute library's link line. Scan the resulting link
# interface and swap any such entry for the archive the vendored install
# step produces.
if(TARGET sleef)
    get_target_property(TP_SLEEF_IFACE sleef INTERFACE_LINK_LIBRARIES)
    if(TP_SLEEF_IFACE)
        set(TP_TLFLOAT_ARCHIVE
            "${CMAKE_BINARY_DIR}/third_party/sleef-prefix/lib/${CMAKE_STATIC_LIBRARY_PREFIX}tlfloat${CMAKE_STATIC_LIBRARY_SUFFIX}")
        set(TP_SLEEF_IFACE_FIXED "")
        set(TP_SLEEF_IFACE_CHANGED FALSE)
        foreach(TP_IFACE_ITEM ${TP_SLEEF_IFACE})
            if(TP_IFACE_ITEM STREQUAL "tlfloat" OR TP_IFACE_ITEM STREQUAL "-ltlfloat")
                list(APPEND TP_SLEEF_IFACE_FIXED "${TP_TLFLOAT_ARCHIVE}")
                set(TP_SLEEF_IFACE_CHANGED TRUE)
            else()
                list(APPEND TP_SLEEF_IFACE_FIXED "${TP_IFACE_ITEM}")
            endif()
        endforeach()
        if(TP_SLEEF_IFACE_CHANGED)
            set_target_properties(sleef PROPERTIES
                INTERFACE_LINK_LIBRARIES "${TP_SLEEF_IFACE_FIXED}")
            message(STATUS "Pinned the sleef tlfloat link entry to ${TP_TLFLOAT_ARCHIVE}")
        else()
            message(STATUS "sleef link interface: ${TP_SLEEF_IFACE_FIXED}")
        endif()
        # The archive is produced by the tlfloat ExternalProject's install
        # step during the build, not by a node in this build graph; ninja
        # rejects a missing file it has no rule for. This covers both shapes
        # above: the swapped-in entry and an interface that already carries
        # the absolute archive path. The dependency chain (p10 -> sleef ->
        # ext_tlfloat) guarantees the real archive overwrites the seed before
        # anything links against it.
        if(TP_TLFLOAT_ARCHIVE IN_LIST TP_SLEEF_IFACE_FIXED
           AND NOT EXISTS "${TP_TLFLOAT_ARCHIVE}")
            file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/third_party/sleef-prefix/lib")
            file(TOUCH "${TP_TLFLOAT_ARCHIVE}")
        endif()
    endif()
endif()
