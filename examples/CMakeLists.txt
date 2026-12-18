# Copyright 2024-2026 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
# ── Fast math + vector libm, for the perf targets that call cos/sin/... in
# their loops. A `simd` loop that calls into libm only vectorises when the
# call itself has a vector form the compiler is told about: the classic Intel
# compiler carried SVML and vectorised std::cos on its own, gcc and clang need
# -fno-math-errno (the errno store is a side effect) AND a -fveclib -- ArmPL on
# the AArch64 node, glibc's libmvec (_ZGVdN4v_cos and friends) on x86 with
# clang; gcc on x86 picks libmvec up by itself from glibc's math-vector.h
# once __FAST_MATH__ is defined -- which only -ffast-math does, not the four
# flags below (multi_mat adds it, see its CMakeLists.txt). Checked with
# -Rpass=loop-vectorize on multi_mat: the compute loop goes from "library call
# cannot be vectorized" to "vectorized loop (width 4, interleaved 4)". Clang
# knows libmvec's tan since LLVM 19 (atan and the others since 21): with an
# older clang one std::tan keeps the whole loop scalar. glibc ships them
# since 2.35, which the check below is about.
#
# Not for a check target: the vector cos differs from the scalar one in the
# last ulp, and check mode compares a std::vector run with a shrink run whose
# loops are scalar by construction.
# The default comes from the environment: ARMPL_ROOT (scripts/site_env.sh sets
# the site's), else ARMPL_DIR, which Arm's own module sets.
if(DEFINED ENV{ARMPL_ROOT})
    set(_chunk_default_armpl "$ENV{ARMPL_ROOT}")
else()
    set(_chunk_default_armpl "$ENV{ARMPL_DIR}")
endif()
set(ARMPL_ROOT "${_chunk_default_armpl}"
    CACHE PATH "ArmPL install root (lib/libamath.so + include/; default: $ARMPL_ROOT, else $ARMPL_DIR)")

# The per-loop "why not vectorised" report of the fast-math targets (see the
# end of chunk_enable_fast_math). Off by default: gcc's -fopt-info-vec-missed
# prints every missed loop of every header the targets include, hundreds of
# lines per build, burying the warnings.
option(CHUNK_VEC_REPORT "Fast-math targets: report the loops the compiler did not vectorise" OFF)

function(chunk_enable_fast_math target)
    # NVHPC (nvc++) : skip entirely. It's a validation compiler here, its
    # fast-math flags differ, and applying gcc/clang switches breaks the build.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "NVHPC")
        return()
    endif()

    set(_fm -fno-math-errno -fno-trapping-math -funsafe-math-optimizations -fno-signed-zeros)

    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang"
       AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64"
       AND EXISTS "${ARMPL_ROOT}/lib/libamath.so")
        list(APPEND _fm -fveclib=ArmPL)
        target_link_directories(${target} PRIVATE "${ARMPL_ROOT}/lib")
        target_link_libraries(${target}   PRIVATE amath)
        set_target_properties(${target} PROPERTIES
            BUILD_RPATH   "${ARMPL_ROOT}/lib"
            INSTALL_RPATH "${ARMPL_ROOT}/lib")
        message(STATUS "fast-math[${target}]: ArmPL vector libm")
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang"
           AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64"
           AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # glibc's libmvec (2.22+): the vector variants live in libm itself --
        # but not all of them: clang maps tan, atan (and more) to variants
        # glibc only ships since 2.35 (_ZGVdN4v_tan, AVX2). On RHEL 8 (glibc
        # 2.28) every perf target calling them failed to link. So check once
        # per build tree that a simd loop calling what the benches call links
        # with the targets' own flags; without it, no -fveclib (scalar calls).
        if(NOT DEFINED CHUNK_LIBMVEC_LINKS)
            include(CheckCXXSourceCompiles)
            string(REPLACE ";" " " _fm_str "${_fm}")
            set(_saved_flags "${CMAKE_REQUIRED_FLAGS}")
            set(_saved_libs "${CMAKE_REQUIRED_LIBRARIES}")
            set(CMAKE_REQUIRED_FLAGS "${CMAKE_CXX_FLAGS} ${_fm_str} -O3 -fopenmp-simd -fveclib=libmvec")
            set(CMAKE_REQUIRED_LIBRARIES m)
            check_cxx_source_compiles([=[
#include <cmath>
double a[4096], b[4096];
int main()
{
#pragma omp simd
    for (int i = 0; i < 4096; ++i)
        b[i] = std::sin(a[i]) + std::cos(a[i]) + std::atan(a[i]) + std::tan(a[i]);
    return b[7] > 1.0 ? 1 : 0;
}
]=] CHUNK_LIBMVEC_LINKS)
            set(CMAKE_REQUIRED_FLAGS "${_saved_flags}")
            set(CMAKE_REQUIRED_LIBRARIES "${_saved_libs}")
        endif()
        if(CHUNK_LIBMVEC_LINKS)
            list(APPEND _fm -fveclib=libmvec)
            message(STATUS "fast-math[${target}]: glibc libmvec")
        else()
            message(STATUS "fast-math[${target}]: glibc libmvec lacks the variants clang wants "
                           "(tan/atan need glibc >= 2.35): no -fveclib, scalar math calls")
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 16)
        # gcc-16 x86_64 -O3 hits an ICE in the AVX2 expand pass on
        # shrink_bench.cpp's driver TU (see examples/shrink_bench/CMakeLists.txt);
        # -ffast-math would define __FAST_MATH__ and let glibc's libmvec in,
        # but that combination is untested on this compiler -- unsafe-math only.
    endif()

    # Why a loop did NOT vectorise, per loop, from the compiler rather than
    # from guesswork. -Wpass-failed (on by default) only reports that a pragma's
    # transformation failed; this reports the analysis behind it -- the
    # dependence, the call, the type. Applied here because this function marks
    # the targets where a `simd` pragma is expected to succeed: they are the
    # ones that get -fveclib, without which any loop calling sin/cos/tan stays
    # scalar whatever else is true. On request only (CHUNK_VEC_REPORT).
    if(CHUNK_VEC_REPORT)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            list(APPEND _fm -Rpass-analysis=loop-vectorize -Rpass-missed=loop-vectorize)
        elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            list(APPEND _fm -fopt-info-vec-missed)
        endif()
    endif()

    target_compile_options(${target} PRIVATE ${_fm})
    target_link_libraries(${target} PRIVATE m)
    # For shrink_bench: a fast-math binary refuses --mode check. Its results
    # differ in the last bits from the strict ones, the differences grow over
    # the iterations, and a reference written by it fails the check builds
    # (strict) past 1e-10 on some element, depending on the seed.
    target_compile_definitions(${target} PRIVATE BENCH_FAST_MATH=1)
endfunction()

# The thread counts the tests run at. A serial build has one thread whatever
# OMP_NUM_THREADS says: a second count would run the same test again.
if (CHUNK_THREADED)
    set(CHUNK_TEST_THREADS 1 8)
else()
    set(CHUNK_TEST_THREADS 1)
endif()

# What the example programs and shrink_bench share, none of it about the
# library (common/example_utils.h: the memory figure, the replayable seed;
# common/baseline_vector.h: the std::vector they compare the arrays with).
add_library(shrink_examples_common INTERFACE)
target_include_directories(shrink_examples_common INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/common)

# The examples that need one variant (or two) are left out with it
# (CHUNK_VARIANTS, chunk/CMakeLists.txt).

# The program of docs/getting_started.md (also builds against an install)
if ("zero_any" IN_LIST CHUNK_VARIANTS)
    add_subdirectory(getting_started)
endif()

# The two boolean containers of zero_or_value: Array<bool> and BitArray
if ("zero_or_value" IN_LIST CHUNK_VARIANTS)
    add_subdirectory(bool_arrays)
endif()

# Simple example
if ("zero" IN_LIST CHUNK_VARIANTS)
    add_subdirectory(simple_array)
endif()

# Simple example chunk : double value compression
add_subdirectory(shrink_bench)

# Validation harnesses (ctest): built where the top-level CMakeLists decided
# (_build_validation: Debug, CHECK_OPTIM, sanitizers, or forced by
# -DCHUNK_BUILD_VALIDATION), the same decision that compiles the test hooks in.
# Read by python/bench_and_test.py (CMakeCache.txt) to tell "not built here"
# from "no test found".
set(CHUNK_VALIDATION_BUILT ${_build_validation} CACHE INTERNAL "examples/validation was built")
if(_build_validation)
    add_subdirectory(validation)
else()
    message(STATUS "Validation harnesses: not built (Debug, CHUNK_CHECK_OPTIM or a sanitizer only; -DCHUNK_BUILD_VALIDATION=ON forces them)")
endif()

# zero_or_value against zero_any on one workload (per-operation cost, compression)
add_subdirectory(variant_compare)

# The cost of an element access against a std::vector, in the same binary
add_subdirectory(access_cost)

# Multi-dimensional array example (zero and zero_or_value in one program)
if (TARGET chunk_zero_and_zero_or_value_${CHUNK_DEFAULT_SIZE})
    add_subdirectory(multi_mat)
endif()

# study vectorization whith OpenMP and chunk
if ("zero" IN_LIST CHUNK_VARIANTS)
    add_subdirectory(vectorisation_demo)
endif()

# The chunk-size advisor's step-0 check (dyn zero_any only).
if ("zero_any" IN_LIST CHUNK_VARIANTS)
    add_subdirectory(advisor_demo)
endif()

# A 2D field through the mdspan view (chunk/mdspan.h), row-major against tiles
# (chunk_zero_any_256: left out with zero_any, mdspan_tiles/CMakeLists.txt).
add_subdirectory(mdspan_tiles)

# The second-value registry on struct element types (internal::value_hash_bits, chunk/internal/same_value.h).
if ("zero_any" IN_LIST CHUNK_VARIANTS)
    add_subdirectory(const2_hash)
endif()

# SoaArray<T> (chunk/soa_array.h): a struct stored one compressed array per
# member, by C++26 static reflection.
if ("zero_any" IN_LIST CHUNK_VARIANTS)
    add_subdirectory(soa_array)
endif()
