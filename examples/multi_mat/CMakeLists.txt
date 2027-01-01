# Copyright 2024-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
# Two executables from the same sources (config.h):
#   multi_mat           the manual version, every compiler: the program makes
#                       the phase calls of chunk/phases.h itself (four
#                       one-line wrappers) and compresses its field arrays by
#                       explicit compress() calls every freq_compress
#                       iterations. No OMPT tool in this binary.
#   multi_mat_embedded  the embedded version: no call at all, the OMPT tool of
#                       manage_ompt.cpp (this directory) drives the
#                       compression from the runtime's callbacks. Clang and
#                       IntelLLVM only: gcc's libgomp has no OMPT, and the
#                       sources refuse to compile without the OMPT tool. On such a
#                       compiler the target still exists, out of `all` and
#                       without its test, so building it by name gives that
#                       error rather than a binary that loses its deferred
#                       writes.
# Both link chunk_zero_and_zero_or_value_<size>, a variant built WITHOUT the library's own
# tool, so that ompt_start_tool and g_ompt_suspended come from here.
# The sources both executables share; each adds the file that defines the
# OMPT switch of the library: manage_ompt.cpp (the tool) or ompt_off.cpp.
set(_mm_sources main.cpp
        ComputeDistribution.cpp ComputeInterval.cpp InputData.cpp
        MultiMatAlgo.h Loops.h PMP.h Containers.h Dispatch.h ComputeLoops.h Simu.h
        config.h)

if (CHUNK_OPENMP)
    find_package(OpenMP)
endif ()

function(multi_mat_setup_target tgt)
    if (OpenMP_CXX_FOUND)
        target_link_libraries(${tgt} PUBLIC OpenMP::OpenMP_CXX)
    endif ()

    chunk_require_cxx_std(${tgt} PRIVATE)
    target_link_libraries(${tgt} PRIVATE shrink_examples_common) # common/example_utils.h

    # A library carrying BOTH variant defines: the three field arrays are
    # zero::Array<double>, the presence fraction zero_or_value::Array<double>.
    # Not the bare `chunk` target: that one carries no variant define (the
    # std::vector shape of the library) while this example instantiates the
    # arrays itself, so its per-rank allocators and candidate lists were
    # never set up -- every write from a rank other than 0 died in
    # get_chunk_allocator().
    target_link_libraries(${tgt} PRIVATE chunk_zero_and_zero_or_value_${CHUNK_DEFAULT_SIZE})

    # The compute loop is std::cos/sin/tan under `omp simd` (LoopsSimd, on the
    # std::vector path): without a vector libm it does not vectorise at all --
    # see chunk_enable_fast_math in examples/CMakeLists.txt. multi_mat compares
    # nothing bit for bit (it prints its result), so fast math is fine here.
    chunk_enable_fast_math(${tgt})

    # gcc on x86-64: the four flags chunk_enable_fast_math passes do not define
    # __FAST_MATH__, and glibc's math-vector.h declares the vector cos, sin and
    # tan (libmvec) to gcc only under it -- the compute loop
    # (LoopsSimd::omp_foreach_simd_red_sum) stayed scalar, "function is not
    # vectorizable" in -fopt-info-vec-all. -ffast-math defines it; glibc then
    # declares only the variants it ships, so nothing can fail to link. Its
    # extra -ffinite-math-only is harmless here: multi_mat tests no value for
    # NaN or inf, and the library compares doubles by their bits
    # (same_value.h). It would fold away the NaN check of a CHUNK_DO_CHECK
    # build, hence the condition. Not in chunk_enable_fast_math: shrink_bench's
    # std::vector baseline would change against past campaigns, and its
    # std::isfinite guards would fold to true.
    if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
        AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64"
        AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
        AND NOT CHUNK_DO_CHECK)
        target_compile_options(${tgt} PRIVATE -ffast-math)
    endif ()
endfunction()

add_executable(multi_mat ${_mm_sources} ompt_off.cpp)
multi_mat_setup_target(multi_mat)

add_test(NAME multi_mat COMMAND multi_mat)
set_property(TEST multi_mat PROPERTY LABELS examples)
# check builds it (cmake/shrink_build_stamp.cmake), as it builds the harnesses: ctest -L examples
# finds it.
set_property(GLOBAL APPEND PROPERTY SHRINK_CHECK_TARGETS multi_mat)
set_property(TEST multi_mat PROPERTY ENVIRONMENT OMP_NUM_THREADS=8)

if (CHUNK_HAVE_OMPT)
    add_executable(multi_mat_embedded ${_mm_sources} manage_ompt.cpp)
    add_test(NAME multi_mat_embedded COMMAND multi_mat_embedded)
    set_property(TEST multi_mat_embedded PROPERTY LABELS examples)
    set_property(GLOBAL APPEND PROPERTY SHRINK_CHECK_TARGETS multi_mat_embedded)
    set_property(TEST multi_mat_embedded PROPERTY ENVIRONMENT OMP_NUM_THREADS=8)
else ()
    add_executable(multi_mat_embedded EXCLUDE_FROM_ALL ${_mm_sources} manage_ompt.cpp)
    message(STATUS "multi_mat_embedded: not in `all` (no OMPT tool with ${CMAKE_CXX_COMPILER_ID}; Clang or IntelLLVM, CHUNK_OPENMP=ON)")
endif ()
multi_mat_setup_target(multi_mat_embedded)
target_compile_definitions(multi_mat_embedded PRIVATE MULTIMAT_EMBEDDED_COMPRESSION)

# multi_mat_md: the same mock on a 2D mesh, every array through an mdspan
# view (chunk/mdspan.h): a material occupies a box per iteration, the chunk
# materials are laid out in tiles of one chunk and walked tile by tile
# (chunk/mdspan_tile_ops.h). Needs <mdspan> or kokkos/mdspan on the include
# path, else it exits 77 (skipped). Its tests are small and replay the run
# serially (--verify), once per way of walking the chunk materials.
set(_mm_md_sources main_md.cpp
        SimuMd.h LoopsMd.h ComputeLoopsMd.h
        MultiMatAlgo.h Loops.h PMP.h Containers.h Dispatch.h config.h)
add_executable(multi_mat_md ${_mm_md_sources} ompt_off.cpp)
multi_mat_setup_target(multi_mat_md)
# A 200 x 328 mesh (328: the last column of tiles padded), 6 materials half
# chunk half vector, 24 iterations with resets and compression passes.
function(multi_mat_md_test name exe)
    add_test(NAME ${name}
             COMMAND ${exe} --nx 200 --ny 328 --mat 6 --iter 24 --option 3 --pc-chunk 8 --pc-vector 8
                     --freq-rtz 5 --freq-compress 4 --seed 7 --verify ${ARGN})
    set_property(TEST ${name} PROPERTY ENVIRONMENT OMP_NUM_THREADS=8)
    set_property(TEST ${name} PROPERTY SKIP_RETURN_CODE 77)
    set_property(TEST ${name} PROPERTY LABELS examples)
endfunction()
multi_mat_md_test(multi_mat_md_tiles multi_mat_md --chunk-mode tiles)
multi_mat_md_test(multi_mat_md_elements multi_mat_md --chunk-mode elements)
multi_mat_md_test(multi_mat_md_rows multi_mat_md --chunk-mode rows)
# The team splits the cells of all the boxes at once (ComputeLoopsMd.h): at
# 16 threads on small boxes no thread may write more than 1.25 times the mean
# (split material by material, most of the team sat idle).
add_test(NAME multi_mat_md_balance
         COMMAND multi_mat_md --nx 480 --ny 480 --mat 20 --iter 12 --option 1 --pc-chunk 4 --seed 5
                 --max-imbalance 1.25)
set_property(TEST multi_mat_md_balance PROPERTY ENVIRONMENT OMP_NUM_THREADS=16)
set_property(TEST multi_mat_md_balance PROPERTY SKIP_RETURN_CODE 77)
set_property(TEST multi_mat_md_balance PROPERTY LABELS examples)

if (CHUNK_HAVE_OMPT)
    add_executable(multi_mat_md-embedded ${_mm_md_sources} manage_ompt.cpp)
    multi_mat_md_test(multi_mat_md_embedded multi_mat_md-embedded)
    # Built by `check`, as multi_mat_embedded: its test has the `examples` label.
    set_property(GLOBAL APPEND PROPERTY SHRINK_CHECK_TARGETS multi_mat_md-embedded)
else ()
    add_executable(multi_mat_md-embedded EXCLUDE_FROM_ALL ${_mm_md_sources} manage_ompt.cpp)
endif ()
multi_mat_setup_target(multi_mat_md-embedded)
target_compile_definitions(multi_mat_md-embedded PRIVATE MULTIMAT_EMBEDDED_COMPRESSION)
