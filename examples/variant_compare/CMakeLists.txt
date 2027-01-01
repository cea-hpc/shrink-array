# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
# ============================================================================
# variant_compare: zero_or_value against zero_any on one workload (variant_compare.cpp).
#
# One source, one executable per variant at the default static size (no dyn:
# a re-chunk would sit in the timings): variant_compare_zero_or_value_<size>,
# variant_compare_zero_any_<size>. A perf target -- no CHECK define.
#
#   OMP_NUM_THREADS=64 ./variant_compare_zero_or_value_256  --constants 1
#   OMP_NUM_THREADS=64 ./variant_compare_zero_any_256 --constants 1
#   (then --constants 4)
#
# The smoke tests run a small N with --verify (values against a std::vector)
# at 1 and 8 threads, under the `validation` label: they keep the program
# building and correct, they measure nothing.
# ============================================================================

set(_vc_variant_names   zero_or_value zero_any)
set(_vc_variant_libbase chunk_zero_or_value chunk_zero_any)

list(LENGTH _vc_variant_names _vc_nvar)
math(EXPR _vc_nvar_last "${_vc_nvar} - 1")

foreach(_vi RANGE ${_vc_nvar_last})
  list(GET _vc_variant_names   ${_vi} _vname)
  list(GET _vc_variant_libbase ${_vi} _libbase)
  if (NOT TARGET ${_libbase}_${CHUNK_DEFAULT_SIZE})
    continue()
  endif()

  set(_tgt variant_compare_${_vname}_${CHUNK_DEFAULT_SIZE})
  add_executable(${_tgt} variant_compare.cpp)
  target_link_libraries(${_tgt} PRIVATE ${_libbase}_${CHUNK_DEFAULT_SIZE}) # CHUNK_VARIANT_ZERO_OR_VALUE / _ZERO_ANY, CHUNK_SIZE: PUBLIC
  if (CHUNK_OPENMP)
    target_link_libraries(${_tgt} PUBLIC OpenMP::OpenMP_CXX)
  endif ()
  chunk_require_cxx_std(${_tgt} PRIVATE)

  foreach(_nthr IN LISTS CHUNK_TEST_THREADS)
    add_test(NAME ${_tgt}_smoke_${_nthr}thr COMMAND ${_tgt} --n 262144 --iters 4 --constants 4 --verify)
    set_property(TEST ${_tgt}_smoke_${_nthr}thr PROPERTY ENVIRONMENT OMP_NUM_THREADS=${_nthr})
    set_property(TEST ${_tgt}_smoke_${_nthr}thr PROPERTY LABELS validation)
  endforeach()
endforeach()

# shrink-build-stamp: every executable of this directory prints the build stamp
# and is built by `check` (cmake/shrink_build_stamp.cmake).
shrink_stamp_directory_targets()
