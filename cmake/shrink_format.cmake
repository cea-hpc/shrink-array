# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
#
# The formatting library of fast_allocators/internal/format_lib.h: <format>
# where the standard library has it, {fmt} (header-only) otherwise, that is
# with the libstdc++ of GCC 12. Sets SHRINK_NEEDS_FMT, and then provides
# the target fmt::fmt-header-only. A parent project that already has that target
# (add_subdirectory, FetchContent) keeps its own.
include_guard(GLOBAL)

include(CheckCXXSourceCompiles)
check_cxx_source_compiles("
#if !__has_include(<format>)
#error no <format>
#endif
int main() { return 0; }" SHRINK_HAVE_STD_FORMAT)

if (SHRINK_HAVE_STD_FORMAT)
  set(SHRINK_NEEDS_FMT OFF CACHE INTERNAL "The standard library has no <format>: {fmt} instead")
else()
  set(SHRINK_NEEDS_FMT ON CACHE INTERNAL "The standard library has no <format>: {fmt} instead")
  if (NOT TARGET fmt::fmt-header-only)
    find_package(fmt 8.1 QUIET)
    if (NOT TARGET fmt::fmt-header-only)
      message(FATAL_ERROR "The standard library of ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} has no "
                          "<format>: shrink-array needs {fmt} 8.1 or later with it (libfmt-dev, fmt-devel, "
                          "https://fmt.dev; -Dfmt_ROOT=<prefix>), or GCC 13 or later.")
    endif()
    # Seen from every directory of the build, not only the one that includes this first.
    set_target_properties(fmt::fmt-header-only PROPERTIES IMPORTED_GLOBAL TRUE)
  endif()
  message(STATUS "Formatting: {fmt} ${fmt_VERSION}, header-only (no <format> in this standard library)")
endif()
