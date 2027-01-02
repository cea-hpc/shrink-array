# Copyright 2024-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(fast_allocators LANGUAGES CXX)

# Built on its own only: inside shrink_array, or inside a consuming project, the
# build type is the top level's.
get_property(_fa_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT CMAKE_BUILD_TYPE AND NOT _fa_multi_config AND CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
   set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build" FORCE)
endif ()

if (ALLOCATORS_OMP)
   find_package(OpenMP REQUIRED)
endif ()


add_library(fast_allocators)
add_library(fast_allocators::fast_allocators ALIAS fast_allocators)

set(ALLOCATORS_MAJOR_VERSION 4)  # inc. when incompatible change (reset to 0 others)
set(ALLOCATORS_MINOR_VERSION 0)  # inc. when compatible change (also reset patch vers.)
set(ALLOCATORS_PATCH_VERSION 0)  # inc. when just fixing bug

set(ALLOCATORS_VERSION
  ${ALLOCATORS_MAJOR_VERSION}.${ALLOCATORS_MINOR_VERSION}.${ALLOCATORS_PATCH_VERSION})

set(ALLOCATORS_PUBLIC_HEADERS
  public/fast_allocators/slab_arena.h
  public/fast_allocators/tc_allocator.h
)

# The implementation the two facades pull in: installed with them, not API.
set(ALLOCATORS_INTERNAL_HEADERS
  public/fast_allocators/internal/abi_settings.h
  public/fast_allocators/internal/alloc_config.h
  public/fast_allocators/internal/append_text.h
  public/fast_allocators/internal/env_parse.h
  public/fast_allocators/internal/fatal.h
  public/fast_allocators/internal/format_lib.h
  public/fast_allocators/internal/log_core.h
  public/fast_allocators/internal/os_diagnostics.h
  public/fast_allocators/internal/os_memory.h
  public/fast_allocators/internal/os_memory_windows.h
  public/fast_allocators/internal/os_process.h
  public/fast_allocators/internal/os_process_windows.h
  public/fast_allocators/internal/os_windows.h
  public/fast_allocators/internal/pmp_loops.h
  public/fast_allocators/internal/pmp_std.h
  public/fast_allocators/internal/pmp_std_state.h
  public/fast_allocators/internal/pmp_runtime.h
  public/fast_allocators/internal/raw_memory.h
  public/fast_allocators/internal/singleton.h
  public/fast_allocators/internal/static_const_array.h
  public/fast_allocators/internal/static_const_array_inline.h
  public/fast_allocators/internal/svalloc.h
  public/fast_allocators/internal/wide_arithmetic.h
  public/fast_allocators/internal/tc_allocator_inline.h
  public/fast_allocators/internal/pmp_loops_inline.h
  public/fast_allocators/internal/pmp_std_inline.h
  public/fast_allocators/internal/slab_arena_inline.h
  public/fast_allocators/internal/slab_meta_heap.h
  public/fast_allocators/internal/slab_meta_heap_inline.h
  public/fast_allocators/internal/flat_address_set.h
  public/fast_allocators/internal/flat_address_set_inline.h
)

target_sources(fast_allocators PRIVATE
  private/tc_allocator.cpp
  private/static_const_array.cpp
  ${ALLOCATORS_PUBLIC_HEADERS}
  ${ALLOCATORS_INTERNAL_HEADERS}
)

# PIC: the installed .a can be linked into a user's shared object.
set_target_properties(fast_allocators PROPERTIES
  VERSION ${ALLOCATORS_VERSION}
  SOVERSION ${ALLOCATORS_MAJOR_VERSION}
  POSITION_INDEPENDENT_CODE ON
)

# NVHPC: CMake's compile-feature table for nvc++ 26.3 doesn't advertise
# cxx_std_20, so target_compile_features() errors even though nvc++ supports
# C++20. Set the standard flag directly for NVHPC; keep the portable feature
# request for every other compiler. Kept inline (not a shared root-level helper)
# so this file still configures when built standalone via its own project().
# PUBLIC: the installed headers need C++20 too (concepts, <bit>, jthread), so a
# consumer of fast_allocators::fast_allocators alone gets it.
if (CMAKE_CXX_COMPILER_ID STREQUAL "NVHPC")
  target_compile_options(fast_allocators PUBLIC -std=gnu++20)
else()
  target_compile_features(fast_allocators PUBLIC cxx_std_20)
endif()

# --- fast_allocators/build_options.h -------------------------------------
# The options the headers read, generated into the build tree and installed:
# an installed consumer compiles them exactly as the library was. Defaults for
# a standalone build of this directory: Debug checks with a Debug build, slab
# reclaim on, no list walking.
if (NOT DEFINED CHUNK_DEBUG AND NOT _fa_multi_config)
  if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CHUNK_DEBUG ON)
  else()
    set(CHUNK_DEBUG OFF)
  endif()
endif()
# The library runs threads: every backend but serial (top level: CHUNK_THREADS).
if (NOT DEFINED ALLOCATORS_THREADED)
  # The std backend runs threads too: built alone with it
  # (-DALLOCATORS_THREADS_BACKEND=std), the library took "not threaded" from
  # ALLOCATORS_OMP and stopped on alloc_config.h's static_assert.
  if (ALLOCATORS_OMP OR "${ALLOCATORS_THREADS_BACKEND}" STREQUAL "std")
    set(ALLOCATORS_THREADED ON)
  else()
    set(ALLOCATORS_THREADED OFF)
  endif()
endif()
if ("${ALLOCATORS_THREADS_BACKEND}" STREQUAL "std")
  set(ALLOCATORS_STD_THREADS ON)
else()
  set(ALLOCATORS_STD_THREADS OFF)
endif()
foreach(_fa_opt OPENMP:ALLOCATORS_OMP THREADED:ALLOCATORS_THREADED STD_THREADS:ALLOCATORS_STD_THREADS DEBUG:CHUNK_DEBUG CHECK_LISTS:FAST_ALLOC_CHECK_LISTS)
  string(REPLACE ":" ";" _fa_pair ${_fa_opt})
  list(GET _fa_pair 0 _fa_name)
  list(GET _fa_pair 1 _fa_var)
  if (${_fa_var})
    set(FAST_ALLOC_OPT_${_fa_name} 1)
  else()
    set(FAST_ALLOC_OPT_${_fa_name} 0)
  endif()
endforeach()
set(FAST_ALLOC_GENERATED_INCLUDE_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
if (_fa_multi_config AND NOT DEFINED CHUNK_DEBUG)
  # One header per configuration, as chunk/CMakeLists.txt's.
  foreach(_config IN LISTS CMAKE_CONFIGURATION_TYPES)
    string(TOUPPER "${_config}" _config_upper)
    set(FAST_ALLOC_OPT_DEBUG 0)
    if (_config_upper STREQUAL "DEBUG")
      set(FAST_ALLOC_OPT_DEBUG 1)
    endif()
    configure_file(public/fast_allocators/build_options.h.in
      ${FAST_ALLOC_GENERATED_INCLUDE_DIR}/${_config}/fast_allocators/build_options.h @ONLY)
  endforeach()
  string(APPEND FAST_ALLOC_GENERATED_INCLUDE_DIR "/$<CONFIG>")
else()
  configure_file(public/fast_allocators/build_options.h.in
    ${FAST_ALLOC_GENERATED_INCLUDE_DIR}/fast_allocators/build_options.h @ONLY)
endif()

# CMAKE_INSTALL_INCLUDEDIR: the INSTALL_INTERFACE below names it.
include(GNUInstallDirs)
target_include_directories(fast_allocators
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/public>
  $<BUILD_INTERFACE:${FAST_ALLOC_GENERATED_INCLUDE_DIR}>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

# No <format> in the standard library (GCC 12): {fmt}. PUBLIC, the headers
# include it.
include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/shrink_format.cmake)
if (SHRINK_NEEDS_FMT)
  target_link_libraries(fast_allocators PUBLIC fmt::fmt-header-only)
endif ()

if (ALLOCATORS_OMP)
  target_link_libraries(fast_allocators PUBLIC OpenMP::OpenMP_CXX)
endif ()
# The std backend (CHUNK_THREADS=std): selected in the headers by this
# definition (internal/pmp_runtime.h), PUBLIC as OpenMP is; its workers are
# std::jthreads.
if (ALLOCATORS_STD_THREADS)
  target_compile_definitions(fast_allocators PUBLIC FAST_ALLOC_PMP_STD=1)
  find_package(Threads REQUIRED)
  target_link_libraries(fast_allocators PUBLIC Threads::Threads)
endif ()
# MSVC: the Debug libraries have no checked iterators (the root CMakeLists.txt). PUBLIC:
# a program that links them has none either, or the headers' containers would differ.
if (MSVC)
  target_compile_definitions(fast_allocators PUBLIC $<$<CONFIG:Debug>:_ITERATOR_DEBUG_LEVEL=0>)
endif ()

include(GNUInstallDirs)

# chunk-config.cmake pins the fast_allocators version it was built against
# (find_dependency). chunk/ is configured first and records it as a GLOBAL
# property: fail here, at configure time, if the two drifted apart.
get_property(_chunk_wants_fa GLOBAL PROPERTY CHUNK_FAST_ALLOCATORS_VERSION)
if (_chunk_wants_fa AND NOT _chunk_wants_fa VERSION_EQUAL ALLOCATORS_VERSION)
  message(FATAL_ERROR "chunk/CMakeLists.txt pins fast_allocators ${_chunk_wants_fa} in chunk-config.cmake, "
                      "this is ${ALLOCATORS_VERSION}: update CHUNK_FAST_ALLOCATORS_VERSION there.")
endif ()

install(TARGETS fast_allocators
  EXPORT fast_allocators-targets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  COMPONENT fast_allocators-runtime
  NAMELINK_COMPONENT fast_allocators-devel
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  COMPONENT fast_allocators-devel)

install(DIRECTORY public/fast_allocators
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  COMPONENT fast_allocators-devel
  FILES_MATCHING PATTERN "*.h")
install(FILES ${FAST_ALLOC_GENERATED_INCLUDE_DIR}/fast_allocators/build_options.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/fast_allocators
  COMPONENT fast_allocators-devel)

include(CMakePackageConfigHelpers)

configure_package_config_file(fast_allocators-config.cmake.in fast_allocators-config.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/fast_allocators/cmake)

write_basic_package_version_file(fast_allocators-config-version.cmake
  VERSION ${ALLOCATORS_VERSION}
  COMPATIBILITY SameMajorVersion)

# In the component of the config file that includes it (per-component installs).
install(EXPORT fast_allocators-targets
  NAMESPACE fast_allocators::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/fast_allocators/cmake
  COMPONENT fast_allocators-devel)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/fast_allocators-config.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/fast_allocators-config-version.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/fast_allocators/cmake
  COMPONENT fast_allocators-devel
)
