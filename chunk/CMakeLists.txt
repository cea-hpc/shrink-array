# Copyright 2024-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
# ---------------------------------------------------------------------------
# A variant library is compiled with one of CHUNK_VARIANT_ZERO*
# defined (or none, for the vector-mode build), PUBLIC: the macros drive
# `chunk_config::is_shrink_enabled` and friends in public/chunk/config.h, and
# they are read *inside* library-side .cpp files (TypeStateRegistry.cpp,
# manage_ompt.cpp today; potentially others tomorrow). The options that are the
# same for every library of the build are not definitions: they are recorded
# in the generated chunk/build_options.h (below).
# ---------------------------------------------------------------------------

# The version is set once, in the top-level project(shrink_array VERSION ...).
# MAJOR: incompatible change; MINOR: compatible change; PATCH: fixes only
# (CHANGELOG.md, "Versioning policy").
set(CHUNK_MAJOR_VERSION ${shrink_array_VERSION_MAJOR})
set(CHUNK_MINOR_VERSION ${shrink_array_VERSION_MINOR})
set(CHUNK_PATCH_VERSION ${shrink_array_VERSION_PATCH})

set(CHUNK_VERSION
        ${CHUNK_MAJOR_VERSION}.${CHUNK_MINOR_VERSION}.${CHUNK_PATCH_VERSION})

# CMAKE_INSTALL_INCLUDEDIR / LIBDIR: before the targets, whose INSTALL_INTERFACE
# names the include directory.
include(GNUInstallDirs)

if (CHUNK_OMP)
  find_package(OpenMP REQUIRED)
endif ()
# Threads::Threads, linked PUBLIC by every variant (see chunk_add_variant).
find_package(Threads REQUIRED)
# SHRINK_NEEDS_FMT: {fmt} where the standard library has no <format> (GCC 12).
include(${PROJECT_SOURCE_DIR}/cmake/shrink_format.cmake)

# CHUNK_STD_ALLOC: declared in the top-level CMakeLists.txt.
# Pure reads re-checked against the reclaim epoch instead of announced (read_reclaim.h).
# Takes effect only where the argument holds -- x86-64 / AArch64, the fast allocator,
# no ThreadSanitizer (chunk_config::optimistic_reads); OFF: the announce everywhere.
option(CHUNK_OPTIMISTIC_READS "Optimistic pure reads where they are safe (x86-64, AArch64, fast allocator)" ON)

# --- Multi-size declinations --------------------------------------------
# The compile-time chunk size (static_chunk_size) is frozen per library by
# -DCHUNK_SIZE. To benchmark several fixed sizes we therefore build ONE lib
# per (variant, size). CHUNK_STATIC_SIZES is the list of static sizes; each
# yields chunk_<variant>_<size>. CHUNK_BUILD_DYN adds a runtime-size (CHUNK_DYNAMIC)
# lib chunk_<variant>_dyn per variant. The list is resolved by the top-level
# CMakeLists.txt (auto: 256 alone in a Debug or sanitizer build); trim it during
# development to cut build time (e.g. -DCHUNK_STATIC_SIZES=256). Not a cache
# entry here: it would hide the resolved list from this directory.
if(NOT DEFINED CHUNK_STATIC_SIZES OR CHUNK_STATIC_SIZES STREQUAL "auto")
  set(CHUNK_STATIC_SIZES "256;1024")
endif()
option(CHUNK_BUILD_DYN "Also build a CHUNK_DYNAMIC (runtime size) lib per variant." ON)
message(STATUS "CHUNK_STATIC_SIZES = ${CHUNK_STATIC_SIZES}; CHUNK_BUILD_DYN = ${CHUNK_BUILD_DYN}")
# The variants built, named after their namespace: zero (zero::Array, chunk_zero_*),
# zero_or_value (zero_or_value::Array, chunk_zero_or_value_*), zero_any
# (zero_any::Array, chunk_zero_any_*). The examples, benchmarks and harnesses of
# a variant left out are not built nor registered as tests. A build that checks
# one variant's option (CHUNK_SECOND_VALUE_INDEXED is zero_any's) needs only that
# one; trim it during development too. The former names chunk, chunk2, chunk2a
# and zero_one_value are refused, with the new name in the message.
set(CHUNK_VARIANTS "zero;zero_or_value;zero_any" CACHE STRING
    "Semicolon list of the variants to build: zero, zero_or_value, zero_any.")
set(_chunk_variants_read "")
foreach(_v IN LISTS CHUNK_VARIANTS)
  if (_v MATCHES "^(chunk|chunk2|chunk2a)$")
    string(REPLACE "chunk2a" "zero_any" _new "${_v}")
    string(REPLACE "chunk2" "zero_or_value" _new "${_new}")
    string(REPLACE "chunk" "zero" _new "${_new}")
    message(FATAL_ERROR "CHUNK_VARIANTS: '${_v}' is the former name of '${_new}': write '${_new}'")
  endif()
  if (_v STREQUAL "zero_one_value")
    message(FATAL_ERROR "CHUNK_VARIANTS: 'zero_one_value' is the former name of 'zero_or_value': write 'zero_or_value'")
  endif()
  if (NOT _v MATCHES "^(zero|zero_or_value|zero_any)$")
    message(FATAL_ERROR "CHUNK_VARIANTS: unknown variant '${_v}' (zero, zero_or_value, zero_any)")
  endif()
  list(APPEND _chunk_variants_read ${_v})
endforeach()
if (NOT _chunk_variants_read)
  message(FATAL_ERROR "CHUNK_VARIANTS is empty: name at least one of zero, zero_or_value, zero_any")
endif()
# The normal (non-cache) variable, read by the examples, holds the new names.
set(CHUNK_VARIANTS ${_chunk_variants_read})
set(CHUNK_VARIANTS ${_chunk_variants_read} PARENT_SCOPE)
message(STATUS "CHUNK_VARIANTS = ${CHUNK_VARIANTS}")

# --- Aggressive vs release compression scheduling ------------------------
# A run-time switch (chunk_config::aggressive_compression(), environment
# CHUNK_AGGRESSIVE_COMPRESSION=1 / 0); the option only sets its default.
option(CHUNK_AGGRESSIVE_COMPRESSION_DEFAULT "Default of the run-time aggressive-compression switch (CHUNK_AGGRESSIVE_COMPRESSION)" OFF)
if (CHUNK_AGGRESSIVE_COMPRESSION_DEFAULT)
  message(STATUS "CHUNK_AGGRESSIVE_COMPRESSION_DEFAULT=ON → aggressive scheduling by default (CHUNK_AGGRESSIVE_COMPRESSION=0 turns it off)")
endif()

# --- Phases: who marks them, and when the library compresses ---------------
# One option, three ways (docs/getting_started.md, section 5):
#   manual   compression during the regions; the program makes the phase calls, except where
#            the runtime has OMPT (Clang, oneAPI), which makes them;
#   auto     the same, and the calls are the library's with GCC's libgomp too:
#            private/gomp_region_end.cpp defines libgomp's entry points in front of the runtime's;
#   between  no compression during a region, so no write is ever deferred and no phase call is
#            needed: with libgomp a pass at the regions' ends, by the same means; elsewhere at
#            compress_all(). chunk_config::embedded_compression is then false.
set(CHUNK_PHASES "manual" CACHE STRING
    "Phases of the parallel regions: manual (calls in the program, or OMPT), auto (made by the library, GCC's libgomp included), between (no compression during a region)")
set_property(CACHE CHUNK_PHASES PROPERTY STRINGS manual auto between)
if (NOT CHUNK_PHASES MATCHES "^(manual|auto|between)$")
  message(FATAL_ERROR "CHUNK_PHASES=${CHUNK_PHASES}: manual, auto or between")
endif()
set(_libgomp OFF)
if (CHUNK_OMP AND NOT CHUNK_HAVE_OMPT AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(_libgomp ON)
endif()
set(CHUNK_EMBEDDED ON)
set(CHUNK_REGION_END_HOOK OFF)
set(CHUNK_AUTOMATIC_PHASES_HOOK OFF)
if (CHUNK_PHASES STREQUAL "between")
  set(CHUNK_EMBEDDED OFF)
  set(CHUNK_REGION_END_HOOK ${_libgomp})
elseif (CHUNK_PHASES STREQUAL "auto" AND CHUNK_OMP AND NOT CHUNK_HAVE_OMPT)
  if (NOT _libgomp)
    message(FATAL_ERROR "CHUNK_PHASES=auto needs GCC's libgomp on Linux, or an OpenMP runtime with OMPT")
  endif()
  set(CHUNK_AUTOMATIC_PHASES_HOOK ON)
endif()
set(CHUNK_AUTOMATIC_PHASES_HOOK ${CHUNK_AUTOMATIC_PHASES_HOOK} PARENT_SCOPE) # examples/getting_started
message(STATUS "CHUNK_PHASES = ${CHUNK_PHASES}")
# Prototype, with CHUNK_PHASES=between only.
option(CHUNK_WRITE_MARKING "Writes queue the chunks they may have made uniform (OFF, prototype: a pass scans every chunk with a buffer)" ON)

# --- Read-side deferred-op sync -----------------------------------------
# Permanent: pending ops are synchronised at the read entry points, not
# flushed by the write operators (see the read-side visibility note in
# config.h). Nothing to define here for it.
#
# Backlog bound. Empty = use the header default (4096).
set(CHUNK_DEFERRED_DRAIN_THRESHOLD "" CACHE STRING
    "Own-rank deferred-backlog drain threshold (empty = header default 4096).")
if (NOT "${CHUNK_DEFERRED_DRAIN_THRESHOLD}" STREQUAL "")
  message(STATUS "CHUNK_DEFERRED_DRAIN_THRESHOLD = ${CHUNK_DEFERRED_DRAIN_THRESHOLD}")
endif()

# Test knob: force one write in N down the deferred path (enqueue / replay /
# backlog drain / read gate) with no compressor in flight; 0 = off. A build
# with, say, 7 must pass the shrink_bench file cross-check bit for bit. See
# config.h.
set(CHUNK_FORCE_DEFER_EVERY "0" CACHE STRING
    "Force one write in N onto the deferred path (test knob, 0 = off).")
if (NOT "${CHUNK_FORCE_DEFER_EVERY}" STREQUAL "0")
  message(STATUS "CHUNK_FORCE_DEFER_EVERY = ${CHUNK_FORCE_DEFER_EVERY} (TEST build: forced deferrals)")
endif()

# --- DIAGNOSTIC toggles --------------------------------------------------
#set(CHUNK_POOL_GUARD_BYTES "0" CACHE STRING "Trailing pad bytes per pooled element (OOB isolation)")
option(CHUNK_ALIGN_CHECK "Abort if a slab block is misaligned for its type" OFF)
#if (NOT CHUNK_POOL_GUARD_BYTES STREQUAL "0")
#  message(STATUS "CHUNK_POOL_GUARD_BYTES=${CHUNK_POOL_GUARD_BYTES} → padding each pooled element (OOB isolation)")
#endif()
if (CHUNK_ALIGN_CHECK)
  message(STATUS "CHUNK_ALIGN_CHECK=ON → aborting on misaligned slab block")
endif()

# Diagnostic switches (they were bare -D macros: PERF, DO_CHECK, ...).
option(CHUNK_DO_CHECK "Check every written value for NaN (global_check_nan)" OFF)
option(CHUNK_RECHUNK_LEDGERTRACE "Trace every pool-ledger state transition on stderr" OFF)
option(CHUNK_RING_LOG_DEBUG "Ring-log every event, hot path included (heavy)" OFF)
option(CHUNK_RING_LOG_OP "Ring-log the op-lifecycle events only (light)" OFF)

# --- chunk/build_options.h ------------------------------------------------
# The options every library of this build shares, generated into the build
# tree and installed: the headers read them from there, not from the command
# line, so an installed consumer compiles them exactly as the library was.
macro(_chunk_opt name value)
  if (${value})
    set(${name} 1)
  else()
    set(${name} 0)
  endif()
endmacro()
_chunk_opt(CHUNK_OPT_OPENMP CHUNK_OMP)
if (NOT DEFINED CHUNK_THREADED)
  set(CHUNK_THREADED ${CHUNK_OMP})
endif()
_chunk_opt(CHUNK_OPT_THREADED CHUNK_THREADED)
if ("${CHUNK_THREADS_BACKEND}" STREQUAL "std")
  set(CHUNK_OPT_STD_THREADS 1)
else()
  set(CHUNK_OPT_STD_THREADS 0)
endif()
_chunk_opt(CHUNK_OPT_STD_ALLOC CHUNK_STD_ALLOC)
if (CHUNK_OPT_STD_ALLOC)
  set(CHUNK_OPT_FAST_ALLOC 0)
else()
  set(CHUNK_OPT_FAST_ALLOC 1)
endif()
_chunk_opt(CHUNK_OPT_OMPT CHUNK_HAVE_OMPT)
_chunk_opt(CHUNK_OPT_DEBUG CHUNK_DEBUG)
_chunk_opt(CHUNK_OPT_CHECK_OPTIM CHUNK_CHECK_OPTIM)
_chunk_opt(CHUNK_OPT_STATS CHUNK_STATS)
_chunk_opt(CHUNK_OPT_MM_PROTECT CHUNK_MM_PROTECT)
_chunk_opt(CHUNK_OPT_SECOND_VALUE_INDEXED CHUNK_SECOND_VALUE_INDEXED)
_chunk_opt(CHUNK_OPT_AGGRESSIVE_COMPRESSION CHUNK_AGGRESSIVE_COMPRESSION_DEFAULT)
_chunk_opt(CHUNK_OPT_EMBEDDED_COMPRESSION CHUNK_EMBEDDED)
_chunk_opt(CHUNK_OPT_COMPRESS_AT_REGION_END CHUNK_REGION_END_HOOK)
_chunk_opt(CHUNK_OPT_WRITE_MARKING CHUNK_WRITE_MARKING)
_chunk_opt(CHUNK_OPT_AUTOMATIC_PHASES CHUNK_AUTOMATIC_PHASES_HOOK)
_chunk_opt(CHUNK_OPT_POOL_NO_REUSE CHUNK_POOL_NO_REUSE)
_chunk_opt(CHUNK_OPT_OPTIMISTIC_READS CHUNK_OPTIMISTIC_READS)
_chunk_opt(CHUNK_OPT_ALIGN_CHECK CHUNK_ALIGN_CHECK)
_chunk_opt(CHUNK_OPT_FORCE_LEDGER CHUNK_FORCE_LEDGER)
_chunk_opt(CHUNK_OPT_TEST_HOOKS CHUNK_TEST_HOOKS)
_chunk_opt(CHUNK_OPT_DO_CHECK CHUNK_DO_CHECK)
_chunk_opt(CHUNK_OPT_RECHUNK_LEDGERTRACE CHUNK_RECHUNK_LEDGERTRACE)
_chunk_opt(CHUNK_OPT_RING_LOG_DEBUG CHUNK_RING_LOG_DEBUG)
_chunk_opt(CHUNK_OPT_RING_LOG_OP CHUNK_RING_LOG_OP)
if ("${CHUNK_DEFERRED_DRAIN_THRESHOLD}" STREQUAL "")
  set(CHUNK_OPT_DEFERRED_DRAIN_THRESHOLD 4096)
else()
  set(CHUNK_OPT_DEFERRED_DRAIN_THRESHOLD ${CHUNK_DEFERRED_DRAIN_THRESHOLD})
endif()
set(CHUNK_OPT_FORCE_DEFER_EVERY ${CHUNK_FORCE_DEFER_EVERY})
set(CHUNK_GENERATED_INCLUDE_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
get_property(_chunk_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if (_chunk_multi_config AND NOT DEFINED CHUNK_DEBUG)
  # One header per configuration, the debug checks on in Debug's: the install takes the
  # header of the configuration installed (one per prefix).
  foreach(_config IN LISTS CMAKE_CONFIGURATION_TYPES)
    string(TOUPPER "${_config}" _config_upper)
    set(CHUNK_OPT_DEBUG 0)
    if (_config_upper STREQUAL "DEBUG")
      set(CHUNK_OPT_DEBUG 1)
    endif()
    configure_file(public/chunk/build_options.h.in ${CHUNK_GENERATED_INCLUDE_DIR}/${_config}/chunk/build_options.h @ONLY)
  endforeach()
  string(APPEND CHUNK_GENERATED_INCLUDE_DIR "/$<CONFIG>")
else()
  configure_file(public/chunk/build_options.h.in ${CHUNK_GENERATED_INCLUDE_DIR}/chunk/build_options.h @ONLY)
endif()
set(CHUNK_GENERATED_INCLUDE_DIR ${CHUNK_GENERATED_INCLUDE_DIR} PARENT_SCOPE) # examples/validation

option(CHUNK_NO_IPA_ICF "Disable -fipa-icf (deferred pool aliasing diagnosis)" OFF)
if (CHUNK_NO_IPA_ICF AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  message(STATUS "CHUNK_NO_IPA_ICF=ON → adding -fno-ipa-icf (deferred pool aliasing diagnosis)")
endif()

# --- HARDENING toggles ---------------------------------------------------
# Both are carried by one INTERFACE target, linked PUBLIC by every variant, so
# that the library AND every consumer TU see exactly the same definitions and
# instrumentation. That matters here: this code base is template-heavy and a
# define that differs between the lib's .cpp and the example's .cpp gives two
# incompatible definitions of the same class (ODR) -- the kind of divergence
# we spent a day chasing. Propagating PUBLIC removes that class of mistake.
#
# CHUNK_GLIBCXX_ASSERTIONS: libstdc++ precondition checks (vector::operator[]
#   bounds, iterator validity, empty front()/back()...). ABI-compatible (only
#   adds checks inside inline functions), so it is safe to mix and cheap enough
#   for every Debug/ASan config. This is what exposed the out-of-bounds
#   operator[] in ChunkAllocPolicy::allocate_chunk_internal -- UBSan cannot see
#   it, the check lives in the library, not the compiler. Do NOT confuse with
#   _GLIBCXX_DEBUG, which changes container layout and must never be mixed.
#
# CHUNK_UBSAN: -fsanitize=undefined. Catches what ASan does not: signed
#   overflow in index arithmetic, misaligned access (alignas(128) on aarch64),
#   invalid vptr in the CRTP hierarchies, out-of-range enums, null deref.
#   Combinable with ASan (same build), NOT with TSan -- guarded below.
#   -fno-sanitize-recover=all turns every report into a hard failure so a run
#   cannot exit 0 after an error (bench_and_test.py also greps the markers).
#   gcc/clang only; nvc++ has no UBSan runtime, the option is ignored there.
option(CHUNK_GLIBCXX_ASSERTIONS "Enable libstdc++ assertions (_GLIBCXX_ASSERTIONS) in lib and consumers" OFF)
option(CHUNK_UBSAN "Enable UndefinedBehaviorSanitizer in lib and consumers (gcc/clang; pair with ASan, not TSan)" OFF)

add_library(chunk_hardening INTERFACE)

if (CHUNK_GLIBCXX_ASSERTIONS)
  target_compile_definitions(chunk_hardening INTERFACE _GLIBCXX_ASSERTIONS)
  message(STATUS "CHUNK_GLIBCXX_ASSERTIONS=ON → _GLIBCXX_ASSERTIONS on lib and consumers")
endif()

if (CHUNK_UBSAN)
  if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # TSan is selected either by the project's -DCHUNK_SANITIZER=thread or by a raw
    # -fsanitize=thread in the flags; refuse both.
    if ("${CHUNK_SANITIZER}" MATCHES "thread"
        OR "${CMAKE_CXX_FLAGS}" MATCHES "-fsanitize=[^ ]*thread"
        OR "${CMAKE_EXE_LINKER_FLAGS}" MATCHES "-fsanitize=[^ ]*thread")
      message(FATAL_ERROR
        "CHUNK_UBSAN=ON cannot be combined with ThreadSanitizer "
        "(CHUNK_SANITIZER=thread or -fsanitize=thread requested). "
        "UBSan pairs with ASan; TSan must stay in its own build.")
    endif()
    target_compile_options(chunk_hardening INTERFACE
            -fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    target_link_options(chunk_hardening INTERFACE -fsanitize=undefined)
    message(STATUS "CHUNK_UBSAN=ON → -fsanitize=undefined -fno-sanitize-recover=all on lib and consumers")
  else()
    message(WARNING "CHUNK_UBSAN=ON ignored: no UBSan runtime for ${CMAKE_CXX_COMPILER_ID}")
  endif()
endif()

# Exported alongside `chunk` so an installed consumer linking chunk::chunk
# inherits the same hardening flags (install(EXPORT chunk-targets) below).
# Frame pointers for ANY sanitizer build. -O0 keeps them anyway, but the
# RelWithDebInfo sanitizer flavours are compiled at -O2, which drops them on
# aarch64 -- and a TSan/ASan report without a usable stack is worthless. Kept
# separate from CHUNK_UBSAN (which sets it too) so a TSan build gets it as well.
if (CHUNK_SANITIZER AND NOT CHUNK_SANITIZER STREQUAL "none"
    AND (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang"))
  target_compile_options(chunk_hardening INTERFACE -fno-omit-frame-pointer)
endif()

# -Wno-tsan on the ThreadSanitizer builds (gcc). The compiler warns that
# `atomic_thread_fence` is not modelled by -fsanitize=thread. True, and a KNOWN
# limit of the tool, not a defect of the code: TSan cannot reason about fences,
# hence possible false positives on the library's Dekker paths. The warning
# fires on every template instantiation concerned -- dozens of ten-line blocks
# that drown the real diagnostics, which is exactly what made a build failure
# unreadable (see __report_job in scripts/functions_for_compile.sh).
if (CHUNK_SANITIZER MATCHES "thread" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_compile_options(chunk_hardening INTERFACE -Wno-tsan)
endif()

# An element passed through `...` -- std::printf("%f", a[i]) -- is the write
# proxy, an object, not the value: GCC accepts it ("conditionally supported",
# a -Wformat warning at most) and printf then prints garbage; clang refuses
# it. An error with GCC too, for the library and the programs of this tree
# only: the option applies to a whole file and also refuses the dlsym idiom
# (a cast between function and object pointers), so an installed consumer is
# not given it (docs/api.md says to add it). Write double(a[i]).
target_compile_options(chunk_hardening INTERFACE
        $<BUILD_INTERFACE:$<$<CXX_COMPILER_ID:GNU>:-Werror=conditionally-supported>>)

install(TARGETS chunk_hardening EXPORT chunk-targets)

# --- WARNINGS (every build type) -----------------------------------------
# -Wall -Wextra on every build, for the library and the in-tree consumers
# alike (PUBLIC, BUILD_INTERFACE only: an installed consumer of chunk::chunk
# does not inherit our warning policy). Restricted to gcc/clang family: nvc++
# accepts the flags but drowns real diagnostics in noise, and the example
# CMakeLists already skip it for gcc/clang switches for that reason. Was
# Debug-only: -Wmaybe-uninitialized, -Wstringop-overflow, -Warray-bounds only
# fire from the optimisation passes, so a Debug-only policy never saw the
# warnings that matter in the build that ships. -Werror stays Debug-only
# (CI): a benign warning must not block a perf build. Opt out with
# -DCHUNK_WARNINGS=OFF; -DCHUNK_WERROR=ON promotes them to errors (Debug/CI).
option(CHUNK_WARNINGS "Enable -Wall -Wextra on every build type (gcc/clang family)" ON)
option(CHUNK_WERROR   "Treat warnings as errors on Debug builds when CHUNK_WARNINGS is on" OFF)

add_library(chunk_warnings INTERFACE)
if (CHUNK_WARNINGS)
  set(_chunk_warn_compilers "$<CXX_COMPILER_ID:GNU,Clang,AppleClang,IntelLLVM>")
  set(_chunk_warn_when "${_chunk_warn_compilers}")
  set(_chunk_werror_when "$<AND:$<CONFIG:Debug>,${_chunk_warn_compilers}>")
  # Without -fopenmp every `#pragma omp` (101 of them in chunk/) trips
  # -Wunknown-pragmas, which -Wall enables. The code is correct there -- the
  # loops just run serially -- so silence that one warning on non-OMP builds
  # only; OMP builds keep it, where an unknown pragma IS a typo worth seeing.
  target_compile_options(chunk_warnings INTERFACE
          "$<BUILD_INTERFACE:$<${_chunk_warn_when}:-Wall;-Wextra>>"
          "$<BUILD_INTERFACE:$<$<AND:${_chunk_warn_when},$<NOT:$<BOOL:${CHUNK_OMP}>>>:-Wno-unknown-pragmas>>"
          "$<BUILD_INTERFACE:$<$<AND:${_chunk_werror_when},$<BOOL:${CHUNK_WERROR}>>:-Werror>>")
  unset(_chunk_warn_compilers)
  unset(_chunk_warn_when)
  unset(_chunk_werror_when)
  if (CHUNK_WERROR)
    message(STATUS "CHUNK_WARNINGS=ON → -Wall -Wextra on every build, -Werror on Debug (gcc/clang family)")
  else()
    message(STATUS "CHUNK_WARNINGS=ON → -Wall -Wextra on every build (gcc/clang family)")
  endif()
endif()
install(TARGETS chunk_warnings EXPORT chunk-targets)

# --- std::stacktrace (print_backtrace) -----------------------------------
# print_backtrace() (fast_allocators/internal/os_diagnostics.h, called on a failed invariant) prints a
# std::stacktrace where the standard library has one: demangled, and with
# file:line when the binary has debug info. libstdc++ ships it in a separate
# archive -- stdc++exp since GCC 14, stdc++_libbacktrace in 12-13 -- so the
# check tries no library, then those two. libc++ has none (the omp-clang23
# preset): the check fails and print_backtrace() keeps <execinfo.h>.
# One INTERFACE target, linked PUBLIC by every variant: debug.h is a header,
# the define and the library must reach every consumer TU that includes it.
add_library(chunk_stacktrace INTERFACE)
if (NOT DEFINED CHUNK_STACKTRACE_LIB)
  include(CheckCXXSourceCompiles)
  set(_saved_flags "${CMAKE_REQUIRED_FLAGS}")
  set(_saved_libs "${CMAKE_REQUIRED_LIBRARIES}")
  if (CHUNK_CXX_STD_FLAG)
    set(CMAKE_REQUIRED_FLAGS "${CHUNK_CXX_STD_FLAG}")
  else()
    set(CMAKE_REQUIRED_FLAGS "${CMAKE_CXX23_STANDARD_COMPILE_OPTION}")
  endif()
  set(_found "NOTFOUND")
  foreach (_lib "" stdc++exp stdc++_libbacktrace)
    set(CMAKE_REQUIRED_LIBRARIES ${_lib})
    unset(_chunk_stacktrace_links CACHE)
    check_cxx_source_compiles([=[
#include <stacktrace>
#include <string>
int main() { return static_cast<int>(std::to_string(std::stacktrace::current()).size() == 0); }
]=] _chunk_stacktrace_links)
    if (_chunk_stacktrace_links)
      set(_found "${_lib}")
      break()
    endif()
  endforeach()
  unset(_chunk_stacktrace_links CACHE)
  set(CMAKE_REQUIRED_FLAGS "${_saved_flags}")
  set(CMAKE_REQUIRED_LIBRARIES "${_saved_libs}")
  # "" = in the standard library itself, NOTFOUND = none.
  set(CHUNK_STACKTRACE_LIB "${_found}" CACHE INTERNAL "library holding std::stacktrace")
endif()
if (CHUNK_STACKTRACE_LIB STREQUAL "NOTFOUND")
  message(STATUS "print_backtrace: no std::stacktrace in this standard library, <execinfo.h> fallback")
else()
  target_compile_definitions(chunk_stacktrace INTERFACE CHUNK_HAVE_STACKTRACE)
  if (CHUNK_STACKTRACE_LIB)
    target_link_libraries(chunk_stacktrace INTERFACE ${CHUNK_STACKTRACE_LIB})
  endif()
  if (CHUNK_STACKTRACE_LIB)
    message(STATUS "print_backtrace: std::stacktrace, from lib${CHUNK_STACKTRACE_LIB}")
  else()
    message(STATUS "print_backtrace: std::stacktrace")
  endif()
endif()
install(TARGETS chunk_stacktrace EXPORT chunk-targets)

# --- Shared file lists ---------------------------------------------------
set(CHUNK_INTERNAL_HEADERS
        public/chunk/internal/chunk_tuples.h
        public/chunk/internal/type_state_registry_decl.h
        public/chunk/internal/type_state_registry_inline.h
        public/chunk/internal/arithmetic_context.h
        public/chunk/internal/zero_any_array_inline.h
        public/chunk/internal/pattern_proxy.h
        public/chunk/internal/motif_region.h
        public/chunk/internal/second_value_array_base.h
        public/chunk/internal/zero_or_value_array_inline.h
        public/chunk/internal/zero_or_value_array_parallel.h
        public/chunk/internal/zero_or_value_array_parallel_inline.h
        public/chunk/internal/zero_or_value_array_rechunk_hooks.h
        public/chunk/internal/zero_or_value_array_rechunk_hooks_inline.h
        public/chunk/internal/array_chunk_base.h
        public/chunk/internal/array_chunk_base_inline.h
        public/chunk/internal/array_chunk_dirty_bitset.h
        public/chunk/internal/array_chunk_for.h
        public/chunk/internal/zero_array_inline.h
        public/chunk/internal/zero_array_parallel.h
        public/chunk/internal/array_chunk_parallel_common.h
        public/chunk/internal/array_chunk_parallel_common_inline.h
        public/chunk/internal/zero_array_parallel_inline.h
        public/chunk/internal/array_chunk_rechunk.h
        public/chunk/internal/array_chunk_rechunk_hooks.h
        public/chunk/internal/array_chunk_rechunk_hooks_inline.h
        public/chunk/internal/array_chunk_rechunk_inline.h
        public/chunk/internal/array_chunk_rechunk_refill.h
        public/chunk/internal/array_chunk_rechunk_refill_inline.h
        public/chunk/internal/array_chunk_rechunk_trace.h
        public/chunk/internal/array_chunk_rechunk_trace_inline.h
        public/chunk/internal/bad_ptr_check.h
        public/chunk/internal/zero_any_chunk_inline.h
        public/chunk/internal/second_value_chunk_base.h
        public/chunk/internal/second_value_chunk_base_inline.h
        public/chunk/internal/zero_or_value_chunk_inline.h
        public/chunk/internal/chunk_base.h
        public/chunk/internal/chunk_base_inline.h
        public/chunk/internal/chunk_func.h
        public/chunk/internal/chunk_size_config.h
        public/chunk/internal/chunk_size_policy.h
        public/chunk/internal/chunk_size_predictor.h
        public/chunk/internal/chunk_size_scan.h
        public/chunk/internal/chunk_size_scan_inline.h
        public/chunk/internal/chunk_stats.h
        public/chunk/internal/chunk_stats_printer.h
        public/chunk/internal/zero_chunk_inline.h
        public/chunk/internal/compression_manager.h
        public/chunk/internal/compression_manager_inline.h
        public/chunk/internal/compress_only.h
        public/chunk/internal/compress_only_filter.h
        public/chunk/internal/concept_array_chunk_element.h
        public/chunk/internal/concept_chunk.h
        public/chunk/internal/concept_composite_arithmetic.h
        public/chunk/internal/concept_is_clean_assignment.h
        public/chunk/internal/conditional_counter.h
        public/chunk/internal/cpu_pause.h
        public/chunk/internal/const_slot.h
        public/chunk/internal/constant_walk.h
        public/chunk/internal/def_force_inline.h
        public/chunk/internal/deferred_lifecycle_check.h
        public/chunk/internal/deferred_op_pool.h
        public/chunk/internal/deferred_ops_storage.h
        public/chunk/internal/for_each_type.h
        public/chunk/internal/freepath_counters.h
        public/chunk/internal/pow2.h
        public/chunk/internal/global_check.h
        public/chunk/internal/host_device.h
        public/chunk/internal/immortal.h
        public/chunk/internal/isolated.h
        public/chunk/internal/in_t.h
        public/chunk/internal/invariant_check.h
        public/chunk/internal/abi_settings.h
        public/chunk/internal/link_check.h
        public/chunk/internal/live_arrays.h
        public/chunk/internal/type_state.h
        public/chunk/internal/type_state_inline.h
        public/chunk/internal/type_state_interface.h
        public/chunk/internal/type_state_policies.h
        public/chunk/internal/type_state_policies_inline.h
        public/chunk/internal/compress_candidates.h
        public/chunk/internal/compress_candidates_inline.h
        public/chunk/internal/reuse_pools.h
        public/chunk/internal/reuse_pools_inline.h
        public/chunk/internal/drain_probe.h
        public/chunk/internal/same_value.h
        public/chunk/internal/phase_guard.h
        public/chunk/internal/zero_or_value_pointer_map.h
        public/chunk/internal/pointer_map_base.h
        public/chunk/internal/pool_ledger.h
        public/chunk/internal/zero_proxy.h
        public/chunk/internal/zero_or_value_proxy.h
        public/chunk/internal/zero_any_proxy.h
        public/chunk/internal/zero_any_proxy_inline.h
        public/chunk/internal/second_value_proxy_base.h
        public/chunk/internal/second_value_proxy_base_inline.h
        public/chunk/internal/zero_or_value_proxy_inline.h
        public/chunk/internal/proxy_base.h
        public/chunk/internal/proxy_base_inline.h
        public/chunk/internal/zero_proxy_inline.h
        public/chunk/internal/proxy_operators.h
        public/chunk/internal/rechunk_cost_model.h
        public/chunk/internal/rechunk_decider_inline.h
        public/chunk/internal/second_value_registry.h
        public/chunk/internal/write_compress_sync_policy.h
        public/chunk/internal/pmp_chunk.h
        public/chunk/internal/type_state_registry.h
        public/chunk/internal/chunk_traits.h
        public/chunk/internal/global_stats_chunk_list.h
        public/chunk/internal/ring_log_debug.h
        public/chunk/internal/singleton.h
        public/chunk/internal/term_color.h
        public/chunk/internal/type_name.h
        public/chunk/internal/zero_chunk.h
        public/chunk/internal/zero_or_value_chunk.h
        public/chunk/internal/zero_any_chunk.h
        public/chunk/internal/pattern_chunk.h
        public/chunk/internal/zero_chunk_def.h
        public/chunk/internal/zero_or_value_chunk_def.h
        public/chunk/internal/zero_any_chunk_def.h
        public/chunk/internal/pool_release.h
        public/chunk/internal/array_chunk_core.h
        public/chunk/internal/array_chunk_core_inline.h
        public/chunk/internal/array_chunk_dirty_bitset_inline.h
        public/chunk/internal/bit_words.h
        public/chunk/internal/block_pass_precheck.h
        public/chunk/internal/chunk_index_sample.h
        public/chunk/internal/chunk_size_policy_inline.h
        public/chunk/internal/churn_counters.h
        public/chunk/internal/churn_counters_inline.h
        public/chunk/internal/cold_path_lock.h
        public/chunk/internal/deferred_op_pool_inline.h
        public/chunk/internal/element_access.h
        public/chunk/internal/element_ref.h
        public/chunk/internal/env_parse.h
        public/chunk/internal/exact_rss.h
        public/chunk/internal/motif_region_inline.h
        public/chunk/internal/own_candidates.h
        public/chunk/internal/parallel_storage_init.h
        public/chunk/internal/pattern_array_inline.h
        public/chunk/internal/pattern_chunk_inline.h
        public/chunk/internal/pointer_map_base_inline.h
        public/chunk/internal/process_verbs.h
        public/chunk/internal/queue_flag.h
        public/chunk/internal/read_reclaim.h
        public/chunk/internal/read_reclaim_inline.h
        public/chunk/internal/relaxed_element.h
        public/chunk/internal/ring_log_debug_inline.h
        public/chunk/internal/second_value_info.h
        public/chunk/internal/stable_table.h
        public/chunk/internal/stable_table_inline.h
        public/chunk/internal/second_value_registry_inline.h
        public/chunk/internal/array_ids.h
        public/chunk/internal/array_users.h
        public/chunk/internal/array_users_inline.h
        public/chunk/internal/exclusive_step.h
        public/chunk/internal/teardown_park.h
        public/chunk/internal/teardown_probe.h
        public/chunk/internal/test_hooks.h
        public/chunk/internal/value_less.h
        public/chunk/internal/value_slab.h
        public/chunk/internal/values_arena_bytes.h
        public/chunk/internal/write_compress_sync_policy_inline.h
        public/chunk/internal/zero_or_value_candidate_list_check.h
        public/chunk/internal/zero_or_value_pointer_map_inline.h
        public/chunk/internal/mdspan_inline.h
        public/chunk/internal/mdspan_tile_ops_inline.h
        public/chunk/internal/enum_name.h
        public/chunk/internal/reflect_fields.h
        public/chunk/internal/soa_array_inline.h
        public/chunk/internal/module_export.h
        public/chunk/internal/phase_hooks.h
)

set(CHUNK_PUBLIC_HEADERS
        public/chunk/zero_array.h
        public/chunk/zero_or_value_array.h
        public/chunk/zero_any_array.h
        public/chunk/pattern_array.h
        public/chunk/bit_array.h
        public/chunk/bit.h
        public/chunk/range_ops.h
        public/chunk/mdspan.h
        public/chunk/mdspan_tile_ops.h
        public/chunk/vector_range_ops.h
        public/chunk/chunk_exchange.h
        public/chunk/runtime.h
        public/chunk/phases.h
        public/chunk/tbb_adaptor.h
        public/chunk/chunk_size_advisor.h
        public/chunk/rechunk_decider.h
        public/chunk/config.h
        public/chunk/log.h
        public/chunk/print.h
        public/chunk/value_identity.h
        public/chunk/threads.h
        public/chunk/soa_array.h
)

set(CHUNK_SOURCES
        private/zero_array.cpp
        private/zero_or_value_array.cpp
        private/zero_any_array.cpp
        private/type_state.cpp
        private/type_state_registry.cpp
        private/runtime.cpp
        private/chunk_std.cpp
        private/manage_ompt.cpp
        private/region_events.h
        private/ring_log_debug.cpp
        private/link_check.cpp
)
# Optimisation: the library's .cpp files inherit the project's
# CMAKE_CXX_FLAGS_RELEASE / _RELWITHDEBINFO (-O3 and CHUNK_DEBUG_INFO's level),
# like every other target.
# If the icpx EmitCtorList ICE comes back, CHUNK_ICPX_O0_WORKAROUND=ON builds
# only the three TUs it hit at -O0, under icpx only.
option(CHUNK_ICPX_O0_WORKAROUND "icpx only: compile zero_any_array.cpp, zero_or_value_array.cpp and type_state.cpp at -O0 (EmitCtorList ICE)" OFF)
if (CHUNK_ICPX_O0_WORKAROUND AND CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  set_property(SOURCE private/zero_any_array.cpp private/zero_or_value_array.cpp private/type_state.cpp
               APPEND PROPERTY COMPILE_OPTIONS "-O0;-fno-use-init-array")
  message(STATUS "CHUNK_ICPX_O0_WORKAROUND: zero_any_array.cpp, zero_or_value_array.cpp, type_state.cpp at -O0 (icpx)")
endif()

# --- Variant factory -----------------------------------------------------
# chunk_add_variant(<target> <variant_define> <size> <is_dyn>)
#   size   : compile-time chunk size (ignored/omitted for the dyn lib, which is
#            runtime-sized) — pass empty "" for dyn.
#   is_dyn : TRUE  -> add CHUNK_DYNAMIC (runtime size), no CHUNK_SIZE
#            FALSE -> add CHUNK_SIZE=<size> (compile-time fixed geometry)
#
# CHUNK_LIB_UNITY (ON): each variant archive compiled as one unity translation
# unit. Its nine sources each included the whole header-only engine:
# chunk_zero_any_256 took 19.4 s of compilation in Debug and 21.3 s at -O2 -g
# apart, 3.0 s and 5.0 s as one unit -- for twelve archives per configuration.
# A source with options of its own (CHUNK_ICPX_O0_WORKAROUND's -O0,
# alloc_token_rt.cpp's -fno-sanitize) is left out of the unit by CMake and
# keeps them. What changes is the order in which the archive's globals are
# initialised: the order of the sources in the unit, where it was the
# unspecified one of separate objects.
option(CHUNK_LIB_UNITY "Compile each chunk variant archive as one unity translation unit" ON)
function(chunk_add_variant target_name variant_define size is_dyn)
  add_library(${target_name})
  if (CHUNK_LIB_UNITY)
    set_target_properties(${target_name} PROPERTIES UNITY_BUILD ON UNITY_BUILD_BATCH_SIZE 0)
  endif()

  # NO_OMPT_TOOL (extra argument): the variant is built without the OMPT tool
  # of private/manage_ompt.cpp, for a program that ships its own (the symbols
  # ompt_start_tool and g_ompt_suspended are then the program's to define).
  set(_variant_sources ${CHUNK_SOURCES})
  if ("NO_OMPT_TOOL" IN_LIST ARGN)
    list(REMOVE_ITEM _variant_sources private/manage_ompt.cpp)
  endif()
  if (CHUNK_REGION_END_HOOK OR CHUNK_AUTOMATIC_PHASES_HOOK)
    list(APPEND _variant_sources private/gomp_region_end.cpp)
    target_link_libraries(${target_name} PUBLIC ${CMAKE_DL_LIBS}) # dlsym, dladdr: a library of its own before glibc 2.34
  endif()
  target_sources(${target_name} PRIVATE
          ${_variant_sources}
          ${CHUNK_INTERNAL_HEADERS}
          ${CHUNK_PUBLIC_HEADERS}
  )

  if (NOT "${variant_define}" STREQUAL "")
    target_compile_definitions(${target_name} PUBLIC ${variant_define})
  endif()

  # The OMPT tool (chunk/build_options.h, CHUNK_OPT_OMPT).
  if (CHUNK_HAVE_OMPT)
    # The options that let the runtime find the tool in the executable (the
    # top-level CMakeLists.txt, "OMPT detection"; its probe links with them too).
    target_link_options(${target_name} INTERFACE ${CHUNK_OMPT_TOOL_LINK_OPTIONS})
  endif()

  # Per-declination geometry: dynamic (runtime size) vs fixed compile-time size.
  if (is_dyn)
    target_compile_definitions(${target_name} PUBLIC CHUNK_DYNAMIC)
  elseif (NOT "${size}" STREQUAL "")
    target_compile_definitions(${target_name} PUBLIC CHUNK_SIZE=${size})
  elseif (NOT "${CHUNK_SIZE}" STREQUAL "")
    # No size of its own (chunk, chunk_vector): -DCHUNK_SIZE's, which an installed
    # consumer must see too -- it compiled the headers at the default 64
    # against a library built at another size. Carried as a usage requirement.
    target_compile_definitions(${target_name} PUBLIC CHUNK_SIZE=${CHUNK_SIZE})
  endif()

  # CHECK_OPTIM, CHUNK_STATS, CHUNK_STD_ALLOC and the other options shared by
  # every library of the build are not definitions any more: they are in the
  # generated chunk/build_options.h, on the include path below.

  if (CHUNK_STD_ALLOC)
    # No fast_allocators library here, but some of its headers -- svalloc.h,
    # singleton.h, log_core.h, env_parse.h, fatal.h, raw_memory.h and the threading backend (pmp_loops.h,
    # pmp_runtime.h, pmp_std.h, pmp_std_state.h), standard library (and
    # <omp.h>) only -- are chunk's too (one copy, see them): their directory
    # stays on the include path. Installed below.
    target_include_directories(${target_name}
            PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/fast_allocators/public>)
  else()
    target_link_libraries(${target_name} PUBLIC fast_allocators::fast_allocators)
  endif()

  # CHUNK_SANITIZER=token (umbrella CMakeLists): -fsanitize=alloc-token rewrites every
  # allocation into __alloc_token_<symbol>(..., token) and Clang ships no
  # runtime for those, so alloc_token_rt.cpp provides them -- a per-type
  # allocation census printed at exit. It goes INTO each variant archive rather
  # than into a library of its own so the linker meets the definitions in the
  # first archive it scans, whatever the order of the ones that follow.
  # Compiled uninstrumented: instrumented, its own malloc calls would recurse.
  if (CHUNK_SANITIZER STREQUAL "token")
    target_sources(${target_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/private/alloc_token_rt.cpp)
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/private/alloc_token_rt.cpp
            PROPERTIES COMPILE_OPTIONS "-fno-sanitize=alloc-token")
  endif()

  if (CHUNK_NO_IPA_ICF AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(${target_name} PUBLIC -fno-ipa-icf)
  endif()

  # Hardening (libstdc++ assertions, UBSan), Debug warnings and the
  # std::stacktrace library: PUBLIC so consumers compile and link with the
  # same flags as the library -- see the HARDENING / WARNINGS / std::stacktrace
  # sections above.
  target_link_libraries(${target_name} PUBLIC chunk_hardening chunk_warnings chunk_stacktrace)
  
  # PUBLIC: the headers are C++23; a consumer gets the standard it needs by
  # linking the library.
  chunk_require_cxx_std(${target_name} PUBLIC)
  # PUBLIC: the headers branch on _OPENMP (build_config::use_openmp), so a
  # consumer must be compiled with OpenMP exactly when the library was.
  if (CHUNK_OMP)
    target_link_libraries(${target_name} PUBLIC OpenMP::OpenMP_CXX)
  endif ()
  # PUBLIC, for the same reason: the std backend is selected in the headers
  # (fast_allocators/internal/pmp_runtime.h) by this definition, which
  # build_options.h checks against the library's.
  if (CHUNK_OPT_STD_THREADS)
    target_compile_definitions(${target_name} PUBLIC FAST_ALLOC_PMP_STD=1)
  endif ()
  # The library and its headers use threads (std::thread, std::call_once:
  # exact_rss.h's RSS sampler, the flush waits, the ring log), OpenMP or not.
  # On a glibc older than 2.34 (RHEL 8) pthread_create is in libpthread,
  # which only OpenMP's runtime brought in: a serial icpx build of
  # shrink_bench failed to link. PUBLIC, so every consumer links it.
  target_link_libraries(${target_name} PUBLIC Threads::Threads)

  # PUBLIC: the headers include it (fast_allocators/internal/format_lib.h).
  if (SHRINK_NEEDS_FMT)
    target_link_libraries(${target_name} PUBLIC fmt::fmt-header-only)
  endif()

  target_include_directories(${target_name}
          PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/public>
          $<BUILD_INTERFACE:${CHUNK_GENERATED_INCLUDE_DIR}>
          $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/third_party>
          $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

  # The soname says what find_package() says (_chunk_compatibility below): at
  # 0.x a MINOR release may break, so 0.3 and 0.4 must not share
  # lib<name>.so.0 -- a program linked against one, with its header-only
  # engine inlined, would load the other without a word from the loader.
  if (CHUNK_MAJOR_VERSION EQUAL 0)
    set(_chunk_soversion ${CHUNK_MAJOR_VERSION}.${CHUNK_MINOR_VERSION})
  else()
    set(_chunk_soversion ${CHUNK_MAJOR_VERSION})
  endif()
  # PIC: an installed .a can be linked into a user's shared object (a plugin,
  # a Python extension). Cost measured on Turin below the run-to-run noise.
  set_target_properties(${target_name} PROPERTIES
          VERSION ${CHUNK_VERSION}
          SOVERSION ${_chunk_soversion}
          POSITION_INDEPENDENT_CODE ON
  )
endfunction()

# --- Instantiate variants × sizes ---------------------------------------
# chunk_vector has no chunk geometry (plain std::vector), so it is size-agnostic
# and built once.
chunk_add_variant(chunk_vector "" "" FALSE)

# The three shrink variants, each in every static size + an optional dyn lib.
# Naming: chunk_zero_64, chunk_zero_256, ..., chunk_zero_any_dyn.
# Only those of CHUNK_VARIANTS.
set(_chunk_variant_names   "")
set(_chunk_variant_defines "")
foreach(_pair "zero:chunk_zero:CHUNK_VARIANT_ZERO=1" "zero_or_value:chunk_zero_or_value:CHUNK_VARIANT_ZERO_OR_VALUE=1"
              "zero_any:chunk_zero_any:CHUNK_VARIANT_ZERO_ANY=1")
  string(REPLACE ":" ";" _f "${_pair}")
  list(GET _f 0 _short)
  if (_short IN_LIST CHUNK_VARIANTS)
    list(GET _f 1 _lib)
    list(GET _f 2 _def)
    list(APPEND _chunk_variant_names ${_lib})
    list(APPEND _chunk_variant_defines ${_def})
  endif()
endforeach()

list(LENGTH _chunk_variant_names _nvar)
math(EXPR _nvar_last "${_nvar} - 1")

foreach(_vi RANGE ${_nvar_last})
  list(GET _chunk_variant_names   ${_vi} _vname)
  list(GET _chunk_variant_defines ${_vi} _vdef)

  # Static compile-time sizes.
  foreach(_sz IN LISTS CHUNK_STATIC_SIZES)
    chunk_add_variant(${_vname}_${_sz} "${_vdef}" ${_sz} FALSE)
  endforeach()

  # Dynamic (runtime size) lib.
  if (CHUNK_BUILD_DYN)
    chunk_add_variant(${_vname}_dyn "${_vdef}" "" TRUE)
  endif()
endforeach()

# --- Backwards-compatible bare-name targets ------------------------------
# The examples link the bare names chunk_zero / chunk_zero_or_value / chunk_zero_any; forward
# them to the default static size. NOTE: a raw (unknown) name given to
# target_link_libraries is silently treated by CMake as a system library
# (-lchunk_zero), so no usage requirement (-I, PUBLIC defines) propagates and
# the failure only shows up at compile time — hence these explicit wrappers.
# INTERFACE wrappers (not ALIASes) so usage requirements propagate reliably
# across directory scopes.
# The first of CHUNK_STATIC_SIZES unless the user names another. The cache
# keeps the user's choice only, empty by default, and the size is worked out at
# every configure: it follows CHUNK_STATIC_SIZES when the list changes instead
# of going stale. A value no longer in the list (a cache of an older
# configuration) is reported and replaced by the first size.
list(GET CHUNK_STATIC_SIZES 0 _chunk_first_size)
set(CHUNK_DEFAULT_SIZE "" CACHE STRING
    "Static size bound to the bare chunk_<variant> targets (empty: the first of CHUNK_STATIC_SIZES)")
if (CHUNK_DEFAULT_SIZE STREQUAL "")
  set(_chunk_default_size ${_chunk_first_size})
elseif (NOT CHUNK_DEFAULT_SIZE IN_LIST CHUNK_STATIC_SIZES)
  message(WARNING "CHUNK_DEFAULT_SIZE=${CHUNK_DEFAULT_SIZE} is not in CHUNK_STATIC_SIZES=${CHUNK_STATIC_SIZES}: "
                  "${_chunk_first_size} is used (empty it to follow the first size)")
  set(_chunk_default_size ${_chunk_first_size})
else()
  set(_chunk_default_size ${CHUNK_DEFAULT_SIZE})
endif()
# The worked-out size, for this directory and for the examples (a sibling).
set(CHUNK_DEFAULT_SIZE ${_chunk_default_size})
set(CHUNK_DEFAULT_SIZE ${_chunk_default_size} PARENT_SCOPE)
message(STATUS "CHUNK_DEFAULT_SIZE = ${CHUNK_DEFAULT_SIZE} (bare chunk_<variant> targets)")

foreach(_vname IN LISTS _chunk_variant_names)
  if (NOT TARGET ${_vname}_${CHUNK_DEFAULT_SIZE})
    message(FATAL_ERROR
        "CHUNK_DEFAULT_SIZE=${CHUNK_DEFAULT_SIZE} is not in CHUNK_STATIC_SIZES=${CHUNK_STATIC_SIZES}")
  endif()
  add_library(${_vname} INTERFACE)
  target_link_libraries(${_vname} INTERFACE ${_vname}_${CHUNK_DEFAULT_SIZE})
endforeach()

# --- Two families in one program ------------------------------------------
# examples/multi_mat keeps its field arrays in zero::Array<T> and its
# presence fraction in zero_or_value::Array<T>: one library with both defines, at the
# default static size only. The registry allows it (type_state_registry_inline.h:
# "nothing forbids a build from selecting more than one"); what the second
# define costs zero is the raw fill of its range ops (raw_fillable_v). Without
# the OMPT tool: the example carries its own (examples/multi_mat/manage_ompt.cpp).
if ("zero" IN_LIST CHUNK_VARIANTS AND "zero_or_value" IN_LIST CHUNK_VARIANTS)
  chunk_add_variant(chunk_zero_and_zero_or_value_${CHUNK_DEFAULT_SIZE} "CHUNK_VARIANT_ZERO=1;CHUNK_VARIANT_ZERO_OR_VALUE=1" ${CHUNK_DEFAULT_SIZE} FALSE
                    NO_OMPT_TOOL)
endif()

# --- The shrink_array module ------------------------------------------
# modules/shrink_array.cppm: the external headers in the global module
# fragment, the library in the purview (chunk/internal/module_export.h). One
# BMI per variant library (it carries the variant's defines):
# chunk_<variant>_module, over chunk_<variant>. Experimental, with
# CHUNK_MODULES=ON only: the Ninja generator (module dependency scanning) and
# `import std` (its experimental gate, CMake 4.2's or 4.3's, is set before project() in
# the top CMakeLists.txt); the chunk_<variant> ones are installed (below).
if (CHUNK_MODULES)
if (CMAKE_VERSION VERSION_LESS 4.2 OR NOT CMAKE_GENERATOR MATCHES "Ninja")
  message(FATAL_ERROR "shrink_array module: needs CMake >= 4.2 and a Ninja generator "
                      "(CMake ${CMAKE_VERSION}, ${CMAKE_GENERATOR})")
endif()
if (NOT "23" IN_LIST CMAKE_CXX_COMPILER_IMPORT_STD)
  message(FATAL_ERROR "shrink_array module: no `import std` for C++23 "
                      "(${CMAKE_CXX23_COMPILER_IMPORT_STD_NOT_FOUND_MESSAGE}${CMAKE_CXX_COMPILER_IMPORT_STD_ERROR_MESSAGE}); "
                      "another CMake than 4.2 and 4.3 (this is ${CMAKE_VERSION}) needs its own "
                      "-DCMAKE_EXPERIMENTAL_CXX_IMPORT_STD value, and may build the std module otherwise "
                      "(top CMakeLists.txt; a project that adds this one as a subdirectory sets it before its own project())")
endif()
# project() picked the std module of the standard library it found then:
# -stdlib=libc++ (CHUNK_USE_LIBCXX) comes after it, so it must be given at configure.
# apt.llvm.org's clang 23 finds a copy of libc++.modules.json whose relative
# paths lead nowhere (/lib/share/...): also give
# -DCMAKE_CXX_STDLIB_MODULES_JSON=/usr/lib/llvm-23/lib/libc++.modules.json.
# (CMAKE_CXX_STANDARD_LIBRARY is set at the first configure only: test the cache.)
if (CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CHUNK_USE_LIBCXX AND NOT "$CACHE{CMAKE_CXX_FLAGS}" MATCHES "-stdlib=libc\\+\\+")
  message(FATAL_ERROR "CHUNK_USE_LIBCXX: configure with -DCMAKE_CXX_FLAGS=-stdlib=libc++, "
                      "so that import std is libc++'s")
endif()
# import std's module, built from CMake's imported __CMAKE::CXX26 (here;
# __CMAKE::CXX23 for C++23) with CMAKE_CXX_FLAGS, the standard and that
# target's usage requirements only: none of the flags the module unit gets --
# the top directory's add_compile_options (-march=native), -freflection and the
# contracts' semantic (chunk_require_cxx_std), -fopenmp. GCC 16 then finds the
# glibc typedefs of the global module fragment different from those of std
# ("conflicting type for imported declaration '__mbstate_t'"), and clang
# refuses its std.pcm in an OpenMP program ("OpenMP support and version of
# OpenMP ... differs in precompiled file"). The std module gets them all, as
# usage requirements of the imported target (its importers have them anyway).
get_directory_property(_chunk_top_compile_options DIRECTORY ${PROJECT_SOURCE_DIR} COMPILE_OPTIONS)
foreach(_std_target __CMAKE::CXX23 __CMAKE::CXX26)
  if (TARGET ${_std_target})
    set_property(TARGET ${_std_target} APPEND PROPERTY INTERFACE_COMPILE_OPTIONS
                 ${_chunk_top_compile_options} ${CHUNK_REFLECTION_FLAG} ${CHUNK_CONTRACTS_FLAG})
    if (CHUNK_OPENMP AND TARGET OpenMP::OpenMP_CXX)
      set_property(TARGET ${_std_target} APPEND PROPERTY INTERFACE_LINK_LIBRARIES OpenMP::OpenMP_CXX)
    endif()
  endif()
endforeach()
# CMake 4.3 has no such imported target: it makes __cmake_cxx_std_<nn> while it
# generates, out of a project's reach, built with the CMAKE_CXX_FLAGS of the
# directory. The same flags go there; the libraries of this directory have them
# already.
if (CMAKE_VERSION VERSION_GREATER_EQUAL 4.3)
  set(_chunk_std_flags ${_chunk_top_compile_options} ${CHUNK_REFLECTION_FLAG} ${CHUNK_CONTRACTS_FLAG})
  if (CHUNK_OPENMP)
    list(APPEND _chunk_std_flags ${OpenMP_CXX_FLAGS})
  endif()
  list(JOIN _chunk_std_flags " " _chunk_std_flags)
  string(APPEND CMAKE_CXX_FLAGS " ${_chunk_std_flags}")
endif()
# chunk_add_module(<lib>): <lib>_module, the module over the variant library
# <lib> (chunk_zero_any, chunk_zero_any_256, chunk_zero_any_dyn, ...): its BMI
# carries <lib>'s defines (variant, CHUNK_SIZE / CHUNK_DYNAMIC). Every one is
# named shrink_array: a program links one of them. Once per library: a second
# call does nothing (several examples share chunk_zero_any_256_module).
function(chunk_add_module lib)
  if (TARGET ${lib}_module)
    return()
  endif()
  add_library(${lib}_module)
  target_sources(${lib}_module PUBLIC FILE_SET CXX_MODULES BASE_DIRS ${CHUNK_MODULE_DIR} FILES ${CHUNK_MODULE_DIR}/shrink_array.cppm)
  target_link_libraries(${lib}_module PUBLIC ${lib})
  # The module unit imports std (modules/shrink_array.cppm).
  set_target_properties(${lib}_module PROPERTIES CXX_MODULE_STD ON)
  target_compile_features(${lib}_module PUBLIC cxx_std_23)
  # The library's headers, read in the purview, include their external headers
  # again: <cassert> has no guard, libc++'s <stdio.h> and <stdlib.h> re-enter;
  # each was read first in the global module fragment, so nothing attaches to
  # the module (scripts/check_module_deps.py checks the fragment's list).
  if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(${lib}_module PRIVATE -Wno-include-angled-in-module-purview)
  endif()
endfunction()

# chunk_link_module(<target> <lib>): <target> imports the module over <lib>.
# The tree keeps CMP0155 OLD (cmake_minimum_required 3.20): the target's
# sources are scanned for their imports; import std needs C++23 asked as a
# feature.
function(chunk_link_module target lib)
  chunk_add_module(${lib})
  set_target_properties(${target} PROPERTIES CXX_SCAN_FOR_MODULES ON CXX_MODULE_STD ON)
  target_compile_features(${target} PRIVATE cxx_std_23)
  target_link_libraries(${target} PRIVATE ${lib}_module)
endfunction()

set(CHUNK_MODULE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/modules" CACHE INTERNAL "chunk/modules: shrink_array.cppm")
foreach(_mv IN LISTS CHUNK_VARIANTS)
  chunk_add_module(chunk_${_mv})
endforeach()
# chunk_vector (the std::vector mode, no variant) has its module too.
chunk_add_module(chunk_vector)
list(TRANSFORM CHUNK_VARIANTS APPEND "_module" OUTPUT_VARIABLE _module_targets)
list(TRANSFORM _module_targets PREPEND "chunk_")
list(APPEND _module_targets chunk_vector_module)
message(STATUS "shrink_array module: ${_module_targets} (import shrink_array;)")
endif() # CHUNK_MODULES

# chunk_use_library(<target> <lib>): what the examples written both ways do
# (examples/getting_started, bool_arrays, advisor_demo, mdspan_tiles,
# simple_array, vectorisation_demo). CHUNK_MODULES=ON: <target> imports the
# module over <lib>, its source sees SHRINK_ARRAY_IMPORT and takes its
# `import shrink_array;` branch. Otherwise it links <lib> and includes the
# headers.
function(chunk_use_library target lib)
  if (CHUNK_MODULES)
    chunk_link_module(${target} ${lib})
    target_compile_definitions(${target} PRIVATE SHRINK_ARRAY_IMPORT=1)
  else()
    target_link_libraries(${target} PRIVATE ${lib})
  endif()
endfunction()

# A REAL default library (not just an ALIAS), so the include directories reach the executables.
# Default library: no variant define, default compile-time size (static_chunk_size=64), static.
chunk_add_variant(chunk "" "" FALSE)

# --- Install: every variant library, under the chunk:: namespace ---------
# chunk::chunk_zero_any_256, chunk::chunk_zero_any_dyn, ..., the bare chunk::chunk_zero /
# chunk::chunk_zero_or_value / chunk::chunk_zero_any (default static size), chunk::chunk_vector
# (std::vector mode) and chunk::chunk. Not chunk_zero_and_zero_or_value_*: built for
# examples/multi_mat, without the OMPT tool.
include(GNUInstallDirs)
set(_chunk_install_targets chunk chunk_vector)
foreach(_vname IN LISTS _chunk_variant_names)
  foreach(_sz IN LISTS CHUNK_STATIC_SIZES)
    list(APPEND _chunk_install_targets ${_vname}_${_sz})
  endforeach()
  if (CHUNK_BUILD_DYN)
    list(APPEND _chunk_install_targets ${_vname}_dyn)
  endif()
  list(APPEND _chunk_install_targets ${_vname})
endforeach()

# The installed names in the build tree too: a project that takes this one
# through add_subdirectory() or FetchContent links chunk::chunk_zero_any, as it
# would after find_package(chunk).
foreach(_t IN LISTS _chunk_install_targets)
  if (NOT TARGET chunk::${_t})
    add_library(chunk::${_t} ALIAS ${_t})
  endif()
  # ... and under the project's name, the one of find_package(shrink_array):
  # shrink_array::zero_any_256 for chunk_zero_any_256.
  string(REGEX REPLACE "^chunk_" "" _short "${_t}")
  if (NOT TARGET shrink_array::${_short})
    add_library(shrink_array::${_short} ALIAS ${_t})
  endif()
endforeach()

# The fast_allocators version chunk-config.cmake asks for (find_dependency).
# fast_allocators/CMakeLists.txt, configured after this file, checks it against
# its own ALLOCATORS_VERSION through this global property.
set(CHUNK_FAST_ALLOCATORS_VERSION 4.0.0)
set_property(GLOBAL PROPERTY CHUNK_FAST_ALLOCATORS_VERSION ${CHUNK_FAST_ALLOCATORS_VERSION})

install(TARGETS ${_chunk_install_targets}
        EXPORT chunk-targets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        COMPONENT chunk-runtime
        NAMELINK_COMPONENT chunk-devel
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        COMPONENT chunk-devel)

if (CHUNK_MODULES)
# CHUNK_MODULES: the modules over the default variant libraries
# (shrink_array::<variant>_module, chunk::chunk_<variant>_module) and over
# chunk_vector (shrink_array::vector_module):
# shrink_array.cppm and the module initializer's archive. A consumer's build
# makes the BMI again from the installed unit, with the library's definitions
# (variant, CHUNK_SIZE), and needs import std as this build does (its CMake
# sets CMAKE_EXPERIMENTAL_CXX_IMPORT_STD before project(): docs/getting_started.md).
list(TRANSFORM CHUNK_VARIANTS APPEND "_module" OUTPUT_VARIABLE _chunk_module_install_targets)
list(TRANSFORM _chunk_module_install_targets PREPEND "chunk_")
list(APPEND _chunk_module_install_targets chunk_vector_module)
install(TARGETS ${_chunk_module_install_targets}
        EXPORT chunk-targets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        COMPONENT chunk-devel
        FILE_SET CXX_MODULES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/chunk/modules
        COMPONENT chunk-devel)
foreach(_t IN LISTS _chunk_module_install_targets)
  if (NOT TARGET chunk::${_t})
    add_library(chunk::${_t} ALIAS ${_t})
  endif()
  string(REGEX REPLACE "^chunk_" "" _short "${_t}")
  if (NOT TARGET shrink_array::${_short})
    add_library(shrink_array::${_short} ALIAS ${_t})
  endif()
endforeach()
# shrink_array-config.cmake names them too (below).
list(APPEND _chunk_install_targets ${_chunk_module_install_targets})
endif()

# The whole public/ tree, not CHUNK_PUBLIC_HEADERS alone: the facades in that
# list include the CHUNK_INTERNAL_HEADERS (a template library ships its
# implementation headers), so an install of the 40 facades could not compile a
# single consumer. The two lists remain the statement of which headers are the
# API and which are implementation detail.
install(DIRECTORY public/chunk
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        COMPONENT chunk-devel
        FILES_MATCHING PATTERN "*.h")
install(FILES ${CHUNK_GENERATED_INCLUDE_DIR}/chunk/build_options.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/chunk
        COMPONENT chunk-devel)

# A std-alloc build installs no fast_allocators, yet chunk's headers include
# its svalloc.h, singleton.h, log_core.h, env_parse.h, fatal.h, raw_memory.h, the backend's
# pmp_*.h, and what those include in turn (append_text.h, the *_inline.h
# bodies): install those with chunk then. The list is the closure of the
# includes chunk's headers reach outside their CHUNK_OPT_FAST_ALLOC blocks;
# scripts/check_tracked.py (rule 6) recomputes it and fails when one is missing.
if (CHUNK_STD_ALLOC)
  install(FILES ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/abi_settings.h
                ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/append_text.h
                ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/env_parse.h
                ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/fatal.h
                ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/format_lib.h
                ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/log_core.h
                ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/os_diagnostics.h
                ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/os_memory.h
                ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/os_process.h
                ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/pmp_loops.h
                ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/pmp_loops_inline.h
                ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/pmp_runtime.h
                ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/pmp_std.h
                ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/pmp_std_inline.h
                ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/pmp_std_state.h
                ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/raw_memory.h
                ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/singleton.h
                ${PROJECT_SOURCE_DIR}/fast_allocators/public/fast_allocators/internal/svalloc.h
          DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/fast_allocators/internal
          COMPONENT chunk-devel)
endif()

# And the vendored third-party headers those include as "chunk/vendor/..."
# (ankerl's unordered_dense.h, skarupke's flat_hash_map.hpp): under
# include/chunk/vendor/, never at the root of include/, where they would
# overwrite, or be shadowed by, a user's own copy of the same library.
install(DIRECTORY ${PROJECT_SOURCE_DIR}/third_party/chunk/vendor
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/chunk
        COMPONENT chunk-devel
        FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp")

# The licenses: the library's, the NOTICE listing the third-party code, and
# that code's license texts (third_party/README.md). With the runtime, which
# carries code compiled from those headers.
install(FILES ${PROJECT_SOURCE_DIR}/LICENSE ${PROJECT_SOURCE_DIR}/NOTICE
        DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/chunk
        COMPONENT chunk-runtime)
install(DIRECTORY ${PROJECT_SOURCE_DIR}/third_party/licenses/
        DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/chunk/third_party
        COMPONENT chunk-runtime)

include(CMakePackageConfigHelpers)

configure_package_config_file(chunk-config.cmake.in chunk-config.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/chunk/cmake)

# 0.x (SemVer): a MINOR release may break, so only the same 0.MINOR is
# compatible; from 1.0, the same MAJOR (CHANGELOG.md, "Versioning policy").
if (PROJECT_VERSION_MAJOR EQUAL 0)
  set(_chunk_compatibility SameMinorVersion)
else()
  set(_chunk_compatibility SameMajorVersion)
endif()
write_basic_package_version_file(
        chunk-config-version.cmake
        VERSION ${CHUNK_VERSION}
        COMPATIBILITY ${_chunk_compatibility})

# In the component of the config file that includes it: a per-component install
# (cmake --install --component chunk-devel, CPack) gets both.
if (CHUNK_MODULES)
  install(EXPORT chunk-targets NAMESPACE chunk:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/chunk/cmake
          CXX_MODULES_DIRECTORY modules COMPONENT chunk-devel)
else() # CXX_MODULES_DIRECTORY is CMake 3.28's: the tree configures from 3.20
  install(EXPORT chunk-targets NAMESPACE chunk:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/chunk/cmake
          COMPONENT chunk-devel)
endif()

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/chunk-config.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/chunk-config-version.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/chunk/cmake
        COMPONENT chunk-devel
)

# The package under the project's name, find_package(shrink_array): it loads the
# chunk package above and names its targets shrink_array::<variant>[_<size>|_dyn]
# (shrink_array-config.cmake.in). Same version, same compatibility rule.
string(REPLACE ";" " " _chunk_install_targets "${_chunk_install_targets}")
set(SHRINK_ARRAY_CHUNK_CMAKE_DIR ${CMAKE_INSTALL_LIBDIR}/chunk/cmake)
# The flags the libraries give their users, which the user's import std module
# must be built with too (CHUNK_MODULES; see __CMAKE::CXX26 above).
set(SHRINK_ARRAY_STD_MODULE_FLAGS ${CHUNK_REFLECTION_FLAG} ${CHUNK_CONTRACTS_FLAG})
configure_package_config_file(shrink_array-config.cmake.in shrink_array-config.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/shrink_array
        PATH_VARS SHRINK_ARRAY_CHUNK_CMAKE_DIR)
write_basic_package_version_file(
        shrink_array-config-version.cmake
        VERSION ${CHUNK_VERSION}
        COMPATIBILITY ${_chunk_compatibility})
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/shrink_array-config.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/shrink_array-config-version.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/shrink_array
        COMPONENT chunk-devel
)
