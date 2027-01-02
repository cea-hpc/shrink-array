# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
# ============================================================================
# Validation harnesses: exit 0 / 1 programs registered with ctest. Most of
# them share one executable per variant and geometry, validation_<variant>_
# <geometry> (see "The grouped harnesses" below); the test names are per
# harness all the same.
#
#   rechunk_validation      content invariance across rechunk_to(), and the
#                           location of the first mismatch when it fails;
#                           each case in a serial and a parallel pass, one
#                           ctest per case (--case) so `ctest -j` runs them
#                           side by side
#   dyn_geometry_validation an array reads back what was written at EVERY
#                           registered runtime chunk size -- the pairing between
#                           set_active_chunk_size (array side) and
#                           Runtime::register_chunk_size (allocator side),
#                           which fails silently when only one of the two is
#                           done. No rechunk_to on purpose: when this one fails
#                           the cause is in the geometry/allocation pairing and
#                           nowhere else.
#   compress_unqueued_validation compress() compresses the uniform chunks no write had
#                           queued, and inside a region those its thread queued.
#   compress_roundtrip_validation      every element reads back after a compression pass
#                           and a partial re-materialisation, and the library
#                           tears down cleanly -- at 1 thread and at 8, since
#                           the answer must not depend on the team.
#   pool_accounting_validation         the manager's bookkeeping follows the arrays alive:
#                           chunk count up and down, buffers parked and taken
#                           back in exact number, nothing left at an old
#                           geometry after a re-chunk, threshold back at the
#                           floor when everything is gone.
#   open_types_validation   arrays of element types the library never listed
#                           (a struct of doubles, a struct with padding, an
#                           enum class, a std::array, a 4-byte pair) round-trip
#                           through writes, a compression pass and a partial
#                           rewrite like an array of double -- the element
#                           type contract: trivially copyable, ==, T{}.
#   signed_zero_validation  -0.0 (double, float, std::complex, an aggregate
#                           with a ValueIdentity) and a NaN payload read back
#                           bit for bit through element writes, fill_range(_mt),
#                           compound operations on a zero, a -0.0 or NaN
#                           second value and compression passes: the
#                           library decides with same_value(), not ==.
#   deferred_path_validation a write parked in a rank queue (the deferred
#                           path: enqueue, replay, backlog drain, read gate, WAW
#                           guard) lands in program order with every other
#                           write and read of the element. The bench and the
#                           fuzz replays no longer reach that path (a
#                           compressor must hold the chunk at the instant of
#                           the write), so this harness switches on the
#                           forced-deferral test hook (test_hooks.h): one
#                           write in 7 per thread is deferred with no
#                           compressor in sight, and the result must still
#                           equal a std::vector's, bit for bit.
#   mark_path_validation    a chunk written back to a constant everywhere is
#                           compressed by the incremental path alone -- the
#                           write marks it, the between-region pass compresses
#                           it -- with no compress() call: what a perf build
#                           keeps. Plain-then-constant, second-constant
#                           round trips, and an array with no declared second
#                           value, compound writes that change nothing,
#                           per variant.
#   stale_proxy_validation  check builds: a write proxy used after its array
#                           rebuilt its storage (resize, reserve, clear,
#                           assign, swap, assignments, shrink_to_fit, a
#                           re-chunk) stops on an invariant failure; each case
#                           in a child, which re-runs this executable.
#   nan_check_validation    CHUNK_DO_CHECK builds (skipped elsewhere): a NaN
#                           written through any operator (=, +=, *=, /= 0)
#                           stops with a report naming its index in the
#                           array; ordinary values and infinities do not. Each
#                           case in a child, which re-runs this executable.
#   thread_growth_validation arrays created under a 2-thread team keep
#                           working when the team grows to the thread
#                           capacity afterwards (the per-rank structures are
#                           sized for it), and a team past the capacity stops
#                           with an invariant failure (the executable re-runs
#                           itself with --beyond to check it).
#   late_rank_pass_validation a compression pass that rank 0 starts before
#                           rank 1 has taken its rank (OMP_NUM_THREADS=1, a
#                           team of 2, the first region) is guarded: the write
#                           rank 1 makes during the scan is not folded away.
#                           The interleaving is forced, in a child process.
#   contract_checks_validation the misuses a check build stops: a write during
#                           Runtime::force_compression() or during a
#                           set_second_value() with a new value, two threads in
#                           finalize_parallel_phase(), import_chunk() past the
#                           last chunk or without data. One child process each.
#   membarrier_init_validation the first arrays of eight element types,
#                           built on eight threads at once, register
#                           membarrier() once for the process (one body of
#                           dekker::register_membarrier, whatever the number
#                           of policies), counted by dekker::registrations.
#   choice_guard_validation the guard of dekker::choose_next_phase_protocol():
#                           calls in turn run on, two at once stop (in a
#                           child). Check builds with the asymmetric
#                           handshake; zero only.
#   phase_protocol_validation the guard of the phase protocol
#                           (chunk/internal/phase_guard.h), team size
#                           changing between regions, deferrals forced: a
#                           forgotten finalize stops at the next begin (every
#                           build), a forgotten begin at the first deferred
#                           write and release_chunk_pools() in a region (check
#                           builds); the correct uses -- by hand,
#                           parallel_phase(), the split pair, a nested begin
#                           -- run and read back right. Each case in a child.
#   explicit_compression_validation builds with CHUNK_PHASES=between: bare
#                           parallel regions, no phase call, the team changing;
#                           values right, nothing compressed before
#                           compress_all() / compress(), every uniform chunk
#                           after; `auto`: folded at the regions' ends, without a
#                           call. Skipped (77) elsewhere.
#   automatic_phases_validation embedded compression, bare regions of every form,
#                           each kind of barrier: the other ranks' writes read
#                           back right after it. The builds that make the phase
#                           calls themselves (OMPT, CHUNK_PHASES=auto);
#                           skipped (77) elsewhere.
#   region_storage_validation an array created, grown (with and without a
#                           value), shrunk and regrown by ONE thread inside a
#                           parallel region (`omp single`, `omp masked`)
#                           reads back what std::vector would, and counts its
#                           written chunks right (an orphaned `omp for` in the
#                           storage paths would hang there).
#                           And the whole team at once: each thread builds,
#                           fills and destroys work arrays of its own while
#                           the team writes a shared one (the cold-path lock).
#                           A shared array destroyed under `omp single`; a write
#                           during such a teardown stops a check build.
#   bulk_write_team_validation the whole-array writes that take a team of
#                           their own outside a region (copy construction and
#                           assignment, assign, resize(n, val), a shrinking
#                           resize's release, a growing resize's copy of a long
#                           chunk list) and zero_any's operator== equal a
#                           std::vector's, with the phase bracketed; inside a
#                           region they stay on the calling thread.
#   differential_validation random sequences of container operations on an
#                           array and on a std::vector, the two read back
#                           in full after every operation (40 seeds of 120
#                           operations; double, int, bool, short, complex,
#                           two classes): writes, compound
#                           operations, sizes, swap, copies and moves,
#                           compression, range operations, alloc_chunk,
#                           export / import, parallel phases, rechunk_to at
#                           dyn. A difference prints the seed and the last
#                           operations.
#   exceptions_validation   at(), front(), back() and a negative size: the
#                           documented exception, the array unchanged.
#   overaligned_validation  element types aligned on 32, 64 and 128 bytes: the
#                           address of every buffer and the values.
#   transform_ranges_validation transform_ranges_mt(), dst[i] = op(a[i], b[i],
#                           ...) by chunks: sources on a pattern by whole
#                           chunks (T{}, a constant, data) shifted from one
#                           to the next, so that a target chunk meets every
#                           combination; from a team, on slices cut inside
#                           chunks. Two chunked sources, onto a new target
#                           and onto data; the chunks whose sources both
#                           read T{} stay without a buffer; three sources
#                           of two element types and a std::vector; a bool
#                           source and a std::vector target (element path);
#                           empty, clamped and one-chunk ranges; at dyn, a
#                           source of another chunk size.
#   alloc_chunk_validation  alloc_chunk() then the raw reference, operator()(i):
#                           a preallocated chunk is materialised and holds
#                           what it held (T{}, the second value it was
#                           compressed to, its elements), raw stores stay in
#                           their chunk, and survive the operator[] writes of
#                           the constant around them (serial counters); at
#                           dyn, its buffer has the array's chunk size.
#   shrink_to_fit_validation a few uniform chunks, then shrink_to_fit(): none
#                           keeps a buffer, in every build (a serial zero_any's
#                           last partial batch of candidates included); and a
#                           partial last chunk made uniform folds (its scan
#                           stops at size()), then a resize() up reads T{}.
#   chunk_exchange_validation  export_chunk() / import_chunk() and
#                           export_array() / import_array() (chunk/chunk_exchange.h):
#                           an array rebuilt from its exported states reads,
#                           exports and behaves as the source, every state of the
#                           variant, double and bool (pattern's motifs, on int:
#                           chunk_exchange_validation_pattern_<size>).
#   operators_validation    every operator of a[i] (compound, ++/--, =, unary,
#                           binary, ==, conversions, os <<) on char to
#                           complex<double>, against plain T, direct and
#                           with the deferred path forced (one executable
#                           per variant, and pattern's)
#   compound_ops_validation `*=`, `/=`, `%=` read back what std::vector would
#                           (results landing on zero included), `double /= 0.0`
#                           gives inf, set_second_value(0) declares nothing;
#                           check builds: an integer `/= 0` or `%= 0` stops
#                           the program (the executable re-runs itself with
#                           --child to check it).
#   nested_region_validation a thread that opens a nested (serialised) region
#                           keeps its own per-rank structures afterwards; two
#                           ACTIVE levels stop with an invariant failure
#                           (re-run with --nested-active).
#   fill_range_mt_zero_and_zero_or_value_validation  the range ops in a TWO-variant build
#                           (chunk_zero_and_zero_or_value): a zero::Array and a zero_or_value::Array side
#                           by side, fill_range_mt of each compressible value.
#                           The ops must dispatch on the array's type, not on
#                           the build flags -- otherwise a zero_or_value::Array
#                           filled with its second value stays materialised.
#                           The one harness that is not variant-agnostic.
#   second_value_registry_validation  zero_any's second-value registry is freed by the
#                           last array of every generation, not only the
#                           first, and overlapping arrays free nothing early.
#                           zero_any only, default static size.
#   second_value_reclaim_validation  zero_any::Array::reclaim_second_values() frees
#                           exactly the second values nothing refers to,
#                           every element still reads back, and the
#                           identifiers are reused (a run past the
#                           identifier limit reaches its end), and across a
#                           re-chunk (dyn). zero_any only, default static
#                           size and dyn.
#   compress_only_validation  zero_any::Array(n, CompressOnly{...}) compresses a
#                           chunk to a second value only if the list holds
#                           it (T{} always): short and long lists, copy,
#                           move, resize, import_array, a re-chunk (dyn).
#                           zero_any only, default static size and dyn.
#   pattern_validation      pattern::Array against std::vector (zero, uniform,
#                           shifted-motif and random chunks; copy, move,
#                           resize, assign), and the second-value registry it
#                           shares with zero_any::Array (a reclaim on either
#                           keeps what both name). Its own executable
#                           (pattern_validation_zero_any_<size>), default static
#                           size (pattern::Array is static only).
#   pool_release_validation  arrays created, written and destroyed around
#                           release_chunk_pools(), many times: every value
#                           right, and with the fast allocator the resident
#                           memory does not grow with the cycles.
#   foreign_region_validation  regions that touch no array, opened by another
#                           host thread while the main thread writes outside
#                           any region: they end no phase (no pass under the
#                           writer, every value right); a region of that thread
#                           on an array still is a phase.
#   std_thread_validation   std builds: arrays written from the application's
#                           own std::threads -- new ones every phase, then
#                           long-lived ones on a barrier -- each with a rank
#                           of the registry, begin_parallel_phase() on every
#                           writer and finalize_parallel_phase() once after
#                           the join; the array equals a std::vector after
#                           every phase, the ranks of a phase are distinct,
#                           in_parallel() is true during the phase only.
#   tbb_validation          CHUNK_WITH_TBB, std and serial builds: arrays
#                           written from a TBB program through
#                           shrink_array::tbb::parallel_for -- each
#                           partitioner, the index form, compression and
#                           deferred writes in the phase, a nested
#                           parallel_for, a body that throws, a narrower
#                           task_arena; the array equals a std::vector after
#                           every phase, every thread keeps one rank, distinct
#                           from the others', in_parallel() is true in the
#                           pieces only.
#   iterator_validation     the read-only const_iterator is random access:
#                           jumps (it + n, it[n], it2 - it1, orderings) on
#                           and around chunk boundaries, a ++/-- right after
#                           each, std::lower_bound / upper_bound /
#                           equal_range / binary_search and their ranges
#                           forms against a std::vector -- through folded
#                           chunks as well as materialised ones, and from
#                           every thread at once. At compile time: the
#                           concepts hold, the classic category is
#                           random_access (what std::lower_bound dispatches
#                           on), and std::sortable is false (no in-place
#                           sort, by construction).
#
# All sources are variant-agnostic (the array type follows the CHUNK_VARIANT_ZERO*
# macro) and depend on the library alone -- none of the shrink_bench
# bench files -- which is why they live here rather than next to the bench.
# Every test carries the `validation` label: `ctest -L validation` runs the
# lot, and that is what python/bench_and_test.py's ctest phase invokes.
# ============================================================================

# Runtime chunk size baked into the executables (-DDYN_CHUNK_SIZE). Shared
# with shrink_bench (a cache entry there); this is the same default.
set(SHRINK_BENCH_DYN_SIZE "64" CACHE STRING "Runtime chunk size for the _dyn executables.")

if (NOT DEFINED CHUNK_BUILD_DYN)
    set(CHUNK_BUILD_DYN ON)
endif()

# Finish wiring a harness target: OpenMP when on, C++20, check build.
function(validation_setup_target tgt)
    if (CHUNK_OPENMP)
        target_link_libraries(${tgt} PUBLIC OpenMP::OpenMP_CXX)
    endif ()
    chunk_require_cxx20(${tgt} PRIVATE)
    target_compile_definitions(${tgt} PRIVATE CHECK)
endfunction()

# --- The grouped harnesses: one executable per variant and geometry,
# validation_<variant>_<geometry>, a unity build. Compiled one by one, each
# harness re-instantiated the whole library for itself: 14 s apiece in a Debug
# build, against 0.4 s of link. Together they share the instantiations -- a
# pilot of six of them compiled in 13.8 s instead of 56.8 (Debug) and 28.4
# instead of 119.4 (-O2), for the same peak memory. Each harness is a
# namespace, validation::<harness>, with a run() the shared driver calls
# (validation_harness.h, validation_driver.cpp):
#
#     validation_zero_any_256 compress_roundtrip_validation [args...]
#
# The ctest names are the ones of the one-executable-per-harness layout
# (compress_roundtrip_zero_any_256_8thr, rechunk_validation_zero_dyn_mostly-constant,
# ...), so `ctest -R` and python/bench_and_test.py see no difference.
# CHUNK_VALIDATION_UNITY=OFF goes back to one executable per harness, named as
# before -- the one to debug a harness alone. CHUNK_VALIDATION_UNITY_BATCH caps
# the harnesses per unity TU (0: all of a group in one). 16 by default: with all
# of a group in one TU, the build waited for its largest (190 s), and each
# compiler took up to 5.4 GB; with 16, Turin, gcc 16.1, -j32: 194 -> 161 s wall,
# +4 % CPU, 3.9 GB peak. 8 or 4 pay only with hundreds of jobs (-j300: 134 s,
# 130 s) and cost 10 to 18 % more CPU (the shared headers compiled once more per TU).
#
# deferred_path_validation and read_reclaim_validation are grouped too: their
# test hooks (forced deferrals, read and pass delays: chunk/internal/
# test_hooks.h) are compiled into the whole tree wherever the harnesses are
# built (CHUNK_TEST_HOOKS, top-level CMakeLists), off until a harness switches
# them on in its own process -- one definition of the header-only engine for
# every harness. Not grouped: those built against another library or none
# (fill_range_mt_v1v2, bit_words, blk_allocator, slab_geometry). RECHUNK_TRACE_POOL, a trace, applies to the whole group of
# rechunk_validation.
option(CHUNK_VALIDATION_UNITY "One unity-built executable per variant and geometry for the validation harnesses" ON)
set(CHUNK_VALIDATION_UNITY_BATCH "16" CACHE STRING "Harnesses per unity translation unit (0: all of a group)")

set(_rt_variant_names   zero       zero_or_value      zero_any)
set(_rt_variant_libbase chunk_zero    chunk_zero_or_value    chunk_zero_any)
set(_rt_variant_macro   CHUNK_VARIANT_ZERO CHUNK_VARIANT_ZERO_OR_VALUE CHUNK_VARIANT_ZERO_ANY)

# Every static size built (CHUNK_STATIC_SIZES: 256;1024 by default), then dyn.
# A static size other than CHUNK_DEFAULT_SIZE gets the round-trip harnesses
# only (_rt_harnesses): what changes with the size is the chunk geometry they
# exercise, not the special cases below, which stay at the default size.
set(_rt_geometries ${CHUNK_DEFAULT_SIZE})
foreach(_sz IN LISTS CHUNK_STATIC_SIZES)
  if (NOT _sz IN_LIST _rt_geometries)
    list(APPEND _rt_geometries ${_sz})
  endif()
endforeach()
if (CHUNK_BUILD_DYN)
  list(APPEND _rt_geometries dyn)
endif()

list(LENGTH _rt_variant_names _rt_nvar)
math(EXPR _rt_nvar_last "${_rt_nvar} - 1")

# The round-trip harnesses, at 1 and 8 threads. Only those of
# _rt_dyn_harnesses are built at dyn as well: the ones with code of their own
# there (rechunk_to, set_chunk_size, a chunk_dynamic branch). The others test
# nothing geometry-specific and are built at the default static size only --
# it exists in every configuration, CHUNK_BUILD_DYN or not.
set(_rt_harnesses       compress_roundtrip_validation pool_accounting_validation open_types_validation
                        mark_path_validation fill_range_mt_validation index64_validation
                        swap_move_validation range_counters_validation thread_growth_validation
                        nested_region_validation concurrent_teams_validation foreign_threads_validation foreign_region_validation
                        raw_ref_validation iterator_validation
                        stale_proxy_validation
                        region_storage_validation compound_ops_validation bulk_write_team_validation
                        shrink_to_fit_validation chunk_exchange_validation signed_zero_validation
                        no_init_release_validation nan_check_validation alloc_chunk_validation
                        differential_validation transform_ranges_validation explicit_compression_validation
                        automatic_phases_validation compress_unqueued_validation
                        late_rank_pass_validation contract_checks_validation overaligned_validation
                        exceptions_validation pool_release_validation)
set(_rt_dyn_harnesses   pool_accounting_validation open_types_validation index64_validation stale_proxy_validation
                        alloc_chunk_validation swap_move_validation differential_validation
                        transform_ranges_validation compress_unqueued_validation overaligned_validation
                        exceptions_validation pool_release_validation)

# Compile definitions of a variant at a geometry.
function(validation_variant_defs tgt vmacro geom)
  if (geom STREQUAL "dyn")
    target_compile_definitions(${tgt} PRIVATE ${vmacro} CHUNK_DYNAMIC DYN_CHUNK_SIZE=${SHRINK_BENCH_DYN_SIZE})
  else()
    target_compile_definitions(${tgt} PRIVATE ${vmacro}) # CHUNK_SIZE comes from the lib (PUBLIC)
  endif()
endfunction()

# An executable of the shared driver and the harnesses of ARGN.
function(validation_harness_executable tgt libbase vmacro geom)
  add_executable(${tgt} validation_driver.cpp)
  set(_list "")
  foreach(_h IN LISTS ARGN)
    target_sources(${tgt} PRIVATE ${_h}.cpp)
    string(APPEND _list "VALIDATION_HARNESS(${_h})\n")
  endforeach()
  # The driver's table: rewritten only when it changes, so a re-configure does
  # not rebuild the driver.
  set(_hdr ${CMAKE_CURRENT_BINARY_DIR}/harness_lists/${tgt}.h)
  file(WRITE ${_hdr}.in "${_list}")
  configure_file(${_hdr}.in ${_hdr} COPYONLY)
  target_compile_definitions(${tgt} PRIVATE VALIDATION_HARNESS_LIST="${_hdr}")
  target_include_directories(${tgt} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(${tgt} PRIVATE ${libbase}_${geom})
  validation_variant_defs(${tgt} ${vmacro} ${geom})
  # tbb_validation: a TBB program (CHUNK_WITH_TBB); the library itself does not link TBB.
  if ("tbb_validation" IN_LIST ARGN)
    target_link_libraries(${tgt} PRIVATE TBB::tbb)
  endif()
  if (RECHUNK_TRACE_POOL AND "rechunk_validation" IN_LIST ARGN)
    target_compile_definitions(${tgt} PRIVATE RECHUNK_TRACE_POOL)
  endif()
  validation_setup_target(${tgt})
  if (CHUNK_VALIDATION_UNITY)
    set_target_properties(${tgt} PROPERTIES UNITY_BUILD ON UNITY_BUILD_BATCH_SIZE ${CHUNK_VALIDATION_UNITY_BATCH})
    if (CHUNK_HEAVY_JOB_POOL)
      set_target_properties(${tgt} PROPERTIES JOB_POOL_COMPILE ${CHUNK_HEAVY_JOB_POOL})
    endif()
  endif()
endfunction()
set_source_files_properties(validation_driver.cpp PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
# mixed_operand_compound_validation uses the operands that are not clean on
# purpose: their HPC warnings ([[deprecated]], raised in element_ref.h where a
# #pragma around the call cannot reach) would fail the -Werror builds. A source
# option also keeps the file out of the unity batches. deferred_path_validation
# too: its `long = int` cross-type case (run_cross_type_assign) takes the trap
# path on purpose, the one it checks.
set_source_files_properties(mixed_operand_compound_validation.cpp deferred_path_validation.cpp PROPERTIES
                            COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang,IntelLLVM>:-Wno-deprecated-declarations>")
# tbb_validation under ThreadSanitizer: oneTBB's partitioner templates are
# instantiated in this file, and gcc inlined a split's task construction
# (new_object<start_for>, start_for's constructor) into start_for::execute on
# AArch64. The report then names execute() alone, which tsan_tbb.supp cannot
# suppress: the body under test runs below execute() too. Not inlined, the
# construction keeps its own frames and the file's rules match them. Out of
# the unity batches as well, like the files above.
if (CHUNK_SANITIZER STREQUAL "thread")
  set_source_files_properties(tbb_validation.cpp PROPERTIES
                              COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang,IntelLLVM>:-fno-inline>")
endif()

# The `stress` tests: OFF by default; two nightly builds run them. The ordinary
# tests run at 1, 4 or 8 threads; the paths a big machine takes -- a compression
# start() giving up past its yield budget, writes deferred past the writer's wait,
# the per-rank tables beyond 64 ranks -- hardly ever run there. With
# CHUNK_VALIDATION_STRESS=ON every harness registered with thread counts gets
#   <test>_stress_<N>thr       at each N of CHUNK_VALIDATION_STRESS_THREADS (the
#                              node's core count on a big node: 72 on Grace, 288 on a GH200);
#   <test>_stress_hooks_8thr   at 8 threads, one write in 5 deferred and one start()
#                              in 3 given up (test_hooks.h, set by validation_driver.cpp).
# `ctest -L stress` runs them. See docs/contributing.md, section 2.
# No hooks run for the harnesses that check a quiescent state with deferred writes
# still queued, which a forced deferral leaves there -- export_array() (its contract:
# no deferred write pending), written_chunk_count() -- nor for those whose premise
# is a chunk compressed or folded, which a forced give-up or deferral postpones
# (they say FAIL premise, or a buffer still held, with no wrong element).
set(_validation_no_stress_hooks chunk_exchange_validation region_storage_validation bystander_validation
    zero_or_value_shared_state_validation shrink_to_fit_validation read_reclaim_validation)
# A whole-tree CHUNK_FORCE_DEFER_EVERY=N build also defers writes of the sequential code,
# which no pass ever does: outside a region nothing marks a chunk, and the end of a region
# drains the queues. The harnesses below check what such a write postpones (a count of
# buffers, a raw export, a fold by compress(), a block read with no write queued, a window
# analysed after compress()): they run
# there with the hook off, but where they set it themselves.
set(_validation_no_forced_defer chunk_exchange_validation region_storage_validation bystander_validation
    zero_or_value_shared_state_validation read_reclaim_validation compress_unqueued_validation
    alloc_chunk_validation dyn_geometry_validation pool_accounting_validation advisor_edge_validation)
# Their _stress_hooks_8thr test keeps the forced give-ups and drops the forced
# deferrals, for the same reason, as does range_counters_validation (a deferred
# write keeps the tail chunk of copy_range_mt materialised: FAIL premise, no wrong
# element). Measured on GH200: these harnesses fail with the deferrals alone and
# pass with the give-ups alone.
set(_validation_hooks_no_defer ${_validation_no_forced_defer} range_counters_validation)
option(CHUNK_VALIDATION_STRESS "Register the stress tests (label stress): many threads, forced deferrals and give-ups" OFF)
set(CHUNK_VALIDATION_STRESS_THREADS "32;64" CACHE STRING "Thread counts of the stress tests (CHUNK_VALIDATION_STRESS)")

# The case names of rechunk_validation.cpp, read from its table (`const
# std::vector<Case> cases = {`, one `{"name", ...` per case at eight spaces):
# the list --list prints, without building the harness first. Configure fails
# when the table cannot be read, rather than registering no test; editing the
# .cpp re-runs configure.
function(validation_rechunk_cases out)
  set(_src ${CMAKE_CURRENT_SOURCE_DIR}/rechunk_validation.cpp)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_src})
  file(READ ${_src} _text)
  string(FIND "${_text}" "const std::vector<Case> cases = {" _begin)
  if (_begin EQUAL -1)
    message(FATAL_ERROR "rechunk_validation.cpp: the case table `const std::vector<Case> cases = {` not found")
  endif()
  string(SUBSTRING "${_text}" ${_begin} -1 _text)
  string(FIND "${_text}" "\n    };" _end)
  string(SUBSTRING "${_text}" 0 ${_end} _text)
  string(REGEX MATCHALL "\n        {\"[a-z0-9-]+\"" _entries "${_text}")
  set(_names "")
  foreach(_e IN LISTS _entries)
    string(REGEX REPLACE "^\n        {\"([a-z0-9-]+)\"$" "\\1" _n "${_e}")
    list(APPEND _names ${_n})
  endforeach()
  if (NOT _names)
    message(FATAL_ERROR "rechunk_validation.cpp: no case read from its table")
  endif()
  set(${out} ${_names} PARENT_SCOPE)
endfunction()

# test name, executable, harness, thread counts ("" = one test, OMP_NUM_THREADS=8), args...
# A serial build takes the first count only: it has one thread whatever
# OMP_NUM_THREADS says, the others would run the same test again.
function(validation_add_test name exe harness nthreads)
  set(_no_defer "")
  if (NOT "${CHUNK_FORCE_DEFER_EVERY}" STREQUAL "0" AND harness IN_LIST _validation_no_forced_defer)
    set(_no_defer CHUNK_TEST_FORCE_DEFER_EVERY=0)
  endif()
  if (nthreads STREQUAL "")
    add_test(NAME ${name} COMMAND ${exe} ${harness} ${ARGN})
    set_property(TEST ${name} PROPERTY ENVIRONMENT OMP_NUM_THREADS=8 ${_no_defer})
    set_property(TEST ${name} PROPERTY LABELS validation)
  else()
    if (NOT CHUNK_THREADED)
      list(GET nthreads 0 nthreads)
    endif()
    foreach(_nthr IN LISTS nthreads)
      add_test(NAME ${name}_${_nthr}thr COMMAND ${exe} ${harness} ${ARGN})
      set(_env OMP_NUM_THREADS=${_nthr} ${_no_defer})
      set_property(TEST ${name}_${_nthr}thr PROPERTY ENVIRONMENT ${_env})
      set_property(TEST ${name}_${_nthr}thr PROPERTY LABELS validation)
    endforeach()
    if (CHUNK_VALIDATION_STRESS)
      set(_stress_threads ${CHUNK_VALIDATION_STRESS_THREADS})
      if (NOT CHUNK_THREADED)
        set(_stress_threads "")
      endif()
      foreach(_nthr IN LISTS _stress_threads)
        add_test(NAME ${name}_stress_${_nthr}thr COMMAND ${exe} ${harness} ${ARGN})
        set_property(TEST ${name}_stress_${_nthr}thr PROPERTY ENVIRONMENT OMP_NUM_THREADS=${_nthr} ${_no_defer})
        set_property(TEST ${name}_stress_${_nthr}thr PROPERTY LABELS stress)
        set_property(TEST ${name}_stress_${_nthr}thr PROPERTY SKIP_RETURN_CODE 77)
      endforeach()
      if (NOT harness IN_LIST _validation_no_stress_hooks)
        set(_hook_defer 5)
        if (harness IN_LIST _validation_hooks_no_defer)
          set(_hook_defer 0)
        endif()
        add_test(NAME ${name}_stress_hooks_8thr COMMAND ${exe} ${harness} ${ARGN})
        set_property(TEST ${name}_stress_hooks_8thr PROPERTY ENVIRONMENT
                     OMP_NUM_THREADS=8 CHUNK_TEST_FORCE_DEFER_EVERY=${_hook_defer} CHUNK_TEST_START_GIVEUP_EVERY=3)
        set_property(TEST ${name}_stress_hooks_8thr PROPERTY LABELS stress)
        set_property(TEST ${name}_stress_hooks_8thr PROPERTY SKIP_RETURN_CODE 77)
      endif()
    endif()
  endif()
endfunction()

foreach(_geom IN LISTS _rt_geometries)
  foreach(_vi RANGE ${_rt_nvar_last})
    list(GET _rt_variant_names   ${_vi} _vname)
    list(GET _rt_variant_libbase ${_vi} _libbase)
    list(GET _rt_variant_macro   ${_vi} _vmacro)
    if (NOT _vname IN_LIST CHUNK_VARIANTS)
      continue()
    endif()

    # The group: the round-trip harnesses, then the special cases below.
    set(_group "")
    foreach(_h IN LISTS _rt_harnesses)
      if (NOT _geom STREQUAL "dyn" OR _h IN_LIST _rt_dyn_harnesses)
        list(APPEND _group ${_h})
      endif()
    endforeach()
    set(_rt_group ${_group})
    # bits_container_validation: BitArray (zero_or_value::Array<Bit>) against
    # std::vector<bool>. zero_or_value libraries only, every geometry.
    if (_vname STREQUAL "zero_or_value")
      list(APPEND _group bits_container_validation)
    endif()
    # second_value_registry_validation: zero_any's second-value registry lifecycle.
    # zero_any only, at the default static size.
    if (_vname STREQUAL "zero_any" AND NOT _geom STREQUAL "dyn")
      list(APPEND _group second_value_registry_validation)
    endif()
    # second_value_reclaim_validation: reclaim_second_values() frees what nothing
    # refers to and the identifiers are reused. zero_any only, at the default
    # static size and at dyn (where it reclaims across a re-chunk too).
    if (_vname STREQUAL "zero_any")
      list(APPEND _group second_value_reclaim_validation)
    endif()
    # compress_only_validation: zero_any::Array(n, CompressOnly{...}) compresses a
    # chunk to a listed second value only, through copy, move, resize, import
    # and (dyn) a re-chunk. zero_any only, at the default static size and dyn.
    if (_vname STREQUAL "zero_any")
      list(APPEND _group compress_only_validation)
    endif()
    # zero_or_value_registry_growth_validation: zero_or_value's second-value registry must
    # not move the constant arrays chunks point at when a new value is
    # declared (the harness says why). zero_or_value only, default static size, at 1
    # and 4 threads.
    if (_vname STREQUAL "zero_or_value" AND NOT _geom STREQUAL "dyn")
      list(APPEND _group zero_or_value_registry_growth_validation)
    endif()
    # zero_or_value_foreign_key_validation: a chunk is only ever compressed to its own
    # array's second value (the harness says why). zero_or_value only, default static
    # size, at 8 threads; OpenMP builds only (the passes run in a region).
    if (CHUNK_OPENMP AND _vname STREQUAL "zero_or_value" AND NOT _geom STREQUAL "dyn")
      list(APPEND _group zero_or_value_foreign_key_validation)
    endif()
    # mixed_operand_compound_validation: `a[i] op= u` with an operand that is
    # not clean (a double, a long, on an int array) converts it to int first,
    # on the direct path and on the deferred one (forced by the test hook).
    # Every variant, default static size, at 1 and 8 threads.
    if (NOT _geom STREQUAL "dyn")
      list(APPEND _group mixed_operand_compound_validation)
    endif()
    # zero_or_value_shared_state_validation: a copy-assign across second values
    # and a new bool array leave the other arrays' shared state alone (the
    # harness says why). zero_or_value only, default static size, at 1 and 8
    # threads.
    if (_vname STREQUAL "zero_or_value" AND NOT _geom STREQUAL "dyn")
      list(APPEND _group zero_or_value_shared_state_validation)
    endif()
    # bystander_validation: copy/move-assign, swap, clear and shrink_to_fit of
    # one array, then writes to it, leave two bystander arrays of the type (one
    # compressed onto the shared constant block, one materialised) as they were
    # (the harness says why). Every variant, default static size, at 1 and 8
    # threads.
    if (NOT _geom STREQUAL "dyn")
      list(APPEND _group bystander_validation)
    endif()
    # array_id_reuse_validation: the per-array tables grow with the arrays alive
    # at once, not with those ever built, and an array that takes the id of a
    # destroyed one finds nothing of it. Every variant, default static size and
    # dyn (rechunk_to() builds and destroys a temporary), at 1 and 8 threads.
    list(APPEND _group array_id_reuse_validation)
    # alloc_failure_validation: resize(), rechunk_to() and the constructors when a per-chunk
    # table cannot be allocated (test_hooks.h). Every variant, default static size and dyn.
    list(APPEND _group alloc_failure_validation)
    # deferred_path_validation: every write path through the deferred queue,
    # forced by the test hook (test_hooks.h, switched on by the harness), at
    # 1 and 8 threads. Every variant and geometry: its replay path reads the
    # frozen geometry a dynamic build alone has.
    list(APPEND _group deferred_path_validation)
    # std_thread_validation: arrays driven from the application's own
    # std::threads (registered ranks, the application phase of the serial
    # contract), fresh threads every phase and long-lived ones. Std builds
    # only (an OpenMP build numbers only OpenMP's threads), every variant and
    # geometry, at 1 and 8 threads.
    if (CHUNK_THREADS_BACKEND STREQUAL "std")
      list(APPEND _group std_thread_validation)
    endif()
    # tbb_validation: arrays driven from a TBB program through
    # shrink_array::tbb::parallel_for (chunk/tbb_adaptor.h): every partitioner,
    # the index form, work in the phase, a nested parallel_for, a body that
    # throws. CHUNK_WITH_TBB builds, std and serial backends (an OpenMP build
    # refuses the adaptor), every variant and geometry, at 1 and 8 threads.
    if (CHUNK_WITH_TBB AND NOT CHUNK_THREADS_BACKEND STREQUAL "openmp")
      list(APPEND _group tbb_validation)
    endif()
    # read_reclaim_validation: a read (one element, or a block: bulk) or a
    # compound op against an in-region pass that releases the buffer, and a
    # pass that must not erase another pass's claim (the harness says why). OpenMP builds only, default static
    # size, at 8 threads (2 writers, 6 readers); 77 = skipped.
    if (CHUNK_OPENMP AND NOT _geom STREQUAL "dyn")
      list(APPEND _group read_reclaim_validation)
    endif()
    # membarrier_init_validation: the first arrays of eight element types
    # built on eight threads at once register membarrier() once for the
    # process (dekker::register_membarrier, counted by dekker::registrations).
    # Every variant, default static size; 77 = skipped (serial builds).
    if (NOT _geom STREQUAL "dyn")
      list(APPEND _group membarrier_init_validation)
    endif()
    # choice_guard_validation: two callers of dekker::choose_next_phase_protocol()
    # at once stop a check build (ChoiceGuard). Variant-agnostic: zero, default
    # static size; 77 = skipped (release, ThreadSanitizer).
    if (_vname STREQUAL "zero" AND NOT _geom STREQUAL "dyn")
      list(APPEND _group choice_guard_validation)
    endif()
    # phase_protocol_validation: the guard of the phase protocol (phase_guard.h)
    # stops a forgotten finalize / begin and lets the correct uses run, each
    # case in a child. OpenMP builds only, default static size, at 8 threads;
    # 77 = skipped (OMPT, CHUNK_PHASES=auto: the protocol is not manual there;
    # CHUNK_PHASES=between: no pass inside the regions).
    if (CHUNK_OPENMP AND NOT _geom STREQUAL "dyn")
      list(APPEND _group phase_protocol_validation)
    endif()
    # rechunk_validation (content invariance across rechunk_to(), one test per
    # case) and dyn_geometry_validation (an array reads back what was written
    # at every registered runtime chunk size): dyn only, at 8 threads.
    if (_geom STREQUAL "dyn")
      list(APPEND _group rechunk_validation dyn_geometry_validation)
    endif()
    # advisor_edge_validation: the decider's coarsening ban without a cap, the
    # advisor asked to read no chunk, zero::Chunk's copy-assignment. Dyn only
    # (the advisor and the decider serve the runtime geometry).
    if (_geom STREQUAL "dyn")
      list(APPEND _group advisor_edge_validation)
    endif()
    # Another static size: the round-trip harnesses alone.
    if (NOT _geom STREQUAL "dyn" AND NOT _geom STREQUAL CHUNK_DEFAULT_SIZE)
      set(_group ${_rt_group})
    endif()

    if (CHUNK_VALIDATION_UNITY)
      validation_harness_executable(validation_${_vname}_${_geom} ${_libbase} ${_vmacro} ${_geom} ${_group})
    endif()
    foreach(_h IN LISTS _group)
      set(_base ${_h}_${_vname}_${_geom})
      if (CHUNK_VALIDATION_UNITY)
        set(_exe validation_${_vname}_${_geom})
      else()
        validation_harness_executable(${_base} ${_libbase} ${_vmacro} ${_geom} ${_h})
        set(_exe ${_base})
      endif()
      if (_h STREQUAL "rechunk_validation")
        # One test per case, each in its serial and parallel passes: `ctest -j`
        # spreads them over the cores. The names come from the case table of
        # rechunk_validation.cpp itself (validation_rechunk_cases), so a case
        # added there is a test here.
        validation_rechunk_cases(_cases)
        foreach(_case IN LISTS _cases)
          validation_add_test(${_base}_${_case} ${_exe} ${_h} "" --case ${_case})
        endforeach()
      elseif (_h STREQUAL "dyn_geometry_validation")
        validation_add_test(${_base} ${_exe} ${_h} "")
      elseif (_h STREQUAL "index64_validation" AND _geom STREQUAL "dyn")
        validation_add_test(${_base} ${_exe} ${_h} "1;8")
        # _np2: from 384, not a power of two -- the magic-number index split,
        # a re-chunk 384 -> 768, and past 2^31 at 768.
        validation_add_test(${_base}_np2 ${_exe} ${_h} "1;8" --size 384)
      elseif (_h STREQUAL "bits_container_validation")
        validation_add_test(bits_container_validation_${_geom} ${_exe} ${_h} "1;8")
      elseif (_h STREQUAL "zero_or_value_registry_growth_validation")
        validation_add_test(zero_or_value_registry_growth_validation ${_exe} ${_h} "1;4")
      elseif (_h STREQUAL "zero_or_value_foreign_key_validation")
        validation_add_test(zero_or_value_foreign_key_validation ${_exe} ${_h} "8")
      elseif (_h STREQUAL "tbb_validation")
        if (CHUNK_SANITIZER STREQUAL "thread")
          # ThreadSanitizer: N = 2^16 elements instead of 2^18 -- every form,
          # partitioner and phase still runs, on four times fewer elements: at
          # 2^18, zero_or_value at 8 threads went past ctest's 1500 s on a
          # two-core runner. libtbb.so is not instrumented, and its
          # partitioners' bookkeeping shows up as races (tsan_tbb.supp says
          # why and what is left visible): appended to TSAN_OPTIONS, so the
          # CI's halt_on_error stays.
          if (CMAKE_VERSION VERSION_LESS 3.22)
            message(WARNING "${_base}: tsan_tbb.supp needs CMake 3.22 (ENVIRONMENT_MODIFICATION); without it "
                            "ThreadSanitizer reports oneTBB's own races")
          endif()
          validation_add_test(${_base} ${_exe} ${_h} "1;8" 65536)
          foreach(_nthr IN LISTS CHUNK_TEST_THREADS)
            set(_t ${_base}_${_nthr}thr)
            set_property(TEST ${_t} APPEND PROPERTY ENVIRONMENT_MODIFICATION
                         "TSAN_OPTIONS=string_append: suppressions=${PROJECT_SOURCE_DIR}/tsan_tbb.supp")
            set_property(TEST ${_t} PROPERTY TIMEOUT 3000)
          endforeach()
        else()
          validation_add_test(${_base} ${_exe} ${_h} "1;8")
        endif()
      elseif (_h STREQUAL "shrink_to_fit_validation")
        validation_add_test(${_base} ${_exe} ${_h} "1;8")
        # With the end-of-phase pass off, shrink_to_fit() alone must fold every
        # rank's candidates.
        validation_add_test(${_base}_aggressive ${_exe} ${_h} "8")
        set_property(TEST ${_base}_aggressive_8thr APPEND PROPERTY ENVIRONMENT CHUNK_AGGRESSIVE_COMPRESSION=1)
      elseif (_h STREQUAL "deferred_path_validation")
        validation_add_test(${_base} ${_exe} ${_h} "1;8")
      elseif (_h MATCHES "^(foreign_threads|nan_check|stale_proxy)_validation$")
        # 77 = skipped: foreign_threads in a serial build, nan_check without
        # CHUNK_DO_CHECK, stale_proxy outside check builds.
        validation_add_test(${_base} ${_exe} ${_h} "1;8")
        set_property(TEST ${_base}_1thr PROPERTY SKIP_RETURN_CODE 77)
        if (CHUNK_THREADED)
          set_property(TEST ${_base}_8thr PROPERTY SKIP_RETURN_CODE 77)
        endif()
      elseif (_h STREQUAL "alloc_failure_validation")
        validation_add_test(${_base} ${_exe} ${_h} "")
        set_property(TEST ${_base} PROPERTY SKIP_RETURN_CODE 77)
      elseif (_h STREQUAL "contract_checks_validation")
        # One test: each misuse runs in a child with a team of its own. 77 = no check build.
        validation_add_test(${_base} ${_exe} ${_h} "")
        set_property(TEST ${_base} PROPERTY SKIP_RETURN_CODE 77)
      elseif (_h STREQUAL "late_rank_pass_validation")
        # One test: the harness runs its scenario in a child, with OMP_NUM_THREADS=1.
        # 77 = skipped outside OpenMP builds.
        validation_add_test(${_base} ${_exe} ${_h} "")
        set_property(TEST ${_base} PROPERTY SKIP_RETURN_CODE 77)
      elseif (_h STREQUAL "choice_guard_validation")
        validation_add_test(${_base} ${_exe} ${_h} "")
        set_property(TEST ${_base} PROPERTY SKIP_RETURN_CODE 77)
      elseif (_h STREQUAL "membarrier_init_validation")
        validation_add_test(${_base} ${_exe} ${_h} "")
        set_property(TEST ${_base} PROPERTY SKIP_RETURN_CODE 77)
      elseif (_h STREQUAL "phase_protocol_validation")
        validation_add_test(${_base} ${_exe} ${_h} "8")
        set_property(TEST ${_base}_8thr PROPERTY SKIP_RETURN_CODE 77)
      elseif (_h STREQUAL "explicit_compression_validation")
        validation_add_test(${_base} ${_exe} ${_h} "${CHUNK_TEST_THREADS}")
        validation_add_test(${_base}_auto ${_exe} ${_h} "8" auto)
        set_property(TEST ${_base}_auto_8thr PROPERTY SKIP_RETURN_CODE 77)
        foreach (_t IN LISTS CHUNK_TEST_THREADS)
          set_property(TEST ${_base}_${_t}thr PROPERTY SKIP_RETURN_CODE 77)
        endforeach()
      elseif (_h STREQUAL "automatic_phases_validation")
        validation_add_test(${_base} ${_exe} ${_h} "${CHUNK_TEST_THREADS}")
        foreach (_t IN LISTS CHUNK_TEST_THREADS)
          set_property(TEST ${_base}_${_t}thr PROPERTY SKIP_RETURN_CODE 77)
        endforeach()
      elseif (_h STREQUAL "read_reclaim_validation")
        validation_add_test(${_base} ${_exe} ${_h} "8")
        validation_add_test(${_base}_bulk ${_exe} ${_h} "8" bulk)
        validation_add_test(${_base}_force ${_exe} ${_h} "8" force)
        validation_add_test(${_base}_remark ${_exe} ${_h} "8" remark)
        set(_reclaim_tests ${_base}_8thr ${_base}_bulk_8thr ${_base}_force_8thr ${_base}_remark_8thr)
        # slots: threads that end give their reader slot back; variant-agnostic.
        if (_vname STREQUAL "zero")
          validation_add_test(${_base}_slots ${_exe} ${_h} "8" slots)
          list(APPEND _reclaim_tests ${_base}_slots_8thr)
        endif()
        # audit: compress() called by the whole team in a region, zero_or_value's only.
        if (_vname STREQUAL "zero_or_value")
          validation_add_test(${_base}_audit ${_exe} ${_h} "8" audit)
          list(APPEND _reclaim_tests ${_base}_audit_8thr)
        endif()
        # compound: op= on a chunk compressed to a second value, which zero has not.
        if (NOT _vname STREQUAL "zero")
          validation_add_test(${_base}_compound ${_exe} ${_h} "8" compound)
          list(APPEND _reclaim_tests ${_base}_compound_8thr)
        endif()
        foreach(_t IN LISTS _reclaim_tests)
          set_property(TEST ${_t} PROPERTY SKIP_RETURN_CODE 77)
          # The nightly's coverage build takes up to 2 minutes on a common
          # runner, about 3 times that on a slow one.
          set_property(TEST ${_t} PROPERTY TIMEOUT 900)
        endforeach()
      else()
        validation_add_test(${_base} ${_exe} ${_h} "1;8")
      endif()
    endforeach()
  endforeach()
endforeach()

# --- pattern_validation: pattern::Array, a member of the zero_any family,
# against std::vector, and the second-value registry it shares with
# zero_any::Array. Its own executable, outside the zero_any group: it
# instantiates pattern::Array and zero_any::Array for four element types (about
# 2 GB of compiler memory alone, at -O3 -g), which took the group's unity TU
# past 7 GB. At the default static size, and in the dynamic geometry (the
# chunk size per array, and its rechunk: docs/algo_pattern.md, section 8).
foreach(_geom ${CHUNK_DEFAULT_SIZE} dyn)
  if (TARGET chunk_zero_any_${_geom})
    set(_tgt pattern_validation_zero_any_${_geom})
    validation_harness_executable(${_tgt} chunk_zero_any CHUNK_VARIANT_ZERO_ANY ${_geom} pattern_validation)
    validation_add_test(${_tgt} ${_tgt} pattern_validation "1;8")
  endif()
endforeach()

# --- operators_validation: every operator of a[i] on every element type
# (char to complex<double>; pattern: the integers but bool), against plain T,
# directly and with the deferred path forced. Its own executables, as
# pattern_validation: nine element types instantiated per variant would weigh
# on the group's unity TU. Default static size, at 1 and 8 threads; pattern on
# the zero_any library (OPERATORS_VALIDATION_PATTERN).
# One translation unit per group of element types, not a unity one: all of
# them in one unit took 7.8 GB to compile (GCC 14, -O3), and the AArch64 CI
# runner (16 GB, two compiles at once) was stopped for want of memory.
set(_ov_parts operators_validation_small_integers.cpp operators_validation_wide_integers.cpp
              operators_validation_floating.cpp operators_validation_bool_complex.cpp)
foreach(_vi RANGE ${_rt_nvar_last})
  list(GET _rt_variant_names   ${_vi} _vname)
  list(GET _rt_variant_libbase ${_vi} _libbase)
  list(GET _rt_variant_macro   ${_vi} _vmacro)
  if (NOT TARGET ${_libbase}_${CHUNK_DEFAULT_SIZE})
    continue()
  endif()
  set(_tgt operators_validation_${_vname}_${CHUNK_DEFAULT_SIZE})
  validation_harness_executable(${_tgt} ${_libbase} ${_vmacro} ${CHUNK_DEFAULT_SIZE} operators_validation)
  target_sources(${_tgt} PRIVATE ${_ov_parts})
  set_target_properties(${_tgt} PROPERTIES UNITY_BUILD OFF)
  validation_add_test(${_tgt} ${_tgt} operators_validation "1;8")
  if (_vname STREQUAL "zero_any")
    set(_tgt operators_validation_pattern_${CHUNK_DEFAULT_SIZE})
    validation_harness_executable(${_tgt} ${_libbase} ${_vmacro} ${CHUNK_DEFAULT_SIZE} operators_validation)
    target_sources(${_tgt} PRIVATE ${_ov_parts})
    set_target_properties(${_tgt} PROPERTIES UNITY_BUILD OFF)
    target_compile_definitions(${_tgt} PRIVATE OPERATORS_VALIDATION_PATTERN)
    validation_add_test(${_tgt} ${_tgt} operators_validation "1;8")
  endif()
endforeach()

# --- chunk_exchange_validation on pattern::Array<int> (its motif state), on the
# zero_any library, as operators_validation_pattern.
if (TARGET chunk_zero_any_${CHUNK_DEFAULT_SIZE})
  set(_tgt chunk_exchange_validation_pattern_${CHUNK_DEFAULT_SIZE})
  validation_harness_executable(${_tgt} chunk_zero_any CHUNK_VARIANT_ZERO_ANY ${CHUNK_DEFAULT_SIZE}
                                chunk_exchange_validation)
  target_compile_definitions(${_tgt} PRIVATE CHUNK_EXCHANGE_PATTERN)
  validation_add_test(${_tgt} ${_tgt} chunk_exchange_validation "1;8")
endif()

# --- element_ref_validation: what operator[] accepts and refuses
# (chunk/internal/element_ref.h), in every build that has the harnesses.
#   element_ref_validation_<variant>: every std::vector-style use of a[i]
#     compiles and leaves std::vector's values (default static size).
#   element_ref_misuse_<n>: one use of a NAMED element proxy, which must not
#     compile: the test builds the object target (not part of `all`) and passes
#     when the compiler output carries ElementRef's message. One at a time:
#     they share the build tree.
foreach(_vi RANGE ${_rt_nvar_last})
  list(GET _rt_variant_names   ${_vi} _vname)
  list(GET _rt_variant_libbase ${_vi} _libbase)
  list(GET _rt_variant_macro   ${_vi} _vmacro)
  if (TARGET ${_libbase}_${CHUNK_DEFAULT_SIZE})
    set(_tgt element_ref_validation_${_vname})
    add_executable(${_tgt} element_ref_validation.cpp)
    target_link_libraries(${_tgt} PRIVATE ${_libbase}_${CHUNK_DEFAULT_SIZE})
    validation_variant_defs(${_tgt} ${_vmacro} ${CHUNK_DEFAULT_SIZE})
    validation_setup_target(${_tgt})
    add_test(NAME ${_tgt} COMMAND ${_tgt})
    set_property(TEST ${_tgt} PROPERTY LABELS validation)
  endif()
endforeach()
if (TARGET chunk_zero_any_${CHUNK_DEFAULT_SIZE})
  foreach(_case RANGE 1 8)
    set(_tgt element_ref_misuse_${_case})
    add_library(${_tgt} OBJECT EXCLUDE_FROM_ALL element_ref_validation.cpp)
    target_link_libraries(${_tgt} PRIVATE chunk_zero_any_${CHUNK_DEFAULT_SIZE})
    validation_variant_defs(${_tgt} CHUNK_VARIANT_ZERO_ANY ${CHUNK_DEFAULT_SIZE})
    target_compile_definitions(${_tgt} PRIVATE ELEMENT_REF_CASE=${_case})
    validation_setup_target(${_tgt})
    add_test(NAME ${_tgt} COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target ${_tgt})
    # LC_ALL=C: the compiler's own words in English, whatever the locale (a
    # French GCC writes "est supporté conditionnellement" for case 9).
    set_tests_properties(${_tgt} PROPERTIES PASS_REGULAR_EXPRESSION "named element proxy is used"
                                            ENVIRONMENT LC_ALL=C
                                            RESOURCE_LOCK element_ref_misuse_build LABELS validation)
  endforeach()
  # 9: std::printf("%f", a[i]) passes the proxy through `...`: GCC with
  # chunk_hardening's -Werror=conditionally-supported ("... is conditionally
  # supported"), clang by default ("cannot pass non-trivial object ... to
  # variadic function").
  if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
    set(_tgt element_ref_misuse_9)
    add_library(${_tgt} OBJECT EXCLUDE_FROM_ALL element_ref_validation.cpp)
    target_link_libraries(${_tgt} PRIVATE chunk_zero_any_${CHUNK_DEFAULT_SIZE})
    validation_variant_defs(${_tgt} CHUNK_VARIANT_ZERO_ANY ${CHUNK_DEFAULT_SIZE})
    target_compile_definitions(${_tgt} PRIVATE ELEMENT_REF_CASE=9)
    validation_setup_target(${_tgt})
    add_test(NAME ${_tgt} COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target ${_tgt})
    set_tests_properties(${_tgt} PROPERTIES
                         PASS_REGULAR_EXPRESSION "is conditionally supported|to variadic function"
                         ENVIRONMENT LC_ALL=C
                         RESOURCE_LOCK element_ref_misuse_build LABELS validation)
  endif()
endif()

# --- bit_element_misuse_<variant>: Array<Bit> of zero and zero_any must not compile (BitArray is
# zero_or_value's). As element_ref_misuse_<n>: the test builds the object target.
foreach(_vname IN ITEMS zero zero_any)
  if (TARGET chunk_${_vname}_${CHUNK_DEFAULT_SIZE})
    string(TOUPPER CHUNK_VARIANT_${_vname} _vmacro)
    set(_tgt bit_element_misuse_${_vname})
    add_library(${_tgt} OBJECT EXCLUDE_FROM_ALL bit_element_misuse.cpp)
    target_link_libraries(${_tgt} PRIVATE chunk_${_vname}_${CHUNK_DEFAULT_SIZE})
    validation_variant_defs(${_tgt} ${_vmacro} ${CHUNK_DEFAULT_SIZE})
    validation_setup_target(${_tgt})
    add_test(NAME ${_tgt} COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target ${_tgt})
    set_tests_properties(${_tgt} PROPERTIES PASS_REGULAR_EXPRESSION "Array<Bit> is not supported"
                                            RESOURCE_LOCK element_ref_misuse_build LABELS validation)
  endif()
endforeach()

# --- fill_range_mt_zero_and_zero_or_value_validation: the two-variant library (CHUNK_VARIANT_ZERO=1;CHUNK_VARIANT_ZERO_OR_VALUE=1,
# default static size, no OMPT tool -- the harness defines the switch and makes
# the phase calls, as multi_mat does), zero::Array and zero_or_value::Array in one
# program. At 1 and 8 threads like the others.
if (TARGET chunk_zero_and_zero_or_value_${CHUNK_DEFAULT_SIZE})
  set(_tgt fill_range_mt_zero_and_zero_or_value_validation)
  add_executable(${_tgt} fill_range_mt_zero_and_zero_or_value_validation.cpp)
  target_link_libraries(${_tgt} PRIVATE chunk_zero_and_zero_or_value_${CHUNK_DEFAULT_SIZE}) # CHUNK_VARIANT_ZERO, _ZERO_OR_VALUE, CHUNK_SIZE: PUBLIC
  validation_setup_target(${_tgt})
  foreach(_nthr IN LISTS CHUNK_TEST_THREADS)
    add_test(NAME ${_tgt}_${_nthr}thr COMMAND ${_tgt})
    set_property(TEST ${_tgt}_${_nthr}thr PROPERTY ENVIRONMENT OMP_NUM_THREADS=${_nthr})
    set_property(TEST ${_tgt}_${_nthr}thr PROPERTY LABELS validation)
  endforeach()
endif()

find_package(Threads REQUIRED)
# CHUNK_SANITIZER=token: -fsanitize=alloc-token rewrites every allocation into
# __alloc_token_<name>(..., token), whose definitions (alloc_token_rt.cpp) are
# compiled INTO each chunk variant archive. The executables below link none, so
# they get their own copy -- uninstrumented, or its own malloc calls would
# recurse. A no-op for every other sanitizer.
function(chunk_add_alloc_token_rt target)
  if (CHUNK_SANITIZER STREQUAL "token")
    set(_rt ${PROJECT_SOURCE_DIR}/chunk/private/alloc_token_rt.cpp)
    target_sources(${target} PRIVATE ${_rt})
    set_source_files_properties(${_rt} DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                                PROPERTIES COMPILE_OPTIONS "-fno-sanitize=alloc-token")
    target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/chunk/public # env_parse.h
                                                 ${PROJECT_SOURCE_DIR}/fast_allocators/public) # its log_core.h
  endif()
endfunction()

# A header-only harness of its own, no library and no variant: NAME.cpp built
# and run as the test NAME (label validation). INCLUDES: its include directories.
# THREADS: links Threads::Threads. OPENMP: links OpenMP when the build has it.
# PMP_STD: FAST_ALLOC_PMP_STD=1 under the std backend, the macro the chunk::
# targets carry PUBLIC (none is linked here). SKIP77: exit 77 means skipped.
function(validation_standalone name)
  cmake_parse_arguments(_v "THREADS;OPENMP;PMP_STD;SKIP77" "" "INCLUDES" ${ARGN})
  add_executable(${name} ${name}.cpp)
  chunk_add_alloc_token_rt(${name})
  target_include_directories(${name} PRIVATE ${_v_INCLUDES})
  if (_v_THREADS)
    target_link_libraries(${name} PRIVATE Threads::Threads)
  endif()
  if (_v_OPENMP AND CHUNK_OPENMP)
    target_link_libraries(${name} PRIVATE OpenMP::OpenMP_CXX)
  endif()
  if (_v_PMP_STD AND CHUNK_THREADS_BACKEND STREQUAL "std")
    target_compile_definitions(${name} PRIVATE FAST_ALLOC_PMP_STD=1)
  endif()
  chunk_require_cxx20(${name} PRIVATE)
  add_test(NAME ${name} COMMAND ${name})
  set_property(TEST ${name} PROPERTY LABELS validation)
  if (_v_SKIP77)
    set_property(TEST ${name} PROPERTY SKIP_RETURN_CODE 77)
  endif()
endfunction()

# --- bit_words_validation: the bit-packed storage kernel of BitArray
# alone (header only, no variant, no library): get/set against
# std::vector<bool>, the word scans, and concurrent writes to neighbouring
# bits of one word through the atomic read-modify-write.
# fast_allocators/public: format_lib.h, which print.h includes.
validation_standalone(bit_words_validation THREADS
                      INCLUDES ${PROJECT_SOURCE_DIR}/chunk/public
                               ${PROJECT_SOURCE_DIR}/fast_allocators/public)

# --- chunk_index_sample_validation: the chunk sample of the compression-residual
# messages (chunk_index_sample.h) alone, header only: the text, the "(+N more)",
# the cut at the stack buffer's size, a 64-bit element index.
# fast_allocators/public: append_text.h, the noexcept integer writer it uses.
validation_standalone(chunk_index_sample_validation
                      INCLUDES ${PROJECT_SOURCE_DIR}/chunk/public
                               ${PROJECT_SOURCE_DIR}/fast_allocators/public)

# --- env_parse_validation: the checked number parsing of the environment and
# the command line (env_parse.h) alone, header only: every refusal (empty,
# trailing characters, out of range, '-' for unsigned), the fallback with its
# warning (counted through logging::set_sink), env_flag. The log's headers as
# log_validation takes them.
# build_options.h asks for the library's OpenMP and backend.
validation_standalone(env_parse_validation THREADS OPENMP PMP_STD
                      INCLUDES ${PROJECT_SOURCE_DIR}/chunk/public
                               ${CHUNK_GENERATED_INCLUDE_DIR}
                               ${PROJECT_SOURCE_DIR}/fast_allocators/public)

# --- rank_registry_validation: the rank registry of the threading backend
# (fast_allocators/internal/pmp_runtime.h) alone, header only, driven from
# std::threads: dense, unique, bounded ranks, given back at thread exit and
# reused; the serial backend's queries are those of one thread. Every build,
# with OpenMP when on (the backend the build selects).
validation_standalone(rank_registry_validation THREADS OPENMP INCLUDES ${PROJECT_SOURCE_DIR}/fast_allocators/public)

# --- slab_meta_validation: the slab metadata heap (fast_allocators/internal/
# slab_meta_heap.h) alone, header only, under thread churn: a thread that
# exits leaves its chunk and its lists to the next one, so threads started one
# after the other, or in waves, map no more chunks than are alive at once.
# 77: under AddressSanitizer, where it checks nothing.
validation_standalone(slab_meta_validation THREADS SKIP77 INCLUDES ${PROJECT_SOURCE_DIR}/fast_allocators/public)

# --- log_validation: the library's log (fast_allocators/internal/log_core.h)
# alone -- CHUNK_LOG / CHUNK_LOG_FILE, the filter, a sink, the rate-limited
# macros, the cut of a long message, no allocation on the path of a message,
# whole lines from 8 threads -- and its fatal level, CHUNK_INVARIANT_FAILED
# and CHUNK_CHECK_FAILED, each case in a child (the executable re-runs
# itself with --fatal K). Header-only: no library, no variant.
# build_options.h asks for the library's OpenMP and backend.
validation_standalone(log_validation THREADS OPENMP PMP_STD
                      INCLUDES ${PROJECT_SOURCE_DIR}/chunk/public
                               ${CHUNK_GENERATED_INCLUDE_DIR}
                               ${PROJECT_SOURCE_DIR}/fast_allocators/public)
# ... and log_break_on_failure: its fatal child under gdb stops on SIGTRAP in
# the fatal path, after the report, and aborts when continued; with
# CHUNK_BREAK_ON_FAILURE=0, or under strace (a tracer, not a debugger), it
# only aborts (fast_allocators/internal/fatal.h, break_on_failure). Skipped
# (77) without gdb; the strace run, without strace.
find_program(CHUNK_GDB_PROGRAM gdb)
find_program(CHUNK_STRACE_PROGRAM strace)
set(_gdb "")
set(_strace "")
if (CHUNK_GDB_PROGRAM)
  set(_gdb "${CHUNK_GDB_PROGRAM}")
endif()
if (CHUNK_STRACE_PROGRAM)
  set(_strace "${CHUNK_STRACE_PROGRAM}")
endif()
add_test(NAME log_break_on_failure COMMAND log_validation --debugger "${_gdb}" "${_strace}")
set_property(TEST log_break_on_failure PROPERTY LABELS validation)
set_property(TEST log_break_on_failure PROPERTY SKIP_RETURN_CODE 77)

# --- team_loops_validation: pmp::Team's static loops (for_static,
# for_static_chunks and their _simd forms, fast_allocators/internal/
# pmp_loops.h) alone, on the build's backend: every iteration once, on the
# rank OpenMP gives it, the same share in two nowait loops in a row -- what
# the bench's barrier-free regions rely on. Header-only: no library, no variant.
validation_standalone(team_loops_validation THREADS OPENMP PMP_STD INCLUDES ${PROJECT_SOURCE_DIR}/fast_allocators/public)

# --- team_sync_validation: pmp::Team's synchronisation (barrier, single in
# its wait and nowait forms, singles mixed with dynamic loops, teams in a row)
# on the build's backend; under the std backend, with its spinning waits and
# again with CHUNK_PMP_SPIN_US=0 (sleep at once). `--bench [threads]` prints
# the cost of a barrier, a single and a team. Header-only, as team_loops.
validation_standalone(team_sync_validation THREADS OPENMP PMP_STD INCLUDES ${PROJECT_SOURCE_DIR}/fast_allocators/public)

# --- flat_address_set_validation: the flat set of SlabArena's live slabs
# (fast_allocators/internal/flat_address_set.h) against std::unordered_map:
# random inserts / erases / lookups, growth, erase-all-then-refill.
# `--bench [n]` times both. Header-only.
validation_standalone(flat_address_set_validation INCLUDES ${PROJECT_SOURCE_DIR}/fast_allocators/public)
if (CHUNK_THREADS_BACKEND STREQUAL "std")
  add_test(NAME team_sync_validation_nospin COMMAND team_sync_validation)
  set_tests_properties(team_sync_validation_nospin PROPERTIES LABELS validation TIMEOUT 300 ENVIRONMENT "CHUNK_PMP_SPIN_US=0")
  # A lost wake-up leaves the team asleep for ever: the time limit is the check.
  add_test(NAME team_sync_validation_storm COMMAND team_sync_validation --storm)
  set_tests_properties(team_sync_validation_storm PROPERTIES LABELS validation TIMEOUT 120 ENVIRONMENT "CHUNK_PMP_SPIN_US=0")
endif()

# --- blk_allocator_validation: fast_allocators' public size-dispatching front
# end (BlkAllocator) alone. Nothing in the library calls it, so this is what
# runs it: sizes on, between and past the buckets, many live blocks at once,
# every thread at once. Any build that has fast_allocators.
if (NOT CHUNK_STD_ALLOC)
  add_executable(blk_allocator_validation blk_allocator_validation.cpp)
  target_link_libraries(blk_allocator_validation PRIVATE fast_allocators)
  if (CHUNK_OPENMP)
    target_link_libraries(blk_allocator_validation PRIVATE OpenMP::OpenMP_CXX)
  endif ()
  chunk_add_alloc_token_rt(blk_allocator_validation)
  chunk_require_cxx20(blk_allocator_validation PRIVATE)
  # chunk/print.h (println), header-only: the include path, not the library.
  target_include_directories(blk_allocator_validation PRIVATE ${PROJECT_SOURCE_DIR}/chunk/public)
  # The 1-thread run also takes the sizes past 2 GiB and 4 GiB (BLK_HUGE):
  # address space only -- 4 KiB written at each end -- 0.2 s and under
  # 100 MB resident. Once is enough: that check runs on one thread.
  foreach(_nthr IN LISTS CHUNK_TEST_THREADS)
    add_test(NAME blk_allocator_validation_${_nthr}thr COMMAND blk_allocator_validation)
    set(_blk_env OMP_NUM_THREADS=${_nthr})
    if (_nthr EQUAL 1)
      list(APPEND _blk_env BLK_HUGE=1)
    endif ()
    set_property(TEST blk_allocator_validation_${_nthr}thr PROPERTY ENVIRONMENT ${_blk_env})
    set_property(TEST blk_allocator_validation_${_nthr}thr PROPERTY LABELS validation)
  endforeach()
endif()

# --- slab_geometry_validation: the zeroed value allocator alone (no variant).
# Every allocator of one element type must cut its slabs at one size whatever
# the element size, or slab_of() through the ambient-size allocator misses the
# block's slab after a re-chunk (see the harness). TCTypeCAllocator exists
# under OpenMP only, and fast_allocators is not built with CHUNK_STD_ALLOC.
if (CHUNK_OPENMP AND NOT CHUNK_STD_ALLOC)
  add_executable(slab_geometry_validation slab_geometry_validation.cpp)
  target_link_libraries(slab_geometry_validation PRIVATE fast_allocators OpenMP::OpenMP_CXX)
  chunk_add_alloc_token_rt(slab_geometry_validation)
  chunk_require_cxx20(slab_geometry_validation PRIVATE)
  # chunk/print.h (println), header-only: the include path, not the library.
  target_include_directories(slab_geometry_validation PRIVATE ${PROJECT_SOURCE_DIR}/chunk/public)
  add_test(NAME slab_geometry_validation COMMAND slab_geometry_validation)
  set_property(TEST slab_geometry_validation PROPERTY LABELS validation)
endif()


# --- The device validations, opt-in (the CPU builds need no GPU compiler), in
# CHUNK_DEVICE_LANGUAGE: CUDA (nvcc or clang) or HIP (hipcc or clang). Only the
# include path and the definitions of a library target, not its compile options
# (host flags such as -march would reach the device compiler).
if (CHUNK_DEVICE_CORE_CHECK)
  set(_dev_lang ${CHUNK_DEVICE_LANGUAGE})
  if (NOT _dev_lang MATCHES "^(CUDA|HIP)$")
    message(FATAL_ERROR "CHUNK_DEVICE_LANGUAGE: CUDA or HIP, not '${_dev_lang}'")
  endif()
  enable_language(${_dev_lang})
  set(_dev_targets device_arena_validation device_write_validation device_assign_validation device_api_validation
                   device_pattern_validation device_range_validation
                   device_resize_validation device_rechunk_validation
                   device_hybrid_validation device_bit_validation device_compress_only_validation)
  if (_dev_lang STREQUAL "CUDA")
    # device_core_validation: the core layer (chunk/internal/host_device.h) on the
    # device against the host; CUDA runtime calls, not ported to HIP yet.
    list(APPEND _dev_targets device_core_validation)
  endif()
  # device_arena_validation: chunk/device/arena.h under concurrent takes.
  # device_write_validation: chunk/device/block_write.h and array.h against a host mirror.
  # device_assign_validation: Writer::assign / load (docs/gpu_assign.md) against a host mirror.
  # device_api_validation: the per-variant names (zero::DeviceArray, ...) and the host API they share.
  # device_pattern_validation: the pattern variant (motif chunks, chunk/device/motif.h) on a connectivity.
  # device_range_validation: chunk/device/range_ops.h (fill_range, copy_range, ...) against a host mirror.
  # device_resize_validation: resize, reserve, clear, shrink_to_fit against a host mirror.
  # device_rechunk_validation: the dynamic chunk size (chunk/device/rechunk.h, dyn_array.h) against a host model.
  # device_hybrid_validation: one shared-memory array read and written by the GPU and host threads in turn.
  # device_bit_validation: DeviceBitArray (device::Array<Bit>, 32 elements per word) on every write path.
  # device_compress_only_validation: zero_any::DeviceArray(n, CompressOnly{...}) on every fold path.
  foreach (_t IN LISTS _dev_targets)
    add_executable(${_t} ${_t}.cu)
    set_source_files_properties(${_t}.cu PROPERTIES LANGUAGE ${_dev_lang})
    set_target_properties(${_t} PROPERTIES ${_dev_lang}_STANDARD 20 ${_dev_lang}_STANDARD_REQUIRED ON)
    # nvcc only warns (#20013) when a CHUNK_HD function calls a constexpr host function
    # (std::complex::real(), std::array::size()...): an error here, or the check proves nothing.
    target_compile_options(${_t} PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Werror=all-warnings>)
    target_include_directories(${_t} PRIVATE
            $<TARGET_PROPERTY:chunk_zero_any,INTERFACE_INCLUDE_DIRECTORIES>
            ${PROJECT_SOURCE_DIR}/fast_allocators/public)
    target_compile_definitions(${_t} PRIVATE
            $<TARGET_PROPERTY:chunk_zero_any,INTERFACE_COMPILE_DEFINITIONS>)
    add_test(NAME ${_t} COMMAND ${_t})
    set_property(TEST ${_t} PROPERTY LABELS validation)
  endforeach()
  # device_resize_validation: the AllocHook of chunk/device/backend.h (allocations made to fail).
  target_compile_definitions(device_resize_validation PRIVATE CHUNK_DEVICE_ALLOC_HOOK)

  # device_convert_validation: a host zero_any::Array <-> device::Array, in two halves:
  # the C++ one (export_array / import_array, the library) and the device one
  # (device::Array::assign / image), as a program must do it -- nvcc cannot compile the
  # host arrays' headers. Linked by the C++ linker with the GPU runtime (the library's
  # objects are not position-independent; ROCm's linker makes a PIE).
  # Both halves must see one libstdc++ (they pass std::vector between them): the HIP
  # compiler (ROCm's clang) picks a GCC installation of its own, which may be older than
  # the C++ compiler (MI300A: gcc-toolset-12 against GCC 14.1, whose libstdc++ the link
  # then missed). Configure with -DCMAKE_HIP_FLAGS=--gcc-install-dir=<the C++ compiler's>.
  set(_convert_ok TRUE)
  if (_dev_lang STREQUAL "HIP" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-libgcc-file-name
                    OUTPUT_VARIABLE _libgcc OUTPUT_STRIP_TRAILING_WHITESPACE)
    get_filename_component(_gcc_dir "${_libgcc}" DIRECTORY)
    get_filename_component(_gcc_dir "${_gcc_dir}" REALPATH)
    foreach (_d IN LISTS CMAKE_HIP_IMPLICIT_LINK_DIRECTORIES)
      get_filename_component(_rd "${_d}" REALPATH)
      if (_rd MATCHES "/lib/gcc/" AND NOT _rd STREQUAL _gcc_dir)
        set(_convert_ok FALSE)
      endif()
    endforeach()
    if (NOT _convert_ok)
      message(WARNING "device_convert_validation not built: the HIP compiler uses another GCC "
                      "(${CMAKE_HIP_IMPLICIT_LINK_DIRECTORIES}) than the C++ compiler (${_gcc_dir}). "
                      "Configure a fresh build directory with -DCMAKE_HIP_FLAGS=--gcc-install-dir=${_gcc_dir}")
    endif()
  endif()
  if (TARGET chunk_zero_any_${CHUNK_DEFAULT_SIZE} AND _convert_ok)
    add_library(device_convert_device OBJECT device_convert_device.cu)
    set_source_files_properties(device_convert_device.cu PROPERTIES LANGUAGE ${_dev_lang})
    set_target_properties(device_convert_device PROPERTIES ${_dev_lang}_STANDARD 20 ${_dev_lang}_STANDARD_REQUIRED ON
                          POSITION_INDEPENDENT_CODE ON)
    target_compile_options(device_convert_device PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Werror=all-warnings>)
    target_include_directories(device_convert_device PRIVATE
            $<TARGET_PROPERTY:chunk_zero_any,INTERFACE_INCLUDE_DIRECTORIES>
            ${PROJECT_SOURCE_DIR}/fast_allocators/public)
    add_executable(device_convert_validation device_convert_validation.cpp $<TARGET_OBJECTS:device_convert_device>)
    target_link_libraries(device_convert_validation PRIVATE chunk_zero_any_${CHUNK_DEFAULT_SIZE})
    validation_variant_defs(device_convert_validation CHUNK_VARIANT_ZERO_ANY ${CHUNK_DEFAULT_SIZE})
    validation_setup_target(device_convert_validation)
    set_target_properties(device_convert_validation PROPERTIES LINKER_LANGUAGE CXX)
    if (_dev_lang STREQUAL "CUDA")
      find_package(CUDAToolkit REQUIRED)
      target_link_libraries(device_convert_validation PRIVATE CUDA::cudart)
    else()
      find_package(hip REQUIRED)
      target_link_libraries(device_convert_validation PRIVATE hip::host)
    endif()
    add_test(NAME device_convert_validation COMMAND device_convert_validation)
    set_property(TEST device_convert_validation PROPERTY LABELS validation)
  endif()
  # device_pattern_convert_validation: a host pattern::Array<int> (on the zero_any library,
  # as chunk_exchange_validation_pattern_<size>) <-> device::Array of the pattern variant,
  # its motif chunks kept both ways; in two halves as device_convert_validation.
  if (TARGET chunk_zero_any_${CHUNK_DEFAULT_SIZE} AND _convert_ok)
    add_library(device_pattern_convert_device OBJECT device_pattern_convert_device.cu)
    set_source_files_properties(device_pattern_convert_device.cu PROPERTIES LANGUAGE ${_dev_lang})
    set_target_properties(device_pattern_convert_device PROPERTIES ${_dev_lang}_STANDARD 20
                          ${_dev_lang}_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
    target_compile_options(device_pattern_convert_device PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Werror=all-warnings>)
    target_include_directories(device_pattern_convert_device PRIVATE
            $<TARGET_PROPERTY:chunk_zero_any,INTERFACE_INCLUDE_DIRECTORIES>
            ${PROJECT_SOURCE_DIR}/fast_allocators/public)
    add_executable(device_pattern_convert_validation device_pattern_convert_validation.cpp
                   $<TARGET_OBJECTS:device_pattern_convert_device>)
    target_link_libraries(device_pattern_convert_validation PRIVATE chunk_zero_any_${CHUNK_DEFAULT_SIZE})
    validation_variant_defs(device_pattern_convert_validation CHUNK_VARIANT_ZERO_ANY ${CHUNK_DEFAULT_SIZE})
    validation_setup_target(device_pattern_convert_validation)
    set_target_properties(device_pattern_convert_validation PROPERTIES LINKER_LANGUAGE CXX)
    if (_dev_lang STREQUAL "CUDA")
      target_link_libraries(device_pattern_convert_validation PRIVATE CUDA::cudart)
    else()
      target_link_libraries(device_pattern_convert_validation PRIVATE hip::host)
    endif()
    add_test(NAME device_pattern_convert_validation COMMAND device_pattern_convert_validation)
    set_property(TEST device_pattern_convert_validation PROPERTY LABELS validation)
  endif()
  # device_bit_convert_validation: a host BitArray (zero_or_value::Array<Bit>, on the zero_or_value
  # library) <-> DeviceBitArray, a materialised chunk moved as its bytes; in two halves as
  # device_convert_validation.
  if (TARGET chunk_zero_or_value_${CHUNK_DEFAULT_SIZE} AND _convert_ok)
    add_library(device_bit_convert_device OBJECT device_bit_convert_device.cu)
    set_source_files_properties(device_bit_convert_device.cu PROPERTIES LANGUAGE ${_dev_lang})
    set_target_properties(device_bit_convert_device PROPERTIES ${_dev_lang}_STANDARD 20
                          ${_dev_lang}_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
    target_compile_options(device_bit_convert_device PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Werror=all-warnings>)
    target_include_directories(device_bit_convert_device PRIVATE
            $<TARGET_PROPERTY:chunk_zero_any,INTERFACE_INCLUDE_DIRECTORIES>
            ${PROJECT_SOURCE_DIR}/fast_allocators/public)
    add_executable(device_bit_convert_validation device_bit_convert_validation.cpp
                   $<TARGET_OBJECTS:device_bit_convert_device>)
    target_link_libraries(device_bit_convert_validation PRIVATE chunk_zero_or_value_${CHUNK_DEFAULT_SIZE})
    validation_variant_defs(device_bit_convert_validation CHUNK_VARIANT_ZERO_OR_VALUE ${CHUNK_DEFAULT_SIZE})
    validation_setup_target(device_bit_convert_validation)
    set_target_properties(device_bit_convert_validation PROPERTIES LINKER_LANGUAGE CXX)
    if (_dev_lang STREQUAL "CUDA")
      target_link_libraries(device_bit_convert_validation PRIVATE CUDA::cudart)
    else()
      target_link_libraries(device_bit_convert_validation PRIVATE hip::host)
    endif()
    add_test(NAME device_bit_convert_validation COMMAND device_bit_convert_validation)
    set_property(TEST device_bit_convert_validation PROPERTY LABELS validation)
  endif()
  # device_memory_validation_<variant>: stage 1's criterion, the same final memory as the
  # CPU variant at equal geometry -- the same writes on a host array and a device::Array of
  # the same variant, the layouts compared chunk by chunk after every compression. Two
  # executables (no library holds zero and zero_any together), one device half for both.
  if (TARGET chunk_zero_any_${CHUNK_DEFAULT_SIZE} AND TARGET chunk_zero_${CHUNK_DEFAULT_SIZE} AND _convert_ok)
    add_library(device_memory_device OBJECT device_memory_device.cu)
    set_source_files_properties(device_memory_device.cu PROPERTIES LANGUAGE ${_dev_lang})
    set_target_properties(device_memory_device PROPERTIES ${_dev_lang}_STANDARD 20 ${_dev_lang}_STANDARD_REQUIRED ON
                          POSITION_INDEPENDENT_CODE ON)
    target_compile_options(device_memory_device PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Werror=all-warnings>)
    target_include_directories(device_memory_device PRIVATE
            $<TARGET_PROPERTY:chunk_zero_any,INTERFACE_INCLUDE_DIRECTORIES>
            ${PROJECT_SOURCE_DIR}/fast_allocators/public)
    foreach (_v IN ITEMS zero_any zero)
      set(_t device_memory_validation_${_v})
      string(TOUPPER "CHUNK_VARIANT_${_v}" _vmacro)
      add_executable(${_t} device_memory_validation.cpp $<TARGET_OBJECTS:device_memory_device>)
      target_link_libraries(${_t} PRIVATE chunk_${_v}_${CHUNK_DEFAULT_SIZE})
      validation_variant_defs(${_t} ${_vmacro} ${CHUNK_DEFAULT_SIZE})
      validation_setup_target(${_t})
      set_target_properties(${_t} PROPERTIES LINKER_LANGUAGE CXX)
      if (_dev_lang STREQUAL "CUDA")
        target_link_libraries(${_t} PRIVATE CUDA::cudart)
      else()
        target_link_libraries(${_t} PRIVATE hip::host)
      endif()
      add_test(NAME ${_t} COMMAND ${_t})
      set_property(TEST ${_t} PROPERTY LABELS validation)
    endforeach()
  endif()
endif()

# shrink-build-stamp: every executable of this directory prints the build stamp
# and is built by `check` (cmake/shrink_build_stamp.cmake).
shrink_stamp_directory_targets()
