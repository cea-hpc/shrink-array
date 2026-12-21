/*
 * Copyright 2026 CEA (www.cea.fr)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

/**
 * @file phase_hooks.h
 * @brief Parallel-phase transition hooks of the chunk library: the phase
 *        contract (docs/api.md section 6; history and rationale in
 *        docs/threading_backends.md, section 2).
 *
 * The library defers two kinds of work to well-defined points of the OpenMP
 * lifecycle rather than doing it inline at each write:
 *  - **deferred write ops**: writes issued on a compressed chunk are queued
 *    per-thread and applied later, at a point where no other thread writes;
 *  - **deferred compression**: chunks that became compressible are collected
 *    as "candidates" and compressed in bulk between phases.
 *
 * The functions below are those points. The contract, whatever runs the
 * application's threads:
 *  - a **phase** is the stretch between two serial points, during which the
 *    application's threads write the arrays concurrently;
 *  - **begin**: every thread that writes calls begin_parallel_phase() before
 *    its first write of the phase (it caches the thread's rank);
 *  - **end**: ONE thread calls finalize_parallel_phase() once every writer has
 *    stopped (the team has joined): it drains the deferred queues of every
 *    rank itself, then runs the compression pass on the library's backend. No
 *    barrier inside the application's threads -- the shape every backend
 *    supports.
 *  - Two more shapes need a team barrier in the application's region, so the
 *    OpenMP backend alone has them: the split end
 *    (finalize_parallel_phase_only_flush() by every thread inside the region,
 *    finalize_parallel_phase_after_flush() after it) and the barrier
 *    transition (finalize_barrier_phase()).
 *
 * Who calls them, selected at build time:
 *  - `CHUNK_OPT_OMPT` (an OMPT build): manage_ompt.cpp registers an OMPT
 *    tool and calls them from the runtime callbacks -- the automatic
 *    implementation of the contract for OpenMP applications; the application
 *    code has nothing to do (see `build_config::has_ompt`);
 *  - `CHUNK_OPT_AUTOMATIC_PHASES` (GCC's libgomp): gomp_region_end.cpp calls
 *    them at the regions and barriers, by interposition: the same for the
 *    application, which may still make the calls;
 *  - otherwise the application calls them explicitly around its parallel
 *    regions (see the `*_g()` wrappers of examples/shrink_bench, guarded by
 *    `build_config::needs_explicit_phases` so exactly one of the two paths is active),
 *    or lets parallel_phase() do it.
 *
 * All of them can be called unconditionally from serial or vector-mode builds.
 * They are no-ops unless `build_config::threaded &&
 * chunk_config::is_shrink_enabled` (`build_config::use_openmp` for the split
 * end and the barrier transition), with one exception: in a serial build,
 * finalize_parallel_phase() drains the zero_any family's compression backlog
 * (zero_any, pattern), which nothing else drains below the in-loop trigger --
 * a serial zero_any program calls it after the writes, as the others do.
 *
 * parallel_phase() (chunk/phases.h, over phase_detail::parallel_phase_impl()
 * at the end) places begin_parallel_phase() and finalize_parallel_phase()
 * itself: nothing left to forget. The library's own regions call
 * parallel_phase_impl(): phases.h stays a header nothing else includes,
 * so the module reads it in its purview (chunk/internal/module_export.h).
 *
 * One top-level OpenMP team at a time. The deferred-op queues are indexed
 * by the rank IN the team: two teams started concurrently by different
 * host threads would share ranks 0..n-1, hence queues, and one team's
 * phase end would replay the other's writes in the middle of its region.
 * Refused once an array exists, in every build (phase_guard::teams).
 *
 * @see type_state_registry.cpp for the definitions.
 */

#include <atomic> // std::atomic_signal_fence (parallel_phase_impl under OMPT)

#include "chunk/config.h"             // build_config::needs_explicit_phases
#include "chunk/internal/pmp_chunk.h" // pmp::team (parallel_phase_impl's region)

namespace shrink_array
{

/**
 * @brief Entry point of a parallel phase, called by **every** thread of the team.
 *
 * Caches the OpenMP rank of the calling thread into the thread-local
 * `g_fast_omp_rank`, so the per-thread deferred queues can be indexed without
 * paying an `omp_get_thread_num()` call on each write -- in a check build; an
 * OpenMP build without OMPT and without checks re-reads the rank on every use
 * (get_thr_rank_fast(): nothing would clear a stale cache there).
 *
 * @note Must run inside the parallel region, before any chunk write.
 */
extern void begin_parallel_phase();

/**
 * @brief End of a parallel phase, called from **outside** the parallel region.
 *
 * Flushes every thread's deferred write queue, resets the deferred-op pools,
 * then drains the deferred-compression backlog (skipped in aggressive mode,
 * `chunk_config::aggressive_compression()`, which compresses in-loop only).
 *
 * All-in-one; use finalize_parallel_phase_only_flush() /
 * finalize_parallel_phase_after_flush() when the flush must happen while the
 * region is still open.
 *
 * @note Called inside a parallel region (a parallel_phase() nested in a phase:
 *       a component's, a solver's), it does nothing: the enclosing phase is not
 *       over, and its own end finalizes. Under OMPT likewise, a nested region's
 *       end is not a phase boundary; only the outermost one is.
 */
extern void finalize_parallel_phase();

/**
 * @brief Compress every queued chunk of every array, from **outside** any parallel region,
 *        while no thread writes. Does nothing inside a region.
 *
 * In a build without compression inside the regions (`chunk_config::embedded_compression`
 * false), the only call a program may need: regularly, once per time step for instance, where
 * nothing compresses at the end of its regions (`chunk_config::compress_at_region_end` false);
 * otherwise only to compress at once what is still queued. The same as
 * finalize_parallel_phase(), in every build.
 */
extern void compress_all();

/**
 * @brief First half of the split phase-end, called from **inside** the parallel region.
 *
 * Meets the team on its barrier (pmp::current_team().barrier(): the `omp for`
 * loops are typically `nowait`, this guarantees every thread has finished
 * enqueueing), then each thread drains its **own** queue, by the rank that is
 * only stable while the region is open. OpenMP backend only: the barrier is
 * the application's team's.
 *
 * Must be paired with finalize_parallel_phase_after_flush(), called once the
 * region is closed.
 */
extern void finalize_parallel_phase_only_flush();

/**
 * @brief Second half of the split phase-end, called from **outside** the parallel region.
 *
 * Runs the post-flush cleanup that cannot happen inside the region: destroys
 * the buffers released by the flush, resets the deferred-op pools and drains
 * the deferred-compression backlog (again, unless
 * `chunk_config::aggressive_compression()`).
 *
 * @pre finalize_parallel_phase_only_flush() has run inside the region that
 *      just ended.
 */
extern void finalize_parallel_phase_after_flush();

/**
 * @brief Phase transition on a plain barrier, called from **inside** the parallel region.
 *
 * Only flushes the deferred write queues (per thread, in-region rank) so values
 * written before the barrier are visible after it. No pool reset, no
 * compression drain.
 *
 * @note The barrier itself is the caller's responsibility (the OMPT path gets
 *       it from the runtime's sync-region callback, the manual path emits an
 *       `omp barrier` in its wrapper).
 * @return True when at least one deferred op was applied (for the OMPT
 *         sync-region statistics; callers may ignore it).
 */
extern bool finalize_barrier_phase();

/**
 * @brief Once per process: warn if this build relies on the OMPT tool and the
 *        OpenMP runtime did not load it.
 *
 * In an OMPT build (CHUNK_OPT_OMPT) the phase boundaries run from the OMPT
 * callbacks only; if the runtime did not load the tool (OMP_TOOL=disabled,
 * another tool first in OMP_TOOL_LIBRARIES, ompt_start_tool not found) they
 * silently never happen. This forces the runtime's initialisation, then prints
 * one line to stderr if the tool is not active (aborts with CHUNK_REQUIRE_OMPT=1).
 *
 * Called by the TypeStateRegistry constructor. A no-op without the OMPT tool.
 *
 * Weak: a library built NO_OMPT_TOOL (the program ships its own tool, e.g.
 * examples/multi_mat/manage_ompt.cpp) has no definition, and the call is skipped.
 */
__attribute__((weak)) extern void check_ompt_tool_loaded();

/// @brief Once per process: warn if the end of the program's regions is not seen (another
///        object's GOMP_parallel comes first), so that only compress_all() compresses.
///        Defined and called where chunk_config::compress_at_region_end holds.
extern void check_region_end_hook();

namespace phase_detail
{
/**
 * @brief parallel_phase()'s body (chunk/phases.h), for the library's own
 *        regions: a parallel region with the phase protocol already in place:
 *        begin_parallel_phase() by every thread before @p body,
 *        finalize_parallel_phase() once the region is over.
 * @details A team of the backend (pmp::team). With OpenMP, the same as
 *          @code
 *          #pragma omp parallel num_threads(num_threads)
 *          {
 *              begin_parallel_phase();
 *              body();
 *          }
 *          finalize_parallel_phase();
 *          @endcode
 *          with both calls left out under OMPT, where the runtime makes them.
 *          The worksharing goes inside @p body: pmp::current_team().for_static()
 *          and its kin, which every backend splits. An orphaned `#pragma omp for`
 *          splits only under OpenMP: the std backend runs @p body on each rank
 *          of its team with the pragma gone, so every rank runs the whole loop.
 *          A serial build runs @p body once.
 * @param num_threads team size (the num_threads clause); 0: the runtime's.
 * @param body        what every thread of the team runs.
 */
template <typename Body>
void parallel_phase_impl(int num_threads, Body&& body)
{
    auto team_body = [&body]
    {
        if constexpr (build_config::needs_explicit_phases)
        {
            begin_parallel_phase();
        }
        else
        {
            // Under OMPT the phase ends in the region's parallel_end callback.
            // A region with no side effect -- parallel_phase([] {}), the idiom
            // that closes a phase opened by serial writes -- is DELETED by
            // LLVM's OpenMPOpt at -O2 and up (deleteParallelRegions): no
            // fork, no callback, no phase end, and the chunks those writes
            // zeroed stay materialised. The fence is a side effect the pass
            // keeps; it emits no instruction.
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        body();
    };
    // Opened inside a phase -- an enclosing active region, or the std
    // backend's application phase: that phase is not over, its own end
    // finalizes (nested_region_validation D).
    const bool nested = CHUNK_PMP_IN_PARALLEL_REGION;
    // num_threads 0 (or less): the backend's default team (OpenMP: omp_get_max_threads()).
    pmp::team(pmp::Options{.num_threads = num_threads}, [&team_body](pmp::Team& /*team*/) { team_body(); });
    if constexpr (build_config::needs_explicit_phases)
    {
        if (!nested)
        {
            finalize_parallel_phase();
        }
    }
}
} // namespace phase_detail

} // namespace shrink_array
