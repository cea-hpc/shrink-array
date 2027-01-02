/*
 * Copyright 2026-2027 CEA (www.cea.fr)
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

/**
 * @file region_events.h
 * @brief What the library does when a parallel region of the program begins, crosses a barrier
 *        and ends: one implementation, for the two that report these events.
 *
 * @details The events come from the OMPT callbacks (manage_ompt.cpp: Clang, oneAPI) or from
 *          libgomp's entry points (gomp_region_end.cpp: GCC). Only how a region is recognised as
 *          an outermost one belongs to them.
 */

#ifndef CHUNK_PRIVATE_REGION_EVENTS_H
#define CHUNK_PRIVATE_REGION_EVENTS_H

#include <atomic> // std::atomic, std::memory_order
#include <omp.h>  // omp_get_active_level, omp_get_level, omp_in_parallel

#include "chunk/config.h"                       // g_ompt_suspended, g_in_rechunk_rebuild
#include "chunk/internal/churn_counters.h"      // churn::note_phase_end
#include "chunk/internal/memory_budget_check.h" // internal::check_memory_budget
#include "chunk/internal/pmp_chunk.h"           // chunk_pmp_library_rank, chunk_thread_capacity, internal::t_first_use
#include "chunk/internal/type_state_registry.h" // TypeStateRegistry
#include "chunk/phases.h"                       // begin_parallel_phase, finalize_*
#if !CHUNK_OPT_STD_ALLOC
    #include "fast_allocators/internal/static_const_array.h" // SizeClassLadder::clear_free_batch
#endif

namespace shrink_array::region_events
{

/// @brief The calling thread ends a phase: the regions this opens end no phase of their own.
inline thread_local bool ending = false;

/// @brief The library's own passes suspend the observation (OMPTcc).
[[nodiscard]] inline bool suspended() noexcept
{
    return g_ompt_suspended.load(std::memory_order_relaxed) != 0;
}

/// @brief May an outermost region opened now by the calling thread be a phase?
[[nodiscard]] inline bool region_may_be_phase() noexcept
{
    return !ending && !suspended() && !g_in_rechunk_rebuild.load(std::memory_order_acquire);
}

// ── Foreign regions: an outermost region that may be none of the arrays' business ──────────
// A host thread of the program's own runs a threaded BLAS or a solver while the main thread
// writes the arrays outside any region. The end of such a region must end no phase: the phase
// end replays every rank's deferred writes, switches the handshake's shape and runs a pass
// with no writer handshake, all of it under the thread that writes. Nor must its threads begin
// one. The library cannot tell such a region from one that a thread opens on the arrays after
// the main thread has filled them (concurrent_teams_validation, A), so it waits:
//  - a region opened while ANOTHER thread holds level 0 (chunk_level0_held_by_another(): it
//    took a rank outside any region since the last phase boundary) is no phase yet. Its
//    threads begin nothing and get internal::t_first_use; the first of them that uses an
//    array -- takes its rank, or calls begin_parallel_phase() -- makes it a phase, for every
//    thread and for its end. Never used, it leaves the library as it found it.
//  - a region opened while nobody held level 0, and at whose end another thread does: that
//    thread took its rank while the region ran. The end is skipped (end_is_foreign()).
// One such region at a time (two top-level teams are refused anyway); another one opened
// meanwhile is a phase from its start, as before.
// Not seen: a thread that writes outside any region with a rank cached before the last phase
// boundary made by another thread (it holds nothing), and a region that only reads.
namespace foreign
{
inline std::atomic<bool> g_open{false}; ///< a region that is no phase yet is running
inline std::atomic<bool> g_used{false}; ///< one of its threads has used the arrays

/// @brief May the outermost region the calling thread opens now wait for its first use of the
///        arrays? True at most for one region at a time: its end calls close().
[[nodiscard]] inline bool open() noexcept
{
    if (!chunk_level0_held_by_another())
    {
        return false;
    }
    bool expected = false;
    if (!g_open.compare_exchange_strong(expected, true, std::memory_order_acq_rel))
    {
        return false;
    }
    g_used.store(false, std::memory_order_release);
    return true;
}

/// @brief A thread of the region uses the arrays. @return true for the first one.
[[nodiscard]] inline bool note_used() noexcept
{
    return !g_used.exchange(true, std::memory_order_acq_rel);
}

/// @brief The region has joined. @return whether it became a phase: its end is then a phase end.
[[nodiscard]] inline bool close() noexcept
{
    const bool used = g_used.load(std::memory_order_acquire);
    g_open.store(false, std::memory_order_release);
    return used;
}

/// @brief The end of an outermost region that was a phase from its start: is it to be skipped,
///        another thread having taken level 0 while it ran?
[[nodiscard]] inline bool end_is_foreign() noexcept
{
    return chunk_level0_held_by_another();
}
} // namespace foreign

/// @brief A thread leaves a region: its cached rank is that region's.
inline void thread_ends() noexcept
{
    g_fast_omp_rank = -1; // recomputed on the next get_thr_rank_fast()
}

/**
 * @brief A thread starts its part of a region: seeds its rank cache and arms the phase guard.
 * @return false while suspended, or if the arrays have no rank for the thread: in a second
 *         active level, or past the thread capacity. It may run code that never touches them (a
 *         threaded BLAS, a solver's inner team): seeding its rank would stop the program
 *         (chunk_pmp_library_rank, chunk_pmp_checked_rank). Its first access to an array stops
 *         it, in get_thr_rank_fast(), with the same message.
 */
inline bool thread_begins()
{
    internal::t_first_use = nullptr; // the region is a phase for this thread from here
    if (suspended() || omp_get_active_level() > 1 || chunk_pmp_library_rank() >= chunk_thread_capacity())
    {
        thread_ends();
        return false;
    }
    begin_parallel_phase();
    return true;
}

/**
 * @brief Is the barrier the calling thread meets one of the phase's?
 * @details Then finalize_barrier_phase(), if g_need_flush_deferred. Not in a nested region, whose
 *          barrier says nothing of the phase; nor for a thread the arrays have no rank for; nor
 *          during a re-chunk's rebuild (region_ends()).
 */
[[nodiscard]] inline bool barrier_of_phase() noexcept
{
    if (internal::t_first_use != nullptr) // a foreign region's thread: it has begun no phase
    {
        return false;
    }
    if (suspended() || (omp_in_parallel() && omp_get_level() > 1))
    {
        return false;
    }
    if (g_fast_omp_rank < 0 && chunk_pmp_library_rank() >= chunk_thread_capacity())
    {
        return false;
    }
    return !g_in_rechunk_rebuild.load(std::memory_order_acquire);
}

/**
 * @brief Hand the fast_allocators per-thread free batches back to the ladder.
 *
 * @details Inside a region SizeClassLadder::try_free_block parks freed blocks in a per-thread
 *          batch that is flushed only when it overflows (4 MiB or 10000 blocks): without this,
 *          up to that much per thread stays out of every free list after the region.
 *
 *          Outside any active region only (the outermost region end): the flush takes no lock,
 *          so no rank may be freeing meanwhile. A nested region's end leaves its batches to the
 *          enclosing one's.
 */
inline void flush_allocator_free_batches()
{
#if !CHUNK_OPT_STD_ALLOC
    if (!CHUNK_PMP_IN_PARALLEL_REGION)
    {
        fast_alloc::SizeClassLadder::clear_free_batch();
    }
#endif
}

/**
 * @brief An outermost region has joined its team: the end of a phase.
 * @pre Not suspended.
 *
 * Applies the deferred writes, compresses the candidates of the region, then flushes the
 * allocator's free batches -- after the pass, whose frees are batched too.
 *
 * During a re-chunk's rebuild, the free batches alone. The rebuild drives the write path inside
 * its own parallel regions: applying its deferred ops or compressing its new chunks here, half
 * written, corrupts the chunks that span several old ones. rechunk_to() flushes after the
 * refill, and the next phase end compresses the candidates it left.
 */
inline void region_ends()
{
    if (ending)
    {
        return;
    }
    if (!g_in_rechunk_rebuild.load(std::memory_order_acquire))
    {
        ending = true;
        const internal::MemoryBudgetHold budget_hold;
        // One compression phase (churn_counters.h), counted by finalize_parallel_phase() below in
        // the builds whose programs make the phase calls.
        churn::g_counted_at_region_end.store(false, std::memory_order_relaxed);
        if constexpr (!build_config::needs_explicit_phases)
        {
            churn::note_phase_end();
        }
        // Without OMPT the phase guard counts the phases in finalize_parallel_phase(): always.
        if (build_config::phases_by_call || (chunk_config::is_shrink_enabled && g_need_flush_deferred))
        {
            finalize_parallel_phase();
        }
        churn::g_counted_at_region_end.store(true, std::memory_order_relaxed);
        if constexpr (chunk_config::is_shrink_enabled)
        {
            // No `omp barrier`: the team has joined, the region's implicit barrier made its
            // writes visible. Not in aggressive mode, as in finalize_parallel_phase(): all
            // compression then happens during the regions (false without embedded compression,
            // where this pass is the only one).
            const auto& type_registry = Singleton<TypeStateRegistry>::get_ref();
            if (!chunk_config::aggressive_compression() && type_registry.has_candidates())
            {
                type_registry.run_compress_pass(true);
            }
        }
        ending = false;
        // The passes above ran in teams of the library's own, which left the calling thread the
        // rank it had in them. Dropped: its next use of an array outside a region takes level 0
        // again, which is what tells a foreign region that this thread is at work there.
        g_fast_omp_rank = -1;
    }
    flush_allocator_free_batches();
    // Here, not in the finalize_parallel_phase() above (it checks nothing while `ending`): the
    // pass may come after it. Not during a re-chunk's rebuild, where no phase ended.
    if (!g_in_rechunk_rebuild.load(std::memory_order_acquire))
    {
        internal::check_memory_budget();
    }
}

} // namespace shrink_array::region_events

#endif // CHUNK_PRIVATE_REGION_EVENTS_H
