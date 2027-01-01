/*
 * Copyright 2024-2027 CEA (www.cea.fr)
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

#include <algorithm> // std::max (get_size_max_array_omp)
#include <utility>   // std::to_underlying

#include "chunk/internal/def_force_inline.h"      // CHUNK_FORCE_INLINE (get_thr_rank_fast)
#include "chunk/config.h"                         // build_config::any_check, build_config::threaded
#include "fast_allocators/internal/pmp_loops.h"   // fast_alloc::pmp: the loops and teams re-exported below
#include "fast_allocators/internal/pmp_runtime.h" // fast_alloc::pmp: the runtime queries, FAST_ALLOC_PMP_THREADED
#include "chunk/internal/module_export.h"         // SHRINK_ARRAY_EXPORT (pmp)

/// @brief The library's threading backend (docs/threading_backends.md): loops
///        (use B), teams (use C) and runtime queries (use A), shared with the
///        allocator (pmp_loops.h, pmp_runtime.h). CHUNK_PMP_* name the
///        queries; max_threads(), team_size() and thread_rank() (chunk/threads.h) are
///        theirs for a program that imports the module (macros do not cross an import).
SHRINK_ARRAY_EXPORT namespace shrink_array::pmp
{
using ::fast_alloc::pmp::active_level;
using ::fast_alloc::pmp::backend;
using ::fast_alloc::pmp::BackendKind;
using ::fast_alloc::pmp::current_team;
using ::fast_alloc::pmp::enter_application_phase;
using ::fast_alloc::pmp::in_application_phase;
using ::fast_alloc::pmp::leave_application_phase;
using ::fast_alloc::pmp::max_threads;
using ::fast_alloc::pmp::nowait;
using ::fast_alloc::pmp::Options;
using ::fast_alloc::pmp::parallel_for;
using ::fast_alloc::pmp::parallel_for_local;
using ::fast_alloc::pmp::parallel_sum;
using ::fast_alloc::pmp::SchedKind;
using ::fast_alloc::pmp::Schedule;
using ::fast_alloc::pmp::set_team_launcher;
using ::fast_alloc::pmp::team;
using ::fast_alloc::pmp::Team;
using ::fast_alloc::pmp::team_any;
using ::fast_alloc::pmp::team_size;
using ::fast_alloc::pmp::team_sum;
using ::fast_alloc::pmp::thread_rank;
using ::fast_alloc::pmp::threaded;
using ::fast_alloc::pmp::WaitMode;

static_assert(build_config::threaded == threaded,
              "chunk: the build's threading flag (CHUNK_OPT_THREADED) and the backend pmp_runtime.h selects disagree");
} // namespace shrink_array::pmp

namespace shrink_array
{
/// @brief Thread-local cache of the calling thread's rank in the active team;
///        -1 until filled. Not used by the std backend (chunk_rank_cache()).
inline thread_local int g_fast_omp_rank = -1;

/// @brief The calling thread's rank cache: g_fast_omp_rank, or pmp::rank_cache() on
///        the std backend. Cleared when a team changes the thread's rank (std backend,
///        or the region observation: OMPT, libgomp).
[[nodiscard]] inline int& chunk_rank_cache() noexcept
{
    if constexpr (::fast_alloc::pmp::backend == ::fast_alloc::pmp::BackendKind::std_threads)
    {
        return ::fast_alloc::pmp::rank_cache();
    }
    else
    {
        return ::shrink_array::g_fast_omp_rank;
    }
}

/// @brief Schedules of a `schedule(runtime)` loop: the values of omp_sched_t, which
///        it is cast to and from (hence `int`), in a type that exists in serial too.
// NOLINTNEXTLINE(performance-enum-size)
enum class ChunkPmpSched : int
{
    sched_static  = 1,
    sched_dynamic = 2,
    sched_guided  = 3,
    sched_auto    = 4,
};

/// @brief A runtime schedule: its kind and chunk (0: the runtime's default).
struct ChunkPmpSchedule
{
    ChunkPmpSched kind  = ChunkPmpSched::sched_static; ///< Schedule kind (omp_sched_t value).
    int           chunk = 0;                           ///< Chunk size; 0 lets the runtime pick its default.
};
} // namespace shrink_array

// Threaded backends (OpenMP, std), through fast_alloc::pmp. Stays a directive: the
// serial branch below defines the same names as constants.
#if FAST_ALLOC_PMP_THREADED
    #include <atomic> // std::atomic

    #include "chunk/internal/invariant_check.h" // CHUNK_INVARIANT_FAILED
    #include "chunk/internal/env_parse.h"       // CHUNK_THREAD_CAPACITY
    #include "chunk/log.h"                      // CHUNK_LOG

namespace shrink_array
{
/// @brief Least capacity chunk_thread_capacity() returns.
inline constexpr int capacity_floor = 256;

/**
 * @brief How many thread ranks the per-thread structures are sized for.
 * @details Per-rank structures (allocators, candidate lists, deferred-op maps,
 *          writer and flush flags) are sized once; sizing by omp_get_max_threads()
 *          would let a later omp_set_num_threads() index past the end. Fixed at the
 *          first call: max(omp_get_max_threads(), omp_get_num_procs(),
 *          capacity_floor), raised by CHUNK_THREAD_CAPACITY. A rank at or past it is
 *          an invariant failure (chunk_pmp_checked_rank). OpenMP gives no real upper
 *          bound (omp_get_thread_limit() is usually INT_MAX), hence the cores, and a
 *          floor for teams larger than the cores (num_threads() clause, job granted
 *          a few cores).
 *
 *          Cost of a rank of capacity: about 1 KiB per element type (measured: 2.8
 *          KiB per rank for three types, RSS, from 2 to 4096 ranks), built once; the
 *          loops that look for work stop at chunk_rank_bound, not at the capacity.
 *          Eight arrays of 32 MiB, each with its own allocator set: the same RSS
 *          from 2 to 1024.
 *
 *          Std backend: also the capacity of the rank registry the application's
 *          threads draw from (configured here, before its first use).
 */
[[nodiscard]] inline int chunk_thread_capacity() noexcept
{
    static const int capacity = []
    {
        const int cap = std::max({::fast_alloc::pmp::max_threads(), ::fast_alloc::pmp::num_procs(), capacity_floor,
                                  ::fast_alloc::pmp::requested_thread_capacity()});
        if constexpr (::fast_alloc::pmp::backend == ::fast_alloc::pmp::BackendKind::std_threads)
        {
            // false when the registry already exists (the allocator asked a rank
            // first): it was then sized by nearly the same rule, without the floor
            // (thread_rank_registry()).
            (void)::fast_alloc::pmp::configure_thread_rank_registry(cap);
        }
        return cap;
    }();
    return capacity;
}

namespace internal
{
/// One past the highest rank ever cached (chunk_pmp_checked_rank); starts at 0.
inline std::atomic<int> g_rank_high_water{0};
} // namespace internal

/**
 * @brief Validate a rank against the capacity and record it; returns it.
 * @details Called where a rank is obtained or cached, not on every access. The
 *          high-water update is a fetch_max only when the rank is a new maximum.
 */
inline int chunk_pmp_checked_rank(int rank) noexcept
{
    if (rank >= chunk_thread_capacity()) [[unlikely]]
    {
        CHUNK_INVARIANT_FAILED(
            "thread rank {} but the per-thread structures hold {}: the OpenMP team grew past the thread "
            "capacity fixed when the arrays were set up. Set OMP_NUM_THREADS (or call "
            "omp_set_num_threads) to the largest team before creating the arrays, or raise "
            "CHUNK_THREAD_CAPACITY.",
            rank, chunk_thread_capacity());
    }
    if (rank >= internal::g_rank_high_water.load(std::memory_order_relaxed))
    {
        internal::g_rank_high_water.fetch_max(rank + 1, std::memory_order_seq_cst);
    }
    return rank;
}

/**
 * @brief The rank the library indexes its per-thread structures with: the
 *        thread's rank in the one ACTIVE team.
 * @details omp_get_thread_num() is the rank in the INNERMOST team: 0 for every
 *          thread of a serialised nested region, which would share rank 0's
 *          unprotected structures. So the active team's rank comes from
 *          omp_get_ancestor_thread_num. Two ACTIVE levels are an invariant failure
 *          (ranks of inner teams collide).
 *
 *          Std backend: pmp::thread_rank(), the rank in its active team or, in none,
 *          the thread's registered rank. A full registry is an invariant failure.
 */
[[nodiscard]] inline int chunk_pmp_library_rank() noexcept
{
    namespace rt = ::fast_alloc::pmp;
    if constexpr (rt::backend == rt::BackendKind::std_threads)
    {
        if (rt::active_level() > 1) [[unlikely]]
        {
            CHUNK_INVARIANT_FAILED(
                "nested ACTIVE teams (active level {}) are not supported by the chunk arrays: per-thread "
                "ranks of different inner teams would collide. Keep max_active_levels at 1 (the default).",
                rt::active_level());
        }
        (void)chunk_thread_capacity(); // sizes the registry before its first rank
        const int rank = rt::thread_rank();
        if (rank < 0) [[unlikely]]
        {
            CHUNK_INVARIANT_FAILED(
                "std backend: no rank left for this thread -- {} threads already hold one, the capacity "
                "the per-thread structures were sized for. Raise CHUNK_THREAD_CAPACITY, or let threads "
                "that stopped using the arrays exit (or call pmp::release_registered_rank()).",
                rt::thread_rank_registry().capacity());
        }
        return rank;
    }
    const int level = rt::level();
    if (level <= 1) [[likely]]
    {
        return rt::team_rank();
    }
    if (rt::active_level() > 1) [[unlikely]]
    {
        CHUNK_INVARIANT_FAILED(
            "nested ACTIVE parallel regions (active level {}) are not supported by the chunk arrays: "
            "per-thread ranks of different inner teams would collide. Keep the inner regions "
            "serialised (OMP_MAX_ACTIVE_LEVELS=1, the default) or do not touch the arrays in them.",
            rt::active_level());
    }
    for (int l = level; l >= 1; --l)
    {
        if (rt::team_size_at(l) > 1)
        {
            return rt::ancestor_rank(l);
        }
    }
    return 0; // every level serialised: a single thread
}

/**
 * @brief Upper bound of a loop over thread ranks that looks for work
 *        (candidate lists, deferred ops, writer flags).
 * @details omp_get_max_threads(), at least one past the highest rank seen (a team
 *          that shrank left state in its upper ranks), at most the capacity. Loops
 *          that SET an entry for every rank use the capacity.
 */
[[nodiscard]] inline int chunk_rank_bound() noexcept
{
    const int seen = internal::g_rank_high_water.load(std::memory_order_seq_cst);
    return std::min(chunk_thread_capacity(), std::max(::fast_alloc::pmp::max_threads(), seen));
}
/// @brief The calling task's run-sched-var (omp_get_schedule).
[[nodiscard]] inline ChunkPmpSchedule chunk_pmp_get_schedule() noexcept
{
    const auto sched = ::fast_alloc::pmp::get_runtime_schedule();
    // As is, modifier bits included (omp_sched_monotonic), so that a get / set
    // round trip is exact.
    return {.kind = static_cast<ChunkPmpSched>(sched.kind), .chunk = sched.chunk};
}

/// @brief Set the calling task's run-sched-var (omp_set_schedule): the
///        schedule of the `schedule(runtime)` loops it then opens.
inline void chunk_pmp_set_schedule(ChunkPmpSchedule schedule) noexcept
{
    ::fast_alloc::pmp::set_runtime_schedule({.kind = std::to_underlying(schedule.kind), .chunk = schedule.chunk});
}

/// @brief The calling thread's number in its current team (omp_get_thread_num),
///        unchecked (no nesting or bound check): for diagnostics.
[[nodiscard]] inline int chunk_pmp_team_rank() noexcept
{
    return ::fast_alloc::pmp::team_rank();
}

/// @brief The team size of the next parallel regions (omp_set_num_threads).
inline void chunk_pmp_set_num_threads(int nthreads) noexcept
{
    ::fast_alloc::pmp::set_num_threads(nthreads);
}

/// @brief How many nested levels may be active (omp_set_max_active_levels).
inline void chunk_pmp_set_max_active_levels(int levels) noexcept
{
    ::fast_alloc::pmp::set_max_active_levels(levels);
}

// ── One host thread outside the regions and phases ───────────────────────────
// Outside a parallel region omp_get_thread_num() is 0 on EVERY thread, so the
// driving thread and an application std::thread both index rank 0's structures
// (allocator pools, deferred queue, candidate list), which nothing locks. Four
// std::threads writing an array in an OpenMP build: "double free or corruption"
// 5 runs in 8, a hang in 1, no message (such threads need the std backend:
// docs/api.md). Host threads may use the arrays one after the other
// (concurrent_teams_validation), not at once.
//
// Level 0 is held by the first thread that takes a rank there (at the rank cache's
// fill, never per write) until a phase boundary (begin_parallel_phase(), the phase
// end, a top-level region under OMPT) or its exit. Another thread taking a rank at
// level 0 meanwhile stops the program, in every build. Not seen: a thread whose
// cache was filled inside a region and which then writes at level 0 (the master),
// while one other thread writes at level 0 -- the second of such a pair is seen.
//
// Std backend: the same outside a phase. An application thread has a rank of its own
// there, but without begin_parallel_phase() the library takes itself for serial: a
// compression pass reads the lists of every rank, and the workers of its teams take
// ranks application threads hold. Three std::threads writing an array each gave
// wrong values without a message (zero), a segfault (the two others). A thread keeps
// its cached rank from one phase to the next, so the claim is not at the cache's fill but
// where a write takes a buffer or queues its chunk (chunk_host_write_claim()). Not seen: a
// thread that writes without begin_parallel_phase() while a phase is open.
namespace internal
{
/// The thread holding level 0 (an address of its own), or null.
inline std::atomic<const void*> g_level0_holder{nullptr};

/// An address unique to the calling thread for as long as it lives.
[[nodiscard]] inline const void* level0_thread_id() noexcept
{
    thread_local const char marker = 0;
    return &marker;
}

/// Gives level 0 back when its holder exits.
struct Level0Release
{
    Level0Release() = default;
    Level0Release(const Level0Release&) =
        delete ("one per thread: a copy would give level 0 back while its thread holds it");
    Level0Release& operator=(const Level0Release&) =
        delete ("one per thread: a copy would give level 0 back while its thread holds it");
    Level0Release(Level0Release&&) =
        delete ("one per thread: a copy would give level 0 back while its thread holds it");
    Level0Release&
    operator=(Level0Release&&) = delete ("one per thread: a copy would give level 0 back while its thread holds it");
    ~Level0Release()
    {
        const void* me = level0_thread_id();
        (void)g_level0_holder.compare_exchange_strong(me, nullptr, std::memory_order_acq_rel);
    }
};
} // namespace internal

/// @brief A phase boundary: level 0 is free for any host thread.
inline void chunk_level0_release() noexcept
{
    internal::g_level0_holder.store(nullptr, std::memory_order_release);
}

/// @brief Does another live thread hold level 0: has it taken a rank outside any region since
///        the last phase boundary? It may be writing there now (region_events.h, foreign regions).
[[nodiscard]] inline bool chunk_level0_held_by_another() noexcept
{
    const void* const cur = internal::g_level0_holder.load(std::memory_order_acquire);
    return cur != nullptr && cur != internal::level0_thread_id();
}

namespace internal
{
// ── A region that is not a phase yet (region_events.h, foreign regions) ─────
// A top-level region opened while another host thread holds level 0 may be none of
// the arrays' business: a threaded BLAS on a thread of the program's own, while the
// main thread writes outside any region. Its threads begin no phase when they start;
// the first of them that uses an array (takes its rank, or calls
// begin_parallel_phase() itself) calls this hook, which makes the region a phase.

/// What a thread of such a region calls at its first use of the arrays, or null.
/// @p begin: also begin the phase on the calling thread (false from begin_parallel_phase()).
inline thread_local void (*t_first_use)(bool begin) = nullptr;

/// @brief The calling thread uses the arrays: its region becomes a phase, once.
[[gnu::noinline, gnu::cold]] inline void first_use(bool begin)
{
    auto* const hook = t_first_use;
    t_first_use      = nullptr;
    hook(begin);
}
} // namespace internal

namespace internal
{
/// @brief The calling thread takes level 0 until a phase boundary or its exit.
/// @return false when another live thread holds it.
[[nodiscard]] inline bool level0_take() noexcept
{
    thread_local const Level0Release release; // gives level 0 back at the thread's exit
    (void)&release;
    const void* const me  = level0_thread_id();
    const void*       cur = g_level0_holder.load(std::memory_order_acquire);
    return cur == me || (cur == nullptr && g_level0_holder.compare_exchange_strong(cur, me, std::memory_order_acq_rel));
}

/// @brief chunk_host_write_claim()'s slow path: level 0 is not the calling thread's yet.
[[gnu::noinline, gnu::cold]] inline void claim_host_write() noexcept
{
    if (!level0_take())
    {
        CHUNK_INVARIANT_FAILED(
            "[PHASE PROTOCOL] two host threads use the arrays at once outside any phase: this thread writes "
            "while another live thread has written since the last phase boundary, and no phase is open. The "
            "library is serial there: its compression passes and its teams would use the structures of both. "
            "Every thread that writes calls begin_parallel_phase() before its first write, and one thread "
            "calls finalize_parallel_phase() once they have stopped (chunk/phases.h, docs/api.md). Threads "
            "that write one after the other hand over at a phase boundary: finalize_parallel_phase().");
    }
}
} // namespace internal

/// @brief Std backend: a write takes a buffer or queues its chunk. Outside any phase, the
///        calling thread must be the only one to write since the last phase boundary: stops
///        the program otherwise. Nothing with the other backends (chunk_level0_claim()).
inline void chunk_host_write_claim() noexcept
{
    if constexpr (::fast_alloc::pmp::backend == ::fast_alloc::pmp::BackendKind::std_threads)
    {
        if (!::fast_alloc::pmp::in_parallel() &&
            internal::g_level0_holder.load(std::memory_order_relaxed) != internal::level0_thread_id()) [[unlikely]]
        {
            internal::claim_host_write();
        }
    }
}

/// @brief The calling thread takes a rank outside any region: it takes level 0,
///        or stops the program if another live thread holds it (OpenMP builds).
inline void chunk_level0_claim() noexcept
{
    if constexpr (build_config::use_openmp)
    {
        if (::fast_alloc::pmp::level() != 0)
        {
            return;
        }
        if (!internal::level0_take()) [[unlikely]]
        {
            CHUNK_INVARIANT_FAILED(
                "[PHASE PROTOCOL] two host threads use the arrays at once outside any parallel region: this "
                "thread is in no OpenMP region (rank 0, as every thread outside a region is) while another "
                "thread already uses the arrays there. Out of a region the library is serial and rank 0's "
                "structures are not locked: threads of the application's own (std::thread, a thread pool) "
                "corrupt the heap. They need the std backend (CHUNK_THREADS=std, docs/api.md). Host threads "
                "that use the arrays one after the other hand over at a phase boundary: "
                "finalize_parallel_phase() or a parallel region of the previous one.");
        }
    }
}

namespace internal
{
/// @brief The library rank, nested regions and checks included: the slow path of
///        get_thr_rank_fast(), kept out of line so that the fast one inlines into every
///        element write.
/// @return chunk_pmp_library_rank().
[[gnu::noinline, gnu::cold]] inline int slow_library_rank() noexcept
{
    return ::shrink_array::chunk_pmp_library_rank();
}

/// @brief Store a rank the cache does not hold yet, checked against the capacity, and
///        claim level 0: the other slow path of get_thr_rank_fast().
/// @param cache The calling thread's chunk_rank_cache().
/// @param rank  Its rank in the active team.
[[gnu::noinline, gnu::cold]] inline void cache_new_rank(int& cache, int rank) noexcept
{
    if (t_first_use != nullptr) [[unlikely]]
    {
        first_use(true); // a region that was no phase yet: it is one from here
    }
    cache = ::shrink_array::chunk_pmp_checked_rank(rank);
    chunk_level0_claim();
}
} // namespace internal

/// @brief Rank of the calling thread in the active OpenMP team.
/// @details Read from the thread-local cache (chunk_rank_cache()), filled on first
///          use. In an OpenMP build without OMPT and without checks it is re-read on
///          every call: nothing clears the cache at every team change there (the libgomp
///          interposition does at the phases only), and a rank left from another team
///          would use another thread's per-rank structures without a lock
///          (hangs and crashes, measured). The re-read is one omp_get_thread_num() while it
///          gives the cached rank. A nested region gives another number than the rank only
///          to a thread of rank 1 or more (0, in a serialised region): its cache does not
///          match and the slow path looks at the levels. Rank 0's cache matches, rightly.
///          A check build stops on a stale cache; with OMPT and on the std backend the
///          cache is cleared when the team changes.
/// @return The rank in the active team.
CHUNK_FORCE_INLINE int get_thr_rank_fast() noexcept
{
    if constexpr (build_config::use_openmp && build_config::phases_by_call && !build_config::any_check)
    {
        int& cache = ::shrink_array::chunk_rank_cache();
        int  rank  = ::fast_alloc::pmp::team_rank();
        if (cache != rank) [[unlikely]] // first use, another team, or a nested region
        {
            rank = internal::slow_library_rank();
            if (cache != rank)
            {
                internal::cache_new_rank(cache, rank);
            }
        }
        return rank;
    }
    else
    {
        // With OMPT the value is set at the start of the region: a TLS read.
        int& cache = ::shrink_array::chunk_rank_cache();
        int  rank  = cache;

        // First use on this thread, or a cache cleared by a team change.
        if (rank == -1) [[unlikely]]
        {
            if constexpr (build_config::use_openmp)
            {
                if (internal::t_first_use != nullptr) [[unlikely]]
                {
                    internal::first_use(true); // a region that was no phase yet: it is one from here
                }
            }
            rank = cache = ::shrink_array::chunk_pmp_checked_rank(::shrink_array::chunk_pmp_library_rank());
            if constexpr (build_config::use_openmp)
            {
                chunk_level0_claim();
            }
        }
        if constexpr (build_config::any_check)
        {
            // A stale cache breaks the per-rank queues: fail in release check
            // builds too.
            if (rank != ::shrink_array::chunk_pmp_library_rank()) [[unlikely]]
            {
                CHUNK_INVARIANT_FAILED("stale thread-rank cache: {} but this thread is rank {} of the active team",
                                       rank, ::shrink_array::chunk_pmp_library_rank());
            }
        }
        return rank;
    }
}

    #ifndef CHUNK_PMP_THREAD_RANK

/// @brief Rank of the calling thread, queried from the OpenMP library and checked.
/// @return chunk_pmp_checked_rank() of chunk_pmp_library_rank().
inline int chunk_pmp_thread_rank() noexcept
{
    return ::shrink_array::chunk_pmp_checked_rank(::shrink_array::chunk_pmp_library_rank());
}

        #define CHUNK_PMP_THREAD_RANK ::shrink_array::chunk_pmp_thread_rank()

    #endif
} // namespace shrink_array

    #ifndef CHUNK_PMP_MAX_THREADS
        #define CHUNK_PMP_MAX_THREADS ::fast_alloc::pmp::max_threads()
    #endif

    /// Ranks the per-thread structures are sized for: size them, and SET an entry
    /// per rank, with this.
    #ifndef CHUNK_PMP_THREAD_CAPACITY
        #define CHUNK_PMP_THREAD_CAPACITY ::shrink_array::chunk_thread_capacity()
    #endif

    /// Bound of a loop over ranks that LOOKS for work: see chunk_rank_bound().
    #ifndef CHUNK_PMP_RANK_BOUND
        #define CHUNK_PMP_RANK_BOUND ::shrink_array::chunk_rank_bound()
    #endif

    /// Size of the team currently running (omp_get_num_threads() would break the
    /// serial build).
    #ifndef CHUNK_PMP_NUM_THREADS
        #define CHUNK_PMP_NUM_THREADS ::fast_alloc::pmp::team_size()
    #endif

    #ifndef CHUNK_PMP_IN_PARALLEL_REGION
        #define CHUNK_PMP_IN_PARALLEL_REGION ::fast_alloc::pmp::in_parallel()
    #endif

    /// Nesting level of the calling thread (omp_get_level): 0 outside any
    /// region, 1 in a region, 2 in a region nested in it (serialised or not).
    #ifndef CHUNK_PMP_LEVEL
        #define CHUNK_PMP_LEVEL ::fast_alloc::pmp::level()
    #endif

#else

namespace shrink_array
{
/// @copydoc chunk_pmp_get_schedule -- serial build: no runtime schedule.
[[nodiscard]] inline ChunkPmpSchedule chunk_pmp_get_schedule() noexcept
{
    return {};
}
/// @copydoc chunk_pmp_set_schedule -- serial build: nothing to set.
inline void chunk_pmp_set_schedule(ChunkPmpSchedule) noexcept {}
/// @copydoc chunk_pmp_team_rank -- serial build: always 0.
[[nodiscard]] inline int chunk_pmp_team_rank() noexcept
{
    return 0;
}
/// @copydoc chunk_pmp_set_num_threads -- serial build: no team to size.
inline void chunk_pmp_set_num_threads(int) noexcept {}
/// @copydoc chunk_pmp_set_max_active_levels -- serial build: no levels.
inline void chunk_pmp_set_max_active_levels(int) noexcept {}

/// @copydoc chunk_level0_release -- serial build: no host threads to tell apart.
inline void chunk_level0_release() noexcept {}

/// @copydoc chunk_level0_held_by_another -- serial build: no host threads to tell apart.
[[nodiscard]] inline bool chunk_level0_held_by_another() noexcept
{
    return false;
}

namespace internal
{
/// @brief Serial build: no region, never set.
inline constexpr void (*t_first_use)(bool begin) = nullptr;
/// @brief Serial build: never called.
inline void first_use(bool /*begin*/) noexcept {}
} // namespace internal

/// @copydoc chunk_host_write_claim -- serial build: no host threads to tell apart.
inline void chunk_host_write_claim() noexcept {}

/// @brief Serial build: the calling thread's rank, always 0.
inline int get_thr_rank_fast() noexcept
{
    return 0;
}
} // namespace shrink_array
    #ifndef CHUNK_PMP_THREAD_RANK
        #define CHUNK_PMP_THREAD_RANK 0
    #endif

    #ifndef CHUNK_PMP_MAX_THREADS
        #define CHUNK_PMP_MAX_THREADS 1
    #endif

    /// @copydoc CHUNK_PMP_THREAD_CAPACITY
    #ifndef CHUNK_PMP_THREAD_CAPACITY
        #define CHUNK_PMP_THREAD_CAPACITY 1
    #endif

    /// @copydoc CHUNK_PMP_RANK_BOUND
    #ifndef CHUNK_PMP_RANK_BOUND
        #define CHUNK_PMP_RANK_BOUND 1
    #endif

    /// @copydoc CHUNK_PMP_NUM_THREADS
    #ifndef CHUNK_PMP_NUM_THREADS
        #define CHUNK_PMP_NUM_THREADS 1
    #endif

    #ifndef CHUNK_PMP_IN_PARALLEL_REGION
        #define CHUNK_PMP_IN_PARALLEL_REGION false
    #endif

    /// @copydoc CHUNK_PMP_LEVEL
    #ifndef CHUNK_PMP_LEVEL
        #define CHUNK_PMP_LEVEL 0
    #endif

#endif

namespace shrink_array
{
/// @brief Size of a per-thread table for @p nn elements.
/// @param nn Number of elements.
/// @return nn / max_threads + max_threads inside a parallel region when nn exceeds the thread count (>1),
///         otherwise @p nn.
inline int get_size_max_array_omp(int nn)
{
    if constexpr (build_config::threaded)
    {
        const int max_thr = CHUNK_PMP_IN_PARALLEL_REGION ? CHUNK_PMP_MAX_THREADS : 1;
        if (nn > max_thr && max_thr > 1)
        {
            const int pp = (nn / std::max(1, max_thr)) + max_thr;
            return pp;
        }
    }
    return nn;
}

/// @brief Size of a per-thread table for @p nn elements, the per-thread share rounded to static blocks.
/// @param nn Number of elements.
/// @param n_static Block size the per-thread share (nn / max_threads) is rounded up past.
/// @return ((nn / max_threads) / n_static + 1) * n_static + max_threads inside a parallel region when nn
///         exceeds the thread count (>1), otherwise @p nn.
inline int get_size_max_array_omp(int nn, [[maybe_unused]] int n_static)
{
    if constexpr (build_config::threaded)
    {
        const int max_thr = CHUNK_PMP_IN_PARALLEL_REGION ? CHUNK_PMP_MAX_THREADS : 1;

        if (nn > max_thr && max_thr > 1)
        {
            int       pp              = nn / max_thr;
            const int n_static_blocks = pp / n_static;

            pp = ((n_static_blocks + 1) * n_static) + max_thr;

            return pp;
        }
    }
    return nn;
}

} // namespace shrink_array
