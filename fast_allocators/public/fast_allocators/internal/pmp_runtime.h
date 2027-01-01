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

// The runtime queries of the library's threading backend (docs/threading_backends.md,
// use A): which backend the build runs on, the calling thread's rank and team, the
// thread counts, the nesting level, the schedule of the `schedule(runtime)` loops --
// and the registry that gives a dense rank to a thread no team numbers.
//
// The one place that asks the threading runtime these questions: chunk's
// pmp_chunk.h (CHUNK_PMP_*) and fast_allocators (the size-class ladder,
// slab_arena.h) go through it. The loops and teams are in pmp_loops.h.
//
// Backends: OpenMP (the default when the build compiles with OpenMP: every
// query is the omp_* call of the same name, inlined), std (std::jthread
// workers, FAST_ALLOC_PMP_STD=1, which the targets of a CHUNK_THREADS=std
// build add: the queries read the calling thread's frames, pmp_std_state.h)
// and serial (one thread, rank 0, no region).

#include <algorithm> // std::max (the registry's default capacity), std::clamp
#include <atomic>    // std::atomic (the rank registry)
#include <memory>    // std::unique_ptr (the registry's slots)
#include <thread>    // std::thread::hardware_concurrency (the registry's default capacity)

/// 1 for the std backend (FAST_ALLOC_PMP_STD=1 on the command line, which the
/// CMake targets of a CHUNK_THREADS=std build add), 0 otherwise.
#if defined(FAST_ALLOC_PMP_STD) && FAST_ALLOC_PMP_STD
    #define FAST_ALLOC_PMP_BACKEND_STD 1
#else
    #define FAST_ALLOC_PMP_BACKEND_STD 0
#endif

#if defined(_OPENMP) && FAST_ALLOC_PMP_BACKEND_STD
    #error "FAST_ALLOC_PMP_STD=1 (the std backend) in a file compiled with OpenMP: one backend per build"
#endif

#ifdef _OPENMP
    #include <omp.h> // omp_get_thread_num, omp_get_max_threads, omp_in_parallel, omp_get_level, ...
#endif

// Every build, not the std backend's only: standard library only, its
// per-thread state made on first use. The std backend's blocks below written as
// `if constexpr` are then compiled -- and checked -- whatever the backend.
#include "fast_allocators/internal/env_parse.h"     // env_number (CHUNK_THREAD_CAPACITY)
#include "fast_allocators/internal/log_core.h"      // CHUNK_LOG
#include "fast_allocators/internal/os_process.h"    // os::ThreadExitHook (a rank given back at the thread's exit)
#include "fast_allocators/internal/pmp_std_state.h" // std_backend::tls, std_backend::settings: what the queries read

/// 1 when the build's backend runs threads (OpenMP, std), 0 for the serial
/// backend: for the declaration-level switches, where an `if constexpr` cannot
/// sit. Statements test fast_alloc::pmp::threaded instead.
#if defined(_OPENMP) || FAST_ALLOC_PMP_BACKEND_STD
    #define FAST_ALLOC_PMP_THREADED 1
#else
    #define FAST_ALLOC_PMP_THREADED 0
#endif

namespace fast_alloc::pmp
{
/// @brief The threading backends a build can run the library on.
enum class BackendKind : int
{
    serial,      ///< One thread: rank 0, no region, no team.
    openmp,      ///< OpenMP: the queries are the omp_* calls, the teams OpenMP regions.
    std_threads, ///< std::jthread workers of the library's own (pmp_std.h).
};

/// @brief The backend of this build (fixed at compile time).
inline constexpr BackendKind backend = []
{
    using enum BackendKind;
    if (FAST_ALLOC_PMP_BACKEND_STD != 0)
    {
        return std_threads;
    }
    if (FAST_ALLOC_PMP_THREADED != 0)
    {
        return openmp;
    }
    return serial;
}();

/// @brief Whether the backend runs threads: false only for the serial backend.
inline constexpr bool threaded = backend != BackendKind::serial;

// ---------------------------------------------------------------------------
// The queries. OpenMP: the omp_* call of the same meaning. Serial: one thread.
// ---------------------------------------------------------------------------

/// @brief Team size of the next region opened without num_threads (omp_get_max_threads).
[[nodiscard]] inline int max_threads() noexcept
{
#ifdef _OPENMP
    return omp_get_max_threads();
#elif FAST_ALLOC_PMP_BACKEND_STD
    return std_backend::nthreads_var();
#else
    return 1;
#endif
}

/// @brief Processors the backend may run threads on (omp_get_num_procs).
[[nodiscard]] inline int num_procs() noexcept
{
#ifdef _OPENMP
    return omp_get_num_procs();
#elif FAST_ALLOC_PMP_BACKEND_STD
    const int n = static_cast<int>(std::thread::hardware_concurrency());
    return n > 0 ? n : 1;
#else
    return 1;
#endif
}

/// @brief The calling thread's number in its INNERMOST team (omp_get_thread_num).
[[nodiscard]] inline int team_rank() noexcept
{
#ifdef _OPENMP
    return omp_get_thread_num();
#elif FAST_ALLOC_PMP_BACKEND_STD
    return std_backend::tls().innermost().rank;
#else
    return 0;
#endif
}

/// @brief Size of the calling thread's innermost team (omp_get_num_threads).
[[nodiscard]] inline int team_size() noexcept
{
#ifdef _OPENMP
    return omp_get_num_threads();
#elif FAST_ALLOC_PMP_BACKEND_STD
    return std_backend::tls().innermost().size;
#else
    return 1;
#endif
}

/// @brief Whether other threads may be in the library now: the calling thread
///        is inside an ACTIVE region (omp_in_parallel).
/// @details Std backend: inside an active team of the std backend, or during an
///          application phase (in_application_phase()), when the application's
///          own threads -- which no runtime of the library sees -- may be
///          writing. The library takes its locks and opens no team when true.
[[nodiscard]] inline bool in_parallel() noexcept
{
#ifdef _OPENMP
    return omp_in_parallel() != 0;
#elif FAST_ALLOC_PMP_BACKEND_STD
    return std_backend::tls().active_level > 0 ||
           std_backend::settings().application_phase.load(std::memory_order_acquire);
#else
    return false;
#endif
}

/// @brief Std backend: whether an application phase is open (application
///        threads may be in the library); false for the other backends:
///        OpenMP's runtime sees the application's threads, a serial build has one.
[[nodiscard]] inline bool in_application_phase() noexcept
{
    if constexpr (backend == BackendKind::std_threads)
    {
        return std_backend::settings().application_phase.load(std::memory_order_acquire);
    }
    else
    {
        return false;
    }
}

/// @brief The calling thread begins a phase (begin_parallel_phase()). Std
///        backend, from a thread in no team of the std backend: an application
///        thread, so open the application phase. Nothing otherwise.
inline void enter_application_phase() noexcept
{
    if constexpr (backend == BackendKind::std_threads)
    {
        if (std_backend::tls().level == 0)
        {
            auto& flag = std_backend::settings().application_phase;
            if (!flag.load(std::memory_order_relaxed))
            {
                flag.store(true, std::memory_order_seq_cst);
            }
        }
    }
}

/// @brief The phase ends (finalize_parallel_phase(), after the application's
///        threads stopped writing): close the application phase. Std backend only.
inline void leave_application_phase() noexcept
{
    if constexpr (backend == BackendKind::std_threads)
    {
        std_backend::settings().application_phase.store(false, std::memory_order_seq_cst);
    }
}

/**
 * @brief Std backend: take the workers of the next teams from another runtime
 *        (std_backend::TeamLauncher; the TBB adaptor's arena), so that the
 *        library's teams and the application's threads share the cores
 *        instead of two sets of threads competing for them.
 * @param launch the launcher; nullptr: back to the backend's own threads
 * @return true for the std backend; false, nothing done, for the others
 *         (OpenMP's teams are OpenMP's, the serial backend has none).
 */
inline bool set_team_launcher(std_backend::TeamLauncher launch) noexcept
{
    if constexpr (backend == BackendKind::std_threads)
    {
        std_backend::settings().team_launcher.store(launch, std::memory_order_release);
        return true;
    }
    else
    {
        (void)launch;
        return false;
    }
}

/// @brief Nesting level of the calling thread, serialised regions included
///        (omp_get_level): 0 outside any region.
[[nodiscard]] inline int level() noexcept
{
#ifdef _OPENMP
    return omp_get_level();
#elif FAST_ALLOC_PMP_BACKEND_STD
    return std_backend::tls().level;
#else
    return 0;
#endif
}

/// @brief Nesting level counting only the ACTIVE regions (omp_get_active_level).
[[nodiscard]] inline int active_level() noexcept
{
#ifdef _OPENMP
    return omp_get_active_level();
#elif FAST_ALLOC_PMP_BACKEND_STD
    return std_backend::tls().active_level;
#else
    return 0;
#endif
}

/// @brief Size of the team at nesting level @p lvl of the calling thread
///        (omp_get_team_size); -1 for a level it is not in.
[[nodiscard]] inline int team_size_at(int lvl) noexcept
{
#ifdef _OPENMP
    return omp_get_team_size(lvl);
#elif FAST_ALLOC_PMP_BACKEND_STD
    const auto& s = std_backend::tls();
    if (lvl == 0)
    {
        return 1;
    }
    if (lvl < 0 || lvl > s.level)
    {
        return -1;
    }
    return lvl <= std_backend::max_frames ? s.frames[lvl - 1].size : 1;
#else
    return lvl == 0 ? 1 : -1;
#endif
}

/// @brief The calling thread's ancestor's number at nesting level @p lvl
///        (omp_get_ancestor_thread_num); -1 for a level it is not in.
[[nodiscard]] inline int ancestor_rank(int lvl) noexcept
{
#ifdef _OPENMP
    return omp_get_ancestor_thread_num(lvl);
#elif FAST_ALLOC_PMP_BACKEND_STD
    const auto& s = std_backend::tls();
    if (lvl == 0)
    {
        return 0;
    }
    if (lvl < 0 || lvl > s.level)
    {
        return -1;
    }
    return lvl <= std_backend::max_frames ? s.frames[lvl - 1].rank : 0;
#else
    return lvl == 0 ? 0 : -1;
#endif
}

/// @brief The team size of the next regions opened without num_threads (omp_set_num_threads).
inline void set_num_threads([[maybe_unused]] int nthreads) noexcept
{
#ifdef _OPENMP
    omp_set_num_threads(nthreads);
#elif FAST_ALLOC_PMP_BACKEND_STD
    std_backend::settings().nthreads.store(std::clamp(nthreads, 0, std_backend::max_team_size),
                                           std::memory_order_relaxed);
#endif
}

/// @brief How many nested levels may be active (omp_set_max_active_levels).
inline void set_max_active_levels([[maybe_unused]] int levels) noexcept
{
#ifdef _OPENMP
    omp_set_max_active_levels(levels);
#elif FAST_ALLOC_PMP_BACKEND_STD
    std_backend::settings().max_active_levels.store(levels > 0 ? levels : 0, std::memory_order_relaxed);
#endif
}

/// @brief A runtime schedule: the omp_sched_t value as an int (static 1, dynamic 2,
///        guided 3, auto 4, modifier bits included) and its chunk (0: the default).
struct RuntimeSchedule
{
    int kind  = 1; ///< omp_sched_t value; 1 = static.
    int chunk = 0; ///< Chunk size; 0 lets the runtime pick its default.
};

/// @brief The calling task's schedule of the `schedule(runtime)` loops (omp_get_schedule).
[[nodiscard]] inline RuntimeSchedule get_runtime_schedule() noexcept
{
#ifdef _OPENMP
    omp_sched_t kind  = omp_sched_static;
    int         chunk = 0;
    omp_get_schedule(&kind, &chunk);
    return {.kind = static_cast<int>(kind), .chunk = chunk}; // unsigned underlying type (omp_sched_monotonic)
#elif FAST_ALLOC_PMP_BACKEND_STD
    return {.kind  = std_backend::settings().sched_kind.load(std::memory_order_relaxed),
            .chunk = std_backend::settings().sched_chunk.load(std::memory_order_relaxed)};
#else
    return {};
#endif
}

/// @brief Set the calling task's schedule of the `schedule(runtime)` loops (omp_set_schedule).
inline void set_runtime_schedule([[maybe_unused]] RuntimeSchedule sched) noexcept
{
#ifdef _OPENMP
    omp_set_schedule(static_cast<omp_sched_t>(sched.kind), sched.chunk);
#elif FAST_ALLOC_PMP_BACKEND_STD
    std_backend::settings().sched_kind.store(sched.kind, std::memory_order_relaxed);
    std_backend::settings().sched_chunk.store(sched.chunk, std::memory_order_relaxed);
#endif
}

// ---------------------------------------------------------------------------
// The rank registry: a dense rank for a thread no team numbers.
// ---------------------------------------------------------------------------

/**
 * @brief Dense ranks [0, capacity) handed to threads, the lowest free one
 *        first, and given back for reuse.
 * @details For the threads of a backend that does not number them (the
 *          application's std::thread or TBB workers, under the std backend):
 *          the per-rank structures of the library want a small dense index,
 *          bounded by the capacity they were sized for. A thread takes a rank
 *          at its first registered_rank() and gives it back when it exits, so
 *          a program that keeps starting threads never runs out while no more
 *          than @c capacity of them are alive at once.
 *
 *          Lock-free: one atomic flag per rank. acquire() is a scan from 0,
 *          paid once per thread; release() a store.
 */
class RankRegistry
{
  public:
    /// @param capacity ranks it can hand out at once (at least 1)
    explicit RankRegistry(int capacity)
        : capacity_(capacity > 0 ? capacity : 1), taken_(std::make_unique<std::atomic<bool>[]>(capacity_))
    {
        for (int r = 0; r < capacity_; ++r)
        {
            taken_[r].store(false, std::memory_order_relaxed);
        }
    }

    RankRegistry(const RankRegistry&)            = delete;
    RankRegistry& operator=(const RankRegistry&) = delete;
    RankRegistry(RankRegistry&&)                 = delete;
    RankRegistry& operator=(RankRegistry&&)      = delete;
    ~RankRegistry()                              = default;

    /// @brief The ranks it can hand out at once.
    [[nodiscard]] int capacity() const noexcept
    {
        return capacity_;
    }

    /// @brief Take the lowest free rank; -1 when all @c capacity are taken.
    [[nodiscard]] int acquire() noexcept
    {
        for (int r = 0; r < capacity_; ++r)
        {
            if (!taken_[r].load(std::memory_order_relaxed) && !taken_[r].exchange(true, std::memory_order_acq_rel))
            {
                in_use_.fetch_add(1, std::memory_order_relaxed);
                int seen = high_water_.load(std::memory_order_relaxed);
                while (r >= seen && !high_water_.compare_exchange_weak(seen, r + 1, std::memory_order_relaxed))
                {
                    // a failed compare_exchange_weak reloaded seen: retry
                }
                return r;
            }
        }
        return -1;
    }

    /// @brief Give @p rank back (a rank acquire() returned, once).
    void release(int rank) noexcept
    {
        if (rank >= 0 && rank < capacity_)
        {
            in_use_.fetch_sub(1, std::memory_order_relaxed);
            taken_[rank].store(false, std::memory_order_release);
        }
    }

    /// @brief Ranks currently taken.
    [[nodiscard]] int in_use() const noexcept
    {
        return in_use_.load(std::memory_order_relaxed);
    }

    /// @brief One past the highest rank ever handed out (0 before the first).
    [[nodiscard]] int high_water() const noexcept
    {
        return high_water_.load(std::memory_order_relaxed);
    }

  private:
    int                                  capacity_;
    std::unique_ptr<std::atomic<bool>[]> taken_;
    std::atomic<int>                     in_use_{0};
    std::atomic<int>                     high_water_{0};
};

/// @brief CHUNK_THREAD_CAPACITY at or past this is a typo (at about 1 KiB per rank and element
///        type of chunk's structures it would end in a bad_alloc with no message).
inline constexpr int capacity_limit = 65536;

/**
 * @brief The number of ranks CHUNK_THREAD_CAPACITY asks for; 0 when it is unset or not valid.
 * @details Read once, for the registry below and for chunk's chunk_thread_capacity(): the two
 *          agree on what is valid, and a wrong value is warned about once (channel env): not a
 *          number ("300abc"), negative, or #capacity_limit and more.
 */
[[nodiscard]] inline int requested_thread_capacity() noexcept
{
    static const int requested = []
    {
        const int value = env_number<int>("CHUNK_THREAD_CAPACITY", 0);
        if (value >= 0 && value < capacity_limit)
        {
            return value;
        }
        CHUNK_LOG(warn, env, "CHUNK_THREAD_CAPACITY={} is not in [0, {}): ignored, the default is kept", value,
                  capacity_limit);
        return 0;
    }();
    return requested;
}

namespace detail
{
/// Capacity the process-wide registry is built with (0: the default).
inline std::atomic<int> g_registry_capacity{0};
/// Set once the process-wide registry exists: its capacity is fixed.
inline std::atomic<bool> g_registry_built{false};
} // namespace detail

/**
 * @brief Fix the capacity of thread_rank_registry(), before its first use.
 * @return false when the registry already exists (its capacity stays).
 */
inline bool configure_thread_rank_registry(int capacity) noexcept
{
    if (detail::g_registry_built.load(std::memory_order_acquire))
    {
        return false;
    }
    detail::g_registry_capacity.store(capacity, std::memory_order_release);
    return true;
}

/**
 * @brief The process-wide registry registered_rank() draws from.
 * @details Built at its first call, with the capacity of
 *          configure_thread_rank_registry() or, by default, the hardware
 *          threads (std backend: the largest of them, the team size and
 *          CHUNK_THREAD_CAPACITY). Immortal (never destroyed): a thread can give its rank
 *          back after the static destructors, at exit.
 */
[[nodiscard]] inline RankRegistry& thread_rank_registry()
{
    static RankRegistry* const registry = []
    {
        int cap = detail::g_registry_capacity.load(std::memory_order_acquire);
        if (cap <= 0)
        {
            cap = static_cast<int>(std::thread::hardware_concurrency());
            if constexpr (backend == BackendKind::std_threads)
            {
                // Close to chunk's chunk_thread_capacity(), which configures it first
                // when the chunk library is there: the team size, the hardware threads,
                // CHUNK_THREAD_CAPACITY, the largest (chunk also applies a floor of 256).
                cap = std::max({cap, std_backend::nthreads_var(), requested_thread_capacity()});
            }
        }
        auto* const built = new RankRegistry(cap); // NOLINT(cppcoreguidelines-owning-memory): immortal
        detail::g_registry_built.store(true, std::memory_order_release);
        return built;
    }();
    return *registry;
}

namespace detail
{
/// The calling thread's registered rank (-1: none). Trivially destructible on
/// purpose: the program's thread_local objects, an array among them, may call
/// the library from their destructors, in any order.
inline thread_local constinit int t_registered_rank = -1;

/// @brief Give the calling thread's registered rank back, if it has one.
inline void give_rank_back() noexcept
{
    if (t_registered_rank >= 0)
    {
        thread_rank_registry().release(t_registered_rank);
        t_registered_rank = -1;
        if constexpr (backend == BackendKind::std_threads)
        {
            if (std_backend::tls().active_rank < 0)
            {
                std_backend::tls().rank_cache = -1; // it held the rank just given back
            }
        }
    }
}

/// @brief A thread exits: its rank goes back. The destructor of
///        rank_exit_hook(), which runs after every thread_local destructor of
///        the thread: given back from one of those, the rank would go to
///        another thread while the later ones still use it.
extern "C" inline void fast_alloc_rank_thread_exit(void* /*slot*/) noexcept
{
    give_rank_back();
}

/// @brief The hook at a thread's exit, created at the first rank. Without one (no
///        key left) a thread keeps its rank until release_registered_rank().
[[nodiscard]] inline const os::ThreadExitHook& rank_exit_hook() noexcept
{
    static const os::ThreadExitHook made{&fast_alloc_rank_thread_exit};
    return made;
}
} // namespace detail

/**
 * @brief The calling thread's rank in thread_rank_registry(): taken at the
 *        first call, the same afterwards, given back when the thread exits,
 *        after its last thread_local destructor (or at release_registered_rank()).
 * @return The rank, or -1 when the registry is full: the caller reports it (a
 *         thread past the capacity the per-rank structures were sized for). A
 *         later call tries again.
 */
[[nodiscard]] inline int registered_rank() noexcept
{
    int& rank = detail::t_registered_rank;
    if (rank < 0) [[unlikely]]
    {
        rank = thread_rank_registry().acquire();
        if (rank >= 0)
        {
            // Any non-null value: it makes the key's destructor run, again if
            // the rank is taken from another key's destructor.
            detail::rank_exit_hook().arm(&rank);
        }
    }
    return rank;
}

/// @brief Give the calling thread's registered rank back before it exits; the
///        next registered_rank() takes one again.
inline void release_registered_rank() noexcept
{
    detail::give_rank_back();
}

/**
 * @brief The rank the library indexes its per-thread structures with.
 * @details OpenMP: team_rank() (chunk refines it for nested regions,
 *          chunk_pmp_library_rank). Serial: 0. Std backend: the rank in the
 *          innermost active team of the std backend when the thread is in one, its
 *          registered_rank() otherwise -- an application thread, or the thread
 *          that drives the library between teams. -1 when the registry is full.
 *
 *          Std backend: the two numberings share the per-rank structures, the
 *          contract keeps them apart in time: the std backend's teams of more than one
 *          thread run while no application thread writes (no team opens during
 *          an application phase), and the thread that opens one is rank 0 in
 *          it, whatever its registered rank.
 */
[[nodiscard]] inline int thread_rank() noexcept
{
#ifdef _OPENMP
    return omp_get_thread_num();
#elif FAST_ALLOC_PMP_BACKEND_STD
    const int r = std_backend::tls().active_rank;
    return r >= 0 ? r : registered_rank();
#else
    return 0;
#endif
}

/// @brief Std backend: the calling thread's cache of the library's rank (-1:
///        empty), cleared whenever thread_rank() may change (std_backend::FrameGuard,
///        release_registered_rank()). Declared in every build, used by the std
///        backend's only (chunk_rank_cache()).
[[nodiscard]] inline int& rank_cache() noexcept
{
    return std_backend::tls().rank_cache;
}

} // namespace fast_alloc::pmp
