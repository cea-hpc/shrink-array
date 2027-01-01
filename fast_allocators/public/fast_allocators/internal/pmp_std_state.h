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

#pragma once

// The state of the std backend (docs/threading_backends.md, step 7) that its
// runtime queries read: the calling thread's stack of team frames, and the
// process-wide settings OpenMP calls its ICVs (team size of the next team,
// active levels allowed, the schedule of the run-time loops). The teams
// themselves are in pmp_std.h; the queries in pmp_runtime.h.
//
// Standard library only.

#include <array>   // std::array (the frame stack)
#include <atomic>  // std::atomic (the settings)
#include <chrono>  // std::chrono::steady_clock (the spin budget)
#include <cstdint> // std::uint64_t (TeamLauncher's argument)
#include <cstdlib> // std::getenv, std::strtol (CHUNK_NUM_THREADS, OMP_NUM_THREADS: their leading number)
#include <thread>  // std::thread::hardware_concurrency, std::this_thread::yield
#include <utility> // std::forward (spin_until)
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    #include <intrin.h> // _mm_pause (cpu_relax)
#endif

#include "fast_allocators/internal/env_parse.h" // env_number (CHUNK_PMP_SPIN_US, CHUNK_PMP_JOIN_US)

namespace fast_alloc::pmp::std_backend
{
struct TeamCtx; // pmp_std.h

/// @brief One level of team nesting, as the calling thread sees it.
struct Frame
{
    TeamCtx* ctx  = nullptr; ///< The team's shared state; nullptr for a team of one.
    int      rank = 0;       ///< The thread's rank in it.
    int      size = 1;       ///< Its size.
};

/// @brief Levels whose team the queries can still name; deeper ones count, as a team of one.
inline constexpr int max_frames = 16;

/// @brief Largest team: the pool's job word has 16 bits for its size (Pool, pmp_std.h).
inline constexpr int max_team_size = 0xFFFF;

/// @brief The calling thread's nesting: the frames of the teams it is in, innermost last.
struct ThreadState
{
    std::array<Frame, max_frames> frames{};         ///< frames[l - 1]: the team of level l.
    int                           level        = 0; ///< Teams the thread is in, serialised ones included.
    int                           active_level = 0; ///< Those of more than one thread.
    /// The thread's rank in its innermost ACTIVE team (the one of more than one
    /// thread); -1 in none, where the thread's rank is its registered one
    /// (pmp_runtime.h, thread_rank()).
    int active_rank = -1;
    /// The library's cache of thread_rank() (chunk's get_thr_rank_fast): -1
    /// until filled; a team's entry clears it and its exit restores it, since
    /// the rank changes there (with OpenMP, the OMPT implicit-task callback seeds
    /// chunk's cache at the start and clears it at the end).
    int rank_cache = -1;

    /// @brief The innermost team's frame; a team of one outside any.
    [[nodiscard]] Frame innermost() const noexcept
    {
        return (level > 0 && level <= max_frames) ? frames[level - 1] : Frame{};
    }
};

/// @brief The calling thread's state.
[[nodiscard]] inline ThreadState& tls() noexcept
{
    thread_local ThreadState state;
    return state;
}

/// @brief Enters a team on the calling thread for its scope, leaves it after.
class FrameGuard
{
  public:
    FrameGuard(TeamCtx* ctx, int rank, int size) noexcept
    {
        auto& state = tls();
        if (state.level < max_frames)
        {
            state.frames[state.level] = Frame{.ctx = ctx, .rank = rank, .size = size};
        }
        ++state.level;
        active_     = size > 1;
        prev_rank_  = state.active_rank;
        prev_cache_ = state.rank_cache;
        if (active_)
        {
            ++state.active_level;
            state.active_rank = rank;
        }
        state.rank_cache = -1;
    }
    FrameGuard(const FrameGuard&)            = delete;
    FrameGuard& operator=(const FrameGuard&) = delete;
    FrameGuard(FrameGuard&&)                 = delete;
    FrameGuard& operator=(FrameGuard&&)      = delete;
    ~FrameGuard()
    {
        auto& state = tls();
        --state.level;
        if (active_)
        {
            --state.active_level;
        }
        state.active_rank = prev_rank_;
        state.rank_cache  = prev_cache_;
    }

  private:
    bool active_     = false;
    int  prev_rank_  = -1; ///< active_rank before the team: restored at its end.
    int  prev_cache_ = -1; ///< rank_cache before the team: still right after it.
};

/**
 * @brief Starts @p count tasks of another runtime, each calling
 *        @p task(@p arg) once, and returns without waiting for them
 *        (set_team_launcher(), pmp_runtime.h).
 * @details The std backend's teams then take their workers from that runtime
 *          (the TBB adaptor's arena) instead of the pool's own threads. The
 *          runtime need not start every task, nor start them at once: a team
 *          is made of the tasks that started within join_budget_ns(), and
 *          the late ones return at once (Pool::try_run_launched()).
 */
using TeamLauncher = void (*)(int count, void (*task)(std::uint64_t), std::uint64_t arg);

/// @brief The process-wide settings (OpenMP's ICVs): set by the queries'
///        setters, read when a team opens.
struct Settings
{
    std::atomic<int> nthreads{0};          ///< Size of the next team; 0: default_threads().
    std::atomic<int> max_active_levels{1}; ///< Nested teams beyond this run as a team of one.
    std::atomic<int> sched_kind{1};        ///< omp_sched_t value of the run-time loops (1: static).
    std::atomic<int> sched_chunk{0};       ///< Their chunk (0: the default).
    /// Application threads, which no team of the std backend numbers, may be in the
    /// library: set by the first begin_parallel_phase() made outside any team,
    /// cleared by finalize_parallel_phase() (the phase contract,
    /// docs/threading_backends.md). While it is set, in_parallel() is true
    /// everywhere and no team of more than one thread opens: its workers'
    /// ranks would be those of the application's threads.
    std::atomic<bool> application_phase{false};
    /// The runtime the teams take their workers from (TeamLauncher); nullptr:
    /// the pool's own threads.
    std::atomic<TeamLauncher> team_launcher{nullptr};
};

/// @brief The settings (one instance per process, never destroyed).
[[nodiscard]] inline Settings& settings() noexcept
{
    static auto* const instance = new Settings; // NOLINT(cppcoreguidelines-owning-memory): immortal
    return *instance;
}

/// @brief The leading number of environment variable @p name; 0 when unset, not a
///        number, or out of [1, #max_team_size].
[[nodiscard]] inline int env_threads(const char* name) noexcept
{
    const char* value = std::getenv(name); // NOLINT(concurrency-mt-unsafe): read once, at start-up
    if (value == nullptr)
    {
        return 0;
    }
    char*      end    = nullptr;
    const long parsed = std::strtol(value, &end, 10); // long: strtol's result
    return (end != value && parsed > 0 && parsed <= max_team_size) ? static_cast<int>(parsed) : 0;
}

/// @brief The default team size: CHUNK_NUM_THREADS, else OMP_NUM_THREADS (its
///        first level), else the hardware threads.
[[nodiscard]] inline int default_threads() noexcept
{
    static const int threads = []
    {
        int requested = env_threads("CHUNK_NUM_THREADS");
        if (requested == 0)
        {
            requested = env_threads("OMP_NUM_THREADS");
        }
        if (requested == 0)
        {
            requested = static_cast<int>(std::thread::hardware_concurrency());
        }
        return requested > 0 ? requested : 1;
    }();
    return threads;
}

/// @brief The size of the next team opened without a size (omp_get_max_threads).
[[nodiscard]] inline int nthreads_var() noexcept
{
    const int nthreads = settings().nthreads.load(std::memory_order_relaxed);
    return nthreads > 0 ? nthreads : default_threads();
}

/// @brief A wait budget in microseconds from environment variable @p name, in
///        [0, 10 s]; @p fallback when unset, malformed (warned, env_number) or
///        out of that range.
[[nodiscard]] inline long long budget_us(const char* name, long long fallback) noexcept
{
    const auto us = fast_alloc::env_number<long long>(name, fallback);
    return (us >= 0 && us <= 10'000'000) ? us : fallback;
}

/// @brief How long a waiting thread of the backend spins before it sleeps, in
///        ns: CHUNK_PMP_SPIN_US (microseconds, default 1000; 0: sleep at once).
/// @details OpenMP's blocktime, for the barriers and team hand-offs (start,
///          join) of the std backend. A futex sleep and wake-up costs tens of
///          microseconds per thread, and a barrier of a large team wakes them
///          in a cascade (~0.4 ms at 160 threads, against ~20 us spinning):
///          spinning wins whenever the wait is shorter than the budget, which
///          is the case of the library's teams (the re-chunk's slice
///          boundaries: a few barriers every few milliseconds). The budget
///          bounds the CPU a waiting thread burns, for a long wait or an
///          oversubscribed machine.
[[nodiscard]] inline long long spin_budget_ns() noexcept
{
    static const long long budget = []
    {
        const auto us = budget_us("CHUNK_PMP_SPIN_US", 1000);
        return us * 1000;
    }();
    return budget;
}

/// @brief How long a team whose workers are another runtime's tasks
///        (TeamLauncher: TBB's, tbb_adaptor.h) waits for them to start, in
///        ns: CHUNK_PMP_JOIN_US (microseconds, default 5000). The tasks
///        started by then make the team; the late ones return at once.
/// @details 5 ms, not 200 us: on a 144-thread AArch64 node the TBB bench
///          (shrink_bench_tbb_zero_any_int64_dyn --multiply 3 --mode perf)
///          ran 79.5 s with 200 us, 50.9 s with 5 ms -- the finalize 21 s ->
///          13.9 s, and the program's regions 52.5 s -> 31.1 s: a task that
///          missed its team was taken and dropped by a TBB worker during the
///          program's next region (launch 13% -> 2.2% of the thread time).
[[nodiscard]] inline long long join_budget_ns() noexcept
{
    static const long long budget = []
    {
        const auto us = budget_us("CHUNK_PMP_JOIN_US", 5000);
        return us * 1000;
    }();
    return budget;
}

/// @brief Wake the threads that sleep on @p word (std::atomic::wait()), just
///        written by the caller: every one, or one (@p all false).
/// @details The fence keeps the caller's write before the notify's look at the
///          count of waiters. libstdc++ (gcc 16) reads that count with a plain
///          load and makes no system call when it is 0: after a release store
///          the load could go first, miss a thread about to sleep on the old
///          value, and leave it asleep for ever.
template <typename T>
void wake_waiters(std::atomic<T>& word, bool all = true) noexcept
{
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wtsan" // not modelled by TSan, which needs no order from it here
#endif
    std::atomic_thread_fence(std::memory_order_seq_cst);
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11
    #pragma GCC diagnostic pop
#endif
    if (all)
    {
        word.notify_all();
    }
    else
    {
        word.notify_one();
    }
}

/// @brief A hint to the core that the thread spins (x86 pause, AArch64 yield).
inline void cpu_relax() noexcept
{
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#endif
}

/// @brief Whether ThreadSanitizer instruments this build (GCC's macro, Clang's feature).
#if defined(__SANITIZE_THREAD__)
inline constexpr bool tsan_build = true;
#elif defined(__has_feature)
    #if __has_feature(thread_sanitizer)
inline constexpr bool tsan_build = true;
    #else
inline constexpr bool tsan_build = false;
    #endif
#else
inline constexpr bool tsan_build = false;
#endif

/// @brief The hardware threads (at least 1), read once.
[[nodiscard]] inline int hardware_threads() noexcept
{
    static const int threads = []
    {
        const auto n = static_cast<int>(std::thread::hardware_concurrency());
        return n > 0 ? n : 1;
    }();
    return threads;
}

/**
 * @brief Spin until @p done() is true or @p budget ns are spent.
 * @return @p done()'s last value: false means the caller must sleep.
 * @details Every 64 rounds the clock is read, and the thread yields if it has
 *          not for 50 us: when other threads want the cores (another runtime's
 *          idle workers, a busy machine), the one being waited for gets a
 *          turn. The yield is a sched_yield() system call, so it is paced by the
 *          clock, not by rounds: 256 rounds of cpu_relax() are a few
 *          microseconds on x86 (pause) but much less on AArch64, whose yield
 *          hint costs next to nothing. A yield every 256 rounds made 3.0 M
 *          sched_yield calls on a 2x64-core Milan node, 79 % of the traced
 *          system call time (shrink_bench_std_zero_any_int64_dyn, 128 threads);
 *          OpenMP's run made 148.
 */
template <typename Done>
[[nodiscard]] bool spin_for(long long budget, Done&& done) noexcept
{
    if (budget <= 0)
    {
        return done();
    }
    constexpr long long yield_every_ns = 50'000;
    const auto          start          = std::chrono::steady_clock::now();
    long long           last_yield     = 0; // ns since start
    for (unsigned i = 1;; ++i)
    {
        if (done())
        {
            return true;
        }
        cpu_relax();
        if ((i & 63U) == 0U)
        {
            const long long elapsed =
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
            if (elapsed >= budget)
            {
                return done();
            }
            if (elapsed - last_yield >= yield_every_ns)
            {
                std::this_thread::yield();
                last_yield = elapsed;
            }
        }
    }
}

/**
 * @brief Spin until @p done() is true or the spin budget (spin_budget_ns()) is spent.
 * @param team_threads Threads of the team the caller waits with: more than
 *        the hardware threads, and the caller sleeps at once (a spinning
 *        waiter would hold the core of a thread it waits for -- libgomp
 *        throttles its spin count the same way).
 * @param done the condition, called until it returns true
 * @return @p done()'s last value: false means the caller must sleep.
 */
template <typename Done>
[[nodiscard]] bool spin_until(int team_threads, Done&& done) noexcept
{
    return spin_for(team_threads > hardware_threads() ? 0 : spin_budget_ns(), std::forward<Done>(done));
}
} // namespace fast_alloc::pmp::std_backend
