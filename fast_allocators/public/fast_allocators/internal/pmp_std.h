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

// The std backend of the library's threading (docs/threading_backends.md,
// step 7): the loops and teams of pmp_loops.h on std::jthread workers of the
// library's own. Included by pmp_loops.h only, after its shared types
// (options, schedule, WaitMode), in a build with FAST_ALLOC_PMP_STD=1.
//
// The model is OpenMP's, so the call sites need no change:
//   - a team: the calling thread is rank 0, workers 1..n-1 of a process-wide
//     pool (worker k is always rank k: the static loops of successive teams
//     give a rank the same block, so the pages land where they are used --
//     first touch, as with OpenMP's thread reuse);
//   - the worksharing (for_static, for_dynamic, for_runtime, single) is met by
//     every thread of the team in the same order; each thread counts the
//     constructs it met, and a construct that needs shared state (a dynamic
//     loop's next block, a single's claim) finds it by that count;
//   - barrier(): the team's SpinBarrier (spins for CHUNK_PMP_SPIN_US, then
//     sleeps); single(): one CAS on a team-wide mark; the end of a team is a join;
//   - a team opened inside a team (nested) runs as a team of one, as OpenMP's
//     default (max_active_levels 1); one team of the pool at a time: a second
//     thread opening one meanwhile runs a team of one instead (it never waits
//     for the pool).
//
// Standard library only.

#ifndef FAST_ALLOC_PMP_LOOPS_TYPES
    #error "pmp_std.h is included by pmp_loops.h, after the types it shares with the other backends"
#endif

#include <atomic>  // std::atomic (SpinBarrier, the single mark, the dynamic-loop ring)
#include <cstdint> // std::uint64_t (the pool's job word, the construct numbers)
#include <mutex>   // std::mutex, std::unique_lock (one team at a time)
#include <thread>  // std::jthread (the workers)
#include <vector>  // std::vector (the workers, the per-rank counts and results)
#include <array>   // std::array
#include <cstddef> // std::size_t

#include "fast_allocators/internal/pmp_std_state.h" // std_backend::tls, FrameGuard, settings, nthreads_var

namespace fast_alloc::pmp
{
namespace std_backend
{
/**
 * @brief The shared state of one dynamic loop of a team, in a ring of
 *        TeamCtx::dyn_ring slots: construct seq uses slot seq % dyn_ring.
 * @details tag: 2 (seq + 1) once construct seq's slot is ready, odd while the
 *          thread that claimed it resets it, 0 never used. The first thread of
 *          construct seq claims the slot when its tag is even and below
 *          2 (seq + 1) and the loop that used it has no thread left in it
 *          (left == 0, read acquire): one CAS of the tag. It resets next and
 *          left, then publishes the tag (release); the others join on seeing it
 *          (acquire). Leaving is a fetch_sub of left (acq_rel). No lock: a
 *          slot map under a team mutex, taken twice per thread and per loop,
 *          costs 218 us an empty loop at 160 threads, against 7 us a barrier.
 *          The counter has a cache line of its own (every chunk hits it); the
 *          tag and count share the next one (once per thread and loop).
 */
struct alignas(64) DynSlot
{
    std::atomic<long long> next{0};                ///< Next unclaimed offset of the loop.
    alignas(64) std::atomic<std::uint64_t> tag{0}; ///< See above.
    std::atomic<int> left{0};                      ///< Threads of the loop that have not left it.
};

/**
 * @brief The barrier of a team: a counter and a generation; the waiters spin
 *        on the generation for spin_budget_ns(), then sleep on it.
 * @details The last thread in resets the counter, then publishes the next
 *          generation (release): a thread that sees it (acquire) sees the
 *          counter reset, so it may enter the next barrier at once. A thread
 *          reads the generation BEFORE it counts itself in: the generation
 *          cannot move before every thread, this one included, has counted.
 *          The notify costs a fence when nobody sleeps (wake_waiters();
 *          libstdc++ counts the waiters). Not std::barrier<>: libstdc++'s sleeps
 *          almost at once, a futex wake-up cascade per barrier, ~0.4 ms at 160
 *          threads.
 */
class SpinBarrier
{
  public:
    explicit SpinBarrier(int n) noexcept : n_(n), count_(n) {}

    /// @brief Wait until all n threads have arrived (pmp_std_inline.h).
    void arrive_and_wait() noexcept;

  private:
    const int n_;
    alignas(64) std::atomic<int> count_;            ///< Threads still to arrive.
    alignas(64) std::atomic<std::uint32_t> gen_{0}; ///< Bumped by the last thread in.
};

/// @brief What the threads of one team share.
struct TeamCtx
{
    explicit TeamCtx(int n)
        : size(n)
        , sched_kind(settings().sched_kind.load(std::memory_order_relaxed))
        , sched_chunk(settings().sched_chunk.load(std::memory_order_relaxed))
        , bar(n)
        , met(static_cast<std::size_t>(n), 0)
    {
    }

    const int size; ///< Threads in the team.
    /// The run-time loops' schedule, read once when the team opens: read by
    /// each thread, a change between two reads would have them share one loop
    /// in two ways.
    const int   sched_kind;
    const int   sched_chunk; ///< Its chunk.
    SpinBarrier bar;         ///< Team::barrier().
    /// Team::single(): every single numbered below this has been claimed; the
    /// thread that moves it past construct s runs single s (pmp_std_inline.h).
    alignas(64) std::atomic<std::uint64_t> single_mark{0};
    std::vector<std::uint64_t> met; ///< met[rank]: constructs rank has entered.

    /// @brief Dynamic loops in flight at once: a thread more than this many
    ///        constructs ahead of a slow one waits for it to leave the slot.
    static constexpr std::size_t  dyn_ring = 64;
    std::array<DynSlot, dyn_ring> dyn; ///< The dynamic loops' slots (DynSlot).

    /// @brief Enter the next construct of @p rank, a dynamic loop: its slot,
    ///        claimed or joined (DynSlot), and its number in @p seq.
    DynSlot& enter_dynamic(int rank, std::uint64_t& seq) noexcept;
};

/// @brief Say which exception left a region's body, then std::terminate(). Called from its handler.
[[noreturn]] void exception_left_region() noexcept;

/**
 * @brief Run @p body, a thread's share of a region; an exception that leaves it ends the program.
 * @details As OpenMP: the other threads of the team may wait for this one at a barrier, and
 *          their exceptions could not be merged. The same for a team of one, so that a program does
 *          not catch at one thread, or on a short loop, what ends it at eight.
 */
template <typename Body>
void run_region_body(Body&& body) noexcept
{
    try
    {
        body();
    }
    catch (...)
    {
        exception_left_region();
    }
}

/**
 * @brief The process-wide workers: worker k runs rank k + 1 of every team
 *        of more than k + 1 threads.
 * @details A job is published as one word, (generation << 16) | team size, so
 *          a worker that is not in the team reads nothing else; the job's
 *          function is read only by the workers in it, which the dispatcher
 *          waits for before it writes the next one. Immortal: the workers sleep
 *          on the word until the process exits.
 */
class Pool
{
  public:
    /// @brief The pool (built at the first team, never destroyed).
    [[nodiscard]] static Pool& get()
    {
        static Pool* const p = new Pool; // NOLINT(cppcoreguidelines-owning-memory): immortal, see above
        return *p;
    }

    Pool(const Pool&)            = delete;
    Pool& operator=(const Pool&) = delete;
    Pool(Pool&&)                 = delete;
    Pool& operator=(Pool&&)      = delete;
    ~Pool()                      = default;

    /// @brief Run @p job(rank) for every rank of [0, @p n): rank 0 on the
    ///        calling thread, the others on the workers; return when all are done.
    /// @return false, without running @p job, when another thread's team holds
    ///         the pool, or when a worker cannot be started (the caller runs a
    ///         team of one instead).
    template <typename Job>
    [[nodiscard]] bool try_run(int n, Job& job);

    /**
     * @brief try_run() with workers of another runtime: @p launch starts
     *        n - 1 tasks; those that start within join_budget_ns() take ranks
     *        1, 2, ... and @p run(ctx, rank) runs on a team of them and the
     *        calling thread (rank 0) -- ctx a TeamCtx of their number.
     * @return false, without running @p run, when another thread's team holds
     *         the pool or no task started in time (the caller runs a team of one).
     * @details The runtime need not start the tasks at once (TBB does not
     *          promise it): a team waiting at a barrier for a task never
     *          started would wait forever. So the team's size is fixed once,
     *          after the wait, to the tasks that came; a task that starts later
     *          finds the join closed (or a later generation) and returns
     *          without touching anything but the pool, which outlives it.
     */
    template <typename Run>
    [[nodiscard]] bool try_run_launched(int n, TeamLauncher launch, Run& run);

  private:
    Pool() = default;

    static void warn_no_worker(int n, std::size_t started, const char* why);

    void call(int rank) noexcept;

    void worker_loop(int rank, std::uint64_t seen) noexcept;

    /// @brief The task try_run_launched() has the runtime start: join
    ///        generation @p gen if still open, then run its rank.
    static void join_task(std::uint64_t gen) noexcept;

    /// @brief join_: the tasks joined so far (low bits), the join closed
    ///        (bit 16), the generation (above).
    static constexpr std::uint64_t join_count_mask = 0xFFFFU;
    static constexpr std::uint64_t join_closed     = 0x10000U;
    static constexpr int           join_gen_shift  = 17;

    std::mutex                 team_mutex_;     ///< One team at a time.
    std::vector<std::jthread>  workers_;        ///< Worker k: rank k + 1.
    std::atomic<std::uint64_t> word_{0};        ///< (generation << 16) | team size.
    std::atomic<int>           pending_{0};     ///< Workers of the current team not done yet.
    void (*fn_)(void*, int)         = nullptr;  ///< The current job (read by its workers only).
    void*                      arg_ = nullptr;  ///< Its argument.
    std::atomic<std::uint64_t> join_{0};        ///< Launched teams: see join_count_mask.
    std::atomic<std::uint64_t> go_{0};          ///< Generation whose job is published (fn_, arg_).
    std::uint64_t              launch_gen_ = 0; ///< Last generation launched (under team_mutex_).
};

/// @brief [b, e) of @p rank in a static block split of n iterations over @p nt
///        threads (libgomp's: the first n % nt ranks get one more).
inline void static_block(long long n, int nt, int rank, long long& b, long long& e) noexcept
{
    const long long q = n / nt;
    const long long r = n % nt;
    if (rank < r)
    {
        b = rank * (q + 1);
        e = b + q + 1;
    }
    else
    {
        b = (r * (q + 1)) + ((rank - r) * q);
        e = b + q;
    }
}

/**
 * @brief Open a team of @p nt threads (fewer: a team of one, see below) and
 *        run @p body(Team&) on each.
 * @details A team of one when @p on is false, @p nt is 1 or less, no active
 *          level is allowed (set_max_active_levels(0)), the calling thread is
 *          already in a team of more than one thread, an application phase is
 *          open (application threads hold the ranks the workers would take),
 *          or the pool runs another thread's team or cannot start its workers;
 *          it still counts as a level, as OpenMP's serialised regions do.
 *          Never waiting for the pool keeps it out of every lock order: a
 *          thread holding the library's cold-path lock (an array built or
 *          re-chunked outside a region) would otherwise wait for the pool while
 *          a member of the team holding it waits for that lock.
 *          An exception that leaves @p body ends the program at any team size,
 *          one included (run_region_body()).
 *          With a TeamLauncher set (set_team_launcher(), the TBB adaptor),
 *          the workers are that runtime's tasks: the team may be smaller
 *          than @p nt, down to one (Pool::try_run_launched()).
 */
template <typename TeamT, typename Body>
void open_team(bool on, int nt, Body& body)
{
    const auto& s      = tls();
    const auto  serial = [&body]
    {
        run_region_body(
            [&body]
            {
                const FrameGuard frame(nullptr, 0, 1);
                TeamT            t(nullptr, 0);
                body(t);
            });
    };
    // In a team already: the pool runs it, and its mutex may be this thread's
    // own (rank 0), which must not try to lock it again.
    if (!on || nt <= 1 || s.active_level > 0 ||
        s.active_level >= settings().max_active_levels.load(std::memory_order_relaxed) ||
        settings().application_phase.load(std::memory_order_acquire))
    {
        serial();
        return;
    }
    if (const TeamLauncher launch = settings().team_launcher.load(std::memory_order_acquire); launch != nullptr)
    {
        auto run = [&body](TeamCtx& ctx, int rank)
        {
            const FrameGuard frame(&ctx, rank, ctx.size);
            TeamT            t(&ctx, rank);
            body(t);
        };
        if (!Pool::get().try_run_launched(nt, launch, run))
        {
            serial();
        }
        return;
    }
    TeamCtx ctx(nt);
    auto    job = [&ctx, &body, nt](int rank)
    {
        const FrameGuard frame(&ctx, rank, nt);
        TeamT            t(&ctx, rank);
        body(t);
    };
    if (!Pool::get().try_run(nt, job))
    {
        serial();
    }
}
} // namespace std_backend

/**
 * @brief The team a thread runs in, as seen from that thread (see the OpenMP
 *        backend's in pmp_loops.h). Std backend: the team's shared state and
 *        the thread's rank in it; no state for a team of one.
 */
class Team
{
  public:
    Team() = default;
    /// @param ctx  the team's shared state (nullptr: a team of one)
    /// @param rank the calling thread's rank in it
    Team(std_backend::TeamCtx* ctx, int rank) noexcept : ctx_(ctx), rank_(rank) {}

    /// @brief The calling thread's rank in this team, in [0, size()).
    [[nodiscard]] int rank() const noexcept
    {
        return rank_;
    }

    /// @brief The number of threads in this team.
    [[nodiscard]] int size() const noexcept
    {
        return ctx_ != nullptr ? ctx_->size : 1;
    }

    /// @brief One contiguous block per thread (`schedule(static)`).
    template <typename Index, typename Body>
    void for_static(Index first, Index last, Body&& body, WaitMode w = WaitMode::wait);

    /// @brief Round-robin blocks of @p chunk iterations (`schedule(static, chunk)`).
    template <typename Index, typename Body>
    void for_static_chunks(Index first, Index last, int chunk, Body&& body, WaitMode w = WaitMode::wait);

    /// @brief for_static(): the same share. No OpenMP here to say `simd` to: the
    ///        loop is the auto-vectoriser's, as in the serial backend.
    template <typename Index, typename Body>
    void for_static_simd(Index first, Index last, Body&& body, WaitMode w = WaitMode::wait)
    {
        for_static(first, last, std::forward<Body>(body), w);
    }

    /// @brief for_static_chunks(): the same blocks (see for_static_simd()).
    template <typename Index, typename Body>
    void for_static_chunks_simd(Index first, Index last, int chunk, Body&& body, WaitMode w = WaitMode::wait)
    {
        for_static_chunks(first, last, chunk, std::forward<Body>(body), w);
    }

    /// @brief Blocks of @p chunk iterations, first come first served (`schedule(dynamic, chunk)`).
    template <typename Index, typename Body>
    void for_dynamic(Index first, Index last, int chunk, Body&& body, WaitMode w = WaitMode::wait);

    /// @brief The run-time schedule (set_runtime_schedule; `schedule(runtime)`):
    ///        static (chunk 0: blocks), dynamic, guided as dynamic, auto as static.
    template <typename Index, typename Body>
    void for_runtime(Index first, Index last, Body&& body, WaitMode w = WaitMode::wait);

    /// @brief Wait until every thread of the team gets here.
    void barrier() noexcept
    {
        if (ctx_ != nullptr)
        {
            ctx_->bar.arrive_and_wait();
        }
    }

    /// @brief Run @p f on ONE thread of the team, whichever gets here first.
    template <typename F>
    void single(F&& f, WaitMode w = WaitMode::wait);

    /// @brief Run @p f on the team's rank 0 only, no barrier.
    template <typename F>
    void masked(F&& f)
    {
        if (rank_ == 0)
        {
            f();
        }
    }

  private:
    void end_construct(WaitMode w) noexcept
    {
        if (w == WaitMode::wait)
        {
            barrier();
        }
    }

    std_backend::TeamCtx* ctx_  = nullptr;
    int                   rank_ = 0;
};

/// @brief The team the calling thread runs in: inside a team, the innermost;
///        outside any, a team of one.
[[nodiscard]] inline Team current_team() noexcept
{
    const std_backend::Frame f = std_backend::tls().innermost();
    return Team{f.ctx, f.rank};
}

/// @brief Run @p body(team) on every thread of a new team.
template <typename Body>
void team(const Options& opt, Body&& body)
{
    std_backend::open_team<Team>(opt.use_team, detail::team_size(opt), body);
}

namespace detail
{
/// @brief @p opt with its team size settled: a result per rank is sized for
///        the team that runs, whatever another thread sets meanwhile.
[[nodiscard]] inline Options sized(Options opt) noexcept
{
    opt.num_threads = team_size(opt);
    return opt;
}

/// @brief One thread's share of a loop of @p opt's schedule, on @p t.
template <typename Index, typename Body>
void share(Team& t, Index first, Index last, const Options& opt, Body&& body)
{
    switch (opt.sched.kind)
    {
        case SchedKind::dynamic:
            t.for_dynamic(first, last, chunk_of(opt.sched), std::forward<Body>(body), nowait);
            return;
        case SchedKind::static_chunks:
            t.for_static_chunks(first, last, chunk_of(opt.sched), std::forward<Body>(body), nowait);
            return;
        case SchedKind::static_blocks:
            break;
    }
    t.for_static(first, last, std::forward<Body>(body), nowait);
}
} // namespace detail

/// @brief Run @p body(i) for every i in [@p first, @p last), on a team.
template <typename Index, typename Body>
void parallel_for(Index first, Index last, const Options& opt, Body&& body)
{
    static_assert(std::is_integral_v<Index>, "the loop index is an integer");
    team(opt, [&](Team& t) { detail::share(t, first, last, opt, body); });
}

/// @brief Run @p body(i, local) for every i in [@p first, @p last), on a team,
///        with local = @p make_local() taken once per thread.
template <typename Index, typename MakeLocal, typename Body>
void parallel_for_local(Index first, Index last, const Options& opt, MakeLocal&& make_local, Body&& body)
{
    static_assert(std::is_integral_v<Index>, "the loop index is an integer");
    team(opt,
         [&](Team& t)
         {
             decltype(auto) local = make_local();
             detail::share(t, first, last, opt, [&](Index i) { body(i, local); });
         });
}

/// @brief Sum @p N counters over [@p first, @p last), on a team (each thread
///        into its own copy, the copies summed in rank order).
template <typename T, std::size_t N, typename Index, typename Body>
[[nodiscard]] std::array<T, N> parallel_sum(Index first, Index last, const Options& opt, Body&& body)
{
    static_assert(std::is_integral_v<Index>, "the loop index is an integer");
    static_assert(std::is_arithmetic_v<T> && N > 0, "N arithmetic counters");
    const Options                 sized = detail::sized(opt);
    std::vector<std::array<T, N>> parts(static_cast<std::size_t>(sized.num_threads));
    team(sized,
         [&](Team& t)
         {
             T acc[N] = {}; // NOLINT(cppcoreguidelines-avoid-c-arrays): the body's `T (&)[N]`
             detail::share(t, first, last, opt, [&](Index i) { body(i, acc); });
             for (std::size_t k = 0; k < N; ++k)
             {
                 parts[static_cast<std::size_t>(t.rank())][k] = acc[k];
             }
         });
    std::array<T, N> sums{};
    for (const auto& p : parts)
    {
        for (std::size_t k = 0; k < N; ++k)
        {
            sums[k] += p[k];
        }
    }
    return sums;
}

/// @brief Run @p body(team, acc) on every thread of a new team, each thread
///        with its own acc[0..N) (zero to start); return their sums.
template <typename T, std::size_t N, typename Body>
[[nodiscard]] std::array<T, N> team_sum(const Options& opt, Body&& body)
{
    static_assert(std::is_arithmetic_v<T> && N > 0, "N arithmetic counters");
    const Options                 sized = detail::sized(opt);
    std::vector<std::array<T, N>> parts(static_cast<std::size_t>(sized.num_threads));
    team(sized,
         [&](Team& t)
         {
             T acc[N] = {}; // NOLINT(cppcoreguidelines-avoid-c-arrays): the body's `T (&)[N]`
             body(t, acc);
             for (std::size_t k = 0; k < N; ++k)
             {
                 parts[static_cast<std::size_t>(t.rank())][k] = acc[k];
             }
         });
    std::array<T, N> sums{};
    for (const auto& p : parts)
    {
        for (std::size_t k = 0; k < N; ++k)
        {
            sums[k] += p[k];
        }
    }
    return sums;
}

/// @brief Run @p body(team, flag) on every thread of a new team, each thread
///        with its own flag (false to start); return whether any set it.
template <typename Body>
[[nodiscard]] bool team_any(const Options& opt, Body&& body)
{
    const Options     sized = detail::sized(opt);
    std::vector<char> flags(static_cast<std::size_t>(sized.num_threads), 0);
    team(sized,
         [&](Team& t)
         {
             bool flag = false;
             body(t, flag);
             flags[static_cast<std::size_t>(t.rank())] = flag ? 1 : 0;
         });
    for (const char f : flags)
    {
        if (f != 0)
        {
            return true;
        }
    }
    return false;
}

} // namespace fast_alloc::pmp

#include "fast_allocators/internal/pmp_std_inline.h" // the template bodies
