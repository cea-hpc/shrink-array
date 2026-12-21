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
 * @file tbb_adaptor.h
 * @brief shrink_array::tbb::parallel_for: oneTBB's parallel_for with the phase
 *        contract already in place (phases.h, docs/api.md section 6; history in
 *        docs/threading_backends.md, section 2).
 *
 * A TBB application writes the arrays from TBB's threads, which no runtime of
 * the library numbers. The phase contract every backend supports is the
 * serial one: begin_parallel_phase() on every thread that writes, before its
 * first write, then finalize_parallel_phase() once, from one thread, after the
 * writers stopped. TBB gives no hook at the start of a task on a worker, so
 * the adaptor places both calls itself:
 *
 * @code
 * shrink_array::tbb::parallel_for(oneapi::tbb::blocked_range<long>(0, n),
 *                                 [&](const oneapi::tbb::blocked_range<long>& r)
 *                                 {
 *                                     for (long i = r.begin(); i != r.end(); ++i)
 *                                         a[i] = f(i);
 *                                 });
 * // here: the deferred writes are applied, the compression pass has run
 * @endcode
 *
 * is
 *
 * @code
 * oneapi::tbb::parallel_for(range, [&](auto& r) { begin_parallel_phase(); body(r); });
 * finalize_parallel_phase();
 * @endcode
 *
 * begin_parallel_phase() runs before every piece of the range a thread
 * executes (a thread that runs several pieces calls it again: same rank,
 * same queue, allowed within the phase), and finalize_parallel_phase() once
 * oneapi::tbb::parallel_for has returned -- every task done -- also when the
 * body threw (the exception then goes on to the caller).
 *
 * The forms of oneapi::tbb::parallel_for, the same arguments:
 *  - a range and a body, then optionally a partitioner
 *    (oneapi::tbb::static_partitioner keeps a piece on the same thread from
 *    one call to the next: first touch) and a task_group_context;
 *  - first, last [, step], a function of the index, then optionally a
 *    partitioner and a context. The adaptor runs it on a blocked_range of
 *    the iteration numbers, so begin_parallel_phase() runs once per piece,
 *    not once per index.
 *
 * Backends (CHUNK_THREADS):
 *  - std: each TBB thread that writes takes a rank of the registry
 *    (pmp::registered_rank()), the application phase is open while the
 *    tasks run (in_parallel() true, no team of the std backend), and the flush and
 *    the compression pass of finalize_parallel_phase() run on the std backend.
 *    The registry must hold every TBB thread alive at once and the calling
 *    thread: its capacity is that of chunk_thread_capacity() (the largest of
 *    the team size, the hardware threads and 256 by default, CHUNK_THREAD_CAPACITY
 *    to raise it) -- enough for TBB's default arena; a task_arena wider than
 *    that needs CHUNK_THREAD_CAPACITY.
 *  - serial: the library is not thread-safe, so the body runs on the
 *    calling thread over the whole range (the index form: every index in
 *    order), without TBB, then finalize_parallel_phase() -- not a no-op
 *    there: it drains the zero_any family's compression backlog.
 *  - openmp: refused at compile time. OpenMP numbers only its own threads:
 *    every TBB thread would be rank 0 and share one queue.
 *
 * One phase at a time: two adaptor calls running at once (from two threads,
 * or one nested in the body of the other) share the application phase, and
 * the first to return would finalize under the other's writers. A nested
 * oneapi::tbb::parallel_for inside the body is fine: its tasks are part of the
 * same phase -- but call begin_parallel_phase() at the top of its body, or use
 * the adaptor's body wrapper, phase_body().
 *
 * Header-only, and the library does not depend on TBB: the program that
 * includes this header compiles and links with oneTBB (TBB::tbb).
 */

#include <algorithm>   // std::min (the launch tree's pieces)
#include <concepts>    // std::integral, std::invocable
#include <stdexcept>   // std::invalid_argument (a step that is not positive)
#include <type_traits> // std::is_same_v
#include <utility>     // std::forward

#include <cstddef> // std::size_t (the iteration numbers)
#include <cstdint> // std::uint64_t (the launcher's argument)
#include <atomic>  // std::atomic (the arena named for the library's teams)
#include <mutex>   // std::once_flag, std::call_once (installing the launcher)

#include <oneapi/tbb/blocked_range.h> // oneapi::tbb::blocked_range (the index forms)
#include <oneapi/tbb/parallel_for.h>  // oneapi::tbb::parallel_for
#include <oneapi/tbb/task_arena.h>    // oneapi::tbb::task_arena, this_task_arena::enqueue (the library's teams)
#include <oneapi/tbb/version.h>       // TBB_INTERFACE_VERSION (this_task_arena::enqueue: oneTBB 2021.6)

#include "chunk/internal/pmp_chunk.h"   // pmp::backend, pmp::BackendKind, pmp::set_team_launcher
#include "chunk/internal/phase_hooks.h" // begin_parallel_phase, finalize_parallel_phase

namespace shrink_array::tbb
{
namespace internal
{
/// @brief True; a dependent false for the OpenMP backend, so the refusal fires
///        only when the adaptor is called, not when the header is included.
template <typename T>
inline constexpr bool backend_supported = pmp::backend != pmp::BackendKind::openmp || std::is_same_v<T, void>;

/// @brief The message of that refusal.
#define SHRINK_TBB_ADAPTOR_OPENMP_REFUSED                                                                          \
    "shrink_array::tbb::parallel_for needs the std or the serial backend (CHUNK_THREADS=std): the OpenMP backend " \
    "numbers only OpenMP's threads, and every TBB thread would share rank 0"

/// @brief Ends the phase when it goes out of scope: after the tasks, also
///        when the body threw.
struct PhaseEnd
{
    PhaseEnd()                           = default;
    PhaseEnd(const PhaseEnd&)            = delete ("ends the parallel phase once, when the adaptor call's scope exits");
    PhaseEnd& operator=(const PhaseEnd&) = delete ("ends the parallel phase once, when the adaptor call's scope exits");
    PhaseEnd(PhaseEnd&&)                 = delete ("ends the parallel phase once, when the adaptor call's scope exits");
    PhaseEnd& operator=(PhaseEnd&&)      = delete ("ends the parallel phase once, when the adaptor call's scope exits");
    ~PhaseEnd()
    {
        finalize_parallel_phase();
    }
};

/// @brief The body of the index forms: iteration numbers [r.begin(), r.end())
///        of the loop first, first + step, ... < last. The numbers are std::size_t: there can
///        be more of them than Index holds (an int loop from INT_MIN to INT_MAX).
template <typename Index, typename Function>
struct IndexBody
{
    Index           first;
    Index           step;
    const Function& f;

    void operator()(const oneapi::tbb::blocked_range<std::size_t>& r) const
    {
        run(r.begin(), r.end());
    }

    /// @brief f on the iterations [@p begin, @p end), not empty. The index steps as an Index, and
    ///        not past the last one: first + k * step in std::size_t would hide a contiguous walk
    ///        from the vectoriser, and a step past the last index can overflow.
    void run(std::size_t begin, std::size_t end) const
    {
        auto i = static_cast<Index>(static_cast<std::size_t>(first) + (begin * static_cast<std::size_t>(step)));
        for (std::size_t left = end - begin;;)
        {
            f(static_cast<Index>(i));
            if (--left == 0)
            {
                break;
            }
            i = static_cast<Index>(i + step);
        }
    }
};

/// @brief Iterations of first, first + step, ... < last (0 when empty). In std::size_t, modulo
///        2^64: last - first, or adding step - 1 to it, overflows an Index.
template <std::integral Index>
[[nodiscard]] constexpr std::size_t iterations(Index first, Index last, Index step) noexcept
{
    return last > first ? ((static_cast<std::size_t>(last) - static_cast<std::size_t>(first) - 1) /
                           static_cast<std::size_t>(step)) +
                              1
                        : 0;
}

/// @brief The arena use_tbb_for_library_teams(arena) named for the library's
///        teams; nullptr: the calling thread's own.
[[nodiscard]] inline std::atomic<oneapi::tbb::task_arena*>& team_arena() noexcept
{
    static std::atomic<oneapi::tbb::task_arena*> named{nullptr};
    return named;
}

/// @brief Pieces per node of the launch tree (enqueue_team_tree()).
inline constexpr int team_launch_fanout = 8;

/**
 * @brief Enqueues @p count tasks, each running @p body(), as a tree: the
 *        caller enqueues at most team_launch_fanout of them, and each of
 *        those first enqueues the rest of its piece the same way, then runs
 *        @p body.
 * @details A team's tasks were enqueued one after the other by the thread
 *          that opens it, and the team starts once the last has joined. On
 *          the GH200 CPU (4 sockets, 288 cores), a TBB enqueue cost 2.2 us
 *          at 128 threads and 3.9 us at 256: the 255 tasks of a team took
 *          1 ms to start, for about 0.2 ms of work, and the teams of
 *          finalize_parallel_phase() took 7 s of an 18 s run (zero_int64_1024,
 *          --multiply 3), where the std backend's pool, which wakes its
 *          workers with one store, took nothing. The tree hands them out in
 *          about log8(count) rounds of at most 8 enqueues. A task enqueues
 *          its piece before running @p body, which, for a team's task, waits
 *          for the team to start. An enqueue that throws (out of memory)
 *          leaves its piece out: the team starts without those tasks, after
 *          the join budget, as with tasks TBB starts late.
 * @param enqueue called with each task (a callable without arguments); it is
 *                copied into the tasks.
 * @param count   the tasks to enqueue (a team's n - 1).
 * @param body    copied into the tasks.
 */
template <typename Enqueue, typename Body>
void enqueue_team_tree(const Enqueue& enqueue, int count, const Body& body)
{
    const int pieces = std::min(count, team_launch_fanout);
    int       left   = count;
    for (int p = 0; p < pieces; ++p)
    {
        const int size = left / (pieces - p);
        left -= size;
        enqueue(
            [enqueue, body, size]
            {
                if (size > 1)
                {
                    try
                    {
                        enqueue_team_tree(enqueue, size - 1, body);
                    }
                    catch (...) // NOLINT(bugprone-empty-catch): the team starts without that piece
                    {
                    }
                }
                body();
            });
    }
}

/// @brief The library's teams' launcher (pmp::set_team_launcher()): @p count
///        tasks, each calling @p task(@p arg), in the arena the program named
///        (team_arena()), else in the calling thread's; enqueued as a tree
///        (enqueue_team_tree()).
/// @details NOT an arena of the library's own: the program's regions run in
///          the program's arena, each followed by a finalize_parallel_phase(),
///          and TBB's workers would leave one arena for the other and come
///          back at every phase -- a rank of a 144-thread region waited 2.5 ms
///          for its task to start, for 3 ms of work. The calling thread's
///          arena is the one its algorithms just ran in; a thread that is in
///          none gets TBB's default one, as its first algorithm would. The
///          tasks of the tree enqueue in the same arena as the caller: they
///          run in it.
inline void launch_team_tasks(int count, void (*task)(std::uint64_t), std::uint64_t arg)
{
    const auto body = [task, arg] { task(arg); };
    if (oneapi::tbb::task_arena* const named = team_arena().load(std::memory_order_acquire); named != nullptr)
    {
        enqueue_team_tree([named](auto&& t) { named->enqueue(std::forward<decltype(t)>(t)); }, count, body);
        return;
    }
#if TBB_INTERFACE_VERSION >= 12060
    enqueue_team_tree([](auto&& t) { oneapi::tbb::this_task_arena::enqueue(std::forward<decltype(t)>(t)); }, count,
                      body);
#else
    // No this_task_arena::enqueue before oneTBB 2021.6: an arena of TBB's default size.
    static oneapi::tbb::task_arena* const arena = new oneapi::tbb::task_arena(); // NOLINT: immortal, as the pool
    enqueue_team_tree([](auto&& t) { arena->enqueue(std::forward<decltype(t)>(t)); }, count, body);
#endif
}
} // namespace internal

/**
 * @brief Std backend: the library's own teams (the flush and compression
 *        pass of finalize_parallel_phase(), a re-chunk, a parallel
 *        initialisation) take their workers from TBB instead of the std
 *        backend's pool. Called by every adaptor call; once is enough, and
 *        a TBB program that writes the arrays by hand calls it itself.
 * @details Without it a TBB program runs two sets of threads, TBB's and the
 *          pool's: the pool's spin after each team (CHUNK_PMP_SPIN_US) on
 *          the cores TBB's threads need. TBB does not promise to run the
 *          tasks at once, so a team is made of those that started within
 *          CHUNK_PMP_JOIN_US (5 ms by default): the team of one, in the
 *          worst case, is still correct. Nothing for the serial backend.
 *          The tasks go to the arena of the thread that opens the team: the
 *          one its TBB algorithms run in. A program whose regions run in an
 *          explicit task_arena, with finalize_parallel_phase() called outside
 *          it, names that arena with the overload below.
 */
inline void use_tbb_for_library_teams()
{
    if constexpr (pmp::backend == pmp::BackendKind::std_threads)
    {
        static std::once_flag once;
        std::call_once(once, [] { (void)pmp::set_team_launcher(&internal::launch_team_tasks); });
    }
}

/**
 * @brief use_tbb_for_library_teams(), the library's teams launched in @p arena
 *        whatever thread opens them: the task_arena the program runs its
 *        regions in, so that TBB's workers stay in one arena from a region to
 *        the pass that follows it.
 * @param arena must outlive the library's use (the last array, the last
 *              finalize_parallel_phase()); the last call wins.
 */
inline void use_tbb_for_library_teams(oneapi::tbb::task_arena& arena)
{
    internal::team_arena().store(&arena, std::memory_order_release);
    use_tbb_for_library_teams();
}

/**
 * @brief A body that calls begin_parallel_phase() before every piece it runs,
 *        then @p body on it.
 * @details What the adaptor gives oneapi::tbb::parallel_for; for the body of a
 *          oneapi::tbb::parallel_for nested in an adaptor call, or of another
 *          TBB algorithm run between begin and finalize by hand. Holds a
 *          reference: @p body must outlive the algorithm.
 */
template <typename Body>
struct PhaseBody
{
    const Body& body;

    template <typename Range>
    void operator()(Range& r) const
    {
        begin_parallel_phase();
        body(r);
    }
};

/// @brief PhaseBody of @p body.
template <typename Body>
[[nodiscard]] PhaseBody<Body> phase_body(const Body& body) noexcept
{
    return PhaseBody<Body>{body};
}

/**
 * @brief oneapi::tbb::parallel_for(range, body, extra...) as one phase of the
 *        library: begin_parallel_phase() before every piece, then
 *        finalize_parallel_phase() once all are done.
 * @param range a TBB range (blocked_range, blocked_range2d, ...)
 * @param body  called with each piece, `body(Range&)` as TBB calls it
 * @param extra the partitioner and / or the task_group_context of
 *              oneapi::tbb::parallel_for, passed on as they are
 * @details Serial backend: body(a copy of @p range), on the calling thread,
 *          then finalize_parallel_phase().
 */
template <typename Range, typename Body, typename... Extra>
    requires(!std::integral<Range>)
void parallel_for(const Range& range, const Body& body, Extra&&... extra)
{
    static_assert(internal::backend_supported<Body>, SHRINK_TBB_ADAPTOR_OPENMP_REFUSED);
    if constexpr (pmp::backend == pmp::BackendKind::serial)
    {
        // The phase ends here too: a serial build's finalize_parallel_phase() drains the
        // zero_any family's backlog, which no write may reach again.
        const internal::PhaseEnd end;
        Range                    whole = range;
        body(whole);
        ((void)extra, ...);
    }
    else
    {
        shrink_array::tbb::use_tbb_for_library_teams();
        const internal::PhaseEnd end;
        oneapi::tbb::parallel_for(range, shrink_array::tbb::phase_body(body), std::forward<Extra>(extra)...);
    }
}

/**
 * @brief oneapi::tbb::parallel_for(first, last, step, f, extra...) as one
 *        phase of the library: f(i) for i = first, first + step, ... < last.
 * @param first first index
 * @param last  the indices stay below it
 * @param f     called as f(i), once per index
 * @param step  positive, as oneapi::tbb::parallel_for requires (std::invalid_argument otherwise)
 * @param extra partitioner and / or task_group_context
 * @details Run on a blocked_range of the iteration numbers (grain 1, as
 *          TBB's own index form): begin_parallel_phase() once per piece.
 *          Serial backend: every index in order, on the calling thread,
 *          then finalize_parallel_phase().
 */
template <std::integral Index, typename Function, typename... Extra>
    requires std::invocable<const Function&, Index>
void parallel_for(Index first, Index last, Index step, const Function& f, Extra&&... extra)
{
    static_assert(internal::backend_supported<Function>, SHRINK_TBB_ADAPTOR_OPENMP_REFUSED);
    if (step <= Index(0))
    {
        throw std::invalid_argument("shrink_array::tbb::parallel_for: step must be positive"); // as TBB
    }
    const std::size_t n = internal::iterations(first, last, step);
    if constexpr (pmp::backend == pmp::BackendKind::serial)
    {
        if (n == 0)
        {
            return; // no index, no phase, as the other backends
        }
        const internal::PhaseEnd end; // as the range form
        internal::IndexBody<Index, Function>{.first = first, .step = step, .f = f}.run(0, n);
        ((void)extra, ...);
    }
    else
    {
        if (n == 0)
        {
            return; // no task, no phase (TBB's index form does nothing either)
        }
        // Qualified: unqualified, argument-dependent lookup would also find
        // oneapi::tbb::parallel_for (blocked_range is TBB's), which wins the
        // overload resolution -- and the phase would neither begin nor end.
        shrink_array::tbb::parallel_for(oneapi::tbb::blocked_range<std::size_t>(0, n),
                                        internal::IndexBody<Index, Function>{.first = first, .step = step, .f = f},
                                        std::forward<Extra>(extra)...);
    }
}

/// @brief The index form with step 1: f(i) for i in [@p first, @p last).
template <std::integral Index, typename Function, typename... Extra>
    requires std::invocable<const Function&, Index>
void parallel_for(Index first, Index last, const Function& f, Extra&&... extra)
{
    tbb::parallel_for(first, last, Index(1), f, std::forward<Extra>(extra)...);
}

#undef SHRINK_TBB_ADAPTOR_OPENMP_REFUSED

} // namespace shrink_array::tbb
