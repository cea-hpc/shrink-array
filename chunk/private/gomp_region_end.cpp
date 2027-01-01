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
 * @file gomp_region_end.cpp
 * @brief The end of the program's parallel regions, seen without OMPT: libgomp's entry
 *        points, defined here in front of the runtime's.
 *
 * @details Compiled only with GCC's libgomp, without OMPT (chunk/CMakeLists.txt), in two builds:
 *            - without embedded compression (CHUNK_OPT_COMPRESS_AT_REGION_END): a compression
 *              pass at the regions' ends, as described below;
 *            - with it (CHUNK_OPT_AUTOMATIC_PHASES): the phase calls of phases.h, made as the
 *              OMPT tool makes them (region_events.h): begin_parallel_phase() by every
 *              thread of an outermost region, the deferred writes applied at its barriers, and
 *              finalize_parallel_phase() once the team has joined.
 *
 *          GCC turns `#pragma omp parallel` into a call to GOMP_parallel(), or to one of its
 *          combined forms, which returns once the team has joined. These definitions come
 *          first in the program's symbol search, call the runtime's (dlsym(RTLD_NEXT)), then
 *          run the compression pass: the program's regions are neither edited nor compiled
 *          differently. The pass runs only when all of these hold:
 *            - the region was an outermost one (no thread of an enclosing team is writing);
 *            - it is not one of a compression pass, which suspends the observation as it does
 *              the OMPT callbacks (OMPTcc), nor of a re-chunk's rebuild (g_in_rechunk_rebuild);
 *              a pmp::team opened by the program counts;
 *            - the program's main thread opened it: another thread's region, which may never
 *              touch an array (a threaded BLAS called from a std::thread), says nothing of
 *              what the main thread's code is writing;
 *            - enough chunks are queued to pay for a team.
 *
 *          Without the pass, a region costs two thread-local reads and a clock read more.
 */

#include <algorithm> // std::max, std::min
#include <atomic>    // std::atomic (phase_guard::teams::arrays_exist)
#include <bit>       // std::bit_cast (dlsym's result)
#include <chrono>    // std::chrono::steady_clock (the look at the lists, spaced out)
#include <cstdlib>   // std::getenv (CHUNK_COMPRESS_AT_REGION_END)
#include <dlfcn.h>   // dlsym, dladdr
#include <omp.h>     // omp_get_level, omp_get_num_teams

#include "chunk/config.h"  // chunk_config::compress_at_region_end
#include "region_events.h" // region_ends, thread_begins, barrier_of_phase

#include "chunk/internal/invariant_check.h"      // CHUNK_INVARIANT_FAILED
#include "chunk/internal/phase_guard.h"          // phase_guard::teams::arrays_exist
#include "chunk/internal/pmp_chunk.h"            // CHUNK_PMP_MAX_THREADS
#include "chunk/internal/type_state_registry.h"  // TypeStateRegistry::queued_candidates
#include "chunk/log.h"                           // CHUNK_LOG
#include "chunk/phases.h"                        // compress_all, check_region_end_hook
#include "fast_allocators/internal/os_process.h" // os::thread_id, os::process_id

namespace shrink_array
{
namespace
{

/// @brief CHUNK_COMPRESS_AT_REGION_END=0 turns the pass off for a run.
[[nodiscard]] bool region_end_enabled() noexcept
{
    static const bool on = []
    {
        const char* env = std::getenv("CHUNK_COMPRESS_AT_REGION_END");
        return env == nullptr || env[0] != '0';
    }();
    return on;
}

/// @brief Is the calling thread the program's main one?
[[nodiscard]] bool on_main_thread() noexcept
{
    thread_local const bool is_main = ::fast_alloc::os::thread_id() == ::fast_alloc::os::process_id();
    return is_main;
}

/// @brief The end of a region the calling thread opened: the pass, if it is due.
void region_end()
{
    if (omp_get_level() != 0 || !region_events::region_may_be_phase() ||
        !phase_guard::teams::arrays_exist.load(std::memory_order_acquire) || !on_main_thread() ||
        omp_get_num_teams() > 1 || !region_end_enabled())
    {
        return;
    }

    // Counting reads one list header per rank and type, lines the writers own. A look is
    // followed by 50 times its cost without one: 2 % of a program of tiny regions. 10 ms at
    // most: a main thread preempted during a look would measure the preemption, and put the
    // next look off by seconds.
    // Main thread only: plain statics.
    using Clock = std::chrono::steady_clock;
    static Clock::time_point next_look{};
    const auto               before = Clock::now();
    if (before < next_look)
    {
        return;
    }
    // Below a few chunks per thread the team costs more than the buffers it frees.
    const std::size_t enough = 4 * static_cast<std::size_t>(std::max(1, CHUNK_PMP_MAX_THREADS));
    // Without write_marking nothing is queued to count: the pass finds its chunks itself.
    const bool due =
        !chunk_config::write_marking || Singleton<TypeStateRegistry>::get_ref().queued_candidates() >= enough;
    const auto after = Clock::now();
    next_look        = after + std::min<Clock::duration>(50 * (after - before), std::chrono::milliseconds(10));
    if (due)
    {
        region_events::region_ends();
        if constexpr (!chunk_config::write_marking)
        {
            // The pass scanned every chunk that has a buffer, uniform or not: it is spaced out by
            // 20 times its own cost (5 % of the run), 1 s at most: a pass longer than 50 ms
            // weighs more.
            const auto done = Clock::now();
            next_look       = done + std::min<Clock::duration>(20 * (done - after), std::chrono::seconds(1));
        }
    }
}

/// @brief The runtime's own @p name, behind ours in the symbol search.
template <typename Fn>
[[nodiscard]] Fn* runtime_entry(const char* name)
{
    void* const next = ::dlsym(RTLD_NEXT, name);
    if (next == nullptr)
    {
        CHUNK_INVARIANT_FAILED("{} not found behind the chunk library's: libgomp linked statically? Build the "
                               "library with CHUNK_PHASES=manual",
                               name);
    }
    return std::bit_cast<Fn*>(next); // POSIX: dlsym() returns functions as void*
}

// ── Automatic phases: compression inside the regions ─────────────────────────

/// @brief The calling thread runs the body of a region the library made a phase.
thread_local bool in_phase = false;

/// @brief The calling thread's deferred writes applied: before it waits on a barrier, so that they
///        are visible after it, and after it. As the OMPT tool's on_barrier_end().
void at_barrier()
{
    if constexpr (build_config::automatic_phases)
    {
        if (in_phase && g_need_flush_deferred && region_events::barrier_of_phase())
        {
            finalize_barrier_phase();
        }
    }
}

/// @brief at_barrier() once the runtime's barrier has returned.
struct AfterBarrier
{
    AfterBarrier() = default;
    ~AfterBarrier()
    {
        at_barrier();
    }
    AfterBarrier(const AfterBarrier&)            = delete ("a scope guard: a copy would run the barrier work twice");
    AfterBarrier& operator=(const AfterBarrier&) = delete ("a scope guard: a copy would run the barrier work twice");
    AfterBarrier(AfterBarrier&&)                 = delete ("a scope guard: a copy would run the barrier work twice");
    AfterBarrier& operator=(AfterBarrier&&)      = delete ("a scope guard: a copy would run the barrier work twice");
};

/// @brief internal::t_first_use of a foreign region's threads (region_events.h): the region is a
///        phase from the first use of an array.
/// @param begin also begin the phase on the calling thread (false: the program's own
///        begin_parallel_phase() is doing it).
void foreign_first_use(bool begin)
{
    (void)region_events::foreign::note_used();
    in_phase = begin ? region_events::thread_begins() : true;
}

/// @brief A region of the program: its body, and what the library does around it.
class Region
{
  public:
    using Body = void (*)(void*);

    Region(Body body, void* data) noexcept
        : body_(body)
        , data_(data)
        , is_phase_(build_config::automatic_phases && omp_get_level() == 0 && region_events::region_may_be_phase())
        , in_open_phase_(build_config::automatic_phases && in_phase && omp_get_active_level() == 0 &&
                         region_events::region_may_be_phase())
        , foreign_(is_phase_ && region_events::foreign::open())
    {
    }

    /// @brief What the runtime's threads run, and its argument.
    [[nodiscard]] Body body() const noexcept
    {
        if (is_phase_)
        {
            return foreign_ ? &run_foreign : &run_phase;
        }
        return in_open_phase_ ? &run_in_open_phase : body_;
    }
    [[nodiscard]] void* data() noexcept
    {
        return is_phase_ || in_open_phase_ ? this : data_;
    }

    /// @brief The team has joined.
    void end() const
    {
        if constexpr (chunk_config::compress_at_region_end)
        {
            region_end();
        }
        else if (foreign_)
        {
            // The end of a phase only if one of its threads used an array.
            if (region_events::foreign::close())
            {
                region_events::region_ends();
            }
        }
        else if (is_phase_)
        {
            // Another host thread took level 0 while the region ran: it may be writing, and the
            // region was none of the arrays' business. No phase ends here; the ranks its threads
            // took at their start are free again.
            if (region_events::foreign::end_is_foreign())
            {
                phase_guard::teams::release_ranks();
                return;
            }
            region_events::region_ends();
        }
    }

  private:
    static void run_phase(void* self)
    {
        const auto& region = *static_cast<const Region*>(self);
        in_phase           = region_events::thread_begins();
        region.body_(region.data_);
        at_barrier(); // the region's own, implicit: the runtime's, after this
        in_phase = false;
        region_events::thread_ends();
    }

    /// @brief A foreign region (region_events.h): no phase begins until the thread uses an array.
    static void run_foreign(void* self)
    {
        const auto& region = *static_cast<const Region*>(self);
        region_events::thread_ends();
        internal::t_first_use = &foreign_first_use;
        region.body_(region.data_);
        internal::t_first_use = nullptr;
        if (in_phase)
        {
            at_barrier(); // as run_phase()
        }
        in_phase = false;
        region_events::thread_ends();
    }

    /// @brief A region inside a phase whose region has one thread (`if(0)`, `num_threads(1)`): its
    ///        team is the active one, and its workers have begun nothing yet. The phase ends with
    ///        the outer region.
    static void run_in_open_phase(void* self)
    {
        const auto& region = *static_cast<const Region*>(self);
        region_events::thread_begins();
        region.body_(region.data_);
        region_events::thread_ends();
    }

    Body  body_;
    void* data_;
    bool  is_phase_;      ///< an outermost region: a phase
    bool  in_open_phase_; ///< nested in one, no team of several threads around it
    bool  foreign_;       ///< an outermost region that is no phase until a thread uses an array
};

} // namespace

void check_region_end_hook()
{
    static const char here = 0; // any address of this object
    // Whose GOMP_parallel do the program's calls reach? Ours if it is in the object this
    // function is in (the program, or the shared chunk library).
    void* const first = ::dlsym(RTLD_DEFAULT, "GOMP_parallel");
    Dl_info     theirs{};
    Dl_info     ours{};
    if (first == nullptr || ::dladdr(first, &theirs) == 0 || ::dladdr(&here, &ours) == 0 ||
        theirs.dli_fbase != ours.dli_fbase)
    {
        if constexpr (build_config::automatic_phases)
        {
            CHUNK_INVARIANT_FAILED("the program's parallel regions are not seen (GOMP_parallel comes from {}): without "
                                   "the phase calls the library makes there, deferred writes would replay late "
                                   "(wrong values). Link the chunk library before it, or build without "
                                   "CHUNK_PHASES=auto",
                                   theirs.dli_fname != nullptr ? theirs.dli_fname : "an unknown object");
        }
        CHUNK_LOG(warn, general,
                  "the end of the parallel regions is not seen (GOMP_parallel comes from {}): nothing is compressed "
                  "until the program calls shrink_array::compress_all()",
                  theirs.dli_fname != nullptr ? theirs.dli_fname : "an unknown object");
    }
}

} // namespace shrink_array

// The names and signatures are libgomp's ABI (libgomp/libgomp_g.h), unchanged since GCC 4.9,
// 6 (the nonmonotonic dynamic and guided loops) and 9 (the nonmonotonic runtime loops, the
// reductions, GOMP_taskwait_depend).
// NOLINTBEGIN(bugprone-reserved-identifier,readability-identifier-naming)
#define CHUNK_GOMP_ENTRY(name) static auto* const real = shrink_array::runtime_entry<decltype(name)>(#name)

extern "C"
{
    using GompBody = void (*)(void*);

    void GOMP_parallel(GompBody body, void* data, unsigned num_threads, unsigned flags)
    {
        CHUNK_GOMP_ENTRY(GOMP_parallel);
        shrink_array::Region region(body, data);
        real(region.body(), region.data(), num_threads, flags);
        region.end();
    }

    unsigned GOMP_parallel_reductions(GompBody body, void* data, unsigned num_threads, unsigned flags)
    {
        CHUNK_GOMP_ENTRY(GOMP_parallel_reductions);
        shrink_array::Region region(body, data);
        const unsigned       team = real(region.body(), region.data(), num_threads, flags);
        region.end();
        return team;
    }

    void GOMP_parallel_sections(GompBody body, void* data, unsigned num_threads, unsigned count, unsigned flags)
    {
        CHUNK_GOMP_ENTRY(GOMP_parallel_sections);
        shrink_array::Region region(body, data);
        real(region.body(), region.data(), num_threads, count, flags);
        region.end();
    }

// A combined loop with a chunk size, and one without (the runtime schedules).
#define CHUNK_GOMP_LOOP(name) /* long: libgomp's ABI */                                                          \
    void name(GompBody body, void* data, unsigned num_threads, long start, long end, long incr, long chunk_size, \
              unsigned flags)                                                                                    \
    {                                                                                                            \
        CHUNK_GOMP_ENTRY(name);                                                                                  \
        shrink_array::Region region(body, data);                                                                 \
        real(region.body(), region.data(), num_threads, start, end, incr, chunk_size, flags);                    \
        region.end();                                                                                            \
    }
#define CHUNK_GOMP_LOOP_RUNTIME(name) /* long: libgomp's ABI */                                                 \
    void name(GompBody body, void* data, unsigned num_threads, long start, long end, long incr, unsigned flags) \
    {                                                                                                           \
        CHUNK_GOMP_ENTRY(name);                                                                                 \
        shrink_array::Region region(body, data);                                                                \
        real(region.body(), region.data(), num_threads, start, end, incr, flags);                               \
        region.end();                                                                                           \
    }

    CHUNK_GOMP_LOOP(GOMP_parallel_loop_static)
    CHUNK_GOMP_LOOP(GOMP_parallel_loop_dynamic)
    CHUNK_GOMP_LOOP(GOMP_parallel_loop_guided)
    CHUNK_GOMP_LOOP(GOMP_parallel_loop_nonmonotonic_dynamic)
    CHUNK_GOMP_LOOP(GOMP_parallel_loop_nonmonotonic_guided)
    CHUNK_GOMP_LOOP_RUNTIME(GOMP_parallel_loop_runtime)
    CHUNK_GOMP_LOOP_RUNTIME(GOMP_parallel_loop_nonmonotonic_runtime)
    CHUNK_GOMP_LOOP_RUNTIME(GOMP_parallel_loop_maybe_nonmonotonic_runtime)

#if CHUNK_OPT_AUTOMATIC_PHASES
    // The barriers of a region, explicit and at the end of a worksharing construct, and the
    // task synchronisations: GCC compiles each into one of these calls.
    #define CHUNK_GOMP_BARRIER(result, name)        \
        result name()                               \
        {                                           \
            CHUNK_GOMP_ENTRY(name);                 \
            shrink_array::at_barrier();             \
            const shrink_array::AfterBarrier after; \
            return real();                          \
        }
    CHUNK_GOMP_BARRIER(void, GOMP_barrier)
    CHUNK_GOMP_BARRIER(bool, GOMP_barrier_cancel)
    CHUNK_GOMP_BARRIER(void, GOMP_loop_end)
    CHUNK_GOMP_BARRIER(bool, GOMP_loop_end_cancel)
    CHUNK_GOMP_BARRIER(void, GOMP_sections_end)
    CHUNK_GOMP_BARRIER(bool, GOMP_sections_end_cancel)
    CHUNK_GOMP_BARRIER(void, GOMP_taskwait)
    CHUNK_GOMP_BARRIER(void, GOMP_taskgroup_end)
    #undef CHUNK_GOMP_BARRIER

    void GOMP_taskwait_depend(void** depend)
    {
        CHUNK_GOMP_ENTRY(GOMP_taskwait_depend);
        shrink_array::at_barrier();
        real(depend);
        shrink_array::at_barrier();
    }

    void GOMP_workshare_task_reduction_unregister(bool cancelled)
    {
        CHUNK_GOMP_ENTRY(GOMP_workshare_task_reduction_unregister);
        shrink_array::at_barrier();
        real(cancelled);
        shrink_array::at_barrier();
    }

    void GOMP_single_copy_end(void* data)
    {
        CHUNK_GOMP_ENTRY(GOMP_single_copy_end);
        shrink_array::at_barrier();
        real(data);
        shrink_array::at_barrier();
    }
#endif
}
#undef CHUNK_GOMP_LOOP_RUNTIME
#undef CHUNK_GOMP_LOOP
#undef CHUNK_GOMP_ENTRY
// NOLINTEND(bugprone-reserved-identifier,readability-identifier-naming)
