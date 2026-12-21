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

/**
 * @file gomp_region_end.cpp
 * @brief The end of the program's parallel regions, seen without OMPT: libgomp's entry
 *        points, defined here in front of the runtime's.
 *
 * @details Compiled only with GCC's libgomp, without OMPT, in a build without embedded
 *          compression (chunk/CMakeLists.txt, CHUNK_OPT_COMPRESS_AT_REGION_END).
 *
 *          GCC turns `#pragma omp parallel` into a call to GOMP_parallel(), or to one of its
 *          combined forms, which returns once the team has joined. These definitions come
 *          first in the program's symbol search, call the runtime's (dlsym(RTLD_NEXT)), then
 *          run the compression pass: the program's regions are neither edited nor compiled
 *          differently. The pass runs only when all of these hold:
 *            - the region was an outermost one (no thread of an enclosing team is writing);
 *            - it is the program's, not a team of the library, which may be in the middle of
 *              a re-chunk or an initialisation (pmp::detail::LibraryTeam);
 *            - the program's main thread opened it: another thread's region, which may never
 *              touch an array (a threaded BLAS called from a std::thread), says nothing of
 *              what the main thread's code is writing;
 *            - enough chunks are queued to pay for a team.
 *
 *          Without the pass, a region costs two thread-local reads and a clock read more.
 */

#include <algorithm>     // std::max, std::min
#include <atomic>        // std::atomic (phase_guard::teams::arrays_exist)
#include <bit>           // std::bit_cast (dlsym's result)
#include <chrono>        // std::chrono::steady_clock (the look at the lists, spaced out)
#include <cstdlib>       // std::getenv (CHUNK_COMPRESS_AT_REGION_END)
#include <dlfcn.h>       // dlsym, dladdr
#include <omp.h>         // omp_get_level, omp_get_num_teams
#include <sys/syscall.h> // SYS_gettid
#include <unistd.h>      // getpid, syscall

#include "chunk/config.h"                       // chunk_config::compress_at_region_end
#include "chunk/internal/invariant_check.h"     // CHUNK_INVARIANT_FAILED
#include "chunk/internal/phase_guard.h"         // phase_guard::teams::arrays_exist
#include "chunk/internal/pmp_chunk.h"           // CHUNK_PMP_MAX_THREADS
#include "chunk/internal/type_state_registry.h" // TypeStateRegistry::queued_candidates
#include "chunk/log.h"                          // CHUNK_LOG
#include "chunk/phases.h"                       // compress_all, check_region_end_hook
#include "fast_allocators/internal/pmp_loops.h" // pmp::detail::in_library_team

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
    thread_local const bool is_main = ::syscall(SYS_gettid) == static_cast<long>(::getpid());
    return is_main;
}

/// @brief The end of a region the calling thread opened: the pass, if it is due.
void region_end()
{
    if (omp_get_level() != 0 || fast_alloc::pmp::detail::in_library_team() ||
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
        compress_all();
        if constexpr (!chunk_config::write_marking)
        {
            // The pass scanned every chunk that has a buffer, uniform or not: it is spaced out by
            // its own cost, to 5 % of the run at most.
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
                               "library with CHUNK_COMPRESS_AT_REGION_END=OFF",
                               name);
    }
    return std::bit_cast<Fn*>(next); // POSIX: dlsym() returns functions as void*
}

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
        CHUNK_LOG(warn, general,
                  "the end of the parallel regions is not seen (GOMP_parallel comes from {}): nothing is compressed "
                  "until the program calls shrink_array::compress_all()",
                  theirs.dli_fname != nullptr ? theirs.dli_fname : "an unknown object");
    }
}

} // namespace shrink_array

// The names and signatures are libgomp's ABI (libgomp/libgomp_g.h), unchanged since GCC 4.9,
// 6 (the nonmonotonic ones) and 9 (the reductions).
// NOLINTBEGIN(bugprone-reserved-identifier,readability-identifier-naming)
#define CHUNK_GOMP_ENTRY(name) static auto* const real = shrink_array::runtime_entry<decltype(name)>(#name)

extern "C"
{
    using GompBody = void (*)(void*);

    void GOMP_parallel(GompBody body, void* data, unsigned num_threads, unsigned flags)
    {
        CHUNK_GOMP_ENTRY(GOMP_parallel);
        real(body, data, num_threads, flags);
        shrink_array::region_end();
    }

    unsigned GOMP_parallel_reductions(GompBody body, void* data, unsigned num_threads, unsigned flags)
    {
        CHUNK_GOMP_ENTRY(GOMP_parallel_reductions);
        const unsigned team = real(body, data, num_threads, flags);
        shrink_array::region_end();
        return team;
    }

    void GOMP_parallel_sections(GompBody body, void* data, unsigned num_threads, unsigned count, unsigned flags)
    {
        CHUNK_GOMP_ENTRY(GOMP_parallel_sections);
        real(body, data, num_threads, count, flags);
        shrink_array::region_end();
    }

// A combined loop with a chunk size, and one without (the runtime schedules).
#define CHUNK_GOMP_LOOP(name)                                                                                    \
    void name(GompBody body, void* data, unsigned num_threads, long start, long end, long incr, long chunk_size, \
              unsigned flags)                                                                                    \
    {                                                                                                            \
        CHUNK_GOMP_ENTRY(name);                                                                                  \
        real(body, data, num_threads, start, end, incr, chunk_size, flags);                                      \
        shrink_array::region_end();                                                                              \
    }
#define CHUNK_GOMP_LOOP_RUNTIME(name)                                                                           \
    void name(GompBody body, void* data, unsigned num_threads, long start, long end, long incr, unsigned flags) \
    {                                                                                                           \
        CHUNK_GOMP_ENTRY(name);                                                                                 \
        real(body, data, num_threads, start, end, incr, flags);                                                 \
        shrink_array::region_end();                                                                             \
    }

    CHUNK_GOMP_LOOP(GOMP_parallel_loop_static)
    CHUNK_GOMP_LOOP(GOMP_parallel_loop_dynamic)
    CHUNK_GOMP_LOOP(GOMP_parallel_loop_guided)
    CHUNK_GOMP_LOOP(GOMP_parallel_loop_nonmonotonic_dynamic)
    CHUNK_GOMP_LOOP(GOMP_parallel_loop_nonmonotonic_guided)
    CHUNK_GOMP_LOOP_RUNTIME(GOMP_parallel_loop_runtime)
    CHUNK_GOMP_LOOP_RUNTIME(GOMP_parallel_loop_nonmonotonic_runtime)
    CHUNK_GOMP_LOOP_RUNTIME(GOMP_parallel_loop_maybe_nonmonotonic_runtime)
}
#undef CHUNK_GOMP_LOOP_RUNTIME
#undef CHUNK_GOMP_LOOP
#undef CHUNK_GOMP_ENTRY
// NOLINTEND(bugprone-reserved-identifier,readability-identifier-naming)
