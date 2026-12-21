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
 * @file manage_ompt.cpp
 * @brief OMPT tool wiring the chunk library into the OpenMP runtime.
 *
 * Compiled as a real tool only under `CHUNK_OPT_OMPT`.
 * The runtime discovers it through ompt_start_tool(), which registers four
 * callbacks; each of them maps a point of the OpenMP lifecycle onto one of the
 * phase transitions declared in chunk/phases.h, so an application built
 * this way needs no explicit call at all.
 *
 * In any other build this file only defines `g_ompt_suspended{1}` (callbacks
 * permanently suspended: none exists); the application drives the phase
 * transitions itself (see phases.h).
 *
 * @see chunk/phases.h for the semantics of the phase transitions.
 */

#include <array>       // std::array
#include <algorithm>   // std::min (the ompt=info report)
#include <atomic>      // std::atomic, std::memory_order
#include <chrono>      // the ompt=info report: time spent flushing
#include <cstdint>     // std::uint64_t
#include <cstdlib>     // std::getenv (CHUNK_REQUIRE_OMPT)
#include <cstring>     // std::strlen (the refused callbacks' list)
#include <format>      // std::format_to_n (the same list)
#include <string_view> // std::string_view (the CHUNK_REQUIRE_OMPT messages)

#include "chunk/config.h"                   // g_ompt_suspended (defined here), chunk_config::is_shrink_enabled
#include "chunk/internal/singleton.h"       // Singleton
#include "chunk/phases.h"                   // begin_parallel_phase, finalize_parallel_phase, finalize_barrier_phase
#include "chunk/internal/pmp_chunk.h"       // g_fast_omp_rank, CHUNK_PMP_IN_PARALLEL_REGION, CHUNK_PMP_MAX_THREADS
#include "chunk/log.h"                      // CHUNK_LOG, CHUNK_LOG_ALWAYS
#include "chunk/internal/invariant_check.h" // CHUNK_INVARIANT_FAILED (CHUNK_REQUIRE_OMPT)
#include "chunk/internal/phase_guard.h"     // phase_guard::teams (one top-level team at a time)

#include "chunk/internal/type_state_registry.h" // TypeStateRegistry
#include "chunk/internal/churn_counters.h"      // churn::note_phase_end

#if CHUNK_OPT_OMPT
    #include <omp-tools.h> // ompt_set_callback, ompt_start_tool_result_t
#endif

// Stays a directive: it gates the WHOLE translation unit -- the global switch
// below and every callback -- so there is no statement for an `if constexpr` to
// sit in. A build without OMPT compiles only the stand-ins of the #else branch.
#if CHUNK_OPT_OMPT

    // Directive, like type_state_registry.cpp's: a std-alloc build does not put
    // fast_allocators/public on the include path at all.
    #if !CHUNK_OPT_STD_ALLOC
        #include "fast_allocators/internal/static_const_array.h" // SizeClassLadder::clear_free_batch
    #endif

/**
 * @brief Suspension counter of the OMPT callbacks, 0 (active) at start in
 *        this build.
 *
 * Every callback returns immediately while it is non-zero, which lets a
 * program suspend the embedded compression hooks at runtime (e.g. around a
 * region that must not trigger a flush) without unregistering the tool. A
 * counter, not a flag: see its declaration in chunk/config.h.
 */
shrink_array::OmptSuspendCounter shrink_array::g_ompt_suspended{0}; // 0 = callbacks active

namespace
{
/// @brief What ompt_initialize() managed to install, for check_ompt_tool_loaded().
/// @details 0: ompt_initialize never ran (the runtime did not load the tool);
///          1: it ran and every callback was accepted; 2: it ran but
///          ompt_set_callback was missing or refused a callback.
std::atomic<int> g_ompt_tool_state{0};
/// @brief The callbacks the runtime refused (state 2), for the warning.
char g_ompt_refused[128] = "";
} // namespace

// ── ompt=info: what the sync-region callback does, counted ───────────────────
//
// Measurement only. Off unless CHUNK_LOG sets ompt to info (read once, in
// ompt_initialize, before any team exists): one load of a plain bool per
// callback. On: each thread owns one 128-byte-aligned slot, claimed once, and
// is its only writer -- no shared cache line, no read-modify-write, and no
// OpenMP API call from inside a callback. Read at ompt_finalize, after the
// runtime has shut its threads down.
namespace
{
constexpr int ompt_kinds     = 11; // ompt_sync_region_t values 1..10
constexpr int ompt_max_slots = 1024;

bool g_ompt_stats = false;

/// Per [kind][endpoint: 0 begin, 1 end].
using OmptCounters = std::array<std::array<std::atomic<std::uint64_t>, 2>, ompt_kinds>;

struct alignas(128) OmptSyncSlot
{
    OmptCounters calls;
    OmptCounters flush_calls;
    OmptCounters skipped_flag;
    OmptCounters flushed;
    OmptCounters flush_ns;
};

std::array<OmptSyncSlot, ompt_max_slots> g_ompt_slots;
std::atomic<int>                         g_ompt_next_slot{0};
thread_local OmptSyncSlot*               t_ompt_slot = nullptr;

OmptSyncSlot* ompt_my_slot() noexcept
{
    if (t_ompt_slot == nullptr)
    {
        const int slot_idx = g_ompt_next_slot.fetch_add(1, std::memory_order_relaxed); // once per thread
        if (slot_idx >= ompt_max_slots)
        {
            return nullptr;
        }
        t_ompt_slot = &g_ompt_slots[slot_idx];
    }
    return t_ompt_slot;
}

/// Single-writer increment: the slot belongs to the calling thread.
void ompt_bump(std::atomic<std::uint64_t>& counter, std::uint64_t delta = 1) noexcept
{
    counter.store(counter.load(std::memory_order_relaxed) + delta, std::memory_order_relaxed);
}

const char* ompt_kind_name(int kind) noexcept
{
    switch (kind)
    {
        case 1:
            return "barrier";
        case 2:
            return "barrier_implicit";
        case 3:
            return "barrier_explicit";
        case 4:
            return "barrier_implementation";
        case 5:
            return "taskwait";
        case 6:
            return "taskgroup";
        case 7:
            return "reduction";
        case 8:
            return "barrier_implicit_workshare";
        case 9:
            return "barrier_implicit_parallel";
        case 10:
            return "barrier_teams";
        default:
            return "?";
    }
}

void ompt_finalize(ompt_data_t*)
{
    if (!g_ompt_stats)
    {
        return;
    }
    // ompt=info asked for it: a report, written in full.
    const int nslots = std::min(g_ompt_next_slot.load(std::memory_order_acquire), ompt_max_slots);
    CHUNK_LOG_ALWAYS(ompt, "sync: {} threads seen. Per sync-region kind and endpoint, summed over threads:", nslots);
    CHUNK_LOG_ALWAYS(ompt, "sync: {:<27} {:<5} {:>12} {:>12} {:>12} {:>12} {:>10} {:>10}", "kind", "end", "calls",
                     "flush_tried", "skip_flag", "flushed", "flush_ms", "max_thr_ms");
    for (int k = 0; k < ompt_kinds; ++k)
    {
        for (int e = 0; e < 2; ++e)
        {
            std::uint64_t calls = 0, tried = 0, skip = 0, fl = 0, ns = 0, ns_max = 0;
            for (int s = 0; s < nslots; ++s)
            {
                const auto& sl = g_ompt_slots[s];
                calls += sl.calls[k][e].load(std::memory_order_relaxed);
                tried += sl.flush_calls[k][e].load(std::memory_order_relaxed);
                skip += sl.skipped_flag[k][e].load(std::memory_order_relaxed);
                fl += sl.flushed[k][e].load(std::memory_order_relaxed);
                const std::uint64_t flush_ns = sl.flush_ns[k][e].load(std::memory_order_relaxed);
                ns += flush_ns;
                ns_max = flush_ns > ns_max ? flush_ns : ns_max;
            }
            if (calls == 0)
            {
                continue;
            }
            CHUNK_LOG_ALWAYS(ompt, "sync: {:<27} {:<5} {:>12} {:>12} {:>12} {:>12} {:>10.1f} {:>10.1f}",
                             ompt_kind_name(k), e == 0 ? "begin" : "end", calls, tried, skip, fl,
                             static_cast<double>(ns) * 1e-6, static_cast<double>(ns_max) * 1e-6);
        }
    }
}

/**
 * @brief `ompt_callback_implicit_task`: start/end of a thread's implicit task.
 *
 * Runs on EVERY thread of the team (as the sync-region callback does). The
 * `ompt_scope_begin` endpoint seeds the thread-local rank cache via
 * shrink_array::begin_parallel_phase(). The `ompt_scope_end` endpoint, and a
 * begin while the callbacks are suspended, clear it (-1): the next
 * get_thr_rank_fast() recomputes it. Otherwise a thread coming back from a
 * nested (serialised) region would keep the inner rank 0, and a region run
 * while suspended the previous region's rank -- sharing another rank's
 * candidate list and deferred-op queue.
 *
 * @param endpoint Which side of the implicit task is being reported.
 */
void on_implicit_task(ompt_scope_endpoint_t endpoint, ompt_data_t*, ompt_data_t*, unsigned int, unsigned int, int flags)
{
    // The INITIAL task is the program's own thread, not a parallel region: no
    // phase to begin, and the rank cache is recomputed on demand. Do not seed
    // it here: libomp reports it from inside the program's first OpenMP call,
    // which can be the omp_get_max_threads() of chunk_thread_capacity()'s
    // static initialiser; begin_parallel_phase() -> CHUNK_PMP_THREAD_RANK ->
    // chunk_thread_capacity() would re-enter that initialisation
    // (recursive_init_error at start-up).
    if ((flags & ompt_task_initial) != 0)
    {
        return;
    }
    if (endpoint != ompt_scope_begin || shrink_array::g_ompt_suspended.load(std::memory_order_relaxed) != 0)
    {
        shrink_array::g_fast_omp_rank = -1; // recomputed on the next get_thr_rank_fast()
        return;
    }
    // A thread the arrays have no rank for -- in a second ACTIVE level, or past
    // the thread capacity -- may run code that never touches them (a threaded
    // BLAS, a solver's inner team): seeding its rank here would stop the
    // program (chunk_pmp_library_rank, chunk_pmp_checked_rank). Left at -1:
    // its first access to an array stops it, in get_thr_rank_fast(), with the
    // same message.
    if (omp_get_active_level() > 1 || shrink_array::chunk_pmp_library_rank() >= shrink_array::chunk_thread_capacity())
    {
        shrink_array::g_fast_omp_rank = -1;
        return;
    }
    // ompt_scope_begin is the start of the thread's work in the parallel region:
    // seed the thread-local rank cache (and arm the phase guard).
    shrink_array::begin_parallel_phase();
}

/// @brief Marks, in a region's tool data, a region counted as top-level.
constexpr std::uint64_t outer_region_tag = 0x5348524bU; // "SHRK"

/// @brief The top-level regions the calling thread has open: more than one in a host `teams`.
thread_local int t_outer_depth = 0;

/**
 * @brief `ompt_callback_parallel_begin`: a team is about to start.
 *
 * Counts the TOP-LEVEL regions (the encountering task at level 0), which the
 * library allows one at a time (phase_guard::teams): a second one, begun by
 * another host thread while the first runs, stops the program. Counted whatever
 * the suspension (the library's own regions start at serial points, when no
 * other top-level region runs), tagged in the region's tool data so that
 * on_parallel_end uncounts exactly those.
 *
 * A host `teams` region is not a level: the league, the region libomp opens for
 * each team and the `parallel` regions inside it all begin at level 0, on the
 * team's initial thread, which is the encountering thread for team 0. Only a
 * thread's outermost one is counted, so that a league of one team runs; the
 * second team of a larger league, on another thread, is refused as any second
 * top-level team. All are tagged: the end of a `parallel` inside the league is
 * a phase boundary like another.
 *
 * Pre-reserving the candidate lists
 * here would be useless: the passes empty them with clear(), which keeps their
 * capacity.
 */
void on_parallel_begin(ompt_data_t*, const ompt_frame_t*, ompt_data_t* parallel_data, unsigned int, int, const void*)
{
    if (parallel_data != nullptr && omp_get_level() == 0)
    {
        parallel_data->value = outer_region_tag;
        if (t_outer_depth++ == 0)
        {
            shrink_array::phase_guard::teams::outer_team_begin();
        }
    }
}

/**
 * @brief The chunk library's part of `ompt_callback_parallel_end`.
 *
 * The library's main phase boundary: flushes the deferred writes through
 * shrink_array::finalize_parallel_phase(), then compresses the candidates
 * accumulated during the region. Both steps are suppressed during a
 * chunk-level rechunk rebuild (`g_in_rechunk_rebuild`); see the inline comments.
 */
void parallel_end_chunk_work()
{
    shrink_array::churn::note_phase_end(); // one compression phase (churn_counters.h)
    // Vector-mode build: chunk lib is inactive, nothing to finalize.
    if constexpr (!shrink_array::chunk_config::is_shrink_enabled)
    {
        return;
    }

    // During the chunk-level rechunk rebuild, skip the DEFERRED FLUSH: the
    // rebuild drives the deferred write path inside its own parallel region, and
    // flushing those half-applied ops here corrupts grow regions spanning several
    // old chunks (rechunk_to flushes them afterwards, at a quiescent point).
    const bool in_rebuild = shrink_array::g_in_rechunk_rebuild.load(std::memory_order_acquire);
    if (shrink_array::g_need_flush_deferred && !in_rebuild)
    {
        shrink_array::finalize_parallel_phase();
    }

    // During the rebuild, ALSO skip block compression. The rebuild writes tmp's
    // new chunks inside its own parallel region; compressing them here (before
    // rechunk_to's quiescent flush/drop point) re-materialises an
    // all-second_value chunk spanning the old-chunk boundary at the OLD
    // geometry, and every element past old_size reads back first_value.
    // rechunk_to compresses the new chunks itself, at the new geometry. (Buffer
    // reclaim during the rebuild: rechunk_drain_reuse_list, a quiescent path.)
    if (in_rebuild)
    {
        return;
    }

    const auto& type_registry = shrink_array::Singleton<shrink_array::TypeStateRegistry>::get_ref();

    if (!type_registry.has_candidates())
    {
        return;
    }

    // No `omp barrier` here: at an outermost parallel_end the team has
    // already joined (the region's implicit barrier made its writes visible),
    // so one would bind to a team of one and do nothing; at a nested region's
    // end it would bind to the ENCLOSING team, which only this thread reaches.
    type_registry.run_compress_pass(true);
}

/**
 * @brief Hand the fast_allocators per-thread free batches back to the ladder.
 *
 * @details Inside a region SizeClassLadder::try_free_block parks
 *          freed blocks in a per-thread batch that is flushed only when it
 *          overflows (4 MiB or 10000 blocks, per ladder): without this, up to
 *          that much per thread stays out of every free list after the region.
 *
 *          Outside any ACTIVE region only (the outermost parallel_end): the
 *          flush takes no lock, so no rank may be freeing meanwhile. A nested
 *          region's end leaves its batches to the enclosing one's.
 */
void flush_allocator_free_batches()
{
    #if !CHUNK_OPT_STD_ALLOC
    if (!CHUNK_PMP_IN_PARALLEL_REGION)
    {
        fast_alloc::SizeClassLadder::clear_free_batch();
    }
    #endif
}

/**
 * @brief `ompt_callback_parallel_end`: the team of a parallel region has joined.
 *
 * Runs the chunk library's phase boundary (parallel_end_chunk_work), then
 * flushes the allocator's free batches -- AFTER it: the compression pass opens
 * its own region with these callbacks suspended, and its frees are batched
 * too.
 */
void on_parallel_end(ompt_data_t* parallel_data, ompt_data_t*, int, const void*)
{
    // Before the suspension check: every top-level region counted at its
    // begin is uncounted at its end (phase_guard::teams).
    const bool top_level = parallel_data != nullptr && parallel_data->value == outer_region_tag;
    if (top_level)
    {
        parallel_data->value = 0;
        if (--t_outer_depth == 0) // a region ends on the thread that began it
        {
            shrink_array::phase_guard::teams::outer_team_end();
        }
    }
    if (shrink_array::g_ompt_suspended.load(std::memory_order_relaxed) != 0)
    {
        return;
    }
    // A NESTED region's end is not a phase boundary: the enclosing team may
    // still be writing, and the phase end drains every rank's deferred queue
    // with no lock (finalize_parallel_phase, serial) -- a solver or BLAS call
    // opening its own region inside a phase lost writes that way
    // (nested_region_validation C). Nested is "not tagged top-level by
    // on_parallel_begin", not omp_in_parallel(): inside a region of one thread
    // (OMP_NUM_THREADS=1, inactive) omp_in_parallel() is false, so a nested
    // region -- the teardown's census of an array destroyed under `omp single`
    // -- passed for a phase end, and its compression pass emptied the other
    // arrays' candidate lists mid-region (zero_or_value_shared_state_validation,
    // bool-construct). The one-thread region itself is tagged, and still ends
    // the phase. Without tool data, the former test.
    if (parallel_data != nullptr ? !top_level : omp_in_parallel())
    {
        return;
    }

    parallel_end_chunk_work();

    flush_allocator_free_batches();
}

/**
 * @brief `ompt_callback_sync_region`: a synchronisation region (barrier) event.
 *
 * Makes the values written before the barrier visible after it, by flushing the
 * deferred write queues through shrink_array::finalize_barrier_phase().
 * Suppressed during a rechunk rebuild for the same reason as on_parallel_end().
 */
//
// The signature is the runtime's ompt_callback_sync_region_t. The runtime
// calls this at BOTH the begin and the end of EVERY sync region, whatever its
// kind (barriers, taskwait, taskgroup, reductions). CHUNK_LOG=ompt=info counts them.
void on_barrier_end(ompt_sync_region_t    kind,
                    ompt_scope_endpoint_t endpoint,
                    ompt_data_t*          parallel_data,
                    ompt_data_t*,
                    const void*)
{
    if (shrink_array::g_ompt_suspended.load(std::memory_order_relaxed) != 0)
    {
        return;
    }

    OmptSyncSlot* slot  = nullptr;
    int           count = 0;
    int           ep    = 0;
    if (g_ompt_stats) [[unlikely]]
    {
        slot  = ompt_my_slot();
        count = (static_cast<int>(kind) > 0 && static_cast<int>(kind) < ompt_kinds) ? static_cast<int>(kind) : 0;
        ep    = endpoint == ompt_scope_begin ? 0 : 1;
        if (slot)
        {
            ompt_bump(slot->calls[count][ep]);
        }
    }

    // The end of the implicit barrier that closes a parallel region: a worker
    // has LEFT the team by then (libomp passes parallel_data null; older
    // runtimes spell the kind ompt_sync_region_barrier_implicit), and the rank
    // lookup of the flush below (omp_get_level()) would read a team that is
    // gone. Skipping loses nothing: the master's on_parallel_end() runs
    // finalize_parallel_phase() right after, for EVERY rank.
    if (endpoint == ompt_scope_end && (kind == ompt_sync_region_barrier_implicit_parallel || parallel_data == nullptr))
    {
        return;
    }

    // A barrier of a NESTED region inside an active one: its team is not the
    // phase's team, whose other threads are still writing; the phase's own
    // barriers and its end flush. After the return above: here the thread is
    // still in its team, so omp_get_level() reads a live one.
    if (omp_in_parallel() && omp_get_level() > 1)
    {
        return;
    }
    // A thread past the thread capacity (on_implicit_task left its rank at -1):
    // it has no queue to flush, and the flush's rank lookup would stop the
    // program in a team that never touches the arrays.
    if (shrink_array::g_fast_omp_rank < 0 &&
        shrink_array::chunk_pmp_library_rank() >= shrink_array::chunk_thread_capacity())
    {
        return;
    }

    // Same suppression as on_parallel_end (see parallel_end_chunk_work): the
    // rebuild's own parallel region ends with an implicit barrier too.
    const bool in_rebuild = shrink_array::g_in_rechunk_rebuild.load(std::memory_order_acquire);
    if (shrink_array::g_need_flush_deferred && !in_rebuild)
    {
        if (slot) [[unlikely]]
        {
            const auto t0      = std::chrono::steady_clock::now();
            const bool flushed = shrink_array::finalize_barrier_phase();
            const auto dt      = std::chrono::steady_clock::now() - t0;
            ompt_bump(slot->flush_calls[count][ep]);
            if (flushed)
            {
                ompt_bump(slot->flushed[count][ep]);
            }
            ompt_bump(slot->flush_ns[count][ep],
                      static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count()));
        }
        else
        {
            shrink_array::finalize_barrier_phase();
        }
    }
    else if (slot && !in_rebuild) [[unlikely]]
    {
        // Skipped because ANOTHER thread's flush_all_deferred() had cleared
        // the flag for the duration of its own pass.
        ompt_bump(slot->skipped_flag[count][ep]);
    }
}


/**
 * @brief OMPT tool initialiser, called once by the runtime at startup.
 *
 * Looks up `ompt_set_callback` and registers the four callbacks above. If the
 * lookup fails the tool stays inert (an error is printed): no phase transition
 * happens at all, which shows up as retained memory rather than as a crash.
 *
 * @param lookup Runtime-provided entry-point lookup function.
 * @return 1 to keep the tool active for the whole program run.
 */
int ompt_initialize(ompt_function_lookup_t lookup, int, ompt_data_t*)
{
    // CHUNK_LOG=ompt=info: read before any team exists, so no race.
    namespace logging = ::fast_alloc::logging;
    g_ompt_stats      = logging::enabled(logging::Channel::ompt, logging::Level::info);

    auto ompt_set_callback = (ompt_set_callback_t)lookup("ompt_set_callback");
    if (ompt_set_callback)
    {
        // ompt_set_error / _never / _impossible: the callback will not be
        // dispatched (check_ompt_tool_loaded() reports it).
        bool       all_set = true;
        const auto set     = [&](ompt_callbacks_t which, ompt_callback_t cb, const char* name)
        {
            if (ompt_set_callback(which, cb) < ompt_set_sometimes)
            {
                all_set                = false;
                const std::size_t used = std::strlen(g_ompt_refused);
                const auto        written =
                    std::format_to_n(g_ompt_refused + used, sizeof g_ompt_refused - used - 1, " {}", name);
                *written.out = '\0';
            }
        };
        set(ompt_callback_parallel_begin, (ompt_callback_t)on_parallel_begin, "parallel_begin");
        set(ompt_callback_parallel_end, (ompt_callback_t)on_parallel_end, "parallel_end");
        set(ompt_callback_sync_region, (ompt_callback_t)on_barrier_end, "sync_region");

        set(ompt_callback_implicit_task, (ompt_callback_t)on_implicit_task, "implicit_task");
        g_ompt_tool_state.store(all_set ? 1 : 2, std::memory_order_release);
    }
    else
    {
        const auto written =
            std::format_to_n(g_ompt_refused, sizeof g_ompt_refused - 1, " (ompt_set_callback is null)");
        *written.out = '\0';
        g_ompt_tool_state.store(2, std::memory_order_release);
        CHUNK_LOG(warn, ompt, "ompt_set_callback is null: the chunk library's callbacks are not installed");
    }
    return 1;
}

} // namespace

/**
 * @brief OMPT entry point looked up by the OpenMP runtime at program start.
 *
 * Advertises ompt_initialize() as the tool initialiser and ompt_finalize() as
 * its finaliser (the ompt=info report; the tool allocates nothing).
 *
 * @return Pointer to a function-local static result, valid for the whole run.
 */
// extern "C": the runtime finds the tool with dlsym("ompt_start_tool"). Some
// omp-tools.h (LLVM 18) do not declare it, and a C++-mangled definition is
// never found: the tool stays silently inert.
extern "C" ompt_start_tool_result_t* ompt_start_tool(unsigned int, const char*)
{
    static ompt_start_tool_result_t ompt_start_tool_result = {&ompt_initialize, &ompt_finalize, {0}};
    return &ompt_start_tool_result;
}

/**
 * @brief See phases.h. Once per process (a magic static).
 */
void shrink_array::check_ompt_tool_loaded()
{
    [[maybe_unused]] static const bool checked = []
    {
        // The runtime loads its tool while it initialises: make sure it has.
        (void)CHUNK_PMP_MAX_THREADS;
        const int state = g_ompt_tool_state.load(std::memory_order_acquire);
        if (state == 1)
        {
            return true;
        }

        const char* req   = std::getenv("CHUNK_REQUIRE_OMPT");
        const bool  fatal = req && req[0] && req[0] != '0';
        // CHUNK_REQUIRE_OMPT=1: stop, whatever CHUNK_LOG says (an invariant
        // failure: message, backtrace, abort); otherwise a warning.
        constexpr std::string_view not_loaded =
            "this build (OMPT tool) runs its phase boundaries -- deferred-write flush, compression between parallel "
            "regions -- from an OMPT tool, and the OpenMP runtime did not load it. Usual causes: OMP_TOOL=disabled; "
            "another tool found first through OMP_TOOL_LIBRARIES; ompt_start_tool not found in the executable. "
            "OMP_TOOL_VERBOSE_INIT=stderr shows the runtime's search.";
        constexpr std::string_view refused =
            " -- the phase boundaries they run (deferred-write flush, compression between parallel regions) will "
            "not all happen.";
        if (fatal)
        {
            if (state == 0)
            {
                CHUNK_INVARIANT_FAILED("[ompt] {} (CHUNK_REQUIRE_OMPT=1)", not_loaded);
            }
            CHUNK_INVARIANT_FAILED("[ompt] the chunk library's OMPT tool is loaded but the runtime refused:{}{} "
                                   "(CHUNK_REQUIRE_OMPT=1)",
                                   std::string_view{g_ompt_refused}, refused);
        }
        if (state == 0)
        {
            CHUNK_LOG(warn, ompt, "{} CHUNK_REQUIRE_OMPT=1 makes this fatal.", not_loaded);
        }
        else
        {
            CHUNK_LOG(warn, ompt,
                      "the chunk library's OMPT tool is loaded but the runtime refused:{}{} "
                      "CHUNK_REQUIRE_OMPT=1 makes this fatal.",
                      std::string_view{g_ompt_refused}, refused);
        }
        return false;
    }();
}

#else

/**
 * @brief Suspension counter of the OMPT callbacks, held at 1 in a build
 *        without OMPT (they run only while it is zero, and none exists here).
 *
 * The symbol is still defined so that code testing it links in every variant;
 * here no callback exists and the application drives the phase transitions.
 */
shrink_array::OmptSuspendCounter shrink_array::g_ompt_suspended{
    shrink_array::build_config::observes_regions ? 0 : 1}; // no callback in this build; gomp_region_end.cpp reads it

/// @brief No OMPT tool in this build: nothing to check (see phases.h).
void shrink_array::check_ompt_tool_loaded() {}

#endif
