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

// ============================================================================
// Nested-region harness. Variant-agnostic: zero / zero_or_value / zero_any by the
// compile-time macro (CHUNK_VARIANT_ZERO*), like the other harnesses.
// ============================================================================
//
// Guards ONE property: a thread keeps its own per-rank structures across a
// nested parallel region.
//
// The library indexes its per-thread structures (candidate lists, deferred-op
// queues) with the thread's rank in the active team (chunk_pmp_library_rank(),
// internal/pmp_chunk.h: omp_get_ancestor_thread_num when nested), cached in
// thread-local storage. With omp_get_thread_num() -- the rank in the INNERMOST
// team -- a thread of the outer team would come back from a nested region, even
// a serialised one, with rank 0, sharing rank 0's structures unprotected. Two
// ACTIVE levels are an invariant failure.
//
// And a second one: the end of a nested region is not the end of the phase.
// With OMPT the runtime reports every region's end, the nested ones too; the
// library's phase end (the serial flush of every rank's deferred writes, the
// compression of the candidates) must run at the OUTERMOST one only, or it
// drains the queues of the outer team's threads while they are still writing.
// Without OMPT the same holds for a parallel_phase() opened inside a phase --
// a component's, a solver's: its finalize_parallel_phase() is the enclosing
// phase's business.
//
// What it does:
//   A. max-active-levels 1: an outer team of 4 writes the arrays; every thread
//      opens a nested region (serialised by that setting), writes in it, and
//      goes on writing in the outer region after it. Checked against a
//      std::vector; check builds also check each cached rank against the
//      thread's rank in the active team.
//   C. A with deferred writes queued when the nested regions end: one write in
//      7 forced down the deferred path (test_hooks.h, compiled in wherever the
//      harnesses are built, for the builds that defer writes).
//   D. C with the nested regions opened by parallel_phase(2, ...), as a
//      component that knows nothing of the enclosing phase would.
//   G. C with the nested regions ended by the split pair
//      (finalize_parallel_phase_only_flush() in them,
//      finalize_parallel_phase_after_flush() after them), where the program
//      makes the phase calls: the second half must not end the enclosing phase,
//      whose other threads are still writing to their queues.
//   E. the team of 4 shares every chunk (schedule(static, 1)): each thread
//      writes its elements, reads them back and zeroes them, round after
//      round, so that the compression passes the writes trigger run against
//      the other threads' sessions on the same chunks. With OMP_NUM_THREADS=1
//      omp_get_max_threads() is 1 while this team has four: a pass must not
//      take that for "nobody else writes".
//   B. re-runs itself with `--nested-active`: max-active-levels 2 and a
//      2-thread inner team writing the arrays, which must stop with the
//      "nested ACTIVE" invariant failure.
//   F. with arrays alive, regions that never touch them: two active levels
//      (max-active-levels 2), then a team past the thread capacity. They must
//      run, as a threaded BLAS or a solver's inner team in a real program:
//      under OMPT the implicit-task callback must not refuse the threads the
//      arrays have no rank for.
// Without OpenMP the pragmas are gone: A runs single-threaded, C and D too on
// the std backend (a serial build defers nothing: skipped), and B, E, F and G
// are left out.
//
// Exit status: 0 when every scenario holds, 1 otherwise.
//
// The outer team is num_threads(4) whatever OMP_NUM_THREADS says: where the job
// sees fewer than 4 cores, run it with CHUNK_THREAD_CAPACITY=4 (the ctest
// entries do), or the per-thread capacity refuses rank 3 -- rightly.
// ============================================================================

#include <atomic> // std::atomic (F: the threads that ran)
#include <cstdio> // std::fflush, stdout
#include <string> // std::string, std::to_string
#include <vector> // std::vector

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int
#include "chunk/runtime.h"               // Runtime::init
#include "chunk/config.h"                // build_config::use_openmp
#include "chunk/internal/pmp_chunk.h"    // chunk_pmp_set_max_active_levels
#include "chunk/phases.h"                // finalize_parallel_phase
#include "chunk/print.h"                 // shrink_array::println
#include "chunk/internal/test_hooks.h"   // force_defer_every, forced_deferrals (C, D)

#include "chunk/internal/zero_chunk.h" // release_chunk_pools
#include "validation_harness.h"        // run_self; run() is called by validation_driver.cpp
#include "validation_variant.h"        // Array, variant_name, begin_phase / end_phase

namespace validation::nested_region_validation
{

using namespace shrink_array;

/// The value element i holds after round `round` (zero runs of 2048 so the
/// chunks alternate constant and materialised).
static int expected_before_inner(long index, int round)
{
    return ((index / 2048) + round) % 3 == 0 ? 0 : static_cast<int>(((index * 5) + round) % 89) + 1;
}

/// The nested region's writes: one thread of the inner team adds 3 to every
/// 7th element of block @p block. A function of its own: an orphaned `omp single`,
/// so the compiler does not see it lexically inside the outer `omp for`.
static void inner_writes(Array<int>& arr, long block)
{
#pragma omp single
    for (long i = block * 1024; i < (block + 1) * 1024; ++i)
    {
        if (i % 7 == 0)
        {
            arr[i] += 3;
        }
    }
}

/// How the nested regions are opened.
enum class Inner
{
    pragma,         ///< `#pragma omp parallel num_threads(2)`, begin_phase() in it (A, B, C)
    parallel_phase, ///< shrink_array::parallel_phase(2, ...) (D)
    split_end       ///< the pragma, ended by the split pair of phases.h (G)
};

/// The scenario's name in the report.
constexpr const char* label(Inner inner)
{
    switch (inner)
    {
        case Inner::pragma:
            return "C omp parallel";
        case Inner::parallel_phase:
            return "D parallel_phase";
        default:
            return "G split end";
    }
}

/// The split end of a phase exists where the program makes the phase calls, under OpenMP.
constexpr bool has_split_end = build_config::use_openmp && build_config::needs_explicit_phases;

/// Scenario A (and B, C, D's body): each thread of the outer team writes its
/// share, opens a nested region that writes again, then writes after it.
static long run_nested(Array<int>& arr, std::vector<int>& ref, int rounds, Inner inner)
{
    const auto count = static_cast<long>(ref.size());
    for (int round = 0; round < rounds; ++round)
    {
#pragma omp parallel num_threads(4)
        {
            begin_phase();
#pragma omp for schedule(static)
            for (long i = 0; i < count; ++i)
            {
                arr[i] = expected_before_inner(i, round);
            }

            // A nested region per thread, over this thread's own slice (the
            // static schedule gives the same slice as above).
#pragma omp for schedule(static)
            for (long b = 0; b < count / 1024; ++b)
            {
                const auto inner_body = [&] { inner_writes(arr, b); };
                if (inner == Inner::parallel_phase)
                {
                    shrink_array::parallel_phase(2, inner_body);
                }
                else
                {
#pragma omp parallel num_threads(2)
                    {
                        begin_phase();
                        inner_body();
                        if (has_split_end && inner == Inner::split_end)
                        {
                            finalize_parallel_phase_only_flush();
                        }
                    }
                    if (has_split_end && inner == Inner::split_end)
                    {
                        finalize_parallel_phase_after_flush();
                    }
                }
                // Back in the outer region: writes go to THIS thread's rank.
                for (long i = b * 1024; i < (b + 1) * 1024; ++i)
                {
                    arr[i] *= 2;
                    if (i % 11 == 0)
                    {
                        arr[i] = 0;
                    }
                }
            }
        }
        end_phase();
        for (long i = 0; i < count; ++i)
        {
            ref[i] = expected_before_inner(i, round);
            if (i % 7 == 0)
            {
                ref[i] += 3;
            }
            ref[i] *= 2;
            if (i % 11 == 0)
            {
                ref[i] = 0;
            }
        }
    }

    long fails = 0;
    for (long i = 0; i < count; ++i)
    {
        const int value = arr[i];
        if (value != ref[i])
        {
            if (fails < 5)
            {
                println("  MISMATCH i={}  {} (ref {})", i, value, ref[i]);
            }
            ++fails;
        }
    }
    return fails;
}

/// Re-runs this executable with --nested-active and checks that it stopped on
/// the nested-active invariant.
[[maybe_unused]] static int check_nested_active(const char* self) // OpenMP builds only
{
    // The child: this harness again, no shell (validation_process.h).
    const validation::ProcessResult child = validation::run_self(self, {"--nested-active"});
    const std::string&              out   = child.output;

    const bool stopped = child.stopped();
    const bool message = out.find("nested ACTIVE") != std::string::npos;
    println("[nested-active] two active levels: {}, {}", stopped ? "stopped" : "RAN ON",
            message ? "invariant message printed" : "NO invariant message");
    if (!stopped || !message)
    {
        println("---- child output ----\n{}----------------------", out.c_str());
        return 1;
    }
    return 0;
}

/// F: regions the arrays have no rank for, which never touch them: two
/// active levels, then a team past the thread capacity. The threads that
/// ran, counted; reaching the end is the test.
[[maybe_unused]] static int run_untouched_teams() // OpenMP builds only
{
    std::atomic<int> nested{0};
    chunk_pmp_set_max_active_levels(2);
#pragma omp parallel num_threads(2)
    {
#pragma omp parallel num_threads(2)
        {
            nested.fetch_add(1, std::memory_order_relaxed);
        }
    }
    chunk_pmp_set_max_active_levels(1);

    const int        wide = CHUNK_PMP_THREAD_CAPACITY + 2;
    std::atomic<int> ran{0};
#pragma omp parallel num_threads(wide)
    {
        ran.fetch_add(1, std::memory_order_relaxed);
    }
    println("[F untouched teams] two active levels: {} threads; a team of {} past the capacity {}: {} threads",
            nested.load(), wide, CHUNK_PMP_THREAD_CAPACITY, ran.load());
    return nested.load() > 0 && ran.load() > 0 ? 0 : 1;
}

/// E: every chunk written by the four threads at once; the elements that did
/// not read back what their thread had just written, plus those not zero at
/// the end.
template <typename A = Array<int>>
static long run_shared_chunks(int rounds)
{
    long bad = 0;
    if constexpr (build_config::use_openmp)
    {
        const long count = 1L << 18;
        A          arr(count);
        for (int round = 0; round < rounds; ++round)
        {
#pragma omp parallel num_threads(4) reduction(+ : bad)
            {
                begin_phase();
#pragma omp for schedule(static, 1)
                for (long index = 0; index < count; ++index)
                {
                    arr[index] = round + 1;
                    if (static_cast<int>(arr[index]) != round + 1)
                    {
                        ++bad;
                    }
                    arr[index] = 0; // the chunk's last zero queues it for a pass
                }
            }
            end_phase();
        }
        const A& carr = arr;
        for (long index = 0; index < count; ++index)
        {
            bad += static_cast<int>(carr[index]) != 0;
        }
    }
    return bad;
}

static int run_body(int argc, char** argv)
{
    const bool nested_active = argc > 1 && std::string(argv[1]) == "--nested-active";

    chunk_pmp_set_max_active_levels(nested_active ? 2 : 1);
    Runtime::init(true);

    const long  count = 1L << 16;
    Array<int>  arr(count);
    std::vector ref(count, 0);

    println("=== nested_region_validation [variant = {}]  outer team 4, nested regions {} ===", variant_name(),
            nested_active ? "ACTIVE (--nested-active)" : "serialised");
    std::fflush(stdout);

    long fails = run_nested(arr, ref, 3, Inner::pragma);

    if (nested_active)
    {
        println("[nested-active] two active levels ran without an invariant failure");
        return 1;
    }

    // C and D: deferred writes queued when the nested regions end.
    if constexpr (test_hooks::force_defer_compiled)
    { // NOSONAR(cpp:S6177): Inner::parallel_phase would read as the function
        const unsigned saved          = test_hooks::force_defer_every;
        test_hooks::force_defer_every = 7;
        for (const Inner inner : {Inner::pragma, Inner::parallel_phase, Inner::split_end})
        {
            if (inner == Inner::split_end && !has_split_end)
            {
                continue;
            }
            const unsigned long before = test_hooks::forced_deferrals.load();
            Array<int>          arr_c(count);
            std::vector         ref_c(count, 0);
            const long          nfail  = run_nested(arr_c, ref_c, 3, inner);
            const unsigned long forced = test_hooks::forced_deferrals.load() - before;
            println("[{}] deferred writes queued at the nested ends: {} forced, {} wrong", label(inner), forced, nfail);
            fails += nfail;
            if (forced == 0)
            {
                println("  the forced-deferral hook did not fire: the scenario tested nothing");
                ++fails;
            }
        }
        test_hooks::force_defer_every = saved;
    }
    else
    {
        println("[C, D] skipped: no forced-deferral hook in this build (none is compiled where no write is deferred)");
    }

    if constexpr (build_config::use_openmp)
    {
        const long shared_bad = run_shared_chunks(40);
        println("[E shared chunks] the team of 4 on every chunk: {} wrong", shared_bad);
        fails += shared_bad;
        fails += check_nested_active(argv[0]);
        fails += run_untouched_teams();
    }

    if (fails)
    {
        println("=== NESTED REGION FAILED ({}) ===", fails);
        return 1;
    }
    println("=== NESTED REGION OK ===");
    return 0;
}

int run(int argc, char** argv)
{
    // The arrays live in run_body() and are destroyed when it returns, which
    // parks their buffers in the reuse lists; release_chunk_pools() frees them.
    // Without it they stay parked until exit, and LeakSanitizer reports every
    // one in the std-alloc builds (each buffer is a real malloc there).
    const int rc = run_body(argc, argv);
    release_chunk_pools();
    Runtime::shutdown();
    return rc;
}

} // namespace validation::nested_region_validation
