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
// Thread-growth harness. Variant-agnostic: zero / zero_or_value / zero_any by the
// compile-time macro (CHUNK_VARIANT_ZERO*), like the other harnesses.
// ============================================================================
//
// Guards ONE property: the OpenMP team may grow after the arrays are created.
//
// Every per-rank structure of the library (chunk allocators, compression-
// candidate lists, deferred-op maps, writer and flush flags) is indexed by the
// thread rank and sized once, for the thread capacity
// (shrink_array::chunk_thread_capacity(): the largest of omp_get_max_threads(),
// omp_get_num_procs() and 256, raised by CHUNK_THREAD_CAPACITY): sized by
// omp_get_max_threads() at that moment, an omp_set_num_threads() raising the
// team afterwards would index past the end. A rank past the capacity is an
// invariant failure.
//
// What it does:
//   1. creates the arrays under a 2-thread team;
//   2. raises the team to the capacity and runs several regions of writes,
//      compound operations, zero runs (compression candidates) and reads of
//      elements other threads wrote, checked against a std::vector;
//   3. shrinks the team: writers of up to 8 ranks make every chunk zero, then
//      the phase's compression pass runs on a team of one, which has to take
//      the upper ranks' candidates too (no chunk left materialised);
//   4. re-runs itself with `--beyond`, which raises the team PAST the
//      capacity, and checks that the child stops with the invariant failure
//      message rather than running on.
// Without OpenMP (serial and std backends) the regions run on one thread: there
// is no team to grow, and steps 3 and 4 are skipped (std backend: step 3 is
// tbb_validation's, where the tasks TBB starts late leave the pass a smaller team).
//
// Exit 0 = every check holds, 1 otherwise.
// ============================================================================

#include <cstdio> // std::fflush, stdout
#include <string> // std::string, std::to_string
#include <vector> // std::vector

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int
#include "chunk/runtime.h"               // Runtime::init
#include "chunk/config.h"                // build_config::use_openmp
#include "chunk/internal/pmp_chunk.h"    // chunk_pmp_set_num_threads, CHUNK_PMP_THREAD_CAPACITY
#include "chunk/print.h"                 // shrink_array::println

#include "chunk/internal/zero_chunk.h" // release_chunk_pools
#include "validation_harness.h"        // run_self; run() is called by validation_driver.cpp
#include "validation_variant.h"        // Array, variant_name, begin_phase / end_phase

namespace validation::thread_growth_validation
{

using namespace shrink_array;

static void set_team(int nthreads)
{
    chunk_pmp_set_num_threads(nthreads);
}

/// Runs of 2048 elements alternate zero / varied, so each region leaves
/// constant chunks for the passes and materialised ones for the writes.
static bool zero_run(long index, int round)
{
    return ((index / 2048) + round) % 3 == 0;
}

/// Regions under the current team: writes, compound operations, zero runs and
/// cross-thread reads (element i reads element N-1-i, written by another
/// thread under the static schedule), on the array and on the reference.
static long run_regions(Array<int>& arr, std::vector<int>& ra, Array<double>& darr, std::vector<double>& rd, int rounds)
{
    const auto count = static_cast<long>(ra.size());
    for (int round = 0; round < rounds; ++round)
    {
#pragma omp parallel
        {
            begin_phase();
#pragma omp for schedule(static)
            for (long i = 0; i < count; ++i)
            {
                if (zero_run(i, round))
                {
                    arr[i]  = 0;
                    darr[i] = 0.0;
                    continue;
                }
                arr[i] = static_cast<int>(((i * 7) + round) % 97) + 1;
                arr[i] += 3;
                arr[i] *= 2;
                arr[i] %= 101;
                darr[i] = static_cast<double>(i % 53) + (0.5 * round);
                darr[i] *= 1.5;
            }
        }
        end_phase();
        for (long i = 0; i < count; ++i)
        {
            if (zero_run(i, round))
            {
                ra[i] = 0;
                rd[i] = 0.0;
                continue;
            }
            ra[i] = static_cast<int>(((i * 7) + round) % 97) + 1;
            ra[i] += 3;
            ra[i] *= 2;
            ra[i] %= 101;
            rd[i] = static_cast<double>(i % 53) + (0.5 * round);
            rd[i] *= 1.5;
        }

        // Cross-thread reads: a[i] += a[N-1-i] (a snapshot of the reference
        // first, so both sides read the values before this region).
        const std::vector<int> snap = ra;
#pragma omp parallel
        {
            begin_phase();
#pragma omp for schedule(static)
            for (long i = 0; i < count / 2; ++i)
            {
                arr[i] += static_cast<int>(arr[count - 1 - i]);
            }
        }
        end_phase();
        for (long i = 0; i < count / 2; ++i)
        {
            ra[i] += snap[count - 1 - i];
        }
    }

    long fails = 0;
    for (long i = 0; i < count; ++i)
    {
        const int    ai = arr[i];
        const double di = darr[i];
        if (ai != ra[i] || di != rd[i])
        {
            if (fails < 5)
            {
                println("  MISMATCH i={}  int {} (ref {})  double {:g} (ref {:g})", i, ai, ra[i], di, rd[i]);
            }
            ++fails;
        }
    }
    return fails;
}

/// Candidates queued by more ranks than the pass's team has: the writers' region takes
/// num_threads(), the pass the default team, of one thread. Their chunks must fold at this
/// phase end: left in the upper ranks' lists, they stay materialised until a larger team passes.
template <typename T>
[[maybe_unused]] static int check_shrunk_team(const char* label, int capacity) // OpenMP builds only
{
    // A power of two: each rank writes whole chunks.
    const int  writers = capacity >= 8 ? 8 : (capacity >= 2 ? 2 : 1);
    const long count   = 1L << 16;
    Array<T>   arr(count);
    set_team(1);
    for (const bool zeros : {false, true})
    {
#pragma omp parallel num_threads(writers)
        {
            begin_phase();
#pragma omp for schedule(static)
            for (long i = 0; i < count; ++i)
            {
                arr[i] = zeros ? T(0) : static_cast<T>((i % 97) + 1);
            }
        }
        end_phase();
    }
    const int left = arr.written_chunk_count();
    println("[shrunk team, {}] {}: written by {} ranks, pass on 1 thread, {} chunk(s) left materialised", label,
            left == 0 ? "OK" : "FAIL", writers, left);
    return left == 0 ? 0 : 1;
}

/// Re-runs this executable with --beyond and checks that it stopped on the
/// capacity invariant.
[[maybe_unused]] static int check_beyond(const char* self) // OpenMP builds only
{
    // The child: this harness again, no shell (validation_process.h).
    const validation::ProcessResult child = validation::run_self(self, {"--beyond"});
    const std::string&              out   = child.output;

    const bool stopped = child.stopped();
    const bool message = out.find("thread capacity") != std::string::npos;
    println("[beyond] team past the capacity: {}, {}", stopped ? "stopped" : "RAN ON",
            message ? "capacity message printed" : "NO capacity message");
    if (!stopped || !message)
    {
        println("---- child output ----\n{}----------------------", out.c_str());
        return 1;
    }
    return 0;
}

static int run_body(int argc, char** argv)
{
    const bool beyond = argc > 1 && std::string(argv[1]) == "--beyond";

    // 1. The arrays are created under a 2-thread team.
    set_team(2);
    Runtime::init(true);

    const long    count = 1L << 16;
    Array<int>    arr(count);
    Array<double> darr(count);
    std::vector   ra(count, 0);
    std::vector   rd(count, 0.0);

    long fails = run_regions(arr, ra, darr, rd, 1);

    // 2. The team grows: to the capacity, or past it with --beyond.
    const int capacity = CHUNK_PMP_THREAD_CAPACITY;
    const int grown    = beyond ? capacity + 4 : capacity;
    set_team(grown);
    println("=== thread_growth_validation [variant = {}]  created at 2 threads, now {} (capacity {}){} ===",
            variant_name(), grown, capacity, beyond ? "  --beyond" : "");
    std::fflush(stdout);

    fails += run_regions(arr, ra, darr, rd, 4);

    if (beyond)
    {
        println("[beyond] the team ran past the capacity without an invariant failure");
        return 1;
    }

    // 3. The team shrinks. 4. Past the capacity: must stop with the invariant failure.
    if constexpr (build_config::use_openmp)
    {
        fails += check_shrunk_team<int>("int", capacity);
        fails += check_shrunk_team<double>("double", capacity);
        fails += check_beyond(argv[0]);
    }

    if (fails)
    {
        println("=== THREAD GROWTH FAILED ({}) ===", fails);
        return 1;
    }
    println("=== THREAD GROWTH OK ===");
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

} // namespace validation::thread_growth_validation
