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
// Concurrent-teams harness. Variant-agnostic: zero / zero_or_value / zero_any by the
// compile-time macro (CHUNK_VARIANT_ZERO*), like the other harnesses. Every
// static size, at 1 and 8 threads (its teams are of 2, whatever the count).
// ============================================================================
//
// Guards one property: two top-level OpenMP teams writing arrays at once stop
// the program with a message, instead of corrupting each other.
//
// The per-thread structures are indexed by the rank in the team, and the end
// of a phase drains every rank's queue. Two teams opened by two host threads
// share ranks 0..n-1: one team's phase end replays the other's writes in the
// middle of its region, and their writers clear each other's flags: wrong
// values, silently (docs/getting_started.md, section 5). phase_guard::teams
// refuses the second team, in every OpenMP build: under OMPT from the
// parallel_begin callback, without OMPT from begin_parallel_phase().
//
// What it does:
//   A. two host threads, one after the other, each opening its own team on its
//      own array: allowed (one team at a time), checked against std::vectors.
//   B. re-runs itself with `--concurrent`: two host threads whose teams are
//      held open together (a latch inside the regions), each writing its own
//      array; must stop with the "top-level" invariant failure.
//   C. a host `teams` region of one team, with parallel regions inside: allowed.
//      Under libomp the league and those regions all begin at level 0: they
//      must not be counted as several top-level teams.
//   D. re-runs itself with `--league`: a league of two teams writing at once,
//      which must stop as B does. Skipped where the runtime makes one team only
//      or runs them in turn, as libgomp does on the host: allowed, as A.
// Without OpenMP there are no such teams: A and C run single-threaded, B and D
// are skipped. Exit status: 0 when every check holds, 1 otherwise.
// ============================================================================

#include <atomic> // std::atomic (D: the teams that arrived)
#include <chrono> // std::chrono::steady_clock (D: a bounded wait)
#include <cstdio> // std::fflush, stdout
#include <latch>  // std::latch (B: the two teams held open together)
#include <string> // std::string, std::to_string
#include <thread> // std::thread (the two host threads)
#ifdef _OPENMP
    #include <omp.h> // omp_get_num_teams, omp_get_team_num
#endif
#include <vector> // std::vector

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int
#include "chunk/runtime.h"               // Runtime::init
#include "chunk/config.h"                // build_config::use_openmp, needs_explicit_phases
#include "chunk/internal/pmp_chunk.h"    // chunk_pmp_team_rank
#include "chunk/phases.h"                // begin_parallel_phase / finalize_parallel_phase
#include "chunk/print.h"                 // shrink_array::println

#include "chunk/internal/zero_chunk.h" // release_chunk_pools, Runtime::shutdown
#include "validation_harness.h"        // run_self; run() is called by validation_driver.cpp
#include "validation_variant.h"        // Array, variant_name

namespace validation::concurrent_teams_validation
{

using namespace shrink_array;

/// The value element i holds after round `round` of host thread `who`.
static int expected(long index, int round, int who)
{
    return ((index / 2048) + round + who) % 3 == 0 ? 0 : static_cast<int>(((index * 5) + round + who) % 89) + 1;
}

/// One host thread's work: `rounds` phases of a team of 2 on its own array.
/// @p hold, when set, is counted down by rank 0 of the first region and waited
/// on: with two host threads the two teams are then open together.
static void phases(Array<int>& arr, int who, int rounds, std::latch* hold)
{
    const long count = arr.size();
    for (int round = 0; round < rounds; ++round)
    {
#pragma omp parallel num_threads(2)
        {
            if constexpr (build_config::needs_explicit_phases)
            {
                begin_parallel_phase();
            }
            if (hold != nullptr && chunk_pmp_team_rank() == 0 && round == 0)
            {
                hold->arrive_and_wait();
            }
#pragma omp for schedule(static)
            for (long i = 0; i < count; ++i)
            {
                arr[i] = expected(i, round, who);
            }
        }
        if constexpr (build_config::needs_explicit_phases)
        {
            finalize_parallel_phase();
        }
    }
}

static long check(const Array<int>& arr, int rounds, int who)
{
    long fails = 0;
    for (long i = 0; i < arr.size(); ++i)
    {
        if (arr[i] != expected(i, rounds - 1, who))
        {
            if (fails < 5)
            {
                println("  MISMATCH host thread {} i={}  {} (ref {})", who, i, int(arr[i]),
                        expected(i, rounds - 1, who));
            }
            ++fails;
        }
    }
    return fails;
}

// A host `teams` construct (C and D): nvc++ 26.3 accepts `teams` only inside a
// `target` (NVC++-S-0155). There C runs without a league, and D's child reports
// NOT AT ONCE, so the parent skips it, as on a runtime that runs teams in turn.
#if defined(_OPENMP) && !defined(__NVCOMPILER)
    #define CONCURRENT_TEAMS_HOST_TEAMS 1
#else
    #define CONCURRENT_TEAMS_HOST_TEAMS 0
#endif

/// D, the child: a league of two teams, each writing its own array, held open together.
[[maybe_unused]] static int run_league(Array<int>& arr, Array<int>& other, int rounds)
{
    bool together = false;
#if CONCURRENT_TEAMS_HOST_TEAMS
    // The first team there waits for the other, 5 s at most, then closes the
    // count (-1): teams run in turn would wait for ever on the latch.
    std::atomic<int>  arrived{0};
    std::latch        hold(2);
    #pragma omp teams num_teams(2) shared(arr, other, hold, arrived, together)
    {
        const int  who    = omp_get_team_num();
        int        before = 0;
        const bool first  = arrived.compare_exchange_strong(before, 1);
        bool       both   = false;
        if (first)
        {
            const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (arrived.load() == 1 && std::chrono::steady_clock::now() < end)
            {
                std::this_thread::yield();
            }
            int alone = 1;
            both      = !arrived.compare_exchange_strong(alone, -1);
        }
        else
        {
            both = before == 1 && arrived.compare_exchange_strong(before, 2);
        }
        if (both)
        {
            if (who == 0)
            {
                together = true;
            }
            phases(who == 0 ? arr : other, who, rounds, &hold);
        }
    }
#else
    (void)arr;
    (void)other;
    (void)rounds;
#endif
    println("[league] {}", together ? "two teams ran at once without an invariant failure" : "NOT AT ONCE");
    return together ? 1 : 0;
}

/// Re-runs this executable with @p mode (--concurrent, --league) and checks
/// that it stopped on the concurrent-teams invariant.
[[maybe_unused]] static int check_stops(const char* self, const char* mode) // OpenMP builds only
{
    // The child: this harness again, no shell (validation_process.h).
    const validation::ProcessResult child = validation::run_self(self, {mode});
    const std::string&              out   = child.output;

    if (out.find("NOT AT ONCE") != std::string::npos)
    {
        println("[{}] the runtime does not run two teams at once: skipped", mode);
        return 0;
    }
    const bool stopped = child.stopped();
    const bool message = out.find("top-level") != std::string::npos;
    println("[{}] two top-level teams at once: {}, {}", mode, stopped ? "stopped" : "RAN ON",
            message ? "invariant message printed" : "NO invariant message");
    if (!stopped || !message)
    {
        println("---- child output ----\n{}----------------------", out.c_str());
        return 1;
    }
    return 0;
}

static int run_body(int argc, char** argv)
{
    const bool concurrent = argc > 1 && std::string(argv[1]) == "--concurrent";
    const bool league     = argc > 1 && std::string(argv[1]) == "--league";

    Runtime::init(true);

    const long count  = 1L << 16;
    const int  rounds = 3;
    Array<int> arr(count);
    Array<int> other(count);

    println("=== concurrent_teams_validation [variant = {}]  two host threads, teams of 2, {} ===", variant_name(),
            concurrent ? "AT ONCE (--concurrent)"
            : league   ? "A LEAGUE (--league)"
                       : "one after the other");
    std::fflush(stdout);

    if (concurrent)
    {
        std::latch  hold(2);
        std::thread ta([&] { phases(arr, 0, rounds, &hold); });
        std::thread tb([&] { phases(other, 1, rounds, &hold); });
        ta.join();
        tb.join();
        println("[concurrent] two top-level teams ran at once without an invariant failure");
        return 1;
    }

    if (league)
    {
        return run_league(arr, other, rounds);
    }

    // A: one after the other.
    {
        std::thread ta([&] { phases(arr, 0, rounds, nullptr); });
        ta.join();
        std::thread tb([&] { phases(other, 1, rounds, nullptr); });
        tb.join();
    }
    long fails = check(arr, rounds, 0) + check(other, rounds, 1);
    println("[sequential] two host threads, one after the other: {} wrong", fails);

    // C: a league of one team.
    {
        Array<int> in_league(count);
#if CONCURRENT_TEAMS_HOST_TEAMS
    #pragma omp teams num_teams(1) shared(in_league)
#endif
        phases(in_league, 2, rounds, nullptr);
        const long wrong = check(in_league, rounds, 2);
        println("[teams] parallel regions in a league of one team: {} wrong", wrong);
        fails += wrong;
    }

    if constexpr (build_config::use_openmp)
    {
        fails += check_stops(argv[0], "--concurrent");
        fails += check_stops(argv[0], "--league");
    }

    if (fails)
    {
        println("=== CONCURRENT TEAMS FAILED ({}) ===", fails);
        return 1;
    }
    println("=== CONCURRENT TEAMS OK ===");
    return 0;
}

int run(int argc, char** argv)
{
    // As nested_region_validation: release the reuse pools the arrays parked,
    // or LeakSanitizer reports them in the std-alloc builds.
    const int rc = run_body(argc, argv);
    release_chunk_pools();
    Runtime::shutdown();
    return rc;
}

} // namespace validation::concurrent_teams_validation
