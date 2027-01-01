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
// Phase-protocol harness. Variant-agnostic: zero / zero_or_value / zero_any by the
// compile-time macro (CHUNK_VARIANT_ZERO*), like the other harnesses.
// ============================================================================
//
// Guards the guard of chunk/internal/phase_guard.h. Without OMPT the program
// brackets its regions -- begin_parallel_phase() by every thread,
// finalize_parallel_phase() after the region -- and a forgotten call springs
// only when the team size changes between regions: a freed deferred op
// replayed, or values silently wrong. Every case runs in a child (this
// executable again, --case k), with the team size changing from region to
// region and one write in 7 forced down the deferred path (test_hooks.h):
//
//   - the correct uses run to the end and read back what a std::vector does:
//     the brackets by hand, parallel_phase() (a reduction in its body),
//     the only_flush / after_flush pair, a begin in a nested region, a begin
//     outside any region, a smaller team between the writes and the finalize
//     (libgomp then ends threads whose deferred writes are still queued);
//   - a forgotten finalize stops at the next begin, in every build (release
//     included: the check is per region, not per write);
//   - a forgotten begin stops at the first deferred write, in every build,
//     and so does a bare `#pragma omp parallel` (begin and finalize both
//     forgotten);
//   - check builds: release_chunk_pools() inside a region stops, as does an explicit
//     make_block_compression() (a sequential point: without a proxy it takes
//     no writer handshake and no reader grace period);
//   - a forgotten begin with a stale rank cache (every thread handed another
//     thread's rank, as a team that changed would leave it): check builds stop
//     on the stale cache, release builds at the first deferred write.
//
// An OMPT build has cases of its own: with the library's tool loaded, a bare
// region reads back right; without it (OMP_TOOL=disabled in the child), the
// program that makes the calls by hand does too, and the one that relies on the
// tool stops at its first deferred write.
//
// Needs OpenMP, the phases made by the program or by OMPT (not CHUNK_PHASES=auto),
// passes inside the regions (not CHUNK_PHASES=between) and the test hooks;
// 77 = skipped.
// ============================================================================

#include <chrono>   // std::chrono::milliseconds
#include <cstdlib>  // std::atoi
#include <cstring>  // std::strcmp
#include <iterator> // std::size
#include <string>   // std::string
#include <thread>   // std::this_thread::sleep_for
#include <utility>  // std::as_const
#include <vector>   // std::vector, the reference


#include "chunk/internal/zero_chunk.h" // release_chunk_pools
#include "chunk/config.h"              // chunk_config::use_zero*, build_config::needs_explicit_phases, any_check
#include "chunk/internal/test_hooks.h" // test_hooks::force_defer_every
#include "chunk/internal/pmp_chunk.h"  // chunk_rank_cache, chunk_pmp_team_rank (the stale-rank case)
#include "chunk/phases.h"              // begin_parallel_phase, finalize_parallel_phase, parallel_phase
#include "chunk/runtime.h"             // Runtime::init
#include "chunk/print.h"               // shrink_array::println

#include "validation_harness.h" // run_self; run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, variant_name

namespace validation::phase_protocol_validation
{

using namespace shrink_array;

namespace
{

static_assert(chunk_config::use_zero || chunk_config::use_zero_or_value || chunk_config::use_zero_any,
              "phase_protocol_validation must be built with CHUNK_VARIANT_ZERO, _ZERO_OR_VALUE or _ZERO_ANY");

constexpr int n_items   = 1 << 18;
constexpr int n_regions = 6;

/// Region @p round's value of element @p index: a third of the chunks constant (they
/// compress between regions), the rest varied.
int value(int round, int index)
{
    return ((index >> 8) % 3 == 0) ? round : (index % 5) + round;
}

/// Region @p round's team: 2 to 8 threads, a different size from one region to the
/// next -- what makes a forgotten call spring.
int team(int round)
{
    return 2 + (round * 5) % 7;
}

/// Region @p round's schedule chunk: the owner of an element changes too.
int sched(int round)
{
    return 1 << (4 + round % 5);
}

/// How a case brackets its regions.
enum class Bracket
{
    by_hand,      ///< begin by every thread, finalize after
    helper,       ///< parallel_phase()
    split,        ///< begin, only_flush inside, after_flush after
    nested_begin, ///< by_hand, plus a begin in a serialised nested region
    begin_serial, ///< by_hand, plus a begin outside any region first
    no_finalize,  ///< begin, never finalize
    no_begin,     ///< finalize, never begin
    neither,      ///< no begin, no finalize: a bare #pragma omp parallel
    smaller_team, ///< by_hand, plus a region of 2 threads before finalize
    stale_rank,   ///< no_begin, each thread's rank cache set to another thread's rank
};

/// The helper's reduction. At namespace scope, not a local of regions():
/// the body lambda would capture it, and clang refuses a reduction on a
/// captured variable ("reduction variable must be shared"; GCC accepts it).
long helper_sum = 0;

/// The regions of a case; the elements that do not read back as a
/// std::vector does.
long regions(Bracket how)
{
    Array<int>  arr(n_items);
    std::vector ref(n_items, 0);
    Array<int>  other(n_items); // written between the region and its finalize (smaller_team)
    std::vector other_ref(n_items, 0);
    helper_sum = 0;
    for (int r = 0; r < n_regions; ++r)
    {
        auto body = [&]
        {
            // A local of the lambda, not a capture: clang crashes generating an
            // orphaned omp for whose schedule chunk names a captured variable
            // (CGOpenMPInlinedRegionInfo::getContextValue; GCC accepts it).
            const int cs = sched(r);
#pragma omp for schedule(static, cs) reduction(+ : helper_sum)
            for (int i = 0; i < n_items; ++i)
            {
                const int expected = value(r, i);
                arr[i]             = expected;
                ref[i]             = expected;
                helper_sum += expected;
            }
        };
        if (how == Bracket::helper)
        {
            parallel_phase(team(r), body);
            continue;
        }
        if (how == Bracket::begin_serial)
        {
            begin_parallel_phase(); // outside any region: nothing to bracket, ignored
        }
#pragma omp parallel num_threads(team(r))
        {
            if (how == Bracket::stale_rank)
            {
                // What a team that changed leaves in the cache when nothing
                // clears it (no OMPT, no begin): another thread's rank.
                chunk_rank_cache() = (chunk_pmp_team_rank() + 1) % team(r);
            }
            else if (how != Bracket::no_begin && how != Bracket::neither)
            {
                begin_parallel_phase();
            }
            if (how == Bracket::nested_begin)
            {
#pragma omp parallel num_threads(2)
                {
                    begin_parallel_phase(); // serialised: the same thread, the same phase
                }
            }
            body();
            if (how == Bracket::split)
            {
                finalize_parallel_phase_only_flush();
            }
        }
        if (how == Bracket::split)
        {
            finalize_parallel_phase_after_flush();
        }
        else if (how != Bracket::no_finalize && how != Bracket::neither)
        {
            if (how == Bracket::smaller_team)
            {
                // libgomp ends the threads the smaller team does not need,
                // their deferred writes still queued; the same phase then
                // queues more, whose blocks must not be those writes'.
#pragma omp parallel num_threads(2)
                {
                    // the team starts and ends, nothing more
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(20)); // the threads exit on their own time
#pragma omp          parallel for schedule(static) num_threads(2)
                for (int i = 0; i < n_items; ++i)
                {
                    other[i]     = value(r, i) + 1;
                    other_ref[i] = value(r, i) + 1;
                }
            }
            finalize_parallel_phase();
        }
    }
    long        bad = 0;
    const auto& ca  = std::as_const(arr);
    for (int i = 0; i < n_items; ++i)
    {
        bad += (ca[i] != ref[i]) ? 1 : 0;
        bad += (std::as_const(other)[i] != other_ref[i]) ? 1 : 0;
    }
    if (how == Bracket::helper)
    {
        long want = 0;
        for (int r = 0; r < n_regions; ++r)
        {
            for (int i = 0; i < n_items; ++i)
            {
                want += value(r, i);
            }
        }
        if (helper_sum != want)
        {
            println("  reduction: {}, expected {}", helper_sum, want);
            ++bad;
        }
    }
    return bad;
}

/// A sequential point a case calls inside a region, instead of the regions.
enum class InRegion
{
    nothing,       ///< the regions of Case::how
    release_pools, ///< release_chunk_pools()
    block_pass,    ///< an explicit make_block_compression() on an array
};

/// The builds a case runs in.
enum class Builds
{
    all,          ///< every build
    check_only,   ///< the check exists in check builds only
    release_only, ///< what a check build stops on, a release build must survive
};

/// One case: how its child brackets the regions, and what must happen.
struct Case
{
    const char* name;
    Bracket     how;
    InRegion    in_region;  ///< a sequential point called in a region instead
    Builds      builds;     ///< the builds it runs in
    const char* must_print; ///< nullptr: must run to the end, values right
};

constexpr const char* msg_twice     = "begin_parallel_phase() twice in the same phase";
constexpr const char* msg_deferred  = "deferred write in a parallel region by thread";
constexpr const char* msg_in_region = "release_chunk_pools() called inside a parallel region";
constexpr const char* msg_block     = "make_block_compression() called inside a parallel region";
constexpr const char* msg_stale     = "stale thread-rank cache";

const Case case_table[] = {
    {"brackets by hand", Bracket::by_hand, InRegion::nothing, Builds::all, nullptr},
    {"parallel_phase()", Bracket::helper, InRegion::nothing, Builds::all, nullptr},
    {"only_flush / after_flush pair", Bracket::split, InRegion::nothing, Builds::all, nullptr},
    {"begin in a nested region", Bracket::nested_begin, InRegion::nothing, Builds::all, nullptr},
    {"begin outside any region", Bracket::begin_serial, InRegion::nothing, Builds::all, nullptr},
    {"smaller team before finalize", Bracket::smaller_team, InRegion::nothing, Builds::all, nullptr},
    {"finalize forgotten", Bracket::no_finalize, InRegion::nothing, Builds::all, msg_twice},
    {"begin forgotten (deferred write)", Bracket::no_begin, InRegion::nothing, Builds::all, msg_deferred},
    {"release_chunk_pools() in a region", Bracket::by_hand, InRegion::release_pools, Builds::check_only, msg_in_region},
    {"make_block_compression() in a region", Bracket::by_hand, InRegion::block_pass, Builds::check_only, msg_block},
    {"stale rank cache, no begin", Bracket::stale_rank, InRegion::nothing, Builds::check_only, msg_stale},
    {"stale rank cache, no begin", Bracket::stale_rank, InRegion::nothing, Builds::release_only, msg_deferred},
    {"begin and finalize forgotten", Bracket::neither, InRegion::nothing, Builds::all, msg_deferred},
};
constexpr int n_cases = static_cast<int>(std::size(case_table));

constexpr const char* msg_no_tool = "an OMPT build whose tool the OpenMP runtime did not load";

/// One case of an OMPT build.
struct OmptCase
{
    const char* name;
    Bracket     how;
    bool        tool;       ///< the runtime may load the library's tool
    const char* must_print; ///< nullptr: must run to the end, values right
};

const OmptCase ompt_table[] = {
    {"tool, bare region", Bracket::neither, true, nullptr},
    {"tool, parallel_phase()", Bracket::helper, true, nullptr},
    {"no tool, brackets by hand", Bracket::by_hand, false, nullptr},
    {"no tool, begin outside any region", Bracket::begin_serial, false, nullptr},
    {"no tool, begin in a nested region", Bracket::nested_begin, false, nullptr},
    {"no tool, bare region", Bracket::neither, false, msg_no_tool},
    {"no tool, parallel_phase()", Bracket::helper, false, msg_no_tool},
    {"no tool, finalize forgotten", Bracket::no_finalize, false, msg_twice},
};
constexpr int n_ompt_cases = static_cast<int>(std::size(ompt_table));

/// The child's end: 0 when every element read back right.
int report_values(Bracket how)
{
    const long bad = regions(how);
    if (bad != 0)
    {
        println("  {} wrong element(s)", bad);
    }
    return bad == 0 ? 0 : 1;
}

/// The child: run case @p case_idx; 0 when every element read back right.
int child(int case_idx)
{
    if constexpr (build_config::has_ompt)
    {
        return report_values(ompt_table[case_idx].how);
    }
    const Case& test_case = case_table[case_idx];
    if (test_case.in_region == InRegion::release_pools)
    {
#pragma omp parallel
        release_chunk_pools();
        return 0;
    }
    if (test_case.in_region == InRegion::block_pass)
    {
        Array<int> arr(1024);
#pragma omp parallel
        arr.make_block_compression();
        return 0;
    }
    return report_values(test_case.how);
}

/// The parent: run case @p case_idx, @p test_case of its table, in a child started with
/// @p options, check what happened.
template <typename CaseT>
int check_case(const char* self, int case_idx, const CaseT& test_case, const validation::ProcessOptions& options = {})
{
    // The child: this harness again, no shell (validation_process.h).
    const validation::ProcessResult child = validation::run_self(self, {"--case", std::to_string(case_idx)}, options);
    const std::string&              out   = child.output;

    const bool ran_ok   = child.ok();
    const bool must_run = test_case.must_print == nullptr;
    const bool pass     = must_run ? (ran_ok && out.find("[PHASE PROTOCOL]") == std::string::npos)
                                   : (!ran_ok && out.find(test_case.must_print) != std::string::npos);
    println("[{}/phase-protocol] {:<36} {}{}", variant_name(), test_case.name,
            must_run ? (ran_ok ? "ran" : "STOPPED") : (ran_ok ? "RAN ON" : "stopped"), pass ? "" : "   <-- FAIL");
    if (!pass)
    {
        println("---- child output ----\n{}----------------------", out);
        return 1;
    }
    return 0;
}

} // namespace

int run(int argc, char** argv)
{
    if constexpr (!build_config::use_openmp || build_config::automatic_phases || !test_hooks::force_defer_compiled)
    {
        println("phase_protocol_validation: skipped (OpenMP, phases not automatic, with the test hooks, only)");
        return 77;
    }
    Runtime::init(true);
    if (argc > 2 && std::strcmp(argv[1], "--case") == 0)
    {
        test_hooks::force_defer_every = 7; // the deferred path, every 7th write of every thread
        return child(std::atoi(argv[2]));
    }

    println("=== phase_protocol_validation [variant = {}]  check build: {} ===", variant_name(),
            build_config::any_check ? "yes" : "no");
    int fails = 0;
    if constexpr (build_config::has_ompt)
    {
        for (int k = 0; k < n_ompt_cases; ++k)
        {
            validation::ProcessOptions options;
            options.env = {ompt_table[k].tool ? "OMP_TOOL=enabled" : "OMP_TOOL=disabled", "CHUNK_REQUIRE_OMPT=0"};
            fails += check_case(argv[0], k, ompt_table[k], options);
        }
        println("{}", fails ? "phase_protocol_validation: FAILED" : "phase_protocol_validation: OK");
        return fails ? 1 : 0;
    }
    for (int k = 0; k < n_cases; ++k)
    {
        const Builds builds = case_table[k].builds;
        if (builds == Builds::check_only && !build_config::any_check)
        {
            println("[{}/phase-protocol] {:<36} skipped (check builds only)", variant_name(), case_table[k].name);
            continue;
        }
        if (builds == Builds::release_only && build_config::any_check)
        {
            println("[{}/phase-protocol] {:<36} skipped (release builds only)", variant_name(), case_table[k].name);
            continue;
        }
        fails += check_case(argv[0], k, case_table[k]);
    }
    println("{}", fails ? "phase_protocol_validation: FAILED" : "phase_protocol_validation: OK");
    return fails ? 1 : 0;
}

} // namespace validation::phase_protocol_validation
