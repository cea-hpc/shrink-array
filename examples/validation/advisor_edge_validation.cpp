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

// ============================================================================
// Edge cases of the chunk-size advisor and of the re-chunk decider. Dyn builds.
// ============================================================================
//
//   ban        RechunkDecider::capped_best_index(): an array banned from
//              coarsening (it paid for one bad coarsening) stays at its size
//              whatever max_coarsen_factor is -- 1, "no cap", returned the
//              coarser size before it looked at the ban;
//   no scans   ChunkSizeAdvisor::analyze() with Options::max_mat_scans = 0 on
//              an array that has a materialised chunk returns a report. The
//              sampling stride divided by that option; this array does not
//              reach the sampled branch (it passed before the guard too): the
//              case keeps the call alive, it does not prove the guard;
//   chunk =    zero::Chunk's copy-assignment compiles and copies the state
//              (it named a member that does not exist; nothing instantiated
//              it). zero builds only.
//   reuse      RechunkDecider::consider(): an array built at the address of a
//              destroyed one starts afresh. The decider's state was kept by
//              address alone, so the new array inherited the dead one's
//              back-off (not analysed for up to 8 ticks), and its coarsening
//              ban, visited sizes and pending measurement the same way;
//   forget     RechunkDecider::forget() drops an array's state; the same
//              array otherwise keeps it; a copy has another instance number
//              and an assignment changes none.
//   reserved   rechunk_to() on a reserve()d, empty array changes its
//              geometry and keeps the capacity: set_chunk_size() refused
//              (the array has chunks) and the geometry stayed;
//   phantom    RechunkDecider::consider() logs only a re-chunk that was done:
//              a refused rechunk_to() (forced to a size that is not one)
//              booked an event, and an "after" measurement of no gain then
//              banned coarsening the array.
//   windows    ChunkSizeAdvisor::analyze(): a window over two chunks is one constant
//              when their values are the same bits (same_value), as a compression
//              decides. Compared with ==, -0.0 beside +0.0 counted as a constant
//              the pass would never fold, and NaN beside the same NaN did not;
//   phases     churn::phase_ends(), the divisor of the CHUNK_LOG=rechunk=debug churn
//              trace: one per phase, whoever ends it -- parallel_phase(),
//              finalize_parallel_phase() or the only_flush / after_flush pair. Only
//              the pair counted where the program makes the phase calls.
//
// EXIT STATUS: 0 when every check holds, 1 otherwise.

#include <array>       // std::array (the room of the reuse case)
#include <cstddef>     // std::byte, std::size_t
#include <cstdint>     // std::uint64_t
#include <cstdio>      // std::tmpfile, std::fscanf
#include <limits>      // std::numeric_limits (the NaN of the windows case)
#include <memory>      // std::construct_at, std::destroy_at
#include <type_traits> // std::conditional_t

#include "chunk/internal/chunk_traits.h"   // forward decls + default IntType = int
#include "chunk/zero_array.h"              // zero::Array, zero::Chunk
#include "chunk/zero_or_value_array.h"     // zero_or_value::Array
#include "chunk/zero_any_array.h"          // zero_any::Array
#include "chunk/chunk_size_advisor.h"      // ChunkSizeAdvisor, ChunkSizeReport
#include "chunk/rechunk_decider.h"         // RechunkDecider, RechunkPolicy
#include "chunk/runtime.h"                 // Runtime::init
#include "chunk/config.h"                  // chunk_config::use_zero*
#include "chunk/internal/churn_counters.h" // churn::phase_ends
#include "chunk/internal/pmp_chunk.h"      // pmp::current_team
#include "chunk/phases.h"                  // parallel_phase, finalize_parallel_phase
#include "chunk/print.h"                   // shrink_array::println

#include "validation_harness.h" // run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, variant_name

namespace validation::advisor_edge_validation
{

using namespace shrink_array;

namespace
{

using Arr = std::conditional_t<
    chunk_config::use_zero_any,
    zero_any::Array<double>,
    std::conditional_t<chunk_config::use_zero_or_value, zero_or_value::Array<double>, zero::Array<double>>>;

int report(const char* what, bool ok)
{
    println("[{}/advisor-edge] {:<9} {}", variant_name(), what, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

/// A report whose best size (512) is coarser than the current one (256).
ChunkSizeReport coarser_is_best()
{
    ChunkSizeReport rep;
    rep.table.resize(2);
    rep.table[0].size      = 256;
    rep.table[0].mem_bytes = 100.;
    rep.table[1].size      = 512;
    rep.table[1].mem_bytes = 50.;
    rep.cur                = 0;
    rep.best               = 1;
    return rep;
}

int ban_holds_without_a_cap()
{
    const ChunkSizeReport rep   = coarser_is_best();
    int                   fails = 0;
    for (const unsigned factor : {0U, 1U, 4U})
    {
        RechunkPolicy policy;
        policy.max_coarsen_factor = factor;
        const RechunkDecider decider(policy);
        // Banned: the current size. Not banned: the coarser one (within any cap here).
        fails += decider.capped_best_index(rep, /*banned=*/true) != rep.cur;
        fails += decider.capped_best_index(rep, /*banned=*/false) != rep.best;
    }
    return report("ban", fails == 0);
}

int analyze_without_scans()
{
    Arr array(1 << 16);
    array[3] = 1.0; // one materialised chunk
    ChunkSizeAdvisor<double>::Options options;
    options.max_mat_scans     = 0;
    const ChunkSizeReport rep = ChunkSizeAdvisor<double>::analyze(array, options);
    return report("no scans", rep.cur >= 0 && !rep.table.empty());
}

template <typename ChunkT = zero::Chunk<double>>
int chunk_copy_assignment()
{
    if constexpr (chunk_config::use_zero)
    {
        // The state of a materialised chunk and of a compressed one, copied
        // (the copies share the array's buffers and release nothing).
        Arr array(1 << 16);
        array[3] = 1.0;
        ChunkT from_written;
        ChunkT from_constant;
        from_written  = array.chunk_ref(0);
        from_constant = array.chunk_ref(1);
        return report("chunk =", from_written.written() && !from_constant.written());
    }
    else
    {
        return 0;
    }
}

/// The policy of the two cases below: a coarsening is decided at the first
/// tick whose metadata gain reaches 64 KiB; nothing is re-chunked (dry run).
/// An all-zero array of n_small elements gains less at any size (a settled
/// "gain below deadband": the decider backs off), one of n_large gains more.
RechunkPolicy quick_dry_policy()
{
    RechunkPolicy policy;
    policy.stability_ticks             = 1;
    policy.cooldown_ticks              = 0;
    policy.coarsen_min_meta_gain_bytes = std::size_t{64} << 10U;
    policy.coarsen_min_meta_rate       = 0.;
    policy.dry_run                     = true;
    return policy;
}

constexpr int n_small = 1 << 12;
constexpr int n_large = 1 << 22;

/// Ticks first..last: true as soon as consider() decides a move.
bool decides(RechunkDecider& decider, Arr& array, int first, int last)
{
    bool decided = false;
    for (int tick = first; tick <= last; ++tick)
    {
        decided = decider.consider<double>(array, tick, tick, "array") || decided;
    }
    return decided;
}

/// An array built where another one lived starts afresh: the dead array's
/// back-off (settled "no move", next look 8 ticks later) is not its own.
int address_reuse_starts_afresh()
{
    RechunkDecider                                  decider(quick_dry_policy());
    alignas(Arr) std::array<std::byte, sizeof(Arr)> room{};
    auto* const                                     slot  = reinterpret_cast<Arr*>(room.data()); // NOLINT
    int                                             fails = 0;

    Arr* const first = std::construct_at(slot, n_small);
    fails += decides(decider, *first, 0, 6); // analysed at 0, 2, 6: next look at 14
    const std::uint64_t first_serial = first->instance_serial();
    std::destroy_at(first);

    Arr* const second = std::construct_at(slot, n_large); // the same address
    fails += second->instance_serial() == first_serial;
    fails += !decides(decider, *second, 7, 9); // before 14: only a fresh state looks at it
    fails += decider.tracked() != 1;
    std::destroy_at(second);
    return report("reuse", fails == 0);
}

/// The same array keeps its state (the back-off holds while it grows), until
/// forget() drops it. A moved-to or copied array is another
/// object: another number.
int forget_drops_the_state()
{
    RechunkDecider decider(quick_dry_policy());
    Arr            array(n_small);
    int            fails = 0;
    fails += decides(decider, array, 0, 6); // settled: next look at 14
    array.resize(n_large);
    fails += decides(decider, array, 7, 9); // the same array: still backing off
    decider.forget(&array);
    fails += decider.tracked() != 0;
    fails += !decides(decider, array, 10, 12);

    const std::uint64_t serial = array.instance_serial();
    Arr                 copy(array);
    Arr                 other(1 << 10);
    fails += copy.instance_serial() == serial;
    other = array; // an assignment changes neither number
    fails += array.instance_serial() != serial || other.instance_serial() == serial;
    return report("forget", fails == 0);
}

/// A reserve()d array is re-chunked: the new geometry, the capacity kept,
/// the ambient size untouched, and the array usable at its new size.
int reserved_array_rechunks()
{
    int                fails   = 0;
    const unsigned int ambient = active_chunk_size();
    Arr                array;
    array.reserve(n_large);
    const unsigned int from = array.chunk_size();
    const unsigned int to   = from >= 1024U ? from / 2U : from * 2U;
    array.rechunk_to(to);
    fails += array.chunk_size() != to;
    fails += !array.empty();
    fails += array.capacity() < static_cast<std::size_t>(n_large);
    fails += active_chunk_size() != ambient;
    array.resize(n_large);
    array[n_large - 1] = 3.;
    fails += array.chunk_size() != to || static_cast<double>(array[n_large - 1]) != 3.;
    return report("reserved", fails == 0);
}

/// The re-chunks print_rechunk_log() reports.
int logged_rechunks(const RechunkDecider& decider)
{
    std::FILE* const out = std::tmpfile();
    if (out == nullptr)
    {
        return -1;
    }
    decider.print_rechunk_log(out);
    std::rewind(out);
    int count = -1;
    if (std::fscanf(out, "Re-chunks performed: %d", &count) != 1) // NOLINT(cert-err34-c)
    {
        count = -1;
    }
    std::fclose(out);
    return count;
}

/// A refused rechunk_to() is not an event; a reserve()d array that the
/// decider coarsens is re-chunked for real.
int refused_rechunk_is_not_logged()
{
    int fails = 0;
    {
        RechunkPolicy policy = quick_dry_policy();
        policy.dry_run       = false;
        policy.force_size    = 100; // neither a power of two nor a multiple of 64
        RechunkDecider decider(policy);
        Arr            array(n_small);
        const unsigned from = array.chunk_size();
        fails += decides(decider, array, 0, 2);
        fails += array.chunk_size() != from;
        fails += logged_rechunks(decider) != 0;
    }
    {
        RechunkPolicy policy = quick_dry_policy();
        policy.dry_run       = false;
        RechunkDecider decider(policy);
        Arr            array;
        array.reserve(n_large);
        const unsigned from = array.chunk_size();
        fails += !decides(decider, array, 0, 0); // one tick: one coarsening
        fails += array.chunk_size() == from;
        fails += logged_rechunks(decider) != 1;
    }
    return report("phantom", fails == 0);
}

/// Materialised chunks forecast at 384 elements for an array of 256-element chunks:
/// chunk 1 varied then @p tail on its second half, chunk 2 constant at @p next, the
/// others zero. The window [384, 768) covers that half and chunk 2. -1: no such row.
std::int64_t forecast_at_384(double tail, double next)
{
    Arr array;
    array.set_chunk_size(256U);
    array.resize(256 * 12);
    maybe_set_second_value(array, std::numeric_limits<double>::quiet_NaN());
    // NaNs on purpose; the next array built turns the check on again.
    chunk_config::CheckNaN<chunk_config::do_check>::update(false);
    for (int i = 256; i < 768; ++i)
    {
        array[i] = i < 384 ? 1.0 + i : (i < 512 ? tail : next);
    }
    array.compress();
    const ChunkSizeReport rep = ChunkSizeAdvisor<double>::analyze(array);
    for (const ChunkSizeEstimate& row : rep.table)
    {
        if (row.size == 384U)
        {
            return row.mat;
        }
    }
    return -1;
}

int windows_compare_the_bits()
{
    constexpr double   nan      = std::numeric_limits<double>::quiet_NaN();
    const std::int64_t constant = forecast_at_384(0.0, 0.0);
    int                fails    = 0;
    fails += constant < 0;
    fails += forecast_at_384(5.0, 0.0) != constant + 1; // two values: the window stays materialised
    fails += forecast_at_384(-0.0, 0.0) != constant + 1;
    if constexpr (!chunk_config::use_zero) // zero folds zeros only
    {
        fails += forecast_at_384(nan, nan) != constant;
    }
    return report("windows", fails == 0);
}

/// Writes the whole array from the calling team.
void write_all(Arr& array, int round)
{
    pmp::current_team().for_static(0, n_small, [&](int i) { array[i] = i % 3 == 0 ? 0. : round + i; });
}

int one_count_per_phase()
{
    constexpr int rounds = 5;
    Arr           array(n_small);
    int           fails = 0;
    const auto    count = [&](const char* what, const auto& phase)
    {
        const long before = churn::phase_ends();
        for (int round = 0; round < rounds; ++round)
        {
            phase(round);
        }
        const long counted = churn::phase_ends() - before;
        if (counted != rounds)
        {
            println("  {}: {} phases counted, expected {}", what, counted, rounds);
            ++fails;
        }
    };
    count("parallel_phase()", [&](int round) { parallel_phase([&] { write_all(array, round); }); });
    if constexpr (build_config::use_openmp)
    {
        count("finalize_parallel_phase()",
              [&](int round)
              {
#pragma omp parallel
                  {
                      if constexpr (build_config::needs_explicit_phases)
                      {
                          begin_parallel_phase();
                      }
                      write_all(array, round);
                  }
                  finalize_parallel_phase();
              });
        count("only_flush / after_flush",
              [&](int round)
              {
#pragma omp parallel
                  {
                      if constexpr (build_config::needs_explicit_phases)
                      {
                          begin_parallel_phase();
                      }
                      write_all(array, round);
                      finalize_parallel_phase_only_flush();
                  }
                  finalize_parallel_phase_after_flush();
              });
    }
    return report("phases", fails == 0);
}

} // namespace

int run(int /*argc*/, char** /*argv*/)
{
    Runtime::init(true);
    const int fails = ban_holds_without_a_cap() + analyze_without_scans() + chunk_copy_assignment() +
                      address_reuse_starts_afresh() + forget_drops_the_state() + reserved_array_rechunks() +
                      refused_rechunk_is_not_logged() + windows_compare_the_bits() + one_count_per_phase();
    println("{}", fails ? "advisor_edge_validation: FAILED" : "advisor_edge_validation: OK");
    return fails ? 1 : 0;
}

} // namespace validation::advisor_edge_validation
