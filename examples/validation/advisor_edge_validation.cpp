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
//
// EXIT STATUS: 0 when every check holds, 1 otherwise.

#include <array>       // std::array (the room of the reuse case)
#include <cstddef>     // std::byte, std::size_t
#include <cstdint>     // std::uint64_t
#include <memory>      // std::construct_at, std::destroy_at
#include <type_traits> // std::conditional_t

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int
#include "chunk/zero_array.h"            // zero::Array, zero::Chunk
#include "chunk/zero_or_value_array.h"   // zero_or_value::Array
#include "chunk/zero_any_array.h"        // zero_any::Array
#include "chunk/chunk_size_advisor.h"    // ChunkSizeAdvisor, ChunkSizeReport
#include "chunk/rechunk_decider.h"       // RechunkDecider, RechunkPolicy
#include "chunk/runtime.h"               // Runtime::init
#include "chunk/config.h"                // chunk_config::use_zero*
#include "chunk/print.h"                 // shrink_array::println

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

} // namespace

int run(int /*argc*/, char** /*argv*/)
{
    Runtime::init(true);
    const int fails = ban_holds_without_a_cap() + analyze_without_scans() + chunk_copy_assignment() +
                      address_reuse_starts_afresh() + forget_drops_the_state();
    println("{}", fails ? "advisor_edge_validation: FAILED" : "advisor_edge_validation: OK");
    return fails ? 1 : 0;
}

} // namespace validation::advisor_edge_validation
