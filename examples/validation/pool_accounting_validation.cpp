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
// Pool-accounting harness. Variant-agnostic: tests zero / zero_or_value / zero_any
// depending on the compile-time macro (CHUNK_VARIANT_ZERO*), like the
// other harnesses here.
// ============================================================================
//
// Guards the manager's bookkeeping across an array's life: what it counts and
// what it parks must match what is actually alive.
//
// WHAT IT CHECKS
//
//   1. total_chunk_create tracks the chunks ALIVE: it grows by an array's chunk
//      count at creation and comes back down by the same amount at clear().
//      That count feeds the compression threshold
//      (total_chunk_create / (factor_div * threads), floored): one that only
//      grew would raise the threshold with the program's history until
//      compression all but stops. After every array is gone the recomputed
//      threshold must be back at the floor.
//   2. The buffers a cleared array held are parked for reuse, in exact number
//      (every written chunk, none twice), and the next array takes them back.
//      The pools are per rank and an array is filled and cleared under two
//      different distributions of its chunks over the team, so a rank can run
//      dry and allocate fresh while another keeps a leftover: the residue is
//      allowed up to one buffer per thread (it is 0 at one thread). Serial
//      builds free instead of parking, so there the pools stay empty.
//   3. Dynamic geometry only: a rechunk_to() leaves nothing parked at the OLD
//      geometry once its drain has run, and the count of chunks alive follows
//      the new geometry.
//   4. need_load_balance_reuse_list() is false once the pools are
//      released (its value with blocks parked depends on the team: shown).
//   5. The pools' other public entry points, with blocks parked: the byte
//      count (reuse_pool_bytes) is zero exactly when no block is parked,
//      the per-type breakdown prints, load_balance_reuse_list() moves blocks
//      between ranks without losing or adding one, and
//      clear_all_reuse_lists() leaves nothing parked (blocks nor bytes).
//   6. Dynamic threaded builds: the allocator set and the reuse lists of an array
//      large enough to own them (alloc_key() != 0) go with the storage: one set
//      whatever the number of re-chunks, none after clear() or the destructor.
//      The buffers such an array parks are counted like the others (blocks, blocks at
//      a size, bytes). Rounds of writes from rank 0 then park at most one round more:
//      the pass leaves a buffer on the list of the rank whose share holds its chunk.
//   7. The deferred-op pool of an object size does not depend on the type that
//      first used it: a block recycled by an op of type A, then a reset of the
//      registry (every phase end does one), is reused by the next op of type B,
//      of the same size.
//   8. CHUNK_STATS builds: the bytes counted as freed. Every chunk of an array compressed
//      to a constant counts its buffer once, and once the array is gone, its other
//      buffers released by the teardown, the bytes freed equal those allocated or reused.
//   9. A loop of constructions and destructions holds a bounded number of buffers, whoever
//      destroys: the calling thread (small arrays), one thread of a region (`single`), a team
//      whose shares are not those of the writes, or a resize() that shrinks. A rank pops its
//      own list only: buffers left on another one are allocated anew at every round. Also with
//      no phase at all: written by the calling thread, released by a team.
//  10. The same loop, the array destroyed by each rank of a region in turn: the lists' own
//      room stays bounded too. A pile once moved gives it back, or every rank that has
//      destroyed an array keeps a pointer per buffer of it.
//  11. The buffers' order (buffer_order.h), at one thread: an array compressed to a constant by
//      the pass its writes trigger, or by the one between two regions, then written again, and
//      an array built after another was destroyed, get the buffers in the order they were in
//      (the passes: not with the standard allocator, where malloc decides).
//   0. First of all: a second Runtime::init() with the other
//      argument leaves the block size alone (every allocator of a type must
//      cut its slabs to one size); the same argument again is a harmless repeat.
//
// Then the library's own teardown, as compress_roundtrip_validation does.
//
// Compile OMP or non-OMP, static or dyn, check. Exit 0 = every count matches.

#include <algorithm>   // std::max, std::min
#include <array>       // std::array (case 7)
#include <cstddef>     // std::byte (case 7)
#include <optional>    // std::optional (case 6: an array destroyed inside a region)
#include <type_traits> // std::conditional_t
#include <vector>      // std::vector (case 9)

#include "chunk/internal/chunk_traits.h"            // forward decls + default IntType = int
#include "chunk/runtime.h"                          // Runtime::init
#include "chunk/internal/zero_chunk.h"              // release_chunk_pools, *_reuse_list(s)
#include "chunk/internal/chunk_size_policy.h"       // const_buffer_size
#include "chunk/internal/chunk_stats.h"             // ChunkStatsThr, reduce_chunk_stats (case 8)
#include "chunk/config.h"                           // chunk_config::use_zero*
#include "chunk/internal/pmp_chunk.h"               // CHUNK_PMP_MAX_THREADS, pmp::current_team
#include "chunk/phases.h"                           // parallel_phase
#include "chunk/internal/zero_chunk_def.h"          // ChunkDef
#include "chunk/internal/zero_or_value_chunk_def.h" // zero_or_value::ChunkDef
#include "chunk/internal/zero_any_chunk_def.h"      // zero_any::ChunkDef
#include "chunk/internal/env_parse.h"               // env_number / arg_number (checked, not atoi)
#include "chunk/print.h"                            // shrink_array::println
#include "chunk/internal/singleton.h"               // Singleton
#include "chunk/internal/type_state_registry.h"     // TypeStateRegistry: ready_block_size, reuse_pool_bytes
#include "chunk/internal/deferred_op_pool.h"        // OpRegistry, CtxRegistry (case 7)

#include "buffer_order.h"       // chunk_buffers, compare_buffer_order, buffers_in_order, pass_parks_buffers (case 11)
#include "validation_harness.h" // run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, variant_name, maybe_set_second_value

namespace validation::pool_accounting_validation
{

using namespace shrink_array;

using VariantDef =
    std::conditional_t<chunk_config::use_zero_any,
                       zero_any::ChunkDef,
                       std::conditional_t<chunk_config::use_zero_or_value, zero_or_value::ChunkDef, zero::ChunkDef>>;

// Serial builds free a cleared array's buffers outright; threaded ones
// (OpenMP, std) park them.
constexpr bool parks_on_clear = build_config::threaded;

using Manager = ArrayChunkTraits<Array<double>>::ManagerType;

static int  g_fails = 0;
static void expect(bool ok, const char* what, long got, long want)
{
    if (ok)
    {
        println("[{}] OK   {:<58} {}", variant_name(), what, got);
    }
    else
    {
        println("[{}] FAIL {:<58} got={} expected={}", variant_name(), what, got, want);
        ++g_fails;
    }
}

/// Materialise every chunk of @p arr with a value that is neither constant,
/// on a team of the build's backend (parallel_phase: OpenMP, or the std backend,
/// where an `omp parallel for` would run on one thread and take the parked
/// buffers of one rank only), static blocks of whole chunks. Blocks of elements
/// would split a chunk between two ranks whenever the team size does not divide
/// the chunk grid (288 threads): both ranks then take a buffer for it, the loser
/// of the race parks its own, and the exact counts below see one buffer more.
static void materialise_all(Array<double>& arr, long count)
{
    const auto csz    = static_cast<long>(arr.chunk_size());
    const long chunks = (count + csz - 1) / csz;
    parallel_phase(
        [&]
        {
            pmp::current_team().for_static(0L, chunks,
                                           [&](long c)
                                           {
                                               const long end = std::min(count, (c + 1) * csz);
                                               for (long i = c * csz; i < end; ++i)
                                               {
                                                   arr[i] = 1.0 + static_cast<double>(i);
                                               }
                                           });
        });
}

/// Case 7. Two types of one size, as two deferred ops of different element types.
struct PoolProbeA
{
    std::array<std::byte, 72> bytes;
};
struct PoolProbeB
{
    std::array<std::byte, 72> bytes;
};
static_assert(sizeof(PoolProbeA) == sizeof(PoolProbeB));

/// Case 7, on the op registry (OpRegistry) or the ctx one (CtxRegistry).
template <typename Registry>
static void check_pool_type_order(const char* what)
{
    if constexpr (build_config::pool_no_reuse)
    {
        println("[{}]      {}: CHUNK_POOL_NO_REUSE, no reuse to check", variant_name(), what);
    }
    else
    {
        void* const a = Registry::template get_or_create<PoolProbeA>()->allocate_raw();
        Registry::template get_or_create<PoolProbeA>()->recycle(a);
        Registry::reset(); // what reset_all() does at a phase end
        void* const b = Registry::template get_or_create<PoolProbeB>()->allocate_raw();
        expect(b == a, what, b == a ? 1 : 0, 1);
        Registry::template get_or_create<PoolProbeB>()->recycle(b);
    }
}

/// Case 6. 2^26 elements, nearly all constant (no buffer): at 16 and 32 elements per chunk the
/// chunk table is past CHUNK_ALLOC_AFFINITY_MIN_BYTES (16 MiB), for a few dozen buffers.
/// A template, so that the builds without keyed sets do not see the body.
template <typename Arr>
static void check_keyed_sets()
{
    if constexpr (build_config::chunk_dynamic && build_config::use_fast_alloc && build_config::threaded &&
                  build_config::alloc_affinity_min_bytes != 0)
    {
        constexpr int count  = 1 << 26;
        constexpr int stride = 1 << 20;
        const auto    sets   = [] { return static_cast<long>(Manager::keyed_set_count()); };
        const long    before = sets(); // 0, or those of the arrays alive
        {
            Arr arr;
            arr.set_chunk_size(16U);
            arr.resize(count);
            maybe_set_second_value(arr, 3.5);
            const auto write = [&]
            {
                for (int i = 0; i < count; i += stride)
                {
                    arr[i] = 1.0 + i;
                }
            };
            write();
            long most  = 0;
            long wrong = 0;
            for (int round = 0; round < 6; ++round)
            {
                arr.rechunk_to(round % 2 == 0 ? 32U : 16U);
                most = std::max(most, sets() - before);
                for (int i = 0; i < count; i += stride)
                {
                    wrong += arr[i] == 1.0 + i ? 0 : 1;
                }
            }
            expect(arr.alloc_key() != 0, "a re-chunked large array owns its allocators", arr.alloc_key() != 0, 1);
            expect(most == 1, "one keyed set, whatever the number of re-chunks", most, 1);
            expect(wrong == 0, "values kept across the re-chunks", wrong, 0);

            // Written back to zero, its chunks compress and their buffers are parked on the
            // array's own lists: a block goes by its slab's owner_key (free_block_to_pool()).
            const unsigned size    = arr.chunk_size();
            const auto     at_size = [size] { return static_cast<long>(Manager::reuse_pool_blocks_at(size)); };
            const auto     bytes   = []
            { return static_cast<long>(Singleton<TypeStateRegistry>::get_ref().reuse_pool_bytes()); };
            const auto blocks   = [] { return static_cast<long>(Manager::reuse_pool_blocks()); };
            const long blocks0  = blocks();
            const long at_size0 = at_size();
            const long bytes0   = bytes();
            const long written  = arr.written_chunk_count();
            for (int i = 0; i < count; i += stride)
            {
                arr[i] = 0.0;
            }
            if constexpr (build_config::needs_explicit_phases)
            {
                shrink_array::finalize_parallel_phase();
            }
            else
            {
                parallel_phase([] { /* the phase alone */ });
            }
            pass_of_aggressive_mode();
            const long parked = written - arr.written_chunk_count();
            expect(parked > 0, "the zeroed chunks of the large array compressed", parked, written);
            expect(blocks() - blocks0 == parked, "reuse_pool_blocks() counts what it parked", blocks() - blocks0,
                   parked);
            expect(at_size() - at_size0 == parked, "reuse_pool_blocks_at() counts what it parked", at_size() - at_size0,
                   parked);
            const long want_bytes = parked * static_cast<long>(size * sizeof(double));
            expect(bytes() - bytes0 == want_bytes, "reuse_pool_bytes() counts what it parked", bytes() - bytes0,
                   want_bytes);
            // Written and zeroed again: each round takes back the buffers the last one parked.
            const auto zero_and_end = [&]
            {
                for (int i = 0; i < count; i += stride)
                {
                    arr[i] = 0.0;
                }
                if constexpr (build_config::needs_explicit_phases)
                {
                    shrink_array::finalize_parallel_phase();
                }
                else
                {
                    parallel_phase([] { /* the phase alone */ });
                }
                pass_of_aggressive_mode();
            };
            for (int round = 0; round < 5; ++round)
            {
                write();
                zero_and_end();
            }
            // The rounds write from rank 0, outside a region; the pass releases a buffer
            // on the list of the rank whose share of the team holds the chunk, which counts
            // it as misplaced and gives it back to rank 0 only past the reuse budget
            // (rehome_parked()). Rank 0 meanwhile takes new buffers for one round: on a
            // team of more than one rank the count settles at once at no more than one
            // round more, and stays there (measured on GH200 over 20 rounds: 64 at 8
            // threads, 114-116 at 64, 126-128 at 288).
            const long extra = std::min(parked, static_cast<long>(Manager::get_max_parked_buffers(0U)));
            const long after = blocks() - blocks0;
            expect(after >= parked && after <= parked + extra,
                   "five more rounds park no more than one round more than the first", after, parked + extra);
            print_all_reuse_pool_breakdown("[keyed]");

            arr.clear();
            expect(sets() == before, "the keyed set retired by clear()", sets() - before, 0);
            arr.resize(count);
            expect(sets() == before + 1, "... and registered again by resize()", sets() - before, 1);
            write();
        }
        expect(sets() == before, "the keyed set retired by the destructor", sets() - before, 0);

        // Destroyed inside a region (the team waits), the set cannot be retired there: the next
        // retire at a sequential point takes it.
        const auto build_keyed = [](Arr& arr)
        {
            arr.set_chunk_size(16U);
            arr.resize(count);
            maybe_set_second_value(arr, 3.5);
            arr[0] = 1.0;
            arr.rechunk_to(32U);
        };
        {
            std::optional<Arr> in_region(std::in_place);
            build_keyed(*in_region);
            expect(sets() == before + 1, "a second keyed array, one set", sets() - before, 1);
            parallel_phase([&] { pmp::current_team().single([&] { in_region.reset(); }); });
            Arr outside;
            build_keyed(outside);
        }
        expect(sets() == before, "the set of an array destroyed in a region retired at the next sequential retire",
               sets() - before, 0);
    }
}

#if CHUNK_OPT_STATS
/// The totals of every variant: a build holds arrays of one here.
static ChunkStatsThr stats_now()
{
    ChunkStatsThr all{};
    for (int v = 0; v < chunk_stats_n_variant; ++v)
    {
        const ChunkStatsThr stats = reduce_chunk_stats(v);
        all.bytes_alloc += stats.bytes_alloc;
        all.bytes_reused += stats.bytes_reused;
        all.bytes_freed += stats.bytes_freed;
        all.compress += stats.compress;
    }
    return all;
}

/// Case 8. Whole chunks only: half of them compressed, the others left to the teardown.
static void check_freed_bytes()
{
    const ChunkStatsThr before = stats_now();
    {
        Array<double> arr(1 << 14);
        const auto    csz    = static_cast<long>(arr.chunk_size());
        const long    count  = (static_cast<long>(arr.size()) / csz) * csz;
        const long    zeroed = (count / csz / 2) * csz;
        materialise_all(arr, count);
        const ChunkStatsThr full = stats_now();
        parallel_phase([&] { pmp::current_team().for_static(0L, zeroed, [&](long i) { arr[i] = 0.0; }); });
        arr.compress();
        const ChunkStatsThr half  = stats_now();
        const long          folds = half.compress - full.compress;
        expect(folds == zeroed / csz, "CHUNK_STATS: one compression per zeroed chunk", folds, zeroed / csz);
        const long freed = half.bytes_freed - full.bytes_freed;
        const long want  = zeroed * static_cast<long>(sizeof(double));
        expect(freed == want, "CHUNK_STATS: the bytes those compressions freed", freed, want);
    }
    const ChunkStatsThr after = stats_now();
    const long          taken = after.bytes_alloc + after.bytes_reused - before.bytes_alloc - before.bytes_reused;
    const long          freed = after.bytes_freed - before.bytes_freed;
    expect(taken > 0, "CHUNK_STATS: the array took buffers", taken, taken);
    expect(freed == taken, "CHUNK_STATS: array gone, as many bytes freed as taken", freed, taken);
}
#endif

/// Case 9. @p arrays arrays of @p count elements, written by the team and given to @p release,
/// round after round: the buffers parked stay within two rounds' worth and the reuse budget.
template <typename Release>
static void check_bounded_loop(const char* what, int arrays, int count, Release&& release)
{
    constexpr int rounds  = 24;
    long          written = 0;
    long          most    = 0;
    clear_all_reuse_lists();
    for (int round = 0; round < rounds; ++round)
    {
        std::vector<std::optional<Array<double>>> live(static_cast<std::size_t>(arrays));
        for (auto& arr : live)
        {
            arr.emplace(count);
        }
        parallel_phase(
            [&]
            {
                for (auto& arr : live)
                {
                    pmp::current_team().for_static(0, count, [&](int i) { (*arr)[i] = 1.0 + i; });
                }
            });
        written = 0;
        for (const auto& arr : live)
        {
            written += arr->written_chunk_count();
        }
        release(live);
        live.clear();
        most = std::max(most, static_cast<long>(Manager::reuse_pool_blocks()));
    }
    const long bound = (3 * written) + (2L * Manager::get_max_parked_buffers(0U));
    expect(most <= bound, what, most, bound);
}

/// Case 9, no phase: @p count elements written by the calling thread and given to @p release,
/// which a team runs, outside any region. No phase end puts the buffers back.
template <typename Release>
static void check_loop_without_phase(const char* what, int count, Release&& release)
{
    const long threads = CHUNK_PMP_MAX_THREADS;
    long       written = 0;
    long       most    = 0;
    clear_all_reuse_lists();
    for (long round = 0; round < 3 * (threads + 6); ++round)
    {
        {
            Array<double> arr(count);
            for (int i = 0; i < count; ++i)
            {
                arr[i] = 1.0 + i;
            }
            written = arr.written_chunk_count();
            release(arr);
        }
        most = std::max(most, static_cast<long>(Manager::reuse_pool_blocks()));
    }
    // std-alloc: nobody owns a buffer, every rank's list ends up with a round's worth.
    const long rounds = build_config::use_fast_alloc ? 3 : threads + 3;
    const long bound  = (rounds * written) + (2L * Manager::get_max_parked_buffers(0U));
    expect(most <= bound, what, most, bound);
    clear_all_reuse_lists();
}

static void check_bounded_loops()
{
    if constexpr (parks_on_clear)
    {
        using Live       = std::vector<std::optional<Array<double>>>;
        const auto csz   = static_cast<int>(Array<double>(1).chunk_size());
        const int  small = (400 * csz) + (csz / 2); // under the size a teardown takes a team for
        const int  large = (3000 * csz) + (csz / 2);
        check_bounded_loop("loop: small arrays, destroyed by the calling thread", 8, small,
                           [](Live&) { /* destroyed as is */ });
        check_bounded_loop("loop: an array destroyed by a team", 1, large, [](Live&) { /* destroyed as is */ });
        check_bounded_loop("loop: arrays shrunk by the calling thread", 8, small,
                           [](Live& live)
                           {
                               for (auto& arr : live)
                               {
                                   arr->resize(1);
                               }
                           });
        check_bounded_loop(
            "loop: an array destroyed by one thread of a region", 1, large, [](Live& live)
            { pmp::team(pmp::Options{}, [&](pmp::Team& team) { team.single([&] { live.clear(); }); }); });
        check_loop_without_phase("loop: no phase, an array destroyed by a team", large,
                                 [](Array<double>&) { /* destroyed as is */ });
        check_loop_without_phase("loop: no phase, an array shrunk by a team", large,
                                 [](Array<double>& arr) { arr.resize(1); });
    }
}

/// Case 10. The room of the calling type's reuse lists, in buffers, after each rank had its pile.
static void check_list_room()
{
    if constexpr (parks_on_clear)
    {
        const int  threads = CHUNK_PMP_MAX_THREADS;
        const auto csz     = static_cast<int>(Array<double>(1).chunk_size());
        // Not a multiple of the ranks: the remainder of the division stays on the pile's list.
        const int count   = ((5000 * threads) + (threads / 2)) * csz;
        long      written = 0;
        clear_all_reuse_lists();
        for (int round = 0; round < std::min(threads, 12) + 1; ++round)
        {
            std::optional<Array<double>> arr(count);
            parallel_phase([&] { pmp::current_team().for_static(0, count, [&](int i) { (*arr)[i] = 1.0 + i; }); });
            written = arr->written_chunk_count();
            pmp::team(pmp::Options{},
                      [&](pmp::Team& /*team*/)
                      {
                          if (CHUNK_PMP_THREAD_RANK == round % CHUNK_PMP_NUM_THREADS)
                          {
                              arr.reset();
                          }
                      });
        }
        long room = 0;
        for (int rank = 0; rank < threads; ++rank)
        {
            room +=
                static_cast<long>(Manager::get_reuse_list_for_size(rank, static_cast<unsigned int>(csz)).capacity());
        }
        const long bound = (4 * written) + (1024L * threads);
        expect(room <= bound, "loop: room of the lists, a destroying rank after the other", room, bound);
        clear_all_reuse_lists();
    }
}

/// Case 11, one array of @p chunks chunks: compressed to @p constant, then destroyed.
static void check_buffer_order(const char* size, long chunks, double constant)
{
    clear_all_reuse_lists();
    const auto csz   = static_cast<long>(Array<double>(1).chunk_size());
    const long count = chunks * csz;

    const auto report = [&](const char* what, const BufferOrder& order, bool parked)
    {
        println("[{}]      buffer order, {} array, constant {}, {}: {} pairs kept, {} reversed, of {}", variant_name(),
                size, constant, what, order.kept, order.reversed, chunks - 1);
        if (parked)
        {
            expect(buffers_in_order(order, chunks - 1), "buffers taken back in the order they were in", order.kept,
                   chunks - 1);
        }
    };

    std::vector<const void*> before;
    {
        Array<double> arr(static_cast<int>(count));
        maybe_set_second_value(arr, 3.5);
        materialise_all(arr, count);
        before = chunk_buffers(arr, chunks);
        parallel_phase([&] { pmp::current_team().for_static(0L, count, [&](long i) { arr[i] = constant; }); });
        compress_all();
        expect(arr.written_chunk_count() == 0, "every chunk compressed before the second write",
               arr.written_chunk_count(), 0);
        materialise_all(arr, count);
        const auto after = chunk_buffers(arr, chunks);
        report("compressed", compare_buffer_order(before, after), pass_parks_buffers);
        before = after;
    }
    Array<double> next(static_cast<int>(count));
    materialise_all(next, count);
    report("destroyed", compare_buffer_order(before, chunk_buffers(next, chunks)), true);
}

/// Case 11. Under the floor of the list a write's pass waits for, then far above it.
static void check_buffer_orders()
{
    if constexpr (parks_on_clear)
    {
        if (CHUNK_PMP_MAX_THREADS != 1)
        {
            return; // a list per rank, and the chunks are not compressed by the rank that wrote them
        }
        for (const double constant : {0.0, 3.5})
        {
            if (constant != 0.0 && !chunk_config::use_zero_any && !chunk_config::use_zero_or_value)
            {
                continue; // zero compresses to T{} only
            }
            check_buffer_order("small", VariantDef::size_min_list_chunk_to_check_compress / 2, constant);
            check_buffer_order("large", 20L * VariantDef::size_min_list_chunk_to_check_compress, constant);
        }
        clear_all_reuse_lists();
    }
}

int run(int argc, char** argv)
{
    const long count = argc > 1 ? shrink_array::arg_number<long>(argv[1], 1L << 20, "N") : (1L << 20);

    Runtime::init(true);

    println("=== pool_accounting_validation [variant = {}]  N={}  threads={} ===", variant_name(), count,
            CHUNK_PMP_MAX_THREADS);

    // --- 0. one block size per process ------------------------------------
    const auto block_size = []
    { return static_cast<long>(Singleton<TypeStateRegistry>::get_ref().ready_block_size()); };
    const long blocks = block_size();
    Runtime::init(false); // refused, with a warning
    expect(block_size() == blocks, "init(false) after (true) keeps the block size", block_size(), blocks);
    Runtime::init(true);
    expect(block_size() == blocks, "init(true) again keeps the block size", block_size(), blocks);

    const long base = Manager::get_total_chunk_create();
    expect(Manager::reuse_pool_blocks() == 0, "pools empty at start", (long)Manager::reuse_pool_blocks(), 0);

    // --- 1. count alive: two arrays, then one cleared, then both ------------
    long chunks_a = 0;
    long chunks_b = 0;
    {
        Array<double> arr(count);
        maybe_set_second_value(arr, 3.5);
        chunks_a = Manager::get_total_chunk_create() - base;
        expect(chunks_a > 0, "total_chunk_create grew by a's chunks", chunks_a, chunks_a);

        Array<double> half(count / 2);
        maybe_set_second_value(half, 3.5);
        chunks_b = Manager::get_total_chunk_create() - base - chunks_a;
        expect(chunks_b > 0, "total_chunk_create grew by b's chunks", chunks_b, chunks_b);

        materialise_all(arr, count);
        materialise_all(half, count / 2);
        // The array keeps one chunk past the last element (N / csz + 1), so when
        // N is a multiple of the chunk size that spare chunk is never written.
        const auto csz       = static_cast<long>(arr.chunk_size());
        const long covering  = (count + csz - 1) / csz;
        const long written_a = arr.written_chunk_count();
        expect(written_a == covering, "a fully materialised (written == chunks covering N)", written_a, covering);

        // --- 2. parking: a's buffers go to the pools, exactly ----------------
        // Unless a owns its slabs (per-array affinity, alloc_key() != 0): then
        // clear() drains its lists straight back to its allocator set, whose
        // slabs empty, and NOTHING stays parked. The default threshold keeps
        // this harness's arrays below the line; -DCHUNK_ALLOC_AFFINITY_MIN_BYTES=1
        // puts every array above it, and this is what the check expects then.
        const bool a_owns_slabs = arr.alloc_key() != 0;
        arr.clear();
        expect(Manager::get_total_chunk_create() == base + chunks_b,
               "total_chunk_create back down by a's chunks after a.clear()", Manager::get_total_chunk_create(),
               base + chunks_b);
        const auto parked      = static_cast<long>(Manager::reuse_pool_blocks());
        const long want_parked = (parks_on_clear && !a_owns_slabs) ? written_a : 0;
        expect(parked == want_parked,
               a_owns_slabs     ? "a owned its slabs: nothing parked after a.clear()"
               : parks_on_clear ? "a's written buffers parked for reuse"
                                : "serial: nothing parked",
               parked, want_parked);

        // The next array takes them back.
        Array<double> third(count);
        maybe_set_second_value(third, 3.5);
        materialise_all(third, count);
        const long written_c    = third.written_chunk_count();
        const auto parked_after = static_cast<long>(Manager::reuse_pool_blocks());
        const long want_after   = parked > written_c ? parked - written_c : 0;
        const auto slack        = static_cast<long>(CHUNK_PMP_MAX_THREADS); // per-rank pools, see the header
        expect(parked_after >= want_after && parked_after <= want_after + slack,
               "pools drained by what c materialised (+/- one per rank)", parked_after, want_after);

        // --- 3. re-chunk (dyn): nothing left parked at the old geometry ------
        if constexpr (build_config::chunk_dynamic)
        {
            const unsigned old_size = half.chunk_size();
            const unsigned new_size = old_size * 4 <= shrink_array::const_buffer_size ? old_size * 4 : old_size / 2;
            if (new_size != old_size)
            {
                const long before = Manager::get_total_chunk_create();
                half.rechunk_to(new_size);
                expect(half.chunk_size() == new_size, "b re-chunked to the new geometry", half.chunk_size(), new_size);
                const auto at_old = static_cast<long>(Manager::reuse_pool_blocks_at(old_size));
                expect(at_old == 0, "nothing parked at the OLD geometry after rechunk_to", at_old, 0);
                // Chunks alive followed the geometry: fewer chunks at a larger size.
                const long delta = Manager::get_total_chunk_create() - before;
                const long want  = static_cast<long>(half.written_chunk_count()) - chunks_b;
                expect(delta <= 0 && delta >= want - 1, "total_chunk_create follows the new chunk count", delta, want);
            }
        }
    } // b and c cleared here

    expect(Manager::get_total_chunk_create() == base,
           "total_chunk_create back to its start value once every array is gone", Manager::get_total_chunk_create(),
           base);

    check_keyed_sets<Array<double>>();

#if CHUNK_OPT_STATS
    // --- 8. the bytes the statistics count as freed --------------------------
    check_freed_bytes();
#endif

    // --- 9. construction and destruction in a loop ----------------------------
    check_bounded_loops();
    check_list_room();

    // --- 11. the order of the buffers taken back --------------------------------
    check_buffer_orders();

    // --- 7. one deferred-op pool per size, whatever type comes first ----------
    check_pool_type_order<OpRegistry>("op pool: a type of the same size reuses the block after reset");
    check_pool_type_order<CtxRegistry>("ctx pool: a type of the same size reuses the block after reset");

    Manager::compute_size_max_number_of_chunk_to_check_compress();
    expect(
        Manager::get_size_max_number_of_chunk_to_check_compress() == VariantDef::size_min_list_chunk_to_check_compress,
        "compression threshold back at the floor with no array alive",
        Manager::get_size_max_number_of_chunk_to_check_compress(), VariantDef::size_min_list_chunk_to_check_compress);

    // The library's own teardown (see compress_roundtrip_validation.cpp).
    // No #ifdef: release_chunk_pools() does whichever half this build needs --
    // the per-rank lists in a threaded build, the single allocator otherwise. See
    // ChunkPoolParallelInterface in zero_chunk.h.
    // need_load_balance_reuse_list(): whether the per-rank free-block
    // lists are uneven enough for load_balance_reuse_list(). With blocks
    // parked the answer depends on how the team spread them, so it is only
    // shown; once the pools are released the lists are empty, and empty lists
    // are never uneven.
    println("[{}]      need_load_balance_reuse_list() with the pools held: {}", variant_name(),
            need_load_balance_reuse_list());

    // --- 5. the pools' other entry points, blocks parked ---------------------
    const auto& registry  = Singleton<TypeStateRegistry>::get_ref();
    const auto  held      = static_cast<long>(Manager::reuse_pool_blocks());
    const auto  held_size = registry.reuse_pool_bytes();
    println("[{}]      parked before the teardown: {} block(s), {} byte(s)", variant_name(), held, held_size);
    expect((held_size > 0) == (held > 0), "reuse_pool_bytes() > 0 exactly when blocks are parked",
           static_cast<long>(held_size > 0), static_cast<long>(held > 0));
    print_all_reuse_pool_breakdown("[pool_accounting]");
    load_balance_reuse_list();
    expect(static_cast<long>(Manager::reuse_pool_blocks()) == held,
           "load_balance_reuse_list() moves blocks, never loses or adds one",
           static_cast<long>(Manager::reuse_pool_blocks()), held);
    clear_all_reuse_lists();
    expect(Manager::reuse_pool_blocks() == 0, "nothing parked after clear_all_reuse_lists()",
           static_cast<long>(Manager::reuse_pool_blocks()), 0);
    expect(registry.reuse_pool_bytes() == 0, "no parked bytes after clear_all_reuse_lists()",
           static_cast<long>(registry.reuse_pool_bytes()), 0);
    // Fewer blocks than ranks: the balance moves nothing, and the question says so. One stand-in
    // entry, on the emptied lists; only its count is read.
    if (Manager::reuse_list_ranks() > 1 && CHUNK_PMP_RANK_BOUND > 1)
    {
        auto& list = Manager::get_reuse_list(0);
        list.push_back(nullptr);
        expect(!need_load_balance_reuse_list(), "need_load_balance_reuse_list() false, one block for several ranks",
               static_cast<long>(need_load_balance_reuse_list()), 0);
        list.pop_back();
        // Once balanced, nothing is left to do, remainder of the division included.
        list.assign(static_cast<std::size_t>(Manager::reuse_list_ranks()) + 1, nullptr);
        load_balance_reuse_list();
        expect(!need_load_balance_reuse_list(), "need_load_balance_reuse_list() false after the balance",
               static_cast<long>(need_load_balance_reuse_list()), 0);
        for (int rank = 0; rank < Manager::reuse_list_ranks(); ++rank)
        {
            Manager::get_reuse_list(rank).clear();
        }
    }

    release_chunk_pools();
    expect(!need_load_balance_reuse_list(), "need_load_balance_reuse_list() false, pools released",
           need_load_balance_reuse_list() ? 1 : 0, 0);

    // An array built after release_chunk_pools(): its teardown still finds the lists to park on.
    if constexpr (build_config::threaded)
    {
        {
            Array<double> late(count);
            materialise_all(late, count);
        }
        expect(Manager::reuse_pool_blocks() > 0, "an array destroyed after release_chunk_pools() parks its buffers",
               static_cast<long>(Manager::reuse_pool_blocks()), 1);
        release_chunk_pools();
        expect(Manager::reuse_pool_blocks() == 0, "... and the next release_chunk_pools() frees them",
               static_cast<long>(Manager::reuse_pool_blocks()), 0);
    }
    Runtime::shutdown();

    println("\n[{}] {}", variant_name(),
            g_fails == 0 ? "=== POOL ACCOUNTING OK, TEARDOWN OK ===" : "=== POOL ACCOUNTING FAILURES ===");
    return g_fails == 0 ? 0 : 1; // a count could read as 77 (skipped) or wrap to 0 mod 256
}

} // namespace validation::pool_accounting_validation
