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
// array_id reuse harness. Every variant, default static size and dyn, at 1 and
// 8 threads.
// ============================================================================
//
// The per-array tables are indexed by an array_id, which the destructor gives
// back (chunk/internal/array_ids.h). Two properties:
//
//   bounded   building and destroying arrays, by any route -- constructor,
//             copy, move, swap, rechunk_to() -- does not make the tables grow
//             past the arrays alive at once;
//   clean     an array that takes a destroyed one's id finds nothing of it: no
//             second value, no queue flag, no note of the ranks that used it
//             (ArrayUsers). And two live arrays never share an id: each keeps
//             its contents while the others are written.
//
// In the region case each thread builds, writes and destroys work arrays,
// taking the others' ids, while all of them write a shared array of the same
// type, whose chunks are queued, compressed and materialised again meanwhile. Run
// again with one write in five deferred (test_hooks.h): a thread that resizes, swaps
// or bulk-fills its work arrays must leave the others' deferred writes to them.
//
// EXIT STATUS: 0 when every check holds, 1 otherwise.

#include <atomic>      // std::atomic
#include <cstddef>     // std::size_t
#include <memory>      // std::unique_ptr, std::make_unique
#include <type_traits> // std::conditional_t
#include <utility>     // std::as_const, std::move

#include "chunk/zero_array.h"           // zero::Array
#include "chunk/zero_or_value_array.h"  // zero_or_value::Array
#include "chunk/zero_any_array.h"       // zero_any::Array
#include "chunk/runtime.h"              // Runtime::init
#include "chunk/internal/array_ids.h"   // ArrayIds::count
#include "chunk/internal/array_users.h" // ArrayUsers::only
#include "chunk/internal/pmp_chunk.h"   // CHUNK_PMP_THREAD_RANK, CHUNK_PMP_MAX_THREADS
#include "chunk/internal/zero_chunk.h"  // release_chunk_pools, Runtime::shutdown
#include "chunk/config.h"               // chunk_config::use_zero_any, use_zero_or_value
#include "chunk/print.h"                // shrink_array::println
#include "chunk/range_ops.h"            // fill_range
#include "chunk/internal/test_hooks.h"  // force_defer_every

#include "validation_harness.h" // run() is called by validation_driver.cpp
#include "validation_variant.h" // variant_name, begin_phase / end_phase

namespace validation::array_id_reuse_validation
{

using namespace shrink_array;

namespace
{

using Arr = std::conditional_t<
    chunk_config::use_zero_any,
    zero_any::Array<double>,
    std::conditional_t<chunk_config::use_zero_or_value, zero_or_value::Array<double>, zero::Array<double>>>;
using Index = Arr::IndexType;
using Ids   = internal::ArrayIds<Arr::ChunkType>;
using Users = internal::ArrayUsers<Arr::ChunkType>;

constexpr long n_chunks = 8;

template <typename A> // a template: the discarded branch is not instantiated for zero / zero_any
void declare(A& arr, [[maybe_unused]] double value)
{
    if constexpr (chunk_config::use_zero_or_value)
    {
        arr.set_second_value(value);
    }
}

/// @brief The second value the arrays of number @p seed declare.
double own_value(long seed)
{
    return static_cast<double>(1 + seed % 5);
}

/// @brief What the arrays of number @p seed hold: chunks constant at 0, constant at
///        the array's own value, and mixed, in turn.
double expected(long seed, long chunk, long i)
{
    const double own = own_value(seed);
    switch ((chunk + seed) % 3)
    {
        case 0:
            return 0.0;
        case 1:
            return own;
        default:
            return own + static_cast<double>(i % 7);
    }
}

void fill(Arr& arr, long seed)
{
    const auto count    = static_cast<long>(arr.size());
    const auto chunk_sz = static_cast<long>(arr.chunk_size());
    for (long i = 0; i < count; ++i)
    {
        arr[static_cast<Index>(i)] = 77.0; // materialised first: compressing is then a real transition
    }
    for (long i = 0; i < count; ++i)
    {
        arr[static_cast<Index>(i)] = expected(seed, i / chunk_sz, i);
    }
}

/// @param chunk_sz the chunk size @p arr was filled at.
long mismatches(const Arr& arr, long seed, long count, long chunk_sz)
{
    long bad = static_cast<long>(arr.size()) == count ? 0 : 1;
    for (long i = 0; i < static_cast<long>(arr.size()); ++i)
    {
        bad += (arr[static_cast<Index>(i)] != expected(seed, i / chunk_sz, i)) ? 1 : 0;
    }
    return bad;
}

/// @brief One verdict line. @return 0 when @p bad is 0 and at most @p room ids were added since @p before.
int verdict(const char* what, long bad, int before, int room)
{
    const int  added = Ids::count() - before;
    const bool fine  = bad == 0 && added <= room;
    println("[{}] {}: {} bad, {} new id(s), {} allowed{}", variant_name(), what, bad, added, room,
            fine ? "" : "  FAIL");
    return fine ? 0 : 1;
}

/// @brief Built and destroyed one after the other, at sizes that differ, empty ones included.
int run_sequential()
{
    const int before = Ids::count();
    long      bad    = 0;
    for (long seed = 0; seed < 300; ++seed)
    {
        Arr arr;
        declare(arr, own_value(seed));
        const auto chunk_sz = static_cast<long>(arr.chunk_size());
        const long count    = (seed % n_chunks) * chunk_sz + (seed % 3);
        arr.resize(static_cast<Index>(count));
        // Nothing of the previous owner of the id.
        for (long i = 0; i < count; ++i)
        {
            bad += std::as_const(arr)[static_cast<Index>(i)] != 0.0 ? 1 : 0;
        }
        fill(arr, seed);
        if (seed % 2 == 0)
        {
            arr.compress();
        }
        bad += mismatches(arr, seed, count, chunk_sz);
        if (seed % 5 == 0)
        {
            arr.resize(0); // destroyed empty, after having had chunks
        }
    }
    return verdict("one at a time", bad, before, 1);
}

/// @brief Copies, moves and swaps between arrays that live on; the ids follow the storages.
int run_exchanges()
{
    const int before   = Ids::count();
    long      bad      = 0;
    long      chunk_sz = 0;
    {
        Arr first;
        Arr second;
        chunk_sz         = static_cast<long>(first.chunk_size());
        const long count = n_chunks * chunk_sz;
        for (Arr* arr : {&first, &second})
        {
            declare(*arr, 1.0);
            arr->resize(static_cast<Index>(count));
        }
        fill(first, 0);
        fill(second, 5);
        for (int round = 0; round < 100; ++round)
        {
            Arr copy(first);
            Arr moved(std::move(second));
            copy.swap(moved); // copy: second's, moved: first's
            {
                Arr other(copy); // second's
                copy   = moved;  // first's
                second = std::move(other);
            }
            first = std::move(copy);
            bad += mismatches(first, 0, count, chunk_sz) + mismatches(second, 5, count, chunk_sz) +
                   mismatches(moved, 0, count, chunk_sz);
        }
    }
    return verdict("copy, move, swap", bad, before, 8);
}

/// @brief rechunk_to() destroys the old storage under an id of its own (dyn builds).
int run_rechunk()
{
    if constexpr (build_config::chunk_dynamic)
    {
        const int before = Ids::count();
        long      bad    = 0;
        {
            Arr            arr;
            Arr            other;
            const auto     chunk_sz = static_cast<long>(arr.chunk_size());
            const long     count    = n_chunks * chunk_sz;
            const unsigned size     = arr.chunk_size();
            for (Arr* each : {&arr, &other})
            {
                declare(*each, 1.0);
                each->resize(static_cast<Index>(count));
            }
            fill(arr, 0);
            fill(other, 5);
            for (int round = 0; round < 50; ++round)
            {
                arr.rechunk_to(round % 2 == 0 ? size / 2 : size);
                bad += mismatches(arr, 0, count, chunk_sz) + mismatches(other, 5, count, chunk_sz);
            }
        }
        return verdict("rechunk_to", bad, before, 3);
    }
    else
    {
        return 0;
    }
}

/// @brief Work arrays of every thread, against a shared array all of them write.
/// @param defer_every one write in that many takes the deferred path (0: the hook as it is).
int run_region(unsigned defer_every)
{
    const unsigned saved = test_hooks::force_defer_every;
    if (defer_every != 0)
    {
        test_hooks::force_defer_every = defer_every;
    }
    const int  threads  = CHUNK_PMP_MAX_THREADS;
    const int  before   = Ids::count();
    const long rounds   = 40;
    long       chunk_sz = 0;
    long       bad      = 0;
    {
        Arr shared;
        declare(shared, 1.0);
        chunk_sz         = static_cast<long>(shared.chunk_size());
        const long count = 64 * chunk_sz;
        shared.resize(static_cast<Index>(count));
        std::atomic<long> bad_work{0};
#pragma omp parallel
        {
            begin_phase();
            const int me = CHUNK_PMP_THREAD_RANK;
            for (long round = 0; round < rounds; ++round)
            {
                // Two alive at once in each thread; destroyed in the other order.
                auto       one  = std::make_unique<Arr>();
                auto       two  = std::make_unique<Arr>();
                const long seed = me + round;
                declare(*one, own_value(seed));
                declare(*two, own_value(seed + 1));
                for (Arr* arr : {one.get(), two.get()})
                {
                    arr->resize(static_cast<Index>((1 + round % 3) * chunk_sz));
                }
                fill_range(*one, 0, static_cast<std::size_t>(one->size()), 3.0);
                fill(*one, seed);
                fill(*two, seed + 1);
                one->swap(*two);
                two->swap(*one);
#pragma omp for schedule(static) nowait
                for (long chunk = 0; chunk < 64; ++chunk)
                {
                    // Constant on the even rounds (queued, compressed), mixed on the odd ones.
                    for (long i = chunk * chunk_sz; i < (chunk + 1) * chunk_sz; ++i)
                    {
                        shared[static_cast<Index>(i)] = round % 2 == 0 ? 0.0 : static_cast<double>(1 + i % 7);
                    }
                }
                bad_work += mismatches(*one, seed, static_cast<long>(one->size()), chunk_sz) +
                            mismatches(*two, seed + 1, static_cast<long>(two->size()), chunk_sz);
                one.reset();
                two.reset();
            }
        }
        end_phase();
        bad = bad_work.load();
        for (long i = 0; i < count; ++i)
        {
            bad += std::as_const(shared)[static_cast<Index>(i)] != static_cast<double>(1 + i % 7) ? 1 : 0;
        }
    }
    test_hooks::force_defer_every = saved;
    return verdict(defer_every == 0 ? "work arrays in a region" : "the same, writes deferred", bad, before,
                   1 + 2 * threads);
}

/// @brief With no array of the type alive, no id remembers a rank.
int run_users()
{
    long bad = 0;
    for (int id = 0; id < Ids::count(); ++id)
    {
        // Only a row without any rank is "only" for two different ranks.
        bad += Users::only(id, 0) && Users::only(id, 1) ? 0 : 1;
    }
    println("[{}] ranks noted for a free id: {} of {}{}", variant_name(), bad, Ids::count(), bad == 0 ? "" : "  FAIL");
    return bad == 0 ? 0 : 1;
}

} // namespace

int run(int /*argc*/, char** /*argv*/)
{
    Runtime::init(true);
    println("=== array_id_reuse_validation ({}) ===", variant_name());
    const int fails = run_sequential() + run_exchanges() + run_rechunk() + run_region(0) + run_region(5) + run_users();
    // Destroyed after main returns: the free ids must still be there.
    static Arr at_exit(static_cast<Index>(3));
    at_exit[0] = 1.0;
    release_chunk_pools();
    Runtime::shutdown();
    println("\n[{}] {}", variant_name(), fails ? "=== ARRAY ID REUSE FAILED ===" : "=== ARRAY ID REUSE OK ===");
    return fails ? 1 : 0;
}

} // namespace validation::array_id_reuse_validation
