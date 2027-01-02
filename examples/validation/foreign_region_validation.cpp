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
// Foreign-region harness. Variant-agnostic: zero / zero_or_value / zero_any by the
// compile-time macro (CHUNK_VARIANT_ZERO*), like the other harnesses.
// ============================================================================
//
// Guards one property: a parallel region that is none of the arrays' business,
// opened by another host thread (a threaded BLAS on a std::thread) while the main
// thread uses the arrays outside any region, ends no phase of the library -- and a
// region that such a thread opens ON the arrays still does.
//
// Where the library sees the regions (OMPT, CHUNK_PHASES=auto), the end of an
// outermost region is a phase end: deferred writes replayed, a compression pass
// with no writer handshake. Run under a thread that writes at level 0, it races
// with every write (region_events.h, foreign regions).
//
// What it does:
//   A. the main thread leaves chunks that a pass would compress (written, then
//      set back to zero), a helper thread runs regions that touch no array: the
//      chunks are still materialised afterwards -- no pass ran.
//      (Counted chunk by chunk: written_chunk_count() opens a region of the
//      library's own, a phase boundary after which the main thread holds nothing
//      until it uses an array again.)
//   B. the main thread writes and reads back while the helper runs such regions:
//      every value right.
//   C. the helper then opens regions that write an array (the hand-over of
//      concurrent_teams_validation, A): every value right, and where the library
//      makes the phase calls the chunks left in A are compressed -- the region
//      became a phase at its first use of an array, and its end was a phase end.
// Without OpenMP the helper's regions are plain blocks: A and B hold trivially.
// Exit status: 0 when every check holds, 1 otherwise.
// ============================================================================

#include <atomic>  // std::atomic (B: the helper's stop flag)
#include <cstddef> // std::size_t
#include <cstdint> // std::int64_t
#include <cstdio>  // std::fflush, stdout
#include <thread>  // std::thread (the helper)
#include <vector>  // std::vector (the reference)

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int
#include "chunk/runtime.h"               // Runtime::init
#include "chunk/config.h"                // build_config::needs_explicit_phases, use_openmp
#include "chunk/phases.h"                // begin_parallel_phase / finalize_parallel_phase
#include "chunk/print.h"                 // shrink_array::println

#include "chunk/internal/zero_chunk.h" // release_chunk_pools, Runtime::shutdown
#include "validation_harness.h"        // run() is called by validation_driver.cpp
#include "validation_variant.h"        // Array, variant_name, begin_phase

namespace validation::foreign_region_validation
{

using namespace shrink_array;

/// @brief The chunks of @p arr that hold a buffer, counted without a region: written_chunk_count()
///        opens one of the library's own, a phase boundary.
///        A template: the branch a variant has no member for is discarded only in one.
template <typename Arr>
static int materialised(const Arr& arr)
{
    int count = 0;
    for (int k = 0; k < arr.chunk_count_; ++k)
    {
        const auto& chunk = arr.chunk_ref(static_cast<std::size_t>(k));
        if constexpr (requires { chunk.owns_live_buffer(); })
        {
            count += chunk.owns_live_buffer() ? 1 : 0; // zero_or_value: written() asks for a second-value index
        }
        else
        {
            count += chunk.written() ? 1 : 0;
        }
    }
    return count;
}

/// @brief A parallel region that touches no array, @p times.
static void foreign_regions(int times)
{
    std::atomic<std::int64_t> sum{0};
    for (int k = 0; k < times; ++k)
    {
#pragma omp parallel num_threads(2)
        {
            sum.fetch_add(k, std::memory_order_relaxed);
#pragma omp barrier
        }
    }
}

/// @brief A region of the main thread's own: a phase, whose end leaves it without a cached rank,
///        so that its next use of an array takes level 0 again.
static void own_region(Array<int>& arr)
{
#pragma omp parallel num_threads(2)
    {
        begin_phase();
#pragma omp for schedule(static)
        for (int i = 0; i < 2; ++i)
        {
            arr[i] = 0;
        }
    }
    if constexpr (build_config::needs_explicit_phases)
    {
        finalize_parallel_phase();
    }
}

static int run_body()
{
    Runtime::init(true);
    const int    chunk = static_cast<int>(Array<int>(0).chunk_size());
    const int    count = 8 * chunk;
    Array<int>   arr(count);
    Array<int>   other(count);
    std::int64_t fails = 0;

    println("=== foreign_region_validation [variant = {}] ===", variant_name());
    std::fflush(stdout);

    // A: chunks a pass would compress, and regions that are none of the arrays' business.
    own_region(arr);
    for (int i = 0; i < count; ++i)
    {
        arr[i] = 1 + i % 5;
    }
    for (int i = 0; i < count; ++i)
    {
        arr[i] = 0;
    }
    const int before = materialised(arr);
    {
        std::thread helper([] { foreign_regions(20); });
        helper.join();
    }
    const int after = materialised(arr);
    if (before == 0)
    {
        println("[A] the writes compressed their chunks themselves in this build: nothing to see");
    }
    else
    {
        const bool ok = after == before;
        println("[A] 20 foreign regions: {} chunks materialised before, {} after{}", before, after,
                ok ? "" : "  <-- WRONG: a pass ran");
        fails += ok ? 0 : 1;
    }

    // B: the main thread writes and reads back while the helper's regions begin and end.
    {
        std::atomic<bool> stop{false};
        std::thread       helper(
            [&stop]
            {
                while (!stop.load(std::memory_order_acquire))
                {
                    foreign_regions(1);
                }
            });
        std::vector<int> ref(static_cast<std::size_t>(count), 0);
        std::int64_t     wrong = 0;
        for (int round = 0; round < 200; ++round)
        {
            for (int i = 0; i < count; ++i)
            {
                const int v                      = (i / chunk + round) % 3 == 0 ? 0 : (round % 2 == 0 ? 7 : i % 11);
                arr[i]                           = v;
                ref[static_cast<std::size_t>(i)] = v;
            }
            for (int i = 0; i < count; ++i)
            {
                const int x = arr[i];
                wrong += x != ref[static_cast<std::size_t>(i)] ? 1 : 0;
            }
        }
        stop.store(true, std::memory_order_release);
        helper.join();
        println("[B] 200 rounds of writes under foreign regions: {} wrong", wrong);
        fails += wrong;
        for (int i = 0; i < count; ++i)
        {
            arr[i] = 0; // every chunk a candidate again, for C
        }
    }

    // C: the helper opens regions on an array. The main thread still holds level 0.
    {
        const int   left = materialised(arr);
        std::thread helper(
            [&other, count]
            {
                for (int round = 0; round < 3; ++round)
                {
#pragma omp parallel num_threads(2)
                    {
                        begin_phase();
#pragma omp for schedule(static)
                        for (int i = 0; i < count; ++i)
                        {
                            other[i] = i % 3 == 0 ? 0 : i + round;
                        }
                    }
                    if constexpr (build_config::needs_explicit_phases)
                    {
                        finalize_parallel_phase();
                    }
                }
            });
        helper.join();
        std::int64_t wrong = 0;
        for (int i = 0; i < count; ++i)
        {
            const int x = other[i];
            wrong += x != (i % 3 == 0 ? 0 : i + 2) ? 1 : 0;
        }
        println("[C] regions of the helper on an array: {} wrong", wrong);
        fails += wrong;
        // Where the library makes the phase calls, the end of those regions was a phase end.
        if constexpr (build_config::use_openmp && !build_config::needs_explicit_phases)
        {
            const int now = materialised(arr);
            if (left != 0 && !chunk_config::aggressive_compression())
            {
                const bool ok = now == 0;
                println("[C] the chunks left materialised: {} before the helper's regions, {} after{}", left, now,
                        ok ? "" : "  <-- WRONG: their end was no phase end");
                fails += ok ? 0 : 1;
            }
        }
    }

    if (fails != 0)
    {
        println("=== FOREIGN REGION FAILED ({}) ===", fails);
        return 1;
    }
    println("=== FOREIGN REGION OK ===");
    return 0;
}

int run(int /*argc*/, char** /*argv*/)
{
    const int rc = run_body();
    release_chunk_pools();
    Runtime::shutdown();
    return rc;
}

} // namespace validation::foreign_region_validation
