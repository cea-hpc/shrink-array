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

/**
 * @file automatic_phases_validation.cpp
 * @brief Embedded compression with no phase call in the program: the common forms of parallel
 *        region and barrier, against a std::vector.
 *
 * @details The library makes the phase calls itself, from the OMPT callbacks or by interposing
 *          libgomp's entry points (gomp_region_end.cpp, CHUNK_PHASES=auto). Each case
 *          writes an array in a bare region, crosses the barrier under test, reads what the
 *          other ranks wrote, writes again. With CHUNK_PHASES=auto, a begin not seen stops the
 *          program at the first deferred write (phase_guard::check_write); a barrier not seen lets
 *          a deferred write be missed. Run it in a CHUNK_FORCE_DEFER_EVERY build too, where the
 *          writes are deferred on purpose: here, only three cases force it (ForcedDeferrals).
 *
 *          Every variant and static size. Exit code 0 when every read is right and no more than
 *          one uniform chunk is left materialised after each case, 1 otherwise, 77 (skipped)
 *          without OpenMP and in the builds whose programs make the calls.
 */

#ifdef _OPENMP
    #include <omp.h> // omp_set_schedule
#endif
#include <functional> // std::copyable_function
#include <utility>    // std::as_const
#include <vector>     // std::vector

#include "chunk/config.h"              // build_config::needs_explicit_phases
#include "chunk/internal/test_hooks.h" // force_defer_every
#include "chunk/print.h"               // println
#include "chunk/runtime.h"             // Runtime::init
#include "chunk/threads.h"             // pmp::thread_rank, pmp::team_size: no OpenMP symbol in a serial build
#include "validation_harness.h"        // run() is called by validation_driver.cpp
#include "validation_variant.h"        // Array, maybe_set_second_value, variant_name

namespace validation::automatic_phases_validation
{

using namespace shrink_array;

namespace
{

constexpr int n_items = 1 << 17;
constexpr int second  = 7;

/// Runs of 0, of the second value and of varied data, moved by @p round.
int value(int round, int index)
{
    const int kind = (index / 1500 + round) % 3;
    if (kind == 0)
    {
        return 0;
    }
    return kind == 1 ? second : (index % 5) + round + 100;
}

struct Case
{
    const char* name;
    std::copyable_function<long(Array<int>&, int) const>
        run; ///< writes round r then r + 1; the wrong reads seen inside
};

/// Reads a sample of the array inside the region: each rank a stride of its own, over elements
/// the others wrote. The whole array is read after the region (run()).
long wrong_inside(const Array<int>& arr, int round)
{
    long      bad  = 0;
    const int rank = shrink_array::pmp::thread_rank();
    const int team = shrink_array::pmp::team_size();
    for (int i = rank; i < n_items; i += 7 + team)
    {
        bad += arr[i] != value(round, i) ? 1 : 0;
    }
    return bad;
}

/// One write in 7 deferred while it lives, where the hook is compiled in
/// (test_hooks::force_defer_compiled).
struct ForcedDeferrals
{
    ForcedDeferrals()
    {
        test_hooks::force_defer_every = 7;
    }
    ~ForcedDeferrals()
    {
        test_hooks::force_defer_every = saved;
    }
    ForcedDeferrals(const ForcedDeferrals&)            = delete ("a scope: it restores the hook once");
    ForcedDeferrals& operator=(const ForcedDeferrals&) = delete ("a scope: it restores the hook once");
    ForcedDeferrals(ForcedDeferrals&&)                 = delete ("a scope: it restores the hook once");
    ForcedDeferrals& operator=(ForcedDeferrals&&)      = delete ("a scope: it restores the hook once");

    unsigned saved = test_hooks::force_defer_every;
};

/// The active team of a program whose outer region has one thread: writes round r, crosses a
/// barrier, reads the others' writes if @p read_between, writes round r + 1. Without the reads,
/// which apply the deferred writes of the chunks they touch, only the barrier does.
long inner_team(Array<int>& arr, int r, bool read_between)
{
    long bad = 0;
#pragma omp parallel reduction(+ : bad)
    {
#pragma omp for schedule(static, 13)
        for (int i = 0; i < n_items; ++i)
        {
            arr[i] = value(r, i);
        }
        if (read_between)
        {
            bad += wrong_inside(arr, r);
#pragma omp barrier
        }
#pragma omp for schedule(static, 29) nowait
        for (int i = 0; i < n_items; ++i)
        {
            arr[i] = value(r + 1, i);
        }
    }
    return bad;
}

const std::vector<Case>& cases()
{
    static const std::vector<Case> all = {
        {"for, implicit barrier",
         [](Array<int>& arr, int r)
         {
             long bad = 0;
#pragma omp parallel reduction(+ : bad)
             {
#pragma omp for schedule(static, 13)
                 for (int i = 0; i < n_items; ++i)
                 {
                     arr[i] = value(r, i);
                 }
                 bad += wrong_inside(arr, r);
#pragma omp barrier
#pragma omp for schedule(static, 29)
                 for (int i = 0; i < n_items; ++i)
                 {
                     arr[i] = value(r + 1, i);
                 }
             }
             return bad;
         }},
        {"for nowait, explicit barrier",
         [](Array<int>& arr, int r)
         {
             long bad = 0;
#pragma omp parallel reduction(+ : bad)
             {
#pragma omp for schedule(static, 13) nowait
                 for (int i = 0; i < n_items; ++i)
                 {
                     arr[i] = value(r, i);
                 }
#pragma omp barrier
                 bad += wrong_inside(arr, r);
#pragma omp barrier
#pragma omp for schedule(dynamic, 57)
                 for (int i = 0; i < n_items; ++i)
                 {
                     arr[i] = value(r + 1, i);
                 }
             }
             return bad;
         }},
        {"for dynamic, then guided",
         [](Array<int>& arr, int r)
         {
             long bad = 0;
#pragma omp parallel reduction(+ : bad)
             {
#pragma omp for schedule(dynamic, 41)
                 for (int i = 0; i < n_items; ++i)
                 {
                     arr[i] = value(r, i);
                 }
                 bad += wrong_inside(arr, r);
#pragma omp barrier
#pragma omp for schedule(guided)
                 for (int i = 0; i < n_items; ++i)
                 {
                     arr[i] = value(r + 1, i);
                 }
             }
             return bad;
         }},
        {"single, sections, taskwait",
         [](Array<int>& arr, int r)
         {
             long bad = 0;
#pragma omp parallel reduction(+ : bad)
             {
#pragma omp sections
                 {
#pragma omp section
                     for (int i = 0; i < n_items; i += 2)
                     {
                         arr[i] = value(r, i);
                     }
#pragma omp section
                     for (int i = 1; i < n_items; i += 2)
                     {
                         arr[i] = value(r, i);
                     }
                 }
                 bad += wrong_inside(arr, r);
#pragma omp barrier
#pragma omp single
                 {
                     for (int part = 0; part < 16; ++part)
                     {
#pragma omp task firstprivate(part) shared(arr)
                         for (int i = part; i < n_items; i += 16)
                         {
                             arr[i] = value(r + 1, i);
                         }
                     }
#pragma omp taskwait
                 }
                 bad += wrong_inside(arr, r + 1);
             }
             return bad;
         }},
        {"parallel for, static and dynamic",
         [](Array<int>& arr, int r)
         {
#pragma omp parallel for schedule(static, 17)
             for (int i = 0; i < n_items; ++i)
             {
                 arr[i] = value(r, i);
             }
#pragma omp parallel for schedule(dynamic, 33)
             for (int i = 0; i < n_items; ++i)
             {
                 arr[i] = value(r + 1, i);
             }
             return 0L;
         }},
        {"parallel for, guided and runtime",
         [](Array<int>& arr, int r)
         {
#pragma omp parallel for schedule(guided)
             for (int i = 0; i < n_items; ++i)
             {
                 arr[i] = value(r, i);
             }
#pragma omp parallel for schedule(runtime)
             for (int i = 0; i < n_items; ++i)
             {
                 arr[i] = value(r + 1, i);
             }
             return 0L;
         }},
        {"parallel sections",
         [](Array<int>& arr, int r)
         {
#pragma omp parallel sections
             {
#pragma omp section
                 for (int i = 0; i < n_items; i += 2)
                 {
                     arr[i] = value(r + 1, i);
                 }
#pragma omp section
                 for (int i = 1; i < n_items; i += 2)
                 {
                     arr[i] = value(r + 1, i);
                 }
             }
             return 0L;
         }},
        {"single copyprivate",
         [](Array<int>& arr, int r)
         {
             long bad = 0;
#pragma omp parallel reduction(+ : bad)
             {
#pragma omp for schedule(static, 13) nowait
                 for (int i = 0; i < n_items; ++i)
                 {
                     arr[i] = value(r, i);
                 }
#pragma omp barrier
#pragma omp for schedule(static, 29) nowait
                 for (int i = 0; i < n_items; ++i)
                 {
                     arr[i] = value(r + 1, i);
                 }
                 int seen = 0;
#pragma omp single copyprivate(seen)
                 {
                     seen = 1;
                 }
                 bad += seen == 1 ? 0 : 1;
#pragma omp barrier
                 bad += wrong_inside(arr, r + 1);
             }
             return bad;
         }},
        {"cancellable barrier and loop",
         [](Array<int>& arr, int r)
         {
             long bad = 0;
#pragma omp parallel reduction(+ : bad)
             {
#pragma omp for schedule(static, 13) nowait
                 for (int i = 0; i < n_items; ++i)
                 {
                     arr[i] = value(r, i);
                 }
#pragma omp cancel parallel if (r < 0)
#pragma omp barrier
                 bad += wrong_inside(arr, r);
#pragma omp barrier
#pragma omp for schedule(static, 29)
                 for (int i = 0; i < n_items; ++i)
                 {
                     arr[i] = value(r + 1, i);
                 }
                 bad += wrong_inside(arr, r + 1);
             }
             return bad;
         }},
#ifndef __NVCOMPILER // nvc++ 26.3: no `task` reduction modifier on a worksharing loop
        {"reduction of tasks",
         [](Array<int>& arr, int r)
         {
             long bad = 0;
             int  sum = 0; // shared: a reduction variable of the loop
    #pragma omp parallel reduction(+ : bad)
             {
    #pragma omp for schedule(static, 13) reduction(task, + : sum)
                 for (int i = 0; i < n_items; ++i)
                 {
                     arr[i] = value(r, i);
                     sum += 0;
                 }
                 bad += wrong_inside(arr, r);
    #pragma omp barrier
    #pragma omp for schedule(static, 29)
                 for (int i = 0; i < n_items; ++i)
                 {
                     arr[i] = value(r + 1, i);
                 }
             }
             return bad + sum;
         }},
#endif
        {"taskgroup, taskwait depend",
         [](Array<int>& arr, int r)
         {
             long bad = 0;
#pragma omp parallel reduction(+ : bad)
             {
#pragma omp single
                 {
#pragma omp taskgroup
                     for (int part = 0; part < 16; ++part)
                     {
#pragma omp task     firstprivate(part) shared(arr)
                         for (int i = part; i < n_items; i += 16)
                         {
                             arr[i] = value(r, i);
                         }
                     }
                     bad += wrong_inside(arr, r);
                     [[maybe_unused]] int token = 0;
#pragma omp task     depend(out : token) shared(arr, token)
                     {
                         for (int i = 0; i < n_items; ++i)
                         {
                             arr[i] = value(r + 1, i);
                         }
                         token = 1;
                     }
#pragma omp taskwait depend(in : token)
                     bad += wrong_inside(arr, r + 1);
                 }
             }
             return bad;
         }},
        {"a nested region inside",
         [](Array<int>& arr, int r)
         {
             long bad = 0;
#pragma omp parallel reduction(+ : bad)
             {
#pragma omp for schedule(static, 13)
                 for (int i = 0; i < n_items; ++i)
                 {
                     arr[i] = value(r, i);
                 }
                 long sum = 0;
#pragma omp parallel for num_threads(2) reduction(+ : sum)
                 for (int i = 0; i < 100; ++i)
                 {
                     sum += i;
                 }
                 bad += sum == 4950 ? 0 : 1;
                 bad += wrong_inside(arr, r);
#pragma omp barrier
#pragma omp for schedule(static, 29)
                 for (int i = 0; i < n_items; ++i)
                 {
                     arr[i] = value(r + 1, i);
                 }
             }
             return bad;
         }},
        {"a team inside a region of one thread",
         [](Array<int>& arr, int r)
         {
             const ForcedDeferrals forced;
             long                  bad = 0;
#pragma omp          parallel if (r < 0) reduction(+ : bad)
             {
                 bad += inner_team(arr, r, true);
                 bad += wrong_inside(arr, r + 1); // the inner team has joined
             }
             return bad;
         }},
        {"its barrier, with no read after it",
         [](Array<int>& arr, int r)
         {
             const ForcedDeferrals forced;
             long                  bad = 0;
#pragma omp          parallel if (r < 0) reduction(+ : bad)
             {
                 bad += inner_team(arr, r, false);
             }
             return bad;
         }},
        {"teams and writes in turn inside a region of one thread",
         [](Array<int>& arr, int r)
         {
             const ForcedDeferrals forced;
             long                  bad = 0;
#pragma omp parallel num_threads(1) reduction(+ : bad)
             {
                 bad += inner_team(arr, r, false);
                 for (int i = 0; i < n_items; ++i)
                 {
                     arr[i] = value(r, i);
                 }
                 bad += inner_team(arr, r, true);
             }
             return bad;
         }},
    };
    return all;
}

/// Chunks still holding a buffer although every element is at one constant.
long uniform_left(const Array<int>& arr, int round)
{
    long       left     = 0;
    const auto chunk_sz = static_cast<int>(arr.chunk_size());
    for (int c = 0; c < n_items / chunk_sz; ++c)
    {
        const int first   = value(round, c * chunk_sz);
        bool      uniform = first == 0 || (first == second && !chunk_config::use_zero);
        for (int j = 1; j < chunk_sz && uniform; ++j)
        {
            uniform = value(round, c * chunk_sz + j) == first;
        }
        if (!uniform)
        {
            continue;
        }
        const auto held = [](const auto& chunk)
        {
            if constexpr (requires { chunk.owns_live_buffer(); })
            {
                return chunk.owns_live_buffer(); // zero_or_value
            }
            else
            {
                return chunk.written();
            }
        };
        left += held(arr.chunk_ref(static_cast<std::size_t>(c))) ? 1 : 0;
    }
    return left;
}

} // namespace

int run(int /*argc*/, char** /*argv*/)
{
    if (build_config::needs_explicit_phases || !build_config::use_openmp)
    {
        println("automatic_phases_validation: skipped (the program makes the phase calls in this build)");
        return 77;
    }
    Runtime::init(true);
    // schedule(runtime) defaults to dynamic,1: every element of a chunk to another thread, where
    // zero_any's embedded compression misses a uniform chunk now and then, whoever makes the phase
    // calls. Not what is tested here.
#ifdef _OPENMP
    omp_set_schedule(omp_sched_dynamic, 256);
#endif
    println("=== automatic_phases_validation [variant = {}] ===", variant_name());
    long       fails = 0;
    Array<int> arr(n_items);
    maybe_set_second_value(arr, second);
    int round = 0;
    for (int turn = 0; turn < 6; ++turn)
    {
        for (const Case& test : cases())
        {
            const long inside = test.run(arr, round);
            ++round; // the last round written
            long after = 0;
            for (int i = 0; i < n_items; ++i)
            {
                after += std::as_const(arr)[i] != value(round, i) ? 1 : 0;
            }
            // One chunk now and then, on overloaded cores: explicit_compression_validation.cpp.
            // In aggressive mode (CHUNK_AGGRESSIVE_COMPRESSION=1) no pass runs between the
            // regions: the chunks made uniform since a rank's last pass keep their buffers.
            const long left = chunk_config::aggressive_compression() ? 0 : uniform_left(arr, round);
            if (inside != 0 || after != 0 || left > 1)
            {
                println("  turn {} {}: {} wrong inside, {} wrong after, {} uniform chunks left   <-- FAIL", turn,
                        test.name, inside, after, left);
                ++fails;
            }
            ++round;
        }
    }
    println("{}", fails != 0 ? "automatic_phases_validation: FAILED" : "automatic_phases_validation: OK");
    return fails != 0 ? 1 : 0;
}

} // namespace validation::automatic_phases_validation
