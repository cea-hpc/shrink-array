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
// Builds without compression inside the parallel regions
// (CHUNK_PHASES=between, chunk_config::embedded_compression false).
// ============================================================================
//
// The use they exist for: a large OpenMP code under libgomp (no OMPT), whose
// `#pragma omp parallel for` regions cannot be edited. Every region here is bare: no
// begin_parallel_phase(), no finalize_parallel_phase(). The team's size and the schedule change
// from one region to the next, which is what makes a forgotten phase call
// give wrong values in a default build (phase_protocol_validation).
//
//   values    after each region, every element reads back what a std::vector does;
//   no pass   the regions compress nothing: no chunk's buffer is given back
//             before the program asks (not checked under OMPT, which compresses
//             at each region's end);
//   compress  compress_all(), then an array's own compress(), give back the
//             buffer of every uniform chunk, and of those only;
//   region    compress() called in a region does nothing: no write of another
//             thread is lost to it;
//   teardown  an array destroyed between two regions leaves the chunks the
//             others have queued queued.
//
// With `auto`: no call at all. The library sees the end of the regions
// (gomp_region_end.cpp with libgomp, OMPT) and compresses there; the uniform
// chunks must be folded after each one. Skipped (77) where it cannot.
//
// Skipped (77) in the builds with embedded compression. `--anyway` runs it there:
// it must fail where the program has to make the phase calls.
// ============================================================================

#include <atomic>  // std::atomic
#include <chrono>  // std::chrono::milliseconds
#include <cstring> // std::strcmp
#include <thread>  // std::thread, std::this_thread::sleep_for
#include <utility> // std::as_const
#include <vector>  // std::vector, the reference

#ifdef _OPENMP
    #include <omp.h> // omp_get_thread_num, omp_get_num_threads
#endif

#include "chunk/config.h"  // chunk_config::embedded_compression
#include "chunk/phases.h"  // compress_all
#include "chunk/runtime.h" // Runtime::init
#include "chunk/print.h"   // shrink_array::println

#include "validation_env.h"     // set_env
#include "validation_harness.h" // run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, variant_name, maybe_set_second_value

namespace validation::explicit_compression_validation
{

using namespace shrink_array;

namespace
{

constexpr int n_items  = 1 << 21;
constexpr int n_rounds = 12;
constexpr int run_len  = 4096; // a whole number of chunks at every geometry built
constexpr int second   = 7;

/// Round r's value of element i: a third of the runs at 0, a third at the
/// second value, the rest varied; the runs move from round to round.
int value(int round, int index)
{
    switch ((index / run_len + round) % 3)
    {
        case 0:
            return 0;
        case 1:
            return second;
        default:
            return (index % 5) + round + 100;
    }
}

/// One bare region: @p arr and @p ref written with round @p round's values.
void write_round(Array<int>& arr, std::vector<int>& ref, int round)
{
    [[maybe_unused]] const int team  = 2 + (round * 5) % 7;  // 2 to 8 threads
    [[maybe_unused]] const int sched = 1 << (4 + round % 5); // 16 to 256: several threads share most chunks

#pragma omp parallel for num_threads(team) schedule(static, sched)
    for (int i = 0; i < n_items; ++i)
    {
        arr[i]                           = value(round, i);
        ref[static_cast<std::size_t>(i)] = value(round, i);
    }
}

/// Elements that do not read back as the reference does.
long wrong(const Array<int>& arr, const std::vector<int>& ref)
{
    long bad = 0;
#pragma omp parallel for reduction(+ : bad)
    for (int i = 0; i < n_items; ++i)
    {
        bad += (arr[i] != ref[static_cast<std::size_t>(i)]) ? 1 : 0;
    }
    return bad;
}

/// Chunks holding a buffer.
template <typename Arr>
long materialised(const Arr& arr, int n_elems = n_items)
{
    long       count    = 0;
    const auto chunk_sz = static_cast<int>(arr.chunk_size());
    for (int c = 0; c < n_elems / chunk_sz; ++c)
    {
        const auto& chunk = arr.chunk_ref(static_cast<std::size_t>(c));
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

/// Chunks round @p round leaves non-uniform (zero has no second value: it keeps those too).
long expected_materialised(int round, int chunk_sz)
{
    long count = 0;
    for (int i = 0; i < n_items; i += chunk_sz)
    {
        const int val = value(round, i);
        count += (val == 0 || (val == second && !chunk_config::use_zero)) ? 0 : 1;
    }
    return count;
}

/// A region of the program that writes no array: a phase end for what the last look at the
/// lists skipped (gomp_region_end.cpp spaces its looks out, by 10 ms at most). The count keeps
/// the region: GCC removes one whose body is empty, and no end is seen.
void idle_region()
{
    static std::atomic<unsigned int> ranks{0};
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
#pragma omp parallel
    {
        ranks.fetch_add(1U, std::memory_order_relaxed);
    }
}

int check(const char* what, int round, long got, long want)
{
    if (got == want)
    {
        return 0;
    }
    println("  round {}: {}: {}, expected {}   <-- FAIL", round, what, got, want);
    return 1;
}

/// The materialised chunks against the expected count, one uniform chunk more admitted: on
/// overloaded cores a pass leaves one now and then (2 rounds of 2388 with embedded
/// compression, 2 of 4188 without; zero_any, values right), its queue flag free.
int check_materialised(const char* what, int round, long got, long want)
{
    if (got == want + 1)
    {
        println("  round {}: {}: one uniform chunk left materialised", round, what);
        return 0;
    }
    return check(what, round, got, want);
}

/// A chunk of varied data that kept its buffer through @p step, then written uniform: the next
/// compress_all() must take the buffer back, whatever the step did to the queues.
template <typename Step>
int check_uniform_later(const char* what, Step step)
{
    constexpr int n = 1 << 16;
    Array<int>    arr(n);
    maybe_set_second_value(arr, second);
    for (int i = 0; i < n; ++i)
    {
        arr[i] = value(1, i) + (i % 3) + 1;
    }
    compress_all();
    step(arr);
    long bad = 0;
    for (int i = 0; i < n; ++i)
    {
        bad += (std::as_const(arr)[i] != value(1, i) + (i % 3) + 1) ? 1 : 0;
    }
    for (int i = 0; i < n; ++i)
    {
        arr[i] = 0;
    }
    compress_all();
    for (int i = 0; i < n; ++i)
    {
        bad += (std::as_const(arr)[i] != 0) ? 1 : 0;
    }
    return check(what, -1, materialised(arr, n), 0) + check("wrong elements around that step", -1, bad, 0);
}

/// compress() called in a region while the other threads write the array: it does nothing there.
/// A pass that ran would swap a buffer away under a writer, whose value is lost.
int check_compress_in_region()
{
    long bad = 0;
#ifdef _OPENMP
    constexpr int n        = 1 << 16;
    constexpr int n_arrays = 200;
    for (int k = 0; k < n_arrays; ++k)
    {
        Array<int> arr(n);
        maybe_set_second_value(arr, second);
        std::atomic<int> done{0};
        int              team = 1;
    #pragma omp parallel num_threads(8)
        {
            const int rank    = omp_get_thread_num();
            const int writers = omp_get_num_threads() - 1;
            if (rank == 0)
            {
                team = omp_get_num_threads();
                while (done.load(std::memory_order_acquire) < writers)
                {
                    arr.compress();
                }
            }
            else
            {
                // Uniform chunks but for their last element, then every element.
                for (int i = rank - 1; i < n; i += writers)
                {
                    arr[i] = (i % 256 == 255) ? second : 0;
                }
                for (int i = rank - 1; i < n; i += writers)
                {
                    arr[i] = 1 + (i % 5) + 100;
                }
                done.fetch_add(1, std::memory_order_release);
            }
        }
        if (team < 2)
        {
            continue; // a team of one thread: no writer, nothing written
        }
        for (int i = 0; i < n; ++i)
        {
            bad += (std::as_const(arr)[i] != 1 + (i % 5) + 100) ? 1 : 0;
        }
    }
#endif
    return check("writes lost to a compress() called in the region", -1, bad, 0);
}

int check_uniform_later_all()
{
    using Arr = Array<int>;
    return check_uniform_later("chunks left: after a pass", [](Arr&) { /* the pass before it is the step */ }) +
           check_uniform_later("chunks left: after two passes", [](Arr&) { compress_all(); }) +
           check_uniform_later("chunks left: after compress()", [](Arr& arr) { arr.compress(); }) +
           check_uniform_later("chunks left: after shrink_to_fit()", [](Arr& arr) { arr.shrink_to_fit(); }) +
           check_uniform_later("chunks left: after a resize", [](Arr& arr) { arr.resize(2 * arr.size()); }) +
           check_uniform_later("chunks left: after a copy",
                               [](Arr& arr)
                               {
                                   Arr copy(arr);
                                   arr = copy;
                               }) +
           check_uniform_later("chunks left: after a move",
                               [](Arr& arr)
                               {
                                   Arr moved(std::move(arr));
                                   arr = std::move(moved);
                               });
}

/// The `auto` mode: the program never compresses.
int run_auto()
{
    if constexpr (!chunk_config::compress_at_region_end && !build_config::has_ompt)
    {
        println("explicit_compression_validation auto: skipped (the regions' ends are not seen in this build)");
        return 77;
    }
    println("=== explicit_compression_validation auto [variant = {}] ===", variant_name());
    Array<int>  arr(n_items);
    std::vector ref(static_cast<std::size_t>(n_items), 0);
    maybe_set_second_value(arr, second);
    const auto chunk_sz = static_cast<int>(arr.chunk_size());

    int fails = 0;
    for (int r = 0; r < n_rounds; ++r)
    {
        write_round(arr, ref, r);
        idle_region();
        if constexpr (!chunk_config::write_marking)
        {
            // The passes scan every chunk that has a buffer and are spaced out by 20 times
            // their duration, 1 s at most.
            for (int k = 0; k < 80 && materialised(arr) > expected_materialised(r, chunk_sz); ++k)
            {
                idle_region();
            }
        }
        fails += check_materialised("chunks materialised after a bare region", r, materialised(arr),
                                    expected_materialised(r, chunk_sz));
        fails += check("wrong elements", r, wrong(arr, ref), 0);
    }

    // Regions of another thread, which touches no array, while this one writes outside any
    // region: they must not compress (ThreadSanitizer, or a lost write). libgomp only: OMPT's
    // phase end is not tied to a thread.
    if constexpr (chunk_config::compress_at_region_end)
    {
        long        other_sum = 0;
        std::thread other(
            [&other_sum]
            {
                for (int k = 0; k < 200; ++k)
                {
#pragma omp parallel for num_threads(2) reduction(+ : other_sum)
                    for (int i = 0; i < 1000; ++i)
                    {
                        other_sum += i;
                    }
                }
            });
        for (int i = 0; i < n_items; ++i)
        {
            arr[i]                           = value(n_rounds, i);
            ref[static_cast<std::size_t>(i)] = value(n_rounds, i);
        }
        other.join();
        fails += check("the other thread's sum", n_rounds, other_sum, 200L * 499500L);
        fails += check("wrong elements beside another thread's regions", n_rounds, wrong(arr, ref), 0);
    }
    println("{}", fails ? "explicit_compression_validation auto: FAILED" : "explicit_compression_validation auto: OK");
    return fails ? 1 : 0;
}

} // namespace

int run(int argc, char** argv)
{
    const bool anyway = argc > 1 && std::strcmp(argv[1], "--anyway") == 0;
    if (chunk_config::embedded_compression && !anyway)
    {
        println("explicit_compression_validation: skipped (CHUNK_PHASES=between builds only)");
        return 77;
    }
    const bool automatic = argc > 1 && std::strcmp(argv[1], "auto") == 0;
    if (!automatic)
    {
        validation::set_env("CHUNK_COMPRESS_AT_REGION_END",
                            "0"); // before the first region's end: only the calls compress
    }
    Runtime::init(true);
    if (automatic)
    {
        return run_auto();
    }
    println("=== explicit_compression_validation [variant = {}] ===", variant_name());

    Array<int>  arr(n_items);
    Array<int>  other(n_items);
    std::vector ref(static_cast<std::size_t>(n_items), 0);
    std::vector ref_other(static_cast<std::size_t>(n_items), 0);
    maybe_set_second_value(arr, second);
    maybe_set_second_value(other, second);
    const auto chunk_sz = static_cast<int>(arr.chunk_size());

    int  fails = check_uniform_later_all() + check_compress_in_region();
    long held  = 0;
    for (int r = 0; r < n_rounds; ++r)
    {
        write_round(arr, ref, r);
        write_round(other, ref_other, r + 1);
        fails += check("wrong elements after a bare region", r, wrong(arr, ref) + wrong(other, ref_other), 0);

        const long now = materialised(arr);
        if constexpr (!build_config::has_ompt) // OMPT compresses at each region's end
        {
            fails += check("chunks compressed without a call", r, now < held ? held - now : 0, 0);
        }
        held = now;

        if (r % 3 == 1)
        {
            // Destroyed with chunks of its own queued, and those of the two others.
            Array<int>  temp(n_items);
            std::vector ref_temp(static_cast<std::size_t>(n_items), 0);
            write_round(temp, ref_temp, r);
        }
        if (r % 3 != 0) // else: two rounds before the next call
        {
            if (r % 2 == 0)
            {
                compress_all();
            }
            else
            {
                arr.compress();
                other.compress();
            }
            held = materialised(arr);
            fails +=
                check_materialised("chunks materialised after the pass", r, held, expected_materialised(r, chunk_sz));
            fails +=
                check_materialised("the other array's", r, materialised(other), expected_materialised(r + 1, chunk_sz));
            fails += check("wrong elements after the pass", r, wrong(arr, ref) + wrong(other, ref_other), 0);
        }
    }
    println("{}", fails ? "explicit_compression_validation: FAILED" : "explicit_compression_validation: OK");
    return fails ? 1 : 0;
}

} // namespace validation::explicit_compression_validation
