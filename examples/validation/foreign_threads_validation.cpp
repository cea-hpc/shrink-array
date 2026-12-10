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
// Foreign-threads harness. Variant-agnostic: zero / zero_or_value / zero_any by the
// compile-time macro (CHUNK_VARIANT_ZERO*), like the other harnesses.
// ============================================================================
//
// Guards ONE property: in an OpenMP build, threads of the application's own
// (std::thread) writing arrays at once outside any parallel region stop the
// program with a message, instead of corrupting the heap.
//
// Outside a region omp_get_thread_num() is 0 on every thread, so they all
// index rank 0's structures, which nothing locks there: four std::threads
// writing one array gave "double free or corruption" 5 runs in 8 and a hang
// in 1, with no message. Level 0 is held by one host thread at a time until a
// phase boundary (chunk_level0_claim, pmp_chunk.h).
//
// What it does (OpenMP builds; elsewhere it says so and passes):
//   A. a hand-over: the main thread writes, ends the phase
//      (finalize_parallel_phase()), then ONE std::thread writes the array
//      while the main thread waits; checked against the expected values.
//   B. re-runs itself with `--foreign`: four std::threads, held together by a
//      latch, write the array the main thread created; must stop with the
//      level-0 invariant failure.
// ============================================================================

#include <cstdio> // std::fflush, stdout
#include <latch>  // std::latch (B: the four threads held together)
#include <string> // std::string
#include <thread> // std::thread (the application's threads)
#include <vector> // std::vector (B's threads)

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int
#include "chunk/runtime.h"               // Runtime::init
#include "chunk/config.h"                // build_config::use_openmp
#include "chunk/phases.h"                // finalize_parallel_phase
#include "chunk/print.h"                 // shrink_array::println

#include "chunk/internal/zero_chunk.h" // release_chunk_pools, Runtime::shutdown
#include "validation_harness.h"        // run_self; run() is called by validation_driver.cpp
#include "validation_variant.h"        // Array, variant_name

namespace validation::foreign_threads_validation
{

using namespace shrink_array;

/// The value element i holds after pass `pass`: runs of zeros, so that chunks compress.
static int expected(long index, int pass)
{
    return ((index / 1024) + pass) % 3 == 0 ? 0 : static_cast<int>(((index * 7) + pass) % 97) + 1;
}

static void write_range(Array<int>& arr, long first, long last, int pass)
{
    for (long i = first; i < last; ++i)
    {
        arr[i] = expected(i, pass);
    }
}

static long check(const Array<int>& arr, int pass)
{
    long fails = 0;
    for (long i = 0; i < arr.size(); ++i)
    {
        if (arr[i] != expected(i, pass))
        {
            if (fails < 5)
            {
                println("  MISMATCH i={}  {} (ref {})", i, int(arr[i]), expected(i, pass));
            }
            ++fails;
        }
    }
    return fails;
}

/// B, in the child: four std::threads write at once. Returns only if nothing stopped them.
[[maybe_unused]] static int foreign(Array<int>& arr)
{
    constexpr int            threads = 4;
    const long               count   = arr.size();
    std::latch               start(threads);
    std::latch               stop(threads);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
    {
        pool.emplace_back(
            [&, t]
            {
                start.arrive_and_wait(); // all four alive before the first write
                write_range(arr, (count * t) / threads, (count * (t + 1)) / threads, 1);
                stop.arrive_and_wait(); // and until the last one is done
            });
    }
    for (std::thread& th : pool)
    {
        th.join();
    }
    println("[foreign] four std::threads wrote the array at once without an invariant failure");
    return 1;
}

/// Re-runs this executable with --foreign and checks that it stopped on the level-0 invariant.
[[maybe_unused]] static int check_foreign(const char* self)
{
    const validation::ProcessResult child   = validation::run_self(self, {"--foreign"});
    const std::string&              out     = child.output;
    const bool                      stopped = child.stopped();
    const bool                      message = out.find("two host threads use the arrays at once") != std::string::npos;
    println("[foreign] four std::threads at once outside a region: {}, {}", stopped ? "stopped" : "RAN ON",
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
    if constexpr (!build_config::use_openmp)
    {
        println("=== foreign_threads_validation [variant = {}]: OpenMP builds only, skipped ===", variant_name());
        println("=== FOREIGN THREADS OK ===");
        return 0;
    }
    const bool is_child = argc > 1 && std::string(argv[1]) == "--foreign";

    Runtime::init(true);
    const long count = 1L << 16;
    Array<int> arr(count);

    println("=== foreign_threads_validation [variant = {}]  {} ===", variant_name(),
            is_child ? "four std::threads AT ONCE (--foreign)" : "a hand-over to one std::thread");
    std::fflush(stdout);

    write_range(arr, 0, count, 0); // the main thread takes level 0
    if (is_child)
    {
        return foreign(arr);
    }

    // A: the main thread ends the phase, then one std::thread writes while it waits.
    long fails = check(arr, 0);
    finalize_parallel_phase();
    std::thread worker([&] { write_range(arr, 0, count, 1); });
    worker.join();
    fails += check(arr, 1);
    println("[hand-over] one std::thread after a phase boundary: {} wrong", fails);

    fails += check_foreign(argv[0]);
    if (fails)
    {
        println("=== FOREIGN THREADS FAILED ({}) ===", fails);
        return 1;
    }
    println("=== FOREIGN THREADS OK ===");
    return 0;
}

int run(int argc, char** argv)
{
    const int rc = run_body(argc, argv);
    release_chunk_pools();
    Runtime::shutdown();
    return rc;
}

} // namespace validation::foreign_threads_validation
