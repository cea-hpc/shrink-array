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
// Pool-release harness. Variant-agnostic, like the other harnesses.
// ============================================================================
//
// Guards what release_chunk_pools() leaves behind in a program that goes on
// using the library: arrays created, written, read back and destroyed, then
// release_chunk_pools(), many times over.
//
//   - every array reads back what was written, the ones created after a
//     release included (a serial build with the fast allocator allocated from
//     a pool whose element size the release had reset: it stopped);
//   - with the fast allocator, the resident memory does not grow with the
//     number of cycles (the release forgot the buffers parked by the arrays
//     destroyed instead of giving them back: one array's worth per cycle);
//   - both hold while another array is alive, where the release empties the
//     free lists only.
//
// The memory check reads VmRSS in /proc/self/status: skipped where there is
// none, and without the fast allocator (CHUNK_STD_ALLOC), whose blocks are the
// system allocator's to keep or give back.
// Exit status: 0 when every check holds, 1 otherwise.
// ============================================================================

#include <cstdint> // std::int64_t
#include <cstdio>  // std::fflush, stdout
#include <cstdlib> // std::atol
#include <fstream> // std::ifstream (/proc/self/status)
#include <string>  // std::string, std::getline

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int
#include "chunk/runtime.h"               // Runtime::init, release_chunk_pools
#include "chunk/config.h"                // build_config::use_fast_alloc
#include "chunk/print.h"                 // shrink_array::println

#include "chunk/internal/zero_chunk.h" // release_chunk_pools, Runtime::shutdown
#include "validation_harness.h"        // run() is called by validation_driver.cpp
#include "validation_variant.h"        // Array, variant_name

namespace validation::pool_release_validation
{

using namespace shrink_array;

/// @brief The resident memory of the process, in kB; -1 where /proc does not give it.
static std::int64_t resident_kb()
{
    std::ifstream status("/proc/self/status");
    std::string   line;
    while (std::getline(status, line))
    {
        if (line.starts_with("VmRSS:"))
        {
            return std::atol(line.c_str() + 6);
        }
    }
    return -1;
}

/// @brief One array of @p count elements, every chunk materialised, read back; its wrong elements.
static std::int64_t one_array(int count, int cycle)
{
    Array<double> arr(count);
    for (int i = 0; i < count; ++i)
    {
        arr[i] = 1.0 + i * 0.5 + cycle;
    }
    std::int64_t wrong = 0;
    for (int i = 0; i < count; ++i)
    {
        const double x = arr[i];
        wrong += x != 1.0 + i * 0.5 + cycle ? 1 : 0;
    }
    return wrong;
}

/// @brief @p cycles arrays, a release_chunk_pools() after each; the failed checks.
static std::int64_t run_cycles(const char* label)
{
    const int          count    = 1 << 20; // 8 MB of elements an array
    const int          cycles   = 24;
    const int          warm_up  = 4; // the pools, the tables and the arenas reach their size
    const std::int64_t array_kb = static_cast<std::int64_t>(count) * static_cast<std::int64_t>(sizeof(double)) / 1024;
    std::int64_t       fails    = 0;

    std::int64_t wrong = 0;
    std::int64_t start = -1;
    for (int cycle = 0; cycle < cycles; ++cycle)
    {
        wrong += one_array(count, cycle);
        release_chunk_pools();
        if (cycle + 1 == warm_up)
        {
            start = resident_kb();
        }
    }
    const std::int64_t end = resident_kb();
    println("[{}: values] {} arrays, each created after a release_chunk_pools(): {} wrong", label, cycles, wrong);
    fails += wrong;

    if (start < 0 || end < 0)
    {
        println("[{}: memory] no VmRSS here: not checked", label);
    }
    else if constexpr (!build_config::use_fast_alloc)
    {
        println("[{}: memory] {} MB -> {} MB over {} cycles (the system allocator's blocks: not checked)", label,
                start / 1024, end / 1024, cycles - warm_up);
    }
    else
    {
        // A leak is one array a cycle: 20 arrays here. Four leave room for the noise.
        const std::int64_t grown = end - start;
        const bool         ok    = grown < 4 * array_kb;
        println("[{}: memory] {} MB -> {} MB over {} cycles of one {} MB array{}", label, start / 1024, end / 1024,
                cycles - warm_up, array_kb / 1024, ok ? "" : "  <-- WRONG: the releases keep the buffers");
        fails += ok ? 0 : 1;
    }
    return fails;
}

static int run_body()
{
    Runtime::init(true);
    println("=== pool_release_validation [variant = {}] ===", variant_name());
    std::fflush(stdout);

    // While an array is alive, release_chunk_pools() takes another path (the free lists
    // only): both are run. In this program another harness may hold an array of its own,
    // and the first pass then takes that path too.
    std::int64_t fails = run_cycles("no array of ours alive");
    {
        Array<double> alive(1000);
        alive[0] = 1.0;
        fails += run_cycles("an array alive");
        const double first = alive[0];
        fails += first != 1.0 ? 1 : 0;
    }

    if (fails != 0)
    {
        println("=== POOL RELEASE FAILED ({}) ===", fails);
        return 1;
    }
    println("=== POOL RELEASE OK ===");
    return 0;
}

int run(int /*argc*/, char** /*argv*/)
{
    const int rc = run_body();
    release_chunk_pools();
    Runtime::shutdown();
    return rc;
}

} // namespace validation::pool_release_validation
