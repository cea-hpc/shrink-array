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
// Raw-reference harness. Variant-agnostic: zero / zero_or_value / zero_any by
// the compile-time macro (CHUNK_VARIANT_ZERO*), like the other harnesses.
// ============================================================================
//
// Guards ONE property: arr(i) = v, the raw reference, on a chunk compressed to
// a constant stops the program, in every build, instead of corrupting it.
//
// Such a chunk points at a buffer its element type shares: the first-value
// buffer (ChunkBase::first_value_buffer_), zero_or_value's block of the second
// value (or of `true` for bool), zero_any's slot in the second-value region.
// Writable, `a(5) = 42` made element 5 of every chunk compressed to that
// constant, in every array of the type, read 42, silently (zero_any: the write
// was lost, and a(5) read 0). The buffers are const or read-only mappings now,
// and the region inaccessible.
//
// What it does:
//   A. the documented use: materialise a chunk with operator[], then write it
//      through arr(i); checked, and a second array's zero chunks still read 0.
//   B. re-runs itself with `--stray`: `a(5) = 42` on a fresh array; must stop
//      (a segmentation fault, or the invariant failure of a checked build).
//   C. zero_or_value, zero_any: `--stray-second`, the same on a chunk
//      compressed to the second value.
//   D. zero_or_value: `--stray-true`, `a(5) = false` on an Array<bool> chunk
//      compressed to `true`.
// ============================================================================

#include <string> // std::string

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int
#include "chunk/runtime.h"               // Runtime::init
#include "chunk/print.h"                 // shrink_array::println

#include "chunk/internal/zero_chunk.h" // release_chunk_pools, Runtime::shutdown
#include "validation_harness.h"        // run_self; run() is called by validation_driver.cpp
#include "validation_variant.h"        // Array, variant_name

namespace validation::raw_ref_validation
{

using namespace shrink_array;

/// Compress from the whole team (the pass every harness uses).
template <typename Arr>
static void compress_all(Arr& arr)
{
#pragma omp parallel
    {
        begin_phase();
        arr.compress();
    }
    end_phase();
}

/// An array of @p count elements, every one @p value, compressed: its chunks
/// point at the shared buffer of that constant.
template <typename T>
static void fill_compressed(Array<T>& arr, long count, T value)
{
    for (long i = 0; i < count; ++i)
    {
        arr[i] = value;
    }
    compress_all(arr);
}

/// The children: each misuses arr(i) once and must not come back.
static int stray(const std::string& mode, long count)
{
    if (mode == "--stray")
    {
        Array<double> a(count);
        a(5) = 42.0; // the misuse: chunk 0 is compressed, the reference is the shared buffer's
        Array<double> b(count);
        println("[stray] a(5) = 42 on a fresh array RAN ON: b[5] reads {}", double(b[5]));
        return 1;
    }
    if constexpr (!chunk_config::use_zero_any && !chunk_config::use_zero_or_value)
    {
        return 2; // zero: no second value
    }
    else
    {
        if (mode == "--stray-second")
        {
            Array<double> a(count);
            Array<double> b(count);
            maybe_set_second_value(a, 3.0);
            maybe_set_second_value(b, 3.0);
            fill_compressed(a, count, 3.0);
            fill_compressed(b, count, 3.0);
            a(5) = 42.0; // chunk 0 is compressed to the second value
            println("[stray-second] a(5) = 42 RAN ON: a[5] reads {}, b[5] reads {}", double(a[5]), double(b[5]));
            return 1;
        }
        if constexpr (chunk_config::use_zero_or_value)
        {
            if (mode == "--stray-true")
            {
                Array<bool> a(count);
                Array<bool> b(count);
                fill_compressed(a, count, true);
                fill_compressed(b, count, true);
                a(5) = false; // chunk 0 is compressed to `true`
                println("[stray-true] a(5) = false RAN ON: b[5] reads {}", bool(b[5]));
                return 1;
            }
        }
        return 2;
    }
}

/// Runs the child @p mode; it must stop. Returns the failures (0 or 1).
static long expect_stop(const char* self, const char* mode, const char* what)
{
    const validation::ProcessResult child = validation::run_self(self, {mode});
    // stopped() is any status but 0: a child that ran on returns 1 after its "RAN ON" line,
    // which must not pass for a stop.
    const bool stop = child.stopped() && child.output.find("RAN ON") == std::string::npos;
    println("[{}] {}: {} (status {})", mode + 2, what, stop ? "stopped" : "RAN ON", child.shell_status());
    if (!stop)
    {
        println("---- child output ----\n{}----------------------", child.output.c_str());
        return 1;
    }
    return 0;
}

static int run_body(int argc, char** argv)
{
    Runtime::init(true);
    const long count = 1L << 14;

    if (argc > 1 && std::string(argv[1]).starts_with("--stray"))
    {
        return stray(argv[1], count);
    }

    println("=== raw_ref_validation [variant = {}] ===", variant_name());
    long fails = 0;
    {
        Array<double> a(count);
        Array<double> b(count);
        a[5] = 1.0;  // materialises chunk 0 through the proxy
        a(5) = 42.0; // then the raw reference is the chunk's own storage
        a(6) = 7.0;
        fails += (double(a[5]) != 42.0) + (double(a[6]) != 7.0);
        for (long i = 0; i < count; ++i)
        {
            fails += double(b[i]) != 0.0;
        }
        fails += double(a[count - 1]) != 0.0;
        println("[documented] arr(i) on a materialised chunk: {} wrong", fails);
    }

    fails += expect_stop(argv[0], "--stray", "a(5) = 42 on a fresh array");
    if constexpr (chunk_config::use_zero_any || chunk_config::use_zero_or_value)
    {
        fails += expect_stop(argv[0], "--stray-second", "a(5) = 42 on a chunk compressed to the second value");
    }
    if constexpr (chunk_config::use_zero_or_value)
    {
        fails += expect_stop(argv[0], "--stray-true", "a(5) = false on a bool chunk compressed to true");
    }
    if (fails)
    {
        println("=== RAW REF FAILED ({}) ===", fails);
        return 1;
    }
    println("=== RAW REF OK ===");
    return 0;
}

int run(int argc, char** argv)
{
    const int rc = run_body(argc, argv);
    release_chunk_pools();
    Runtime::shutdown();
    return rc;
}

} // namespace validation::raw_ref_validation
