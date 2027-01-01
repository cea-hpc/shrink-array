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

// The two boolean containers of a zero_or_value build, side by side
// (docs/variants.md, section 2, "Booleans: two containers"):
//
//   - zero_or_value::Array<bool>: one byte per element in a materialised chunk;
//   - BitArray<>: one bit per element, 8 per byte -- the layout of
//     std::vector<bool> -- whose write is an atomic update of the 64-bit word.
//
// Both get the same mask, written from every thread with schedule(static, 1):
// element i by thread i % threads, so the neighbouring bits of one 64-bit word
// are written by different threads at the same time -- a data race on a
// std::vector<bool>, safe here. Every value is then read back, the constant
// chunks are folded, and the program prints what each array keeps.
// Exit status 0 when every value reads back as written.
//
// Two forms: with CHUNK_MODULES=ON (SHRINK_ARRAY_IMPORT) it imports the module.

#ifdef SHRINK_ARRAY_IMPORT
import std;          // std::as_const, std::println and std::cerr (the catch), std::exception
import shrink_array; // zero_or_value::Array, BitArray, parallel_phase, Runtime, println, release_chunk_pools, ...
#else
    #include <exception> // std::exception
    #include <iostream>  // std::cerr (the catch)
    #include <print>     // std::println (the catch)
    #include <utility>   // std::as_const

    #include "chunk/zero_or_value_array.h" // shrink_array::zero_or_value::Array (Array<bool>)
    #include "chunk/bit_array.h"           // shrink_array::BitArray
    #include "chunk/phases.h"              // parallel_phase
    #include "chunk/runtime.h"             // Runtime::init, release_chunk_pools, Runtime::shutdown
    #include "chunk/print.h"               // shrink_array::println
#endif

namespace sa = shrink_array;
using shrink_array::println;

// The mask: a quarter of mixed values (these chunks keep their data), a quarter
// of true (these compress to the second value, `true`), and a half never written
// (false, compressed from the start).
static bool expected(int index, int count)
{
    if (index < count / 4)
    {
        return index % 3 == 0;
    }
    return index < count / 2;
}

// Elements that do not read back as written, counted in parallel.
template <typename Arr>
static int count_wrong(const Arr& arr, int count)
{
    int bad = 0;
#pragma omp parallel for reduction(+ : bad)
    for (int i = 0; i < count; ++i)
    {
        if (static_cast<bool>(arr[i]) != expected(i, count))
        {
            ++bad;
        }
    }
    return bad;
}

// What an array keeps: its materialised chunks, and the data they hold (the
// per-chunk metadata, the same for both, aside).
template <typename Arr>
static void report(const char* name, const Arr& arr, double bytes_per_element)
{
    const int    written = arr.written_chunk_count();
    const double data_kb = written * static_cast<double>(arr.chunk_size()) * bytes_per_element / 1024.0;
    println("  {:<30} chunks of {:>5}: {:>6} of {:>6} hold data ({:5.1f} %), {:9.1f} KiB of data (metadata aside)",
            name, arr.chunk_size(), written, arr.chunk_count(), arr.stats(), data_kb);
}

int main()
try
{
    sa::Runtime::init(true); // once, before the first array

    int bad = 0;
    {
        const int count = 1 << 22; // 4 M booleans: 4 MiB as bytes, 512 KiB as a std::vector<bool>

        sa::zero_or_value::Array<bool> flags(count); // a byte per element, all false, nothing allocated
        sa::BitArray<>                 mask(count);  // a bit per element, all false, nothing allocated

        // Write both, neighbouring elements from different threads. No
        // set_second_value(): for booleans the second value is `true`. The
        // team shares the loop itself, for_static_chunks() with blocks of 1
        // (an `omp for schedule(static, 1)` under OpenMP, the same share with
        // the std backend, where every rank runs the body of parallel_phase()
        // and a `#pragma omp for` would be ignored: every rank the whole loop).
        sa::parallel_phase(
            [&]
            {
                sa::pmp::current_team().for_static_chunks(0, count / 2, 1,
                                                          [&](int i)
                                                          {
                                                              flags[i] = expected(i, count);
                                                              mask[i]  = expected(i, count);
                                                          });
            });

        // Read back through const references: Array<bool> gives a bool,
        // BitArray a Bit, which converts to bool.
        bad += count_wrong(std::as_const(flags), count);
        bad += count_wrong(std::as_const(mask), count);

        flags.shrink_to_fit(); // fold the chunks that have become constant (sequential point)
        mask.shrink_to_fit();

        println("n = {} booleans, {} read back wrong", count, bad);
        report("zero_or_value::Array<bool>", flags, 1.0);
        report("BitArray<>", mask, 1.0 / 8.0);
        println("  {:<30} {:9.1f} KiB, and a race on neighbouring writes", "std::vector<bool>", count / 8.0 / 1024.0);
    } // the arrays release their chunks here

    sa::release_chunk_pools(); // give the reuse pools back
    sa::Runtime::shutdown();
    return bad == 0 ? 0 : 1;
}
catch (const std::exception& e)
{
    // A failed allocation or std::format: said, not std::terminate().
    std::println(std::cerr, "bool_arrays: {}", e.what()); // stderr is a macro: import std has no such name
    return 2;
}
