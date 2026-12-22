/*
 * Copyright 2024-2026 CEA (www.cea.fr)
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

/// @file bench_teardown.cpp
/// @brief Array release, final report and library shutdown. See bench_phases.h.

#include <iostream> // std::cout

#include "bench_config.h"              // check_compression, and chunk_config:: through bench_prelude.h
#include "bench_phases.h"              // bench_teardown (defined here), BenchArrays
#include "bench_stl_checks.h"          // run_stl_self_checks
#include "chunk/internal/zero_chunk.h" // clear_all_reuse_lists, delete_chunk_allocator
#include "chunk/runtime.h"             // Runtime::chunk_stats
#include "chunk/print.h"               // shrink_array::println (the array_conn note)

// As in shrink_bench.cpp.
using namespace shrink_array;

bool bench_teardown(BenchArrays& bench_arr, bool test_stl)
{
    // Short local names for the arrays (see bench_phase_fill.cpp).
    auto& arr1 = bench_arr.arr1;
    auto& arr2 = bench_arr.arr2;
    auto& arr3 = bench_arr.arr3;
    auto& arr4 = bench_arr.arr4;
    auto& arr5 = bench_arr.arr5;

    auto& array_int       = bench_arr.array_int;
    auto& array_bool      = bench_arr.array_bool;
    auto& array_bool_bits = bench_arr.array_bool_bits;
    auto& array_complex   = bench_arr.array_complex;
    auto& array_float     = bench_arr.array_float;
    auto& array_short     = bench_arr.array_short;
    auto& array_char      = bench_arr.array_char;
    auto& array_long      = bench_arr.array_long;
    auto& array_ulong     = bench_arr.array_ulong;
    auto& array_quant     = bench_arr.array_quant;
    auto& array_temp      = bench_arr.array_temp;
    auto& array_point     = bench_arr.array_point;
    auto& array_cell      = bench_arr.array_cell;
    auto& array_mask      = bench_arr.array_mask;
    auto& array_conn      = bench_arr.array_conn;

    [[maybe_unused]] auto& bench_arrays = bench_arr;

    // The self-checks run just before the release.
    const bool checks_passed = run_stl_self_checks(test_stl);

    arr1.clear();
    arr2.clear();
    arr3.clear();
    arr4.clear();
    arr5.clear();

    array_int.clear();
    array_bool.clear();
    array_bool_bits.clear();

    array_complex.clear();

    array_short.clear();
    array_float.clear();
    array_char.clear();

    array_long.clear();
    array_ulong.clear();
    array_quant.clear();
    array_temp.clear();
    array_point.clear();
    array_cell.clear();
    array_mask.clear();
    // Zero builds: array_conn is a zero::Array (bench_array.h), and a connectivity
    // has no all-zero chunk -- its census line, written by clear() under
    // CHUNK_LOG=compress=info, finds nothing compressed. Said before it, so the
    // line is not read as a failure.
    if constexpr (chunk_config::use_zero)
    {
        if (bench_arr.with_conn)
        {
            shrink_array::println(
                "[array_conn] zero build: a connectivity has no all-zero chunk, nothing to compress here; "
                "pattern::Array compresses its motifs in the zero_or_value / zero_any builds");
        }
    }
    array_conn.clear();

    // Chunk instrumentation counters (CHUNK_STATS). Printed HERE, after the
    // array_*.clear() above: clear() runs clear_core(), which is what feeds
    // teardown_clear. Independent of the bench's own `stats` mode (that one is
    // application-level and check-only); these are library counters we want in
    // perf runs too.
    if constexpr (chunk_config::stats)
    {
        shrink_array::Runtime::chunk_stats();
    }

    // Entries of zero_or_value's registry, one per live array of the type
    // (PointerMap::share_info_entries()). clear() leaves an array registered, its
    // destructor erases the entry: the workload's own arrays, still owned by main(),
    // are counted; more than those are entries that outlived their array.
    // zero_or_value only -- zero_any carries its second value in the pointer and has no
    // such map.
    if constexpr (chunk_config::use_zero_or_value)
    {
        std::cout << "\n[share_info] entries still mapped after clear():"
                  << "  double " << shrink_array::zero_or_value::Proxy<double>::array_registry->share_info_entries()
                  << "  Int " << shrink_array::zero_or_value::Proxy<int>::array_registry->share_info_entries()
                  << "  float " << shrink_array::zero_or_value::Proxy<float>::array_registry->share_info_entries()
                  << "  short " << shrink_array::zero_or_value::Proxy<short>::array_registry->share_info_entries()
                  << "\n";
    }

    if constexpr (chunk_config::is_shrink_enabled && check_compression)
    {
        std::cout << "\nCheck compression  : " << "\n";
        bench_phase_compress_all(bench_arrays);
    }

    // No #ifdef: both names below are declared unguarded (zero_chunk.h) and
    // defined in EVERY variant library, libchunk_vector.a too, so the discarded
    // branch both type-checks and links in the std::vector build.
    if constexpr (chunk_config::is_shrink_enabled)
    {
        // Each verb is a no-op in the model where it has nothing to do: the reuse
        // lists are the threaded builds', the chunk allocator the serial ones'.
        // Not release_chunk_pools(), which also calls
        // delete_list_block_chunk_free_itself().
        clear_all_reuse_lists();
        delete_chunk_allocator();
    }

    return checks_passed;
}
