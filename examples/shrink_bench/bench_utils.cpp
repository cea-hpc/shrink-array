/*
 * Copyright 2024-2027 CEA (www.cea.fr)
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

#include <cstdint>   // std::int64_t
#include <algorithm> // std::min, std::max
#include <cmath>     // sqrt, pow
#include <cstdlib>   // std::getenv, std::atoi
#include <fstream>   // std::ifstream
#include <iostream>  // std::cout, std::cerr
#include <limits>    // std::numeric_limits
#include <string>    // std::string
#include <vector>    // std::vector
#ifdef _WIN32
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h> // GetCurrentProcess
    #include <psapi.h>   // GetProcessMemoryInfo
#else
    #include <sys/resource.h> // getrusage
    #include <unistd.h>       // sysconf
    #include <malloc.h>       // malloc_trim
#endif

#include "bench_utils.h"              // the declarations defined here
#include "example_utils.h"            // bytes_to_mib, write_memory_mo
#include "chunk/internal/env_parse.h" // env_flag
#include "chunk/internal/exact_rss.h" // exact current and peak memory

#include "chunk/internal/type_state_registry.h" // reuse_pool_bytes, the retention split of memory_consumption
#include "chunk/build_options.h"                // CHUNK_OPT_FAST_ALLOC
#if CHUNK_OPT_FAST_ALLOC
    #include "fast_allocators/slab_arena.h" // report_all_arenas, its slab-side counterpart
#endif
// -----------------------------------------------------------------------------
// File-scope globals (declared in bench_utils.h).
// -----------------------------------------------------------------------------
bool debug_flag = false;

// Every flag must be listed here: parse_bench_args() (bench_args.cpp) filters
// argv through valid_args FIRST and rejects an unknown flag, so a flag missing
// from this list never reaches its branch there.
const std::vector<std::string> valid_args = {
    "--no_io", "--compress", "--write_trace", "--read_trace", "--multiply", "--divisor", "--iter_max", "--mode",
    "--test_stl", "--test_prealloc", "--no_struct", "--no_mask", "--mask_scale", "--no_conn", "--conn_scale",
    "--checksum_only", "--help",
    // The adaptive re-chunk (dyn builds), bench_args.h.
    "--advisor_period", "--advise_five", "--advise_bool", "--rechunk_dry_run", "--rechunk_min_gain_mb",
    "--rechunk_coarsen_min_meta_mb", "--rechunk_coarsen_min_meta_rate", "--rechunk_max_coarsen", "--rechunk_grid_bits",
    "--rechunk_backoff_max", "--rechunk_trace_array", "--force_rechunk", "--force_rechunk_at", "--force_rechunk_alt",
    "--force_rechunk_toggle"};

// -----------------------------------------------------------------------------
// Memory report.
// -----------------------------------------------------------------------------
/// @brief The exact-peak sampler of the bench: started with the program
///        (static initialisation) when SHRINK_BENCH_RSS_SAMPLE_MS=<ms> asks
///        for it; off by default (each sample walks the page tables).
static shrink_array::RssPeakSampler& bench_rss_sampler()
{
    static shrink_array::RssPeakSampler sampler(
        []
        {
            const char* env = std::getenv("SHRINK_BENCH_RSS_SAMPLE_MS");
            return env != nullptr ? std::atoi(env) : 0;
        }());
    return sampler;
}
[[maybe_unused]] static const bool g_bench_rss_sampler_started = (bench_rss_sampler(), true);

/// @brief The system's own peak of the resident size, in KiB; -1 when it does not say.
/// @details ru_maxrss: the kernel's high-water mark -- of the per-thread RSS
///          counters, which lag by gigabytes at 64 threads (exact_rss.h). Kept
///          as a floor; the reported peak is the max with the exact samples.
static std::int64_t peak_resident_kib()
{
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    return ::GetProcessMemoryInfo(::GetCurrentProcess(), &counters, sizeof(counters)) != 0
               ? static_cast<std::int64_t>(counters.PeakWorkingSetSize / 1024)
               : -1;
#else
    rusage usage{};
    return getrusage(RUSAGE_SELF, &usage) == 0 ? usage.ru_maxrss : -1;
#endif
}

void memory_consumption(const std::string& msg)
{
    if (const std::int64_t rss_hwm = peak_resident_kib(); rss_hwm >= 0)
    {
        // Also report the current resident size. ru_maxrss is a high-water mark
        // that never comes back down, so on its own it cannot distinguish
        // "this configuration uses more memory" from "this configuration had a
        // transient peak", such as a re-chunk's: rechunk_to() builds the new
        // storage next to what is left of the old one.
        //
        // Return what glibc is holding in its arenas before reading RSS.
        // free() hands blocks back to malloc's free lists, not to the kernel, so
        // a correctly drained reuse pool still shows up as resident. Without
        // this the figure conflates "the library retains buffers" with "the
        // allocator has not given the pages back", and the two need different
        // fixes.
        //
        // At the checkpoints only ("after init", "end"), like exact_rss_kib()
        // below, or on every line with SHRINK_BENCH_MALLOC_TRIM=1. The periodic
        // lines run inside --mode perf's timed loop: a trim there walks every
        // arena, costs again in page faults when malloc reuses the pages, and
        // bends the "current" curve away from what an application would see.
        const bool        checkpoint      = (msg == "end" || msg == "after init");
        static const bool trim_every_line = shrink_array::env_flag("SHRINK_BENCH_MALLOC_TRIM");
        if (checkpoint || trim_every_line)
        {
            // The library's own pools first, the same trim for both allocators:
            // the parked buffers go back (std: to malloc; fast: to their slabs,
            // and the emptied slabs to the system). SHRINK_BENCH_KEEP_POOLS=1
            // leaves them.
            if constexpr (chunk_config::is_shrink_enabled)
            {
                static const bool keep_pools = shrink_array::env_flag("SHRINK_BENCH_KEEP_POOLS");
                if (!keep_pools)
                {
                    (void)shrink_array::Singleton<shrink_array::TypeStateRegistry>::get_ref().trim_reuse_pools(0);
                }
            }
#ifndef _WIN32
            malloc_trim(0);
#endif
        }

        // /proc/self/statm: "size resident shared text lib data dt", in pages.
        // Read through a stream so a short or malformed line fails the
        // extraction instead of leaving a half-converted value behind.
        std::int64_t cur_kb = 0;
#ifdef _WIN32
        cur_kb = shrink_array::exact_rss_kib(); // one counter read, at any size
#else
        if (std::ifstream statm("/proc/self/statm"); statm.is_open())
        {
            std::int64_t total_pages = 0;
            std::int64_t res_pages   = 0;
            if (statm >> total_pages >> res_pages)
            {
                cur_kb = res_pages * (sysconf(_SC_PAGESIZE) / 1024);
            }
        }
#endif
        // Exact current size (smaps_rollup) at the checkpoints that matter --
        // "after init" and "end" -- or on every line with
        // SHRINK_BENCH_EXACT_RSS=1. Not on the periodic lines by default: in
        // --mode perf they run every 10 iterations inside the timed loop, and
        // smaps_rollup walks the page tables of the whole process at each read
        // (~200 reads cost ~3 s on the 64-thread zero_any_dyn bench). statm
        // above lags at many threads (exact_rss.h) but costs nothing.
        static const bool exact_every_line = shrink_array::env_flag("SHRINK_BENCH_EXACT_RSS");
        if (exact_every_line || checkpoint)
        {
            if (const std::int64_t exact = shrink_array::exact_rss_kib(); exact > 0)
            {
                cur_kb = exact;
            }
        }
        bench_rss_sampler().note(cur_kb);
        const std::int64_t rss = std::max({rss_hwm, cur_kb, bench_rss_sampler().peak_kib()});

        // memory_mo.txt: the run's peak, once, at the end (scripts that read a
        // single figure from the working directory; bench_and_test.py parses
        // stdout instead).
        if (msg == "end")
        {
            example_utils::write_memory_mo(example_utils::bytes_to_mib(static_cast<double>(rss) * 1024.0));
        }

        std::cout << "Memory consumption " << msg << " : "
                  << example_utils::bytes_to_mib(static_cast<double>(rss) * 1024.0) << " Mo (peak)";
        if (cur_kb > 0)
        {
            std::cout << ", " << example_utils::bytes_to_mib(static_cast<double>(cur_kb) * 1024.0) << " Mo (current)";
        }
        // Where the resident memory is, at this moment, as far as the library
        // knows: the buffers parked in the per-rank reuse pools (blocks a
        // compression released and nothing took back yet), and the buffers
        // still materialised (allocated or reused, not yet released) -- the
        // latter from the CHUNK_STATS byte counters, so only in a stats build.
        // The remainder against "current" is the chunk headers and per-chunk
        // tables, the slabs' unused capacity, and the bench's own arrays.
        if constexpr (chunk_config::is_shrink_enabled)
        {
            const std::size_t parked =
                shrink_array::Singleton<shrink_array::TypeStateRegistry>::get_ref().reuse_pool_bytes();
            std::cout << ", parked " << example_utils::bytes_to_mib(static_cast<double>(parked)) << " Mo";
            // Preprocessor guard, not `if constexpr`: reduce_chunk_stats() only
            // exists in a CHUNK_STATS build, and a discarded branch of a
            // non-template function still looks its names up.
#if CHUNK_OPT_STATS
            {
                std::int64_t live_bytes  = 0;
                std::int64_t live_chunks = 0;
                for (Int v = 0; v < shrink_array::chunk_stats_n_variant; ++v)
                {
                    const shrink_array::ChunkStatsThr t = shrink_array::reduce_chunk_stats(v);
                    live_bytes += t.bytes_alloc + t.bytes_reused - t.bytes_freed;
                    live_chunks += t.create - t.compress - t.released;
                }
                std::cout << ", materialised " << example_utils::bytes_to_mib(static_cast<double>(live_bytes))
                          << " Mo (" << live_chunks << " chunks)";
            }
#endif
        }
        std::cout << " \n";
        // The slab arenas' own view (stderr, with CHUNK_LOG=arena=info only):
        // mapped / live / free-listed slab bytes. Against "materialised + parked"
        // above, `live` says how much of the slabs handed out is neither: blocks
        // freed back to their slab, and slab tails never carved. Fast-alloc
        // builds only.
        // #if, not `if constexpr (build_config::use_fast_alloc)`: the
        // fast_alloc namespace only exists when slab_arena.h was included,
        // which is itself under this macro (top of the file), and a discarded
        // branch of a non-template function still looks its names up.
#if CHUNK_OPT_FAST_ALLOC
        fast_alloc::report_all_arenas(msg.c_str());
#endif
    }
    else
    {
        std::cerr << "Unable to retrieve information from memory." << '\n';
    }
}

// -----------------------------------------------------------------------------
// Correlation shapes used to generate synthetic values.
// -----------------------------------------------------------------------------
Int linear_correlation(Int index, Int sz, Int sz1)
{
    return static_cast<Int>((static_cast<double>(sz1) / static_cast<double>(sz)) * static_cast<double>(index));
}

Int exponential_correlation(Int index, Int sz, Int sz1, double rate)
{
    return static_cast<Int>(static_cast<double>(sz1) * pow(static_cast<double>(index) / static_cast<double>(sz), rate));
}

Int interpolation(Int index, Int sz, Int sz1)
{
    return static_cast<Int>(static_cast<double>(sz1) * sqrt(static_cast<double>(index) / static_cast<double>(sz)));
}

// -----------------------------------------------------------------------------
// CLI helpers.
// -----------------------------------------------------------------------------
Int levenshtein(const std::string& lhs, const std::string& rhs)
{
    const size_t len_a = lhs.size();
    const size_t len_b = rhs.size();
    std::vector  dp(len_a + 1, std::vector<Int>(len_b + 1));

    for (size_t i = 0; i <= len_a; ++i)
    {
        for (size_t j = 0; j <= len_b; ++j)
        {
            if (i == 0)
            {
                dp[i][j] = static_cast<Int>(j);
            }
            else if (j == 0)
            {
                dp[i][j] = static_cast<Int>(i);
            }
            else
            {
                const Int subst = (lhs[i - 1] != rhs[j - 1]) ? 1 : 0;
                dp[i][j]        = std::min({dp[i - 1][j - 1] + subst, dp[i - 1][j] + 1, dp[i][j - 1] + 1});
            }
        }
    }
    return dp[len_a][len_b];
}

void print_help()
{
    std::cout << "Available options:\n";
    for (const auto& arg : valid_args)
    {
        std::cout << "  " << arg << "\n";
    }
}

std::string suggest_closest(const std::string& input)
{
    std::string closest;
    Int         min_distance = std::numeric_limits<Int>::max();

    for (const auto& arg : valid_args)
    {
        const Int dist = levenshtein(input, arg);
        if (dist < min_distance)
        {
            min_distance = dist;
            closest      = arg;
        }
    }
    return closest;
}
