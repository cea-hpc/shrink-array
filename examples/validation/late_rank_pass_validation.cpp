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
// Late-rank harness. Variant-agnostic: zero / zero_or_value / zero_any by the
// compile-time macro (CHUNK_VARIANT_ZERO*), like the other harnesses.
// ============================================================================
//
// Guards ONE property: a compression pass that starts before the other threads
// of its team have taken their rank is still a guarded pass.
//
// The ranks that may hold work are counted by chunk_rank_bound(): the largest
// of omp_get_max_threads() and one past the highest rank SEEN, and a rank is
// seen when its thread first reaches the library. With OMP_NUM_THREADS=1 and a
// team opened with num_threads(2), in the first region of the process, the
// bound is 1 until rank 1 arrives. A pass that rank 0 starts before that must
// not take the bound for "nobody else writes": it would scan a chunk as
// constant, rank 1 would then write it unseen (no mark to steer it away), and
// the pass would fold the chunk over that write.
//
// nested_region_validation (E) runs the same team shape at full speed; here
// the interleaving is forced, so that one run decides:
//   - the element type's operator== counts the comparisons of the calling
//     thread's current write. A plain write makes a handful, the scan of a
//     pass one per element: past two chunks' worth the thread is inside the
//     scan, with the first candidate (chunk 0) already found constant;
//   - there the pass waits, inside that operator==, for rank 1;
//   - rank 1, which has not touched the library yet, opens its phase and
//     writes one element of chunk 0, then lets the pass go on;
//   - after the phase the element must read back what rank 1 wrote, and every
//     other element zero.
// The run is a child process (OMP_NUM_THREADS=1, and the region must be the
// process's first: the highest rank seen never goes down).
//
// OpenMP builds only (the std backend's application phase guards its passes
// whatever the bound; a serial build has no second thread), and not with
// CHUNK_PHASES=between, where no pass runs inside a region: 77 elsewhere, and
// when the runtime gives the region one thread.
//
// Exit 0 = the write survived, 1 = it was lost or the scenario was not
// reached, 77 = skipped.
// ============================================================================

#include <atomic>  // std::atomic
#include <chrono>  // std::chrono::steady_clock, seconds
#include <compare> // std::strong_ordering
#include <cstdint> // std::int64_t
#include <cstdio>  // std::fflush, stdout
#include <string>  // std::string
#include <thread>  // std::this_thread::yield, get_id

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int
#include "chunk/runtime.h"               // Runtime::init
#include "chunk/config.h"                // build_config::use_openmp, chunk_config::embedded_compression
#include "chunk/internal/pmp_chunk.h"    // CHUNK_PMP_MAX_THREADS
#include "chunk/print.h"                 // shrink_array::println

#include "chunk/internal/zero_chunk.h" // release_chunk_pools
#include "validation_harness.h"        // run_self; run() is called by validation_driver.cpp
#include "validation_variant.h"        // Array, variant_name, begin_phase / end_phase

namespace validation::late_rank_pass_validation
{

using namespace shrink_array;

namespace
{

std::atomic<bool> g_armed{false};        ///< the next scan this process sees is the one to hold
std::atomic<bool> g_scan_reached{false}; ///< rank 0 is inside the scan of its pass
std::atomic<bool> g_writer_done{false};  ///< rank 1 wrote (or gave up waiting)
std::atomic<bool> g_write_made{false};   ///< rank 1 wrote, during the scan
std::atomic<bool> g_scan_gave_up{false}; ///< the scan waited for rank 1 in vain
std::atomic<bool> g_other_here{false};   ///< the second thread of the team runs
std::atomic<bool> g_master_done{false};  ///< rank 0 left its loop

unsigned              g_scan_threshold = 0; ///< comparisons in one write that only a scan makes
thread_local unsigned t_compares       = 0; ///< comparisons of this thread's current write

constexpr auto wait_limit = std::chrono::seconds(20);

/// @brief Wait for @p flag, at most wait_limit; whether it came.
bool wait_for(const std::atomic<bool>& flag) noexcept
{
    const auto t0 = std::chrono::steady_clock::now();
    while (!flag.load(std::memory_order_acquire))
    {
        if (std::chrono::steady_clock::now() - t0 > wait_limit)
        {
            return false;
        }
        std::this_thread::yield();
    }
    return true;
}

/// @brief Called by every comparison: holds the armed scan until rank 1 has written.
void on_compare() noexcept
{
    if (!g_armed.load(std::memory_order_relaxed) || ++t_compares < g_scan_threshold)
    {
        return;
    }
    if (g_armed.exchange(false, std::memory_order_acq_rel))
    {
        g_scan_reached.store(true, std::memory_order_release);
        if (!wait_for(g_writer_done))
        {
            g_scan_gave_up.store(true, std::memory_order_release);
        }
    }
}

/// An integer in a struct: compared with its own operator== (same_value()), which is
/// where the harness sees the scan. Ordered, as zero_or_value asks.
struct Probe
{
    std::int64_t v = 0;

    bool operator==(const Probe& other) const noexcept
    {
        on_compare();
        return v == other.v;
    }
    std::strong_ordering operator<=>(const Probe& other) const noexcept
    {
        return v <=> other.v;
    }
};

constexpr std::int64_t late_value = 7;

/// The child: the scenario itself, in the first region of the process.
[[maybe_unused]] int child()
{
    if (CHUNK_PMP_MAX_THREADS != 1)
    {
        println("[child] omp_get_max_threads() is {}, not 1: OMP_NUM_THREADS=1 did not reach the child",
                CHUNK_PMP_MAX_THREADS);
        return 1;
    }
    Runtime::init(true);

    // More chunks than the pass threshold asks candidates for: its floor is 100 chunks for
    // zero, 500 for the other two (size_min_list_chunk_to_check_compress).
    constexpr int chunks = 1200;
    Array<Probe>  arr(0);
    const auto    csz = static_cast<int>(arr.chunk_size());
    arr.resize(chunks * csz);
    // Two chunks' worth: a scan compares an element once, or twice over its first block.
    g_scan_threshold = (2U * static_cast<unsigned>(csz)) + 64U;
    const int target = 5; // chunk 0, which the pass scans first and folds last

    const auto master = std::this_thread::get_id();
    bool       team   = true;

#pragma omp parallel num_threads(2)
    {
        if (std::this_thread::get_id() == master)
        {
            // Rank 1 runs, and has not reached the library: its rank is not seen yet.
            if (!wait_for(g_other_here))
            {
                team = false;
            }
            else
            {
                begin_phase();
                g_armed.store(true, std::memory_order_release);
                // Each chunk: one element set, then zeroed -- its last zero queues it. Past
                // the threshold a write drives the pass, whose scan stops in on_compare().
                for (int c = 0; c < chunks && !g_scan_reached.load(std::memory_order_acquire); ++c)
                {
                    t_compares   = 0;
                    arr[c * csz] = Probe{1};
                    t_compares   = 0;
                    arr[c * csz] = Probe{0};
                }
                // No pass in the region: do not hold the one end_phase() runs.
                g_armed.store(false, std::memory_order_release);
            }
            g_master_done.store(true, std::memory_order_release);
        }
        else
        {
            g_other_here.store(true, std::memory_order_release);
            while (!g_scan_reached.load(std::memory_order_acquire) && !g_master_done.load(std::memory_order_acquire))
            {
                std::this_thread::yield();
            }
            if (g_scan_reached.load(std::memory_order_acquire))
            {
                begin_phase(); // this thread's first call into the library
                arr[target] = Probe{late_value};
                g_write_made.store(true, std::memory_order_release);
            }
            g_writer_done.store(true, std::memory_order_release);
        }
    }
    end_phase();

    if (!team)
    {
        println("[child] the region got one thread: skipped");
        return 77;
    }
    if (!g_write_made.load() || g_scan_gave_up.load())
    {
        println("[child] scenario NOT reached: scan {}, {}", g_scan_reached.load() ? "held" : "never seen",
                g_scan_gave_up.load() ? "timed out waiting for rank 1" : "no time-out");
        return 1;
    }

    const Array<Probe>& carr  = arr;
    const Probe         got   = carr[target];
    long                stray = 0;
    for (int i = 0; i < chunks * csz; ++i)
    {
        stray += (i != target && static_cast<Probe>(carr[i]).v != 0) ? 1 : 0;
    }
    println("[child] rank 1 wrote {} during rank 0's scan: reads back {}; {} other element(s) not zero", late_value,
            got.v, stray);
    return (got.v == late_value && stray == 0) ? 0 : 1;
}

int run_body(int argc, char** argv)
{
    if constexpr (!build_config::use_openmp)
    {
        println("=== late_rank_pass_validation [variant = {}]: OpenMP builds only, skipped ===", variant_name());
        return 77;
    }
    else if constexpr (!chunk_config::embedded_compression)
    {
        println(
            "=== late_rank_pass_validation [variant = {}]: no pass inside a region (CHUNK_PHASES=between), skipped ===",
            variant_name());
        return 77;
    }
    else
    {
        if (argc > 1 && std::string(argv[1]) == "--child")
        {
            return child();
        }
        println("=== late_rank_pass_validation [variant = {}] ===", variant_name());
        std::fflush(stdout);

        validation::ProcessOptions opt;
        opt.env                                = {"OMP_NUM_THREADS=1", "OMP_DYNAMIC=false"};
        opt.timeout_s                          = 120;
        const validation::ProcessResult result = validation::run_self(argv[0], {"--child"}, opt);
        println("{}", result.output.c_str());
        if (result.exited && result.code == 77)
        {
            println("=== LATE RANK PASS skipped ===");
            return 77;
        }
        if (!result.ok())
        {
            println("=== LATE RANK PASS FAILED (child status {}) ===", result.shell_status());
            return 1;
        }
        println("=== LATE RANK PASS OK ===");
        return 0;
    }
}

} // namespace

int run(int argc, char** argv)
{
    const int rc = run_body(argc, argv);
    release_chunk_pools();
    Runtime::shutdown();
    return rc;
}

} // namespace validation::late_rank_pass_validation
