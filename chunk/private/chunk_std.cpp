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

#include <array>   // g_chunk_stats (CHUNK_STATS only)
#include <atomic>  // std::atomic_flag (CHUNK_STATS only)
#include <cstddef> // std::size_t
#include <cstdio>  // stderr (teardown_outside_region)
#include <print>   // std::println (teardown_outside_region)

#include "chunk/internal/type_state_registry.h" // TypeStateRegistry
#include "chunk/internal/zero_chunk.h"          // the declarations defined here (ChunkPoolParallelInterface)
#include "chunk/config.h"                       // build_config::threaded, use_fast_alloc
#include "chunk/internal/chunk_stats.h"         // ChunkStatsThr (CHUNK_STATS only)
#include "chunk/internal/invariant_check.h"     // CHUNK_INVARIANT_FAILED (teardown_outside_region)
#include "chunk/internal/live_arrays.h"         // live_array_count: the teardown waits for the last array
#include "chunk/internal/process_verbs.h"       // compress_now_and_trim_pools, defined here
#include "chunk/internal/singleton.h"           // Singleton
#include "chunk/internal/pool_ledger.h"         // pool_ledger::note_pools_released
#include "chunk/internal/pmp_chunk.h"           // CHUNK_PMP_IN_PARALLEL_REGION

namespace shrink_array
{

#if CHUNK_OPT_STATS
// Per-variant (zero/zero_or_value/zero_any) x per-thread counter table. Each thread
// bumps its own cache-line-aligned slot on the hot path (no atomics); the
// end-of-run report reduces over threads. See chunk_stats.h.
std::array<std::array<ChunkStatsThr, CHUNK_STATS_MAX_THR>, chunk_stats_n_variant> g_chunk_stats;

void note_stats_rank_beyond_table(int rank) noexcept
{
    static std::atomic_flag said;
    if (!said.test_and_set(std::memory_order_relaxed))
    {
        std::fprintf(stderr,
                     "shrink_array: CHUNK_STATS counts %d ranks and rank %d is in use: its counts go to rank 0's "
                     "slot and the figures are approximate (rebuild with -DCHUNK_STATS_MAX_THR=<n>)\n",
                     CHUNK_STATS_MAX_THR, rank);
    }
}
#endif

// No #ifdef _OPENMP here. The bodies below are members of
// ChunkPoolParallelInterface (zero_chunk.h), so they are TEMPLATES: a build
// instantiates only its own specialisation and never compiles the other's. They
// reach the facade through Singleton<Registry>, never Singleton<TypeStateRegistry>:
// the calls must stay dependent, or phase-1 lookup resolves them against the
// concrete type at definition time and the other model fails to compile.

// --- Threaded: the pools are per-rank -----------------------------------

template <typename Registry>
bool ChunkPoolParallelInterface<true, Registry>::need_load_balance_reuse_list()
{
    const auto& type_registry = Singleton<Registry>::get_ref();

    return type_registry.need_load_balance_reuse_list();
}

template <typename Registry>
void ChunkPoolParallelInterface<true, Registry>::load_balance_reuse_list()
{
    const auto& type_registry = Singleton<Registry>::get_ref();
    type_registry.load_balance_reuse_list();
}

template <typename Registry>
void ChunkPoolParallelInterface<true, Registry>::clear_all_reuse_lists()
{
    // The fast allocator's parked buffers go back to their slabs first, and the emptied
    // slabs to the system (trim_reuse_pools(), shrink_to_fit()'s path): the screen below
    // only forgets them there, which is right at the exit of the process and a leak of
    // every buffer parked in a program that goes on using the library. Here and not in
    // release_chunk_pools(): the free function calls this verb alone while an array is alive.
    if constexpr (build_config::use_fast_alloc)
    {
        (void)Singleton<Registry>::get_ref().trim_reuse_pools(0);
    }
    auto& type_registry = Singleton<Registry>::get_ref();
    type_registry.clear_reuse_list();
}

template <typename Registry>
void ChunkPoolParallelInterface<true, Registry>::delete_list_block_chunk_free_itself()
{
    const auto& type_registry = Singleton<Registry>::get_ref();
    type_registry.delete_list_block_chunk_free_itself();
}

template <typename Registry>
void ChunkPoolParallelInterface<true, Registry>::release_chunk_pools()
{
    // Both halves, in this order: the lists are emptied of their buffers before
    // their own storage is given back.
    clear_all_reuse_lists();
    delete_list_block_chunk_free_itself();
}

// --- Serial: one allocator, nothing per-rank ----------------------------

template <typename Registry>
void ChunkPoolParallelInterface<false, Registry>::delete_chunk_allocator()
{
    if constexpr (build_config::use_fast_alloc)
    {
        const auto& type_registry = Singleton<Registry>::get_ref();
        type_registry.delete_chunk_allocator();
    }
}

template <typename Registry>
void ChunkPoolParallelInterface<false, Registry>::release_chunk_pools()
{
    delete_chunk_allocator();
}

// The one instantiation of the pair: the other thread model's bodies are left
// uninstantiated rather than #ifdef'd out. Same device as runtime.cpp.
template struct ChunkPoolParallelInterface<build_config::threaded, TypeStateRegistry>;

// --- Build-agnostic free functions over the policy -----------------------
// Thin forwarders, defined in EVERY build, so delete_chunk_allocator() and
// need_load_balance_reuse_list() link in both models -- doing nothing
// where there is nothing to do.

using ChunkPools = ChunkPoolParallelInterface<>;

namespace
{
/// @brief The teardown verbs, and shrink_to_fit()'s pool trim, are sequential
///        points: called from a parallel region, every thread of the team would
///        empty the same pools at once (double frees, broken lists). Check
///        builds abort; the others say so on stderr and skip the verb, every
///        time (a cold path: one in_parallel() per call).
/// @return true when the verb may run.
[[nodiscard]] bool teardown_outside_region(const char* verb)
{
    if (!CHUNK_PMP_IN_PARALLEL_REGION) [[likely]]
    {
        return true;
    }
    if constexpr (build_config::any_check)
    {
        CHUNK_INVARIANT_FAILED("{}() called inside a parallel region: call it once, after the last region", verb);
    }
    std::println(stderr,
                 "shrink_array: {}() called inside a parallel region, skipped: call it once, after the last region",
                 verb);
    return false;
}
} // namespace

bool need_load_balance_reuse_list()
{
    return ChunkPools::need_load_balance_reuse_list();
}

void load_balance_reuse_list()
{
    ChunkPools::load_balance_reuse_list();
}

void clear_all_reuse_lists()
{
    if (!teardown_outside_region("clear_all_reuse_lists"))
    {
        return;
    }
    ChunkPools::clear_all_reuse_lists();
}

// The teardown verbs that pull structures from under the arrays -- the
// per-rank list containers, the serial allocator, the blocks -- do nothing
// while an array is alive: a global or static array is destroyed after main
// returns, i.e. after the teardown main ends with, and parks its buffers in
// those structures. They then stay reachable until the process exits.
// Emptying the free lists is always safe, and still done.

void delete_list_block_chunk_free_itself()
{
    if (!teardown_outside_region("delete_list_block_chunk_free_itself"))
    {
        return;
    }
    if (internal::live_array_count() > 0)
    {
        return;
    }
    ChunkPools::delete_list_block_chunk_free_itself();
}

void delete_chunk_allocator()
{
    if (!teardown_outside_region("delete_chunk_allocator"))
    {
        return;
    }
    if (internal::live_array_count() > 0)
    {
        return;
    }
    ChunkPools::delete_chunk_allocator();
}

/// @copydoc shrink_array::release_chunk_pools
void release_chunk_pools()
{
    if (!teardown_outside_region("release_chunk_pools"))
    {
        return;
    }
    if (internal::live_array_count() > 0)
    {
        ChunkPools::clear_all_reuse_lists(); // the parked buffers only
        pool_ledger::note_pools_released();
        return;
    }
    ChunkPools::release_chunk_pools();
    pool_ledger::note_pools_released();
}

/// @copydoc shrink_array::compress_now_and_trim_pools
std::size_t compress_now_and_trim_pools()
{
    if (!teardown_outside_region("compress_now_and_trim_pools"))
    {
        return 0;
    }
    const auto& type_registry = Singleton<TypeStateRegistry>::get_ref();
    // Every rank's candidates (the threaded builds; outside a region, one region
    // in which each rank sweeps its own list): the pass that ends a phase, which
    // CHUNK_AGGRESSIVE_COMPRESSION skips -- force_compress_all() alone
    // folds the calling rank's list only. A no-op in a serial build.
    if (type_registry.has_candidates())
    {
        type_registry.run_compress_pass(true);
    }
    // Then the calling rank's sweep, in every build: a serial zero_any queues
    // its candidates too, and folds them only past half the list maximum
    // (perform_compression): what is left of the list is folded here
    // (nothing for a serial zero or zero_or_value: their counters compress on
    // the write).
    type_registry.force_compress_all();
    return type_registry.trim_reuse_pools(0);
}

void internal::shutdown_runtime()
{
    if (!teardown_outside_region("Runtime::shutdown"))
    {
        return;
    }
    // Not part of the thread-model split: destroy_block_chunk() is a verb of
    // TypeStateInterface, present in every build, so it stays a plain function.
    if constexpr (build_config::use_fast_alloc)
    {
        if (internal::live_array_count() > 0)
        {
            return; // see release_chunk_pools()
        }
        const auto& type_registry = Singleton<TypeStateRegistry>::get_ref();
        type_registry.destroy_block_chunk();
    }
}

} // namespace shrink_array