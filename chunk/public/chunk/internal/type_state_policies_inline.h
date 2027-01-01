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

#pragma once

/**
 * @file type_state_policies_inline.h
 * @brief Out-of-line bodies of TypeStateDynImpl and TypeStateParallelImpl: the
 *        per-rank allocators, the deferred flush, and the four-phase teardown of
 *        the reuse lists. Included by type_state.h once TypeState is complete.
 */

#include <algorithm>     // std::max, std::ranges, std::ranges::push_heap, std::ranges::sort
#include <atomic>        // std::atomic, std::memory_order
#include <cstddef>       // std::size_t
#include <functional>    // std::less
#include <unordered_set> // std::unordered_set
#include <vector>        // std::vector

#include "chunk/internal/type_state.h"           // TypeState complete: the policies reach its state
#include "chunk/config.h"                        // build_config, chunk_config
#include "chunk/internal/invariant_check.h"      // CHUNK_CHECK_FAILED
#include "chunk/log.h"                           // CHUNK_LOG_FIRST_N, CHUNK_LOG
#include "fast_allocators/internal/svalloc.h"    // svfree
#include "chunk/internal/pmp_chunk.h"            // CHUNK_PMP_*, pmp::
#include "chunk/internal/chunk_size_policy.h"    // alloc_chunk_count, const_buffer_size
#include "chunk/internal/value_slab.h"           // value_slab_request, value_slab_request_serial
#include "chunk/internal/compression_manager.h"  // CompressionManager
#include "chunk/internal/deferred_op_pool.h"     // fast_alloc::ArenaKind
#include "chunk/internal/deferred_ops_storage.h" // DeferredOpsStorage
#include "chunk/internal/pool_ledger.h"          // CHUNK_LEDGER_*
#include "chunk/internal/zero_chunk.h"           // Chunk<T>: the ChunkT<T>:: calls
#include "chunk/internal/zero_or_value_chunk.h"  // zero_or_value::Chunk<T>: the ChunkT<T>:: calls
#include "chunk/internal/zero_any_chunk.h"       // zero_any::Chunk<T>: the ChunkT<T>:: calls
#include "chunk/zero_array.h"                    // ArrayChunkCore complete: ArrayType::clear_all_dirty_bitsets
#include "chunk/internal/array_chunk_for.h"      // ArrayChunkForT
#include "chunk/internal/concept_chunk.h"        // IsChunk, IsZeroOrValue, IsZeroAnyFamily
#include "chunk/internal/chunk_func.h"           // load_balance_reuse_lists (the policies' header declares it)

namespace shrink_array
{
/// @brief Re-entrancy guard of the deferred flush (see flush_all_deferred).
// Defined in type_state.cpp.
extern std::atomic<bool> g_need_flush_deferred;

// The definitions below are members of the mode-specific policies: <..., true> is
// only instantiated in threaded builds, <..., false> only in serial ones.

/**
 * @brief Sizes the per-rank free-lists of released buffers to the thread capacity.
 */
template <template <typename> typename ChunkT, typename T>
void TypeStateParallelImpl<ChunkT, T, true>::resize_all_reuse_lists()
{
    using Mgr        = TypeState<ChunkT, T>;
    const auto& self = static_cast<const Mgr&>(*this);

    Mgr::resize_reuse_list(self.max_thr_);
}

template <template <typename> typename ChunkT, typename T>
void TypeStateParallelImpl<ChunkT, T, true>::rehome_parked_buffers() noexcept
{
    TypeState<ChunkT, T>::rehome_parked();
}

/**
 * @brief Release the deferred-op storage once its ops have been applied:
 *        destroy the per-thread op maps and clear every array's dirty bitset.
 *
 * Outside any region: the team has joined.
 *
 * @note It first applies the ops still queued, in EVERY build, and reports them
 *       (error of the log's drain channel, the first 16 times): destroying them
 *       would lose the writes silently. One sum of the pending counters when
 *       nothing is left.
 */
template <template <typename> typename ChunkT, typename T>
void TypeStateParallelImpl<ChunkT, T, true>::destroy_after_flush()
{
    using Storage = DeferredOpsStorage<typename ChunkT<T>::PerThreadMap>;
    auto& storage = Storage::instance();

    using CM = CompressionManager<T, ChunkT<T>>;

    // Ops queued after the last flush: a write between finalize_parallel_phase_only_flush()
    // and the end of the region, against its contract. Applied by the ordinary drain, not by a
    // walk of the maps: it lowers the pending counters (left raised, they stop a check build
    // at the array's destruction and cost every later phase its passes), and its replay guard
    // keeps write_body() from queueing into the map it drains. Every rank from this thread:
    // under OMPT a region here would fire the parallel_end callback.
    if (storage.get() != nullptr && CM::any_pending_ops()) [[unlikely]]
    {
        for (int rank = 0; rank < CHUNK_PMP_RANK_BOUND; ++rank)
        {
            if (const auto left = CM::pending_ops_rank(rank); left != 0)
            {
                CHUNK_LOG_FIRST_N(16, error, drain,
                                  "rank {} wrote after the phase's last flush: {} deferred op(s) applied late. No "
                                  "write between finalize_parallel_phase_only_flush() and the end of the region",
                                  rank, left);
                (void)CM::flush_deferred(rank);
            }
        }
    }

    using ArrayType = ArrayChunkForT<ChunkT<T>>;

    storage.destroy();

    ArrayType::clear_all_dirty_bitsets();
}

/**
 * @brief Apply this type's pending deferred write ops.
 *
 * In-region, each thread drains its own rank and returns. Out of region it opens
 * its own parallel region and drains repeatedly until a pass changes nothing:
 * replaying an op can enqueue another. It clears `g_need_flush_deferred`
 * meanwhile, which keeps the phase-end hooks out of those regions.
 *
 * @param in_parallel  True when called from inside a parallel region.
 * @param have_flushed Set (never cleared) when at least one op was applied, so
 *                     the caller knows whether buffers need reclaiming.
 *
 * @warning The drain loop is capped at 1024 passes. Reaching the cap means ops
 *          are re-enqueued as fast as they are drained; it reports
 *          (CHUNK_CHECK_FAILED) and gives up rather than hanging.
 * @note Under any_check, and outside aggressive mode, it also audits whether
 *       candidates remain after the final flush (compress=info). A few are
 *       benign; a large or recurring residual is not.
 */
template <template <typename> typename ChunkT, typename T>
void TypeStateParallelImpl<ChunkT, T, true>::flush_all_deferred(bool in_parallel, bool& have_flushed)
{
    using Mgr        = TypeState<ChunkT, T>;
    const auto& self = static_cast<const Mgr&>(*this);

    using Storage = DeferredOpsStorage<typename ChunkT<T>::PerThreadMap>;
    auto& storage = Storage::instance();

    // The global flag keeps the barrier callback out of the SERIAL flush's own nested drain
    // regions; only that flush may toggle it. Not in-region: every thread would store into one
    // line at every barrier, and a thread reading it mid-pass would skip its OWN flush.
    const bool toggle_flag = !in_parallel;
    if (toggle_flag)
    {
        g_need_flush_deferred.store(false, std::memory_order_relaxed);
    }
    if (in_parallel)
    {
        const int thr_rank = CHUNK_PMP_THREAD_RANK;
        // Own-rank early-out: pending_ops_rank(r) is raised by rank r's own thread when it
        // enqueues and lowered only after an op is drained or erased. So a zero read by that
        // thread cannot hide an op it queued; a stale non-zero only takes the locked path.
        if (CompressionManager<T, ChunkT<T>>::pending_ops_rank(thr_rank) != 0)
        {
            have_flushed |= CompressionManager<T, ChunkT<T>>::flush_deferred(thr_rank);
        }
    }
    else
    {
        bool local_flushed = false;

        // Drain until ALL op_maps are empty BEFORE storage.destroy(): re-enqueued ops destroyed
        // with the storage would leave op_ptrs into freed slabs (use-after-free). Re-enqueues
        // converge at this synchronisation point; the bound only guards against non-termination.
        constexpr int max_drain_passes = 1024;
        bool          any_left         = true;
        int           pass             = 0;
        for (; any_left && pass < max_drain_passes; ++pass)
        {
            // No op queued on any rank: no region, and no fork/join of the team per type and
            // pass. Exact here: after the team's join every enqueue's increment is visible to
            // this acquire sum, and every op in a map is counted (increment per insertion,
            // decrement only after removal).
            if (!CompressionManager<T, ChunkT<T>>::any_pending_ops())
            {
                break;
            }

            int  team         = 0;
            bool pass_flushed = pmp::team_any(pmp::Options{},
                                              [&](pmp::Team& /*team*/, bool& flushed)
                                              {
                                                  const int thr_rank = CHUNK_PMP_THREAD_RANK;
                                                  if (thr_rank == 0)
                                                  {
                                                      team = CHUNK_PMP_NUM_THREADS;
                                                  }
                                                  flushed |= CompressionManager<T, ChunkT<T>>::flush_deferred(thr_rank);
                                              });
            // The ranks this region's team does not have (a team opened with num_threads(n)
            // above omp_get_max_threads(), or one that shrank since) hold ops that
            // storage.destroy() would discard (lost writes).
            for (int r = team; r < CHUNK_PMP_RANK_BOUND; ++r)
            {
                pass_flushed |= CompressionManager<T, ChunkT<T>>::flush_deferred(r);
            }
            local_flushed |= pass_flushed;
            any_left = pass_flushed;
        }

        if (pass >= max_drain_passes)
        {
            CHUNK_CHECK_FAILED(drain,
                               "flush_all_deferred hit {} passes without settling -- possible runaway re-enqueue",
                               max_drain_passes);
        }

        have_flushed |= local_flushed;

        // ── Post-flush audit ──────────────────────────────────────────────────
        // Outside aggressive mode the candidate set should be empty after the final drain; if
        // not, the phase end's compression pass skipped blocks. Check builds
        // only (under aggressive compression the set churns legitimately). Non-fatal.
        if constexpr (build_config::any_check)
        {
            // aggressive_compression(): a run-time switch (chunk/config.h).
            if (!chunk_config::aggressive_compression() && self.has_candidates(CHUNK_PMP_RANK_BOUND))
            {
                CHUNK_LOG(info, compress,
                          "audit: blocks left to compress after final flush (non-aggressive) -- compression pass "
                          "skipped some blocks. A few is benign; a recurring/large residual is not.");
            }
        }

        // storage.destroy() frees every op still queued, unapplied: report it in every build.
        if (CompressionManager<T, ChunkT<T>>::any_pending_ops()) [[unlikely]]
        {
            CHUNK_CHECK_FAILED(drain,
                               "flush_all_deferred: deferred ops still queued after {} pass(es) -- "
                               "storage.destroy() discards them: their writes are LOST",
                               pass);
        }

        storage.destroy();
    }

    if (toggle_flag)
    {
        g_need_flush_deferred.store(true, std::memory_order_release);
    }
}

/**
 * @brief Create this type's array of per-thread chunk allocators.
 * @note A no-op with the standard allocator, which has no per-thread allocator to build.
 */
template <template <typename> typename ChunkT, typename T>
void TypeStateParallelImpl<ChunkT, T, true>::alloc_chunk_allocator_thr()
{
    using Mgr        = TypeState<ChunkT, T>;
    const auto& self = static_cast<const Mgr&>(*this);

    // std-alloc: allocator_data is NullValueAllocator (no per-thread array to build).
    if constexpr (build_config::threaded && build_config::use_fast_alloc)
    {
        // Built whole: an allocator is not movable.
        *ChunkT<T>::allocator_data = std::vector<TCTypeCAllocator<T>>(static_cast<std::size_t>(self.max_thr_));
    }
}

/**
 * @brief Set every rank's chunk allocator geometry.
 *
 * @param block_size Slab size in bytes (Runtime::block_size), divided by
 *        8 / sizeof(T) for element types narrower than 8 bytes, so that a slab
 *        holds about as many elements whatever the type, and floored at one page
 *        and at the type's largest buffer (value_slab_request).
 * @note Fast-alloc builds only. Sequential, from whichever thread registers the
 *       manager (a type is registered by its first array, from any context): an
 *       allocator is a slot indexed by rank, and init() only records the
 *       geometry; the slab is taken at the rank's first allocation.
 */
template <template <typename> typename ChunkT, typename T>
void TypeStateParallelImpl<ChunkT, T, true>::init_allocators([[maybe_unused]] int block_size) const
{
    // Guard the whole body: in a std build get_chunk_allocator() has no return
    // (it std::abort()s), so instantiating the call would fail return-type deduction.
    if constexpr (build_config::use_fast_alloc)
    {
        using Mgr         = TypeState<ChunkT, T>;
        const int max_thr = static_cast<const Mgr&>(*this).max_thr_;

        // Also recorded here: register_alloc_key() needs the slab budget, and an array may be
        // created before any runtime size is registered.
        Mgr::registered_block_size_ = block_size;

        // One slab rule for every allocator of T (value_slab.h).
        const auto slab_bytes = static_cast<uintptr_t>(
            value_slab_request<T>(block_size, ChunkT<T>::storage_units(shrink_array::const_buffer_size) * sizeof(T)));

        for (int thr_rank = 0; thr_rank < max_thr; ++thr_rank)
        {
            // -1 = never munmap a value slab: the op pool's fast_alloc::map_anonymous() could
            // reobtain its address and overwrite a live op (or vice versa).
            auto& allocator = ChunkT<T>::get_chunk_allocator(thr_rank);
            allocator.set_rank(thr_rank); // stamped into every slab as owner_rank
            allocator.init(ChunkT<T>::storage_units(shrink_array::alloc_chunk_count()), slab_bytes,
                           chunk_config::value_slab_reserve);
        }
    }
}

/**
 * @brief Initialise this type's single chunk allocator (serial build).
 * @param block_size Slab size in bytes (Runtime::block_size).
 * @note The threaded counterpart is init_allocators(), one allocator per rank.
 */
template <template <typename> typename ChunkT, typename T>
void TypeStateParallelImpl<ChunkT, T, false>::init_allocator(int block_size) const
{
    // std-alloc: allocator_data is NullValueAllocator, init()/set_arena() are no-ops.
    // -1 = never munmap a value slab, and the Value arena rather than the Op default, so a
    // value pool never shares slabs with the deferred-op pool (see register_chunk_size_serial
    // in chunk_base.h; this is the static / unregistered-size fallback allocator).
    ChunkT<T>::allocator_data->set_arena(fast_alloc::ArenaKind::value);
    ChunkT<T>::allocator_data->init(
        ChunkT<T>::storage_units(shrink_array::alloc_chunk_count()),
        static_cast<uintptr_t>(value_slab_request_serial(
            block_size, ChunkT<T>::storage_units(shrink_array::const_buffer_size) * sizeof(T))),
        chunk_config::value_slab_reserve);
}

/**
 * @brief Declare a runtime chunk geometry to this type's allocators.
 *
 * The fast allocator gets an allocator for that element count, and the manager
 * gets a per-size reuse free-list slot. The latter is why this is called even in
 * std-alloc builds.
 *
 * @param size       Chunk size, in elements, being registered.
 * @param block_size Slab size in bytes of that size's allocators.
 *
 * @warning An array built at a size never registered here reports that size
 *          from chunk_size() but draws its buffers from whatever pool WAS
 *          primed, so every read past that width returns another chunk's data
 *          -- silently. See dyn_geometry_validation, which guards exactly this.
 */
template <template <typename> typename ChunkT, typename T>
void TypeStateDynImpl<ChunkT, T, true>::register_chunk_size(unsigned int size, [[maybe_unused]] int block_size)
{
    using Mgr                   = TypeState<ChunkT, T>;
    const int this_thr          = static_cast<const Mgr&>(*this).max_thr_;
    Mgr::registered_block_size_ = block_size; // for register_alloc_key()

    if constexpr (build_config::use_fast_alloc)
    {
        if constexpr (build_config::threaded)
        {
            // Per-thread chunk allocators for `size`.
            ChunkT<T>::register_chunk_size(size, this_thr, block_size);
        }
        else
        {
            // The single per-size allocator; old and new sizes coexist in
            // allocator_pool_serial_ during rechunk_refill.
            ChunkT<T>::register_chunk_size_serial(size, block_size);
        }
    }
    // BOTH modes, BOTH alloc backends: the per-size reuse free-list needs a slot for `size`.
    // Without it the by-size lookup falls back to the legacy list (unsized in a serial build):
    // drain_reuse_list_for_size reads a garbage vector and buffers of different geometries get
    // mixed (overflow in init_block). this_thr is the thread capacity,
    // CHUNK_PMP_THREAD_CAPACITY (1 in a serial build).
    Mgr::register_free_list_size(size, this_thr);
}

// Teardown of the reuse lists, in four phases inside ONE parallel region
// (TypeStateRegistry::clear_reuse_list opens it, once for every type):
//
//   prepare  sequential, before the region: size the buckets.
//   screen   one bucket per call: move rank r's legacy list and its slot in
//            every per-size list into teardown_to_free_[r]. No shared state.
//   sort     one bucket per call: sort, drop the repeats WITHIN the bucket.
//   dedup    one address slice per call: walk every bucket's sub-range for
//            that slice and record the repeats ACROSS buckets.
//   free     one bucket per call: release everything not recorded as a repeat.
//
// Why the repeats matter: across a rechunk a buffer can be parked in BOTH the legacy list and a
// per-size list (clear_core() switches destination once a per-size list exists), and freeing it
// twice corrupts the heap. Sort and dedup catch every repeat before the first free, report it,
// and free it once. -DCHUNK_NO_FREE_GUARD skips both.
namespace internal
{
/// @brief Pointer order: std::less is the one comparison guaranteed total on pointers.
template <typename T>
struct PtrLess
{
    /// @brief Compare two pointers with std::less.
    /// @return true when @p lhs orders before @p rhs.
    static bool operator()(const T* lhs, const T* rhs) noexcept
    {
        return std::less<const T*>{}(lhs, rhs);
    }
};
} // namespace internal

/**
 * @brief Size the teardown buckets (sequential, before the region).
 * @return the number of buckets; the region strides its ranks over it.
 * @details One bucket per rank, and one for every slot either collection holds
 *          beyond max_thr, so a rank with no owner is screened too.
 * @post TypeState::teardown_to_free_ has that many empty buckets and
 *       teardown_repeats_ is empty.
 */
template <template <typename> typename ChunkT, typename T>
std::size_t TypeStateParallelImpl<ChunkT, T, true>::clear_reuse_list_prepare()
{
    using Mgr        = TypeState<ChunkT, T>;
    const auto& self = static_cast<const Mgr&>(*this);

    auto n = static_cast<std::size_t>(std::max(1, self.max_thr_));
    n      = std::max(n, Mgr::get_reuse_list().size());
    if constexpr (build_config::chunk_dynamic)
    {
        for (const auto& size_kv : *Mgr::reuse_lists_by_size_)
        {
            n = std::max(n, size_kv.second.size());
        }
    }

    for (const auto& key_kv : *Mgr::reuse_lists_keyed_)
    {
        n = std::max(n, key_kv.second.size());
    }
    Mgr::teardown_to_free_.assign(n, typename Mgr::ReuseList{});
    // One repeat list per address slice; the slices are the team, whose size is
    // only known inside the region: max_thr bounds it.
    Mgr::teardown_repeats_.assign(std::max(n, static_cast<std::size_t>(CHUNK_PMP_MAX_THREADS)),
                                  std::vector<internal::TeardownRepeat<T>>{});
    return n;
}

/**
 * @brief Screen ONE rank's reuse lists into its teardown bucket.
 *
 * @param bucket rank whose lists are drained; out of range is a no-op.
 *
 * @details Inside the region, one bucket per call, any thread. Touches only that
 *          rank's slot in each collection and that rank's bucket.
 *
 * @warning The default list and the per-size lists must BOTH be drained. The
 *          size-aware accessor returns only a per-size list and leaves the
 *          default one untouched, which leaks the buffers recovered through
 *          reclaim_value -- hence the raw `.list` access below. The per-size
 *          lists exist only in dynamic-geometry builds.
 * @note Only queues anything when NOT using the fast allocator: there the blocks
 *       belong to the arena. The lists are emptied either way.
 * @pre clear_reuse_list_prepare() has run.
 */
template <template <typename> typename ChunkT, typename T>
void TypeStateParallelImpl<ChunkT, T, true>::clear_reuse_list_screen(int bucket)
{
    using Mgr     = TypeState<ChunkT, T>;
    auto& to_free = Mgr::teardown_to_free_;

    if (bucket < 0 || static_cast<std::size_t>(bucket) >= to_free.size())
    {
        return;
    }
    const auto bucket_idx = static_cast<std::size_t>(bucket);
    auto&      out        = to_free[bucket_idx];
    // std-alloc (svalloc/malloc) owns each block: queued for the drain. The fast allocator's arena
    // reclaims in bulk: the block leaves the ledger here, or the exit report would list it as parked.
    const auto screen = [&](auto& list) // not [&out]: unused with the fast allocator (clang warns)
    {
        if constexpr (!build_config::use_fast_alloc)
        {
            out.insert(out.end(), list.begin(), list.end());
        }
        else
        {
            for ([[maybe_unused]] const T* block : list)
            {
                CHUNK_LEDGER_DISCARD(block, "clear_reuse_list.screen");
            }
        }
        list.clear();
    };

    // RAW default list container, NOT the size-aware overload. It may be smaller than max_thr
    // (see allocate_chunk_internal).
    if (auto& legacy = Mgr::get_reuse_list(); bucket_idx < legacy.size())
    {
        auto& lbf = legacy[bucket_idx].list;
        screen(lbf);
    }

    // Also the SIZED reuse free-lists (clear_core parks buffers here, keyed by
    // size_policy_.size()): drain_reuse_list_for_size runs only at a rechunk, so the final
    // geometry's buffers would leak otherwise.
    if constexpr (build_config::chunk_dynamic)
    {
        for (auto& size_kv : *Mgr::reuse_lists_by_size_)
        {
            if (bucket_idx >= size_kv.second.size())
            {
                continue;
            }
            auto& lst = size_kv.second[bucket_idx].list;
            screen(lst);
        }
    }
    // The keyed lists (per-array affinity) are screened the same way.
    for (auto& key_kv : *Mgr::reuse_lists_keyed_)
    {
        if (bucket_idx >= key_kv.second.size())
        {
            continue;
        }
        auto& lst = key_kv.second[bucket_idx].list;
        screen(lst);
    }
}

/**
 * @brief Sort ONE bucket and drop the repeats it holds by itself.
 * @param bucket bucket to sort; out of range is a no-op.
 * @details Inside the region, one bucket per call. A same-rank repeat (legacy
 *          and per-size list, the usual double-free shape) ends up adjacent after
 *          the sort and is erased. The bucket is left sorted, which the dedup
 *          phase relies on.
 * @pre clear_reuse_list_screen() has run for EVERY bucket (barrier).
 */
template <template <typename> typename ChunkT, typename T>
void TypeStateParallelImpl<ChunkT, T, true>::clear_reuse_list_sort([[maybe_unused]] int bucket)
{
    if constexpr (!build_config::free_guard)
    {
        return;
    }

    using Mgr     = TypeState<ChunkT, T>;
    auto& to_free = Mgr::teardown_to_free_;

    if (bucket < 0 || static_cast<std::size_t>(bucket) >= to_free.size())
    {
        return;
    }
    auto& blocks = to_free[static_cast<std::size_t>(bucket)];

    std::ranges::sort(blocks, internal::PtrLess<T>{});
    for (std::size_t i = 1; i < blocks.size(); ++i)
    {
        if (blocks[i] == blocks[i - 1])
        {
            CHUNK_CHECK_FAILED(pool, "double free: {} queued twice for free in bucket {} -- NOT freeing again",
                               static_cast<void*>(blocks[i]), bucket);
        }
    }
    blocks.erase(std::ranges::unique(blocks).begin(), blocks.end());
}

/**
 * @brief Find the repeats ACROSS buckets within ONE slice of the address space.
 *
 * @param slice   which slice this call handles, in [0, nslices)
 * @param nslices how many slices the address space is cut into (the team size)
 *
 * @details Inside the region, one slice per call. The bounds come from a regular
 *          sample of every (sorted) bucket, so slices hold about the same number
 *          of pointers; each call k-way merges the buckets' sub-ranges for its
 *          slice and records every pointer already produced by a lower bucket.
 *          The buckets are only read and the repeats go to
 *          teardown_repeats_[slice], so the slices are independent; the free
 *          phase applies them after the barrier.
 * @pre clear_reuse_list_sort() has run for EVERY bucket (barrier).
 */
template <template <typename> typename ChunkT, typename T>
void TypeStateParallelImpl<ChunkT, T, true>::clear_reuse_list_dedup([[maybe_unused]] int slice,
                                                                    [[maybe_unused]] int nslices)
{
    if constexpr (!build_config::free_guard)
    {
        return;
    }

    using Mgr           = TypeState<ChunkT, T>;
    const auto& to_free = Mgr::teardown_to_free_;
    const auto  less    = internal::PtrLess<T>{};

    if (slice < 0 || nslices <= 0 || slice >= nslices)
    {
        return;
    }
    if (static_cast<std::size_t>(slice) >= Mgr::teardown_repeats_.size())
    {
        // A team larger than max_thr: prepare() could not size for it.
        CHUNK_LOG(warn, pool, "teardown dedup: slice {} of {} has no repeat list, skipped", slice, nslices);
        return;
    }
    const std::size_t nfree = to_free.size();
    if (nfree < 2)
    {
        return; // a single bucket has no cross-bucket repeat, and sort already did it
    }

    // Slice bounds: nslices-1 samples per bucket, sorted, one splitter every
    // nslices-th sample. Every call computes the same splitters from the same
    // read-only input, which beats a single + barrier to share them.
    std::vector<T*> samples;
    samples.reserve(nfree * static_cast<std::size_t>(nslices));
    for (const auto& block : to_free)
    {
        for (int j = 1; j < nslices; ++j)
        {
            if (!block.empty())
            {
                samples.push_back(
                    block[block.size() * static_cast<std::size_t>(j) / static_cast<std::size_t>(nslices)]);
            }
        }
    }
    std::ranges::sort(samples, less);

    const auto splitter = [&](int split) -> T*
    {
        // Splitter s bounds slices s-1 | s; there are nslices-1 of them.
        const std::size_t idx = samples.size() * static_cast<std::size_t>(split) / static_cast<std::size_t>(nslices);
        return samples[idx];
    };
    const bool has_lo = slice > 0 && !samples.empty();
    const bool has_hi = slice + 1 < nslices && !samples.empty();
    T* const   lo     = has_lo ? splitter(slice) : nullptr;
    T* const   hi     = has_hi ? splitter(slice + 1) : nullptr;

    // Heads of the k-way merge: min-heap on (pointer, bucket), so that a pointer
    // present in two buckets comes out lower bucket first.
    struct Head
    {
        T*          p;
        std::size_t bucket;
        std::size_t pos;
        std::size_t end;
    };
    // after(a, b): a comes out of the heap after b. The heap algorithms build a
    // max-heap on their comparator: this "greater" makes it a min-heap.
    const auto after = [&](const Head& a, const Head& b)
    { return less(b.p, a.p) || (a.p == b.p && a.bucket > b.bucket); };

    std::vector<Head> heap;
    heap.reserve(nfree);
    for (std::size_t bi = 0; bi < nfree; ++bi)
    {
        const auto& blocks = to_free[bi];
        const auto  first  = has_lo ? std::ranges::lower_bound(blocks, lo, less) : blocks.begin();
        const auto  last   = has_hi ? std::lower_bound(first, blocks.end(), hi, less) : blocks.end();
        if (first != last)
        {
            heap.push_back(Head{*first, bi, static_cast<std::size_t>(first - blocks.begin()),
                                static_cast<std::size_t>(last - blocks.begin())});
        }
    }
    std::ranges::make_heap(heap, after);

    auto&       repeats     = Mgr::teardown_repeats_[static_cast<std::size_t>(slice)];
    const T*    prev        = nullptr;
    std::size_t prev_bucket = 0;
    bool        have        = false;
    while (!heap.empty())
    {
        std::ranges::pop_heap(heap, after);
        Head head = heap.back();
        heap.pop_back();

        if (have && head.p == prev)
        {
            // A repeat of the pointer from a lower bucket: skipped when ITS bucket is freed.
            CHUNK_CHECK_FAILED(pool, "double free: {} queued for free in buckets {} and {} -- NOT freeing again",
                               static_cast<void*>(head.p), prev_bucket, head.bucket);
            repeats.push_back(internal::TeardownRepeat<T>{head.bucket, head.p});
        }
        prev        = head.p;
        prev_bucket = head.bucket;
        have        = true;

        if (++head.pos < head.end)
        {
            head.p = to_free[head.bucket][head.pos];
            heap.push_back(head);
            std::ranges::push_heap(heap, after);
        }
    }
}

/**
 * @brief Free ONE bucket.
 *
 * @param bucket bucket to release; out of range is a no-op.
 *
 * @details Inside the region, one bucket per call, by the thread of that rank
 *          when the team is large enough: glibc gives each thread its own arena
 *          and a block is cheapest to release through the one it came from (64
 *          ranks releasing through a single arena contend on its lock).
 *
 *          Skips the pointers the dedup phase recorded against this bucket
 *          (none on a sane run, so the set is normally empty).
 * @pre clear_reuse_list_dedup() has run for EVERY slice (barrier).
 */
template <template <typename> typename ChunkT, typename T>
void TypeStateParallelImpl<ChunkT, T, true>::clear_reuse_list(int bucket)
{
    using Mgr     = TypeState<ChunkT, T>;
    auto& to_free = Mgr::teardown_to_free_;

    if (bucket < 0 || static_cast<std::size_t>(bucket) >= to_free.size())
    {
        return;
    }
    const auto bucket_idx = static_cast<std::size_t>(bucket);
    auto&      blocks     = to_free[bucket_idx];

    std::unordered_set<T*> skip;
    for (const auto& per_slice : Mgr::teardown_repeats_)
    {
        for (const auto& rep : per_slice)
        {
            if (rep.bucket == bucket_idx)
            {
                skip.insert(rep.ptr);
            }
        }
    }

    // Tell the ledger before each svfree, or the ledger report (ledger=info) fills with false positives.
    if (skip.empty())
    {
        for (const auto* elm : blocks)
        {
            CHUNK_LEDGER_DISCARD(elm, "clear_reuse_list.drain");
            fast_alloc::svfree(elm);
        }
    }
    else
    {
        for (auto* elm : blocks)
        {
            if (!skip.contains(elm))
            {
                CHUNK_LEDGER_DISCARD(elm, "clear_reuse_list.drain");
                fast_alloc::svfree(elm);
            }
        }
    }
    blocks.clear();
}

/**
 * @brief Destroy the per-thread free-list containers themselves (teardown).
 * @note Comes after clear_reuse_list(): drops the containers, not their contents.
 */
template <template <typename> typename ChunkT, typename T>
void TypeStateParallelImpl<ChunkT, T, true>::delete_list_block_chunk_free_itself()
{
    // Each rank's list gives its storage back; the container stays, so that an array
    // built afterwards still parks on it.
    for (auto& per_rank : TypeState<ChunkT, T>::reuse_list)
    {
        decltype(per_rank.list)().swap(per_rank.list);
    }
}

} // namespace shrink_array
