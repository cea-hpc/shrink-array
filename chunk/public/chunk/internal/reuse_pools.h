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
 * @file reuse_pools.h
 * @brief ReusePools: the buffer reuse pools of one (variant, element type),
 *        a base of TypeState.
 *
 * Its bodies are in reuse_pools_inline.h, which type_state.h includes once
 * TypeState is complete.
 */

#include <algorithm>     // std::max
#include <atomic>        // TeamDrainScratch's rank flags
#include <cstddef>       // std::size_t
#include <cstdint>       // pool keys (drain_reuse_list_for_size, keyed lists)
#include <map>           // std::map
#include <memory>        // std::unique_ptr (the same flags)
#include <mutex>         // std::mutex (the serial drain's scratch)
#include <unordered_map> // std::unordered_map
#include <vector>        // std::vector

#include "chunk/internal/zero_chunk_def.h"        // ChunkDef::min_parked_buffers
#include "chunk/internal/zero_any_chunk_def.h"    // zero_any::ChunkDef: the reuse budget constants
#include "chunk/internal/pmp_chunk.h"             // pmp::Team (drain_reuse_list_for_size_team)
#include "chunk/internal/parallel_storage_init.h" // MappedAllocator
#include "chunk/internal/immortal.h"              // Immortal / LazyImmortal: statics safe for global arrays

namespace shrink_array
{
namespace internal
{
/// @brief One repeat seen by the teardown dedup phase: skip @p ptr when freeing bucket @p bucket.
/// @see TypeStateParallelImpl::clear_reuse_list_dedup
template <typename T>
struct TeardownRepeat
{
    std::size_t bucket;
    T*          ptr;
};
} // namespace internal

/**
 * @brief The buffer reuse pools of one (variant, element type), shared by
 *        all its arrays: a base of TypeState, static state only.
 *
 * @details Chunk buffers released by a compression or a teardown are parked here,
 *          per rank, for the next materialisation. In dynamic builds they are
 *          keyed BY GEOMETRY (a buffer sized for one geometry must never be popped
 *          at another, see get_reuse_list_for_size()); arrays with their own slab
 *          affinity have their own lists (reuse_lists_keyed_). Members reached
 *          through TypeState only are protected.
 *
 * @tparam ChunkT chunk variant template (zero, zero_or_value or zero_any)
 * @tparam T      stored element type
 */
template <template <typename> class ChunkT, typename T>
class ReusePools
{
  public:
    /// @brief One rank's parked buffers of one geometry. Large ones are mapped: a list that has
    ///        held a whole array's buffers gives its room back (rehome_parked()).
    using ReuseList = std::vector<T*, MappedAllocator<T*>>;

  protected:
    struct alignas(128) PerThreadFreeList
    {
        ReuseList list;
    };

    /// @brief Per-key reuse budget (sequential: at array creation / rechunk),
    ///        floored at zero::ChunkDef::min_parked_buffers buffers.
    static void set_max_parked_buffers(unsigned int key, int budget)
    {
        if (key != 0)
        {
            (*max_parked_buffers_by_key_)[key] = std::max(budget, zero::ChunkDef::min_parked_buffers);
        }
    }

    /// @brief Buffers parked in one set of reuse lists, every rank.
    [[nodiscard]] static std::size_t parked_in(const std::vector<PerThreadFreeList>& per_thr) noexcept;

    /// @brief Are the reuse lists of (@p key, @p size) empty? True when there are none.
    [[nodiscard]] static bool keyed_lists_empty(unsigned int key, unsigned int size) noexcept;

    /// @brief Forget the reuse lists of (@p key, @p size), and the key's budget with its last
    ///        size. Sequential. @pre keyed_lists_empty(@p key, @p size)
    static void unregister_free_list_key(unsigned int key, unsigned int size);

    /// @brief Divisor of the proportional reuse budget: a rank parks up to
    ///        chunks / (this * threads) buffers
    ///        (zero_any::ChunkDef::factor_div_total_chunk_buffer_reuse).
    /// @details The chunks counted include compressed ones. Halved or doubled it
    ///          changed neither time nor memory.
    [[nodiscard]] static constexpr std::int64_t reuse_share_div() noexcept
    {
        return static_cast<std::int64_t>(zero_any::ChunkDef::factor_div_total_chunk_buffer_reuse);
    }

    /// @brief Size the legacy (unsized) reuse list to @p max_thr threads.
    static void resize_reuse_list(int max_thr)
    {
        reuse_list.resize(max_thr);
    }
    /**
     * @brief Ensure a per-thread reuse list exists for geometry @p size.
     * @param size    geometry to register
     * @param max_thr number of per-thread slots to create
     * @note Sequential: call before any parallel region parks buffers at @p size.
     * @note A no-op in static-geometry builds (see reuse_lists_by_size_).
     */
    static void register_free_list_size([[maybe_unused]] unsigned int size, [[maybe_unused]] int max_thr);

    /// @brief Create the per-rank reuse lists of (@p key, @p size) if they do
    ///        not exist yet; key 0 is the shared pool's (register_free_list_size()).
    /// @note Every build (static geometry has one size, but many keys).
    ///       Sequential: call at the array's creation, before any parallel
    ///       region parks a block of that array.
    static void register_free_list_key(unsigned int key, unsigned int size, int max_thr);

    /**
     * @brief Print what the reuse pools hold, broken down by geometry and
     *        affinity key (0: the shared lists).
     *
     * @details Where the bytes sit tells how a re-chunk left buffers behind:
     *          - under the LEGACY store: parked by a path that does not key on
     *            geometry, which drain_reuse_list_for_size() never reaches;
     *          - on the OLD size: the drain did not run, or used the wrong key;
     *          - across every size: the drain frees only part of what it should
     *            (e.g. one rank out of max_thr).
     *
     * @param label prefix for the printed lines
     */
    static void print_reuse_pool_breakdown(const char* label) noexcept;

    /**
     * @brief Bytes parked in this type's reuse pools, every rank, geometry and
     *        key included (printed with CHUNK_STATS).
     * @details Live memory no other CHUNK_STATS counter reports. Old-geometry buffers
     *          left here are the usual gap between a re-chunked array and a new one.
     */
    [[nodiscard]] static std::size_t reuse_pool_bytes() noexcept;

    /**
     * @brief Return the reuse pools' excess to the allocator, keeping a margin.
     *
     * @details The pools never shrink on their own. @p keep_per_thread is a cap per
     *          thread AND per geometry: nothing is pre-allocated.
     *
     *          Fast allocator: the parked buffers go back to their slabs
     *          (release_parked_buffers()), then empty slabs are given back to the
     *          system (sweep_empty_slabs()). A no-op inside a parallel region: the
     *          slab chains are touched with no lock.
     *
     * @param keep_per_thread buffers to keep in each (geometry, rank) list
     * @return bytes returned to the allocator
     *
     * @warning Timing is the caller's: trimming too eagerly makes the next
     *          materialisation re-allocate. The natural point is after a
     *          compression pass.
     */
    static std::size_t trim_reuse_pools(std::size_t keep_per_thread) noexcept;

    /**
     * @brief Call @p func(size, lists) for every reuse-list set of this type
     *        whose geometry is known: the legacy lists in a static build (every
     *        buffer has the static size), the per-size lists in a dynamic one,
     *        and the keyed lists. The legacy lists of a dynamic build mix
     *        geometries and are skipped.
     */
    template <typename F>
    static void for_each_sized_reuse_set(F&& func);

    /**
     * @brief Fast allocator: give each rank's parked buffers past the first
     *        @p keep_per_thread back to the slab they came from.
     * @details Each buffer goes to the allocator instance its slab names (owner),
     *          whatever rank parked it; a buffer no slab claims stays parked. Serial,
     *          outside any parallel region: the chains are modified with no lock.
     * @return The bytes given back.
     */
    static std::size_t release_parked_buffers([[maybe_unused]] std::size_t keep_per_thread) noexcept;

    /**
     * @brief Fast allocator: give back to the system (madvise) the slabs of
     *        this type that hold no block -- every rank, the shared pool
     *        (key 0) and every keyed set, at every registered geometry, into
     *        ONE sweep.
     * @details A slab is only given back by a sweep. Serial, at a quiescent point (an
     *          empty slab must BE empty, fast_alloc::EmptySlabSweep). A no-op inside a
     *          parallel region, and in a serial build.
     * @return Number of slabs handed to the sweep.
     */
    static std::size_t sweep_empty_slabs() noexcept;

  public:
    /**
     * @brief Put the parked buffers back where their next allocation looks for them.
     * @details A rank pops its own list only: buffers piled up on one rank's list (an array
     *          destroyed under `omp single`) are never reused by the others, which allocate anew.
     *          Fast allocator: a buffer goes to the list of the rank that owns its slab; one of an
     *          array with its own allocator set, found on the shared list, goes back to its slab,
     *          as no array would pop it there. std-alloc: nobody owns a buffer, what a list
     *          holds over the mean goes to those under it.
     * @pre Sequential point: no thread allocates, writes or destroys.
     */
    static void rehome_parked() noexcept;

    /**
     * @brief rehome_parked() after a team has released an array or a part of one, outside any
     *        region: a program that opens no phase has no phase end to do it.
     * @details Written by one thread and released by a team, its buffers pile up on the lists of
     *          ranks that take none: a loop of such arrays grew at every round. Only once more
     *          than a quarter of the buffers parked are misplaced: it looks at them all, and many
     *          arrays released in a row must not each pay for the whole pool.
     * @pre Sequential point, as rehome_parked().
     */
    static void rehome_after_release() noexcept;

    /// @brief Count @p blocks more buffers parked away from their owner's list, and ask for a
    ///        rehome_parked() at the next phase end once there are more than the reuse budget.
    static void note_misplaced(std::int64_t blocks) noexcept;

  protected:
    /// @brief Map key of reuse_lists_keyed_: (@p key << 32) | @p size.
    static constexpr std::uint64_t keyed_index(unsigned int key, unsigned int size) noexcept
    {
        return (static_cast<std::uint64_t>(key) << 32U) | size;
    }

    /// Buffers parked away from their owner's list since the last rehome_parked().
    static inline constinit std::atomic<std::int64_t> misplaced_{0};

    // Atomic: set on the cold path (under its lock), read when a buffer is parked.
    static inline constinit std::atomic<int> max_parked_buffers{0};
    static inline constinit internal::LazyImmortal<std::unordered_map<unsigned int, int>>
        max_parked_buffers_by_key_; ///< see get_max_parked_buffers(key)

    static inline constinit internal::Immortal<std::vector<PerThreadFreeList>> reuse_lists_storage_{};
    static std::vector<PerThreadFreeList>& reuse_list; // defined below the class (nvc++)
    // A free-list per (size, thread): a reused block must match the active chunk size.
    // Written only at register_chunk_size (sequential). Declared in EVERY build (empty
    // in static ones): `if constexpr` still looks the names up.
    static inline constinit internal::LazyImmortal<std::map<unsigned int, std::vector<PerThreadFreeList>>>
        reuse_lists_by_size_;
    /// @brief Reuse lists of the arrays with their own slab affinity, per (affinity
    ///        key, size), key != 0. Invariant: list (thr, K, size) only holds blocks
    ///        of K's slabs (a foreign-rank block parks under ITS slab->owner_key), so
    ///        nothing is filtered at pop.
    static inline constinit internal::LazyImmortal<std::map<std::uint64_t, std::vector<PerThreadFreeList>>>
        reuse_lists_keyed_;

    /**
     * @brief Teardown hand-off buffer: pointers cleared for release, by rank.
     *
     * @details STATIC on purpose: the teardown phases run on different threads of one
     *          region. Live during teardown only.
     */
    static inline constinit internal::Immortal<std::vector<ReuseList>> teardown_to_free_storage_{};
    static std::vector<ReuseList>& teardown_to_free_; // defined below the class (nvc++)

    /**
     * @brief Cross-bucket repeats found by clear_reuse_list_dedup(), one
     *        list per address slice.
     * @details Written by the dedup phase (one list per slice), read by the free
     *          phase after the barrier. Normally empty.
     */
    static inline constinit internal::Immortal<std::vector<std::vector<internal::TeardownRepeat<T>>>>
                                                                  teardown_repeats_storage_{};
    static std::vector<std::vector<internal::TeardownRepeat<T>>>& teardown_repeats_; // defined below the class (nvc++)

  public:
    /// @brief Buffers parked for reuse, every rank, geometry and key.
    [[nodiscard]] static std::size_t reuse_pool_blocks() noexcept;

    /// @brief Dynamic builds: buffers parked for reuse at geometry @p size, every rank and
    ///        key (not the legacy list, which is not keyed by geometry). 0 in a static build.
    [[nodiscard]] static std::size_t reuse_pool_blocks_at([[maybe_unused]] unsigned int size) noexcept;

    /// @brief How many (affinity key, size) sets of reuse lists exist: those of the arrays
    ///        alive with their own allocator set, plus the sets that could not be retired yet.
    [[nodiscard]] static std::size_t keyed_set_count() noexcept
    {
        return reuse_lists_keyed_->size();
    }
    /// @brief Reuse budget of the list (thr, key): the array's own share per rank,
    ///        set by set_max_parked_buffers(key, ...); key 0 and unknown keys get
    ///        the global budget.
    [[nodiscard]] static int get_max_parked_buffers(unsigned int key) noexcept;

    /**
     * @brief Resolve the reuse list of (@p thr_rank, @p key) at the ambient
     *        geometry ONCE, or report that no slot exists.
     *
     * @details Hot-path form of get_reuse_list(), with one map lookup, that tells a slot
     *          never sized apart. Resolution order:
     *          - keyed list (key != 0, registered, thr_rank in range);
     *          - per-size list (dynamic builds, registered, thr_rank in range);
     *          - legacy store (thr_rank in range);
     *          - otherwise nullptr (slot never sized).
     *
     * @param thr_rank owning thread's rank
     * @param key      affinity key (0 = the rank's shared pool)
     * @return the list, or nullptr when no slot exists for @p thr_rank
     * @note The pointer is valid until the next registration, resize or
     *       teardown of the reuse stores -- use it immediately, never cache it.
     */
    [[nodiscard]] static ReuseList* find_reuse_list(int thr_rank, unsigned int key) noexcept;

    /// @brief Reuse list of (thr_rank, key) at the ambient geometry. Key 0 is
    ///        get_reuse_list(thr_rank); an unregistered key falls back
    ///        to the shared pool rather than indexing blindly.
    static ReuseList& get_reuse_list(int thr_rank, unsigned int key) noexcept;
    /// @brief The whole legacy (unsized) per-thread reuse list container.
    static std::vector<PerThreadFreeList>& get_reuse_list() noexcept
    {
        return reuse_list;
    }

    /**
     * @brief Reuse list for @p thr_rank at the AMBIENT geometry.
     * @param thr_rank owning thread's rank
     * @return the per-thread reuse list for thread_chunk_size()
     * @warning Correct only when the ambient size is the buffer's own geometry.
     *          At teardown or recycle, use get_reuse_list_for_size().
     */
    static ReuseList& get_reuse_list(int thr_rank) noexcept;

    /// @brief How many ranks get_reuse_list(int) can address at the ambient
    ///        geometry: its per-size lists when that size has them, the legacy
    ///        store otherwise (which a variant that never parks there leaves
    ///        empty). A rank at or past it must not be passed.
    [[nodiscard]] static int reuse_list_ranks() noexcept;

    /**
     * @brief Reuse list for an EXPLICIT geometry, ignoring the ambient size.
     *
     * @details A buffer must be parked in, and popped from, the list for ITS OWN
     *          geometry, or init_block()'s memset would overrun it.
     *
     * @param thr_rank owning thread's rank
     * @param sz       the buffer's real geometry
     * @return the per-thread reuse list for @p sz (the legacy single list in
     *         single-size builds, or when @p sz was never registered)
     * @note Callers that know the buffer's real geometry -- teardown, recycle --
     *       must use this rather than get_reuse_list().
     */
    static ReuseList& get_reuse_list_for_size([[maybe_unused]] int thr_rank, [[maybe_unused]] unsigned int sz);
    /// @brief The list of allocator set @p key at geometry @p sz: where find_reuse_list()
    ///        looks for an array that owns that set. Key 0, or a set not registered:
    ///        get_reuse_list_for_size(thr_rank, sz).
    static ReuseList& get_reuse_list_for_size(int thr_rank, unsigned int sz, unsigned int key);

    /**
     * @brief Empty the per-size and the keyed reuse lists of @p size, across all
     *        threads (dynamic builds; a no-op otherwise).
     *
     * @details Called by rechunk_to() (all variants) for the new size before allocating
     *          at it and for the old size at the end, and by the destruction of an array
     *          with its own allocator set. Std-alloc: each buffer is svfree'd (parked in the
     *          ledger, hence DISCARD). Fast-alloc: each is returned to its OWNING
     *          rank's slab (free_elem_pow2() is only safe on an owned block);
     *          blocks with no known owner stay parked.
     *
     * @param size geometry whose reuse lists are drained
     * @warning The legacy list is not drained. Do not fall back to it: a serial
     *          build never sizes it (out of bounds).
     *          Teardown drains it in clear_reuse_list().
     */
    static void drain_reuse_list_for_size([[maybe_unused]] unsigned int size) noexcept;

    /// @brief Owner buckets of a drain: [sorting rank][owning rank].
    using DrainBuckets = std::vector<std::vector<std::vector<T*>>>;

    /**
     * @brief Drain pass 1 for one rank: sort rank @p rank's parked blocks into
     *        row @p rank of @p bucket by owning rank; blocks no slab claims stay
     *        parked. Touches rank @p rank's list and row only.
     * @param per_thr the per-rank lists of parked blocks; rank @p rank's is
     *        sorted, and keeps only the blocks no slab claims.
     * @param n_thr number of per-rank lists: owning ranks outside [0, n_thr) are not
     *        sorted.
     * @param rank the sorting rank; out of [0, @p n_thr) does nothing.
     * @param geometry the allocator whose slab_of() finds each block's slab
     *        and owner.
     * @param bucket the drain's [sorting rank][owning rank] buckets.
     * @param col_dirty when given (the team drain), flag o is raised for every
     *        owning rank o that receives a block: column o needs a free pass.
     */
    template <typename Alloc>
    static void drain_sort_rank(std::vector<PerThreadFreeList>& per_thr,
                                int                             n_thr,
                                int                             rank,
                                Alloc*                          geometry,
                                DrainBuckets&                   bucket,
                                std::atomic<unsigned char>*     col_dirty = nullptr) noexcept;

    /**
     * @brief Drain pass 2 for one rank: free column @p rank of @p bucket into
     *        rank @p rank's own allocator instances -- the only mutation of a
     *        slab chain, by one thread per column (that rank, or the one thread
     *        that serves the ranks no team member holds).
     * @param n_thr number of per-rank lists: the rows of @p bucket read.
     * @param rank the owning rank, whose column is freed; out of [0, @p n_thr)
     *        does nothing.
     * @param geometry the allocator whose slab_of() finds each block's slab;
     *        the block is freed into the instance that slab names as owner.
     * @param bucket the drain's [sorting rank][owning rank] buckets, filled by
     *        drain_sort_rank().
     * @param release_cells give the cells' capacity back (a one-off drain) or
     *        keep it (drain_reuse_list_for_size_team(), reused per slice).
     */
    template <typename Alloc>
    static void
    drain_free_rank(int n_thr, int rank, Alloc* geometry, DrainBuckets& bucket, bool release_cells) noexcept;

    /// @brief The serial drain's owner buckets, kept from one call to the
    ///        next with their capacity, as the team drain keeps its own.
    /// @details Built per call they cost, at 256 threads, hundreds of thousands of
    ///          page faults (the header array is above glibc's mmap threshold). A
    ///          caller that finds it taken builds its own.
    struct SerialDrainScratch
    {
        std::mutex   mtx;
        DrainBuckets bucket;
    };
    static inline constinit internal::Immortal<SerialDrainScratch> serial_drain_storage_{};

    /// @brief What drain_reuse_list_for_size_team() keeps from one slice
    ///        boundary to the next: the owner buckets (grown once, then reused
    ///        with their capacity) and the list sets found for the size.
    struct TeamDrainScratch
    {
        DrainBuckets                                 bucket;
        std::vector<std::vector<PerThreadFreeList>*> sets;
        void*                                        geometry = nullptr;
        /// Per rank: held = a team member is this rank (it sorts and frees its own row and
        /// column); dirty = column r got blocks in the current set. The single-thread tails
        /// visit only unheld, dirty ranks: the matrix is capacity x capacity.
        std::unique_ptr<std::atomic<unsigned char>[]> held;
        std::unique_ptr<std::atomic<unsigned char>[]> dirty;
        std::size_t                                   n_flags = 0;
    };

    /**
     * @brief drain_reuse_list_for_size() run by the WHOLE @p team: every thread
     *        of the team must call it, at the same point (it shares work and
     *        meets barriers on @p team).
     *
     * @details Same owner-routed drain as the serial one, inside the caller's region
     *          and with the bucket matrix allocated once per re-chunk. Used at the
     *          refill's slice boundaries (rechunk_refill()). Ranks no team member
     *          holds are swept by one thread.
     * @pre A quiescent point for the lists of @p size: no thread parks into
     *      them or pops from them meanwhile (the refill's slice barrier).
     *      Fast-alloc threaded dynamic builds; a no-op otherwise.
     * @param team the team running the drain (the refill's)
     * @param size the geometry whose reuse lists are drained
     * @param scratch    scratch kept across calls (the bucket matrix, the flags)
     */
    static void drain_reuse_list_for_size_team([[maybe_unused]] pmp::Team&        team,
                                               [[maybe_unused]] unsigned int      size,
                                               [[maybe_unused]] TeamDrainScratch& scratch) noexcept;
};

// The references, out of the class for nvc++ (chunk/internal/immortal.h).
template <template <typename> class ChunkT, typename T>
std::vector<typename ReusePools<ChunkT, T>::PerThreadFreeList>& ReusePools<ChunkT, T>::reuse_list =
    ReusePools<ChunkT, T>::reuse_lists_storage_.value;
template <template <typename> class ChunkT, typename T>
std::vector<typename ReusePools<ChunkT, T>::ReuseList>& ReusePools<ChunkT, T>::teardown_to_free_ =
    ReusePools<ChunkT, T>::teardown_to_free_storage_.value;
template <template <typename> class ChunkT, typename T>
std::vector<std::vector<internal::TeardownRepeat<T>>>& ReusePools<ChunkT, T>::teardown_repeats_ =
    ReusePools<ChunkT, T>::teardown_repeats_storage_.value;

} // namespace shrink_array
