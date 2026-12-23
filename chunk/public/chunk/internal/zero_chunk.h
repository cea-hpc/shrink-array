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

#pragma once

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include <tuple>  // the candidate-list entries
#include <vector> // std::vector

#include "chunk/internal/chunk_base.h"          // ChunkBase
#include "chunk/config.h"                       // build_config::threaded, chunk_config
#include "chunk/internal/chunk_size_config.h"   // ChunkElems
#include "chunk/internal/chunk_size_policy.h"   // alloc_chunk_count
#include "chunk/internal/chunk_stats.h"         // inc_chunk_write (CHUNK_STATS)
#include "chunk/internal/conditional_counter.h" // ConditionalCounter
#include "chunk/internal/zero_proxy.h"          // Proxy<T>
#include "chunk/internal/immortal.h"            // Immortal / LazyImmortal: statics safe for global arrays
#include "chunk/internal/pool_release.h"        // release_chunk_pools, shutdown_runtime

namespace shrink_array
{
// Forward declaration: only named here, in contexts that depend on T. The
// definition (chunk/internal/compression_manager.h) comes with the _inline tails.
template <typename T, typename ChunkT>
struct CompressionManager;

template <template <typename> class ChunkT, typename T>
class TypeState;

/// @brief The per-type facade these verbs drive. Forward-declared: zero_chunk.h sits
///        in an include cycle (chunk_func.h -> zero_chunk.h -> zero_proxy.h ->
///        type_state.h). Only chunk_std.cpp needs the full type.
class TypeStateRegistry;

/**
 * @brief The chunk reuse pools' load-balancing and teardown surface, split on
 *        the thread model.
 *
 * @tparam Enabled build_config::threaded.
 * @tparam Registry    The TypeStateRegistry facade. LOAD-BEARING (as on
 *                 RuntimeParallelInterface, runtime.h): it keeps the bodies
 *                 TEMPLATES, so a build instantiates only its own, and the calls
 *                 DEPENDENT, so phase-1 lookup does not resolve them against the
 *                 concrete facade, where each build declares only its own verbs.
 *
 * @note EVERY verb exists in BOTH specialisations, so callers need no build
 *       guard; those with nothing to do in a model are no-ops.
 * @see release_chunk_pools(), the verb for "let go of the reuse pools" in any build.
 */
template <bool Enabled = build_config::threaded, typename Registry = TypeStateRegistry>
struct ChunkPoolParallelInterface; // primary left undefined: only the 2 specializations exist

/// @brief Threaded builds: the pools are per-rank.
template <typename Registry>
struct ChunkPoolParallelInterface<true, Registry>
{
    /// @return True as soon as the per-rank free lists are unbalanced enough to
    ///         be worth a pass.
    [[nodiscard]] static bool need_load_balance_reuse_list();
    /// @brief Redistribute the free blocks of every type across the ranks.
    static void load_balance_reuse_list();
    /// @brief Empty every type's per-rank free-block lists.
    static void clear_all_reuse_lists();
    /// @brief Give back the storage of the per-rank lists; they stay usable.
    static void delete_list_block_chunk_free_itself();
    /// @brief No-op: a threaded build releases through the per-rank pair above.
    static void delete_chunk_allocator() {}
    /// @copydoc shrink_array::release_chunk_pools
    static void release_chunk_pools();
};

/// @brief Serial builds: one allocator, no per-rank lists to balance or clear.
template <typename Registry>
struct ChunkPoolParallelInterface<false, Registry>
{
    /// @return Always false: there is a single free list, so nothing to balance.
    [[nodiscard]] static bool need_load_balance_reuse_list()
    {
        return false;
    }
    /// @brief No-op: see need_load_balance_reuse_list().
    static void load_balance_reuse_list() {}
    /// @brief No-op: a serial build keeps no per-rank free lists.
    static void clear_all_reuse_lists() {}
    /// @brief No-op: see clear_all_reuse_lists().
    static void delete_list_block_chunk_free_itself() {}
    /// @brief Delete this build's single chunk allocator.
    static void delete_chunk_allocator();
    /// @copydoc shrink_array::release_chunk_pools
    static void release_chunk_pools();
};

// Free functions over the policy above, defined (chunk_std.cpp) in EVERY build.
// delete_chunk_allocator, clear_all_reuse_lists and
// delete_list_block_chunk_free_itself are sequential points.
/// @brief ChunkPoolParallelInterface<>::delete_chunk_allocator() of this build.
extern void delete_chunk_allocator();
/// @brief ChunkPoolParallelInterface<>::clear_all_reuse_lists() of this build.
extern void clear_all_reuse_lists();
/// @brief ChunkPoolParallelInterface<>::load_balance_reuse_list() of this build.
extern void load_balance_reuse_list();
/// @brief ChunkPoolParallelInterface<>::delete_list_block_chunk_free_itself() of this build.
extern void delete_list_block_chunk_free_itself();
/// @brief ChunkPoolParallelInterface<>::need_load_balance_reuse_list() of this build.
/// @return Its result.
extern bool need_load_balance_reuse_list();

namespace zero
{

/**
 * @brief Per-chunk zero-counter, the serial path's compression trigger.
 *
 * @details zero compresses a chunk once ALL its elements are zero. The serial
 *          build keeps a running count of zero elements; the threaded build
 *          queues candidates and scans them in batches (ChunkFastCompPolicy).
 *
 * @tparam EnableCounter chunk_config::use_compression_with_counter; false makes
 *                       ConditionalCounter an empty type
 * @warning The count must track the buffer exactly (hence Chunk's copy
 *          constructor and assignment forward to this base explicitly): a
 *          desynchronised counter compresses a chunk that is not all-zero.
 */
template <bool EnableCounter>
class ChunkCounterPolicy
{
  public:
    /// @brief Record one more zero element.
    void inc_n_val_eq_zero() noexcept
    {
        ++n_val_eq_zero_;
    }

    /// @brief Record one fewer zero element.
    void dec_n_val_eq_zero() noexcept
    {
        --n_val_eq_zero_;
    }

    /// @brief Set the zero count outright.
    /// @param count new count
    void set_n_val_eq_zero(CounterValueT count) noexcept
    {
        n_val_eq_zero_ = count;
    }

    /// @brief Is every element of the chunk zero?
    /// @param size the chunk's element count
    /// @return true when the count has reached @p size -- the compression trigger
    [[nodiscard]] bool is_full_zero(unsigned int size = static_chunk_size) const noexcept
    {
        return static_cast<CounterValueT>(n_val_eq_zero_) == size;
    }

  private:
    // [[no_unique_address]]: an empty MEMBER still takes a byte, which grows the
    // chunk header from 16 to 24 bytes in threaded builds (counter off).
    [[no_unique_address]] ConditionalCounter<EnableCounter> n_val_eq_zero_;
};

/**
 * @brief Chunk's threaded-only surface: per-thread allocation, CAS and clearing.
 *
 * @details Serial builds have no thread ranks, CAS-stealing window or per-thread
 *          free-lists. Each mode declares its own clearing verb:
 *          compress_and_release(thr, n) here, compress_and_release() serially.
 *
 *          Sits between ChunkFastCompPolicy and ChunkBase in the inheritance chain.
 *
 * @tparam T       stored element type
 * @tparam Derived CRTP derived chunk type (Chunk<T>)
 * @tparam Enabled build_config::threaded
 */
template <typename T, typename Derived, bool Enabled = build_config::threaded>
class ChunkThreadPolicy : public ChunkBase<T, Derived>
{
  public:
    using Base      = ChunkBase<T, Derived>;
    using ChunkType = Derived;
    using Manager   = TypeState<Chunk, T>;

    using Base::init_block;
    using Base::is_first_value;
    using Base::values_;

    /**
     * @brief Materialise this chunk's storage from @p thr_rank's free-list.
     * @param thr_rank calling thread's rank, selecting its allocator pool
     */
    void create_value(this Derived& self, int thr_rank) noexcept;

    /// @brief Materialise storage for the calling thread.
    /// @details Delegates to the rank-aware overload using this thread's rank.
    void create_value(this Derived& self) noexcept
    {
        self.create_value(get_thr_rank_fast());
    }

    /// @brief Compress: release this chunk's buffer to @p thr_rank's reuse
    ///        list and count it as a compression (CHUNK_STATS).
    void compress_and_release(this Derived& self, int thr_rank, unsigned int n_elems);
    /// @brief Release this chunk's buffer to @p thr_rank's reuse list WITHOUT
    ///        counting a compression (re-chunk rebuild).
    /// @param thr_rank      rank whose reuse list receives the buffer
    /// @param n_elems       element count of this chunk (its array's geometry)
    /// @param count_release count it as a release (CHUNK_STATS `released`)
    void release_buffer(this Derived& self, int thr_rank, unsigned int n_elems, bool count_release = true);
    /// @brief CAS this chunk to first_value and hand its old buffer to
    ///        free_block_to_pool() (parked within the rank's budget, freed beyond).
    ///        Counts a compression (CHUNK_STATS).
    void compress_to_constant(this Derived& self, int thr_rank);

    /**
     * @brief Compress this chunk if all @p n_elems elements are zero.
     * @param thr_rank calling thread's rank
     * @param n_elems  THIS chunk's element count, from the candidate tuple: the
     *                 ambient size overflows a buffer of another geometry
     * @note The queue consumer's per-chunk step (Chunk::compress_queued).
     */
    void compress(this Derived& self, int thr_rank, unsigned int n_elems);

  private:
    /// @brief CAS this chunk's values pointer into place.
    /// @param values_loc buffer to publish
    /// @return true if this thread won the exchange
    bool compare_and_swap(this Derived& self, T* values_loc) noexcept
    {
        return self.Base::compare_and_swap1(values_loc);
    }

    /**
     * @brief Atomically mark this chunk constant and hand back its old buffer.
     * @return the previous values pointer, or nullptr if the chunk was already
     *         constant or another thread won the exchange
     * @note This is the CAS-steal that makes a compressor's window dangerous to
     *       concurrent writers -- see CompressionManager's hard_inflight_.
     */
    T* try_mark_const_and_get_old(this Derived& self);

    /**
     * @brief Zero-fill a buffer that allocate_chunk_internal has just created.
     * @param vals freshly allocated buffer of shrink_array::alloc_chunk_count() elements
     * @note Only the fresh-allocation branch needs it -- see create_value().
     */
    static void zero_fill_fresh(T* vals) noexcept;
};

/**
 * @brief Serial specialisation: one clearing verb, no thread rank.
 * @tparam T       stored element type
 * @tparam Derived CRTP derived chunk type (Chunk<T>)
 */
template <typename T, typename Derived>
class ChunkThreadPolicy<T, Derived, false> : public ChunkBase<T, Derived>
{
  public:
    using Base = ChunkBase<T, Derived>;
    using Base::values_;

    /// @brief Materialise this chunk's storage.
    /// @details Allocates directly: there is no per-thread free-list to consult.
    void create_value(this Derived& self) noexcept;

    /// @brief Compress: release this chunk's buffer and count it as a
    ///        compression (CHUNK_STATS).
    void compress_and_release(this Derived& self);
    /// @brief Release this chunk's buffer WITHOUT counting a compression
    ///        (teardown, counted as teardown_clear).
    /// @param count_release as in the threaded policy's release_buffer
    /// @pre The chunk is materialised: releasing an unwritten one would free the
    ///      shared zero sentinel as a buffer.
    void release_buffer(this Derived& self, bool count_release = true) pre(self.written());
};

/**
 * @brief Batched, queue-driven compression -- the threaded path's trigger.
 *
 * @details A write that leaves a chunk eligible queues it on the writer's
 *          per-thread candidate list; a later pass scans and compresses the
 *          batch, keeping full buffer scans off the write path.
 *
 * @tparam T       stored element type
 * @tparam Derived CRTP derived chunk type (Chunk<T>)
 * @tparam Enabled chunk_config::use_fast_block_compression; the false
 *                 specialisation below is all no-ops
 */
template <typename T, typename Derived, bool Enabled>
class ChunkFastCompPolicy : public ChunkThreadPolicy<T, Derived>
{
  public:
    // 4th element: the chunk's OWN geometry, captured by push_candidate. compress()
    // must scan that many elements, NOT alloc_chunk_count() (the consumer's size).
    using CandidateTuples = std::vector<std::tuple<Chunk<T>*, int, int, ChunkElems>>;

    using Manager = TypeState<Chunk, T>;
    using Base    = ChunkBase<T, Derived>;

    /**
     * @brief Compress every chunk @p thr has queued, in one batch.
     * @param thr   rank whose candidates are compressed
     * @param trigger_proxy proxy of the write driving the pass; may be null for a generic sweep
     */
    static void make_block_compression(int thr, const Proxy<T>* trigger_proxy);

    /**
     * @brief Is any thread holding chunks queued for compression?
     * @param max_thr number of threads whose candidate lists are scanned
     * @return true as soon as one non-empty list is found
     */
    static bool has_queued(int max_thr);

  private:
    constexpr static T zero{};

    /**
     * @brief Append this chunk to @p compressible_chunks if all @p n_elems elements are zero.
     * @param compressible_chunks  out: list of compressible chunks
     * @param chunk_index this chunk's index in its array
     * @param array_id   its array's array index
     * @param n_elems   THIS chunk's element count, never the ambient size (chunk_tuples.h)
     */
    void classify_candidate(this Derived&    self,
                            CandidateTuples& compressible_chunks,
                            int              chunk_index,
                            int              array_id,
                            unsigned int     n_elems);

    /**
     * @brief Scan @p thr's queued candidates and collect those now compressible.
     * @param thr      rank whose candidate list is scanned
     * @param compressible_chunks out: the chunks found compressible, with their geometry
     */
    static void classify_rank_candidates(int thr, CandidateTuples& compressible_chunks);
};

/**
 * @brief No-op specialisation: no candidate queue outside fast block compression.
 * @details Stubs, the call sites being shared with the enabled path.
 * @tparam T       stored element type
 * @tparam Derived CRTP derived chunk type (Chunk<T>)
 */
template <typename T, typename Derived>
class ChunkFastCompPolicy<T, Derived, false> : public ChunkThreadPolicy<T, Derived>
{
  public:
    // 4th element: the chunk's own geometry (see the enabled policy).
    using CandidateTuples = std::vector<std::tuple<Chunk<T>*, int, int, ChunkElems>>;

    /// @brief No block compression in this mode.
    static void make_block_compression(int /*thr*/, const Proxy<T>* /*trigger_proxy*/) {}

    /// No candidate lists exist in this mode, so there is never anything queued.
    static bool has_queued(int /*max_thr*/)
    {
        return false;
    }

  private:
    /// @brief No candidate list to fill in this mode.
    static void classify_rank_candidates(int /*thr*/, CandidateTuples& /*compressible_chunks*/) {}
    /// @copydoc classify_rank_candidates
    static void classify_candidate(CandidateTuples& /*compressible_chunks*/,
                                   int /*chunk_index*/,
                                   int /*array_id*/,
                                   unsigned int /*n_elems*/)
    {
    }
};
/**
 * @brief One chunk of a zero::Array: a block of chunk-size elements that collapses to zero.
 *
 * @details A chunk holds either a real buffer or, once every element is zero, the
 *          shared first_value constant: `values` doubles as the state flag.
 *
 *          Build-dependent parts are policies: ChunkCounterPolicy (eager
 *          zero-counter, serial), ChunkFastCompPolicy (candidate queue,
 *          threaded), ChunkThreadPolicy (allocation, CAS, clearing).
 *
 * @tparam T stored element type
 * @note The chunk does NOT know its element count: the geometry is in the owning
 *       array's size_policy_ and passed in by callers. The candidate lists carry
 *       it (chunk_tuples.h).
 */
template <typename T>
// no move operations on purpose -- a move falls back to
// the copy, which carries the per-chunk state the way the copy constructor documents.
// NOLINTNEXTLINE(cppcoreguidelines-special-member-functions)
class Chunk : private ChunkCounterPolicy<chunk_config::use_compression_with_counter>,
              public ChunkFastCompPolicy<T, Chunk<T>, chunk_config::use_fast_block_compression>
{
  public:
    friend class Proxy<T>;

    using Base      = ChunkBase<T, Chunk>;
    using ChunkType = Chunk;

    using CompressionManagerType = CompressionManager<T, ChunkType>;

    using Manager = TypeState<Chunk, T>;

    using FastCompPolicy = ChunkFastCompPolicy<T, Chunk<T>, chunk_config::use_fast_block_compression>;

    using Base::allocate_chunk_internal;
    using Base::first_value;

    using Base::first_value_buffer_;
    using Base::init_block;
    using Base::is_first_value;
    using Base::values_;
    using Base::values_load;
    using Base::values_store;

    using Base::free_values;

    // Statistics variant tag (CHUNK_STATS): 0 = chunk.
    static constexpr int stat_variant = 0;

    Chunk()  = default;
    ~Chunk() = default;

    /// @brief Copy the zero-counter base and the `values` pointer of @p other.
    ///
    /// The ChunkCounterPolicy base must be copied explicitly: otherwise it is
    /// DEFAULT-constructed, and manage_full_zero() later re-compresses a chunk that
    /// is not all-zero. ChunkBase's `values` pointer is copied by hand.
    Chunk(const Chunk& other);

    /// @brief Copy the zero-counter base and the `values` pointer of @p other unless it is this chunk.
    /// @return *this.
    Chunk& operator=(const Chunk<T>& other);

    /// @brief Point this chunk at the shared zero constant (compressed state).
    void init_values_const_val(this auto& self)
    {
        self.values_ = Base::first_value_ptr();
    }

    /// @brief Does this chunk hold a real buffer?
    /// @return false while it is compressed to first_value
    [[nodiscard]] bool written(this const auto& self) noexcept
    {
        return self.values_ != Base::first_value_ptr();
    }

    /// @brief Materialise storage if the chunk is still compressed.
    void alloc_chunk(this auto& self)
    {
        if (self.is_first_value())
        {
            self.create_value();
        }
    }

    /// @brief Materialise storage if still compressed, from @p thr_rank's pool.
    /// @param thr_rank calling thread's rank; ignored in serial builds
    void alloc_chunk(this auto& self, [[maybe_unused]] int thr_rank);

    /// @brief Get reference to the chunk manager (static access)
    static auto& get_manager() noexcept;

    /**
     * @brief Drain and compress every thread's candidate list.
     * @param apply true: compress the candidates found constant; false: walk
     *        the lists only (zero ignores it: its pass always compresses)
     */
    static void compress_queued(bool apply);

    /// @brief One rank's share of compress_queued(). Public for
    ///        TypeStateRegistry's single sweep region (TypeState::sweep_rank).
    /// @param thr rank whose candidate list to drain
    static void compress_sweep_rank(int thr);

  private:
    // compress(int thr_rank, unsigned n_elems) lives in ChunkThreadPolicy (needs a rank).
    constexpr static T zero{};

    /**
     * @brief Release this chunk's buffer and return to the compressed state.
     * @param thr_rank owning thread's rank; unused serially
     * @note The release counter differs by mode (pool vs free) -- see the
     *       definition's comment.
     */
    void block_clear(this auto& self, int thr_rank);

    static inline constinit internal::LazyImmortal<Manager> s_manager_;
};

} // namespace zero

} // namespace shrink_array

#include "chunk/internal/zero_chunk_inline.h" // the template bodies
