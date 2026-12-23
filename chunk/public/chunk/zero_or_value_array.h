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

#include <iostream>         // for cout, ostream
#include <initializer_list> // the {a, b, c} constructor
#include <iterator>         // std::forward_iterator, std::distance -- the (first, last) constructor

#include "chunk/bit.h"                                   // is_bool_like_v: bool and Bit share the bool path
#include "chunk/internal/second_value_info.h"            // SecondValueInfo (ArrayInfo)
#include "chunk/internal/second_value_array_base.h"      // for SecondValueArrayBase
#include "chunk/internal/zero_or_value_array_parallel.h" // zero_or_value::FastBlockSupport; ParallelSupport through it
#include "chunk/internal/zero_or_value_array_rechunk_hooks.h" // zero_or_value::RechunkHooks — CHUNK_DYNAMIC-only mixin
#include "chunk/internal/array_chunk_base.h"                  // for ArrayChunkBase
#include "chunk/internal/concept_array_chunk_element.h"       // for ArrayChunkElement
#include "chunk/config.h"                                     // for use_fast_block_compression, threaded
#include "chunk/internal/write_compress_sync_policy.h"        // for WriteCompressSyncPolicy
#include "chunk/internal/pmp_chunk.h"                         // CHUNK_PMP_THREAD_CAPACITY, pmp::Team
#include "chunk/internal/zero_or_value_chunk.h"               // zero_or_value::Chunk<T>
#include "chunk/internal/zero_or_value_proxy.h"               // zero_or_value::Proxy<T> and its registry

namespace shrink_array
{

template <template <typename> typename ChunkT, typename T>
class TypeState;

namespace internal
{
struct RangeOpsAccess; // range_ops.h: reads registry_mirror() (second_value_info)
} // namespace internal

namespace zero_or_value
{

/**
 * @brief Chunked array compressing on two constants: first_value and one array-wide second value.
 *
 * @details Unlike zero_any::Array, the second value is not per chunk: cheaper metadata,
 *          useful when one non-zero constant dominates. It lives in the shared registry
 *          zero_or_value::Proxy<T>::array_registry, keyed by the array's ADDRESS, with the
 *          array_id: hence the destructor's erase and rechunk_to()'s six hooks (zero_any
 *          has three).
 *
 *          Booleans, two containers chosen by type (docs/variants.md, section 2):
 *            - Array<bool>: one byte per element, a plain byte store per write;
 *            - Array<Bit>, spelled BitArray<> (chunk/bit_array.h): one bit per element,
 *              as std::vector<bool>, with an atomic read-modify-write of a 64-bit word
 *              per write, so two threads may write neighbouring elements.
 *          Both compress all-false chunks to first_value and all-true chunks to the
 *          second value, `true` by construction (no set_second_value()).
 *          examples/bool_arrays uses both.
 * @tparam T        stored element type
 * @tparam IntType index type used for sizes and element positions
 */
template <ArrayChunkElement T, typename IntType>
class Array : public SecondValueArrayBase<Array<T, IntType>>,
              public ParallelSupport<Array<T, IntType>>,
              public FastBlockSupport<Array<T, IntType>>,
              public RechunkHooks<Array<T, IntType>>
{
  public:
    using SecondValueBase =
        SecondValueArrayBase<Array>;            ///< Second-value common base (dirty bitset, second-value plumbing).
    using Base       = ArrayChunkBase<Array>;   ///< Base shared by every variant.
    using FastBlock2 = FastBlockSupport<Array>; ///< Fast-block compression pass.
    using Hooks2     = RechunkHooks<Array>;     ///< Re-chunk hooks (dynamic geometry).

    friend SecondValueBase;          ///< The CRTP base reaches this class's private members.
    friend ArrayChunkBase<Array>;    ///< For swap_identity().
    friend internal::RangeOpsAccess; ///< range_ops.h reads registry_mirror(): no registry lock per chunk.

    // RechunkHooks::rechunk_reown_after_swap copies the private second_index_.
    template <typename, bool>
    friend class shrink_array::zero_or_value::RechunkHooks;

    // Re-declared: the mixins declare them too, so `Arr::ChunkType` would be ambiguous.
    using Traits      = SecondValueBase::Traits;      ///< ArrayChunkTraits<Array>.
    using ChunkType   = SecondValueBase::ChunkType;   ///< Chunk<T>, the chunk type held in chunk_list_.
    using ManagerType = SecondValueBase::ManagerType; ///< TypeState<Chunk, T>, the per-type manager.
    using ProxyType   = SecondValueBase::ProxyType;   ///< Proxy<T>, the write proxy of the non-const accessors.
    using value_type  = T;                            ///< Stored element type.

    using SecondValueBase::chunk_list_;

    using Base::size_policy_;
    using SecondValueBase::chunk_count_;
    using SecondValueBase::m_size_;
    using SecondValueBase::resize; // resize(sz, val), ArrayChunkBase's

    /// Registry entry of an array: (second value, its index in the shared value table, array_id).
    using ArrayInfo = SecondValueInfo<T>;

    using Manager = TypeState<Chunk, T>; ///< Same type as ManagerType.

    // Required: ArrayChunkBase re-exports RechunkSupport's hook defaults under these
    // names, so a hook call through self() would be ambiguous.
    using FastBlock2::make_block_compression;

    using Hooks2::rechunk_capture_state;
    using Hooks2::rechunk_drain_reuse_list;
    using Hooks2::rechunk_drop_candidates;
    using Hooks2::rechunk_reown_after_swap;
    using Hooks2::rechunk_seed_fresh;
    using Hooks2::rechunk_swap_identity;

    static constexpr bool is_not_bool = !is_bool_like_v<T>; ///< T is neither bool nor Bit: it has a second value.

    /**
     * @brief Build an array of @p sz elements.
     * @param sz initial element count; 0 by default, as std::vector (a push_back() on a
     *           fresh array yields one element)
     * @note May run inside a parallel region, for a work array of the calling thread:
     *       construction and destruction take the cold-path lock (internal/cold_path_lock.h).
     */
    explicit Array(IntType sz = 0)
    {
        if constexpr (build_config::threaded)
        {
            WriteCompressSyncPolicy<Proxy<T>>::ensure_initialized();
        }

        create(sz);
    }

    // ── The copy family: deep, element by element ────────────────────────────
    //
    // The source's second value is declared first, so its runs stay compressible.
    /// @brief Deep copy: @p from's second value, then from.size() elements read from @p from. Sequential context.
    /// @param from Source array.
    Array(const Array& from) : Array(from.size())
    {
        copy_second_value_from(from);
        this->copy_from(from);
    }

    /**
     * @brief Move-construct: takes @p other's chunks, geometry and identity, as swap();
     *        @p other is left empty and valid.
     * @details O(1). Must stay user-declared, or a move would copy. Sequential context.
     * @note noexcept, so std::vector moves arrays on reallocation. Only memory
     *       exhaustion or a corrupt registry can fail here: std::terminate.
     */
    Array(Array&& other) noexcept : Array(0)
    {
        this->swap_storage_and_identity(other);
    }

    /// @brief Build an array of std::distance(@p first, @p last) elements and assign them from the range.
    /// @param first Start of the source range.
    /// @param last End of the source range.
    template <std::forward_iterator It>
    Array(It first, It last) : Array(static_cast<IntType>(std::distance(first, last)))
    {
        this->assign(first, last);
    }

    /// @brief Build an array holding the elements of @p il.
    /// @details Not explicit, as std::vector's.
    /// @param il Source values.
    Array(std::initializer_list<T> il) : Array(il.begin(), il.end()) {}

    /**
     * @brief Release the array's storage, then drop its registry entry (array_registry).
     *
     * @details clear() first: it still needs get_array_id(registry_key()) and a
     *          valid array_info pointer.
     *
     * @warning The erase (retire_identity()) is not optional: a later array at this
     *          address (common, e.g. rechunk_to()'s @c tmp) would inherit our array_id
     *          and second value. array_info_map_ is left alone: its records belong to the
     *          second values, which other arrays may declare.
     */
    ~Array();

    /**
     * @brief Move-assign: releases this array's contents (clear()), then takes @p other's
     *        chunks, geometry and identity, as swap(); @p other is left empty and valid.
     * @details The moved chunks keep their metadata rows (array_id). Sequential context.
     * @note noexcept, as the move constructor: a failure here terminates.
     */
    Array& operator=(Array&& other) noexcept;

    /// @brief Deep copy-assignment (see the copy constructor). Self-assignment
    ///        is a no-op.
    Array& operator=(const Array& from);

    /**
     * @brief Set the array-wide second constant.
     * @details Registers @p sec_value in the shared second_value registry, reusing an
     *          identical value's index and block (one block covers every geometry).
     *
     *          If the array already has a second value, the chunks compressed to it are
     *          materialised first, holding the old value. They fold again once written and
     *          queued, to the constants the array has then. A sequential point.
     * @param sec_value value chunks may now compress to
     * @param message   log the warnings: useless for bool, T{} ignored on an array without
     *                  a second value
     * @throws std::bad_alloc the array then keeps its elements and its old second value, and
     *         the same call can be made again.
     * @warning second_value blocks never move and are never released: a live chunk
     *          of another array may hold the address as its `values`. One block
     *          per distinct value declared, plus a candidate list per thread.
     */
    void set_second_value(T sec_value, bool message = true);
    /**
     * @brief The array-wide second constant, read from the shared registry.
     * @return the registered second value; always true for bool
     */
    [[nodiscard]] T second_value() const noexcept;

    /// @brief Full registry tuple for this array: second value, its index, array_id.
    [[nodiscard]] ArrayInfo get_info_second_value() const noexcept
    {
        return Proxy<T>::array_registry->get_info_second_value(this->registry_key());
    }

    /// @brief Index of this array's second value in the shared value table.
    /// @warning Aborts for bool, which registers no second value.
    [[nodiscard]] int get_idx_second_value() const noexcept;

    /**
     * @brief Has the chunk holding element @p index been materialised?
     * @param index element index
     * @return false while that chunk is still compressed to a constant
     */
    [[nodiscard]] bool written(IntType index) const
    {
        return chunk_written(this->chunk_index_of(index));
    }

    /**
     * @brief Is chunk @p chunk_index materialised?
     * @param chunk_index CHUNK index (not an element index -- see written(IndexType))
     * @return false while that chunk is compressed to either constant
     * @note zero_or_value::Chunk::written() needs the array's second-value index: see
     *       has_chunk_written_v (array_chunk_base.h).
     */
    [[nodiscard]] bool chunk_written(int chunk_index) const;

    /**
     * @brief Resize the array, preserving the elements that still fit.
     * @details Drains the compression candidates and deferred ops first: both
     *          hold `&chunk_list_[j]` pointers a reallocation would dangle.
     * @param newsz new element count
     * @note A sequential point. Inside a parallel region: by the thread that owns the
     *       array, or on a shared array from one thread while the team waits
     *       (`omp single`). Only this array's candidates are drained
     *       (drain_own_candidates()).
     * @note Shrinking releases the dropped chunks' buffers (release_chunk_range());
     *       chunk_list_ keeps its capacity.
     */
    void resize(const IntType newsz) post(this->size() == newsz);

  private:
    /// @brief Release the buffers of chunks [@p first, @p last) (a shrinking resize()),
    ///        as clear_core(): freed in serial builds; in threaded ones parked in this
    ///        geometry's reuse list, the chunk set to first_value. Sequential point; the
    ///        candidate lists must hold none of them.
    void release_chunk_range(int first, int last);

  public:
    /**
     * @brief Release all storage and report end-of-life statistics.
     * @details invalidate_proxies(), then clear_core() (which prints the compression stats
     *          when exit_census_ is set).
     * @see clear_core
     */
    void clear() post(this->empty())
    {
        this->invalidate_proxies();
        clear_core();
    }

    /**
     * @brief Audit pass: report the constant chunks the incremental compression missed.
     * @details Drains the candidate list first (a queued compression is not a miss),
     *          then compresses materialised chunks that are fully one constant. Both the
     *          chunks it compressed and those that survive go to the log
     *          (CHUNK_LOG=compress=info).
     * @note A diagnostic: compression is driven by the write path and phases.h.
     * @param team the team the scan is shared over (the caller's region, or a team of one)
     */
    void compress_int(pmp::Team& team);

    /// @brief compress_int() on the calling thread's current team
    ///        (pmp::current_team(): the caller's region, or a team of one).
    void compress_int()
    {
        pmp::Team team = pmp::current_team();
        compress_int(team);
    }

    /**
     * @brief Public entry point for the audit pass.
     * @details With CHUNK_PHASES=between, does nothing inside a parallel region: nothing
     *          protects the other threads' accesses from the pass. Otherwise the whole
     *          team calls it there, on the same array; a thread back from it may read the
     *          array, none may write it until the whole team has returned.
     * @see compress_int, which this forwards to.
     */
    void compress();

    /// @brief Read-only access to the underlying chunk list.
    [[nodiscard]] const Base::ChunkListType& get_chunk_list() const noexcept
    {
        return chunk_list_;
    }

  private:
    static constexpr bool is_bool = is_bool_like_v<T>; // bool and Bit (bit.h)

    // The steps of set_second_value().
    /// @brief Give every chunk compressed to the OLD second value a buffer of its own, filled with it.
    void give_old_second_value_chunks_a_buffer(const T& sec_value);
    /// @brief The index of @p sec_value (not T{}, not bool), registered with its block, record and
    ///        candidate lists if it is new. Leaves this array alone; std::bad_alloc: still unknown.
    int find_or_register_second_value(const T& sec_value);
    /// @brief Give every rank a candidate list for @p value, where it has none (threaded builds).
    void create_missing_candidate_lists(const T& value);

    // The steps of compress_int(), in the order it runs them.
    /// @brief Drain the pending compression list first, outside a region, so a queued compression is not a miss.
    /// @return Whether the drain was done (qualifies the report).
    bool drain_before_audit();
    /// @brief Whether chunk @p chunk_index holds a buffer (is not at first or second value).
    [[nodiscard]] bool chunk_materialised(int chunk_index) const;
    /// @brief File the materialised chunks that are one constant at first_value / second_value.
    void scan_constant_chunks(pmp::Team& team, std::vector<int>& chunks_at_first, std::vector<int>& chunks_at_second);
    /// @brief Compress the scanned chunks that were never marked, taking each one's dedup flag first.
    /// @return The chunks left to their own pass (flag already up): neither healed nor a miss.
    std::vector<int> heal_missed_chunks(const std::vector<int>& chunks_at_first,
                                        const std::vector<int>& chunks_at_second);
    /// @brief Report what the heal compressed (self-heal) and the chunks that stay materialised (residual).
    void report_missed_chunks(std::vector<int>&       chunks_at_first,
                              std::vector<int>&       chunks_at_second,
                              const std::vector<int>& left_to_pass,
                              bool                    drained);

    /**
     * @brief Register the array and allocate its storage.
     * @param sz element count
     */
    void create(IntType sz);

    /// @brief create() once the array is registered: its geometry, second value and storage.
    void build(IntType sz);

    /// @brief Claim this array's identity: register its address under @p array_id
    ///        (create_common()).
    void pre_create_hook(int array_id)
    {
        Proxy<T>::array_registry->insert_only_array_id(this->registry_key(), array_id);
        // Refresh the mirror the write proxies are armed with (array_info_).
        sync_registry_mirror();
    }

    /**
     * @brief (Re)allocate storage at the current active geometry.
     * @details create()'s allocation without registration; array_id comes from the
     *          registry, so it suits an array switching geometry (rechunk_to()).
     * @param sz element count to allocate for
     */
    void rebuild_storage(IntType sz);

    /// @brief Size this array's per-chunk tables (the candidate flags) for @p chunk_count chunks.
    void size_chunk_tables(int chunk_count);

    /// @brief CRTP hook: the metadata the base needs for any element.
    /// @return this array's shared second-value tuple (element index unused)
    auto get_metadata(IntType /*idx*/) const noexcept
    {
        return this->get_info_second_value();
    }

    /**
     * @brief clear()'s storage teardown, without invalidate_proxies().
     * @warning Parks buffers by this array's geometry, not the ambient thread size
     *          (another array's mid-rechunk). Drops this array's candidates by array_id,
     *          so no zero_or_value::Chunk* of a dead array survives in the store.
     */
    void clear_core();

    /**
     * @brief Print this array's compression ratio and verdict.
     * @details Classifies the materialised chunks by re-reading their content, so the
     *          count is reproducible across thread counts. Also counts the chunks uniform
     *          at a third value (what zero_any would have captured).
     * @param os destination stream
     * @note Also feeds the global end-of-run counters when `chunk_config::stats` is on.
     */
    void print_compression_stats(std::ostream& os = std::cout) const;

    /// @brief Declare @p from's second value on this array, when it has one (T{} means
    ///        none, as in rechunk_seed_fresh) and this array has not declared it yet.
    void copy_second_value_from(const Array& from);

    /// @brief copy_second_value_from(@p from) would change this array's second
    ///        value.
    [[nodiscard]] bool takes_second_value_of(const Array& from) const noexcept;

    /// @brief Address of the registry mirror, for ArrayChunkBase to arm write
    ///        proxies with (zero_or_value::ProxySpec::arm_array_info).
    [[nodiscard]] const ArrayInfo* registry_mirror() const noexcept
    {
        return &array_info_;
    }

    /// @brief Re-read the mirror from the registry. Call after ANY write to
    ///        this array's registry entry -- a missed site is caught by the
    ///        any_check comparison in zero_or_value::ProxySpec::load_array_info().
    void sync_registry_mirror() noexcept
    {
        array_info_ = this->get_info_second_value();
    }

    /// @brief Make the T{} key drainable: its tuple in array_info_map_ and a
    ///        candidate list per rank, if this type has none yet. Idempotent;
    ///        fast-block builds only (the serial path has no lists).
    void register_no_second_value_key();

    /// @brief Serial builds (counters): count again, in every materialised chunk, the elements
    ///        equal to each constant. For set_second_value(), once the value is installed.
    void recount_constants();

    /**
     * @brief The identity step of swap(): the registry tuple (second value,
     *        its index, array_id), then the members that mirror it.
     * @details The member array_id_ is not swapped (never set in this variant). Both
     *          values are re-registered in array_info_map_ (a value keeps its index).
     */
    void swap_identity(Array& other);

    /// This array's (second value, index, array_id) tuple: a mirror of its entry
    /// in zero_or_value::Proxy<T>::array_registry, in every build mode.
    /// @details The registry is the source of truth; sync_registry_mirror() re-reads it
    ///          after each registry write: create(), set_second_value(), the identity
    ///          swaps. Write proxies are armed with the mirror's address, keeping the
    ///          registry's lookup and its lock off the write path.
    ArrayInfo array_info_;

    /**
     * @brief The (T{}, no_second_value_index) tuple every array without a
     *        second value is drained under.
     * @details The compression pass walks array_info_map_; an array with no
     *          second value queues under T{}, which needs this tuple and a list
     *          per rank (register_no_second_value_key()). Never erased.
     */
    static inline ArrayInfo array_info_none{T{}, chunk_config::no_second_value_index, 0};

    /// Index of the second value in the shared value table;
    /// chunk_config::no_second_value_index until set_second_value().
    int second_index_ = chunk_config::no_second_value_index;
};

} // namespace zero_or_value

} // namespace shrink_array

// Template bodies, after the class, so every TU instantiates the T it needs.
#include "chunk/internal/zero_or_value_array_inline.h" // the template bodies

// The mixins' bodies, after zero_or_value_array_inline.h: self() needs a complete zero_or_value::Array.
#include "chunk/internal/zero_or_value_array_parallel_inline.h"      // zero_or_value::FastBlockSupport's bodies
#include "chunk/internal/zero_or_value_array_rechunk_hooks_inline.h" // zero_or_value::RechunkHooks's bodies
