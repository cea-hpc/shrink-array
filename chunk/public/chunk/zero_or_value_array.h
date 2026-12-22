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
 * @brief Chunked array compressing on TWO constants: first_value and one second value.
 *
 * @details Unlike zero_any::Array, the second value is array-wide, not per chunk:
 *          cheaper metadata, useful when one non-zero constant dominates.
 *
 *          The second value lives in the shared registry
 *          zero_or_value::Proxy<T>::array_registry, keyed by the array's ADDRESS, with the
 *          array_id: hence the destructor's erase and rechunk_to()'s six
 *          hooks (zero_any has three).
 *
 *          Booleans, two containers, chosen by type (docs/variants.md, section 2):
 *            - Array<bool>: one byte per element in a materialised chunk, a plain
 *              byte store per write;
 *            - Array<Bit>, spelled BitArray<> (chunk/bit_array.h):
 *              one bit per element, 8 per byte -- the layout of std::vector<bool>
 *              -- for an atomic read-modify-write of a 64-bit word per write, so
 *              that two threads may write neighbouring elements, which
 *              std::vector<bool> does not allow.
 *          Both compress all-false chunks to first_value and all-true chunks to
 *          the second value, `true` by construction (no set_second_value()).
 *          examples/bool_arrays uses both.
 *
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

    // Re-declared, not only inherited: the mixins declare them too, and an
    // outside `Arr::ChunkType` would be ambiguous between base subobjects.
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

    // Required, not decoration: ArrayChunkBase re-exports RechunkSupport's hook
    // DEFAULTS under these names, so a hook call through self() would be
    // ambiguous. Naming them here hides both bases' versions.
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
     * @param sz initial element count; 0 by default, as std::vector (a fresh
     *           array is empty, so a push_back on it yields one element)
     * @note May run inside a parallel region, for a work array of the calling
     *       thread: construction and destruction take the library's cold-path
     *       lock (internal/cold_path_lock.h), one array at a time.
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
    // Never an alias of the source's buffers: ArrayChunkBase::copy_from. The
    // source's second value is re-declared first, so its runs stay compressible.
    // Sequential, like resize().
    /// @brief Deep copy: @p from's second value, then from.size() elements read from @p from. Sequential context.
    /// @param from Source array.
    Array(const Array& from) : Array(from.size())
    {
        copy_second_value_from(from);
        this->copy_from(from);
    }

    /**
     * @brief Move-construct: an empty array at the active geometry takes
     *        @p other's chunks, geometry and identity -- the exchange of
     *        swap() -- and @p other is left empty and valid.
     * @details O(1). Must stay user-declared: with the copy constructor and
     *          move-assignment declared, none is generated and a move would copy.
     *          Sequential context.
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
    /// @details Not explicit, as std::vector's: `Array<T> a = {1, 2, 3};`, and a
    ///          braced list as an argument or a return value.
    /// @param il Source values.
    Array(std::initializer_list<T> il) : Array(il.begin(), il.end()) {}

    /**
     * @brief Release the array's storage, then drop its registry entry (array_registry).
     *
     * @details clear() first: it still needs get_array_id(registry_key()) and a
     *          valid array_info pointer.
     *
     * @warning array_registry->erase(registry_key()) is not optional:
     *          otherwise a later array at this address inherits our array_id
     *          and second value (PointerMap's first-match lookup); rechunk_to()'s
     *          @c tmp makes address reuse routine. array_info_map_ is left
     *          alone: its records belong to the second values, which other
     *          arrays may declare.
     */
    ~Array();

    /**
     * @brief Move-assign: this array's own contents are released (clear()),
     *        then it takes @p other's -- chunks, geometry and identity, by the
     *        same exchange as swap(); @p other is left empty and valid.
     * @details The old chunks are released first (candidates purged); the moved
     *          chunks keep their metadata rows (array_id). Sequential context.
     * @note noexcept, as the move constructor: a failure here terminates.
     */
    Array& operator=(Array&& other) noexcept;

    /// @brief Deep copy-assignment (see the copy constructor). Self-assignment
    ///        is a no-op.
    Array& operator=(const Array& from);

    /**
     * @brief Set the array-wide second constant.
     * @details Registers @p sec_value in the shared second_value registry, reusing an
     *          identical value's index. A reused block is re-filled to THIS
     *          array's geometry first: a larger array would otherwise read stale
     *          zeros past the registering array's size.
     * @details On an array that already has a second value, the chunks compressed to the old one
     *          are materialised first (each gets its own buffer, holding the old value): they
     *          read back what they did and may be written. They fold again once written and
     *          queued, to the constants the array has then. A sequential point.
     * @param sec_value value chunks may now compress to
     * @param message   print the "useless for bool" warning (bool only)
     * @warning second_value blocks never move and are never released: a live chunk
     *          of another array may hold the address as its `values`. One block
     *          per DISTINCT value ever declared, plus a candidate list per thread.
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
     * @note A sequential point. Inside a parallel region: by the thread that
     *       owns the array (a work array of its own), or on a shared array
     *       from one thread while the team waits (`omp single`). The drain
     *       covers this array's candidates alone (drain_own_candidates()) --
     *       in the calling thread's list, or in every rank's for a shared
     *       array -- not the other arrays' the threads have also written.
     * @note Shrinking releases the dropped chunks' buffers (release_chunk_range():
     *       freed serially, parked in the geometry's reuse list under OpenMP);
     *       chunk_list_ keeps its capacity.
     */
    void resize(IntType newsz);

  private:
    /// @brief Release the buffers of chunks [@p first, @p last) -- the chunks
    ///        a shrinking resize() drops. Same release as clear_core(): freed
    ///        in place serially; under OpenMP parked in this array's geometry's
    ///        reuse list and the chunk neutralised to first_value. Sequential
    ///        point; the candidate lists must hold none of them.
    void release_chunk_range(int first, int last);

  public:
    /**
     * @brief Release all storage and report end-of-life statistics.
     * @details invalidate_proxies(), then clear_core() (which prints the compression stats when exit_census_ is set).
     * @see clear_core
     */
    void clear()
    {
        // clear() and clear_core() are currently the same teardown; the split exists so
        // rechunk_to() can release its temporary array through clear_core() without
        // going through the public entry point.
        this->invalidate_proxies();
        clear_core();
    }

    /**
     * @brief Audit pass: report the constant chunks the incremental compression missed.
     * @details Drains the candidate list first (a QUEUED compression is not a
     *          miss), then compresses materialised chunks that are fully one
     *          constant; those that survive are reported on stderr.
     * @note A diagnostic, not the engine (driven by the write path and
     *       phases.h's phase transitions).
     * @param team the team the scan is shared over (the one compress() opens,
     *             or the caller's region)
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
     * @see compress_int, which this forwards to.
     */
    void compress()
    {
        // Plain forwarder. Do not add an in-parallel-region test here: it hit an LLVM
        // OpenMP runtime bug.
        compress_int();
    }

    /// @brief Read-only access to the underlying chunk list.
    [[nodiscard]] const Base::ChunkListType& get_chunk_list() const noexcept
    {
        return chunk_list_;
    }

  private:
    static constexpr bool is_bool = is_bool_like_v<T>; // bool and Bit (bit.h)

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
        // Registry entry written: refresh the mirror the write proxies are armed
        // with (see zero_or_value::Array::array_info).
        sync_registry_mirror();
    }

    /**
     * @brief (Re)allocate storage at the current active geometry.
     * @details create()'s allocation WITHOUT its registration side effects;
     *          array_id comes from the registry, so it suits an already-registered
     *          array switching geometry (rechunk_to()).
     * @param sz element count to allocate for
     */
    void rebuild_storage(IntType sz);

    /// @brief Size this array's per-chunk tables (the candidate flags) for @p chunk_count chunks.
    void size_chunk_tables(int chunk_count);

    /// @brief CRTP hook: the metadata the base needs for any element.
    /// @return this array's shared second-value tuple (element index unused,
    ///         since the value is array-wide -- unlike zero_any::Array)
    auto get_metadata(IntType /*idx*/) const noexcept
    {
        return this->get_info_second_value();
    }

    /**
     * @brief Storage teardown shared by clear() and rechunk_to().
     * @details clear()'s teardown without invalidate_proxies(); the stats are printed only when exit_census_ is set
     *          (not for a re-chunk's old storage).
     * @warning Parks buffers by THIS array's geometry, not the ambient thread
     *          size (another array's mid-rechunk). Drops this array's candidates
     *          by array_id, so no zero_or_value::Chunk* of a dead array survives in the store.
     */
    void clear_core();

    /**
     * @brief Print this array's compression ratio and verdict.
     * @details Classifies chunks by RE-READING their content, not `written()`,
     *          so the count is reproducible across thread counts. Also counts
     *          the distinct second values (what zero_any would have captured).
     * @param os destination stream
     * @note Also FEEDS the global end-of-run counters when `chunk_config::stats` is on.
     */
    void print_compression_stats(std::ostream& os = std::cout) const;

    /// @brief Declare @p from's second value on this array, when it has one
    ///        (T{} means none: rechunk_seed_fresh's rule) and this array has
    ///        not declared it yet.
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
     *        its index, array_id), which is what zero_or_value reads its identity
     *        from, then the members that mirror it.
     * @details array_id is not swapped (zero_or_value never reads it). Both values
     *          are re-registered in array_info_map_ (a no-op for a value already
     *          there: a value keeps its index).
     */
    void swap_identity(Array& other);

    /// This array's (second value, index, array_id) tuple: a MIRROR of its entry
    /// in zero_or_value::Proxy<T>::array_registry, complete in every build mode.
    /// @details The registry is the source of truth; the mirror is only re-read
    ///          from it (sync_registry_mirror()) after each registry write:
    ///          create(), set_second_value(), the identity swaps. Write proxies
    ///          are armed with its address, keeping the registry scan off the
    ///          write path.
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
