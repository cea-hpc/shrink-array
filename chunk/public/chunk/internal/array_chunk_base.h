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

/**
 * @file array_chunk_base.h
 * @brief CRTP base shared by every chunked array variant (zero::Array,
 *        zero_or_value::Array, zero_any::Array).
 *
 * @details It gathers everything the three variants have in common: the
 *          index-independent core (ArrayChunkCore: geometry policy, chunk list,
 *          the dirty bitset that pre-filters the OpenMP read gate, identity),
 *          the STL-like surface (size/empty, at/front/back, assign/swap,
 *          const_iterator) and, through RechunkSupport, the generic re-chunking
 *          algorithm. Anything variant-specific is reached through self (the
 *          explicit object parameter) or through the `rechunk_*` hooks, whose
 *          no-op defaults live in RechunkSupport (array_chunk_rechunk.h).
 *
 *          Declarations only: the out-of-line template bodies are in
 *          array_chunk_base_inline.h, included at the end of this file.
 *
 * @see array_chunk_base_inline.h for the method bodies
 * @see chunk_size_policy.h for the geometry policy (static vs dynamic)
 */

#include <compare>     // std::strong_ordering (const_iterator's operator<=>)
#include <array>       // std::array (the bulk-read buffer)
#include <concepts>    // std::invocable (for_each_span's run overload)
#include <cstddef>     // std::size_t (size_type)
#include <expected>    // std::expected (try_set_chunk_size)
#include <limits>      // std::numeric_limits (chunks_for's INT_MAX bound)
#include <utility>     // std::swap, std::as_const, std::cmp_greater_equal
#include <iterator>    // std::reverse_iterator, iterator tags — const_iterator, input_iterator (assign)
#include <memory>      // std::addressof
#include <type_traits> // std::conditional_t

#include "chunk/config.h"                       // build_config::any_check, chunk_config::do_check
#include "chunk/internal/in_t.h"                // InT<T>
#include "chunk/internal/invariant_check.h"     // CHUNK_INVARIANT_FAILED (chunks_for)
#include "chunk/internal/chunk_traits.h"        // ArrayChunkTraits, zero_or_value::Proxy
#include "chunk/internal/array_chunk_core.h"    // ArrayChunkCore — geometry, chunks, bitset, identity
#include "chunk/internal/array_chunk_rechunk.h" // RechunkSupport — CHUNK_DYNAMIC-only mixin
#include "chunk/internal/chunk_size_policy.h"   // ChunkSizeError (try_set_chunk_size)
#include "chunk/internal/def_force_inline.h"    // CHUNK_FORCE_INLINE
#include "chunk/internal/element_ref.h"         // ElementRef: what operator[] returns
#include "chunk/internal/live_arrays.h"         // LiveArrayToken — the teardown verbs' live-array count
#include "chunk/internal/process_verbs.h"       // compress_now_and_trim_pools -- shrink_to_fit()

namespace shrink_array
{
/**
 * @brief Trait: does @p D provide a CHUNK-indexed `chunk_written(int)`?
 *
 * @details zero_or_value::Array does (zero_or_value::Chunk::written() needs the array's second-value
 *          index); for zero::Array and zero_any::Array is_written_at() asks the chunk.
 *          Do not test `written(int)` instead: every variant has it, but it takes
 *          an ELEMENT index.
 *
 *          Not `written(int)`: every variant has that overload, but it takes an
 *          ELEMENT index -- fed a chunk index, it tests elements of chunk 0 and
 *          reports chunks written that are not.
 *
 *          Do not inline this as `if constexpr (requires { self.chunk_written(j); })`
 *          in is_written_at(): nvc++ (EDG) takes the false branch for a
 *          requires-expression over a dependent call plus a local parameter. A free
 *          trait is evaluated alike by gcc, clang and nvc++.
 *
 * @tparam D the candidate derived array type
 * @see ArrayChunkBase::is_written_at
 */
template <typename D>
inline constexpr bool has_chunk_written_v = requires(const D& obj, int chunk_index) { obj.chunk_written(chunk_index); };

/**
 * @brief Common implementation of the chunked arrays, injected by CRTP.
 *
 * @details Storage is a vector of chunks of `chunk_size()` elements each; a
 *          global index @c i splits into `i / chunk_size()` (chunk number)
 *          and `i % chunk_size()` (offset inside the chunk). A chunk may be
 *          constant-folded or compressed, so elements have no stable address —
 *          which is why the positional accessors below return a value on the
 *          const side and a write proxy on the non-const side rather than
 *          @c T& / @c const T&.
 *
 *          Variant-specific state is reached through the derived array and the
 *          @c rechunk_* hooks. The index-independent part (geometry, chunk list,
 *          dirty bitset, registry identity) is ArrayChunkCore, the only part the
 *          proxies and registries see; this class adds m_size and the element API.
 *
 *          The write side (operator[], at/front/back, push_back/emplace_back, assign,
 *          reserve, set_value, swap, the copy and creation steps) takes the derived
 *          array as an explicit object parameter, `this Derived& self` (C++23): no
 *          downcast, and a call through a reference to this base does not compile.
 *          Typed, not deduced (`this auto&`): a deduced self would also bind a const
 *          object and outrank the const read overloads. The read side (operator[]
 *          const, operator(), read_value, sync_chunk, at/front/back const,
 *          is_written_at, the written-chunk counts, the iterators) takes
 *          `this const Derived& self` the same way.
 *
 * @tparam Derived the concrete array type (zero::Array, zero_or_value::Array,
 *         zero_any::Array), which must specialise ArrayChunkTraits.
 * @see ArrayChunkTraits
 */
template <typename Derived>
class ArrayChunkBase : public RegistryKeyCanaryBase,
                       public ArrayChunkCore<typename ArrayChunkTraits<Derived>::ChunkType>,
                       public RechunkSupport<Derived>
{
  public:
    // RechunkSupport swaps chunk_list_ / m_size / chunk_count / size_policy_ with the
    // fresh array; as a base it cannot reach these protected members through a
    // Derived object without friendship (both specialisations: <typename, bool>).
    template <typename, bool>
    friend class RechunkSupport;

    // Same for RechunkHooks::rechunk_swap_identity, which swaps array_id.
    template <typename, bool>
    friend class RechunkHooks;

    using Traits      = ArrayChunkTraits<Derived>; ///< Traits specialisation of the concrete array.
    using T           = Traits::value_type;        ///< Stored element type.
    using IndexType   = Traits::IndexType;         ///< Signed global index type.
    using ChunkType   = Traits::ChunkType;         ///< Chunk type held in @ref chunk_list_.
    using ProxyType   = Traits::ProxyType;         ///< Write proxy returned by the non-const accessors.
    using ManagerType = Traits::ManagerType;       ///< Per-type manager owning the compression machinery.
    using Core        = ArrayChunkCore<ChunkType>; ///< The index-independent part (array_chunk_core.h).

    // ── STL-vector-like member typedefs ──────────────────────────────────────
    /**
     * @name STL-vector-like member typedefs
     *
     * Deliberate divergences from std::vector, forced by the compressed storage:
     *  - reference is the write proxy, NOT T&: a raw T& would bypass the write gate;
     *  - const_reference is T, NOT const T&: an element has no stable address
     *    (its chunk may be constant, compressed or recycled);
     *  - no `pointer` / `data()`: elements are not contiguous.
     * @{
     */
    using value_type      = T;
    using size_type       = std::size_t;
    using difference_type = std::ptrdiff_t;
    /// non-const positional access: the write proxy, wrapped in an ElementRef
    /// (build_config::strict_element_ref; not with -DCHUNK_LOOSE_ELEMENT_REF)
    using reference       = std::conditional_t<build_config::strict_element_ref, ElementRef<ProxyType, T>, ProxyType>;
    using const_reference = T; // const positional access (value)

    /** @} */

    // Re-export the mixin verbs so the container's own surface is unchanged for
    // callers (and for the derived arrays, which use them unqualified).
    using Core::clear_all_dirty_bitsets;
    using Core::clear_dirty_bitset;
    using Core::is_chunk_dirty;
    using Core::mark_chunk_dirty;
    using Core::reallocate_dirty_bitset;
    using Core::swap_dirty_bitset;

    using Core::alloc_key;
    using Core::chunk_count;
    using Core::chunk_ref;
    using Core::chunk_size;
    using Core::registry_key;

    using RechunkSupport<Derived>::rechunk_to;
    using RechunkSupport<Derived>::try_rechunk_to;
    using RechunkSupport<Derived>::rechunk_all_to;
    using RechunkSupport<Derived>::rechunk_refill;
    using RechunkSupport<Derived>::rechunk_drop_candidates;
    using RechunkSupport<Derived>::rechunk_drain_reuse_list;
    using RechunkSupport<Derived>::rechunk_capture_state;
    using RechunkSupport<Derived>::rechunk_seed_fresh;
    using RechunkSupport<Derived>::rechunk_seed_settings;
    using RechunkSupport<Derived>::rechunk_reown_after_swap;
    using RechunkSupport<Derived>::rechunk_swap_identity;

    // ── STL const_iterator (read-only, random access, intra-chunk cursor) ─────
    /**
     * @brief Read-only random-access iterator over the elements.
     *
     * @details Dereference yields a VALUE (T), like the const operator[]: the
     *          compressed store has no stable element address. Random access, so
     *          std::distance is O(1) and std::lower_bound & co. move in O(log n).
     *          Permuting algorithms (std::sort) are excluded by construction, as
     *          they swap through T&: sort a std::vector copy, then assign() it back.
     *
     *          Both tags are random_access, although a C++17
     *          LegacyRandomAccessIterator wants a real reference type: the classic
     *          algorithms pick their O(1) paths from iterator_category alone
     *          (std::vector<bool>::const_iterator does the same). The C++20
     *          std::random_access_iterator concept accepts a prvalue reference
     *          (iterator_validation asserts it, and that std::sortable is false).
     *
     *          Cursor, not index: the iterator keeps the chunk pointer and offset
     *          and syncs only on chunk entry, so ++ is ++offset in the common case.
     *          The read gate on entry applies EVERY op pending on the chunk (the
     *          counter is per chunk), so without a concurrent writer the whole
     *          chunk reads as the const operator[] would.
     *
     *          Jumps (+=, -=, +, -, []) go through seek(): one const operator[]
     *          read's worth. Walk with ++, not it[i] in a loop (a sync per element).
     *
     * @warning Invalidation contract = std::vector's: any resize/push_back/
     *          pop_back (reallocation) invalidates all iterators.
     * @warning Concurrency contract = std::vector's: no other thread may write
     *          the array during an iteration. A write deferred onto the current
     *          chunk after its entry is NOT seen; check builds (precise read gate)
     *          detect it at the next dereference.
     * @warning Iterators of two different arrays must not be compared or
     *          subtracted; check builds stop on it.
     */
    class const_iterator
    {
      public:
        using iterator_category = std::random_access_iterator_tag; ///< what std::lower_bound/distance dispatch on
        using iterator_concept  = std::random_access_iterator_tag; ///< C++20 concepts (std::ranges)
        using value_type        = T;                               ///< the element type
        using difference_type   = std::ptrdiff_t;                  ///< distance between two iterators
        using reference         = T;                               ///< value, not T& (see class comment)
        using pointer           = void;                            ///< no addressable element; arrow unsupported

        /** @brief Two iterators are equal when they sit on the same absolute index. */
        [[nodiscard]] friend bool operator==(const const_iterator& lhs, const const_iterator& rhs) noexcept
        {
            check_same_owner(lhs, rhs);
            return lhs.lin_ == rhs.lin_;
        }

        // ── Random access: every jump is a seek() on lin_ ───────────────────

        /** @brief Jump @p offset elements (negative: backwards). O(1), one chunk sync. */
        const_iterator& operator+=(difference_type offset) noexcept
        {
            seek(lin_ + static_cast<IndexType>(offset));
            return *this;
        }

        /** @brief Jump back @p offset elements. */
        const_iterator& operator-=(difference_type offset) noexcept
        {
            seek(lin_ - static_cast<IndexType>(offset));
            return *this;
        }

        /** @brief The iterator @p offset elements after @p it. */
        [[nodiscard]] friend const_iterator operator+(const_iterator it, difference_type offset) noexcept
        {
            it += offset;
            return it;
        }

        /** @brief The iterator @p offset elements after @p it (n + it form). */
        [[nodiscard]] friend const_iterator operator+(difference_type offset, const_iterator it) noexcept
        {
            it += offset;
            return it;
        }

        /** @brief The iterator @p offset elements before @p it. */
        [[nodiscard]] friend const_iterator operator-(const_iterator it, difference_type offset) noexcept
        {
            it -= offset;
            return it;
        }

        /** @brief Signed distance from @p rhs to @p lhs, in elements. */
        [[nodiscard]] friend difference_type operator-(const const_iterator& lhs, const const_iterator& rhs) noexcept
        {
            check_same_owner(lhs, rhs);
            return static_cast<difference_type>(lhs.lin_) - static_cast<difference_type>(rhs.lin_);
        }

        /**
         * @brief The element @p offset positions away, by VALUE (see the class comment).
         * @details A seek per call: a sync per element in a loop, where ++ syncs
         *          once per chunk.
         */
        [[nodiscard]] reference operator[](difference_type offset) const noexcept
        {
            return *(*this + offset);
        }

        /**
         * @brief Ordering by absolute index, like operator==. The compiler
         *        rewrites <, >, <= and >= from it (and != from operator==).
         */
        [[nodiscard]] friend std::strong_ordering operator<=>(const const_iterator& lhs,
                                                              const const_iterator& rhs) noexcept
        {
            check_same_owner(lhs, rhs);
            return lhs.lin_ <=> rhs.lin_;
        }

        friend class ArrayChunkBase;

        /** @brief Singular iterator; only assignable and comparable. */
        const_iterator() noexcept = default;

        /**
         * @brief Read the element under the cursor.
         * @return the element VALUE (no reference exists in a compressed store)
         */
        [[nodiscard]] reference operator*() const noexcept;

        /** @brief Advance one element, entering (and syncing) the next chunk on overflow. */
        const_iterator& operator++() noexcept;

        /** @brief Post-increment; prefer the prefix form on the hot path. */
        const_iterator operator++(int) noexcept
        {
            auto prev = *this;
            ++*this;
            return prev;
        }

        /** @brief Step back one element, entering (and syncing) the previous chunk on underflow. */
        const_iterator& operator--() noexcept;

        /** @brief Post-decrement; prefer the prefix form on the hot path. */
        const_iterator operator--(int) noexcept
        {
            auto prev = *this;
            --*this;
            return prev;
        }

      private:
        /**
         * @brief Build a cursor on @p owner positioned at absolute index @p lin.
         * @param owner the array being traversed
         * @param lin absolute linear index (may be m_size, i.e. end())
         */
        const_iterator(const Derived* owner, IndexType lin) noexcept
            : owner_(owner)
            , lin_(lin)
            , chunk_index_(lin < 0 ? -1 : owner->chunk_index_of(lin))
            , elem_offset_(lin < 0 ? static_cast<int>(owner->size_policy_.modulo()) : owner->offset_in_chunk(lin))
            , modulo_(static_cast<int>(owner->size_policy_.modulo()))
        {
            enter_chunk();
        }

        /// @brief Check builds, precise read gate: nothing was deferred onto the
        ///        current chunk since enter_chunk() drained it -- i.e. no other
        ///        thread writes the array during the iteration (class contract).
        void check_no_write_since_entry() const noexcept;

        /**
         * @brief Point chunk_ at chunk_list_[chunk_index_] and sync it once.
         * @details Guarded so the end() position (one past the last element) never
         *          dereferences an out-of-range chunk: at end, chunk_index_ may index
         *          chunk_list_.size().
         */
        void enter_chunk() noexcept;

        /**
         * @brief Move the cursor to absolute index @p lin: every jump comes here.
         * @details Always calls enter_chunk(), even within the same chunk: the
         *          read gate takes the offset, so a jump reads as the const
         *          operator[] does, never weaker. @p lin may be m_size (end) or -1
         *          (one before begin): the last slot of chunk -1, left null by
         *          enter_chunk().
         * @param lin absolute linear index
         */
        void seek(IndexType lin) noexcept
        {
            // -1 handled apart: the chunk/offset split wants i >= 0.
            lin_         = lin;
            chunk_index_ = lin < 0 ? -1 : owner_->chunk_index_of(lin);
            elem_offset_ = lin < 0 ? modulo_ : owner_->offset_in_chunk(lin);
            enter_chunk();
        }

        /// @brief Check builds: @p lhs and @p rhs walk the same array (or are
        ///        both singular, which C++14 allows to compare).
        static void check_same_owner([[maybe_unused]] const const_iterator& lhs,
                                     [[maybe_unused]] const const_iterator& rhs) noexcept;

        const Derived*   owner_       = nullptr; ///< Array being traversed.
        const ChunkType* chunk_       = nullptr; ///< Current chunk, already sync'd; null at end/rend.
        IndexType        lin_         = 0;       // absolute linear index (identity/compare)
        int              chunk_index_ = 0;       ///< Index of @ref chunk_ in the chunk list.
        int              elem_offset_ = 0;       // intra-chunk offset
        int              modulo_      = 0;       ///< Cached geometry mask.
    };

    using iterator               = const_iterator;                        ///< No mutable iterator exists (proxy store).
    using const_reverse_iterator = std::reverse_iterator<const_iterator>; ///< Reverse read-only iterator.
    using reverse_iterator       = const_reverse_iterator;                ///< Same as const_reverse_iterator.

    T* data() = delete;
    /**
     * @brief Set the runtime chunk geometry.
     *
     * @details No-op with StaticChunkSize. With DynamicChunkSize it also
     *          registers the value allocators for @p new_chunk_size and records it
     *          as the calling thread's active size.
     *
     * @param new_chunk_size the new chunk size: a power of two or a multiple of
     *        64, at most const_buffer_size (chunk_size_error); refused otherwise,
     *        with a warning, geometry kept
     * @warning For an empty container, before any resize/allocation, since it
     *          changes how indices map to chunks: on an array that has chunks,
     *          another size is refused with a warning, geometry kept (rechunk_to()
     *          moves the elements).
     * @note A refused size is written on the log (channel rechunk, warning);
     *       try_set_chunk_size() returns the reason instead.
     */
    void set_chunk_size([[maybe_unused]] unsigned int new_chunk_size) noexcept;

    /**
     * @brief set_chunk_size(), which says why it refuses a size.
     * @param new_chunk_size the new chunk size (a power of two or a multiple of 64)
     * @return Nothing, or why @p new_chunk_size was refused, geometry kept:
     *         with DynamicChunkSize, not is_valid_chunk_size (as
     *         set_chunk_size()); with StaticChunkSize, any size but the
     *         compiled one (fixed_geometry -- set_chunk_size() ignores the
     *         call). Writes no message: the caller decides.
     */
    std::expected<void, ChunkSizeError> try_set_chunk_size([[maybe_unused]] unsigned int new_chunk_size) noexcept;

    /** @brief chunk_size() - 1, the last offset in a chunk (a mask only for a power of two: use i % chunk_size()). */
    [[nodiscard]] unsigned int chunk_modulo() const noexcept
    {
        return size_policy_.modulo();
    }

    /** @brief Number of elements currently held. */
    [[nodiscard]] IndexType size() const noexcept
    {
        return m_size_;
    }

    /** @brief True when the container holds no element. */
    [[nodiscard]] bool empty() const noexcept
    {
        return m_size_ == 0;
    }

    /**
     * @brief Count the number of chunks that have been modified (written).
     * Uses multi-threading if not already in a parallel region.
     * @return Total number of non-constant chunks.
     */
    [[nodiscard]] int written_chunk_count(this const Derived& self);

    /**
     * @brief Calculate the filling rate of written chunks.
     * @return Percentage of modified chunks.
     */
    [[nodiscard]] double stats_seq(this const Derived& self);

    /**
     * @brief Parallel counterpart of stats_seq().
     * @return Percentage of modified chunks, 0 when the container has no chunk.
     */
    [[nodiscard]] double stats(this const Derived& self)
    {
        return self.chunk_count_ ? (100.0 * self.written_chunk_count() / self.chunk_count_) : 0.0;
    }

    // ── Capacity, and the growth by one ──────────────────────────────────────
    //
    // resize() to n allocates n / chunk_size + 1 chunks (the last is never full):
    // that spare room is the capacity. A push_back within it is ++m_size and one
    // proxied write; beyond it, the capacity doubles by a reserve(), a sequential
    // point (compression pass, drain of the deferred ops, tables regrown).
    // reserve() pays that up front.
    // Sequential context, as resize().

    /// @return The element count the current chunks can hold without a resize().
    [[nodiscard]] size_type capacity() const noexcept
    {
        return static_cast<size_type>(chunk_count_) * static_cast<size_type>(size_policy_.size());
    }

    /**
     * @brief Have room for @p new_capacity elements without a further resize().
     * @details A no-op when the capacity already covers @p new_capacity; otherwise the
     *          storage of a resize() to @p new_capacity, with the size left where it is.
     *          The new chunks are at the first constant, like any fresh chunk.
     */
    void reserve(this Derived& self, IndexType new_capacity);

    /**
     * @brief resize(), then @p val written to the NEW elements only
     *        ([old size, newsz) -- std::vector's semantics; assign() fills all).
     * @details The derived arrays' resize(newsz) does the resizing (they name
     *          this overload back with a using-declaration).
     */
    void resize(this Derived& self, IndexType newsz, InT<T> val);

    /**
     * @brief Append one element, growing the container by one.
     * @param val value to store at the new last position
     * @note Within the capacity: one increment and the write proxy, so the
     *       compression gate sees the write like any other. Beyond it: a
     *       reserve() of twice the capacity, as std::vector's, a sequential point
     *       (see capacity()). The spare chunks hold no buffer. Invalidates all
     *       iterators.
     */
    void push_back(this Derived& self, InT<T> val);

    /**
     * @brief Append one element built from @p args.
     * @details push_back() of `T{args...}` (T is trivially copyable). Braces, so
     *          that an aggregate builds from its members.
     */
    template <typename... Args>
    void emplace_back(this Derived& self, Args&&... args)
    {
        self.push_back(T{std::forward<Args>(args)...});
    }

    /**
     * @name Iteration
     * Read-only ranges over the elements; all invalidated by any resize.
     * @{
     */
    /// @brief First element.
    [[nodiscard]] const_iterator begin(this const Derived& self) noexcept
    {
        return const_iterator(std::addressof(self), 0);
    }

    /// @brief One past the last element.
    [[nodiscard]] const_iterator end(this const Derived& self) noexcept
    {
        return const_iterator(std::addressof(self), self.m_size_);
    }

    /// @brief Same as begin().
    [[nodiscard]] const_iterator cbegin(this const Derived& self) noexcept
    {
        return self.begin();
    }

    /// @brief Same as end().
    [[nodiscard]] const_iterator cend(this const Derived& self) noexcept
    {
        return self.end();
    }

    /// @brief Last element (reverse order).
    [[nodiscard]] const_reverse_iterator rbegin(this const Derived& self) noexcept
    {
        return const_reverse_iterator(self.end());
    }

    /// @brief One before the first element (reverse order).
    [[nodiscard]] const_reverse_iterator rend(this const Derived& self) noexcept
    {
        return const_reverse_iterator(self.begin());
    }

    /// @brief Same as rbegin().
    [[nodiscard]] const_reverse_iterator crbegin(this const Derived& self) noexcept
    {
        return self.rbegin();
    }

    /// @brief Same as rend().
    [[nodiscard]] const_reverse_iterator crend(this const Derived& self) noexcept
    {
        return self.rend();
    }

    /** @} */

    /**
     * @name Bulk reads
     * The read half of fill_range / copy_range. Call them through the free
     * functions shrink_array::for_each_value / for_each_span / read_range
     * (range_ops.h), which take a std::vector as well.
     * @{
     */
    /**
     * @brief Call @p func(value) on every element of [@p first, @p last), in order.
     *
     * @details One sync_chunk per chunk, then blocks of bulk_block elements
     *          copied under one read section each (ChunkBase::read_block), @p func
     *          called outside it. Stats and NaN-check builds read through the
     *          iterator, so every element still goes through the const operator[].
     * @param first first index, inclusive (clamped to [0, size()])
     * @param last  last index, exclusive (clamped to size())
     * @param func  called as func(value); its return value is ignored
     * @warning Same contract as the iterator: no other thread may write the
     *          array during the call. Check builds stop on a write deferred
     *          onto the chunk being read. Callable from a parallel region,
     *          every thread on its own slice.
     */
    template <typename F>
    void for_each_value(IndexType first, IndexType last, F&& func) const;

    /// @brief for_each_value() over every element.
    template <typename F>
    void for_each_value(F&& func) const
    {
        for_each_value(IndexType{0}, m_size_, std::forward<F>(func));
    }

    /**
     * @brief Call @p func(std::span<const T>) on [@p first, @p last), block by
     *        block, in order: the loop over the span can be vectorised.
     *
     * @details for_each_value() by blocks of up to bulk_block elements. When @p func
     *          is also callable as func(const T& value, std::size_t count), a compressed
     *          chunk is passed that way in O(1); other callables get it as spans.
     *          Stats and NaN-check builds fill blocks through the iterator and
     *          never call func(value, count).
     * @param first first index, inclusive (clamped to [0, size()])
     * @param last  last index, exclusive (clamped to size())
     * @param func  called as func(std::span<const T>), and func(value, count) when it
     *              accepts it; its return value is ignored. A span is only
     *              valid during its call.
     * @warning for_each_value()'s contract: no other thread may write the
     *          array during the call; callable from a parallel region, every
     *          thread on its own slice.
     */
    template <typename F>
    void for_each_span(IndexType first, IndexType last, F&& func) const;

    /// @brief for_each_span() over every element.
    template <typename F>
    void for_each_span(F&& func) const
    {
        for_each_span(IndexType{0}, m_size_, std::forward<F>(func));
    }

    /**
     * @brief Copy the elements of [@p first, @p last) to @p out.
     * @details for_each_value() writing to @p out. Into a T*, each block is
     *          read straight into the destination: no intermediate copy.
     * @return @p out advanced past the last element written.
     */
    template <typename OutIt>
    OutIt read_range(IndexType first, IndexType last, OutIt out) const;

    /**
     * @brief read_range() into a T*, unless [@p first, @p last) lies in one
     *        chunk that is compressed: then nothing is copied and
     *        @p constant receives what every element of the range reads.
     * @details What transform_ranges_mt() reads its sources with: a
     *          compressed chunk costs one test, and the caller can keep the
     *          result compressed too. A range over several chunks is always
     *          copied, each block straight into @p out.
     * @pre  0 <= @p first < @p last <= size(); read_range()'s otherwise.
     * @return true when @p constant was set (and @p out left untouched),
     *         false when @p out holds the last - first elements.
     */
    bool read_range_or_constant(IndexType first, IndexType last, T* out, T& constant) const;
    /** @} */

    /**
     * @brief Drop the last element, if any.
     * @note Unlike std::vector, calling it on an empty container is harmless
     *       (no-op) rather than undefined. The capacity is kept, as
     *       std::vector keeps it: one decrement, no resize(). Invalidates all
     *       iterators.
     */
    void pop_back() noexcept
    {
        if (!empty())
        {
            set_element_count(m_size_ - 1);
        }
    }

    /**
     * @brief What shrink_to_fit means for a container that compresses: every
     *        chunk that has become constant is folded now, and the buffers the
     *        pools keep parked for reuse are given back.
     * @details Both are process-wide (candidates and pools are per element type
     *          and rank, not per array), so this serves every array. Size and
     *          capacity do not change. Sequential context.
     */
    void shrink_to_fit()
    {
        invalidate_proxies();
        compress_now_and_trim_pools();
    }

    /**
     * @brief Checked read access.
     * @param index global element index
     * @return the element value
     * @throws std::out_of_range if @p index is negative or >= size()
     */
    [[nodiscard]] const_reference at(this const Derived& self, IndexType index);

    /**
     * @brief Checked write access.
     * @param index global element index
     * @return the write proxy for that element
     * @throws std::out_of_range if @p index is negative or >= size()
     */
    [[nodiscard]] reference at(this Derived& self, IndexType index);

    /**
     * @name First / last element
     *
     * Unlike std::vector, these throw on an empty container (as at() does): an
     * access into an unallocated chunk would corrupt silently. Not hot-path.
     *
     * @throws std::out_of_range if the container is empty
     * @{
     */
    [[nodiscard]] const_reference front(this const Derived& self);
    [[nodiscard]] reference       front(this Derived& self);
    [[nodiscard]] const_reference back(this const Derived& self);
    [[nodiscard]] reference       back(this Derived& self);

    /** @} */

    /**
     * @brief assign(count, val): std::vector semantics.
     *
     * @details resize, then operator[] chunk by chunk: a team of its own for a
     *          large array outside a region (write_range_by_chunks), the
     *          calling thread otherwise.
     *
     * @param count new element count
     * @param val value written to every position
     */
    void assign(this Derived& self, IndexType count, T val) // T, not InT<T>: val may be a(i) -- resize() can free it
    {
        self.resize(count);
        self.write_range_by_chunks(0, count, [&val](IndexType) { return val; });
    }

    /**
     * @brief assign(): the elements of [first, last), in order.
     * @details Sized once (std::distance, so a forward iterator at least),
     *          then one proxied write per element: chunk by chunk on a team of
     *          its own for a random-access source (write_range_by_chunks), in
     *          order on the calling thread for a forward one.
     */
    template <std::forward_iterator It>
    void assign(this Derived& self, It first, It last);

    /**
     * @brief swap(): O(1) exchange of two containers.
     *
     * @details The chunk lists are exchanged with everything describing them:
     *          the identity (array_id indexes the proxies' per-array tables and the
     *          registries map the address to it, as in rechunk_to()), the
     *          slab-affinity key and the dirty bitset. Exchanging the chunks alone
     *          would leave each array reading the other's metadata rows.
     *          Sequential context: both arrays' deferred writes are drained first
     *          (they carry the array they were queued on).
     *
     * @param other the container to exchange state with
     * @note noexcept: the drain and registry update only fail on memory
     *       exhaustion or a corrupt registry, which terminates.
     * @note The geometries may differ (a run-time geometry build, after
     *       rechunk_to()): the geometry is exchanged with the chunks, as a move
     *       does -- each array keeps reading its values at the chunk size they
     *       came with.
     */
    void swap(this Derived& self, Derived& other) noexcept;

    /**
     * @brief Const read access (used by read_value()).
     * @param index global element index (unchecked)
     * @return the element value, after the read gate has been honoured
     */
    T operator()(this const Derived& self, IndexType index) noexcept;

    /**
     * @brief Raw reference access: arr(i) = value.
     * @param index global element index (unchecked)
     * @return a reference to the physical storage of the element
     * @warning Bypasses the write proxy: valid only where the chunk is known to
     *          be materialised. Prefer operator[] otherwise.
     */
    T& operator()(this Derived& self, IndexType index) noexcept;

    /**
     * @brief alloc_chunk() allocates in THIS array's geometry and allocator
     *        set, as every proxy materialisation does
     *        (ensure_writable_storage()).
     * @details The buffer is sized and routed by the calling thread's ambient
     *          chunk size, which the last array it served left, or the
     *          process-wide one on a thread that served none: a smaller
     *          buffer is overrun by the stores that follow. Dynamic builds.
     */
    void pin_alloc_geometry() const noexcept
    {
        if constexpr (build_config::chunk_dynamic)
        {
            shrink_array::set_thread_chunk_size(this->chunk_size());
            shrink_array::set_thread_alloc_key(this->alloc_key());
        }
    }

    /**
     * @brief Unchecked read access (hot path).
     *
     * @details Force-inlined (CHUNK_FORCE_INLINE on the definition, in
     *          array_chunk_base_inline.h): GCC otherwise leaves it out-of-line,
     *          where it costs a large share of a many-thread profile.
     *          CHUNK_FORCE_INLINE is plain `inline` in debug and for nvc++.
     *
     * @param index global element index; the caller guarantees 0 <= index < size()
     * @return the element VALUE (see the member-typedef note on const_reference)
     */
    T operator[](this const Derived& self, IndexType index) noexcept;

    /**
     * @brief Unchecked write access: THE write entry of the container.
     *
     * @param index global element index; the caller guarantees 0 <= index < size()
     * @return the write proxy for that element, armed with the owning array and
     *         chunk number
     * @warning The proxy is a HANDLE into this array's chunk storage, not a
     *          value. It must not outlive an operation that rebuilds or releases
     *          that storage: resize() (push_back/emplace_back beyond the capacity
     *          included), reserve(), shrink_to_fit() (it releases buffers a
     *          proxy's `values` snapshot may point into), clear(), assign(),
     *          swap(), copy/move assignment, destruction, and any re-chunk
     *          (rechunk_to or a RechunkDecider). Keep a value: `T v = a[i];`, not
     *          `auto v = a[i];`. The compound operators and prefix ++/-- return
     *          the same kind of proxy. The ElementRef wrapper makes a use of
     *          `auto v = a[i];` fail to compile (internal/element_ref.h).
     */
    reference operator[](this Derived& self, IndexType index) noexcept;

    /**
     * @brief The write proxy of element @p index, in every build: operator[]'s
     *        work, for the library code that names the proxy (operator[]
     *        wraps it in an ElementRef).
     * @param index global element index; the caller guarantees 0 <= index < size()
     * @return the write proxy for that element, armed as operator[]'s
     */
    ProxyType element_proxy(this Derived& self, IndexType index) noexcept;

  protected:
    // The core's members, named here so this class and the derived arrays use
    // them unqualified (the core is a dependent base).
    using Core::alloc_key_;
    using Core::array_id_;
    using Core::assign_alloc_key;
    using Core::chunk_count_;
    using Core::chunk_list_;
    using Core::next_alloc_key_;
    using Core::size_policy_;

    /**
     * @brief Throw std::length_error, as std::vector does, for a negative
     *        element count: the constructors, resize() and reserve() call it
     *        first, before touching the storage.
     * @param count the requested element count or capacity
     * @param who the call, for the message ("resize", "reserve", ...)
     */
    static void check_length(IndexType count, const char* who);

    /**
     * @brief The end of a growing resize(): std::vector semantics for the
     *        regrown range [@p old_size, @p new_size), which reads T{}.
     * @details The chunks the resize added are fresh, but the one holding the
     *          OLD end keeps its tail: after a shrink, the values written there
     *          would come back on the next growth. The tail is reset through the
     *          normal write path, after the reallocations, up to the end of the
     *          OLD chunk count: chunks_for() keeps a chunk past the last element,
     *          so when @p old_size falls on a chunk boundary that spare chunk
     *          holds stale values too. Serial: at most one chunk, and inside a
     *          region an `omp for` would cover 1/N of it. Nothing when the array
     *          did not grow.
     * @param old_size the element count before the resize
     * @param new_size the element count after it
     * @param old_chunk_count the chunk count before it
     */
    void reset_regrown_tail(this Derived& self, IndexType old_size, IndexType new_size, int old_chunk_count);

    /// @brief Installs the core's way back to rechunk_to() (rechunk_erased).
    /// @note Protected, not private with `friend Derived`: zero_or_value and zero_any
    ///       reach this base through SecondValueArrayBase<Derived>, which has to
    ///       construct it too.
    ArrayChunkBase() noexcept
    {
        this->rechunk_fn_ = &rechunk_thunk;
    }

    /**
     * @name Index splitting
     * IndexType (int or long) -> int chunk number and offset: the one place of
     * the narrowing, valid while size() < INT_MAX * chunk_size().
     * @{
     */
    /// @brief The chunk holding element @p index (>= 0): index / chunk_size() (ActiveSizePolicy::chunk_of).
    [[nodiscard]] int chunk_index_of(IndexType index) const noexcept
    {
        return static_cast<int>(size_policy_.chunk_of(index));
    }

    /// @brief Element @p index's (>= 0) offset inside its chunk: index % chunk_size() (ActiveSizePolicy::offset_of).
    [[nodiscard]] int offset_in_chunk(IndexType index) const noexcept
    {
        return static_cast<int>(size_policy_.offset_of(index));
    }

    /// @brief Chunks allocated for @p count elements: count / chunk_size() + 1 (the last
    ///        chunk is never full -- see capacity()).
    /// @details Every chunk count (creation, resize, rechunk) is made here, so this is
    ///          where the int chunk numbers of chunk_index_of() are guarded: a count
    ///          past INT_MAX * chunk_size() stops the run instead of wrapping.
    [[nodiscard]] int chunks_for(IndexType count) const noexcept;

    /** @} */

    /**
     * @brief Creation steps common to every variant, run from the derived constructors.
     *
     * @details Resets the chunk counter, re-arms the NaN checker, takes an array_id,
     *          sizes the per-array tables for it, then has the variant register it
     *          (pre_create_hook()). An exception leaves nothing registered.
     */
    void create_common(this Derived& self);

    /**
     * @brief What the destructor does, for a constructor that throws once the
     *        array is registered: no destructor runs then, and the registry
     *        would keep the address of a dead array.
     */
    void undo_construction(this Derived& self) noexcept;

    /**
     * @brief Give the array @p count elements' worth of chunks: the part of the
     *        constructors and of resize() the variants share.
     *
     * @details Growing, every allocation comes first and the array changes last:
     *          std::bad_alloc leaves its elements, size and capacity as they were
     *          (tables longer than its chunk count, which nothing reads past it).
     *          Shrinking does not fail: a table that cannot be reallocated
     *          shorter is kept.
     *
     * @param count       The new element count.
     * @param size_tables Called with (old, new) chunk counts: sizes the variant's
     *                    per-chunk tables, and takes what else a first chunk needs.
     * @return The old chunk count. The caller constructs the chunks from there on.
     */
    template <typename SizeTables>
    int resize_storage(this Derived& self, IndexType count, SizeTables&& size_tables);

    /**
     * @brief The destructors' last step on the shared state: drop the registry
     *        entry and give the array_id back (array_ids.h).
     * @details The entry first: a later array at this address must not inherit
     *          it (the lookups take the first match). The id is the registry's,
     *          not array_id_: zero_or_value::Array never sets that member.
     * @pre clear() has run, and the caller holds the cold-path lock.
     */
    void retire_identity() noexcept;

    /**
     * @brief Claim this array's identity and build its storage for @p sz
     *        elements: the constructors' body of zero::Array and zero_any::Array
     *        (zero_or_value::Array has its own). Registers the element type's manager on
     *        the way (TypeStateRegistry::ensure_manager), runs create_common(), then
     *        the variant's rebuild_storage() -- the geometry-dependent
     *        allocation alone, which rechunk_to also calls on an already
     *        registered, just torn-down array WITHOUT re-running create_common()
     *        (that would re-register it under a fresh array_id via pre_create_hook).
     */
    void create(this Derived& self, IndexType sz);

    /**
     * @brief The deep copy the derived arrays' copy constructor and
     *        copy-assignment are built on: sized to @p from, then every
     *        element read from @p from (a const read, through its gate) and
     *        written here through the proxy.
     *
     * @details Element by element on purpose, like rechunk_refill: correct for
     *          every variant, any geometry pair, and a non-empty destination.
     *          Repeated values are written materialised and folded back by the
     *          next compression pass. Called at a sequential point (resize() is
     *          one); the writes go chunk by chunk on a team of its own for a
     *          large array (write_range_by_chunks). zero_or_value's second value is
     *          re-declared first by the derived copy hooks.
     */
    void copy_from(this Derived& self, const Derived& from);

    /**
     * @brief Elements [@p first, @p last) set to @p value_at(i), through the
     *        proxy, chunk by chunk.
     *
     * @details A team of its own when parallel_storage_init::use_own_team()
     *          accepts the chunk count (outside a region, from
     *          parallel_init_min_chunks chunks), each chunk written by one
     *          thread; the calling thread otherwise -- inside a region an
     *          orphaned `omp for` would write 1/N of the range. The team goes
     *          through parallel_phase(): without OMPT its threads begin the
     *          phase before writing and the deferred writes are flushed after
     *          it, as for any region that writes.
     * @param first    first index, inclusive
     * @param last     last index, exclusive (<= size())
     * @param value_at called as value_at(i); independent iterations, may run
     *                 on any thread of the team
     */
    template <typename ValueAt>
    void write_range_by_chunks(this Derived& self, IndexType first, IndexType last, ValueAt&& value_at);

    /**
     * @brief The exchange behind swap() and the derived move-assignments:
     *        storage, geometry, affinity key, dirty bitset, then the identity
     *        (Derived::swap_identity()). No geometry precondition -- the
     *        geometry is exchanged with the chunks, as rechunk_to() does.
     */
    void swap_storage_and_identity(this Derived& self, Derived& other);

    IndexType m_size_ = 0; ///< Number of elements exposed by size(); written through set_element_count().

    /// @brief size() becomes @p n: m_size_ and the core's copy (ArrayChunkCore::scan_elems(),
    ///        the scan of a partial last chunk). Every write of m_size_ goes through it.
    void set_element_count(IndexType n) noexcept
    {
        m_size_ = n;
        this->elem_count_.store(static_cast<long long>(n));
    }

    /// @brief Bumped by every operation that invalidates a proxy (see operator[]).
    ///        Check builds' proxies abort on use when it changed
    ///        (ProxyBase::check_not_stale). Not swapped: a swap invalidates both.
    unsigned int storage_generation_ = 0;

    /// @brief Counts this array among the live ones (live_arrays.h): the
    ///        teardown verbs keep the pools while any array is alive.
    [[no_unique_address]] internal::LiveArrayToken live_token_;

    /// @brief Every proxy of this array built so far is now stale.
    void invalidate_proxies() noexcept
    {
        ++storage_generation_;
    }

    /// @brief clear() takes the end-of-life census (print_compression_stats()).
    ///        False on a re-chunk's tmp: its state depends on the build (OpenMP
    ///        releases the source chunks during the copy, serial does not), so
    ///        counting it would make still-at-exit differ between the two.
    bool exit_census_ = true;

    /**
     * @brief Read the element at @p index.
     * @param index global element index (unchecked)
     * @return the element value
     * @note Protected, not private: zero_any::Array::operator== reads both of its
     *       operands through it.
     */
    T read_value(this const Derived& self, IndexType index) noexcept
    {
        return self(index);
    }

    /// @brief The second-value slot of chunk @p chunk_index, where a motif chunk
    ///        keeps its offset (has_motif_state_v members only). Protected, not
    ///        private: the family's array re-exports it for the chunk-size advisor.
    [[nodiscard]] const T* motif_offset_slot(int chunk_index) const noexcept
        requires has_motif_state_v<ChunkType>
    {
        return ProxyType::BaseSpec::get_array_second_value(this->array_id_, chunk_index).slot;
    }

  private:
    /// @brief Elements per read section in the bulk reads (8 to 64 measure
    ///        alike; the larger, the fewer sections on long ranges).
    static constexpr int bulk_block = 64;
    /// @brief Bulk reads by block only where per-element stats and NaN checks
    ///        do not rely on every element going through operator[].
    static constexpr bool bulk_fast = !chunk_config::stats && !chunk_config::do_check;

    /// @brief Call @p fn(chunk, chunk_index, lo, hi) for each chunk the range
    ///        [first, last) touches -- offsets [lo, hi) in it -- after one
    ///        sync_chunk, as the iterator does on chunk entry.
    template <typename Fn>
    void for_each_chunk_span(IndexType first, IndexType last, Fn&& fn) const;


    /// @brief ch.read_block(), with chunk @p chunk_index's offset slot for a
    ///        member with the motif state.
    void read_chunk_block(const ChunkType& ch, int chunk_index, int first, int count, T* out) const noexcept;

    /// @brief ch.read_block_or_constant(), with chunk @p chunk_index's offset
    ///        slot for a member with the motif state.
    bool read_chunk_block_or_constant(const ChunkType& ch, int chunk_index, int first, int count, T* out, T& constant)
        const noexcept;

    /// @brief Check builds, precise read gate: nothing was deferred onto
    ///        the chunk since its sync -- the iterator's check, per block.
    void check_no_write_during_bulk_read([[maybe_unused]] const ChunkType& ch,
                                         [[maybe_unused]] int              chunk_index,
                                         [[maybe_unused]] int              offset) const noexcept;

    /**
     * @brief Is chunk @p chunk_index materialised?
     * @details Routes to Derived::chunk_written(chunk_index) when it exists (zero_or_value::Array,
     *          whose chunks need the second-value index), else asks
     *          chunk_list_[chunk_index].written() directly.
     * @param chunk_index CHUNK index
     * @return true if chunk @p chunk_index has been written (i.e. is not constant)
     * @see has_chunk_written_v
     */
    [[nodiscard]] bool is_written_at(this const Derived& self, int chunk_index) noexcept;

    /**
     * @brief Sequential counterpart of written_chunk_count().
     * @return Total number of non-constant chunks, counted on one thread.
     */
    [[nodiscard]] int written_chunk_count_seq(this const Derived& self);

    /**
     * @brief Centralized synchronization logic.
     * @param chunk_t Reference to the actual chunk for OMP checks.
     * @param chunk_index Index of the chunk for bitset lookup.
     * @param offset Offset within the chunk.
     * @note Compiles to nothing in a serial build (`if constexpr (threaded)`).
     */
    void sync_chunk(this const Derived& self, const ChunkType& chunk_t, int chunk_index, int offset) noexcept;
    /// @brief sync_chunk()'s dirty branch, out of line: its acquire fence and gate
    ///        would otherwise sit in the caller's loop, where clang then keeps every
    ///        escaped local (an OpenMP reduction variable) in memory.
    [[gnu::noinline, gnu::cold]] void sync_chunk_dirty(const ChunkType& chunk_t, int offset) const noexcept;

    /// @brief The core's rechunk_fn_: casts @p core back to Derived and calls rechunk_to(@p new_size).
    static void rechunk_thunk(Core& core, unsigned int new_size)
    {
        // Safe: rechunk_fn_ is only set by this class's ctor, inside a Derived.
        static_cast<Derived&>(core).rechunk_to(new_size);
    }
};
} // namespace shrink_array

#include "chunk/internal/array_chunk_base_inline.h"    // the template bodies
#include "chunk/internal/array_chunk_rechunk_inline.h" // the RechunkSupport bodies (CHUNK_DYNAMIC)
