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

#include <algorithm>   // std::fill_n
#include <array>       // std::array
#include <cstddef>     // std::size_t
#include <tuple>       // the candidate-list entries
#include <type_traits> // std::is_same_v, std::conditional_t
#include <vector>      // std::vector

#include "chunk/internal/chunk_size_config.h"                  // static_chunk_size
#include "chunk/internal/chunk_size_policy.h"                  // ChunkElems, DynamicChunkSize
#include "chunk/internal/in_t.h"                               // InT
#include "chunk/internal/element_access.h"                     // Bit buffers: words of bits
#include "chunk/internal/bit_words.h"                          // bits::fill_bits, bits::WordT
#include "chunk/config.h"                                      // build_config::threaded, chunk_config
#include "chunk/internal/invariant_check.h"                    // CHUNK_INVARIANT_FAILED
#include "chunk/internal/bad_ptr_check.h"                      // CHUNK_CHECK_VALUES_PTR (check builds)
#include "chunk/internal/pmp_chunk.h"                          // get_thr_rank_fast, CHUNK_PMP_THREAD_RANK
#include "chunk/internal/zero_or_value_candidate_list_check.h" // zero_or_value_missing_candidate_list
#include "chunk/internal/zero_or_value_proxy.h"                // zero_or_value::Proxy
#include "chunk/internal/second_value_chunk_base.h"            // SecondValueChunkBase
#include "chunk/internal/conditional_counter.h"                // ConditionalCounter, CounterValueT
#include "chunk/internal/chunk_tuples.h"                       // CandidateList (the candidate lists)
#include "chunk/internal/immortal.h"          // Immortal / LazyImmortal: statics safe for global arrays
#include "chunk/internal/second_value_info.h" // SecondValueInfo (ArrayInfo)
#include "chunk/internal/chunk_array_new.h"   // chunk_array_new::init_chunks (init_chunks_const_val)

namespace shrink_array
{
// Forward declaration: only named here, in contexts that depend on T. The
// definition (chunk/internal/compression_manager.h) comes with the _inline tails.
template <typename T, typename ChunkT>
struct CompressionManager;

template <template <typename> class ChunkT, typename T>
class TypeState;

namespace zero_or_value
{

template <typename T>
class Proxy;

/// @brief Static table of the registered second-constant arrays of element type T (second_value_buffers),
///        with the lookups and checks on it.
template <typename T>
class ChunkSpec
{
  public:
    // The registered second-constant arrays: pointers to read-only blocks
    // (map_second_value_block), which never move -- a chunk compressed to one stores its ADDRESS
    // as `values`. zero_or_value_registry_growth_validation guards it.
    using VecArrayChunkSizeMax = std::vector<T*>;

    /*!
     * \brief A new second-constant block: const_buffer_size copies of @p value, then read-only
     *        for good, so that arr(i) = v on a chunk compressed to it faults instead of changing
     *        the value of every chunk of every array that shares it.
     * \details Carved in order from reservations of at least 2 MiB (one mprotect per block,
     *          two mappings per reservation), each block rounded up to a page. Called with the
     *          registration of a new second value, never on the write path.
     * \param value The second value.
     * \return The block, never unmapped.
     */
    [[nodiscard]] static T* map_second_value_block(InT<T> value);

    /*!
     * \brief Gets the pointer to the second constant value.
     * \param second_index Index of the second value.
     * \return Pointer to the constant value array.
     */
    [[nodiscard]] static T* second_value_ptr(int second_index) noexcept;
    /*!
     * \brief Checks whether `values` IS the second constant's pointer at
     *        index `second_index` (i.e. the chunk is currently compressed to it).
     * \param values Pointer to compare.
     * \param second_index Index of the second value.
     * \return True if values equals the second constant at second_index.
     */
    [[nodiscard]] bool is_second_value(const T* values, int second_index) const noexcept
    {
        return values == second_value_ptr(second_index);
    }


    /*!
     * \brief Fill a freshly materialised buffer with the second value
     *        carried in `array_info`.
     * \param values_loc Buffer to fill.
     * \param array_info (second_value, ...) tuple; only the value is used here.
     */
    static void init_block_2nd_value(T* values_loc, const SecondValueInfo<T>& array_info)
    {
        // InT: fill_n takes a const T& anyway; no copy of a struct on the way.
        const InT<T> value = array_info.second_value;
        std::fill_n(values_loc, alloc_chunk_count(), value);
    }

    static inline constinit internal::LazyImmortal<VecArrayChunkSizeMax> second_value_buffers;


  protected:
    /*!
     * \brief Whether `vals` is ANY of the registered second-constant pointers,
     *        regardless of index. For teardown, where the chunk's own index is not
     *        to hand: is_second_value(vals, second_index) with a wrong index would read the marker
     *        of a chunk compressed at another index as a live buffer.
     * \param vals Pointer to test.
     * \return True if vals matches the second constant at some index.
     */
    [[nodiscard]] static bool is_any_second_value(const T* vals) noexcept;

  private:
    /*!
     * \brief Checks that this chunk is NOT currently compressed to the
     *        second constant at index `second_index`.
     * \param second_index Index of the second value.
     * \return True if the chunk's own values pointer differs from the
     *         second constant at second_index.
     */
    [[nodiscard]] bool is_not_second_value(int second_index) const noexcept
    {
        return !is_second_value(second_index);
    }
};

/// @brief zero_or_value::ChunkSpec for bool and Bit (bit.h): the second constant is `true`, one for the type.
template <typename T>
    requires is_bool_like_v<T>
class ChunkSpec<T>
{
  public:
    /*!
     * \brief Gets the pointer to the (single, shared) second constant value.
     * \return Pointer to the constant value array.
     */
    [[nodiscard]] static T* second_value_ptr() noexcept
    {
        // const_cast: chunks hold T*, never written through on this buffer (written() is false
        // on a chunk pointing here); a stray write faults (.rodata).
        return const_cast<T*>(reinterpret_cast<const T*>(second_value_buffer_.data()));
    }

    /*!
     * \brief Checks whether `values` IS the second constant's pointer (i.e.
     *        the chunk is currently compressed to it).
     * \param values Pointer to compare.
     * \return True if values equals the second constant.
     */
    [[nodiscard]] static bool is_second_value(const T* values) noexcept
    {
        return values == second_value_ptr();
    }

    /*!
     * \brief Fill a freshly materialised buffer with `true` (bool's only
     *        possible second value).
     * \param values_loc Buffer to fill.
     */
    static void init_block_2nd_value(T* values_loc);

  protected:
    // Bit: every BIT set -- the buffer is read as 64-bit words (a Bit{true} object is the byte
    // 0x01, not the bits): words of ones, the same bytes. Constant-initialised and const, in
    // .rodata like the first-value buffer: arr(i) = v on a chunk compressed to `true` faults
    // instead of turning that element of every such chunk of every array of T.
    using SecondValueStorage =
        std::conditional_t<is_packed_bit_v<T>,
                           std::array<bits::WordT, const_buffer_size * sizeof(T) / sizeof(bits::WordT)>,
                           std::array<T, const_buffer_size>>;
    alignas(bits::WordT) static inline constinit const SecondValueStorage second_value_buffer_ = []
    {
        SecondValueStorage arr{};
        if constexpr (is_packed_bit_v<T>)
        {
            arr.fill(~bits::WordT{0});
        }
        else
        {
            arr.fill(true);
        }
        return arr;
    }();

  private:
    /*!
     * \brief Negation of is_second_value().
     * \param values Pointer to compare.
     * \return True if values does NOT equal the second constant.
     */
    [[nodiscard]] static bool is_not_second_value(const T* values) noexcept
    {
        return !is_second_value(values);
    }
};

/*!
 * \brief Per-chunk element counters (how many elements currently equal the
 *        first/second constant), zero-cost when EnableCounters is false
 *        (ConditionalCounter collapses to an empty type).
 * \tparam EnableCounters Whether the counters actually exist and count.
 */
template <bool EnableCounters>
class ChunkCounterPolicy
{
  public:
    /// @brief Reset the second-value counter to 0.
    void reset_n_val_eq_second_value() noexcept
    {
        n_val_eq_second_value_ = 0;
    }

    /// @brief Set the second-value counter to an explicit value.
    /// @param count New counter value.
    void set_n_val_eq_second_value(CounterValueT count) noexcept
    {
        n_val_eq_second_value_ = count;
    }

    /// @brief Whether every element in the chunk currently equals the second
    ///        constant (the chunk is a candidate for type-2 compression).
    /// @param size Chunk geometry; defaults to the compile-time size (callers that know the
    ///             runtime geometry, e.g. under DynamicChunkSize, pass it).
    /// @return true if n_val_eq_second_value_ == size.
    [[nodiscard]] bool is_full_second_value(unsigned int size = static_chunk_size) const noexcept
    {
        return static_cast<CounterValueT>(n_val_eq_second_value_) == size;
    }

    /// @brief Increment the second-value counter (one more element now
    ///        equals the second constant).
    void inc_n_val_eq_second_value() noexcept
    {
        ++n_val_eq_second_value_;
    }

    /// @brief Decrement the second-value counter (one fewer element now
    ///        equals the second constant).
    void dec_n_val_eq_second_value() noexcept
    {
        --n_val_eq_second_value_;
    }

    /// @brief Increment the first-value counter (one more element now
    ///        equals the first constant).
    void inc_n_val_eq_first_value() noexcept
    {
        ++n_val_eq_first_value_;
    }

    /// @brief Decrement the first-value counter (one fewer element now
    ///        equals the first constant).
    void dec_n_val_eq_first_value() noexcept
    {
        --n_val_eq_first_value_;
    }

    /// @brief Reset the first-value counter to 0.
    void reset_n_val_eq_first_value() noexcept
    {
        n_val_eq_first_value_ = 0;
    }

    /// @brief Set the first-value counter to an explicit value.
    /// @param count New counter value.
    void set_n_val_eq_first_value(CounterValueT count) noexcept
    {
        n_val_eq_first_value_ = count;
    }

    /// @brief Whether every element in the chunk currently equals the first
    ///        constant (the chunk is a candidate for type-1 compression).
    /// @param size Chunk geometry; see is_full_second_value().
    /// @return true if n_val_eq_first_value_ == size.
    [[nodiscard]] bool is_full_first_value(unsigned int size = static_chunk_size) const noexcept
    {
        return static_cast<CounterValueT>(n_val_eq_first_value_) == size;
    }

    /// @brief Current first-value counter.
    /// @return Number of elements currently equal to the first constant.
    [[nodiscard]] CounterValueT get_n_first_value() const noexcept
    {
        return static_cast<CounterValueT>(n_val_eq_first_value_);
    }

    /// @brief Current second-value counter.
    /// @return Number of elements currently equal to the second constant.
    [[nodiscard]] CounterValueT get_n_second_value() const noexcept
    {
        return static_cast<CounterValueT>(n_val_eq_second_value_);
    }

  private:
    /// @brief Reset both counters to 0.
    void reset_n_val_eq_value() noexcept
    {
        reset_n_val_eq_first_value();
        reset_n_val_eq_second_value();
    }

    // [[no_unique_address]] and two distinct tags: when disabled both counters are empty and
    // share offset 0, so the policy is empty and `values` stays at offset 0 (see
    // ChunkCounterPolicy for the padding this saves).
    [[no_unique_address]] ConditionalCounter<EnableCounters, 0> n_val_eq_first_value_;
    [[no_unique_address]] ConditionalCounter<EnableCounters, 1> n_val_eq_second_value_;
};
/**
 * @brief zero_or_value's OpenMP-only surface: per-thread materialisation and clearing.
 *
 * @details A serial build has no thread ranks, no CAS window and no per-thread
 *          free-lists, and maintains per-chunk element counters that the parallel
 *          path does not; each specialisation declares exactly the verbs its mode
 *          has (as ChunkThreadPolicy does for zero). Sits between
 *          zero_or_value::ChunkFastCompPolicy and SecondValueChunkBase, so zero_or_value inherits both through one
 * path.
 *
 * @tparam T       stored element type
 * @tparam Derived CRTP derived chunk type (zero_or_value::Chunk<T>)
 * @tparam Enabled build_config::threaded
 */
template <typename T, typename Derived, bool Enabled = build_config::threaded>
class ChunkThreadPolicy : public SecondValueChunkBase<T, Derived>
{
  public:
    using Base      = SecondValueChunkBase<T, Derived>;
    using BaseSpec  = ChunkSpec<T>;
    using Manager   = TypeState<Chunk, T>;
    using ArrayInfo = SecondValueInfo<T>;

    using Base::first_value;
    using Base::is_bool;
    using Base::is_not_bool;
    using Base::values_;

    /// @brief Array-new for chunks: allocates and points every chunk at the
    ///        first constant (init_chunks_const_val).
    /// @warning `new zero_or_value::Chunk<T>[n]` runs the default constructors after this, which
    ///          overwrite that initialisation; it only matters for placement-new
    ///          arrays. The library never array-news a chunk (zero::Array* use a
    ///          std::vector<ChunkType>).
    void* operator new[](std::size_t sz);
    /// @brief Matching array-delete.
    void operator delete[](void* ptr);

    /*!
     * \brief Materialise this chunk's buffer (allocate + init), for a
     *        specific thread. Non-bool only.
     * \param need_set_second_value True to pre-fill with the second value, false for first_value.
     * \param array_info (second_value, index, ...) tuple of the owning array.
     * \param thr_rank Calling thread's rank (selects the allocator pool).
     */
    void
    create_value(this Derived& self, bool need_set_second_value, const ArrayInfo& array_info, int thr_rank) noexcept;

    /*!
     * \brief Bool specialization of create_value().
     * \param need_set_second_value True to pre-fill with `true`, false for first_value.
     * \param thr_rank Calling thread's rank (selects the allocator pool).
     */
    void create_value_bool(this Derived& self, bool need_set_second_value, int thr_rank) noexcept;

    /*!
     * \brief create_value() with the calling thread's rank (get_thr_rank_fast()).
     *        Non-bool only (a compile error otherwise).
     * \param need_set_second_value True to pre-fill with the second value, false for first_value.
     * \param array_info (second_value, index, ...) tuple of the owning array.
     */
    void create_value(this Derived& self, bool need_set_second_value, const ArrayInfo& array_info) noexcept;

    /*!
     * \brief create_value_bool() with the calling thread's rank. Bool only (a
     *        compile error otherwise).
     * \param need_set_second_value True to pre-fill with `true`, false for first_value.
     */
    void create_value_bool(this Derived& self, bool need_set_second_value) noexcept;

    /*!
     * \brief Install the constant and release the old buffer (every compression path).
     * \param const_index 0 for the first constant, non-zero for the second.
     * \param second_index Index of the second constant (unused when const_index == 0).
     * \param thr_rank Calling thread's rank (selects the allocator pool).
     */
    void block_clear(this Derived& self, int const_index, int second_index, int thr_rank);

    /*!
     * \brief Compress this chunk to a constant, for a specific thread. Non-bool.
     *        Called by make_block_compression_impl()'s clear_func.
     * \param const_index 0 for the first constant, non-zero for the second at `second_index`.
     * \param second_index Index of the second constant (unused when const_index == 0).
     * \param thr_rank Calling thread's rank (selects the allocator pool).
     * \pre The chunk is materialised -- compressing an already-constant chunk would
     *      release a shared constant block. Checked by check_not_constant_before_clear().
     */
    void compress_to_constant(this Derived& self, int const_index, int second_index, int thr_rank)
    {
        self.Base::check_not_constant_before_clear(const_index, second_index);
        self.block_clear(const_index, second_index, thr_rank);
    }

    /*!
     * \brief Bool counterpart of the 3-arg compress_to_constant().
     * \param const_index 0 for the first constant, non-zero for the second.
     * \param thr_rank Calling thread's rank.
     */
    void compress_to_constant_bool(this Derived& self, int const_index, int thr_rank);

    /*!
     * \brief Compress this chunk to a constant, with the calling thread's rank.
     * \param const_index 0 for the first constant, non-zero for the second at `second_index`.
     * \param second_index Index of the second constant (unused when const_index == 0).
     */
    void compress_to_constant(this Derived& self, int const_index, int second_index)
    {
        self.compress_to_constant(const_index, second_index, CHUNK_PMP_THREAD_RANK);
    }

    /*!
     * \brief Release this chunk's buffer to @p thr_rank's pool and point it at the
     *        first constant, WITHOUT counting a compression: the re-chunk rebuild
     *        releasing an old chunk it has transcribed (as zero::Chunk::release_buffer).
     * \param second_index      the array's second-value index (the chunk is not compressed
     *                 to it: the caller checked owns_live_buffer())
     * \param thr_rank rank whose pool receives the buffer
     * \pre The chunk owns a live buffer, and the array is quiescent (no writer, no
     *      pass): the refill's source.
     */
    void release_buffer(this Derived& self, int second_index, int thr_rank);

  private:
    /// @brief Point @p count freshly allocated chunks at the first constant.
    /// @details Parallel past 500 chunks, and only from OUTSIDE a parallel region. Inside
    ///          one it stays on the calling thread: only that thread allocates, and an
    ///          orphaned `omp for` would hang waiting for the others. Shared by the
    ///          variants (chunk_array_new::init_chunks).
    static void init_chunks_const_val(Chunk<T>* chunks, std::size_t count) noexcept
    {
        chunk_array_new::init_chunks(chunks, count, [](Chunk<T>& chunk) { chunk.init_after_constructor(); });
    }

    /**
     * \brief Shared body of create_value() and create_value_bool().
     * \tparam IsBoolCas true to publish with compare_and_swap_bool, false with
     *         the indexed compare_and_swap -- selected here, NOT passed as a
     *         lambda; see the definition for why that is load-bearing.
     * \tparam InitFn callable (T*) pre-filling the allocated block.
     */
    template <bool IsBoolCas, typename InitFn>
    void create_value_impl(this Derived& self,
                           int           thr_rank,
                           InitFn&&      init_func,
                           int           second_index,
                           bool          need_set_second_value) noexcept;

    /*!
     * \brief Compress this chunk to its second constant at index `second_index`
     *        (OpenMP/deferred-queue algorithm). Non-bool.
     * \param second_index Index of the second constant to compress to.
     * \param thr_rank Calling thread's rank.
     */
    void clear(this Derived& self, int second_index, int thr_rank)
    {
        self.Base::clear_impl(second_index, thr_rank);
    }
};

/**
 * @brief Serial specialisation: no rank, no CAS, and the element counters to reset.
 * @tparam T       stored element type
 * @tparam Derived CRTP derived chunk type (zero_or_value::Chunk<T>)
 */
template <typename T, typename Derived>
class ChunkThreadPolicy<T, Derived, false> : public SecondValueChunkBase<T, Derived>
{
  public:
    using Base      = SecondValueChunkBase<T, Derived>;
    using BaseSpec  = ChunkSpec<T>;
    using ArrayInfo = SecondValueInfo<T>;

    using Base::first_value;
    using Base::is_bool;
    using Base::is_not_bool;
    using Base::values_;

    /*!
     * \brief Materialise this chunk's buffer (allocate + init). Serial: no thr_rank.
     *        Non-bool only.
     * \param need_set_second_value True to pre-fill with the second value, false for first_value.
     * \param array_info (second_value, index, ...) tuple of the owning array.
     */
    void create_value(this Derived& self, bool need_set_second_value, const ArrayInfo& array_info) noexcept;

    /*!
     * \brief Bool specialization of create_value() (serial builds).
     * \param need_set_second_value True to pre-fill with `true`, false for first_value.
     */
    void create_value_bool(this Derived& self, bool need_set_second_value) noexcept;

    /*!
     * \brief Compress this chunk to a constant (serial/counter algorithm: eager, no queue).
     * \param const_index 0 for the first constant, non-zero for the second at `second_index`.
     * \param second_index Index of the second constant (unused when const_index == 0, and for bool).
     * \pre The chunk is materialised (bool: one second value, no index).
     */
    void compress_to_constant(this Derived& self, int const_index, int second_index)
        pre(self.materialised_at(second_index));

    /*!
     * \brief Install the constant and free the old buffer outright (no rank pool);
     *        resets the per-chunk element counters.
     * \param const_index 0 for the first constant, non-zero for the second.
     * \param second_index Index of the second constant (unused when const_index == 0).
     */
    void block_clear(this Derived& self, int const_index, int second_index, int /*thr_rank*/);

  private:
    /**
     * \brief Shared body of the two serial create_value entry points: they
     *        differ only in how the second-value fill is spelled.
     * \tparam Init2ndFn callable (T*) filling the block with the second value.
     */
    template <typename Init2ndFn>
    void create_value_serial_impl(this Derived& self, bool need_set_second_value, Init2ndFn&& init_2nd) noexcept;

    /// @brief The precondition of compress_to_constant(): the chunk is
    ///        materialised -- written() for a bool chunk (one second value, no
    ///        index), written(@p second_index) otherwise. Each form static_asserts on
    ///        the other kind of chunk, so the choice is made at compile time.
    [[nodiscard]] bool materialised_at(this const Derived& self, int second_index) noexcept;
};

/// @brief zero_or_value's batched candidate queue and block compression (fast-block builds).
template <typename T, typename Derived, bool Enabled>
class ChunkFastCompPolicy : public ChunkSpec<T>, public ChunkThreadPolicy<T, Derived>
{
  public:
    using Manager  = TypeState<Chunk, T>;
    using Base     = SecondValueChunkBase<T, Derived>;
    using BaseSpec = ChunkSpec<T>;

    using Base::first_value;
    using Base::values_;

    // Local aliases, as ChunkFastCompPolicy carries its own rather than reaching into Derived.
    // (chunk, chunk_index, array_id, n_elems) -- n_elems is the chunk's OWN geometry, carried
    // from the candidate queue so the clear loop can pin the thread to it before freeing.
    using CandidateTuples = std::vector<std::tuple<Chunk<T>*, int, int, unsigned int>>;
    using ArrayInfo       = SecondValueInfo<T>;

    /**
     * @brief Scans all threads to see if any chunk is marked for compression with a specific value.
     */
    static bool has_queued(T second_value, int max_thr);

    /**
     * @brief Boolean specific version of the compression check.
     */
    static bool has_queued_bool(int max_thr)
    {
        // bool's second value is always `true`.
        return has_queued(static_cast<T>(true), max_thr);
    }


    /**
     * @brief CAS a chunk's second-value slot from its expected constant state
     *        to a newly materialised buffer.
     * @param values_loc New buffer to install on success.
     * @param second_index Index used to resolve the expected second-value constant.
     * @param expected_second_value Whether the expected current state is the
     *                             second constant (vs the first).
     * @return true on failure (caller owns values_loc), false on success.
     */
    [[nodiscard]] bool
    compare_and_swap(this Derived& self, T* values_loc, int second_index, bool expected_second_value) noexcept;

    /**
     * @brief Bool path of compare_and_swap() -- no second_index (bool has a single shared array).
     * @param values_loc New buffer to install on success.
     * @param expected_second_value Whether the expected current state is the second constant.
     * @return true on failure (caller owns values_loc), false on success.
     */
    [[nodiscard]] bool compare_and_swap_bool(this Derived& self, T* values_loc, bool expected_second_value) noexcept;

    /**
     * @brief Compress every non-bool candidate chunk of (thr_rank, array_info's second value).
     * @param thr_rank Thread whose candidate list to drain.
     * @param array_info (second_value, ...) identifying the candidate list.
     * @param trigger_proxy Owning proxy, or nullptr for the thread-only sweep.
     */
    static void make_block_compression(int thr_rank, const ArrayInfo& array_info, Proxy<T>* trigger_proxy);

    /**
     * @brief Bool specialization of make_block_compression().
     * @param thr_rank Thread whose candidate list to drain.
     * @param trigger_proxy Owning proxy, or nullptr for the thread-only sweep.
     */
    static void make_block_compression_bool(int thr_rank, Proxy<T>* trigger_proxy);

    /**
     * @brief Thread-only sweep: drain every second_value candidate list of thr_rank.
     * @param thr_rank Thread whose candidate lists to drain.
     */
    static void make_block_compression(int thr_rank);

    // --- queue-driven compression ------------------------------------------
    // The false specialisation below has no queue and declares none of it.

    /*!
     * \brief Drain the compression-candidate queue for the given second
     *        value, across all threads.
     * \param array_info (second_value, index, ...) identifying the candidate list.
     * \param apply true: compress the constant candidates; false: walk only.
     */
    static void compress_queued(const ArrayInfo& array_info, bool apply);

    /*!
     * \brief Bool specialization of compress_queued().
     * \param apply true: compress the constant candidates; false: walk only.
     */
    static void compress_queued_bool(bool apply);

    /// @brief One rank's share of compress_queued() for one second
    ///        value: the body its region runs on each thread. Public for
    ///        TypeStateRegistry's single sweep region (TypeState::sweep_rank).
    static void compress_sweep_rank(int thr_rank, const ArrayInfo& array_info, bool apply)
    {
        compress_rank_queue(thr_rank, array_info, apply);
    }
    /// @brief Bool twin of compress_sweep_rank().
    static void compress_sweep_rank_bool(int thr_rank, bool apply)
    {
        compress_rank_queue_bool(thr_rank, apply);
    }

    /*!
     * \brief Per-candidate step of compress_rank_queue(): re-scans THIS
     *        chunk's live content (the queue entry alone is not trusted) and, when
     *        @p apply, compresses it via compress_to_constant() if still uniform.
     * \param thr_rank Calling thread's rank (for compress_to_constant()).
     * \param array_info (second_value, ...) identifying the constant and index to test.
     * \param apply The scan always runs; compression only when true.
     * \param n_elems Element count of this chunk (the owning array's geometry).
     */
    void compress(this Derived& self, int thr_rank, const ArrayInfo& array_info, bool apply, ChunkElems n_elems);

  private:
    static constexpr bool is_bool     = is_bool_like_v<T>; // bool and Bit (bit.h)
    static constexpr bool is_not_bool = !is_bool;

    /**
     * @brief Checks if the per-thread compression candidate map is empty.
     */
    [[nodiscard]] static bool no_candidates() noexcept
    {
        return Manager::zero_or_value_candidates_map_thr.empty() ||
               Manager::zero_or_value_candidates_map_thr[0].empty();
    }

    /**
     * @brief Per-(thread, second_value) list of chunks marked as compression
     *        candidates.
     * @param thr Thread rank whose candidate list to fetch.
     * @param second_value The type-2 constant these chunks are candidates for.
     * @return Reference to the (thr, second_value) candidate list.
     */
    static CandidateList<Chunk, T>& candidates_of_thread(int thr, InT<T> second_value) noexcept;

    /**
     * @brief Core compression sweep: drain the candidate list of one (thread,
     *        second_value), RELEASE the buffer of every candidate found constant,
     *        and clear the list.
     * @tparam FillFunc Fills the two candidate buckets (type-1/type-2).
     * @tparam ClearFunc Clears one candidate chunk's constant slot.
     * @param thr_rank Thread whose candidate list to drain.
     * @param second_value The constant value candidates are being compressed to.
     * @param trigger_proxy Owning proxy (null for the thread-only sweep); pins the active chunk
     *               size and runs the compression-manager start/finish protocol.
     * @param fill_func Fills the candidate buckets (bool vs non-bool).
     * @param clear_func Clears one candidate's slot (bool vs non-bool).
     */
    template <typename FillFunc, typename ClearFunc>
    static void make_block_compression_impl(int         thr_rank,
                                            T           second_value,
                                            Proxy<T>*   trigger_proxy,
                                            FillFunc&&  fill_func,
                                            ClearFunc&& clear_func);

    /*!
     * \brief Per-thread half of compress_queued(): drain only
     *        thread `thr_rank`'s candidate queue for the given second value.
     * \param thr_rank Thread whose candidate queue to drain.
     * \param array_info (second_value, ...) identifying the candidate list.
     * \param apply true: compress the constant candidates; false: walk only.
     */
    static void compress_rank_queue(int thr_rank, const ArrayInfo& array_info, bool apply);

    /*!
     * \brief Bool specialization of compress_rank_queue().
     * \param thr_rank Thread whose candidate queue to drain.
     * \param apply true: compress the constant candidates; false: walk only.
     */
    static void compress_rank_queue_bool(int thr_rank, bool apply);

    /**
     * \brief Shared body of the two compress_rank_queue entry
     *        points: they differ only in the map key and the per-chunk compress.
     *
     * The candidate is compressed BEFORE its "already queued" flag is cleared;
     * see the definition for why that order is the safe one.
     *
     * \tparam CompressFn callable (ChunkType*, ChunkElems count).
     */
    template <typename CompressFn>
    static void compress_rank_queue_impl(int thr_rank, InT<T> key, CompressFn&& compress_one);

    /*!
     * \brief Bool specialization of compress().
     * \param thr_rank Calling thread's rank (for compress_to_constant_bool()).
     * \param apply The scan always runs; compression only when true.
     * \param n_elems Element count of this chunk (the owning array's geometry).
     */
    void compress_bool(this Derived& self, int thr_rank, bool apply, ChunkElems n_elems);

    /**
     * \brief Shared body of compress() and compress_bool(): they differ only in
     *        how the second value is obtained and which compress_to_constant overload
     *        applies it.
     * \tparam SecondValueFunc Nullary callable returning the second value.
     * \tparam ClearFunc callable (int const_index).
     */
    template <typename SecondValueFunc, typename ClearFunc>
    void compress_impl(this Derived&   self,
                       bool            apply,
                       ChunkElems      n_elems,
                       SecondValueFunc get_second_value,
                       ClearFunc&&     clear_one);

    /**
     * \brief Shared body of the two classify_rank_candidates entry
     *        points: they differ only in the map key and the per-chunk scan.
     * \tparam ScanFn callable (ChunkType*, chunk_index, array_id, ChunkElems count).
     */
    template <typename ScanFn>
    static void classify_rank_candidates_impl(int thr_rank, InT<T> key, ScanFn&& scan_one);

    /*!
     * \brief Sort thread `thr_rank`'s queued candidates into the two
     *        make_block_compression_impl() buckets, each chunk re-assessing itself
     *        (classify_candidate()).
     * \param thr_rank Thread whose candidate list to distribute.
     * \param compressible_to_first Output: candidates confirmed uniform on the first constant.
     * \param compressible_to_second Output: candidates confirmed uniform on the second constant.
     * \param array_info (second_value, ...) identifying the candidate list.
     */
    static void classify_rank_candidates(int              thr_rank,
                                         CandidateTuples& compressible_to_first,
                                         CandidateTuples& compressible_to_second,
                                         const ArrayInfo& array_info);

    /*!
     * \brief Bool specialization of classify_rank_candidates().
     * \param thr_rank Thread whose candidate list to distribute.
     * \param compressible_to_first Output: candidates confirmed uniform on the first constant.
     * \param compressible_to_second Output: candidates confirmed uniform on the second constant.
     */
    static void classify_rank_candidates_bool(int              thr_rank,
                                              CandidateTuples& compressible_to_first,
                                              CandidateTuples& compressible_to_second);

    /*!
     * \brief Re-scan THIS chunk's live content and, if now uniform on the first and/or
     *        second constant, append it to the matching bucket. Called once per
     *        candidate by classify_rank_candidates().
     * \tparam SecondValueFunc Callable returning the second constant.
     * \param compressible_to_first Output bucket for "uniform on the first constant".
     * \param compressible_to_second Output bucket for "uniform on the second constant".
     * \param chunk_index This chunk's index within its array.
     * \param array_id Which array this chunk belongs to.
     * \param get_second_value Supplies the second constant to compare against.
     * \param check_second_value Whether to test the second constant (skipped when the
     *                        chunk is already known to hold it).
     * \param n_elems Element count of this chunk (the owning array's geometry).
     */
    template <typename SecondValueFunc>
    void classify_candidate_impl(this Derived&     self,
                                 CandidateTuples&  compressible_to_first,
                                 CandidateTuples&  compressible_to_second,
                                 int               chunk_index,
                                 int               array_id,
                                 SecondValueFunc&& get_second_value,
                                 bool              check_second_value,
                                 ChunkElems        n_elems);

    /*!
     * \brief Non-bool wrapper around classify_candidate_impl() that
     *        supplies the second constant from `array_info`.
     * \param compressible_to_first Output bucket for "uniform on the first constant".
     * \param compressible_to_second Output bucket for "uniform on the second constant".
     * \param array_info (second_value, ...) tuple supplying the second constant.
     * \param chunk_index This chunk's index within its array.
     * \param array_id Which array this chunk belongs to.
     * \param n_elems Element count of this chunk (the owning array's geometry).
     */
    void classify_candidate(this Derived&    self,
                            CandidateTuples& compressible_to_first,
                            CandidateTuples& compressible_to_second,
                            const ArrayInfo& array_info,
                            int              chunk_index,
                            int              array_id,
                            ChunkElems       n_elems);

    /*!
     * \brief Bool wrapper around classify_candidate_impl() (the second
     *        constant is always `true` for bool).
     * \param compressible_to_first Output bucket for "uniform on the first constant".
     * \param compressible_to_second Output bucket for "uniform on the second constant".
     * \param chunk_index This chunk's index within its array.
     * \param array_id Which array this chunk belongs to.
     * \param n_elems Element count of this chunk (the owning array's geometry).
     */
    void classify_candidate_bool(this Derived&    self,
                                 CandidateTuples& compressible_to_first,
                                 CandidateTuples& compressible_to_second,
                                 int              chunk_index,
                                 int              array_id,
                                 ChunkElems       n_elems)
    {
        self.classify_candidate_impl(
            compressible_to_first, compressible_to_second, chunk_index, array_id, [] { return true; },
            self.is_not_second_value(), n_elems);
    }
};

/// @brief zero_or_value::ChunkFastCompPolicy with fast block compression compiled out:
///        no candidate list, so every query answers "empty" and every pass
///        is a no-op.
template <typename T, typename Derived>
class ChunkFastCompPolicy<T, Derived, false> : public ChunkThreadPolicy<T, Derived>, public ChunkSpec<T>
{
  public:
    /// (chunk, chunk_index, array_id, n_elems); see the true specialisation.
    using CandidateTuples = std::vector<std::tuple<Chunk<T>*, int, int, unsigned int>>;
    /// (second value, its index in the shared value table, array_id).
    using ArrayInfo = SecondValueInfo<T>;

    /// @name No-op counterparts of the true specialization's queries and passes
    ///       (same pattern as ChunkFastCompPolicy<T, Derived, false>)
    /// @{
    static bool has_queued(T /*second_value*/, int /*max_thr*/)
    {
        return false;
    }
    static bool has_queued_bool(int /*max_thr*/)
    {
        return false;
    }

    static void make_block_compression(int /*thr_rank*/, const ArrayInfo& /*array_info*/, Proxy<T>* /*trigger_proxy*/)
    {
    }

    static void make_block_compression_bool(int /*thr_rank*/, Proxy<T>* /*trigger_proxy*/) {}

    static void make_block_compression(int /*thr_rank*/) {}
    /// @}

  private:
    /// @name Empty candidate lists
    /// @{
    [[nodiscard]] static bool no_candidates() noexcept
    {
        return true;
    }
    /// @}

    /// @name No-op compression passes
    /// @{
    template <typename FillFunc, typename ClearFunc>
    static void make_block_compression_impl(int /*thr_rank*/,
                                            T /*second_value*/,
                                            Proxy<T>* /*trigger_proxy*/,
                                            FillFunc&& /*fill_func*/,
                                            ClearFunc&& /*clear_func*/)
    {
    }

    /// @}
};

/*!
 * \brief Block compression class (power of 2) 2 values automatic detection
 */
template <typename T>
// no move operations on purpose -- a move falls back to
// the copy, which carries the per-chunk state the way the copy constructor documents.
// NOLINTNEXTLINE(cppcoreguidelines-special-member-functions)
class Chunk : public ChunkCounterPolicy<chunk_config::use_compression_with_counter>,
              public ChunkFastCompPolicy<T, Chunk<T>, chunk_config::use_fast_block_compression>
{
  public:
    friend class Proxy<T>;
    friend class SecondValueChunkBase<T, Chunk>;

    using Base     = SecondValueChunkBase<T, Chunk>;
    using BaseSpec = ChunkSpec<T>;

    using ChunkType              = Chunk;
    using CompressionManagerType = CompressionManager<T, ChunkType>;

    using Base::allocator_data;
    using Base::first_value;
    using Base::values_;

    using CounterPolicy =
        ChunkCounterPolicy; ///< The counter base, zero_or_value::ChunkCounterPolicy<use_compression_with_counter>.

    using FastCompPolicy = ChunkFastCompPolicy<T, Chunk, chunk_config::use_fast_block_compression>;
    using ThreadPolicy   = ChunkThreadPolicy<T, Chunk, build_config::threaded>;

    // Both ThreadPolicy specialisations declare these (with mode-specific
    // signatures); the in-class bodies below call them unqualified.
    using ThreadPolicy::block_clear;
    using ThreadPolicy::compress_to_constant;
    using ThreadPolicy::create_value;
    using ThreadPolicy::create_value_bool;

    using CandidateTuples = std::vector<std::tuple<Chunk*, int, int>>;

    using Manager = TypeState<Chunk, T>;
    // (second value, index, array_id). Redeclared here on purpose: the policy
    // bases declare the same name, and this one hides theirs so zero_or_value's own
    // members see one type. It must stay THEIR type -- checked below.
    using ArrayInfo = SecondValueInfo<T>;

    // Statistics variant tag (CHUNK_STATS): 1 = zero_or_value.
    static constexpr int stat_variant = 1;

    /*!
     * \brief Default constructor.
     */
    Chunk() = default;
    /*!
     * \brief Default destructor.
     */
    ~Chunk() = default;

    /// @brief Get reference to the chunk manager (static access)
    /// @return Reference to the Manager static instance
    /// @details On the class, not on the threaded policy: ChunkBase::release_to_owner()
    ///          names self.get_manager() in every build (unreachable serially but
    ///          must compile).
    ///
    ///          An `inline static` member, NOT a function-local static: the lazy guard's
    ///          first init can happen from compress() inside an OpenMP region and
    ///          deadlock threads on __cxa_guard_acquire. An inline static is built during
    ///          static init, before any thread. The manager ctor is trivial.
    static auto& get_manager() noexcept
    {
        return *s_manager_;
    }

    /**
     * @brief Copy constructor: copies the values pointer (shallow) AND the
     *        zero_or_value::ChunkCounterPolicy counters.
     * @param other Chunk to copy from.
     * @warning The counter base MUST be copied: default-constructed, the counters restart
     *          at 0 and can no longer reach `size`, so the chunk's compression is missed
     *          for good. This ctor also suppresses the implicit move, so every
     *          std::vector<zero_or_value::Chunk> reallocation goes through it. Same rule as zero
     *          (zero_chunk.h). `values` is atomic and is copied by hand.
     */
    Chunk(const Chunk& other);

    /**
     * @brief Copy assignment: copies the values pointer (shallow) AND the counters.
     * @param other Chunk to copy from.
     * @return *this.
     * @see Chunk(const Chunk&) for why the counters must follow `values`.
     */
    Chunk<T>& operator=(const Chunk<T>& other);

    /*!
     * \brief Point this chunk's values at the shared first-constant buffer
     *        (compress to first_value).
     */
    void init_to_first_value() noexcept
    {
        values_ = Base::first_value_ptr();
    }

    /*!
     * \brief Initializes internal pointers after construction.
     */
    void init_after_constructor();

    /*!
     * \brief Non-bool: point this chunk's values at the requested constant.
     * \param const_index 0 for the first constant, non-zero for the second at `second_index`.
     * \param second_index Index of the second constant (unused when const_index == 0).
     */
    void init_values_const_val(int const_index, int second_index);

    /*!
     * \brief Bool-only: point this chunk's values at the requested constant.
     * \param const_index 0 for the first constant, non-zero for the
     *                            (single, shared) second constant.
     */
    void init_values_const_val_bool(int const_index);

    /*!
     * \brief Bool-only: whether this chunk is currently materialised (holds
     *        real data, neither constant).
     * \return True if values differs from both the first and second constant.
     */
    [[nodiscard]] bool written() const
        requires is_bool_like_v<T>;

    /*!
     * \brief Whether this chunk owns a real heap buffer that must be
     *        parked/freed at teardown, as opposed to pointing at first_value or
     *        ANY second_value marker.
     * \note clear_core must key on THIS, not written(second_index): a single index misclassifies
     *       chunks compressed at other indices, and their static markers would be
     *       parked/freed as if allocated.
     * \return True if the chunk's values pointer is a live, owned buffer.
     */
    [[nodiscard]] bool owns_live_buffer() const noexcept;

    /*!
     * \brief Non-bool: whether this chunk is currently materialised (holds
     *        real data, neither constant) at second-value index `second_index`.
     * \param second_index Index of the second constant value.
     * \return True if values differs from both constants.
     */
    [[nodiscard]] bool written(int second_index) const;

    /*!
     * \brief Checks whether the chunk IS currently compressed to the second
     *        constant at index `second_index`.
     * \param second_index Index of the second value.
     * \return True if values equals the second constant at second_index.
     */
    [[nodiscard]] bool is_second_value(int second_index) const noexcept;

    /*!
     * \brief Bool-only: checks whether the chunk IS currently compressed to
     *        the (single, shared) second constant.
     * \return True if values equals the second constant.
     */
    [[nodiscard]] bool is_second_value() const noexcept;

    /*!
     * \brief Checks that the chunk does NOT use the second constant at
     *        index `second_index`.
     * \param second_index Index of the second value.
     * \return True if values differs from the second constant at second_index.
     */
    [[nodiscard]] bool is_not_second_value(int second_index) const noexcept;

    /*!
     * \brief Bool-only: negation of is_second_value().
     * \return True if values does NOT equal the (single, shared) second constant.
     */
    [[nodiscard]] bool is_not_second_value() const noexcept;

    /*!
     * \brief Materialise this chunk if it is currently compressed to either
     *        constant; a no-op otherwise (already materialised).
     * \param array_info (second_value, ...) tuple describing the target state.
     */
    void alloc_chunk(const ArrayInfo& array_info);

    /// @brief alloc_chunk(): is the chunk compressed to its array's second
    ///        value (bool: to `true`) rather than to the first constant?
    [[nodiscard]] bool alloc_from_second_value(const ArrayInfo& array_info) const noexcept;

    /// @brief alloc_chunk(), counter builds: the chunk just materialised
    ///        holds a full count of the constant it was filled with, as
    ///        Proxy::ensure_writable_storage() records it.
    void alloc_set_counter([[maybe_unused]] bool from_second) noexcept;

    /*!
     * \brief Per-thread variant of alloc_chunk().
     * \param array_info (second_value, ...) tuple describing the target state.
     * \param thr_rank Calling thread's rank (ignored in serial builds).
     */
    void alloc_chunk(const ArrayInfo& array_info, [[maybe_unused]] int thr_rank);

    static_assert(
        std::is_same_v<ArrayInfo,
                       typename ChunkFastCompPolicy<T, Chunk<T>, chunk_config::use_fast_block_compression>::ArrayInfo>,
        "zero_or_value::Chunk::array_info_t must be the policies' array_info_t");

    // --- where the rest of zero_or_value lives ----------------------------------
    // Materialisation and clearing (create_value*, clear*, block_clear) are on
    // zero_or_value::ChunkThreadPolicy, one specialisation per mode; the queue-driven compression
    // (compress*, fill_list*, compress_queued*) is on
    // zero_or_value::ChunkFastCompPolicy<T, zero_or_value::Chunk, true>, next to make_block_compression.

  private:
    static constexpr bool is_bool     = is_bool_like_v<T>; // bool and Bit (bit.h)
    static constexpr bool is_not_bool = !is_bool;

    /*!
     * \brief Stores a pointer to the chunk's values.
     * \param ptr Pointer to store.
     */
    void values_store(T* ptr) noexcept;

    /*!
     * \brief Attempt to atomically compress the chunk to either first_value or
     *        second_value(second_index).
     * \param const_index 0 to target first_value, non-zero for the second at `second_index`.
     * \param second_index Index of the second constant (unused when const_index == 0).
     * \return nullptr if the chunk was already compressed or another thread
     *         won the race (caller must not free anything); otherwise the
     *         old pointer, which the caller now owns and must free/recycle.
     */
    [[nodiscard]] T* try_mark_const_and_get_old(this auto& self, int const_index, int second_index);

    /*!
     * \brief Bool-only: whether the chunk is currently compressed to EITHER
     *        constant (first value or second value).
     * \return true if the chunk is compressed to either constant.
     */
    [[nodiscard]] bool is_constant() const noexcept;

    /*!
     * \brief Whether the chunk is currently compressed to EITHER constant
     *        (first value or second value). Valid for bool too: `second_index` is then ignored.
     * \param second_index Index of the second constant (used only for non-bool chunks).
     * \return true if the chunk is compressed to either constant.
     */
    [[nodiscard]] bool is_constant(int second_index) const noexcept;

    static inline constinit internal::LazyImmortal<Manager> s_manager_;
};

} // namespace zero_or_value

} // end namespace shrink_array

#include "chunk/internal/zero_or_value_chunk_inline.h" // the template bodies
