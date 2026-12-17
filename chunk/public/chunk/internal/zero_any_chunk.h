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

#include <cstddef>     // std::size_t
#include <cstdint>     // uint32_t / uintptr_t (the ring-log chunk id)
#include <tuple>       // the candidate-list entries
#include <type_traits> // std::is_same_v (concurrent-ops base)
#include <vector>      // std::vector
#include <optional>    // std::nullopt

#include "fast_allocators/internal/raw_memory.h"    // address_bits
#include "chunk/config.h"                           // build_config::threaded, chunk_config
#include "chunk/internal/chunk_traits.h"            // ChunkTraits<Derived>::ManagerType (ChunkImpl, ChunkThreadPolicy)
#include "chunk/internal/invariant_check.h"         // invariant_failed
#include "chunk/internal/second_value_registry.h"   // SecondValueRegistry, SecondValueRef
#include "chunk/internal/pmp_chunk.h"               // CHUNK_PMP_THREAD_RANK
#include "chunk/internal/ring_log_debug.h"          // ScopedRingLog, ring_log_* (RING_LOG builds)
#include "chunk/internal/chunk_size_policy.h"       // ChunkElems
#include "chunk/internal/const_slot.h"              // ConstSlot, const_slot_of
#include "chunk/internal/second_value_chunk_base.h" // SecondValueChunkBase
#include "chunk/internal/chunk_stats.h"             // inc_chunk_write

#include "chunk/internal/chunk_tuples.h"    // ZeroAnyCompOf, CandidateList
#include "chunk/internal/immortal.h"        // Immortal / LazyImmortal: statics safe for global arrays
#include "chunk/internal/chunk_array_new.h" // chunk_array_new::init_chunks (init_chunks_const_val)


namespace shrink_array
{
// Forward declaration: only named here, in contexts that depend on T. The
// definition (chunk/internal/compression_manager.h) comes with the _inline tails.
template <typename T, typename ChunkT>
struct CompressionManager;

namespace zero_any
{

template <typename T>
class Proxy;

} // namespace zero_any

template <template <typename> typename ChunkT, typename T>
class TypeState;


namespace zero_any
{

// ─── Concurrent (OMP) chunk operations extracted from zero_any ──────────────
// CRTP policy base with the lock-free CAS operations of OpenMP builds only: zero_any inherits it
// through the OpenMP specialisation of zero_any::ChunkThreadPolicy, so in a serial build the methods do not
// exist. Reaches zero_any's bases via self() (Base = SecondValueChunkBase, Holder = SecondValueRegistry).
/// @brief zero_any's lock-free CAS operations on `values` (OpenMP builds only).
template <typename T, typename Derived>
class ChunkConcurrentOps
{
  public:
    using Base   = SecondValueChunkBase<T, Derived>;
    using Holder = SecondValueRegistry<T>;

    /// @brief Atomically mark this chunk constant and hand back its old buffer.
    /// @param const_index 0 for the first constant, 1 for the second.
    /// @param second_ptr The shared array to install when @p const_index
    ///        is 1 (find_or_register_second_value's result); ignored for 0.
    [[nodiscard]] T* try_mark_const_and_get_old(this Derived& self, int const_index, T* second_ptr) noexcept;

  protected:
    /// @brief Publish @p values_loc as this chunk's buffer, expecting the
    ///        chunk to still hold @p expected, the constant the caller filled
    ///        @p values_loc from (loaded BEFORE the fill).
    /// @param values_loc the buffer to publish, already filled from @p expected
    /// @param expected the constant the chunk must still point at: the first
    ///        value's buffer or a second value's shared array
    /// @param expected_second_value whether @p expected is a second value (the
    ///        check builds' invariant and the ring log only)
    /// @return true when the swap FAILED (the chunk left @p expected: someone
    ///         else materialised it; the caller recycles @p values_loc), the
    ///         convention of ChunkBase::compare_and_swap_gen().
    [[nodiscard]] bool
    compare_and_swap(this Derived& self, T* values_loc, T* expected, bool expected_second_value) noexcept;

  private:
    static constexpr bool is_not_bool = !std::is_same_v<T, bool>;

    /// @brief Compact identity of this chunk for the ring log: its address past
    ///        the alignment bits. Callers mask it to 24 bits and pack a tag into
    ///        the top byte.
    [[nodiscard]] uint32_t ring_chunk_id(this const auto& obj) noexcept
    {
        return static_cast<uint32_t>(::fast_alloc::address_bits(&obj) >> 4U);
    }
};

// Read-side counterpart of zero_any::ChunkConcurrentOps: lock-free classification of `values`. Needed in
// every build, so mixed into zero_any UNCONDITIONALLY (not gated on threaded).
/// @brief zero_any's lock-free reads of its constant state (first_value / second_value / written), every build.
template <typename T, typename Derived>
class ChunkStateQueries
{
  public:
    using Base   = SecondValueChunkBase<T, Derived>;
    using Holder = SecondValueRegistry<T>;

    /// @brief Is the chunk compressed to a second value (its values pointer
    ///        lies in the second-value region; for bool, IS the flag block)?
    [[nodiscard]] bool is_second_value(this const Derived& self) noexcept;

    /// @brief is_second_value() asked of a pointer the caller already loaded.
    /// @details element_at() must test and read the SAME load: asking the chunk
    ///          loads `values` a second time, and a compressor claiming it in
    ///          between swaps that pointer for a region identifier, which the
    ///          read then indexes as a buffer.
    [[nodiscard]] static bool is_second_value_ptr_of(const T* ptr) noexcept;

    /**
     * @brief The constant a chunk whose values pointer is @p ptr stands for,
     *        read from the registry, for a pointer the caller already loaded.
     *
     * @pre @p ptr satisfies is_second_value_ptr_of().
     * @details Used by ChunkBase::element_at(). Must NOT dereference @p ptr (it names
     *          an identifier, not a buffer): id_of_ptr() is arithmetic, value_of_id()
     *          one load of the value table.
     */
    [[nodiscard]] static T second_value_from_ptr(const T* ptr) noexcept;

    /// @brief Is @p ptr one of the constant arrays (first or a second one)?
    /// @note For a values pointer the caller already loaded -- the pre-store
    ///       guards of the proxy -- where is_constant() would load it again.
    [[nodiscard]] static bool is_constant_ptr(const T* ptr) noexcept;

    /// @brief Materialised (owns a buffer, i.e. compressed to neither constant)?
    [[nodiscard]] bool written(this const Derived& self) noexcept
    {
        return self.values_load() != Base::first_value_ptr() && self.is_not_second_value();
    }

    /// @brief written() reading the values member directly, without the
    ///        atomic load: for a sequential point (the array's stats), where no
    ///        writer or compressor can be publishing.
    [[nodiscard]] bool written_test(this const Derived& self) noexcept
    {
        return self.values_ != Base::first_value_ptr() && self.is_not_second_value();
    }

  protected:
    /// @brief Compressed to either constant?
    [[nodiscard]] bool is_constant(this const Derived& self) noexcept
    {
        return self.Base::is_first_value() || self.is_second_value();
    }

  private:
    static constexpr bool is_not_bool = !std::is_same_v<T, bool>;

    /// @brief Complement of is_second_value().
    [[nodiscard]] bool is_not_second_value(this const Derived& self) noexcept
    {
        return !self.is_second_value();
    }
};

/**
 * @brief zero_any's OpenMP-only surface: per-thread materialisation and clearing.
 *
 * @details A serial build has no thread ranks, no CAS window and no in-flight
 *          compression to wait out, so it materialises and clears a chunk
 *          differently; each specialisation below declares exactly the verbs
 *          its mode has -- the technique of ChunkThreadPolicy / zero_or_value::ChunkThreadPolicy.
 *          The OpenMP specialisation also carries the CAS operations
 *          (zero_any::ChunkConcurrentOps).
 *
 *          Sits between zero_any and SecondValueChunkBase in the inheritance chain.
 *
 * @tparam T       stored element type
 * @tparam Derived CRTP derived chunk type (zero_any::Chunk<T>)
 * @tparam Enabled build_config::threaded
 */
template <typename T, typename Derived, bool Enabled = build_config::threaded>
class ChunkThreadPolicy : public SecondValueChunkBase<T, Derived>, public ChunkConcurrentOps<T, Derived>
{
  public:
    using Base                   = SecondValueChunkBase<T, Derived>;
    using Manager                = ChunkTraits<Derived>::ManagerType;
    using CompressionManagerType = CompressionManager<T, Derived>;

    using Base::is_bool;
    using Base::is_not_bool;
    using Base::values_;

    /// @brief Array-new for chunks: allocates and points every chunk at the
    ///        first constant (init_chunks_const_val).
    /// @warning `new zero_any::Chunk<T>[n]` runs the DEFAULT CONSTRUCTORS after this, overwriting
    ///          that initialisation; it pays off only for a placement-new array. Nothing in
    ///          the library array-news a chunk (zero::Array* hold a std::vector).
    void* operator new[](std::size_t sz);
    /// @brief Matching array-delete.
    void operator delete[](void* ptr);

    /*!
     * \brief Materialise this chunk's buffer (allocate + fill + CAS-publish),
     *        for a specific thread. Non-bool only.
     * \param need_set_second_value True to pre-fill with the second value, false for first_value.
     * \param second_value_slot      The chunk's second value; read only when the flag is set.
     * \param thr_rank              Rank whose allocator provides the buffer.
     */
    void
    create_value(this Derived& self, bool need_set_second_value, SecondValueRef<T> second_value_slot, int thr_rank);

    /*!
     * \brief Bool specialization of create_value().
     * \param need_set_second_value Fill value -- true for the second constant, false for the first.
     * \param thr_rank              Rank whose allocator provides the buffer.
     */
    void create_value_bool(this Derived& self, bool need_set_second_value, int thr_rank);

    /// @brief create_value() on the calling thread's rank.
    void create_value(this Derived& self, bool need_set_second_value, SecondValueRef<T> second_value_slot)
    {
        self.create_value(need_set_second_value, second_value_slot, get_thr_rank_fast());
    }

    /// @brief create_value_bool() on the calling thread's rank.
    void create_value_bool(this Derived& self, bool need_set_second_value)
    {
        self.create_value_bool(need_set_second_value, get_thr_rank_fast());
    }

    /*!
     * \brief Compress this chunk back to a constant, if it is materialised.
     * \param const_slot     Slot of the per-chunk type table to update.
     * \param second_value_slot The chunk's second-value slot.
     * \param thr_rank         Rank whose pool receives the released buffer.
     */
    void clear(this Derived& self, ConstSlot* const_slot, SecondValueRef<T> second_value_slot, int thr_rank)
    {
        self.SecondValueChunkBase<T, Derived>::clear_impl(std::nullopt, thr_rank, const_slot, second_value_slot);
    }

    /*!
     * \brief Release this chunk's buffer and point it back at a constant --
     *        the single point every compression path funnels through.
     * \param const_index 0 for the first constant, otherwise the second.
     * \param const_slot       Slot of the per-chunk type table to update.
     * \param second_value_slot   The chunk's second-value slot.
     * \param thr_rank           Rank whose pool receives the released buffer.
     * \param second_ptr           Shared array of the second constant (type 2).
     */
    void block_clear(this Derived&     self,
                     int               const_index,
                     ConstSlot*        const_slot,
                     SecondValueRef<T> second_value_slot,
                     int               thr_rank,
                     T*                second_ptr);

    /*!
     * \brief Compress this chunk, committing its second-value pointer first.
     * \param const_index 0 for the first constant, 1 for the second.
     * \param const_slot       Slot of the per-chunk type table to update.
     * \param second_value_slot   The chunk's second-value slot.
     * \param thr_rank           Rank whose pool receives the buffer.
     * \param new_second_value_ptr   Pointer returned by find_or_register_second_value();
     *                           required when @p const_index is 1.
     */
    void compress_to_constant(this Derived&     self,
                              int               const_index,
                              ConstSlot*        const_slot,
                              SecondValueRef<T> second_value_slot,
                              int               thr_rank,
                              T*                new_second_value_ptr = nullptr);

    /*!
     * \brief compress_to_constant() on the calling thread's rank.
     * \param const_index 0 for the first constant, otherwise the second.
     * \param const_slot       Slot of the per-chunk type table to update.
     * \param second_value_slot   The chunk's second-value slot.
     */
    void compress_to_constant(this Derived&     self,
                              int               const_index,
                              ConstSlot*        const_slot,
                              SecondValueRef<T> second_value_slot)
    {
        self.compress_to_constant(const_index, const_slot, second_value_slot, CHUNK_PMP_THREAD_RANK);
    }

    /*!
     * \brief Release this chunk's buffer to @p thr_rank's pool and point it at the
     *        first constant, WITHOUT counting a compression: the re-chunk rebuild
     *        releasing an old chunk it has transcribed (as zero::Chunk::release_buffer).
     * \param const_slot     Slot of the per-chunk type table (set to the first value).
     * \param second_value_slot The chunk's second-value slot (reset).
     * \param thr_rank         Rank whose pool receives the buffer.
     * \pre The chunk is materialised (written()), and the array is quiescent (no
     *      writer, no pass, no reader): the refill's source.
     */
    void release_buffer(this Derived& self, ConstSlot* const_slot, SecondValueRef<T> second_value_slot, int thr_rank);

  private:
    /// @brief Point @p count freshly allocated chunks at the first constant.
    /// @details Parallel past 500 chunks, and only when called from OUTSIDE a
    ///          parallel region (inside one it stays on the calling thread: an
    ///          allocation is made by one thread, and an orphaned `omp for`
    ///          would hang waiting for the others). Shared by the three
    ///          variants -- chunk_array_new::init_chunks.
    static void init_chunks_const_val(Derived* chunks, std::size_t count) noexcept
    {
        chunk_array_new::init_chunks(chunks, count, [](Derived& chunk) { chunk.init_after_constructor(); });
    }
};

/**
 * @brief Serial specialisation: no rank, no CAS, no in-flight wait; and the
 *        eager clear verbs the sequential compression uses.
 * @tparam T       stored element type
 * @tparam Derived CRTP derived chunk type (zero_any::Chunk<T>)
 */
template <typename T, typename Derived>
class ChunkThreadPolicy<T, Derived, false> : public SecondValueChunkBase<T, Derived>
{
  public:
    using Base    = SecondValueChunkBase<T, Derived>;
    using Manager = ChunkTraits<Derived>::ManagerType;

    using Base::is_bool;
    using Base::is_not_bool;
    using Base::values_;

    /// @brief The single candidate list of a serial build.
    static ZeroAnyCompOf<Derived>& serial_candidates() noexcept
    {
        return Manager::zero_any_candidates;
    }

    /*!
     * \brief Materialise this chunk's buffer (allocate + fill + assign).
     * \param need_set_second_value True to pre-fill with the second value, false for first_value.
     * \param second_value_slot      The chunk's second value; read only when the flag is set.
     */
    void create_value(this Derived& self, bool need_set_second_value, SecondValueRef<T> second_value_slot);

    /// @brief Bool specialization of create_value().
    void create_value_bool(this Derived& self, bool need_set_second_value);

    /*!
     * \brief The full type-2 clear (find_or_set path), so the sequential
     *        compression can register a second_value exactly like the OpenMP path.
     *        thr_rank is 0 with OpenMP off.
     */
    void compress_to_constant(this Derived&     self,
                              int               const_index,
                              ConstSlot*        const_slot,
                              SecondValueRef<T> second_value_slot,
                              int               thr_rank,
                              T*                new_second_value_ptr = nullptr);


    /// @brief Compress to the FIRST constant and forget the second value, if materialised.
    void clear(this Derived& self, ConstSlot* const_slot, SecondValueRef<T> second_value_slot);

    /// @brief Unconditional twin of clear(char*, T*): no written() test.
    /// @pre The chunk is materialised.
    void compress_to_first(this Derived& self, ConstSlot* const_slot, SecondValueRef<T> second_value_slot)
        pre(self.written());

    /// @brief Release the buffer outright (no rank pool) and point at a constant.
    void block_clear(this Derived&     self,
                     int               const_index,
                     ConstSlot*        const_slot,
                     SecondValueRef<T> second_value_slot,
                     int /*thr_rank*/,
                     T* second_ptr);
};

/**
 * @brief The body of zero_any::Chunk, shared by the zero_any family
 *        (chunk_traits.h): a member's chunk class derives from
 *        ChunkImpl<T, itself>.
 * @details Everything that names the chunk type names Derived: the candidate
 *          lists, the manager (ChunkTraits<Derived>::ManagerType) and the proxy
 *          (Base::ProxyType) are per chunk type, so a member gets its own.
 *          zero_any::Chunk<T> derives from ChunkImpl<T, Chunk<T>> and adds
 *          nothing.
 * @tparam T       Element type.
 * @tparam Derived The member's chunk class.
 */
template <typename T, typename Derived>
// no move operations on purpose -- a move falls back to
// the copy, which carries the per-chunk state the way the copy constructor documents.
// NOLINTNEXTLINE(cppcoreguidelines-special-member-functions)
class ChunkImpl : public ChunkThreadPolicy<T, Derived>,
                  public SecondValueRegistry<T>,
                  public ChunkStateQueries<T, Derived>
{
  public:
    using Base         = SecondValueChunkBase<T, Derived>;                      ///< The CRTP chunk base.
    using ThreadPolicy = ChunkThreadPolicy<T, Derived, build_config::threaded>; ///< This build's thread-model policy.
    using ProxyType    = Base::ProxyType;                                       ///< The member's write proxy.

    friend class SecondValueChunkBase<T, Derived>;
    friend ProxyType;

    using Manager = ChunkTraits<Derived>::ManagerType;
    // Same tuple as chunk_tuples.h's CandidateList (the manager storage).
    using CandidateTuples      = std::vector<std::tuple<Derived*, int, int, ChunkElems>>;
    using CandidateValueTuples = std::vector<std::tuple<Derived*, T, int, int, ChunkElems>>;

    using Base::allocator_data;
    using Base::first_value;
    using Base::values_;

    using Holder = SecondValueRegistry<T>;

    // block_clear / compress_to_constant / clear / create_value* live on
    // zero_any::ChunkThreadPolicy, one specialisation per mode (see above). Both declare
    // these names; the in-class bodies below call them unqualified.
    using ThreadPolicy::block_clear;
    using ThreadPolicy::clear;
    using ThreadPolicy::compress_to_constant;
    using ThreadPolicy::create_value;
    using ThreadPolicy::create_value_bool;

    // Statistics variant tag (CHUNK_STATS): 2 = zero_any.
    static constexpr int stat_variant = 2;

    ChunkImpl()  = default;
    ~ChunkImpl() = default;

    /// @brief Copy the per-chunk state of @p other (Base::values_store(other.values_load())).
    /// @details noexcept, and so is the assignment: no move is declared, a move
    ///          copies, and the copy is two noexcept calls.
    ChunkImpl(const ChunkImpl& other) noexcept
    {
        Base::values_store(other.values_load()); // the whole per-chunk state
    }

    /// @brief Copy the per-chunk state of @p other unless it is this chunk.
    /// @return *this.
    ChunkImpl& operator=(const ChunkImpl& other) noexcept
    {
        if (this != &other)
        {
            Base::values_store(other.values_load());
        }
        return *this;
    }

    /**
     * @brief Initialize values after construction
     */
    void init_after_constructor() noexcept
    {
        Base::values_ = Base::first_value_ptr();
    }

    /**
     * @brief Set the chunk to its first value
     * @param const_slot Pointer to type indicator
     */
    static void set_to_first_value(ConstSlot* const_slot) noexcept
    {
        *const_slot = ConstSlot::first;
    }
    /**
     * @brief Set the chunk to its second value
     * @param const_slot Pointer to type indicator
     */
    static void set_to_second_value(ConstSlot* const_slot) noexcept
    {
        *const_slot = ConstSlot::second;
    }
    /**
     * @brief Records which of the two constants this chunk is being compressed to.
     * @param const_index 0 for the first constant, anything else for the second.
     * @param const_slot Slot of the per-chunk type table to write.
     */
    static void set_const_val_to_const_val(int const_index, ConstSlot* const_slot) noexcept
    {
        *const_slot = const_slot_of(const_index);
    }

    /**
     * @brief Initialize values depending on constant type
     * @param const_slot Pointer to constant type indicator
     */
    /// @param second_value_slot The chunk's second-value slot: the array to
    ///        point at when the type says second_value is found by value in the
    ///        registry (there is no per-chunk copy of it). May be null when
    ///        the type is first_value.
    void init_values_const_val(const ConstSlot* const_slot, SecondValueRef<T> second_value_slot) noexcept;

    /// @brief Get reference to the chunk manager (static access)
    /// @return Reference to the Manager static instance
    ///
    static auto& get_manager() noexcept
    {
        // Do not use a function-local static (lazy Meyers singleton): its first init can
        // happen from compress() inside an OpenMP region and deadlock threads on
        // __cxa_guard_acquire. The inline static member is built before any thread.
        return *s_manager_;
    }

    /// @brief Rank @p thr's candidate list.
    static ZeroAnyCompOf<Derived>& candidates_of_thread(int thr) noexcept
    {
        return Manager::get_zero_any_candidates(thr);
    }

    /// @brief Materialise this chunk if it is currently compressed to either
    ///        constant; a no-op otherwise (already materialised).
    /// @param second_value_slot The second value to fill from, when that is
    ///        the constant it holds.
    void alloc_chunk(this Derived& self, SecondValueRef<T> second_value_slot);

    /// @brief alloc_chunk(), per-thread variant.
    /// @param second_value_slot The second value to fill from.
    /// @param thr_rank Calling thread's rank (OpenMP builds; ignored in serial
    ///        builds).
    void alloc_chunk(this Derived& self, SecondValueRef<T> second_value_slot, [[maybe_unused]] int thr_rank);

    void compress(this Derived& self, int thr_rank, int chunk_index, int array_id, bool apply, ChunkElems size);

    /// @brief Sets every element of this chunk to @p v by its state alone,
    ///        with no buffer touched: a whole-chunk fill (fill_range, a
    ///        uniform copy_range span). Non-bool T only.
    /// @pre   Serial contract (no concurrent writer, reader or pass on the
    ///        array); the array's deferred writes drained.
    void fill_constant_st(this Derived& self, int thr_rank, int chunk_index, int array_id, InT<T> v);

    static void compress_queued(bool apply);

    /// @brief One rank's share of compress_queued() outside a
    ///        region: the body its region runs on each thread. Public for
    ///        TypeStateRegistry's single sweep region (TypeState::sweep_rank).
    static void compress_sweep_rank(int thr, bool apply);

    /// @brief Does that pass also sweep, serially, the ranks past the team?
    ///        The passes that empty the lists: every OMPT pass
    ///        (compress_rank_queue()), and without OMPT the apply pass, which
    ///        drains with make_block_compression().
    [[nodiscard]] static constexpr bool compress_sweep_mops_up(bool apply) noexcept
    {
        return build_config::threaded && (chunk_config::use_compression_with_ompt || apply);
    }
    static bool has_queued(int max_thr);

    static void make_block_compression(int thr, ProxyType* trigger_proxy);

  private:
    using ChunkType              = Derived;
    using CompressionManagerType = CompressionManager<T, ChunkType>;

    static constexpr bool is_bool     = std::is_same_v<T, bool>;
    static constexpr bool is_not_bool = !is_bool;

    /// @brief Is every rank's candidate list empty (the calling thread's, in a
    ///        serial build)?
    [[nodiscard]] static bool no_candidates() noexcept;

    static void compress_rank_queue(int thr, bool apply);

    // Chunk geometry is PER ENTRY in dynamic builds: every queued tuple carries the owning
    // array's chunk size (field <3>, from push_candidate). The scan bounds come from
    // that field. Do not add a `= static_chunk_size` default: it would scan only the first
    // static_chunk_size values of a wider chunk, declare it constant and destroy the rest.
    static void classify_rank_candidates(int                   thr,
                                         CandidateTuples&      compressible_to_first,
                                         CandidateValueTuples& compressible_to_second,
                                         bool                  claimed = false);

    void classify_candidate(this Derived&         self,
                            CandidateTuples&      compressible_to_first,
                            CandidateValueTuples& compressible_to_second,
                            int                   chunk_index,
                            int                   array_id,
                            ChunkElems            size,
                            bool                  claimed = false);

    static inline constinit internal::LazyImmortal<Manager> s_manager_;
};

/// @brief Chunk of values compressible to the first constant or to a second constant shared through the
///        SecondValueRegistry registry, detected automatically. All of it is ChunkImpl's, shared by the
///        zero_any family.
/// @tparam T Element type.
template <typename T>
class Chunk : public ChunkImpl<T, Chunk<T>>
{
};

} // namespace zero_any

} // namespace shrink_array

#include "chunk/internal/zero_any_chunk_inline.h" // the template bodies
