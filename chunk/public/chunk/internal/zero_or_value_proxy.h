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

#include <atomic>   // std::atomic, std::memory_order_release
#include <concepts> // std::assignable_from
#include <cstddef>  // std::size_t
#include <ostream>  // std::ostream

#include "chunk/bit.h"                      // is_bool_like_v: bool and Bit share the bool path
#include "chunk/internal/in_t.h"            // InT<T>
#include "chunk/config.h"                   // chunk_config::use_fast_block_compression, build_config::chunk_dynamic
#include "chunk/internal/invariant_check.h" // CHUNK_INVARIANT_FAILED
#include "chunk/internal/crtp_support.h"    // CRTPSupport
#include "chunk/internal/pmp_chunk.h"       // get_thr_rank_fast
#include "chunk/internal/zero_or_value_pointer_map.h"   // zero_or_value::PointerMap
#include "chunk/internal/concept_is_clean_assignment.h" // IsCleanAssignment
#include "chunk/internal/chunk_size_policy.h"           // set_thread_chunk_size
#include "chunk/internal/chunk_tuples.h"                // CandidateList

#include "chunk/internal/zero_or_value_candidate_list_check.h" // zero_or_value_missing_candidate_list
#include "chunk/internal/proxy_base.h"                         // ProxyBase
#include "chunk/internal/second_value_proxy_base.h"            // SecondValueProxyBase
#include "chunk/internal/chunk_stats.h" // inc_chunk_write<> in the bodies (a dependent call the include tools cannot attribute)
#include "chunk/internal/immortal.h"          // Immortal / LazyImmortal: statics safe for global arrays
#include "chunk/internal/second_value_info.h" // SecondValueInfo (ArrayInfo)

// compression_manager.h (CompressionManagerType) comes unconditionally through proxy_base.h.

namespace shrink_array
{

template <template <typename> class ChunkT, typename T>
class TypeState;

namespace zero_or_value
{

template <typename T>
class Chunk;

} // namespace zero_or_value

namespace zero_or_value
{

template <typename T, typename Derived>
// second_value_ and second_index_ have default initialisers although each is written before its first
// read -- both by set_info_on_chunk() and set_info_second_value_idx(...), second_value_ alone
// by set_second_value() -- from the array's record (the armed mirror, else load_array_info()):
// the proxy is copied out of ArrayChunkBase::element_proxy() before that, and copying an
// indeterminate value is undefined (GCC 16: -Wmaybe-uninitialized at ElementRef's constructor).
class ProxySpec : public SecondValueProxyBase<Derived, T, Chunk<T>>
{
  public:
    using ChunkType = Chunk<T>;
    using Base      = SecondValueProxyBase<Derived, T, Chunk<T>>;
    using Base::derived;
    using ValuesTypeRef = SecondValueProxyBase<Derived, T, ChunkType>::ValuesTypeRef;
    using ArrayInfo     = SecondValueInfo<T>;

    using Base::Base;

    // Template: instantiated only if called, so no build-mode guard. Implemented in
    // zero_or_value::ProxyFastCompPolicy<..., true>.
    /**
     * @brief Async-context counterpart of get_ptr_on_array().
     * @param ctx Async write context.
     */
    [[nodiscard]] ArrayKey<Chunk<T>> get_ptr_on_array_async(auto* ctx) const noexcept
    {
        return derived().get_ptr_on_array_async(ctx);
    }

    /**
     * @brief Initialize only the second_value field
     * @details Minimal metadata load for operations that only need second_value.
     * @post second_value is valid; second_index and array_id unchanged
     */

    void set_second_value();

    /**
     * @brief Initialize second_value and index without full metadata load
     * @details Lighter-weight alternative to set_info_on_chunk() when array/chunk info
     *          is not immediately needed.
     * @post second_value and second_index are valid; array_id unchanged
     */

    void set_info_second_value_idx();

    /**
     * @brief Like set_info_second_value_idx(), for an explicit array key instead of
     *        ptr_on_array (e.g. rechunk's tmp).
     * @param key Array pointer to resolve metadata for.
     * @post second_value and second_index are valid; array_id unchanged.
     */
    void set_info_second_value_idx_from_key(ArrayKey<Chunk<T>> key);

    /**
     * @brief Load all compression metadata from global map
     * @details Retrieves (second_value, second_index, array_id) record from array_registry
     *          using ptr_on_array as key. Also initializes compression flag pointer.
     * @pre ptr_on_array must point to valid array
     * @post second_value, second_index, array_id, and candidate_flag_ are valid
     * @note The bool specialisation is not a no-op either: second_value/second_index are
     *       fixed, but array_id is per array (see its set_info_second_value_idx()).
     */

    void set_info_on_chunk();

    /**
     * @brief The cached second_value field, as set by set_second_value() /
     *        set_info_second_value_idx().
     * @return The second constant value.
     */
    [[nodiscard]] T get_second_value() const noexcept
    {
        return second_value_;
    }

    /**
     * @brief The cached (second_value, second_index, array_id) metadata tuple.
     * @return Reference to array_info.
     */
    const ArrayInfo& array_info() const noexcept
    {
        return array_info_;
    }

    /// @brief Arm this proxy with the owning array's registry mirror
    ///        (zero_or_value::Array::registry_mirror()).
    /// @details Called by ArrayChunkBase::operator[]. An unarmed proxy (deferred-replay
    ///          reconstruction, *_from_key path) resolves the tuple through array_registry.
    /// @note Without it every write scans the registry, a large share of the write cost.
    void arm_array_info(const ArrayInfo* src) const noexcept
    {
        array_info_src_ = src;
    }

  protected:
    /**
     * @brief The second_value in array_info (set by set_info_on_chunk()), for callers that did
     *        the full metadata load.
     * @return The second constant value.
     */
    [[nodiscard]] T make_second_value() const noexcept
    {
        return array_info_.second_value;
    }

    /**
     * @brief This array's array_id, for the per-write refresh (zero_or_value::Proxy::set_array_id()):
     *        from the armed mirror when there is one, from array_info otherwise.
     * @details Not read back from array_info when armed: set_info_second_value_idx()
     *          has just copied the 16-byte record there with one q-register store,
     *          and a narrower load of it cannot be forwarded on AArch64 (Neoverse)
     *          -- the write then waits for the store to reach the cache. Same
     *          hazard as in set_info_on_chunk().
     */
    [[nodiscard]] int armed_array_id() const
    {
        if (const ArrayInfo* src = armed_array_info()) [[likely]]
        {
            return src->array_id;
        }
        return unarmed_array_id();
    }

    /// @brief armed_array_id()'s unarmed path, out of line: inlined, the compiler
    ///        turns the branch into a select that loads array_info.array_id on
    ///        every write anyway (and waits for the store again).
    [[gnu::noinline, gnu::cold]] int unarmed_array_id() const noexcept
    {
        return array_info_.array_id;
    }

    /**
     * @brief The owning array's second value (zero_or_value::Array::set_second_value),
     *        cached from its registry record.
     * @details A chunk whose elements all equal it compresses to that value's shared
     *          read-only block.
     */
    T second_value_{};

    /**
     * @brief The owning array's second-value index: its block in
     *        ChunkSpec<T>::second_value_buffers, shared by every array that declares
     *        the same value.
     */

    int second_index_ = 0;

    /**
     * @brief Cached compression metadata tuple
     * @details Contains (second_value, second_index, array_id) to avoid repeated lookups.
     *          Populated by load_array_info().
     */
    ArrayInfo array_info_; ///< Compression metadata associated with this proxy.

  private:
    /**
     * @brief The owning array (the compression-metadata map key).
     */
    [[nodiscard]] ArrayKey<Chunk<T>> get_ptr_on_array() const noexcept
    {
        return derived().get_ptr_on_array();
    }

    /// @brief The (second_value, second_index, array_id) record: from the armed mirror when
    ///        there is one, from the registry otherwise. Under any_check the
    ///        two are compared (model: zero_any::Proxy::set_array_id).
    [[nodiscard]] ArrayInfo load_array_info() const;
    /// @brief The armed mirror (checked under any_check), or nullptr. The
    ///        per-write refreshes read the fields through it, not through
    ///        load_array_info()'s copy: see set_info_on_chunk().
    [[nodiscard]] const ArrayInfo* armed_array_info() const;

    /// Owning array's registry mirror; nullptr until armed.
    mutable const ArrayInfo* array_info_src_ = nullptr;
};

// bool and Bit (bit.h): the second constant is `true`, only array_id is per array.
template <typename T, typename Derived>
    requires is_bool_like_v<T>
class ProxySpec<T, Derived> : public SecondValueProxyBase<Derived, T, Chunk<T>>
{
  public:
    using Base = SecondValueProxyBase<Derived, T, Chunk<T>>;
    using Base::derived;
    using ArrayInfo = SecondValueInfo<T>;

    using ChunkType = Chunk<T>;

    using ValuesTypeRef = SecondValueProxyBase<Derived, T, ChunkType>::ValuesTypeRef;

    using Base::Base;

    /// @brief Arm this proxy with the owning array's registry mirror (see the non-bool
    ///        zero_or_value::ProxySpec::arm_array_info()).
    void arm_array_info(const ArrayInfo* src) const noexcept
    {
        array_info_src_ = src;
    }

    /// @brief Bool specialization of set_info_on_chunk(). See
    ///        set_info_second_value_idx() below for why this is NOT a no-op.
    void set_info_on_chunk();

    // Template: no guard needed (see the non-bool zero_or_value::ProxySpec).
    /**
     * @brief Async-context counterpart of get_ptr_on_array().
     * @param ctx Async write context.
     */
    ArrayKey<Chunk<T>> get_ptr_on_array_async(auto* ctx) const noexcept
    {
        return derived().get_ptr_on_array_async(ctx);
    }

    // Must NOT be a no-op: bool's second_value (true) and second_index (0) are fixed, but array_id is
    // per array. With a second bool array (rechunk's tmp) a default array_id 0 indexes the wrong
    // compression flag array (heap overflow) and queues candidates rechunk_drop_candidates(tmp)
    // cannot remove. Only array_id is consumed.
    /**
     * @brief Resolve this proxy's real per-array array_id from the global
     *        metadata map (second_value/second_index stay their constexpr values).
     * @post array_info's array_id is valid for this proxy's own array.
     */
    void set_info_second_value_idx()
    {
        array_info_ = load_array_info();
    }

    /**
     * @brief Like set_info_second_value_idx(), but resolves array_id for an
     *        explicitly given array pointer rather than this proxy's own
     *        ptr_on_array.
     * @param key Array pointer to resolve array_id for.
     */
    void set_info_second_value_idx_from_key(ArrayKey<Chunk<T>> key)
    {
        array_info_ = derived().get_info_second_value(key);
    }

  protected:
    // Named as the generic zero_or_value::ProxySpec member, for the using-declarations both share.
    static constexpr bool second_value_ = true;

    /**
     * @brief Bool-only: the second constant is always `true`.
     * @return true.
     */
    constexpr bool make_second_value() noexcept
    {
        return true;
    }

    /**
     * @brief This array's array_id, for the per-write refresh (zero_or_value::Proxy::set_array_id()):
     *        from the armed mirror when there is one, from array_info otherwise.
     * @details Not read back from array_info when armed: set_info_second_value_idx()
     *          has just copied the 16-byte record there with one q-register store,
     *          and a narrower load of it cannot be forwarded on AArch64 (Neoverse)
     *          -- the write then waits for the store to reach the cache. Same
     *          hazard as in set_info_on_chunk().
     */
    [[nodiscard]] int armed_array_id() const
    {
        if (const ArrayInfo* src = armed_array_info()) [[likely]]
        {
            return src->array_id;
        }
        return unarmed_array_id();
    }

    /// @brief armed_array_id()'s unarmed path, out of line: inlined, the compiler
    ///        turns the branch into a select that loads array_info.array_id on
    ///        every write anyway (and waits for the store again).
    [[gnu::noinline, gnu::cold]] int unarmed_array_id() const noexcept
    {
        return array_info_.array_id;
    }

    /**
     * @brief Cached compression metadata tuple
     * @details Contains (second_value, second_index, array_id) to avoid repeated lookups.
     *          Populated by load_array_info().
     */
    ArrayInfo array_info_; ///< Compression metadata associated with this proxy.

  private:
    /**
     * @brief The owning array (the compression-metadata map key).
     */
    [[nodiscard]] ArrayKey<Chunk<T>> get_ptr_on_array() const noexcept
    {
        return derived().get_ptr_on_array();
    }

    /// @brief The (second_value, second_index, array_id) record: from the armed mirror when
    ///        there is one, from the registry otherwise. Under any_check the
    ///        two are compared (model: zero_any::Proxy::set_array_id).
    [[nodiscard]] ArrayInfo load_array_info() const;
    /// @brief The armed mirror (checked under any_check), or nullptr. The
    ///        per-write refreshes read the fields through it, not through
    ///        load_array_info()'s copy: see set_info_on_chunk().
    [[nodiscard]] const ArrayInfo* armed_array_info() const;

    /// Owning array's registry mirror; nullptr until armed.
    mutable const ArrayInfo* array_info_src_ = nullptr;
};

/**
 * @brief Policy to handle Fast Block Compression specific logic for zero_or_value::Proxy.
 * Encapsulates per-thread list management and trigger logic.
 */
template <typename Derived, typename T, typename ChunkT, bool Enabled>
class ProxyFastCompPolicy : public ProxySpec<T, Derived>
{
  public:
    using SecondValueBase = SecondValueProxyBase<Derived, T, Chunk<T>>;
    using Base            = ProxyBase<Derived, T, Chunk<T>>;

    using Base::candidate_flags;
    using Base::chunk_;
    using Base::elem_offset_;
    using Base::read_values;
    using Base::read_values_async;
    using Base::values_;
    using ProxySpec<T, Derived>::array_info_;

    // second_value is in a dependent base: import it for unqualified use (two-phase lookup).
    using ProxySpec<T, Derived>::second_value_;

    using Manager = TypeState<Chunk, T>;

    using CRTPSupport<Derived>::derived;
    using CRTPSupport<Derived>::self;

    using CompressionManagerType = CompressionManager<T, ChunkT>;

    using ValuesTypeRef = SecondValueProxyBase<Derived, T, ChunkT>::ValuesTypeRef;

    using ProxySpec<T, Derived>::ProxySpec;

    /**
     * @brief Check if compression should be triggered for current thread
     * @details Examines compression list size and activates slow-path if threshold exceeded.
     *          Activates slow-path mode to prevent concurrent fast-path access during compression.
     * @param thr_rank Calling thread's rank (whose list is examined).
     * @post May activate slow-path mode if compression is needed
     * @note Thread safety: Sets atomic slow-path flag visible to all threads
     */
    void trigger_compression_if_needed(int thr_rank) noexcept;

    /**
     * @brief A candidate was just queued on the calling thread's list @p vec
     *        (ProxyBase's add paths): note it when the list is now past the
     *        threshold, for trigger_compression_if_needed() to raise the
     *        rank's flag after this write, as its own test did.
     * @param vec The candidate list just pushed to.
     */
    static void note_candidate_pushed(const auto& vec) noexcept
    {
        if (static_cast<int>(vec.size()) > Manager::get_size_max_number_of_chunk_to_check_compress())
        {
            list_over_threshold_ = true;
        }
    }

    /**
     * @brief Performs actual block compression for the current thread's candidates.
     */
    void perform_compression() noexcept;

    /**
     * @brief Async-context counterpart of execute_inplace_operation():
     *        materialise the chunk referenced by `ctx` if it is at either
     *        constant, run `operation` on the reloaded values pointer, then
     *        mark for compression based on the old/new values.
     * @tparam Lambda Callable performing the actual in-place modification.
     * @param ctx Async write context.
     * @param operation The operation to run.
     */
    template <typename Lambda>
    void execute_inplace_operation_async(auto* ctx, Lambda operation) const;

  private:
    /// @brief The calling thread pushed a candidate that took its list past
    ///        the threshold, not yet turned into the rank's dangerous flag
    ///        (note_candidate_pushed / trigger_compression_if_needed). A
    ///        thread's lists only grow by its own pushes.
    static inline thread_local bool list_over_threshold_ = false;

  public:
    /**
     * @brief Async-context counterpart of execute_simple_operation():
     *        materialise the chunk referenced by `ctx` if it is at either
     *        constant, run `operation` on the reloaded values pointer, then
     *        mark for compression based on the old/new values.
     * @tparam Lambda Callable performing the actual write.
     * @param ctx Async write context.
     * @param operation The write to perform.
     */
    template <typename Lambda>
    void execute_simple_operation_async(auto* ctx, Lambda operation);

    /**
     * @brief Async-context counterpart of zero_or_value::Proxy::execute_arithmetic_compound_operation().
     * @details Computes the result in high precision first; if the chunk is
     *          currently at the second constant and the result would leave
     *          it (will_be_not_second_value), materialises it and runs
     *          `operation`. Otherwise, if not at the second constant, stores
     *          the result directly and marks for compression. If the chunk
     *          is at the second constant AND the result would stay there,
     *          this is a no-op (the chunk remains correctly compressed).
     * @tparam Op Binary operator (e.g. std::multiplies<>, std::divides<>).
     * @tparam Lambda Callable used only on the materialise-and-apply path.
     * @tparam U Type of the operand.
     * @param ctx Async write context.
     * @param op The operator to apply.
     * @param operand Operand to combine with the current value.
     * @param operation Called (with `op`) when the chunk had to be materialised.
     */
    template <typename Op, typename Lambda, typename U>
    void execute_arithmetic_compound_operation_async(auto* ctx, Op op, const U& operand, Lambda operation) const;

    /**
     * @brief This proxy's second constant value. Bool: always true.
     * @return The second constant value.
     */
    [[nodiscard]] auto get_second_value() const noexcept;
    /**
     * @brief Get the compression candidate list for a specific thread
     * @param thr Thread rank [0, MAX_THREADS)
     * @return Reference to the CandidateList: (chunk*, chunk_index, array_id, ChunkElems) tuples
     * @details Uses second_value as key to index into per-thread compression maps.
     *          This allows grouping chunks with the same second_value for batch compression.
     */

    CandidateList<Chunk, T>& candidates_of_thread(int thr) const noexcept;

    /**
     * @brief Async-context counterpart of candidates_of_thread().
     * @param ctx Async write context (supplies the second_value key).
     * @param thr Thread rank [0, MAX_THREADS).
     * @return Reference to the CandidateList: (chunk*, chunk_index, array_id, ChunkElems) tuples.
     */
    CandidateList<Chunk, T>& candidates_of_thread_async(auto* ctx, int thr) const;

    /**
     * @brief Mark for compression with explicit old value
     * @param old_value Previous value at this location
     * @param new_value New value being written
     * @details Provides better accuracy than reading current value due to potential
     *          race conditions in multi-threaded environments.
     */

    void mark_for_compression_if_needed_with_value(InT<T> old_value, InT<T> new_value) const
    {
        SecondValueBase::mark_for_compression_if_needed(second_value_, old_value, new_value, Chunk<T>::first_value);
    }

    /**
     * @brief Real (non-stub) async-context array lookup: the ctx already
     *        carries ptr_on_array.
     * @param ctx Async write context.
     */
    static ArrayKey<Chunk<T>> get_ptr_on_array_async(auto* ctx) noexcept
    {
        return ctx->ptr_on_array;
    }

    // ------------------------------------------------------------------
    // Compression-tracking surface: needs the per-array tracking arrays, which exist only in
    // this mode. Same shape as ProxyBaseFastCompPolicy in proxy_base.h.
    // ------------------------------------------------------------------

    /**
     * @brief No-op, called at array teardown before the purge; the flag row itself is freed
     *        later in clear_core() by release_chunk_tables().
     * @param array_id Array index being torn down.
     */
    static void clear_is_int([[maybe_unused]] int array_id)
    {
        // Intentionally empty, but must exist: zero_or_value::Array::clear_core() calls it in its
        // `if constexpr (use_fast_block_compression)` branch.
    }

    /**
     * @brief Get the compression tracking array for a array
     * @param array_id Array index
     * @return Reference to the atomic char array
     * @pre array_id must be < candidate_flags.size()
     */

    static ChunkFlagRowT& candidate_flag_row(int array_id)
    {
        return candidate_flags[array_id];
    }

    /**
     * @brief Reset compression flag for a specific chunk
     * @param array_id Array index
     * @param chunk_index Chunk index
     * @post Chunk marked as not in compression list (can be re-added)
     * @note Thread safety: Memory order release ensures visibility to all threads
     */

    static void clear_candidate_flag(int array_id, int chunk_index) noexcept
    {
        candidate_flags[array_id][chunk_index].store(0, std::memory_order_release);
    }

    /**
     * @brief Async-context counterpart of get_second_value(): the second
     *        constant for the chunk referenced by `ctx`. Bool: always true.
     * @param ctx Async write context.
     * @return The second constant value.
     */
    [[nodiscard]] static auto get_second_value(auto* ctx) noexcept;

    /**
     * @brief Checks if a value change should trigger compression consideration
     * @param old_value Previous value
     * @param new_value New value
     * @param second_value Current second value for comparison
     * @param first_value First constant value for comparison
     * @return true if the chunk should be marked for compression
     */
    [[nodiscard]] static bool
    should_mark_for_compression(InT<T> old_value, InT<T> new_value, InT<T> second_value, InT<T> first_value) noexcept
    {
        return CompressionManagerType::should_mark_for_compression(old_value, new_value, second_value, first_value);
    }

  protected:
    /**
     * @brief Shared implementation of operator*=, /=, %=: materialise the chunk if needed,
     *        apply `op` in a common high-precision type, truncate back to T.
     * @details Deferred-compression form: the result is compared with the second constant
     *          BEFORE the store, then the write is marked for compression. The serial
     *          specialisation keeps per-chunk counters instead.
     * @tparam Op Binary operator to apply.
     * @tparam Lambda Callable `(op)` used on the materialise-and-apply path.
     * @tparam U Type of the operand.
     */
    template <typename Op, typename Lambda, typename U>
    void execute_arithmetic_compound_operation(Op op, const U& operand, Lambda operation);

    /**
     * @brief Mark chunk for compression if new value creates compression opportunity
     * @param new_value Value being written
     * @details Checks if write creates a state where chunk becomes compressible:
     *          - All values become first_value
     *          - All values become second_value
     *          Atomically adds chunk to compression list if needed.
     * @note Thread safety: Uses compare_exchange for atomic list insertion
     */
    void mark_for_compression_if_needed(InT<T> new_value) const
    {
        SecondValueBase::mark_for_compression_if_needed(second_value_, new_value, Chunk<T>::first_value);
    }

  private:
    static constexpr bool is_bool     = is_bool_like_v<T>; // bool and Bit (bit.h)
    static constexpr bool is_not_bool = !is_bool;
};

/**
 * @brief Specialization for Disabled Fast Compression (Zero Overhead).
 */
template <typename Derived, typename T, typename ChunkT>
class ProxyFastCompPolicy<Derived, T, ChunkT, false> : public ProxySpec<T, Derived>
{
  public:
    using ValuesTypeRef = SecondValueProxyBase<Derived, T, ChunkT>::ValuesTypeRef;
    using Base          = ProxyBase<Derived, T, Chunk<T>>;
    using Base::chunk_;
    using CRTPSupport<Derived>::derived;
    using ProxySpec<T, Derived>::second_value_;
    using ProxySpec<T, Derived>::array_info_;

    using ProxySpec<T, Derived>::ProxySpec;

    // ------------------------------------------------------------------
    // Counter mode is the exact complement of fast block compression
    // (use_compression_with_counter == !use_fast_block_compression, config.h), so this
    // specialisation IS the counter-based mode; the handlers below are its compression trigger.
    // Callers (zero_or_value_proxy_inline.h) reach them via `this->` under
    // `if constexpr (chunk_config::use_compression_with_counter)`.
    // ------------------------------------------------------------------
    // ========================================================================
    // Full compression handlers (counter-based variant)
    // ========================================================================

    /**
     * @brief Handle chunk that became fully first_value
     * @details Frees allocated storage and sets chunk to compressed first_value state,
     *          once the buffer confirms the counter (count_raw_equal()): a raw store
     *          bypasses the counters, and compressing on their word alone would lose
     *          it. When the buffer disagrees, the pending write is stored and both
     *          counters are re-stated from the buffer instead.
     * @param pending the caller has not stored its first_value yet (it returns right
     *        after this call).
     * @post Chunk compressed, or kept with exact counters
     */
    void manage_full_first_value(bool pending = false) const;

    /**
     * @brief Handle chunk that became fully second_value
     * @details As manage_full_first_value(), for the second value.
     * @param pending the caller has not stored its second_value yet.
     * @post Chunk compressed, or kept with exact counters
     */
    void manage_full_second_value(bool pending = false) const;

  private:
    /// @brief The counters disagreed with the buffer: store the pending @p value, then
    ///        re-state both counters from the buffer.
    void restate_counters(InT<T> value, bool pending) const;

  protected:
    /**
     * @brief Serial form of execute_arithmetic_compound_operation(): the
     *        counter path -- a chunk leaving its second constant gets its
     *        second-value counter set, and `operation` writes through the
     *        values pointer it is handed.
     * @tparam Lambda Callable `(op, T* values)`.
     */
    template <typename Op, typename Lambda, typename U>
    void execute_arithmetic_compound_operation(Op op, const U& operand, Lambda operation);

  private:
    // Used by the counter-based handlers above (the Enabled=true specialisation has its own).
    static constexpr bool is_bool     = is_bool_like_v<T>; // bool and Bit (bit.h)
    static constexpr bool is_not_bool = !is_bool;
};

/**
 * @brief Proxy to one element of a zero_or_value::Chunk<T> chunk: reads, assignments and compound
 *        operators on it.
 *
 * Encapsulates the read/write operations, the compression logic and the constant-value handling
 * of one element of a chunk, for serial and threaded builds.
 *
 * @tparam T Element type.
 */
template <typename T>
// no move assignment on purpose -- assigning a proxy
// WRITES the element (see its operator=); a defaulted move would rebind it instead.
// NOLINTNEXTLINE(cppcoreguidelines-special-member-functions)
class Proxy : public ProxyFastCompPolicy<Proxy<T>, T, Chunk<T>, chunk_config::use_fast_block_compression>
{
  public:
    /// @brief Write the element's value, read through proxy.read_pure(), to @p os.
    /// @return @p os.
    friend std::ostream& operator<<(std::ostream& os, const Proxy& proxy)
    {
        // Through the proxy's read entry, like operator T(): the raw values[elem_offset] snapshot is stale
        // while a deferred op pends on this offset.
        os << proxy.read_pure();
        return os;
    }

    using SecondValueBase = SecondValueProxyBase<Proxy, T, Chunk<T>>;
    using Base            = ProxyBase<Proxy, T, Chunk<T>>;
    using ChunkType       = Chunk<T>;
    using FastCompPolicy  = ProxyFastCompPolicy<Proxy, T, Chunk<T>, chunk_config::use_fast_block_compression>;

    using CompressionManagerType = CompressionManager<T, ChunkType>;

    friend Base;
    friend SecondValueBase;

    using Base::set_array_id;

    using BaseSpec = ProxySpec<T, Proxy>;
    using BaseSpec::second_value_;

  private:
    /// Alias for the chunk manager associated with type T.
    using Manager = TypeState<Chunk, T>;

    using Base::array_id_;     ///< Index used for compression table lookup.
    using Base::chunk_;        ///< Reference to the associated chunk.
    using Base::chunk_index_;  ///< Index of the chunk within the source array.
    using Base::elem_offset_;  ///< Index of the current element within the chunk.
    using Base::ptr_on_array_; ///< pointer to array (for array lookup)
    using Base::read_values;
    using Base::values_; ///< Pointer to chunk's data array

    using BaseSpec::array_info_;
    using ArrayInfo = BaseSpec::ArrayInfo;

    using ValuesTypeRef = Base::AtomicPtrRefT; // C++20: no typename in an alias

    // Both members exist in both ProxyBaseFastCompPolicy specialisations: no guard needed.
    // Do not add `using Base::read_values_async;`: it exists only in the Enabled=true
    // specialisation (imported in zero_or_value::ProxyFastCompPolicy<..., true>), so it breaks builds
    // without fast block compression.
    using Base::candidate_flag_; ///< Per-chunk compression flag pointer
    using Base::candidate_flags; ///< Global compression tracking array

    // Declared per zero_or_value::ProxyFastCompPolicy specialisation: the deferred and counter forms are
    // different algorithms (and pass `operation` different arguments).
    using FastCompPolicy::execute_arithmetic_compound_operation;

    static constexpr bool is_bool     = is_bool_like_v<T>; // bool and Bit (bit.h)
    static constexpr bool is_not_bool = !is_bool;

    /**
     * @brief zero_or_value's marking pre-check: a write of a constant, on an array that
     *        has a candidate list for its second value.
     * @details Shadows SecondValueProxyBase::pre_check_mark_for_compression(), as zero_any::Proxy does.
     *          Candidate lists are keyed by second value and created only by
     *          zero_or_value::Array::set_second_value(); an array without one is not walked by the
     *          compression pass either. Reject such writes HERE, before
     *          queue_as_candidate() CASes the chunk's "queued" flag: giving up after the
     *          CAS would leave the chunk flagged for good.
     * @param new_value The new value to check.
     * @param first_value The first constant value to compare against.
     * @param second_val The second constant value to compare against.
     * @return true if the write is worth examining further.
     */
    [[nodiscard]] bool
    pre_check_mark_for_compression(InT<T> new_value, InT<T> first_value, InT<T> second_val) const noexcept
    {
        return this->pre_check_mark_for_compression_strict(new_value, first_value, second_val) &&
               has_candidate_list(second_val);
    }

    // ========================================================================
    // Chunk allocation and initialization
    // ========================================================================

    /**
     * @brief Allocate chunk storage if currently compressed
     * @details Decompresses the chunk by allocating full array storage.
     *          Chooses initialization based on current compression state:
     *          - first_value: Fill with first_value (typically 0)
     *          - second_value: Fill with second_value
     * @post Chunk has allocated values array; no longer compressed
     * @note Thread safety: Uses atomic compare-exchange in multi-threaded builds
     */
    void create_value() const noexcept
    {
        create_value(is_second_value());
    }

    /**
     * @brief create_value() with the compression state already known.
     * @param is_second Whether the chunk is at its second constant (else at the
     *        first), from the caller's load of `values`. A stale state is
     *        harmless: the chunk can only have been materialised since, and
     *        the CAS of chunk.create_value() then fails.
     */
    void create_value(bool is_second) const noexcept;

    /**
     * @brief Core assignment logic without compression tracking
     * @param value Value to assign
     * @details Handles:
     *          - Short-circuit if value matches compression state
     *          - Decompression if needed
     *          - Actual value write
     * @note Thread safety: Caller must ensure appropriate locking
     */
    void perform_core_assignment(InT<T> value) const noexcept;

    /// @brief Materialise the chunk if it is compressed (first_value / second_value), so `values`
    ///        points at writable heap storage.
    ///
    /// Twin of zero_any::Proxy::ensure_writable_storage: decompresses the second-value form, then
    /// the first-value form, seeding the n_val_eq_* counters to "full". is_first_value() is
    /// re-tested AFTER the second_value step on purpose: the states are mutually exclusive (single
    /// storage pointer), so at most one create_value runs.
    void ensure_writable_storage();

    /**
     * @brief Counter builds: after an in-place update of this element, move
     *        the chunk's two constant counters and fold the chunk if one
     *        became full.
     * @param was_second_value the element held the second value before the update
     * @param was_first_value  the element held the first constant before it
     * @note Both flags are true together for an array that declared no second
     *       value (its two constants are T{}): each counter moves on its own.
     */
    void count_constant_transitions([[maybe_unused]] bool was_second_value, [[maybe_unused]] bool was_first_value);

    /**
     * @brief Run an arbitrary write operation on this element, materialising
     *        the chunk first if it is currently compressed, then marking
     *        for compression based on the old/new values.
     * @tparam Lambda Callable performing the actual write.
     * @param operation The write to perform.
     */
    template <typename Lambda>
    void execute_simple_operation(Lambda operation);

    /**
     * @brief Run an arbitrary in-place operation on this element,
     *        materialising the chunk first if it is currently compressed.
     * @tparam Lambda Callable performing the actual in-place modification.
     * @param operation The operation to run.
     */
    template <typename Lambda>
    void execute_inplace_operation(Lambda operation);

    // ========================================================================
    // ASSIGNMENT OPERATOR
    // ========================================================================

    /**
     * @brief Core implementation behind operator=(): writes @p value at this
     *        proxy's index.
     * @details
     * Synchronous fast-path flow:
     * 1. Fast-path: If value == first_value and chunk is first_value, no-op.
     * 2. Load metadata (set_info_second_value_idx()) if needed.
     * 3. Fast-path: if value == second_value and chunk is already at/equal to
     *    it, no-op.
     * 4. Decompress chunk if compressed, write value, mark for compression.
     * There is also a slower asynchronous path (deferred/lock-contended
     * case), which pools a write context and defers the same core logic.
     * @tparam U Type of the value being assigned.
     * @param value Value to assign.
     * @return The assigned value.
     * @note Complexity: O(1) amortized; may trigger O(n) decompression.
     * @note Thread safety: Thread-safe via fast-path counters or slow-path lock.
     */
    template <typename U>
    // InT<U>, not const U&: this frame is not inlined into the caller, so small types pass
    // in registers. Non-deducible, hence the explicit assign_impl<U>(v).
    [[nodiscard]] T assign_impl(InT<U> value) noexcept;

    // ========================================================================
    // COMPOUND ARITHMETIC OPERATORS
    // ========================================================================

    /**
     * @brief Read-modify-write behind the compound operators (`+=`, `-=`...):
     *        `values[elem_offset] = op(values[elem_offset], operand)`, with the second-value
     *        bookkeeping of a write (a slot leaving or reaching the second
     *        value updates the chunk's counter, a full chunk folds).
     * @tparam U Type of the operand.
     * @tparam Op Binary operator applied to (current, operand).
     * @param operand Operand.
     * @param op The operator.
     * @note A result equal to the first value is counted as one, and a chunk
     *       it fills folds: `*=`, `/=` and `%=` (the callers) can land on it
     *       from a non-zero slot.
     * @note Materialises any foreign deferred write to this offset first
     *       (reader_sync) so the RMW cannot clobber it.
     */
    template <typename U, typename Op>
    void apply_compound_operation(Op op, InT<U> operand) noexcept; // InT: see assign_impl

  public:
    /**
     * @brief Construct a proxy for element `elem_offset_` of `chunk_`.
     * @param values Reference to the chunk's values pointer.
     * @param elem_offset Element offset within the chunk.
     * @param chunk Owning chunk.
     */
    explicit Proxy(ValuesTypeRef values, int elem_offset, Chunk<T>& chunk) noexcept
        : ProxyFastCompPolicy<Proxy, T, Chunk<T>, chunk_config::use_fast_block_compression>(values, elem_offset, chunk)
    {
    }

    // -------------------------------------------------------------------------
    // PUBLIC OPERATORS (The Filter)
    // -------------------------------------------------------------------------

    /**
     * @brief Standard assignment for identical types (e.g., float = float).
     * No warning triggered.
     */
    template <typename U>
        requires IsCleanAssignment<T, U>
    T operator=(const U& value) noexcept
    {
        return assign_impl<BaseT<U>>(assigned_value(value)); // a proxy's value, read now
    }

    /**
     * @brief Trap assignment for different types (e.g., float = double).
     * Triggers a compiler warning to prevent missing 'f' suffix for float constants.
     */
    template <typename U>
        requires(!IsCleanAssignment<T, U>) && std::assignable_from<T&, U>
    [[deprecated("HPC WARNING: Type mismatch in assignment. Possible precision loss. Use 'f' suffix for floats.")]]
    T operator=(const U& value) noexcept
    {
        // The cast is explicit here to clear the final target value
        return assign_impl<T>(static_cast<T>(value));
    }

    /**
     * @brief Proxy-to-proxy assignment, `a[i] = b[j]`: read @p from through operator T()
     *        (the gated read), then write through assign_impl() (Proxy::operator='s meaning).
     * @param from Proxy to read the value from.
     * @return *this.
     */
    const Proxy& operator=(const Proxy& from) noexcept;
    Proxy(const Proxy& other) = default;

    T*       operator&()       = delete;
    const T* operator&() const = delete;

    /**
     * @brief The owning array (the compression-metadata map key).
     */
    [[nodiscard]] ArrayKey<Chunk<T>> get_ptr_on_array() const noexcept
    {
        return ptr_on_array_;
    }

    // ========================================================================
    // Chunk state queries
    // ========================================================================

    /**
     * @brief Check if chunk is compressed to the second constant at index `second_index`.
     * @param second_index Index of the second constant to check.
     * @return true if the chunk is compressed to the second constant at second_index.
     * @note Non-bool only: aborts if called on a bool chunk (bool has no
     *       indexed second constant -- use the no-arg overload below).
     */
    [[nodiscard]] bool is_second_value(int second_index) const noexcept;

    /**
     * @brief Check if chunk is compressed to the second constant. Works for
     *        both bool and non-bool (unlike the indexed overload above):
     *        non-bool resolves the index from BaseSpec::second_index, bool has a
     *        single shared second constant.
     * @return true if the chunk is compressed to the second constant.
     */
    [[nodiscard]] bool is_second_value() const noexcept;

    /**
     * @brief is_second_value() judged from an already-loaded values pointer.
     * @details Saves the reload -- `values == ...` on the atomic is a seq_cst
     *          load (ldar on aarch64) -- and keeps the caller's tests on one
     *          snapshot.
     * @param vals The pointer the caller loaded.
     * @return true if @p vals is the chunk's second constant buffer.
     */
    [[nodiscard]] bool is_second_value_at(const T* vals) const noexcept;

    // ========================================================================
    // Metadata initialization
    // ========================================================================

    /**
     * @brief Extract and cache array number from compression metadata
     * @pre array_info must be populated via get_info_second_value()
     * @post array_id contains valid array index
     */
    void set_array_id() noexcept
    {
        array_id_ = BaseSpec::armed_array_id(); // not array_info.array_id: see armed_array_id()
    }

    /**
     * @brief This proxy's cached table number.
     * @return The table number.
     */
    [[nodiscard]] int get_array_id() const noexcept
    {
        return Base::get_array_id();
    }

    /**
     * @brief Initialize both array number and compression flag pointer
     * @details Convenience method combining set_array_id() and
     *          bind_candidate_flag()
     * @post Both array_id and candidate_flag_ are valid
     *
     * @note No build-mode guard: the sole caller
     *       (SecondValueProxyBase::write_with_optional_lock_with_set_ptr) is under
     *       `if constexpr (chunk_config::use_fast_block_compression)`, so the empty
     *       candidate_flags of other modes is never indexed.
     */
    void set_array_id_ptr_is_inside_chunk() noexcept
    {
        set_array_id();

        Base::bind_candidate_flag();
    }

    /**
     * @brief Does the calling rank have a candidate list for @p second_val?
     * @details Reads the rank's own map only; set_second_value() fills the maps
     *          outside the parallel phases. Always true in builds without the
     *          per-value lists (no OpenMP / no fast block compression).
     */
    [[nodiscard]] static bool has_candidate_list(InT<T> second_val) noexcept;
    /// @brief has_candidate_list() for this proxy's own second value.
    [[nodiscard]] bool rank_has_candidate_list() const noexcept
    {
        return has_candidate_list(second_value_);
    }

    /**
     * @brief Look up the (second_value, second_index, array_id) metadata tuple
     *        registered for array pointer @p ptr.
     * @param ptr Array pointer to look up.
     * @return The registered metadata tuple.
     */
    [[nodiscard]] static ArrayInfo get_info_second_value(ArrayKey<Chunk<T>> ptr) noexcept
    {
        return array_registry->get_info_second_value(ptr);
    }

    /**
     * @brief Global map linking chunk values to their associated metadata.
     *
     * Used to retrieve compression-related information for a given value.
     */
    static inline constinit internal::LazyImmortal<PointerMap<T>> array_registry;
};

} // namespace zero_or_value

} // namespace shrink_array

#include "chunk/internal/zero_or_value_proxy_inline.h" // the template bodies
