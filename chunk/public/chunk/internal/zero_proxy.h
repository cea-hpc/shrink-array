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

#include <concepts>    // std::assignable_from
#include <functional>  // std::plus, std::minus, std::multiplies, std::divides
#include <ostream>     // std::ostream
#include <utility>     // std::pair
#include <type_traits> // std::is_convertible_v
#include <vector>      // std::vector

#include "chunk/internal/pointer_map_linear.h" // linear scan shared with zero_or_value::PointerMap
#include "chunk/config.h"                      // chunk_config::use_fast_block_compression, build_config::chunk_dynamic
#include "chunk/internal/array_chunk_for.h"    // ArrayKey (the registry keys)
#include "chunk/internal/chunk_size_policy.h"  // set_thread_chunk_size, set_thread_alloc_key
#include "chunk/internal/concept_is_clean_assignment.h" // IsCleanAssignment, IsCleanCompoundOp, ElementAddable, ElementModulable
#include "chunk/internal/in_t.h"                        // InT<T>
#include "chunk/internal/invariant_check.h"             // CHUNK_INVARIANT_FAILED
#include "chunk/internal/conditional_counter.h" // CounterValueT — resync_n_val_eq_zero
#include "chunk/internal/def_force_inline.h"    // CHUNK_FORCE_INLINE
#include "chunk/internal/proxy_base.h"          // ProxyBase
#include "chunk/internal/read_reclaim.h"        // read_reclaim::ReadSection
#include "chunk/internal/chunk_stats.h" // inc_chunk_read<> (a dependent call the include tools cannot attribute)
#include "chunk/internal/immortal.h"    // Immortal / LazyImmortal: statics safe for global arrays
#include "chunk/internal/same_value.h"  // same_value

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace shrink_array
{

template <template <typename> class ChunkT, typename T>
class TypeState;

namespace zero
{

/**
 * @brief Registry mapping array-element keys (pointers) to their table
 *        number. Unlike zero_or_value::PointerMap, it has no value -> array_info
 *        lookup: zero's compression does not group chunks by value.
 * @tparam T Element type this registry is keyed on.
 */
template <typename T>
class PointerMap : public PointerMapLinear<int, std::vector<std::pair<ArrayKey<Chunk<T>>, int>>>
{
  public:
    /// @brief The key: the array's identity.
    using Key = ArrayKey<Chunk<T>>;

    /**
     * @brief Register @p key with table number @p array_id.
     * @param key Array address used as the key.
     * @param array_id Table number associated with the key.
     */
    void insert(Key key, int array_id)
    {
        const internal::RegistryWriteLock registry_lock(internal::registry_mutex());
        vec_.emplace_back(key, array_id);
    }

    /**
     * @brief Look up the table number registered for a key.
     * @param key Key to look up.
     * @return The registered table number.
     * @note A key that is not registered is an invariant failure (CHUNK_INVARIANT_FAILED: message, then abort).
     */
    [[nodiscard]] int get_array_id(Key key) const noexcept;

    /**
     * @brief Swap the table numbers registered for two existing keys.
     * @details The name the zero / zero_any re-chunk hooks call; zero_or_value calls
     *          swap_entries(). Same operation.
     * @param key_a First key (an array address).
     * @param key_b Second key.
     * @return false if either key is absent (nothing is changed).
     */
    bool swap_keys(Key key_a, Key key_b) noexcept
    {
        return this->swap_entries(key_a, key_b);
    }

    // erase(), swap_entries(), exists(), size() and for_each_key() come from
    // PointerMapLinear.

  private:
    /// What a key maps to: its table number.
    using ArrayInfo = int;

    // Storage: a std::vector (zero_or_value::PointerMap uses a std::deque, see there).
    using Linear = PointerMapLinear<ArrayInfo, std::vector<std::pair<Key, ArrayInfo>>>;
    /// Brings the base's storage back into this class's scope (dependent base).
    using Linear::vec_;
};

/**
 * @brief Policy to handle Fast Block Compression specific logic for Proxies.
 */
template <typename Derived, typename T, bool Enabled>
class ProxyFastCompPolicy : public ProxyBase<Derived, T, Chunk<T>>
{
  public:
    using ChunkType = Chunk<T>;
    using Manager   = TypeState<Chunk, T>;
    using Base      = ProxyBase<Derived, T, ChunkType>;

    using CompressionManagerType = CompressionManager<T, ChunkType>;

    using ValuesTypeRef = Base::AtomicPtrRefT;

    // --- fast-block-compression surface: this policy's Enabled is that axis
    // (chunk_config::use_fast_block_compression).
    using Base::array_id_;
    using Base::candidate_flags;
    using Base::ptr_on_array_;
    using Base::read_values;
    using Base::read_values_async;
    using Base::read_values_at;

    using ProxyBase<Derived, T, Chunk<T>>::ProxyBase;

    /**
     * @brief Access to thread `thr`'s compression-candidate list.
     * @param thr Thread rank whose candidate list to fetch.
     * @return Reference to thread thr's candidate list.
     */
    auto& candidates_of_thread(int thr) const noexcept
    {
        return Manager::zero_candidates_thr[thr];
    }

    /**
     * @brief Check whether this thread's compression-candidate list has
     *        grown past the "dangerous" size threshold, and if so, flag it
     *        (CompressionManagerType::mark_list_dangerous_for_thread()) so
     *        other machinery reacts (e.g. prioritising a drain).
     * @param thr_rank Thread whose candidate list to check.
     */
    void trigger_compression_if_needed(int thr_rank) noexcept;

    /**
     * @brief Decide whether NOW is a good time to run a compression pass
     *        for this thread, and if so, trigger it.
     * @details Checks the candidate-list size against the trigger
     *          threshold; if crossed, flushes this rank's deferred ops, then
     *          runs Chunk<T>::make_block_compression() on its list. Clears the
     *          rank's dangerous flag either way.
     */
    void perform_compression(this const Derived& self) noexcept;

    /**
     * @brief Async-context counterpart of execute_arithmetic_compound_operation().
     * @tparam Op Binary operator (std::divides<>, std::multiplies<>, modulo).
     * @tparam Body Callable used only on the "chunk was not written" fast path.
     * @tparam U Type of the operand.
     * @param ctx Async write context.
     * @param op The operator to apply.
     * @param operand Operand to combine with the current value.
     * @param lbd Called (with `op`) when the chunk was not yet written.
     */
    template <typename Op, typename Body, typename U>
    void
    execute_arithmetic_compound_operation_async(auto* ctx, Op op, [[maybe_unused]] const U& operand, Body lbd) const;

    /**
     * @brief Resolve and cache this proxy's table number from ptr_on_array.
     */
    void set_array_id() noexcept;

    /**
     * @brief Post-write entry point for callers that already have both the
     *        old and new value in hand.
     * @param old_value Value before the write.
     * @param new_value Value after the write.
     */
    void mark_for_compression_if_needed_with_value(this const Derived& self, InT<T> old_value, InT<T> new_value)
    {
        // Unconditional: mark_for_compression_impl carries the race check, which
        // must run on every write.
        self.mark_for_compression_impl(old_value, new_value);
    }

    /**
     * @brief mark_for_compression_if_needed_with_value() for a write body
     *        that holds the chunk's values pointer: the race check reads
     *        through @p vals instead of reloading it.
     * @param vals Loaded inside the write session (or the replay), after the
     *        materialisation if there was one -- no compressor can change it
     *        until the session ends, and no writer either once it is not the
     *        constant (see Proxy::assign_impl).
     * @param old_value Value before the write.
     * @param new_value Value after the write.
     */
    void mark_for_compression_if_needed_with_value(this const Derived& self,
                                                   InT<T>              old_value,
                                                   InT<T>              new_value,
                                                   const T*            vals)
    {
        self.mark_for_compression_core(old_value, new_value, new_value, vals);
    }

    /**
     * @brief Async-context version of the table-number lookup: resolves
     *        which array a given chunk pointer belongs to.
     * @param ctx The async context, which holds the table number captured at enqueue.
     * @param ptr The array the context was enqueued from.
     * @return The table number @p ptr belongs to.
     */
    [[nodiscard]] static int get_array_id_async(auto* ctx, [[maybe_unused]] ArrayKey<Chunk<T>> ptr) noexcept;

    /**
     * @brief Async-context counterpart of execute_inplace_operation().
     * @tparam Lambda Callable performing the actual in-place modification.
     * @param ctx Async write context.
     * @param operation The operation to run.
     */
    template <typename Lambda>
    static void execute_inplace_operation_async(auto* ctx, Lambda operation);

    /**
     * @brief Async-context counterpart of execute_simple_operation():
     *        materialise the chunk referenced by `ctx` if it is currently
     *        compressed, then run `operation` on the reloaded values pointer.
     * @tparam Lambda Callable performing the actual write.
     * @param ctx Async write context.
     * @param operation The write to perform.
     */
    template <typename Lambda>
    static void execute_simple_operation_async(auto* ctx, Lambda operation);

    /**
     * @brief Clear one chunk's "queued for compression" flag, so a later
     *        write can queue it again.
     * @param array_id Which table the chunk belongs to.
     * @param chunk_index The chunk's index within that table.
     *
     * @warning Do not remove in favour of the ProxyBase one it hides: the base
     *          stores with memory_order_release, this one seq_cst (plain
     *          assignment). Dropping it would weaken zero's ordering of the flag.
     */
    static void clear_candidate_flag(int array_id, int chunk_index) noexcept
    {
        candidate_flags[array_id][chunk_index] = 0;
    }

  protected:
    /**
     * @brief Register this chunk's table number and compression-list flag
     *        pointer, so later compression bookkeeping can find its way
     *        back to this chunk.
     */
    void set_info_on_chunk(this Derived& self) noexcept
    {
        // Qualified: this policy's no-arg overload (above); Proxy's `using
        // Base::set_array_id` would hide it from an unqualified self.set_array_id().
        self.ProxyFastCompPolicy::set_array_id();
        self.Base::bind_candidate_flag();
    }

  private:
    constexpr static T zero{};

    /**
     * @brief Core compression-marking logic. Must run on EVERY write, not just
     *        zero-transitions: it also carries the data-race check.
     * @details Queues this element as a candidate on a zero-transition OR when
     *          a race is detected (memory no longer holds `expected_in_memory`).
     * @param old_value Value before the write.
     * @param new_value Value after the write.
     * @param expected_in_memory The value this write expects to still be in
     *                           memory (mismatch means a concurrent writer
     *                           raced this one).
     */
    void
    mark_for_compression_core(this const Derived& self, InT<T> old_value, InT<T> new_value, InT<T> expected_in_memory);

    /// @brief mark_for_compression_core() reading memory through @p vals, a
    ///        values pointer the caller loaded inside the write session.
    void mark_for_compression_core(this const Derived& self,
                                   InT<T>              old_value,
                                   InT<T>              new_value,
                                   InT<T>              expected_in_memory,
                                   const T*            vals);

    /**
     * @brief Post-write wrapper around mark_for_compression_core(), passing
     *        new_value as both the write result and the expected-in-memory
     *        value.
     * @param old_value Value before the write.
     * @param new_value Value after the write.
     */
    void mark_for_compression_impl(this const Derived& self, InT<T> old_value, InT<T> new_value)
    {
        // Unconditional, every build, EVERY write: see mark_for_compression_core.
        self.mark_for_compression_core(old_value, new_value, new_value);
    }

    /**
     * @brief Static entry point for async callers holding a proxy reference.
     * @param proxy Proxy whose compression marking to trigger.
     * @param old_value Value before the write.
     * @param new_value Value after the write.
     */
    static void
    mark_for_compression_if_needed_with_value_async(const Derived& proxy, InT<T> old_value, InT<T> new_value)
    {
        proxy.mark_for_compression_if_needed_with_value(old_value, new_value);
    }

    /**
     * @brief Whether a write transition is a compression candidate (a
     *        zero-transition: was non-zero, now zero).
     * @param old_value Value before the write.
     * @param new_value Value after the write.
     * @return true if old_value != zero and new_value == zero.
     */
    [[nodiscard]] static bool should_mark_for_compression(InT<T> old_value, InT<T> new_value) noexcept
    {
        return !same_value(old_value, zero) && same_value(new_value, zero);
    }
};

/**
 * @brief Specialization for Disabled Fast Compression (Zero Overhead).
 */
template <typename Derived, typename T>
class ProxyFastCompPolicy<Derived, T, false> : public ProxyBase<Derived, T, Chunk<T>>
{
  public:
    using ProxyBase<Derived, T, Chunk<T>>::ProxyBase;
    using ProxyBase<Derived, T, Chunk<T>>::chunk_;

  protected:
    /// @brief Nothing to record on the chunk without fast block compression.
    static void set_info_on_chunk() {}

    /**
     * @brief Counter-mode: called when the per-chunk zero-counter reaches
     *        the chunk size (every element is now zero) -- compresses the
     *        chunk once the buffer confirms it.
     * @details Counter mode == !use_fast_block_compression, hence this
     *          specialisation. The counter only sees the writes of the proxy:
     *          a raw store (arr(i) = v after alloc_chunk()) leaves it high, and
     *          compressing on its word alone loses that value. So the buffer is
     *          counted first; when it disagrees, the pending write is stored and
     *          the counter re-stated instead.
     * @param pending the caller has not stored its zero yet (it returns right
     *        after this call): this proxy's element counts as zero, and is
     *        written when the chunk stays.
     */
    void manage_full_zero(this const Derived& self, bool pending = false);
};

#ifdef __clang__
    #define CHUNK_INHERIT_CTOR_TYPENAME typename
#else
    #define CHUNK_INHERIT_CTOR_TYPENAME
#endif

/*!
 * \brief Lazy-write proxy returned by Chunk's non-const operator[].
 *
 * Lets `chunk[i] = value` skip materialising the chunk when `value` is its
 * compressible constant: operator= detects it and routes it to the
 * compression-marking path.
 */

template <typename T>
// no move assignment on purpose -- assigning a proxy
// WRITES the element (see its operator=); a defaulted move would rebind it instead.
// NOLINTNEXTLINE(cppcoreguidelines-special-member-functions)
class Proxy : public ProxyFastCompPolicy<Proxy<T>, T, chunk_config::use_fast_block_compression>
{
  public:
    /// @brief Write the element's value, read through proxy.read_pure(), to @p os.
    /// @return @p os.
    friend std::ostream& operator<<(std::ostream& os, const Proxy& proxy)
    {
        // Through the read entry, like operator T(): values[elem_offset] is stale while a
        // deferred op pends on this offset.
        os << proxy.read_pure();
        return os;
    }

    using ChunkType = Chunk<T>;
    using Base      = ProxyBase<Proxy, T, Chunk<T>>;

    using CompressionManagerType = CompressionManager<T, ChunkType>;
    using FastCompPolicy         = ProxyFastCompPolicy<Proxy, T, chunk_config::use_fast_block_compression>;

    friend Base;
    friend FastCompPolicy;

    using FastCompPolicy::set_info_on_chunk;

    using Base::queue_as_candidate;
    using Base::set_array_id;

    using Base::candidate_flag_; ///< Per-chunk compression flag pointer
    using Base::candidate_flags; ///< Global compression tracking array

    /// @brief Functor wrapping operator% for apply_compound_operation().
    struct modulo
    {
        /// @brief Apply operator% to the two operands.
        /// @return lhs % rhs.
        static constexpr T operator()(InT<T> lhs, InT<T> rhs) noexcept
        {
            return lhs % rhs;
        }
    };

  private:
    using Manager = TypeState<Chunk, T>;

    using Base::read_values;
    using Base::values_;

    using Base::elem_offset_;
    /// Reference to the associated chunk.
    ///
    using Base::chunk_; ///< owning chunk

    using Base::array_id_; ///< array index for this array

    using Base::chunk_index_;       ///< chunk index
    using Base::chunk_size_frozen_; ///< non-zero on a proxy rebuilt from a replay context
    using Base::ptr_on_array_;      ///< pointer to array (for array lookup)

    using Base::arithmetic_assign;

    using ValuesTypeRef = Base::AtomicPtrRefT;

    constexpr static T zero{};

    static constexpr bool is_bool     = std::is_same_v<T, bool>;
    static constexpr bool is_not_bool = !is_bool;

    // clear_candidate_flag(), set_array_id() and the
    // mark_for_compression_* family live on ProxyFastCompPolicy<..., true>;
    // manage_full_zero() on the <..., false> (counter) specialisation.

    /**
     * @brief Whether the owning chunk is currently compressed to its
     *        constant.
     * @return true if the chunk is compressed.
     */
    [[nodiscard]] bool is_constant() const noexcept
    {
        return chunk_.is_first_value();
    }

    /**
     * @brief Materialise the owning chunk (allocate + init), pinning the
     *        active chunk size for this array first in dynamic builds.
     */
    void create_value() const noexcept;

    /**
     * @brief Materialise the owning chunk only if `need_alloc` is true (the
     *        chunk is currently compressed).
     * @param need_alloc Whether materialisation is actually needed.
     */
    void create_value(bool need_alloc) const noexcept
    {
        if (need_alloc)
        {
            create_value();
        }
    }

    /**
     * @brief Run `write_fn` under the write-synchronisation protocol,
     *        registering this chunk's compression-tracking info first
     *        (fast-block-compression builds only).
     * @tparam WriteFn Callable performing the actual write.
     * @param write_fn The write to perform.
     * @return Whatever Base::write_with_optional_lock_impl() returns.
     */
    template <typename WriteFn>
    CHUNK_FORCE_INLINE bool write_with_optional_lock(WriteFn write_fn) noexcept;
    /**
     * @brief Perform the actual write: install @p value at this proxy's index,
     *        materialising the chunk first if it is currently compressed.
     * @param vals The chunk's values pointer, loaded by the caller inside the
     *        write session; it decides whether to materialise.
     * @param value Value to write.
     * @return The pointer the store went through: @p vals, or the one loaded
     *         again after the materialisation.
     */
    T* perform_core_assignment(T* vals, InT<T> value) const noexcept;

    /**
     * @brief Shared implementation behind operator/=, operator*= and operator%=
     *        (via apply_compound_operation()): materialise the chunk if needed,
     *        then apply `op` in a common high-precision type before truncating
     *        back to T.
     * @tparam Op Binary operator (std::divides<>, std::multiplies<>, modulo).
     * @tparam Body Callable used only on the "chunk was not written" fast path.
     * @tparam U Type of the operand being combined with the current value.
     * @param op The operator to apply.
     * @param operand Operand to combine with the current value.
     * @param lbd Called (with `op`) when the chunk was not yet written, right
     *            after materialising it.
     */
    template <typename Op, typename Body, typename U>
    void execute_arithmetic_compound_operation(Op op, [[maybe_unused]] const U& operand, Body lbd);

    /**
     * @brief Run an arbitrary in-place operation on this element,
     *        materialising the chunk first if it is currently compressed,
     *        and maintaining the counter-mode zero-tracking bookkeeping
     *        around it.
     * @tparam Lambda Callable performing the actual in-place modification.
     * @param operation The operation to run.
     */
    template <typename Lambda>
    void execute_inplace_operation(Lambda operation);

    /**
     * @brief Early-out check for operator=(): is the chunk already
     *        compressed AND is the value being assigned the compressible
     *        constant? If so, the write is a genuine no-op.
     * @tparam U Type of the value being assigned.
     * @param value Value being assigned.
     * @return true if @p value, as stored (converted to T), is zero and the
     *         chunk is already compressed.
     * @note Never while the chunk has a deferred op pending (pending_any()):
     *       that op, older than this write in program order, would replay
     *       AFTER it -- the engine's WAW guard retires it first, and this
     *       early-out sits before the engine. Constant-false serially.
     */
    template <typename U>
    [[nodiscard]] bool is_constant_and_zero(const U& value) const noexcept
    {
        return same_value(static_cast<T>(value), zero) && is_constant() && !chunk_.pending_any();
    }

    /**
     * @brief Core of operator=(): writes @p value, with an early-out when the chunk
     *        is already compressed to it; maintains the zero counter in
     *        counter-mode builds.
     * @tparam U Type of the value being assigned.
     * @param value Value to write.
     * @return The value that was written.
     */
    template <typename U>
    // InT<U>, not const U&: this is the one frame not inlined into the caller,
    // so small types cross the call by value. Non-deducible: call assign_impl<U>(v).
    T assign_impl(InT<U> value) noexcept;

    /**
     * @brief Run a write on this element, materialising the chunk if needed and
     *        maintaining the counter-mode bookkeeping (non-OMP path; async
     *        counterpart: ProxyFastCompPolicy::execute_simple_operation_async).
     * @tparam Lambda Callable performing the actual write.
     * @param operation The write to perform.
     */
    template <typename Lambda>
    void execute_simple_operation(Lambda operation);

    /**
     * @brief Shared implementation behind operator/=, operator*=, and
     *        operator%=.
     * @details First pulls any foreign deferred write (chunk.reader_sync()).
     *          Counter mode: skipped when the value is zero (the result stays
     *          zero), else execute_arithmetic_compound_operation() then the
     *          counter update. Deferred/OMP builds: Base::apply_atomic_op(),
     *          unless the value is zero AND no deferred queue is active for this
     *          thread.
     * @tparam U Type of the operand.
     * @tparam BinaryOp Binary operator to apply (divides/multiplies/modulo).
     * @param operand Operand to combine with the current value.
     * @param op The operator to apply.
     */
    template <typename U, typename BinaryOp>
    void apply_compound_operation(InT<U> operand, BinaryOp op); // InT: see assign_impl

  public:
    using CHUNK_INHERIT_CTOR_TYPENAME FastCompPolicy::ProxyFastCompPolicy;

    /**
     * @brief Construct a proxy for element `elem_offset_` of `chunk_`.
     * @param values Reference to the chunk's values pointer.
     * @param elem_offset Element offset within the chunk.
     * @param chunk Owning chunk.
     */
    explicit Proxy(ValuesTypeRef values, int elem_offset, Chunk<T>& chunk) noexcept
        : FastCompPolicy(values, elem_offset, chunk)
    {
    }

    Proxy(const Proxy& other)     = default;
    Proxy(Proxy&& other) noexcept = default;

    /** @brief Clean path: exact match or safe conversion (small operand, by value). */
    template <typename U>
        requires IsCleanAssignment<T, U>
    T operator=(const U& operand) noexcept
    {
        return assign_impl<BaseT<U>>(assigned_value(operand)); // a proxy's value, read now
    }

    /** @brief Trap path: risky conversion (e.g. float = double). */
    template <typename U>
        requires(!IsCleanAssignment<T, U>) && std::assignable_from<T&, U>
    [[deprecated("HPC WARNING: Type mismatch in assignment. Use 'f' suffix for floats.")]]
    T operator=(const U& operand) noexcept
    {
        return assign_impl<T>(static_cast<T>(operand));
    }

    /**
     * @brief Proxy-to-proxy assignment: read `from`'s current value through
     *        operator T() (gated read) and write it into this proxy's slot
     *        through assign_impl() (the full write engine).
     * @param from Proxy to read the value from.
     * @return *this.
     */
    const Proxy& operator=(const Proxy& from) noexcept;

    /**
     * @brief Negation of is_constant().
     * @return true if the chunk is materialised (not compressed).
     */
    [[nodiscard]] bool is_not_constant() const noexcept
    {
        return chunk_.is_not_first_value();
    }

    /**
     * @brief Re-state the owning chunk's zero count after a BULK fill that did
     *        not go through this write path.
     *
     * @details n_val_eq_zero_ is maintained per write, and manage_full_zero()
     *          fires on `n_val_eq_zero_ == chunk_size` exactly. A direct store
     *          into the buffer leaves the counter wrong, and a later write can
     *          then compress a chunk that is not all zero. The counter is in a
     *          private base of Chunk<T> befriending only this proxy, hence the
     *          verb here. Caller: RechunkSupport::rechunk_refill()'s raw-fill; a
     *          no-op when counters are compiled out.
     *
     * @param n_zeros number of zero cells over the chunk's FULL chunk_size()
     *        window -- the same window is_full_zero() is asked about, so the
     *        untouched tail of a partially-filled last chunk counts too.
     */
    void resync_n_val_eq_zero(CounterValueT n_zeros) const noexcept
    {
        chunk_.set_n_val_eq_zero(n_zeros);
    }

    /**
     * @brief Counter mode: compress the owning chunk if its zero count says it
     *        is all zero -- what the write bringing the count to chunk_size()
     *        does (perform_core_assignment), for a BULK store that bypassed it.
     *
     * @details Call after resync_n_val_eq_zero(). Pins the ambient geometry and
     *          allocator set the free routes by, as the write path does.
     *          Always false when counters are compiled out (fast block
     *          compression: the pass folds the chunk).
     * @return true when the chunk was folded: its buffer is gone.
     */
    [[nodiscard]] bool fold_if_full_zero() const;

    /**
     * @brief Add @p operand to this element in place.
     * @tparam U Type of the operand.
     * @param operand Operand to add.
     * @return This proxy. Converting it to T reads the resulting value,
     *         synchronised (operator T() -> read_pure()); discarding it,
     *         as `a[i] += x;` does, keeps the operation fully deferrable.*/
    template <typename U>
        requires IsCleanCompoundOp<T, U> && ElementAddable<T>
    Proxy operator+=(const U& operand) noexcept
    {
        this->template arithmetic_assign<U>(operand, std::plus<>{});
        return *this;
    }

    /**
     * @brief Add -- an operand that is not clean (e.g. int += double): converted
     *        to T first, as ProxyBase::operator+= does, on every path.
     * @tparam U Type of the operand.
     * @param operand Operand, converted to T.
     * @return This proxy (see the clean overload).*/
    template <typename U>
        requires(!IsCleanCompoundOp<T, U>) && std::is_convertible_v<U, T> && ElementAddable<T>
    [[deprecated("HPC WARNING: Type mismatch in +=: the operand is converted to the element type first.")]]
    Proxy operator+=(const U& operand) noexcept
    {
        return this->operator+=(static_cast<T>(operand));
    }

    /**
     * @brief Subtract @p operand from this element in place.
     * @tparam U Type of the operand.
     * @param operand Operand to subtract.
     * @return This proxy. Converting it to T reads the resulting value,
     *         synchronised (operator T() -> read_pure()); discarding it,
     *         as `a[i] += x;` does, keeps the operation fully deferrable.*/
    template <typename U>
        requires IsCleanCompoundOp<T, U> && ElementSubtractable<T>
    Proxy operator-=(const U& operand) noexcept
    {
        this->template arithmetic_assign<U>(operand, std::minus<>{});
        return *this;
    }

    /**
     * @brief Subtract -- an operand that is not clean (e.g. int -= double): converted
     *        to T first, as ProxyBase::operator+= does, on every path.
     * @tparam U Type of the operand.
     * @param operand Operand, converted to T.
     * @return This proxy (see the clean overload).*/
    template <typename U>
        requires(!IsCleanCompoundOp<T, U>) && std::is_convertible_v<U, T> && ElementSubtractable<T>
    [[deprecated("HPC WARNING: Type mismatch in -=: the operand is converted to the element type first.")]]
    Proxy operator-=(const U& operand) noexcept
    {
        return this->operator-=(static_cast<T>(operand));
    }

    /**
     * @brief Divide this element by @p operand in place.
     * @tparam U Type of the operand.
     * @param operand Divisor. Integer element: check builds stop on operand == 0
     *        (internal::check_integer_divisor); a floating one gives inf/NaN.
     * @return This proxy. Converting it to T reads the resulting value,
     *         synchronised (operator T() -> read_pure()); discarding it,
     *         as `a[i] += x;` does, keeps the operation fully deferrable.*/
    template <typename U>
        requires IsCleanCompoundOp<T, U> && ElementDivisible<T>
    Proxy operator/=(const U& operand) noexcept
    {
        internal::check_integer_divisor<T>(operand, "/=");
        if constexpr (std::is_integral_v<T> && std::is_integral_v<BaseT<U>> && !std::is_same_v<T, BaseT<U>>)
        {
            if (const BaseT<U> divisor = operand; internal::divisor_outside_element<T>(divisor)) [[unlikely]]
            {
                *this = static_cast<T>(static_cast<T>(*this) / divisor);
                return *this;
            }
        }
        apply_compound_operation<U>(operand, std::divides<>());
        return *this;
    }

    /**
     * @brief Divide -- an operand that is not clean (e.g. int /= double): converted
     *        to T first, as ProxyBase::operator+= does, on every path.
     *        An integer element divided by 0.5 is divided by 0 (check builds stop).
     * @tparam U Type of the operand.
     * @param operand Operand, converted to T.
     * @return This proxy (see the clean overload).*/
    template <typename U>
        requires(!IsCleanCompoundOp<T, U>) && std::is_convertible_v<U, T> && ElementDivisible<T>
    [[deprecated("HPC WARNING: Type mismatch in /=: the operand is converted to the element type first.")]]
    Proxy operator/=(const U& operand) noexcept
    {
        return this->operator/=(static_cast<T>(operand));
    }

    /**
     * @brief Multiply this element by @p operand in place.
     * @tparam U Type of the operand.
     * @param operand Multiplier.
     * @return This proxy. Converting it to T reads the resulting value,
     *         synchronised (operator T() -> read_pure()); discarding it,
     *         as `a[i] += x;` does, keeps the operation fully deferrable.*/
    template <typename U>
        requires IsCleanCompoundOp<T, U> && ElementMultipliable<T>
    Proxy operator*=(const U& operand) noexcept
    {
        apply_compound_operation<U>(operand, std::multiplies<>());
        return *this;
    }

    /**
     * @brief Multiply -- an operand that is not clean (e.g. int *= double): converted
     *        to T first, as ProxyBase::operator+= does, on every path.
     * @tparam U Type of the operand.
     * @param operand Operand, converted to T.
     * @return This proxy (see the clean overload).*/
    template <typename U>
        requires(!IsCleanCompoundOp<T, U>) && std::is_convertible_v<U, T> && ElementMultipliable<T>
    [[deprecated("HPC WARNING: Type mismatch in *=: the operand is converted to the element type first.")]]
    Proxy operator*=(const U& operand) noexcept
    {
        return this->operator*=(static_cast<T>(operand));
    }

    /**
     * @brief Compute this element modulo @p operand in place. Integral T only; a
     *        no-op passthrough (the element unchanged) for non-integral T.
     * @tparam U Type of the operand.
     * @param operand Modulus. Check builds stop on operand == 0
     *        (internal::check_integer_divisor).
     * @return This proxy. Converting it to T reads the resulting value,
     *         synchronised (operator T() -> read_pure()); discarding it,
     *         as `a[i] += x;` does, keeps the operation fully deferrable.*/
    template <typename U>
        requires IsCleanCompoundOp<T, U> && ElementModulable<T>
    Proxy operator%=(const U& operand) noexcept
    {
        if constexpr (std::is_integral_v<T>)
        {
            internal::check_integer_divisor<T>(operand, "%=");
            if constexpr (std::is_integral_v<BaseT<U>> && !std::is_same_v<T, BaseT<U>>)
            {
                if (const BaseT<U> divisor = operand; internal::divisor_outside_element<T>(divisor)) [[unlikely]]
                {
                    *this = static_cast<T>(static_cast<T>(*this) % divisor);
                    return *this;
                }
            }
            apply_compound_operation<U>(operand, typename Base::modulo{});
            return *this;
        }
        else
        {
            return *this;
        }
    }

    /**
     * @brief Modulo -- an operand that is not clean (e.g. int %= long): converted
     *        to T first, as ProxyBase::operator+= does, on every path.
     * @tparam U Type of the operand.
     * @param operand Operand, converted to T.
     * @return This proxy (see the clean overload).*/
    template <typename U>
        requires(!IsCleanCompoundOp<T, U>) && std::is_convertible_v<U, T> && ElementModulable<T>
    [[deprecated("HPC WARNING: Type mismatch in %=: the operand is converted to the element type first.")]]
    Proxy operator%=(const U& operand) noexcept
    {
        return this->operator%=(static_cast<T>(operand));
    }

    /**
     * @brief Implicit read conversion: returns the element's current value.
     *
     * @details The write entry does not flush, so a read must pull any deferred
     *          write queued for this offset: a plain values[elem_offset] could return a
     *          superseded value. zero_or_value::Proxy / zero_any::Proxy inherit ProxyBase::operator T()
     *          (read_pure()).
     *
     *          Same pre-filter as ArrayChunkBase::sync_chunk(): the dirty bit is
     *          set by the deferred-enqueue path, so a clear bit means the fast
     *          read stands. Folds to constant false in serial builds.
     */
    // NOLINTNEXTLINE(google-explicit-constructor): a proxy reads as its value
    operator T() const noexcept;

    // No address, and do not add operator T&(): `arr[nc] = val` would route
    // through it and materialise blocks for nothing. Hence foo(T&) rejects a[i].
    T*       operator&()       = delete ("no stable address: the chunk may be compressed or moved");
    const T* operator&() const = delete ("no stable address: the chunk may be compressed or moved");

    /**
     * @brief The table number of array @p ptr.
     * @param ptr The array to look up.
     * @return The table number registered for @p ptr.
     */
    [[nodiscard]] static int get_array_id(ArrayKey<Chunk<T>> ptr) noexcept
    {
        return array_registry->get_array_id(ptr);
    }

    /**
     * @brief This proxy's table number: the armed one (operator[] arms it),
     *        the registry lookup otherwise.
     * @param array_ptr This proxy's array (ptr_on_array).
     * @return The table number of @p array_ptr.
     */
    [[nodiscard]] int get_array_id_cached(ArrayKey<Chunk<T>> array_ptr) const noexcept
    {
        return this->array_id_ >= 0 ? this->array_id_ : get_array_id(array_ptr);
    }

    /// Registry of every zero::Array: array address -> table number.
    static inline constinit internal::LazyImmortal<PointerMap<T>> array_registry;
};

} // namespace zero

} // namespace shrink_array

#include "chunk/internal/zero_proxy_inline.h" // the template bodies