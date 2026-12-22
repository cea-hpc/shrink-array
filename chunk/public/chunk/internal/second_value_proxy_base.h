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

#include <functional>  // std::divides, std::multiplies
#include <type_traits> // std::is_integral_v, std::is_same_v, std::is_convertible_v
#include <utility>     // std::forward

#include "chunk/bit.h"    // is_bool_like_v: bool and Bit share the bool path
#include "chunk/config.h" // chunk_config::use_fast_block_compression, build_config::do_check
#include "chunk/internal/concept_is_clean_assignment.h" // BaseT, IsCleanCompoundOp, ElementMultipliable, ElementModulable
#include "chunk/internal/def_force_inline.h"            // CHUNK_FORCE_INLINE
#include "chunk/internal/in_t.h"                        // InT<T>
#include "chunk/internal/proxy_base.h"                  // ProxyBase
#include "chunk/log.h"                                  // CHUNK_LOG (the operators bool has not)
#include "chunk/internal/same_value.h"                  // same_value

namespace shrink_array
{

// ============================================================================
// SecondValueProxyBase: logic shared by zero_or_value::Proxy and zero_any::Proxy (second_value, etc.)
// ============================================================================

/**
 * @brief Base class for proxies with a second_value (CRTP)
 * @tparam Derived The derived proxy class (zero_or_value::Proxy<T> or zero_any::Proxy<T>)
 * @tparam T The underlying type
 * @tparam ChunkT The chunk type (zero_or_value::Chunk<T> or zero_any::Chunk<T>)
 */

template <typename Derived, typename T, typename ChunkT>
class SecondValueProxyBase : public ProxyBase<Derived, T, ChunkT>
{
  public:
    using Base = ProxyBase<Derived, T, ChunkT>;
    friend Base;

    using Base::array_id_;
    using Base::chunk_;
    using Base::chunk_index_;
    using Base::derived;
    using Base::elem_offset_;
    using Base::is_first_value;
    using Base::is_not_first_value;
    using Base::queue_as_candidate;
    using Base::values_;

    using typename Base::AtomicPtrRefT;
    using ValuesTypeRef = AtomicPtrRefT;

    // Declared by ProxyBase in every mode (serial too); only their use is mode-specific.
    using Base::candidate_flag_;
    using Base::candidate_flags;

    // ========================================================================
    // CRTP: Access to derived class
    // ========================================================================

    /**
     * @brief Whether the chunk is compressed to its second constant (the derived
     *        class knows the second_index for non-bool types).
     * @return true if the chunk is compressed to the second constant.
     */
    [[nodiscard]] bool is_second_value() const noexcept
    {
        return derived().is_second_value();
    }

    /**
     * @brief Negation of is_constant().
     * @return true if the chunk is materialised (compressed to neither constant).
     */
    [[nodiscard]] bool is_not_constant() const noexcept
    {
        return !is_constant();
    }

    /**
     * @brief Multiply this element by @p operand in place.
     * @tparam U Type of the operand.
     * @param operand Multiplier.
     * @return This proxy. Converting it to T is a synchronised read
     *         (operator T() -> read_pure()); discarding it, as `a[i] += x;`
     *         does, keeps the operation deferrable.*/
    template <typename U>
        requires IsCleanCompoundOp<T, U> && ElementMultipliable<T>
    Derived operator*=(const U& operand) noexcept
    {
        // Multiplying by 1 writes nothing, and reads nothing: the returned proxy
        // is read through read_pure() and its gate. BaseT<U> is the arithmetic
        // type even if U is a Proxy.
        if (operand == static_cast<BaseT<U>>(1))
        {
            return derived();
        }

        derived().template apply_compound_operation<U>(std::multiplies<>{}, operand);
        return derived();
    }

    /**
     * @brief Multiply by an operand that is not clean (e.g. int *= double):
     *        converted to T first, as operator+= does.
     * @tparam U Type of the operand.
     * @param operand Multiplier, converted to T.
     * @return This proxy (see the clean overload).*/
    template <typename U>
        requires(!IsCleanCompoundOp<T, U>) && std::is_convertible_v<U, T> && ElementMultipliable<T>
    [[deprecated("HPC WARNING: Type mismatch in *=: the operand is converted to the element type first.")]]
    Derived operator*=(const U& operand) noexcept
    {
        return this->operator*=(static_cast<T>(operand));
    }

    /**
     * @brief Divide this element by @p operand in place.
     * @tparam U Type of the operand.
     * @param operand Divisor. Integer element: check builds stop on operand == 0
     *        (internal::check_integer_divisor); a floating one gives inf/NaN.
     * @return This proxy (see operator*=).*/
    template <typename U>
        requires IsCleanCompoundOp<T, U> && ElementDivisible<T>
    Derived operator/=(const U& operand) noexcept
    {
        internal::check_integer_divisor<T>(operand, "/=");
        if constexpr (std::is_integral_v<T> && std::is_integral_v<BaseT<U>> && !std::is_same_v<T, BaseT<U>>)
        {
            if (const BaseT<U> divisor = operand; internal::divisor_outside_element<T>(divisor)) [[unlikely]]
            {
                derived() = static_cast<T>(static_cast<T>(derived()) / divisor);
                return derived();
            }
        }

        // Dividing by 1 changes nothing: no write, no read (see operator*=).
        if (operand == static_cast<BaseT<U>>(1))
        {
            return derived();
        }
        derived().template apply_compound_operation<U>(std::divides<>{}, operand);
        return derived();
    }

    /**
     * @brief Divide by an operand that is not clean (e.g. int /= double):
     *        converted to T first, as operator+= does. An integer element
     *        divided by 0.5 is divided by 0 (check builds stop).
     * @tparam U Type of the operand.
     * @param operand Divisor, converted to T.
     * @return This proxy (see the clean overload).*/
    template <typename U>
        requires(!IsCleanCompoundOp<T, U>) && std::is_convertible_v<U, T> && ElementDivisible<T>
    [[deprecated("HPC WARNING: Type mismatch in /=: the operand is converted to the element type first.")]]
    Derived operator/=(const U& operand) noexcept
    {
        return this->operator/=(static_cast<T>(operand));
    }

    /**
     * @brief Compute this element modulo @p operand in place.
     * @tparam U Type of the operand.
     * @param operand Modulus. Check builds stop on operand == 0
     *        (internal::check_integer_divisor).
     * @return This proxy (see operator*=).*/
    template <typename U>
        requires IsCleanCompoundOp<T, U> && ElementModulable<T>
    Derived operator%=(const U& operand) noexcept
    {
        if constexpr (std::is_integral_v<T>)
        {
            internal::check_integer_divisor<T>(operand, "%=");
            if constexpr (std::is_integral_v<BaseT<U>> && !std::is_same_v<T, BaseT<U>>)
            {
                if (const BaseT<U> divisor = operand; internal::divisor_outside_element<T>(divisor)) [[unlikely]]
                {
                    derived() = static_cast<T>(static_cast<T>(derived()) % divisor);
                    return derived();
                }
            }
            // A non-zero slot can land on zero (4 % 2): apply_compound_operation
            // counts it, so the chunk can reach "full first value" and fold.
            derived().template apply_compound_operation<U>(typename Base::modulo{}, operand);
            return derived();
        }
        else
        {
            CHUNK_LOG(error, general,
                      "operator not implemented (requires an integral type): the element is "
                      "left unchanged");
            return derived();
        }
    }

    /**
     * @brief Modulo by an operand that is not clean (e.g. int %= long):
     *        converted to T first, as operator+= does.
     * @tparam U Type of the operand.
     * @param operand Modulus, converted to T.
     * @return This proxy (see the clean overload).*/
    template <typename U>
        requires(!IsCleanCompoundOp<T, U>) && std::is_convertible_v<U, T> && ElementModulable<T>
    [[deprecated("HPC WARNING: Type mismatch in %=: the operand is converted to the element type first.")]]
    Derived operator%=(const U& operand) noexcept
    {
        return this->operator%=(static_cast<T>(operand));
    }

  protected:
    /**
     * @brief Construct a proxy for element `elem_offset_` of `chunk_`.
     * @param values Reference to the chunk's values pointer.
     * @param elem_offset Element offset within the chunk.
     * @param chunk Owning chunk.
     */
    explicit SecondValueProxyBase(ValuesTypeRef values, int elem_offset, ChunkT& chunk) noexcept
        : Base(values, elem_offset, chunk)
    {
    }

    /**
     * @brief Negation of is_second_value().
     * @return true if the chunk is NOT compressed to the second constant.
     */
    [[nodiscard]] bool is_not_second_value() const noexcept
    {
        return !is_second_value();
    }

    /**
     * @brief Whether the chunk is compressed to EITHER constant (first or second).
     * @return true if the chunk is compressed.
     */
    [[nodiscard]] bool is_constant() const noexcept
    {
        return is_first_value() || is_second_value();
    }

    /**
     * @brief Pre-check shared by every variant: the write is of a constant.
     * @details Whatever the chunk's state, writing one of its two constants takes
     *          the marking path (read of the old value, queue_as_candidate);
     *          should_mark_for_compression() then keeps the writes with old != new,
     *          and the queue flag lists a chunk once per pass. Testing only chunks
     *          already at the other constant is not enough: a chunk materialised by
     *          a plain value and written back element by element must be queued
     *          too, or it stays materialised for the run. Cost, on writes of a
     *          constant only: an old-value read, a compare, and the flag's CAS on
     *          the first such write per pass. The candidate list then also holds
     *          chunks not constant at the pass, which scans them for nothing.
     * @param new_value The new value to check.
     * @param first_value The first constant value to compare against.
     * @param second_val The second constant value to compare against.
     * @return true if new_value is first_value or second_val.
     */
    [[nodiscard]] static bool
    pre_check_mark_for_compression_strict(InT<T> new_value, InT<T> first_value, InT<T> second_val) noexcept
    {
        return same_value(new_value, first_value) || same_value(new_value, second_val);
    }

    // --- Boolean overloads ---
    /**
     * @brief Marks block for compression based on a boolean new value
     * @param new_value The new boolean value
     * @note Uses false and true as constant values for comparison
     */
    void mark_for_compression_if_needed(bool new_value) const;

    /**
     * @brief Marks block for compression with custom constant values
     * @param second_val The second constant value
     * @param new_value The new value to be set
     * @param first_value The first constant value
     */
    void mark_for_compression_if_needed(InT<T> second_val, InT<T> new_value, InT<T> first_value) const
    {
        const bool passes_pre_check = passes_mark_pre_check(new_value, first_value, second_val);
        mark_for_compression_impl(Base::read_values(), new_value, passes_pre_check, second_val, first_value);
    }

    /**
     * @brief Marking for a caller that stores AFTER marking (zero_any::Proxy's
     *        assignment: mark, then perform_core_assignment).
     * @details Same test as mark_for_compression_if_needed() above, except that
     *          the memory check expects the OLD value: before the store memory
     *          still holds it, and expecting the new one would queue the chunk on
     *          every write that changes the value, whatever should_mark said.
     * @param second_val  The second constant value
     * @param new_value   The value about to be stored
     * @param first_value The first constant value
     * @param vals The chunk's values pointer, loaded by the caller inside the
     *        write session and not reloaded here
     *        (see zero_any::Proxy::handle_no_bool_assignment).
     */
    void
    mark_for_compression_before_store(InT<T> second_val, InT<T> new_value, InT<T> first_value, const T* vals) const;

    /**
     * @brief Marks block for compression with an explicit old boolean value
     *        (to avoid a race), not read back from values[elem_offset].
     * @param old_value The previous boolean value.
     * @param new_value The new boolean value.
     */
    void mark_for_compression_if_needed(bool old_value, bool new_value) const
    {
        const bool passes_pre_check = passes_mark_pre_check(new_value, false, true);
        mark_for_compression_impl(old_value, new_value, passes_pre_check, true, false);
    }

    /**
     * @brief Marks block for compression with explicit old and new values
     * @param second_val The second constant value
     * @param old_value The previous value (provided explicitly to avoid race)
     * @param new_value The new value to be set
     * @param first_value The first constant value
     */
    void mark_for_compression_if_needed(InT<T> second_val, InT<T> old_value, InT<T> new_value, InT<T> first_value) const
    {
        const bool passes_pre_check = passes_mark_pre_check(new_value, first_value, second_val);
        mark_for_compression_impl(old_value, new_value, passes_pre_check, second_val, first_value);
    }

    /**
     * @brief Write operation with metadata initialization.
     * @tparam WriteFn Callable type for write operation.
     * @param write_fn Function to execute after metadata setup.
     * @details Fast/slow path locking, after set_array_id_ptr_is_inside_chunk()
     *          (needed by the fast-block-compression path).
     */
    template <typename WriteFn>
    [[nodiscard]] CHUNK_FORCE_INLINE bool write_with_optional_lock_with_set_ptr(WriteFn write_fn) noexcept;

    /**
     * @brief Static form of mark_for_compression_if_needed_with_value() for async
     *        callers that hold only a proxy reference.
     * @param proxy Proxy whose compression marking to trigger.
     * @param old_value Value before the write.
     * @param new_value Value after the write.
     */
    static void
    mark_for_compression_if_needed_with_value_async(const Derived& proxy, InT<T> old_value, InT<T> new_value)
    {
        proxy.mark_for_compression_if_needed_with_value(old_value, new_value);
    }

  private:
    static constexpr bool is_bool     = is_bool_like_v<T>; // bool and Bit (bit.h)
    static constexpr bool is_not_bool = !is_bool;

    /**
     * @brief Does this write pass the variant's marking pre-check?
     * @details CRTP call of Derived::pre_check_mark_for_compression(), by default
     *          pre_check_mark_for_compression_strict(). It does not look at the
     *          chunk's state (see there). zero_or_value adds that the rank has a
     *          candidate list for the value; zero_any and pattern widen it.
     * @note Invariant: it never rejects a write that
     *       should_mark_for_compression() would accept, or the chunk would stay
     *       materialised for the run.
     * @param new_value The new value to check.
     * @param first_value The first constant value to compare against.
     * @param second_val The second constant value to compare against.
     * @return true if the write is worth the marking path.
     */
    [[nodiscard]] bool passes_mark_pre_check(InT<T> new_value, InT<T> first_value, InT<T> second_val) const noexcept;

    /**
     * @brief Default pre-check hook: the strict test (a constant is written).
     *        Every variant shadows it: zero_or_value narrows it (has_candidate_list),
     *        zero_any and pattern widen it.
     * @details Variants that widen should_mark_for_compression() MUST widen this
     *          too, or the extra clauses are unreachable.
     * @param new_value The new value to check.
     * @param first_value The first constant value to compare against.
     * @param second_val The second constant value to compare against.
     * @return true if the write is worth examining further.
     */
    [[nodiscard]] bool
    pre_check_mark_for_compression(InT<T> new_value, InT<T> first_value, InT<T> second_val) const noexcept
    {
        return pre_check_mark_for_compression_strict(new_value, first_value, second_val);
    }

    /**
     * @brief Core logic for 2-value compression marking.
     * @details When @p passes_pre_check is true (see passes_mark_pre_check()), adds
     *          this element to the compression candidate list if the transition
     *          qualifies (derived().should_mark_for_compression()) or if memory no
     *          longer holds @p expected_in_memory (race with a concurrent writer).
     * @tparam Args Extra args forwarded to should_mark_for_compression()
     *              (the second/first constant values).
     * @param old_value Value before the write.
     * @param new_value Value after the write.
     * @param expected_in_memory The value this write expects to still be in
     *                           memory.
     * @param passes_pre_check Fast pre-check result; when false, this call is a no-op.
     * @param compression_args Extra args forwarded to should_mark_for_compression().
     */
    template <typename... Args>
    void mark_for_compression_core(InT<T> old_value,
                                   InT<T> new_value,
                                   InT<T> expected_in_memory,
                                   bool   passes_pre_check,
                                   Args&&... compression_args) const;

    /**
     * @brief mark_for_compression_core() after the write: new_value is the
     *        expected-in-memory value.
     * @tparam Args Extra args forwarded to mark_for_compression_core().
     * @param old_value Value before the write.
     * @param new_value Value after the write.
     * @param passes_pre_check Fast pre-check result (see mark_for_compression_core()).
     * @param args Extra args forwarded to mark_for_compression_core().
     */
    template <typename... Args>
    void mark_for_compression_impl(InT<T> old_value, InT<T> new_value, bool passes_pre_check, Args&&... args) const
    {
        mark_for_compression_core(old_value, new_value, new_value, passes_pre_check, std::forward<Args>(args)...);
    }
};

} // namespace shrink_array

#include "chunk/internal/second_value_proxy_base_inline.h" // the template bodies