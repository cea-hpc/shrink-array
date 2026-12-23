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
 * @file element_ref.h
 * @brief ElementRef: what the non-const operator[] (at, front, back) returns --
 *        the write proxy, usable as a temporary only.
 *
 * @details `auto v = a[i];` keeps the PROXY, where std::vector's `auto` copies
 *          the value: v follows the element and dies with the array's storage
 *          (resize, re-chunk, ...). Code ported from std::vector wants
 *          `T v = a[i];`. The declaration itself cannot be refused: since
 *          C++17 `auto v = a[i];` constructs v in place from the prvalue.
 *
 *          Every USE of v is refused instead: each operation of ElementRef is
 *          &&-qualified (a temporary: `a[i] = x`, `T y = a[i]`, `a[i] + b[j]`,
 *          ...), and its &-qualified twin -- selected by a NAMED ElementRef --
 *          is a static_assert with the message below. The library still names
 *          proxies internally (ArrayChunkBase::element_proxy). Every operation
 *          is force-inlined so the optimised code is the bare proxy's (GCC may
 *          otherwise keep e.g. a complex `*=` out of line).
 *          -DCHUNK_LOOSE_ELEMENT_REF returns the bare proxy
 *          (build_config::strict_element_ref).
 *
 *          The iterators yield values already (`for (auto x : a)` copies).
 *          A generic function that takes a[i] by value or by forwarding
 *          reference and then uses its parameter trips the same assertion:
 *          convert first (`f(T(a[i]))`), or forward the parameter
 *          (`std::forward<decltype(e)>(e) = x`, which std::vector code accepts
 *          too).
 *
 *          A proxy meant to be kept: `auto&& ref = a[i]; std::move(ref) = x;` --
 *          std::move says so, and the rules of the proxy apply (it must not
 *          outlive the storage).
 */

#include <ostream>     // std::basic_ostream (operator<<)
#include <type_traits> // std::remove_cvref_t, std::is_same_v, std::is_class_v
#include <utility>     // std::move, std::forward

#include "chunk/bit.h"                       // is_packed_bit_v (operator bool)
#include "chunk/internal/def_force_inline.h" // CHUNK_FORCE_INLINE: the wrapper must cost nothing

namespace shrink_array
{

template <typename P, typename T>
class ElementRef;

namespace internal
{
/// @brief Tag of ElementRef's constructor from an array and an index.
struct FromArray
{
};
/// @brief The tag's value.
inline constexpr FromArray from_array{};

/// @brief Always false, but only once instantiated: the static_assert of the
///        &-qualified operators fires when one of them is selected, not before.
template <typename...>
inline constexpr bool misuse = false;

/// @brief Is @p X a specialisation of ElementRef?
template <typename X>
inline constexpr bool is_element_ref = false;
/// @brief A specialisation of ElementRef is one.
template <typename P, typename T>
inline constexpr bool is_element_ref<ElementRef<P, T>> = true;

/// @brief The operand an ElementRef hands to its proxy: the other side's proxy
///        when it is an ElementRef too (so proxy-to-proxy operations keep their
///        own semantics), the operand itself otherwise.
/// @note constexpr already implies inline; CHUNK_FORCE_INLINE's `inline` comes with
///       its always_inline attribute (internal/def_force_inline.h).
template <typename U>
CHUNK_FORCE_INLINE constexpr decltype(auto) unwrap(U&& operand) noexcept // NOSONAR(cpp:S5408)
{
    if constexpr (is_element_ref<std::remove_cvref_t<U>>)
    {
        static_assert(!std::is_lvalue_reference_v<U>,
                      ""
                      "a named element proxy is used as an operand: `auto v = a[i];` keeps a PROXY that follows the "
                      "element -- write `T v = a[i];` (or pass std::move(v) where the proxy is meant)");
        return std::forward<U>(operand).proxy();
    }
    else
    {
        return std::forward<U>(operand);
    }
}

} // namespace internal

/// @brief The message of every refused use of a named ElementRef.
#define CHUNK_ELEMENT_REF_MISUSE                                                                                 \
    "a named element proxy is used: `auto v = a[i];` keeps a PROXY that follows the element and dies with the "  \
    "array's storage -- write `T v = a[i];` (or std::move(v) where the proxy is meant; a generic function that " \
    "takes a[i] by value or forwarding reference: pass T(a[i]))"

/**
 * @brief The write proxy @p P of an element of type @p T, usable as a temporary
 *        only (see the file comment).
 * @tparam P the proxy type (zero::Proxy<T>, zero_or_value::Proxy<T>, zero_any::Proxy<T>)
 * @tparam T the element type
 */
template <typename P, typename T>
class ElementRef
{
  public:
    using ProxyType  = P; ///< The wrapped proxy.
    using value_type = T; ///< The element type.

    /// @brief Wrap @p proxy (the operators below).
    CHUNK_FORCE_INLINE explicit ElementRef(P&& proxy) noexcept : p_(std::move(proxy)) {}

    /// @brief operator[]: the proxy built in place from the prvalue of
    ///        element_proxy(), so no copy of it exists, in any compiler.
    template <typename Array, typename Index>
    CHUNK_FORCE_INLINE ElementRef(internal::FromArray /*tag*/, Array& array, Index index) noexcept
        : p_(array.element_proxy(index))
    {
    }

    /// @brief Moved (std::move(v), an operator's result).
    ElementRef(ElementRef&&) noexcept = default;
    /// @brief Refused: a copy is a named proxy's doing (`auto w = v;`).
    ElementRef(const ElementRef& other) : p_(other.p_)
    {
        static_assert(internal::misuse<P>, CHUNK_ELEMENT_REF_MISUSE);
    }
    ~ElementRef() = default;

    // ------------------------------------------------------------------ read
    /// @brief The element's value (the proxy's gated read).
    // NOLINTNEXTLINE(google-explicit-constructor): the element reads as its value
    CHUNK_FORCE_INLINE operator T() const&& noexcept(noexcept(static_cast<T>(std::declval<const P&>())))
    {
        return static_cast<T>(p_);
    }
    /// @brief Refused: the conversion of a named element proxy.
    // NOLINTNEXTLINE(google-explicit-constructor): refused by its static_assert, implicit like its twin
    operator T() const&
    {
        static_assert(internal::misuse<P>, CHUNK_ELEMENT_REF_MISUSE);
        return static_cast<T>(p_);
    }

    /// @brief BitArray: `bool b = a[i]`, the proxy's operator bool (a
    ///        Bit converts to bool, but C++ does not chain the two conversions).
    /// @note Constrained like the proxy's operator bool (proxy_base.h), not by
    ///       `requires(const P& p) { p.operator bool(); }`: nvc++ (26.3) finds no
    ///       conversion function of the proxy in that dependent expression.
    // NOLINTNEXTLINE(google-explicit-constructor): the element reads as its value
    CHUNK_FORCE_INLINE operator bool() const&&
        requires is_packed_bit_v<T>
    {
        return p_.operator bool();
    }
    /// @brief Refused: the bool conversion of a named element proxy.
    // NOLINTNEXTLINE(google-explicit-constructor): refused by its static_assert, implicit like its twin
    operator bool() const&
        requires is_packed_bit_v<T>
    {
        static_assert(internal::misuse<P>, CHUNK_ELEMENT_REF_MISUSE);
        return false;
    }

    // ----------------------------------------------------------- assignment
    /// @brief `a[i] = b[j]`: the proxy-to-proxy assignment (gated read of b[j]).
    CHUNK_FORCE_INLINE decltype(auto) operator=(ElementRef&& from) && noexcept
    {
        return wrap(p_ = from.p_);
    }
    /// @brief Refused: assignment to a named element proxy.
    ElementRef& operator=(ElementRef&& /*from*/) & noexcept
    {
        static_assert(internal::misuse<P>, CHUNK_ELEMENT_REF_MISUSE);
        return *this;
    }
    /// @brief Refused: `a[i] = v`, v a named element proxy.
    ElementRef& operator=(const ElementRef& /*from*/) &&
    {
        static_assert(internal::misuse<P>, CHUNK_ELEMENT_REF_MISUSE);
        return *this;
    }
    /// @brief Refused: `w = v`, both named element proxies.
    ElementRef& operator=(const ElementRef& /*from*/) &
    {
        static_assert(internal::misuse<P>, CHUNK_ELEMENT_REF_MISUSE);
        return *this;
    }

    /// @brief `a[i] = {x, y, z}`: a braced list has no type for the template
    ///        below to deduce, so it initialises a T here, as on a std::vector.
    /// @details Class types only (aggregates, std::array, std::complex). An
    ///          operand that has a type still goes to the template, which
    ///          matches it exactly; a const T lvalue lands here, for the same
    ///          proxy assignment.
    CHUNK_FORCE_INLINE decltype(auto) operator=(const T& value) &&
        requires std::is_class_v<T> && requires(P& proxy, const T& v) { proxy = v; }
    {
        return wrap(p_ = value);
    }

    /// @brief `a[i] = x`: the proxy's assignment.
    template <typename U>
        requires(!std::is_same_v<std::remove_cvref_t<U>, ElementRef>) &&
                requires(P& proxy, U&& operand) { proxy = internal::unwrap(std::forward<U>(operand)); }
    CHUNK_FORCE_INLINE decltype(auto) operator=(U&& operand) &&
    {
        return wrap(p_ = internal::unwrap(std::forward<U>(operand)));
    }
    /// @brief Refused: assignment to a named element proxy.
    template <typename U>
        requires(!std::is_same_v<std::remove_cvref_t<U>, ElementRef>) &&
                requires(P& proxy, U&& operand) { proxy = std::forward<U>(operand); }
    ElementRef& operator=(U&& /*operand*/) &
    {
        static_assert(internal::misuse<U>, CHUNK_ELEMENT_REF_MISUSE);
        return *this;
    }

// The compound assignments: forwarded to the proxy where it has them.
// OP is an operator token (+=, ...), which cannot be parenthesized.
// NOLINTBEGIN(bugprone-macro-parentheses)
#define CHUNK_ELEMENT_REF_COMPOUND(OP)                                                                    \
    template <typename U>                                                                                 \
        requires requires(P& proxy, U&& operand) { proxy OP internal::unwrap(std::forward<U>(operand)); } \
    CHUNK_FORCE_INLINE decltype(auto) operator OP(U&& operand) &&                                         \
    {                                                                                                     \
        return wrap(p_ OP internal::unwrap(std::forward<U>(operand)));                                    \
    }                                                                                                     \
    template <typename U>                                                                                 \
        requires requires(P& proxy, U&& operand) { proxy OP std::forward<U>(operand); }                   \
    ElementRef& operator OP(U&& /*operand*/) &                                                            \
    {                                                                                                     \
        static_assert(internal::misuse<U>, CHUNK_ELEMENT_REF_MISUSE);                                     \
        return *this;                                                                                     \
    }
    // NOLINTEND(bugprone-macro-parentheses)

    CHUNK_ELEMENT_REF_COMPOUND(+=)
    CHUNK_ELEMENT_REF_COMPOUND(-=)
    CHUNK_ELEMENT_REF_COMPOUND(*=)
    CHUNK_ELEMENT_REF_COMPOUND(/=)
    CHUNK_ELEMENT_REF_COMPOUND(%=)
    CHUNK_ELEMENT_REF_COMPOUND(&=)
    CHUNK_ELEMENT_REF_COMPOUND(|=)
    CHUNK_ELEMENT_REF_COMPOUND(^=)
    CHUNK_ELEMENT_REF_COMPOUND(<<=)
    CHUNK_ELEMENT_REF_COMPOUND(>>=)
#undef CHUNK_ELEMENT_REF_COMPOUND

    // ------------------------------------------------- increment, decrement
    /// @brief `++a[i]`.
    CHUNK_FORCE_INLINE decltype(auto) operator++() &&
        requires requires(P& proxy) { ++proxy; }
    {
        return wrap(++p_);
    }
    /// @brief `--a[i]`.
    CHUNK_FORCE_INLINE decltype(auto) operator--() &&
        requires requires(P& proxy) { --proxy; }
    {
        return wrap(--p_);
    }
    /// @brief `a[i]++`.
    CHUNK_FORCE_INLINE decltype(auto) operator++(int) &&
        requires requires(P& proxy) { proxy++; }
    {
        return wrap(p_++);
    }
    /// @brief `a[i]--`.
    CHUNK_FORCE_INLINE decltype(auto) operator--(int) &&
        requires requires(P& proxy) { proxy--; }
    {
        return wrap(p_--);
    }
    /// @brief Refused: increment of a named element proxy.
    ElementRef& operator++() &
    {
        static_assert(internal::misuse<P>, CHUNK_ELEMENT_REF_MISUSE);
        return *this;
    }
    /// @brief Refused: decrement of a named element proxy.
    ElementRef& operator--() &
    {
        static_assert(internal::misuse<P>, CHUNK_ELEMENT_REF_MISUSE);
        return *this;
    }
    /// @brief Refused: increment of a named element proxy.
    ElementRef& operator++(int) &
    {
        static_assert(internal::misuse<P>, CHUNK_ELEMENT_REF_MISUSE);
        return *this;
    }
    /// @brief Refused: decrement of a named element proxy.
    ElementRef& operator--(int) &
    {
        static_assert(internal::misuse<P>, CHUNK_ELEMENT_REF_MISUSE);
        return *this;
    }

    // --------------------------------------------------------- comparisons
    /// @brief `a[i] == x` (rewritten: `x == a[i]`, `a[i] != x`): the proxy's.
    template <typename U>
        requires(!internal::is_element_ref<std::remove_cvref_t<U>>) &&
                requires(const P& proxy, U&& operand) { proxy == std::forward<U>(operand); }
    [[nodiscard]] friend CHUNK_FORCE_INLINE bool operator==(ElementRef&& lhs, U&& rhs)
    {
        return std::as_const(lhs.p_) == std::forward<U>(rhs);
    }
    /// @brief Refused: comparison of a named element proxy.
    template <typename U>
        requires(!internal::is_element_ref<std::remove_cvref_t<U>>) &&
                requires(const P& proxy, U&& operand) { proxy == std::forward<U>(operand); }
    [[nodiscard]] friend bool operator==(ElementRef& /*lhs*/, U&& /*rhs*/)
    {
        static_assert(internal::misuse<U>, CHUNK_ELEMENT_REF_MISUSE);
        return false;
    }
    /// @brief `a[i] == b[j]`: the two values (two proxies compare ambiguously
    ///        with the reversed candidates of C++20).
    template <typename Q, typename T2>
    [[nodiscard]] friend CHUNK_FORCE_INLINE bool operator==(ElementRef&& lhs, ElementRef<Q, T2>&& rhs)
    {
        return static_cast<T>(std::move(lhs)) == static_cast<T2>(std::move(rhs));
    }

    // ------------------------------------------------------------- unary
// -a[i], +a[i], ~a[i], !a[i]: the proxy's where it has them (std::complex's
// operator- is a template, which a conversion cannot reach).
#define CHUNK_ELEMENT_REF_UNARY(OP)                                       \
    [[nodiscard]] CHUNK_FORCE_INLINE decltype(auto) operator OP() const&& \
        requires requires(const P& proxy) { OP proxy; }                   \
    {                                                                     \
        return wrap(OP p_);                                               \
    }                                                                     \
    [[nodiscard]] decltype(auto) operator OP() const&                     \
        requires requires(const P& proxy) { OP proxy; }                   \
    {                                                                     \
        static_assert(internal::misuse<P>, CHUNK_ELEMENT_REF_MISUSE);     \
        return wrap(OP p_);                                               \
    }

    CHUNK_ELEMENT_REF_UNARY(-)
    CHUNK_ELEMENT_REF_UNARY(~)
    CHUNK_ELEMENT_REF_UNARY(!)
#undef CHUNK_ELEMENT_REF_UNARY

    /// @brief `+a[i]`: the value's. The proxies have no unary +, and the
    ///        conversion cannot reach std::complex's, a template.
    [[nodiscard]] CHUNK_FORCE_INLINE decltype(auto) operator+() const&&
        requires requires(const T& value) { +value; }
    {
        return +static_cast<T>(std::as_const(p_));
    }
    [[nodiscard]] decltype(auto) operator+() const&
        requires requires(const T& value) { +value; }
    {
        static_assert(internal::misuse<P>, CHUNK_ELEMENT_REF_MISUSE);
        return +static_cast<T>(std::as_const(p_));
    }

    // ----------------------------------------------- arithmetic with a value
// The binary operators the proxy defines (ProxyOperators: scalar and composite
// operands, both orders), forwarded. An ElementRef on both sides: the two
// values (the conversions alone cannot reach std::complex's operators,
// templates).
// NOLINTBEGIN(bugprone-macro-parentheses): OP is an operator token, not an expression
#define CHUNK_ELEMENT_REF_BINARY(OP)                                                                              \
    template <typename U>                                                                                         \
        requires(!internal::is_element_ref<std::remove_cvref_t<U>>) &&                                            \
                requires(const P& proxy, U&& operand) { proxy OP std::forward<U>(operand); }                      \
    [[nodiscard]] friend CHUNK_FORCE_INLINE decltype(auto) operator OP(ElementRef&& lhs, U&& rhs)                 \
    {                                                                                                             \
        return std::as_const(lhs.p_) OP std::forward<U>(rhs);                                                     \
    }                                                                                                             \
    template <typename U>                                                                                         \
        requires(!internal::is_element_ref<std::remove_cvref_t<U>>) &&                                            \
                requires(const P& proxy, U&& operand) { std::forward<U>(operand) OP proxy; }                      \
    [[nodiscard]] friend CHUNK_FORCE_INLINE decltype(auto) operator OP(U&& lhs, ElementRef&& rhs)                 \
    {                                                                                                             \
        return std::forward<U>(lhs) OP std::as_const(rhs.p_);                                                     \
    }                                                                                                             \
    template <typename Q, typename T2>                                                                            \
        requires requires(const T& lhs, const T2& rhs) { lhs OP rhs; }                                            \
    [[nodiscard]] friend CHUNK_FORCE_INLINE decltype(auto) operator OP(ElementRef&& lhs, ElementRef<Q, T2>&& rhs) \
    {                                                                                                             \
        return static_cast<T>(std::move(lhs)) OP static_cast<T2>(std::move(rhs));                                 \
    }

    CHUNK_ELEMENT_REF_BINARY(+)
    CHUNK_ELEMENT_REF_BINARY(-)
    CHUNK_ELEMENT_REF_BINARY(*)
    CHUNK_ELEMENT_REF_BINARY(/)
#undef CHUNK_ELEMENT_REF_BINARY
    // NOLINTEND(bugprone-macro-parentheses)

    /// @brief `os << a[i]`: the proxy's.
    template <typename C, typename Tr>
        requires requires(std::basic_ostream<C, Tr>& os, const P& proxy) { os << proxy; }
    friend std::basic_ostream<C, Tr>& operator<<(std::basic_ostream<C, Tr>& os, ElementRef&& ref)
    {
        return os << std::as_const(ref.p_);
    }

    /// @brief The proxy, for internal::unwrap (a temporary only).
    [[nodiscard]] CHUNK_FORCE_INLINE P& proxy() && noexcept
    {
        return p_;
    }

  private:
    /// @brief An operator's result: a proxy comes back as an ElementRef (so
    ///        `auto v = (a[i] += x);` is refused too), anything else as is.
    template <typename R>
    CHUNK_FORCE_INLINE static decltype(auto) wrap(R&& ref)
    {
        if constexpr (std::is_same_v<std::remove_cvref_t<R>, P>)
        {
            return ElementRef(P(std::forward<R>(ref)));
        }
        else
        {
            return static_cast<std::remove_cvref_t<R>>(
                std::forward<R>(ref)); // a value, never a reference to a temporary
        }
    }

    P p_; ///< The proxy.
};

#undef CHUNK_ELEMENT_REF_MISUSE

} // namespace shrink_array
