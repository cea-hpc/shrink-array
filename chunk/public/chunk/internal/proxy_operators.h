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

#include <type_traits> // std::common_type_t
#include <utility>     // std::declval

#include "chunk/internal/concept_composite_arithmetic.h" // CompositeArithmetic, ScalarArithmetic

namespace shrink_array
{

namespace internal
{
/// @brief The type of `t op u` for op in + - * /: for two arithmetic types the built-in one,
///        int for two unsigned chars, shorts or bools -- std::common_type_t would keep the small
///        type and wrap the result.
template <typename T, typename U>
struct ScalarOpResult
{
    using type = std::common_type_t<T, U>;
};
template <ScalarArithmetic T, ScalarArithmetic U>
struct ScalarOpResult<T, U>
{
    using type = decltype(std::declval<T>() + std::declval<U>());
};
template <typename T, typename U>
using ScalarOpResultT = ScalarOpResult<T, U>::type;
} // namespace internal

// ============================================================================
// ProxyOperators: Base CRTP class providing all arithmetic operators
// ============================================================================

/**
 * @brief CRTP base class providing arithmetic operators for proxy types
 * @tparam Derived The derived proxy class (zero_any::Proxy, zero_or_value::Proxy, etc.)
 * @tparam T The underlying value type
 *
 * Binary +, -, *, / between a proxy and a composite (result in U) or a scalar
 * (result as built-in `T op U`: internal::ScalarOpResultT). Composite and scalar have
 * separate overloads to avoid ambiguity.
 *
 * @note All operators are constexpr and noexcept where possible
 */
template <typename Derived, typename T>
class ProxyOperators
{
  public:
    // The four overloads of `OP`: composite OP proxy, proxy OP composite, scalar OP proxy,
    // proxy OP scalar. The proxy is read as a T, the operands keep their order.
    // NOLINTBEGIN(bugprone-macro-parentheses): OP is an operator token, not an expression
#define CHUNK_PROXY_BINARY(OP)                                                                                      \
    template <typename U>                                                                                           \
        requires CompositeArithmetic<U, T>                                                                          \
    [[nodiscard]] friend constexpr U operator OP(U              lhs,                                                \
                                                 const Derived& rhs) noexcept(noexcept(lhs OP static_cast<T>(rhs))) \
    {                                                                                                               \
        return lhs OP static_cast<T>(rhs);                                                                          \
    }                                                                                                               \
    template <typename U>                                                                                           \
        requires CompositeArithmetic<U, T>                                                                          \
    [[nodiscard]] friend constexpr U operator OP(const Derived& lhs,                                                \
                                                 U              rhs) noexcept(noexcept(static_cast<T>(lhs) OP rhs)) \
    {                                                                                                               \
        return static_cast<T>(lhs) OP rhs;                                                                          \
    }                                                                                                               \
    template <ScalarArithmetic U>                                                                                   \
    [[nodiscard]] friend constexpr internal::ScalarOpResultT<T, U> operator OP(U lhs, const Derived& rhs) noexcept  \
    {                                                                                                               \
        return lhs OP static_cast<T>(rhs);                                                                          \
    }                                                                                                               \
    template <ScalarArithmetic U>                                                                                   \
    [[nodiscard]] friend constexpr internal::ScalarOpResultT<T, U> operator OP(const Derived& lhs, U rhs) noexcept  \
    {                                                                                                               \
        return static_cast<T>(lhs) OP rhs;                                                                          \
    }

    CHUNK_PROXY_BINARY(*)
    CHUNK_PROXY_BINARY(/)
    CHUNK_PROXY_BINARY(+)
    CHUNK_PROXY_BINARY(-)
#undef CHUNK_PROXY_BINARY
    // NOLINTEND(bugprone-macro-parentheses)

  protected:
    // Base class only.
    constexpr ProxyOperators() noexcept                                 = default;
    constexpr ~ProxyOperators() noexcept                                = default;
    constexpr ProxyOperators(const ProxyOperators&) noexcept            = default;
    constexpr ProxyOperators& operator=(const ProxyOperators&) noexcept = default;
    constexpr ProxyOperators(ProxyOperators&&) noexcept                 = default;
    constexpr ProxyOperators& operator=(ProxyOperators&&) noexcept      = default;
};

} // namespace shrink_array