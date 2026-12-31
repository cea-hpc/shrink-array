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

#include <concepts>    // std::totally_ordered
#include <cstring>     // std::memcmp
#include <type_traits> // std::has_unique_object_representations_v
#include <utility>     // std::unreachable, __cpp_lib_unreachable

#include "chunk/internal/in_t.h"       // InT<T>: the compared values
#include "chunk/internal/same_value.h" // identity_less, internal::has_identity_order

namespace shrink_array
{
/**
 * @brief The strict weak order zero_or_value keys its second-value tables with.
 *
 * zero_or_value keys a std::map of candidate tables by second value, so it needs an
 * ordering the value type may not provide, and whose equivalence is
 * same_value() (same_value.h): two second values the library keeps apart must
 * be two keys. In order of preference:
 *  - a ValueIdentity specialisation's less() (CHUNK_VALUE_IDENTITY writes it);
 *    a specialisation without one is refused at compile time, since operator<
 *    would merge values its same() keeps apart;
 *  - floating point, std::complex, std::array of those: identity_less(), the
 *    order of the bit patterns -- -0.0 and +0.0 are two keys, and so are two
 *    NaNs of different payloads (operator< would merge the zeros and is not
 *    a strict weak order with a NaN);
 *  - a std::array of other types with operator<: element by element, each by
 *    the order of its type;
 *  - a type with operator<: that one (arithmetic, enum, a struct with a
 *    defaulted operator<=>); the values not equal to themselves (a NaN member)
 *    come last, in the order of their bytes: operator< would make {NaN}
 *    equivalent to every key;
 *  - a type whose every bit is value (has_unique_object_representations: no
 *    padding, no floating point): the order of its bytes, which is a valid
 *    strict order that agrees with operator==;
 *  - anything else -- a struct of doubles without operator<=> -- is refused
 *    at compile time: its padding or NaN bits would make two equal values two
 *    keys. Declaring `auto operator<=>(const T&) const = default;` is the fix.
 *
 * zero and zero_any do not order values (zero_any finds each chunk's
 * second value by scanning); the element contract there is == and T{} only.
 */
template <typename T>
struct ValueLess
{
    /// @brief Compare two values with the ordering selected for T (see above).
    /// @return true when @p lhs orders before @p rhs.
    bool operator()(InT<T> lhs, InT<T> rhs) const noexcept
    {
        if constexpr (internal::has_identity_less<T>)
        {
            return ValueIdentity<T>::less(lhs, rhs); // the specialisation's order (CHUNK_VALUE_IDENTITY)
        }
        else if constexpr (internal::specialised_identity<T>)
        {
            static_assert(internal::has_identity_less<T>,
                          "zero_or_value orders second values: this element type's ValueIdentity "
                          "specialisation needs a less() whose equivalence is its same() -- operator< "
                          "merges values same() keeps apart (-0.0, +0.0). CHUNK_VALUE_IDENTITY writes both");
        }
        else if constexpr (internal::has_identity_order<T>::value)
        {
            return identity_less(lhs, rhs);
        }
        else if constexpr (std::totally_ordered<T>)
        {
            return internal::identity_order<T>(lhs, rhs);
        }
        else if constexpr (std::has_unique_object_representations_v<T>)
        {
            return std::memcmp(&lhs, &rhs, sizeof(T)) < 0;
        }
        else
        {
            static_assert(std::totally_ordered<T>,
                          "zero_or_value orders second values: this element type needs an operator< "
                          "(a defaulted operator<=> will do), or no padding and no floating point");
        }
        // Unreachable (the static_assert fires). For nvc++ (EDG), which does not prune
        // discarded `if constexpr` branches and warns "missing return statement".
        // Keyed on the LIBRARY feature macro, not __cplusplus: -std=c++23 alone does not
        // guarantee the library provides std::unreachable.
#ifdef __cpp_lib_unreachable
        std::unreachable();
#else
        return false;
#endif
    }
};

} // namespace shrink_array
