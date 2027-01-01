/*
 * Copyright 2026-2027 CEA (www.cea.fr)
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

// The values a zero_any array may compress its chunks to, besides T{}: the
// list its constructor was given (CompressOnly, compress_only.h). Read by the passes
// that make a chunk a second-value chunk -- the compression of a candidate,
// compress(), the import of a chunk state -- through the array's row of
// zero_any::ProxyImpl::compress_only_filters, never on the write path.
//
// Sorted and searched by halves when the element type has the order zero_or_value
// keys its second values by (ValueLess, whose equivalence is same_value()), and
// the list is longer than a scan is cheap; otherwise scanned with same_value().

#include <algorithm>   // std::sort, std::unique, std::lower_bound
#include <array>       // std::array (has_value_less_v)
#include <concepts>    // std::totally_ordered
#include <cstddef>     // std::size_t
#include <iterator>    // std::input_iterator (the constructor's range)
#include <type_traits> // std::has_unique_object_representations_v
#include <vector>      // std::vector

#include "chunk/internal/in_t.h"       // InT<T>
#include "chunk/internal/same_value.h" // same_value, has_identity_less, has_identity_order, specialised_identity
#include "chunk/internal/value_less.h" // ValueLess: the order of a long list

namespace shrink_array::internal
{

/// @brief Whether ValueLess<T> compiles for T: an order whose equivalence is same_value().
template <typename T>
inline constexpr bool has_value_less_v =
    has_identity_less<T> || (!specialised_identity<T> && (has_identity_order<T>::value || std::totally_ordered<T> ||
                                                          std::has_unique_object_representations_v<T>));
/// @brief A std::array: ordered by its elements' order.
template <typename E, std::size_t N>
inline constexpr bool has_value_less_v<std::array<E, N>> =
    has_value_less_v<E> && (has_identity_order<E>::value || std::totally_ordered<std::array<E, N>> ||
                            std::has_unique_object_representations_v<std::array<E, N>>);

/**
 * @brief The second values a zero_any array allows, T{} aside.
 * @tparam T element type
 */
template <typename T>
class CompressOnlyFilter
{
  public:
    /// @brief Longest list scanned rather than searched by halves.
    static constexpr std::size_t scan_max = 8;

    /// @brief The values of [@p first, @p last), duplicates (by same_value()) dropped.
    template <std::input_iterator It>
    CompressOnlyFilter(It first, It last)
    {
        if constexpr (has_value_less_v<T>)
        {
            for (; first != last; ++first)
            {
                values_.push_back(static_cast<T>(*first));
            }
            std::sort(values_.begin(), values_.end(), ValueLess<T>{});
            const auto end =
                std::unique(values_.begin(), values_.end(), [](const T& a, const T& b) { return same_value(a, b); });
            values_.erase(end, values_.end());
            sorted_ = values_.size() > scan_max;
        }
        else
        {
            // No order: duplicates found by scanning, O(n^2) in the list's length.
            for (; first != last; ++first)
            {
                const auto v = static_cast<T>(*first);
                if (!scan(v))
                {
                    values_.push_back(v);
                }
            }
        }
    }

    /// @brief Whether a chunk uniform at @p value may be compressed to it.
    [[nodiscard]] bool allows(InT<T> value) const noexcept
    {
        if constexpr (has_value_less_v<T>)
        {
            if (sorted_)
            {
                const auto it = std::lower_bound(values_.begin(), values_.end(), value, ValueLess<T>{});
                return it != values_.end() && same_value(*it, static_cast<T>(value));
            }
        }
        return scan(value);
    }

    /// @brief The values, duplicates dropped (sorted by ValueLess when T has that order).
    [[nodiscard]] const std::vector<T>& values() const noexcept
    {
        return values_;
    }

  private:
    [[nodiscard]] bool scan(InT<T> value) const noexcept
    {
        return std::any_of(values_.begin(), values_.end(),
                           [&value](const T& v) { return same_value(v, static_cast<T>(value)); });
    }

    std::vector<T> values_;
    bool           sorted_ = false; ///< allows() searches by halves: T has ValueLess, list longer than scan_max
};

} // namespace shrink_array::internal
