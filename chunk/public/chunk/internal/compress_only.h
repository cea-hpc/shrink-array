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

// zero_any::Array(n, CompressOnly{...})'s list, on its own: the standard library only, so that
// the device arrays (chunk/device/, compiled by nvcc or hipcc, which cannot include the host
// arrays' headers) take the same type.

#include <initializer_list> // std::initializer_list
#include <ranges>           // std::ranges::input_range (CompressOnly from a range)
#include <type_traits>      // std::is_same_v, std::remove_cvref_t
#include <vector>           // std::vector

namespace shrink_array
{

/**
 * @brief The values a zero_any array may compress a chunk to, besides T{}:
 *        `zero_any::Array<double> a(n, CompressOnly{1.0, -1.0, 273.15});`
 * @details A chunk uniform at a value of the list is compressed as zero_any
 *          does it; a chunk uniform at another value stays materialised, as
 *          one the second-value registry is full for. T{} is always
 *          compressible. An empty list allows every value: zero_any's
 *          behaviour. Values compare with same_value() (-0.0 is not +0.0).
 *          From a range, with parentheses: `CompressOnly(values)` -- braces
 *          would make the range itself the one value.
 * @tparam T element type of the values (converted to the array's)
 */
template <typename T>
struct CompressOnly
{
    std::vector<T> values; ///< the allowed second values

    /// @brief No value: zero_any's behaviour (every value allowed).
    CompressOnly() = default;

    /// @brief The values of @p il.
    CompressOnly(std::initializer_list<T> il) : values(il) {}

    /// @brief The values of the range @p range (std::vector, std::span, ...).
    template <std::ranges::input_range R>
        requires(!std::is_same_v<std::remove_cvref_t<R>, CompressOnly>)
    explicit CompressOnly(R&& range) : values(std::ranges::begin(range), std::ranges::end(range))
    {
    }
};

/// @brief CompressOnly(range): the range's value type.
template <std::ranges::input_range R>
CompressOnly(R&&) -> CompressOnly<std::ranges::range_value_t<R>>;

} // namespace shrink_array
