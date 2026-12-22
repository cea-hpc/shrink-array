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
 * @file vector_range_ops.h
 * @brief fill_range / copy_range for plain containers -- std::vector first.
 *
 * @details The generic half of the bulk range API. range_ops.h
 *          adds the overloads for the chunked arrays (one decision per chunk);
 *          this file carries the fallback for anything else, and nothing here
 *          depends on the chunk library. A program built on std::vector -- the
 *          bench's baseline, for one -- includes this header alone and calls
 *          shrink_array::fill_range / copy_range exactly as the chunked build
 *          does, so one call site serves both containers. Same shape the
 *          standard library uses to turn std::fill on char* into memset.
 *
 *          Kept in the shrink_array namespace on purpose: the point is that
 *          the call site does not change with the container.
 *
 * @see range_ops.h for the chunked overloads and the compression
 *      rationale.
 */

#include <algorithm>   // std::fill, std::copy
#include <concepts>    // std::convertible_to
#include <cstddef>     // std::size_t, std::ptrdiff_t
#include <iterator>    // std::next, std::size, std::begin, std::end
#include <ranges>      // std::ranges::contiguous_range, range_value_t (for_each_span)
#include <span>        // std::span (for_each_span)
#include <type_traits> // std::is_same_v (fill_range_mt's vector<bool> guard)
#include <utility>     // std::forward
#include <vector>      // std::vector<bool> (same guard)

namespace shrink_array
{

/**
 * @brief Tag: the caller has already drained this array's deferred ops.
 *
 * @details The plain fill_range/copy_range on a CHUNKED array drain before
 *          touching a buffer, because a queued op replayed afterwards would
 *          silently restore the old value. That drain is a whole-array, serial
 *          operation (every chunk, every rank) -- expensive on a large array,
 *          wrong and pointless once per chunk from inside a parallel loop.
 *
 *          So callers that know the queues are empty pass this tag: a
 *          quiescent point right after a phase end (the bench), or
 *          rechunk_to(), which flushes before rechunk_refill() runs and then
 *          refills disjoint chunks concurrently. On a plain container the tag
 *          is accepted and ignored, so one call site serves both.
 *
 * @warning Passing it without having drained reintroduces exactly the bug the
 *          drain exists for, and it is silent: the write lands, then a replayed
 *          op overwrites it, and only some chunks are affected.
 */
struct assume_drained_t
{
    explicit assume_drained_t() = default;
};
/// @brief The tag value callers pass; see assume_drained_t for when it is safe.
inline constexpr assume_drained_t assume_drained{};

namespace internal
{

/**
 * @brief Is this one of the chunked arrays (zero, zero_or_value, zero_any, pattern)?
 *
 * @details Detected structurally, on chunk_ref()/chunk_size(), rather than by
 *          naming the class templates: they take a constrained element
 *          parameter, so a plain forward declaration does not match, and a trait
 *          keeps the overload open to any future variant exposing the same two
 *          entry points. Anything else -- std::vector first -- takes the generic
 *          version below, which writes through the container's iterator --
 *          the chunked arrays' iterator is read-only (a value, never a T&).
 */
template <typename A>
concept ChunkedArray = requires(A& arr, const A& ca, std::size_t index) {
    { arr.chunk_ref(index) };
    { ca.chunk_size() } -> std::convertible_to<unsigned int>;
    { ca.size() };
};

} // namespace internal

// ─────────────────────────────────────────────────────────────────────────────
// Generic fallback: anything with begin() and a random-access iterator,
// std::vector first among them. Kept as the primary template so an unforeseen
// container still compiles instead of failing overload resolution.
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Set every element of [first, last) to @p fill_value.
 * @param container target container
 * @param first     first index, inclusive (clamped to container.size())
 * @param last      last index, exclusive (clamped to container.size())
 * @param fill_value         value to store
 */
template <typename C, typename U>
    requires(!internal::ChunkedArray<C>)
void fill_range(C& container, std::size_t first, std::size_t last, const U& fill_value)
{
    const auto size = static_cast<std::size_t>(std::size(container));
    last            = std::min(last, size);
    if (first >= last)
    {
        return;
    }
    std::fill(std::next(std::begin(container), static_cast<std::ptrdiff_t>(first)),
              std::next(std::begin(container), static_cast<std::ptrdiff_t>(last)),
              static_cast<C::value_type>(fill_value));
}

/**
 * @brief Copy [src_first, src_first + (last - first)) into [first, last).
 * @param container target container
 * @param first     first target index, inclusive (clamped to container.size())
 * @param last      last target index, exclusive (clamped to container.size())
 * @param src_first iterator on the source range; must not alias @p container
 */
template <typename C, typename It>
    requires(!internal::ChunkedArray<C>)
void copy_range(C& container, std::size_t first, std::size_t last, It src_first)
{
    const auto size = static_cast<std::size_t>(std::size(container));
    last            = std::min(last, size);
    if (first >= last)
    {
        return;
    }
    std::copy(src_first, std::next(src_first, static_cast<std::ptrdiff_t>(last - first)),
              std::next(std::begin(container), static_cast<std::ptrdiff_t>(first)));
}

/// @brief fill_range() on a plain container, tag form: nothing to drain there;
///        accepted so the tag form of the call is the same on every container.
template <typename C, typename U>
    requires(!internal::ChunkedArray<C>)
void fill_range(C& container, std::size_t first, std::size_t last, const U& fill_value, assume_drained_t /*tag*/)
{
    fill_range(container, first, last, fill_value);
}

/// @brief copy_range() on a plain container, tag form: see fill_range's tag
///        overload.
template <typename C, typename It>
    requires(!internal::ChunkedArray<C>)
void copy_range(C& container, std::size_t first, std::size_t last, It src_first, assume_drained_t /*tag*/)
{
    copy_range(container, first, last, src_first);
}

/**
 * @brief fill_range_mt on a plain container: fill_range, callable from several
 *        threads at once on DISJOINT indices.
 * @details The chunked overload (range_ops.h) runs a per-chunk
 *          write session; a plain container needs nothing -- disjoint
 *          std::fill ranges do not race. NOT for std::vector<bool>, whose
 *          bit-packed words make neighbouring indices share storage.
 */
template <typename C, typename U>
    requires(!internal::ChunkedArray<C>)
void fill_range_mt(C& container, std::size_t first, std::size_t last, const U& fill_value)
{
    static_assert(!std::is_same_v<C, std::vector<bool>>,
                  "fill_range_mt: std::vector<bool> packs neighbouring indices into one word");
    fill_range(container, first, last, fill_value);
}

/**
 * @brief copy_range_mt on a plain container: copy_range, callable from several
 *        threads at once on DISJOINT indices (see fill_range_mt's overload).
 */
template <typename C, typename It>
    requires(!internal::ChunkedArray<C>)
void copy_range_mt(C& container, std::size_t first, std::size_t last, It src_first)
{
    static_assert(!std::is_same_v<C, std::vector<bool>>,
                  "copy_range_mt: std::vector<bool> packs neighbouring indices into one word");
    copy_range(container, first, last, src_first);
}

/**
 * @brief transform_range_mt on a plain container: element i of [first, last)
 *        gets op(*(src_first + (i - first))); callable from several threads at
 *        once on DISJOINT indices (see fill_range_mt's overload).
 */
template <typename C, typename It, typename Op>
    requires(!internal::ChunkedArray<C>)
void transform_range_mt(C& container, std::size_t first, std::size_t last, It src_first, Op&& op)
{
    static_assert(!std::is_same_v<C, std::vector<bool>>,
                  "transform_range_mt: std::vector<bool> packs neighbouring indices into one word");
    const auto size = static_cast<std::size_t>(std::size(container));
    last            = std::min(last, size);
    for (std::size_t i = first; i < last; ++i)
    {
        container[i] = op(*(src_first + static_cast<std::ptrdiff_t>(i - first)));
    }
}

/**
 * @brief transform_ranges_mt on a plain container: element i of
 *        [first, last) gets op(srcs[i]...); callable from several threads at
 *        once on DISJOINT indices (see fill_range_mt's overload).
 * @pre   Every source holds at least @p last elements and is not written
 *        during the call.
 */
template <typename C, typename Op, typename... Srcs>
    requires(!internal::ChunkedArray<C> && sizeof...(Srcs) >= 1)
void transform_ranges_mt(C& container, std::size_t first, std::size_t last, Op&& op, const Srcs&... srcs)
{
    static_assert(!std::is_same_v<C, std::vector<bool>>,
                  "transform_ranges_mt: std::vector<bool> packs neighbouring indices into one word");
    const auto size = static_cast<std::size_t>(std::size(container));
    last            = std::min(last, size);
    for (std::size_t i = first; i < last; ++i)
    {
        container[i] = op(srcs[static_cast<decltype(srcs.size())>(i)]...);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Bulk reads, generic half: for_each_value / read_range on any container.
// range_ops.h adds the chunked overloads (one read section per
// block of elements instead of one per element).
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Call @p func(value) on every element of [@p first, @p last), in order.
 * @param container source container
 * @param first     first index, inclusive (clamped to container.size())
 * @param last      last index, exclusive (clamped to container.size())
 * @param func      called as func(value); its return value is ignored
 */
template <typename C, typename F>
    requires(!internal::ChunkedArray<C>)
void for_each_value(const C& container, std::size_t first, std::size_t last, F&& func)
{
    const auto size = static_cast<std::size_t>(std::size(container));
    last            = std::min(last, size);
    if (first >= last)
    {
        return;
    }
    const auto end_it = std::next(std::begin(container), static_cast<std::ptrdiff_t>(last));
    for (auto it = std::next(std::begin(container), static_cast<std::ptrdiff_t>(first)); it != end_it; ++it)
    {
        func(*it);
    }
}

/// @brief for_each_value() over every element of @p container.
template <typename C, typename F>
    requires(!internal::ChunkedArray<C>)
void for_each_value(const C& container, F&& func)
{
    for (const auto& value : container)
    {
        func(value);
    }
}

/**
 * @brief Call @p func(std::span<const T>) on [@p first, @p last): a contiguous
 *        container is handed over as one span.
 * @details The chunked overload (range_ops.h) hands over blocks,
 *          and compressed chunks as func(value, count) when func accepts it: code
 *          written for it runs unchanged on a std::vector.
 * @param container source container (std::vector<bool> is not contiguous)
 * @param first     first index, inclusive (clamped to container.size())
 * @param last      last index, exclusive (clamped to container.size())
 * @param func      called as func(std::span<const T>); its return value is ignored
 */
template <typename C, typename F>
    requires(!internal::ChunkedArray<C> && std::ranges::contiguous_range<const C>)
void for_each_span(const C& container, std::size_t first, std::size_t last, F&& func)
{
    using T         = std::ranges::range_value_t<const C>;
    const auto size = static_cast<std::size_t>(std::ranges::size(container));
    last            = std::min(last, size);
    if (first >= last)
    {
        return;
    }
    func(std::span<const T>(std::ranges::data(container) + first, last - first));
}

/// @brief for_each_span() over every element of @p container.
template <typename C, typename F>
    requires(!internal::ChunkedArray<C> && std::ranges::contiguous_range<const C>)
void for_each_span(const C& container, F&& func)
{
    for_each_span(container, 0, static_cast<std::size_t>(std::ranges::size(container)), std::forward<F>(func));
}

/**
 * @brief Copy the elements of [@p first, @p last) to @p out.
 * @return @p out advanced past the last element written.
 */
template <typename C, typename OutIt>
    requires(!internal::ChunkedArray<C>)
OutIt read_range(const C& container, std::size_t first, std::size_t last, OutIt out)
{
    const auto size = static_cast<std::size_t>(std::size(container));
    last            = std::min(last, size);
    if (first >= last)
    {
        return out;
    }
    return std::copy(std::next(std::begin(container), static_cast<std::ptrdiff_t>(first)),
                     std::next(std::begin(container), static_cast<std::ptrdiff_t>(last)), out);
}

} // namespace shrink_array
