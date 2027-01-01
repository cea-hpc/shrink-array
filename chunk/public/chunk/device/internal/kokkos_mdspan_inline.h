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
#include "chunk/device/kokkos_mdspan.h" // the class these bodies belong to

namespace shrink_array::device::md
{

// ---------------------------------------------------------------------------
// shrink_array::device::md::layout_tiled<Tile...>::mapping<Extents>
// ---------------------------------------------------------------------------

template <std::size_t... Tile>
template <typename Extents>
CHUNK_HD constexpr layout_tiled<Tile...>::mapping<Extents>::mapping(const extents_type& e) noexcept : ext_(e)
{
    index_type s = 1;
    for (rank_type r = rank; r-- > 0;)
    {
        const index_type t = tile_extent(r);
        ntiles_[r]         = (ext_.extent(r) + t - 1) / t;
        tstride_[r]        = s;
        s *= ntiles_[r];
    }
}

template <std::size_t... Tile>
template <typename Extents>
CHUNK_HD constexpr auto layout_tiled<Tile...>::mapping<Extents>::required_span_size() const noexcept -> index_type
{
    index_type last = 0; // the last tile, in storage order
    for (rank_type r = 0; r < rank; ++r)
    {
        if (ntiles_[r] == 0)
        {
            return 0;
        }
        last += (ntiles_[r] - 1) * tstride_[r];
    }
    return (last + 1) * tile_elems;
}

template <std::size_t... Tile>
template <typename Extents>
template <typename... Idx>
    requires(sizeof...(Idx) == sizeof...(Tile))
CHUNK_HD constexpr auto layout_tiled<Tile...>::mapping<Extents>::operator()(Idx... idx) const noexcept -> index_type
{
    using U                   = std::make_unsigned_t<index_type>;
    const U i[sizeof...(Idx)] = {static_cast<U>(idx)...};
    U       which             = 0; // the tile
    U       in                = 0; // the element in its tile
    for (rank_type r = 0; r < rank; ++r)
    {
        const auto t = static_cast<U>(tile_extent(r));
        which += (i[r] / t) * static_cast<U>(tstride_[r]);
        in = in * t + i[r] % t;
    }
    return static_cast<index_type>(which * static_cast<U>(tile_elems) + in);
}

template <std::size_t... Tile>
template <typename Extents>
CHUNK_HD constexpr bool layout_tiled<Tile...>::mapping<Extents>::is_exhaustive() const noexcept
{
    index_type s = 1; // a sub-view's tiles are spread over its parent's grid
    for (rank_type r = rank; r-- > 0;)
    {
        if (ext_.extent(r) % tile_extent(r) != 0 || tstride_[r] != s)
        {
            return false;
        }
        s *= ntiles_[r];
    }
    return true;
}

template <std::size_t... Tile>
template <typename Extents>
template <typename Slice>
CHUNK_HD constexpr void layout_tiled<Tile...>::mapping<Extents>::slice_bounds(const Slice& s,
                                                                              index_type   ext,
                                                                              index_type&  first,
                                                                              index_type&  size) noexcept
{
    if constexpr (std::is_convertible_v<Slice, Kokkos::full_extent_t>)
    {
        first = 0;
        size  = ext;
    }
    else
    {
        static_assert(
            requires {
                s.offset;
                s.extent;
                s.stride;
            }, "md::layout_tiled: a slice is md::full_extent or a pair (first, last): the rank kept");
        first                   = static_cast<index_type>(s.offset);
        size                    = static_cast<index_type>(s.extent);
        const index_type stride = static_cast<index_type>(s.stride);
        if (stride != 1 && size > 1)
        {
            size = -1;
        }
    }
}

} // namespace shrink_array::device::md
