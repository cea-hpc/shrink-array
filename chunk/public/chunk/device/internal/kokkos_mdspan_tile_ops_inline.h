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
#include "chunk/device/kokkos_mdspan_tile_ops.h" // the class these bodies belong to

namespace shrink_array::device::md
{

// ---------------------------------------------------------------------------
// shrink_array::device::md::detail::TileBox<R>
// ---------------------------------------------------------------------------

template <std::size_t R>
[[nodiscard]] CHUNK_HD index_type detail::TileBox<R>::count() const noexcept
{
    index_type n = 1;
    for (std::size_t r = 0; r < R; ++r)
    {
        n *= t_count[r];
    }
    return n;
}

template <std::size_t R>
[[nodiscard]] CHUNK_HD index_type detail::TileBox<R>::chunk(index_type k) const noexcept
{
    index_type c = 0;
    for (std::size_t r = R; r-- > 0;)
    {
        c += (origin[r] + t_first[r] + k % t_count[r]) * tstride[r];
        k /= t_count[r];
    }
    return c;
}

template <std::size_t R>
template <unsigned int S>
CHUNK_HD bool detail::TileBox<R>::cell(index_type i, index_type (&idx)[R]) const noexcept
{
    index_type t[R];
    coords(i / static_cast<index_type>(S), t);
    index_type e  = i % static_cast<index_type>(S);
    bool       in = true;
    for (std::size_t r = R; r-- > 0;)
    {
        idx[r] = t[r] * tile[r] + e % tile[r];
        e /= tile[r];
        in = in && idx[r] < extent[r];
    }
    return in;
}

template <std::size_t R>
[[nodiscard]] CHUNK_HD bool detail::TileBox<R>::in_box(const index_type (&idx)[R]) const noexcept
{
    for (std::size_t r = 0; r < R; ++r)
    {
        if (idx[r] < lo[r] || idx[r] >= hi[r])
        {
            return false;
        }
    }
    return true;
}

template <std::size_t R>
[[nodiscard]] CHUNK_HD bool detail::TileBox<R>::covers_tile(const index_type (&idx)[R]) const noexcept
{
    for (std::size_t r = 0; r < R; ++r)
    {
        const index_type from = idx[r] / tile[r] * tile[r];
        const index_type to   = from + tile[r] < extent[r] ? from + tile[r] : extent[r];
        if (from < lo[r] || to > hi[r])
        {
            return false;
        }
    }
    return true;
}

template <std::size_t R>
[[nodiscard]] CHUNK_HD index_type detail::TileBox<R>::cells_inside(index_type c) const noexcept
{
    index_type t[R];
    coords(c, t);
    index_type n = 1;
    for (std::size_t r = 0; r < R; ++r)
    {
        const index_type from = t[r] * tile[r];
        const index_type to   = from + tile[r] < extent[r] ? from + tile[r] : extent[r];
        n *= to - from;
    }
    return n;
}

// ---------------------------------------------------------------------------
// shrink_array::device::md::detail::UpdateTiles<T, S, V, R, Op, OnUniform>
// ---------------------------------------------------------------------------

template <typename T, unsigned int S, Variant V, std::size_t R, typename Op, typename OnUniform>
CHUNK_HD T detail::UpdateTiles<T, S, V, R, Op, OnUniform>::operator()(std::int64_t i) const noexcept
{
    const T v = old(i);
    if constexpr (!std::is_same_v<OnUniform, std::nullptr_t>)
    {
        if (old.one_constant(i / static_cast<std::int64_t>(S)))
        {
            T u = v;
            if (on_uniform(u))
            {
                return u;
            }
        }
    }
    index_type idx[R];
    if (!box.template cell<S>(i, idx))
    {
        return v;
    }
    return static_cast<T>(call(op, v, idx, std::make_index_sequence<R>{}));
}

// ---------------------------------------------------------------------------
// shrink_array::device::md::detail::ReduceTiles<T, S, V, R, Result, OnElem, OnUniform>
// ---------------------------------------------------------------------------

template <typename T, unsigned int S, Variant V, std::size_t R, typename Result, typename OnElem, typename OnUniform>
KOKKOS_INLINE_FUNCTION void detail::ReduceTiles<T, S, V, R, Result, OnElem, OnUniform>::operator()(const Member& team,
                                                                                                   Result& acc) const
{
    const index_type c = box.chunk(static_cast<index_type>(team.league_rank()));
    if (view.one_constant(c))
    {
        Kokkos::single(
            Kokkos::PerTeam(team), [&]()
            { acc += static_cast<Result>(on_uniform(view(c * static_cast<index_type>(S)), box.cells_inside(c))); });
        return;
    }
    Result part{};
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, static_cast<int>(S)),
        [&](int e, Result& p)
        {
            const index_type i = c * static_cast<index_type>(S) + e;
            index_type       idx[R];
            if (box.template cell<S>(i, idx))
            {
                p += static_cast<Result>(call(on_elem, view(i), idx, std::make_index_sequence<R>{}));
            }
        },
        part);
    Kokkos::single(Kokkos::PerTeam(team), [&]() { acc += part; });
}

} // namespace shrink_array::device::md
