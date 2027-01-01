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
/**
 * @file kokkos_mdspan_tile_ops.h
 * @brief Tile by tile on the GPU over a tiled view (chunk/device/kokkos_mdspan.h) whose tile is a
 *        chunk: fill_box, update_tiles, reduce_tiles.
 *
 * @details The GPU counterpart of mdspan_tile_ops.h (the cpp23 branch's host tile
 *          operations). A tile of S elements is chunk k for tile k, so:
 *          - a write goes through the block write path (Writer::write, as parallel_for_chunks:
 *            one block per tile, the vote before materialising): a tile that comes out uniform
 *            takes that value as its constant with no buffer, where the variant can hold it (any
 *            value in zero_any, T{} or the second value in zero_or_value, T{} in zero); a
 *            compressed tile written with its own constant stays compressed;
 *          - a read sees a compressed tile as one value: reduce_tiles calls its uniform function
 *            once for it, not its element function per cell.
 *
 *          @code
 *          zero_any::KokkosArray<double> a(md::tiled_size<32, 32>(nx, ny));
 *          const auto g = md::tiled_view<32, 32>(a.read(), nx, ny);       // the geometry
 *          md::fill_box(a, g, {100, 200}, {300, 900}, 3.5);              // [100, 300) x [200, 900)
 *          md::update_tiles(a, g, Scale{0.5, 1.0});                       // v = 0.5 v + 1 everywhere
 *          double s = md::reduce_tiles(md::tiled_view<32, 32>(a.read(), nx, ny), Sum{}, SumUniform{});
 *          @endcode
 *
 *          Each operation is a phase of its own, called from the host between kernels (it fences
 *          Kokkos first, as the facade's range operations), and waits. The functions are device
 *          functors -- named types with a KOKKOS_INLINE_FUNCTION operator(), or KOKKOS_LAMBDAs
 *          defined outside a function that launches extended lambdas of its own -- and are
 *          functions of the cell: the arena running out mid-kernel is recovered by calling them
 *          again (Array::finish(f)).
 *
 *          The view may be a tiled sub-view (md::submdspan): its tiles are its parent's, and
 *          nothing outside it is written.
 *
 *          The cells of a tile past the view's extents (the padding of the last tiles) are
 *          left as they are by the element functions; a uniform result writes the whole tile,
 *          padding included, as on the host.
 *
 * @warning Experimental, as chunk/device/kokkos_mdspan.h.
 */

#include <array>       // std::array (the corners of a box)
#include <cstddef>     // std::size_t
#include <cstdint>     // std::int64_t
#include <limits>      // std::numeric_limits
#include <stdexcept>   // std::invalid_argument
#include <string>      // std::string, std::to_string
#include <type_traits> // std::remove_cvref_t
#include <utility>     // std::index_sequence

#include <Kokkos_Core.hpp> // Kokkos::fence, TeamPolicy, parallel_reduce

#include "chunk/device/block_write.h"    // Writer::write
#include "chunk/device/kokkos_adaptor.h" // device::kokkos::Array
#include "chunk/device/kokkos_mdspan.h"  // md::layout_tiled, accessor, handle
#include "chunk/internal/host_device.h"  // CHUNK_HD

namespace shrink_array::device::md
{

namespace detail
{

/// @brief Whether @p Map is a layout_tiled mapping.
template <typename Map>
inline constexpr bool is_tiled_mapping = requires { Map::shrink_array_tiled; };

/// @brief The tiles of a box of a tiled view, as a device functor needs them. The view may be a
///        sub-view: its tiles are its parent's, laid in the parent's grid (tile strides), from
///        the sub-view's first tile (origin). Tile coordinates are the sub-view's unless said.
template <std::size_t R>
struct TileBox
{
    index_type tile[R];    ///< the tile extents
    index_type tstride[R]; ///< tiles between two tiles one apart, in storage order (the grid)
    index_type grid[R];    ///< tiles of the grid per dimension (dimension 0: unbounded)
    index_type origin[R];  ///< the view's first tile, in the grid
    index_type ntiles[R];  ///< tiles of the view per dimension
    index_type extent[R];  ///< the view's extents
    index_type t_first[R]; ///< the box's first tile per dimension
    index_type t_count[R]; ///< the box's tiles per dimension
    index_type lo[R];      ///< the box's first cell per dimension
    index_type hi[R];      ///< the box's end per dimension (clipped to the extents)

    /// @brief Tiles in the box.
    [[nodiscard]] CHUNK_HD index_type count() const noexcept;

    /// @brief The chunk of the box's @p k-th tile (row-major over the box's tiles).
    [[nodiscard]] CHUNK_HD index_type chunk(index_type k) const noexcept;

    /// @brief The view's tile coordinates of chunk @p c in @p t.
    CHUNK_HD void coords(index_type c, index_type (&t)[R]) const noexcept
    {
        for (std::size_t r = 0; r < R; ++r)
        {
            t[r] = (c / tstride[r]) % grid[r] - origin[r];
        }
    }

    /// @brief The cell of array index @p i (chunk i / S, element i % S in it, row-major): its
    ///        indices in the view in @p idx; whether it is inside the view's extents.
    template <unsigned int S>
    CHUNK_HD bool cell(index_type i, index_type (&idx)[R]) const noexcept;

    /// @brief Whether @p idx is inside the box.
    [[nodiscard]] CHUNK_HD bool in_box(const index_type (&idx)[R]) const noexcept;

    /// @brief Whether the box holds every cell inside the extents of the tile of @p idx (a
    ///        cell of the tile, padding included): fill_box fills the padding of such a tile,
    ///        which then comes out uniform.
    [[nodiscard]] CHUNK_HD bool covers_tile(const index_type (&idx)[R]) const noexcept;

    /// @brief Cells of the tile of chunk @p c inside the view's extents.
    [[nodiscard]] CHUNK_HD index_type cells_inside(index_type c) const noexcept;
};

/// @brief The TileBox of a tiled mapping @p m whose view starts at array index @p base (a
///        multiple of the tile: a sub-view's offset), and the box [@p lo, @p hi) clipped to its
///        extents (empty: a count of 0).
template <typename Map, std::size_t R>
TileBox<R>
tile_box(const Map& m, index_type base, const std::array<index_type, R>& lo, const std::array<index_type, R>& hi)
{
    TileBox<R> b{};
    index_type first = base / Map::tile_elements(); // the view's first tile, in storage order
    for (std::size_t r = 0; r < R; ++r)
    {
        const auto rr = static_cast<typename Map::rank_type>(r);
        b.tile[r]     = Map::tile_extent(rr);
        b.tstride[r]  = m.tile_stride(rr);
        b.ntiles[r]   = m.tiles(rr);
        b.extent[r]   = m.extents().extent(r);
    }
    for (std::size_t r = 0; r < R; ++r)
    {
        // An empty view: no tile, an empty box. An extent of 0 past the first makes the tile
        // strides before it 0, and the grid below would divide by them.
        if (b.extent[r] <= 0)
        {
            for (std::size_t q = 0; q < R; ++q)
            {
                b.grid[q]    = 1;
                b.origin[q]  = 0;
                b.t_first[q] = 0;
                b.t_count[q] = 0;
                b.lo[q]      = 0;
                b.hi[q]      = 0;
            }
            return b;
        }
    }
    for (std::size_t r = 0; r < R; ++r)
    {
        // A row-major grid: dimension r holds tstride[r - 1] / tstride[r] tiles.
        b.grid[r]   = r == 0 ? std::numeric_limits<index_type>::max() : b.tstride[r - 1] / b.tstride[r];
        b.origin[r] = (first / b.tstride[r]) % b.grid[r];
    }
    for (std::size_t r = 0; r < R; ++r)
    {
        b.lo[r] = lo[r] < 0 ? 0 : lo[r];
        b.hi[r] = hi[r] > b.extent[r] ? b.extent[r] : hi[r];
        if (b.hi[r] <= b.lo[r])
        {
            b.t_first[r] = 0;
            b.t_count[r] = 0;
            continue;
        }
        b.t_first[r] = b.lo[r] / b.tile[r];
        b.t_count[r] = (b.hi[r] - 1) / b.tile[r] - b.t_first[r] + 1;
    }
    return b;
}

/// @brief The whole view as a box.
template <typename Map, std::size_t R = Map::rank>
TileBox<R> whole(const Map& m, index_type base)
{
    std::array<index_type, R> lo{};
    std::array<index_type, R> hi{};
    for (std::size_t r = 0; r < R; ++r)
    {
        hi[r] = m.extents().extent(r);
    }
    return tile_box<Map, R>(m, base, lo, hi);
}

/// @brief op(v, idx[0], idx[1], ...).
template <typename Op, typename T, std::size_t R, std::size_t... K>
CHUNK_HD auto call(const Op& op, const T& v, const index_type (&idx)[R], std::index_sequence<K...>) noexcept
{
    return op(v, idx[K]...);
}

/// @brief fill_box's function of the cell: @p value inside the box, the old value elsewhere;
///        in the padding of a tile the box covers (an edge tile), @p value too, so that the tile
///        comes out uniform and compresses, as on the host.
template <typename T, unsigned int S, Variant V, std::size_t R>
struct FillBox
{
    TileBox<R>    box;
    View<T, S, V> old;
    T             value;

    CHUNK_HD T operator()(std::int64_t i) const noexcept
    {
        index_type idx[R];
        const bool inside = box.template cell<S>(i, idx);
        return (inside ? box.in_box(idx) : box.covers_tile(idx)) ? value : old(i);
    }
};

/// @brief update_tiles's function of the cell: a tile of one constant (no motif) that @p on_uniform
///        keeps uniform takes the value it gives; else op(old, i, j, ...) inside the extents,
///        the old value in the padding.
template <typename T, unsigned int S, Variant V, std::size_t R, typename Op, typename OnUniform>
struct UpdateTiles
{
    TileBox<R>    box;
    View<T, S, V> old;
    Op            op;
    OnUniform     on_uniform;

    CHUNK_HD T operator()(std::int64_t i) const noexcept;
};

/// @brief One block per tile of @p box: chunk box.chunk(k), written by f (Writer::write).
template <int BLOCK, typename T, unsigned int S, Variant V, std::size_t R, typename F>
__global__ void __launch_bounds__(BLOCK) write_tiles(Writer<T, S, V> w, TileBox<R> box, F f)
{
    const index_type n = box.count();
    for (index_type k = blockIdx.x; k < n; k += gridDim.x)
    {
        const index_type   c  = box.chunk(k);
        const std::int64_t lo = c * static_cast<std::int64_t>(S);
        const std::int64_t hi = lo + S < w.n ? lo + S : w.n;
        w.template write<BLOCK>(c, lo, hi, f);
    }
}

/// @brief The tiles of @p box written by @p f, a phase: fences Kokkos, launches, finish(f).
template <typename T, unsigned int S, Variant V, std::size_t R, typename F>
void write_box(kokkos::Array<T, S, V>& a, const TileBox<R>& box, const F& f)
{
    Kokkos::fence("shrink_array::device::md::write_tiles");
    const index_type n     = box.count();
    auto&            na    = a.native();
    constexpr int    block = device::Array<T, S, V>::default_block;
    if (n > 0)
    {
        const auto blocks = static_cast<unsigned int>(n < 4096 ? n : 4096);
        write_tiles<block><<<blocks, block>>>(na.writer(), box, f);
    }
    na.template finish<block>(f);
}

/// @brief Checks that @p m is a tiled mapping of S elements a tile over an array of a.size()
///        elements at least.
template <unsigned int S, typename View_>
void check_tiles(const View_& f, std::int64_t size, const char* who)
{
    using Map = typename View_::mapping_type;
    static_assert(is_tiled_mapping<Map>, "md tile operations: a tiled view (md::tiled_view)");
    static_assert(Map::tile_elems == static_cast<index_type>(S),
                  "md tile operations: the tile has the array's chunk size S elements (32 x 32 at 1024)");
    const index_type need = f.data_handle().base + f.mapping().required_span_size();
    if (need > size)
    {
        throw std::invalid_argument(std::string(who) + ": the tiled view needs " + std::to_string(need) +
                                    " elements, the array has " + std::to_string(size));
    }
}

/// @brief reduce_tiles's team functor: a tile of one constant, on_uniform(constant, cells)
///        once; a materialised or motif one, on_elem(v, i, j, ...) over its cells inside the extents.
template <typename T, unsigned int S, Variant V, std::size_t R, typename Result, typename OnElem, typename OnUniform>
struct ReduceTiles
{
    using Member = Kokkos::TeamPolicy<>::member_type;

    TileBox<R>    box;
    View<T, S, V> view;
    OnElem        on_elem;
    OnUniform     on_uniform;

    KOKKOS_INLINE_FUNCTION void operator()(const Member& team, Result& acc) const;
};

} // namespace detail

/**
 * @brief Sets the cells of the box [@p lo, @p hi) of the tiled view @p f, clipped to its
 *        extents, to @p value. A tile the box covers whole is written whole, padding included,
 *        and comes out uniform (a constant, no buffer, where the variant holds @p value); a tile
 *        it crosses keeps its other cells. The tiles outside the box are not touched. Waits.
 * @param a the array to write
 * @param f a tiled view of @p a (md::tiled_view over a.read() or a.write()), tiles of S cells:
 *        only its geometry is used.
 * @param lo the box's first cell in each dimension
 * @param hi the box's end in each dimension (excluded)
 * @param value the value the box's cells take
 */
template <typename T, unsigned int S, Variant V, typename View_, std::size_t R = View_::rank()>
void fill_box(kokkos::Array<T, S, V>&          a,
              const View_&                     f,
              const std::array<index_type, R>& lo,
              const std::array<index_type, R>& hi,
              const T&                         value)
{
    detail::check_tiles<S>(f, a.size(), "md::fill_box");
    const auto box = detail::tile_box(f.mapping(), f.data_handle().base, lo, hi);
    detail::write_box(a, box, detail::FillBox<T, S, V, R>{box, a.read(), value});
}

/**
 * @brief Every cell of the tiled view @p f: v = op(v, i, j, ...), op a device functor
 *        `T (T v, index_type i, index_type j, ...)`; the padding left as it is. A tile that comes
 *        out uniform takes its value as its constant. Waits.
 */
template <typename T, unsigned int S, Variant V, typename View_, typename Op>
void update_tiles(kokkos::Array<T, S, V>& a, const View_& f, const Op& op)
{
    constexpr std::size_t rank = View_::rank();
    detail::check_tiles<S>(f, a.size(), "md::update_tiles");
    const auto box = detail::whole(f.mapping(), f.data_handle().base);
    detail::write_box(a, box, detail::UpdateTiles<T, S, V, rank, Op, std::nullptr_t>{box, a.read(), op, nullptr});
}

/**
 * @brief update_tiles(a, f, op), and a compressed tile first given to @p on_uniform
 *        (`bool (T& v)`, a device functor): true, the tile becomes uniform at the v it leaves
 *        -- padding included, op not called for it; false, op on its cells as above.
 * @details The background of a field (a compressed tile the kernel maps to another uniform
 *          value) costs one call a cell and no buffer: the vote before materialising sees the
 *          tile uniform.
 */
template <typename T, unsigned int S, Variant V, typename View_, typename Op, typename OnUniform>
void update_tiles(kokkos::Array<T, S, V>& a, const View_& f, const Op& op, const OnUniform& on_uniform)
{
    constexpr std::size_t rank = View_::rank();
    detail::check_tiles<S>(f, a.size(), "md::update_tiles");
    const auto box = detail::whole(f.mapping(), f.data_handle().base);
    detail::write_box(a, box, detail::UpdateTiles<T, S, V, rank, Op, OnUniform>{box, a.read(), op, on_uniform});
}

/**
 * @brief The sum over the tiles of the tiled read view @p r: for a compressed tile,
 *        on_uniform(v, cells) once (cells: those inside the extents); for a materialised one,
 *        on_elem(v, i, j, ...) summed over its cells inside the extents. Both device functors
 *        returning something convertible to @p Result. One Kokkos team per tile. Waits.
 * @return the sum, as @p Result (double by default).
 */
template <typename Result = double,
          typename T,
          unsigned int S,
          Variant      V,
          typename Layout,
          typename Ext,
          typename OnElem,
          typename OnUniform>
Result reduce_tiles(const Kokkos::mdspan<const T, Ext, Layout, accessor<View<T, S, V>>>& r,
                    const OnElem&                                                        on_elem,
                    const OnUniform&                                                     on_uniform)
{
    using Map                  = typename Layout::template mapping<Ext>;
    constexpr std::size_t rank = Ext::rank();
    static_assert(detail::is_tiled_mapping<Map> && Map::tile_elems == static_cast<index_type>(S),
                  "md::reduce_tiles: a tiled view whose tile has S cells");
    const auto& view = r.data_handle().access;
    if (r.data_handle().base + r.mapping().required_span_size() > view.size())
    {
        throw std::invalid_argument("md::reduce_tiles: the tiled view needs more elements than the array has");
    }
    const auto box = detail::whole(r.mapping(), r.data_handle().base);
    Result     out{};
    if (box.count() > 0)
    {
        Kokkos::parallel_reduce(
            "shrink_array::device::md::reduce_tiles", Kokkos::TeamPolicy<>(static_cast<int>(box.count()), Kokkos::AUTO),
            detail::ReduceTiles<T, S, V, rank, Result, OnElem, OnUniform>{box, view, on_elem, on_uniform}, out);
    }
    return out;
}

} // namespace shrink_array::device::md

#include "chunk/device/internal/kokkos_mdspan_tile_ops_inline.h" // the template bodies
