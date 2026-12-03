/*
 * Copyright 2026 CEA (www.cea.fr)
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
 * @file kokkos_mdspan.h
 * @brief Multidimensional views (Kokkos::mdspan) over a device array's read or write access,
 *        for Kokkos kernels: `f(i, j)` is `r(k)` or `w(k)`, k given by the layout.
 *
 * @details The GPU counterpart of chunk/mdspan.h (the cpp23 branch's host views), in C++20:
 *          the mdspan is Kokkos's (the reference implementation Kokkos ships, its members
 *          __host__ __device__), the element access `f(i, j)` -- C++20 has no multi-index
 *          operator[], and nvcc 13 no C++23.
 *
 *          @code
 *          zero_any::KokkosArray<double> a(md::tiled_size<32, 32>(nx, ny));
 *          auto w = md::tiled_view<32, 32>(a.write(), nx, ny);  // tile k is chunk k (S = 1024)
 *          Kokkos::parallel_for(Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {nx, ny}),
 *              KOKKOS_LAMBDA(std::int64_t i, std::int64_t j) { w(i, j) = field(i, j); });
 *          a.end_write();
 *          a.compress();
 *          auto r = md::tiled_view<32, 32>(a.read(), nx, ny);   // r(i, j) is a double
 *          @endcode
 *
 *          The view holds the access by value (a device::View, or a facade::WriteAccess of a
 *          write phase) and is captured by value as the access is; it is valid as long as the
 *          access is (a write view until end_write(), a read view until the next write phase).
 *          The access's rules apply unchanged.
 *
 *          Tiles: in layout_right a chunk is a piece of a row, and a uniform 2D region gives
 *          uniform chunks only where it is a chunk wide (1024 cells at S = 1024). In
 *          layout_tiled<T0, T1, ...> of T0 x T1 x ... = S elements, tile k IS chunk k: a uniform
 *          32 x 32 square compresses. 32 x 32 for S = 1024 in 2D, 8 x 8 x 16 in 3D; 16 x 16 for
 *          S = 256.
 *
 *          Sub-views: md::submdspan(f, slices...) (Kokkos::submdspan). A row-major view takes
 *          any slices; a tiled view rank-preserving slices aligned on its tiles -- md::full_extent
 *          or a pair (first, last) starting on a tile and ending on one or at the extent -- and
 *          its sub-view is tiled again, in its parent's grid. The tile operations:
 *          chunk/device/kokkos_mdspan_tile_ops.h.
 *
 *          A DynArray's chunk size is chosen at run time; its kernels take the array of the
 *          moment through visit(), where S is a constant again: md::chunk_tiled_view(acc, e...)
 *          tiles it with one chunk a tile (tile_shape<Rank>(S): 16 x 16 at 256, 32 x 32 at
 *          1024), md::chunk_tiled_size(s, e...) sizes the array at run time.
 *
 * @warning Experimental, as chunk/mdspan.h: the names and signatures may change in a MINOR
 *          release.
 */

#include <array>       // std::array (tile_shape)
#include <cstddef>     // std::size_t
#include <cstdint>     // std::int64_t
#include <type_traits> // std::remove_cvref_t, std::declval

#include <Kokkos_Core.hpp> // Kokkos::mdspan, Kokkos::dextents, Kokkos::layout_right (Kokkos's mdspan)

#include "chunk/device/facade.h"        // facade::WriteAccess, facade::Ref
#include "chunk/device/view.h"          // device::View
#include "chunk/internal/host_device.h" // CHUNK_HD

namespace shrink_array::device::md
{

/// @brief The index type of the views: the device arrays' (signed 64-bit).
using index_type = std::int64_t;

namespace detail
{
/// @brief The element type of the views over @p Access: const T over a read access, T over a
///        write access.
template <typename Access>
struct element_of;

template <typename T, unsigned int S, Variant V>
struct element_of<View<T, S, V>>
{
    using type = const T;
};

template <typename T, unsigned int S, Variant V>
struct element_of<facade::WriteAccess<T, S, V>>
{
    using type = T;
};

/// @brief The chunk size of the array behind @p Access.
template <typename Access>
struct chunk_of;

template <typename T, unsigned int S, Variant V>
struct chunk_of<View<T, S, V>> : std::integral_constant<unsigned int, S>
{
};

template <typename T, unsigned int S, Variant V>
struct chunk_of<facade::WriteAccess<T, S, V>> : std::integral_constant<unsigned int, S>
{
};
} // namespace detail

/**
 * @brief The data handle of a view: the access (by value), and the index in the array of the
 *        view's element at offset 0.
 */
template <typename Access>
struct handle
{
    Access     access{};
    index_type base = 0;
};

/**
 * @brief mdspan accessor over a device array's access: device::View (a read phase, the element
 *        a value) or facade::WriteAccess (a write phase, the element a facade::Ref).
 * @details access() takes the handle by reference, the mdspan's own: a facade::Ref refers to the
 *          Writer inside it, which must outlive the Ref (as w(i) on the access itself).
 */
template <typename Access>
struct accessor
{
    using element_type     = typename detail::element_of<Access>::type;
    using data_handle_type = handle<Access>;
    using reference        = decltype(std::declval<const Access&>()(index_type{}));
    using offset_policy    = accessor;

    /// @brief Element @p i of the view: the access at base + i.
    CHUNK_HD reference access(const data_handle_type& h, std::size_t i) const noexcept
    {
        return h.access(h.base + static_cast<index_type>(i));
    }

    /// @brief The handle of a sub-view starting @p i elements further.
    CHUNK_HD data_handle_type offset(const data_handle_type& h, std::size_t i) const noexcept
    {
        return {h.access, h.base + static_cast<index_type>(i)};
    }
};

/**
 * @brief mdspan layout in tiles: the extents cut into tiles of Tile... elements per dimension,
 *        the tiles stored one after the other (row-major), each tile row-major inside.
 * @details With a tile of as many elements as a chunk, tile k is chunk k: a uniform block of
 *          the field makes a uniform chunk. The extents need not be multiples of the tile: the
 *          last tiles are padded, required_span_size() counts the padding (tiled_size()). The
 *          same storage as chunk/mdspan.h's layout_tiled<Tile...> (the cpp23 branch), so that
 *          an array written through one reads alike through the other.
 * @tparam Tile Tile extent in each dimension (rank = sizeof...(Tile)).
 */
template <std::size_t... Tile>
struct layout_tiled
{
    template <typename Extents>
    class mapping
    {
      public:
        using extents_type = Extents;
        using index_type   = typename Extents::index_type;
        using size_type    = typename Extents::size_type;
        using rank_type    = typename Extents::rank_type;
        using layout_type  = layout_tiled;

        static constexpr rank_type rank = Extents::rank();
        static_assert(rank == sizeof...(Tile), "layout_tiled: one tile extent per dimension");
        static_assert(rank > 0, "layout_tiled: rank 0 has no tile");
        static_assert(((Tile > 0) && ...), "layout_tiled: tile extents must be positive");

        /// @brief Elements of a tile.
        static constexpr index_type tile_elems = (static_cast<index_type>(Tile) * ... * index_type{1});
        /// @brief The mark of a tiled mapping (the tile operations, kokkos_mdspan_tile_ops.h).
        static constexpr bool shrink_array_tiled = true;

        mapping() = default;
        /// @brief Extents @p e cut in tiles, the tiles row-major.
        CHUNK_HD constexpr explicit mapping(const extents_type& e) noexcept : ext_(e)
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
        /// @brief A sub-view's mapping: extents @p e laid in a tile grid of strides @p tile_strides
        ///        (its parent's; submdspan_mapping).
        CHUNK_HD constexpr mapping(const extents_type& e, const index_type (&tile_strides)[rank]) noexcept
            : mapping(e)
        {
            for (rank_type r = 0; r < rank; ++r)
            {
                tstride_[r] = tile_strides[r];
            }
        }

        CHUNK_HD constexpr const extents_type& extents() const noexcept
        {
            return ext_;
        }

        /// @brief Tile extent in dimension @p r.
        CHUNK_HD static constexpr index_type tile_extent(rank_type r) noexcept
        {
            index_type out = 1;
            rank_type  k   = 0;
            ((out = (k++ == r ? static_cast<index_type>(Tile) : out)), ...);
            return out;
        }

        /// @brief Elements of a tile.
        CHUNK_HD static constexpr index_type tile_elements() noexcept
        {
            return tile_elems;
        }

        /// @brief Tiles in dimension @p r (the last one padded when the extent is not a
        ///        multiple of the tile).
        CHUNK_HD constexpr index_type tiles(rank_type r) const noexcept
        {
            return ntiles_[r];
        }

        /// @brief Tiles between two tiles one apart in dimension @p r, in storage order: the
        ///        view's own grid, or its parent's for a sub-view.
        CHUNK_HD constexpr index_type tile_stride(rank_type r) const noexcept
        {
            return tstride_[r];
        }

        /// @brief All the tiles, padding included: the array size the view needs (from its
        ///        offset 0: for a sub-view, up to its last tile).
        CHUNK_HD constexpr index_type required_span_size() const noexcept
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

        /// @brief The array index of element (idx...): its tile in the grid, then its place in
        ///        the tile, row-major.
        /// @details Unsigned: the indices are non-negative (mdspan's precondition), and an
        ///          unsigned division by a power of two is a shift (the signed one needs a
        ///          correction for negative values).
        template <typename... Idx>
            requires(sizeof...(Idx) == rank)
        CHUNK_HD constexpr index_type operator()(Idx... idx) const noexcept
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

        CHUNK_HD static constexpr bool is_always_unique() noexcept
        {
            return true;
        }
        CHUNK_HD static constexpr bool is_always_exhaustive() noexcept
        {
            return false; // padded when an extent is not a multiple of its tile
        }
        CHUNK_HD static constexpr bool is_always_strided() noexcept
        {
            return false;
        }
        CHUNK_HD static constexpr bool is_unique() noexcept
        {
            return true;
        }
        CHUNK_HD constexpr bool is_exhaustive() const noexcept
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
        CHUNK_HD static constexpr bool is_strided() noexcept
        {
            return false;
        }

        template <typename OtherExtents>
        CHUNK_HD friend constexpr bool operator==(const mapping& a, const mapping<OtherExtents>& b) noexcept
        {
            if (!(a.extents() == b.extents()))
            {
                return false;
            }
            for (rank_type r = 0; r < rank; ++r)
            {
                if (a.tile_stride(r) != b.tile_stride(r))
                {
                    return false;
                }
            }
            return true;
        }

        /**
         * @brief Kokkos::submdspan of a tiled view: a tiled view again, over the same tiles
         *        (each still one chunk), in its parent's tile grid.
         * @details Every slice keeps its dimension -- md::full_extent, or a pair (first, last),
         *          which Kokkos::submdspan passes on as an extent_slice -- and is aligned on the tiles: it starts on a tile and ends on a tile
         *          or at the view's extent. A tile of the sub-view is then a tile of the parent,
         *          and its padding the parent's: the tile operations, which write whole tiles,
         *          touch nothing outside the sub-view. A slice off the tiles aborts
         *          (Kokkos::abort).
         */
        template <typename... Slices>
        CHUNK_HD friend auto submdspan_mapping(const mapping& m, Slices... slices)
        {
            static_assert(sizeof...(Slices) == rank, "md::layout_tiled: one slice per dimension");
            using sub_extents = Kokkos::dextents<index_type, rank>;
            index_type first[rank]{};
            index_type size[rank]{};
            rank_type  k = 0;
            ((slice_bounds(slices, m.extents().extent(k), first[k], size[k]), ++k), ...);
            index_type which = 0; // the sub-view's first tile
            for (rank_type r = 0; r < rank; ++r)
            {
                const index_type t   = tile_extent(r);
                const index_type end = first[r] + size[r];
                if (first[r] < 0 || size[r] < 0 || end > m.extents().extent(r) || first[r] % t != 0 ||
                    (end % t != 0 && end != m.extents().extent(r)))
                {
                    Kokkos::abort("md::layout_tiled: a submdspan slice that does not start on a tile and end on one "
                                  "or at the extent");
                }
                which += (first[r] / t) * m.tstride_[r];
            }
            return Kokkos::submdspan_mapping_result<mapping<sub_extents>>{
                mapping<sub_extents>(make_extents<sub_extents>(size, std::make_index_sequence<rank>{}), m.tstride_),
                static_cast<std::size_t>(which * tile_elems)};
        }

      private:
        template <typename E, std::size_t... K>
        CHUNK_HD static constexpr E make_extents(const index_type (&size)[rank], std::index_sequence<K...>) noexcept
        {
            return E(size[K]...);
        }

        /// @brief The first index and the size of a rank-preserving slice of an extent @p ext, as
        ///        Kokkos::submdspan hands it over (canonical: full_extent_t, or an extent_slice of
        ///        offset, extent and stride for a pair); a stride other than 1 over more than
        ///        one index gives a size of -1 (refused by the caller).
        template <typename Slice>
        CHUNK_HD static constexpr void slice_bounds(const Slice& s, index_type ext, index_type& first,
                                                    index_type& size) noexcept
        {
            if constexpr (std::is_convertible_v<Slice, Kokkos::full_extent_t>)
            {
                first = 0;
                size  = ext;
            }
            else
            {
                static_assert(requires { s.offset; s.extent; s.stride; },
                              "md::layout_tiled: a slice is md::full_extent or a pair (first, last): the rank kept");
                first                   = static_cast<index_type>(s.offset);
                size                    = static_cast<index_type>(s.extent);
                const index_type stride = static_cast<index_type>(s.stride);
                if (stride != 1 && size > 1)
                {
                    size = -1;
                }
            }
        }

        extents_type ext_{};
        index_type   ntiles_[rank]{};
        index_type   tstride_[rank]{}; ///< see tile_stride()
    };
};

/// @brief The view type over @p Access in @p Layout, of rank @p Rank.
template <typename Access, typename Layout = Kokkos::layout_right, std::size_t Rank = 2>
using view_type = Kokkos::
    mdspan<typename accessor<Access>::element_type, Kokkos::dextents<index_type, Rank>, Layout, accessor<Access>>;

/// @brief The view type of tiled_view<Tile...>() over @p Access.
template <typename Access, std::size_t... Tile>
using tiled_view_type = view_type<Access, layout_tiled<Tile...>, sizeof...(Tile)>;

/**
 * @brief Row-major view of the access @p a with extents @p ext... (their product must not exceed
 *        the array's size): f(i, j, ...) is a(i * e1 * ... + j * ... + ...).
 */
template <typename Access, typename... Ext>
auto view(const Access& a, Ext... ext)
{
    using VT = view_type<Access, Kokkos::layout_right, sizeof...(Ext)>;
    return VT(handle<Access>{a, 0},
              typename VT::mapping_type(typename VT::extents_type(static_cast<index_type>(ext)...)),
              accessor<Access>{});
}

/// @brief Elements a tiled view of extents @p ext... needs (padding included): the size to
///        give the array.
template <std::size_t... Tile, typename... Ext>
constexpr index_type tiled_size(Ext... ext) noexcept
{
    static_assert(sizeof...(Tile) == sizeof...(Ext), "tiled_size: one tile extent per dimension");
    return ((((static_cast<index_type>(ext) + static_cast<index_type>(Tile) - 1) / static_cast<index_type>(Tile)) *
             static_cast<index_type>(Tile)) *
            ... * index_type{1});
}

/**
 * @brief Tiled view of the access @p a (layout_tiled<Tile...>) with extents @p ext...; the array
 *        holds at least tiled_size<Tile...>(ext...) elements.
 */
template <std::size_t... Tile, typename Access, typename... Ext>
auto tiled_view(const Access& a, Ext... ext)
{
    static_assert(sizeof...(Tile) == sizeof...(Ext), "tiled_view: one tile extent per dimension");
    using VT = tiled_view_type<Access, Tile...>;
    return VT(handle<Access>{a, 0},
              typename VT::mapping_type(typename VT::extents_type(static_cast<index_type>(ext)...)),
              accessor<Access>{});
}

/**
 * @brief A tile of @p elems cells in @p Rank dimensions, as square as the divisors of @p elems
 *        allow, the longer extents last (a tile row is contiguous): 256 -> 16 x 16,
 *        512 -> 16 x 32, 1024 -> 32 x 32, 2048 -> 32 x 64; 1024 in 3D -> 8 x 8 x 16.
 * @details Dimension r takes the largest divisor of what is left that does not exceed its fair
 *          share (the (Rank - r)-th root), so the product is exactly @p elems. chunk/mdspan.h's
 *          tile_shape (cpp23 branch), the same shapes.
 */
template <std::size_t Rank>
constexpr std::array<index_type, Rank> tile_shape(std::size_t elems) noexcept
{
    static_assert(Rank > 0, "tile_shape: rank 0 has no tile");
    std::array<index_type, Rank> t{};
    std::size_t                  left = elems == 0 ? 1 : elems;
    for (std::size_t r = 0; r + 1 < Rank; ++r)
    {
        const std::size_t k    = Rank - r; // the k-th root of what is left, rounded down
        std::size_t       root = 1;
        while (true)
        {
            std::size_t p = 1;
            for (std::size_t q = 0; q < k; ++q)
            {
                p *= root + 1;
            }
            if (p > left)
            {
                break;
            }
            ++root;
        }
        std::size_t d = root;
        while (left % d != 0)
        {
            --d;
        }
        t[r] = static_cast<index_type>(d);
        left /= d;
    }
    t[Rank - 1] = static_cast<index_type>(left);
    for (std::size_t i = 1; i < Rank; ++i) // the longer extents last
    {
        for (std::size_t j = i; j > 0 && t[j - 1] > t[j]; --j)
        {
            const index_type x = t[j - 1];
            t[j - 1]           = t[j];
            t[j]               = x;
        }
    }
    return t;
}

namespace detail
{
template <unsigned int S, std::size_t Rank, typename Seq = std::make_index_sequence<Rank>>
struct chunk_layout;

template <unsigned int S, std::size_t Rank, std::size_t... K>
struct chunk_layout<S, Rank, std::index_sequence<K...>>
{
    static constexpr std::array<index_type, Rank> shape = tile_shape<Rank>(S);
    using type = layout_tiled<static_cast<std::size_t>(shape[K])...>;
};
} // namespace detail

/// @brief The tiled layout whose tile is a chunk of @p S cells in @p Rank dimensions
///        (tile_shape<Rank>(S)).
template <unsigned int S, std::size_t Rank>
using chunk_layout_t = typename detail::chunk_layout<S, Rank>::type;

/**
 * @brief Tiled view of the access @p a whose tile is one chunk of its array, the tile shape
 *        tile_shape<Rank>(S): the view of a DynArray's array of the moment, in visit(), whose
 *        chunk size is chosen at run time and known at compile time there. The array holds at
 *        least chunk_tiled_size(S, ext...) elements.
 * @warning The tile is the chunk size when the view is made. After rechunk_to(), the view
 *          made at the new size reads other cells at the same indices: the data is laid out for
 *          the old tile (a copy through both views relays it out).
 */
template <typename Access, typename... Ext>
auto chunk_tiled_view(const Access& a, Ext... ext)
{
    constexpr unsigned int S = detail::chunk_of<Access>::value;
    using L                  = chunk_layout_t<S, sizeof...(Ext)>;
    using VT                 = view_type<Access, L, sizeof...(Ext)>;
    return VT(handle<Access>{a, 0},
              typename VT::mapping_type(typename VT::extents_type(static_cast<index_type>(ext)...)),
              accessor<Access>{});
}

/**
 * @brief Elements a chunk_tiled_view() of extents @p ext... needs at chunk size @p chunk_size
 *        given at run time (padding included): the size to give a DynArray(n, chunk_size).
 */
template <typename... Ext>
constexpr index_type chunk_tiled_size(unsigned int chunk_size, Ext... ext) noexcept
{
    constexpr std::size_t                 R = sizeof...(Ext);
    const std::array<index_type, R>       t = tile_shape<R>(chunk_size);
    const index_type                      e[R] = {static_cast<index_type>(ext)...};
    index_type                            n    = 1;
    for (std::size_t r = 0; r < R; ++r)
    {
        n *= ((e[r] + t[r] - 1) / t[r]) * t[r];
    }
    return n;
}

/**
 * @brief A sub-view of @p f (Kokkos::submdspan): a row-major view takes any slices (Kokkos's own
 *        layout_right mapping), a tiled view rank-preserving slices aligned on its tiles
 *        (layout_tiled::mapping's submdspan_mapping), and stays tiled over the same chunks.
 */
using Kokkos::full_extent;
using Kokkos::submdspan;

} // namespace shrink_array::device::md
