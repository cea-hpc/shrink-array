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

/**
 * @file kokkos_mdspan_validation.cu
 * @brief chunk/device/kokkos_mdspan.h: views of a device array's accesses in Kokkos kernels.
 *
 * @details For each variant (zero, zero_or_value, zero_any), a 2D field of 1000 x 1500 doubles
 *          (extents not multiples of the tile: padded tiles) -- background 0, a disk of 3.5, a band
 *          of 2.0 forty rows high, a noisy corner -- written by one MDRangePolicy kernel through
 *          a write view, then `f(i, j) += 1.0` on the disk (facade::Ref's compound operator through
 *          the view), compress(), and read back:
 *          - through a read view in a kernel (mismatches counted by a reduction),
 *          - on the host, element (i, j) at the mapping's index of to_host(): the storage order;
 *          for a row-major view (layout_right) and a tiled one (layout_tiled<32, 32>: tile k is
 *          chunk k). The tiled array must keep fewer chunks than the row-major one. Then a 3D
 *          view (layout_tiled<8, 8, 16>) read over an array written by index, and the tiled
 *          mapping's index against the formula of chunk/mdspan.h's layout_tiled (cpp23 branch).
 *          Then the tile operations on a 1000 x 1500 tiled array of each variant: fill_box over a
 *          box crossing tiles, update_tiles (v = 0.5 v + 1) with and without its uniform
 *          shortcut, reduce_tiles (cells, sum, and the indices its element function gets);
 *          zero_any's materialised tiles counted against the tiles the box crosses without
 *          covering them. Then, pattern, tiles that share a motif (no buffer, yet not one value):
 *          reduce_tiles and update_tiles must take them cell by cell. Then sub-views (md::submdspan): row-major and
 * tiled, read in a kernel against their parent, written through a tiled write sub-view, and the tile operations on a
 * tiled sub-view (fill_box, reduce_tiles: nothing outside it changes). Then a DynArray at each chunk size (256 to
 * 2048), in visit(): the field through md::chunk_tiled_view (a tile per chunk, its shape tile_shape(S)), read back in a
 *          kernel, fill_box and reduce_tiles on it.
 *          Exit status 0 when every check passes.
 */

#include <array>       // std::array (the extents of the empty views)
#include <cmath>       // std::abs
#include <type_traits> // std::is_same_v
#include <cstdint>     // std::int64_t
#include <cstdio>      // std::printf
#include <vector>      // std::vector

#include <Kokkos_Core.hpp> // Kokkos::ScopeGuard, parallel_for, parallel_reduce, MDRangePolicy

#include "chunk/device/kokkos_adaptor.h"         // zero::KokkosArray, zero_or_value::KokkosArray, zero_any::KokkosArray
#include "chunk/device/kokkos_mdspan.h"          // device::md::view, tiled_view, tiled_size
#include "chunk/device/kokkos_mdspan_tile_ops.h" // device::md::fill_box, update_tiles, reduce_tiles

namespace sa = shrink_array;
namespace md = shrink_array::device::md;

namespace
{

int g_failures = 0;

void expect(bool ok, const char* what)
{
    std::printf("  %s: %s\n", ok ? "ok  " : "FAIL", what);
    g_failures += ok ? 0 : 1;
}

constexpr std::int64_t nx = 1000;
constexpr std::int64_t ny = 1500;

/// @brief The field: background 0, a disk of 3.5 (radius 250), a band of 2.0 (rows 100 to 139),
///        a noisy corner (i >= 900, j >= 1400).
KOKKOS_INLINE_FUNCTION double field(std::int64_t i, std::int64_t j)
{
    if (i >= 900 && j >= 1400)
    {
        return 1.0 + static_cast<double>(i) * 1e-3 + static_cast<double>(j);
    }
    if (i >= 100 && i < 140)
    {
        return 2.0;
    }
    const double di = static_cast<double>(i - 500);
    const double dj = static_cast<double>(j - 700);
    return di * di + dj * dj < 250.0 * 250.0 ? 3.5 : 0.0;
}

/// @brief The field after `+= 1.0` on the disk.
KOKKOS_INLINE_FUNCTION double expected(std::int64_t i, std::int64_t j)
{
    const double v = field(i, j);
    return v == 3.5 ? 4.5 : v;
}

using Policy2 = Kokkos::MDRangePolicy<Kokkos::Rank<2>, Kokkos::IndexType<std::int64_t>>;

/// @brief The row-major view of an access (a named type: nvcc takes no local lambda type as a
///        template argument of a function that holds extended lambdas).
struct RowMajor
{
    template <typename Access>
    auto operator()(const Access& acc) const
    {
        return md::view(acc, nx, ny);
    }
};

/// @brief The tiled view of an access, tiles of 32 x 32 (one chunk at S = 1024).
struct Tiled
{
    template <typename Access>
    auto operator()(const Access& acc) const
    {
        return md::tiled_view<32, 32>(acc, nx, ny);
    }
};

/// @brief The field through a view made by @p make (the write access to a view of nx x ny), then
///        checked. Returns the chunks left materialised after compress().
template <typename Array, typename Make>
unsigned long long one_layout(Array& a, const Make& make, const char* name)
{
    {
        const auto f = make(a.write());
        Kokkos::parallel_for(
            "md write", Policy2({0, 0}, {nx, ny}),
            KOKKOS_LAMBDA(std::int64_t i, std::int64_t j) { f(i, j) = field(i, j); });
        a.end_write();
    }
    {
        const auto f = make(a.write());
        Kokkos::parallel_for(
            "md add", Policy2({0, 0}, {nx, ny}), KOKKOS_LAMBDA(std::int64_t i, std::int64_t j) {
                if (field(i, j) == 3.5)
                {
                    f(i, j) += 1.0;
                }
            });
        a.end_write();
    }
    a.compress();

    char line[256];
    {
        const auto   r    = make(a.read());
        std::int64_t miss = 0;
        Kokkos::parallel_reduce(
            "md read", Policy2({0, 0}, {nx, ny}),
            KOKKOS_LAMBDA(std::int64_t i, std::int64_t j, std::int64_t& m) { m += r(i, j) == expected(i, j) ? 0 : 1; },
            miss);
        std::snprintf(line, sizeof line, "%s: read view in a kernel, %lld mismatches", name,
                      static_cast<long long>(miss));
        expect(miss == 0, line);
    }
    {
        const auto                r    = make(a.read());
        const std::vector<double> host = a.to_host();
        std::int64_t              miss = 0;
        for (std::int64_t i = 0; i < nx; ++i)
        {
            for (std::int64_t j = 0; j < ny; ++j)
            {
                const auto k = r.mapping()(i, j);
                miss += host[static_cast<std::size_t>(k)] == expected(i, j) ? 0 : 1;
            }
        }
        std::snprintf(line, sizeof line, "%s: to_host() at the mapping's index, %lld mismatches", name,
                      static_cast<long long>(miss));
        expect(miss == 0, line);
    }
    return a.materialised();
}

template <typename Array>
void one_variant(const char* variant)
{
    std::printf("%s\n", variant);
    Array row(nx * ny);
    Array tiled(md::tiled_size<32, 32>(nx, ny));
    if constexpr (requires(Array& x) { x.set_second_value(4.5); })
    {
        row.set_second_value(4.5);
        tiled.set_second_value(4.5);
    }
    const unsigned long long m_row   = one_layout(row, RowMajor{}, "layout_right");
    const unsigned long long m_tiled = one_layout(tiled, Tiled{}, "layout_tiled<32, 32>");
    char                     line[256];
    std::snprintf(line, sizeof line, "chunks materialised: row-major %llu of %lld, tiled %llu of %lld", m_row,
                  static_cast<long long>(row.size() / 1024), m_tiled, static_cast<long long>(tiled.size() / 1024));
    expect(m_tiled < m_row, line);
}

/// @brief The tiled mapping against chunk/mdspan.h's formula, and a 3D view read in a kernel.
void mapping_and_3d()
{
    std::printf("layout_tiled mapping\n");
    {
        using M = md::layout_tiled<32, 32>::mapping<Kokkos::dextents<std::int64_t, 2>>;
        const M      m(Kokkos::dextents<std::int64_t, 2>(nx, ny));
        const auto   tiles_j = (ny + 31) / 32;
        std::int64_t miss    = 0;
        for (std::int64_t i = 0; i < nx; i += 7)
        {
            for (std::int64_t j = 0; j < ny; j += 5)
            {
                const std::int64_t want = ((i / 32) * tiles_j + j / 32) * 1024 + (i % 32) * 32 + j % 32;
                miss += m(i, j) == want ? 0 : 1;
            }
        }
        expect(miss == 0 && m.required_span_size() == md::tiled_size<32, 32>(nx, ny) && !m.is_exhaustive(),
               "2D index, required_span_size(), is_exhaustive() (padded)");
    }
    {
        constexpr std::int64_t            e0 = 20, e1 = 24, e2 = 40; // tiles 8 x 8 x 16 = 1024: 3 x 3 x 3 tiles
        sa::zero_any::KokkosArray<double> a(md::tiled_size<8, 8, 16>(e0, e1, e2));
        {
            const auto w = a.write();
            Kokkos::parallel_for(
                "by index", Kokkos::RangePolicy<Kokkos::IndexType<std::int64_t>>(0, a.size()),
                KOKKOS_LAMBDA(std::int64_t k) { w(k) = static_cast<double>(k); });
            a.end_write();
        }
        const auto   r    = md::tiled_view<8, 8, 16>(a.read(), e0, e1, e2);
        std::int64_t miss = 0;
        Kokkos::parallel_reduce(
            "3d read", Kokkos::MDRangePolicy<Kokkos::Rank<3>, Kokkos::IndexType<std::int64_t>>({0, 0, 0}, {e0, e1, e2}),
            KOKKOS_LAMBDA(std::int64_t i, std::int64_t j, std::int64_t k, std::int64_t& m) {
                const std::int64_t want =
                    ((i / 8) * 3 * 3 + (j / 8) * 3 + k / 16) * 1024 + (i % 8) * 128 + (j % 8) * 16 + k % 16;
                m += r(i, j, k) == static_cast<double>(want) ? 0 : 1;
            },
            miss);
        char line[160];
        std::snprintf(line, sizeof line, "3D layout_tiled<8, 8, 16> over %lld elements, %lld mismatches",
                      static_cast<long long>(a.size()), static_cast<long long>(miss));
        expect(miss == 0 && a.size() == 27 * 1024, line);
    }
}

/// @brief The box of the tile operations, [100, 300) x [200, 900): it crosses tiles.
constexpr std::int64_t lo0 = 100, lo1 = 200, hi0 = 300, hi1 = 900;

KOKKOS_INLINE_FUNCTION bool in_box(std::int64_t i, std::int64_t j)
{
    return i >= lo0 && i < hi0 && j >= lo1 && j < hi1;
}

/// @brief update_tiles: v = 0.5 v + 1.
struct Affine
{
    KOKKOS_INLINE_FUNCTION double operator()(double v, std::int64_t, std::int64_t) const
    {
        return 0.5 * v + 1.0;
    }
};

/// @brief update_tiles' uniform shortcut: the same map, the tile stays uniform.
struct AffineUniform
{
    KOKKOS_INLINE_FUNCTION bool operator()(double& v) const
    {
        v = 0.5 * v + 1.0;
        return true;
    }
};

/// @brief reduce_tiles: the cells.
struct CountElem
{
    KOKKOS_INLINE_FUNCTION double operator()(double, std::int64_t, std::int64_t) const
    {
        return 1.0;
    }
};
struct CountUniform
{
    KOKKOS_INLINE_FUNCTION double operator()(double, std::int64_t cells) const
    {
        return static_cast<double>(cells);
    }
};

/// @brief reduce_tiles: the values.
struct SumElem
{
    KOKKOS_INLINE_FUNCTION double operator()(double v, std::int64_t, std::int64_t) const
    {
        return v;
    }
};
struct SumUniform
{
    KOKKOS_INLINE_FUNCTION double operator()(double v, std::int64_t cells) const
    {
        return v * static_cast<double>(cells);
    }
};

/// @brief reduce_tiles: the cells of materialised tiles whose value is not the one their
///        indices give (the indices reach the element function right).
struct WrongElem
{
    double inside;
    double outside;

    KOKKOS_INLINE_FUNCTION double operator()(double v, std::int64_t i, std::int64_t j) const
    {
        return v == (in_box(i, j) ? inside : outside) ? 0.0 : 1.0;
    }
};
struct NoneUniform
{
    KOKKOS_INLINE_FUNCTION double operator()(double, std::int64_t) const
    {
        return 0.0;
    }
};

/// @brief Cells of the tiled view whose value in to_host() is not @p inside in the box,
///        @p outside elsewhere.
template <typename Array, typename Map>
std::int64_t mismatches(const Array& a, const Map& m, double inside, double outside)
{
    const std::vector<double> h    = a.to_host();
    std::int64_t              miss = 0;
    for (std::int64_t i = 0; i < nx; ++i)
    {
        for (std::int64_t j = 0; j < ny; ++j)
        {
            miss += h[static_cast<std::size_t>(m(i, j))] == (in_box(i, j) ? inside : outside) ? 0 : 1;
        }
    }
    return miss;
}

/// @brief The tile operations on one variant.
template <typename Array>
void tile_ops(const char* variant)
{
    std::printf("tile operations, %s\n", variant);
    constexpr bool any = std::is_same_v<Array, sa::zero_any::KokkosArray<double>>;
    Array          a(md::tiled_size<32, 32>(nx, ny));
    const auto     g = md::tiled_view<32, 32>(a.read(), nx, ny);
    const auto     m = g.mapping();
    char           line[256];

    md::fill_box(a, g, {lo0, lo1}, {hi0, hi1}, 3.5);
    std::int64_t miss = mismatches(a, m, 3.5, 0.0);
    std::snprintf(line, sizeof line, "fill_box [100, 300) x [200, 900) = 3.5: %lld mismatches",
                  static_cast<long long>(miss));
    expect(miss == 0, line);
    if constexpr (any)
    {
        std::int64_t crossed = 0; // tiles the box crosses without covering them
        for (std::int64_t ti = lo0 / 32; ti <= (hi0 - 1) / 32; ++ti)
        {
            for (std::int64_t tj = lo1 / 32; tj <= (hi1 - 1) / 32; ++tj)
            {
                const bool covered = ti * 32 >= lo0 && (ti + 1) * 32 <= hi0 && tj * 32 >= lo1 && (tj + 1) * 32 <= hi1;
                crossed += covered ? 0 : 1;
            }
        }
        std::snprintf(line, sizeof line, "fill_box: %llu tiles materialised, %lld crossed without being covered",
                      a.materialised(), static_cast<long long>(crossed));
        expect(a.materialised() == static_cast<unsigned long long>(crossed), line);
    }

    const unsigned long long before = a.materialised();
    md::update_tiles(a, g, Affine{}, AffineUniform{});
    miss = mismatches(a, m, 2.75, 1.0);
    std::snprintf(line, sizeof line,
                  "update_tiles(0.5 v + 1, uniform shortcut): %lld mismatches, %llu -> %llu materialised",
                  static_cast<long long>(miss), before, a.materialised());
    expect(miss == 0 && (!any || a.materialised() == before), line);

    md::update_tiles(a, g, Affine{});
    miss = mismatches(a, m, 2.375, 1.5);
    std::snprintf(line, sizeof line, "update_tiles(0.5 v + 1, no shortcut): %lld mismatches",
                  static_cast<long long>(miss));
    expect(miss == 0, line);

    const auto   r         = md::tiled_view<32, 32>(a.read(), nx, ny);
    const double cells     = md::reduce_tiles(r, CountElem{}, CountUniform{});
    const double sum       = md::reduce_tiles(r, SumElem{}, SumUniform{});
    const double wrong     = md::reduce_tiles(r, WrongElem{2.375, 1.5}, NoneUniform{});
    const double cells_box = static_cast<double>((hi0 - lo0) * (hi1 - lo1));
    const double want      = 2.375 * cells_box + 1.5 * (static_cast<double>(nx * ny) - cells_box);
    std::snprintf(line, sizeof line, "reduce_tiles: %.0f cells, sum %.3f (%.3f), %.0f wrong in materialised tiles",
                  cells, sum, want, wrong);
    expect(cells == static_cast<double>(nx * ny) && std::abs(sum - want) <= 1e-9 * want && wrong == 0.0, line);
}

/// @brief Edge tiles and empty views. A 40 x 40 view in 32 x 32 tiles has one whole tile and
///        three edge tiles (padding past 40): fill_box over all of it compresses the four, its
///        padding filled too; a box that stops inside an edge tile leaves it materialised and
///        the cells past the box as they were. An extent of 0 past the first used to divide by
///        zero in the tile grid (SIGFPE): the three operations do nothing there.
void edge_tiles_and_empty_views()
{
    std::printf("edge tiles, empty views (zero_any)\n");
    using A = sa::zero_any::KokkosArray<double>;
    char line[256];
    {
        A          a(md::tiled_size<32, 32>(40, 40));
        const auto g = md::tiled_view<32, 32>(a.read(), 40, 40);
        md::fill_box(a, g, {0, 0}, {40, 40}, 3.5);
        const std::vector<double> h    = a.to_host();
        long                      miss = 0;
        for (std::int64_t i = 0; i < 40; ++i)
        {
            for (std::int64_t j = 0; j < 40; ++j)
            {
                miss += h[static_cast<std::size_t>(g.mapping()(i, j))] == 3.5 ? 0 : 1;
            }
        }
        std::snprintf(line, sizeof line,
                      "fill_box over a 40 x 40 view: %ld mismatches, %llu of 4 tiles materialised (0)", miss,
                      a.materialised());
        expect(miss == 0 && a.materialised() == 0, line);
    }
    {
        A          a(md::tiled_size<32, 32>(40, 40));
        const auto g = md::tiled_view<32, 32>(a.read(), 40, 40);
        md::fill_box(a, g, {0, 0}, {40, 35}, 3.5); // stops in the second column of tiles
        const std::vector<double> h    = a.to_host();
        long                      miss = 0;
        for (std::int64_t i = 0; i < 40; ++i)
        {
            for (std::int64_t j = 0; j < 40; ++j)
            {
                miss += h[static_cast<std::size_t>(g.mapping()(i, j))] == (j < 35 ? 3.5 : 0.0) ? 0 : 1;
            }
        }
        std::snprintf(line, sizeof line, "fill_box [0, 40) x [0, 35): %ld mismatches, %llu tiles materialised (2)",
                      miss, a.materialised());
        expect(miss == 0 && a.materialised() == 2, line);
    }
    for (const auto& e : {std::array<std::int64_t, 2>{64, 0}, std::array<std::int64_t, 2>{0, 64}})
    {
        A          a(4096);
        const auto g = md::tiled_view<32, 32>(a.read(), e[0], e[1]);
        md::fill_box(a, g, {0, 0}, {e[0], e[1]}, 3.5);
        md::update_tiles(a, g, Affine{});
        const auto   r     = md::tiled_view<32, 32>(a.read(), e[0], e[1]);
        const double cells = md::reduce_tiles(r, CountElem{}, CountUniform{});
        const double sum   = md::reduce_tiles(r, SumElem{}, SumUniform{});
        const auto   h     = a.to_host();
        long         set   = 0;
        for (const double v : h)
        {
            set += v != 0.0 ? 1 : 0;
        }
        std::snprintf(line, sizeof line,
                      "a %lld x %lld view: fill_box, update_tiles, reduce_tiles (%.0f cells, sum %.1f), %ld set",
                      static_cast<long long>(e[0]), static_cast<long long>(e[1]), cells, sum, set);
        expect(cells == 0.0 && sum == 0.0 && set == 0 && a.materialised() == 0, line);
    }
}

/// @brief The field of pattern_tiles(): tiles of one motif, then (i >= 512) of 5.0.
KOKKOS_INLINE_FUNCTION std::int64_t motif_field(std::int64_t i, std::int64_t j)
{
    return i < 512 ? 1 + j % 8 : 5;
}

/// @brief update_tiles: v + 100; its uniform shortcut gives -1 instead, to tell the two apart.
struct Plus100
{
    KOKKOS_INLINE_FUNCTION std::int64_t operator()(std::int64_t v, std::int64_t, std::int64_t) const
    {
        return v + 100;
    }
};
struct MinusOne
{
    KOKKOS_INLINE_FUNCTION bool operator()(std::int64_t& v) const
    {
        v = -1;
        return true;
    }
};

/// @brief The tile operations on motif chunks (pattern): they hold no buffer, as the uniform
///        ones, but only the uniform ones may go through on_uniform.
void pattern_tiles()
{
    std::printf("tile operations, pattern: motif tiles\n");
    constexpr std::int64_t                 side = 1024;
    sa::pattern::KokkosArray<std::int64_t> a(md::tiled_size<32, 32>(side, side));
    {
        const auto f = md::tiled_view<32, 32>(a.write(), side, side);
        Kokkos::parallel_for(
            "motif write", Policy2({0, 0}, {side, side}),
            KOKKOS_LAMBDA(std::int64_t i, std::int64_t j) { f(i, j) = motif_field(i, j); });
        a.end_write();
        a.compress();
    }
    char       line[256];
    const auto r = md::tiled_view<32, 32>(a.read(), side, side);
    expect(a.materialised() == 0 && a.motif_count() > 0, "every tile compressed, half of them motif chunks");
    const double half = static_cast<double>(side * side / 2);
    const double sum  = md::reduce_tiles(r, SumElem{}, SumUniform{});
    std::snprintf(line, sizeof line, "reduce_tiles: sum %.1f (%.1f)", sum, (4.5 + 5.0) * half);
    expect(sum == (4.5 + 5.0) * half, line);
    md::update_tiles(a, r, Plus100{}, MinusOne{});
    const std::vector<std::int64_t> h    = a.to_host();
    const auto                      m    = r.mapping();
    std::int64_t                    miss = 0;
    for (std::int64_t i = 0; i < side; ++i)
    {
        for (std::int64_t j = 0; j < side; ++j)
        {
            miss += h[static_cast<std::size_t>(m(i, j))] == (i < 512 ? motif_field(i, j) + 100 : -1) ? 0 : 1;
        }
    }
    std::snprintf(line, sizeof line, "update_tiles: on_uniform on the uniform tiles only, %lld mismatches",
                  static_cast<long long>(miss));
    expect(miss == 0, line);
}

/// @brief Sub-view reads against the parent's: mismatches.
template <typename Sub, typename Full>
std::int64_t sub_mismatches(const Sub& sub, const Full& full, std::int64_t o0, std::int64_t o1)
{
    std::int64_t miss = 0;
    Kokkos::parallel_reduce(
        "md sub read", Policy2({0, 0}, {sub.extent(0), sub.extent(1)}),
        KOKKOS_LAMBDA(std::int64_t i, std::int64_t j, std::int64_t& m) {
            m += sub(i, j) == full(i + o0, j + o1) ? 0 : 1;
        },
        miss);
    return miss;
}

/// @brief Writes 10 + i + j * 1e-4 (the sub-view's indices) through a write sub-view.
struct SubWrite
{
    template <typename W>
    void operator()(const W& w) const
    {
        Kokkos::parallel_for(
            "md sub write", Policy2({0, 0}, {w.extent(0), w.extent(1)}), KOKKOS_LAMBDA(std::int64_t i, std::int64_t j) {
                w(i, j) = 10.0 + static_cast<double>(i) + static_cast<double>(j) * 1e-4;
            });
    }
};

void sub_views()
{
    std::printf("sub-views\n");
    using P = Kokkos::pair<std::int64_t, std::int64_t>;
    char line[256];
    // Row-major: any slices.
    {
        sa::zero_any::KokkosArray<double> a(nx * ny);
        one_layout(a, RowMajor{}, "layout_right (the field for the sub-view)");
        const auto full = md::view(a.read(), nx, ny);
        const auto sub  = md::submdspan(full, P{100, 333}, P{7, 1001});
        const auto miss = sub_mismatches(sub, full, 100, 7);
        std::snprintf(line, sizeof line, "row-major sub-view [100, 333) x [7, 1001): %lld x %lld, %lld mismatches",
                      static_cast<long long>(sub.extent(0)), static_cast<long long>(sub.extent(1)),
                      static_cast<long long>(miss));
        expect(miss == 0 && sub.extent(0) == 233 && sub.extent(1) == 994, line);
    }
    // Tiled: slices on the tiles, the second one up to the extent (not a multiple of 32).
    constexpr std::int64_t            s0 = 64, e0 = 320, s1 = 32; // [64, 320) x [32, ny)
    sa::zero_any::KokkosArray<double> a(md::tiled_size<32, 32>(nx, ny));
    one_layout(a, Tiled{}, "layout_tiled<32, 32> (the field for the sub-views)");
    {
        const auto full = md::tiled_view<32, 32>(a.read(), nx, ny);
        const auto sub  = md::submdspan(full, P{s0, e0}, P{s1, ny});
        const auto miss = sub_mismatches(sub, full, s0, s1);
        std::snprintf(line, sizeof line,
                      "tiled sub-view [64, 320) x [32, 1500): %lld x %lld, %lld mismatches, "
                      "offset %lld",
                      static_cast<long long>(sub.extent(0)), static_cast<long long>(sub.extent(1)),
                      static_cast<long long>(miss), static_cast<long long>(sub.data_handle().base));
        expect(miss == 0 && sub.extent(0) == e0 - s0 && sub.extent(1) == ny - s1 &&
                   sub.data_handle().base == ((s0 / 32) * ((ny + 31) / 32) + s1 / 32) * 1024,
               line);
        const auto sub2  = md::submdspan(sub, P{32, 96}, md::full_extent); // a sub-view of a sub-view
        const auto miss2 = sub_mismatches(sub2, full, s0 + 32, s1);
        std::snprintf(line, sizeof line, "its sub-view [32, 96) x all: %lld mismatches", static_cast<long long>(miss2));
        expect(miss2 == 0, line);
    }
    // Written through a tiled write sub-view: inside it the new values, outside the field.
    {
        const auto w = md::submdspan(md::tiled_view<32, 32>(a.write(), nx, ny), P{s0, e0}, P{s1, ny});
        SubWrite{}(w);
        a.end_write();
        const auto                m    = md::tiled_view<32, 32>(a.read(), nx, ny).mapping();
        const std::vector<double> h    = a.to_host();
        std::int64_t              miss = 0;
        for (std::int64_t i = 0; i < nx; ++i)
        {
            for (std::int64_t j = 0; j < ny; ++j)
            {
                const bool   in = i >= s0 && i < e0 && j >= s1;
                const double want =
                    in ? 10.0 + static_cast<double>(i - s0) + static_cast<double>(j - s1) * 1e-4 : expected(i, j);
                const double got = h[static_cast<std::size_t>(m(i, j))];
                if (got != want && miss < 12)
                {
                    std::printf("    (%lld, %lld) index %lld chunk %lld: %.6f, expected %.6f (field %.6f)\n",
                                static_cast<long long>(i), static_cast<long long>(j), static_cast<long long>(m(i, j)),
                                static_cast<long long>(m(i, j) / 1024), got, want, expected(i, j));
                }
                miss += got == want ? 0 : 1;
            }
        }
        std::snprintf(line, sizeof line, "written through the tiled write sub-view: %lld mismatches",
                      static_cast<long long>(miss));
        expect(miss == 0, line);
    }
    // The tile operations on the sub-view: fill_box of all of it, reduce_tiles over it.
    {
        const unsigned long long before = a.materialised();
        const auto               g      = md::submdspan(md::tiled_view<32, 32>(a.read(), nx, ny), P{s0, e0}, P{s1, ny});
        md::fill_box(a, g, {0, 0}, {nx, ny}, 7.0);
        const auto                m    = md::tiled_view<32, 32>(a.read(), nx, ny).mapping();
        const std::vector<double> h    = a.to_host();
        std::int64_t              miss = 0;
        for (std::int64_t i = 0; i < nx; ++i)
        {
            for (std::int64_t j = 0; j < ny; ++j)
            {
                const bool in = i >= s0 && i < e0 && j >= s1;
                miss += h[static_cast<std::size_t>(m(i, j))] == (in ? 7.0 : expected(i, j)) ? 0 : 1;
            }
        }
        // Its (256 / 32) x ((1500 - 32 + 31) / 32) tiles all whole and uniform now: compressed.
        const auto tiles = static_cast<unsigned long long>(((e0 - s0) / 32) * ((ny - s1 + 31) / 32));
        std::snprintf(line, sizeof line,
                      "fill_box over the sub-view: %lld mismatches, %llu -> %llu materialised (%llu "
                      "tiles in it)",
                      static_cast<long long>(miss), before, a.materialised(), tiles);
        expect(miss == 0 && a.materialised() <= before, line);
        const auto   r     = md::submdspan(md::tiled_view<32, 32>(a.read(), nx, ny), P{s0, e0}, P{s1, ny});
        const double cells = md::reduce_tiles(r, CountElem{}, CountUniform{});
        const double sum   = md::reduce_tiles(r, SumElem{}, SumUniform{});
        const double want  = static_cast<double>((e0 - s0) * (ny - s1));
        std::snprintf(line, sizeof line, "reduce_tiles over the sub-view: %.0f cells (%.0f), sum %.1f", cells, want,
                      sum);
        expect(cells == want && sum == 7.0 * want, line);
    }
}

/// @brief In visit(): the field through a chunk-tiled write view, compress(), read back,
///        fill_box over the disk's bounding box, reduce_tiles; the results in @p out.
struct DynStep
{
    std::int64_t*       miss;
    double*             cells;
    unsigned long long* mat;
    std::int64_t*       tile0;
    std::int64_t*       tile1;

    template <typename A>
    void operator()(A& x) const
    {
        {
            const auto w = md::chunk_tiled_view(x.write(), nx, ny);
            Kokkos::parallel_for(
                "dyn write", Policy2({0, 0}, {nx, ny}),
                KOKKOS_LAMBDA(std::int64_t i, std::int64_t j) { w(i, j) = field(i, j); });
            x.end_write();
        }
        x.compress();
        *mat           = x.materialised();
        const auto r   = md::chunk_tiled_view(x.read(), nx, ny);
        *tile0         = r.mapping().tile_extent(0);
        *tile1         = r.mapping().tile_extent(1);
        std::int64_t m = 0;
        Kokkos::parallel_reduce(
            "dyn read", Policy2({0, 0}, {nx, ny}),
            KOKKOS_LAMBDA(std::int64_t i, std::int64_t j, std::int64_t& acc) { acc += r(i, j) == field(i, j) ? 0 : 1; },
            m);
        md::fill_box(x, r, {250, 450}, {750, 950}, 3.5); // the disk's bounding box
        const auto   r2 = md::chunk_tiled_view(x.read(), nx, ny);
        std::int64_t m2 = 0;
        Kokkos::parallel_reduce(
            "dyn read 2", Policy2({0, 0}, {nx, ny}),
            KOKKOS_LAMBDA(std::int64_t i, std::int64_t j, std::int64_t& acc) {
                const bool in = i >= 250 && i < 750 && j >= 450 && j < 950;
                acc += r2(i, j) == (in ? 3.5 : field(i, j)) ? 0 : 1;
            },
            m2);
        *miss  = m + m2;
        *cells = md::reduce_tiles(r2, CountElem{}, CountUniform{});
    }
};

void dyn_arrays()
{
    std::printf("DynArray, a tile per chunk (chunk_tiled_view)\n");
    for (const unsigned int s : {256U, 512U, 1024U, 2048U})
    {
        sa::zero_any::KokkosDynArray<double> a(md::chunk_tiled_size(s, nx, ny), s);
        std::int64_t                         miss = -1, t0 = 0, t1 = 0;
        double                               cells = 0;
        unsigned long long                   mat   = 0;
        a.visit(DynStep{&miss, &cells, &mat, &t0, &t1});
        char line[256];
        std::snprintf(line, sizeof line,
                      "chunk size %u: tile %lld x %lld, %lld cells held, %llu of %lld chunks materialised, %lld "
                      "mismatches, reduce_tiles %.0f cells",
                      s, static_cast<long long>(t0), static_cast<long long>(t1), static_cast<long long>(a.size()), mat,
                      static_cast<long long>(a.size() / s), static_cast<long long>(miss), cells);
        expect(miss == 0 && t0 * t1 == static_cast<std::int64_t>(s) && a.chunk_size() == s &&
                   a.size() == md::chunk_tiled_size(s, nx, ny) && cells == static_cast<double>(nx * ny),
               line);
    }
    {
        const auto t = md::tile_shape<3>(1024);
        const auto u = md::tile_shape<2>(512);
        expect(t[0] == 8 && t[1] == 8 && t[2] == 16 && u[0] == 16 && u[1] == 32,
               "tile_shape: 1024 in 3D is 8 x 8 x 16, 512 in 2D 16 x 32");
    }
}

} // namespace

int main(int argc, char* argv[])
{
    const Kokkos::ScopeGuard guard(argc, argv);
    std::printf("kokkos_mdspan_validation: %lld x %lld doubles, S = 1024\n", static_cast<long long>(nx),
                static_cast<long long>(ny));
    one_variant<sa::zero::KokkosArray<double>>("zero");
    one_variant<sa::zero_or_value::KokkosArray<double>>("zero_or_value (second value 4.5)");
    one_variant<sa::zero_any::KokkosArray<double>>("zero_any");
    mapping_and_3d();
    tile_ops<sa::zero::KokkosArray<double>>("zero");
    tile_ops<sa::zero_or_value::KokkosArray<double>>("zero_or_value");
    tile_ops<sa::zero_any::KokkosArray<double>>("zero_any");
    edge_tiles_and_empty_views();
    pattern_tiles();
    sub_views();
    dyn_arrays();
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
