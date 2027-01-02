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
 * @file kokkos_mdspan_tiles.cu
 * @brief The device counterpart of examples/mdspan_tiles (cpp23 branch): one 2D field, two
 *        mdspan layouts over a zero_any device array of chunk size 256, row-major and tiles of
 *        16 x 16 (chunk/device/kokkos_mdspan.h). Prints the chunks left materialised after
 *        compress() in each, and checks both read back the field.
 *
 * @details The field is the host example's mesh of materials: a uniform background, disks and
 *          narrow bands of one value each, and a noisy corner (no compression there in either
 *          layout). In row-major a chunk is 256 consecutive cells of a row: uniform only where a
 *          material is at least 256 cells wide. In tiles a chunk is a 16 x 16 square: uniform as
 *          soon as the square lies inside one material. Writes go through a write view in one
 *          MDRangePolicy kernel.
 *
 *          Then, on the tiled field, element by element (a kernel through the views) against
 *          tile by tile (chunk/device/kokkos_mdspan_tile_ops.h):
 *          - the field written: a kernel through the write view, then compress(), against
 *            md::update_tiles, which votes before materialising: a tile that comes out uniform
 *            never gets a buffer, and no compress() is needed;
 *          - the sum of the field: a parallel_reduce over the cells against md::reduce_tiles
 *            (a compressed tile, one call);
 *          - f = 0.5 f + 1 on every cell: against md::update_tiles with its uniform shortcut
 *            (a compressed tile mapped once, kept compressed);
 *          - 64 rectangles painted over the field: against md::fill_box (a covered tile written
 *            as one constant, no buffer);
 *          - the sum over a sub-view of the tiles (md::submdspan), a quarter of the field.
 *          Prints the times (the mean of 10 runs after a warm-up for the sums, the second of two
 *          passes for the writes) and the chunks materialised, and checks both give the same
 *          field. The element-by-element writes materialise the tiles they touch, and compress()
 *          says so on stderr (the advice to write by blocks): CHUNK_LOG=warn,compress=off
 *          silences it.
 *
 *          What it shows on the GPUs (GH200, MI300A, MI250, 4096 x 4096): the writes win by
 *          tiles -- update_tiles 1.3x to 10x the field written and compressed, 1.6x to 1.9x
 *          f = 0.5 f + 1, fill_box 2.9x to 5.3x the rectangles -- the reads do not: a compressed
 *          tile read cell by cell costs no memory traffic already (its constant is in the chunk
 *          table), and reduce_tiles' one team a tile loses to one flat parallel_reduce (0.1x to
 *          1.0x). At 1024 x 1024 the 64 fill_box calls, one launch and one wait each, lose
 *          to the one painting kernel (0.3x on the GH200).
 *
 *          Usage: kokkos_mdspan_tiles [n] [Kokkos options]   (an n x n field, 4096 by default)
 *          Exit 0, 1 when a check fails.
 */

#include <cstdint> // std::int64_t
#include <cstdio>  // std::printf
#include <cstdlib> // std::atol
#include <optional> // std::optional (the arrays made again)

#include <Kokkos_Core.hpp>

#include "chunk/device/kokkos_adaptor.h"       // zero_any::KokkosArray
#include "chunk/device/kokkos_mdspan.h"        // md::view, md::tiled_view, md::submdspan
#include "chunk/device/kokkos_mdspan_tile_ops.h" // md::reduce_tiles, md::update_tiles, md::fill_box

namespace sa = shrink_array;
namespace md = shrink_array::device::md;

namespace
{
constexpr unsigned int S = 256; // 16 x 16 tiles
using Array               = sa::zero_any::KokkosArray<double, S>;
using Policy2             = Kokkos::MDRangePolicy<Kokkos::Rank<2>, Kokkos::IndexType<std::int64_t>>;
using Pair                = Kokkos::pair<std::int64_t, std::int64_t>;
constexpr int n_rects     = 64;

int g_failures = 0;

void expect(bool ok, const char* what)
{
    std::printf("  %s: %s\n", ok ? "ok  " : "FAIL", what);
    g_failures += ok ? 0 : 1;
}

/// @brief The material at (i, j) of an n x n field (the host example's).
KOKKOS_INLINE_FUNCTION double cell(std::int64_t i, std::int64_t j, std::int64_t n)
{
    const double x = static_cast<double>(i) / static_cast<double>(n);
    const double y = static_cast<double>(j) / static_cast<double>(n);
    if (x > 0.70 && y > 0.70) // noisy corner: never uniform
    {
        return Kokkos::sin(static_cast<double>((i * 7919 + j * 104729) % 1000003));
    }
    for (int d = 0; d < 6; ++d) // disks of 0.04 to 0.09 n of radius
    {
        const double cx = 0.15 + 0.11 * d;
        const double cy = 0.20 + 0.07 * ((d * 3) % 5);
        const double r  = 0.04 + 0.01 * d;
        if ((x - cx) * (x - cx) + (y - cy) * (y - cy) < r * r)
        {
            return 10.0 + d;
        }
    }
    for (int b = 0; b < 8; ++b) // narrow bands, 0.02 to 0.09 n wide
    {
        const double y0 = 0.05 + 0.08 * b;
        if (x > 0.80 - 0.05 * b && x < 0.95 && y > y0 && y < y0 + 0.02 + 0.01 * b)
        {
            return 20.0 + b;
        }
    }
    return 1.0; // background
}

/// @brief Rectangle k of n_rects: [lo, hi) in each dimension, of 0.02 to 0.12 n a side, and
///        its value.
KOKKOS_INLINE_FUNCTION void rect(int k, std::int64_t n, std::int64_t lo[2], std::int64_t hi[2], double& v)
{
    const std::int64_t w = n / 50 + (n / 10) * ((k * 37) % 11) / 10;
    const std::int64_t h = n / 50 + (n / 10) * ((k * 53) % 13) / 12;
    lo[0]                = (n - w) * ((k * 97) % 61) / 60;
    lo[1]                = (n - h) * ((k * 61) % 67) / 66;
    hi[0]                = lo[0] + w;
    hi[1]                = lo[1] + h;
    v                    = 100.0 + k;
}

double seconds(const Kokkos::Timer& t)
{
    Kokkos::fence();
    return t.seconds();
}

// --- the kernels, named functors (nvcc: no local lambda type as a template argument) ---

struct Fill
{
    std::int64_t n;
    template <typename F>
    void operator()(const F& f) const
    {
        const std::int64_t m = n;
        Kokkos::parallel_for("fill", Policy2({0, 0}, {n, n}),
                             KOKKOS_LAMBDA(std::int64_t i, std::int64_t j) { f(i, j) = cell(i, j, m); });
    }
};

/// @brief update_tiles: the field, whatever the cell held.
struct FieldOp
{
    std::int64_t                  n;
    KOKKOS_INLINE_FUNCTION double operator()(double, std::int64_t i, std::int64_t j) const
    {
        return cell(i, j, n);
    }
};

struct Mismatches
{
    std::int64_t n;
    template <typename R>
    std::int64_t operator()(const R& r) const
    {
        const std::int64_t m    = n;
        std::int64_t       miss = 0;
        Kokkos::parallel_reduce(
            "read back", Policy2({0, 0}, {n, n}),
            KOKKOS_LAMBDA(std::int64_t i, std::int64_t j, std::int64_t & acc) {
                acc += r(i, j) == cell(i, j, m) ? 0 : 1;
            },
            miss);
        return miss;
    }
};

/// @brief The cells where two views of the same extents differ.
struct Differ
{
    template <typename R1, typename R2>
    std::int64_t operator()(const R1& a, const R2& b) const
    {
        std::int64_t miss = 0;
        Kokkos::parallel_reduce(
            "compare", Policy2({0, 0}, {a.extent(0), a.extent(1)}),
            KOKKOS_LAMBDA(std::int64_t i, std::int64_t j, std::int64_t & acc) {
                acc += a(i, j) == b(i, j) ? 0 : 1;
            },
            miss);
        return miss;
    }
};

struct SumCells
{
    template <typename R>
    double operator()(const R& r) const
    {
        double s = 0;
        Kokkos::parallel_reduce(
            "sum", Policy2({0, 0}, {r.extent(0), r.extent(1)}),
            KOKKOS_LAMBDA(std::int64_t i, std::int64_t j, double& acc) { acc += r(i, j); }, s);
        return s;
    }
};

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

/// @brief f = 0.5 f + 1, element by element: a write view (Ref's compound operators).
struct AffineCells
{
    template <typename W>
    void operator()(const W& w) const
    {
        Kokkos::parallel_for("affine", Policy2({0, 0}, {w.extent(0), w.extent(1)}),
                             KOKKOS_LAMBDA(std::int64_t i, std::int64_t j) {
                                 const double v = w(i, j);
                                 w(i, j)        = 0.5 * v + 1.0;
                             });
    }
};
struct Affine
{
    KOKKOS_INLINE_FUNCTION double operator()(double v, std::int64_t, std::int64_t) const
    {
        return 0.5 * v + 1.0;
    }
};
struct AffineUniform
{
    KOKKOS_INLINE_FUNCTION bool operator()(double& v) const
    {
        v = 0.5 * v + 1.0;
        return true;
    }
};

/// @brief The rectangles, element by element: one kernel over the field, the last rectangle
///        holding a cell wins (as fill_box called in order).
struct PaintCells
{
    std::int64_t n;
    template <typename W>
    void operator()(const W& w) const
    {
        const std::int64_t m = n;
        Kokkos::parallel_for("paint", Policy2({0, 0}, {n, n}), KOKKOS_LAMBDA(std::int64_t i, std::int64_t j) {
            for (int k = n_rects - 1; k >= 0; --k)
            {
                std::int64_t lo[2], hi[2];
                double       v;
                rect(k, m, lo, hi, v);
                if (i >= lo[0] && i < hi[0] && j >= lo[1] && j < hi[1])
                {
                    w(i, j) = v;
                    return;
                }
            }
        });
    }
};

void paint_tiles(Array& a, std::int64_t n)
{
    const auto f = md::tiled_view<16, 16>(a.read(), n, n);
    for (int k = 0; k < n_rects; ++k)
    {
        std::int64_t lo[2], hi[2];
        double       v;
        rect(k, n, lo, hi, v);
        md::fill_box(a, f, {lo[0], lo[1]}, {hi[0], hi[1]}, v);
    }
}

/// @brief Two arrays filled alike through tiled views, compressed.
void fill_tiled(Array& a, std::int64_t n)
{
    Fill{n}(md::tiled_view<16, 16>(a.write(), n, n));
    a.end_write();
    a.compress();
}

void layouts(std::int64_t n)
{
    std::printf("One %lld x %lld field, zero_any, chunk size %u\n", static_cast<long long>(n),
                static_cast<long long>(n), S);
    char line[256];

    Array row(n * n);
    Fill{n}(md::view(row.write(), n, n));
    row.end_write();
    row.compress();
    const std::int64_t miss_row = Mismatches{n}(md::view(row.read(), n, n));

    Array tiled(md::tiled_size<16, 16>(n, n));
    fill_tiled(tiled, n);
    const std::int64_t miss_tiled = Mismatches{n}(md::tiled_view<16, 16>(tiled.read(), n, n));

    const auto rc = static_cast<long long>(row.size() / S);
    const auto tc = static_cast<long long>(tiled.size() / S);
    std::printf("  row-major (256 cells of a row):  %7llu of %7lld chunks materialised (%.1f %%)\n",
                row.materialised(), rc, 100.0 * static_cast<double>(row.materialised()) / static_cast<double>(rc));
    std::printf("  tiles of 16 x 16:                %7llu of %7lld chunks materialised (%.1f %%)\n",
                tiled.materialised(), tc,
                100.0 * static_cast<double>(tiled.materialised()) / static_cast<double>(tc));
    std::snprintf(line, sizeof line, "both layouts read back the field (%lld, %lld mismatches)",
                  static_cast<long long>(miss_row), static_cast<long long>(miss_tiled));
    expect(miss_row == 0 && miss_tiled == 0, line);
    expect(tiled.materialised() < row.materialised(), "the tiles keep fewer chunks");
}

void kernels(std::int64_t n)
{
    std::printf("\nOn the tiled field: element by element against tile by tile (ms, after a warm-up)\n");
    char  line[256];
    std::optional<Array> eo; // element by element
    std::optional<Array> to; // tile by tile
    { // the field: twice, the second pass timed (new arrays, at the constant)
        double te = 0, tt = 0;
        for (int pass = 0; pass < 2; ++pass)
        {
            eo.reset();
            to.reset();
            eo.emplace(md::tiled_size<16, 16>(n, n));
            to.emplace(md::tiled_size<16, 16>(n, n));
            Array& e = *eo;
            Array& t = *to;
            Kokkos::fence();
            Kokkos::Timer t0;
            fill_tiled(e, n);
            te = seconds(t0);
            Kokkos::Timer t1;
            md::update_tiles(t, md::tiled_view<16, 16>(t.read(), n, n), FieldOp{n});
            tt = seconds(t1);
        }
        Array& e = *eo;
        Array& t = *to;
        std::printf("  field, compress:%8.3f   update_tiles   %8.3f   (%.1fx)   materialised %llu, %llu (no "
                    "compress())\n",
                    1e3 * te, 1e3 * tt, te / tt, e.materialised(), t.materialised());
        const std::int64_t d =
            Differ{}(md::tiled_view<16, 16>(e.read(), n, n), md::tiled_view<16, 16>(t.read(), n, n));
        std::snprintf(line, sizeof line, "both give the same field (%lld cells differ)", static_cast<long long>(d));
        expect(d == 0, line);
    }
    Array& e = *eo;
    Array& t = *to;

    { // the sum
        const auto re = md::tiled_view<16, 16>(e.read(), n, n);
        const auto rt = md::tiled_view<16, 16>(t.read(), n, n);
        (void) SumCells{}(re);
        (void) md::reduce_tiles(rt, SumElem{}, SumUniform{});
        double        se = 0, st = 0;
        Kokkos::Timer t0;
        for (int k = 0; k < 10; ++k)
        {
            se = SumCells{}(re);
        }
        const double  te = seconds(t0) / 10;
        Kokkos::Timer t1;
        for (int k = 0; k < 10; ++k)
        {
            st = md::reduce_tiles(rt, SumElem{}, SumUniform{});
        }
        const double  tt = seconds(t1) / 10;
        std::printf("  sum:            %8.3f   reduce_tiles   %8.3f   (%.1fx)\n", 1e3 * te, 1e3 * tt, te / tt);
        std::snprintf(line, sizeof line, "the sums agree (%.6e, %.6e)", se, st);
        expect(Kokkos::abs(se - st) <= 1e-9 * Kokkos::abs(se), line);
    }
    { // f = 0.5 f + 1, twice: the warm-up is the first pass
        double te = 0, tt = 0;
        for (int pass = 0; pass < 2; ++pass)
        {
            Kokkos::Timer t0;
            AffineCells{}(md::tiled_view<16, 16>(e.write(), n, n));
            e.end_write();
            te = seconds(t0);
            Kokkos::Timer t1;
            md::update_tiles(t, md::tiled_view<16, 16>(t.read(), n, n), Affine{}, AffineUniform{});
            tt = seconds(t1);
        }
        e.compress();
        std::printf("  f = 0.5 f + 1:  %8.3f   update_tiles   %8.3f   (%.1fx)   materialised after compress() "
                    "%llu, %llu\n",
                    1e3 * te, 1e3 * tt, te / tt, e.materialised(), t.materialised());
        const std::int64_t d =
            Differ{}(md::tiled_view<16, 16>(e.read(), n, n), md::tiled_view<16, 16>(t.read(), n, n));
        std::snprintf(line, sizeof line, "both give the same field (%lld cells differ)", static_cast<long long>(d));
        expect(d == 0, line);
    }
    { // the rectangles, twice
        double te = 0, tt = 0;
        for (int pass = 0; pass < 2; ++pass)
        {
            Kokkos::Timer t0;
            PaintCells{n}(md::tiled_view<16, 16>(e.write(), n, n));
            e.end_write();
            te = seconds(t0);
            Kokkos::Timer t1;
            paint_tiles(t, n);
            tt = seconds(t1);
        }
        e.compress();
        t.compress(); // the tiles several rectangles cover between them fold back
        std::printf("  %d rectangles:  %8.3f   fill_box       %8.3f   (%.1fx)   materialised after compress() "
                    "%llu, %llu\n",
                    n_rects, 1e3 * te, 1e3 * tt, te / tt, e.materialised(), t.materialised());
        const std::int64_t d =
            Differ{}(md::tiled_view<16, 16>(e.read(), n, n), md::tiled_view<16, 16>(t.read(), n, n));
        std::snprintf(line, sizeof line, "both give the same field (%lld cells differ)", static_cast<long long>(d));
        expect(d == 0, line);
    }
    { // the sum over a sub-view: rows and columns [n/4, 3n/4), aligned on the tiles
        const std::int64_t lo = n / 4 / 16 * 16, hi = 3 * n / 4 / 16 * 16;
        const auto         se_v = md::submdspan(md::tiled_view<16, 16>(e.read(), n, n), Pair{lo, hi}, Pair{lo, hi});
        const auto         st_v = md::submdspan(md::tiled_view<16, 16>(t.read(), n, n), Pair{lo, hi}, Pair{lo, hi});
        (void) SumCells{}(se_v);
        (void) md::reduce_tiles(st_v, SumElem{}, SumUniform{});
        double        se = 0, st = 0;
        Kokkos::Timer t0;
        for (int k = 0; k < 10; ++k)
        {
            se = SumCells{}(se_v);
        }
        const double  te = seconds(t0) / 10;
        Kokkos::Timer t1;
        for (int k = 0; k < 10; ++k)
        {
            st = md::reduce_tiles(st_v, SumElem{}, SumUniform{});
        }
        const double  tt = seconds(t1) / 10;
        std::printf("  sub-view sum:   %8.3f   reduce_tiles   %8.3f   (%.1fx)   [%lld, %lld)^2\n", 1e3 * te,
                    1e3 * tt, te / tt, static_cast<long long>(lo), static_cast<long long>(hi));
        std::snprintf(line, sizeof line, "the sub-view sums agree (%.6e, %.6e)", se, st);
        expect(Kokkos::abs(se - st) <= 1e-9 * Kokkos::abs(se), line);
    }
}
} // namespace

int main(int argc, char* argv[])
{
    const Kokkos::ScopeGuard guard(argc, argv);
    std::int64_t             n = argc > 1 ? std::atol(argv[1]) : 4096;
    if (n < 64)
    {
        n = 64;
    }
    layouts(n);
    kernels(n);
    std::printf("\n%s: %d failure(s)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
