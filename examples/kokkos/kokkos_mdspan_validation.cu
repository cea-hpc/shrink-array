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
 *          Exit status 0 when every check passes.
 */

#include <cmath>   // std::sqrt
#include <cstdint> // std::int64_t
#include <cstdio>  // std::printf
#include <vector>  // std::vector

#include <Kokkos_Core.hpp> // Kokkos::ScopeGuard, parallel_for, parallel_reduce, MDRangePolicy

#include "chunk/device/kokkos_adaptor.h" // zero::KokkosArray, zero_or_value::KokkosArray, zero_any::KokkosArray
#include "chunk/device/kokkos_mdspan.h"  // device::md::view, tiled_view, tiled_size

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
            "md write", Policy2({0, 0}, {nx, ny}), KOKKOS_LAMBDA(std::int64_t i, std::int64_t j) {
                f(i, j) = field(i, j);
            });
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
            KOKKOS_LAMBDA(std::int64_t i, std::int64_t j, std::int64_t & m) {
                m += r(i, j) == expected(i, j) ? 0 : 1;
            },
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
    char line[256];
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
        constexpr std::int64_t e0 = 20, e1 = 24, e2 = 40; // tiles 8 x 8 x 16 = 1024: 3 x 3 x 3 tiles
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
            "3d read",
            Kokkos::MDRangePolicy<Kokkos::Rank<3>, Kokkos::IndexType<std::int64_t>>({0, 0, 0}, {e0, e1, e2}),
            KOKKOS_LAMBDA(std::int64_t i, std::int64_t j, std::int64_t k, std::int64_t & m) {
                const std::int64_t want = ((i / 8) * 3 * 3 + (j / 8) * 3 + k / 16) * 1024 + (i % 8) * 128 +
                                          (j % 8) * 16 + k % 16;
                m += r(i, j, k) == static_cast<double>(want) ? 0 : 1;
            },
            miss);
        char line[160];
        std::snprintf(line, sizeof line, "3D layout_tiled<8, 8, 16> over %lld elements, %lld mismatches",
                      static_cast<long long>(a.size()), static_cast<long long>(miss));
        expect(miss == 0 && a.size() == 27 * 1024, line);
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
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
