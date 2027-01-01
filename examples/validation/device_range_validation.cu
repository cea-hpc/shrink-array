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
 * @file device_range_validation.cu
 * @brief The range operations on the GPU arrays (chunk/device/range_ops.h) against a host
 *        mirror: fill_range, copy_range (from a pointer, from another array's view),
 *        transform_range, transform_ranges, read_range.
 * @details For zero, zero_or_value, zero_any (int and double) and pattern (int), S = 256 and
 *          1024, n not a multiple of S, ranges not aligned on the chunks:
 *          - fill_range of 5 on a fresh array: the chunks the range covers whole hold no buffer
 *            where the variant can hold 5 (zero_any, pattern, zero_or_value with 5 as its
 *            second value), one in zero; the partial ones hold one;
 *          - fill_range of T{} over the whole array, then compress(): no buffer left;
 *          - copy_range from a device ramp, transform_range of it (2x + 1);
 *          - copy_range from another array at another chunk size and variant, at an offset;
 *            onto itself at the same offset (nothing), at another one (invalid_argument);
 *          - transform_ranges(a, op, a's view, another array's view, a pointer): in place;
 *          - read_range of a part into device memory;
 *          - a range outside the array: out_of_range.
 *          Each step compares every element with the mirror. Built with
 *          -DCHUNK_DEVICE_CORE_CHECK=ON, CUDA or HIP.
 */

#include <algorithm> // std::fill
#include <cstdint>   // std::int64_t
#include <cstdio>    // std::printf, std::snprintf
#include <exception> // std::exception
#include <span>      // std::span (a contiguous container)
#include <stdexcept> // std::invalid_argument, std::out_of_range
#include <vector>    // std::vector

#include "chunk/device/backend.h"             // allocate, copy, release, synchronize
#include "chunk/device/pattern_array.h"       // pattern::DeviceArray
#include "chunk/device/range_ops.h"           // fill_range, copy_range, transform_range, transform_ranges, read_range
#include "chunk/device/zero_any_array.h"      // zero_any::DeviceArray
#include "chunk/device/zero_array.h"          // zero::DeviceArray
#include "chunk/device/zero_or_value_array.h" // zero_or_value::DeviceArray

namespace sa = shrink_array;
namespace sd = shrink_array::device;

namespace
{

int g_failures = 0;

void expect(bool ok, const char* what)
{
    std::printf("  %-74s %s\n", what, ok ? "ok" : "FAILED");
    g_failures += ok ? 0 : 1;
}

/// @brief 2x + 1.
struct Affine
{
    template <typename U>
    __host__ __device__ U operator()(U x) const noexcept
    {
        return U{2} * x + U{1};
    }
};

/// @brief x + y - z.
struct Mix
{
    template <typename A, typename B, typename C>
    __host__ __device__ A operator()(A x, B y, C z) const noexcept
    {
        return static_cast<A>(x + static_cast<A>(y) - static_cast<A>(z));
    }
};

template <typename Arr, typename T>
long wrong(const Arr& a, const std::vector<T>& mirror)
{
    const std::vector<T> got = a.to_host();
    long                 bad = got.size() == mirror.size() ? 0 : 1;
    for (std::size_t i = 0; i < got.size() && i < mirror.size(); ++i)
    {
        bad += got[i] == mirror[i] ? 0 : 1;
    }
    return bad;
}

/// @brief A device copy of @p h (release() it).
template <typename T>
T* to_device(const std::vector<T>& h)
{
    T* d = sd::allocate<T>(h.size());
    sd::copy(d, h.data(), h.size());
    return d;
}

template <typename Arr>
void run(const char* name)
{
    using T              = typename Arr::value_type;
    constexpr auto     S = Arr::chunk_size();
    constexpr auto     V = Arr::variant;
    const std::int64_t n = 41 * static_cast<std::int64_t>(S) + 7;
    std::printf("[%s, %s, S=%u] n=%lld\n", name, sizeof(T) == 8 ? "double" : "int", S, static_cast<long long>(n));
    char line[200];

    Arr            a(n);
    std::vector<T> mirror(static_cast<std::size_t>(n), T{});
    if constexpr (V == sd::Variant::zero_or_value)
    {
        a.set_second_value(T{5});
    }

    // fill_range of 5 on [f, l), neither end on a chunk boundary.
    {
        const std::int64_t f = 3 * S + 11;
        const std::int64_t l = 30 * S + 5;
        sd::fill_range(a, f, l, T{5});
        std::fill(mirror.begin() + f, mirror.begin() + l, T{5});
        const bool               holds = V != sd::Variant::zero;
        const unsigned long long whole = 30 - 4; // chunks 4 .. 29
        const unsigned long long want  = 2 + (holds ? 0 : whole);
        std::snprintf(line, sizeof line, "fill_range(5), unaligned: reads back, %llu chunks hold a buffer (want %llu)",
                      a.materialised(), want);
        expect(wrong(a, mirror) == 0 && a.materialised() == want, line);
    }

    // fill_range of T{} over everything, compress(): nothing left.
    {
        sd::fill_range(a, 0, n, T{});
        std::fill(mirror.begin(), mirror.end(), T{});
        (void)a.compress();
        std::snprintf(line, sizeof line, "fill_range(T{}) of the whole array, compress(): %llu hold a buffer",
                      a.materialised());
        expect(wrong(a, mirror) == 0 && a.materialised() == 0, line);
    }

    // copy_range from a device ramp, then transform_range of it.
    std::vector<T> ramp(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i)
    {
        ramp[static_cast<std::size_t>(i)] = static_cast<T>(1 + (i * 7) % 13);
    }
    T* const d_ramp = to_device(ramp);
    {
        const std::int64_t f = S / 2;
        const std::int64_t l = n - S / 3;
        sd::copy_range(a, f, l, d_ramp);
        for (std::int64_t i = f; i < l; ++i)
        {
            mirror[static_cast<std::size_t>(i)] = ramp[static_cast<std::size_t>(i - f)];
        }
        expect(wrong(a, mirror) == 0, "copy_range from a device pointer, unaligned");

        const std::int64_t g = 2 * S + 1;
        const std::int64_t m = 9 * S;
        sd::transform_range(a, g, m, d_ramp, Affine{});
        for (std::int64_t i = g; i < m; ++i)
        {
            mirror[static_cast<std::size_t>(i)] = Affine{}(ramp[static_cast<std::size_t>(i - g)]);
        }
        expect(wrong(a, mirror) == 0, "transform_range(2x + 1) from a device pointer");
    }

    // copy_range from another array: another chunk size, zero_any, its own values.
    sd::Array<T, (S == 256 ? 1024 : 256), sd::Variant::zero_any> b(n + 100);
    std::vector<T>                                               bm(static_cast<std::size_t>(n + 100), T{});
    sd::fill_range(b, 0, n + 100, T{9});
    sd::copy_range(b, 40, n - 40, d_ramp);
    std::fill(bm.begin(), bm.end(), T{9});
    for (std::int64_t i = 40; i < n - 40; ++i)
    {
        bm[static_cast<std::size_t>(i)] = ramp[static_cast<std::size_t>(i - 40)];
    }
    expect(wrong(b, bm) == 0, "the source array (zero_any, the other chunk size) reads back");
    {
        const std::int64_t f  = 5 * S - 3;
        const std::int64_t l  = 20 * S + 17;
        const std::int64_t sf = 77;
        sd::copy_range(a, f, l, b.view(), sf);
        for (std::int64_t i = f; i < l; ++i)
        {
            mirror[static_cast<std::size_t>(i)] = bm[static_cast<std::size_t>(sf + i - f)];
        }
        expect(wrong(a, mirror) == 0, "copy_range from another array's view, another S, an offset");
    }
    {
        sd::copy_range(a, 10, 500, a.view(), 10);
        bool threw = false;
        try
        {
            sd::copy_range(a, 10, 500, a.view(), 11);
        }
        catch (const std::invalid_argument&)
        {
            threw = true;
        }
        expect(wrong(a, mirror) == 0 && threw, "copy_range onto itself: nothing at the same offset, throws at another");
    }

    // transform_ranges in place: a(i) = a(i) + b(i) - ramp[i].
    {
        const std::int64_t f = S + 3;
        const std::int64_t l = n - 1;
        sd::transform_ranges(a, f, l, Mix{}, a.view(), b.view(), static_cast<const T*>(d_ramp));
        for (std::int64_t i = f; i < l; ++i)
        {
            const auto k = static_cast<std::size_t>(i);
            mirror[k]    = Mix{}(mirror[k], bm[k], ramp[k]);
        }
        expect(wrong(a, mirror) == 0, "transform_ranges(x + y - z): a's own view, another array, a pointer");
    }

    // read_range of a part.
    {
        const std::int64_t f   = 7 * S + 1;
        const std::int64_t l   = 13 * S + 100;
        T* const           out = sd::allocate<T>(static_cast<std::size_t>(l - f));
        T* const           end = sd::read_range(a, f, l, out);
        std::vector<T>     got(static_cast<std::size_t>(l - f));
        sd::copy(got.data(), out, got.size());
        sd::release(out);
        long bad = end == out + (l - f) ? 0 : 1;
        for (std::int64_t i = f; i < l; ++i)
        {
            bad += got[static_cast<std::size_t>(i - f)] == mirror[static_cast<std::size_t>(i)] ? 0 : 1;
        }
        expect(bad == 0, "read_range into device memory, its end returned");
    }

    // Contiguous containers (data(), size()): a std::span over device memory, as a Kokkos::View
    // or an Arcane Span would be.
    {
        const std::span<const T> src(d_ramp, static_cast<std::size_t>(n));
        const std::int64_t       f = 3 * S + 2;
        const std::int64_t       l = 6 * S - 9;
        sd::copy_range(a, f, l, src);
        for (std::int64_t i = f; i < l; ++i)
        {
            mirror[static_cast<std::size_t>(i)] = ramp[static_cast<std::size_t>(i - f)];
        }
        sd::transform_range(a, l, l + S, src, Affine{});
        for (std::int64_t i = l; i < l + S; ++i)
        {
            mirror[static_cast<std::size_t>(i)] = Affine{}(ramp[static_cast<std::size_t>(i - l)]);
        }
        sd::transform_ranges(a, 0, S + 1, Mix{}, src, a.view(), d_ramp); // x + a(i) - x
        T* const           out = sd::allocate<T>(static_cast<std::size_t>(2 * S));
        const std::span<T> dst(out, static_cast<std::size_t>(2 * S));
        sd::read_range(a, f, f + 2 * S, dst);
        std::vector<T> got(static_cast<std::size_t>(2 * S));
        sd::copy(got.data(), out, got.size());
        sd::release(out);
        long bad = 0;
        for (std::int64_t i = 0; i < 2 * S; ++i)
        {
            bad += got[static_cast<std::size_t>(i)] == mirror[static_cast<std::size_t>(f + i)] ? 0 : 1;
        }
        bool threw = false;
        try
        {
            sd::copy_range(a, 0, n, src.first(10));
        }
        catch (const std::out_of_range&)
        {
            threw = true;
        }
        expect(wrong(a, mirror) == 0 && bad == 0 && threw,
               "std::span over device memory: copy_range, transform_range(s), read_range, too short");
    }

    // Out of range.
    {
        int thrown = 0;
        try
        {
            sd::fill_range(a, 0, n + 1, T{1});
        }
        catch (const std::out_of_range&)
        {
            ++thrown;
        }
        try
        {
            sd::copy_range(a, 0, n, b.view(), 200); // the source ends at n + 200 > n + 100
        }
        catch (const std::out_of_range&)
        {
            ++thrown;
        }
        expect(thrown == 2 && wrong(a, mirror) == 0,
               "a range outside the array or its source: out_of_range, nothing written");
    }

    (void)a.compress();
    expect(wrong(a, mirror) == 0, "compress() at the end: reads back");
    sd::release(d_ramp);
}

template <unsigned int S>
void run_sizes()
{
    run<sa::zero::DeviceArray<int, S>>("zero");
    run<sa::zero::DeviceArray<double, S>>("zero");
    run<sa::zero_or_value::DeviceArray<int, S>>("zero_or_value");
    run<sa::zero_or_value::DeviceArray<double, S>>("zero_or_value");
    run<sa::zero_any::DeviceArray<int, S>>("zero_any");
    run<sa::zero_any::DeviceArray<double, S>>("zero_any");
    run<sa::pattern::DeviceArray<int, S>>("pattern");
}

} // namespace

int main()
{
    try
    {
        run_sizes<256>();
        run_sizes<1024>();
    }
    catch (const std::exception& e)
    {
        std::printf("exception: %s\n", e.what());
        return 2;
    }
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
